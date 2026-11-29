"""Independent endpoint co-motion witness using public R5 RGB-D and TCP.

Register two visible textured surface patches after setup and before the
tested action. One patch belongs to the moved object and the other to its
independent anchor. The witness measures net displacement, with no input
from the policy result, evaluator, or simulator object state.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import dist, hypot, isfinite

import numpy as np

from .witness import ARMS, xyz_vector


REQUIRED = {'kind', 'arm', 'camera', 'object_pixel', 'anchor_pixel', 'delta_xyz_m',
            'tolerance_m', 'anchor_tolerance_m'}
DEFAULTS = {'patch_radius_px': 7, 'search_radius_px': 80, 'min_match_score': .75,
            'min_match_margin': .04, 'max_rgb_error': 28., 'max_depth_spread_m': .012}
CHECKS = ('initial_observed', 'fixed_camera', 'object_observed', 'anchor_observed',
          'tcp_displacement_measured', 'object_displacement_measured',
          'object_followed_tcp', 'anchor_stable')
OBSERVATION_ERRORS = (ValueError, TypeError, RuntimeError, KeyError, AttributeError)


def _pixel(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(item) is not int or item < 0 for item in value)):
        raise ValueError('Witness pixels must be nonnegative integer [row, col] pairs')
    return tuple(value)


def _number(value, low, high, name):
    if type(value) not in (int, float) or not isfinite(value) or not low < value <= high:
        raise ValueError(f'{name} must be finite and in ({low}, {high}]')
    return float(value)


def validate_object_witness(specification):
    """Validate the frozen observation, displacement, and matching parameters."""
    if (not isinstance(specification, dict) or not REQUIRED <= specification.keys()
            or specification.keys() - REQUIRED - DEFAULTS.keys() - {'follow_tolerance_m'}):
        raise ValueError('Relative object witness received missing or unknown fields')
    setup = {**DEFAULTS, **specification}
    if setup['kind'] != 'relative_object_follow' or setup['arm'] not in ARMS:
        raise ValueError('Expected relative_object_follow on a known R5 arm')
    if not isinstance(setup['camera'], str) or not setup['camera'] or len(setup['camera']) > 40:
        raise ValueError('Expected a named fixed camera')
    setup['delta_xyz_m'] = xyz_vector(setup['delta_xyz_m'])
    length = hypot(*setup['delta_xyz_m'])
    if not 0 < length <= .10:
        raise ValueError('Expected a displacement longer than zero and at most 0.10 m')
    setup.setdefault('follow_tolerance_m', setup['tolerance_m'])
    for key in ('tolerance_m', 'anchor_tolerance_m', 'follow_tolerance_m'):
        setup[key] = _number(setup[key], 0, length, key)
        if setup[key] >= length:
            raise ValueError(f'{key} must be smaller than the expected displacement')
    for name, lower, upper in (('patch_radius_px', 3, 24), ('search_radius_px', 8, 160)):
        if type(setup[name]) is not int or not lower <= setup[name] <= upper:
            raise ValueError(f'{name} must be an integer in [{lower}, {upper}]')
    for name, upper in (('min_match_score', 1.), ('min_match_margin', .5),
                        ('max_rgb_error', 45.), ('max_depth_spread_m', .030)):
        setup[name] = _number(setup[name], 0, upper, name)
    setup['object_pixel'] = _pixel(setup['object_pixel'])
    setup['anchor_pixel'] = _pixel(setup['anchor_pixel'])
    if max(abs(a - b) for a, b in zip(setup['object_pixel'], setup['anchor_pixel'])) <= 2 * setup['patch_radius_px']:
        raise ValueError('The anchor and object patches must be distinct and nonoverlapping')
    return setup


@dataclass(frozen=True)
class _Frame:
    rgb: np.ndarray
    depth: np.ndarray
    step: int
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    tcp_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class _Patch:
    pixel: tuple[int, int]
    rgb: np.ndarray
    xyz: tuple[float, float, float]


def _frame(robo, setup):
    state = robo.state()
    camera = setup['camera']
    rgb = np.asarray(robo.image(camera))
    depth = np.asarray(robo.depth(camera))
    meta = robo.camera_meta(camera)
    intrinsics = np.asarray(meta['intrinsic_matrix'], dtype=float)
    extrinsics = np.asarray(meta['extrinsic_matrix'], dtype=float)
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape
            or max(depth.shape) > 4096 or min(depth.shape) < 8 or tuple(meta['shape']) != rgb.shape
            or intrinsics.shape != (3, 3) or extrinsics.shape != (4, 4)
            or not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all()):
        raise ValueError('Public RGB-D capture and camera calibration disagree')
    if robo.state().step != state.step:
        raise ValueError('Camera views and TCP were read at different control ticks')
    return _Frame(rgb, depth, state.step, intrinsics, extrinsics, xyz_vector(state.arm(setup['arm']).tcp_pos))


def _patch(image, pixel, radius):
    row, col = pixel
    return image[row - radius:row + radius + 1, col - radius:col + radius + 1]


def _surface(robo, frame, pixel, setup):
    row, col = pixel
    if not 1 <= row < frame.depth.shape[0] - 1 or not 1 <= col < frame.depth.shape[1] - 1:
        raise ValueError('Tracked pixel is too close to the image boundary')
    local = _patch(frame.depth, pixel, 1)
    valid = local[np.isfinite(local) & (local > 0)]
    if (len(valid) < 7 or not isfinite(float(local[1, 1])) or local[1, 1] <= 0
            or np.ptp(valid) > setup['max_depth_spread_m']):
        raise ValueError('Tracked patch has missing or discontinuous depth')
    point = robo.back_project(row, col, camera=setup['camera'])
    if (tuple(point.pixel) != pixel or point.step != frame.step
            or not np.isclose(point.depth_m, local[1, 1], rtol=0, atol=1e-5)):
        raise ValueError('Tracked pixel does not match the paired public depth capture')
    return xyz_vector(point.xyz)


def _window_sum(image, height, width):
    integral = np.pad(image, ((1, 0), (1, 0), (0, 0))).cumsum(axis=0).cumsum(axis=1)
    return integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]


def _response(frame, centered, energy, pixel, radius, search):
    row, col = pixel
    y0, x0 = max(0, row - search - radius), max(0, col - search - radius)
    y1, x1 = min(frame.shape[0], row + search + radius + 1), min(frame.shape[1], col + search + radius + 1)
    region = frame[y0:y1, x0:x1].astype(np.float64)
    height, width = centered.shape[:2]
    if region.shape[0] < height + 2 or region.shape[1] < width + 2:
        raise ValueError('Tracked patch has no usable image search margin')
    fft_shape = (region.shape[0] + height - 1, region.shape[1] + width - 1)
    spectrum = np.fft.rfft2(region, s=fft_shape, axes=(0, 1))
    kernel = np.fft.rfft2(centered[::-1, ::-1], s=fft_shape, axes=(0, 1))
    correlation = np.fft.irfft2((spectrum * kernel).sum(axis=2), s=fft_shape, axes=(0, 1))
    correlation = correlation[height - 1:region.shape[0], width - 1:region.shape[1]]
    variance = _window_sum(np.square(region), height, width) - np.square(_window_sum(region, height, width)) / (height * width)
    variance = np.maximum(0., variance.sum(axis=2))
    denominator = np.sqrt(energy * variance)
    scores = np.divide(correlation, denominator, out=np.full_like(correlation, -1.),
                       where=variance >= 16. * centered.size)
    return np.clip(scores, -1., 1.), (y0 + radius, x0 + radius)


def _match(frame, template, pixel, setup, *, projected=None):
    """Test RGB identity over both windows, without giving the prediction a vote."""
    radius = setup['patch_radius_px']
    search = setup['search_radius_px']
    centered = template - template.mean(axis=(0, 1), keepdims=True)
    energy = float(np.square(centered).sum())
    if energy / template.size < 16.:
        raise ValueError('Tracked patch has insufficient RGB texture')
    windows = [_response(frame, centered, energy, pixel, radius, search)]
    if projected is not None and projected != pixel:
        windows.append(_response(frame, centered, energy, projected, radius, search))

    scores, (y0, x0) = max(windows, key=lambda window: window[0].max())
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    best = float(scores[y, x])
    if best < setup['min_match_score']:
        raise ValueError(f'Tracked patch occluded or changed (match score {best:.3f})')
    matched = row, col = int(y + y0), int(x + x0)
    if not any(top < row < top + response.shape[0] - 1 and left < col < left + response.shape[1] - 1
               for response, (top, left) in windows):
        raise ValueError('Tracked patch reached the search boundary')
    exclusion = max(2, radius // 2)
    for response, (top, left) in windows:
        y, x = row - top, col - left
        response[max(0, y - exclusion):max(0, y + exclusion + 1),
                 max(0, x - exclusion):max(0, x + exclusion + 1)] = -1.
    margin = best - max(float(response.max()) for response, _ in windows)
    if margin < setup['min_match_margin']:
        raise ValueError(f'Tracked patch is ambiguous (match margin {margin:.3f})')
    rgb_error = float(np.abs(_patch(frame, matched, radius) - template).mean())
    if rgb_error > setup['max_rgb_error']:
        raise ValueError(f'Tracked patch appearance changed (RGB error {rgb_error:.1f})')
    return matched, {'match_score': best, 'match_margin': margin, 'rgb_error': rgb_error}


def _register(robo, frame, pixel, setup):
    radius = setup['patch_radius_px']
    if any(coordinate < radius or coordinate + radius >= dimension
           for coordinate, dimension in zip(pixel, frame.rgb.shape[:2])):
        raise ValueError('Reference patch does not fit in the image')
    template = _patch(frame.rgb, pixel, radius).astype(np.float64)
    matched, _ = _match(frame.rgb, template, pixel, setup)
    if matched != pixel:
        raise ValueError('Reference patch could not be registered uniquely')
    return _Patch(pixel, template, _surface(robo, frame, pixel, setup))


def _projected_pixel(frame, patch, tcp_delta, radius):
    # R5 calibration is camera to world, with USD -Z forward and +Y up.
    try:
        coordinates = np.linalg.solve(frame.extrinsics, [*np.add(patch.xyz, tcp_delta), 1.])
    except np.linalg.LinAlgError:
        return None
    x, y, z = coordinates[:3]
    if not np.isfinite(coordinates).all() or z >= 0:
        return None
    col, row, scale = frame.intrinsics @ [x, -y, -z]
    if not isfinite(float(scale)) or scale <= 0:
        return None
    row, col = row / scale, col / scale
    height, width = frame.depth.shape
    if not (radius <= row < height - radius - 1 and radius <= col < width - radius - 1):
        return None
    return round(float(row)), round(float(col))


def _measure(robo, frame, patch, setup, *, projected=None):
    measurements = {'before_pixel': patch.pixel, 'before_xyz_m': patch.xyz,
                    'after_pixel': None, 'after_xyz_m': None, 'delta_xyz_m': None, 'error': None}
    if projected is not None:
        measurements['projected_pixel'] = projected
    try:
        pixel, confidence = _match(frame.rgb, patch.rgb, patch.pixel, setup, projected=projected)
        measurements.update(after_pixel=pixel, **confidence)
        xyz = _surface(robo, frame, pixel, setup)
        measurements.update(after_xyz_m=xyz, delta_xyz_m=tuple(after - before for before, after in zip(patch.xyz, xyz)))
    except OBSERVATION_ERRORS as error:
        measurements['error'] = str(error)[:320]
    return measurements


class ObjectWitness:
    """Capture reference state and independently inspect measured co-motion."""

    def __init__(self, robo, specification, *, require_tcp_follow=True):
        self._setup = validate_object_witness(specification)
        self._require_tcp_follow = require_tcp_follow
        self._initial_error = None
        try:
            first = _frame(robo, self._setup)
            self._object = _register(robo, first, self._setup['object_pixel'], self._setup)
            self._anchor = _register(robo, first, self._setup['anchor_pixel'], self._setup)
            if robo.state().step != first.step:
                raise ValueError('Control tick changed while registering public reference patches')
            self._step = first.step
            self._tcp = first.tcp_xyz
            self._geometry = (first.rgb.shape, first.intrinsics.copy(), first.extrinsics.copy())
        except OBSERVATION_ERRORS as error:
            self._initial_error = str(error)[:320]

    def collect(self, robo):
        """Return checks and measured evidence. An unobservable endpoint cannot pass."""
        checks = dict.fromkeys(CHECKS, False)
        if not self._require_tcp_follow:
            del checks['tcp_displacement_measured'], checks['object_followed_tcp']
        measurements = dict(camera=self._setup['camera'], expected_delta_xyz_m=self._setup['delta_xyz_m'],
                            error=self._initial_error, object=None, anchor=None, slip_m=None,
                            tcp_delta_xyz_m=None, tcp_target_error_m=None, object_target_error_m=None,
                            anchor_displacement_m=None, before_step=None, after_step=None)
        result = {'checks': checks, 'measurements': measurements}
        if self._initial_error is not None:
            return result

        checks['initial_observed'] = True
        measurements['before_step'] = self._step
        try:
            final = _frame(robo, self._setup)
            measurements['after_step'] = final.step
            if final.step <= self._step:
                raise ValueError('Object verification requires a later control tick')
            shape, intrinsics, extrinsics = self._geometry
            if (final.rgb.shape != shape or not np.allclose(final.intrinsics, intrinsics, rtol=0, atol=1e-6)
                    or not np.allclose(final.extrinsics, extrinsics, rtol=0, atol=1e-6)):
                raise ValueError('Object tracking requires unchanged camera calibration and pose')
            checks['fixed_camera'] = True
            tcp_delta = tuple(after - before for before, after in zip(self._tcp, final.tcp_xyz))
            pattern_delta = tcp_delta if self._require_tcp_follow else self._setup['delta_xyz_m']
            projected = _projected_pixel(final, self._object, pattern_delta, self._setup['patch_radius_px'])
            obj = _measure(robo, final, self._object, self._setup, projected=projected)
            anchor = _measure(robo, final, self._anchor, self._setup)
            if robo.state().step != final.step:
                raise ValueError('Control tick changed while reading the tracked surface points')
        except OBSERVATION_ERRORS as error:
            measurements['error'] = str(error)[:320]
            return result

        target = self._setup['delta_xyz_m']
        tcp_error = dist(tcp_delta, target)
        measurements.update(object=obj, anchor=anchor, tcp_delta_xyz_m=tcp_delta, tcp_target_error_m=tcp_error)
        if self._require_tcp_follow:
            checks['tcp_displacement_measured'] = tcp_error <= self._setup['tolerance_m']
        if obj['delta_xyz_m'] is not None:
            object_error = dist(obj['delta_xyz_m'], target)
            slip = dist(obj['delta_xyz_m'], tcp_delta)
            measurements.update(object_target_error_m=object_error, slip_m=slip)
            checks.update(object_observed=True, object_displacement_measured=object_error <= self._setup['tolerance_m'])
            if self._require_tcp_follow:
                checks['object_followed_tcp'] = slip <= self._setup['follow_tolerance_m']
        if anchor['delta_xyz_m'] is not None:
            displacement = hypot(*anchor['delta_xyz_m'])
            measurements['anchor_displacement_m'] = displacement
            checks.update(anchor_observed=True, anchor_stable=displacement <= self._setup['anchor_tolerance_m'])
        return result
