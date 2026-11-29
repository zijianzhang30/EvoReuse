"""Measure a marker-cap gap from the public fixed-camera RGB-D image."""

from math import isfinite

import numpy as np

from .object_witness import OBSERVATION_ERRORS, _frame
from .witness import ARMS, xyz_vector


KIND = 'marker_cap_separation'
CHECKS = ('initial_observed', 'fixed_camera', 'attached_before', 'barrel_stable',
          'separate_surfaces_observed', 'clear_gap_measured')
FIELDS = {'kind', 'camera', 'arm', 'brace_arm', 'min_gap_m', 'min_gap_growth_m', 'body_tolerance_m'}
BIN_M = .001


def validate_marker_witness(specification):
    if (not isinstance(specification, dict) or specification.keys() != FIELDS
            or specification['kind'] != KIND or specification['camera'] != 'overview'
            or {specification['arm'], specification['brace_arm']} != set(ARMS)):
        raise ValueError('Expected a fixed overview marker witness with distinct arm roles')
    result = dict(specification)
    for key, low, high in (('min_gap_m', .008, .030), ('min_gap_growth_m', .006, .030),
                           ('body_tolerance_m', .001, .006)):
        value = result[key]
        if type(value) not in (int, float) or not isfinite(value) or not low <= value <= high:
            raise ValueError(f'Invalid metric marker witness threshold: {key}')
        result[key] = float(value)
    if result['min_gap_growth_m'] > result['min_gap_m']:
        raise ValueError('The required gap growth exceeds the required final gap')
    return result


def _strip(frame, brace, pull):
    # The measured initial TCPs only locate the assembled object in the image.
    # Use calibrated physical sampling and keep the same rays for the endpoint.
    axis = np.subtract(pull, brace)
    span = float(np.linalg.norm(axis))
    if not .070 < span < .145:
        raise ValueError('Initial grip spacing does not expose the marker seam')
    axis /= span
    transverse = np.cross(axis, frame.extrinsics[:3, 3] - brace)
    baseline = float(np.linalg.norm(transverse))
    if baseline < .1:
        raise ValueError('The overview has insufficient lateral marker visibility')
    transverse /= baseline

    bins = np.arange(.20 * span, span + .035, BIN_M)
    offsets = np.array([-.003, -.0015, 0., .0015, .003])
    points = np.asarray(brace) + bins[:, None, None] * axis + offsets[None, :, None] * transverse
    rotation = frame.extrinsics[:3, :3]
    camera = (points - frame.extrinsics[:3, 3]) @ rotation
    optical = camera * (1., -1., -1.)
    expected = optical[..., 2]
    if np.any(expected <= 0):
        raise ValueError('The marker is outside the metric overview')
    uvw = optical @ frame.intrinsics.T
    pixels = np.rint(uvw[..., :2] / uvw[..., 2:]).astype(int)
    col, row = np.moveaxis(pixels, 2, 0)
    height, width = frame.depth.shape
    if np.any(row < 0) or np.any(row >= height) or np.any(col < 0) or np.any(col >= width):
        raise ValueError('The marker witness strip reaches the image boundary')
    return bins, span, row, col, expected


def _sample(frame, strip):
    _, _, rows, cols, expected = strip
    depth = frame.depth[rows, cols].astype(float)
    color = frame.rgb[rows, cols].astype(float)
    residual = depth - expected
    valid = np.isfinite(depth) & (depth > 0)
    # Distinguish an observed distant background from a missing depth sample.
    near = valid & (residual >= -.025) & (residual <= .012)
    clear = valid & (residual >= .060)
    return depth, color, near, clear


def _clear_runs(background):
    transitions = np.flatnonzero(np.diff(np.r_[False, background, False]))
    return [(int(a), int(b)) for a, b in zip(transitions[::2], transitions[1::2])]


def _seam(sample, strip):
    bins, span, *_ = strip
    _, rgb, near, clear = sample
    occupied = near.sum(axis=1) >= 4
    background = clear.sum(axis=1) >= 4
    brightness = np.median(rgb.mean(axis=2), axis=1)
    # The slate collar furnishes a public barrel-side landmark before the seam.
    collar = (bins > .53 * span) & (bins < .72 * span) & occupied
    if not np.any(collar) or float(brightness[collar].max()) < 100:
        raise ValueError('The public overview cannot distinguish the barrel collar')
    index = int(np.argmax(np.where(collar, brightness, -1)))
    # A gap in the assembly must have actual nearby measured solid surfaces on
    # both sides. A terminal missing or dark depth region cannot certify a gap.
    low = index + 4
    last = int(np.searchsorted(bins, span + .022))
    # The narrower writing tip can occupy only the middle of the metric strip.
    tip = near.sum(axis=1) >= 2
    candidates = []
    for start, end in _clear_runs(background):
        if (low <= start < last and end < len(occupied) - 8 and end > start
                and tip[start - 9:start].sum() >= 6 and occupied[end:end + 8].sum() >= 5
                and np.median(brightness[end:end + 8]) < 135):
            candidates.append((start, end))
    return index, occupied, candidates


class MarkerReleaseWitness:
    """Certify a newly opened RGB-D gap independently of action or score."""

    def __init__(self, robo, specification):
        self.spec = validate_marker_witness(specification)
        self.error = None
        try:
            self.initial = _frame(robo, self.spec)
            state = robo.state()
            if state.step != self.initial.step:
                raise ValueError('The initial marker view and grips have different ticks')
            brace = xyz_vector(state.arm(self.spec['brace_arm']).tcp_pos)
            self.strip = _strip(self.initial, brace, self.initial.tcp_xyz)
            self.reference = _sample(self.initial, self.strip)
            self.collar, occupied, runs = _seam(self.reference, self.strip)
            self.pre_gap_bins = max((end - start for start, end in runs), default=0)
            if not (occupied[self.collar - 12:self.collar + 13].sum() >= 23 and self.pre_gap_bins <= 2):
                raise ValueError('The pre-skill view does not show a connected marker and cap')
        except OBSERVATION_ERRORS + (np.linalg.LinAlgError,) as error:
            self.error = str(error)[:320]

    def collect(self, robo):
        checks = dict.fromkeys(CHECKS, False)
        measurements = dict(error=self.error, before_step=None, after_step=None, initial_gap_m=None,
                            gap_m=None, gap_growth_m=None, body_depth_drift_m=None,
                            barrel_collar_drift_m=None, gap_pixels=None)
        result = {'checks': checks, 'measurements': measurements}
        if self.error is not None:
            return result
        checks.update(initial_observed=True, attached_before=True)
        measurements.update(before_step=self.initial.step, initial_gap_m=self.pre_gap_bins * BIN_M)
        try:
            final = _frame(robo, self.spec)
            measurements['after_step'] = final.step
            if final.step <= self.initial.step:
                raise ValueError('Marker separation requires a later public control tick')
            if (final.rgb.shape != self.initial.rgb.shape
                    or not np.allclose(final.extrinsics, self.initial.extrinsics, rtol=0, atol=1e-6)
                    or not np.allclose(final.intrinsics, self.initial.intrinsics, rtol=0, atol=1e-6)):
                raise ValueError('Marker separation requires unchanged overview calibration')
            checks['fixed_camera'] = True
            observed = _sample(final, self.strip)
            collar, _, runs = _seam(observed, self.strip)
            bins, span, rows, cols, _ = self.strip
            body = (bins < .50 * span)[:, None] & self.reference[2] & observed[2]
            if np.count_nonzero(body) < 45:
                raise ValueError('The barrel is obscured in the before or after overview')
            drift = float(np.quantile(np.abs(observed[0][body] - self.reference[0][body]), .80))
            collar_drift = abs(collar - self.collar) * BIN_M
            measurements.update(body_depth_drift_m=drift, barrel_collar_drift_m=collar_drift)
            checks['barrel_stable'] = max(drift, collar_drift) <= self.spec['body_tolerance_m']
            measurements.update(gap_m=0., gap_growth_m=-self.pre_gap_bins * BIN_M)
            if runs:
                start, end = max(runs, key=lambda run: run[1] - run[0])
                extent = (end - start) * BIN_M
                measurements.update(gap_m=extent, gap_growth_m=extent - self.pre_gap_bins * BIN_M,
                                    gap_pixels=tuple((int(rows[i, 2]), int(cols[i, 2])) for i in (start, end - 1)))
                checks['separate_surfaces_observed'] = True
                checks['clear_gap_measured'] = (extent >= self.spec['min_gap_m']
                                                and measurements['gap_growth_m'] >= self.spec['min_gap_growth_m'])
        except OBSERVATION_ERRORS as error:
            measurements['error'] = str(error)[:320]
        return result
