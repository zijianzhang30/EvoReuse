"""Independent L2-01 grasp evidence from public RGB-D and measured robot state.

The witness observes a bounded proof motion. It does not command the robot,
read contact forces or the benchmark assessor, or score full cap removal.
"""

from math import isfinite

import numpy as np

from .marker_witness import BIN_M, _sample, _seam, _strip
from .object_witness import (
    DEFAULTS, OBSERVATION_ERRORS, _frame, _measure, _projected_pixel, _register,
)
from .witness import xyz_vector


MIN_PROBE_M = .005
MAX_PROBE_M = .018
MIN_CAP_ADVANCE_M = .004
MAX_CAP_RESIDUAL_M = .0035
MAX_BRACE_DRIFT_M = .004
MAX_OBSERVED_GAP_M = .008
GRIP_MIN, GRIP_MAX = .12, .39

_CAMERA = {'camera': 'overview', 'arm': 'left'}
_TRACKER = {**DEFAULTS, **_CAMERA, 'patch_radius_px': 7, 'search_radius_px': 22}
_CHECKS = ('parked_start', 'fresh_left_closure', 'both_jaws_retained', 'fixed_overview',
           'bounded_axial_left_probe', 'right_tcp_retained', 'barrel_retained',
           'cap_follows_left_tcp', 'no_observed_cap_removal')


def _public_state(robo):
    state = robo.state()
    arms = {}
    for side in ('right', 'left'):
        arm = state.arm(side)
        opening = float(arm.gripper)
        if not isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Public jaw opening is unavailable')
        arms[side] = (np.asarray(xyz_vector(arm.tcp_pos)), opening)
    return state.step, arms


def _in_hold_range(opening):
    return GRIP_MIN <= opening <= GRIP_MAX


def _marker(sample, strip):
    collar, occupied, gaps = _seam(sample, strip)
    gap = max((end - start for start, end in gaps), default=0) * BIN_M
    return collar, occupied, float(gap)


def _reference_patches(robo, frame, strip, low, high):
    """Register several distinct textured surfaces in one axial marker segment."""
    bins, _, rows, cols, _ = strip
    _, _, near, _ = _sample(frame, strip)
    radius = _TRACKER['patch_radius_px']
    candidates = {}
    for index in np.flatnonzero((bins >= low) & (bins <= high)):
        for rail in range(rows.shape[1]):
            row, col = int(rows[index, rail]), int(cols[index, rail])
            if (not near[index, rail] or row < radius or col < radius
                    or row + radius >= frame.rgb.shape[0] or col + radius >= frame.rgb.shape[1]):
                continue
            patch = frame.rgb[row-radius:row+radius+1, col-radius:col+radius+1]
            if float(np.median(patch)) >= 155:
                continue
            texture = float(np.std(patch, axis=(0, 1)).max())
            if texture >= 8:
                candidates[(row, col)] = texture

    references = []
    for pixel in sorted(candidates, key=lambda point: (-candidates[point], point))[:40]:
        if any(max(abs(a - b) for a, b in zip(pixel, patch.pixel)) < 6 for patch in references):
            continue
        try:
            references.append(_register(robo, frame, pixel, _TRACKER))
        except OBSERVATION_ERRORS:
            continue
        if len(references) == 4:
            break
    if not references:
        raise ValueError('No unique RGB-D landmark remains visible in one marker segment')
    return references


def _track(robo, frame, patches, predicted):
    return [_measure(robo, frame, patch, _TRACKER,
                     projected=_projected_pixel(frame, patch, predicted, _TRACKER['patch_radius_px']))
            for patch in patches]


def _observed_displacements(records):
    return [np.asarray(record['delta_xyz_m']) for record in records if record['delta_xyz_m'] is not None]


class GraspStageWitness:
    """Check a fresh left closure followed by visible cap co-motion.

    Call ``observe_close`` immediately after each completed left close, on the
    policy thread between native actions. A later close replaces earlier
    evidence, so a regrasp needs its own proof. The fixture separately attests
    the right arm's initial body hold.
    """

    def __init__(self, robo):
        self.start = None
        self.closed = None
        self.start_error = None
        self.close_error = 'No completed left closure was observed'
        try:
            self.start = _public_state(robo)
            _, arms = self.start
            right, left = arms['right'], arms['left']
            if (not _in_hold_range(right[1]) or left[1] < .28
                    or np.linalg.norm(left[0]-right[0]) < .16):
                raise ValueError('Expected a right body hold and a parked, open left arm')
        except OBSERVATION_ERRORS as error:
            self.start_error = str(error)[:320]

    def observe_close(self, robo):
        self.closed = None
        if self.start_error is not None:
            self.close_error = self.start_error
            return False
        try:
            tick, arms = _public_state(robo)
            right, left = arms['right'], arms['left']
            if (tick <= self.start[0] or not all(_in_hold_range(arm[1]) for arm in arms.values())
                    or self.start[1]['left'][1]-left[1] < .045):
                raise ValueError('No fresh left closure with both jaws in the holding range')
            frame = _frame(robo, _CAMERA)
            if frame.step != tick:
                raise ValueError('The closed-jaw RGB-D frame is not the closure checkpoint')
            strip = _strip(frame, right[0], left[0])
            sample = _sample(frame, strip)
            collar, occupied, gap = _marker(sample, strip)
            if gap >= .003 or occupied[collar-12:collar+13].sum() < 23:
                raise ValueError('The public closure view does not show a connected marker and cap')
            seam_m = strip[0][collar]
            barrel = _reference_patches(robo, frame, strip, max(.020, seam_m-.040), seam_m-.009)
            cap = _reference_patches(robo, frame, strip, seam_m+.010, min(strip[1]+.012, seam_m+.060))
            if robo.state().step != tick:
                raise ValueError('The control tick changed while registering the closed-jaw evidence')
            self.closed = (tick, arms, frame, strip, sample, collar, barrel, cap)
            self.close_error = None
            return True
        except OBSERVATION_ERRORS + (np.linalg.LinAlgError,) as error:
            self.close_error = str(error)[:320]
            return False

    def collect(self, robo):
        checks = dict.fromkeys(_CHECKS, False)
        checks['parked_start'] = self.start_error is None
        measurements = {'error': self.start_error or self.close_error, 'start_tick': None,
                        'close_tick': None, 'after_tick': None, 'bracketed_gap_m': None,
                        'left_probe_xyz_m': None, 'left_axial_probe_m': None,
                        'right_tcp_drift_m': None, 'barrel_depth_drift_m': None,
                        'barrel_collar_drift_m': None, 'barrel_visible_samples': None,
                        'barrel_tracks': [], 'cap_tracks': []}
        result = {'checks': checks, 'measurements': measurements}
        if self.start is not None:
            measurements['start_tick'] = self.start[0]
            measurements['start_openings'] = {side: arm[1] for side, arm in self.start[1].items()}
        if self.closed is None:
            return result

        tick, before, initial, strip, initial_sample, initial_collar, barrel, cap = self.closed
        checks['fresh_left_closure'] = True
        measurements.update(close_tick=tick, close_openings={side: arm[1] for side, arm in before.items()})
        try:
            end_tick, after = _public_state(robo)
            measurements.update(after_tick=end_tick, final_openings={side: arm[1] for side, arm in after.items()})
            if end_tick <= tick:
                raise ValueError('The proof requires a later public control tick')
            final = _frame(robo, _CAMERA)
            if (final.step != end_tick or final.rgb.shape != initial.rgb.shape
                    or not np.allclose(final.intrinsics, initial.intrinsics, rtol=0, atol=1e-6)
                    or not np.allclose(final.extrinsics, initial.extrinsics, rtol=0, atol=1e-6)):
                raise ValueError('Proof RGB-D must use the same fixed overview calibration')
            checks['fixed_overview'] = True
            checks['both_jaws_retained'] = all(_in_hold_range(after[side][1])
                                               and abs(after[side][1]-before[side][1]) <= .035 for side in after)

            left_delta = after['left'][0] - before['left'][0]
            right_drift = float(np.linalg.norm(after['right'][0] - before['right'][0]))
            axis = (before['left'][0] - before['right'][0]) / strip[1]
            axial = float(left_delta @ axis)
            distance = float(np.linalg.norm(left_delta))
            measurements.update(left_probe_xyz_m=left_delta.tolist(), left_axial_probe_m=axial,
                                right_tcp_drift_m=right_drift)
            checks['bounded_axial_left_probe'] = MIN_PROBE_M <= distance <= MAX_PROBE_M and axial >= .85 * distance
            checks['right_tcp_retained'] = right_drift <= MAX_BRACE_DRIFT_M

            final_sample = _sample(final, strip)
            collar, _, gap = _marker(final_sample, strip)
            measurements['bracketed_gap_m'] = gap
            checks['no_observed_cap_removal'] = gap < MAX_OBSERVED_GAP_M
            barrel_tracks = _track(robo, final, barrel, np.zeros(3))
            cap_tracks = _track(robo, final, cap, left_delta)
            measurements.update(barrel_tracks=barrel_tracks, cap_tracks=cap_tracks)
            if robo.state().step != end_tick:
                raise ValueError('The control tick changed while reading the proof evidence')
            barrel_delta = _observed_displacements(barrel_tracks)
            cap_delta = _observed_displacements(cap_tracks)
            bins, span, *_ = strip
            initial_depth, _, initial_near, _ = initial_sample
            final_depth, _, final_near, _ = final_sample
            visible_barrel = (bins < .50 * span)[:, None] & initial_near & final_near
            support = int(np.count_nonzero(visible_barrel))
            collar_drift = abs(collar - initial_collar) * BIN_M
            measurements.update(barrel_visible_samples=support, barrel_collar_drift_m=collar_drift)
            if support >= 45:
                depth_drift = float(np.quantile(np.abs(final_depth[visible_barrel]-initial_depth[visible_barrel]), .80))
                measurements['barrel_depth_drift_m'] = depth_drift
                checks['barrel_retained'] = max(depth_drift, collar_drift) <= MAX_BRACE_DRIFT_M and all(
                    float(np.linalg.norm(delta)) <= MAX_BRACE_DRIFT_M for delta in barrel_delta)
            checks['cap_follows_left_tcp'] = bool(cap_delta) and all(
                float(delta @ axis) >= MIN_CAP_ADVANCE_M
                and float(np.linalg.norm(delta-left_delta)) <= MAX_CAP_RESIDUAL_M for delta in cap_delta)
        except OBSERVATION_ERRORS + (np.linalg.LinAlgError,) as error:
            measurements['error'] = str(error)[:320]
        return result
