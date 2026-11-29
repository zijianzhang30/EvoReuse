"""Attest cap acquisition and extraction from public P01 observations."""

import numpy as np

from EvoReuse.runtime.acquisition_dev import RELEASE_SPEC
from EvoReuse.verification.grasp_stage_witness import (
    MAX_BRACE_DRIFT_M, _in_hold_range, _observed_displacements, _public_state,
    _reference_patches, _track,
)
from EvoReuse.verification.marker_witness import MarkerReleaseWitness
from EvoReuse.verification.object_witness import OBSERVATION_ERRORS, _frame


MIN_CAP_TRAVEL_M = .013  # Registered physical goal of the extraction candidate.
MAX_CAP_TRANSVERSE_M = .008
MAX_CAP_TRACK_RESIDUAL_M = .008
MAX_JAW_CHANGE = .035
MIN_CLOSURE_CHANGE = .045
MIN_PRE_CLOSE_OPENING = .38
MIN_PARKED_DISTANCE_M = .16
CHECKS = ('parked_start', 'open_before_close', 'fresh_obstructed_left_close',
          'right_hold_retained', 'left_hold_retained', 'cap_follows_left_tcp',
          'stock_release_verified')
READ_ERRORS = OBSERVATION_ERRORS + (IndexError, np.linalg.LinAlgError)


def _retained(first, later):
    return (_in_hold_range(first[1]) and _in_hold_range(later[1])
            and abs(first[1] - later[1]) <= MAX_JAW_CHANGE)


class MarkerExtractWitness:
    """Measure a new, obstructed left closure and the subsequent visible release.

    Observe immediately before and after the left close on the policy thread.
    The class reads public state and RGB-D. It issues no control commands.
    """

    def __init__(self, robo):
        self.start = None
        self.parked = False
        self.preclose = None
        self.preclose_open = False
        self.closed = None
        self.fresh_close = False
        self.release = None
        self.cap_patches = ()
        self.error = None
        try:
            self.start = _public_state(robo)
            _, arms = self.start
            left, right = arms['left'], arms['right']
            self.parked = bool(_in_hold_range(right[1]) and left[1] >= .28
                               and np.linalg.norm(left[0] - right[0]) >= MIN_PARKED_DISTANCE_M)
        except READ_ERRORS as error:
            self.error = str(error)[:320]

    def observe_preclose(self, robo):
        """Capture the measured jaw opening immediately before this close."""
        self.preclose = self.closed = None
        self.preclose_open = self.fresh_close = False
        self.release = None
        self.cap_patches = ()
        if self.start is None:
            return False
        self.error = None
        try:
            self.preclose = _public_state(robo)
            tick, arms = self.preclose
            self.preclose_open = tick > self.start[0] and arms['left'][1] >= MIN_PRE_CLOSE_OPENING
        except READ_ERRORS as error:
            self.error = str(error)[:320]
        return self.preclose_open

    def observe_close(self, robo):
        """Register the attached cap after the matching successful close."""
        if not self.preclose_open or self.closed is not None:
            return False
        try:
            self.closed = _public_state(robo)
            tick, arms = self.closed
            self.fresh_close = (tick > self.preclose[0] and _in_hold_range(arms['left'][1])
                                and self.preclose[1]['left'][1] - arms['left'][1] >= MIN_CLOSURE_CHANGE
                                and _in_hold_range(arms['right'][1]))
            if not self.fresh_close:
                return False
            self.release = MarkerReleaseWitness(robo, RELEASE_SPEC)
            if self.release.error:
                self.error = self.release.error
                return False
            if self.release.initial.step != tick:
                raise ValueError('Attached cap RGB-D did not match the closure tick')
            strip = self.release.strip
            seam = strip[0][self.release.collar]
            self.cap_patches = _reference_patches(
                robo, self.release.initial, strip, seam + .010, min(strip[1] + .012, seam + .060))
            if robo.state().step != tick:
                raise ValueError('Public control tick changed during cap registration')
        except READ_ERRORS as error:
            self.cap_patches = ()
            self.error = str(error)[:320]
            return False
        return True

    def collect(self, robo):
        """Return physical checks, measurements, and whether evidence was observable."""
        checks = dict.fromkeys(CHECKS, False)
        checks.update(parked_start=self.parked, open_before_close=self.preclose_open,
                      fresh_obstructed_left_close=self.fresh_close)
        measurements = {'error': self.error, 'cap_tracks': [], 'release': None}
        for label, state in (('start', self.start), ('preclose', self.preclose), ('close', self.closed)):
            if state is not None:
                measurements[f'{label}_tick'] = state[0]
                measurements[f'{label}_openings'] = {side: arm[1] for side, arm in state[1].items()}
        result = {'status': 'not_observed', 'checks': checks, 'measurements': measurements}
        if self.closed is None or not self.fresh_close:
            if self.error:
                result['status'] = 'unobservable'
            elif self.closed is not None or (self.preclose is not None and not self.preclose_open):
                result['status'] = 'not_verified'
            return result

        result['status'] = 'unobservable'
        try:
            end_tick, end = _public_state(robo)
            measurements.update(after_tick=end_tick, final_openings={side: arm[1] for side, arm in end.items()})
            before = self.closed[1]
            start_right = self.start[1]['right']
            holds = [self.preclose[1]['right'], before['right'], end['right']]
            right_drift = max(float(np.linalg.norm(arm[0] - start_right[0])) for arm in holds)
            measurements['max_right_tcp_drift_m'] = right_drift
            checks['right_hold_retained'] = (right_drift <= MAX_BRACE_DRIFT_M
                                              and all(_retained(start_right, arm) for arm in holds))
            checks['left_hold_retained'] = _retained(before['left'], end['left'])
            if end_tick <= self.closed[0]:
                result['status'] = 'not_verified'
                return result
            if self.release is None or self.release.error:
                return result

            release = self.release.collect(robo)
            measurements['release'] = release
            checks['stock_release_verified'] = all(release['checks'].values())
            frame = _frame(robo, RELEASE_SPEC)
            initial = self.release.initial
            if (frame.step != end_tick or frame.rgb.shape != initial.rgb.shape
                    or not np.allclose(frame.intrinsics, initial.intrinsics, rtol=0, atol=1e-6)
                    or not np.allclose(frame.extrinsics, initial.extrinsics, rtol=0, atol=1e-6)):
                raise ValueError('Extraction endpoints require synchronized fixed-camera calibration')

            left_delta = end['left'][0] - before['left'][0]
            measurements['left_tcp_delta_m'] = left_delta.tolist()
            measurements['cap_tracks'] = _track(robo, frame, self.cap_patches, left_delta)
            if robo.state().step != end_tick:
                raise ValueError('Public control tick changed during endpoint tracking')
            observed = _observed_displacements(measurements['cap_tracks'])
            if not observed:
                measurements['error'] = measurements['error'] or 'No unique public cap patch at the endpoint'
                return result
            axis = (before['left'][0] - before['right'][0]) / self.release.strip[1]
            measures = [(float(delta @ axis), float(np.linalg.norm(delta - (delta @ axis) * axis)),
                         float(np.linalg.norm(delta - left_delta))) for delta in observed]
            measurements['cap_advance_transverse_and_follow_residual_m'] = measures
            checks['cap_follows_left_tcp'] = all(advance >= MIN_CAP_TRAVEL_M and transverse <= MAX_CAP_TRANSVERSE_M
                                                  and residual <= MAX_CAP_TRACK_RESIDUAL_M
                                                  for advance, transverse, residual in measures)
            error = release['measurements'].get('error')
            if error:
                measurements['error'] = error
                return result
            result['status'] = 'verified' if all(checks.values()) else 'not_verified'
        except READ_ERRORS as error:
            measurements['error'] = str(error)[:320]
        return result
