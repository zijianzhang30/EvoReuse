"""Qualify the L2-01 hybrid grasp by a short, public axial proof motion."""

import numpy as np

from EvoReuse.experiments.marker_extract_witness import (
    MIN_CLOSURE_CHANGE, MIN_PRE_CLOSE_OPENING, READ_ERRORS, _retained,
)
from EvoReuse.verification.grasp_stage_witness import (
    MAX_BRACE_DRIFT_M, MIN_PROBE_M, GraspStageWitness, _in_hold_range, _public_state,
)


MAX_HYBRID_PROBE_M = .012


class MarkerHybridWitness:
    """Require a fresh receiver closure and hold both capped components.

    Take public checkpoints immediately before and after the left close, then
    measure cap and barrel response to the short proof at the endpoint. The
    witness has no control actions and does not read the task scorer.
    """

    def __init__(self, robo):
        self.grasp = GraspStageWitness(robo)
        self.preclose = None
        self.closed = None
        self.preclose_open = False
        self.fresh_closure = False
        self.error = None

    def observe_preclose(self, robo):
        self.preclose = self.closed = None
        self.preclose_open = self.fresh_closure = False
        self.error = None
        if self.grasp.start is None:
            return False
        try:
            self.preclose = _public_state(robo)
            tick, arms = self.preclose
            self.preclose_open = (tick > self.grasp.start[0]
                                  and arms['left'][1] >= MIN_PRE_CLOSE_OPENING)
        except READ_ERRORS as error:
            self.error = str(error)[:320]
        return self.preclose_open

    def observe_close(self, robo):
        if not self.preclose_open or self.closed is not None:
            return False
        try:
            self.closed = _public_state(robo)
            tick, arms = self.closed
            self.fresh_closure = (tick > self.preclose[0]
                                  and _in_hold_range(arms['left'][1])
                                  and self.preclose[1]['left'][1] - arms['left'][1] >= MIN_CLOSURE_CHANGE)
            if not self.fresh_closure:
                return False
            if not self.grasp.observe_close(robo):
                self.error = self.grasp.close_error
                return False
            if self.grasp.closed[0] != tick:
                self.error = 'Jaw and RGB-D checkpoints have different closure ticks'
                return False
        except READ_ERRORS as error:
            self.error = str(error)[:320]
            return False
        return True

    def collect(self, robo):
        # Never reuse an older RGB-D checkpoint after an unpaired new closure.
        if self.fresh_closure and self.error is None:
            physical = self.grasp.collect(robo)
        else:
            physical = {'checks': {}, 'measurements': {}}
        checks, measurements = physical['checks'], physical['measurements']
        checks.update(parked_start=self.grasp.start_error is None, open_before_close=self.preclose_open,
                      fresh_obstructed_closure=self.fresh_closure,
                      holder_retained_from_start=False, actual_5_to_12_mm_axial_probe=False)
        measurements['error'] = self.error or measurements.get('error')
        for label, state in (('preclose', self.preclose), ('matched_close', self.closed)):
            if state is not None:
                measurements[f'{label}_tick'] = state[0]
                measurements[f'{label}_openings'] = {side: arm[1] for side, arm in state[1].items()}
        result = {'status': 'not_observed', 'checks': checks, 'measurements': measurements}
        if self.grasp.start is None or measurements['error']:
            result['status'] = 'unobservable'
        elif not checks['parked_start'] or (self.preclose is not None and not self.preclose_open):
            result['status'] = 'not_verified'
        if not self.fresh_closure:
            if self.closed is not None:
                result['status'] = 'not_verified'
            return result
        after_tick = measurements.get('after_tick')
        if after_tick is None:
            result['status'] = 'unobservable'
            return result
        if after_tick <= self.closed[0]:
            result['status'] = 'not_verified'
            return result

        try:
            end_tick, arms = _public_state(robo)
            if end_tick != measurements['after_tick']:
                raise ValueError('Endpoint jaw and RGB-D checkpoints have different control ticks')
            initial = self.grasp.start[1]['right']
            right_holds = (self.preclose[1]['right'], self.closed[1]['right'], arms['right'])
            right_drift = max(float(np.linalg.norm(arm[0] - initial[0])) for arm in right_holds)
            measurements['max_right_tcp_drift_from_start_m'] = right_drift
            checks['holder_retained_from_start'] = (right_drift <= MAX_BRACE_DRIFT_M
                                                    and all(_retained(initial, arm) for arm in right_holds))
            probe = measurements.get('left_probe_xyz_m')
            axial = measurements.get('left_axial_probe_m')
            if probe is not None and axial is not None:
                distance = float(np.linalg.norm(probe))
                measurements['measured_proof_motion_m'] = distance
                checks['actual_5_to_12_mm_axial_probe'] = (checks['bounded_axial_left_probe']
                                                        and axial >= MIN_PROBE_M and distance <= MAX_HYBRID_PROBE_M)

            # A tracked unmoving cap and a missing cap track have different meanings.
            result['status'] = 'not_verified'
            if (measurements['error'] or measurements.get('barrel_depth_drift_m') is None
                    or not any(track['delta_xyz_m'] is not None for track in measurements.get('cap_tracks', []))):
                result['status'] = 'unobservable'
            elif all(checks.values()):
                result['status'] = 'verified'
        except READ_ERRORS as error:
            measurements['error'] = str(error)[:320]
            result['status'] = 'unobservable'
        return result
