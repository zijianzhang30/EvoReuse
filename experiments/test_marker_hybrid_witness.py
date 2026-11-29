"""Exercise the hybrid-only proof budget and evidence states."""

import json
import unittest
from unittest.mock import patch

from EvoReuse.experiments.marker_hybrid_witness import MarkerHybridWitness
from EvoReuse.experiments.test_marker_extract_witness import Observation
from EvoReuse.verification.grasp_stage_witness import _public_state


class ArchiveGrasp:
    """Substitute the supplied motion measurements for live RGB-D tracking."""

    def __init__(self, robo):
        self.start = _public_state(robo)
        self.start_error = self.close_error = None
        self.cap_observed = True
        self.cap_retained = True
        self.no_removal = True

    def observe_close(self, robo):
        self.closed = _public_state(robo)
        return True

    def collect(self, robo):
        tick, arms = _public_state(robo)
        delta = arms['left'][0] - self.closed[1]['left'][0]
        return {'checks': {'bounded_axial_left_probe': True, 'no_observed_cap_removal': self.no_removal,
                           'cap_follows_left_tcp': self.cap_retained},
                'measurements': {'after_tick': tick, 'error': None, 'left_probe_xyz_m': delta.tolist(),
                                 'left_axial_probe_m': float(delta[0]), 'barrel_depth_drift_m': 0.,
                                 'cap_tracks': [{'delta_xyz_m': delta.tolist() if self.cap_observed else None}]}}


class MarkerHybridWitnessTest(unittest.TestCase):
    def setUp(self):
        with patch('EvoReuse.experiments.marker_hybrid_witness.GraspStageWitness', new=ArchiveGrasp):
            self.witness = MarkerHybridWitness(Observation(10, left_x=.350, left_open=.33))

    def _close(self):
        self.assertTrue(self.witness.observe_preclose(Observation(11, left_open=.45)))
        self.assertTrue(self.witness.observe_close(Observation(12)))

    def test_only_short_outward_axial_proof_can_pass(self):
        self._close()
        result = self.witness.collect(Observation(13, left_x=.112))
        self.assertTrue(result['checks']['actual_5_to_12_mm_axial_probe'])
        self.assertEqual(result['status'], 'verified')
        json.dumps(result, allow_nan=False)
        for end in (.103, .108, .117):
            with self.subTest(displacement=end - .104):
                result = self.witness.collect(Observation(13, left_x=end))
                self.assertFalse(result['checks']['actual_5_to_12_mm_axial_probe'])
                self.assertEqual(result['status'], 'not_verified')

    def test_incomplete_and_unknown_are_distinct_from_measured_failure(self):
        self.assertEqual(self.witness.collect(Observation(13))['status'], 'not_observed')
        self._close()
        self.assertEqual(self.witness.collect(Observation(12))['status'], 'not_verified')
        self.witness.grasp.cap_observed = False
        self.assertEqual(self.witness.collect(Observation(13, left_x=.112))['status'], 'unobservable')
        self.witness.grasp.cap_observed = True
        self.witness.grasp.cap_retained = False
        self.assertEqual(self.witness.collect(Observation(13, left_x=.112))['status'], 'not_verified')

    def test_retained_holder_and_no_cap_release_remain_required(self):
        self._close()
        self.assertEqual(self.witness.collect(Observation(13, left_x=.112, right_x=.007))['status'], 'not_verified')
        self.witness.grasp.no_removal = False
        self.assertEqual(self.witness.collect(Observation(13, left_x=.112))['status'], 'not_verified')


if __name__ == '__main__':
    unittest.main()
