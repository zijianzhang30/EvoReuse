"""Check phase ordering and physical decision gates for the extraction witness."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from EvoReuse.experiments.marker_extract_witness import MarkerExtractWitness


class Observation:
    def __init__(self, tick, *, left_x=.104, right_x=0., left_open=.24):
        self.tick = tick
        self.arms = {'left': SimpleNamespace(tcp_pos=(left_x, 0., -1.), gripper=left_open),
                     'right': SimpleNamespace(tcp_pos=(right_x, 0., -1.), gripper=.23)}

    def state(self):
        return SimpleNamespace(step=self.tick, arm=self.arms.__getitem__)


def _frame(tick):
    return SimpleNamespace(step=tick, rgb=np.empty((20, 30, 3)), intrinsics=np.eye(3), extrinsics=np.eye(4))


class MarkerExtractWitnessTest(unittest.TestCase):
    def setUp(self):
        self.witness = MarkerExtractWitness(Observation(10, left_x=.340, left_open=.33))
        self.release = Mock(error=None, initial=_frame(12), strip=(np.array([.064]), .104), collar=0)
        self.release.collect.return_value = {'checks': {'clear_gap_measured': True}, 'measurements': {'error': None}}

    def _close(self):
        self.assertTrue(self.witness.observe_preclose(Observation(11, left_open=.46)))
        with patch('EvoReuse.experiments.marker_extract_witness.MarkerReleaseWitness', return_value=self.release):
            with patch('EvoReuse.experiments.marker_extract_witness._reference_patches', return_value=[object()]):
                self.assertTrue(self.witness.observe_close(Observation(12)))

    def _end(self, tracks, *, right_x=0.):
        with patch('EvoReuse.experiments.marker_extract_witness._frame', return_value=_frame(13)):
            with patch('EvoReuse.experiments.marker_extract_witness._track', return_value=tracks):
                return self.witness.collect(Observation(13, left_x=.124, right_x=right_x))

    def test_fresh_closure_and_independent_cap_track(self):
        self._close()
        result = self._end([{'delta_xyz_m': [.020, 0., 0.]}])
        self.assertEqual(result['status'], 'verified')
        self.assertTrue(all(result['checks'].values()))
        json.dumps(result, allow_nan=False)

    def test_differentiate_missing_track_from_observed_hold_failure(self):
        self._close()
        missing = self._end([{'delta_xyz_m': None}])
        self.assertEqual(missing['status'], 'unobservable')
        stationary = self._end([{'delta_xyz_m': [0., 0., 0.]}])
        self.assertEqual(stationary['status'], 'not_verified')
        self.assertFalse(stationary['checks']['cap_follows_left_tcp'])
        drifted = self._end([{'delta_xyz_m': [.020, 0., 0.]}], right_x=.010)
        self.assertEqual(drifted['status'], 'not_verified')
        self.assertFalse(drifted['checks']['right_hold_retained'])

    def test_preclose_opening_and_release_evidence_are_required(self):
        self.assertFalse(self.witness.observe_close(Observation(12)))
        self.assertEqual(self.witness.collect(Observation(13))['status'], 'not_observed')
        self._close()
        self.release.collect.return_value['checks']['clear_gap_measured'] = False
        result = self._end([{'delta_xyz_m': [.020, 0., 0.]}])
        self.assertEqual(result['status'], 'not_verified')
        self.assertFalse(result['checks']['stock_release_verified'])


if __name__ == '__main__':
    unittest.main()
