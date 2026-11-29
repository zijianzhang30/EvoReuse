"""Tests for the independent marker gap witness using public observations."""

import unittest
from types import SimpleNamespace

import numpy as np

from EvoReuse.verification.marker_witness import MarkerReleaseWitness


SPEC = {'kind': 'marker_cap_separation', 'camera': 'overview', 'arm': 'left', 'brace_arm': 'right',
        'min_gap_m': .010, 'min_gap_growth_m': .008, 'body_tolerance_m': .004}


class Observation:
    def __init__(self, tick, *, gap=False, cap=True, missing=False, drift=0.):
        self.tick = tick
        self.depth_m = np.full((240, 320), 1.40, dtype=np.float32)
        self.rgb = np.full((240, 320, 3), 115, dtype=np.uint8)
        self.depth_m[115:126, 110:230] = .990
        self.rgb[115:126, 110:230] = 65
        self.rgb[115:126, 158:171] = 170
        self.depth_m[115:126, 110:150] += drift
        if gap:
            end = 201 if cap else 230
            self.depth_m[115:126, 183:end] = np.nan if missing else 1.40
            self.rgb[115:126, 183:end] = 115

    def state(self):
        # Endpoints deliberately retain identical TCPs. The public images
        # must furnish the physical outcome independently.
        return SimpleNamespace(step=self.tick, arm=lambda name: SimpleNamespace(
            tcp_pos=(.104 if name == 'left' else 0., 0., -1.)))

    def image(self, camera):
        return self.rgb

    def depth(self, camera):
        return self.depth_m

    def camera_meta(self, camera):
        return {'shape': self.rgb.shape, 'extrinsic_matrix': np.eye(4),
                'intrinsic_matrix': [[1000, 0, 100], [0, 1000, 120], [0, 0, 1]]}


class MarkerReleaseWitnessTest(unittest.TestCase):
    def setUp(self):
        self.witness = MarkerReleaseWitness(Observation(10), SPEC)

    def test_later_public_gap_with_two_visible_surfaces(self):
        result = self.witness.collect(Observation(13, gap=True))
        self.assertTrue(all(result['checks'].values()), result)
        self.assertGreater(result['measurements']['gap_m'], .015)

    def test_missing_or_unbracketed_depth_is_not_a_gap(self):
        for options in ({}, {'gap': True, 'missing': True}, {'gap': True, 'cap': False}):
            with self.subTest(options=options):
                result = self.witness.collect(Observation(13, **options))
                self.assertFalse(result['checks']['clear_gap_measured'], result)

    def test_barrel_drift_does_not_pass_with_visible_gap(self):
        result = self.witness.collect(Observation(13, gap=True, drift=.008))
        self.assertTrue(result['checks']['clear_gap_measured'], result)
        self.assertFalse(result['checks']['barrel_stable'], result)

    def test_already_open_marker_is_not_an_attached_start(self):
        witness = MarkerReleaseWitness(Observation(10, gap=True), SPEC)
        result = witness.collect(Observation(13, gap=True))
        self.assertFalse(result['checks']['initial_observed'], result)


if __name__ == '__main__':
    unittest.main()
