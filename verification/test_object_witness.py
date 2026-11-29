"""Public RGB-D object witness tests with calibrated synthetic observations."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from EvoReuse.verification.object_witness import ObjectWitness, validate_object_witness


OBJECT = (32, 44)
ANCHOR = (86, 85)
RADIUS = 5


class PublicCamera:
    def __init__(self):
        rng = np.random.default_rng(4)
        self.object_template = rng.integers(5, 200, (11, 11, 3), dtype=np.uint8)
        self.anchor_template = rng.integers(5, 200, (11, 11, 3), dtype=np.uint8)
        self.tick = 0
        self.tcp_x = 0.0
        self.transform = np.eye(4)
        self.set_frame()

    def set_frame(self, object_pixel=OBJECT, anchor_pixel=ANCHOR, extra=None, brightness=0, depth_hole=False):
        self.rgb = np.full((120, 140, 3), 92, dtype=np.uint8)
        self.metric_depth = np.ones(self.rgb.shape[:2], dtype=np.float32)
        for pixel, template in ((object_pixel, self.object_template), (anchor_pixel, self.anchor_template),
                                (extra, self.object_template)):
            if pixel is None:
                continue
            row, col = pixel
            self.rgb[row-RADIUS:row+RADIUS+1, col-RADIUS:col+RADIUS+1] = template + brightness
        if depth_hole:
            self.metric_depth[object_pixel] = 0

    def state(self):
        return SimpleNamespace(step=self.tick, arm=lambda name: SimpleNamespace(tcp_pos=(self.tcp_x, 0, 0)))

    def image(self, camera):
        return self.rgb

    def depth(self, camera):
        return self.metric_depth

    def camera_meta(self, camera):
        return {'intrinsic_matrix': [[1000, 0, 0], [0, 1000, 0], [0, 0, 1]],
                'extrinsic_matrix': self.transform, 'shape': self.rgb.shape}

    def back_project(self, row, col, *, camera):
        depth = float(self.metric_depth[row, col])
        return SimpleNamespace(pixel=(row, col), step=self.tick, depth_m=depth,
                               xyz=(col * depth / 1000, -row * depth / 1000, -depth))


class ObjectWitnessTest(unittest.TestCase):
    def setUp(self):
        self.spec = {'kind': 'relative_object_follow', 'arm': 'left', 'camera': 'overview',
                     'object_pixel': OBJECT, 'anchor_pixel': ANCHOR, 'delta_xyz_m': [0.008, 0, 0],
                     'tolerance_m': .002, 'anchor_tolerance_m': .002, 'follow_tolerance_m': .0015,
                     'patch_radius_px': RADIUS, 'search_radius_px': 24}
        self.camera = PublicCamera()
        self.witness = ObjectWitness(self.camera, self.spec)

    def after(self, *, tcp=0.008, object_pixel=(32, 52), anchor_pixel=ANCHOR, **options):
        self.camera.tick = 5
        self.camera.tcp_x = tcp
        self.camera.set_frame(object_pixel, anchor_pixel, **options)
        result = self.witness.collect(self.camera)
        json.dumps(result, allow_nan=False)
        return result

    def test_real_coordinate_delta_and_separate_anchor(self):
        result = self.after(brightness=12)
        self.assertTrue(all(result['checks'].values()), result)
        self.assertAlmostEqual(result['measurements']['slip_m'], 0)
        self.assertEqual(result['measurements']['object']['after_pixel'], (32, 52))
        self.assertAlmostEqual(result['measurements']['anchor_displacement_m'], 0)

    def test_empty_motion_does_not_become_grasp_evidence(self):
        result = self.after(object_pixel=OBJECT)
        self.assertTrue(result['checks']['tcp_displacement_measured'])
        self.assertTrue(result['checks']['object_observed'])
        self.assertFalse(result['checks']['object_followed_tcp'])
        self.assertFalse(result['checks']['object_displacement_measured'])
        self.assertAlmostEqual(result['measurements']['slip_m'], 0.008)

    def test_projected_search_recovers_motion_outside_initial_window(self):
        self.witness = ObjectWitness(self.camera, {**self.spec, 'delta_xyz_m': [0.036, 0, 0]})
        result = self.after(tcp=0.036, object_pixel=(32, 80))
        self.assertTrue(all(result['checks'].values()), result)
        self.assertEqual(result['measurements']['object']['projected_pixel'], (32, 80))
        self.assertEqual(result['measurements']['object']['after_pixel'], (32, 80))

    def test_projected_search_keeps_original_window_as_ambiguity_check(self):
        self.witness = ObjectWitness(self.camera, {**self.spec, 'delta_xyz_m': [0.036, 0, 0]})
        result = self.after(tcp=0.036, object_pixel=(32, 80), extra=OBJECT)
        self.assertTrue(result['checks']['tcp_displacement_measured'])
        self.assertFalse(result['checks']['object_observed'])
        self.assertIn('ambiguous', result['measurements']['object']['error'])

    def test_projected_search_keeps_absolute_rgb_error_check(self):
        self.witness = ObjectWitness(self.camera, {**self.spec, 'delta_xyz_m': [0.036, 0, 0]})
        result = self.after(tcp=0.036, object_pixel=(32, 80), brightness=30)
        self.assertFalse(result['checks']['object_observed'])
        self.assertIn('appearance changed', result['measurements']['object']['error'])

    def test_projected_search_measures_pixel_without_forcing_expected_displacement(self):
        self.witness = ObjectWitness(self.camera, {**self.spec, 'delta_xyz_m': [0.036, 0, 0]})
        result = self.after(tcp=0.036, object_pixel=(32, 77))
        self.assertTrue(result['checks']['object_observed'])
        self.assertFalse(result['checks']['object_displacement_measured'])
        self.assertFalse(result['checks']['object_followed_tcp'])
        self.assertEqual(result['measurements']['object']['after_pixel'], (32, 77))

    def test_moving_anchor_is_an_independent_failure(self):
        result = self.after(anchor_pixel=(86, 90))
        self.assertTrue(result['checks']['object_followed_tcp'])
        self.assertTrue(result['checks']['anchor_observed'])
        self.assertFalse(result['checks']['anchor_stable'])
        self.assertAlmostEqual(result['measurements']['anchor_displacement_m'], 0.005)

    def test_occlusion_ambiguity_and_invalid_depth_decline_observation(self):
        for options in ({'object_pixel': None}, {'extra': (45, 66)}, {'depth_hole': True}):
            with self.subTest(options=options):
                result = self.after(**options)
                self.assertTrue(result['checks']['anchor_stable'])
                self.assertFalse(result['checks']['object_observed'])
                self.assertFalse(result['checks']['object_followed_tcp'])
                self.assertIsNone(result['measurements']['slip_m'])
                self.assertTrue(result['measurements']['object']['error'])

    def test_same_tick_and_camera_pose_changes_fail(self):
        result = self.witness.collect(self.camera)
        self.assertFalse(result['checks']['object_observed'])
        self.assertIn('later control tick', result['measurements']['error'])
        self.camera.transform[0, 3] = 0.01
        result = self.after()
        self.assertFalse(result['checks']['fixed_camera'])
        self.assertIn('camera calibration and pose', result['measurements']['error'])

    def test_invalid_reference_and_unusable_specification(self):
        self.camera.metric_depth[OBJECT] = 0
        witness = ObjectWitness(self.camera, self.spec)
        self.assertFalse(witness.collect(self.camera)['checks']['initial_observed'])
        with self.assertRaises(ValueError):
            validate_object_witness({**self.spec, 'anchor_pixel': OBJECT})
        with self.assertRaises(ValueError):
            validate_object_witness({**self.spec, 'anchor_tolerance_m': .03})


if __name__ == '__main__':
    unittest.main()
