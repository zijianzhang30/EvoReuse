"""Regression checks for split leakage and independent verification."""

from copy import deepcopy
from contextlib import contextmanager
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from EvoReuse.adapters.mock import MockAdapter
from EvoReuse.skills.library import Library
from EvoReuse.verification.runner import verify_candidate
from EvoReuse.verification.smoke import run_smoke
from EvoReuse.verification.split import digest_file, load_split
from EvoReuse.verification.witness import relative_tcp_witness


class VerificationTest(unittest.TestCase):
    def test_tcp_witness_measures_orientation_and_motion_bounds(self):
        start = {'left': (0, 0, 0), 'right': (0, 1, 0)}
        end = {'left': (0, 0, 0), 'right': (0, 1, 0.02)}
        action = {'tool': 'move_to', 'arm': 'right', 'status': 'completed', 'target_xyz': end['right']}
        spec = {'kind': 'relative_tcp_delta', 'arm': 'right', 'delta_xyz_m': [0, 0, 0.02],
                'tolerance_m': 0.001, 'max_actions': 2, 'orientation_tolerance_deg': 1.0,
                'motion_bound_m': 0.02}
        original = {'right': (1, 0, 0, 0)}
        witness = relative_tcp_witness(start, end, [action], spec, orientations_before=original,
                                       orientations_after={'right': (-1, 0, 0, 0)})
        self.assertTrue(all(witness['checks'].values()))
        bad_waypoint = {**action, 'target_xyz': (0, 1, 0.021)}
        angle = math.radians(2) / 2
        witness = relative_tcp_witness(start, end, [bad_waypoint, action], spec, orientations_before=original,
                                       orientations_after={'right': (math.cos(angle), 0, 0, math.sin(angle))})
        self.assertFalse(witness['checks']['orientation_measured'])
        self.assertFalse(witness['checks']['targets_within_envelope'])
        self.assertTrue(witness['checks']['target_measured'])

    def test_mock_execution_and_verification_differ(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / 'smoke'
            summary = run_smoke(root)
            self.assertEqual(summary['positive_cases'], 2)
            self.assertEqual(summary['false_claims_caught'], 2)
            report = json.loads((root / 'passing' / 'verification.json').read_text())
            self.assertEqual(report['split_sha256'], digest_file(root / 'split.json'))
            self.assertFalse(report['promotable'])
            for row in report['outcomes']:
                self.assertEqual(row['trace_sha256'], digest_file(root / 'passing' / row['trace']))

    def test_cross_partition_scene_and_citation_hash_mismatch_are_refused(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / 'smoke'
            run_smoke(root)
            split = json.loads((root / 'split.json').read_text())
            mismatch = deepcopy(split)
            mismatch['heldout'][0]['initial_scene_sha256'] = mismatch['dev'][0]['initial_scene_sha256']
            malformed = root / 'overlapping_split.json'
            malformed.write_text(json.dumps(mismatch))
            with self.assertRaisesRegex(ValueError, 'fingerprint crosses split'):
                load_split(malformed)

            dev_only = root / 'dev_only_split.json'
            dev_only.write_text(json.dumps({**split, 'heldout': []}))
            self.assertEqual(load_split(dev_only).roles['heldout'], ())
            with self.assertRaisesRegex(ValueError, 'heldout must be a nonempty'):
                load_split(dev_only, require_heldout=True)

            changed = root / split['train'][0]['trace_path']
            changed.write_text('{"event":"different trace"}\n')
            candidate = Library(root / 'library').get_candidate('mock_move')
            with self.assertRaisesRegex(ValueError, 'Training trace hash'):
                verify_candidate(candidate, root / 'split.json', root / 'mismatched', MockAdapter())
            split['train'][0]['trace_sha256'] = digest_file(changed)
            altered = root / 'changed_trace_split.json'
            altered.write_text(json.dumps(split))
            with self.assertRaisesRegex(ValueError, 'citation is not bound'):
                verify_candidate(candidate, altered, root / 'mismatched', MockAdapter())
            self.assertFalse((root / 'mismatched').exists())

    def test_layout_mismatch_stops_before_the_robot_cell(self):
        class IncorrectScene(MockAdapter):
            @contextmanager
            def open(self, case, workspace):
                case['layout_id'] = 'different_scene'
                with super().open(case, workspace) as active:
                    yield active

        with TemporaryDirectory() as temporary:
            root = Path(temporary) / 'smoke'
            run_smoke(root)
            candidate = Library(root / 'library').get_candidate('mock_move')
            failing = verify_candidate(candidate, root / 'split.json', root / 'wrong_reset', IncorrectScene())
            self.assertFalse(failing['passed'])
            self.assertFalse(any((root / 'wrong_reset').glob('*/workspace/cell_*.py')))
            self.assertTrue(all('Reset scene does not match' in row['error'] for row in failing['outcomes']))


if __name__ == '__main__':
    unittest.main()
