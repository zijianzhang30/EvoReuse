"""Exercise archive validation with temporary synthetic fixtures only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from EvoReuse.runtime.skill_cell import build_skill_cell
from EvoReuse.skills.library import _verification
from EvoReuse.verification.object_report import NATIVE_CHECKS, _native_checks, collect_object_verification
from EvoReuse.verification.object_witness import ObjectWitness
from EvoReuse.verification.split import digest_file
from EvoReuse.verification.test_object_witness import ANCHOR, OBJECT, RADIUS, PublicCamera


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


class ObjectReportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.run = self.root / 'marker_dev'
        self.artifact = self.run / 'object_verification'
        self.sources = {'condition': 'def condition(robo, arguments):\n    return True',
                        'execute': 'def execute(robo, arguments):\n    return robo.move_to(arguments["target"], arm="left")',
                        'verify': 'def verify(robo, arguments, result):\n    return result.reached'}
        self.schema = {'type': 'object', 'properties': {'target': {'type': 'array', 'items': {'type': 'number'}}}}
        self.skill = SimpleNamespace(skill_id='pull', sha256='a' * 64, arguments=self.schema,
                                     source_refs=['train-book'], read=lambda name: self.sources[Path(name).stem])
        witness_setup = {'kind': 'relative_object_follow', 'arm': 'left', 'camera': 'overview',
                         'delta_xyz_m': [.008, 0, 0], 'tolerance_m': .002, 'anchor_tolerance_m': .002,
                         'patch_radius_px': RADIUS, 'search_radius_px': 24}
        points = {'object_pixel': list(OBJECT), 'anchor_pixel': list(ANCHOR)}
        args = {'target': [.008, 0, 0]}
        workspace = self.run / 'workspace'
        workspace.mkdir(parents=True)
        (workspace / 'cell_001.py').write_text('pass\n')
        (workspace / 'cell_002.py').write_text(build_skill_cell(self.sources, self.schema, args))
        setup_hash = digest_file(workspace / 'cell_001.py')
        plan = {'task': 'L2-01', 'seed': 0, 'layout': 'baseline', 'setup_sha256': setup_hash,
                'candidate_sha256': self.skill.sha256, 'arguments': args, 'witness': witness_setup,
                'max_skill_actions': 1, 'training_initial_public_sha256': ['b' * 64]}
        plan_hash = digest_file(write(self.artifact / 'plan.json', plan))
        before, after = PublicCamera(), PublicCamera()
        after.tick, after.tcp_x = 5, .008
        after.set_frame(object_pixel=(32, 52))
        first_frame, first_row = self.capture(before, 'before')
        last_frame, last_row = self.capture(after, 'after')
        initial = self.run / 'initial/overview.png'
        initial.parent.mkdir()
        Image.fromarray(before.rgb).save(initial)
        scene = digest_file(initial)
        registration = {'public_frame_sha256': first_frame['sha256'], **points}
        write(self.artifact / 'witness_input.json', registration)
        result = ObjectWitness(before, {**witness_setup, **points}).collect(after)
        self.assertTrue(all(result['checks'].values()), result)
        result['checks'].update(dict.fromkeys(NATIVE_CHECKS, True))
        self.status = {'task': 'L2-01', 'seed': 0, 'layout': 'baseline', 'passed': True,
                       'independent_witness_passed': True, 'local_status': 'verified', 'setup_native_actions_accounted': True,
                       'skill_id': self.skill.skill_id, 'skill_sha256': self.skill.sha256, 'plan_sha256': plan_hash,
                       'setup_sha256': setup_hash, 'arguments': args, 'registered_witness': witness_setup,
                       'witness_registration': registration, 'initial_public_rgb_sha256': scene,
                       'setup_decisions': 0, 'skill_decisions': 1, 'max_skill_actions': 1, 'refused_skill_actions': [],
                       'setup_native_actions': [], 'skill_native_actions': [
                           {'tool': 'move_to', 'roles': ['left'], 'native_arms': ['right'], 'status': 'completed',
                            'reached': True, 'ledger_ok': True, 'error': None}],
                       'public_frames_before': {'overview': first_frame}, 'public_frames_after': {'overview': last_frame},
                       'witness': result, 'total_verification_wall_s': 7.0}
        write(self.artifact / 'result.json', self.status)
        write(self.artifact / 'skill_cell_feedback.json', {'value': "{'skill_status': 'verified'}"})
        write(self.run / 'result.json', {'task_id': 'L2-01', 'mode': 'simulation', 'status': 'engineering_check',
                                        'evaluation_protocol': 'synchronous_policy_host', 'task_evaluated': False,
                                        'success': None, 'error': None, 'assessment': {'status': 'running'},
                                        'decisions': 1, 'completed_steps': 5})
        write(self.run / 'generation.json', {'r5_api_profile': 'pyrualean-r5-api-v0', 'runtime': 'none',
                                            'status': 'engineering_check', 'evoreuse_object_passed': True})
        write(self.run / 'tool_turns.json', [{'tool': 'python', 'ok': True, 'sandbox_flags': []}] * 2)
        self.calls = {'stateful': True, 'tool': 'move_to', 'kwargs': {'arm': 'left'}, 'ok': True,
                      'error': None, 'summary': {'status': 'completed', 'reached': True}}
        self.write_trace('calls.jsonl', [self.calls])
        act = {'commands': [{'arm': 'right', 'kind': 'cartesian_pose'}]}
        self.write_trace('episode.jsonl', [{'event': 'reset', 'observation': first_row},
                                         {'event': 'decision', 'step': 1, 'action': act}, {'event': 'physics', 'tick': 5},
                                         {'event': 'transition', 'step': 1, 'action': act, 'observation': last_row}])
        train = write(self.root / 'train.json', {'fixture': True})
        self.split = {'schema_version': 1, 'heldout': [], 'train': [
            {'episode_id': 'train-book', 'task_id': 'L2-02', 'seed': 0, 'layout_id': 'seed0',
             'initial_scene_sha256': 'b' * 64, 'trace_sha256': digest_file(train), 'trace_path': 'train.json'}],
            'dev': [{'episode_id': self.run.name, 'task_id': 'L2-01', 'seed': 0, 'layout_id': 'seed0',
                     'initial_scene_sha256': scene, 'arguments': args, 'witness': {**witness_setup, **points}}]}

    def capture(self, camera, phase):
        root = self.artifact / phase
        root.mkdir(parents=True)
        image, depth, geometry = (root / name for name in ('overview.png', 'overview.depth.npy', 'overview.geometry.json'))
        Image.fromarray(camera.rgb).save(image)
        np.save(depth, camera.metric_depth, allow_pickle=False)
        write(geometry, {'camera_meta': {**camera.camera_meta('overview'), 'extrinsic_matrix': camera.transform.tolist()},
                         'step': camera.tick, 'tcp_xyz': [camera.tcp_x, 0, 0]})
        frame = {'file': image.name, 'sha256': digest_file(image), 'shape': list(camera.rgb.shape),
                 'depth_file': depth.name, 'depth_sha256': digest_file(depth),
                 'geometry_file': geometry.name, 'geometry_sha256': digest_file(geometry)}
        native = {'rgb': [{'camera': 'overview', 'path': 'frames/frame.ppm', 'width': camera.rgb.shape[1],
                           'height': camera.rgb.shape[0]}], 'feedback': {'status': 'completed'},
                  'robot': {'right': {'tcp_pose_world_wxyz': [camera.tcp_x, 0, 0, 1, 0, 0, 0]}}}
        return frame, native

    def write_trace(self, filename, rows):
        (self.run / filename).write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def collect(self):
        return collect_object_verification(self.skill, write(self.root / 'split.json', self.split), {self.run.name: self.run})

    def test_recomputed_witness_yields_promote_schema_without_publishing(self):
        report = self.collect()
        encoded = json.dumps(report)
        self.assertEqual(_verification(encoded, self.skill.sha256, self.skill.skill_id), json.loads(encoded))
        self.assertEqual(report['developer_cases'], 1)
        self.assertAlmostEqual(report['outcomes'][0]['witness']['measurements']['slip_m'], 0)
        self.assertIn('object_verification/before/overview.depth.npy', report['outcomes'][0]['archive_sha256'])

    def test_tampered_capture_or_action_is_refused(self):
        self.calls['summary']['status'] = 'rejected'
        self.write_trace('calls.jsonl', [self.calls])
        with self.assertRaisesRegex(ValueError, 'controller evidence'):
            self.collect()
        self.calls['summary']['status'] = 'completed'
        self.write_trace('calls.jsonl', [self.calls])
        np.save(self.artifact / 'after/overview.depth.npy', np.zeros((120, 140), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'sidecar hash'):
            self.collect()
        self.status['public_frames_after']['overview']['depth_sha256'] = digest_file(
            self.artifact / 'after/overview.depth.npy')
        write(self.artifact / 'result.json', self.status)
        with self.assertRaisesRegex(ValueError, 'Independent archived RGB-D witness'):
            self.collect()

    def test_training_layout_or_changed_skill_is_refused(self):
        self.split['train'][0]['task_id'] = 'L2-01'
        self.split['train'][0]['layout_id'] = 'seed1'
        with self.assertRaisesRegex(ValueError, 'distinct task/layout'):
            self.collect()
        self.split['train'][0]['task_id'] = 'L2-02'
        self.sources['verify'] = 'def verify(robo, arguments, result):\n    return True'
        with self.assertRaisesRegex(ValueError, 'executed cell differs'):
            self.collect()

    def test_terminal_marker_arrival_exception_requires_native_assessment(self):
        self.calls['summary'].update(status='executing', reached=False, terminated=True,
                                     blocked=False, truncated=False, steps_used=2)
        self.write_trace('calls.jsonl', [self.calls])
        self.status['skill_native_actions'][0].update(status='executing', reached=False, native_terminal_completion=True)
        self.status['native_goal_reached'] = True
        action = {'commands': [{'arm': 'right', 'kind': 'cartesian_pose'}]}
        observation = {'feedback': {'status': 'executing'}}
        args = self.run.resolve(), self.status, {}, 1, 0, 1, 'left', {1: action}
        self.assertEqual(_native_checks(*args, {1: (2, observation, action, 'succeeded')}, marker=True)[0], 'right')
        with self.assertRaisesRegex(ValueError, 'final native success'):
            _native_checks(*args, {1: (2, observation, action, 'running')}, marker=True)
        with self.assertRaisesRegex(ValueError, 'final native success'):
            _native_checks(*args, {1: (2, observation, action, 'succeeded')})


if __name__ == '__main__':
    unittest.main()
