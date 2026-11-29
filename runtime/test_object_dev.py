"""Acceptance gates for physical skill checks, without starting a simulator."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from EvoReuse.runtime.object_dev import _run_registered_skill, _settings, verify_object


MODULE = 'EvoReuse.runtime.object_dev'


class ObjectDevelopmentTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'episode'
        (self.output / 'initial').mkdir(parents=True)
        (self.output / 'initial/overview.png').write_bytes(b'public reference frame')
        self.args = SimpleNamespace(smoke=True, task='L2-02', seed=2, layout='l2_p01', output=self.output)
        self.plan = {'task': 'L2-02', 'seed': 2, 'layout': 'l2_p01', 'setup_cell': 'setup.py',
                     'training_initial_public_sha256': [], 'training_tasks': ['L2-02'],
                     'manipulation_arms': ['left', 'right'], 'max_skill_actions': 1}
        setup = b'print("prepare")'
        (self.root / 'setup.py').write_bytes(setup)
        self.plan['setup_sha256'] = sha256(setup).hexdigest()
        self.plan_path = self.root / 'plan.json'
        self.toolkit = SimpleNamespace(robo=SimpleNamespace(_ledger=SimpleNamespace(records=[])),
                                       execute_tool=Mock(return_value=SimpleNamespace(result={})), sandbox_flags=[])
        self.backend = SimpleNamespace(host=SimpleNamespace(decisions=0), arms={'left': 'right', 'right': 'left'})
        self.skill = SimpleNamespace(skill_id='pull', sha256='a' * 64, arguments={}, read=lambda name: '')
        self.frames = {'overview': {'sha256': 'b' * 64}}

    def run_plan(self):
        self.plan_path.write_text(json.dumps(self.plan))
        return verify_object(self.args, self.toolkit, self.backend, self.plan_path, time.perf_counter() + 1)

    def test_prep_only_archives_public_capture_without_waiting_or_running_skill(self):
        with patch(f'{MODULE}._capture', return_value=self.frames), patch(f'{MODULE}._settings') as settings:
            result = self.run_plan()
        self.assertFalse(result['evoreuse_object_passed'])
        ready = json.loads((self.output / 'object_verification/ready.json').read_text())
        report = json.loads((self.output / 'object_verification/result.json').read_text())
        self.assertFalse(ready['candidate_pinned'])
        self.assertEqual(report['local_status'], 'preparation_only')
        self.assertEqual(ready['public_frames'], self.frames)
        settings.assert_not_called()
        self.toolkit.execute_tool.assert_called_once()

    def test_public_input_cannot_replace_skill_or_change_thresholds(self):
        path = self.root / 'witness_input.json'
        base = {'public_frame_sha256': 'b' * 64, 'object_pixel': [511, 790], 'anchor_pixel': [570, 526]}
        path.write_text(json.dumps(base))
        self.assertEqual(_settings(path, time.perf_counter() + 1), base)
        for extra in ({'candidate_sha256': 'x'}, {'arguments': {}}, {'tolerance_m': .1}):
            path.write_text(json.dumps({**base, **extra}))
            with self.assertRaises(ValueError):
                _settings(path, time.perf_counter() + 1)

    def test_unobservable_initial_witness_stops_before_any_skill_motion(self):
        pinned = (self.skill, {'camera': 'overview', 'arm': 'left'}, {'arm': 'left'})
        settings = {'public_frame_sha256': 'b' * 64, 'object_pixel': [511, 790], 'anchor_pixel': [570, 526]}
        with (patch(f'{MODULE}._registered_skill', return_value=pinned),
              patch(f'{MODULE}._capture', return_value=self.frames), patch(f'{MODULE}._settings', return_value=settings),
              patch(f'{MODULE}.ObjectWitness') as witness, patch(f'{MODULE}._run_registered_skill') as run_skill):
            witness.return_value.collect.return_value = {'checks': {'initial_observed': False}, 'measurements': {}}
            result = self.run_plan()
        self.assertFalse(result['evoreuse_object_passed'])
        report = json.loads((self.output / 'object_verification/result.json').read_text())
        self.assertEqual(report['local_status'], 'initial_witness_unobservable')
        run_skill.assert_not_called()

    def _run_actions(self, requested):
        submitted = []

        def native(name, arguments):
            submitted.append((name, arguments['arm']))
            self.backend.host.decisions += 1
            return arguments['summary']

        self.backend._execute_tool = native

        def test_cell(toolkit, sources, schema, arguments):
            for arm, summary in requested:
                kwargs = {'arm': arm, 'summary': summary}
                record = SimpleNamespace(tool='move_to', kwargs=kwargs, stateful=True, ok=False, error=None, summary={})
                toolkit.robo._ledger.records.append(record)
                try:
                    record.summary = self.backend._execute_tool('move_to', kwargs)
                    record.ok = True
                except ValueError as error:
                    record.error = str(error)
            return SimpleNamespace(result={})

        with patch(f'{MODULE}.execute_skill', side_effect=test_cell):
            _, actions, refused, decisions, checks = _run_registered_skill(
                self.toolkit, self.backend, self.skill, {'arm': 'left'}, 'left', 1)
        self.assertIs(self.backend._execute_tool, native)
        return submitted, actions, refused, decisions, checks

    def test_wrong_arm_and_excess_action_are_never_submitted_to_native(self):
        accepted = {'status': 'completed', 'reached': True}
        submitted, actions, refused, decisions, checks = self._run_actions(
            [('right', accepted), ('left', accepted), ('left', accepted)])
        self.assertEqual(submitted, [('move_to', 'left')])
        self.assertEqual(actions[1]['native_arms'], ('right',))
        self.assertEqual((len(refused), decisions), (2, 1))
        self.assertFalse(checks['skill_native_arm_scope'])
        self.assertFalse(checks['skill_native_budget_accounted'])

    def test_native_completion_and_arrival_both_required_for_motions(self):
        for summary, passed in (({'status': 'completed', 'reached': True}, True),
                                ({'status': 'completed', 'reached': False}, False),
                                ({'status': 'rejected', 'reached': False}, False)):
            with self.subTest(summary=summary):
                _, _, _, decisions, checks = self._run_actions([('left', summary)])
                self.assertEqual(decisions, 1)
                self.assertEqual(checks['skill_native_actions_accepted'], passed)


if __name__ == '__main__':
    unittest.main()
