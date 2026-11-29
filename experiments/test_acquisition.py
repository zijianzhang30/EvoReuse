"""Check acquisition preregistration and matched reporting without simulation."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from EvoReuse.experiments.acquisition_costs import cumulative_costs
from EvoReuse.experiments.report import acquisition_aggregate, acquisition_blocks
from EvoReuse.experiments.study import arm_snapshot, get_case, register_acquisition
from EvoReuse.skills.library import Library


class AcquisitionStudyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.snapshot = Library(self.directory/'library').freeze(self.directory/'empty_snapshot', skills=[])
        self.protocol = self.write('protocol', {'schema_version': 1, 'task_id': 'L2-01', 'scored_evaluation': {
            'model': 'gpt-6.2-sol', 'reasoning_effort': 'xhigh', 'motion_decisions': 30,
            'process_wall_s': 5400, 'native_wall_s': 0}})
        self.manifest = self.write('development', {'task_id': 'L2-01', 'role': 'development',
                                                   'layout_fingerprints': {'l2_01_p01': 'a'*64}})
        self.bottleneck = self.write('bottleneck', {'task_id': 'L2-01', 'role': 'development',
                                    'source_manifest_sha256': sha256(self.manifest.read_bytes()).hexdigest(),
                                    'primary_episode_ids': ['L2-01_development_A']})
        self.packet = self.write('packet', {'partition': 'train', 'episodes': [{'episode_id': 'L2-01_development_A'}]})
        self.case = {'episode_id': 'new_case', 'task_id': 'L2-01', 'seed': 11,
                     'layout_id': 'l2_01_holdout_a', 'initial_scene_sha256': 'b'*64}
        self.plan = self.directory/'plan.json'

    def write(self, name, data):
        path = self.directory/(name+'.json')
        path.write_text(json.dumps(data))
        return path

    def register(self):
        return register_acquisition(self.snapshot.path, self.snapshot.path, self.protocol, self.manifest, self.packet,
                                    self.bottleneck, [self.case], self.plan)

    def test_empty_strategies_keep_frozen_slots_and_v0_has_no_snapshot(self):
        fingerprint = self.register()
        plan, case = get_case(self.plan, fingerprint, 'new_case')
        self.assertEqual(case, self.case)
        self.assertIsNone(arm_snapshot(plan, 'A', None))
        self.assertEqual(arm_snapshot(plan, 'C', self.snapshot.path).sha256, self.snapshot.sha256)
        with self.assertRaisesRegex(ValueError, 'must omit'):
            arm_snapshot(plan, 'A', self.snapshot.path)
        with self.assertRaisesRegex(ValueError, 'requires'):
            arm_snapshot(plan, 'B', None)

    def test_development_geometry_cannot_be_given_a_new_holdout_id(self):
        self.case['initial_scene_sha256'] = 'a'*64
        with self.assertRaisesRegex(ValueError, 'overlaps development'):
            self.register()

    def test_cumulative_cost_preserves_missing_online_coverage(self):
        self.plan = self.directory/'heldout.json'
        digest = self.register()
        extraction = self.directory/'extraction/B'
        extraction.mkdir(parents=True)
        (extraction/'extraction_cost.json').write_text(json.dumps({'gpt_request_attempts': 1, 'elapsed_s': 10}))
        plans = self.directory/'qualification_plans'
        plans.mkdir()
        plan_path = plans/'acq_qual_B_candidate.json'
        plan_path.write_text('{}')
        archive = self.directory/f'L2-01_{plan_path.stem}'
        verified = archive/'acquisition_verification'
        verified.mkdir(parents=True)
        (verified/'result.json').write_text(json.dumps({'plan_sha256': sha256(plan_path.read_bytes()).hexdigest(),
                                                       'model_requests': 0, 'passed': False, 'wall_s': 20}))
        (archive/'generation.json').write_text(json.dumps({'runtime': 'none'}))
        (archive/'result.json').write_text(json.dumps({'decisions': 4, 'wall_time_s': 25}))
        online = {'episodes': [{'scope': 'acquisition', 'arm': 'B', 'case_id': 'new_case', 'episode_id': 'B_run',
                               'scene_sha256': self.case['initial_scene_sha256'], 'seed': self.case['seed'],
                               'layout_id': self.case['layout_id'], 'study_sha256': digest,
                               'snapshot_sha256': self.snapshot.sha256, 'valid': True, 'session_wall_s': 50}]}
        result = cumulative_costs(self.directory, qualification_root=self.directory, online_report=online)['by_arm']['B']
        self.assertEqual(result['totals']['gpt_request_attempts'], {'observed_total': 1, 'complete_total': None, 'coverage': 2})
        self.assertEqual(result['totals']['session_wall_s'], {'observed_total': 85, 'complete_total': 85, 'coverage': 3})
        self.assertFalse(result['phases']['qualification']['activities'][0]['passed'])
        online['episodes'][0]['seed'] = 33
        with self.assertRaisesRegex(ValueError, 'does not match'):
            cumulative_costs(self.directory, qualification_root=self.directory, online_report=online)


class AcquisitionReportTest(unittest.TestCase):
    def test_pairs_strategies_with_distinct_frozen_snapshots_and_counts_incomplete_costs(self):
        snapshots = {'A': None, 'B': 'snapshot_b', 'C': 'snapshot_c'}
        shared = {'scene_sha256': 'pose', 'runtime_sha256': 'runtime', 'v0_manifest_sha256': 'v0', 'seed': 11,
                  'layout_id': 'l2_01_holdout_a', 'motion_decision_budget': 30, 'process_wall_budget_s': 5400,
                  'native_wall_budget_s': 0, 'expected_model': 'gpt-6.2-sol', 'expected_effort': 'xhigh',
                  'acquisition_protocol_sha256': 'protocol', 'source_packet_sha256': 'packet',
                  'snapshot_sha256_by_arm': snapshots, 'paired_arms': ['A', 'B', 'C'], 'scope': 'acquisition',
                  'case_id': 'holdout', 'study_sha256': 'study', 'valid': True}
        rows = [{**shared, 'arm': arm, 'episode_id': f'{arm}_first', 'snapshot_sha256': snapshot,
                 'harness_arm': 'A' if arm == 'A' else 'D',
                 'skill_prompt_sha256': 'baseline' if arm == 'A' else 'identical_retrieval',
                 'codex_thread_ids': [arm], 'native_success': arm == 'C', 'concurrent_grasp_success': arm == 'C',
                 'repeated_native_decisions': 0 if arm == 'C' else 1,
                 'repeated_native_decisions_by_stage': {'establish_dual_grasp': 0 if arm == 'C' else 1},
                 'gpt_request_attempts': None if arm == 'C' else 2, 'codex_otel_observed_attempts': 2}
                for arm, snapshot in snapshots.items()]
        block, = acquisition_blocks(rows)
        self.assertTrue(block['matched_valid_A_B_C'])
        self.assertEqual(block['C_minus_B']['repeated_native_decisions'], -1)
        self.assertIsNone(block['C_minus_B']['gpt_request_attempts'])
        output = acquisition_aggregate(rows)
        self.assertEqual(output['C']['native_success_rate'], 1)
        self.assertEqual(output['C']['concurrent_grasp_coverage'], 1)
        self.assertIsNone(output['C']['cumulative_online_usage']['gpt_request_attempts']['complete_total'])
        rows[1]['skill_prompt_sha256'] = 'different_prompt'
        self.assertFalse(acquisition_blocks(rows)[0]['matched_valid_A_B_C'])

        # A transport failure consumes resources but does not occupy the valid B slot.
        rows[1]['skill_prompt_sha256'] = 'identical_retrieval'
        failed_b = {**rows[1], 'episode_id': 'B_transport_failure', 'valid': False, 'native_success': None,
                    'native_evaluation_validity': 'not_evaluated', 'native_status': 'model_runtime_error',
                    'termination_reason': 'model_runtime_error', 'codex_thread_ids': [], 'runtime_sha256': None,
                    'concurrent_grasp_success': None, 'gpt_request_attempts': 1}
        attempts = [failed_b, *rows]
        block, = acquisition_blocks(attempts)
        self.assertTrue(block['matched_valid_A_B_C'])
        self.assertEqual(block['selected_episode_ids_by_arm']['B'], 'B_first')
        self.assertEqual(block['excluded_attempts'][0]['native_evaluation_validity'], 'not_evaluated')
        self.assertEqual(block['excluded_attempts'][0]['termination_reason'], 'model_runtime_error')
        output = acquisition_aggregate(attempts)['B']
        self.assertEqual((output['launched'], output['matched_rounds'], output['native_success_rate']), (2, 1, 0))
        self.assertEqual(output['usage']['gpt_request_attempts']['observed_total'], 2)
        self.assertEqual(output['cumulative_online_usage']['gpt_request_attempts']['complete_total'], 3)

        extra_valid_b = {**rows[1], 'episode_id': 'B_second_valid', 'codex_thread_ids': ['B_second']}
        block, = acquisition_blocks([*attempts, extra_valid_b])
        self.assertFalse(block['matched_valid_A_B_C'])
        self.assertEqual(block['duplicate_valid_arms'], ['B'])
        self.assertEqual(acquisition_aggregate([*attempts, extra_valid_b])['B']['matched_rounds'], 0)


if __name__ == '__main__':
    unittest.main()
