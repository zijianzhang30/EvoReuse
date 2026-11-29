import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from EvoReuse.experiments.report import aggregate, composition_blocks, diagnostic_blocks, episode, paired_case_status


class ReportTest(unittest.TestCase):
    def test_zero_action_and_model_mismatch_do_not_enter_denominator(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            def put(file,data):
                (d/file).write_text(json.dumps(data))
            put('result.json',{'evaluation_validity':'valid','success':True,'executed_actions':0,'decisions':2})
            self.assertFalse(episode(d)['valid'])
            put('result.json',{'evaluation_validity':'valid','success':True,'executed_actions':2,'decisions':2})
            put('evoreuse.json',{'arm':'D','study_sha256':'a','case_id':'case','expected_model':'sol','expected_effort':'xhigh'})
            self.assertFalse(episode(d)['valid'])
            put('generation.json',{'model_telemetry':{'models':['sol'],'reasoning_efforts':['xhigh'],'input_tokens':5}})
            row=episode(d)
            self.assertTrue(row['valid'])
            self.assertEqual(aggregate([row])['D']['usage']['input_tokens']['observed_total'],5)
            self.assertIsNone(aggregate([row])['D']['usage']['output_tokens']['observed_total'])
            self.assertFalse(paired_case_status([row])[0]['matched_valid_quartet'])

    def test_pair_requires_matching_configuration_and_fresh_sessions(self):
        settings = dict(study_sha256='plan',case_id='marker',valid=True,scene_sha256='reset',runtime_sha256='code',
                        snapshot_sha256='library',v0_manifest_sha256='baseline',seed=2,layout_id='p01',
                        motion_decision_budget=30,process_wall_budget_s=5400,native_wall_budget_s=0,
                        expected_model='gpt-6.2-sol',expected_effort='xhigh',gpt_request_attempts=4,
                        input_tokens=100,output_tokens=5,reasoning_output_tokens=2,model_request_wall_s=5.,
                        first_frame_to_result_s=7.,model_python_cells=4,model_python_bytes=150,
                        direct_decisions_exploration_proxy=3)
        a = dict(settings,arm='A',codex_thread_ids=['a'])
        d = dict(settings,arm='D',codex_thread_ids=['d'],model_python_cells=2)
        matched, = paired_case_status([a,d])
        self.assertTrue(matched['matched_valid_A_D'])
        self.assertEqual(matched['D_minus_A']['model_python_cells'],-2)
        self.assertFalse(paired_case_status([a,dict(d,codex_thread_ids=['a'])])[0]['matched_valid_A_D'])
        self.assertFalse(paired_case_status([a,dict(d,scene_sha256='other')])[0]['matched_valid_A_D'])

    def test_diagnostic_distinguishes_reported_rejection_and_no_invocation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'evoreuse.json').write_text(json.dumps({'arm':'C','skill_policy':'recommend'}))
            events = [{'event':'inspect_skill','status':'ok'},
                      {'event':'skill_decision','status':'reported','reason':'The visible axis is tilted'}]
            (path/'skill_events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            row = episode(path)
            self.assertEqual(row['reported_skill_decisions'],['The visible axis is tilted'])
            self.assertEqual(row['skill_path'],'inspected_without_call')
            self.assertEqual(row['skill_requests'],0)

    def test_diagnostic_block_rejects_a_missing_or_repeated_session(self):
        identities = dict(study_sha256='plan',case_id='marker',valid=True,scene_sha256='reset',runtime_sha256='code',
                          snapshot_sha256='library',v0_manifest_sha256='baseline',seed=21,layout_id='p01',
                          motion_decision_budget=30,process_wall_budget_s=5400,native_wall_budget_s=0,
                          expected_model='gpt-6.2-sol',expected_effort='xhigh',paired_arms=['A','B','C'])
        rows = [dict(identities,arm=arm,codex_thread_ids=[arm]) for arm in ('A','B','C')]
        self.assertTrue(diagnostic_blocks(rows)[0]['matched_valid_A_B_C'])
        self.assertFalse(diagnostic_blocks(rows[:2])[0]['matched_valid_A_B_C'])
        rows[1]['codex_thread_ids'] = ['A']
        self.assertFalse(diagnostic_blocks(rows)[0]['matched_valid_A_B_C'])

    def test_composition_counts_model_cells_and_native_decisions_separately(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            workspace = directory/'workspace'
            workspace.mkdir()
            marker = b'# EvoReuse external Skill invocation\n'
            inline = marker+b'pose = robo.state()\n\nrun_skill("advance", args)\nrun_skill("advance", more)\n'
            legacy_comment = b'def evoreuse_skill(robo):\n    pass\n'
            direct = b'robo.state()'
            (workspace/'cell_001.py').write_bytes(inline)
            (workspace/'cell_002.py').write_bytes(marker+b'run_skill("advance", args)\n')
            (workspace/'cell_003.py').write_bytes(legacy_comment)
            (workspace/'cell_004.py').write_bytes(direct)
            (directory/'evoreuse.json').write_text(json.dumps({'arm':'C','scope':'composition'}))
            (directory/'result.json').write_text(json.dumps({
                'evaluation_validity':'valid','success':False,'decisions':4,'executed_actions':3,
                'rejected_actions':1,'action_timeouts':0,'completed_steps':21,
            }))
            (directory/'metrics.json').write_text(json.dumps({
                'first_frame_to_result_s':8.2,'simulation_time_from_first_frame_s':1.25,'tool_elapsed_s':1.9,
                'tools':[{'name':'python','elapsed_s':1.5},{'name':'python','elapsed_s':.4}],
            }))
            events = [
                {'event':'run_skill','skill_id':'advance','channel':'inline','cell_index':1,
                 'status':'verified','decision_delta':1,'elapsed_s':.3},
                {'event':'run_skill','skill_id':'advance','channel':'inline','cell_index':1,
                 'status':'not_applicable','decision_delta':0,'elapsed_s':.1},
                {'event':'run_skill','skill_id':'advance','channel':'mcp','cell_index':2,
                 'status':'episode_finished','decision_delta':1,'elapsed_s':.6},
                {'event':'run_skill','skill_id':'advance','channel':'mcp','cell_index':4,
                 'status':'refused','decision_delta':0,'elapsed_s':.1},
            ]
            (directory/'skill_events.jsonl').write_text(''.join(json.dumps(event)+'\n' for event in events))
            row = episode(directory)
            self.assertEqual((row['model_python_cells'],row['model_python_lines'],row['skill_wrapper_cells']),(3,8,1))
            self.assertEqual(row['model_python_bytes'],len(inline)+len(legacy_comment)+len(direct))
            self.assertEqual(row['skill_invocations_by_channel']['inline'],{
                'invocations':2,'verified':1,'decisions':1,'cell_indices':[1],
            })
            self.assertEqual(row['skill_invocations_by_channel']['mcp']['verified'],0)
            self.assertEqual(row['skill_requests'],4)
            self.assertEqual(row['native_decisions'],4)
            self.assertEqual(row['direct_decisions_exploration_proxy'],2)
            self.assertEqual(row['executed_actions'],3)
            self.assertEqual(row['tool_timings']['python']['elapsed_s'],[1.5,.4])
            self.assertIsNone(row['server_inference_time_s'])
            total = aggregate([row])['C']
            self.assertEqual(total['skill_invocation_episode_rate'],1)
            self.assertEqual(total['skill_call_success_rate'],1/4)
            self.assertEqual(total['skill_episode_reuse_rate'],1)

    def test_legacy_wrapper_is_counted_without_channel_metadata(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            workspace = directory/'workspace'
            workspace.mkdir()
            (workspace/'cell_001.py').write_text('def evoreuse_skill(robo):\n    pass\n')
            (workspace/'cell_002.py').write_text('robo.state()\n')
            row = episode(directory)
            self.assertEqual(row['skill_wrapper_cells'],1)
            self.assertEqual(row['model_python_cells'],1)

    def test_composition_requires_same_plan_conditions_with_correct_channels(self):
        settings = dict(study_sha256='plan',case_id='marker',valid=True,scene_sha256='reset',runtime_sha256='code',
                        snapshot_sha256='library',v0_manifest_sha256='baseline',seed=2,layout_id='p01',
                        motion_decision_budget=30,process_wall_budget_s=5400,native_wall_budget_s=0,
                        expected_model='gpt-6.2-sol',expected_effort='xhigh',paired_arms=['A','B','C'],
                        scope='composition',composition_phase='development',composition_skill_id='advance',
                        composition_skill_sha256='advance-sha')
        a = dict(settings,arm='A',harness_arm='A',skill_composition_mode='baseline',codex_thread_ids=['A'],
                 model_python_cells=5,model_request_wall_s=20)
        b = dict(settings,arm='B',harness_arm='D',skill_composition_mode='mcp',codex_thread_ids=['B'],
                 model_python_cells=4,skill_invocations_by_channel={'mcp':{}},model_request_wall_s=18)
        c = dict(settings,arm='C',harness_arm='D',skill_composition_mode='inline',codex_thread_ids=['C'],
                 model_python_cells=3,skill_invocations_by_channel={'inline':{}},model_request_wall_s=None)
        rows = [a,b,c]
        matched, = composition_blocks(rows)
        self.assertTrue(matched['matched_valid_A_B_C'])
        self.assertEqual(matched['composition_phase'],'development')
        self.assertEqual(matched['C_minus_B']['model_python_cells'],-1)
        self.assertEqual(matched['B_minus_A']['model_request_wall_s'],-2)
        self.assertIsNone(matched['C_minus_A']['model_request_wall_s'])
        self.assertEqual(diagnostic_blocks(rows),[])
        self.assertEqual(paired_case_status(rows),[])
        for changed in (dict(c,codex_thread_ids=['B']),dict(c,harness_arm='C'),dict(c,native_wall_budget_s=60),
                        dict(c,composition_phase='heldout'),dict(c,composition_skill_id='other'),
                        dict(c,composition_skill_sha256='other-sha'),
                        dict(c,skill_invocations_by_channel={'mcp':{}})):
            unmatched, = composition_blocks([a,b,changed])
            self.assertFalse(unmatched['matched_valid_A_B_C'])
            self.assertNotIn('C_minus_B',unmatched)
