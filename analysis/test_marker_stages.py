import unittest

from EvoReuse.analysis.marker_stages import classify


def _step(step, *, arm='left', kind='cartesian_pose', status='completed', body=False, cap=False,
          lifted=False, separated=False):
    action = {'commands': [{'arm': arm, 'kind': kind, 'values': [0]}]}
    evaluation = {'metrics': {'criteria': {'assembly_lifted': lifted, 'separated_while_held': separated},
                              'objects': {'body': {'fingers': {'left': [float(body)] * 2}},
                                          'cap': {'fingers': {'right': [float(cap)] * 2}}}}}
    metadata = {'planning_failure': {'code': 'goal_ik_not_found'}} if status == 'rejected' else {}
    return [{'event': 'decision', 'step': step, 'action': action},
            {'event': 'action_rejected' if status == 'rejected' else 'transition', 'step': step, 'action': action,
             'evaluation': evaluation, 'observation': {'feedback': {'status': status, 'metrics': metadata}}}]


class MarkerStageTest(unittest.TestCase):
    def test_progress_failure_and_recovery_have_distinct_attributions(self):
        rows = [{'event': 'reset'},
                *_step(1, status='rejected'),
                *_step(2, body=True),
                *_step(3, body=True, lifted=True),
                *_step(4, arm='right', kind='gripper', body=True, lifted=True),
                *_step(5, arm='right', kind='gripper', body=True, lifted=True),
                *_step(6, arm='right', lifted=True),
                *_step(7, body=True, lifted=True)]
        report = classify(rows, {'success': False, 'decisions': 7})
        self.assertTrue(report['stage_evidence_complete'])
        self.assertEqual(report['first_failed_stage'], 'establish_dual_grasp')
        self.assertEqual(report['first_recoverable_failure_stage'], 'acquire_body')
        self.assertEqual([row['stage'] for row in report['decisions_by_step']], [
            'acquire_body', 'acquire_body', 'lift_assembly', 'establish_dual_grasp',
            'establish_dual_grasp', 'establish_dual_grasp', 'acquire_body',
        ])
        self.assertEqual([row['repeat'] for row in report['decisions_by_step']], [True, True, False, True, True, True, True])
        dual = report['stages']['establish_dual_grasp']
        self.assertEqual((dual['failed_close_decisions'], dual['repeated_close_decisions'], dual['grasp_losses']), (2, 1, 1))
        self.assertEqual(report['stages']['acquire_body']['reentries'], 1)
        self.assertFalse(report['stages']['separate_cap']['reached'])

    def test_native_terminal_during_motion_does_not_count_as_setback(self):
        rows = [{'event': 'reset'},
                *_step(1, body=True),
                *_step(2, body=True, lifted=True),
                *_step(3, arm='right', body=True, lifted=True, cap=True),
                *_step(4, arm='right', body=True, lifted=True, cap=True, separated=True, status='executing')]
        report = classify(rows, {'success': True, 'decisions': 4})
        self.assertTrue(report['stage_evidence_complete'])
        self.assertIsNone(report['first_failed_stage'])
        self.assertIsNone(report['first_recoverable_failure_stage'])
        self.assertTrue(all(stage['completed'] for stage in report['stages'].values()))
        self.assertFalse(report['decisions_by_step'][-1]['repeat'])

    def test_missing_outcome_cannot_localize_failure(self):
        initial = _step(1, body=True)
        rows = [{'event': 'reset'}, initial[0], *_step(2, body=True, lifted=True)]
        report = classify(rows, {'success': False, 'decisions': 2})
        self.assertFalse(report['stage_evidence_complete'])
        self.assertIsNone(report['first_failed_stage'])
        self.assertIsNone(report['decisions_by_step'][1]['stage'])

    def test_simultaneous_grasp_does_not_skip_unfinished_lift_milestone(self):
        rows = [{'event': 'reset'}, *_step(1, body=True),
                *_step(2, arm='right', kind='gripper', body=True, cap=True),
                *_step(3, body=True, cap=True, status='action_timeout')]
        report = classify(rows, {'success': False, 'decisions': 3})
        self.assertTrue(report['stage_evidence_complete'])
        self.assertTrue(report['stages']['establish_dual_grasp']['completed'])
        self.assertFalse(report['stages']['separate_cap']['reached'])
        self.assertEqual(report['first_failed_stage'], 'lift_assembly')
        self.assertEqual(report['decisions_by_step'][2]['stage'], 'lift_assembly')


if __name__ == '__main__':
    unittest.main()
