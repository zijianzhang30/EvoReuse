import json
import unittest

from EvoReuse.analysis.ranking import aggregate


STAGES = {'secure_body': 'Secure the barrel', 'secure_cap': 'Secure the cap', 'release': 'Separate the parts'}


def state(reached=True, completed=True, decisions=1, repeats=0, **measurements):
    return {'reached': reached, 'completed': completed, 'decisions': decisions,
            'repeat_decisions': repeats, **measurements}


def episode(stages, *, failed=None, first_recoverable=None):
    return {'success': failed is None, 'stage_evidence_complete': True,
            'first_failed_stage': failed, 'first_recoverable_failure_stage': first_recoverable,
            'stages': dict(zip(STAGES, stages))}


class RankingTest(unittest.TestCase):
    def test_terminal_failure_and_repeat_cost_rank_separately(self):
        completed = episode((state(decisions=5, repeats=4, repeat_tool_wall_s=12.5), state(), state()),
                            first_recoverable='secure_body')
        failed = episode((state(decisions=3, repeats=2), state(completed=False, decisions=2, repeats=1),
                          state(reached=False, completed=False, decisions=0)), failed='secure_cap')
        unknown = {'success': False, 'stage_evidence_complete': False}
        result = aggregate([completed, failed, unknown], STAGES)
        metrics = result['stage_metrics']
        self.assertEqual((result['valid_episodes'], result['classified_episodes'], result['unclassified_episodes']),
                         (3, 2, 1))
        self.assertEqual(metrics['release']['reach_rate'], .5)
        self.assertEqual(metrics['secure_cap']['completion_rate_given_reached'], .5)
        self.assertEqual(metrics['secure_cap']['first_failure_fraction'], .5)
        self.assertEqual(metrics['secure_body']['first_recoverable_failure_episodes'], 1)
        self.assertEqual(metrics['secure_body']['repeat_decisions'], 6)
        self.assertEqual(metrics['secure_cap']['normalized_repeat_cost'], 1/6)
        self.assertAlmostEqual(metrics['secure_cap']['priority'], 1/3)
        self.assertEqual(metrics['secure_body']['repeat_tool_wall_s_observed'], 12.5)
        self.assertEqual(metrics['secure_body']['coverage']['repeat_tool_wall_s_episodes'], 1)
        self.assertIsNone(metrics['release']['repeat_tool_wall_s_observed'])
        self.assertEqual(result['ranking'], ['secure_body', 'secure_cap', 'release'])
        self.assertEqual(result['sensitivity']['failure_only']['ranking'][0], 'secure_cap')
        self.assertEqual(result['sensitivity']['repeat_cost_only']['ranking'][0], 'secure_body')
        json.dumps(result, allow_nan=False)

    def test_stable_ties_and_measured_zero(self):
        result = aggregate([episode((state(repeat_tool_wall_s=0), state(), state()))], STAGES)
        self.assertEqual(result['ranking'], list(STAGES))
        row = result['stage_metrics']['secure_body']
        self.assertEqual((row['priority'], row['normalized_repeat_cost'], row['repeat_tool_wall_s_observed']), (0, 0, 0))
        self.assertEqual(row['coverage']['repeat_tool_wall_s_episodes'], 1)

    def test_no_classified_episodes_keeps_scores_unknown(self):
        result = aggregate([{'success': False, 'stage_evidence_complete': True}], STAGES)
        self.assertEqual(result['ranking'], [])
        self.assertEqual(result['unclassified_by_reason']['unassigned_terminal_failure'], 1)
        row = result['stage_metrics']['secure_cap']
        for key in ('priority', 'first_failure_fraction', 'normalized_repeat_cost', 'repeat_decisions', 'reach_rate'):
            self.assertIsNone(row[key])
        self.assertEqual(result['sensitivity']['failure_only']['ranking'], [])

    def test_rejects_invalid_weights(self):
        for alpha, beta in ((0, 0), (-1, 1), (True, 1), (float('nan'), 1), (1, float('inf')),
                            ('0.5', 0.5), (1.7e308, 1.7e308)):
            with self.subTest(alpha=alpha, beta=beta):
                with self.assertRaisesRegex(ValueError, 'weights'):
                    aggregate([], STAGES, alpha=alpha, beta=beta)

    def test_rejects_invalid_accounting(self):
        invalid = episode((state(decisions=1, repeats=2), state(), state()))
        with self.assertRaisesRegex(ValueError, 'exceeds the stage decision count'):
            aggregate([invalid], STAGES)
        invalid = episode((state(), state(), state()), failed='unknown_stage')
        with self.assertRaisesRegex(ValueError, 'unregistered failure stage'):
            aggregate([invalid], STAGES)


if __name__ == '__main__':
    unittest.main()
