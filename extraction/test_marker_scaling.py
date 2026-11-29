"""Exercise scaling-only extraction artifacts without invoking a provider."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from EvoReuse.extraction.marker_scaling import INSTRUCTIONS, RESPONSE_SCHEMA, prepare_packet, register_proposals
from EvoReuse.runtime.skill_cell import BLOCKED
from EvoReuse.skills.library import Library


def _proposal(skill_id):
    return {'skill_id': skill_id, 'description': 'Measure a supported body rise.',
            'physical_subgoal': 'Lift mechanism while retaining the payload.', 'tags': ['marker', 'lift'],
            'applicability': ['An exposed landmark is visible.'], 'failure_modes': ['Occlusion.'],
            'failure_stop_conditions': ['Stop when depth is missing.'], 'verification': ['Measure object rise.'],
            'parameters': [], 'references': [{'episode_id': 'L2-01_dev_first_A', 'cell': 1}],
            'condition': 'def condition(robo, arguments):\n    return True\n',
            'execute': 'def execute(robo, arguments):\n    return 0.01\n',
            'verify': 'def verify(robo, arguments, result):\n    return True\n',
            'validation': {'physical_precondition': 'Payload rests on the support', 'expected_change': 'Rises 1 cm',
                           'stage': 'proof_lift', 'observable_evidence': 'Public RGB-D landmark and fixed support',
                           'proposed_arguments_json': '{}', 'parameters_from_developer_frame': []}}


class MarkerScalingTest(unittest.TestCase):
    def test_no_candidate_count_constraint_and_rejections_are_individual(self):
        self.assertNotIn('maxItems', RESPONSE_SCHEMA['properties']['candidates'])
        self.assertNotIn('minItems', RESPONSE_SCHEMA['properties']['candidates'])
        self.assertNotIn('two or three', INSTRUCTIONS)
        self.assertNotIn('highest-ranked', INSTRUCTIONS)
        self.assertIn(', '.join(sorted(BLOCKED)), INSTRUCTIONS)
        self.assertIn('L2-01 does not support move_synchronized', INSTRUCTIONS)
        packet = {'episodes': [{'episode_id': 'L2-01_dev_first_A', 'success': False, 'trace_sha256': 'b'*64,
                                'cells': [{'cell': 1, 'source_sha256': 'c'*64}]}], 'partition': 'train'}
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            library = Library(output/'library')
            candidates = [_proposal(f'skill_{i}') for i in range(6)]
            candidates[2]['references'][0]['episode_id'] = 'heldout'
            results = register_proposals({'candidates': candidates}, packet, {}, output, library)
            self.assertEqual(len(results), 6)
            self.assertEqual(sum(row['status'] == 'candidate' for row in results), 5)
            self.assertIn('allowlist', results[2]['reason'])
            skill = library.get_candidate(results[-1]['candidate_sha256'])
            self.assertEqual(skill.arguments['required'], [])
            evidence = json.loads(skill.read('evidence.json'))
            self.assertEqual(evidence['validation_plan']['proposed_arguments'], {})
            self.assertFalse((library.root/'verified').exists())
            self.assertEqual(register_proposals({'candidates': []}, packet, {}, output, library), [])

    def test_preparation_attests_exact_cohort_and_removes_ranking(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            brief = [{'episode_id': f'L2-01_dev_{i}_A', 'arm': 'A'} for i in range(10)]
            report = {'schema_version': 1, 'kind': 'l2-01-bottleneck-analysis', 'source_manifest_sha256': 'a'*64,
                      'primary_episode_ids': [row['episode_id'] for row in brief],
                      'episodes': [{**row, 'effective_model': ['gpt-6.2-sol'], 'effective_effort': ['xhigh']}
                                   for row in brief], 'excluded_episodes': [],
                      'analysis': {'classified_episodes': 0, 'ranking': ['stage'], 'stage_metrics': {
                          'stage': {'description': 'Physical stage', 'reached_episodes': 0,
                                    'first_failed_episodes': 0, 'repeat_decisions': None,
                                    'first_failure_fraction': None, 'normalized_repeat_cost': None,
                                    'hidden_state': 12, 'priority': 1.}}}}
            report_path = root/'report.json'
            report_path.write_text(json.dumps(report), encoding='utf-8')
            with patch('EvoReuse.extraction.marker_scaling._load_manifest', return_value=({'episodes': brief}, 'a'*64)):
                with patch('EvoReuse.extraction.marker_scaling.build_cohort', return_value=({'episodes': brief}, [])):
                    packet, _ = prepare_packet(root/'manifest.json', report_path, root)
                    self.assertEqual(len(packet['episodes']), 10)
                    metrics = packet['development_phase_metrics']
                    self.assertNotIn('ranking', metrics)
                    self.assertNotIn('hidden_state', metrics['stages']['stage'])
                    self.assertNotIn('priority', metrics['stages']['stage'])
                    report['primary_episode_ids'][0] = 'heldout'
                    report_path.write_text(json.dumps(report), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, 'ten registered'):
                        prepare_packet(root/'manifest.json', report_path, root)


if __name__ == '__main__':
    unittest.main()
