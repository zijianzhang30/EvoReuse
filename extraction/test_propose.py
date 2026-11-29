import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from EvoReuse.extraction.propose import PROMPT, _extractor_instructions, load_bottleneck_guidance


class BottleneckGuidanceTest(unittest.TestCase):
    def setUp(self):
        self.episode = {'episode_id': 'marker_dev_0', 'trace_sha256': 'a' * 64}
        self.packet = {'partition': 'train', 'episodes': [{**self.episode, 'task_id': 'L2-01'}]}
        self.report = {
            'schema_version': 1, 'kind': 'l2-01-bottleneck-analysis', 'task_id': 'L2-01',
            'role': 'development', 'episodes': [dict(self.episode)], 'source_manifest_sha256': 'b' * 64,
            'primary_episode_ids': [self.episode['episode_id']],
            'analysis': {
                'classified_episodes': 1, 'weights': {'alpha': .5, 'beta': .5},
                'ranking': ['first_grasp'],
                'stage_metrics': {'first_grasp': {'description': 'Establish the first grasp',
                    'reached_episodes': 1, 'first_failed_episodes': 1, 'repeat_decisions': 2,
                    'first_failure_fraction': 1, 'normalized_repeat_cost': .8,
                    'priority': .9, 'hidden_pose': [1, 2, 3]}},
            },
        }

    def load(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'report.json'
            file.write_text(json.dumps(self.report))
            return load_bottleneck_guidance(file, self.packet)

    def test_free_extraction_keeps_original_prompt(self):
        self.assertEqual(_extractor_instructions(None), PROMPT)

    def test_guidance_formats_only_ranked_aggregate_metrics(self):
        guidance = self.load()
        stage, = guidance['stages_in_priority_order']
        self.assertEqual((stage['stage_id'], stage['repeat_decisions']), ('first_grasp', 2))
        self.assertNotIn('hidden_pose', _extractor_instructions(guidance))

    def test_report_must_cover_exact_development_traces(self):
        self.report['episodes'][0]['trace_sha256'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'same allowlisted'):
            self.load()

    def test_compact_windows_bind_full_archive_hash(self):
        episode = self.packet['episodes'][0]
        episode['trace_sha256'] = 'f' * 64
        episode['window_provenance'] = {'archive_sha256': {'calls.jsonl': self.episode['trace_sha256']}}
        self.assertEqual(self.load()['episode_count'], 1)

    def test_only_primary_cohort_can_be_used_for_extraction(self):
        extra = {'episode_id': 'marker_dev_sensitivity', 'trace_sha256': 'e' * 64}
        self.report['episodes'].append(extra)
        self.assertEqual(self.load()['episode_count'], 1)
        self.packet['episodes'].append({**extra, 'task_id': 'L2-01'})
        with self.assertRaisesRegex(ValueError, 'same allowlisted'):
            self.load()

    def test_report_must_be_development_only(self):
        self.report['role'] = 'heldout'
        with self.assertRaisesRegex(ValueError, 'development bottleneck report'):
            self.load()


if __name__ == '__main__':
    unittest.main()
