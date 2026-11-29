"""Check the qualification evidence gate without starting a simulator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from EvoReuse.analysis.bottleneck import EVIDENCE_FILES
from EvoReuse.experiments import marker_scaling_qualification as qualification
from EvoReuse.extraction.marker_scaling import register_proposals
from EvoReuse.extraction.test_marker_scaling import _proposal
from EvoReuse.skills.library import Library, load_snapshot


def _save(path, record):
    path.write_text(json.dumps(record), encoding='utf-8')


def _receipt(skill, archive, plan, development, protocol):
    return {'schema_version': 1, 'evidence_kind': 'native', 'passed': True, 'promotable': True,
            'skill_id': skill.skill_id, 'skill_sha256': skill.sha256, 'split_sha256': qualification._digest(plan),
            'training_sources': [], 'developer_cases': 1, 'outcomes': [{
                'episode_id': archive.name, 'passed': True, 'local_status': 'verified', 'trace_sha256': 'e'*64,
                'initial_scene_sha256': qualification.P01_SCENE,
                'measured_initial_scene_sha256': qualification.P01_SCENE,
                'witness': {'measurements': {}, 'checks': {'confirmed': True}},
            }]}


class MarkerScalingQualificationTest(TestCase):
    def test_pinned_plan_and_both_independent_receipts_required(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            extraction, plans, archives = (root / name for name in ('extraction', 'verify', 'archives'))
            extraction.mkdir()
            manifest = root / 'development.json'
            episodes = ['L2-01_dev_first_A'] + [f'L2-01_dev_{index}_A' for index in range(9)]
            layouts = list(qualification.DEVELOPMENT_LAYOUTS)
            _save(manifest, {'schema_version': 1, 'task_id': 'L2-01', 'role': 'development',
                             'layout_fingerprints': qualification.DEVELOPMENT_LAYOUTS,
                             'episodes': [{'episode_id': name, 'archive': name, 'arm': 'A', 'seed': 101 + index,
                                           'layout_id': layouts[index % 2],
                                           'sha256': {file: 'c'*64 for file in EVIDENCE_FILES}}
                                          for index, name in enumerate(episodes)]})
            packet = {'episodes': [{'episode_id': name, 'success': bool(index % 2), 'trace_sha256': 'c'*64,
                                    'cells': [{'cell': 1, 'source_sha256': 'd'*64}]}
                                   for index, name in enumerate(episodes)],
                      'development_phase_metrics': {'source_manifest_sha256': qualification._digest(manifest)}}
            _save(extraction / 'evidence_packet.json', packet)
            library = Library(extraction / 'library')
            proposals = [_proposal(name) for name in ('separate_good', 'separate_bad', 'unsupported')]
            for proposal in proposals[:2]:
                proposal['validation']['stage'] = 'separate_cap'
            register_proposals({'candidates': proposals}, packet, {}, extraction, library)
            _save(extraction / 'summary.json', {'candidate_library': str(library.root),
                                                 'proposed': len(proposals), 'registered': len(proposals)})
            registration = qualification.prepare(extraction, manifest, plans)
            self.assertEqual(registration, qualification.prepare(extraction, manifest, plans))
            rows = registration['candidates']
            self.assertEqual([row['status'] for row in rows], ['scheduled', 'scheduled', 'not_scheduled'])
            pending = qualification.collect(plans, archives, freeze=True)
            self.assertEqual(pending['states'], {'pending': 4})
            self.assertIsNone(pending['snapshot'])

            for row in rows[:2]:
                for job in row['jobs']:
                    plan = json.loads((plans / job['plan']).read_text())
                    self.assertEqual(plan['fixture_steps'], 14)
                    self.assertEqual(plan['max_candidate_decisions'], 12)
                    archive = archives / job['archive']
                    verification = archive / 'acquisition_verification'
                    verification.mkdir(parents=True)
                    passed = row['skill_id'] == 'separate_good' or job['seed'] == 151
                    _save(archive / 'result.json', {'wall_time_s': 5, 'decisions': 15})
                    _save(archive / 'generation.json', {'runtime': 'none'})
                    _save(archive / 'metrics.json', {'session_wall_s': 8, 'first_frame_to_result_s': 7})
                    _save(verification / 'result.json', {'wall_s': 4, 'passed': passed,
                           'status': 'verified' if passed else 'local_verification_failed'})
            with patch.object(qualification, 'replay_qualification', side_effect=_receipt):
                report = qualification.collect(plans, archives, freeze=True)
                self.assertEqual(report, qualification.collect(plans, archives, freeze=True))
            self.assertEqual(report['states'], {'verified': 3, 'failed': 1})
            self.assertEqual(report['model_requests']['complete_total'], 0)
            self.assertEqual(report['first_frame_to_result_s']['complete_total'], 28)
            self.assertEqual([skill.skill_id for skill in load_snapshot(plans / 'snapshot').skills], ['separate_good'])
