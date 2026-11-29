"""Attest a fresh L2-01 candidate's native and public RGB-D evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from EvoReuse.runtime.acquisition_dev import P01_SCENE, RELEASE_SPEC, _setup_source, confirm_public_dual_grasp, fixture_steps
from EvoReuse.runtime.skill_cell import build_skill_cell, skill_status
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library, load_snapshot
from EvoReuse.verification.marker_witness import MarkerReleaseWitness
from EvoReuse.verification.object_report import _episode_trace
from EvoReuse.verification.object_witness import ObjectWitness


def _read(path):
    return json.loads(path.read_bytes())


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


class _PublicObservation:
    def __init__(self, directory, recorded):
        rgb = recorded['overview']
        files = {rgb['file']: rgb['sha256'], rgb['depth_file']: rgb['depth_sha256'],
                 rgb['geometry_file']: rgb['geometry_sha256']}
        _check(all(Path(name).name == name and _hash(directory / name) == digest
                   for name, digest in files.items()), 'An archived public frame changed')
        with Image.open(directory / rgb['file']) as image:
            self.rgb = np.asarray(image.convert('RGB'))
        self.depth_image = np.load(directory / rgb['depth_file'], allow_pickle=False)
        geometry = _read(directory / rgb['geometry_file'])
        self.meta = geometry['camera_meta']
        state = _read(directory/'robot.json')
        _check(state['step'] == geometry['step'] and all(state['arms'][arm]['tcp_pos'] == xyz
               for arm, xyz in geometry['tcp_xyz'].items()), 'Public state and geometry differ')
        arms = {arm: SimpleNamespace(tcp_pos=value['tcp_pos'], gripper=value['opening'])
                for arm, value in state['arms'].items()}
        self.robots = SimpleNamespace(step=state['step'], arm=arms.__getitem__)

    def state(self):
        return self.robots

    def image(self, camera):
        return self.rgb

    def depth(self, camera):
        return self.depth_image

    def camera_meta(self, camera):
        return self.meta

    def back_project(self, row, col, *, camera='overview'):
        depth = float(self.depth_image[row, col])
        intrinsics = self.meta['intrinsic_matrix']
        transform = np.asarray(self.meta['extrinsic_matrix'])
        vector = np.array([(col-intrinsics[0][2])*depth/intrinsics[0][0],
                           (intrinsics[1][2]-row)*depth/intrinsics[1][1], -depth, 1.])
        return SimpleNamespace(pixel=(row, col), step=self.robots.step, depth_m=depth,
                               xyz=(transform @ vector)[:3].tolist())


def collect(skill, archive, plan_path, development_manifest, protocol_path):
    """Replay independently archived observations before building a promotion receipt."""
    where = archive/'acquisition_verification'
    plan, live, episode, generation = map(_read, (plan_path, where/'result.json', archive/'result.json',
                                                  archive/'generation.json'))
    protocol = _read(protocol_path)
    _check(plan_path.read_bytes() == (where/'plan.json').read_bytes() and live['plan_sha256'] == _hash(plan_path)
           and live['skill_id'] == skill.skill_id and live['skill_sha256'] == plan['candidate_sha256'] == skill.sha256
           and live['target_stage'] == plan['target_stage'] and live['seed'] == plan['seed'],
           'Candidate code, plan or fixture identity differs')
    _check(protocol['qualification']['max_candidate_native_decisions'] == plan['max_candidate_decisions']
           and generation['runtime'] == 'none' and generation['status'] == episode['status'] == 'engineering_check'
           and generation['r5_api_profile'] == 'pyrualean-r5-api-v0' and episode['mode'] == 'simulation'
           and episode['evaluation_protocol'] == 'synchronous_policy_host' and episode['task_evaluated'] is False
           and generation['evoreuse_acquisition_passed'] is True and episode.get('error') is None
           and live['passed'] is True and live['status'] == 'verified'
           and live['setup_decisions'] == fixture_steps(plan),
           'No completed, passing native acquisition qualification')
    poses = _read(archive/'scene.json')['household']['initial_poses']
    scene = sha256(json.dumps(poses, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    observed = live['candidate']
    _check(scene == live['initial_scene_sha256'] == P01_SCENE and episode['task_id'] == 'L2-01_v3'
           and live['setup_decisions'] + observed['native_decisions'] + live.get('probe_decisions', 0) == episode['decisions']
           and skill_status(observed['feedback']) == observed['local_status'] == 'verified'
           and all(observed['checks'].values()), 'Native decisions or candidate checks do not reconcile')
    expected_cell = build_skill_cell(skill_sources(skill), skill.arguments, plan['arguments'])
    _check((archive/'workspace/cell_002.py').read_text() == expected_cell
           and (archive/'workspace/cell_001.py').read_text() == _setup_source(plan, plan_path.parent),
           'The original candidate bundle or preparation differs from the executed Cells')
    reset, commands, transitions = _episode_trace(archive, episode['decisions'])
    calls = [json.loads(line) for line in (archive/'calls.jsonl').read_text().splitlines() if line]
    stateful = [call for call in calls if call.get('stateful') and call.get('summary', {}).get('status')]
    start = live['setup_decisions']
    end = start + observed['native_decisions']
    _check(len(stateful) == episode['decisions'] and len(observed['native_actions']) == end-start
           and all(call['tool'] == action['tool'] and call['ok'] is action['ledger_ok']
                   and call['summary']['status'] == action['status'] == transitions[step][1]['feedback']['status']
                   and action['native_arms'] == [command['arm'] for command in commands[step]['commands']]
                   for step, (call, action) in enumerate(zip(stateful[start:end], observed['native_actions']), start+1)),
           'Candidate native actions do not match the raw archive')

    spec = plan['witness']
    initial = _PublicObservation(where/'before', live['before'])
    final = _PublicObservation(where/'after', live['after'])
    _check(initial.state().step == (transitions[start][0] if start else reset[0])
           and final.state().step == transitions[end][0], 'Public observation does not match its native decision')
    if spec['mode'] == 'establish_dual_grasp':
        proof = _PublicObservation(where/'probe', live['probe_observations'])
        snapshot = load_snapshot((plan_path.parent/spec['continuation_snapshot']).resolve())
        guide = snapshot.get('marker_uncap')
        _check(snapshot.sha256 == spec['continuation_snapshot_sha256'] and live['probe_decisions'] in (1, 2)
               and proof.state().step == transitions[episode['decisions']][0]
               and (archive/'workspace/cell_003.py').read_text() == build_skill_cell(skill_sources(guide), guide.arguments, {}),
               'The shared public continuation probe changed')
        witness = MarkerReleaseWitness(final, RELEASE_SPEC).collect(proof)
        witness['checks']['common_probe_self_verified'] = skill_status(live['probe_feedback']) == 'verified'
    elif spec['mode'] == 'separate_cap':
        witness = MarkerReleaseWitness(initial, RELEASE_SPEC).collect(final)
    else:
        _check(spec['object_witness']['camera'] == 'overview', 'Expected the fixed overview witness')
        witness = ObjectWitness(initial, spec['object_witness'],
                                require_tcp_follow=plan['target_stage'] != 'acquire_body').collect(final)
        if spec['mode'] == 'dual_grasp_motion':
            confirm_public_dual_grasp(witness, initial.state(), final.state())
    _check(all(witness['checks'].values()) and witness['checks'] == live['witness']['checks'],
           'Independent replay of the public RGB-D evidence did not support the candidate')
    witness['checks'].update(observed['checks'])
    sources = _read(development_manifest)
    refs = {entry['episode_id']: entry for entry in sources['episodes']}
    training = [{'episode_id': ref, 'task_id': 'L2-01', 'seed': refs[ref]['seed'], 'layout_id': refs[ref]['layout_id'],
                 'initial_scene_sha256': sources['layout_fingerprints'][refs[ref]['layout_id']],
                 'trace_sha256': refs[ref]['sha256']['calls.jsonl']}
                for ref in skill.source_refs]
    outcome = {'episode_id': archive.name, 'task_id': 'L2-01', 'seed': live['seed'], 'layout_id': live['layout_id'],
               'initial_scene_sha256': scene, 'measured_initial_scene_sha256': scene,
               'trace_sha256': _hash(archive/'calls.jsonl'), 'local_status': 'verified', 'passed': True,
               'witness': witness, 'wall_s': live['wall_s'], 'model_requests': 0,
               'setup_decisions': live['setup_decisions'], 'skill_decisions': observed['native_decisions'],
               'probe_decisions': live.get('probe_decisions', 0)}
    files = ('episode.jsonl', 'calls.jsonl', 'tool_turns.json', 'generation.json', 'scene.json',
             'workspace/cell_001.py', 'workspace/cell_002.py', 'acquisition_verification/result.json')
    outcome['archive_sha256'] = {name: _hash(archive/name) for name in files}
    return {'schema_version': 1, 'evidence_kind': 'native', 'adapter': 'frozen-v0-r5-public-acquisition',
            'skill_id': skill.skill_id, 'skill_sha256': skill.sha256, 'split_sha256': _hash(plan_path),
            'protocol_sha256': _hash(protocol_path), 'development_manifest_sha256': _hash(development_manifest),
            'training_sources': training, 'developer_cases': 1, 'passed': True, 'promotable': True,
            'outcomes': [outcome]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--development-manifest', required=True, type=Path)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    skill = Library(args.library).get_candidate(_read(args.plan)['candidate_sha256'])
    report = collect(skill, args.archive, args.plan, args.development_manifest, args.protocol)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
