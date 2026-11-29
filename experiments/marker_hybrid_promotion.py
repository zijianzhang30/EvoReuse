"""Recompute an L2-01 hybrid promotion receipt from native and public archives."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import numpy as np

from EvoReuse.experiments.marker_cap_trial import FIXTURE_DECISIONS, FIXTURE_SHA, SKILL_DECISIONS, fixture_cell
from EvoReuse.experiments.marker_hybrid_trial import EFFORT, MODEL, PURPOSE
from EvoReuse.experiments.marker_hybrid_witness import MarkerHybridWitness
from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.acquisition_dev import P01_SCENE
from EvoReuse.runtime.skill_cell import build_skill_cell, skill_status
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library
from EvoReuse.verification.acquisition_report import _PublicObservation
from EvoReuse.verification.object_report import _episode_trace, _file, _read, _require, _rows
from EvoReuse.verification.split import digest_file


KNOWN_TRAINING_EPISODE = 'L2-01_acq_qual_C_dual_probe_seed52_20261128'
KNOWN_TRAINING_LOG = 'aced67343328b32f83c4c41209d76cc07dd0265206f07145779ff75a2eedb686'


def _state(tick, observation, profile, receiver):
    lower, upper = profile['gripper']['width_limits_m']
    _require(upper > lower, 'Invalid native public jaw calibration')
    receiver_pair = {'left': receiver, 'right': 'right' if receiver == 'left' else 'left'}
    arms = {}
    for role, native in receiver_pair.items():
        arm = observation['robot'][native]
        opening = np.clip((arm['gripper_width_m']-lower)/(upper-lower), 0., 1.)
        arms[role] = SimpleNamespace(tcp_pos=arm['tcp_pose_world_wxyz'][:3], gripper=float(opening))
    return SimpleNamespace(step=tick, arm=arms.__getitem__)


def _check_state(stage, actual, native):
    _require(actual.step == native.step and all(
        np.allclose(actual.arm(side).tcp_pos, native.arm(side).tcp_pos, rtol=0, atol=1e-6)
        and abs(actual.arm(side).gripper-native.arm(side).gripper) <= 1e-6
        for side in ('left', 'right')), f'{stage}: public capture differs from native measured state')


def _capture(archive, phase, frames):
    where = archive/'hybrid_grasp'/phase
    _require(_read(where, 'observations.json') == frames, f'{phase}: public capture manifest differs')
    public = _PublicObservation(where, frames)
    properties = frames['overview']
    paths = ('observations.json', 'robot.json', properties['file'], properties['depth_file'],
             properties['geometry_file'])
    return public, {str((where/name).relative_to(archive)): digest_file(_file(where, name)) for name in paths}


def _outcome(skill, archive, registered_plan):
    root = archive/'hybrid_grasp'
    native, generation, live, plan = (_read(archive, p) for p in (
        'result.json', 'generation.json', 'hybrid_grasp/result.json', 'hybrid_grasp/plan.json'))
    plan_digest = digest_file(registered_plan)
    _require(registered_plan.read_bytes() == (root/'plan.json').read_bytes()
             and plan_digest == live['plan_sha256'] and plan['purpose'] == PURPOSE
             and plan['candidate_sha256'] == live['candidate_sha256'] == skill.sha256
             and live['skill_id'] == skill.skill_id and plan['seed'] == live['seed'],
             'Candidate identity differs from the pretrial registration')
    _require(live['passed'] is True and live['status'] == 'verified'
             and live['full_task_terminal'] is False
             and generation['status'] == native['status'] == 'engineering_check'
             and generation['evoreuse_hybrid_grasp_passed'] is True
             and generation['r5_api_profile'] == 'pyrualean-r5-api-v0'
             and native['mode'] == 'simulation' and native['task_id'] == 'L2-01_v3'
             and native['task_evaluated'] is False and native.get('error') is None,
             'No passing public L2-01 hybrid engineering run to promote')
    scene = initial_fingerprint(archive, 'native_initial_poses')
    _require(scene == plan['scene_sha256'] == live['scene_sha256'] == P01_SCENE
             and plan['fixture_sha256'] == FIXTURE_SHA and plan['layout_id'] == 'l2_01_p01'
             and plan['fixture_decisions'] == live['setup_decisions'] == FIXTURE_DECISIONS
             and plan['skill_decisions'] == SKILL_DECISIONS
             and live['fixture_checks'] and all(check is True for check in live['fixture_checks'].values()),
             'Development fixture or scene identity does not reconcile')
    localization = live['localization']
    telemetry = live['model_telemetry']
    _require(localization['status'] == 'selected' and len(localization['metadata']['thread_ids']) == 1
             and generation['thread_ids'] == localization['metadata']['thread_ids']
             and telemetry['effective_models'] == [MODEL] and telemetry['effective_efforts'] == [EFFORT]
             and live['model_python_cells'] == 0,
             'Unattested localization model, session or scope')
    arguments = localization['arguments']
    if plan.get('perception'):
        refinement = _read(root, 'mask_refinement/refinement.json')
        _require(refinement == live['refinement'] and refinement['status'] == 'refined',
                 'Recorded refined arguments differ from the approved public sensing result')
        arguments = refinement['arguments']
    expected_cell = build_skill_cell(skill_sources(skill), skill.arguments, arguments)
    candidate = live['candidate']
    _require(skill_status(candidate['feedback']) == candidate['local_status'] == 'verified'
             and (archive/'workspace/cell_001.py').read_text() == fixture_cell()
             and (archive/'workspace/cell_002.py').read_text() == expected_cell
             and candidate['checks'] and all(check is True for check in candidate['checks'].values()),
             'Executed Cells or candidate verdict differ from the registered Skill')
    motions = candidate['native_decisions']
    _require(0 < motions <= SKILL_DECISIONS and motions == candidate['attempted']
             and candidate['refused'] == 0 and FIXTURE_DECISIONS+motions == native['decisions'],
             'Native decision budget or action counts do not reconcile')
    end = native['decisions']
    _, actions, transitions = _episode_trace(archive, end)
    turns = _read(archive, 'tool_turns.json')
    _require(len(turns) == 2 and all(turn['tool'] == 'python' and turn['ok'] is True
                                    and turn['sandbox_flags'] == [] for turn in turns),
             'Native Cell ledger shows unexpected or sandbox-rejected execution')
    calls = [row for row in _rows(archive, 'calls.jsonl') if row['stateful'] and row['summary'].get('status')]
    records = candidate['native_actions']
    _require(len(calls) == end and len(records) == motions, 'Native calls are missing or duplicated')
    receiver = None
    for step, (call, recorded) in enumerate(zip(calls[FIXTURE_DECISIONS:], records), FIXTURE_DECISIONS+1):
        command, = actions[step]['commands']
        native_role = command['arm']
        receiver = receiver or native_role
        _require(native_role in ('left', 'right') and native_role == receiver
                 and recorded['native_arms'] == [native_role] and recorded['roles'] == ['left']
                 and call['tool'] == recorded['tool'] in ('set_gripper', 'move_to')
                 and call['kwargs']['arm'] == 'left' and call['ok'] is recorded['ledger_ok'] is True
                 and call['error'] is None and recorded['error'] is None
                 and call['summary']['status'] == recorded['status'] == transitions[step][1]['feedback']['status'],
                 f'Native action {step} conflicts with the Skill ledger')
    closure, = live['closing_attempts']
    close_step = closure['native_decision']
    close_call = calls[close_step-1]
    _require(closure['index'] == 1 and closure['status'] == 'completed'
             and close_step == end-1 and close_step > FIXTURE_DECISIONS+1
             and close_call['tool'] == 'set_gripper' and close_call['kwargs']['opening'] == 0
             and close_call['summary']['status'] == 'completed'
             and calls[-1]['tool'] == 'move_to' and calls[-1]['summary']['reached'] is True,
             'A fresh native closure and one accepted proof move are required')

    before, before_hash = _capture(archive, 'before', live['before'])
    closed, close_hash = _capture(archive, 'close_01', closure['frames'])
    after, after_hash = _capture(archive, 'after', live['after'])
    profile = tomllib.loads(_file(archive, 'robot_profile.toml').read_text())
    native_states = {step: _state(*transitions[step][:2], profile, receiver)
                     for step in (FIXTURE_DECISIONS, close_step-1, close_step, end)}
    _require(closure['preclose_step'] == native_states[close_step-1].step,
             'Preclose measured state is not the native step immediately before closing')
    for label, observation, step in (('before', before, FIXTURE_DECISIONS), ('close', closed, close_step),
                                     ('after', after, end)):
        _check_state(label, observation.state(), native_states[step])
    witness = MarkerHybridWitness(before)
    _require(witness.observe_preclose(SimpleNamespace(state=lambda: native_states[close_step-1]))
             and witness.observe_close(closed), 'Fresh receiver closure did not replay from raw public evidence')
    proof = witness.collect(after)
    _require(proof['status'] == 'verified' and all(proof['checks'].values())
             and live['witness']['status'] == 'verified' and proof['checks'] == live['witness']['checks'],
             'Independent public measurements did not replay all physical checks')
    proof['checks'].update(candidate['checks'])
    core = ('episode.jsonl', 'calls.jsonl', 'result.json', 'generation.json', 'tool_turns.json', 'scene.json',
            'robot_profile.toml', 'workspace/cell_001.py', 'workspace/cell_002.py',
            'hybrid_grasp/plan.json', 'hybrid_grasp/result.json', 'hybrid_grasp/landmarks/landmarks.json')
    artifacts = {name: digest_file(_file(archive,name)) for name in core}
    artifacts.update(before_hash, close_hash, after_hash)
    if plan.get('perception'):
        for name in ('refinement.json', 'predictions.json'):
            relative = f'hybrid_grasp/mask_refinement/{name}'
            artifacts[relative] = digest_file(_file(archive, relative))
    return {'episode_id': archive.name, 'task_id': 'L2-01', 'seed': live['seed'], 'layout_id': plan['layout_id'],
            'initial_scene_sha256': scene, 'measured_initial_scene_sha256': scene,
            'trace_sha256': artifacts['calls.jsonl'], 'archive_sha256': artifacts,
            'plan_sha256': plan_digest, 'local_status': 'verified', 'passed': True, 'witness': proof,
            'skill_decisions': motions, 'setup_decisions': FIXTURE_DECISIONS,
            'model_requests': telemetry.get('gpt_request_attempts'), 'wall_s': live['wall_s']}


def collect(skill, trials, minimum_passing, prior_libraries=()):
    """Return a Library-compatible receipt after independent public replay."""
    results = [_outcome(skill, archive.resolve(), plan.resolve()) for archive, plan in trials]
    _require(type(minimum_passing) is int and minimum_passing > 0 and len(results) >= minimum_passing
             and len({row['episode_id'] for row in results}) == len(results)
             and len({row['seed'] for row in results}) == len(results),
             'Insufficient distinct verified development resets for this receipt')
    evidence = json.loads(skill.read('evidence.json'))
    lineage = {skill.sha256}
    while 'historical_reference' not in evidence:
        parent_hash = evidence.get('parent_sha256')
        if not isinstance(parent_hash, str) or parent_hash in lineage:
            raise ValueError('The candidate has no acyclic development source lineage')
        lineage.add(parent_hash)
        for library in prior_libraries:
            try:
                parent = library.get_candidate(parent_hash)
            except (KeyError, FileNotFoundError):
                continue
            if parent.skill_id != skill.skill_id:
                raise ValueError('The parent candidate refers to a different Skill')
            evidence = json.loads(parent.read('evidence.json'))
            break
        else:
            raise ValueError('The genesis candidate is missing from its pinned development libraries')
    previous = evidence['historical_reference']
    _require(previous['episode_id'] == KNOWN_TRAINING_EPISODE
             and previous['episode_sha256'] == KNOWN_TRAINING_LOG,
             'The finite historical motion prior differs from its known development trace')
    split = sha256(json.dumps(sorted(row['plan_sha256'] for row in results), separators=(',', ':')).encode()).hexdigest()
    return {'schema_version': 1, 'evidence_kind': 'native', 'adapter': 'frozen-v0-r5-hybrid-grasp-public-replay',
            'split_sha256': split, 'split_scope': 'engineering_same_p01_layout',
            'skill_id': skill.skill_id, 'skill_sha256': skill.sha256, 'developer_cases': len(results),
            'unique_developer_layouts': 1, 'passed': True, 'promotable': True,
            'training_sources': [{'episode_id': KNOWN_TRAINING_EPISODE, 'task_id': 'L2-01', 'seed': 52,
                                  'layout_id': 'l2_01_p01', 'initial_scene_sha256': P01_SCENE,
                                  'episode_log_sha256': KNOWN_TRAINING_LOG}],
            'outcomes': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--candidate-sha256', required=True)
    parser.add_argument('--trial', nargs=2, metavar=('ARCHIVE', 'REGISTERED_PLAN'), type=Path,
                        action='append', required=True)
    parser.add_argument('--minimum-passing', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    skill = Library(args.library).get_candidate(args.candidate_sha256)
    receipt = collect(skill, args.trial, args.minimum_passing)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(receipt, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
