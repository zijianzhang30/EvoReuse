"""Check freshly extracted L2-01 candidates with the frozen native Cell path."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import time
from unittest.mock import patch

from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.object_dev import CAMERAS, _capture, _native_actions, _write
from EvoReuse.runtime.skill_cell import MOTION, build_skill_cell, execute_skill, skill_status
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library, load_snapshot
from EvoReuse.verification.marker_witness import MarkerReleaseWitness
from EvoReuse.verification.object_witness import ObjectWitness


FIXTURE_STEPS = {'acquire_body': 0, 'lift_assembly': 5, 'establish_dual_grasp': 6, 'separate_cap': 14}
RELEASE_SPEC = {'kind': 'marker_cap_separation', 'camera': 'overview', 'arm': 'left', 'brace_arm': 'right',
                'min_gap_m': .008, 'min_gap_growth_m': .006, 'body_tolerance_m': .004}
P01_SCENE = 'c8da21c2755d9691804207a73df75ed13c301d6f7e5dd43715c3a1f4866badbd'


def fixture_steps(plan):
    stage = plan['target_stage']
    default = FIXTURE_STEPS[stage]
    steps = plan.get('fixture_steps', default)
    allowed = (6, 11, 13) if stage == 'establish_dual_grasp' else (default,)
    if type(steps) is not int or steps not in allowed:
        raise ValueError('The fixture must stop before the target physical event')
    return steps


def _setup_source(plan, root):
    fixture = (root / plan['fixture_source']).read_bytes()
    if sha256(fixture).hexdigest() != plan['fixture_sha256']:
        raise ValueError('The registered stage preparation changed')
    tree = ast.parse(fixture)
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign))
    if len(assignment.targets) != 1 or assignment.targets[0].id != 'actions':
        raise ValueError('Expected the registered P01 fixture action table')
    prefix = ast.literal_eval(assignment.value)[:fixture_steps(plan)]
    return f'actions = {prefix!r}\n' + '''for tool, arm, values, status, reached in actions:
    if tool == 'move_to':
        result = robo.move_to(values[0], arm=arm, quat_wxyz=values[1])
    elif values[0] == 0:
        result = robo.set_gripper(arm, robo.CLOSE)
    else:
        result = robo.set_gripper(arm, robo.OPEN, opening=values[0])
    if result.status != status or result.reached != reached:
        raise ValueError('P01 preparation diverged from its native action log')
'''


def _run_candidate(toolkit, backend, skill, arguments, limit):
    source = build_skill_cell(skill_sources(skill), skill.arguments, arguments)
    before = backend.host.decisions
    ledger_offset = len(toolkit.robo._ledger.records)
    sandbox_offset = len(toolkit.sandbox_flags)
    native = backend._execute_tool
    attempted = 0
    refused = 0

    def guarded(name, values):
        nonlocal attempted, refused
        if name in MOTION:
            if attempted >= limit or backend.host.decisions - before >= limit:
                refused += 1
                raise ValueError('Registered candidate action budget exhausted')
            attempted += 1
        return native(name, values)

    started = time.perf_counter()
    with patch.object(backend, '_execute_tool', guarded):
        feedback = toolkit.execute_tool('python', {'code': source}).result
    actions = _native_actions(toolkit.robo._ledger.records[ledger_offset:], backend)
    decisions = backend.host.decisions - before
    return {'feedback': feedback, 'local_status': skill_status(feedback), 'native_actions': actions,
            'attempted': attempted, 'native_decisions': decisions, 'refused': refused,
            'wall_s': time.perf_counter() - started,
            'checks': {'budget_accounted': 0 < decisions <= limit and decisions == attempted == len(actions),
                       'budget_guard_clean': refused == 0,
                       'sandbox_clean': len(toolkit.sandbox_flags) == sandbox_offset,
                       'native_motion_applied': any(action['ledger_ok'] and action['status'] in
                                                    {'completed', 'executing'} for action in actions)}}


def _observation(toolkit, directory):
    frames = _capture(toolkit, directory, CAMERAS, RELEASE_SPEC)
    state = toolkit.robo.state()
    _write(directory / 'robot.json', {'step': state.step, 'arms': {
        arm: {'tcp_pos': list(state.arm(arm).tcp_pos), 'opening': state.arm(arm).gripper}
        for arm in ('left', 'right')}})
    return frames


def _qualification_witness(spec, toolkit, target):
    mode = spec['mode']
    if mode == 'separate_cap':
        return MarkerReleaseWitness(toolkit.robo, RELEASE_SPEC)
    if mode in ('object_displacement', 'dual_grasp_motion'):
        if spec['object_witness']['camera'] != 'overview':
            raise ValueError('The qualification archive uses fixed overview RGB-D')
        return ObjectWitness(toolkit.robo, spec['object_witness'], require_tcp_follow=target != 'acquire_body')
    if mode == 'establish_dual_grasp':
        return None  # Its continuation witness is initialized at the candidate's endpoint.
    raise ValueError('The local subgoal lacks an independent public witness')


def confirm_public_dual_grasp(witness, before, after):
    """Add observed jaw closure to independent relative cap/barrel motion."""
    left_before, left_after = before.arm('left').gripper, after.arm('left').gripper
    right_before, right_after = before.arm('right').gripper, after.arm('right').gripper
    witness['checks'].update(receiver_closed_on_visible_cap=.12 <= left_after <= .39
                             and left_before-left_after >= .08,
                             barrel_brace_retained=.12 <= right_after <= .39 and abs(right_before-right_after) <= .035)
    witness['measurements'].update(receiver_opening_before=left_before, receiver_opening_after=left_after,
                                   brace_opening_before=right_before, brace_opening_after=right_after)


def _common_dual_grasp_probe(toolkit, verifier):
    witness = MarkerReleaseWitness(toolkit.robo, RELEASE_SPEC)
    initial = witness.collect(toolkit.robo)
    if initial['checks']['initial_observed'] is not True:
        return initial, None
    feedback = execute_skill(toolkit, skill_sources(verifier), verifier.arguments, {}).result
    result = witness.collect(toolkit.robo)
    result['checks']['common_probe_self_verified'] = skill_status(feedback) == 'verified'
    return result, feedback


def verify_acquisition_candidate(args, toolkit, backend, plan_path, deadline):
    """Execute one pinned candidate and independently measure its object effect."""
    started = time.perf_counter()
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    root = plan_path.parent
    if (not args.smoke or args.task != 'L2-01' or args.seed != plan['seed'] or args.layout != 'baseline'
            or plan['native_layout'] != 'l2_01_p01' or args.max_decisions != 30
            or args.budget_s != 5400 or args.native_wall_s != 0
            or plan['target_stage'] not in FIXTURE_STEPS or plan['max_candidate_decisions'] != 12):
        raise ValueError('Use the registered P01 candidate-development fixture and common budgets')
    scene = initial_fingerprint(args.output, 'native_initial_poses')
    if scene != P01_SCENE:
        raise ValueError('The physical layout differs from the registered development geometry')
    spec = plan['witness']
    target = plan['target_stage']
    required_mode = target if target in ('establish_dual_grasp', 'separate_cap') else 'object_displacement'
    if target == 'establish_dual_grasp' and plan.get('target_effect') == 'closure_and_axial_probe':
        required_mode = 'dual_grasp_motion'
    if target == 'separate_cap' and plan.get('target_effect') == 'partial_axial_motion':
        required_mode = 'object_displacement'
    if spec['mode'] != required_mode:
        raise ValueError('The object witness does not measure the registered subgoal')
    skill = Library((root / plan['library']).resolve()).get_candidate(plan['candidate_sha256'])
    build_skill_cell(skill_sources(skill), skill.arguments, plan['arguments'])
    verifier = None
    if spec['mode'] == 'establish_dual_grasp':
        snapshot = load_snapshot((root / spec['continuation_snapshot']).resolve())
        if snapshot.sha256 != spec['continuation_snapshot_sha256']:
            raise ValueError('The common development-only object probe changed')
        verifier = snapshot.get('marker_uncap')

    output = args.output / 'acquisition_verification'
    output.mkdir()
    (output/'plan.json').write_bytes(raw)
    prep = toolkit.execute_tool('python', {'code': _setup_source(plan, root)}).result
    _write(output/'setup_feedback.json', prep)
    result = {'schema_version': 1, 'skill_id': skill.skill_id, 'skill_sha256': skill.sha256,
              'plan_sha256': sha256(raw).hexdigest(), 'task_id': 'L2-01', 'layout_id': 'l2_01_p01',
              'seed': args.seed, 'initial_scene_sha256': scene, 'setup_decisions': backend.host.decisions,
              'target_stage': plan['target_stage'], 'model_requests': 0, 'passed': False}
    if any(key in prep for key in ('exception', 'error', 'episode_finished')):
        result['status'] = 'fixture_failed'
    else:
        before = toolkit.robo.state()
        result['before'] = _observation(toolkit, output/'before')
        try:
            witness = _qualification_witness(spec, toolkit, target)
            candidate = _run_candidate(toolkit, backend, skill, plan['arguments'], plan['max_candidate_decisions'])
            result['candidate'] = candidate
            result['after'] = _observation(toolkit, output/'after')
            if verifier is not None:
                if candidate['local_status'] == 'verified' and all(candidate['checks'].values()):
                    result['witness'], probe = _common_dual_grasp_probe(toolkit, verifier)
                    result['probe_feedback'] = probe
                    result['probe_observations'] = _observation(toolkit, output/'probe')
                    result['probe_decisions'] = backend.host.decisions - result['setup_decisions'] - candidate['native_decisions']
            else:
                result['witness'] = witness.collect(toolkit.robo)
                if spec['mode'] == 'dual_grasp_motion':
                    confirm_public_dual_grasp(result['witness'], before, toolkit.robo.state())
            result['passed'] = (candidate['local_status'] == 'verified' and all(candidate['checks'].values())
                                and bool(result.get('witness')) and all(result['witness']['checks'].values()))
            result['status'] = 'verified' if result['passed'] else 'local_verification_failed'
        except (ValueError, TypeError, OSError) as exc:
            result.update(status='public_witness_error', error=str(exc)[:400])
    result['wall_s'] = time.perf_counter() - started
    _write(output/'result.json', result)
    return {'runtime': 'none', 'status': 'engineering_check', 'evoreuse_acquisition_passed': result['passed']}
