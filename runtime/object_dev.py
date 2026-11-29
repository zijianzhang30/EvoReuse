"""Run a public-observation physical skill check inside one native V0 episode."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from EvoReuse.runtime.native_dev import sha
from EvoReuse.runtime.skill_cell import MOTION, build_skill_cell, execute_skill, skill_status
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library
from EvoReuse.verification.marker_witness import KIND as MARKER_KIND, MarkerReleaseWitness, validate_marker_witness
from EvoReuse.verification.object_witness import ObjectWitness, validate_object_witness


CAMERAS = ('overview', 'left_wrist', 'right_wrist')
PIXEL_FIELDS = {'public_frame_sha256', 'object_pixel', 'anchor_pixel'}
DIGEST = re.compile(r'[0-9a-f]{64}\Z')


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')


def _capture(toolkit, directory, cameras, witness=None):
    directory.mkdir(exist_ok=False)
    frames = {}
    for camera in cameras:
        rgb = toolkit.robo.image(camera)
        path = directory/f'{camera}.png'
        Image.fromarray(rgb).save(path)
        frames[camera] = {'file':str(path.name),'sha256':sha(path),'shape':list(rgb.shape)}
        if witness is not None and witness['camera'] == camera:
            state = toolkit.robo.state()
            depth = directory / f'{camera}.depth.npy'
            np.save(depth, toolkit.robo.depth(camera), allow_pickle=False)
            geometry = directory / f'{camera}.geometry.json'
            tcp = list(state.arm(witness['arm']).tcp_pos)
            if witness.get('kind') == MARKER_KIND:
                brace = witness['brace_arm']
                tcp = {witness['arm']: tcp, brace: list(state.arm(brace).tcp_pos)}
            _write(geometry, {'camera_meta':toolkit.robo.camera_meta(camera), 'step':state.step,
                              'tcp_xyz':tcp})
            if toolkit.robo.state().step != state.step:
                raise ValueError('Control tick changed while archiving the public RGB-D frame')
            frames[camera].update(depth_file=depth.name,depth_sha256=sha(depth),
                                  geometry_file=geometry.name,geometry_sha256=sha(geometry))
    _write(directory/'observations.json',frames)
    return frames


def _settings(path, deadline):
    while time.perf_counter() < deadline:
        if path.is_file():
            with path.open('rb') as stream:
                data = stream.read(4097)
            if len(data) > 4096:
                raise ValueError('Public pixel registration exceeds 4 KB')
            settings = json.loads(data)
            if not isinstance(settings, dict) or set(settings) != PIXEL_FIELDS:
                raise ValueError('Public registration must contain only the frame SHA-256 and two pixels')
            return settings
        time.sleep(0.35)
    return None


def _registered_skill(plan, plan_path, backend):
    digest = plan.get('candidate_sha256')
    spec = plan.get('witness')
    marker = isinstance(spec, dict) and spec.get('kind') == MARKER_KIND
    if marker:
        validate_marker_witness(spec)
        if (plan['task'] != 'L2-01' or plan.get('native_layout') != 'l2_01_p01'
                or plan.get('verification_scope') != 'engineering_same_p01_layout'
                or set(plan['manipulation_arms']) != {spec['arm'], spec['brace_arm']}
                or any(backend.arms.get(role) not in backend.host.config.arms
                       for role in plan['manipulation_arms'])):
            raise ValueError('The marker witness requires the registered native P01 engineering fixture')
    if digest is None:
        return None, spec if marker else None, None
    if not isinstance(digest, str) or DIGEST.fullmatch(digest) is None:
        raise ValueError('Pin the exact candidate SHA-256 in the development plan')
    arguments = plan.get('arguments')
    if (not isinstance(spec, dict) or set(spec) & {'object_pixel', 'anchor_pixel'}
            or not isinstance(arguments, dict) or spec.get('camera') not in CAMERAS):
        raise ValueError('Pin witness camera, tolerances, displacement and skill arguments before preparation')
    if not marker:
        validate_object_witness({**spec, 'object_pixel': (0, 0), 'anchor_pixel': (100, 100)})
    arm = spec['arm']
    if (arm not in plan['manipulation_arms'] or backend.arms.get(arm) not in backend.host.config.arms
            or arguments.get('arm', arm) != arm):
        raise ValueError('Witness and skill must use the registered native manipulation arm')
    offsets = ('dx_m', 'dy_m', 'dz_m')
    if not marker and any(key in arguments for key in offsets):
        if tuple(arguments.get(key) for key in offsets) != tuple(spec['delta_xyz_m']):
            raise ValueError('Skill offsets must match the registered witness displacement')
    if marker and (arguments.get('pull_arm', arm) != arm
                   or arguments.get('brace_arm', spec['brace_arm']) != spec['brace_arm']):
        raise ValueError('The candidate manipulator roles conflict with the registered marker witness')
    limit = plan.get('max_skill_actions')
    if type(limit) is not int or limit <= 0:
        raise ValueError('Pin a positive native skill action budget before preparation')
    library = Library((plan_path.parent / plan['library']).resolve())
    skill = library.get_candidate(digest)
    build_skill_cell(skill_sources(skill), skill.arguments, arguments)
    return skill, spec, arguments


def _roles(tool, arguments):
    if tool == 'move_synchronized':
        return ('left', 'right') if 'left' in arguments and 'right' in arguments else ()
    arm = arguments.get('arm')
    return (arm,) if arm in ('left', 'right') else ()


def _native_actions(records, backend):
    actions = []
    for record in records:
        if record.stateful:
            roles = _roles(record.tool, record.kwargs)
            actions.append({'tool': record.tool, 'roles': roles, 'native_arms': tuple(backend.arms.get(a) for a in roles),
                            'status': record.summary.get('status'), 'reached': record.summary.get('reached'),
                            'ledger_ok': record.ok, 'error': record.error})
    return actions


def _run_registered_skill(toolkit, backend, skill, arguments, arm, limit, *, marker=False):
    calls, refused = [], []
    execute = backend._execute_tool
    decision_start = backend.host.decisions
    ledger_start = len(toolkit.robo._ledger.records)
    flags_start = len(toolkit.sandbox_flags)

    def guarded(name, values):
        if name in MOTION:
            roles = _roles(name, values)
            reason = None
            if roles != (arm,):
                reason = 'Motion is outside the registered skill arm'
            elif len(calls) >= limit or backend.host.decisions - decision_start >= limit:
                reason = 'Registered skill action budget exhausted'
            if reason is not None:
                refused.append({'tool': name, 'roles': roles, 'reason': reason})
                raise ValueError(reason)
            calls.append(name)
        return execute(name, values)

    with patch.object(backend, '_execute_tool', guarded):
        feedback = execute_skill(toolkit, skill_sources(skill), skill.arguments, arguments).result
    records = toolkit.robo._ledger.records[ledger_start:]
    actions = _native_actions(records, backend)
    decisions = backend.host.decisions - decision_start
    terminal_move = False
    if marker and actions and backend.solved():
        last = next(record for record in reversed(records) if record.stateful)
        summary = last.summary
        terminal_move = (last.tool == 'move_to' and summary.get('status') == 'executing'
                         and summary.get('terminated') is True and summary.get('truncated') is False
                         and summary.get('blocked') is False and summary.get('reached') is False
                         and type(summary.get('steps_used')) is int and summary['steps_used'] > 0)
        if terminal_move:
            actions[-1]['native_terminal_completion'] = True
    checks = {
        'skill_native_budget_accounted': 0 < decisions <= limit and decisions == len(actions) == len(calls),
        'skill_native_arm_scope': not refused and bool(actions) and all(
            action['native_arms'] == (backend.arms[arm],) for action in actions),
        'skill_native_actions_accepted': bool(actions) and all(
            action['ledger_ok'] is True and action['error'] is None
            and ((terminal_move and index == len(actions) - 1)
                 or (action['status'] == 'completed'
                     and (action['tool'] not in ('move_to', 'move_joints', 'move_synchronized')
                          or action['reached'] is True)))
            for index, action in enumerate(actions)),
        'skill_sandbox_clean': len(toolkit.sandbox_flags) == flags_start,
    }
    return feedback, actions, refused, decisions, checks


def _finish(output, status, *, phase, passed=False):
    status.update(passed=passed, local_status=phase)
    _write(output / 'result.json', status)
    return {'runtime': 'none', 'status': 'engineering_check', 'evoreuse_object_passed': passed}


def verify_object(args, toolkit, backend, plan_path, deadline):
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if not args.smoke or (args.task, args.seed, args.layout) != (plan['task'], plan['seed'], plan['layout']):
        raise ValueError('Object verification needs the registered native engineering scene')
    output = args.output / 'object_verification'
    output.mkdir()
    (output / 'plan.json').write_bytes(plan_bytes)
    started = time.perf_counter()
    root = plan_path.parent
    setup = (root / plan['setup_cell']).resolve().read_bytes()
    if sha256(setup).hexdigest() != plan['setup_sha256']:
        raise ValueError('Public preparation Cell changed')
    initial_rgb = sha(args.output / 'initial/overview.png')
    if initial_rgb in plan['training_initial_public_sha256']:
        raise ValueError('Development reset matches a training frame')
    skill, spec, arguments = _registered_skill(plan, plan_path, backend)
    marker = spec is not None and spec.get('kind') == MARKER_KIND
    if skill is not None and not marker:
        wait_s = plan.get('operator_timeout_s', 300)
        if type(wait_s) not in (int, float) or not math.isfinite(wait_s) or wait_s <= 0:
            raise ValueError('Public pixel registration timeout must be finite and positive')
    initial_decisions = backend.host.decisions
    setup_offset = len(toolkit.robo._ledger.records)
    setup_result = toolkit.execute_tool('python', {'code': setup.decode('utf-8')}).result
    setup_decisions = backend.host.decisions - initial_decisions
    setup_actions = _native_actions(toolkit.robo._ledger.records[setup_offset:], backend)
    _write(output / 'setup_result.json', setup_result)
    setup_arms = {backend.arms[arm] for arm in plan['manipulation_arms'] if arm in backend.arms}
    setup_audited = setup_decisions == len(setup_actions) and all(
        action['ledger_ok'] is True and action['error'] is None and action['native_arms']
        and set(action['native_arms']) <= setup_arms and action['status'] in ('completed', 'rejected')
        for action in setup_actions)
    status = {'task': args.task, 'seed': args.seed, 'layout': args.layout, 'setup_decisions': setup_decisions,
              'setup_wall_s': time.perf_counter() - started, 'setup_sha256': plan['setup_sha256'],
              'setup_native_actions': setup_actions, 'setup_native_actions_accounted': setup_audited,
              'plan_sha256': sha256(plan_bytes).hexdigest(), 'initial_public_rgb_sha256': initial_rgb,
              'same_task_seen_in_extraction': args.task in plan['training_tasks']}
    if (not setup_audited or toolkit.sandbox_flags
            or any(setup_result.get(key) for key in ('exception', 'error', 'episode_finished'))):
        return _finish(output, status, phase='setup_failed')
    frames = _capture(toolkit, output / 'before', CAMERAS, spec)
    status['public_frames_before'] = frames
    if skill is not None:
        status.update(skill_id=skill.skill_id, skill_sha256=skill.sha256, arguments=arguments,
                      registered_witness=spec, max_skill_actions=plan['max_skill_actions'])
    _write(output / 'ready.json', {**status, 'public_frames': frames, 'candidate_pinned': skill is not None})
    if skill is None:
        return _finish(output, status, phase='preparation_only')

    try:
        if marker:
            settings = {'method': 'automatic_fixed_overview', 'public_frame_sha256': frames[spec['camera']]['sha256']}
            witness = MarkerReleaseWitness(toolkit.robo, spec)
        else:
            until = min(deadline, time.perf_counter() + wait_s)
            settings = _settings(output / 'witness_input.json', until)
            if settings is None:
                return _finish(output, status, phase='no_public_witness_registered')
            if settings['public_frame_sha256'] != frames[spec['camera']]['sha256']:
                raise ValueError('Witness references a different public pre-skill frame')
            witness_config = {**spec, **{key: settings[key] for key in ('object_pixel', 'anchor_pixel')}}
            witness = ObjectWitness(toolkit.robo, witness_config)
    except (ValueError, OSError, TypeError) as error:
        status['error'] = str(error)[:320]
        return _finish(output, status, phase='invalid_public_witness_registration')
    status['witness_registration'] = settings
    initial_check = witness.collect(toolkit.robo)
    if initial_check['checks']['initial_observed'] is not True:
        status['witness'] = initial_check
        return _finish(output, status, phase='initial_witness_unobservable')

    first_frame_to_skill_s = time.perf_counter() - started
    skill_started = time.perf_counter()
    feedback, actions, refused, action_count, native_checks = _run_registered_skill(
        toolkit, backend, skill, arguments, spec['arm'], plan['max_skill_actions'], marker=marker)
    skill_s = time.perf_counter() - skill_started
    observations = witness.collect(toolkit.robo)
    observations['checks'].update(native_checks)
    after = _capture(toolkit, output / 'after', CAMERAS, spec)
    phase_state = skill_status(feedback)
    independent = all(value is True for value in observations['checks'].values())
    status.update(independent_witness_passed=independent, witness=observations, public_frames_after=after,
                  skill_decisions=action_count, skill_wall_s=skill_s, skill_native_actions=actions,
                  refused_skill_actions=refused,
                  setup_to_skill_start_s=first_frame_to_skill_s,
                  total_verification_wall_s=time.perf_counter() - started)
    if marker:
        status['native_goal_reached'] = backend.solved()
    _write(output / 'skill_cell_feedback.json', feedback)
    return _finish(output, status, phase=phase_state, passed=phase_state == 'verified' and independent)
