"""Collect a promotion-compatible report from trusted native engineering archives.

This command remeasures public RGB-D evidence and never promotes a candidate.
Archive hashes record provenance. They do not authenticate an archive's author.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from PIL import Image

from EvoReuse.runtime.skill_cell import SIGNATURES, build_skill_cell, skill_status
from EvoReuse.skills.library import Library
from .marker_witness import CHECKS as MARKER_CHECKS, MarkerReleaseWitness, validate_marker_witness
from .object_witness import CHECKS, ObjectWitness, validate_object_witness
from .split import IDENTITY, SHA256, Split, _validate_case, attest_sources, digest_file, load_split
from .witness import _unit_quaternion, xyz_vector


ACTION_KINDS = {'move_to': 'cartesian_pose', 'move_joints': 'joint_position',
                'gripper': 'gripper', 'set_gripper': 'gripper'}
NATIVE_CHECKS = ('skill_native_budget_accounted', 'skill_native_arm_scope',
                 'skill_native_actions_accepted', 'skill_sandbox_clean')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _file(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    _require(not relative.is_absolute() and path.is_relative_to(root) and path.is_file(),
             f'Missing or out-of-archive evidence: {name}')
    return path


def _read(root, name):
    with _file(root, name).open('rb') as stream:
        data = stream.read(2_000_001)
    _require(len(data) <= 2_000_000, f'JSON evidence exceeds the archive size limit: {name}')
    return json.loads(data)


def _rows(root, name):
    with _file(root, name).open('rb') as stream:
        for index in range(250_000):
            line = stream.readline(1_000_001)
            if not line:
                return
            _require(len(line) <= 1_000_000, f'Archive evidence line exceeds the size limit: {name}')
            yield json.loads(line)
        raise ValueError(f'Too many archive evidence rows: {name}')


def _layout_family(layout):
    if re.fullmatch(r'seed[0-9]+', layout):
        return 'baseline'
    if re.fullmatch(r'l2_p01_seed[0-9]+', layout):
        return 'l2_p01'
    return layout


def _layout_ids(layout, seed):
    _require(layout in ('baseline', 'l2_p01'), f'Unrecognized native object development layout: {layout}')
    return {layout, f'seed{seed}' if layout == 'baseline' else f'{layout}_seed{seed}'}


def _episode_trace(root, total):
    tick, reset = 0, None
    commands, observations = {}, {}
    for event in _rows(root, 'episode.jsonl'):
        kind = event.get('event')
        if kind == 'physics':
            tick = event['tick']
        elif kind == 'reset':
            _require(reset is None, 'Native archive contains more than one reset')
            reset = (tick, event['observation'])
        elif kind in ('decision', 'transition', 'action_rejected'):
            step = event['step']
            target = commands if kind == 'decision' else observations
            _require(type(step) is int and step not in target and 1 <= step <= total,
                     'Unexpected or duplicate native decision index')
            target[step] = event['action'] if kind == 'decision' else (
                tick, event['observation'], event['action'], (event.get('evaluation') or {}).get('status'))
    _require(reset is not None and set(commands) == set(observations) == set(range(1, total + 1)),
             'Native decision and feedback sequences are incomplete')
    for step, command in commands.items():
        _require(command == observations[step][2], 'Native action and transition metadata disagree')
    return reset, commands, observations


def _native_checks(root, status, cell, total, start, limit, arm, commands, observations, *, marker=False):
    _require(type(limit) is int and 0 < total - start <= limit and status['refused_skill_actions'] == [],
             'Skill motion exceeded the registered budget or had a refused request')
    calls = [row for row in _rows(root, 'calls.jsonl') if row.get('stateful') is True]
    declared = status['setup_native_actions'] + status['skill_native_actions']
    _require(len(calls) == len(declared) == total and len(status['setup_native_actions']) == start,
             'Archived call ledger does not reconcile setup and skill decisions')
    _require(cell.get('sandbox_flags', []) == [] and not any(cell.get(key) for key in ('error', 'exception', 'episode_finished')),
             'Skill cell contains an error or sandbox event')
    turns = _read(root, 'tool_turns.json')
    _require(isinstance(turns, list) and len(turns) == 2 and all(
        turn.get('tool') == 'python' and turn.get('ok') is True and turn.get('sandbox_flags') == [] for turn in turns),
        'Official toolkit did not record two clean preparation and skill cells')
    native_arm = None
    for step, (call, action) in enumerate(zip(calls, declared), start=1):
        summary = call['summary']
        feedback = observations[step][1]['feedback']['status']
        arms = [command['arm'] for command in commands[step]['commands']]
        _require(call['tool'] == action['tool'] and call['ok'] is action['ledger_ok'] is True
                 and call.get('error') is None and action.get('error') is None
                 and summary.get('status') == action['status'] == feedback and arms == action['native_arms'],
                 'Native phase ledger conflicts with the archived controller evidence')
        if step <= start:
            _require(feedback in ('completed', 'rejected'), 'Incomplete or invalid native preparation')
            continue
        _require(action['roles'] == [arm] and call['kwargs'].get('arm') == arm and len(arms) == 1,
                 'A skill action used a different native arm')
        native_arm = native_arm or arms[0]
        motion = call['tool'] in ('move_to', 'move_joints')
        terminated = action.get('native_terminal_completion', False)
        _require(type(terminated) is bool, 'Invalid native terminal completion flag')
        if terminated:
            _require(marker and step == total and call['tool'] == 'move_to' and feedback == 'executing'
                     and observations[step][3] == 'succeeded' and status['native_goal_reached'] is True
                     and summary.get('terminated') is True and summary.get('truncated') is False
                     and summary.get('blocked') is False
                     and summary.get('reached') is action.get('reached') is False
                     and type(summary.get('steps_used')) is int and summary['steps_used'] > 0
                     and (step < 2 or summary['steps_used'] == observations[step][0] - observations[step - 1][0]),
                     'Incomplete motion was not cut short by this final native success')
        _require(native_arm in ('left', 'right') and arms == [native_arm]
                 and call['tool'] in ACTION_KINDS
                 and commands[step]['commands'][0]['kind'] == ACTION_KINDS[call['tool']]
                 and (terminated or (feedback == 'completed'
                                     and (not motion or summary.get('reached') is action.get('reached') is True))),
                 'A skill action lacks independent native completion or arrival evidence')
    return native_arm, dict.fromkeys(NATIVE_CHECKS, True)


def _transform(pose):
    xyz = xyz_vector(pose[:3])
    w, x, y, z = _unit_quaternion(pose[3:])
    matrix = np.eye(4)
    matrix[:3, :3] = [[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]]
    matrix[:3, 3] = xyz
    return matrix


class _ArchivedObservation:
    """Only the public observation surface consumed by ObjectWitness."""

    def __init__(self, root, camera, native_camera, phase, frame_meta, endpoint, role, native_arm, *, brace=None):
        self.tick, observation = endpoint[:2]
        self.tcp = xyz_vector(observation['robot'][native_arm]['tcp_pose_world_wxyz'][:3])
        self.arms = {role: self.tcp}
        if brace:
            brace_role, brace_native = brace
            self.arms[brace_role] = xyz_vector(observation['robot'][brace_native]['tcp_pose_world_wxyz'][:3])
        rows = [row for row in observation['rgb'] if row['camera'] == native_camera]
        _require(len(rows) == 1, 'The registered public camera capture is missing or duplicated')
        row = rows[0]
        rgb_name = f'object_verification/{phase}/{camera}.png'
        rgb_file = _file(root, rgb_name)
        _require(frame_meta['file'] == f'{camera}.png' and digest_file(rgb_file) == frame_meta['sha256'],
                 'Public observation frame does not match its archived fingerprint')
        self.rgb = self._image(rgb_file)
        raw_rgb = root / row['path']
        if raw_rgb.exists():
            _require(np.array_equal(self.rgb, self._image(_file(root, row['path']))),
                     'Public PNG does not match the native recorded RGB frame')
        self.evidence = {rgb_name: frame_meta['sha256']}
        if {'depth_file', 'geometry_file', 'depth_sha256', 'geometry_sha256'} & frame_meta.keys():
            depth_path = self._sidecars(root, camera, phase, frame_meta, role, row.get('calibration'))
        else:
            depth_path = self._recorded_depth(root, row)
        _require(depth_path.stat().st_size <= 66_000_000, 'Archived depth array exceeds the capture size limit')
        self.z = np.load(depth_path, allow_pickle=False)
        _require(isinstance(self.z, np.ndarray) and self.z.dtype == np.dtype('<f4')
                 and self.z.shape == self.rgb.shape[:2] == (row['height'], row['width'])
                 and list(self.rgb.shape) == frame_meta['shape'], 'Archived camera and depth sizes disagree')
        _require(self.fx > 0 and self.fy > 0, 'Expected positive camera focal lengths')

    def _recorded_depth(self, root, row):
        depth, calibration = row['depth'], row['calibration']
        _require(depth['aligned_to'] == 'rgb' and depth['quantity'] == 'optical_axis_z' and depth['unit'] == 'm'
                 and depth['capture_id'] == calibration['capture_id']
                 and depth['resolution'] == calibration['resolution'] == [row['width'], row['height']]
                 and math.isclose(depth['time_s'], row['time_s'], rel_tol=0, abs_tol=1e-9)
                 and math.isclose(calibration['simulation_time_s'], row['time_s'], rel_tol=0, abs_tol=1e-9)
                 and not any(calibration.get('distortion', ())), 'Archived RGB-D calibration/time pairing is invalid')
        self.fx, self.fy, self.cx, self.cy = calibration['intrinsics_fx_fy_cx_cy']
        self.pose = _transform(calibration['T_world_camera_pose_wxyz'])
        path = _file(root, depth['path'])
        self.evidence[depth['path']] = digest_file(path)
        return path

    def _sidecars(self, root, camera, phase, frame_meta, role, calibration):
        prefix = f'object_verification/{phase}/{camera}'
        depth_name, geometry_name = prefix + '.depth.npy', prefix + '.geometry.json'
        depth_path = _file(root, depth_name)
        hashes = {depth_name: digest_file(depth_path), geometry_name: digest_file(_file(root, geometry_name))}
        _require(frame_meta['depth_file'] == f'{camera}.depth.npy' and frame_meta['geometry_file'] == f'{camera}.geometry.json'
                 and frame_meta['depth_sha256'] == hashes[depth_name]
                 and frame_meta['geometry_sha256'] == hashes[geometry_name], 'Public RGB-D sidecar hash mismatch')
        geometry = _read(root, geometry_name)
        tcp = geometry['tcp_xyz']
        if not isinstance(tcp, dict):
            tcp = {role: tcp}
        _require(geometry['step'] == self.tick and all(
            math.dist(xyz_vector(tcp[arm]), expected) <= 1e-9 for arm, expected in self.arms.items()),
                 'Public capture control tick or TCP disagrees with the native record')
        meta = geometry['camera_meta']
        matrix = np.array(meta['intrinsic_matrix'], dtype=float)
        self.pose = np.array(meta['extrinsic_matrix'], dtype=float)
        _require(matrix.shape == (3, 3) and np.isfinite(matrix).all()
                 and self.pose.shape == (4, 4) and np.isfinite(self.pose).all()
                 and tuple(meta['shape']) == self.rgb.shape and not any(meta.get('distortion', ())),
                 'Public sidecar camera calibration disagrees with RGB capture')
        self.fx, self.fy, self.cx, self.cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
        if calibration is not None:
            _require(np.allclose((self.fx, self.fy, self.cx, self.cy), calibration['intrinsics_fx_fy_cx_cy'], rtol=0, atol=1e-6)
                     and np.allclose(self.pose, _transform(calibration['T_world_camera_pose_wxyz']), rtol=0, atol=1e-6),
                     'Public RGB-D calibration disagrees with the native record')
        self.evidence.update(hashes)
        return depth_path

    @staticmethod
    def _image(path):
        with Image.open(path) as image:
            _require(max(image.size) <= 4096, 'Archived RGB capture exceeds the camera size limit')
            return np.array(image.convert('RGB'))

    def state(self):
        return SimpleNamespace(step=self.tick, arm=lambda role: SimpleNamespace(tcp_pos=self.arms[role]))

    def image(self, camera):
        return self.rgb

    def depth(self, camera):
        return self.z

    def camera_meta(self, camera):
        return {'shape': self.rgb.shape, 'extrinsic_matrix': self.pose,
                'intrinsic_matrix': [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]]}

    def back_project(self, row, col, *, camera):
        depth = float(self.z[row, col])
        xyz = self.pose @ [depth*(col - self.cx)/self.fx, -depth*(row - self.cy)/self.fy, -depth, 1]
        return SimpleNamespace(pixel=(row, col), step=self.tick, depth_m=depth, xyz=xyz[:3].tolist())


def _case_outcome(skill, case, root):
    root = Path(root).resolve()
    prefix = 'object_verification/'
    names = ('result.json', 'generation.json', 'calls.jsonl', 'episode.jsonl', 'tool_turns.json', 'initial/overview.png',
             'workspace/cell_001.py', 'workspace/cell_002.py', *(prefix + name for name in
                 ('plan.json', 'result.json', 'witness_input.json', 'skill_cell_feedback.json')))
    archive_hashes = {name: digest_file(_file(root, name)) for name in names}
    status, plan, generation, native, cell, registration = (
        _read(root, name) for name in (prefix+'result.json', prefix+'plan.json', 'generation.json',
                                     'result.json', prefix+'skill_cell_feedback.json', prefix+'witness_input.json'))
    _require(root.name == case['episode_id'] and status['task'] == plan['task'] == case['task_id']
             and status['seed'] == plan['seed'] == case['seed'] and status['layout'] == plan['layout']
             and case['layout_id'] in _layout_ids(plan['layout'], plan['seed']),
             'Native archive does not match the registered developer episode, task, seed, or layout')
    native_ids = {case['task_id']}
    if plan['layout'] == 'l2_p01' and case['task_id'] == 'L2-02':
        native_ids.update(('L2-02_v3', 'L2-02_variant01'))
    _require(generation['r5_api_profile'] == 'pyrualean-r5-api-v0' and generation['runtime'] == 'none'
             and generation['status'] == native['status'] == 'engineering_check'
             and generation['evoreuse_object_passed'] is True and native['task_id'] in native_ids
             and native['mode'] == 'simulation' and native['evaluation_protocol'] == 'synchronous_policy_host'
             and native['task_evaluated'] is False and native['success'] is None and native['error'] is None
             and native['assessment']['status'] != 'invalid', 'Archive is not a completed native V0 engineering pass')
    scene = archive_hashes['initial/overview.png']
    _require(status['initial_public_rgb_sha256'] == scene == case['initial_scene_sha256']
             and scene not in plan['training_initial_public_sha256'], 'Archived initial frame differs from the split')
    _require(status['passed'] is True and status['independent_witness_passed'] is True
             and status['local_status'] == skill_status(cell) == 'verified'
             and status['setup_native_actions_accounted'] is True
             and status['skill_id'] == skill.skill_id and status['skill_sha256'] == plan['candidate_sha256'] == skill.sha256
             and status['plan_sha256'] == archive_hashes[prefix+'plan.json']
             and status['setup_sha256'] == plan['setup_sha256'] == archive_hashes['workspace/cell_001.py'],
             'Native witness result is failed or detached from the pinned plan and candidate')
    _require(case['arguments'] == plan['arguments'] == status['arguments']
             and status['registered_witness'] == plan['witness']
             and status['witness_registration'] == registration
             and set(registration) == {'public_frame_sha256', 'object_pixel', 'anchor_pixel'},
             'Archived witness registration violates its pinned arguments or thresholds')
    witness_spec = {**plan['witness'], **{key: registration[key] for key in ('object_pixel', 'anchor_pixel')}}
    spec = validate_object_witness(witness_spec)
    _require(spec == validate_object_witness(case['witness']), 'Public witness differs from the registered developer case')
    sources = {stage: skill.read(f'{stage}.py') for stage in SIGNATURES}
    expected_cell = build_skill_cell(sources, skill.arguments, plan['arguments'])
    _require(_file(root, 'workspace/cell_002.py').read_text() == expected_cell,
             'Archived executed cell differs from the pinned skill and arguments')
    start, count = status['setup_decisions'], status['skill_decisions']
    _require(type(start) is int and start >= 0 and type(count) is int and count > 0 and native['decisions'] == start + count
             and status['max_skill_actions'] == plan['max_skill_actions'], 'Native phase totals or budget do not agree')
    total = start + count
    reset, commands, observations = _episode_trace(root, total)
    _require(native['completed_steps'] == observations[total][0], 'The native episode advanced beyond the archived witness')
    native_arm, native_checks = _native_checks(root, status, cell, total, start, plan['max_skill_actions'],
                                               spec['arm'], commands, observations)
    camera = spec['camera']
    native_camera = camera
    if camera in ('left_wrist', 'right_wrist') and spec['arm'] != native_arm:
        native_camera = 'left_wrist' if camera == 'right_wrist' else 'right_wrist'
    _require(status['public_frames_before'][camera]['sha256'] == registration['public_frame_sha256'],
             'Witness pixels are bound to a different public frame')
    initial = _ArchivedObservation(root, camera, native_camera, 'before', status['public_frames_before'][camera],
                                   observations[start] if start else reset, spec['arm'], native_arm)
    final = _ArchivedObservation(root, camera, native_camera, 'after', status['public_frames_after'][camera],
                                 observations[total], spec['arm'], native_arm)
    witness = ObjectWitness(initial, witness_spec).collect(final)
    recorded = status['witness']
    _require(set(CHECKS + NATIVE_CHECKS) <= recorded['checks'].keys()
             and all(check is True for check in recorded['checks'].values())
             and all(witness['checks'].values()), 'Independent archived RGB-D witness does not pass')
    _require(recorded['measurements']['before_step'] == initial.tick
             and recorded['measurements']['after_step'] == final.tick, 'Recorded witness control ticks disagree')
    for key in ('slip_m', 'object_target_error_m', 'anchor_displacement_m', 'tcp_target_error_m'):
        _require(math.isclose(witness['measurements'][key], recorded['measurements'][key], abs_tol=1e-6),
                 'Recomputed RGB-D measurement differs from the archived witness report')
    witness['checks'].update(native_checks)
    archive_hashes.update({**initial.evidence, **final.evidence})
    return {**{key: case[key] for key in sorted(IDENTITY)}, 'passed': True, 'local_status': 'verified',
            'measured_initial_scene_sha256': scene, 'trace': str(root / 'calls.jsonl'),
            'trace_sha256': archive_hashes['calls.jsonl'], 'witness': witness,
            'wall_s': status['total_verification_wall_s'], 'archive_sha256': archive_hashes}


def collect_object_verification(skill, split_path, archives):
    """Validate every registered native developer case and return a report."""
    split = load_split(split_path)
    training = attest_sources(split, skill.source_refs)
    dev = split.roles['dev']
    _require(set(archives) == {case['episode_id'] for case in dev}, 'Supply exactly the registered developer archives')
    dev_layouts = {(case['task_id'], _layout_family(case['layout_id'])) for case in dev}
    other_layouts = {(case['task_id'], _layout_family(case['layout_id']))
                     for role in ('train', 'heldout') for case in split.roles[role]}
    _require(len(dev_layouts) == len({case['initial_scene_sha256'] for case in dev}) == len(dev)
             and not dev_layouts & other_layouts, 'Development requires physically distinct task/layout declarations')
    outcomes = [_case_outcome(skill, case, archives[case['episode_id']]) for case in dev]
    return {'schema_version': 1, 'adapter': 'frozen-v0-r5-native-object-rgbd-archive', 'evidence_kind': 'native',
            'skill_id': skill.skill_id, 'skill_sha256': skill.sha256, 'split': str(Path(split_path).resolve()),
            'split_sha256': split.sha256, 'training_sources': training, 'passed': True, 'promotable': True,
            'split_scope': 'dev_with_registered_heldout' if split.roles['heldout'] else 'dev_only',
            'registered_heldout_cases': len(split.roles['heldout']), 'developer_cases': len(outcomes),
            'unique_developer_layouts': len(dev_layouts), 'outcomes': outcomes}


def collect_marker_verification(skill, registration_path, registration_sha256, archive):
    """Replay an exact pre-registered P01 engineering fixture and attest its scope."""
    registration_path = Path(registration_path).resolve()
    registration_sha = digest_file(registration_path)
    _require(registration_sha == registration_sha256, 'Marker engineering registration hash differs')
    registration = _read(registration_path.parent, registration_path.name)
    scope = 'engineering_same_p01_layout'
    _require(isinstance(registration, dict)
             and registration.keys() == {'schema_version', 'scope', 'candidate_sha256', 'plan_sha256', 'case', 'sources'}
             and type(registration['schema_version']) is int and registration['schema_version'] == 1
             and registration['scope'] == scope and registration['candidate_sha256'] == skill.sha256
             and isinstance(registration['plan_sha256'], str) and SHA256.fullmatch(registration['plan_sha256']),
             'Invalid marker engineering registration')
    case = registration['case']
    _validate_case(case, 'heldout')
    _require(isinstance(registration['sources'], list) and registration['sources'],
             'List the P01 source artifacts in the registration')
    sources = {row['episode_id']: row for row in registration['sources']}
    _require(list(sources) == list(skill.source_refs) and len(sources) == len(registration['sources']),
             'Marker registration and candidate cite different sources')
    _require(all(row['task_id'] == 'L2-01' and row['layout_id'] == 'l2_01_p01'
                 and row['initial_scene_sha256'] == case['initial_scene_sha256']
                 and row['episode_id'] != case['episode_id'] for row in sources.values()),
             'Marker source does not belong to the disclosed P01 geometry')
    _require(case['task_id'] == 'L2-01' and case['layout_id'] == 'l2_01_p01',
             'Marker engineering registration must name the native P01 scene')
    for row in sources.values():
        _validate_case(row, 'train')
    training = attest_sources(Split(registration_path.parent, b'', registration_sha,
                                    {'train': tuple(sources.values())}), skill.source_refs)

    root = Path(archive).resolve()
    prefix = 'object_verification/'
    names = ('result.json', 'generation.json', 'calls.jsonl', 'episode.jsonl', 'tool_turns.json',
             'initial/overview.png', 'scene.json', 'workspace/cell_001.py', 'workspace/cell_002.py',
             *(prefix + item for item in ('plan.json', 'result.json', 'skill_cell_feedback.json')))
    hashes = {name: digest_file(_file(root, name)) for name in names}
    plan, status, generation, native, cell = (_read(root, name) for name in
         (prefix+'plan.json', prefix+'result.json', 'generation.json', 'result.json', prefix+'skill_cell_feedback.json'))
    poses = _read(root, 'scene.json')['household']['initial_poses']
    scene = sha256(json.dumps(poses, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    _require(poses and scene == case['initial_scene_sha256'] and root.name == case['episode_id']
             and status['task'] == plan['task'] == case['task_id'] and status['seed'] == plan['seed'] == case['seed']
             and status['layout'] == plan['layout'] == 'baseline' and plan['native_layout'] == case['layout_id']
             and plan['verification_scope'] == scope
             and status['initial_public_rgb_sha256'] == hashes['initial/overview.png'],
             'Native archive and registered P01 reset differ')
    _require(generation['r5_api_profile'] == 'pyrualean-r5-api-v0' and generation['runtime'] == 'none'
             and native['evaluation_protocol'] == 'synchronous_policy_host' and native['mode'] == 'simulation'
             and generation['status'] == native['status'] == 'engineering_check'
             and native['task_id'] == plan['native_variant_id'] == 'L2-01_v3'
             and native['task_evaluated'] is False and native['success'] is None and native['error'] is None
             and native['assessment']['status'] in ('running', 'succeeded')
             and status['native_goal_reached'] is (native['assessment']['status'] == 'succeeded'),
             'Archive is not a complete native P01 engineering record')
    _require(status['passed'] is True and status['independent_witness_passed'] is True
             and generation['evoreuse_object_passed'] is True and status['setup_native_actions_accounted'] is True
             and status['skill_id'] == skill.skill_id and status['skill_sha256'] == plan['candidate_sha256'] == skill.sha256
             and status['plan_sha256'] == hashes[prefix+'plan.json'] == registration['plan_sha256']
             and status['setup_sha256'] == plan['setup_sha256'] == hashes['workspace/cell_001.py']
             and status['arguments'] == plan['arguments'] and status['registered_witness'] == plan['witness']
             and status['local_status'] == skill_status(cell) == 'verified',
             'Candidate, preparation, or verified Cell differs from the pinned marker plan')
    expected_cell = build_skill_cell({stage: skill.read(f'{stage}.py') for stage in SIGNATURES},
                                     skill.arguments, plan['arguments'])
    _require(_file(root, 'workspace/cell_002.py').read_text() == expected_cell,
             'Archived marker Cell differs from the registered skill')
    spec = validate_marker_witness(plan['witness'])
    start, count = status['setup_decisions'], status['skill_decisions']
    _require(type(start) is int and start > 0 and type(count) is int and count > 0
             and native['decisions'] == start + count and status['max_skill_actions'] == plan['max_skill_actions'],
             'Native marker phase counts do not reconcile')
    total = start + count
    _, commands, observed = _episode_trace(root, total)
    _require(native['completed_steps'] == observed[total][0]
             and observed[total][3] == native['assessment']['status'],
             'The native marker endpoint differs from the archived witness')
    arm, checks = _native_checks(root, status, cell, total, start, plan['max_skill_actions'],
                                 spec['arm'], commands, observed, marker=True)
    brace = (spec['brace_arm'], 'right' if arm == 'left' else 'left')
    camera = spec['camera']
    before = status['public_frames_before'][camera]
    after = status['public_frames_after'][camera]
    _require(status['witness_registration'] == {'method': 'automatic_fixed_overview',
                                                 'public_frame_sha256': before['sha256']},
             'Marker witness registration failed to bind its automatic initial capture')
    initial = _ArchivedObservation(root, camera, camera, 'before', before, observed[start], spec['arm'], arm, brace=brace)
    final = _ArchivedObservation(root, camera, camera, 'after', after, observed[total], spec['arm'], arm, brace=brace)
    witness = MarkerReleaseWitness(initial, spec).collect(final)
    recorded = status['witness']
    expected = dict(witness['measurements'])
    reported = dict(recorded['measurements'])
    for key in ('initial_gap_m', 'gap_m', 'gap_growth_m', 'body_depth_drift_m', 'barrel_collar_drift_m'):
        _require(math.isclose(expected.pop(key), reported.pop(key), rel_tol=0, abs_tol=1e-6),
                 'Archived marker-gap measurement differs from the native report')
    _require(set(MARKER_CHECKS + NATIVE_CHECKS) == recorded['checks'].keys()
             and all(value is True for value in recorded['checks'].values()) and all(witness['checks'].values())
             and json.dumps(expected, sort_keys=True) == json.dumps(reported, sort_keys=True),
             'Independent public marker-gap replay does not match the native archive')
    witness['checks'].update(checks)
    hashes.update(initial.evidence | final.evidence)
    duration = {key: status[key] for key in ('total_verification_wall_s', 'setup_wall_s', 'skill_wall_s')}
    _require(all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                 for value in duration.values()), 'Native engineering cost measurements are invalid')
    outcome = {**case, 'passed': True, 'local_status': 'verified', 'measured_initial_scene_sha256': scene,
               'trace': str(root / 'calls.jsonl'), 'trace_sha256': hashes['calls.jsonl'], 'witness': witness,
               'native_goal_reached': status['native_goal_reached'], 'archive_sha256': hashes,
               'wall_s': duration['total_verification_wall_s'], 'setup_wall_s': duration['setup_wall_s'],
               'skill_wall_s': duration['skill_wall_s'], 'setup_decisions': start, 'skill_decisions': count,
               'model_requests': 0}
    return {'schema_version': 1, 'adapter': 'frozen-v0-r5-native-marker-rgbd-archive', 'evidence_kind': 'native',
            'skill_id': skill.skill_id, 'skill_sha256': skill.sha256, 'split': str(registration_path),
            'split_sha256': registration_sha, 'training_sources': training, 'passed': True, 'promotable': True,
            'split_scope': scope, 'registered_heldout_cases': 0, 'developer_cases': 1,
            'unique_developer_layouts': 1, 'outcomes': [outcome]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library-root', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    registration = parser.add_mutually_exclusive_group(required=True)
    registration.add_argument('--split', type=Path)
    registration.add_argument('--marker-registration', type=Path)
    parser.add_argument('--registration-sha256')
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        archives = {path.name: path for path in args.run}
        _require(len(archives) == len(args.run), 'Archive directories must use distinct registered episode IDs')
        skill = Library(args.library_root).get_candidate(args.candidate)
        if args.marker_registration:
            _require(len(args.run) == 1 and args.registration_sha256,
                     'Marker verification requires one archive and the predeclared registration SHA-256')
            report = collect_marker_verification(skill, args.marker_registration, args.registration_sha256, args.run[0])
        else:
            report = collect_object_verification(skill, args.split, archives)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
