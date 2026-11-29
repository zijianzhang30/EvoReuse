"""Create the bounded relative-TCP v2 candidate from one recorded native miss."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from EvoReuse.runtime.skill_cell import SIGNATURES, build_skill_cell, validate_source
from EvoReuse.skills.library import Library
from EvoReuse.verification.split import IDENTITY, digest_file, load_split
from EvoReuse.verification.witness import relative_tcp_witness


SKILL_ID = 'r5_relative_tcp_adjustment'
TOLERANCE_M = 0.002
V1_EXPECTED_MOTION_CAP = 1
MOTION_LIMIT_M = 0.02
REVISED_EXECUTE = '''def execute(robo, arguments):
    arm = arguments["arm"]
    offsets = (arguments["dx_m"], arguments["dy_m"], arguments["dz_m"])
    if not 0.0 < math.hypot(*offsets) <= 0.02:
        return None
    state = robo.state()
    if arm not in state.tcp or state.terminated or state.truncated:
        return None
    tcp = state.arm(arm)
    start_xyz = tuple(tcp.tcp_pos)
    start_quat = tuple(tcp.tcp_quat_wxyz)
    target = tuple(position + offset for position, offset in zip(start_xyz, offsets))
    initial_error = math.dist(start_xyz, target)
    if not 0.0 < initial_error <= 0.02 + 1e-9:
        return None
    pos_tol = arguments["position_tol_m"] or 0.001
    angle_tol = arguments["orientation_tol_deg"] or 1.0

    for attempt in range(2):
        move = robo.move_to(target, arm=arm, quat_wxyz=start_quat)
        if move.status != "completed" or not move.reached or move.blocked or move.truncated:
            return None
        result = {
            "arm": arm,
            "target_xyz": target,
            "start_quat_wxyz": start_quat,
            "initial_error_m": initial_error,
            "status": move.status,
            "reached": bool(move.reached),
            "dist_to_target_m": move.dist_to_target_m,
            "orientation_error_deg": move.orientation_error_deg,
        }
        if attempt == 1 or move.terminated:
            return result

        current = robo.state()
        if arm not in current.tcp or current.terminated or current.truncated:
            return result
        measured_tcp = current.arm(arm)
        measured_xyz = tuple(measured_tcp.tcp_pos)
        measured_quat = tuple(measured_tcp.tcp_quat_wxyz)
        if len(measured_xyz) != 3 or not all(math.isfinite(value) for value in measured_xyz):
            return None
        residual = math.dist(measured_xyz, target)
        if residual <= pos_tol:
            return result
        if not pos_tol < residual < initial_error or math.dist(start_xyz, measured_xyz) > 0.02 + 1e-9:
            return None
        native_angle = move.orientation_error_deg
        native_distance = move.dist_to_target_m
        if (native_angle is None or not 0.0 <= native_angle <= angle_tol
                or native_distance is None or not 0.0 <= native_distance <= 0.02 + 1e-9):
            return None
        if len(measured_quat) != 4 or len(start_quat) != 4:
            return None
        start_norm = math.hypot(*start_quat)
        measured_norm = math.hypot(*measured_quat)
        if not (0.0 < start_norm < math.inf and 0.0 < measured_norm < math.inf):
            return None
        q_start = tuple(value / start_norm for value in start_quat)
        q_current = tuple(value / measured_norm for value in measured_quat)
        same = math.dist(q_start, q_current)
        opposite = math.dist(q_start, tuple(-value for value in q_current))
        measured_angle = math.degrees(4.0 * math.atan2(min(same, opposite), max(same, opposite)))
        if measured_angle > angle_tol:
            return None
    return None
'''


def _child(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError('Expected a saved verification artifact inside the report directory')
    return path


def _failure_evidence(skill, report_path, cell_source):
    report_path = report_path.resolve()
    report = json.loads(report_path.read_bytes())
    if (report.get('schema_version') != 1 or report.get('evidence_kind') != 'native'
            or report.get('passed') is not False or report.get('promotable') is not False
            or report.get('skill_id') != SKILL_ID or report.get('skill_sha256') != skill.sha256):
        raise ValueError('The report must be a native development failure for the exact original candidate')
    rows = [row for row in report['outcomes'] if row.get('task_id') == 'L1-03' and row.get('seed') == 1]
    if len(rows) != 1:
        raise ValueError('Expected one native L1-03 seed 1 measurement in the failed report')
    row = rows[0]
    if (row.get('passed') is not False or row.get('local_status') != 'verification_failed'
            or row.get('error') is not None
            or row.get('initial_scene_sha256') != row.get('measured_initial_scene_sha256')):
        raise ValueError('Expected an ordinary physical postcondition failure from the declared reset scene')
    directory = report_path.parent
    split = load_split(_child(directory, report['split']))
    if split.sha256 != report['split_sha256']:
        raise ValueError('Developer split hash does not match its report')
    cases = [case for case in split.roles['dev'] if case['episode_id'] == row['episode_id']]
    if len(cases) != 1 or any(cases[0][key] != row[key] for key in IDENTITY):
        raise ValueError('Failed case is not the exact developer case registered in the split')
    case = cases[0]
    specification = case['witness']
    if (specification['tolerance_m'] != TOLERANCE_M or specification['max_actions'] != V1_EXPECTED_MOTION_CAP
            or specification.get('motion_bound_m') != MOTION_LIMIT_M
            or case['arguments']['position_tol_m'] != TOLERANCE_M):
        raise ValueError('Expected the original native 2 mm criterion and 20 mm motion bound')

    trace_path = _child(directory, row['trace'])
    if digest_file(trace_path) != row['trace_sha256']:
        raise ValueError('Failed source trace hash does not match its report')
    trace = json.loads(trace_path.read_bytes())
    actions, before, after = trace[1:-1], trace[0], trace[-1]
    if (len(actions) != 1 or actions[0].get('tool') != 'move_to'
            or actions[0].get('status') != 'completed' or actions[0].get('reached') is not True
            or before.get('event') != 'before' or after.get('event') != 'after'):
        raise ValueError('Only a completed and reached single motion is eligible for this revision')
    xyz_only = {key: value for key, value in specification.items() if key != 'orientation_tolerance_deg'}
    witness = relative_tcp_witness(before['tcp'], after['tcp'], actions, xyz_only)
    checks = row['witness']['checks']
    if (checks.get('target_measured') is not False or checks.get('native_reached') is not True
            or checks.get('orientation_measured') is not True
            or any(value is not True for key, value in checks.items() if key != 'target_measured')
            or any(value is not True for key, value in witness['checks'].items() if key != 'target_measured')
            or witness['checks']['target_measured']):
        raise ValueError('Expected an isolated position miss, with all other independent checks passing')
    gap = witness['measurements']['position_error_m']
    if (not TOLERANCE_M < gap < math.hypot(*specification['delta_xyz_m'])
            or not math.isclose(gap, row['witness']['measurements']['position_error_m'], abs_tol=1e-9)):
        raise ValueError('The measured residual does not justify a bounded position correction')

    old_sources = {stage: skill.read(stage + '.py') for stage in SIGNATURES}
    cell = build_skill_cell(old_sources, skill.arguments, case['arguments']).encode('utf-8')
    if cell_source is not None and cell_source.read_bytes() != cell:
        raise ValueError('Archived original Cell source differs from the checked v1 inputs')
    return {
        **{key: row[key] for key in sorted(IDENTITY)},
        'cell': 1, 'source_sha256': hashlib.sha256(cell).hexdigest(), 'trace_sha256': row['trace_sha256'],
        'verification_report_sha256': digest_file(report_path), 'split_sha256': split.sha256,
        'residual_m': gap, 'position_tolerance_m': TOLERANCE_M,
        'original_action': {'status': actions[0]['status'], 'reached': actions[0]['reached']},
    }


def _with_revision(metadata_source, evidence_source, failed):
    lines = metadata_source.splitlines(keepends=True)
    close = next(index for index, line in enumerate(lines[1:], 1) if line.rstrip('\r\n') == '---')
    metadata = json.loads(''.join(lines[1:close]))
    evidence = json.loads(evidence_source)
    if evidence.get('version') != 1:
        raise ValueError('Expected semantic version 1 of the original candidate')
    note = (
        '## Evolution v2\n\n'
        f'Independent native developer case {failed["episode_id"]} finished one accepted TCP move but '
        f'measured {1000 * failed["residual_m"]:.3f} mm residual against 2 mm tolerance. '
        'After a completed and reached move, a progress-making position residual over tolerance may trigger one '
        'additional native request to the exact original target. Keep the original orientation and 20 mm bound. '
        'Stop after a hard motion failure, a terminal state, orientation drift, or a nonprogressing motion. '
        'The original verifier and tolerances still apply. Use a separate developer layout to verify v2.'
    )
    metadata['description'] += ' V2 may apply one bounded position correction.'
    metadata['notes'] = '\n\n'.join(part for part in (metadata.get('notes', ''), note) if part)
    metadata['source_refs'].append(failed['episode_id'])
    evidence['version'] = 2
    evidence['source_refs'].append(failed['episode_id'])
    evidence['references'].append({key: failed[key] for key in ('episode_id', 'cell', 'source_sha256', 'trace_sha256')})
    content = '---\n' + json.dumps(metadata, ensure_ascii=False, indent=2) + '\n---\n'
    return content + ''.join(lines[close + 1:]).rstrip() + '\n\n' + note + '\n', evidence


def revise(skill, report_path, output, *, cell_source=None):
    if skill.skill_id != SKILL_ID:
        raise ValueError(f'This fixture revises only {SKILL_ID}')
    failed = _failure_evidence(skill, report_path, cell_source)
    if failed['episode_id'] in skill.source_refs:
        raise ValueError('The new failure scene must not already be cited by the original candidate')
    metadata, evidence = _with_revision(skill.read('SKILL.md'), skill.read('evidence.json'), failed)
    evidence['evolution'] = {
        'kind': 'bounded_measured_residual_correction', 'method': 'deterministic_reviewed_revision',
        'parent_candidate_sha256': skill.sha256, 'native_development_failure': failed,
        'model_requests_for_revision': 0,
    }
    code = validate_source('execute', REVISED_EXECUTE)
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {
        'SKILL.md': metadata, 'execute.py': code + '\n',
        'condition.py': skill.read('condition.py'), 'verify.py': skill.read('verify.py'),
        'evidence.json': json.dumps(evidence, ensure_ascii=False, indent=2) + '\n',
    }
    for name, content in artifacts.items():
        (output / name).write_text(content, encoding='utf-8')
    return {'skill_id': SKILL_ID, 'version': 2, 'candidate_directory': str(output),
            'parent_candidate_sha256': skill.sha256, 'failure_source': failed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library-root', required=True, type=Path)
    parser.add_argument('--candidate', required=True, help='Original frozen candidate SHA-256.')
    parser.add_argument('--failed-report', required=True, type=Path)
    parser.add_argument('--cell-source', type=Path, help='Optional archived v1 Cell source, checked byte for byte.')
    parser.add_argument('--output', required=True, type=Path, help='Fresh directory for the revised candidate.')
    arguments = parser.parse_args()
    try:
        skill = Library(arguments.library_root).get_candidate(arguments.candidate)
        result = revise(skill, arguments.failed_report, arguments.output, cell_source=arguments.cell_source)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
