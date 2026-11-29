"""Summarize archived L2-01 local dual-grasp qualification attempts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from EvoReuse.experiments.acquisition_costs import MODEL_FIELDS
from EvoReuse.experiments.report import extraction_cost


SCOPE = 'local_dual_grasp'
COMPLETE = {'verified', 'local_grasp_not_verified'}
WALL_FIELDS = ('session_wall_s', 'first_frame_to_result_s', 'stage_wall_s', 'candidate_wall_s', 'tool_elapsed_s')
NATIVE_FIELDS = ('executed_actions', 'rejected_actions', 'action_timeouts', 'completed_steps')
WITNESS_CHECKS = {'parked_start', 'fresh_left_closure', 'both_jaws_retained', 'fixed_overview',
                  'bounded_axial_left_probe', 'right_tcp_retained', 'barrel_retained',
                  'cap_follows_left_tcp', 'no_observed_cap_removal'}


def _document(path, issues, *, raw=False):
    try:
        data = path.read_bytes()
        result = json.loads(data, parse_constant=lambda _: None)
        if not isinstance(result, dict):
            raise ValueError('expected a JSON object')
    except (OSError, ValueError) as error:
        issues.append(f'{path}: {error}')
        return {}, None
    return result, sha256(data).hexdigest() if raw else None


def _number(value):
    return value if type(value) is int and value >= 0 or type(value) is float and isfinite(value) and value >= 0 else None


def _model(telemetry):
    valued = extraction_cost({**telemetry, 'effective_models': telemetry.get('effective_models', telemetry.get('models'))})
    return {**{field: _number(valued.get(field)) for field in MODEL_FIELDS},
            **{field: telemetry.get(field) for field in ('usage_coverage', 'usage_complete', 'gpt_attempt_coverage',
                'server_inference_coverage', 'model_request_latency_coverage', 'effective_models', 'effective_efforts')},
            'actual_billed_usd': None}


def _checks(witness, required):
    return required <= witness.keys() and all(type(value) is bool for value in witness.values())


def _validity(plan, plan_sha, stage, native, generation, metrics):
    if stage.get('status') == 'fixture_failed':
        return 'fixture_failed'
    if not stage or not native or not generation:
        return 'incomplete_archive'
    if (native.get('status') != 'engineering_check' or native.get('error')
            or native.get('evaluation_validity') == 'invalid' or native.get('assessment', {}).get('status') == 'invalid'
            or generation.get('status') != 'engineering_check' or generation.get('runtime') != 'none'
            or (metrics and metrics.get('status') != 'engineering_check')):
        return 'native_technical_error'
    if stage.get('status') not in COMPLETE:
        return 'stage_technical_error'
    if (stage.get('task_id') != 'L2-01' or not plan_sha or plan_sha != stage.get('plan_sha256')
            or not re.fullmatch(r'[0-9a-f]{64}', stage.get('skill_sha256') or '')
            or not plan.get('layout_id') or any(plan.get(key) != stage.get(key) for key in (
                'skill_sha256', 'layout_id', 'seed', 'initial_scene_sha256'))):
        return 'stage_plan_mismatch'
    fixture, candidate = stage.get('fixture') or {}, stage.get('candidate') or {}
    if (not fixture or type(stage.get('setup_decisions')) is not int
            or fixture.get('setup_decisions') != stage['setup_decisions']
            or fixture.get('offline_native_start_gate', {}).get('right_body_only') is not True):
        return 'fixture_evidence_missing'
    witness_checks = (stage.get('witness') or {}).get('checks') or {}
    candidate_checks = candidate.get('checks') or {}
    if not _checks(witness_checks, WITNESS_CHECKS) or not _checks(candidate_checks, {'budget_accounted'}):
        return 'stage_evidence_missing'
    if candidate.get('local_status') == 'execution_error' or (
            candidate.get('local_status') == 'episode_finished' and stage.get('not_full_removal') is not False):
        return 'candidate_incomplete'
    passed = (candidate.get('local_status') == 'verified' and all(candidate_checks.values())
              and all(witness_checks.values()) and stage.get('not_full_removal') is True)
    if stage.get('passed') is not passed or (stage['status'] == 'verified') != passed:
        return 'inconsistent_stage_evidence'
    if 'evoreuse_grasp_stage_passed' in generation and generation['evoreuse_grasp_stage_passed'] is not passed:
        return 'inconsistent_stage_evidence'
    return 'valid'


def _attempt(directory):
    issues = []
    plan, plan_sha = _document(directory/'grasp_verification/plan.json', issues, raw=True)
    stage, _ = _document(directory/'grasp_verification/result.json', issues)
    native, _ = _document(directory/'result.json', issues)
    generation, _ = _document(directory/'generation.json', issues)
    metrics, _ = _document(directory/'metrics.json', issues)
    validity = _validity(plan, plan_sha, stage, native, generation, metrics)
    fixture, candidate, witness = (stage.get(field) or {} for field in ('fixture', 'candidate', 'witness'))
    candidate_invoked = bool(candidate) or any(
        path.read_bytes().startswith(b'def evoreuse_skill(robo):\n')
        for path in (directory/'workspace').glob('cell_*.py')
    )
    engineer = stage.get('model_requests') == 0 and generation.get('runtime') == 'none'
    telemetry = _model(generation.get('model_telemetry') or metrics)
    if engineer:
        telemetry.update(dict.fromkeys(MODEL_FIELDS, 0))
    action_metrics = metrics.get('actions') or {}
    return {'directory': str(directory), 'scope': stage.get('scope', SCOPE), 'validity': validity,
            'passed': stage['passed'] if validity == 'valid' else None, 'status': stage.get('status'),
            **{field: stage.get(field, plan.get(field)) for field in ('layout_id', 'seed', 'initial_scene_sha256',
                'skill_id', 'skill_sha256')},
            'plan_sha256': plan_sha, 'native_attempt_observed': bool(plan or stage or native or generation or metrics),
            'candidate_invoked': candidate_invoked if candidate_invoked or stage else None,
            'fixture': fixture, 'candidate': candidate, 'independent_witness': witness,
            'failed_witness_checks': [name for name, value in witness.get('checks', {}).items() if value is False],
            'close_checkpoints': stage.get('close_checkpoints'), 'not_full_removal': stage.get('not_full_removal'),
            'stage_error': stage.get('error'), 'native_error': native.get('error'), 'archive_issues': issues,
            'native_status': native.get('status'), 'native_termination_reason': native.get('termination_reason'),
            'native_task_evaluated': native.get('task_evaluated'), 'generation_status': generation.get('status'),
            'model_runtime': generation.get('runtime'), 'model_requested': generation.get('model_requested'),
            'reasoning_effort_requested': generation.get('reasoning_effort'), 'model_usage': telemetry,
            'setup_decisions': stage.get('setup_decisions'), 'setup_end_tick': fixture.get('setup_end_tick'),
            'candidate_motion_attempts': candidate.get('attempted'), 'candidate_native_decisions': candidate.get('native_decisions'),
            'native_decisions': native.get('decisions', action_metrics.get('decisions')),
            **{field: native.get(field, action_metrics.get(field)) for field in NATIVE_FIELDS},
            'simulation_time_s': metrics.get('simulation_time_s', native.get('simulation_time_s')),
            'session_wall_s': metrics.get('session_wall_s', native.get('wall_time_s')),
            **{field: metrics.get(field) for field in ('first_frame_to_result_s', 'tool_elapsed_s')},
            'stage_wall_s': stage.get('wall_s'), 'candidate_wall_s': candidate.get('wall_s')}


def _totals(activities, fields):
    output = {}
    for field in fields:
        values = [value for row in activities if (value := _number(row.get(field))) is not None]
        total = sum(values) if values else None
        output[field] = {'observed_total': total, 'coverage': len(values),
                         'complete_total': total if len(values) == len(activities) else None}
    return output


def _outcomes(attempts):
    valid = [row for row in attempts if row['passed'] is not None]
    successes = sum(row['passed'] for row in valid)
    return {'attempts': len(attempts), 'valid_attempts': len(valid), 'successful_attempts': successes,
            'attempt_success_rate': successes / len(valid) if valid else None,
            'validity_counts': dict(Counter(row['validity'] for row in attempts))}


def _by_candidate(attempts):
    output = {}
    for digest in sorted({row['skill_sha256'] for row in attempts if row['skill_sha256']}):
        matched = [row for row in attempts if row['skill_sha256'] == digest]
        layouts = {}
        for row in matched:
            layout = (row['layout_id'], row['initial_scene_sha256'])
            layouts.setdefault(layout, []).append(row)
        outcomes = [{'layout_id': layout, 'initial_scene_sha256': scene, **_outcomes(rows)}
                    for (layout, scene), rows in layouts.items()]
        valid = [row for row in outcomes if row['valid_attempts']]
        verified = sum(row['successful_attempts'] == row['valid_attempts'] for row in valid)
        output[digest] = {**_outcomes(matched), 'layouts': outcomes, 'valid_layouts': len(valid),
                          'verified_layouts': verified, 'layout_success_rate': verified / len(valid) if valid else None}
    return output


def summarize(run_dirs, extraction_costs=()):
    paths = [Path(path).resolve() for path in run_dirs]
    cost_paths = [Path(path).resolve() for path in extraction_costs]
    if len(set(paths)) != len(paths) or len(set(cost_paths)) != len(cost_paths):
        raise ValueError('Duplicate run directory or extraction record')
    attempts = [_attempt(path) for path in paths]
    extraction = []
    for path in cost_paths:
        issues = []
        telemetry, _ = _document(path, issues)
        extraction.append({'path': str(path), 'archive_issues': issues, 'session_wall_s': telemetry.get('elapsed_s'),
                           **_model(telemetry)})
    verification_cost = [{**row, **row['model_usage']} for row in attempts]
    return {'scope': SCOPE, 'attempts': attempts, 'outcomes': _outcomes(attempts),
            'native_attempts': sum(row['native_attempt_observed'] for row in attempts),
            'candidate_invocations_observed': sum(row['candidate_invoked'] is True for row in attempts),
            'candidate_invocation_unknown': sum(row['candidate_invoked'] is None for row in attempts),
            'by_candidate_sha256': _by_candidate(attempts), 'extraction_records': extraction,
            'extraction_totals': _totals(extraction, (*MODEL_FIELDS, 'session_wall_s')),
            'verification_totals': _totals(verification_cost, (*MODEL_FIELDS, *WALL_FIELDS, 'native_decisions')),
            'actual_billed_usd': None,
            'layout_success_definition': 'A layout is verified if every valid attempt for that candidate and scene passed.',
            'cost_definition': 'Sums include invalid attempts and show available telemetry coverage. Parallel wall durations may overlap. Dollar values use the Standard rate card.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--extraction-cost', action='append', type=Path, default=[])
    args = parser.parse_args()
    report = summarize(args.run_dirs, args.extraction_cost)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
