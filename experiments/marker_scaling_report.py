"""Report registered L2-01 development and paired evaluation archives."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median

from EvoReuse.analysis.bottleneck import EVIDENCE_FILES, NATIVE_TASK, _add_tool_wall
from EvoReuse.analysis.marker_stages import OUTCOMES, STAGES, classify
from EvoReuse.experiments.report import MATCH_FIELDS, REPORT_METRICS, aggregate, episode, extraction_cost
from EvoReuse.experiments.study import EFFORT, MODEL, initial_fingerprint
from EvoReuse.verification.split import digest_file


TASK = 'L2-01'
SCOPES = {'development': 'development', 'evaluation': 'heldout'}
PREFIXES = {'development': 'L2-01_mscale_dev_', 'evaluation': 'L2-01_mscale_eval_'}
RUN = re.compile(r'(?P<case>[\w.-]+)_try(?P<attempt>[1-9][0-9]*)_(?P<arm>[AD])', re.ASCII)
SHA256 = re.compile(r'[0-9a-f]{64}')
STAGE_EVENTS = OUTCOMES | {'reset', 'decision'}
COST_FIELDS = ('gpt_request_attempts', 'codex_otel_observed_attempts', 'gpt_successful_responses',
               'input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_output_tokens',
               'model_request_wall_s', 'model_request_wall_s_observed', 'server_inference_time_s',
               'standard_token_value_usd', 'session_wall_s', 'first_frame_to_result_s', 'native_decisions')
PAIR_FIELDS = ('native_success', 'concurrent_grasp_success', 'repeated_native_decisions',
               'standard_token_value_usd', *REPORT_METRICS)


def _read(path, issues):
    try:
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            raise ValueError('Expected a JSON object')
        return data
    except (OSError, ValueError) as error:
        issues.append(f'{path.name}: {error}')
        return {}


def _plan(path, phase):
    raw = path.read_bytes()
    plan = json.loads(raw)
    if (plan.get('scope') != SCOPES[phase] or plan.get('arms') != ['A', 'D']
            or plan.get('model') != MODEL or plan.get('reasoning_effort') != EFFORT
            or plan.get('scene_fingerprint') != 'native_initial_poses'
            or not SHA256.fullmatch(plan.get('runtime_sha256') or '')):
        raise ValueError('Expected a registered L2-01 native-pose plan for the requested phase')
    if (phase == 'development' and plan.get('snapshot_sha256') is not None) or (
            phase == 'evaluation' and not SHA256.fullmatch(plan.get('snapshot_sha256') or '')):
        raise ValueError('Development requires no skill snapshot and evaluation requires a frozen one')
    budget = plan['budget']
    if (type(budget.get('motion_decisions')) is not int or budget['motion_decisions'] <= 0
            or not _number(budget.get('process_wall_s')) or _number(budget.get('native_wall_s')) is None):
        raise ValueError('Expected explicit common motion, process and native budgets')
    cases, assignments = {}, set()
    for case in plan['cases']:
        case_id, layout, seed = case['episode_id'], case['layout_id'], case['seed']
        if (case['task_id'] != TASK or not re.fullmatch(r'[\w.-]+', case_id, re.ASCII)
                or case_id in cases or not layout or type(seed) is not int or seed < 0
                or (layout, seed) in assignments or not SHA256.fullmatch(case['initial_scene_sha256'])):
            raise ValueError('Expected unique registered L2-01 case IDs, resets and scene hashes')
        cases[case_id] = case
        assignments.add((layout, seed))
    if not cases:
        raise ValueError('The plan must contain at least one registered case')
    return plan, sha256(raw).hexdigest(), cases


def _number(value):
    return value if (type(value) is int and value >= 0 or type(value) is float and isfinite(value) and value >= 0) else None


def _result_reasons(row, native, generation, metrics, case, plan, plan_hash, arm, observed_scene):
    if not native:
        return ['missing_native_result']
    if native.get('status') == 'zero_actions' or native.get('executed_actions') == 0:
        return ['zero_actions']
    if native.get('status') != 'finished' or native.get('error'):
        return [native.get('termination_reason') or native.get('status') or 'invalid_native_result']
    if (native.get('evaluation_validity') != 'valid' or native.get('task_evaluated') is not True
            or type(native.get('success')) is not bool or type(native.get('executed_actions')) is not int
            or native['executed_actions'] <= 0 or metrics.get('status') != 'finished'):
        return ['incomplete_native_result']
    if not (generation.get('runtime') == 'codex' and (generation.get('status') == 'completed'
            or generation.get('status') == 'timeout' and generation.get('stop_reason') == 'deadline')):
        return ['incomplete_model_run']
    if row.get('effective_models') != [MODEL] or row.get('effective_efforts') != [EFFORT]:
        return ['effective_model_or_effort_unattested']
    sessions = row.get('codex_thread_ids')
    if not isinstance(sessions, list) or len(sessions) != 1 or not isinstance(sessions[0], str) or not sessions[0]:
        return ['fresh_model_session_unattested']
    budget = plan['budget']
    expected = {'arm': arm, 'case_id': case['episode_id'], 'study_sha256': plan_hash, 'scope': plan['scope'],
                'paired_arms': plan['arms'], 'layout_id': case['layout_id'], 'seed': case['seed'],
                'runtime_sha256': plan['runtime_sha256'], 'snapshot_sha256': plan.get('snapshot_sha256'),
                'expected_model': MODEL, 'expected_effort': EFFORT, 'scene_sha256': case['initial_scene_sha256'],
                'motion_decision_budget': budget['motion_decisions'], 'process_wall_budget_s': budget['process_wall_s'],
                'native_wall_budget_s': budget['native_wall_s']}
    reasons = [f'metadata_mismatch:{key}' for key, value in expected.items() if row.get(key) != value]
    if observed_scene != case['initial_scene_sha256']:
        reasons.append('native_scene_mismatch')
    if native.get('task_id') != NATIVE_TASK.get(case['layout_id'], TASK):
        reasons.append('native_task_mismatch')
    if arm == 'A' and any(row.get(key) for key in ('skill_searches', 'skill_inspections', 'skill_requests')):
        reasons.append('baseline_used_skill_module')
    if (not SHA256.fullmatch(row.get('v0_manifest_sha256') or '') or type(native.get('decisions')) is not int
            or not native['executed_actions'] <= native['decisions'] <= budget['motion_decisions']):
        reasons.append('baseline_manifest_or_decision_budget_unattested')
    return reasons


def _rows_from(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _stage(run, native):
    try:
        trace = [row for row in _rows_from(run/'episode.jsonl') if row.get('event') in STAGE_EVENTS]
        classified = classify(trace, native)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {'stage_evidence_complete': False, 'evidence_issues': [str(error)]}
    classified.pop('success')
    try:
        classified['tool_wall_covered'] = _add_tool_wall(classified, trace, _rows_from(run/'calls.jsonl'))
    except (OSError, ValueError, KeyError, TypeError):
        classified['tool_wall_covered'] = False
    classified.pop('decisions_by_step')
    return classified


def _archive(run, case, arm, retry, plan, plan_hash):
    issues = []
    native = _read(run/'result.json', issues)
    generation = _read(run/'generation.json', issues)
    metrics = _read(run/'metrics.json', issues)
    try:
        row = episode(run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        row = {}
        issues.append(f'Existing episode reader: {error}')
    try:
        scene = initial_fingerprint(run, 'native_initial_poses')
    except (OSError, ValueError, KeyError, TypeError) as error:
        scene = None
        issues.append(f'Native scene fingerprint: {error}')
    telemetry = generation.get('model_telemetry') or metrics
    cost = extraction_cost({**telemetry, 'effective_models': telemetry.get('models')})
    row.update({key: _number(cost.get(key)) for key in COST_FIELDS if key in cost})
    for total, part in (('input_tokens', 'cached_input_tokens'), ('output_tokens', 'reasoning_output_tokens')):
        if row.get(total) is not None and row.get(part) is not None and row[part] > row[total]:
            issues.append(f'{part} exceeds {total}')
            row[part] = None
    row.update(effective_models=telemetry.get('models'), effective_efforts=telemetry.get('reasoning_efforts'),
               codex_thread_ids=generation.get('thread_ids'), standard_token_value_usd=cost['standard_token_value_usd'],
               actual_billed_usd=None, model_telemetry_source=telemetry.get('model_telemetry_source'),
               native_status=native.get('status'), termination_reason=native.get('termination_reason'),
               generation_status=generation.get('status'), generation_stop_reason=generation.get('stop_reason'),
               generation_errors=generation.get('errors'), raw_native_success=native.get('success'),
               native_result_error=native.get('error'), observed_native_scene_sha256=scene,
               archive_issues=issues, planned_case_id=case['episode_id'], planned_arm=arm, attempt_number=retry,
               archive=run.name, archive_path=str(run))
    row['exclusion_reasons'] = _result_reasons(row, native, generation, metrics, case, plan, plan_hash, arm, scene)
    row['valid'] = not row['exclusion_reasons']
    row['native_success'] = native['success'] if row['valid'] else None
    row['stage_evidence'] = _stage(run, native) if row['valid'] else None
    stages = row['stage_evidence']
    if stages and stages['stage_evidence_complete']:
        row['concurrent_grasp_success'] = stages['stages']['establish_dual_grasp']['completed']
        row['repeated_native_decisions'] = sum(stage['repeat_decisions'] for stage in stages['stages'].values())
    row['available_artifacts'] = [name for name in (*EVIDENCE_FILES, 'metrics.json', 'codex_events.jsonl',
                                 'codex_model_otel.jsonl', 'skill_events.jsonl') if (run/name).is_file()]
    return row


def _coverage(rows, keys):
    result = {}
    for key in keys:
        values = [value for row in rows if (value := _number(row.get(key))) is not None]
        total = sum(values) if values else None
        result[key] = {'observed_total': total, 'coverage': len(values),
                       'complete_total': total if len(values) == len(rows) else None,
                       'mean_observed': mean(values) if values else None, 'median_observed': median(values) if values else None}
    return result


def _stage_totals(rows):
    classified = [row['stage_evidence']['stages'] for row in rows if row['stage_evidence']
                  and row['stage_evidence']['stage_evidence_complete']]
    totals = {}
    for name in STAGES:
        values = [row[name] for row in classified]
        reached = sum(row['reached'] for row in values)
        completed = sum(row['completed'] for row in values)
        totals[name] = {'reached': reached, 'completed': completed, 'stage_evidence_coverage': len(values),
                        'completion_rate': completed / len(values) if values else None,
                        'completion_rate_given_reached': completed / reached if reached else None,
                        'repeated_native_decisions': sum(row['repeat_decisions'] for row in values) if values else None}
    return totals


def _groups(cases, arms, attempts):
    groups = {(case_id, arm): [] for case_id in cases for arm in arms}
    for row in attempts:
        groups[row['planned_case_id'], row['planned_arm']].append(row)
    return groups


def _select(group):
    valid = [row for row in group if row['valid']]
    return valid[0] if len(valid) == 1 else None


def _pair(a, d):
    if a is None or d is None:
        return {}, 'missing_or_duplicate_valid_arm'
    if any(a.get(key) is None or a[key] != d.get(key) for key in MATCH_FIELDS):
        return {}, 'unmatched_common_settings'
    return {key: d[key] - a[key] if a.get(key) is not None and d.get(key) is not None else None
            for key in PAIR_FIELDS}, None


def _paired(cases, groups, chosen):
    pairs = []
    for case in cases:
        a, d = (chosen[case, arm] for arm in ('A', 'D'))
        deltas, issue = _pair(a, d)
        pairs.append({'case_id': case, 'matched': issue is None, 'unmatched_reason': issue,
                      'valid_attempts_by_arm': {arm: sum(row['valid'] for row in groups[case, arm]) for arm in ('A', 'D')},
                      'selected_archive_by_arm': {arm: row['archive'] if row else None for arm, row in (('A', a), ('D', d))},
                      'native_success_by_arm': {arm: row['native_success'] if row else None for arm, row in (('A', a), ('D', d))},
                      'D_minus_A': deltas})
    matched = [row for row in pairs if row['matched']]
    patterns = Counter((row['native_success_by_arm']['A'], row['native_success_by_arm']['D']) for row in matched)
    effects = {}
    for key in PAIR_FIELDS:
        values = [row['D_minus_A'][key] for row in matched if row['D_minus_A'][key] is not None]
        effects[key] = {'coverage': len(values), 'mean_D_minus_A': mean(values) if values else None,
                        'median_D_minus_A': median(values) if values else None}
    return {'pairs': pairs, 'matched_count': len(matched),
            'paired_native_success': {'both': patterns[True, True], 'A_only': patterns[True, False],
                                      'D_only': patterns[False, True], 'neither': patterns[False, False]},
            'effects': effects}


def _manifest(cases, chosen):
    layouts, episodes = {}, []
    for case_id, case in cases.items():
        row = chosen[case_id, 'A']
        if not row or not (row['stage_evidence'] or {}).get('stage_evidence_complete'):
            return None, f'{case_id}: need one valid A archive with complete stage evidence'
        layout, scene = case['layout_id'], case['initial_scene_sha256']
        if layout not in NATIVE_TASK or layouts.setdefault(layout, scene) != scene:
            return None, f'{case_id}: baseline bottleneck analyzer has no matching registered layout'
        archive = Path(row['archive_path'])
        try:
            digests = {name: digest_file(archive/name) for name in EVIDENCE_FILES}
        except OSError as error:
            return None, f'{case_id}: {error}'
        episodes.append({'episode_id': archive.name, 'archive': archive.name, 'arm': 'A', 'layout_id': layout,
                         'seed': case['seed'], 'sha256': digests})
    if len(set(layouts.values())) != len(layouts):
        return None, 'The bottleneck analyzer requires distinct geometry hashes across layout IDs'
    return {'schema_version': 1, 'task_id': TASK, 'role': 'development', 'layout_fingerprints': layouts,
            'episodes': episodes}, None


def summarize(phase, plan_path, archive):
    plan, plan_hash, cases = _plan(plan_path, phase)
    arms = ('A',) if phase == 'development' else ('A', 'D')
    prefix = PREFIXES[phase]
    attempts, unexpected = [], []
    for run in sorted(archive.iterdir()):
        if not run.is_dir() or not run.name.startswith(prefix):
            continue
        match = RUN.fullmatch(run.name.removeprefix(prefix))
        if not match or match['case'] not in cases or match['arm'] not in arms:
            unexpected.append(run.name)
            continue
        attempts.append(_archive(run, cases[match['case']], match['arm'], int(match['attempt']), plan, plan_hash))
    sessions = Counter(thread for row in attempts for thread in (row.get('codex_thread_ids') or []) if isinstance(thread, str))
    for row in attempts:
        if row['valid'] and sessions[row['codex_thread_ids'][0]] > 1:
            row.update(valid=False, native_success=None, stage_evidence=None, concurrent_grasp_success=None,
                       repeated_native_decisions=None, exclusion_reasons=['model_session_reused'])
    groups = _groups(cases, arms, attempts)
    chosen = {key: _select(rows) for key, rows in groups.items()}
    by_arm = {}
    for arm in arms:
        all_tries = [row for row in attempts if row['planned_arm'] == arm]
        selected = [row for (case, group_arm), row in chosen.items() if group_arm == arm and row is not None]
        metrics = aggregate(selected).get(arm, {})
        for key in ('launched', 'valid', 'succeeded', 'invalid', 'native_status_counts', 'success_rate'):
            metrics.pop(key, None)
        by_arm[arm] = {**metrics, 'planned_cases': len(cases), 'archived_attempts': len(all_tries),
                       'valid_attempts': sum(row['valid'] for row in all_tries),
                       'invalid_attempts': sum(not row['valid'] for row in all_tries),
                       'selected_cases': len(selected), 'missing_valid_cases': [case for case in cases if not chosen[case, arm]],
                       'duplicate_valid_cases': [case for case in cases if sum(row['valid'] for row in groups[case, arm]) > 1],
                       'successes': sum(row['native_success'] for row in selected),
                       'success_rate': sum(row['native_success'] for row in selected) / len(selected) if selected else None,
                       'native_status_counts': dict(Counter(row.get('native_status') or 'missing' for row in all_tries)),
                       'invalid_by_reason': dict(Counter(reason for row in all_tries for reason in row['exclusion_reasons'])),
                       'cost_all_attempts': _coverage(all_tries, COST_FIELDS), 'stage_totals': _stage_totals(selected)}
    manifest, issue = _manifest(cases, chosen) if phase == 'development' else (None, None)
    report = {'schema_version': 1, 'task_id': TASK, 'phase': phase, 'plan_sha256': plan_hash,
              'planned_case_ids': list(cases), 'expected_model': MODEL, 'expected_effort': EFFORT,
              'budget': plan['budget'], 'snapshot_sha256': plan.get('snapshot_sha256'), 'attempts': attempts,
              'by_arm': by_arm, 'pairing': _paired(cases, groups, chosen) if phase == 'evaluation' else None,
              'unexpected_archive_directories': unexpected, 'development_manifest_ready': manifest is not None,
              'development_manifest_issue': issue, 'actual_billed_usd': None,
              'method': {'outcome': 'Exactly one admissible native result per registered case and arm. Native evidence alone determines task success.',
                         'stage': 'Offline native stage evidence is available only for complete joinable traces.',
                         'cost': 'All archived attempts contribute available measurements. Dollar values use the complete Sol Standard token rate card. Wall sums can overlap across GPUs.'}}
    return report, manifest


def _write(path, report):
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=tuple(SCOPES))
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--development-manifest', type=Path)
    args = parser.parse_args()
    if args.development_manifest and args.phase != 'development':
        parser.error('--development-manifest is available only in the development phase')
    report, manifest = summarize(args.phase, args.plan, args.archive.resolve())
    _write(args.output, report)
    if args.development_manifest and manifest is not None:
        args.development_manifest.touch(exist_ok=False)
        _write(args.development_manifest, manifest)


if __name__ == '__main__':
    main()
