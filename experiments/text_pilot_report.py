"""Audit registered text-Skill episodes without pooling legacy baseline rollouts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median
from tempfile import NamedTemporaryFile

from EvoReuse.analysis.marker_stages import OUTCOMES
from EvoReuse.experiments.marker_heldout_telemetry import OBSERVED_ONLY, _covered_value, _metric_coverage
from EvoReuse.experiments.marker_scaling_report import SHA256, _number, _rows_from
from EvoReuse.experiments.report import REPORT_METRICS, _cell_counts, extraction_cost
from EvoReuse.experiments.study import EFFORT, MODEL, initial_fingerprint
from EvoReuse.runtime.run_pyrualean_r5 import V0_MANIFEST_SHA256
from EvoReuse.skills.text_acquisition import load_catalog


POLICIES = {'A': 'no_text', 'B': 'all_text', 'C': 'retrieve_text'}
BUDGET_FIELDS = {'motion_decision_budget': 'motion_decisions', 'process_wall_budget_s': 'process_wall_s',
                 'native_wall_budget_s': 'native_wall_s'}
RUN = re.compile(r'(?P<task>L[1-3]-\d\d)_textpilot_(?P<case>[\w.-]+)_try(?P<attempt>[1-9][0-9]*)_(?P<arm>[ABC])', re.ASCII)
TRACE_FIELDS = ('planner_rejections', 'unclassified_rejections', 'repeated_planner_rejections',
                'repeated_planner_reason_rejections', 'collision_blocked_decisions', 'grasp_close_decisions',
                'grasp_close_with_authoritative_feedback', 'explicit_grasp_check_rejections',
                'explicit_failed_close_decisions', 'failed_grasp_decisions', 'grasp_close_with_empty_signal',
                'observed_suspected_empty_closes', 'suspected_empty_close_decisions')
RETRIEVAL_FIELDS = ('skill_searches', 'nonempty_skill_searches', 'skill_inspections',
                    'skill_inspections_succeeded', 'retrieval_wall_s')
METRICS = tuple(dict.fromkeys((*REPORT_METRICS, *TRACE_FIELDS, *RETRIEVAL_FIELDS, 'standard_token_value_usd')))
ATTESTATIONS = ('usage_complete', 'usage_coverage', 'gpt_attempt_coverage', 'model_request_latency_coverage',
                'server_inference_coverage', 'model_telemetry_source')


def _load(path):
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise ValueError(f'Expected a JSON object at {path}')
    return payload


def _plan(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    if (type(plan.get('schema_version')) is not int or plan['schema_version'] != 1
            or plan.get('purpose') != 'evoreuse_text_skill_study' or plan.get('model') != MODEL
            or plan.get('reasoning_effort') != EFFORT
            or not all(SHA256.fullmatch(plan.get(key) or '') for key in (
                'runtime_sha256', 'text_catalog_sha256', 'evidence_review_sha256'))):
        raise ValueError('Expected a registered, reviewed GPT-6.2 Sol xhigh text-Skill study')
    cases, assignments = {}, set()
    for case in plan['cases']:
        name = case['case_id']
        budget = {**plan['budget'], **case.get('budget', {})}
        motion = budget.get('motion_decisions')
        assignment = (case['task_id'], case['layout_id'], case['seed'])
        arms = case['arms']
        if (not re.fullmatch(r'[\w.-]+', name, flags=re.ASCII) or name in cases
                or not re.fullmatch(r'L[1-3]-\d\d', case['task_id'], flags=re.ASCII)
                or not case['layout_id'] or type(case['seed']) is not int or case['seed'] < 0
                or assignment in assignments or not SHA256.fullmatch(case['initial_scene_sha256'])
                or not arms or len(set(arms)) != len(arms) or set(arms) - POLICIES.keys()
                or type(motion) is not int or motion <= 0 or not _number(budget.get('process_wall_s'))
                or _number(budget.get('native_wall_s')) is None):
            raise ValueError(f'Invalid or conflicting registered assignment: {name}')
        cases[name] = {**case, 'budget': budget}
        assignments.add(assignment)
    if not cases:
        raise ValueError('No text-Skill cases were registered')
    return plan, sha256(raw).hexdigest(), cases


def _trace(path, count):
    """Measure explicit native outcomes and exact-target planner retry streaks."""
    decisions, outcomes = {}, {}
    for row in _rows_from(path):
        event = row.get('event')
        if event not in OUTCOMES and event != 'decision':
            continue
        target = decisions if event == 'decision' else outcomes
        step = row.get('step')
        if type(step) is not int or step in target:
            raise ValueError('Ambiguous native decision or outcome step')
        target[step] = row
    if list(decisions) != list(range(1, count + 1)) or decisions.keys() != outcomes.keys():
        raise ValueError('Native decisions do not reconcile with outcomes and final result')

    counts, codes = Counter(), Counter()
    rejected_targets, rejected_reasons = set(), set()
    for step, decision in decisions.items():
        outcome = outcomes[step]
        action = decision['action']
        if action != outcome['action']:
            raise ValueError(f'Native action differs from its outcome at step {step}')
        feedback = outcome['observation']['feedback']
        status = feedback['status']
        metrics = feedback.get('metrics', {})
        failure = metrics.get('planning_failure')
        if isinstance(failure, dict) and status == 'rejected' and failure.get('code'):
            reason = (failure.get('arm'), failure.get('stage'), failure['code'])
            target = (reason, json.dumps(action['commands'], sort_keys=True, separators=(',', ':')))
            counts['planner_rejections'] += 1
            codes[failure['code']] += 1
            counts['repeated_planner_rejections'] += target in rejected_targets
            counts['repeated_planner_reason_rejections'] += reason in rejected_reasons
            rejected_targets.add(target)
            rejected_reasons.add(reason)
        else:
            rejected_targets.clear()
            rejected_reasons.clear()
            if status == 'rejected' and outcome['event'] != 'grasp_check_rejected':
                counts['unclassified_rejections'] += 1
        counts['collision_blocked_decisions'] += status == 'collision_blocked'
        grasp_rejected = outcome['event'] == 'grasp_check_rejected'
        counts['explicit_grasp_check_rejections'] += grasp_rejected
        closing = {cmd['arm'] for cmd in action['commands']
                   if cmd['kind'] == 'gripper' and cmd['values'] == [0]}
        if closing:
            counts['grasp_close_decisions'] += 1
            arms = metrics.get('arms', {})
            feedback_by_arm = [arms.get(arm, {}) for arm in closing]
            confirmations = [record.get('grasp_confirmed') for record in feedback_by_arm]
            checked = grasp_rejected or any(value is False for value in confirmations) or all(
                value is True for value in confirmations)
            counts['grasp_close_with_authoritative_feedback'] += checked
            counts['failed_grasp_decisions'] += grasp_rejected or any(value is False for value in confirmations)
            empty_signals = [record.get('empty_grasp_suspected') for record in feedback_by_arm]
            counted_empty = any(value is True for value in empty_signals)
            counts['grasp_close_with_empty_signal'] += counted_empty or all(value is False for value in empty_signals)
            counts['suspected_empty_close_decisions'] += counted_empty

    values = {key: counts[key] for key in TRACE_FIELDS}
    values['explicit_failed_close_decisions'] = counts['failed_grasp_decisions']
    values['observed_suspected_empty_closes'] = counts['suspected_empty_close_decisions']
    if values['grasp_close_with_authoritative_feedback'] != values['grasp_close_decisions']:
        values['failed_grasp_decisions'] = None
    if values['grasp_close_with_empty_signal'] != values['grasp_close_decisions']:
        values['suspected_empty_close_decisions'] = None
    return values, dict(sorted(codes.items()))


def _retrieval(path, arm, catalog, task):
    if not path.is_file() and arm == 'C':
        return dict.fromkeys(RETRIEVAL_FIELDS), None, [], None
    rows = list(_rows_from(path)) if path.is_file() else []
    if (arm != 'C' and rows) or any(row.get('event') not in {'search_skills', 'inspect_skill'} for row in rows):
        raise ValueError('Recorded tool calls outside the registered text-only policy')
    search = [row for row in rows if row['event'] == 'search_skills']
    inspect = [row for row in rows if row['event'] == 'inspect_skill']
    successful = [row['skill_id'] for row in inspect if row.get('status') == 'ok']
    seconds = [_number(row.get('elapsed_s')) for row in rows]
    scopes = Counter()
    if catalog is not None:
        for skill_id in successful:
            origins = catalog.get(skill_id)
            scope = 'unknown' if not origins else 'same_task_source' if task in origins else 'other_tasks_only'
            scopes[scope] += 1
    values = {'skill_searches': len(search), 'nonempty_skill_searches': sum(bool(row.get('returned_ids')) for row in search),
              'skill_inspections': len(inspect), 'skill_inspections_succeeded': len(successful),
              'retrieval_wall_s': sum(seconds) if all(value is not None for value in seconds) else None}
    return values, dict(Counter(successful)), rows, dict(scopes) if catalog is not None else None


def _attempt(path, case, arm, number, plan, digest, catalog):
    row = {'archive': path.name, 'archive_path': str(path), 'case_id': case['case_id'], 'arm': arm,
           'task_id': case['task_id'], 'layout_id': case['layout_id'], 'seed': case['seed'], 'attempt': number,
           'status': 'pending', 'valid': False, 'native_success': None, 'exclusion_reasons': [], 'archive_issues': []}
    if 'layout_kind' in case:
        row['layout_kind'] = case['layout_kind']
    native_path = path/'result.json'
    if not native_path.is_file():
        return row
    row['status'] = 'invalid'
    try:
        native = _load(native_path)
        metadata, generation, metrics = (_load(path/name) for name in ('text_study.json', 'generation.json', 'metrics.json'))
        scene = initial_fingerprint(path, 'native_initial_poses')
    except (OSError, ValueError, KeyError, TypeError) as error:
        row['exclusion_reasons'].append('required_archive_evidence_unavailable')
        row['archive_issues'].append(str(error))
        return row

    budget = case['budget']
    expected = {key: plan[key] for key in ('runtime_sha256', 'text_catalog_sha256', 'model', 'reasoning_effort')}
    expected.update({key: row[key] for key in ('arm', 'case_id', 'task_id', 'layout_id', 'seed')})
    expected.update({field: budget[name] for field, name in BUDGET_FIELDS.items()})
    expected.update(study_sha256=digest, scene_sha256=case['initial_scene_sha256'], policy=POLICIES[arm])
    if 'harness_sha256' in plan:
        expected.update(harness_sha256=plan['harness_sha256'], v0_manifest_sha256=V0_MANIFEST_SHA256)
    if 'layout_kind' in case:
        expected['layout_kind'] = case['layout_kind']
    reasons = row['exclusion_reasons']
    reasons.extend(f'metadata_mismatch:{key}' for key, value in expected.items() if metadata.get(key) != value)
    if scene != case['initial_scene_sha256']:
        reasons.append('native_scene_mismatch')
    if native.get('task_id') != case.get('native_task_id', case['task_id']):
        reasons.append('native_task_mismatch')
    decisions, actions = native.get('decisions'), native.get('executed_actions')
    if native.get('status') == 'zero_actions' or actions == 0:
        reasons.append('zero_actions')
    elif (native.get('status') != 'finished' or native.get('error') or native.get('evaluation_validity') != 'valid'
          or native.get('task_evaluated') is not True or type(native.get('success')) is not bool
          or metrics.get('status') != 'finished' or type(decisions) is not int or type(actions) is not int
          or not 0 < actions <= decisions <= budget['motion_decisions']):
        reasons.append('incomplete_native_result')
    if (generation.get('runtime') != 'codex' or not (generation.get('status') == 'completed'
            or generation.get('status') == 'timeout' and generation.get('stop_reason') == 'deadline')):
        reasons.append('incomplete_model_run')
    if generation.get('r5_api_profile') != 'pyrualean-r5-api-v0':
        reasons.append('r5_api_profile_unattested')
    telemetry = generation.get('model_telemetry') or {}
    model, effort = telemetry.get('models'), telemetry.get('reasoning_efforts')
    if model != [plan['model']] or effort != [plan['reasoning_effort']]:
        reasons.append('effective_model_or_effort_unattested')
    sessions = generation.get('thread_ids')
    if not isinstance(sessions, list) or len(sessions) != 1 or not isinstance(sessions[0], str) or not sessions[0]:
        reasons.append('fresh_model_session_unattested')
    row.update({field: metrics.get(field) for field in REPORT_METRICS})
    row.update({field: telemetry.get(field) for field in (*ATTESTATIONS, *(field for field in REPORT_METRICS if field in telemetry))})
    row.update(_cell_counts(path))
    row.update({key: native.get(key) for key in ('executed_actions', 'rejected_actions', 'action_timeouts', 'completed_steps')})
    row.update(native_decisions=decisions, native_status=native.get('status'), terminology='native_scorer',
               raw_native_success=native.get('success'), termination_reason=native.get('termination_reason'),
               generation_status=generation.get('status'), generation_stop_reason=generation.get('stop_reason'),
               observed_native_scene_sha256=scene, effective_models=model, effective_efforts=effort,
               codex_thread_ids=sessions, actual_billed_usd=None,
               standard_token_value_usd=extraction_cost({**telemetry, 'effective_models': model})['standard_token_value_usd'])
    for total, part in (('input_tokens', 'cached_input_tokens'), ('output_tokens', 'reasoning_output_tokens')):
        total_value, part_value = _number(row.get(total)), _number(row.get(part))
        if total_value is not None and part_value is not None and part_value > total_value:
            row['archive_issues'].append(f'{part} exceeds {total}')
            row[part] = None
    try:
        values, inspected, tool_events, source_scopes = _retrieval(path/'skill_events.jsonl', arm, catalog, case['task_id'])
        row.update(values, inspected_text_skills=inspected, text_skill_events=tool_events,
                   inspected_skill_source_scopes=source_scopes)
    except (OSError, ValueError, TypeError, KeyError) as error:
        reasons.append('text_policy_evidence_invalid')
        row['archive_issues'].append(str(error))
    if reasons:
        return row
    row.update(valid=True, status='valid', native_success=native['success'])
    try:
        evidence, codes = _trace(path/'episode.jsonl', decisions)
        row.update(evidence, planner_rejection_codes=codes, native_action_evidence_complete=True)
    except (OSError, ValueError, TypeError, KeyError) as error:
        row.update(dict.fromkeys(TRACE_FIELDS), native_action_evidence_complete=False)
        row['archive_issues'].append(f'Native action trace: {error}')
    return row


def _rate(events, denominator):
    return {'count': events, 'denominator': denominator, 'rate': events / denominator if denominator else None}


def _summarize_arm(rows):
    retrieval = [row for row in rows if row.get('skill_searches') is not None]
    inspected, source_scopes = Counter(), Counter()
    for row in retrieval:
        inspected.update(row.get('inspected_text_skills') or {})
        source_scopes.update(row.get('inspected_skill_source_scopes') or {})
    return {'selected_cases': len(rows), 'native_task_success': _rate(sum(row['native_success'] for row in rows), len(rows)),
            'native_termination_reasons': dict(Counter(row['termination_reason'] or 'unrecorded' for row in rows)),
            'retrieval': {'covered_episodes': len(retrieval),
                          'episodes_with_search': _rate(sum(row['skill_searches'] > 0 for row in retrieval), len(retrieval)),
                          'episodes_with_hit': _rate(sum(row['nonempty_skill_searches'] > 0 for row in retrieval), len(retrieval)),
                          'episodes_with_inspection': _rate(sum(row['skill_inspections_succeeded'] > 0 for row in retrieval),
                                                            len(retrieval)),
                          'successful_inspections_by_skill': dict(inspected),
                          'successful_inspections_by_source_scope': dict(source_scopes)},
            'metric_coverage': {field: _metric_coverage(rows, field) for field in METRICS}}


def _pair(case_ids, selected, first, second, *, details=True):
    pairs = [(case, selected[case, first], selected[case, second]) for case in case_ids
             if (case, first) in selected and (case, second) in selected]
    outcomes = Counter((a['native_success'], b['native_success']) for _, a, b in pairs)
    metrics = {}
    for field in METRICS if details else ('gpt_request_attempts', 'input_tokens', 'output_tokens',
            'first_frame_to_result_s', 'planner_rejections', 'repeated_planner_rejections', 'failed_grasp_decisions'):
        if field in OBSERVED_ONLY:
            continue
        comparable = []
        for case, a, b in pairs:
            first_value, second_value = _covered_value(a, field), _covered_value(b, field)
            if first_value is not None and second_value is not None:
                comparable.append((case, first_value, second_value))
        left, right = [a for _, a, _ in comparable], [b for _, _, b in comparable]
        deltas = [b-a for _, a, b in comparable]
        metrics[field] = {'matched_pair_denominator': len(pairs), 'complete_pairs': len(comparable),
                          'case_ids': [case for case, _, _ in comparable],
                          'first_total': sum(left) if left else None, 'second_total': sum(right) if right else None,
                          'first_mean': mean(left) if left else None, 'second_mean': mean(right) if right else None,
                          'mean_second_minus_first': mean(deltas) if deltas else None,
                          'median_second_minus_first': median(deltas) if deltas else None}
    return {'first_arm': first, 'second_arm': second, 'planned_pairs': len(case_ids), 'matched_count': len(pairs),
            'pairs': [{'case_id': case, 'first_archive': a['archive'], 'second_archive': b['archive'],
                       'first_success': a['native_success'], 'second_success': b['native_success']} for case, a, b in pairs],
            'paired_success': {'both': outcomes[True, True], 'first_only': outcomes[True, False],
                               'second_only': outcomes[False, True], 'neither': outcomes[False, False]},
            'matched_metrics': metrics}


def _historical_reference(path):
    data = _load(path)
    outcomes = data['pyrua_totals']
    return {'source': str(path), 'source_sha256': sha256(path.read_bytes()).hexdigest(),
            'status': 'historical_reference_only', 'included_in_pairs': False,
            'native_task_success': _rate(outcomes['successes'], outcomes['valid_episodes']),
            'by_task': {entry['task']: _rate(entry['totals']['successes'], entry['totals']['valid_episodes'])
                        for entry in data['tasks']}}


def summarize(plan_path, archive_root, *, legacy_a=None, catalog=None):
    plan, digest, cases = _plan(plan_path)
    historical = _historical_reference(legacy_a) if legacy_a else None
    if (historical and plan.get('historical_a_report_sha256')
            and historical['source_sha256'] != plan['historical_a_report_sha256']):
        raise ValueError('Supplied historical reference differs from the registered archived baseline')
    skill_origins = None
    if catalog is not None:
        index = load_catalog(catalog)
        if index['sha256'] != plan['text_catalog_sha256']:
            raise ValueError('Catalog digest differs from the registered text study')
        skill_origins = {item['skill_id']: item.get('source_tasks') for item in index['skills']}
    groups, attempts, foreign = defaultdict(list), [], []
    for path in sorted(archive_root.iterdir()):
        match = RUN.fullmatch(path.name)
        if not match or not path.is_dir():
            continue
        name, arm = match['case'], match['arm']
        if name not in cases or cases[name]['task_id'] != match['task'] or arm not in cases[name]['arms']:
            foreign.append(path.name)
            continue
        row = _attempt(path, cases[name], arm, int(match['attempt']), plan, digest, skill_origins)
        groups[name, arm].append(row)
        attempts.append(row)
    sessions = Counter(thread for row in attempts for thread in row.get('codex_thread_ids') or []
                       if isinstance(thread, str))
    for row in attempts:
        if row['valid'] and sessions[row['codex_thread_ids'][0]] > 1:
            row.update(valid=False, status='invalid', native_success=None, exclusion_reasons=['model_session_reused'])
    selected, missing = {}, []
    for name, case in cases.items():
        for arm in case['arms']:
            rows = groups[name, arm]
            eligible = [row for row in rows if row['valid']]
            if len(eligible) == 1:
                selected[name, arm] = eligible[0]
                continue
            status = ('multiple_valid_attempts' if eligible else 'pending' if any(row['status'] == 'pending'
                      for row in rows) else 'no_valid_attempt' if rows else 'not_archived')
            missing.append({'case_id': name, 'task_id': case['task_id'], 'arm': arm, 'reason': status})
    pairings = {}
    for first, second in (('B', 'C'), ('A', 'B'), ('A', 'C')):
        eligible_cases = [name for name, case in cases.items() if {first, second} <= set(case['arms'])]
        pairings[f'{first}_vs_{second}'] = _pair(eligible_cases, selected, first, second)
    by_arm, by_task = {}, {}
    for arm in POLICIES:
        rows = [row for (_, assigned), row in selected.items() if assigned == arm]
        by_arm[arm] = _summarize_arm(rows)
        by_arm[arm]['planned_cases'] = sum(arm in case['arms'] for case in cases.values())
    for task in sorted({case['task_id'] for case in cases.values()}):
        ids = [name for name, case in cases.items() if case['task_id'] == task]
        by_task[task] = {
            **{arm: _summarize_arm([selected[name, arm] for name in ids if (name, arm) in selected]) for arm in POLICIES},
            'registered_geometry_count': len({cases[name]['initial_scene_sha256'] for name in ids}),
            'layout_kinds': dict(Counter(cases[name].get('layout_kind') or 'unrecorded' for name in ids)),
            'B_vs_C': _pair(ids, selected, 'B', 'C', details=False),
        }
    return {'schema_version': 1, 'purpose': plan['purpose'], 'plan_sha256': digest,
            'text_catalog_sha256': plan['text_catalog_sha256'], 'evidence_review_sha256': plan['evidence_review_sha256'],
            'by_arm': by_arm, 'by_task': by_task, 'pairings': pairings, 'attempts': attempts,
            'historical_A': historical,
            'missing_valid_assignments': missing, 'foreign_archive_names': foreign,
            'excluded_attempts': [row['archive'] for row in attempts if row['status'] == 'invalid'],
            'method': {'pairing': 'Both arms must pass the same registered layout, model, budget and runtime checks.',
                       'legacy': 'The Nov 20 baseline is descriptive and never participates in the paired estimates.',
                       'transfer': 'The catalog includes historical evidence from these tasks. Inspecting other-task-only cards does not make the whole test cross-task. Repeated seeds with the same scene digest count as one geometry.',
                       'planner_retry': 'Exact command repeat within an uninterrupted explicit planner-rejection streak. The same native arm, planner stage and reason are also counted across changed targets.',
                       'grasp_failure': 'Failed closes require explicit native confirmation or rejection. Empty grasp suspicion is a separate proxy. A total is left unknown when a close lacks authoritative evidence.',
                       'telemetry': 'Coverage and paired estimates use complete evidence for each metric. Cached input and reasoning tokens are subsets.'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--legacy-a', type=Path)
    parser.add_argument('--catalog', type=Path)
    args = parser.parse_args()
    result = summarize(args.plan, args.archive, legacy_a=args.legacy_a, catalog=args.catalog)
    with NamedTemporaryFile('w', encoding='utf-8', dir=args.output.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')
            output.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
