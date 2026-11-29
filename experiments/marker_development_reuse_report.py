"""Compare fixed L2-01 development resets with and without a frozen Skill library."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

from EvoReuse.analysis.marker_stages import STAGES
from EvoReuse.experiments.marker_scaling_report import (
    COST_FIELDS, RUN, SHA256, TASK, _archive, _coverage, _groups, _number, _plan,
    _select, _stage_totals,
)
from EvoReuse.experiments.report import MATCH_FIELDS, REPORT_METRICS, extraction_cost


ARMS = ('A', 'D')
PREFIXES = {'A': 'L2-01_mscale_dev_', 'D': 'L2-01_mscale_reuse_'}
PAIR_MATCH_FIELDS = tuple(field for field in MATCH_FIELDS if field != 'snapshot_sha256')
USAGE_FIELDS = tuple(dict.fromkeys((*COST_FIELDS, *REPORT_METRICS, 'skill_searches',
                                    'skill_inspections', 'nonempty_skill_searches', 'repeated_native_decisions')))
DEVELOPMENT_COST_FIELDS = (*COST_FIELDS, 'sam3_requests', 'sam3_request_wall_s')
TOKEN_SUBTOTALS = {'cached_input_tokens', 'reasoning_output_tokens'}
TOKEN_FIELDS = {'input_tokens', 'output_tokens'} | TOKEN_SUBTOTALS
USAGE_ATTESTATIONS = ('usage_complete', 'usage_coverage', 'gpt_attempt_coverage')
NO_MODEL_FIELDS = (*TOKEN_FIELDS, 'gpt_request_attempts', 'codex_otel_observed_attempts',
                   'gpt_successful_responses', 'model_request_wall_s', 'standard_token_value_usd')
SKILL_PHASES = {'searched': 'skill_searches', 'retrieved': 'nonempty_skill_searches',
                'inspected': 'skill_inspections', 'invoked': 'skill_requests',
                'motion': 'skill_decisions', 'verified': 'skill_verified'}


def _plans(baseline_path, reuse_path):
    baseline, baseline_hash, cases = _plan(baseline_path, 'development')
    raw = reuse_path.read_bytes()
    reuse = json.loads(raw)
    if (len(cases) != 10 or reuse.get('schema_version') != 1
            or reuse.get('scope') != 'development' or reuse.get('arms') != list(ARMS)
            or reuse.get('measured_arm') != 'D' or reuse.get('development_baseline_plan_sha256') != baseline_hash
            or not SHA256.fullmatch(reuse.get('snapshot_sha256') or '')
            or any(reuse.get(key) != baseline[key] for key in (
                'model', 'reasoning_effort', 'runtime_sha256', 'budget', 'scene_fingerprint'))):
        raise ValueError('The ten development resets require matched settings and one frozen EvoReuse library')
    reuse_cases = reuse['cases']
    if len(reuse_cases) != len(cases) or {row['episode_id']: row for row in reuse_cases} != cases:
        raise ValueError('The EvoReuse plan must repeat exactly the baseline development cases')
    return {'A': (baseline, baseline_hash), 'D': (reuse, sha256(raw).hexdigest())}, cases


def _attempts(archive_root, plans, cases):
    attempts, unexpected = [], []
    for run in sorted(archive_root.iterdir()):
        if not run.is_dir():
            continue
        for arm, prefix in PREFIXES.items():
            if not run.name.startswith(prefix):
                continue
            match = RUN.fullmatch(run.name.removeprefix(prefix))
            if not match or match['case'] not in cases or match['arm'] != arm:
                unexpected.append(run.name)
                break
            plan, plan_hash = plans[arm]
            row = _archive(run, cases[match['case']], arm, int(match['attempt']), plan, plan_hash)
            row['skill_event_log_available'] = (run / 'skill_events.jsonl').is_file()
            attempts.append(row)
            break

    sessions = Counter(thread for row in attempts for thread in row.get('codex_thread_ids') or []
                       if isinstance(thread, str))
    for row in attempts:
        if row['valid'] and sessions[row['codex_thread_ids'][0]] > 1:
            row.update(valid=False, native_success=None, stage_evidence=None, concurrent_grasp_success=None,
                       repeated_native_decisions=None, exclusion_reasons=['model_session_reused'])
    return attempts, unexpected


def _rate(events, eligible):
    return {'count': events, 'denominator': eligible, 'rate': events/eligible if eligible else None}


def _complete_token(row, field):
    value = _number(row.get(field))
    if value is None or row.get('usage_complete') is not True:
        return None
    coverage = row.get('usage_coverage')
    if field in TOKEN_SUBTOTALS and isinstance(coverage, dict) and field in coverage:
        attempts = row.get('gpt_attempt_coverage')
        responses = _number(attempts.get('otlp_completions')) if isinstance(attempts, dict) else None
        if responses is None:
            responses = _number(row.get('gpt_successful_responses'))
        if responses is None or _number(coverage[field]) != responses:
            return None
    return value


def _usage_coverage(rows, fields):
    report = _coverage(rows, fields)
    for field in TOKEN_FIELDS.intersection(fields):
        strict = [value for row in rows if (value := _complete_token(row, field)) is not None]
        report[field].update(strict_coverage=len(strict), strict_observed_total=sum(strict) if strict else None,
                             complete_total=sum(strict) if strict and len(strict) == len(rows) else None)
    return report


def _stage_report(rows):
    summary = _stage_totals(rows)
    evidence = [row['stage_evidence']['stages'] for row in rows
                if row['stage_evidence'] and row['stage_evidence']['stage_evidence_complete']]
    for name, stats in summary.items():
        stats['tool_wall_coverage'] = _coverage([row[name] for row in evidence], ('tool_wall_s', 'repeat_tool_wall_s'))
    return summary


def _skill_use(rows):
    stats = {}
    for phase, field in SKILL_PHASES.items():
        counts = [value for row in rows if (value := _number(row.get(field))) is not None]
        stats[phase] = _rate(sum(count > 0 for count in counts), len(counts))
    invoked = sum(row.get('skill_requests', 0) for row in rows)
    verified = sum(row.get('skill_verified', 0) for row in rows)
    motions = sum(counts.get('motion_calls', 0) for row in rows for counts in row.get('skill_usage_by_id', {}).values())
    skills = {}
    for row in rows:
        for skill_id, values in row.get('skill_usage_by_id', {}).items():
            merged = skills.setdefault(skill_id, Counter())
            merged.update(values)
    return {'episode_rates': stats, 'motion_invocation_rate': _rate(motions, invoked),
            'verified_invocation_rate': _rate(verified, invoked),
            'event_log_present_episodes': sum(row['skill_event_log_available'] for row in rows),
            'by_skill': {skill_id: dict(counts) for skill_id, counts in sorted(skills.items())}}


def _arm_report(cases, groups, chosen, arm):
    attempts = [row for case_id in cases for row in groups[case_id, arm]]
    selected = [row for case_id in cases if (row := chosen[case_id, arm]) is not None]
    return {'planned_cases': len(cases), 'archived_attempts': len(attempts),
            'valid_attempts': sum(row['valid'] for row in attempts),
            'selected_cases': len(selected),
            'missing_or_duplicate_valid_cases': [case_id for case_id in cases if chosen[case_id, arm] is None],
            'duplicate_valid_cases': [case_id for case_id in cases if sum(row['valid'] for row in groups[case_id, arm]) > 1],
            'invalid_by_reason': dict(Counter(reason for row in attempts for reason in row['exclusion_reasons'])),
            'native_task_success': _rate(sum(row['native_success'] for row in selected), len(selected)),
            'stage_totals': _stage_report(selected), 'skill_usage': _skill_use(selected),
            'usage_selected_cases': _usage_coverage(selected, USAGE_FIELDS),
            'usage_all_attempts': _usage_coverage(attempts, USAGE_FIELDS)}


def _stage_outcomes(row):
    evidence = (row or {}).get('stage_evidence') or {}
    if not evidence.get('stage_evidence_complete'):
        return dict.fromkeys(STAGES)
    return {name: stage['completed'] for name, stage in evidence['stages'].items()}


def _pair(case, groups, chosen):
    case_id = case['episode_id']
    baseline, reuse = (chosen[case_id, arm] for arm in ARMS)
    mismatch = [] if baseline is None or reuse is None else [field for field in PAIR_MATCH_FIELDS
                        if baseline.get(field) is None or baseline.get(field) != reuse.get(field)]
    common = baseline is not None and reuse is not None and not mismatch
    deltas = {}
    if common:
        for key in USAGE_FIELDS:
            if key in TOKEN_FIELDS:
                a, d = _complete_token(baseline, key), _complete_token(reuse, key)
            else:
                a, d = _number(baseline.get(key)), _number(reuse.get(key))
            deltas[key] = d-a if a is not None and d is not None else None
    return {'case_id': case_id, 'seed': case['seed'], 'layout_id': case['layout_id'],
            'initial_scene_sha256': case['initial_scene_sha256'], 'matched': common,
            'unmatched_reason': None if common else 'mismatched_settings' if mismatch else 'missing_or_duplicate_valid_arm',
            'mismatched_settings': mismatch,
            'valid_attempts': {arm: sum(row['valid'] for row in groups[case_id, arm]) for arm in ARMS},
            'baseline_archive': (baseline or {}).get('archive'), 'reuse_archive': (reuse or {}).get('archive'),
            'native_success': {'A': (baseline or {}).get('native_success'), 'D': (reuse or {}).get('native_success')},
            'stage_success': {'A': _stage_outcomes(baseline), 'D': _stage_outcomes(reuse)},
            'reuse_skill_path': (reuse or {}).get('skill_path'), 'D_minus_A': deltas}


def _effect(rows, field):
    values = [pair['D_minus_A'][field] for pair in rows if pair['D_minus_A'][field] is not None]
    return {'coverage': len(values), 'mean_D_minus_A': mean(values) if values else None,
            'median_D_minus_A': median(values) if values else None}


def _win_loss(entered):
    values = [(a, d) for a, d in entered if type(a) is bool and type(d) is bool]
    counts = Counter(values)
    return {'coverage': len(values), 'both': counts[True, True], 'baseline_only': counts[True, False],
            'reuse_only': counts[False, True], 'neither': counts[False, False],
            'D_minus_A_rate': (counts[False, True]-counts[True, False])/len(values) if values else None}


def _cost_values(item, phase):
    telemetry = item.get('model_telemetry') or item.get('telemetry') or item
    if not isinstance(telemetry, dict):
        raise ValueError('Development cost telemetry must be a JSON object')
    observed = extraction_cost({**telemetry, 'effective_models': telemetry.get('effective_models', telemetry.get('models'))})
    fields = {key: _number(observed.get(key)) for key in DEVELOPMENT_COST_FIELDS}
    fields.update({key: observed.get(key) for key in USAGE_ATTESTATIONS})
    if phase == 'sam3' or type(item.get('model_requests')) is int and item['model_requests'] == 0:
        # A local deterministic/SAM3-only activity has a known zero GPT cost.
        fields.update(dict.fromkeys(NO_MODEL_FIELDS, 0), usage_complete=True,
                      usage_coverage=None, gpt_attempt_coverage=None)
    if phase == 'sam3':
        fields.update(sam3_requests=1, sam3_request_wall_s=next((value for key in ('elapsed_s', 'sam3_request_wall_s')
                      if (value := _number(item.get(key))) is not None), None))
    else:
        fields['session_wall_s'] = next((value for data, key in (
            (item, 'session_wall_s'), (item, 'wall_s'), (item, 'elapsed_s'), (telemetry, 'elapsed_s'))
            if (value := _number(data.get(key))) is not None), None)
        setup = _number(item.get('setup_decisions'))
        candidate = _number((item.get('candidate') or {}).get('native_decisions'))
        if fields['native_decisions'] is None and setup is not None and candidate is not None:
            fields['native_decisions'] = setup+candidate
    return fields


def _development_costs(sources):
    origins, phases = set(), {}
    for phase, paths in sources.items():
        activities, receipts = [], []
        for path in paths:
            path = path.resolve()
            if path in origins:
                raise ValueError(f'Development cost receipt appears more than once: {path}')
            origins.add(path)
            raw = path.read_bytes()
            payload = json.loads(raw)
            items = payload.get('reports', [payload]) if phase == 'sam3' and isinstance(payload, dict) else payload
            if isinstance(items, dict):
                items = [items]
            if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                raise ValueError(f'Expected development cost rows in {path}')
            receipts.append({'path': str(path), 'sha256': sha256(raw).hexdigest(), 'activity_count': len(items)})
            for index, item in enumerate(items, 1):
                activities.append({'path': str(path), 'activity_index': index, 'status': item.get('status'),
                                   **_cost_values(item, phase), 'actual_billed_usd': None})
        phases[phase] = {'receipts': receipts, 'activities': activities,
                         'coverage': _usage_coverage(activities, DEVELOPMENT_COST_FIELDS), 'actual_billed_usd': None}
    activities = [item for phase in phases.values() for item in phase['activities']]
    phases['overall'] = {'activity_count': len(activities),
                         'coverage': _usage_coverage(activities, DEVELOPMENT_COST_FIELDS), 'actual_billed_usd': None}
    return phases


def _historical_fallback(source, qualification):
    phases = {}
    for phase, archive in (('source_rollout', source), ('native_qualification', qualification)):
        if archive is None:
            phases[phase] = None
            continue
        archive = archive.resolve()
        documents, digests = {}, {}
        names = ['generation.json', 'metrics.json', 'result.json']
        if phase == 'native_qualification':
            names.append('object_verification/result.json')
        for name in names:
            raw = (archive/name).read_bytes()
            documents[name] = json.loads(raw)
            digests[name] = sha256(raw).hexdigest()
        native = documents['result.json']
        generation = documents['generation.json']
        metrics = documents['metrics.json']
        values = _cost_values({**metrics, 'native_decisions': native.get('decisions'),
                               'model_telemetry': generation.get('model_telemetry')}, phase)
        values['first_frame_to_result_s'] = _number(metrics.get('first_frame_to_result_s'))
        if phase == 'native_qualification':
            qualified = documents['object_verification/result.json']
            values.update(skill_id=qualified.get('skill_id'), skill_sha256=qualified.get('skill_sha256'),
                          setup_decisions=_number(qualified.get('setup_decisions')),
                          skill_decisions=_number(qualified.get('skill_decisions')),
                          qualification_logic_wall_s=_number(qualified.get('total_verification_wall_s')),
                          setup_wall_s=_number(qualified.get('setup_wall_s')),
                          skill_wall_s=_number(qualified.get('skill_wall_s')))
            if generation.get('runtime') == 'none':
                values.update(dict.fromkeys(NO_MODEL_FIELDS, 0), usage_complete=True,
                              usage_coverage=None, gpt_attempt_coverage=None)
        phases[phase] = {'archive': str(archive), 'files_sha256': digests, 'runtime': generation.get('runtime'),
                         **values, 'actual_billed_usd': None}
    return {**phases, 'separate_package_construction_cost': None,
            'scope': 'Historical fallback evidence only, excluded from current acquisition and full-task comparison totals.'}


def summarize(baseline_plan, reuse_plan, archive_root, *, rsi_cost=(), sam3_cost=(), validation_cost=(),
              historical_source_archive=None, historical_qualification_archive=None):
    plans, cases = _plans(baseline_plan, reuse_plan)
    attempts, unexpected = _attempts(archive_root, plans, cases)
    groups = _groups(cases, ARMS, attempts)
    chosen = {key: _select(rows) for key, rows in groups.items()}
    pairs = [_pair(case, groups, chosen) for case in cases.values()]
    matched = [pair for pair in pairs if pair['matched']]
    layouts = sorted({case['layout_id'] for case in cases.values()})
    return {
        'schema_version': 1, 'task_id': TASK, 'phase': 'development_reuse',
        'plan_sha256s': {arm: info[1] for arm, info in plans.items()},
        'budget': plans['A'][0]['budget'], 'frozen_reuse_snapshot_sha256': plans['D'][0]['snapshot_sha256'],
        'attempts': attempts, 'unexpected_archives': unexpected,
        'by_arm': {arm: _arm_report(cases, groups, chosen, arm) for arm in ARMS},
        'by_layout': {layout: {arm: _arm_report([case_id for case_id, case in cases.items() if case['layout_id'] == layout],
                                               groups, chosen, arm) for arm in ARMS} for layout in layouts},
        'pairing': {'planned': len(cases), 'matched': len(matched), 'pairs': pairs,
                    'success': _win_loss((pair['native_success']['A'], pair['native_success']['D']) for pair in matched),
                    'stage_success': {name: _win_loss((pair['stage_success']['A'][name], pair['stage_success']['D'][name])
                                                      for pair in matched) for name in STAGES},
                    'effects': {field: _effect(matched, field) for field in USAGE_FIELDS}},
        'acquisition_costs_separate_from_task_attempts': _development_costs(
            {'rsi': rsi_cost, 'sam3': sam3_cost, 'validation': validation_cost}),
        'historical_fallback_costs': _historical_fallback(historical_source_archive, historical_qualification_archive),
        'method': {'scope': 'Matched development resets; existing A trajectories and new D sessions. No held-out claim.',
                   'validity': 'Only one admissible episode per case and arm is selected. All attempts remain in cost coverage.',
                   'skill_usage': 'Rates count recorded search, inspection and invocation. Skill verification is separate from native task success.',
                   'telemetry': 'Incomplete token observations remain in observed totals. Complete totals and paired token deltas require strict usage coverage. Subset counts are not added. Dollar values use the existing standard rate card.'},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-plan', type=Path, required=True)
    parser.add_argument('--reuse-plan', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    for option in ('--rsi-cost', '--sam3-cost', '--validation-cost'):
        parser.add_argument(option, action='append', default=[], type=Path)
    parser.add_argument('--historical-source-archive', type=Path)
    parser.add_argument('--historical-qualification-archive', type=Path)
    args = parser.parse_args()
    report = summarize(args.baseline_plan, args.reuse_plan, args.archive_root, rsi_cost=args.rsi_cost,
                       sam3_cost=args.sam3_cost, validation_cost=args.validation_cost,
                       historical_source_archive=args.historical_source_archive,
                       historical_qualification_archive=args.historical_qualification_archive)
    with NamedTemporaryFile('w', encoding='utf-8', dir=args.output.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            json.dump(report, temporary, indent=2, ensure_ascii=False, allow_nan=False)
            temporary.write('\n')
            temporary.close()
            temp_path.replace(args.output)
        finally:
            temp_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
