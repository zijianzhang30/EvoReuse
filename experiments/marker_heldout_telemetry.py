"""Summarize only comparable telemetry in a registered L2-01 holdout report."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from EvoReuse.experiments.marker_development_reuse_report import (
    ARMS, TOKEN_FIELDS, USAGE_FIELDS, _complete_token, _rate, _win_loss,
)
from EvoReuse.experiments.marker_scaling_report import _number, _plan, _stage_totals
from EvoReuse.experiments.report import MATCH_FIELDS


OBSERVED_ONLY = {'codex_otel_observed_attempts', 'model_request_wall_s_observed'}
PAIR_OUTCOMES = {(True, True): 'both_success', (True, False): 'baseline_success_only',
                 (False, True): 'evoreuse_success_only', (False, False): 'both_failed'}
STOP_METRICS = ('first_frame_to_result_s', 'session_wall_s', 'native_decisions', 'executed_actions')


def _covered_value(row, field):
    value = _number(row.get(field))
    if field in TOKEN_FIELDS:
        return _complete_token(row, field)
    if field == 'gpt_successful_responses' and row.get('usage_complete') is not True:
        return None
    if field == 'model_request_wall_s':
        attempts = _number(row.get('gpt_request_attempts'))
        if attempts is None or _number(row.get('model_request_latency_coverage')) != attempts:
            return None
    if field == 'server_inference_time_s':
        responses = _covered_value(row, 'gpt_successful_responses')
        if responses is None or _number(row.get('server_inference_coverage')) != responses:
            return None
    if field == 'standard_token_value_usd' and any(
            _complete_token(row, key) is None for key in ('input_tokens', 'cached_input_tokens', 'output_tokens')):
        return None
    return value


def _metric_coverage(rows, field):
    observed = [v for row in rows if (v := _number(row.get(field))) is not None]
    complete = [] if field in OBSERVED_ONLY else [v for row in rows if (v := _covered_value(row, field)) is not None]
    return {'denominator': len(rows), 'observed_coverage': len(observed),
            'observed_total': sum(observed) if observed else None,
            'complete_coverage': len(complete),
            'complete_subset_total': sum(complete) if complete else None,
            'complete_total': sum(complete) if complete and len(complete) == len(rows) else None}


def _pinned_acquisition_cost(plan, development, digest):
    if (plan.get('triggering_development_report_sha256') != digest
            or plan.get('snapshot_sha256') != development.get('frozen_reuse_snapshot_sha256')):
        raise ValueError('Acquisition cost must use the pre-registered development receipt')
    study = development['acquisition_costs_separate_from_task_attempts']['overall']
    old = development['historical_fallback_costs']
    source = old['source_rollout'] or {}
    qualification = old['native_qualification'] or {}
    campaign = study['coverage']['standard_token_value_usd']['complete_total']
    amounts = [campaign, source.get('standard_token_value_usd'), qualification.get('standard_token_value_usd')]
    baseline_rollouts = [row for row in development['attempts'] if row['planned_arm'] == 'A']
    return {'development_report_sha256': digest, 'development_campaign': study,
            'historical_source_rollout': source, 'historical_native_qualification': qualification,
            'separate_historical_package_construction_cost': old['separate_package_construction_cost'],
            'separate_baseline_data_collection_token_value_usd': _metric_coverage(
                baseline_rollouts, 'standard_token_value_usd'),
            'known_combined_standard_token_value_usd': round(sum(amounts), 6) if all(
                _number(amount) is not None for amount in amounts) else None,
            'actual_billed_usd': None, 'gpu_cost_usd': None,
            'scope': 'Previous skill acquisition and qualification. Baseline data collection and evaluation rollouts are separate.'}


def _selected_pairs(report, plan_cases):
    attempts = {row['archive']: row for row in report['attempts']}
    pairing = report['pairing']
    pairs = pairing['pairs']
    if ([row['case_id'] for row in pairs] != list(plan_cases)
            or len(attempts) != len(report['attempts'])
            or pairing['matched_count'] != sum(row['matched'] is True for row in pairs)):
        raise ValueError('The stock report must contain the registered case sequence and distinct attempts')
    selected = {}
    for pair in pairs:
        case = pair['case_id']
        for arm, name in pair['selected_archive_by_arm'].items():
            if name is None:
                continue
            row = attempts[name]
            if row.get('valid') is not True or (row['planned_case_id'], row['planned_arm']) != (case, arm):
                raise ValueError('The stock report selected an ineligible or mismatched attempt')
            selected[case, arm] = row
        if pair['matched']:
            a, d = (selected[case, arm] for arm in ARMS)
            if any(a.get(key) is None or a[key] != d.get(key) for key in MATCH_FIELDS):
                raise ValueError('Selected pair differs in its frozen experiment settings')
    return pairs, selected


def _comparisons(case_ids, selected, fields=USAGE_FIELDS):
    results = {}
    for field in fields:
        if field in OBSERVED_ONLY:
            continue
        eligible, a_values, d_values = [], [], []
        for case in case_ids:
            a, d = (_covered_value(selected[case, arm], field) for arm in ARMS)
            if a is None or d is None:
                continue
            eligible.append(case)
            a_values.append(a)
            d_values.append(d)
        deltas = [d-a for a, d in zip(a_values, d_values, strict=True)]
        results[field] = {
            'matched_pair_denominator': len(case_ids), 'complete_pairs': len(eligible), 'case_ids': eligible,
            'A_total': sum(a_values) if eligible else None, 'D_total': sum(d_values) if eligible else None,
            'A_mean': mean(a_values) if eligible else None, 'D_mean': mean(d_values) if eligible else None,
            'mean_D_minus_A': mean(deltas) if eligible else None,
            'median_D_minus_A': median(deltas) if eligible else None,
            'D_lower': sum(delta < 0 for delta in deltas), 'equal': sum(delta == 0 for delta in deltas),
            'D_higher': sum(delta > 0 for delta in deltas),
        }
    return results


def _outcomes(case_ids, selected):
    by_arm = {}
    for arm in ARMS:
        rows = [selected[case, arm] for case in case_ids if (case, arm) in selected]
        calls = sum(row['skill_requests'] for row in rows)
        by_arm[arm] = {
            'native_success': _rate(sum(row['native_success'] is True for row in rows), len(rows)),
            'native_termination_reasons_by_outcome': {
                label: dict(Counter(row.get('termination_reason') or 'unrecorded'
                                    for row in rows if row['native_success'] is success))
                for label, success in (('success', True), ('failure', False))},
            'stage_totals': _stage_totals(rows),
            'skill_usage': {
                'episodes_with_invocation': _rate(sum(row['skill_requests'] > 0 for row in rows), len(rows)),
                'episodes_with_native_skill_decisions': _rate(sum(row['skill_decisions'] > 0 for row in rows), len(rows)),
                'invocations': calls,
                'invocations_with_native_decisions': _rate(sum(stat.get('motion_calls', 0) for row in rows
                    for stat in row['skill_usage_by_id'].values()), calls),
                'locally_verified_invocations': _rate(sum(row['skill_verified'] for row in rows), calls),
                'episodes_with_skill_event_log': sum('skill_events.jsonl' in row['available_artifacts'] for row in rows),
            },
            'metric_coverage': {field: _metric_coverage(rows, field) for field in USAGE_FIELDS},
        }
    return by_arm


def summarize(stock_path, plan_path, development_path):
    plan, plan_hash, cases = _plan(plan_path, 'evaluation')
    stock_bytes = stock_path.read_bytes()
    report = json.loads(stock_bytes)
    if (report.get('plan_sha256') != plan_hash or report.get('phase') != 'evaluation'
            or report.get('snapshot_sha256') != plan['snapshot_sha256']
            or report.get('planned_case_ids') != list(cases)):
        raise ValueError('The archived report must match the locked holdout plan')
    development_bytes = development_path.read_bytes()
    cost = _pinned_acquisition_cost(plan, json.loads(development_bytes), sha256(development_bytes).hexdigest())
    pairs, selected = _selected_pairs(report, cases)
    matched = [row['case_id'] for row in pairs if row['matched']]
    layout_pairs = {}
    for case in cases.values():
        ids = layout_pairs.setdefault(case['layout_id'], [])
        if case['episode_id'] in matched:
            ids.append(case['episode_id'])

    def matched_outcomes(ids):
        return _win_loss(tuple(selected[case, arm]['native_success'] for arm in ARMS) for case in ids)

    by_layout = {layout: {'paired_success': matched_outcomes(ids), 'metrics': _comparisons(
                    ids, selected, ('first_frame_to_result_s', 'repeated_native_decisions'))}
                 for layout, ids in layout_pairs.items()}
    exclusions = {arm: dict(Counter(reason for row in report['attempts'] if row['planned_arm'] == arm
                                    for reason in row['exclusion_reasons'])) for arm in ARMS}
    outcome_cases = {label: [] for label in PAIR_OUTCOMES.values()}
    for case in matched:
        states = tuple(selected[case, arm]['native_success'] for arm in ARMS)
        outcome_cases[PAIR_OUTCOMES[states]].append(case)
    sensitivity = {
        outcome: {'case_ids': ids, 'metrics': _comparisons(
            ids, selected, USAGE_FIELDS if outcome == 'both_success' else STOP_METRICS)}
        for outcome, ids in outcome_cases.items()
    }
    return {
        'schema_version': 1, 'task_id': plan['cases'][0]['task_id'], 'phase': 'heldout_telemetry',
        'plan_sha256': plan_hash, 'snapshot_sha256': plan['snapshot_sha256'],
        'stock_report_sha256': sha256(stock_bytes).hexdigest(), 'planned_pairs': len(cases),
        'selected_and_matched_pairs': len(matched), 'unmatched_reasons': dict(Counter(
            row['unmatched_reason'] for row in pairs if not row['matched'])),
        'excluded_attempts_by_reason': exclusions,
        'by_arm': _outcomes(cases, selected),
        'by_layout': by_layout,
        'paired_success': matched_outcomes(matched),
        'matched_metrics': _comparisons(matched, selected),
        'sensitivity_by_paired_native_outcome': sensitivity,
        'skill_acquisition_cost': cost,
        'method': {
            'success': 'Use the stock native scorer and uniquely valid selected archive for each case and arm.',
            'comparisons': 'Each metric uses only pairs with complete evidence on both arms. Observed-only OTLP fields are descriptive.',
            'timing': 'Request wall, provider inference, first observation to result and simulator/session wall are separate.',
            'outcome_sensitivity': 'The overall comparison includes unsuccessful results and early stops. Stratified metrics describe observed completion patterns, with full metrics on pairs that succeeded in both arms.',
            'skill_motion': 'Native decision count includes attempted or rejected primitives. An attributed execution requires the raw call trace.',
            'money': 'Standard token value is an estimate. Cached input and reasoning output are included subsets, not additional tokens.',
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stock-report', required=True, type=Path)
    cli.add_argument('--plan', required=True, type=Path)
    cli.add_argument('--development-report', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    report = summarize(args.stock_report, args.plan, args.development_report)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
