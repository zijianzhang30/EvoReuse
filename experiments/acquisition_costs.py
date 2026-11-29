"""Account for acquisition, qualification, and online evaluation by strategy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from EvoReuse.experiments.report import extraction_cost


ARMS = ('A', 'B', 'C')
MODEL_FIELDS = ('gpt_request_attempts', 'codex_otel_observed_attempts', 'input_tokens', 'output_tokens',
                'cached_input_tokens', 'reasoning_output_tokens', 'model_request_wall_s',
                'model_request_wall_s_observed', 'server_inference_time_s', 'standard_token_value_usd')
FIELDS = (*MODEL_FIELDS, 'session_wall_s', 'native_decisions')
QUALIFICATION_NAME = re.compile(r'acq_qual_([BC])_.+')


def _read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def _phase(expected, activities):
    scheduled = expected is not None
    totals = {}
    for field in FIELDS:
        values = [activity[field] for activity in activities if activity.get(field) is not None]
        total = sum(values) if values else (0 if expected == 0 else None)
        totals[field] = {'observed_total': total, 'complete_total': total if expected == len(values) else None,
                         'coverage': len(values)}
    return {'expected': expected, 'recorded': len(activities),
            'complete': scheduled and len(activities) == expected, 'activities': activities, 'totals': totals}


def _extraction(directory, arm):
    if arm == 'A':
        return _phase(0, [])
    telemetry = _read(directory / 'extraction' / arm / 'extraction_cost.json')
    activities = []
    if telemetry is not None:
        cost = extraction_cost(telemetry)
        activities.append({'id': f'extraction_{arm}', **{field: cost.get(field) for field in MODEL_FIELDS},
                           'session_wall_s': telemetry.get('elapsed_s'), 'native_decisions': 0})
    return _phase(1, activities)


def _qualification(directory, archive_root, arm):
    plans = []
    activities = []
    for path in sorted((directory / 'qualification_plans').glob('*.json')):
        match = QUALIFICATION_NAME.fullmatch(path.stem)
        if match is None or match[1] != arm:
            continue
        plans.append(path)
        if archive_root is None:
            continue
        archive = archive_root / f'L2-01_{path.stem}'
        result = _read(archive / 'acquisition_verification' / 'result.json')
        native = _read(archive / 'result.json') or {}
        if result is None and not native:
            continue
        if result is not None and result['plan_sha256'] != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Qualification archive does not match its registered plan: {path.stem}')
        metrics = _read(archive / 'metrics.json') or {}
        generation = _read(archive / 'generation.json') or {}
        engineering_only = (result is not None and result.get('model_requests') == 0
                            and generation.get('runtime') == 'none')
        zeros = dict.fromkeys(MODEL_FIELDS, 0) if engineering_only else {}
        activities.append({'id': archive.name, 'passed': result.get('passed') if result is not None else None,
                           'qualification_logic_wall_s': result.get('wall_s') if result is not None else None,
                           'session_wall_s': metrics.get('session_wall_s', native.get('wall_time_s')),
                           'native_decisions': native.get('decisions'), **zeros})
    return _phase(len(plans), activities)


def _online(directory, online_report, arm):
    plan_path = directory / 'heldout.json'
    if not plan_path.is_file():
        if online_report is not None:
            raise ValueError('An online cost report requires its registered acquisition plan')
        return _phase(None, [])
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    plan_sha = sha256(raw).hexdigest()
    if plan.get('scope') != 'acquisition' or arm not in plan['arms']:
        raise ValueError('Expected an acquisition plan covering all reported strategies')
    expected = {case['episode_id']: case for case in plan['cases']}
    activities = []
    seen = set()
    for row in online_report['episodes'] if online_report is not None else ():
        if row.get('arm') != arm:
            continue
        case = expected.get(row['case_id'])
        if (case is None or row.get('scope') != 'acquisition' or row.get('study_sha256') != plan_sha
                or row.get('snapshot_sha256') != plan['snapshot_sha256_by_arm'][arm]
                or row.get('scene_sha256') != case['initial_scene_sha256']
                or row.get('seed') != case['seed'] or row.get('layout_id') != case['layout_id']):
            raise ValueError(f'Online cost record does not match the acquisition plan: {row["episode_id"]}')
        if row['episode_id'] in seen:
            raise ValueError(f'Duplicate online cost record: {row["episode_id"]}')
        seen.add(row['episode_id'])
        activities.append({'id': row['episode_id'], 'case_id': case['episode_id'], 'valid': row['valid'],
                           **{field: row.get(field) for field in FIELDS}})
    # Retries still consume costs. They do not substitute for a missing registered reset.
    phase = _phase(len(expected), activities)
    covered = len({entry['case_id'] for entry in activities})
    phase['registered_cases_covered'] = covered
    phase['complete'] = covered == len(expected)
    for total in phase['totals'].values():
        total['complete_total'] = total['observed_total'] if phase['complete'] and total['coverage'] == len(activities) else None
    return phase


def cumulative_costs(directory, *, qualification_root=None, online_report=None):
    """Return complete totals only when every scheduled phase has telemetry coverage."""
    output = {}
    for arm in ARMS:
        phases = {'extraction': _extraction(directory, arm),
                  'qualification': _qualification(directory, qualification_root, arm),
                  'online': _online(directory, online_report, arm)}
        totals = {}
        for field in FIELDS:
            observed = [phase['totals'][field]['observed_total'] for phase in phases.values()
                        if phase['totals'][field]['observed_total'] is not None and phase['recorded']]
            complete = [phase['totals'][field]['complete_total'] for phase in phases.values()]
            totals[field] = {'observed_total': sum(observed) if observed else None,
                             'complete_total': sum(complete) if None not in complete else None,
                             'coverage': sum(phase['totals'][field]['coverage'] for phase in phases.values())}
        output[arm] = {'phases': phases, 'totals': totals, 'actual_billed_usd': None}
    return {'by_arm': output, 'wall_time_definition': 'Sums of activity durations. Parallel sessions overlap in real elapsed time.',
            'cost_definition': 'Standard rate-card token value from complete input/output/cache usage. Actual billing unavailable.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', required=True, type=Path)
    parser.add_argument('--qualification-root', type=Path, help='Root containing the L2-01 qualification run archives')
    parser.add_argument('--online-report', type=Path, help='Acquisition output from EvoReuse.experiments.report')
    args = parser.parse_args()
    if args.online_report and not args.online_report.is_file():
        parser.error('--online-report does not exist')
    result = cumulative_costs(args.study_dir, qualification_root=args.qualification_root,
                              online_report=_read(args.online_report) if args.online_report else None)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
