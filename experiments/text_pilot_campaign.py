"""Finish the paired B/C queue before spending available GPU time on control A."""

import argparse
import json
from pathlib import Path
import subprocess

from EvoReuse.experiments.text_pilot import run
from EvoReuse.experiments.text_pilot_report import summarize


def _write(path, payload):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def _status(out, stage, **extra):
    _write(out/'pipeline_status.json', {'stage': stage, **extra})
    print(stage, flush=True)


def free_gpus():
    command = ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits']
    rows = subprocess.run(command, check=True, capture_output=True, text=True).stdout.splitlines()
    return [int(gpu) for line in rows for gpu, memory in [line.split(',')] if int(memory) <= 1024]


def campaign(args):
    out = args.plan.parent
    trials = out/'logs'

    def report(name):
        data = summarize(args.plan, args.archive, legacy_a=args.historical, catalog=args.catalog)
        _write(out/name, data)
        return data

    def run_phase(arms, gpus, label):
        _status(out, f'running_{label}', arms=arms, gpus=gpus)
        run(args.plan, args.catalog, trials, args.profile, arms, gpus)
        first = report(f'{label}_first_attempts.json')
        retry = [(row['case_id'], row['arm']) for row in first['missing_valid_assignments']
                 if row['arm'] in arms and row['reason'] in ('no_valid_attempt', 'not_archived')]
        available = free_gpus()
        if retry and available:
            _status(out, f'retrying_{label}_technical_attempts', assignments=retry, gpus=available)
            run(args.plan, args.catalog, trials, args.profile, arms, available, attempt=2, selected=retry)
        return report(f'{label}_report.json')

    gpus = free_gpus()
    if not gpus:
        _status(out, 'awaiting_gpus_for_BC')
        return
    bc = run_phase(('B', 'C'), gpus, 'BC')
    bc_count = bc['pairings']['B_vs_C']['matched_count']
    if bc_count != 24:
        _status(out, 'incomplete_BC', matched_BC_pairs=bc_count)
        return
    spare = free_gpus()
    if not spare:
        _status(out, 'BC_complete_A_deferred', matched_BC_pairs=bc_count)
        return
    final = run_phase(('A',), spare, 'A')
    ab = final['pairings']['A_vs_B']['matched_count']
    ac = final['pairings']['A_vs_C']['matched_count']
    _write(out/'report.json', final)
    _status(out, 'complete' if ab == ac == 24 else 'BC_complete_A_incomplete',
            matched_BC_pairs=bc_count, matched_AB_pairs=ab, matched_AC_pairs=ac)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'catalog', 'archive', 'historical', 'profile'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    try:
        campaign(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        _status(args.plan.parent, 'blocked', reason=str(error)[:1200])
        raise


if __name__ == '__main__':
    main()
