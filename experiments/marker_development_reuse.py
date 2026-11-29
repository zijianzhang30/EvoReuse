"""Launch the EvoReuse arm on the ten recorded L2-01 development assignments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys

from EvoReuse.experiments.marker_scaling_queue import BUDGET, DEVELOPMENT_LAYOUTS, write_plan
from EvoReuse.experiments.study import EFFORT, MODEL, runtime_fingerprint
from EvoReuse.skills.library import load_snapshot


def register(baseline_path, snapshot_path, plan_path):
    original = baseline_path.read_bytes()
    baseline = json.loads(original)
    cases = baseline['cases']
    if (baseline['scope'] != 'development' or baseline['arms'] != ['A', 'D']
            or baseline['snapshot_sha256'] is not None or baseline['budget'] != BUDGET
            or baseline['runtime_sha256'] != runtime_fingerprint() or baseline['model'] != MODEL
            or baseline['reasoning_effort'] != EFFORT or len(cases) != 10
            or len({case['episode_id'] for case in cases}) != 10
            or any(case['task_id'] != 'L2-01' or DEVELOPMENT_LAYOUTS.get(case['layout_id'])
                   != case['initial_scene_sha256'] for case in cases)):
        raise ValueError('Use the original ten locked L2-01 development assignments')
    snapshot = load_snapshot(snapshot_path)
    if not snapshot.skills:
        raise ValueError('A registered EvoReuse run requires a verified skill snapshot')
    plan = {**baseline, 'snapshot_sha256': snapshot.sha256, 'measured_arm': 'D',
            'development_baseline_plan_sha256': sha256(original).hexdigest()}
    write_plan(plan_path, plan)
    return plan


def run(plan_path, snapshot_path, directory, profile, *, attempt=1, selected=()):
    source = plan_path.read_bytes()
    plan = json.loads(source)
    digest = sha256(source).hexdigest()
    cases = [case['episode_id'] for case in plan['cases']]
    if (plan.get('measured_arm') != 'D' or plan.get('scope') != 'development'
            or len(cases) != 10 or len(set(cases)) != len(cases)
            or (attempt == 1 and selected) or (attempt > 1 and (not selected or set(selected)-set(cases)))):
        raise ValueError('Reruns must name the affected development cases explicitly')
    directory.mkdir(parents=True, exist_ok=True)
    work = SimpleQueue()
    for case in cases:
        if not selected or case in selected:
            work.put(case)
    env = os.environ.copy()
    if env.get('HTTPS_PROXY'):
        env['PYRUALEAN_PROXY_URL'] = env['HTTPS_PROXY']

    def worker(gpu):
        while True:
            try:
                case = work.get_nowait()
            except Empty:
                return
            run_id = f'mscale_reuse_{case}_try{attempt}'
            args = [sys.executable, '-m', 'EvoReuse.experiments.launch', '--plan', str(plan_path),
                    '--plan-sha256', digest, '--case', case, '--arm', 'D', '--run-id', run_id,
                    '--gpu', str(gpu), '--codex-home', str(profile), '--snapshot', str(snapshot_path)]
            with (directory/f'{run_id}_D.log').open('xb') as log:
                print(f'Starting {run_id}_D on GPU {gpu}', flush=True)
                status = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, check=False).returncode
            (directory/f'{run_id}_D.exit').write_text(f'{status}\n')
            print(f'Finished {run_id}_D with exit {status}', flush=True)

    with ThreadPoolExecutor(max_workers=4) as executor:
        for submitted in [executor.submit(worker, gpu) for gpu in range(4)]:
            submitted.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    registration = subparsers.add_parser('register')
    registration.add_argument('--baseline-plan', type=Path, required=True)
    registration.add_argument('--snapshot', type=Path, required=True)
    registration.add_argument('--plan', type=Path, required=True)
    launch = subparsers.add_parser('run')
    launch.add_argument('--plan', type=Path, required=True)
    launch.add_argument('--snapshot', type=Path, required=True)
    launch.add_argument('--logs', type=Path, required=True)
    launch.add_argument('--codex-home', type=Path, required=True)
    launch.add_argument('--attempt', type=int, default=1)
    launch.add_argument('--case', action='append', default=[])
    args = parser.parse_args()
    if args.action == 'register':
        register(args.baseline_plan, args.snapshot, args.plan)
    else:
        if args.attempt <= 0:
            parser.error('Use a positive attempt index')
        run(args.plan, args.snapshot, args.logs, args.codex_home, attempt=args.attempt, selected=args.case)


if __name__ == '__main__':
    main()
