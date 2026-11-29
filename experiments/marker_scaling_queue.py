"""Register and run the L2-01 skill scaling cohorts with the frozen launcher."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys

from EvoReuse.experiments.study import EFFORT, MODEL, runtime_fingerprint


BUDGET = {'motion_decisions': 60, 'process_wall_s': 5400, 'native_wall_s': 0}
DEVELOPMENT_LAYOUTS = {
    'baseline': '6b3868e54fefc96ca675d528158d8e926db9072128187c0986807e7e2e9371ea',
    'l2_01_p01': 'c8da21c2755d9691804207a73df75ed13c301d6f7e5dd43715c3a1f4866badbd',
}


def plan_header(scope, cases, snapshot_sha256=None):
    return {'schema_version': 1, 'scope': scope, 'arms': ['A', 'D'],
            'scene_fingerprint': 'native_initial_poses', 'model': MODEL,
            'reasoning_effort': EFFORT, 'budget': BUDGET,
            'snapshot_sha256': snapshot_sha256, 'runtime_sha256': runtime_fingerprint(),
            'cases': cases}


def write_plan(path, plan):
    with path.open('x', encoding='utf-8') as output:
        json.dump(plan, output, indent=2, ensure_ascii=False)
        output.write('\n')


def development_plan(path):
    cases = []
    for index in range(5):
        for (layout, fingerprint), prefix, seed_start in zip(
            DEVELOPMENT_LAYOUTS.items(), ('native', 'p01'), (101, 106), strict=True,
        ):
            seed = seed_start + index
            cases.append({'episode_id': f'{prefix}{seed}', 'task_id': 'L2-01', 'seed': seed,
                          'layout_id': layout, 'initial_scene_sha256': fingerprint})
    write_plan(path, plan_header('development', cases))


def heldout_design(path):
    from EvoReuse.experiments.marker_scaling_layouts import HELDOUT_LAYOUTS, fingerprint
    from EvoReuse.experiments.marker_scaling_launch import design_sha256

    layouts = [fingerprint(layout) for layout in HELDOUT_LAYOUTS]
    scenes = {row['initial_scene_sha256'] for row in layouts}
    known = {*DEVELOPMENT_LAYOUTS.values(), '428fba756bab0becbda2f1652975f16bff1caa8daf4f59bd254b9b1e11d5227b'}
    if len(scenes) != len(layouts) or scenes & known:
        raise ValueError('Held-out scenes must be distinct and unseen in development or past evaluation')
    cases = []
    for replicate in range(2):
        for index, row in enumerate(layouts, 1):
            cases.append({'episode_id': f'h{index:02d}r{replicate+1}', 'task_id': 'L2-01',
                          'seed': 200 + replicate*len(layouts) + index, 'layout_id': row['layout_id'],
                          'initial_scene_sha256': row['initial_scene_sha256']})
    write_plan(path, {'schema_version': 1, 'layout_code_sha256': design_sha256(),
                      'layouts': layouts, 'cases': cases})


def evaluation_plan(path, design_path, development_manifest, snapshot_path):
    from EvoReuse.experiments.marker_scaling_launch import design_sha256
    from EvoReuse.skills.library import load_snapshot

    design_source = design_path.read_bytes()
    design = json.loads(design_source)
    manifest_source = development_manifest.read_bytes()
    manifest = json.loads(manifest_source)
    if design.get('layout_code_sha256') != design_sha256() or len(design['cases']) != 10:
        raise ValueError('Use the ten pre-registered cases and their unchanged reset hook')
    if manifest.get('role') != 'development' or len(manifest['episodes']) != 10:
        raise ValueError('Evaluation requires the complete development cohort')
    source_ids = {row['episode_id'] for row in manifest['episodes']}
    development_layouts = set(manifest['layout_fingerprints'])
    development_scenes = set(manifest['layout_fingerprints'].values())
    snapshot = load_snapshot(snapshot_path)
    if not snapshot.skills:
        raise ValueError('Evaluation requires at least one independently verified Skill')
    for summary in snapshot.skills:
        skill = snapshot.get(summary.skill_id)
        report = json.loads(skill.read('verification.json'))
        if not set(skill.source_refs) <= source_ids or not report.get('passed') or not report.get('outcomes'):
            raise ValueError(f'{skill.skill_id} has no eligible development evidence')
        for row in report['training_sources'] + report['outcomes']:
            development_layouts.add(row['layout_id'])
            development_scenes.add(row['initial_scene_sha256'])
    if any(case['layout_id'] in development_layouts or case['initial_scene_sha256'] in development_scenes
           for case in design['cases']):
        raise ValueError('A held-out layout overlaps Skill development evidence')
    plan = plan_header('heldout', design['cases'], snapshot.sha256)
    plan.update(layout_code_sha256=design['layout_code_sha256'],
                heldout_design_sha256=sha256(design_source).hexdigest(),
                development_manifest_sha256=sha256(manifest_source).hexdigest())
    write_plan(path, plan)


def run(plan_path, directory, profile, gpus, attempt, selected, snapshot):
    source = plan_path.read_bytes()
    plan = json.loads(source)
    digest = sha256(source).hexdigest()
    development = plan['scope'] == 'development'
    if plan['scope'] not in ('development', 'heldout') or development == (snapshot is not None):
        raise ValueError('The held-out cohort requires a frozen snapshot, the development cohort uses V0')
    phase = 'dev' if development else 'eval'
    arms = ('A',) if development else ('A', 'D')
    jobs = {(case['episode_id'], arm) for case in plan['cases'] for arm in arms}
    if (attempt == 1 and selected) or (attempt > 1 and (not selected or not set(selected) <= jobs)):
        raise ValueError('For a retry, select the registered case and arm explicitly')
    directory.mkdir(parents=True, exist_ok=True)
    pending = SimpleQueue()
    for case in plan['cases']:
        for arm in arms:
            if not selected or (case['episode_id'], arm) in selected:
                pending.put((case['episode_id'], arm))
    env = os.environ.copy()
    if env.get('HTTPS_PROXY'):
        env['PYRUALEAN_PROXY_URL'] = env['HTTPS_PROXY']
    module = 'EvoReuse.experiments.launch' if development else 'EvoReuse.experiments.marker_scaling_launch'

    def worker(gpu):
        while True:
            try:
                case, arm = pending.get_nowait()
            except Empty:
                return
            run_id = f'mscale_{phase}_{case}_try{attempt}'
            args = [sys.executable, '-m', module, '--plan', str(plan_path), '--plan-sha256', digest,
                    '--case', case, '--arm', arm, '--run-id', run_id, '--gpu', str(gpu),
                    '--codex-home', str(profile)]
            if snapshot:
                args += ['--snapshot', str(snapshot)]
            with (directory / f'{run_id}_{arm}.log').open('xb') as log:
                print(f'Starting {run_id}_{arm} on GPU {gpu}', flush=True)
                completed = subprocess.run(args, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            (directory / f'{run_id}_{arm}.exit').write_text(f'{completed.returncode}\n')
            print(f'Finished {run_id}_{arm} with exit {completed.returncode}', flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        for submitted in [executor.submit(worker, gpu) for gpu in gpus]:
            submitted.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    register = commands.add_parser('register-development')
    register.add_argument('--plan', type=Path, required=True)
    design = commands.add_parser('register-heldout-design')
    design.add_argument('--plan', type=Path, required=True)
    evaluation = commands.add_parser('register-evaluation')
    evaluation.add_argument('--plan', type=Path, required=True)
    evaluation.add_argument('--design', type=Path, required=True)
    evaluation.add_argument('--development-manifest', type=Path, required=True)
    evaluation.add_argument('--snapshot', type=Path, required=True)
    launch = commands.add_parser('run')
    launch.add_argument('--plan', type=Path, required=True)
    launch.add_argument('--logs', type=Path, required=True)
    launch.add_argument('--codex-home', type=Path, required=True)
    launch.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 3])
    launch.add_argument('--attempt', type=int, default=1)
    launch.add_argument('--retry-case-arm', nargs=2, action='append', default=[])
    launch.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    if args.action == 'register-development':
        development_plan(args.plan)
    elif args.action == 'register-heldout-design':
        heldout_design(args.plan)
    elif args.action == 'register-evaluation':
        evaluation_plan(args.plan, args.design, args.development_manifest, args.snapshot)
    else:
        if args.attempt < 1 or len(args.gpus) != len(set(args.gpus)) or min(args.gpus) < 0:
            parser.error('Use positive attempts and distinct nonnegative GPU indices')
        run(args.plan, args.logs, args.codex_home, args.gpus, args.attempt,
            list(map(tuple, args.retry_case_arm)), args.snapshot)


if __name__ == '__main__':
    main()
