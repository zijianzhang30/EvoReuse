"""Register and run an eight-task text-only Skill comparison on frozen V0."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys

from EvoReuse.experiments.launch import V0_LAUNCHER_SHA256, V0_LAYOUT_SUFFIX, _account_profile
from EvoReuse.experiments.marker_scaling_queue import BUDGET, write_plan
from EvoReuse.experiments.study import EFFORT, MODEL, runtime_fingerprint
from EvoReuse.skills.text_acquisition import inspect_text_candidate, load_catalog


POLICY = {'A': 'no_text', 'B': 'all_text', 'C': 'retrieve_text'}
ARMS = ('B', 'C', 'A')
PURPOSE = 'evoreuse_text_skill_study'
HERE = Path(__file__).resolve().parent
ENTRYPOINT = HERE/'text_pilot_entrypoint'
PROJECT = HERE.parent


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def study_fingerprint():
    files = (Path(__file__), HERE/'text_pilot_layouts.py', ENTRYPOINT/'run_pyrualean_r5.py',
             PROJECT/'skills/text_acquisition.py', PROJECT/'retrieval/search.py')
    return sha256(''.join(_sha(path) for path in files).encode()).hexdigest()


def case_budget(task):
    if task == 'L3-03':
        return {'motion_decisions': 150, 'process_wall_s': 18120, 'native_wall_s': 18000}
    if task == 'L3-04':
        return {**BUDGET, 'native_wall_s': 18000}
    return dict(BUDGET)


def register(output, catalog_path, review_path, historical_path):
    from EvoReuse.experiments.text_pilot_layouts import TEXT_LAYOUTS, fingerprint

    catalog = load_catalog(catalog_path)
    review = _read(review_path)
    ids = {row['skill_id'] for row in catalog['skills']}
    if len(ids) != 12 or review.get('reviewed_synthesis_sha256') != catalog['synthesis_sha256']:
        raise ValueError('Register all twelve text candidates and their matching evidence review')
    for identifier in ids:
        inspect_text_candidate(catalog_path, identifier)  # Attest every card before locking the plan.
    if set(TEXT_LAYOUTS) != set(V0_LAYOUT_SUFFIX) or any(len(rows) != 3 for rows in TEXT_LAYOUTS.values()):
        raise ValueError('Each of the eight tasks needs three matched assignments')
    cases = []
    for task in V0_LAYOUT_SUFFIX:
        for index, layout in enumerate(TEXT_LAYOUTS[task], 1):
            scene = fingerprint(task, layout)
            cases.append({**scene, 'task_id': task, 'layout_id': layout, 'seed': 311+len(cases),
                          'case_id': f'{task.lower().replace("-", "")}r{index}', 'arms': list(ARMS),
                          'native_task_id': scene['native_experiment_id'], 'budget': case_budget(task)})
    plan = {'schema_version': 1, 'purpose': PURPOSE, 'model': MODEL, 'reasoning_effort': EFFORT,
            'runtime_sha256': runtime_fingerprint(), 'harness_sha256': study_fingerprint(),
            'text_catalog_sha256': catalog['sha256'], 'evidence_review_sha256': _sha(review_path),
            'historical_a_report_sha256': _sha(historical_path), 'budget': dict(BUDGET),
            'arms': list(ARMS), 'cases': cases}
    write_plan(output, plan)


def read_registration(path, catalog_path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    cases = plan['cases']
    catalog = load_catalog(catalog_path)
    if (plan.get('schema_version') != 1 or plan.get('purpose') != PURPOSE or plan.get('arms') != list(ARMS)
            or plan.get('model') != MODEL or plan.get('reasoning_effort') != EFFORT
            or plan.get('runtime_sha256') != runtime_fingerprint() or plan.get('harness_sha256') != study_fingerprint()
            or plan['text_catalog_sha256'] != catalog['sha256'] or len(catalog['skills']) != 12
            or len({row['case_id'] for row in cases}) != 24 or len({row['seed'] for row in cases}) != 24
            or Counter(row['task_id'] for row in cases) != dict.fromkeys(V0_LAYOUT_SUFFIX, 3)
            or any(row['budget'] != case_budget(row['task_id']) or row['arms'] != list(ARMS) for row in cases)):
        raise ValueError('Use the locked eight-task text Skill study')
    return plan, sha256(raw).hexdigest()


def _environment(plan_path, case, arm, catalog_path, profile_path):
    shared = PROJECT.parent
    lean = shared/'pyrua_lean'
    v0 = lean/'versions/pyrualean-r5-api-v0'
    launcher = v0/'run_episode.sh'
    if _sha(launcher) != V0_LAUNCHER_SHA256:
        raise ValueError('Frozen V0 shell launcher fingerprint mismatch')
    env = os.environ.copy()
    for name in ('PYRUALEAN_LAYOUT', 'PYRUALEAN_FIXED_PROGRAM', 'PYRUALEAN_SKILL_FILE', 'PYRUALEAN_UPSTREAM',
                 'PYRUALEAN_USE_REMAINING_BUDGET', 'PYRUALEAN_BASE_URL', 'PYRUALEAN_API_KEY_ENV', 'OPENAI_BASE_URL',
                 'OPENAI_API_KEY', 'CODEX_API_KEY', 'CODEX_ACCESS_TOKEN', 'OPENAI_IDENTITY_TOKEN_FILE',
                 'OPENAI_IDENTITY_CLIENT_ID', 'CODEX_AUTO_COMPACT_TOKEN_LIMIT'):
        env.pop(name, None)
    if env.get('HTTPS_PROXY'):
        env['PYRUALEAN_PROXY_URL'] = env['HTTPS_PROXY']
    env.update(EVO_TEXT_PLAN=str(plan_path.resolve()), EVO_TEXT_CASE=case['case_id'], EVO_TEXT_ARM=arm,
               EVO_TEXT_CATALOG=str(catalog_path.resolve()), EVO_V0_ROOT=str(v0),
               PYRUALEAN_JOB_ROOT=str(PROJECT), PYRUALEAN_R5_SOURCE_DIR=str(ENTRYPOINT),
               PYRUALEAN_CODEX_HOME=str(_account_profile(profile_path)),
               PYRUALEAN_CODEX_BIN=str(lean/'deps/codex-0.171.0/node_modules/.bin/codex'),
               PYRUALEAN_RUNTIME='codex', PYRUALEAN_MODEL=MODEL, PYRUALEAN_REASONING=EFFORT,
               PYRUALEAN_ROBOT_TOOL_ONLY='1', PYRUALEAN_SEED=str(case['seed']),
               PYRUALEAN_MAX_DECISIONS=str(case['budget']['motion_decisions']),
               PYRUALEAN_SAM3_PYTHON=str(shared/'pyrualean-baseline/envs/policy/bin/python'),
               PYRUALEAN_SAM3_CHECKPOINT=str(shared/'pyrualean-baseline/checkpoints/sam3.pt'))
    return launcher, env


def run(plan_path, catalog_path, directory, profile, arms, gpus, *, attempt=1, selected=()):
    plan, digest = read_registration(plan_path, catalog_path)
    allowed = {(case['case_id'], arm) for case in plan['cases'] for arm in arms}
    if (not gpus or len(set(gpus)) != len(gpus) or min(gpus) < 0 or not set(arms) <= set(ARMS)
            or attempt not in (1, 2) or (attempt == 1 and selected)
            or (attempt == 2 and (not selected or not set(selected) <= allowed))):
        raise ValueError('Use valid arms, GPUs and explicit technical-retry assignments')
    directory.mkdir(parents=True, exist_ok=True)
    work = SimpleQueue()
    # Alternate within each paired assignment so both methods share the work period.
    for case in sorted(plan['cases'], key=lambda item: (int(item['case_id'][-1]), item['task_id'])):
        for arm in arms:
            if not selected or (case['case_id'], arm) in selected:
                work.put((case, arm))

    def worker(gpu):
        while True:
            try:
                case, arm = work.get_nowait()
            except Empty:
                return
            name = f"textpilot_{case['case_id']}_try{attempt}_{arm}"
            launcher, env = _environment(plan_path, case, arm, catalog_path, profile)
            env['EVO_TEXT_PLAN_SHA256'] = digest
            with (directory/f'{name}.log').open('xb') as log:
                print(f'Starting {case["task_id"]}_{name} on GPU {gpu}', flush=True)
                code = subprocess.run(['bash', str(launcher), case['task_id'], name, str(gpu)], env=env,
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      check=False).returncode
            (directory/f'{name}.exit').write_text(f'{code}\n')
            print(f'Finished {case["task_id"]}_{name} exit {code}', flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for future in [pool.submit(worker, gpu) for gpu in gpus]:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    reg = modes.add_parser('register')
    for name in ('plan', 'catalog', 'review', 'historical'):
        reg.add_argument('--'+name, type=Path, required=True)
    launch = modes.add_parser('run')
    for name in ('plan', 'catalog', 'logs', 'profile'):
        launch.add_argument('--'+name, type=Path, required=True)
    launch.add_argument('--arms', nargs='+', choices=ARMS, required=True)
    launch.add_argument('--gpus', nargs='+', type=int, required=True)
    launch.add_argument('--attempt', type=int, default=1)
    launch.add_argument('--retry', nargs=2, action='append', default=[])
    args = parser.parse_args()
    if args.mode == 'register':
        register(args.plan, args.catalog, args.review, args.historical)
    else:
        run(args.plan, args.catalog, args.logs, args.profile, args.arms, args.gpus,
            attempt=args.attempt, selected=list(map(tuple, args.retry)))


if __name__ == '__main__':
    main()
