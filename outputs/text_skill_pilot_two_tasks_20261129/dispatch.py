"""Run the two-task comparison without changing the registered experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import time

from EvoReuse.experiments.text_pilot import _environment, read_registration
from EvoReuse.experiments.text_pilot_campaign import free_gpus
from EvoReuse.experiments.text_pilot_report import _pair, _summarize_arm, summarize


OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[1]
TEAM = PROJECT.parent
ORIGINAL = OUTPUT.parent / 'text_skill_study_20261129'
PLAN = ORIGINAL / 'plan.json'
LOGS = ORIGINAL / 'logs'
ARCHIVE = PROJECT / 'runs/eval'
CATALOG = OUTPUT.parent / 'multitask_acquisition_20261129_r1/reviewed/text_candidates'
PROFILE = TEAM / 'pyrua_lean/private/codex-personal-v0'
HISTORICAL = TEAM / 'pyrua_lean/audit/seed0_sol62_complete3/three_trial_report.json'
TASKS = ('L1-03', 'L2-02')
ARMS = ('A', 'B', 'C')
GPUS = (0, 1, 2, 3)


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, payload):
    target = OUTPUT / name
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                   encoding='utf-8')
    tmp.replace(target)


def load_scope():
    plan, digest = read_registration(PLAN, CATALOG)
    selected = {row['case_id']: row for row in plan['cases'] if row['task_id'] in TASKS}
    assert len(selected) == 6 and len({row['initial_scene_sha256'] for row in selected.values()}) == 6
    return plan, digest, selected


def assess(cases):
    report = summarize(PLAN, ARCHIVE, legacy_a=HISTORICAL, catalog=CATALOG)
    attempts = [row for row in report['attempts'] if row['case_id'] in cases]
    gaps = [row for row in report['missing_valid_assignments'] if row['case_id'] in cases]
    missing = {(row['case_id'], row['arm']):row['reason'] for row in gaps}
    good = {(row['case_id'], row['arm']):row for row in attempts
            if row['valid'] and (row['case_id'], row['arm']) not in missing}
    summaries = {arm: _summarize_arm([row for key, row in good.items() if key[1] == arm])
                 for arm in ARMS}
    for summary in summaries.values():
        summary['planned_cases'] = len(cases)
    pairs = [('A','B'), ('A','C'), ('B','C')]
    by_task = {}
    for task in TASKS:
        ids = [case for case,row in cases.items() if row['task_id'] == task]
        by_task[task] = {
            'by_arm':{arm:_summarize_arm([good[case,arm] for case in ids if (case,arm) in good])
                      for arm in ARMS},
            'pairings':{f'{a}_vs_{b}':_pair(ids, good, a, b, details=False) for a,b in pairs},
        }
    return {
        'updated_at_utc':now(), 'plan_sha256':report['plan_sha256'],
        'selected_case_ids':list(cases), 'by_arm':summaries, 'by_task':by_task,
        'pairings':{f'{a}_vs_{b}':_pair(cases, good, a, b) for a,b in pairs},
        'attempts':attempts, 'missing_valid_assignments':gaps,
        'historical_A':report['historical_A'], 'method':report['method'],
    }


def ordered_assignments(cases):
    order = sorted(cases, key=lambda case:(int(case[-1]), cases[case]['task_id']))
    first = [(case, 'A') for case in order if case.endswith('1')]
    return first + [(case, arm) for case in order for arm in ARMS if (case,arm) not in first]


def log_stem(case, arm, attempt):
    return f'textpilot_{case}_try{attempt}_{arm}'


def initial_work(cases, report):
    gaps = {(row['case_id'], row['arm']):row['reason']
            for row in report['missing_valid_assignments']}
    return [(case,arm) for case,arm in ordered_assignments(cases)
            if gaps.get((case,arm))=='not_archived'
            and not any((LOGS / f'{log_stem(case,arm,1)}.{ext}').exists() for ext in ('log','exit'))]


def retry_work(report):
    retry = []
    for row in report['missing_valid_assignments']:
        case, arm, reason = row['case_id'], row['arm'], row['reason']
        first = log_stem(case,arm,1)
        second = log_stem(case,arm,2)
        if (reason in ('no_valid_attempt','not_archived','pending')
                and (LOGS / f'{first}.exit').is_file()
                and not (LOGS / f'{second}.log').exists()
                and not (LOGS / f'{second}.exit').exists()):
            retry.append((case,arm))
    return retry


def gpu_idle(gpu):
    if gpu not in free_gpus():
        return False
    lock = PROJECT / f'locks/gpu{gpu}.lock'
    if not lock.exists():
        return True
    with lock.open('r+b') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def run_jobs(jobs, cases, digest, attempt):
    work = Queue()
    for pair in jobs:
        work.put(pair)

    def worker(gpu):
        # Existing episodes own the original launcher locks until cleanup is done.
        while not work.empty():
            if not gpu_idle(gpu):
                time.sleep(10)
                continue
            try:
                case, arm = work.get_nowait()
            except Empty:
                break
            stem = log_stem(case,arm,attempt)
            task = cases[case]['task_id']
            launcher, env = _environment(PLAN, cases[case], arm, CATALOG, PROFILE)
            env['EVO_TEXT_PLAN_SHA256'] = digest
            with (LOGS / f'{stem}.log').open('xb') as log:
                print(now(), 'start', task, case, arm, f'attempt={attempt}', f'GPU={gpu}', flush=True)
                code = subprocess.run(['bash',str(launcher),task,stem,str(gpu)], env=env,
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      check=False).returncode
            with (LOGS / f'{stem}.exit').open('x') as f:
                f.write(f'{code}\n')
            print(now(), 'end', task, case, arm, f'attempt={attempt}', f'exit={code}', flush=True)

    with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in GPUS]
        for future in futures:
            future.result()


def validated_proxy():
    paused = json.loads((OUTPUT / 'original_dispatcher.json').read_text())
    proc = Path('/proc') / str(paused['dispatcher_pid'])
    stat = (proc/'stat').read_text().rsplit(')',1)[1].split()
    if stat[0]!='T' or int(stat[19])!=paused['dispatcher_start_ticks']:
        raise RuntimeError('The original dispatcher is not in the recorded stopped state')
    variables = (proc/'environ').read_bytes().split(b'\0')
    proxy = next((entry.partition(b'=')[2].decode() for entry in variables
                  if entry.startswith(b'HTTPS_PROXY=')), '')
    if not re.fullmatch(r'http://127\.0\.0\.1:(17890|17990)',proxy):
        raise RuntimeError('Expected the same local proxy as the original campaign')
    return proxy


def campaign():
    import os

    _, digest, cases = load_scope()
    proxy = validated_proxy()
    for name in ('HTTPS_PROXY','HTTP_PROXY','https_proxy','http_proxy'):
        os.environ[name] = proxy
    for name in ('NO_PROXY','no_proxy'):
        os.environ[name] = 'localhost,127.0.0.1,::1'
    before = assess(cases)
    jobs = initial_work(cases, before)
    save('scope.json', {'plan':str(PLAN),'plan_sha256':digest,'tasks':list(TASKS),
                        'case_ids':list(cases),'arms':list(ARMS),'gpus':list(GPUS),
                        'completed_evidence_retained':len(cases)*len(ARMS)-len(before['missing_valid_assignments']),
                        'first_attempt_order':jobs, 'max_attempts':2, 'created_at_utc':now()})
    save('report.json', before)
    save('status.json', {'phase':'running_first_attempts','queued':len(jobs),'updated_at_utc':now()})
    run_jobs(jobs,cases,digest,1)
    current = assess(cases)
    save('report.json', current)
    retry = retry_work(current)
    if retry:
        save('status.json', {'phase':'retrying_technical_failures','assignments':retry,'updated_at_utc':now()})
        run_jobs(retry,cases,digest,2)
        current = assess(cases)
        save('report.json', current)
    gaps = current['missing_valid_assignments']
    save('status.json', {'phase':'complete' if not gaps else 'incomplete',
                         'missing_valid_assignments':gaps,'updated_at_utc':now()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--snapshot', action='store_true')
    args=parser.parse_args()
    if args.preflight or args.snapshot:
        _, digest, cases = load_scope()
        report = assess(cases)
        if args.snapshot:
            print(json.dumps(report,ensure_ascii=False))
        else:
            validated_proxy()
            print(json.dumps({'plan_sha256':digest,'case_ids':list(cases),
                              'next':initial_work(cases, report)},ensure_ascii=False))
        return
    with (OUTPUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            campaign()
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            save('status.json', {'phase':'blocked','reason':str(error),'updated_at_utc':now()})
            raise


if __name__ == '__main__':
    main()
