"""Register, run and summarize the L3-02 textual skill diagnostic."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import degrees
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess

from EvoReuse.experiments.marker_scaling_queue import BUDGET, write_plan
from EvoReuse.experiments.study import EFFORT, MODEL, runtime_fingerprint
from EvoReuse.experiments.text_pilot import _environment
from EvoReuse.experiments.text_pilot_campaign import free_gpus
from EvoReuse.experiments.text_pilot_layouts import fingerprint, use_layout
from EvoReuse.experiments.text_pilot_report import _attempt, _pair, _summarize_arm
from EvoReuse.skills.text_acquisition import inspect_text_candidate, load_catalog


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
TEAM = PROJECT.parent
ARCHIVE = PROJECT / 'runs/eval'
ENTRY = OUT / 'entrypoint'
PLAN = OUT / 'plan.json'
GUIDANCE = OUT / 'guidance.txt'
PROFILE = TEAM / 'pyrua_lean/private/codex-personal-v0'
INTERNAL = OUT.parent / 'multitask_acquisition_20261129_r1/reviewed/text_candidates'
EXTERNAL = PROJECT / 'skills/external_skill_candidates'
TASK = 'L3-02'
PROTOCOL = 'loose_nut'
ARMS = ('A', 'B')
MODES = (
    ('nut_orig', 'baseline', 501, 'native_baseline'),
    ('nut_rotated', 'l3_02_text_variant01', 502, 'native_repositioned'),
)
INTERNAL_IDS = (
    'test_lift_elongated_object',
    'recover_zero_motion_plan_rejection',
    'clear_supported_grasp_start_collision',
)
EXTERNAL_IDS = (
    'turn_threaded_cap_against_support',
    'recover_thread_wrist_travel',
    'reground_rotation_after_slip',
)
PHYSICAL_FLAGS = ('body_picked_up', 'body_held', 'nut_held', 'rotation_witness',
                  'nut_detached', 'bimanual_removal_observed')


def file_digest(file):
    return sha256(file.read_bytes()).hexdigest()


def fingerprint_harness():
    layout_source = PROJECT / 'experiments/text_pilot_layouts.py'
    return sha256(''.join(file_digest(p) for p in (Path(__file__), ENTRY/'run_pyrualean_r5.py',
                                                  layout_source)).encode()).hexdigest()


def sources():
    internal = load_catalog(INTERNAL)
    external = json.loads((EXTERNAL/'index.json').read_text())
    selected_external = {row['id']:row for row in external['skills'] if row['id'] in EXTERNAL_IDS}
    result = []
    for identifier in INTERNAL_IDS:
        card = inspect_text_candidate(INTERNAL, identifier)
        result.append({'partition':'internal', 'id':identifier, 'catalog_sha256':internal['sha256'],
                       'text_sha256':sha256(card['skill_markdown'].encode()).hexdigest()})
    for identifier in EXTERNAL_IDS:
        entry = selected_external[identifier]
        evidence = EXTERNAL / entry['evidence_path']
        result.append({'partition':'external', 'id':identifier, 'source_evidence':entry['source_evidence'],
                       'text_sha256':file_digest(EXTERNAL/entry['description_path']),
                       'evidence_sha256':file_digest(evidence),
                       'sources':json.loads(evidence.read_text())['sources']})
    return result


def register():
    from robot_tasks.registry import resolve_task

    cases, config_records = [], []
    for case, layout, seed, kind in MODES:
        with use_layout(resolve_task, TASK, layout) as resolve:
            _, config = resolve(TASK, depth=True)
            physical = json.loads(json.dumps(config.raw, default=str))
        task = physical['task']
        if task['id'] != TASK or task['implementation'] != PROTOCOL:
            raise ValueError('Unexpected native scorer')
        for name in ('variant_id', 'scene_variant', 'launch_command', 'launch_command_conda'):
            task.pop(name, None)
        physical.pop('launch', None)
        config_records.append(physical)
        scene = fingerprint(TASK, layout)
        cases.append({**scene, 'case_id':case, 'seed':seed, 'layout_kind':kind,
                      'native_task_id':scene['native_experiment_id'], 'arms':list(ARMS), 'budget':BUDGET,
                      'pairs_per_geometry':1})
    if len({case['initial_scene_sha256'] for case in cases}) != 2 or config_records[0] != config_records[1]:
        diff = [key for key in config_records[0].keys() | config_records[1].keys()
                if config_records[0].get(key) != config_records[1].get(key)]
        raise ValueError(f'Layouts must be distinct with matching configurations. Config sections: {diff}')
    plan = {'schema_version':1,'purpose':'l3_02_prefiltered_text_diagnostic','model':MODEL,
            'reasoning_effort':EFFORT,'scene_fingerprint':'native_initial_poses','budget':BUDGET,
            'cases':cases,'arms':list(ARMS),'runtime_sha256':runtime_fingerprint(),
            'harness_sha256':fingerprint_harness(),'text_catalog_sha256':file_digest(GUIDANCE),
            'scoring_protocol':PROTOCOL,'prefiltered_sources':sources()}
    write_plan(PLAN,plan)
    print(json.dumps(cases,ensure_ascii=False),flush=True)


def read_plan():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    if (plan['purpose'] != 'l3_02_prefiltered_text_diagnostic' or plan['model'] != MODEL
            or plan['reasoning_effort'] != EFFORT or plan['runtime_sha256'] != runtime_fingerprint()
            or plan['harness_sha256'] != fingerprint_harness()
            or plan['text_catalog_sha256'] != file_digest(GUIDANCE)
            or plan['arms'] != list(ARMS) or plan['budget'] != BUDGET):
        raise ValueError('The registered model, harness, budget or text changed')
    return plan, sha256(raw).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(name, value):
    path = OUT / name
    staged = path.with_suffix('.tmp')
    staged.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    staged.replace(path)


def progress(path):
    data = json.loads((path/'result.json').read_text())
    final = (data.get('assessment') or {}).get('metrics',{}).get('criteria',{})
    latest = None
    history = []
    with (path/'episode.jsonl').open() as stream:
        for line in stream:
            native = json.loads(line)
            checks = (native.get('evaluation') or {}).get('metrics',{}).get('criteria',{})
            if 'relative_turn_rad' not in checks:
                continue
            history.append(checks)
            latest = checks
    if 'relative_turn_rad' not in final:
        final = latest or {}
    if final:
        history.append(final)
    def scaled(key, transform):
        active = [transform(row[key]) for row in history if isinstance(row.get(key),(int,float))]
        return {'final':transform(final[key]) if isinstance(final.get(key),(int,float)) else None,
                'peak':max(active,default=None)}
    return {'relative_turn_deg':scaled('relative_turn_rad',degrees),
            'relative_rise_mm':scaled('relative_rise_m',lambda m:m*1000),
            'tip_clearance_mm':scaled('tip_clearance_m',lambda m:m*1000),
            'final_thread_contact_n':final.get('thread_contact_n'),
            'final':{key:final.get(key) for key in PHYSICAL_FLAGS},
            'ever':{key:any(row.get(key) is True for row in history) if history else None
                    for key in PHYSICAL_FLAGS},
            'ever_simultaneous_hold':any(row.get('body_held') and row.get('nut_held')
                                         for row in history) if history else None}


def stem(case, arm, attempt):
    return f'nuttext_{case}_try{attempt}_{arm}'


def assess(plan,digest):
    attempts, valid, gaps = [], {}, []
    for case in plan['cases']:
        for arm in ARMS:
            tag = case['case_id'], arm
            options = []
            for number in (1,2):
                path = ARCHIVE / f'{TASK}_{stem(*tag,number)}'
                if not path.is_dir():
                    continue
                row = _attempt(path,case,arm,number,plan,digest,None)
                if row['valid']:
                    row['physical_progress'] = progress(path)
                options.append(row)
                attempts.append(row)
            eligible = [row for row in options if row['valid']]
            if len(eligible) == 1:
                valid[tag] = eligible[0]
            else:
                gaps.append({'case_id':tag[0],'arm':tag[1],
                             'reason':'multiple_valid_attempts' if eligible else 'awaiting_valid_result'})
    sessions = Counter(row['codex_thread_ids'][0] for row in valid.values())
    if any(count!=1 for count in sessions.values()):
        raise ValueError('Model session was reused inside the study')
    return {'updated_at_utc':stamp(),'plan_sha256':digest,'attempts':attempts,
            'prefiltered_sources':plan['prefiltered_sources'],
            'selected':list(valid.values()),'missing_valid_assignments':gaps,
            'by_arm':{arm:_summarize_arm([row for (name,role),row in valid.items() if role==arm])
                      for arm in ARMS},
            'pairing':_pair([case['case_id'] for case in plan['cases']],valid,*ARMS)}


def run_batch(plan,digest,jobs,gpus,number):
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)
    queue = SimpleQueue()
    for item in jobs:
        queue.put(item)
    cases = {case['case_id']:case for case in plan['cases']}

    def worker(gpu):
        while True:
            try:
                case,arm = queue.get_nowait()
            except Empty:
                return
            name = stem(case,arm,number)
            launcher, env = _environment(PLAN,cases[case],arm,OUT,PROFILE)
            env.update(EVO_TEXT_PLAN_SHA256=digest,PYRUALEAN_R5_SOURCE_DIR=str(ENTRY))
            with (logs/f'{name}.log').open('xb') as log:
                print(stamp(),'start',case,arm,'attempt',number,'GPU',gpu,flush=True)
                code = subprocess.run(['bash',str(launcher),TASK,name,str(gpu)],env=env,
                                      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
            with (logs/f'{name}.exit').open('x') as marker:
                marker.write(f'{code}\n')
            print(stamp(),'end',case,arm,'attempt',number,'exit',code,flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker,gpu) for gpu in gpus]
        for future in futures:
            future.result()


def run(gpus):
    plan,digest = read_plan()
    if not gpus or len(set(gpus))!=len(gpus) or set(gpus)-set(free_gpus()):
        raise RuntimeError('Use idle GPUs only')
    if not os.environ.get('HTTPS_PROXY'):
        raise RuntimeError('Use the benchmark account launcher')
    jobs = [(case['case_id'],arm) for case in plan['cases'] for arm in ARMS]
    save('status.json',{'phase':'running','started_at_utc':stamp(),'gpus':gpus,'assignments':jobs})
    run_batch(plan,digest,jobs,gpus,1)
    report = assess(plan,digest)
    save('report.json',report)
    retry = [(x['case_id'],x['arm']) for x in report['missing_valid_assignments']
             if x['reason']!='multiple_valid_attempts'
             and (OUT/'logs'/f'{stem(x["case_id"],x["arm"],1)}.exit').is_file()]
    free = [gpu for gpu in free_gpus() if gpu in gpus]
    if retry and free:
        save('status.json',{'phase':'retrying_technical_failures','assignments':retry,'updated_at_utc':stamp()})
        run_batch(plan,digest,retry,free,2)
        report = assess(plan,digest)
        save('report.json',report)
    remaining = report['missing_valid_assignments']
    save('status.json',{'phase':'complete' if not remaining else 'incomplete',
                        'missing_valid_assignments':remaining,'updated_at_utc':stamp()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('register','run','report'))
    p.add_argument('--gpus',type=int,nargs='+')
    args = p.parse_args()
    if args.mode=='register':
        register()
    elif args.mode=='report':
        print(json.dumps(assess(*read_plan()),ensure_ascii=False,allow_nan=False))
    else:
        try:
            run(args.gpus)
        except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as error:
            save('status.json',{'phase':'blocked','reason':str(error),'updated_at_utc':stamp()})
            raise


if __name__ == '__main__':
    main()
