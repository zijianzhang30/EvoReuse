"""Finish the registered L2-01 study after the initial development queue."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
import time

from EvoReuse.analysis.bottleneck import analyze
from EvoReuse.experiments.marker_scaling_queue import evaluation_plan, write_plan
from EvoReuse.experiments.marker_scaling_report import summarize


def _run(command, log):
    with log.open('xb') as output:
        return subprocess.run(list(map(str, command)), stdin=subprocess.DEVNULL, stdout=output,
                              stderr=subprocess.STDOUT, check=False).returncode


def _run_or_fail(command, log):
    if status := _run(command, log):
        raise RuntimeError(f'Exit {status}. See {log}')


def _wait_development(out):
    pid = int((out/'development.pid').read_text())
    while True:
        try:
            state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        except FileNotFoundError:
            return
        if state == 'Z':
            return
        time.sleep(10)


def _status(out, stage, **fields):
    temp = out/'pipeline_status.tmp'
    temp.write_text(json.dumps({'stage': stage, **fields}, ensure_ascii=False, indent=2)+'\n')
    temp.replace(out/'pipeline_status.json')
    print(stage, flush=True)


def _score(out, archive, phase):
    phase_file = out/('development.json' if phase == 'development' else 'heldout.json')
    report, manifest = summarize(phase, phase_file, archive)
    report_file = out/f'{phase}_report.json'
    temporary = report_file.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(report_file)
    return report, manifest


def _run_qualification(out, qualification, runner):
    log_dir = out/'qualification_logs'
    log_dir.mkdir()
    work = SimpleQueue()
    for plan in sorted((qualification/'plans').glob('*.json')):
        work.put(plan)

    def worker(gpu):
        while True:
            try:
                plan = work.get_nowait()
            except Empty:
                return
            status = _run(['bash', runner, plan, gpu], log_dir/f'{plan.stem}.log')
            (log_dir/f'{plan.stem}.exit').write_text(f'{status}\n')

    with ThreadPoolExecutor(max_workers=4) as executor:
        for submitted in [executor.submit(worker, gpu) for gpu in range(4)]:
            submitted.result()
    return log_dir


def _retry_missing(out, report, queue, profile, proxy, snapshot=None):
    retry = []
    for arm, row in report['by_arm'].items():
        duplicates = set(row['duplicate_valid_cases'])
        retry += [(case, arm) for case in row['missing_valid_cases'] if case not in duplicates]
    if not retry:
        return
    phase = 'evaluation' if snapshot else 'development'
    plan = out/('heldout.json' if snapshot else 'development.json')
    command = [*proxy, *queue, '--plan', plan, '--logs', out/f'{phase}_logs',
               '--codex-home', profile, '--attempt', '2']
    if snapshot:
        command += ['--snapshot', snapshot]
    for case, arm in retry:
        command += ['--retry-case-arm', case, arm]
    _run_or_fail(command, out/f'{phase}_retry.log')


def run(out):
    project = Path(__file__).resolve().parents[1]
    base = project.parent
    lean = base/'pyrua_lean'
    old_runs = project/'outputs/acquisition_l2_01_20261128'
    archive = project/'runs/eval'
    proxy = ['bash', project/'outputs/marker_composition_20261128/with_proxy.sh', 'login']
    profile = lean/'private/codex-personal-v0'
    python = [sys.executable, '-m']
    queue = [*python, 'EvoReuse.experiments.marker_scaling_queue', 'run']

    _status(out, 'waiting_for_development')
    _wait_development(out)
    report, manifest = _score(out, archive, 'development')
    if manifest is None:
        _status(out, 'replacing_invalid_development_attempts')
        _retry_missing(out, report, queue, profile, proxy)
        report, manifest = _score(out, archive, 'development')
    if manifest is None:
        _status(out, 'blocked_development', reason=report['development_manifest_issue'])
        return
    manifest_path, bottleneck = out/'development_manifest.json', out/'bottleneck.json'
    write_plan(manifest_path, manifest)
    write_plan(bottleneck, analyze(manifest_path, archive_root=archive))

    _status(out, 'extracting_skills')
    extraction = out/'extraction'
    codex = lean/'deps/codex-0.171.0/node_modules/.bin/codex'
    _run_or_fail([*proxy, *python, 'EvoReuse.extraction.marker_scaling', '--manifest', manifest_path,
                  '--bottleneck-report', bottleneck, '--archive-root', archive, '--out', extraction,
                  '--codex', codex, '--profile', profile], out/'extraction.log')

    _status(out, 'qualifying_skills')
    qualification = out/'qualification'
    qualify = [*python, 'EvoReuse.experiments.marker_scaling_qualification']
    _run_or_fail([*qualify, 'prepare', '--extraction', extraction, '--development-manifest', manifest_path,
                  '--output', qualification], out/'qualification_prepare.log')
    launch_logs = _run_qualification(out, qualification, old_runs/'run_qualification.sh')
    _run_or_fail([*qualify, 'collect', '--qualification', qualification, '--archive-root', project/'runs/smoke',
                  '--launch-logs', launch_logs, '--freeze'], out/'qualification_collect.log')
    snapshot = qualification/'snapshot'
    if not snapshot.is_dir():
        _status(out, 'blocked_qualification', reason='No candidate met independent verification requirements')
        return

    _status(out, 'running_paired_evaluation')
    heldout_plan = out/'heldout.json'
    evaluation_plan(heldout_plan, out/'heldout_design.json', manifest_path, snapshot)
    _run_or_fail([*proxy, *queue, '--plan', heldout_plan, '--logs', out/'evaluation_logs',
                  '--codex-home', profile, '--snapshot', snapshot], out/'evaluation_queue.log')
    report, _ = _score(out, archive, 'evaluation')
    if report['pairing']['matched_count'] != 10:
        _status(out, 'replacing_invalid_evaluation_attempts')
        _retry_missing(out, report, queue, profile, proxy, snapshot)
        report, _ = _score(out, archive, 'evaluation')
    _status(out, 'complete' if report['pairing']['matched_count'] == 10 else 'incomplete_evaluation',
            matched_pairs=report['pairing']['matched_count'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', required=True, type=Path)
    args = parser.parse_args()
    out = args.study_dir.resolve()
    try:
        run(out)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        prior = json.loads((out/'pipeline_status.json').read_text())['stage']
        _status(out, 'blocked', at=prior, reason=str(error))
        raise


if __name__ == '__main__':
    main()
