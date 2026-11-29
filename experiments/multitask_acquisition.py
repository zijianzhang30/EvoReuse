"""Acquire text Skill candidates from the locked historical 24-episode cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from EvoReuse.experiments.marker_development_reuse_report import TOKEN_FIELDS, _complete_token
from EvoReuse.experiments.report import extraction_cost


SOURCE_SHA256 = 'd788aa3e7c7e96c0fb7324fce795c9c8ee3b6d2703b7422d25bf35bc735c643a'
BATCHES = ('batch1', 'batch2', 'batch3', 'batch4')
METRICS = ('gpt_request_attempts', 'codex_otel_observed_attempts', 'gpt_successful_responses',
           'input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_output_tokens',
           'model_request_wall_s', 'model_request_wall_s_observed', 'server_inference_time_s',
           'elapsed_s', 'standard_token_value_usd')


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    pending.replace(path)


def _status(out, stage, **details):
    _write(out/'pipeline_status.json', {'stage': stage, **details})
    print(stage, flush=True)


def _command(module, arguments, log):
    with log.open('xb') as output:
        return subprocess.run([sys.executable, '-u', '-m', module, *map(str, arguments)],
                              stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                              check=False).returncode


def _attest_packet_coverage(report, source):
    from EvoReuse.extraction.multitask_extract import _images, _packet_index

    expected = {f"{task['task']}_{row['counted_run_id']}": task['task']
                for task in report['tasks'] for row in task['trials']}
    if len(expected) != 24 or len(set(expected.values())) != 8:
        raise ValueError('Use exactly the reported eight-task historical cohort')
    observed = {}
    for batch in BATCHES:
        path = source/batch/'source_packet.json'
        packet = _read(path)
        _, evidence = _packet_index(packet)
        _images(path, packet, evidence)
        episodes = packet['episodes']
        if packet['batch_id'] != batch or packet['partition'] != 'development' or len(episodes) != 6:
            raise ValueError('Every extraction batch must cover six development traces')
        for row in episodes:
            identifier = row['episode_id']
            if identifier in observed or expected.get(identifier) != row['task_id']:
                raise ValueError('A packet repeated or included an unregistered source episode')
            observed[identifier] = row['task_id']
    if observed != expected:
        raise ValueError('The extraction packets are missing part of the historical cohort')
    return observed


def _extract(args, parent, mode, inputs, logs):
    parent.mkdir(parents=True, exist_ok=False)
    for attempt in (1, 2):
        work = parent/f'try{attempt}'
        code = _command('EvoReuse.extraction.multitask_extract', [mode, *inputs, '--out', work,
                        '--codex', args.codex, '--profile', args.profile, '--timeout-s', 900],
                        logs/f'{parent.name}_try{attempt}.log')
        status = work/'status.json'
        receipt = _read(status) if status.is_file() else {'status': 'missing_receipt'}
        print(f'{parent.name} attempt {attempt} exit {code} status {receipt["status"]}', flush=True)
        if code == 0 and receipt['status'] == 'accepted' and (work/'accepted.json').is_file():
            return work
    return None


def _costs(out):
    files = sorted([*out.glob('batches/*/try*/extraction_cost.json'), *out.glob('synthesis/try*/extraction_cost.json')])
    attempted_commands = len(list((out/'logs').glob('*_try*.log')))
    attempts = []
    for path in files:
        observed = extraction_cost(_read(path))
        attempts.append({'receipt': str(path.relative_to(out)),
                         **{key: observed.get(key) for key in (*METRICS, 'effective_models', 'effective_efforts',
                                                              'usage_complete', 'usage_coverage',
                                                              'gpt_attempt_coverage', 'model_request_latency_coverage')}})
    totals = {}
    for field in METRICS:
        values = [row[field] for row in attempts if type(row[field]) in (int, float)]
        if field in TOKEN_FIELDS:
            complete = [value for row in attempts if (value := _complete_token(row, field)) is not None]
        elif field in ('codex_otel_observed_attempts', 'model_request_wall_s_observed'):
            complete = []
        elif field == 'model_request_wall_s':
            complete = [row[field] for row in attempts if type(row[field]) in (int, float)
                        and row['gpt_request_attempts'] == row['model_request_latency_coverage'] is not None]
        else:
            complete = values
        totals[field] = {'coverage': len(values), 'observed_total': sum(values) if values else None,
                         'complete_coverage': len(complete),
                         'complete_total': sum(complete) if complete and len(complete) == attempted_commands else None}
    _write(out/'model_costs.json', {'attempts': attempts, 'attempted_commands': attempted_commands,
                                   'coverage': totals, 'actual_billed_usd': None})


def campaign(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    logs = out/'logs'
    logs.mkdir(exist_ok=False)
    if sha256(args.report.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError('Historical cohort report fingerprint differs from the acquired evidence source')
    source = out/'source'
    _status(out, 'preparing_public_traces')
    if _command('EvoReuse.extraction.multitask_packet', ['--report', args.report, '--archive-root',
                args.archive_root, '--output', source], logs/'packet.log'):
        raise RuntimeError('Public trace packet creation failed; see logs/packet.log')
    episodes = _attest_packet_coverage(_read(args.report), source)
    _status(out, 'extracting_four_batches', source_episodes=len(episodes))
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {batch: workers.submit(_extract, args, out/'batches'/batch, 'batch',
                                      ['--packet', source/batch/'source_packet.json'], logs) for batch in BATCHES}
        completed = {batch: job.result() for batch, job in jobs.items()}
    missing = [batch for batch, path in completed.items() if path is None]
    _costs(out)
    if missing:
        _status(out, 'batch_extraction_incomplete', successful_batches=len(BATCHES)-len(missing), missing=missing)
        return 1
    _status(out, 'synthesizing_cross_task_candidates', source_episodes=len(episodes), successful_batches=len(BATCHES))
    selected = _extract(args, out/'synthesis', 'synthesize',
                        [item for batch in BATCHES for item in ('--batch', completed[batch])], logs)
    _costs(out)
    if selected is None:
        _status(out, 'synthesis_incomplete', successful_batches=len(BATCHES))
        return 1
    accepted = selected/'accepted.json'
    library = out/'text_candidates'
    _status(out, 'publishing_text_candidates', source_episodes=len(episodes), synthesis=str(accepted))
    if _command('EvoReuse.skills.text_acquisition', ['export', '--synthesis', accepted, '--output', library],
                logs/'text_library.log'):
        raise RuntimeError('Text candidate export failed; see logs/text_library.log')
    _status(out, 'text_candidates_ready', source_episodes=len(episodes), synthesis=str(accepted),
            library=str(library), candidate_count=len(_read(accepted)['candidates']))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('report', 'archive-root', 'output', 'codex', 'profile'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    try:
        code = campaign(args)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        _status(args.output, 'blocked', reason=str(error))
        raise
    raise SystemExit(code)


if __name__ == '__main__':
    main()
