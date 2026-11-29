"""Prepare one identical L2-01 evidence bundle for both extraction arms."""

import argparse
import io
import json
import math
from pathlib import Path

from .packet import digest


MAX_PACKET_BYTES = 180_000
MAX_IMAGE_BYTES = 4_000_000


def _jsonl(raw):
    return [json.loads(line) for line in raw.splitlines() if line]


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _archive_path(archive, name):
    path = (archive / name).resolve()
    _need(path.is_relative_to(archive.resolve()), f'{archive.name}: artifact escapes the allowlisted episode')
    return path


def _verified_files(archive, checksums):
    result = {}
    for name in ('episode.jsonl', 'calls.jsonl', 'result.json', 'evoreuse.json', 'generation.json'):
        raw = _archive_path(archive, name).read_bytes()
        _need(digest(raw) == checksums[name], f'{archive.name}: mismatched {name}')
        result[name] = raw
    return result


def _cell_windows(archive):
    files = sorted(_archive_path(archive, 'workspace').glob('cell_*.py'))
    timings_raw = _archive_path(archive, 'metrics_events.jsonl').read_bytes()
    events = [event for event in _jsonl(timings_raw)
              if event.get('name') == 'python' and event['event'] in {'tool_start', 'tool_end'}]
    _need(len(events) == len(files) * 2, f'{archive.name}: missing Python Cell interval')
    windows = []
    for file, start, end in zip(files, events[::2], events[1::2]):
        raw = _archive_path(archive, file).read_bytes()
        source = raw.decode()
        begin, finish = start['utc_unix_s'], end['utc_unix_s']
        _need((start['event'], end['event']) == ('tool_start', 'tool_end')
              and start['arguments'] == end['arguments'] and source == start['arguments']['code']
              and math.isfinite(begin) and math.isfinite(finish) and begin <= finish
              and (not windows or windows[-1][1] <= begin), f'{archive.name}: inconsistent Cell interval')
        number = int(file.stem.removeprefix('cell_'))
        windows.append((begin, finish, {'cell': number, 'source_sha256': digest(raw),
                                        'gpt_generated_code': source, 'primitive_calls': []}))
    return windows, digest(timings_raw)


def _native_decisions(episode, ledger, result, windows):
    controls = [call for call in ledger if call.get('stateful') and call.get('summary', {}).get('status')]
    planned = [row for row in episode if row.get('event') == 'decision']
    outcomes = [row for row in episode if row.get('event') in {'transition', 'action_rejected',
                                                               'action_timeout', 'grasp_check_rejected'}]
    _need(len(planned) == len(outcomes) == len(controls) == result['decisions'],
          'Controller ledger and native decision count differ')
    for step, (call, plan, outcome) in enumerate(zip(controls, planned, outcomes), start=1):
        status = call['summary']['status']
        _need(plan['step'] == outcome['step'] == step and plan['action'] == outcome['action']
              and status == outcome['observation']['feedback']['status'], f'Mismatched native decision {step}')
        when = call['started_at']
        candidates = [cell for begin, finish, cell in windows
                      if begin <= when and when + call['elapsed_s'] <= finish + .001]
        _need(len(candidates) == 1, f'No unique executed Python Cell for native decision {step}')
        cell, = candidates
        summary = call['summary']
        operation = {'decision': step, 'tool': call['tool'], 'kwargs': call['kwargs'],
                     'status': status, 'reached': summary.get('reached'),
                     'terminated': summary.get('terminated'), 'simulation_steps': call['env_steps'],
                     'elapsed_s': round(call['elapsed_s'], 3)}
        detail = summary.get('message')
        if detail and status not in {'completed', 'executing'}:
            operation['feedback'] = detail[:300]
        cell['primitive_calls'].append(operation)
    return outcomes


def _representative_views(archive, episode, outcomes, record, images, initial_tcp):
    from PIL import Image

    # Equal selection rules across episodes and stages. Milestone names and
    # offline contact labels are kept outside the shared extraction prompt.
    steps = {0, *(stage['first_completed_step'] for stage in record['stages'].values())}
    candidates = {row['step']: row for row in outcomes if row['event'] == 'transition'}
    reset, = [row for row in episode if row['event'] == 'reset']
    candidates[0] = reset
    reset_native = reset['observation']['robot']
    roles = {}
    for role, public in initial_tcp.items():
        target = public['xyz'] + public['quat_wxyz']
        match, = [arm for arm, state in reset_native.items()
                  if all(abs(a-b) <= 1.e-4 for a, b in zip(target, state['tcp_pose_world_wxyz']))]
        roles[role] = match
    steps.add(max(candidates))
    output = []
    for step in sorted(set(candidates) & steps):
        frame, = [image for image in candidates[step]['observation']['rgb'] if image['camera'] == 'overview']
        filename = f'frames/overview/{step:06d}.ppm'
        _need(frame['path'] == filename, f'{archive.name}: mismatched frame path')
        raw = _archive_path(archive, filename).read_bytes()
        _need(len(raw) <= 5_000_000 and raw.startswith(b'P6\n'), 'Invalid source image')
        with Image.open(io.BytesIO(raw)) as image:
            _need(image.mode == 'RGB' and image.size == (frame['width'], frame['height']),
                  'Invalid public RGB image dimensions')
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=92, optimize=True)
        data = buffer.getvalue()
        name = f'image_{len(images)+1:02d}.jpg'
        observed = candidates[step]['observation']['robot']
        public_state = {role: {'tcp_pose_world_wxyz': [round(v, 6) for v in observed[arm]['tcp_pose_world_wxyz']],
                               'gripper_width_m': round(observed[arm]['gripper_width_m'], 6)}
                        for role, arm in roles.items()}
        output.append({'index': len(images)+1, 'file': name, 'source_file': filename,
                       'camera': 'overview', 'decision': step, 'sha256': digest(data),
                       'source_rgb_sha256': digest(raw), 'observed_robot_state': public_state})
        images.append((name, data))
    return output


def build_cohort(manifest, bottleneck_report, archive_root, *, cohort_size=6, require_mixed=True,
                 max_packet_bytes=MAX_PACKET_BYTES, max_image_bytes=MAX_IMAGE_BYTES):
    """Build an allowlisted V0 packet and public images within the given evidence budget."""
    manifest_raw = manifest.read_bytes()
    report_raw = bottleneck_report.read_bytes()
    development = json.loads(manifest_raw)
    report = json.loads(report_raw)
    _need(development.get('role') == report.get('role') == 'development'
          and development.get('task_id') == report.get('task_id') == 'L2-01'
          and digest(manifest_raw) == report['source_manifest_sha256'],
          'Expected the original L2-01 development manifest and matching analysis')
    entries = {row['episode_id']: row for row in development['episodes']}
    records = {row['episode_id']: row for row in report['episodes']}
    cohort = report['primary_episode_ids']
    _need(len(cohort) == len(set(cohort)) == cohort_size,
          f'Expected all {cohort_size} pinned V0 development episodes')
    collection = archive_root.resolve()
    traces, images = [], []
    for identifier in cohort:
        _need(Path(identifier).name == identifier, 'Invalid episode identifier')
        archive = (collection / identifier).resolve()
        _need(archive.parent == collection and archive.name == identifier,
              'Episode archive resolves outside the registered collection')
        entry, record = entries[identifier], records[identifier]
        _need(entry['arm'] == record['archive_arm'] == 'A', 'Primary archives must be original V0')
        files = _verified_files(archive, entry['sha256'])
        _need(digest(files['calls.jsonl']) == record['trace_sha256'], 'Trace differs from bottleneck report')
        result = json.loads(files['result.json'])
        card_raw = _archive_path(archive, 'task_card.json').read_bytes()
        card = json.loads(card_raw)
        instruction = card['task_language']
        _need(type(instruction) is str and len(instruction) <= 1500, 'Unexpected task instruction')
        _need(result['evaluation_validity'] == 'valid' and result['success'] is record['success'],
              'Unexpected archived episode outcome')
        episode, ledger = _jsonl(files['episode.jsonl']), _jsonl(files['calls.jsonl'])
        windows, timing_sha = _cell_windows(archive)
        outcomes = _native_decisions(episode, ledger, result, windows)
        traces.append({'episode_id': identifier, 'task_id': 'L2-01', 'seed': entry['seed'],
                       'layout_id': entry['layout_id'], 'instruction': instruction,
                       'success': result['success'], 'native_outcome': result['assessment']['status'],
                       'trace_sha256': record['trace_sha256'],
                       'observation_log_sha256': digest(files['episode.jsonl']),
                       'cell_timing_sha256': timing_sha, 'task_card_sha256': digest(card_raw),
                       'cells': [cell for _, _, cell in windows],
                       'images': _representative_views(archive, episode, outcomes, record, images,
                                                        card['facts']['Initial measured state']['tcp'])})
    if require_mixed:
        _need({trace['success'] for trace in traces} == {True, False}, 'Expected both success and failure archives')
    packet = {'schema_version': 1, 'partition': 'train', 'episodes': traces}
    payload = json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    _need(len(payload) <= max_packet_bytes, 'Shared text evidence exceeds the byte budget')
    _need(sum(len(data) for _, data in images) <= max_image_bytes, 'Shared RGB evidence exceeds the byte budget')
    return packet, images


def prepare(manifest, bottleneck_report, archive_root, destination):
    packet, images = build_cohort(manifest, bottleneck_report, archive_root)
    payload = json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'evidence_packet.json').write_bytes(payload)
    for name, raw in images:
        (destination / name).write_bytes(raw)
    receipt = {'schema_version': 1, 'kind': 'prepared-l2-01-extraction',
               'evidence_packet_sha256': digest(payload),
               'historical_development_manifest_sha256': digest(manifest.read_bytes()),
               'image_sha256': {name: digest(raw) for name, raw in images},
               'text_bytes': len(payload), 'image_bytes': sum(len(raw) for _, raw in images)}
    (destination / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')


def load_prepared_packet(directory):
    raw = (directory / 'evidence_packet.json').read_bytes()
    receipt = json.loads((directory / 'receipt.json').read_bytes())
    _need(receipt.get('kind') == 'prepared-l2-01-extraction' and receipt.get('schema_version') == 1
          and receipt['evidence_packet_sha256'] == digest(raw) and len(raw) <= MAX_PACKET_BYTES,
          'Prepared extraction packet checksum differs')
    packet = json.loads(raw)
    _need(packet['partition'] == 'train' and len(packet['episodes']) == 6
          and all(episode['task_id'] == 'L2-01' for episode in packet['episodes']),
          'Expected six registered L2-01 development episodes')
    images = []
    for index, image in enumerate((image for episode in packet['episodes'] for image in episode['images']), start=1):
        name = f'image_{index:02d}.jpg'
        _need(image['file'] == name and image['index'] == index, 'Prepared image order differs')
        data = (directory / name).read_bytes()
        _need(data.startswith(b'\xff\xd8\xff') and image['sha256'] == receipt['image_sha256'][name] == digest(data),
              'Prepared public RGB checksum differs')
        images.append((name, data))
    _need(len(images) == len(receipt['image_sha256']) and sum(len(raw) for _, raw in images) <= MAX_IMAGE_BYTES,
          'Prepared RGB evidence bounds differ')
    return packet, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--bottleneck-report', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.manifest, args.bottleneck_report, args.archive_root, args.out)
    packet, images = load_prepared_packet(args.out)
    print(f'Prepared {len(packet["episodes"])} matched development episodes and {len(images)} public frames')


if __name__ == '__main__':
    main()
