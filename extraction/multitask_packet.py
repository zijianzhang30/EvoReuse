"""Prepare four public evidence packets from the pinned 24-episode baseline."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .marker_packet import _cell_windows, _native_decisions
from .recovery_packet import _excerpt, _png, _public_role_map, _public_state


REPORT_SHA256 = 'd788aa3e7c7e96c0fb7324fce795c9c8ee3b6d2703b7422d25bf35bc735c643a'
BATCHES = (('L1-03', 'L2-06'), ('L2-01', 'L2-02'), ('L3-01', 'L3-02'), ('L3-03', 'L3-04'))
NATIVE_EVENTS = {'reset', 'decision', 'transition', 'action_rejected', 'action_timeout', 'grasp_check_rejected'}
OUTCOME_EVENTS = NATIVE_EVENTS - {'reset', 'decision'}
MAX_TEXT_BYTES = 105_000
MAX_IMAGE_BYTES = 4_000_000
WINDOW_LIMIT = 14
PLANNER_CODE = re.compile(r'\[([a-z_]+)\]')


def _source(archive, name):
    path = archive / name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(archive):
        raise ValueError(f'{archive.name}: missing or untrusted archive member {name}')
    return path


def _object(archive, name, artifacts):
    raw = _source(archive, name).read_bytes()
    artifacts[name] = sha256(raw).hexdigest()
    return json.loads(raw)


def _native_rows(archive, artifacts):
    """Stream stored physics events without including scorer state in the packet."""
    name = 'episode.jsonl'
    fingerprint = sha256()
    rows, peak_step = [], None
    peak_blocks, current_step = -1, 0
    with _source(archive, name).open('rb') as source:
        for raw in source:
            fingerprint.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            event = row.get('event')
            if event == 'decision':
                current_step = row['step']
            # The scalar is only used to choose a public picture for sweeping.
            count = ((row.get('evaluation') or {}).get('metrics') or {}).get('criteria', {}).get('blocks_in_pan')
            if isinstance(count, int) and count > peak_blocks:
                peak_blocks, peak_step = count, current_step
            if event in NATIVE_EVENTS:
                record = {k: row[k] for k in ('event', 'step', 'action') if k in row}
                if 'observation' in row:
                    visible = row['observation']
                    record['observation'] = {k: visible[k] for k in ('robot', 'rgb', 'feedback') if k in visible}
                rows.append(record)
    artifacts[name] = fingerprint.hexdigest()
    return rows, peak_step


def _ledger_rows(archive, artifacts):
    name = 'calls.jsonl'
    fingerprint = sha256()
    motion, tools = [], Counter()
    with _source(archive, name).open('rb') as source:
        for raw in source:
            fingerprint.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            tools[row['tool']] += 1
            if row.get('stateful') and row.get('summary', {}).get('status'):
                motion.append(row)
    artifacts[name] = fingerprint.hexdigest()
    return motion, dict(sorted(tools.items()))


def _is_rejected(op):
    return op['native_event'] in {'action_rejected', 'action_timeout', 'grasp_check_rejected'}


def _short_values(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: _short_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_short_values(item) for item in value]
    return value


def _state_pair(before, after, roles, op):
    pre, post = (_public_state(row, roles) for row in (before, after))
    arm = op['kwargs'].get('arm')
    public = {role: {'before': pre[role]['tcp_xyz_quat_wxyz'] + [pre[role]['gripper_width_m']],
                     'after': post[role]['tcp_xyz_quat_wxyz'] + [post[role]['gripper_width_m']]}
              for role in roles if arm is None or arm == role or pre[role] != post[role]}
    for state in public.values():
        if state['before'] == state['after']:
            state.pop('after')
    return public


def _decision_order(actions, task, trial, peak_step):
    """Prioritize transitions with nearby decisions so recovery order remains visible."""
    size = len(actions)
    chosen = {}

    def include(steps):
        for step in steps:
            if 1 <= step <= size and len(chosen) < WINDOW_LIMIT:
                chosen.setdefault(step, None)

    if task == 'L2-06':
        release = 9 if trial == 1 else 10
        include(range(release - 3, release + 3))
    if task == 'L3-04' and peak_step is not None and peak_step > 0:
        include(range(peak_step - 1, peak_step + 2))
    include((1, 2, size - 2, size - 1, size))
    first_close = next((op['decision'] for op in actions if op['tool'] in {'gripper', 'set_gripper'}
                        and op['kwargs'].get('opening') == 0 and not _is_rejected(op)), None)
    if first_close is not None:
        include(range(first_close - 1, first_close + 2))

    runs, streak = [], []
    for op in actions:
        if _is_rejected(op):
            streak.append(op['decision'])
        elif streak:
            runs.append(streak)
            streak = []
    if streak:
        runs.append(streak)
    for streak in sorted(runs, key=len, reverse=True):
        include((streak[-1], streak[-1] + 1, streak[0] - 1, streak[0]))
    include(range(1, size + 1, max(1, size // 6)))
    return sorted(chosen)


def _development_observations(task, trial):
    if task == 'L1-03' and trial in {1, 3}:
        return [f'Offline visual and physics review: the released hat remained supported on the rod for '
                f'about {8.0 if trial == 1 else 7.8} s. The archived full-cross-section containment check '
                'rejected it. Flag possible scoring conservatism; keep native failure and distinguish '
                'stable support from satisfying the task-specific opening criterion.']
    if task == 'L2-06':
        rise = (83.2, 94.3, 87.9)[trial - 1]
        return [f'Offline review confirmed a held lift and return to the original box, with peak rise {rise} mm. '
                'Release was not confirmed. The commanded open hand still dragged the jelly during retreat '
                'and one fingertip visibly remained embedded. A successful lift and return are usable '
                'subgoal evidence; opening alone did not establish detachment.']
    if task == 'L3-04' and trial == 1:
        return ['Offline audit: up to two of three blocks were scored inside the pan transiently, '
                'with one of three remaining at the end. Partial transport and retention are distinct.']
    return []


def _episode(root, task, trial, attach_image):
    run_id = trial['counted_run_id']
    number = trial['trial']
    identifier = f'{task}_{run_id}'
    if Path(identifier).name != identifier:
        raise ValueError(f'Invalid run ID {identifier}')
    archive = root / identifier
    if archive.is_symlink() or not archive.is_dir() or archive.resolve().parent != root:
        raise ValueError(f'Missing approved historical episode {identifier}')
    artifacts = {}
    result, card = (_object(archive, file, artifacts) for file in ('result.json', 'task_card.json'))
    run, = [row for row in trial['attempts'] if row['counted'] is True]
    if (trial['status'] != 'valid' or run['run_id'] != run_id or result['evaluation_validity'] != 'valid'
            or result['success'] is not trial['native_outcome'] or run['valid_outcome'] is not result['success']
            or card['task'] != task or card['seed'] != 0 or result['decisions'] != run['actions']['decisions']):
        raise ValueError(f'{identifier}: included episode disagrees with the baseline report')

    timeline, peak_step = _native_rows(archive, artifacts)
    ledger, tools = _ledger_rows(archive, artifacts)
    reset, = [row for row in timeline if row['event'] == 'reset']
    roles = _public_role_map(card, reset)
    windows, timing_sha = _cell_windows(archive)
    artifacts['metrics_events.jsonl'] = timing_sha
    if len(windows) != run['actions']['python_cells']:
        raise ValueError(f'{identifier}: Python Cell count disagrees with the baseline report')
    outcomes = _native_decisions(timeline, ledger, result, windows)

    actions, cells_by_step = [], {}
    for _, _, cell in windows:
        for op in cell['primitive_calls']:
            step = op['decision']
            actions.append({**op, 'cell': cell['cell'], 'native_event': outcomes[step - 1]['event']})
            cells_by_step[step] = cell
    chosen = set(_decision_order(actions, task, number, peak_step))
    steps, cells = [], {}
    for op in actions:
        step = op['decision']
        if step not in chosen:
            continue
        evidence_id = f'{identifier}:{step}'
        entry = {'evidence_id': evidence_id, **op, 'kwargs': _short_values(op['kwargs']),
                 'measured_tcp_and_opening': _state_pair(outcomes[step - 2] if step > 1 else reset,
                                                         outcomes[step - 1], roles, op)}
        steps.append(entry)
        cell = cells_by_step[step]
        filename = f"workspace/cell_{cell['cell']:03d}.py"
        # The baseline naming pad varied with tooling, so use the validated Cell's actual filename.
        if not (archive / filename).is_file():
            matches = [p.name for p in (archive / 'workspace').glob('cell_*.py')
                       if int(p.stem.removeprefix('cell_')) == cell['cell']]
            match, = matches
            filename = f'workspace/{match}'
        artifacts[filename] = cell['source_sha256']
        cells[cell['cell']] = {'cell': cell['cell'], 'file': filename, 'sha256': cell['source_sha256'],
                               'excerpt': _excerpt(cell['gpt_generated_code'])[:350]}

    rejection_codes = Counter(code for op in actions if _is_rejected(op)
                              for code in PLANNER_CODE.findall(op.get('feedback', '')))
    img = None
    if attach_image:
        decision = {'L2-06': 10, 'L3-04': peak_step}.get(task) or result['decisions']
        img = _png(archive, identifier, ('overview', decision), outcomes, artifacts)

    return {'episode_id': identifier, 'task_id': task, 'trial': number, 'seed': card['seed'],
            'instruction': card['task_language'], 'public_to_native_arm': roles,
            'outcome': {'native_success': result['success'], 'native_status': result['assessment']['status'],
                        'native_reason': result['assessment']['reason'],
                        'termination_reason': result['termination_reason'],
                        'development_observations': _development_observations(task, number)},
            'primitive_summary': {'decisions': result['decisions'], 'python_cells': len(windows),
                                  'tool_call_counts': tools,
                                  'decision_status_counts': dict(Counter(op['status'] for op in actions)),
                                  'planner_rejection_codes': dict(sorted(rejection_codes.items())),
                                  'decision_timeline_columns': ['decision', 'cell', 'tool', 'status', 'steps'],
                                  'decision_timeline': [[op['decision'], op['cell'], op['tool'], op['status'],
                                                         op['simulation_steps']] for op in actions]},
            'primitive_windows': steps, 'cells': list(cells.values()), 'source_artifacts': artifacts,
            'keyframes': [img[0]] if img else []}, img


def prepare(report, archive_root, output, *, images=True):
    raw = report.read_bytes()
    if sha256(raw).hexdigest() != REPORT_SHA256:
        raise ValueError('Use the pinned November 20 historical baseline report')
    index = json.loads(raw)
    by_task = {entry['task']: entry['trials'] for entry in index['tasks']}
    expected_tasks = {task for batch in BATCHES for task in batch}
    if set(by_task) != expected_tasks or any([row['trial'] for row in trials] != [1, 2, 3]
                                               for trials in by_task.values()):
        raise ValueError('Expected all eight historical tasks and three counted trials each')
    root = archive_root.resolve(strict=True)
    if (root / 'eval').is_dir():
        root = (root / 'eval').resolve()
    if output.resolve().is_relative_to(root):
        raise ValueError('Output must be outside the historical archive tree')
    prepared, all_episodes = [], []
    for ordinal, pair in enumerate(BATCHES, 1):
        batch = f'batch{ordinal}'
        episodes, attachments = [], []
        for task in pair:
            for trial in by_task[task]:
                episode, img = _episode(root, task, trial, images and trial['trial'] == 1)
                episodes.append(episode)
                if img:
                    attachments.append(img)
        all_episodes.extend(row['episode_id'] for row in episodes)
        packet = {'schema_version': 1, 'partition': 'development', 'batch_id': batch, 'tasks': list(pair),
                  'source_report_sha256': REPORT_SHA256,
                  'scope': ('Historical API and perception configuration. Offline outcomes only label evidence, and '
                            'public snapshots and traces supply observable context. Logged targets and Cell excerpts '
                            'are historical examples to analyze. Infer transferable techniques from the evidence.'),
                  'measurement_format': ('Public TCP [x,y,z,qw,qx,qy,qz,gripper_width_m]; omitted after means '
                                         'unchanged within stored precision. Logged move arguments rounded to 6 decimals.'),
                  'episodes': episodes, 'images': [img for img, _ in attachments]}
        contents = json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
        if len(contents) > MAX_TEXT_BYTES or sum(len(img) for _, img in attachments) > MAX_IMAGE_BYTES:
            raise ValueError(f'{batch}: source packet exceeds the text or RGB budget')
        prepared.append((batch, episodes, contents, attachments))
    if len(all_episodes) != 24 or len(set(all_episodes)) != 24:
        raise ValueError('Expected 24 distinct historical episode references')

    output.mkdir(parents=True, exist_ok=False)
    coverage = []
    for batch, episodes, contents, attachments in prepared:
        directory = output / batch
        directory.mkdir()
        (directory / 'source_packet.json').write_bytes(contents)
        for meta, img in attachments:
            (directory / meta['file']).write_bytes(img)
        coverage.append({'batch_id': batch, 'packet': f'{batch}/source_packet.json',
                         'packet_sha256': sha256(contents).hexdigest(), 'text_bytes': len(contents),
                         'images': {meta['file']: meta['sha256'] for meta, _ in attachments},
                         'episodes': [{'episode_id': row['episode_id'], 'task_id': row['task_id'],
                                       'trial': row['trial'], 'native_success': row['outcome']['native_success'],
                                       'decisions': row['primitive_summary']['decisions'],
                                       'python_cells': row['primitive_summary']['python_cells'],
                                       'selected_decisions': len(row['primitive_windows'])} for row in episodes]})
    receipt = {'schema_version': 1, 'partition': 'development', 'source_report_sha256': REPORT_SHA256,
               'episode_count': len(all_episodes), 'batch_count': len(prepared), 'batches': coverage}
    (output / 'coverage_manifest.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-images', action='store_true')
    args = parser.parse_args()
    receipt = prepare(args.report, args.archive_root, args.output, images=not args.no_images)
    print(f"Prepared {receipt['episode_count']} historical episodes in {receipt['batch_count']} packets")


if __name__ == '__main__':
    main()
