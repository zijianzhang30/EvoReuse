"""Load an explicit set of development traces and their public observations."""

import hashlib
import io
import json
import math
from pathlib import Path


_MOTION_TOOLS = {'move_to', 'gripper', 'move_joints', 'move_synchronized', 'set_gripper'}
_STAGE_TOOLS = {'pre_contact': 'move_to', 'post_grip': 'gripper',
                'post_gripper_control': 'gripper', 'after_test_motion': 'move_to',
                'pre_release': 'move_to', 'post_release': 'gripper', 'after_retreat': 'move_to'}
_STAGE_SEQUENCES = {('pre_contact', 'post_grip', 'after_test_motion'),
                    ('pre_contact', 'post_gripper_control', 'after_test_motion'),
                    ('pre_release', 'post_release', 'after_retreat')}
_PUBLIC_CAMERAS = {'overview', 'left_wrist', 'right_wrist'}
_WINDOW_FILES = {'manifest.json': 80_000, 'result.json': 500_000, 'cells_indexed.json': 1_000_000,
                 'calls.jsonl': 1_000_000, 'episode.jsonl': 1_000_000, 'tool_windows.jsonl': 250_000,
                 'archive_provenance.json': 10_000}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _read(root, name, limit):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.stat().st_size > limit:
        raise ValueError(f'Invalid or oversized trace member: {name}')
    return path.read_bytes()


def _clip(text, n):
    return text if len(text) <= n else text[:n] + ' [truncated]'


def _indexed_actions(index, calls):
    cell_actions = [(row, action) for row in index for action in row['feedback']['primitive_calls']
                    if action['tool'] in _MOTION_TOOLS]
    ledger_actions = [call for call in calls if call.get('stateful')]
    if len(cell_actions) != len(ledger_actions) or not cell_actions:
        raise ValueError('Cell actions and tool ledger disagree on action count')
    for (row, action), call in zip(cell_actions, ledger_actions):
        if (action['tool'], action['kwargs'], action.get('status'), action.get('steps_used')) != (
                call['tool'], call['kwargs'], call['summary'].get('status'), call.get('env_steps')):
            raise ValueError(f'Cell {row["cell"]} disagrees with tool ledger entry {call["index"]}')
    return [(row, call) for (row, _), call in zip(cell_actions, ledger_actions)]


def _native_events(data, action_count, include_rejections=False):
    events = {key: {} for key in ('decision', 'transition')}
    if include_rejections:
        events['action_rejected'] = {}
    for line in data.splitlines():
        event = json.loads(line)
        key = event.get('event')
        if key not in events:
            continue
        step = event['step']
        if type(step) is not int or not 1 <= step <= action_count or step in events[key]:
            raise ValueError(f'Invalid or duplicate native {key} step: {step}')
        events[key][step] = event, digest(line)
    if list(events['decision']) != list(range(1, action_count + 1)):
        raise ValueError('Native decisions disagree with the tool ledger')
    return events


def _validate_native_action(call, decision, outcome):
    commands = decision['action']['commands']
    if len(commands) != 1 or outcome['action'] != decision['action']:
        raise ValueError('Native decision and outcome disagree')
    command, = commands
    values = command['values']
    kwargs = call['kwargs']
    if call['tool'] == 'move_to':
        if command['kind'] != 'cartesian_pose' or values != kwargs['xyz'] + kwargs['quat_wxyz']:
            raise ValueError('Native motion target disagrees with the tool ledger')
    elif call['tool'] == 'gripper':
        opening = kwargs['opening']
        if (command['kind'] != 'gripper' or len(values) != 1 or not 0 <= opening <= 1
                or not math.isfinite(values[0]) or values[0] < 0 or (opening == 0) != (values[0] == 0)):
            raise ValueError('Native gripper command disagrees with the tool ledger')
    else:
        raise ValueError('Native action windows support Cartesian moves and gripper commands')
    return command


def _validate_stage_action(stage, call, decision, transition):
    status = call['summary']['status']
    allowed_statuses = {'completed', 'executing'} if stage == 'after_test_motion' else {'completed'}
    if call['tool'] != _STAGE_TOOLS[stage] or status not in allowed_statuses or call['env_steps'] <= 0:
        raise ValueError(f'No executed {stage} action in the tool ledger')
    command = _validate_native_action(call, decision, transition)
    kwargs = call['kwargs']
    if call['tool'] == 'gripper' and (kwargs['opening'] == 0) != (stage == 'post_grip'):
        raise ValueError(f'Native gripper command does not substantiate {stage}')
    if stage == 'post_release' and kwargs['opening'] != 1:
        raise ValueError('Post-release evidence requires a completed full-open command')
    return kwargs['arm'], command['arm']


def _read_stage_frame(root, stage, transition):
    from PIL import Image

    camera = stage['camera']
    matching = [frame for frame in transition['observation']['rgb'] if frame['camera'] == camera]
    if camera not in _PUBLIC_CAMERAS or len(matching) != 1:
        raise ValueError(f'No unique public RGB view for {camera}')
    frame, = matching
    filename = f'frames/{camera}/{stage["decision"]:06d}.ppm'
    if frame['path'] != filename or not math.isfinite(frame['time_s']):
        raise ValueError(f'Native RGB metadata disagrees with the selected decision: {filename}')
    source = _read(root, filename, 5_000_000)
    source_sha = digest(source)
    if not source.startswith(b'P6\n') or source_sha != stage['sha256']:
        raise ValueError(f'Invalid or changed native RGB frame: {filename}')
    with Image.open(io.BytesIO(source)) as image:
        if image.format != 'PPM' or image.mode != 'RGB' or image.size != (frame['width'], frame['height']):
            raise ValueError(f'Native RGB dimensions or format disagree: {filename}')
        source_size = image.size
        if image.width * image.height > 2_000_000:
            raise ValueError(f'Native RGB frame exceeds two million pixels: {filename}')
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        encoded = buffer.getvalue()
        size = image.size
    return {'file': filename, 'sha256': digest(encoded), 'source_rgb_sha256': source_sha,
            'source_size': list(source_size), 'attachment_size': list(size),
            'camera': camera, 'simulation_time_s': frame['time_s']}, encoded


def _staged_images(root, stages, trace, actions, native):
    if (not isinstance(stages, list)
            or tuple(stage['stage'] for stage in stages) not in _STAGE_SEQUENCES):
        raise ValueError('Select ordered contact and test-motion or release and retreat evidence')
    selected = []
    previous_step = 0
    previous_arm = None
    for stage in stages:
        stage_name, step = stage['stage'], stage['decision']
        if type(step) is not int or not previous_step < step or step not in actions or step not in native['transition']:
            raise ValueError(f'Missing, rejected, or unordered native decision for {stage_name}')
        if previous_step and step != previous_step + 1:
            raise ValueError('Selected action stages must be consecutive native decisions')
        previous_step = step
        row, call = actions[step]
        if row['cell'] != stage['cell']:
            raise ValueError(f'Native decision {step} does not belong to the selected Cell')
        decision, decision_sha = native['decision'][step]
        transition, transition_sha = native['transition'][step]
        arm = _validate_stage_action(stage_name, call, decision, transition)
        if previous_arm is not None and arm != previous_arm:
            raise ValueError('Staged actions must use the same arm')
        previous_arm = arm
        metadata, data = _read_stage_frame(root, stage, transition)
        metadata.update(stage=stage_name, cell=row['cell'], source_sha256=row['source_sha256'],
                        trace_sha256=trace['trace_sha256'], decision=step, tool_call=call['index'],
                        native_decision_sha256=decision_sha, native_transition_sha256=transition_sha,
                        primitive=call['tool'], motion_status=call['summary']['status'],
                        simulation_steps=call['env_steps'])
        if 'archive_record_sha256' in decision:
            metadata['archive_decision_sha256'] = decision['archive_record_sha256']
            metadata['archive_transition_sha256'] = transition['archive_record_sha256']
        if 'note' in stage:
            note = stage['note']
            if not isinstance(note, str) or not 0 < len(note) <= 500:
                raise ValueError(f'Invalid stage note: {stage_name}')
            metadata['note'] = note
        selected.append((metadata, data))
    return selected


def _locked_window(root, window):
    hashes = window['files_sha256']
    if set(hashes) != set(_WINDOW_FILES):
        raise ValueError('A compact window must pin every evidence index and log')
    locked = {name: _read(root, name, cap) for name, cap in _WINDOW_FILES.items()}
    for name, data in locked.items():
        if digest(data) != hashes[name]:
            raise ValueError(f'Compact window checksum mismatch: {name}')
    return locked


def _cell_intervals(index, timing_log):
    rows = {row['gpt_generated_code'].rstrip('\n'): row for row in index}
    timings = [json.loads(line) for line in timing_log.splitlines() if line]
    if len(rows) != len(index) or len(timings) != len(index) * 2:
        raise ValueError('A compact window needs one timing interval per exact Cell source')
    intervals = []
    seen = set()
    last_end = 0
    for start, end in zip(timings[::2], timings[1::2]):
        t0, t1 = start['utc_unix_s'], end['utc_unix_s']
        code = start['arguments']['code'].rstrip('\n')
        if ((start['event'], end['event']) != ('tool_start', 'tool_end')
                or start['name'] != 'python' or end['name'] != 'python'
                or start['arguments'] != end['arguments'] or code not in rows or code in seen
                or not math.isfinite(t0) or not math.isfinite(t1) or not last_end < t0 < t1):
            raise ValueError('Invalid, ambiguous, or overlapping Cell timing record')
        seen.add(code)
        intervals.append((t0, t1, rows[code]))
        last_end = t1
    return intervals


def _window_actions(window, index, calls, locked, trace):
    steps = window['decisions']
    if (not isinstance(steps, list) or not 1 <= len(steps) <= 16
            or any(type(step) is not int or not 1 <= step <= len(calls) for step in steps)
            or sorted(set(steps)) != steps):
        raise ValueError('Select 1–16 increasing, distinct native decisions for a compact window')
    if any(call['tool'] not in _MOTION_TOOLS or call['stateful'] is not True for call in calls):
        raise ValueError('A compact window ledger must contain only stateful public primitives')
    ledger_indices = [call['index'] for call in calls]
    if ledger_indices != sorted(set(ledger_indices)):
        raise ValueError('Compact window ledger has out-of-order or duplicate tool indices')
    intervals = _cell_intervals(index, locked['tool_windows.jsonl'])
    observation_log = locked['episode.jsonl']
    trace['observation_log_sha256'] = digest(observation_log)
    native = _native_events(observation_log, len(calls), include_rejections=True)
    if sorted(list(native['transition']) + list(native['action_rejected'])) != steps:
        raise ValueError('Native outcomes do not match the selected action window')
    archived = json.loads(locked['archive_provenance.json'])
    trace['window_provenance'] = {'join': 'native-decision and exact-source timed tool ledger',
                                  'artifact_sha256': window['files_sha256'], 'archive_sha256': archived}
    actions = {}
    for step in steps:
        call = calls[step - 1]
        started = call['started_at']
        elapsed = call['elapsed_s']
        matching = [(start, end, row) for start, end, row in intervals if start <= started
                    and started + elapsed <= end + .001]
        if len(matching) != 1 or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f'Native decision {step} has no unique matching executed Cell interval')
        start, end, row = matching[0]
        rejected = step in native['action_rejected']
        if rejected != (call['summary']['status'] == 'rejected') or rejected != (call['env_steps'] == 0):
            raise ValueError(f'Native outcome and ledger status disagree at decision {step}')
        decision, _ = native['decision'][step]
        outcome, _ = native['action_rejected' if rejected else 'transition'][step]
        _validate_native_action(call, decision, outcome)
        actions[step] = row, call
        trace['motion_log'].append({'decision': step, 'cell': row['cell'], 'index': call['index'],
                                    'tool': call['tool'], 'kwargs': call['kwargs'],
                                    'env_steps': call['env_steps'],
                                    'summary': {k: call['summary'][k] for k in ('ok','status','message','terminated')},
                                    'tool_started_at_utc_s': started, 'tool_elapsed_s': elapsed,
                                    'cell_interval_utc_s': [start, end],
                                    'archive_decision_sha256': decision['archive_record_sha256'],
                                    'archive_outcome_sha256': outcome['archive_record_sha256']})
    return actions, native


def _legacy_images(root, index):
    recent = next((row['attached_images'][0] for row in reversed(index) if row['attached_images']), None)
    for meta in [{'file': 'initial/overview.png'}, recent]:
        if meta is None:
            continue
        name = meta['file']
        if not (name.startswith(('initial/', 'returned_images/')) and name.endswith('.png')):
            raise ValueError(f'Non-observation attachment {name}')
        data = _read(root, name, 3_500_000)
        sha = digest(data)
        if not data.startswith(b'\x89PNG\r\n\x1a\n') or ('sha256' in meta and sha != meta['sha256']):
            raise ValueError(f'Invalid or changed image: {name}')
        yield {'file': name, 'sha256': sha}, data


def build_packet(source_episodes):
    """Each import has an explicit development role and expected layout identity."""
    if not 1 <= len(source_episodes) <= 5:
        raise ValueError('Select one to five development traces')
    episodes, images, identities = [], [], set()
    stage_bytes = 0
    for entry in source_episodes:
        root = Path(entry['path']).resolve()
        if entry['role'] != 'train' or entry['episode_id'] != root.name or root.name in identities:
            raise ValueError('Extraction accepts distinct, explicitly allowlisted training traces only')
        identities.add(root.name)
        window = entry.get('window')
        locked = _locked_window(root, window) if window is not None else None
        manifest_bytes = locked['manifest.json'] if locked else _read(root, 'manifest.json', 80_000)
        manifest = json.loads(manifest_bytes)
        result = json.loads(locked['result.json'] if locked else _read(root, 'result.json', 500_000))
        index_bytes = locked['cells_indexed.json'] if locked else _read(root, 'cells_indexed.json', 1_000_000)
        index = json.loads(index_bytes)
        if result['evaluation_validity'] != 'valid' or type(result['success']) is not bool:
            raise ValueError(f'{root.name} is not a completed native evaluation')
        if manifest['seed'] != entry['seed'] or manifest['task_id'] != entry['task_id']:
            raise ValueError(f'Trace manifest disagrees with the training allowlist: {root.name}')
        if not 1 <= len(index) <= 30:
            raise ValueError(f'Select a bounded development trace: {root.name}')
        trace = {'episode_id': root.name, 'task_id': entry['task_id'], 'seed': entry['seed'],
                 'layout_id': entry['layout_id'], 'manifest_sha256': digest(manifest_bytes),
                 'index_sha256': digest(index_bytes), 'success': result['success'],
                 'instruction': _clip(manifest['instruction'], 1500),
                 'native_outcome': result['assessment']['status'], 'cells': [], 'images': []}
        ledger_bytes = locked['calls.jsonl'] if locked else _read(root, 'calls.jsonl', 1_000_000)
        trace['trace_sha256'] = digest(ledger_bytes)
        calls = [json.loads(line) for line in ledger_bytes.splitlines() if line]
        trace['motion_log'] = []
        if not locked:
            trace['motion_log'] = [{key: call[key] for key in ('index','tool','kwargs','stateful','env_steps','summary')
                                    if key in call} for call in calls if call.get('stateful')][:60]
        elif manifest.get('mode') != 'simulation' or manifest.get('mock') is not False or 'stages' not in entry:
            raise ValueError('Compact windows require simulation provenance and staged imagery')
        for row in index:
            code_bytes = _read(root, row['source_file'], 14_000)
            if digest(code_bytes) != row['source_sha256'] or code_bytes.decode('utf-8') != row['gpt_generated_code']:
                raise ValueError(f'Cell source does not match its index: {root.name}/{row["cell"]}')
            feedback = row['feedback'] or {}
            cell = {'cell': row['cell'], 'source_sha256': row['source_sha256'],
                    'gpt_generated_code': row['gpt_generated_code'],
                    'state': feedback.get('state'), 'stdout': _clip(str(feedback.get('stdout','')), 1500),
                    'exception': _clip(str(feedback.get('exception','')), 500),
                    'primitive_calls': feedback.get('primitive_calls', [])[:30]}
            if locked:
                cell['mcp_feedback_available'] = row['feedback'] is not None
            trace['cells'].append(cell)
        if 'stages' in entry:
            if locked:
                actions, native = _window_actions(window, index, calls, locked, trace)
            else:
                actions = dict(enumerate(_indexed_actions(index, calls), start=1))
                observation_log = _read(root, 'episode.jsonl', 10_000_000)
                trace['observation_log_sha256'] = digest(observation_log)
                native = _native_events(observation_log, len(actions))
            selected = _staged_images(root, entry['stages'], trace, actions, native)
            stage_bytes += sum(len(data) for _, data in selected)
            if stage_bytes > 4_000_000:
                raise ValueError('Staged image attachments exceed 4 MB')
        else:
            selected = _legacy_images(root, index)
        for meta, data in selected:
            trace['images'].append({'index': len(images) + 1, **meta})
            images.append((f'image_{len(images)+1:02d}.png', data))
        episodes.append(trace)
    payload = {'schema_version': 1, 'partition': 'train', 'episodes': episodes}
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    if len(raw) > 180_000:
        raise ValueError('Evidence packet exceeds 180 KB')
    return payload, images
