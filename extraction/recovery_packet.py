"""Prepare public evidence from four fixed L2-01 diagnostic archives."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from .marker_packet import _cell_windows, _jsonl, _native_decisions


MAX_TEXT_BYTES = 30_000
MAX_IMAGE_BYTES = 4_000_000
STUDY_SHA = '23ce737b3a057d9f7c59e742c9dfcbd6ae0ee39b24fa3da51f5e061d04b4dc2c'
SCENES = {
    'h01': '4932506b4e2a5e063b6c4762d45653e3112dda5b0ad78225dde0328b967d7e84',
    'h02': '15a0840b9f4ef2d98c3ea8428081dde652a924c400f3d81a8d2cd3ab7a47ec01',
}
SOURCES = (
    ('h01r1', 'motion_planning', False, (18, 19, 20, 24, 50, 58), ('overview', 18)),
    ('h01r2', 'motion_planning', True, (10, 11, 12, 13, 14, 15), None),
    ('h02r1', 'grasp_stability', False, (8, 9, 14, 15, 16), ('left_wrist', 15)),
    ('h02r2', 'grasp_stability', True, (8, 9, 10, 14, 16, 17), ('left_wrist', 16)),
)
ARTIFACTS = ('calls.jsonl', 'episode.jsonl', 'metrics_events.jsonl', 'evoreuse.json', 'task_card.json', 'result.json')


def _read(archive, name):
    path = archive / name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(archive):
        raise ValueError(f'{archive.name}: source file is missing or outside the archive: {name}')
    return path.read_bytes()


def _public_role_map(card, reset):
    measured = card['facts']['Initial measured state']['tcp']
    native = reset['observation']['robot']
    roles = {}
    for public, pose in measured.items():
        expected = pose['xyz'] + pose['quat_wxyz']
        matches = [arm for arm, state in native.items()
                   if all(abs(a - b) <= 1e-4 for a, b in zip(expected, state['tcp_pose_world_wxyz'], strict=True))]
        if len(matches) != 1:
            raise ValueError('Cannot match public and native robot arm names by their measured reset poses')
        roles[public] = matches[0]
    if set(roles) != {'left', 'right'} or set(roles.values()) != {'left', 'right'}:
        raise ValueError('Expected a one-to-one mapping of public and native arms')
    return roles


def _public_state(outcome, roles):
    measured = outcome['observation']['robot']
    return {public: {'tcp_xyz_quat_wxyz': [round(v, 5) for v in measured[native]['tcp_pose_world_wxyz']],
                     'gripper_width_m': round(measured[native]['gripper_width_m'], 5)}
            for public, native in roles.items()}


def _png(archive, episode_id, frame, outcomes, artifacts):
    from PIL import Image

    camera, step = frame
    outcome = outcomes[step - 1]
    index, = [row for row in outcome['observation']['rgb'] if row['camera'] == camera]
    source = f'frames/{camera}/{step:06d}.ppm'
    if outcome['step'] != step or index['path'] != source:
        raise ValueError(f'{archive.name}: inconsistent public image provenance for step {step}')
    raw = _read(archive, source)
    if len(raw) > 5_000_000 or not raw.startswith(b'P6\n'):
        raise ValueError(f'{archive.name}: invalid RGB archive image')
    with Image.open(BytesIO(raw)) as image:
        if image.mode != 'RGB' or image.size != (index['width'], index['height']):
            raise ValueError(f'{archive.name}: public RGB image metadata differs')
        image.thumbnail((704, 704), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format='PNG', optimize=True)
    contents = buffer.getvalue()
    artifacts[source] = sha256(raw).hexdigest()
    meta = {'file': f'{episode_id}_{camera}_{step:06d}.png', 'sha256': sha256(contents).hexdigest(),
            'episode_id': episode_id, 'camera': camera, 'decision': step, 'source_file': source}
    return meta, contents


def _excerpt(code):
    if len(code) <= 480:
        return code
    lines = code.splitlines()
    selected = []
    for ix, line in enumerate(lines):
        if any(token in line for token in ('robo.', '.reached', '.status', 'break', 'for ', 'if ')):
            window = range(max(0, ix - 1), min(len(lines), ix + 2))
            selected.extend(i for i in window if i not in selected)
    numbered = '\n'.join(f'{ln + 1}: {lines[ln]}' for ln in sorted(selected))
    return f'{numbered[:470]}\n[...]' if len(numbered) > 470 else numbered or f'{code[:470]}\n[...]'


def _episode(root, case, focus, success, selected_steps, frame):
    episode_id = f'L2-01_mscale_eval_{case}_try1_D'
    archive = root / episode_id
    if archive.is_symlink() or not archive.is_dir() or archive.resolve().parent != root:
        raise ValueError(f'Missing immutable source archive {episode_id}')
    raw = {name: _read(archive, name) for name in ARTIFACTS}
    artifacts = {name: sha256(data).hexdigest() for name, data in raw.items()}
    result, meta, card = (json.loads(raw[name]) for name in ('result.json', 'evoreuse.json', 'task_card.json'))
    scene_hash = SCENES[case[:3]]
    if (meta['scene_sha256'] != scene_hash or meta['study_sha256'] != STUDY_SHA or meta['case_id'] != case
            or meta['arm'] != 'D' or result['evaluation_validity'] != 'valid' or result['success'] is not success):
        raise ValueError(f'{episode_id}: does not match the fixed diagnostic source')

    episode, ledger = (_jsonl(raw[name]) for name in ('episode.jsonl', 'calls.jsonl'))
    reset, = [row for row in episode if row['event'] == 'reset']
    roles = _public_role_map(card, reset)
    windows, timing_sha = _cell_windows(archive)
    if timing_sha != artifacts['metrics_events.jsonl']:
        raise ValueError(f'{episode_id}: Cell timeline changed during reading')
    outcomes = _native_decisions(episode, ledger, result, windows)
    chosen = set(selected_steps)
    actions = []
    cells = []
    for _, _, cell in windows:
        selected = [op for op in cell['primitive_calls'] if op['decision'] in chosen]
        if not selected:
            continue
        cells.append({'cell': cell['cell'], 'source_sha256': cell['source_sha256'],
                      'excerpt': _excerpt(cell['gpt_generated_code'])})
        for op in selected:
            actions.append({**op, 'cell': cell['cell'],
                            'current_public_state': _public_state(outcomes[op['decision'] - 1], roles)})
    if tuple(row['decision'] for row in actions) != selected_steps:
        raise ValueError(f'{episode_id}: selected steps do not match one-to-one Python/primitive timing')

    image = _png(archive, episode_id, frame, outcomes, artifacts) if frame else None
    return {'episode_id': episode_id, 'diagnostic_focus': focus, 'outcome': 'success' if success else 'failure',
            'scene_sha256': scene_hash, 'public_to_native_arm': roles,
            'offline_result_reason': result['assessment']['reason'], 'artifacts': artifacts,
            'primitive_window': actions, 'cells': cells, 'frames': [image[0]] if image else []}, image


def prepare(archive_root, output):
    archive_root = archive_root.resolve()
    if (archive_root / 'eval').is_dir():
        archive_root = (archive_root / 'eval').resolve()
    episodes, images = [], []
    for fields in SOURCES:
        episode, image = _episode(archive_root, *fields)
        episodes.append(episode)
        if image:
            images.append(image)
    packet = {'schema_version': 1, 'partition': 'development', 'task_id': 'L2-01',
              'scope': ('Four prior formal archives are now diagnostic development evidence only. '
                        'Raw episode bytes and their prior scores are unchanged. Images and controller diagnostics '
                        'use archived native labels; Python arguments and measured states in this packet use public roles. '
                        'The final task result is offline context, and action targets are observations of prior commands. '
                        'Derive any new actions from live public observations and robot feedback.'),
              'episodes': episodes, 'images': [meta for meta, _ in images]}
    data = json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    if len(data) > MAX_TEXT_BYTES or sum(len(contents) for _, contents in images) > MAX_IMAGE_BYTES:
        raise ValueError('Recovery development evidence exceeds its text or image budget')
    output.mkdir(parents=True, exist_ok=False)
    for meta, contents in images:
        (output / meta['file']).write_bytes(contents)
    (output / 'source_packet.json').write_bytes(data)
    return len(episodes), len(images), len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    episodes, images, size = prepare(args.archive_root, args.output)
    print(f'Prepared {episodes} diagnostic episodes and {images} public images ({size} text bytes)')


if __name__ == '__main__':
    main()
