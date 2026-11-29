"""Register a project-owned L2-01 placement through PhysLadder's native reset hook."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch


LAYOUT_ID = 'l2_01_holdout_a'
LAYOUT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/marker_holdout_a.json'
TASK_ID = 'L2-01'


def _read_layout(native):
    source = LAYOUT_CONFIG.read_bytes()
    record = json.loads(source)
    if (record['schema_version'] != 1 or record['name'] != LAYOUT_ID or record['task_id'] != TASK_ID
            or record['base_runtime_sha256'] != native.scenes()[TASK_ID]['runtime_sha256']):
        raise ValueError('Held-out marker placement disagrees with the native asset or layout registration')
    return {**record, 'sha256': sha256(source).hexdigest()}


@contextmanager
def use_marker_holdout(resolve, layout_id):
    """Yield the native resolver with one reset-only layout installed for this process."""
    if layout_id != LAYOUT_ID:
        raise ValueError('Unknown project-owned L2-01 layout')
    from robot_tasks import initial_layout as native

    record = _read_layout(native)
    original_layout = native.layout

    def select_layout(task):
        if task.get('initial_layout') != LAYOUT_ID:
            return original_layout(task)
        if (task['id'] != TASK_ID or task.get('scene_delivery') != 'video_20261015'
                or task.get('scene_variant') is not None):
            raise ValueError('Held-out marker placement requires the original L2-01 scene delivery')
        return record

    def resolve_holdout(task, **kwargs):
        if task != TASK_ID or kwargs.get('config_path') is not None:
            raise ValueError('Held-out marker placement requires the default L2-01 task config')
        spec, config = resolve(task, **kwargs)
        baseline = config.raw['task']
        if baseline.get('variant_id') is not None or baseline.get('initial_layout') is not None:
            raise ValueError('Expected the unperturbed native L2-01 config')
        task_config = {**baseline, 'initial_layout': LAYOUT_ID}
        select_layout(task_config)
        return spec, replace(config, raw={**config.raw, 'task': task_config})

    with patch.object(native, 'layout', select_layout):
        yield resolve_holdout


def fingerprint():
    """Calculate the exact native initial-pose fingerprint without starting Isaac Sim."""
    from robot_tasks import initial_layout
    from robot_tasks.registry import resolve_task

    with use_marker_holdout(resolve_task, LAYOUT_ID) as resolve:
        _, config = resolve(TASK_ID, depth=True)
        task = config.raw['task']
        record = initial_layout.layout(task)
        selected = initial_layout.scene_record(task)
        poses = {name: row['pose'] for name, row in selected['tracked'].items()}
        digest = sha256(json.dumps(poses, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode())
    return {'layout_id': LAYOUT_ID, 'task_id': TASK_ID, 'initial_scene_sha256': digest.hexdigest(),
            'layout_record_sha256': record['sha256'], 'base_runtime_sha256': record['base_runtime_sha256']}


if __name__ == '__main__':
    print(json.dumps(fingerprint(), indent=2))
