"""Register L2-01 scaling-study layouts through the benchmark's reset hook."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from unittest.mock import patch


TASK_ID = 'L2-01'
DEVELOPMENT_LAYOUTS = ('baseline', 'l2_01_p01')
BASE_RUNTIME_SHA256 = '0cb24c0c22527f4d516cdbda5e14ad53731af8f2774c1019f0232a0f3ac8f792'
SUPPORT_CENTER_WORLD_M = (0.12335897255463212, 1.1239380739288918, 0.88)
EXPERIMENT_VARIANTS = {
    'l2_01_scale_h01': (-12, (-0.016, 0.008, 0)),
    'l2_01_scale_h02': (8, (-0.008, -0.015, 0)),
    'l2_01_scale_h03': (-6, (0.017, 0.012, 0)),
    'l2_01_scale_h04': (13, (0.012, 0.016, 0)),
    'l2_01_scale_h05': (-16, (-0.018, -0.012, 0)),
}
HELDOUT_LAYOUTS = tuple(EXPERIMENT_VARIANTS)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def _heldout_record(native, layout_id):
    if native.scenes()[TASK_ID]['runtime_sha256'] != BASE_RUNTIME_SHA256:
        raise ValueError('L2-01 scaling layouts require the registered native scene asset')
    yaw, xyz = EXPERIMENT_VARIANTS[layout_id]
    record = {
        'schema_version': 1,
        'name': layout_id,
        'task_id': TASK_ID,
        'base_runtime_sha256': BASE_RUNTIME_SHA256,
        'operations': [{
            'roots': ['/World/L2/marker', '/World/L2/support_box'],
            'pivot_world_m': SUPPORT_CENTER_WORLD_M,
            'yaw_deg': yaw,
            'translation_world_m': xyz,
        }],
    }
    return {**record, 'sha256': _digest(record)}


@contextmanager
def use_layout(resolve, layout_id):
    """Yield a resolver for a fixed L2-01 layout while leaving native reset in control."""
    if layout_id not in (*DEVELOPMENT_LAYOUTS, *HELDOUT_LAYOUTS):
        raise ValueError(f'Unknown L2-01 scaling layout {layout_id!r}')
    if layout_id == 'baseline':
        yield resolve
        return

    def check_task(task, options):
        if task != TASK_ID or options.get('config_path') is not None:
            raise ValueError('Scaling-study layouts require the default L2-01 task config')

    if layout_id == 'l2_01_p01':
        def resolve_p01(task, **kwargs):
            check_task(task, kwargs)
            spec, config = resolve('L2-01_v3', **kwargs)
            if config.raw['task'].get('variant_id') != 'L2-01_v3':
                raise ValueError('The benchmark resolver did not select the native L2-01_v3 layout')
            return spec, config

        yield resolve_p01
        return

    from robot_tasks import initial_layout as native

    record = _heldout_record(native, layout_id)
    original_layout = native.layout

    def select_layout(task):
        if task.get('initial_layout') != layout_id:
            return original_layout(task)
        if (task['id'] != TASK_ID or task.get('scene_delivery') != 'video_20261015'
                or task.get('scene_variant') is not None or task.get('variant_id') is not None):
            raise ValueError('A scaling-study layout requires the native L2-01 scene delivery')
        return record

    def resolve_heldout(task, **kwargs):
        check_task(task, kwargs)
        spec, config = resolve(task, **kwargs)
        original_task = config.raw['task']
        if original_task.get('initial_layout') is not None:
            raise ValueError('The scaling-study layout requires an unperturbed native reset')
        selection = {**original_task, 'initial_layout': layout_id}
        select_layout(selection)
        return spec, replace(config, raw={**config.raw, 'task': selection})

    with patch.object(native, 'layout', select_layout):
        yield resolve_heldout


def fingerprint(layout_id):
    """Compute the exact initial-pose identity using the evaluation host's native overlay."""
    from robot_tasks import initial_layout as native
    from robot_tasks.registry import resolve_task

    with use_layout(resolve_task, layout_id) as resolve:
        _, config = resolve(TASK_ID, depth=True)
        task = config.raw['task']
        record = native.layout(task)
        scene = native.scene_record(task)
        poses = {name: row['pose'] for name, row in scene['tracked'].items()}
        return {
            'layout_id': layout_id,
            'task_id': TASK_ID,
            'native_experiment_id': config.experiment_id,
            'initial_scene_sha256': _digest(poses),
            'layout_record_sha256': record['sha256'] if record else None,
            'base_runtime_sha256': native.scenes()[task.get('scene_variant', TASK_ID)]['runtime_sha256'],
        }
