"""Deterministic native resets for the text Skill study."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from unittest.mock import patch


_L2_GROUPS = {
    "L2-01": (
        "0cb24c0c22527f4d516cdbda5e14ad53731af8f2774c1019f0232a0f3ac8f792",
        ("/World/L2/marker", "/World/L2/support_box"),
        (0.12335897255463212, 1.1239380739288918, 0.88),
        ((-7, (-0.006, 0.004, 0.0)), (9, (0.007, -0.004, 0.0)), (13, (-0.004, -0.006, 0.0))),
    ),
    "L2-02": (
        "8ab152a7e835b1cf02a77f39cc06da85621681eb4fc91c63000bf2af6ff6bbd8",
        tuple(f"/World/L2/{name}" for name in ("lower_book", "middle_book", "upper_book", "support_box")),
        (0.1328965877845687, 1.1564355765282295, 0.9591423302364748),
        ((-6, (0.0, 0.004, 0.0)), (7, (-0.005, 0.0, 0.0)), (-10, (0.004, -0.005, 0.0))),
    ),
}
_HAT_VARIANTS = (1, 3, 5)
_STACK_OFFSETS_M = (-0.04, 0.025, 0.055)
# These tasks have one reviewed variant each. Three experiments vary sessions
# and seeds on that same variant; do not present them as three layouts.
_NATIVE_VARIANT_REPEATS = ("L2-06", "L3-01", "L3-02", "L3-04")
_DISTINCT = ("L1-03", "L2-01", "L2-02", "L3-03")


def _layout_id(task, suffix):
    return task.lower().replace("-", "_") + "_text_" + suffix


TEXT_LAYOUTS = {
    **{task: tuple(_layout_id(task, f"h{i:02}") for i in range(1, 4)) for task in _DISTINCT},
    **{task: (_layout_id(task, "variant01"),) * 3 for task in _NATIVE_VARIANT_REPEATS},
}
TASKS = tuple(sorted(TEXT_LAYOUTS))


def _digest(value):
    normalized = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(normalized.encode()).hexdigest()


def _l2_reset_record(native, task_id, layout_id, index):
    asset_hash, roots, pivot, variants = _L2_GROUPS[task_id]
    if native.scenes()[task_id]["runtime_sha256"] != asset_hash:
        raise ValueError(f"{task_id} text-study placement requires its reviewed native asset")
    yaw, shift = variants[index]
    record = {
        "schema_version": 1,
        "name": layout_id,
        "task_id": task_id,
        "base_runtime_sha256": asset_hash,
        "operations": [{"roots": list(roots), "pivot_world_m": pivot,
                        "yaw_deg": yaw, "translation_world_m": shift}],
    }
    return {**record, "sha256": _digest(record)}


@contextmanager
def use_layout(resolve, task_id, layout_id):
    """Select existing reset hooks and preserve the task's scorer and controls."""
    if task_id not in TEXT_LAYOUTS or layout_id not in (*TEXT_LAYOUTS[task_id], "baseline"):
        raise ValueError(f"Unknown text study layout {layout_id!r} for {task_id}")
    if layout_id == "baseline":
        yield resolve
        return

    index = TEXT_LAYOUTS[task_id].index(layout_id)
    if task_id in _L2_GROUPS:
        from robot_tasks import initial_layout as native

        record = _l2_reset_record(native, task_id, layout_id, index)
        original_layout = native.layout

        def select_layout(task):
            if task.get("initial_layout") != layout_id:
                return original_layout(task)
            if (task["id"] != task_id or task.get("scene_delivery") != "video_20261015"
                    or task.get("variant_id") is not None or task.get("scene_variant") is not None):
                raise ValueError(f"{task_id} placement requires its default delivered scene")
            return record

    def resolve_layout(task, **kwargs):
        if task != task_id or kwargs.get("config_path") is not None:
            raise ValueError(f"{layout_id} requires the maintained {task_id} task configuration")
        native_id = task_id + "_v3" if task_id in (*_NATIVE_VARIANT_REPEATS, "L1-03") else task_id
        spec, config = resolve(native_id, **kwargs)
        settings = config.raw["task"]
        if settings["id"] != task_id or settings.get("scene_delivery") != "video_20261015":
            raise ValueError(f"{layout_id} did not resolve to the expected benchmark task")
        if task_id in _NATIVE_VARIANT_REPEATS:
            return spec, config
        if task_id == "L1-03":
            if settings.get("initial_placement_profile") != "l1_xy_random_p03_20261018":
                raise ValueError("The hat task requires its registered p03 reset profile")
            selection = {"initial_placement_variant": _HAT_VARIANTS[index]}
        elif task_id == "L3-03":
            if settings.get("scene_variant") is not None:
                raise ValueError("Book stack offsets require the original aligned stack")
            selection = {"stacked_book_offset_x_m": _STACK_OFFSETS_M[index]}
        else:
            if settings.get("initial_layout") is not None:
                raise ValueError(f"{task_id} already selected a different reset")
            selection = {"initial_layout": layout_id}
            select_layout({**settings, **selection})
        return spec, replace(config, raw={**config.raw, "task": {**settings, **selection}})

    if task_id in _L2_GROUPS:
        with patch.object(native, "layout", select_layout):
            yield resolve_layout
    else:
        yield resolve_layout


def fingerprint(task_id, layout_id):
    """Return the exact pose hash emitted as household.initial_poses at reset."""
    from robot_tasks import initial_layout as native
    from robot_tasks.registry import resolve_task
    from robot_tasks.tasks.bench.arm_selection import resolve_bench_spec

    with use_layout(resolve_task, task_id, layout_id) as resolve:
        _, config = resolve(task_id, depth=True)
        task = config.raw["task"]
        scene = native.scene_record(task)
        if task_id == "L2-06":
            # JellyScene records the task spec's soft article position, not
            # the delivered scene's rigid-tracked record (which is empty).
            design = resolve_bench_spec(task, config.robot).design
            poses = {article.name: article.initial for article in design.articles}
        else:
            poses = {name: row["pose"] for name, row in scene["tracked"].items()}
        placement = native.layout(task)
        placement_sha = placement["sha256"] if placement else None
        if "initial_placement_perturbation" in scene:
            placement_sha = _digest(scene["initial_placement_perturbation"])
        if "stacked_book_initial_shift" in scene:
            placement_sha = _digest(scene["stacked_book_initial_shift"])
        if layout_id == "baseline":
            kind = "native_baseline"
            repeats = 3
        elif task_id in _NATIVE_VARIANT_REPEATS:
            kind = "native_variant_repeated"
            repeats = 3
        else:
            kind = "perturbation"
            repeats = 1
        return {
            "layout_id": layout_id,
            "task_id": task_id,
            "native_experiment_id": config.experiment_id,
            "initial_scene_sha256": _digest(poses),
            "layout_record_sha256": placement_sha,
            "base_runtime_sha256": native.scenes()[task.get("scene_variant", task_id)]["runtime_sha256"],
            "layout_kind": kind,
            "pairs_per_geometry": repeats,
        }
