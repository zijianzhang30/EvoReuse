"""Register disjoint developmental and held-out placements before evaluation."""

from contextlib import contextmanager

from EvoReuse.experiments import text_pilot_layouts


@contextmanager
def use_layout(resolve, task, layout):
    if task == "L3-01" and layout != "baseline":
        from cross_task_bottle_layouts import use_layout as select_bottle

        with select_bottle(resolve, task, layout) as selected:
            yield selected
    else:
        with text_pilot_layouts.use_layout(resolve, task, layout) as selected:
            yield selected


def register(task):
    if task == "L2-02":
        layouts = text_pilot_layouts.TEXT_LAYOUTS[task]
        rows = [text_pilot_layouts.fingerprint(task, name) for name in layouts]
        seeds = (317, 318, 319)
    elif task == "L3-01":
        from cross_task_bottle_layouts import LAYOUTS, fingerprint

        rows = [fingerprint(task, name) for name in LAYOUTS]
        seeds = (861, 862, 863)
    else:
        raise ValueError(f"Unregistered task {task}")
    develop = text_pilot_layouts.fingerprint(task, "baseline")
    if len(rows) != 3 or len({row["initial_scene_sha256"] for row in [develop, *rows]}) != 4:
        raise ValueError(f"{task} requires three held-out geometries distinct from development")
    return [
        {**develop, "id": "D00", "scene_role": "development", "seed": 0},
        *[{**row, "id": f"H{index:02d}", "scene_role": "heldout", "seed": seed}
          for index, (row, seed) in enumerate(zip(rows, seeds, strict=True), 1)],
    ]
