"""Run one budget-matched adaptive fallback retest per frozen EvoReuse task."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
import sys

from adaptive_switch_entry import PARENT_SHA256, stage


TASKS = {
    "L2-02": {
        "source_study": "evoreuse_cross_l2_02_20261130",
        "source_plan_sha256": "ab342bc2ee5f4d047b2a8bb2976285c7fcffaacff10b962d2d4a3ad6657efda9",
        "receipt_sha256": "cd543514a922453a02871ba38a41f64ce64ea7b2a9f6568ac051e60cc2c5fbad",
        "baseline_archives": ["L2-02_r5_api_v0_personal_7803_20261128a"],
        "gpu": 0,
    },
    "L3-01": {
        "source_study": "evoreuse_cross_l3_01_20261130",
        "source_plan_sha256": "0cf83da3011aa24a588fe921827767af6a22884fabb682e915dcdc7b4d707168",
        "receipt_sha256": "a6457676e615792ecbb1cd6f0b59a6961e6ae3ab4b6902712fdc15fcb438ff4b",
        "baseline_archives": ["L3-01_seed0_sol62_20261120", "L3-01_seed0_sol62_round2", "L3-01_seed0_sol62_round3"],
        "gpu": 1,
    },
}
BUDGET = {"decisions": 60, "seconds": 5400}
POLICY = "frozen_then_online_optional_handback"


def register(study):
    from cross_task_entry import read_bundle
    from cross_task_run import read, save, sha

    tasks = {}
    lean = study.parents[2] / "pyrua_lean"
    for task, settings in TASKS.items():
        parent = study.parent / settings["source_study"]
        old_plan = read(parent / "plan.json")
        if sha(parent / "plan.json") != settings["source_plan_sha256"]:
            raise ValueError(f"Source protocol changed for {task}")
        if (old_plan["model"], old_plan["effort"]) != ("gpt-6.2-sol", "xhigh"):
            raise ValueError(f"Source model setting changed for {task}")
        receipt, _, _ = read_bundle(parent, task, 2, settings["receipt_sha256"], settings["source_plan_sha256"])
        case = next(c for c in old_plan["tasks"][task]["cases"] if c["id"] == "D00")
        for run in settings["baseline_archives"]:
            path = lean / "logs" / "eval" / f"{run}.launch.json"
            archived = read(path)
            keys = ("task", "seed", "motion_decision_limit", "process_budget_s", "native_wall_limit_s",
                    "runtime", "model", "reasoning")
            expected = (task, case["seed"], BUDGET["decisions"], BUDGET["seconds"], 0,
                        "codex", old_plan["model"], old_plan["effort"])
            if tuple(archived.get(key) for key in keys) != expected or archived.get("policy_use_remaining_budget"):
                raise ValueError(f"Baseline settings differ in {run}")
            archive = lean / "runs" / "eval" / run
            poses = read(archive / "scene.json")["household"]["initial_poses"]
            scene = sha256(json.dumps(poses, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
            native = read(archive / "result.json")
            if scene.hexdigest() != case["initial_scene_sha256"] or native.get("evaluation_validity") != "valid":
                raise ValueError(f"No valid matched scene in {run}")
        tasks[task] = {**settings, "version": 2, "frozen_sha256": receipt["sha256"],
                       "cases": [{**case, "id": "R00", "scene_role": "retest"}]}
    entry_sha = stage(study, study.parent / TASKS["L2-02"]["source_study"] / "entrypoint" / "run_pyrualean_r5.py")
    plan = {"schema_version": 1, "policy": POLICY, "cross_task_parent_sha256": PARENT_SHA256,
            "entry_sha256": entry_sha, "model": "gpt-6.2-sol", "effort": "xhigh", "budget": BUDGET,
            "native_wall_limit_s": 0, "recovery_limit": 1, "tasks": tasks}
    output = study / "plan.json"
    if output.exists():
        if read(output) != plan:
            raise ValueError("An existing registered experiment differs")
    else:
        save(output, plan)
    return plan


def run(study, plan):
    from cross_task_run import launch, read, require_proxy, save

    require_proxy()
    path = study / "adaptive_pilot.json"
    if path.exists():
        raise FileExistsError(path)
    pilot = {"state": "running", "policy": POLICY, "study": str(study),
             "active": list(plan["tasks"]), "results": {}, "errors": {}, "offline_model_requests": 0}
    save(path, pilot)
    with ThreadPoolExecutor(max_workers=len(TASKS)) as pool:
        jobs = {
            pool.submit(launch, study, plan, task, settings["cases"][0], settings["version"],
                        settings["receipt_sha256"], "B", settings["gpu"]): task
            for task, settings in plan["tasks"].items()
        }
        for job in as_completed(jobs):
            task = jobs[job]
            try:
                row = job.result()
                layers = read(Path(row["episode_path"]) / "layers.json")
                row["final_online_count"] = layers["final_online_count"]
                row["final_public_status"] = layers["final_public_status"]
                pilot["results"][task] = row
            except Exception as error:
                pilot["errors"][task] = str(error)
            pilot["active"].remove(task)
            save(path, pilot)
    pilot["state"] = "finished_with_errors" if pilot["errors"] else "finished"
    save(path, pilot)
    print(pilot["state"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    study = Path(__file__).resolve().parent
    sys.path.insert(0, str(study.parents[2]))
    with (study / "coordinator.lock").open("a") as handle:
        flock(handle, LOCK_EX | LOCK_NB)
        plan = register(study)
        if args.register_only:
            print(plan["entry_sha256"], flush=True)
        else:
            run(study, plan)
