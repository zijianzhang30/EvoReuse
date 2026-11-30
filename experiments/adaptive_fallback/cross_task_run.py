"""Run the finite development gate and the pinned three-layout evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def require_proxy():
    route = os.environ.get("HTTPS_PROXY", "")
    if not route.startswith("http://127.0.0.1:"):
        raise ValueError("Use the existing local authenticated model route")
    return route


def launch(study, plan, task, case, version, receipt_sha, mode, gpu):
    from EvoReuse.experiments.launch import V0_LAUNCHER_SHA256, _account_profile
    from cross_task_report import evaluate

    project, shared = study.parents[1:3]
    lean = shared / "pyrua_lean"
    v0 = lean / "versions/pyrualean-r5-api-v0"
    launcher = v0 / "run_episode.sh"
    entry = study / "entrypoint"
    if sha(launcher) != V0_LAUNCHER_SHA256 or sha(entry / "run_pyrualean_r5.py") != plan["entry_sha256"]:
        raise ValueError("Frozen V0 launcher or task overlay changed")
    trial = f"evo_cross_20261130_{case['id'].lower()}_v{version}_{mode}"
    episode = study / "episodes" / f"{task}_{trial}"
    if episode.exists():
        raise FileExistsError(episode)
    rejected = {"OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN", "OPENAI_BASE_URL",
                "OPENAI_IDENTITY_TOKEN_FILE", "OPENAI_IDENTITY_CLIENT_ID", "CODEX_HOME",
                "CODEX_AUTO_COMPACT_TOKEN_LIMIT"}
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PYRUALEAN_", "EVO_")) and key not in rejected}
    env.update(
        EVO_CROSS_TASK=task, EVO_CROSS_VERSION=str(version), EVO_LAYERED_STUDY=str(study),
        EVO_LAYERED_PLAN_SHA=sha(study / "plan.json"), EVO_LAYERED_LAYOUT=case["id"],
        EVO_LAYERED_MODE=mode, EVO_LAYERED_EPISODE=str(episode), EVO_V0_ROOT=str(v0),
        EVO_FROZEN_PREP_RECEIPT_SHA=receipt_sha, PYRUALEAN_JOB_ROOT=str(project),
        PYRUALEAN_R5_SOURCE_DIR=str(entry), PYRUALEAN_RUNTIME="codex", PYRUALEAN_MODEL=plan["model"],
        PYRUALEAN_REASONING=plan["effort"], PYRUALEAN_ROBOT_TOOL_ONLY="1", PYRUALEAN_SEED=str(case["seed"]),
        PYRUALEAN_MAX_DECISIONS=str(plan["budget"]["decisions"]), PYRUALEAN_PROXY_URL=require_proxy(),
        PYRUALEAN_CODEX_HOME=str(_account_profile(lean / "private/codex-personal-v0")),
        PYRUALEAN_CODEX_BIN=str(lean / "deps/codex-0.171.0/node_modules/.bin/codex"),
        PYRUALEAN_SAM3_PYTHON=str(shared / "pyrualean-baseline/envs/policy/bin/python"),
        PYRUALEAN_SAM3_CHECKPOINT=str(shared / "pyrualean-baseline/checkpoints/sam3.pt"),
    )
    log = study / "logs" / f"{task}_{trial}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(task, case["id"], f"v{version}", mode, f"GPU {gpu}", flush=True)
    with log.open("xb") as stream:
        rc = subprocess.run(["bash", str(launcher), task, trial, str(gpu)], cwd=shared, env=env,
                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT).returncode
    required = ["assignment.json", "layers.json", "result.json", "metrics.json"]
    if mode == "B":
        required += ["prep.json", "option.json"]
    missing = [name for name in required if not (episode / name).is_file()]
    if rc or missing:
        raise RuntimeError(f"{trial} archive incomplete, rc={rc}, missing={missing}, launcher-log={log}")
    report = evaluate(episode, case, mode)
    if report["assignment"]["frozen_prep_receipt_sha256"] != receipt_sha:
        raise ValueError(f"{trial} did not use the pinned receipt")
    report.update(gpu=gpu, episode_path=str(episode), archive_source="current_rollout")
    save(episode / "cross_task_report.json", report)
    print(task, case["id"], f"v{version}", mode, "native", report["native_task_success"], flush=True)
    return report


def dev_passed(row):
    return (row["native_evaluation_validity"] == "valid" and row["native_task_success"] is True
            and row["native_success_during_skill"] is True and row["prep"]["handoff_accepted"] is True
            and row["overall_cost"]["gpt_request_attempts"] == 0 and row["recovery_count"] == 0)


def feedback(task, row):
    from marker_distill_generate import primitive_ledger

    actions = primitive_ledger(Path(row["episode_path"]))
    return {"task_id": task, "candidate_version": 1, "scene_role": "development",
            "public": {"prep": {k: row["prep"].get(k) for k in ("status", "result", "diagnostic")},
                       "phases": [{k: p.get(k) for k in ("kind", "public_status", "agent_stop")}
                                  for p in row["phases"]],
                       "skill_feedback": [{"exit_status": x.get("exit_status"), "diagnostic": x.get("diagnostic")}
                                          for x in row.get("skill_exits", ())],
                       "last_public_action_results": [action for _, action in actions[-12:]]},
            "independent_reward": {"success": row["native_task_success"], "gate_passed": False}}


def develop(study, plan, gpu, *, resume=False):
    from cross_task_generate import generate

    task = plan["task"]
    task_dir = study / "tasks" / task
    path = task_dir / "memory.json"
    parent = plan["tasks"][task]
    dev, *_ = parent["cases"]
    if resume:
        memory = read(path)
        failed_revision = task_dir / "generation" / "v2"
        if (memory.get("state") != "development_error" or memory.get("current_version") != 2
                or [row["version"] for row in memory["versions"]] != [1]
                or not (failed_revision / "validation_error.json").is_file()
                or read(failed_revision / "extraction_cost.json").get("returncode") != 0
                or list((study / "episodes").glob("*_d00_v2_B"))):
            raise ValueError("Resume requires the unexecuted second candidate's archived static source rejection")
        note = read(task_dir / "revision_feedback.json")
        memory["recovered_source_validation_error"] = memory.pop("archive_error")
        memory["state"] = "developing"
        first = 2
    else:
        if path.exists():
            raise FileExistsError(path)
        memory = {"task_id": task, "state": "developing", "architecture_sha256": plan["marker_parent_sha256"],
                  "history_scope": "registered successful public Cells and reviewed prior Skill material",
                  "versions": [], "chosen_version": None, "training_updates": 0}
        note = None
        first = 1
    try:
        for version in range(first, plan["max_development_versions"] + 1):
            memory.update(stage="offline_generation", current_version=version)
            save(path, memory)
            receipt = generate(study, task, version, note)
            receipt_sha = sha(task_dir / "candidates" / f"v{version}" / "receipt.json")
            event = {"version": version, "candidate_receipt_sha256": receipt_sha,
                     "acquisition_kind": receipt["acquisition_kind"], "strategy": receipt["strategy"],
                     "references": receipt["references"], "offline_cost": receipt["generation_cost"]}
            memory["versions"].append(event)
            memory["stage"] = "development_rollout"
            save(path, memory)
            result = launch(study, plan, task, dev, version, receipt_sha, "B", gpu)
            passed = dev_passed(result)
            event.update(development_result=result, autonomous_native_gate_passed=passed)
            if passed:
                frozen = {"task": task, "version": version, "candidate_receipt_sha256": receipt_sha,
                          "plan_sha256": sha(study / "plan.json"), "gate_episode": result["episode_path"],
                          "source_sha256": receipt["sha256"], "acquisition_kind": receipt["acquisition_kind"]}
                save(task_dir / "frozen.json", frozen)
                memory.update(state="development_passed", chosen_version=version, stage="awaiting_holdouts")
                return True
            if result["native_evaluation_validity"] != "valid":
                memory.update(state="development_invalid", stage="stopped")
                return False
            if version < plan["max_development_versions"]:
                note = feedback(task, result)
                save(task_dir / "revision_feedback.json", note)
        memory.update(state="development_gate_failed", stage="stopped")
        return False
    except Exception as error:
        memory.update(state="development_error", stage="stopped", archive_error=str(error))
        raise
    finally:
        save(path, memory)


def heldout(study, plan):
    from cross_task_baseline import find_history
    from cross_task_report import compare, match_historical, summarize

    task = plan["task"]
    task_dir = study / "tasks" / task
    approval = read(task_dir / "frozen.json")
    if approval["plan_sha256"] != sha(study / "plan.json"):
        raise ValueError("Approved development version differs from the heldout assignment")
    cohort_path = study / "heldout.json"
    if cohort_path.exists():
        raise FileExistsError(cohort_path)
    cases = [case for case in plan["tasks"][task]["cases"] if case["scene_role"] == "heldout"]
    cohort = {"task_id": task, "state": "heldout", "frozen": approval, "cases": cases,
              "budget": plan["budget"], "model": plan["model"], "effort": plan["effort"], "rows": {}, "errors": []}
    save(cohort_path, cohort)

    def run(arms):
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {}
            for mode, case, gpu in arms:
                pending[pool.submit(launch, study, plan, task, case, approval["version"],
                                    approval["candidate_receipt_sha256"], mode, gpu)] = (mode, case["id"])
                time.sleep(2)
            for job in as_completed(pending):
                mode, case_id = pending[job]
                row = cohort["rows"].setdefault(case_id, {})
                try:
                    row[mode] = job.result()
                except Exception as error:
                    cohort["errors"].append({"mode": mode, "case_id": case_id, "error": str(error)})
                save(cohort_path, cohort)

    assignments = list(zip(cases, plan["heldout_gpu_slots"], strict=True))
    run([("B", case, gpu) for case, gpu in assignments])
    to_run = []
    for case, gpu in assignments:
        row = cohort["rows"][case["id"]]
        if "B" not in row or row["B"]["native_evaluation_validity"] != "valid":
            continue
        history = find_history(study.parents[1], {**plan, "comparison_episodes": {
            task: {case["id"]: row["B"]["episode_path"]},
        }}, case)
        row["history_discovery"] = history
        if (prior := history.get("reused")) is not None:
            comparison = match_historical(Path(row["B"]["episode_path"]), Path(prior["episode"]), case)
            if comparison.get("matched") is True:
                row["A"] = prior
                row["match"] = comparison
                continue
            row["historical_match_attempt"] = comparison
        to_run.append(("A", case, gpu))
    cohort["state"] = "baseline_for_missing_pairs"
    save(cohort_path, cohort)
    run(to_run)
    for case in cases:
        row = cohort["rows"][case["id"]]
        if "match" not in row and {"A", "B"} <= row.keys():
            row["match"] = match_historical(Path(row["B"]["episode_path"]), Path(row["A"]["episode_path"]), case)
    pairs = [{"case": case, "evoreuse": row.get("B"), "baseline": row.get("A"),
              "comparison": compare(row["B"], row.get("A"), row.get("match")) if "B" in row else None}
             for case in cases if (row := cohort["rows"].get(case["id"])) is not None]
    cohort["summary"] = summarize(pairs)
    cohort["pairs"] = pairs
    cohort["state"] = "finished" if not cohort["errors"] else "finished_with_archive_errors"
    save(cohort_path, cohort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--phase", choices=("develop", "resume-development", "heldout"), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    study = args.study.resolve()
    require_proxy()
    plan = read(study / "plan.json")
    with (study / "driver.lock").open("a") as handle:
        flock(handle, LOCK_EX | LOCK_NB)
        if args.phase in ("develop", "resume-development"):
            develop(study, plan, args.gpu, resume=args.phase == "resume-development")
        else:
            heldout(study, plan)


if __name__ == "__main__":
    main()
