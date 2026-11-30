"""Export an adaptive-switch replay audit without starting or changing a trial."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


POLICY = "frozen_then_online_optional_handback"
V0_MANIFEST_SHA256 = "5e75bdd702f35d15a44f8a1f1c36da9fae741a51f45feddaa499950efd19e7d6"
V0_RUNNER_SHA256 = "6dd8026cb4ad7937b49068ddcefc2faba3c2d4dd8816eecaf17073cdf266bfd5"
ARCHIVES = (
    "config.toml", "effective_config.json", "robot_profile.toml", "camera_profile.toml",
    "asset_source.lock.json", "workflow_profile.json", "storage_config.json", "initial_layout.json",
)
PROFILE_FIELDS = (
    "policy_robot_tool_only", "policy_use_remaining_budget", "runner_sha256", "r5_api_profile",
    "sam3_checkpoint", "sam3_python", "benchmark_root", "upstream_source",
)
COMPARISON_COSTS = (
    "gpt_request_attempts", "codex_otel_observed_attempts", "input_tokens", "output_tokens",
    "first_frame_to_result_s", "session_wall_s",
)


def read(path):
    return json.loads(path.read_bytes())


def optional(path):
    return read(path) if path.is_file() else {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def initial_pose_sha(episode):
    poses = optional(episode / "scene.json").get("household", {}).get("initial_poses")
    if not poses:
        return None
    canonical = json.dumps(poses, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def episode_data(episode, archive_root):
    meta = optional(archive_root / "logs/eval" / f"{episode.name}.launch.json")
    manifest = optional(episode / "manifest.json")
    generation = optional(episode / "generation.json")
    result = optional(episode / "result.json")
    return {
        "path": str(episode),
        "scene_sha256": initial_pose_sha(episode),
        "launch": {key: meta.get(key) for key in (
            "task", "seed", "layout", "gpu", "phase", "model", "reasoning", "runtime",
            "motion_decision_limit", "process_budget_s", "native_wall_limit_s", *PROFILE_FIELDS,
        )},
        "manifest_seed": manifest.get("seed"),
        "native_execution": manifest.get("execution"),
        "native_step_limit": manifest.get("step_limit"),
        "source_sha256": manifest.get("source_sha256"),
        "physical_files_sha256": {name: sha(episode / name) for name in ARCHIVES},
        "generation": {key: generation.get(key) for key in (
            "model_requested", "reasoning_effort", "runtime", "r5_api_profile", "sam3_checkpoint",
            "stop_reason", "shell_commands", "file_changes",
        )},
        "result": result,
        "metrics": optional(episode / "metrics.json"),
    }


def native_valid(row):
    result = row["result"]
    return (result.get("status") == "finished" and result.get("evaluation_validity") == "valid"
            and result.get("task_evaluated") is True and type(result.get("success")) is bool)


def budget_settings(plan, row):
    launch = row["launch"]
    generation = row["generation"]
    decisions = row["result"].get("decisions")
    return {
        "decision_budget": launch["motion_decision_limit"] == plan["budget"]["decisions"],
        "process_wall_budget": launch["process_budget_s"] == plan["budget"]["seconds"],
        "native_wall_limit": launch["native_wall_limit_s"] == plan["native_wall_limit_s"],
        "generation_model": launch["model"] == plan["model"],
        "reasoning_effort": launch["reasoning"] == plan["effort"],
        "online_runtime": launch["runtime"] == "codex",
        # The staged runner's aggregate generation receipt omits the runtime
        # key. The actual launch records Codex separately for each episode.
        "archived_generation_settings": (generation["model_requested"] == plan["model"]
                                         and generation["reasoning_effort"] == plan["effort"]
                                         and generation["runtime"] in (None, "codex")) if row["result"] else None,
        "actual_decisions_within_shared_limit": (type(decisions) is int and 0 <= decisions <= plan["budget"]["decisions"]
                                                 ) if row["result"] else None,
        "remaining_budget_mode_consistent": launch["policy_use_remaining_budget"] in (None, False),
    }


def scene_settings(case, row):
    return {
        "native_task": row["launch"]["task"] == case["task_id"],
        "launch_and_manifest_seed": row["launch"]["seed"] == row["manifest_seed"] == case["seed"],
        "exact_world_poses": row["scene_sha256"] == case["initial_scene_sha256"],
    }


def source_pins(study, task, settings, plan, assignment, current):
    source = study.parent / settings["source_study"]
    candidate = source / "tasks" / task / "candidates" / f'v{settings["version"]}'
    receipt_path = candidate / "receipt.json"
    receipt = optional(receipt_path)
    pins = settings["frozen_sha256"]
    checks = {
        "entrypoint": sha(study / "entrypoint/run_pyrualean_r5.py") == plan["entry_sha256"],
        "registered_parent_runner": sha(source / "entrypoint/run_pyrualean_r5.py") == plan["cross_task_parent_sha256"],
        "source_plan": sha(source / "plan.json") == settings["source_plan_sha256"],
        "receipt": sha(receipt_path) == settings["receipt_sha256"],
        "receipt_sources": receipt.get("sha256") == pins,
        "candidate_files": {name: sha(candidate / name) for name in pins} == pins,
    }
    assignment_exists = bool(assignment)
    checks["episode_assignment"] = (assignment.get("case") == settings["cases"][0]
                                     and assignment.get("plan_sha256") == sha(study / "plan.json")
                                     and assignment.get("frozen_prep_runner_sha256") == plan["entry_sha256"]
                                     and assignment.get("frozen_prep_receipt_sha256") == settings["receipt_sha256"]
                                     and assignment.get("source_plan_sha256") == settings["source_plan_sha256"]
                                     and assignment.get("frozen_prep_source_sha256") == pins["prepare.py"]
                                     and assignment.get("frozen_prep_parameters_sha256") == pins["parameters.json"]
                                     and assignment.get("execute_sha256") == pins["execute.py"]
                                     and assignment.get("version") == settings["version"]
                                     and assignment.get("v0_manifest_sha256") == V0_MANIFEST_SHA256) if assignment_exists else None
    checks["actual_launcher_entrypoint"] = (current["launch"]["runner_sha256"] == plan["entry_sha256"]
                                            and current["launch"]["gpu"] == settings["gpu"]
                                            ) if current["launch"]["runner_sha256"] else None
    return {"all_verified": all(value is True for value in checks.values()), "checks": checks,
            "receipt_sha256": settings["receipt_sha256"], "frozen_source_sha256": pins}


def historical_comparison(plan, case, current, archive):
    launch_checks = {"retest": budget_settings(plan, current), "historical": budget_settings(plan, archive)}
    scene_checks = {"retest": scene_settings(case, current), "historical": scene_settings(case, archive)}
    current_result, archive_result = current["result"], archive["result"]
    result_checks = {
        "exact_initial_robot": bool(current_result.get("initial_robot"))
        and current_result["initial_robot"] == archive_result.get("initial_robot"),
        "same_native_evaluation_protocol": bool(current_result.get("evaluation_protocol"))
        and current_result["evaluation_protocol"] == archive_result.get("evaluation_protocol"),
        "same_native_execution_and_stop_parameters": bool(current["native_execution"])
        and current["native_execution"] == archive["native_execution"]
        and current["native_step_limit"] == archive["native_step_limit"],
    }
    physical_files = {}
    for name in ARCHIVES:
        left, right = current["physical_files_sha256"][name], archive["physical_files_sha256"][name]
        physical_files[name] = ("same" if left is not None and left == right else
                                "both_absent" if left is None and right is None else "different_or_missing")
    physical_config_match = all(value == "same" or key == "initial_layout.json" and value == "both_absent"
                                for key, value in physical_files.items())
    backend = (current["source_sha256"], archive["source_sha256"])
    source_diffs = ([name for name in sorted(set(backend[0]) | set(backend[1]))
                     if backend[0].get(name) != backend[1].get(name)] if all(backend) else None)
    setup_match = all(value for groups in (launch_checks, scene_checks) for group in groups.values()
                      for value in group.values()) and all(result_checks.values()) and physical_config_match
    live_profile = {**current["launch"], "r5_api_profile": current["generation"]["r5_api_profile"]}
    ref_profile = {**archive["launch"], "r5_api_profile": archive["generation"]["r5_api_profile"]}
    # The retest launcher hashes the policy overlay. An original V0 baseline records its own underlying runner.
    live_profile["runner_sha256"] = V0_RUNNER_SHA256
    profile_gaps = {key: {"retest": live_profile[key], "historical": ref_profile[key]} for key in PROFILE_FIELDS
                    if live_profile[key] is None or ref_profile[key] != live_profile[key]}
    comparable = setup_match and native_valid(current) and native_valid(archive)
    return {
        "scene_budget_and_physical_config_match": setup_match,
        "both_native_results_valid": native_valid(current) and native_valid(archive),
        "budget_matched_historical_comparison": comparable,
        "strict_online_and_native_source_parity": comparable and source_diffs == [] and not profile_gaps,
        "launch_budget_checks": launch_checks,
        "scene_checks": scene_checks,
        "native_result_checks": result_checks,
        "physical_archive_file_checks": physical_files,
        "native_source_differences": source_diffs,
        "online_profile_differences_or_missing_evidence": profile_gaps,
    }


def native_summary(row, run_cost):
    result = row["result"]
    progress = ((result.get("assessment") or {}).get("metrics") or {}).get("criteria") or {}
    return {"valid": native_valid(row), "success": result.get("success") if native_valid(row) else None,
            "termination_reason": result.get("termination_reason"), "decisions": result.get("decisions"),
            "evaluation_protocol": result.get("evaluation_protocol"), "launch_budget": row["launch"],
            "scene_sha256": row["scene_sha256"], "generation": row["generation"],
            "independent_terminal_criteria": {k: v for k, v in progress.items()
                                              if type(v) in (int, float, bool) and math.isfinite(v)},
            "cost": run_cost(row["metrics"], result)}


def cost_deltas(current, historical, parity):
    """Use comparable scalars only, and keep observed and exact request counts distinct."""
    current_cost, historical_cost = current["cost"], historical["cost"]
    if not parity["budget_matched_historical_comparison"]:
        return dict.fromkeys(COMPARISON_COSTS)
    complete_tokens = current_cost.get("usage_complete") is True and historical_cost.get("usage_complete") is True
    differences = {}
    for key in COMPARISON_COSTS:
        left, right = current_cost.get(key), historical_cost.get(key)
        both = all(type(value) in (int, float) and math.isfinite(value) for value in (left, right))
        comparable = both and (key not in ("input_tokens", "output_tokens") or complete_tokens)
        differences[key] = left - right if comparable else None
    return differences


def switching_summary(verified):
    phases = verified["phases"]
    recover_offers = [offer for offer in verified["handoffs"] if offer["phase"] == "recover"]
    first_success = verified["native_success_phase"]
    return {
        "phase_sequence": [phase["kind"] for phase in phases],
        "initial_frozen_skill_entered": len(phases) > 1 and phases[0]["kind"] == "align" and phases[1]["kind"] == "skill",
        "skill_executions": verified["skill_calls"],
        "online_takeovers": sum(phase["kind"] in ("recover", "online") for phase in phases),
        "handback_offers": len(recover_offers),
        "handback_accepted": sum(offer["accepted"] is True for offer in recover_offers),
        "handback_rejected": sum(offer["accepted"] is False for offer in recover_offers),
        "resumed_frozen_skill": sum(a["kind"] == "recover" and a["public_status"] == "handoff_accepted" and b["kind"] == "skill"
                                    for a, b in zip(phases, phases[1:])),
        "native_success_while_online": (first_success in ("recover", "online") if first_success is not None
                                        else False if verified["native_task_success"] is False else None),
        "native_success_during_frozen_skill": verified["native_success_during_skill"],
    }


def export(study):
    sys.path[:0] = [str(study), str(Path(__file__).resolve().parent / "cross-task-study")]
    from cross_task_report import evaluate, run_cost

    plan = read(study / "plan.json")
    pilot = read(study / "adaptive_pilot.json")
    if plan["policy"] != POLICY or pilot["policy"] != POLICY:
        raise ValueError("Unexpected adaptive-switch policy archive")
    project = study.parents[1]
    lean = study.parents[2] / "pyrua_lean"
    results = {}
    for task, settings in plan["tasks"].items():
        case, = settings["cases"]
        row = pilot["results"].get(task, {})
        resume = optional(study / f"resume_{task}.json")
        if resume.get("result"):
            if row and row["episode_path"] != resume["result"]["episode_path"]:
                raise ValueError(f"Two distinct starts were recorded for {task}")
            row = resume["result"]
        episode = Path(row["episode_path"]) if row else study / "episodes" / f"{task}_evo_cross_20261130_r00_v2_B"
        current = episode_data(episode, project)
        assignment = optional(episode / "assignment.json")
        layers = optional(episode / "layers.json")
        status = (resume.get("state") if resume else "finished" if row else
                  "running" if task in pilot["active"] else "error")
        verified = evaluate(episode, case, "B") if current["result"] and current["metrics"] and assignment and layers else None
        if verified:
            verified.update(final_public_status=layers.get("final_public_status"),
                            final_online_count=layers.get("final_online_count"))
        summarized = native_summary(current, run_cost)
        baselines = []
        for name in settings["baseline_archives"]:
            archive = episode_data(lean / "runs/eval" / name, lean)
            summary = native_summary(archive, run_cost)
            parity = historical_comparison(plan, case, current, archive)
            baselines.append({"archive": name, **summary, "parity": parity,
                              "retest_minus_historical": cost_deltas(summarized, summary, parity)})
        new_generation = list(study.glob(f"tasks/{task}/generation/**/extraction_cost.json"))
        v0_path = lean / "versions/pyrualean-r5-api-v0/src/run_pyrualean_r5.py"
        results[task] = {
            "current_episode": str(episode), "status": status, "registered_case": case,
            "source_integrity": source_pins(study, task, settings, plan, assignment, current),
            "underlying_v0_runner_sha256": sha(v0_path), "current": summarized,
            "verified_native_result_and_handoffs": verified, "historical_pyrua_lean": baselines,
            "switching": switching_summary(verified) if verified else None,
            "original_coordinator_error": pilot["errors"].get(task), "resume_error": resume.get("error"),
            "new_offline_generation_ledger_files": [str(path) for path in new_generation],
        }
    valid = [row for row in results.values() if row["current"]["valid"]]
    effective_state = ("finished" if len(valid) == len(results) else
                       "running" if any(row["status"] == "running" for row in results.values()) else "incomplete")
    return {"schema_version": 1, "policy": POLICY, "study": str(study), "plan_sha256": sha(study / "plan.json"),
            "pilot_state": pilot["state"], "effective_state": effective_state, "registered_plan": plan, "tasks": results,
            "native_successes": sum(row["current"]["success"] for row in valid), "valid_retests": len(valid),
            "offline_model_requests": pilot["offline_model_requests"],
            "offline_zero_confirmed_by_empty_generation_ledgers": all(
                not row["new_offline_generation_ledger_files"] for row in results.values()),
            "comparison_scope": "Registered historical budget and physical configuration comparison. "
                                "Strict parity requires matching online profile metadata and native source hashes."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.study.resolve()), ensure_ascii=False, indent=2, allow_nan=False))
