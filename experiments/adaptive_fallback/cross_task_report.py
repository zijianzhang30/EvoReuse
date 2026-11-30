"""Evaluate frozen EvoReuse and audit fully online native-configuration matches."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from marker_layered_report import costs, number, outcome, same_robot


EXACT_FILES = ("config.toml", "effective_config.json", "robot_profile.toml", "camera_profile.toml",
               "asset_source.lock.json", "workflow_profile.json", "storage_config.json", "initial_layout.json")
SEMANTIC_FILES = ("manifest.json", "task_card.json", "runtime_config.json", "scene.json")
METRICS = ("gpt_request_attempts", "codex_otel_observed_attempts", "input_tokens", "output_tokens",
           "first_frame_to_result_s")
LAUNCH_PROTOCOL = ("task", "seed", "model", "reasoning", "runtime", "process_budget_s", "native_wall_limit_s",
                   "motion_decision_limit", "policy_robot_tool_only", "policy_use_remaining_budget", "sam3_checkpoint",
                   "sam3_python", "benchmark_root", "upstream_source")
PHASE_FIELDS = ("kind", "start_tick", "end_tick", "start_decisions", "end_decisions", "wall_s",
                "public_status", "agent_stop", "recovery_origin")


def read(path):
    return json.loads(path.read_bytes())


def optional(path):
    return read(path) if path.is_file() else {}


def records(path):
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def episode_stamp(episode):
    assignment = optional(episode / "assignment.json")
    if assignment:
        case = assignment["case"]
        return assignment, {
            "mode": assignment["mode"], "layout_id": case["layout_id"], "seed": case["seed"],
            "case_id": case["id"], "scene_sha256": assignment["scene_sha256"],
            "task_id": case["task_id"], "v0_manifest_sha256": assignment.get("v0_manifest_sha256"),
            "plan_sha256": assignment.get("plan_sha256"),
        }
    historical = read(episode / "text_study.json")
    if historical.get("policy") != "no_text" or historical.get("arm") != "A":
        raise ValueError("Historical archive is not a fully online, no-Skill A run")
    return historical, {
        "mode": "A", "layout_id": historical["layout_id"], "seed": historical["seed"],
        "case_id": None, "scene_sha256": historical["scene_sha256"],
        "task_id": historical["task_id"], "v0_manifest_sha256": historical.get("v0_manifest_sha256"),
        "plan_sha256": historical.get("study_sha256"),
    }


def check_case(stamp, case, mode):
    differences = [field for field in ("layout_id", "seed", "task_id") if stamp[field] != case[field]]
    if stamp["scene_sha256"] != case["initial_scene_sha256"]:
        differences.append("scene_sha256")
    if stamp["case_id"] is not None and stamp["case_id"] != case["id"]:
        differences.append("case_id")
    if stamp["mode"] != mode:
        differences.append("mode")
    return differences


def run_cost(metrics, result):
    measured = costs(metrics)
    measured.update({key: metrics.get(key) if number(metrics.get(key)) else None
                     for key in ("first_frame_to_result_s", "session_wall_s")})
    measured["native_episode_wall_s"] = result.get("wall_time_s")
    measured["model_telemetry_source"] = metrics.get("model_telemetry_source")
    return measured


def read_phases(layers):
    phases = []
    for phase in layers.get("phases", ()):
        data = {field: phase.get(field) for field in PHASE_FIELDS}
        before, after = phase.get("start_decisions"), phase.get("end_decisions")
        data["decisions"] = after - before if type(before) is type(after) is int and after >= before else None
        data["cost"] = costs(phase.get("telemetry") or {}, skill=phase["kind"] in ("align", "skill"))
        handoff = phase.get("handoff") or {}
        data["handoff"] = {key: handoff.get(key) for key in ("tick", "decisions", "accepted")} if handoff else None
        phases.append(data)
    return phases


def native_completion(episode, result, phases):
    if result.get("success") is not True:
        return None, None, None
    # Preserve the earliest scored physics transition rather than infer the
    # successful stage from the program's public verifier or final status.
    ticks = {
        row["tick"]
        for key, rows in (
            ("evaluation", records(episode / "episode.jsonl")),
            ("assessment", records(episode / "metrics_events.jsonl")),
        )
        for row in rows
        if type(row.get("tick")) is int and (row.get(key) or {}).get("status") == "succeeded"
    }
    tick, evidence = None, None
    if ticks:
        tick, evidence = min(ticks), "earliest_native_success_sample"
    elif (result.get("termination_reason") == "native_succeeded"
          and type(result.get("completed_steps")) is int
          and (result.get("assessment") or {}).get("status") == "succeeded"):
        tick, evidence = result["completed_steps"], "native_success_terminal_tick"
    phases_at_tick = [index for index, phase in enumerate(phases)
                      if all(type(value) is int for value in (tick, phase["start_tick"], phase["end_tick"]))
                      and phase["start_tick"] < tick <= phase["end_tick"]]
    return tick, evidence, phases_at_tick[0] if len(phases_at_tick) == 1 else None


def evaluate(episode, expected_case, mode):
    episode = Path(episode)
    assignment, stamp = episode_stamp(episode)
    if different := check_case(stamp, expected_case, mode):
        raise ValueError(f"Archive case mismatch at {', '.join(different)}")
    result, metrics = read(episode / "result.json"), read(episode / "metrics.json")
    layers = optional(episode / "layers.json")
    if any(result.get(field) != value for field, value in (("task_id", stamp["task_id"]), ("mode", "simulation"))):
        raise ValueError("Native result does not describe the registered simulated task")
    if mode == "B" and (not layers or not (episode / "prep.json").is_file()):
        raise ValueError("Frozen rollout lacks its phase or preparation archive")
    if layers and layers.get("mode") != mode:
        raise ValueError("Phase archive mode differs from study assignment")
    phases = read_phases(layers)
    valid = (result.get("status") == "finished" and result.get("evaluation_validity") == "valid"
             and result.get("task_evaluated") is True and type(result.get("success")) is bool)
    success = result["success"] if valid else None
    tick, evidence, index = native_completion(episode, result, phases) if valid else (None, None, None)
    completion_kind = phases[index]["kind"] if index is not None else None
    skill_runs = sum(phase["kind"] == "skill" for phase in phases)
    success_during_skill = (completion_kind == "skill" if index is not None else
                            False if valid and (success is False or not skill_runs) else None)
    following_return = (index is not None and index > 0 and phases[index - 1]["kind"] == "recover"
                        and phases[index - 1]["public_status"] == "handoff_accepted")
    hands = [
        {field: row.get(field) for field in ("phase", "accepted", "invalid", "tick", "decisions")}
        for row in records(episode / "handoff_requests.jsonl") if type(row.get("accepted")) is bool
    ]
    option = optional(episode / "option.json")
    return {
        "episode": str(episode), "assignment": assignment, "stamp": stamp, "mode": mode,
        "native_task_success": success, "native_evaluation_validity": result.get("evaluation_validity"),
        "native_result_valid": valid, "native_success_during_skill": success_during_skill,
        "native_success_tick": tick, "native_success_tick_evidence": evidence,
        "native_success_phase": completion_kind,
        "termination_reason": result.get("termination_reason"), "native_decisions": result.get("decisions"),
        "overall_cost": run_cost(metrics, result), "phases": phases, "prep": optional(episode / "prep.json") or None,
        "skill_calls": skill_runs,
        "handoffs": hands, "handoff_count": layers.get("handoff_count", 0),
        "recovery_count": layers.get("recovery_count", 0), "return_count": layers.get("return_count", 0),
        "skill_exits": option.get("events", []),
        "native_success_after_return": following_return if mode == "B" and success_during_skill is True else None,
    }


def launch_record(episode):
    metadata = episode / "launch.json"
    if metadata.is_file():
        return read(metadata)
    for root in episode.parents:
        if root.name == "EvoReuse":
            archive = root / "logs" / "eval" / f"{episode.name}.launch.json"
            return read(archive)
    raise FileNotFoundError("Missing original launcher metadata")


def squeeze_archive_path(raw, episode):
    path = Path(raw)
    if path == episode / "initial" / path.name:
        return str(Path("<episode>") / "initial" / path.name)
    path_parts = path.parts
    if (len(path_parts) >= 5 and path_parts[-5:-2] == ("EvoReuse", "scratch", "eval")
            and path_parts[-2] == episode.name and path.name in ("runtime.toml", "tmp")):
        return f"<episode-scratch>/{path.name}"
    if path_parts[-1:] == ("benchmark",) or path_parts[-2:] in (("benchmark", "kit"), ("benchmark", "warp")):
        parts = list(path_parts)
        index = parts.index("benchmark") - 1
        if index >= 2 and re.fullmatch(r"gpu[0-9]+", parts[index]) and "cache" in parts[index - 2:index]:
            parts[index] = "<gpu>"
            return str(Path(*parts))
    return raw


def normalized(path, episode):
    data = read(path)
    changed = {}

    def paths(tree, field, prefix=""):
        if field in tree and isinstance(tree[field], str):
            raw = tree[field]
            tree[field] = squeeze_archive_path(raw, episode)
            if tree[field] != raw:
                changed[prefix + field] = raw

    if path.name == "manifest.json" and "video_status" in data:
        changed["video_status"] = data.pop("video_status")
    elif path.name == "task_card.json":
        for field in data.get("images", {}):
            paths(data["images"], field, "images.")
    elif path.name == "runtime_config.json":
        for field in ("config_source", "cache_dir"):
            paths(data, field)
    elif path.name == "scene.json":
        storage = data.get("storage") or {}
        paths(storage, "runtime_root", "storage.")
        for field in ("kit_root", "WARP_CACHE_PATH", "tempfile"):
            paths(storage.get("paths") or {}, field, "storage.paths.")
    return data, changed


def match_historical(episode, baseline, expected_case):
    """Check a fresh or archived baseline before combining its cost or score."""
    episode, baseline = Path(episode), Path(baseline)
    _, left = episode_stamp(episode)
    _, right = episode_stamp(baseline)
    issues = [f"evoreuse_case_{field}" for field in check_case(left, expected_case, "B")]
    issues += [f"baseline_case_{field}" for field in check_case(right, expected_case, "A")]
    if not left["v0_manifest_sha256"] or left["v0_manifest_sha256"] != right["v0_manifest_sha256"]:
        issues.append("v0_manifest_sha256")
    results = [read(path / "result.json") for path in (episode, baseline)]
    if any(r.get("evaluation_validity") != "valid" or r.get("task_evaluated") is not True
           or type(r.get("success")) is not bool for r in results):
        issues.append("native_outcome_invalid_or_missing")
    if not results[0].get("evaluation_protocol") or results[0]["evaluation_protocol"] != results[1].get("evaluation_protocol"):
        issues.append("native_evaluation_protocol")
    if not same_robot(results[0].get("initial_robot"), results[1].get("initial_robot")):
        issues.append("initial_robot")
    try:
        launches = [launch_record(path) for path in (episode, baseline)]
        for field in LAUNCH_PROTOCOL:
            if field not in launches[0] or field not in launches[1] or launches[0][field] != launches[1][field]:
                issues.append(f"launch.{field}")
    except (OSError, ValueError) as error:
        issues.append(f"launch_archive: {error}")
        launches = []
    checks = {}
    for name in (*EXACT_FILES, *SEMANTIC_FILES):
        try:
            hashes = [sha256((path / name).read_bytes()).hexdigest() for path in (episode, baseline)]
            check = {"equal": hashes[0] == hashes[1], "evoreuse_sha256": hashes[0], "baseline_sha256": hashes[1]}
            if name in SEMANTIC_FILES:
                left_norm, path_changes = normalized(episode / name, episode)
                right_norm, baseline_changes = normalized(baseline / name, baseline)
                check.update(equal=left_norm == right_norm, normalized_paths={"evoreuse": path_changes, "baseline": baseline_changes})
            checks[name] = check
        except (OSError, ValueError, TypeError) as error:
            checks[name] = {"equal": False, "error": str(error)}
        if not checks[name]["equal"]:
            issues.append(name)
    return {"verified": not issues, "matched": not issues, "issues": sorted(issues), "checks": checks,
            "physical_gpu": [record.get("gpu") for record in launches] if launches else None,
            "baseline": str(baseline)}


def compare(evo, baseline, audit):
    matched = baseline is not None and audit is not None and audit.get("verified") is True
    deltas = dict.fromkeys((*METRICS, "both_success_first_frame_to_result_s"))
    both_success = None
    if matched:
        x, a = evo["overall_cost"], baseline["overall_cost"]
        both_success = evo["native_task_success"] is True and baseline["native_task_success"] is True
        for key in METRICS:
            if (key in ("input_tokens", "output_tokens")
                    and (x.get("usage_complete") is not True or a.get("usage_complete") is not True)):
                continue
            if number(x.get(key)) and number(a.get(key)):
                deltas[key] = x[key] - a[key]
        if both_success:
            deltas["both_success_first_frame_to_result_s"] = deltas["first_frame_to_result_s"]
    return {"matched": matched, "audit": audit, "both_success": both_success, "deltas_evoreuse_minus_baseline": deltas}


def summarize(rows):
    valid = [row for row in rows if row.get("comparison") and row["comparison"]["matched"]]
    return {
        "registered": len(rows), "matched_outcome_pairs": len(valid),
        "evoreuse_native_success": outcome((row.get("evoreuse") or {}).get("native_task_success") for row in rows),
        "baseline_native_success": outcome((row.get("baseline") or {}).get("native_task_success") for row in rows),
        "paired_evoreuse_success": outcome(row["evoreuse"]["native_task_success"] for row in valid),
        "paired_baseline_success": outcome(row["baseline"]["native_task_success"] for row in valid),
        "paired_deltas_evoreuse_minus_baseline": {
            field: aggregate_deltas(valid, field) for field in (*METRICS, "both_success_first_frame_to_result_s")
        },
    }


def aggregate_deltas(rows, field):
    values = [row["comparison"]["deltas_evoreuse_minus_baseline"][field] for row in rows]
    covered = [value for value in values if number(value)]
    return {"pair_count": len(covered), "sum": sum(covered) if covered else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("case", type=Path, help="JSON file for the registered case")
    parser.add_argument("--mode", required=True, choices=("A", "B"))
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    case = read(args.case)
    result = evaluate(args.episode, case, args.mode)
    if args.baseline:
        result["baseline_comparison"] = compare(result, evaluate(args.baseline, case, "A"),
                                                match_historical(args.episode, args.baseline, case))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
