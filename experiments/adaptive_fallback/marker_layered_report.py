"""Offline evaluation of layered marker episodes using archived native evidence."""

import json
import math
from pathlib import Path


PHASES = ("online", "align", "skill", "recover")
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
MODEL_COST = ("gpt_request_attempts", "gpt_successful_responses", *TOKEN_FIELDS, "model_request_wall_s")
OBSERVED_MODEL_COST = ("codex_otel_observed_attempts", "model_request_wall_s_observed")
EXECUTION_COST = ("first_frame_to_result_s", "session_wall_s")
# Pinned native L2-01 scorer and spec. The registered resets change XY and yaw only.
NATIVE_ROLES = {"body": "left", "cap": "right"}
NATIVE_HELD_MIN_N = 0.05
NATIVE_LIFT_MIN_Z_M = 0.78 + 0.0935 + 0.008


def read(path):
    return json.loads(path.read_text())


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def native_events(path):
    """Keep the phase-boundary samples and first scored extraction transition."""
    with path.open() as source:
        for line in source:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # A partial final line cannot be used as evidence.
                continue
            if event.get("event") == "physics" and type(event.get("tick")) is int:
                details = event.get("evaluation", {}).get("metrics", {})
                if details.get("criteria"):
                    yield event["tick"], details


def native_readiness(details):
    if not details:
        return None
    criteria = details["criteria"]
    assembled = criteria.get("tip_in_cap_cavity")
    objects = details.get("objects", {})
    if type(assembled) is not bool:
        return None
    finger_groups = [objects.get(name, {}).get("fingers", {}).get(arm) for name, arm in NATIVE_ROLES.items()]
    corners = [objects.get(name, {}).get("corners") for name in NATIVE_ROLES]
    if not all(isinstance(group, list) and len(group) == 2 and all(map(number, group)) for group in finger_groups):
        return None
    if not all(isinstance(points, list) and points and all(isinstance(p, list) and len(p) == 3 and number(p[2])
                                                          for p in points) for points in corners):
        return None
    dual_hold = all(min(group) > NATIVE_HELD_MIN_N for group in finger_groups)
    lifted = min(p[2] for points in corners for p in points) > NATIVE_LIFT_MIN_Z_M
    return {"applicable": assembled and dual_hold and lifted, "currently_assembled": assembled,
            "both_native_two_finger_contacts": dual_hold, "currently_lifted": lifted}


def costs(telemetry, *, skill=False):
    values = {key: telemetry.get(key) if number(telemetry.get(key)) else None
              for key in (*MODEL_COST, *OBSERVED_MODEL_COST)}
    zero_calls = values["gpt_request_attempts"] == 0
    token_complete = telemetry.get("usage_complete") is True or zero_calls
    inference_keys = ("gpt_request_attempts", "codex_otel_observed_attempts", "input_tokens", "output_tokens")
    verified_zero = None
    if skill:
        if any(values[k] is not None and values[k] > 0 for k in inference_keys):
            verified_zero = False
        elif zero_calls and values["input_tokens"] == values["output_tokens"] == 0:
            verified_zero = True
    return {**values, "usage_complete": token_complete, "verified_zero_skill_inference": verified_zero,
            "usage_coverage": telemetry.get("usage_coverage"),
            "gpt_attempt_coverage": telemetry.get("gpt_attempt_coverage")}


def archive_report(episode: Path) -> dict:
    assignment = read(episode / "assignment.json")
    layers = read(episode / "layers.json")
    official = read(episode / "result.json")
    metrics = read(episode / "metrics.json")
    raw_phases = layers["phases"]
    boundaries = {phase.get("start_tick") for phase in raw_phases if phase["kind"] == "skill"}
    boundaries.update((phase.get("handoff") or {}).get("tick") for phase in raw_phases
                      if phase["kind"] in ("align", "recover") and phase.get("public_status") == "handoff_accepted")
    native_path = episode / "episode.jsonl"
    readings = {}
    first_removal_tick = None
    saw_final_removal_flag = False
    if native_path.is_file():
        for tick, details in native_events(native_path):
            if tick in boundaries:
                readings[tick] = native_readiness(details)
            stages = details.get("stages", details["criteria"].get("stages", {}))
            removed = stages.get("cap_removed_while_held")
            saw_final_removal_flag |= type(removed) is bool
            if removed is True and first_removal_tick is None:
                first_removal_tick = tick

    phases = []
    first_removal_phase = None
    for index, phase in enumerate(raw_phases):
        start, end = phase.get("start_tick"), phase.get("end_tick")
        contains_removal = all(type(t) is int for t in (start, first_removal_tick, end)) and start < first_removal_tick <= end
        if contains_removal and first_removal_phase is None:
            first_removal_phase = index
        decisions_in, decisions_out = phase.get("start_decisions"), phase.get("end_decisions")
        handoff_tick = (phase.get("handoff") or {}).get("tick")
        phases.append({**{key: phase.get(key) for key in ("kind", "start_tick", "end_tick", "wall_s",
                                                          "start_decisions", "end_decisions", "public_status",
                                                          "agent_stop")},
                       "decisions": decisions_out - decisions_in if all(type(x) is int for x in (decisions_in, decisions_out)) else None,
                       "cost": costs(phase.get("telemetry") or {}, skill=phase["kind"] == "skill"),
                       "public_handoff_tick": handoff_tick,
                       "native_applicability_at_handoff": readings.get(handoff_tick),
                       "native_applicability_at_start": readings.get(start) if phase["kind"] == "skill" else None,
                       "native_first_cap_removal_in_phase": contains_removal if saw_final_removal_flag else None})

    align_phases = [phase for phase in phases if phase["kind"] == "align"]
    skill_indices = [i for i, phase in enumerate(phases) if phase["kind"] == "skill"]
    recover_indices = [i for i, phase in enumerate(phases) if phase["kind"] == "recover"]
    first_skill = phases[skill_indices[0]] if skill_indices else None
    skill_readiness = first_skill["native_applicability_at_start"] if first_skill is not None else None
    first_handoff = next((p for p in align_phases if p["public_status"] == "handoff_accepted"), None)
    readiness = ((first_handoff["native_applicability_at_handoff"] or skill_readiness) if first_handoff is not None else None)
    # A missing sample or incomplete archive remains unknown. A completed align without a handoff failed alignment.
    alignment_success = (readiness["applicable"] if readiness is not None
                         else False if any(p["public_status"] == "no_handoff" for p in align_phases) else None)
    return_indices = [i + 1 for i in recover_indices if phases[i]["public_status"] == "handoff_accepted"
                      and i + 1 < len(phases) and phases[i + 1]["kind"] == "skill"]
    local_success = first_removal_phase in skill_indices
    after_return_success = first_removal_phase in return_indices
    restore_only_success = first_removal_phase in recover_indices
    result = official.get("success")
    overall = {**costs(metrics), **{key: metrics.get(key) for key in EXECUTION_COST},
               "native_episode_wall_s": official.get("wall_time_s")}
    zero_skill = [phases[i]["cost"]["verified_zero_skill_inference"] for i in skill_indices]
    zero_skill_verified = False if False in zero_skill else True if zero_skill and all(v is True for v in zero_skill) else None
    return {
        "episode": episode.name, "assignment": assignment, "mode": assignment["mode"],
        "official_success": result, "termination_reason": official.get("termination_reason"),
        "evaluation_validity": official.get("evaluation_validity"), "overall_cost": overall,
        "native_cap_removed_while_held": first_removal_tick is not None if saw_final_removal_flag else None,
        "native_first_cap_removal_tick": first_removal_tick,
        "native_first_cap_removal_phase": phases[first_removal_phase]["kind"] if first_removal_phase is not None else None,
        "alignment": {"stage_observed": bool(align_phases), "agent_handoff_accepted": first_handoff is not None if align_phases else None,
                      "skill_entered": bool(skill_indices) if align_phases else None,
                      "native_applicable_at_first_handoff": alignment_success, "native_evidence_at_handoff": readiness,
                      "native_evidence_at_skill_entry": skill_readiness},
        "interaction": {"skill_trials": len(skill_indices), "skill_cap_removal": local_success if skill_indices and saw_final_removal_flag else None,
                        "skill_final_success": local_success and result is True if skill_indices and saw_final_removal_flag else None,
                        "skill_zero_inference_verified": zero_skill_verified,
                        "recovery_triggers": layers.get("recovery_count"), "recovery_stages": len(recover_indices),
                        "recovery_handoffs_accepted": sum(phases[i]["public_status"] == "handoff_accepted" for i in recover_indices),
                        "skill_reentries": len(return_indices),
                        "cap_removal_during_recovery": restore_only_success if recover_indices and saw_final_removal_flag else None,
                        "cap_removal_after_reentry": after_return_success if return_indices and saw_final_removal_flag else None,
                        "success_after_reentry": after_return_success and result is True if return_indices and saw_final_removal_flag else None},
        "phases": phases,
    }


def same_robot(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return bool(a) and a.keys() == b.keys() and all(same_robot(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return bool(a) and len(a) == len(b) and all(same_robot(x, y) for x, y in zip(a, b))
    return number(a) and number(b) and abs(a - b) <= 1e-3


def sum_covered(rows, key):
    observed = [row[key] for row in rows if number(row.get(key))]
    complete = [row[key] for row in rows if number(row.get(key)) and (key not in TOKEN_FIELDS or row["usage_complete"])]
    return {"observed_total": sum(observed) if observed else None, "observed_rows": len(observed),
            "complete_rows_total": sum(complete) if complete else None, "complete_rows": len(complete),
            "total_rows": len(rows)}


def outcome(values):
    values = list(values)
    known = sum(type(value) is bool for value in values)
    successes = sum(value is True for value in values)
    return {"successes": successes, "evaluated": known, "observed_attempts": len(values),
            "rate": successes / known if known else None}


def mode_stats(rows):
    overall = [row["overall_cost"] for row in rows]
    align = [row["alignment"]["native_applicable_at_first_handoff"] for row in rows if row["alignment"]["stage_observed"]]
    interaction = [row["interaction"] for row in rows]
    stage_stats = {}
    for kind in PHASES:
        phases = [phase for row in rows for phase in row["phases"] if phase["kind"] == kind]
        if phases:
            stage_stats[kind] = {"phases": len(phases),
                                 "wall_s": sum_covered(phases, "wall_s"),
                                 "model_cost": {key: sum_covered([p["cost"] for p in phases], key)
                                                for key in (*MODEL_COST, *OBSERVED_MODEL_COST)}}
    return {
        "archives": len(rows), "official_success": outcome(row["official_success"] for row in rows),
        "alignment_applicability": outcome(align),
        "local_physical_interaction": outcome(i["skill_cap_removal"] for i in interaction if i["skill_trials"]),
        "successful_skill_reentry": outcome(i["success_after_reentry"] for i in interaction if i["skill_reentries"]),
        "skill_inference_coverage": outcome(i["skill_zero_inference_verified"] for i in interaction if i["skill_trials"]),
        "recovery_stages": sum(i["recovery_stages"] for i in interaction),
        "skill_reentries": sum(i["skill_reentries"] for i in interaction),
        "episodes_with_verified_zero_skill_inference": sum(i["skill_zero_inference_verified"] is True for i in interaction),
        "overall_cost": {key: sum_covered(overall, key) for key in (*MODEL_COST, *OBSERVED_MODEL_COST, *EXECUTION_COST)},
        "stage_cost": stage_stats,
    }


def compare(episodes: list[dict], cases: list[dict]) -> dict:
    """Use matched layouts for contrasts and expose all remaining coverage gaps."""
    pairs = []
    keys = ("official_success", "first_frame_to_result_s", "gpt_request_attempts", "input_tokens", "output_tokens")
    differences = {label: {key: [] for key in keys} for label in ("B_minus_A", "C_minus_B", "C_minus_A")}
    for case in cases:
        layout = case["layout_id"]
        rows = [row for row in episodes if row["assignment"].get("case_id") == layout]
        modes = {row["mode"]: row for row in rows}
        notes = []
        if len(rows) != len(modes):
            notes.append("duplicate_mode_archives")
        if set(modes) != set("ABC"):
            notes.append("missing_or_unregistered_modes")
        stamps = [row["assignment"] for row in rows]
        if any(r.get("scene_sha256") != case.get("initial_scene_sha256") or r.get("case", {}).get("seed") != case["seed"]
               for r in stamps):
            notes.append("scene_or_seed_mismatch")
        for field in ("plan_sha256", "v0_manifest_sha256"):
            if stamps and (not all(r.get(field) for r in stamps) or len({r[field] for r in stamps}) != 1):
                notes.append(f"{field}_mismatch")
        if "B" in modes and "C" in modes:
            skills = [modes[mode]["assignment"].get("skill_sha256") for mode in "BC"]
            if not skills[0] or skills[0] != skills[1]:
                notes.append("skill_sha256_mismatch")
        if stamps and not all(same_robot(stamps[0].get("initial_public_robot"), r.get("initial_public_robot")) for r in stamps):
            notes.append("initial_robot_mismatch_or_missing")
        pairs.append({"layout_id": layout, "seed": case["seed"], "matched": not notes, "notes": notes,
                      "episodes": {mode: row["episode"] for mode, row in modes.items()}})
        if notes:
            continue
        for label, a, b in (("B_minus_A", "B", "A"), ("C_minus_B", "C", "B"), ("C_minus_A", "C", "A")):
            left, right = modes[a], modes[b]
            jointly_successful = left["official_success"] is True and right["official_success"] is True
            for key in keys:
                if key == "official_success":
                    l, r = left[key], right[key]
                    if type(l) is not bool or type(r) is not bool:
                        continue
                else:
                    cost_l, cost_r = left["overall_cost"], right["overall_cost"]
                    l, r = cost_l[key], cost_r[key]
                    if not number(l) or not number(r) or (key in TOKEN_FIELDS and not (cost_l["usage_complete"] and cost_r["usage_complete"])):
                        continue
                differences[label][key].append({"layout_id": layout, "difference": l - r,
                                                "jointly_successful": jointly_successful})
    return {"registered_layouts": len(cases), "matched_layouts": sum(pair["matched"] for pair in pairs),
            "pairs": pairs, "by_mode": {mode: mode_stats([row for row in episodes if row["mode"] == mode]) for mode in "ABC"},
            "paired_differences": differences,
            "definitions": {"A_stage_alignment": "unobserved; baseline has no comparable stage boundary",
                            "native_alignment": "at accepted handoff or exact first Skill start: assembled cavity, two required native grasps, current native lift height",
                            "local_success": "first native cap_removed_while_held in (skill start tick, skill end tick]",
                            "skill_return": "recovery handoff accepted and a subsequent local Skill actually started",
                            "observed_cost": "reported values including partial telemetry; missing values excluded",
                            "complete_cost": "numeric reports with complete token coverage where required",
                            "execution_time": "first frame to archived result; phase wall time includes stage setup and execution"}}
