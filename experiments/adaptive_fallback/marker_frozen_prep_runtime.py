"""Dispatch one pinned preparation Cell through the original Options handoff gate."""

from hashlib import sha256
import json
import os
import time

from marker_options_runtime import value


def digest(data):
    return sha256(data).hexdigest()


def load_program(study, plan_sha, plan, sources, skill):
    from marker_frozen_prep_generate import parameters, validate_source

    program = study / "program"
    receipt_bytes = (program / "receipt.json").read_bytes()
    receipt_sha = digest(receipt_bytes)
    if receipt_sha != os.environ["EVO_FROZEN_PREP_RECEIPT_SHA"]:
        raise ValueError("Frozen preparation receipt fingerprint mismatch")
    receipt = json.loads(receipt_bytes)
    source = (program / "prepare.py").read_bytes()
    parameter_bytes = (program / "parameters.json").read_bytes()
    pins = {
        "source_sha256": digest(source),
        "parameters_sha256": digest(parameter_bytes),
        "execute_sha256": plan["execute_sha256"],
    }
    if any(receipt.get(key) != value for key, value in pins.items()):
        raise ValueError("Frozen preparation code, parameters, or downstream policy changed")
    inherited = {
        "skill_sha256": skill.sha256,
        "condition_sha256": digest(sources["condition"].encode()),
        "plan_sha256": plan_sha,
    }
    if skill.sha256 != plan["skill_sha256"] or any(
        key in receipt and receipt[key] != value for key, value in inherited.items()
    ):
        raise ValueError("Frozen preparation receipt does not describe this Skill and study")
    settings = parameters(parameter_bytes.decode())
    checked_source = validate_source(source.decode(), settings)
    return {
        "source_sha256": pins["source_sha256"], "parameters_sha256": pins["parameters_sha256"],
        "receipt_sha256": receipt_sha,
        "cell": checked_source + "\nprepare(robo, " + repr(settings) + ")\n",
    }


def public_result(reply):
    result = value(reply)
    if not isinstance(result, dict) or result.get("status") not in ("ready", "recovery_needed"):
        return None
    if not all(isinstance(result.get(key), str) and result[key].strip() for key in ("stage", "reason")):
        return None
    normalized = {"status": result["status"], "stage": result["stage"][:100], "reason": result["reason"][:1000]}
    if isinstance(result.get("evidence"), str) and result["evidence"].strip():
        normalized["evidence"] = result["evidence"][:320]
    return normalized


def public_diagnostic(reply):
    return {key: str(reply[key])[-2600:] for key in ("stdout", "exception", "error", "episode_finished") if key in reply}


def run_frozen_prep(phase, layers, toolkit, backend, deadline, program, ready_name, zero, option, persist):
    phase.update(method="frozen_prep", telemetry=zero)
    host = backend.host
    began = time.perf_counter()
    prep = {
        **{field: program[field] for field in ("source_sha256", "parameters_sha256", "receipt_sha256")},
        "status": "running", "handoff_accepted": False, "handoff_attempted": False,
        "handoff": None, "result": None, "diagnostic": {}, "zero_gpt": True,
        "cell_calls": 0, "start_tick": host.ticks, "start_decisions": host.decisions,
    }

    def finish(status):
        prep["status"] = status
        phase.update(public_status="handoff_accepted" if prep["handoff_accepted"] else "no_handoff",
                     agent_stop=status, handoff=prep["handoff"])
        return prep

    toolkit.phase = "align"
    toolkit.accepted = toolkit.finish = None
    try:
        if time.perf_counter() >= deadline:
            return finish("budget_exhausted")
        if backend.episode_over():
            return finish("episode_finished")
        prep["cell_calls"] = 1
        persist(prep)
        try:
            raw = toolkit.execute_tool("python", {"code": program["cell"]}).result
        except Exception as error:
            prep["diagnostic"] = {"error": f"Cell dispatch raised {type(error).__name__}"}
            return finish("execution_error")
        prep["result"] = public_result(raw)
        prep["diagnostic"] = public_diagnostic(raw)
        if "episode_finished" in raw or backend.episode_over():
            return finish("episode_finished")
        if "error" in raw or "exception" in raw:
            return finish("execution_error")
        if prep["result"] is None:
            return finish("invalid_result")
        if prep["result"]["status"] == "recovery_needed":
            return finish("recovery_needed")
        if time.perf_counter() >= deadline:
            return finish("budget_exhausted")
        evidence = prep["result"].get("evidence") or prep["result"]["reason"][:320]
        prep["handoff_attempted"] = True
        try:
            entry = toolkit.execute_tool(ready_name, {"evidence": evidence}).result
        except Exception as error:
            prep["diagnostic"]["entry_error"] = f"Handoff dispatch raised {type(error).__name__}"
            return finish("entry_invalid")
        prep["handoff_accepted"] = accepted = toolkit.accepted is not None
        prep["handoff"] = toolkit.accepted
        option.update(entry_status="accepted" if accepted else "invalid" if "error" in entry else "refused",
                      entry_tick=host.ticks, entry_decisions=host.decisions, entry_feedback=entry)
        if not accepted:
            prep["diagnostic"]["entry"] = entry
            return finish("entry_invalid" if "error" in entry else "entry_refused")
        layers["handoff_count"] += 1
        return finish("handoff_accepted")
    finally:
        toolkit.phase = toolkit.accepted = toolkit.finish = None
        prep.update(end_tick=host.ticks, end_decisions=host.decisions, wall_s=time.perf_counter() - began)
        persist(prep)
