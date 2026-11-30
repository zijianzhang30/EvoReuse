"""Run evolved initiation and termination around the byte-pinned parent policy."""

import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from textwrap import indent
import time


EXIT_STATUS = {"verified": "verified", "recover": "verification_failed", "stop": "declined_recovery"}
PARENT_PI_SHA256 = "6e3036072771a9cc53d56e6129b8be7f0c5dd5534e917accb028f25638cf815c"


def digest(data):
    return sha256(data).hexdigest()


def check_parent(sources, expected_sha256):
    if expected_sha256 != PARENT_PI_SHA256 or digest(sources["execute"].encode()) != expected_sha256:
        raise ValueError("Frozen marker policy hash mismatch")


def candidate_sources(study, option_id, pi_hash):
    from EvoReuse.runtime.skill_cell import validate_source

    if not option_id or not option_id.replace("_", "").isalnum():
        raise ValueError("Unregistered option identifier")
    path = study / "candidates" / option_id
    receipt_bytes = (path / "receipt.json").read_bytes()
    if digest(receipt_bytes) != os.environ["EVO_OPTIONS_CANDIDATE_SHA"]:
        raise ValueError("Frozen option receipt fingerprint mismatch")
    receipt = json.loads(receipt_bytes)
    if receipt["option_id"] != option_id or receipt["execute_sha256"] != pi_hash:
        raise ValueError("Option is incompatible with the fixed policy")
    result = {}
    for stage in ("condition", "verify"):
        raw = (path / f"{stage}.py").read_bytes()
        if digest(raw) != receipt["source_sha256"][stage]:
            raise ValueError(f"Frozen candidate source changed at {stage}")
        result[stage] = validate_source(stage, raw.decode())
    return result


def option_cell(parent, evolved):
    from EvoReuse.runtime.skill_cell import validate_source

    functions = [
        validate_source("condition", evolved["condition"]),
        validate_source("execute", parent["execute"]),
        validate_source("verify", parent["verify"]).replace("def verify(", "def baseline_verify(", 1),
        validate_source("verify", evolved["verify"]),
    ]
    phases = """
arguments = {}
if condition(robo, arguments) is not True:
    return {'option_exit': 'not_applicable'}
before = verify(robo, arguments, {'phase': 'before'})
controller_result = execute(robo, arguments)
baseline_verified = baseline_verify(robo, arguments, controller_result) is True
outcome = verify(robo, arguments, {'phase': 'after', 'before': before, 'controller_result': controller_result,
                                 'baseline_verified': baseline_verified})
if isinstance(outcome, str) and outcome in ('verified', 'recover', 'stop'):
    return {'option_exit': outcome}
return {'option_exit': 'invalid_contract'}
"""
    return "def evoreuse_option(robo):\n" + indent("\n\n".join(functions) + "\n" + phases, "    ") + "\nevoreuse_option(robo)\n"


def value(reply):
    if any(name in reply for name in ("error", "exception", "episode_finished")):
        return None
    try:
        return ast.literal_eval(reply.get("value", "None"))
    except (ValueError, TypeError, SyntaxError):
        return None


def run_option(toolkit, parent, evolved, schema):
    from EvoReuse.runtime.skill_cell import execute_skill, skill_status

    if evolved is None:
        raw = execute_skill(toolkit, parent, schema, {}).result
        status = skill_status(raw)
        exit_status = "verified" if status == "verified" else "recover" if status == "verification_failed" else status
        return raw, status, exit_status
    raw = toolkit.execute_tool("python", {"code": option_cell(parent, evolved)}).result
    parsed = value(raw)
    exit_status = parsed.get("option_exit") if isinstance(parsed, dict) else None
    if exit_status == "not_applicable":
        return raw, "not_applicable", exit_status
    if exit_status in EXIT_STATUS:
        return raw, EXIT_STATUS[exit_status], exit_status
    return raw, "execution_error", exit_status or "invalid"


def negative_probe(toolkit, parent, evolved):
    from EvoReuse.runtime.skill_cell import validate_source

    observer = validate_source("verify", (evolved or parent)["verify"])
    if evolved is None:
        parsed = value(toolkit.execute_tool("python", {"code": observer + "\nverify(robo, {}, None)\n"}).result)
        return "verified" if parsed is True else "recover" if parsed is False else "invalid"
    body = """
before = verify(robo, {}, {'phase': 'before'})
return verify(robo, {}, {'phase': 'after', 'before': before, 'controller_result': None,
                         'baseline_verified': False})
"""
    code = "def observe_unchanged(robo):\n" + indent(observer + "\n" + body, "    ") + "\nobserve_unchanged(robo)\n"
    parsed = value(toolkit.execute_tool("python", {"code": code}).result)
    return parsed if isinstance(parsed, str) and parsed in EXIT_STATUS else "invalid"


def load_fixture(case, study):
    path = study / "fixtures" / f"{case['id']}.json"
    raw = path.read_bytes()
    expected = os.environ["EVO_OPTIONS_FIXTURE_SHA"]
    if digest(raw) != expected or case["fixture_sha256"] != expected:
        raise ValueError("Public setup replay fingerprint mismatch")
    fixture = json.loads(raw)
    if fixture["id"] != case["id"] or fixture["seed"] != case["seed"]:
        raise ValueError("Public setup replay identity mismatch")
    return fixture


def replay_align(phase, data, toolkit, deadline, fixture, ready_name, zero, option, probe):
    from marker_layered_local_entry import replay_expression

    phase["telemetry"] = zero
    toolkit.phase = "align"
    toolkit.accepted = toolkit.finish = None
    option["fixture_matched"] = False
    option["fixture_observations"] = []

    def cell(code):
        return toolkit.execute_tool("python", {"code": code}).result

    def finish(reason):
        option["fixture_reason"] = reason
        phase.update(public_status="no_handoff", agent_stop=reason)
        return False

    try:
        tick = fixture["start_tick"]
        if value(cell("dict(tick=robo.state().step, decisions=robo.state().decisions)")) != {"tick": tick, "decisions": 0}:
            return finish("fixture_initial_mismatch")
        for index, action in enumerate(fixture["actions"], 1):
            if time.perf_counter() >= deadline:
                return finish("fixture_deadline")
            expr = replay_expression(action)
            reply = cell(f"dict(before=robo.state().step, status={expr}.status, "
                         "after=robo.state().step, decisions=robo.state().decisions)")
            expected = {"before": tick, "after": tick + action["env_steps"], "status": action["status"], "decisions": index}
            observed = value(reply)
            option["fixture_observations"].append({"decision": index, "expected": expected, "observed": observed})
            if observed != expected:
                return finish("fixture_action_mismatch")
            tick = expected["after"]
        if tick != fixture["handoff_tick"] or len(fixture["actions"]) != fixture["handoff_decisions"]:
            return finish("fixture_boundary_mismatch")
        option.update(fixture_matched=True, entry_tick=tick, entry_decisions=fixture["handoff_decisions"])
        option["negative_exit_probe"] = probe()
        result = toolkit.execute_tool(ready_name, {"evidence": "Public setup replay completed; evaluate the live option entry gate."}).result
        option["entry_status"] = "accepted" if toolkit.accepted else "invalid" if "error" in result else "refused"
        option["entry_feedback"] = result
        if not toolkit.accepted:
            return finish("option_entry_refused")
        phase.update(public_status="handoff_accepted", handoff=toolkit.accepted, agent_stop="public_fixture_replay")
        data["handoff_count"] += 1
        return True
    finally:
        toolkit.phase = toolkit.accepted = toolkit.finish = None
