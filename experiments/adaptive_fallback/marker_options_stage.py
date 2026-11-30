"""Stage an auditable Options overlay from the previous explicit handoff runner."""

from hashlib import sha256
from pathlib import Path


PRIOR_ENTRY_SHA256 = "4b65950a8609cc0acf037b45fc2caa8a4c6e1ccac1c6ab4c3c3a9f4b13f19b41"


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Prior entry does not match the pinned adaptation point: {old[:80]}")
    return source.replace(old, new, 1)


def stage(study, prior_entry):
    raw = prior_entry.read_bytes()
    if sha256(raw).hexdigest() != PRIOR_ENTRY_SHA256:
        raise ValueError("Prior explicit handoff runner fingerprint mismatch")
    source = raw.decode()
    replacements = (
        (
            "    from marker_layered_layout import use_layout",
            """    from marker_options_layout import use_layout
    from marker_options_runtime import candidate_sources, check_parent, load_fixture, negative_probe, replay_align, run_option""",
        ),
        ('case=next(c for c in plan["cases"] if c["layout_id"]==os.environ["EVO_LAYERED_LAYOUT"])',
         'case=next(c for c in plan["cases"] if c["id"]==os.environ["EVO_LAYERED_LAYOUT"])'),
        (
            "    skill=None\n",
            """    skill=None
    evolved=None
    candidate=os.environ.get("EVO_OPTIONS_CANDIDATE")
    development=os.environ.get("EVO_OPTIONS_FIXTURE_SHA") is not None
    fixture=load_fixture(case,study) if development else None
    if (mode=="C") != bool(candidate) or (development and mode=="A"):
        raise ValueError("Invalid registered options assignment")
""",
        ),
        (
            '        ready_cell=validate_source("condition",sources["condition"])+"\\ncondition(robo, {})\\n"',
            """        check_parent(sources, plan["execute_sha256"])
        if evolved is None and mode=="C":
            evolved=candidate_sources(study, candidate, plan["execute_sha256"])
        entry=(evolved or sources)["condition"]
        ready_cell=validate_source("condition",entry)+"\\ncondition(robo, {})\\n"
""".rstrip(),
        ),
        (
            '''                record={"phase":self.phase,"accepted":accepted,"evidence":evidence,
                        "condition_public_value":reply.get("value"),''',
            '''                diagnostic=str(reply.get("stdout") or reply.get("error") or reply.get("exception") or "")[-360:]
                invalid=any(k in reply for k in ("error","exception","episode_finished")) or reply.get("value") not in ("True","False")
                record={"phase":self.phase,"accepted":accepted,"evidence":evidence,"invalid":invalid,
                        "diagnostic":diagnostic,"condition_public_value":reply.get("value"),''',
        ),
        (
            '''                return ArmResult({"accepted":accepted,"reason":"Condition passed." if accepted else
                    "Public applicability condition failed; recheck the observed grasps and poses."})''',
            '''                response={"accepted":accepted,"reason":"Condition passed." if accepted else
                    "Public applicability condition failed; recheck the observed grasps and poses."}
                if invalid:
                    response["error"]="Invalid public entry result"
                if diagnostic:
                    response["diagnostic"]=diagnostic
                return ArmResult(response)''',
        ),
        (
            '''"mode":mode,"case":case,"case_id":case["layout_id"],
              "plan_sha256":plan_sha,"scene_sha256":scene,"skill_sha256":skill.sha256 if skill else None,''',
            '''"mode":mode,"case":case,"case_id":case["id"],
              "plan_sha256":plan_sha,"scene_sha256":scene,"skill_sha256":skill.sha256 if skill else None,
              "option_id":candidate or "original","execute_sha256":plan["execute_sha256"],
              "fixture_sha256":case.get("fixture_sha256"),"recovery_policy_sha256":plan["recovery_policy_sha256"],''',
        ),
        (
            '''        path=args.output/"layers.json"
        write(path,data)''',
            '''        path=args.output/"layers.json"
        option={"fixture_matched":None,"entry_status":"none","exit_status":"none","events":[]}
        write(path,data)''',
        ),
        (
            '''                raw=execute_skill(toolkit,sources,skill.arguments,{}).result
                status=skill_status(raw)
                phase.update(telemetry=ZERO,public_status=status)
                public={k:str(raw[k])[-2600:] for k in ("value","stdout","exception","error","episode_finished") if k in raw}''',
            '''                began=time.perf_counter()
                raw,status,outcome=run_option(toolkit,sources,evolved,skill.arguments)
                phase.update(telemetry=ZERO,public_status=status)
                public={k:str(raw[k])[-2600:] for k in ("value","stdout","exception","error","episode_finished") if k in raw}
                event={"exit_status":outcome,"skill_start_tick":phase["start_tick"],"skill_end_tick":host.ticks,
                       "skill_start_decisions":phase["start_decisions"],"skill_end_decisions":host.decisions,
                       "option_wall_s":time.perf_counter()-began,"diagnostic":public}
                option["events"].append(event)
                if len(option["events"])==1:
                    option.update(event)''',
        ),
        (
            '''        final="no_handoff"
        if online("align") and not backend.episode_over() and time.perf_counter()<deadline:''',
            '''        final="no_handoff"
        if development:
            accepted=run_phase("align",lambda phase: replay_align(phase,data,toolkit,deadline,fixture,READY["name"],ZERO,option,
                lambda: negative_probe(toolkit,sources,evolved)))
        else:
            accepted=online("align")
            handoff=data["phases"][0].get("handoff")
            if handoff:
                option.update(entry_status="accepted",entry_tick=handoff["tick"],entry_decisions=handoff["decisions"])
        if accepted and not backend.episode_over() and time.perf_counter()<deadline:''',
        ),
        (
            '            if (mode=="C" and final in ACCEPTED_FAILURES and not backend.episode_over()',
            '            if (not development and mode in ("B","C") and final in ACCEPTED_FAILURES and not backend.episode_over()',
        ),
        (
            '''        data["final_public_status"]=final
        write(path,data)''',
            '''        data["final_public_status"]=final
        write(args.output/"option.json",option)
        write(path,data)''',
        ),
    )
    for old, new in replacements:
        source = replace(source, old, new)
    compile(source, "<marker options overlay>", "exec")
    path = study / "entrypoint" / "run_pyrualean_r5.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != source:
        raise ValueError("Staged Options overlay changed")
    if not path.exists():
        path.write_text(source)
    return sha256(path.read_bytes()).hexdigest()
