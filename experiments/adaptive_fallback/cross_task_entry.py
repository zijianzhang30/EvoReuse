"""Adapt the pinned marker runner to task-specific frozen public programs."""

import ast
from hashlib import sha256


PARENT_SHA256 = "6135de1ef4c8af57b66f906e1539378a76a9c627a7b5547e63e32fb432e3021a"
SKILL_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}


def digest(raw):
    return sha256(raw).hexdigest()


def read_bundle(study, task, version, receipt_sha, plan_sha):
    from cross_task_generate import load_candidate

    bundle = load_candidate(study, task, version, plan_sha, receipt_sha)
    receipt = bundle["receipt"]
    frozen = {"source_sha256": receipt["sha256"]["prepare.py"],
              "parameters_sha256": receipt["sha256"]["parameters.json"],
              "receipt_sha256": receipt_sha, "cell": bundle["cell"]}
    return receipt, frozen, bundle["sources"]


def stage(study, parent_path):
    from marker_options_stage import replace

    original = parent_path.read_bytes()
    if digest(original) != PARENT_SHA256:
        raise ValueError("Frozen marker architecture changed")
    source = original.decode()
    replacements = (
        ('"""Stage Agent and one pinned Skill over the unchanged R5 V0 host."""',
         '"""Use the frozen EvoReuse architecture with one pinned task adaptation."""'),
        ('"ready_for_marker_skill"', '"ready_for_local_skill"'),
        ("Offer to transfer control to the fixed marker-uncap Skill after checking both grasps in public observations.",
         "Offer to transfer control to the fixed local Skill after checking its applicability in public observations."),
        ("Brief observable evidence for both grasps and visibility", "Brief observable evidence for the Skill entry condition"),
        ("Supply brief public grasp and visibility evidence.", "Supply brief public evidence for Skill applicability."),
        ("Public applicability condition failed; recheck the observed grasps and poses.",
         "Public applicability condition failed; examine current task geometry and the Skill entry requirements."),
        ("    from marker_options_layout import use_layout", "    from cross_task_layouts import use_layout"),
        ("    from marker_frozen_prep_runtime import load_program, run_frozen_prep",
         "    from marker_frozen_prep_runtime import run_frozen_prep\n    from cross_task_entry import read_bundle, SKILL_ARGUMENTS"),
        ("    from marker_options_runtime import candidate_sources, check_parent, load_fixture, negative_probe, replay_align, run_option",
         "    from marker_options_runtime import run_option"),
        ("""    case=next(c for c in plan["cases"] if c["id"]==os.environ["EVO_LAYERED_LAYOUT"])
    mode=os.environ["EVO_LAYERED_MODE"]
    if mode not in ("A","B","C"):
        raise ValueError("Unregistered mode")
    skill=None
    evolved=None
    candidate=os.environ.get("EVO_OPTIONS_CANDIDATE")
    development=os.environ.get("EVO_OPTIONS_FIXTURE_SHA") is not None
    fixture=load_fixture(case,study) if development else None
    if (mode!="B" or candidate or development or case.get("scene_role")!="heldout"
            or plan["recovery_limit"]!=1 or plan["recovery_policy_sha256"]!="2bc282ef22b5835ca473fd0a698374a7543d77949d803d58a15fa5132f1c1fa3"):
        raise ValueError("Invalid frozen-preparation holdout assignment")
    if mode!="A":
        snapshot=load_snapshot(Path(plan["skill_snapshot"]))
        if snapshot.sha256!=plan["skill_snapshot_sha256"]:
            raise ValueError("Pinned Skill snapshot was changed")
        skill=snapshot.get("marker_uncap")
        sources={phase:skill.read(f"{phase}.py") for phase in ("condition","execute","verify")}
        check_parent(sources, plan["execute_sha256"])
        if evolved is None and mode=="C":
            evolved=candidate_sources(study, candidate, plan["execute_sha256"])
        entry=(evolved or sources)["condition"]
        ready_cell=validate_source("condition",entry)+"\\ncondition(robo, {})\\n"
    frozen_prep=load_program(study,plan_sha,plan,sources,skill)""",
         '''    task=os.environ["EVO_CROSS_TASK"]
    settings=plan["tasks"][task]
    case=next(c for c in settings["cases"] if c["id"]==os.environ["EVO_LAYERED_LAYOUT"])
    mode=os.environ["EVO_LAYERED_MODE"]
    if (mode not in ("A","B") or case["scene_role"] not in ("development","heldout") or plan["recovery_limit"]!=1
            or (mode=="A" and case["scene_role"]!="heldout")
            or plan["marker_parent_sha256"] != "''' + PARENT_SHA256 + '''"):
        raise ValueError("Invalid cross-task assignment")
    version=int(os.environ["EVO_CROSS_VERSION"])
    receipt_sha=os.environ["EVO_FROZEN_PREP_RECEIPT_SHA"]
    if case["scene_role"]=="heldout":
        frozen=json.loads((study/"tasks"/task/"frozen.json").read_bytes())
        if (frozen["version"], frozen["candidate_receipt_sha256"], frozen["plan_sha256"])!=(version,receipt_sha,plan_sha):
            raise ValueError("The holdout assignment does not use the development-approved version")
    receipt,frozen_prep,sources=read_bundle(study,task,version,receipt_sha,plan_sha)
    ready_cell=validate_source("condition",sources["condition"])+"\\ncondition(robo, {})\\n"'''),
        ('args.task!="L2-01"', 'args.task!=task'),
        ('"plan_sha256":plan_sha,"scene_sha256":scene,"skill_sha256":skill.sha256 if skill else None,\n'
         '              "option_id":candidate or "original","execute_sha256":plan["execute_sha256"],\n'
         '              "fixture_sha256":case.get("fixture_sha256"),"recovery_policy_sha256":plan["recovery_policy_sha256"],',
         '"plan_sha256":plan_sha,"scene_sha256":scene,"skill_sha256":receipt_sha,\n'
         '              "version":version,"execute_sha256":receipt["sha256"]["execute.py"],\n'
         '              "recovery_policy_sha256":plan["marker_parent_sha256"],'),
        ('"skill_version":skill.sha256 if skill else None', '"skill_version":receipt_sha'),
        ('''                    "\\nStage ownership: prepare the existing local marker_uncap Skill. Use fresh public RGB-D "
                    "and measured feedback to localize the marker and establish a lifted, firm right body grasp "
                    "and left cap grasp, with the assembled collar and cap still observable in the overview. "
                    "You own alignment and grasp placement. Leave the actual extraction to the local closed-loop Skill. "
                    "When public evidence supports both grasps, call ready_for_marker_skill with concise evidence. "''',
         '''                    "\\nStage ownership: restore the applicability of the fixed task Skill using fresh public RGB-D "
                    "and observed robot feedback. The Skill owns the actual task interaction. "
                    "Use the following public Skill entry guidance as context for restoring its operating state. "
                    +receipt["recovery_context"]+" "
                    "When public evidence supports the entry condition, call ready_for_local_skill with concise evidence. "'''),
        ("Do not complete extraction yourself. Call ready_for_marker_skill again once appropriate.",
         "Leave task completion to the local Skill. Call ready_for_local_skill once the entry condition applies."),
        ("run_option(toolkit,sources,evolved,skill.arguments)", "run_option(toolkit,sources,None,SKILL_ARGUMENTS)"),
        ('with (use_layout(v0.resolve_task,case["layout_id"]) as resolve,',
         'with (use_layout(v0.resolve_task,task,case["layout_id"]) as resolve,'),
    )
    for old, new in replacements:
        source = replace(source, old, new)
    source = source.replace("from EvoReuse.runtime.skill_cell import execute_skill,skill_status,validate_source",
                            "from EvoReuse.runtime.skill_cell import validate_source")
    source = source.replace("    from EvoReuse.skills.library import load_snapshot\n", "")
    ast.parse(source)
    compile(source, "<cross-task frozen architecture>", "exec")
    target = study / "entrypoint" / "run_pyrualean_r5.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text() != source:
        raise ValueError("Staged entrypoint changed")
    if not target.exists():
        target.write_text(source)
    return digest(target.read_bytes())
