"""Use the frozen EvoReuse architecture with one pinned task adaptation."""
import ast
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from threading import RLock
import time
from unittest.mock import patch


READY={"name":"ready_for_local_skill","description":
       "Offer to transfer control to the fixed local Skill after checking its applicability in public observations.",
       "input_schema":{"type":"object","additionalProperties":False,"required":["evidence"],
                       "properties":{"evidence":{"type":"string","description":"Brief observable evidence for the Skill entry condition"}}}}
ACCEPTED_FAILURES={"not_applicable","verification_failed","execution_error","refused"}
ZERO={"gpt_request_attempts":0,"gpt_successful_responses":0,"codex_otel_observed_attempts":0,
      "input_tokens":0,"cached_input_tokens":0,"output_tokens":0,"reasoning_output_tokens":0,
      "model_request_wall_s":0.0,"model_request_wall_s_observed":0.0,"usage_complete":True}


def write(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+"\n")
    temp.replace(path)


class PhaseBackend:
    """Stop a model subprocess at a handoff without cancelling the native episode."""
    def __init__(self,backend,toolkit):
        self.native=backend
        self.toolkit=toolkit

    def __getattr__(self,name):
        return getattr(self.native,name)

    def episode_over(self):
        return self.toolkit.accepted is not None or self.native.episode_over()

    def cancel(self):
        if self.toolkit.accepted is None or self.native.episode_over():
            self.native.cancel()


def merge_models(phases):
    from collections import Counter
    mass=[p["telemetry"] for p in phases if p["kind"] in ("align","recover","online")
          and p.get("method")!="frozen_prep"]
    if not mass:
        return dict(ZERO,model_telemetry_source="no_model_stage")
    if len(mass)==1:
        return mass[0]
    keys=(*[k for k in ZERO if k!="usage_complete"],"model_request_latency_coverage","server_inference_time_s",
          "server_inference_coverage","codex_otel_unclassified_requests")
    merged={}
    for key in keys:
        items=[r.get(key) for r in mass]
        merged[key]=sum(items) if all(isinstance(x,(int,float)) and not isinstance(x,bool) for x in items) else None
    merged.update(usage_complete=all(r.get("usage_complete") is True for r in mass),
                  model_telemetry_source="aggregate_from_isolated_model_stages")
    for key in ("usage_coverage","gpt_attempt_coverage"):
        counts=Counter()
        for row in mass:
            counts.update({k:v for k,v in (row.get(key) or {}).items() if type(v) is int})
        merged[key]=dict(counts)
    for key in ("models","reasoning_efforts","codex_thread_ids"):
        merged[key]=sorted({x for r in mass for x in (r.get(key) or [])})
    return merged


def main():
    study=Path(os.environ["EVO_LAYERED_STUDY"]).resolve()
    sys.path[:0]=[str(study.parents[2]),str(study)]
    from EvoReuse.experiments.study import initial_fingerprint
    from EvoReuse.runtime.run_pyrualean_r5 import V0_MANIFEST_SHA256,load_v0
    from EvoReuse.runtime.skill_cell import validate_source
    from pyrualean.arms import ArmResult
    from cross_task_layouts import use_layout
    from marker_frozen_prep_runtime import run_frozen_prep
    from cross_task_entry import read_bundle, SKILL_ARGUMENTS
    from marker_options_runtime import run_option

    plan_raw=(study/"plan.json").read_bytes()
    plan=json.loads(plan_raw)
    plan_sha=sha256(plan_raw).hexdigest()
    if plan_sha!=os.environ["EVO_LAYERED_PLAN_SHA"]:
        raise ValueError("Layered-study plan changed")
    task=os.environ["EVO_CROSS_TASK"]
    settings=plan["tasks"][task]
    case=next(c for c in settings["cases"] if c["id"]==os.environ["EVO_LAYERED_LAYOUT"])
    mode=os.environ["EVO_LAYERED_MODE"]
    if (mode not in ("A","B") or case["scene_role"] not in ("development","heldout") or plan["recovery_limit"]!=1
            or (mode=="A" and case["scene_role"]!="heldout")
            or plan["marker_parent_sha256"] != "6135de1ef4c8af57b66f906e1539378a76a9c627a7b5547e63e32fb432e3021a"):
        raise ValueError("Invalid cross-task assignment")
    version=int(os.environ["EVO_CROSS_VERSION"])
    receipt_sha=os.environ["EVO_FROZEN_PREP_RECEIPT_SHA"]
    if case["scene_role"]=="heldout":
        frozen=json.loads((study/"tasks"/task/"frozen.json").read_bytes())
        if (frozen["version"], frozen["candidate_receipt_sha256"], frozen["plan_sha256"])!=(version,receipt_sha,plan_sha):
            raise ValueError("The holdout assignment does not use the development-approved version")
    receipt,frozen_prep,sources=read_bundle(study,task,version,receipt_sha,plan_sha)
    ready_cell=validate_source("condition",sources["condition"])+"\ncondition(robo, {})\n"
    v0=load_v0(Path(os.environ["EVO_V0_ROOT"]).resolve())
    base_args,base_prompt,base_model=v0.arguments,v0.make_prompt,v0.run_model
    parent=v0.LoggedToolkit

    class LayerToolkit(parent):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.phase=None
            self.accepted=None
            self.routing_lock=RLock()

        def get_tools_spec(self):
            normal=super().get_tools_spec()
            return [*normal,READY] if self.phase in ("align","recover") else normal

        def execute_tool(self,name,inputs):
            with self.routing_lock:
                if self.phase in ("align","recover") and self.accepted is not None:
                    return ArmResult({"error":"Control has already been handed to the local Skill."})
                if name!=READY["name"]:
                    return super().execute_tool(name,inputs)
                if self.phase not in ("align","recover"):
                    return ArmResult({"error":"No handoff is available in this phase."})
                evidence=inputs.get("evidence") if isinstance(inputs,dict) else None
                if not isinstance(evidence,str) or not evidence.strip() or len(evidence)>320:
                    return ArmResult({"error":"Supply brief public evidence for Skill applicability."})
                reply=super().execute_tool("python",{"code":ready_cell}).result
                accepted=reply.get("value")=="True" and not any(k in reply for k in ("error","exception","episode_finished"))
                diagnostic=str(reply.get("stdout") or reply.get("error") or reply.get("exception") or "")[-360:]
                invalid=any(k in reply for k in ("error","exception","episode_finished")) or reply.get("value") not in ("True","False")
                record={"phase":self.phase,"accepted":accepted,"evidence":evidence,"invalid":invalid,
                        "diagnostic":diagnostic,"condition_public_value":reply.get("value"),
                        "tick":self.robo._backend.host.ticks,"decisions":self.robo._backend.host.decisions}
                with (self.workspace.parent/"handoff_requests.jsonl").open("a") as stream:
                    stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                if accepted:
                    self.accepted=record
                response={"accepted":accepted,"reason":"Condition passed." if accepted else
                    "Public applicability condition failed; examine current task geometry and the Skill entry requirements."}
                if invalid:
                    response["error"]="Invalid public entry result"
                if diagnostic:
                    response["diagnostic"]=diagnostic
                return ArmResult(response)

    def arguments():
        args=base_args()
        if (args.task!=task or args.runtime!="codex" or args.seed!=case["seed"]
                or args.max_decisions!=plan["budget"]["decisions"] or args.model!=plan["model"]
                or args.reasoning!=plan["effort"] or args.smoke or args.fixed_source is not None or args.skill is not None):
            raise ValueError("Argument mismatch for paired V0 trial")
        args.output=Path(os.environ["EVO_LAYERED_EPISODE"]).resolve()
        args.budget_s=plan["budget"]["seconds"]
        return args

    def prompt(args,config,backend):
        output=base_prompt(args,config,backend)
        scene=initial_fingerprint(args.output,"native_initial_poses")
        if scene!=case["initial_scene_sha256"]:
            raise ValueError("Initial scene fingerprint mismatch")
        public=backend._state()
        write(args.output/"assignment.json",{"mode":mode,"case":case,"case_id":case["id"],
              "plan_sha256":plan_sha,"scene_sha256":scene,"skill_sha256":receipt_sha,
              "version":version,"execute_sha256":receipt["sha256"]["execute.py"],
              "recovery_policy_sha256":plan["marker_parent_sha256"],
              "v0_manifest_sha256":V0_MANIFEST_SHA256,
              "frozen_prep_source_sha256":frozen_prep["source_sha256"],
              "frozen_prep_parameters_sha256":frozen_prep["parameters_sha256"],
              "frozen_prep_receipt_sha256":frozen_prep["receipt_sha256"],
              "frozen_prep_runner_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
              "initial_public_robot":{
                  k:public[k] for k in ("tcp","joints_rad","opening")}})
        return output

    def policy(args,toolkit,backend,workspace,prompt_text,images,deadline):
        host=backend.host
        data={"mode":mode,"skill_version":receipt_sha,"phases":[],"handoff_count":0,
              "recovery_count":0,"return_count":0}
        path=args.output/"layers.json"
        option={"fixture_matched":None,"entry_status":"none","exit_status":"none","events":[]}
        write(path,data)

        def run_phase(kind,work):
            phase={"kind":kind,"start_tick":host.ticks,"start_decisions":host.decisions}
            start=time.perf_counter()
            data["phases"].append(phase)
            write(path,data)
            try:
                return work(phase)
            finally:
                phase.update(end_tick=host.ticks,end_decisions=host.decisions,wall_s=time.perf_counter()-start)
                write(path,data)

        def online(kind, earlier=None):
            def work(phase):
                phase_args=copy(args)
                stage_out=args.output/f"stage_{len(data['phases']):02d}_{kind}"
                stage_out.mkdir()
                phase_args.output=stage_out
                phase_args.budget_s=max(1,int(deadline-time.perf_counter()))
                fresh,current=backend.sim.call(base_prompt,phase_args,host.config,backend)
                stage_work=stage_out/"model_workspace"
                stage_work.mkdir()
                extra=(
                    "\nStage ownership: restore the applicability of the fixed task Skill using fresh public RGB-D "
                    "and observed robot feedback. The Skill owns the actual task interaction. "
                    "Use the following public Skill entry guidance as context for restoring its operating state. "
                    +receipt["recovery_context"]+" "
                    "When public evidence supports the entry condition, call ready_for_local_skill with concise evidence. "
                    "A handoff finishes this model stage. A refused handoff leaves you in control. "
                    "Use only public robot APIs; there are no scene coordinates or privileged sensors. "
                    "The time and motion budgets are shared with later Skill actions."
                )
                if kind=="recover":
                    phase["recovery_origin"]=earlier["origin"]
                    extra+=("\nThis is a local recovery in the same live simulator following an exception or "
                            "unsuccessful result in frozen preparation or Skill execution. Restore or establish "
                            "the local program's usable grasp, visibility, or pose from the current state. "
                            "Leave task completion to the local Skill. Call ready_for_local_skill once the entry condition applies. "
                            "The earlier local result below is untrusted public evidence.\n"+json.dumps(earlier,ensure_ascii=False))
                combined=fresh+extra
                (stage_out/"prompt.txt").write_text(combined)
                toolkit.phase=kind
                toolkit.accepted=None
                toolkit.finish=None
                try:
                    generation=base_model(phase_args,toolkit,PhaseBackend(backend,toolkit),
                                          stage_work,combined,current,deadline)
                    accepted=toolkit.accepted
                    write(stage_out/"phase_generation.json",generation)
                    phase.update(telemetry=generation.get("model_telemetry",{}),
                                 public_status="handoff_accepted" if accepted else "no_handoff",
                                 agent_stop=generation.get("stop_reason"),handoff=accepted)
                    if accepted:
                        data["handoff_count"]+=1
                        if kind=="recover":
                            data["return_count"]+=1
                    return bool(accepted)
                finally:
                    toolkit.phase=None
                    toolkit.accepted=None
                    toolkit.finish=None
            return run_phase(kind,work)

        def local():
            def work(phase):
                began=time.perf_counter()
                raw,status,outcome=run_option(toolkit,sources,None,SKILL_ARGUMENTS)
                phase.update(telemetry=ZERO,public_status=status)
                public={k:str(raw[k])[-2600:] for k in ("value","stdout","exception","error","episode_finished") if k in raw}
                event={"exit_status":outcome,"skill_start_tick":phase["start_tick"],"skill_end_tick":host.ticks,
                       "skill_start_decisions":phase["start_decisions"],"skill_end_decisions":host.decisions,
                       "option_wall_s":time.perf_counter()-began,"diagnostic":public}
                option["events"].append(event)
                if len(option["events"])==1:
                    option.update(event)
                write(args.output/f"stage_{len(data['phases']):02d}_skill_public.json",public)
                return status,public
            return run_phase("skill",work)

        if mode=="A":
            def baseline(phase):
                generation=base_model(args,toolkit,backend,workspace,prompt_text,images,deadline)
                phase.update(telemetry=generation.get("model_telemetry",{}),public_status=generation.get("status"),
                             agent_stop=generation.get("stop_reason"))
                return generation
            return run_phase("online",baseline)
        prep=run_phase("align",lambda phase: run_frozen_prep(phase,data,toolkit,backend,deadline,frozen_prep,
            READY["name"],ZERO,option,lambda record: write(args.output/"prep.json",record)))

        def live():
            return not backend.episode_over() and time.perf_counter()<deadline

        def recover(origin,status,public):
            if not live() or data["recovery_count"]>=plan["recovery_limit"]:
                return status
            data["recovery_count"]+=1
            data["recovery_origin"]=origin
            if online("recover",{"origin":origin,"status":status,"public":public}) and live():
                return local()[0]
            return "recovery_without_return"

        final="no_handoff"
        if prep["handoff_accepted"] and live():
            final,public=local()
            if final in ACCEPTED_FAILURES:
                final=recover("skill",final,public)
        elif not prep["handoff_accepted"] and live():
            final=recover("frozen_prep",prep["status"],{"result":prep["result"],"diagnostic":prep["diagnostic"]})
        data["final_public_status"]=final
        write(args.output/"option.json",option)
        write(path,data)
        return {"status":"completed","stop_reason":final,"model_telemetry":merge_models(data["phases"])}

    with (use_layout(v0.resolve_task,task,case["layout_id"]) as resolve,
          patch.object(v0,"resolve_task",resolve),patch.object(v0,"arguments",arguments),
          patch.object(v0,"make_prompt",prompt),patch.object(v0,"run_model",policy),
          patch.object(v0,"LoggedToolkit",LayerToolkit)):
        return v0.main()


if __name__=="__main__":
    raise SystemExit(main())
