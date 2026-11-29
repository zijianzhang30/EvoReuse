"""Optional EvoReuse attachment to the frozen V0 runner, executed server-side."""

from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from EvoReuse.runtime.native_dev import native_verify
from EvoReuse.runtime.toolkit import COMPOSITION_MODES, composition_prompt, make_toolkit, prompt_addendum, skill_use_prompt
from EvoReuse.experiments.study import NATIVE_LAYOUT_VARIANTS, arm_snapshot, get_case, verify_launch


V0_MANIFEST_SHA256 = '5e75bdd702f35d15a44f8a1f1c36da9fae741a51f45feddaa499950efd19e7d6'


def load_v0(root):
    manifest = (root/'VERSION.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != V0_MANIFEST_SHA256:
        raise RuntimeError('V0 release manifest differs from the benchmark baseline lock')
    for name, digest in json.loads(manifest)['files'].items():
        if name.startswith('src/') and hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'V0 baseline source hash mismatch: {name}')
    source = root/'src'
    sys.path.insert(0,str(source))
    spec = spec_from_file_location('evoreuse_locked_v0',source/'run_pyrualean_r5.py')
    baseline = module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    return baseline


def _native_variant(resolve, variant):
    base_task, native_task = variant

    def resolve_variant(task, **kwargs):
        if task != base_task:
            raise ValueError(f'The native variant requires {base_task}')
        spec, config = resolve(native_task, **kwargs)
        if config.raw['task'].get('variant_id') != native_task:
            raise ValueError('The registered native scene variant was not loaded')
        return spec, config
    return resolve_variant


def main():
    baseline = load_v0(Path(os.environ['EVO_V0_ROOT']).resolve())
    arm = os.environ.get('EVO_ARM','A')
    acquisition_plan = os.environ.get('EVO_ACQ_VERIFY_PLAN')
    if acquisition_plan:
        from EvoReuse.runtime.acquisition_dev import verify_acquisition_candidate

        plan_path = Path(acquisition_plan).resolve()

        def engineering_acquisition(args, toolkit, backend, workspace, prompt, images, deadline):
            return verify_acquisition_candidate(args, toolkit, backend, plan_path, deadline)

        variant = NATIVE_LAYOUT_VARIANTS.get(json.loads(plan_path.read_text()).get('native_layout'))
        with ExitStack() as stack:
            stack.enter_context(patch.object(baseline, 'run_model', engineering_acquisition))
            if variant:
                stack.enter_context(patch.object(baseline, 'resolve_task', _native_variant(baseline.resolve_task, variant)))
            baseline.main()
        return
    object_plan = os.environ.get('EVO_OBJECT_PLAN')
    if object_plan:
        from EvoReuse.runtime.object_dev import verify_object

        def engineering_object(args, toolkit, backend, workspace, prompt, images, deadline):
            return verify_object(args,toolkit,backend,Path(object_plan).resolve(),deadline)
        variant = NATIVE_LAYOUT_VARIANTS.get(json.loads(Path(object_plan).read_text()).get('native_layout'))
        with ExitStack() as stack:
            stack.enter_context(patch.object(baseline,'run_model',engineering_object))
            if variant:
                stack.enter_context(patch.object(baseline,'resolve_task',_native_variant(baseline.resolve_task,variant)))
            baseline.main()
        return
    dev = os.environ.get('EVO_VERIFY_PLAN')
    if dev:
        def engineering_verify(args, toolkit, backend, workspace, prompt, images, deadline):
            return native_verify(args,toolkit,Path(dev).resolve())
        with patch.object(baseline,'run_model',engineering_verify):
            baseline.main()
        return
    study_path = os.environ.get('EVO_STUDY')
    if arm == 'A' and not study_path:
        baseline.main()
        return
    if arm not in {'A','B','C','D'}:
        raise ValueError('EVO_ARM must be A, B, C, or D')
    if not study_path:
        raise ValueError('Online skill evaluation requires a registered held-out study')
    plan, case = get_case(Path(study_path),os.environ['EVO_STUDY_SHA256'],os.environ['EVO_CASE_ID'])
    if arm not in plan['arms']:
        raise ValueError('The selected arm is outside this registered study')
    variant = NATIVE_LAYOUT_VARIANTS.get(case['layout_id'])
    snapshot = arm_snapshot(plan, arm, os.environ.get('EVO_SNAPSHOT'))
    acquisition = plan.get('scope') == 'acquisition'
    recommendation = plan.get('recommended_skill_id')
    composition_skill = plan.get('composition_skill_id')
    mode = COMPOSITION_MODES[arm] if composition_skill else None
    tool_arm = 'D' if (acquisition or recommendation or composition_skill) and arm in ('B','C') else arm
    from pyrualean.arms import ArmResult
    original_prompt = baseline.make_prompt

    def make_prompt(args, config, backend):
        prompt, images = original_prompt(args,config,backend)
        scene_sha = verify_launch(plan,case,args)
        if mode:
            prompt += composition_prompt(mode, snapshot, composition_skill)
        elif recommendation:
            prompt += skill_use_prompt(arm,snapshot,recommendation)
        else:
            prompt += prompt_addendum(tool_arm,snapshot)
        (args.output/'prompt.txt').write_text(prompt,encoding='utf-8')
        metadata = {'arm':arm,'snapshot_sha256':snapshot.sha256 if snapshot else None,'case_id':case['episode_id'],
                    'study_sha256':os.environ['EVO_STUDY_SHA256'],'v0_manifest_sha256':V0_MANIFEST_SHA256,
                    'expected_model':plan['model'],'expected_effort':plan['reasoning_effort'],
                    'scope':plan.get('scope','heldout'),'paired_arms':plan['arms'],
                    'skill_policy':{'A':'baseline','B':'retrieve','C':'recommend'}[arm] if recommendation else None,
                    'layout_id':case['layout_id'],'seed':args.seed,'scene_sha256':scene_sha,
                    'runtime_sha256':plan.get('runtime_sha256'),
                    'public_initial_png_sha256':hashlib.sha256((args.output/'initial/overview.png').read_bytes()).hexdigest(),
                    'motion_decision_budget':args.max_decisions,'process_wall_budget_s':args.budget_s,
                    'native_wall_budget_s':args.native_wall_s}
        if acquisition:
            addendum = prompt_addendum(tool_arm, snapshot)
            metadata.update(harness_arm=tool_arm, snapshot_sha256_by_arm=plan['snapshot_sha256_by_arm'],
                            acquisition_protocol_sha256=plan['acquisition_protocol_sha256'],
                            source_packet_sha256=plan['source_packet_sha256'],
                            skill_prompt_sha256=hashlib.sha256(addendum.encode('utf-8')).hexdigest(),
                            available_verified_skills=len(snapshot.skills) if snapshot else 0)
        if mode:
            metadata.update(harness_arm=tool_arm, skill_composition_mode=mode,
                            composition_phase=plan['composition_phase'], composition_skill_id=composition_skill,
                            composition_skill_sha256=snapshot.get(composition_skill).sha256)
        (args.output/'evoreuse.json').write_text(json.dumps(metadata)+'\n',encoding='utf-8')
        return prompt,images

    with ExitStack() as stack:
        stack.enter_context(patch.object(baseline,'make_prompt',make_prompt))
        toolkit = make_toolkit(baseline.LoggedToolkit, ArmResult, tool_arm, snapshot,
                               diagnose=bool(recommendation), composition_mode=mode,
                               composition_skill_id=composition_skill)
        stack.enter_context(patch.object(baseline,'LoggedToolkit',toolkit))
        if acquisition:
            from EvoReuse.runtime.marker_holdout import use_marker_holdout

            resolve = stack.enter_context(use_marker_holdout(baseline.resolve_task, case['layout_id']))
            stack.enter_context(patch.object(baseline, 'resolve_task', resolve))
        elif variant:
            stack.enter_context(patch.object(baseline,'resolve_task',_native_variant(baseline.resolve_task,variant)))
        baseline.main()


if __name__ == '__main__':
    main()
