"""Expose the same frozen V0 runner to both arms, with optional static text."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from EvoReuse.experiments.marker_scaling_queue import write_plan
from EvoReuse.experiments.study import verify_launch
from EvoReuse.experiments.text_pilot_layouts import use_layout
from EvoReuse.runtime.run_pyrualean_r5 import V0_MANIFEST_SHA256, load_v0
from study import GUIDANCE, PLAN, PROTOCOL, read_plan


def main():
    plan, digest = read_plan()
    arm = os.environ['EVO_TEXT_ARM']
    case = next(row for row in plan['cases'] if row['case_id'] == os.environ['EVO_TEXT_CASE'])
    if digest != os.environ['EVO_TEXT_PLAN_SHA256'] or arm not in case['arms']:
        raise ValueError('Unregistered assignment')
    if Path(os.environ['EVO_TEXT_PLAN']).resolve() != PLAN:
        raise ValueError('Unexpected study registration')
    v0 = load_v0(Path(os.environ['EVO_V0_ROOT']))
    original = v0.make_prompt
    guidance = GUIDANCE.read_text(encoding='utf-8') if arm == 'B' else ''

    def make_prompt(args, config, backend):
        text, images = original(args, config, backend)
        if config.raw['task']['implementation'] != PROTOCOL:
            raise ValueError('Unexpected native scoring protocol')
        scene = verify_launch(plan, case, args)
        write_plan(args.output / 'text_study.json', {
            **{key:case[key] for key in ('case_id','task_id','layout_id','seed','layout_kind')},
            'policy':'all_text' if arm == 'B' else 'no_text',
            'arm':arm, 'study_sha256':digest, 'scene_sha256':scene,
            'text_catalog_sha256':plan['text_catalog_sha256'],
            'runtime_sha256':plan['runtime_sha256'],
            'harness_sha256':plan['harness_sha256'],
            'v0_manifest_sha256':V0_MANIFEST_SHA256,
            'model':args.model, 'reasoning_effort':args.reasoning,
            'motion_decision_budget':args.max_decisions, 'process_wall_budget_s':args.budget_s,
            'native_wall_budget_s':args.native_wall_s, 'scoring_protocol':PROTOCOL,
            'text_exposure':'prefiltered_static' if arm == 'B' else 'none',
        })
        text += f'\n\n{guidance}' if guidance else ''
        (args.output / 'prompt.txt').write_text(text, encoding='utf-8')
        return text, images

    with use_layout(v0.resolve_task, case['task_id'], case['layout_id']) as resolve:
        with patch.object(v0, 'resolve_task', resolve), patch.object(v0, 'make_prompt', make_prompt):
            v0.main()


if __name__ == '__main__':
    main()
