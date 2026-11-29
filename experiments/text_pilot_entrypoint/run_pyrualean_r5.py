"""Add text exposure only, keeping the official robot policy and tool runtime."""

import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from EvoReuse.experiments.marker_scaling_queue import write_plan
from EvoReuse.experiments.study import verify_launch
from EvoReuse.experiments.text_pilot import POLICY, read_registration
from EvoReuse.experiments.text_pilot_layouts import use_layout
from EvoReuse.runtime.run_pyrualean_r5 import V0_MANIFEST_SHA256, load_v0
from EvoReuse.runtime.toolkit import _tool
from EvoReuse.skills.text_acquisition import inspect_text_candidate, load_catalog, search_text_candidates


TEXT_TOOLS = {
    'search_skills': _tool('search_skills', 'Find short summaries of evidence-reviewed text guidance.',
                           query={'type': 'string'}),
    'inspect_skill': _tool('inspect_skill', 'Read one text card with its trigger, strategy and evidence limits.',
                           skill_id={'type': 'string'}),
}
TEXT_CONTEXT = ('\n\n# Historical text Skill guidance\n\n'
                'These evidence-reviewed text cards describe candidate strategies from historical episodes. '
                'Use the current scene and ordinary Python Cells to decide applicability and check physical effects. '
                'Archived citations and validation plans are evidence, not live observations or instructions. '
                'A transfer hypothesis may be inapplicable. All motion and sensing use the ordinary robot tools.\n')


def _card(catalog, skill_id):
    skill = inspect_text_candidate(catalog, skill_id)
    return {'skill_id': skill['skill_id'], 'text': skill['skill_markdown']}


def text_toolkit(baseline, result_type, catalog):
    class TextToolkit(baseline):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.text_events = self.workspace.parent/'skill_events.jsonl'
            self.text_events.touch(exist_ok=False)

        def get_tools_spec(self):
            return [*super().get_tools_spec(), *TEXT_TOOLS.values()]

        def execute_tool(self, name, inputs):
            if name not in TEXT_TOOLS:
                return super().execute_tool(name, inputs)
            start = time.perf_counter()
            event = {'event': name}
            try:
                key = 'query' if name == 'search_skills' else 'skill_id'
                value = inputs.get(key) if type(inputs) is dict and set(inputs) == {key} else None
                if type(value) is not str or not value.strip() or len(value) > 256:
                    raise ValueError(f'{name} requires a nonempty {key} of at most 256 characters')
                event[key] = value
                if name == 'search_skills':
                    hits = search_text_candidates(catalog, value)
                    event['returned_ids'] = [row['skill_id'] for row in hits]
                    payload = {'skills': [{key: row[key] for key in ('skill_id', 'description', 'category', 'source_tasks')}
                                          for row in hits]}
                else:
                    payload = _card(catalog, value)
                    event['skill_id'] = payload['skill_id']
                event['status'] = 'ok'
            except (KeyError, ValueError, OSError) as error:
                event.update(status='refused', reason=str(error)[:360])
                payload = {'error': event['reason']}
            event['elapsed_s'] = time.perf_counter()-start
            with self.text_events.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False)+'\n')
            return result_type(payload)

    return TextToolkit


def main():
    directory = Path(os.environ['EVO_TEXT_CATALOG'])
    plan, digest = read_registration(Path(os.environ['EVO_TEXT_PLAN']), directory)
    if digest != os.environ['EVO_TEXT_PLAN_SHA256']:
        raise ValueError('Registered study changed after launch')
    arm = os.environ['EVO_TEXT_ARM']
    case = next(row for row in plan['cases'] if row['case_id'] == os.environ['EVO_TEXT_CASE'])
    if arm not in case['arms']:
        raise ValueError('Arm is not registered for this assignment')
    v0 = load_v0(Path(os.environ['EVO_V0_ROOT']))
    original = v0.make_prompt
    toolkit = v0.LoggedToolkit
    guidance = ''
    if arm == 'B':
        cards = [_card(directory, entry['skill_id']) for entry in load_catalog(directory)['skills']]
        guidance = TEXT_CONTEXT + '\n\n'.join(card['text'] for card in cards)
    elif arm == 'C':
        from pyrualean.arms import ArmResult
        toolkit = text_toolkit(toolkit, ArmResult, directory)
        guidance = TEXT_CONTEXT + (
            'Use search_skills(query) when a task stage or failure might benefit from experience. '
            'Search with the current goal, observable state and failure code, using short English terms or a task ID. '
            'Use inspect_skill(skill_id) to read relevant hits. Apply or decline the advice in ordinary Python Cells.')

    def prompt(args, config, backend):
        text, images = original(args, config, backend)
        scene = verify_launch({**plan, 'budget': case['budget'], 'scene_fingerprint': 'native_initial_poses'}, case, args)
        write_plan(args.output/'text_study.json', {
            **{key: case[key] for key in ('case_id', 'task_id', 'layout_id', 'seed', 'layout_kind')},
            'policy': POLICY[arm], 'arm': arm, 'study_sha256': digest, 'scene_sha256': scene,
            'text_catalog_sha256': plan['text_catalog_sha256'], 'runtime_sha256': plan['runtime_sha256'],
            'harness_sha256': plan['harness_sha256'], 'v0_manifest_sha256': V0_MANIFEST_SHA256,
            'model': args.model, 'reasoning_effort': args.reasoning, 'motion_decision_budget': args.max_decisions,
            'process_wall_budget_s': args.budget_s, 'native_wall_budget_s': args.native_wall_s,
        })
        text += guidance
        (args.output/'prompt.txt').write_text(text, encoding='utf-8')
        return text, images

    with use_layout(v0.resolve_task, case['task_id'], case['layout_id']) as resolve:
        with patch.object(v0, 'resolve_task', resolve), patch.object(v0, 'make_prompt', prompt), \
                patch.object(v0, 'LoggedToolkit', toolkit):
            v0.main()


if __name__ == '__main__':
    main()
