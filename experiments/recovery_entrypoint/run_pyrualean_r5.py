"""Attach a historical recovery diagnostic to a development episode's prompt."""

from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from EvoReuse.experiments.recovery_pilot import FOCUS, INSTRUCTIONS, _packet, historical_images, prepare_episode, recovery_layout
from EvoReuse.experiments.marker_scaling_layouts import use_layout
from EvoReuse.experiments.marker_scaling_queue import write_plan
from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.run_pyrualean_r5 import load_v0


def main():
    raw, plan, case = prepare_episode(Path(os.environ['EVO_RECOVERY_PLAN']), os.environ['EVO_RECOVERY_CASE'])
    source = Path(plan['source_packet'])
    packet, data = _packet(source)
    if sha256(packet).hexdigest() != plan['source_packet_sha256']:
        raise ValueError('Public recovery evidence changed after preregistration')
    archived_images = historical_images(source, data)
    v0 = load_v0(Path(os.environ['EVO_V0_ROOT']).resolve())
    base_prompt = v0.make_prompt

    def prompt_for_recovery(args, config, backend):
        prompt, images = base_prompt(args, config, backend)
        scene = initial_fingerprint(args.output, 'native_initial_poses')
        budget = plan['budget']
        if (args.smoke or args.task != plan['task_id'] or args.seed != case['seed']
                or scene != case['initial_scene_sha256'] or args.max_decisions != budget['motion_decisions']
                or args.budget_s != budget['process_wall_s'] or args.native_wall_s != budget['native_wall_s']):
            raise ValueError('Episode does not match the registered recovery development reset')
        write_plan(args.output/'recovery_development.json', {
            **case, 'purpose': plan['purpose'], 'model': plan['model'], 'reasoning_effort': plan['reasoning_effort'],
            'plan_sha256': sha256(raw).hexdigest(), 'source_packet_sha256': plan['source_packet_sha256'],
        })
        prompt += INSTRUCTIONS+'\nDevelopment objective: '+FOCUS[case['case_id']]
        prompt += '\n\nPublic historical failure and recovery logs in JSON\n'+packet.decode('utf-8')
        (args.output/'prompt.txt').write_text(prompt, encoding='utf-8')
        return prompt, {**images, **archived_images}

    with recovery_layout(), use_layout(v0.resolve_task, case['layout_id']) as resolve:
        with patch.object(v0, 'resolve_task', resolve), patch.object(v0, 'make_prompt', prompt_for_recovery):
            v0.main()


if __name__ == '__main__':
    main()
