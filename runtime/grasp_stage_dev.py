"""Test the complete local L2-01 dual-grasp skill, starting with only the right grasp."""

from hashlib import sha256
import json
import time
from unittest.mock import patch

from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.acquisition_dev import RELEASE_SPEC, _run_candidate
from EvoReuse.runtime.marker_grasp_fixture import load_fixture
from EvoReuse.runtime.object_dev import CAMERAS, _capture, _write
from EvoReuse.skills.library import Library
from EvoReuse.verification.grasp_stage_witness import GraspStageWitness


SKILL_DECISIONS = 22
NATIVE_DECISIONS = 30


def _observation(toolkit, directory):
    frames = _capture(toolkit, directory, CAMERAS, RELEASE_SPEC)
    state = toolkit.robo.state()
    _write(directory/'robot.json', {'step': state.step, 'arms': {side: {
        'tcp_pos': list(state.arm(side).tcp_pos), 'tcp_quat_wxyz': list(state.arm(side).tcp_quat_wxyz),
        'opening': state.arm(side).gripper, 'joints': list(state.arm(side).joints),
    } for side in ('left', 'right')}})
    return frames


def verify_grasp_stage(args, toolkit, backend, plan_path, deadline):
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    fixture = load_fixture(plan['layout_id'])
    if (not args.smoke or args.task != 'L2-01' or args.seed != plan['seed']
            or args.max_decisions != NATIVE_DECISIONS or args.budget_s != 5400 or args.native_wall_s != 0
            or plan['max_skill_decisions'] != SKILL_DECISIONS
            or fixture.scene_sha256 != plan['initial_scene_sha256']
            or fixture.source_calls_sha256 != plan['fixture_calls_sha256']
            or fixture.source_episode_sha256 != plan['fixture_episode_sha256']
            or initial_fingerprint(args.output, 'native_initial_poses') != fixture.scene_sha256):
        raise ValueError('Run the registered physical L2-01 development fixture and shared budgets')
    skill = Library((plan_path.parent/plan['library']).resolve()).get_candidate(plan['skill_sha256'])
    if skill.arguments.get('properties') != {} or skill.arguments.get('required') != []:
        raise ValueError('The candidate must obtain all grasp parameters from public observations')
    if fixture.decisions + SKILL_DECISIONS > NATIVE_DECISIONS:
        raise ValueError('Fixture decisions leave too little budget for the candidate')

    output = args.output/'grasp_verification'
    output.mkdir()
    (output/'plan.json').write_bytes(raw)
    started = time.perf_counter()
    result = {'schema_version': 1, 'task_id': 'L2-01', 'seed': args.seed, 'layout_id': plan['layout_id'],
              'initial_scene_sha256': fixture.scene_sha256, 'plan_sha256': sha256(raw).hexdigest(),
              'skill_id': skill.skill_id, 'skill_sha256': skill.sha256, 'model_requests': 0, 'passed': False}
    try:
        prepared = fixture.prepare(args, toolkit, backend)
        result.update(fixture=prepared, setup_decisions=backend.host.decisions)
        if backend.host.decisions != fixture.decisions:
            raise ValueError('Unexpected preparation action count')
    except (ValueError, RuntimeError, OSError) as exc:
        result.update(status='fixture_failed', error=str(exc)[:450])
    else:
        result['before'] = _observation(toolkit, output/'before')
        witness = GraspStageWitness(toolkit.robo)
        action = backend.execute_tool
        checkpoints = []

        def observe_close(name, values):
            # This wrapper runs on the waiting policy thread. RGB-D reads can
            # be dispatched to Isaac after the native close has completed.
            outcome = action(name, values)
            if (name in {'set_gripper', 'gripper'} and values.get('arm') == 'left'
                    and values.get('opening') == 0
                    and outcome.get('log', {}).get('result', {}).get('status') == 'completed'):
                index = len(checkpoints) + 1
                view_name = f'close_{index:02d}'
                checkpoint = {'native_decisions': backend.host.decisions, 'view': view_name}
                try:
                    witness.observe_close(toolkit.robo)
                    checkpoint['frames'] = _observation(toolkit, output/view_name)
                except (ValueError, RuntimeError, OSError) as exc:
                    checkpoint['error'] = str(exc)[:450]
                checkpoints.append(checkpoint)
            return outcome

        with patch.object(backend, 'execute_tool', observe_close):
            result['candidate'] = _run_candidate(toolkit, backend, skill, {}, SKILL_DECISIONS)
        result['after'] = _observation(toolkit, output/'after')
        result['close_checkpoints'] = checkpoints
        result['witness'] = witness.collect(toolkit.robo)
        result['not_full_removal'] = not toolkit.robo.state().terminated
        candidate = result['candidate']
        checks = result['witness']['checks']
        result['passed'] = (candidate['local_status'] == 'verified' and all(candidate['checks'].values())
                            and result['not_full_removal'] and bool(checks) and all(checks.values()))
        result['status'] = 'verified' if result['passed'] else 'local_grasp_not_verified'
    result['wall_s'] = time.perf_counter() - started
    _write(output/'result.json', result)
    return {'runtime': 'none', 'status': 'engineering_check', 'evoreuse_grasp_stage_passed': result['passed']}
