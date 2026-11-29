"""Run a development-only grasp-and-extract trial on the frozen L2-01 stack."""

import ast
from hashlib import sha256
import json
from math import dist
from pathlib import Path
import time
from unittest.mock import patch

from EvoReuse.experiments.marker_extract_witness import MarkerExtractWitness
from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.acquisition_dev import P01_SCENE, RELEASE_SPEC, _run_candidate
from EvoReuse.runtime.object_dev import _capture, _write
from EvoReuse.runtime.skill_cell import build_skill_cell
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library


FIXTURE = Path(__file__).resolve().parents[1] / 'configs/object_dev/marker_autocap_p01_setup.py'
FIXTURE_SHA = '602f0ae1d7ba49109e06495bd36d9de50b94b381c0bdabe9f93377c4c690d8e5'
FIXTURE_DECISIONS = 8
SKILL_DECISIONS = 12


def fixture_cell():
    data = FIXTURE.read_bytes()
    if sha256(data).hexdigest() != FIXTURE_SHA:
        raise ValueError('The pinned P01 public preparation source changed')
    table = ast.parse(data).body[0]
    if not isinstance(table, ast.Assign) or table.targets[0].id != 'actions':
        raise ValueError('Expected the registered native action table')
    prefix = ast.literal_eval(table.value)[:FIXTURE_DECISIONS]
    if any(action[1] == 'left' and (action[0], action[3], action[4]) != ('move_to', 'rejected', False)
           for action in prefix):
        raise ValueError('Fixture must leave the receiving arm parked')
    return f'actions = {prefix!r}\n' + '''for tool, arm, values, status, reached in actions:
    if tool == 'move_to':
        result = robo.move_to(values[0], arm=arm, quat_wxyz=values[1])
    elif values[0] == 0:
        result = robo.set_gripper(arm, robo.CLOSE)
    else:
        result = robo.set_gripper(arm, robo.OPEN, opening=values[0])
    if result.status != status or result.reached != reached:
        raise ValueError('P01 preparation diverged from the public controller record')
'''


def _arms(state):
    return {side: {'tcp_pos': list(state.arm(side).tcp_pos), 'tcp_quat_wxyz': list(state.arm(side).tcp_quat_wxyz),
                   'opening': state.arm(side).gripper} for side in ('left', 'right')}


def _observation(toolkit, directory):
    frames = _capture(toolkit, directory, ('overview',), RELEASE_SPEC)
    state = toolkit.robo.state()
    _write(directory/'robot.json', {'step': state.step, 'arms': _arms(state)})
    return frames


def _fixture_checks(reset, start, decisions):
    left0, left = reset.arm('left'), start.arm('left')
    return {'prefix_actions_match': decisions == FIXTURE_DECISIONS,
            'left_tcp_parked': dist(left0.tcp_pos, left.tcp_pos) <= .002 and
            abs(sum(a*b for a, b in zip(left0.tcp_quat_wxyz, left.tcp_quat_wxyz))) >= .9999,
            'left_jaws_free': left.gripper >= .28 and abs(left0.gripper-left.gripper) <= .035,
            'holder_jaws_obstructed': .12 <= start.arm('right').gripper <= .39,
            'fixture_inside_episode': not start.terminated and not start.truncated}


def run_trial(args, toolkit, backend, plan_path):
    source = plan_path.read_bytes()
    plan = json.loads(source)
    scene = initial_fingerprint(args.output, 'native_initial_poses')
    if (not args.smoke or args.task != 'L2-01' or args.seed != plan['seed']
            or args.max_decisions != 30 or args.budget_s != 5400 or args.native_wall_s != 0
            or plan['purpose'] != 'development_grasp_and_extract' or plan['layout_id'] != 'l2_01_p01'
            or plan['scene_sha256'] != P01_SCENE or scene != P01_SCENE
            or plan['fixture_sha256'] != FIXTURE_SHA or plan['fixture_decisions'] != FIXTURE_DECISIONS
            or plan['skill_decisions'] != SKILL_DECISIONS):
        raise ValueError('Expected the pre-registered P01 development scene and unchanged budgets')
    skill = Library((plan_path.parent/plan['library']).resolve()).get_candidate(plan['candidate_sha256'])
    build_skill_cell(skill_sources(skill), skill.arguments, plan['arguments'])

    location = args.output/'cap_extraction_verification'
    location.mkdir()
    (location/'plan.json').write_bytes(source)
    tick = time.perf_counter()
    result = {'schema_version': 1, 'task_id': 'L2-01', 'layout_id': plan['layout_id'], 'seed': args.seed,
              'scene_sha256': scene, 'plan_sha256': sha256(source).hexdigest(), 'candidate_sha256': skill.sha256,
              'candidate_id': skill.skill_id, 'model_requests': 0, 'passed': False}
    reset = toolkit.robo.state()
    prepared = toolkit.execute_tool('python', {'code': fixture_cell()}).result
    _write(location/'setup_feedback.json', prepared)
    ready = toolkit.robo.state()
    gates = _fixture_checks(reset, ready, backend.host.decisions)
    gates['setup_cell_clean'] = not (toolkit.sandbox_flags or any(
        key in prepared for key in ('exception', 'error', 'episode_finished')))
    result.update(fixture_checks=gates, setup_decisions=backend.host.decisions, setup_end_arms=_arms(ready))
    if not all(gates.values()):
        result['status'] = 'fixture_failed'
    else:
        result['before'] = _observation(toolkit, location/'before')
        witness = MarkerExtractWitness(toolkit.robo)
        execute = backend.execute_tool
        closures = []

        def observe_action(name, values):
            closing = (name in {'set_gripper', 'gripper'} and values.get('arm') == 'left'
                       and values.get('opening') == 0)
            if not closing:
                return execute(name, values)
            # The waiting policy thread can dispatch public RGB-D reads to Isaac.
            record = {'index': len(closures)+1, 'preclose_step': toolkit.robo.state().step}
            closures.append(record)
            witness.observe_preclose(toolkit.robo)
            outcome = execute(name, values)
            feedback = outcome.get('log', {}).get('result', {})
            record.update(status=feedback.get('status'), native_decision=backend.host.decisions)
            if record['status'] == 'completed':
                witness.observe_close(toolkit.robo)
                record['view'] = f'close_{record["index"]:02d}'
                record['frames'] = _observation(toolkit, location/record['view'])
            return outcome

        with patch.object(backend, 'execute_tool', observe_action):
            result['candidate'] = _run_candidate(toolkit, backend, skill, plan['arguments'], SKILL_DECISIONS)
        candidate = result['candidate']
        result['closing_attempts'] = closures
        result['after'] = _observation(toolkit, location/'after')
        result['witness'] = witness.collect(toolkit.robo)
        result['native_terminal_observed'] = toolkit.robo.state().terminated
        result['passed'] = (all(candidate['checks'].values()) and candidate['local_status'] == 'verified'
                            and result['witness']['status'] == 'verified')
        result['status'] = 'verified' if result['passed'] else 'local_grasp_and_extract_not_verified'
    result['wall_s'] = time.perf_counter() - tick
    _write(location/'result.json', result)
    return {'runtime': 'none', 'status': 'engineering_check', 'evoreuse_cap_extraction_passed': result['passed']}
