"""Execute one unpromoted Recovery Skill in an isolated development episode."""

from hashlib import sha256
import json
from math import dist
from pathlib import Path
from threading import Lock
import time

from EvoReuse.analysis.marker_stages import _state as native_marker_state
from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.acquisition_dev import RELEASE_SPEC, _run_candidate
from EvoReuse.runtime.object_dev import CAMERAS, _capture, _write
from EvoReuse.runtime.skill_cell import build_skill_cell, skill_status
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.verification.acquisition_report import _PublicObservation
from EvoReuse.verification.object_report import _episode_trace, _file, _read, _rows


TRIAL_TOOL = 'try_recovery_candidate'
TRIAL_DIRECTORY = 'recovery_qualification'
TRIAL_MOTION_LIMIT = 12
KINDS = {'planner_rejection', 'unstable_grasp'}
PUBLIC_FEEDBACK = ('state', 'primitive_calls', 'stdout', 'env_steps', 'moved')


def qualification_prompt(skill):
    card = {'id': skill.skill_id, 'description': skill.description,
            'applicability': skill.notes, 'argument_schema': skill.arguments}
    return ('\n\n## Recovery development trial\n'
            'This episode has a single experimental candidate. Use the normal observations and Python Cells '
            'to recognize its trigger from actual control feedback. Do not fabricate a failure. '
            f'When applicability is supported, call {TRIAL_TOOL} once with an arguments object. '
            'If you observe no applicable failure, skip the candidate. The trial shares the native planning '
            'and action limits. Use its measured feedback and continue through normal robot tools. '
            'A candidate local verdict is separate from the task result.\n'
            + json.dumps(card, ensure_ascii=False, allow_nan=False))


def _observation(toolkit, path):
    start = toolkit.robo.state()
    frames = _capture(toolkit, path, CAMERAS, RELEASE_SPEC)
    end = toolkit.robo.state()
    if end.step != start.step:
        raise ValueError('Public observation does not share one control tick')
    arms = {side: {'tcp_pos': list(end.arm(side).tcp_pos),
                   'opening': float(end.arm(side).gripper)} for side in ('left', 'right')}
    state_path = path / 'robot.json'
    _write(state_path, {'step': end.step, 'arms': arms})
    return {'frames': frames, 'state_sha256': sha256(state_path.read_bytes()).hexdigest()}


def make_recovery_toolkit(baseline_toolkit, result_type, skill, *, kind):
    """Add a development-only trial to one episode's unchanged toolkit."""
    if kind not in KINDS:
        raise ValueError(f'Unknown recovery trial kind: {kind}')
    spec = {'name': TRIAL_TOOL, 'description': 'Try the single development candidate after observing its trigger.',
            'input_schema': {'type': 'object', 'properties': {'arguments': skill.arguments},
                             'required': ['arguments'], 'additionalProperties': False}}

    class RecoveryToolkit(baseline_toolkit):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._trial_lock = Lock()
            self._trial_used = False

        def get_tools_spec(self):
            return [*super().get_tools_spec(), spec]

        def execute_tool(self, name, input_dict):
            if name != TRIAL_TOOL:
                return super().execute_tool(name, input_dict)
            if not self._trial_lock.acquire(blocking=False):
                return result_type({'error': 'The development candidate trial is already running.'})
            try:
                return self._try_candidate(input_dict)
            finally:
                self._trial_lock.release()

        def _try_candidate(self, input_dict):
            if self._trial_used:
                return result_type({'error': 'The development candidate has already been tried in this episode.'})
            if type(input_dict) is not dict or set(input_dict) != {'arguments'}:
                return result_type({'error': 'Pass one arguments object matching the candidate schema.'})
            arguments = input_dict['arguments']
            try:
                build_skill_cell(skill_sources(skill), skill.arguments, arguments)
            except (TypeError, ValueError, KeyError) as error:
                return result_type({'error': str(error)[:300]})

            self._trial_used = True
            root = self.workspace.parent / TRIAL_DIRECTORY
            root.mkdir()
            backend = self.robo._backend
            started = time.perf_counter()
            record = {'schema_version': 1, 'kind': kind, 'skill_id': skill.skill_id,
                      'skill_sha256': skill.sha256, 'arguments': arguments, 'limit': TRIAL_MOTION_LIMIT,
                      'start_decision': backend.host.decisions}
            trace = None
            try:
                record['before'] = _observation(self, root / 'before')
                trace = _run_candidate(self, backend, skill, arguments, TRIAL_MOTION_LIMIT)
                record['candidate'] = trace
                record['after'] = _observation(self, root / 'after')
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                record['instrumentation_error'] = f'{type(error).__name__}: {error}'[:500]
            finally:
                record['end_decision'] = backend.host.decisions
                record['elapsed_s'] = time.perf_counter() - started
                _write(root / 'result.json', record)
            if trace is None:
                return result_type({'skill_status': 'trial_incomplete',
                                    'error': 'The development trial could not collect its public evidence.'})
            public = {key: trace['feedback'][key] for key in PUBLIC_FEEDBACK if key in trace['feedback']}
            return result_type({'skill_id': skill.skill_id, 'skill_status': trace['local_status'], **public})

    return RecoveryToolkit


def _verified_observation(directory, record):
    if sha256(_file(directory, 'robot.json').read_bytes()).hexdigest() != record['state_sha256']:
        raise ValueError('Archived public robot state does not match the trial record')
    frames = record['frames']
    for item in frames.values():
        if sha256(_file(directory, item['file']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Archived public RGB does not match the trial record')
    return _PublicObservation(directory, frames).state()


def _native_markers(root, start, end):
    records = {row['step']: row for row in _rows(root, 'episode.jsonl')
               if row.get('event') in ('transition', 'action_rejected') and row.get('step') in (start, end)}
    if start == 0:
        records[start] = next(row for row in _rows(root, 'episode.jsonl') if row.get('event') == 'reset')
    try:
        before, after = (native_marker_state(records[index]) for index in (start, end))
    except (KeyError, TypeError, ValueError):
        return None
    return {name: {'before': getattr(before, name), 'after': getattr(after, name)}
            for name in ('body_held', 'cap_held', 'lifted', 'separated')}


def analyze_recovery_trial(archive, skill):
    """Check archived execution, public endpoints, and native milestones without promotion."""
    archive = Path(archive).resolve()
    root = archive / TRIAL_DIRECTORY
    record = _read(root, 'result.json')
    if (record['schema_version'] != 1 or record['kind'] not in KINDS or record['limit'] != TRIAL_MOTION_LIMIT
            or record['skill_id'] != skill.skill_id or record['skill_sha256'] != skill.sha256):
        raise ValueError('Trial record does not match the registered candidate')
    episode = _read(archive, 'result.json')
    report = {'archive': archive.name, 'skill_id': skill.skill_id, 'skill_sha256': skill.sha256,
              'kind': record['kind'], 'task_result': episode.get('success'), 'executed': False,
              'candidate_verdict': None, 'native_terminal_success_during_trial': False,
              'checks': {}, 'measurements': {}}
    candidate = record.get('candidate')
    if not candidate:
        report['error'] = record.get('instrumentation_error', 'No candidate Cell completed')
        return report

    report['candidate_verdict'] = skill_status(candidate['feedback'])
    start, end = record['start_decision'], record['end_decision']
    cell = candidate['feedback'].get('cell')
    expected = build_skill_cell(skill_sources(skill), skill.arguments, record['arguments'])
    reset, commands, transitions = _episode_trace(archive, episode['decisions'])
    calls = [row for row in _rows(archive, 'calls.jsonl') if row.get('stateful') is True and row.get('summary', {}).get('status')]
    actual = calls[start:end]
    checks = report['checks']
    checks['candidate_cell_exact'] = (type(cell) is int and cell > 0
                                      and _file(archive, f'workspace/cell_{cell:03d}.py').read_text() == expected)
    checks['budget_accounted'] = (0 <= start <= end <= episode['decisions'] == len(calls)
                                  and 0 < len(actual) == candidate['native_decisions'] == candidate['attempted']
                                  <= TRIAL_MOTION_LIMIT and candidate['refused'] == 0)
    checks['native_ledger_matches'] = len(actual) == len(candidate['native_actions']) and all(
        call['tool'] == action['tool'] and call['summary'].get('status') == action['status']
        and call['summary'].get('status') == transitions[index][1]['feedback']['status']
        and tuple(item['arm'] for item in commands[index]['commands']) == tuple(action['native_arms'])
        for index, (call, action) in enumerate(zip(actual, candidate['native_actions']), start + 1))
    checks['sandbox_clean'] = candidate['checks']['sandbox_clean'] is True
    checks['local_verified'] = report['candidate_verdict'] == candidate['local_status'] == 'verified'
    if not all(phase in record for phase in ('before', 'after')):
        report['error'] = record.get('instrumentation_error', 'Before or after public evidence is missing')
        return report
    before, after = (_verified_observation(root / phase, record[phase]) for phase in ('before', 'after'))
    checks['public_endpoints_match'] = (before.step == (transitions[start][0] if start else reset[0])
                                        and after.step == (transitions[end][0] if end else reset[0]))

    results = [call['summary'] for call in actual]
    statuses = [result['status'] for result in results]
    report['executed'] = any(call.get('env_steps', 0) > 0 for call in actual)
    report['native_terminal_success_during_trial'] = any(
        result.get('terminated') is True and transitions[index][3] == 'succeeded'
        for index, result in enumerate(results, start + 1))
    prior_rejections = 0
    for call in reversed(calls[:start]):
        if call['summary']['status'] != 'rejected':
            break
        prior_rejections += 1
    arrived = []
    for index, (call, outcome) in enumerate(zip(actual, results), start + 1):
        if (call['tool'] != 'move_to' or outcome['status'] != 'completed' or not outcome.get('reached')
                or outcome.get('blocked') or outcome.get('truncated')):
            continue
        for command in commands[index]['commands']:
            target = command['values'][:3]
            pose = transitions[index][1]['robot'][command['arm']]['tcp_pose_world_wxyz']
            arrived.append({'decision': index, 'native_arm': command['arm'],
                            'measured_target_error_m': dist(target, pose[:3])})
    marks = _native_markers(archive, start, end) if episode.get('task_id') in ('L2-01', 'L2-01_v3') else None
    report['measurements'].update(decisions=end-start, prior_consecutive_rejected=prior_rejections,
                                  primitive_statuses=statuses, completed_reached_cartesian=arrived,
                                  native_marker_milestones=marks, elapsed_s=record['elapsed_s'])
    if record['kind'] == 'planner_rejection':
        checks['observed_trigger'] = prior_rejections >= 2
        checks['clean_reached_motion'] = bool(arrived)
    else:
        checks['observed_native_grasp_improvement'] = (any(not marks[key]['before'] and marks[key]['after']
            for key in ('body_held', 'cap_held')) if marks is not None else None)
    return report
