"""Offline stage labels from archived native L2-01 decisions and scorer evidence."""

from dataclasses import dataclass
from math import isfinite


STAGES = {
    'acquire_body': 'Acquire the marker body with the designated arm',
    'lift_assembly': 'Lift the capped assembly',
    'establish_dual_grasp': 'Establish simultaneous body and cap grasps',
    'separate_cap': 'Separate the cap while held',
}
OUTCOMES = {'transition', 'action_rejected', 'action_timeout', 'grasp_check_rejected'}
BODY_ARM = 'left'
CAP_ARM = 'right'


@dataclass(frozen=True)
class MarkerState:
    body_held: bool
    cap_held: bool
    lifted: bool
    separated: bool

    @property
    def next_stage(self):
        if self.separated:
            return 'separate_cap'
        if not self.body_held:
            return 'acquire_body'
        if not self.lifted:
            return 'lift_assembly'
        return 'separate_cap' if self.cap_held else 'establish_dual_grasp'


def _held(forces):
    if (not isinstance(forces, list) or len(forces) != 2
            or not all(type(value) in (int, float) and isfinite(value) for value in forces)):
        raise ValueError('Invalid marker finger-force pair')
    return min(forces) > .05  # Exact held() threshold used by the native scorer.


def _state(record):
    metrics = record['evaluation']['metrics']
    objects = metrics['objects']
    criteria = metrics['criteria']
    lifted = criteria['assembly_lifted']
    separated = criteria['separated_while_held']
    if type(lifted) is not bool or type(separated) is not bool:
        raise ValueError('Invalid native marker milestone')
    return MarkerState(_held(objects['body']['fingers'][BODY_ARM]),
                       _held(objects['cap']['fingers'][CAP_ARM]), lifted, separated)


def _new_stage():
    return {'reached': False, 'completed': False, 'first_reached_step': None, 'first_completed_step': None,
            'decisions': 0, 'repeat_decisions': 0, 'repeated_close_decisions': 0,
            'planner_failures': 0, 'timeouts': 0, 'collision_blocks': 0, 'failed_close_decisions': 0,
            'grasp_losses': 0, 'reentries': 0, 'tool_wall_s': None, 'repeat_tool_wall_s': None}


def _reach(stages, stage, step):
    stats = stages[stage]
    if not stats['reached']:
        stats.update(reached=True, first_reached_step=step)


def _milestones(stages, state, step):
    milestones = (state.body_held or state.lifted or state.separated, state.lifted,
                  (state.body_held and state.cap_held) or state.separated, state.separated)
    for (stage, stats), met in zip(stages.items(), milestones):
        if met and not stats['completed']:
            _reach(stages, stage, step)
            stats.update(completed=True, first_completed_step=step)
    _reach(stages, state.next_stage, step)


def _commands(decision):
    commands = decision['action']['commands']
    kinds = tuple(sorted((command['arm'], command['kind']) for command in commands))
    closing = set()
    for command in commands:
        values = command['values']
        if command['kind'] == 'gripper' and len(values) == 1 and values[0] == 0:
            closing.add(command['arm'])
    return kinds, closing


def _first_failed_stage(stages):
    return next((stage for stage, stats in stages.items() if not stats['completed']), 'separate_cap')


def classify(episode_rows, result):
    """Attribute an action to the stage required by the last observed state.

    Retry evidence includes observed failures, repeated attempts of a failed
    native arm/command kind within the same stage, and actions to regain a lost
    milestone. Missing observations invalidate the episode's stage statistics.
    The native scorer is read only for offline labels. Nothing here is a policy
    observation or a skill success condition.
    """
    stages = {name: _new_stage() for name in STAGES}
    decisions = []
    outcomes = {}
    resets = 0
    for row in episode_rows:
        event = row.get('event')
        if event == 'reset':
            resets += 1
        elif event == 'decision':
            decisions.append(row)
        elif event in OUTCOMES:
            outcomes.setdefault(row.get('step'), []).append(row)

    issues = []
    steps = [row.get('step') for row in decisions]
    ordered = all(type(step) is int for step in steps) and steps == list(range(1, len(steps) + 1))
    if resets != 1:
        issues.append('expected_one_native_reset')
    if not ordered or not steps or result.get('decisions') != len(steps):
        issues.append('native_decision_sequence_mismatch')
    if ordered and set(outcomes) - set(steps):
        issues.append('outcome_without_decision')

    state = MarkerState(False, False, False, False) if resets == 1 else None
    if state:
        _reach(stages, state.next_stage, 0)
    assignments = []
    pending_retries = set()
    pending_closes = set()
    previous_phase = None
    first_setback = None

    for decision in decisions if ordered else ():
        step = decision['step']
        records = outcomes.get(step, [])
        phase = state.next_stage if state is not None else None
        if phase != previous_phase:
            pending_retries.clear()
            pending_closes.clear()
        previous_phase = phase
        row = {'step': step, 'stage': phase, 'repeat': None, 'repeat_reasons': [],
               'feedback_status': None, 'lost_grasps': []}
        assignments.append(row)
        if phase is not None:
            stages[phase]['decisions'] += 1

        try:
            if len(records) != 1 or records[0]['action'] != decision['action']:
                raise ValueError('Missing or conflicting native outcome')
            outcome, = records
            after = _state(outcome)
            kinds, closing = _commands(decision)
            feedback = outcome['observation']['feedback']
            status = feedback['status']
            metrics = feedback.get('metrics', {})
            if not isinstance(status, str) or not status or not isinstance(metrics, dict):
                raise ValueError('Invalid native feedback')
            if state is not None and ((state.lifted and not after.lifted) or
                                      (state.separated and not after.separated)):
                raise ValueError('Native milestone regressed despite being sticky')
        except (KeyError, TypeError, ValueError, OverflowError, IndexError) as error:
            issues.append(f'decision_{step}: {error}')
            state = None
            continue

        row['feedback_status'] = status
        if phase is not None:
            stats = stages[phase]
            repeat = row['repeat_reasons']
            setback = []
            if stats['completed'] and phase != 'separate_cap':
                repeat.append('regain_lost_milestone')
                if len(assignments) < 2 or assignments[-2]['stage'] != phase:
                    stats['reentries'] += 1

            if kinds and kinds in pending_retries:
                repeat.append('retry_after_controller_failure')
            rejected = outcome['event'] in {'action_rejected', 'grasp_check_rejected'} or status == 'rejected'
            timed_out = outcome['event'] == 'action_timeout' or status == 'action_timeout'
            blocked = status == 'collision_blocked'
            if rejected or timed_out or blocked:
                if kinds:
                    pending_retries.add(kinds)
                setback.append('action_rejected' if rejected else 'action_timeout' if timed_out else 'collision_blocked')
                stats['planner_failures'] += bool(metrics.get('planning_failure'))
                stats['timeouts'] += timed_out
                stats['collision_blocks'] += blocked
            else:
                pending_retries.discard(kinds)

            role_states = (('body', BODY_ARM, state.body_held, after.body_held),
                           ('cap', CAP_ARM, state.cap_held, after.cap_held))
            close_repeated = False
            failed_close = False
            for role, arm, before_held, after_held in role_states:
                if before_held and not after_held:
                    row['lost_grasps'].append(role)
                if arm in closing and not before_held and not (rejected or timed_out or blocked):
                    close_repeated |= arm in pending_closes
                    if after_held:
                        pending_closes.discard(arm)
                    else:
                        pending_closes.add(arm)
                        failed_close = True
            if close_repeated:
                stats['repeated_close_decisions'] += 1
                repeat.append('repeat_failed_close')
            if failed_close:
                stats['failed_close_decisions'] += 1
                setback.append('close_without_grasp')
            if row['lost_grasps'] and not after.separated:
                stats['grasp_losses'] += 1
                setback.append('grasp_lost')
            if first_setback is None and setback:
                first_setback = {'stage': phase, 'step': step, 'reasons': setback.copy()}
            repeat.extend(setback)
            row['repeat'] = bool(repeat)
            stats['repeat_decisions'] += row['repeat']

        _milestones(stages, after, step)
        state = after

    success = result.get('success')
    if type(success) is not bool:
        issues.append('missing_native_success')
    elif success and not stages['separate_cap']['completed']:
        issues.append('native_success_without_observed_separation')
    complete = not issues
    failed_stage = _first_failed_stage(stages) if complete and not success else None
    return {'success': success, 'stage_evidence_complete': complete, 'stages': stages,
            'first_failed_stage': failed_stage,
            'first_recoverable_failure_stage': first_setback['stage'] if first_setback else None,
            'first_recoverable_failure': first_setback,
            'decisions_by_step': assignments, 'evidence_issues': issues}
