"""Aggregate episode-level stage evidence into acquisition priorities."""

import math
from collections.abc import Mapping


OPTIONAL_COUNTS = ('repeated_close_decisions', 'planner_failures', 'grasp_losses')
OPTIONAL_TIMES = ('tool_wall_s', 'repeat_tool_wall_s')


def _weights(alpha, beta):
    values = (alpha, beta)
    try:
        valid = (all(type(value) in (int, float) and value >= 0 for value in values)
                 and math.isfinite(alpha + beta) and alpha + beta > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError('alpha and beta must be finite nonnegative weights with a positive sum')
    return {'alpha': alpha, 'beta': beta}


def _nonnegative_count(value):
    return type(value) is int and value >= 0


def _nonnegative_time(value):
    try:
        return type(value) in (int, float) and value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


def _validate_stage(state, location):
    if not isinstance(state, Mapping):
        raise ValueError(f'{location} must be a mapping')
    if any(type(state.get(key)) is not bool for key in ('reached', 'completed')):
        raise ValueError(f'{location} needs Boolean stage reach and completion')
    if state['completed'] and not state['reached']:
        raise ValueError(f'{location} cannot be complete before it is reached')
    for key in ('decisions', 'repeat_decisions', *OPTIONAL_COUNTS):
        count = state.get(key)
        if key in OPTIONAL_COUNTS and count is None:
            continue
        if not _nonnegative_count(count):
            raise ValueError(f'{location}.{key} must be a nonnegative integer')
    if state['repeat_decisions'] > state['decisions']:
        raise ValueError(f'{location}.repeat_decisions exceeds the stage decision count')
    for key in OPTIONAL_TIMES:
        value = state.get(key)
        if value is not None and not _nonnegative_time(value):
            raise ValueError(f'{location}.{key} must be a finite nonnegative duration or null')


def _classified(episodes, stages):
    included, excluded = [], {'incomplete_stage_evidence': 0, 'unassigned_terminal_failure': 0}
    for index, episode in enumerate(episodes, start=1):
        if not isinstance(episode, Mapping) or any(type(episode.get(key)) is not bool for key in (
                'success', 'stage_evidence_complete')):
            raise ValueError(f'Episode {index} needs Boolean success and stage evidence completeness')
        if not episode['stage_evidence_complete']:
            excluded['incomplete_stage_evidence'] += 1
            continue
        terminal = episode.get('first_failed_stage')
        recovered = episode.get('first_recoverable_failure_stage')
        if any(stage is not None and (type(stage) is not str or stage not in stages)
               for stage in (terminal, recovered)):
            raise ValueError(f'Episode {index} names an unregistered failure stage')
        if terminal is not None and episode['success']:
            raise ValueError(f'Successful episode {index} cannot have a terminal failure stage')
        if terminal is None and not episode['success']:
            excluded['unassigned_terminal_failure'] += 1
            continue
        states = episode.get('stages')
        if not isinstance(states, Mapping) or states.keys() != stages.keys():
            raise ValueError(f'Episode {index} needs evidence for every registered stage')
        for stage, state in states.items():
            _validate_stage(state, f'Episode {index} stage {stage}')
        included.append(episode)
    return included, excluded


def _stage_metrics(cohort, stage, description):
    states = [episode['stages'][stage] for episode in cohort]
    count = len(states)
    reached = sum(state['reached'] for state in states)
    completed = sum(state['completed'] for state in states)
    first_failed = sum(episode.get('first_failed_stage') == stage for episode in cohort)
    first_recoverable = sum(episode.get('first_recoverable_failure_stage') == stage for episode in cohort)
    metrics = {
        'description': description,
        'reached_episodes': reached,
        'completed_episodes': completed,
        'first_failed_episodes': first_failed,
        'first_recoverable_failure_episodes': first_recoverable,
        'reach_rate': reached / count if count else None,
        'completion_rate_given_reached': completed / reached if reached else None,
        'first_failure_fraction': first_failed / count if count else None,
        'decisions': sum(state['decisions'] for state in states) if count else None,
        'repeat_decisions': sum(state['repeat_decisions'] for state in states) if count else None,
        'coverage': {'decisions_episodes': count, 'repeat_decisions_episodes': count},
    }
    for key in (*OPTIONAL_COUNTS, *OPTIONAL_TIMES):
        observed = [state[key] for state in states if state.get(key) is not None]
        metrics[f'{key}_observed'] = sum(observed) if observed else None
        metrics['coverage'][f'{key}_episodes'] = len(observed)
    return metrics


def _priorities(metrics, weights, classified):
    if not classified:
        return dict.fromkeys(metrics), []
    priorities = {stage: weights['alpha'] * row['first_failure_fraction']
                  + weights['beta'] * row['normalized_repeat_cost']
                  for stage, row in metrics.items()}
    return priorities, sorted(priorities, key=priorities.get, reverse=True)


def aggregate(episodes, stages, *, alpha=.5, beta=.5):
    """Rank ordered stages using terminal failure burden and repeat decisions."""
    weights = _weights(alpha, beta)
    if (not isinstance(stages, Mapping) or not stages or any(
            type(stage) is not str or not stage.strip() or type(description) is not str or not description.strip()
            for stage, description in stages.items())):
        raise ValueError('Register at least one named stage with a description')
    cohort, excluded = _classified(episodes, stages)
    metrics = {stage: _stage_metrics(cohort, stage, description) for stage, description in stages.items()}
    normalizer = max(row['repeat_decisions'] for row in metrics.values()) if cohort else None
    for row in metrics.values():
        row['normalized_repeat_cost'] = row['repeat_decisions'] / max(normalizer, 1) if cohort else None
    priorities, ranking = _priorities(metrics, weights, cohort)
    for stage, row in metrics.items():
        row['priority'] = priorities[stage]
    sensitivity = {}
    for name, alternative in (('failure_only', {'alpha': 1, 'beta': 0}), ('equal', {'alpha': .5, 'beta': .5}),
                              ('repeat_cost_only', {'alpha': 0, 'beta': 1})):
        scores, order = _priorities(metrics, alternative, cohort)
        sensitivity[name] = {'weights': alternative, 'ranking': order, 'priorities': scores}
    unclassified = sum(excluded.values())
    return {
        'valid_episodes': len(cohort) + unclassified,
        'classified_episodes': len(cohort),
        'unclassified_episodes': unclassified,
        'unclassified_by_reason': excluded,
        'weights': weights,
        'stage_metrics': metrics,
        'ranking': ranking,
        'sensitivity': sensitivity,
        'methodology': {
            'cohort': 'Only episodes with complete stage evidence and classified terminal failures are used for stage metrics.',
            'reach_rate': 'Reached episodes divided by classified valid episodes.',
            'first_failure_fraction': 'Episodes ending in failure first assigned to this stage divided by all classified valid episodes.',
            'normalized_repeat_cost': 'Stage repeat decisions divided by the largest stage total from the same cohort. Zero repeat decisions yield zero cost.',
            'repeat_cost_max_stage_decisions': normalizer,
            'priority': 'alpha times first_failure_fraction plus beta times normalized_repeat_cost.',
            'ties': 'Equal priority keeps the registered stage order.',
            'observed_totals': 'Optional measurements are summed where present. Coverage counts contributing episodes per stage.',
        },
    }
