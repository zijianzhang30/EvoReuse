"""Rank L2-01 acquisition opportunities from closed, registered development episodes."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from .marker_stages import OUTCOMES, STAGES, classify
from .ranking import aggregate


SCHEMA_VERSION = 1
TASK = 'L2-01'
NATIVE_TASK = {'l2_01_p01': 'L2-01_v3', 'baseline': 'L2-01'}
EVIDENCE_FILES = ('episode.jsonl', 'calls.jsonl', 'result.json', 'generation.json', 'evoreuse.json')
DIGEST = re.compile(r'[a-f0-9]{64}\Z')
NATIVE_COMMAND_KINDS = {'move_to': 'cartesian_pose', 'move_joints': 'joint_position',
                        'set_gripper': 'gripper', 'gripper': 'gripper'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_manifest(manifest_path):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    _require(type(manifest.get('schema_version')) is int and manifest['schema_version'] == SCHEMA_VERSION
             and manifest.get('task_id') == TASK and manifest.get('role') == 'development',
             'Expected a registered L2-01 development manifest')
    geometry = manifest.get('layout_fingerprints')
    entries = manifest.get('episodes')
    _require(isinstance(geometry, dict) and bool(geometry) and set(geometry) <= set(NATIVE_TASK)
             and all(isinstance(v, str) and DIGEST.fullmatch(v) for v in geometry.values())
             and len(set(geometry.values())) == len(geometry), 'Register distinct native development layouts')
    _require(isinstance(entries, list) and bool(entries), 'Register at least one development episode')
    ids, blocks = set(), set()
    for entry in entries:
        identifier, relative, layout = entry['episode_id'], Path(entry['archive']), entry['layout_id']
        fingerprints = entry['sha256']
        _require(isinstance(identifier, str) and identifier.startswith(TASK+'_')
                 and Path(identifier).name == identifier and identifier not in ids
                 and not relative.is_absolute() and '..' not in relative.parts and relative.name == identifier
                 and layout in geometry and entry['arm'] in {'A', 'B', 'C', 'D'}
                 and type(entry['seed']) is int and entry['seed'] >= 0
                 and set(fingerprints) == set(EVIDENCE_FILES)
                 and all(isinstance(v, str) and DIGEST.fullmatch(v) for v in fingerprints.values()),
                 'Malformed or duplicate development episode registration')
        block = (layout, entry['seed'], entry['arm'])
        _require(block not in blocks, 'Duplicate layout, seed and arm in the development manifest')
        ids.add(identifier)
        blocks.add(block)
    return manifest, sha256(raw).hexdigest()


def _record(archive, entry, scene_hash):
    files = {}
    for name in EVIDENCE_FILES:
        raw = (archive / name).read_bytes()
        _require(sha256(raw).hexdigest() == entry['sha256'][name], f'{archive.name}: {name} hash differs')
        files[name] = raw
    metadata, result, generation = (json.loads(files[name]) for name in (
        'evoreuse.json', 'result.json', 'generation.json',
    ))
    _require(all(metadata.get(k) == entry[k] for k in ('layout_id', 'seed', 'arm'))
             and metadata.get('scene_sha256') == scene_hash
             and result.get('task_id') == NATIVE_TASK[entry['layout_id']],
             f'{archive.name}: dataset identity differs from the development manifest')
    telemetry = generation.get('model_telemetry') or {}
    data = {'episode_id': archive.name, 'task_id': TASK, 'layout_id': entry['layout_id'],
            'scene_sha256': scene_hash, 'seed': entry['seed'], 'archive_arm': entry['arm'],
            'trace_sha256': entry['sha256']['calls.jsonl'], 'episode_sha256': entry['sha256']['episode.jsonl'],
            'archive': entry['archive'],
            'effective_model': telemetry.get('models'), 'effective_effort': telemetry.get('reasoning_efforts')}
    valid = (result.get('evaluation_validity') == 'valid' and type(result.get('success')) is bool
             and result.get('status') == 'finished' and generation.get('runtime') == 'codex'
             and type(result.get('executed_actions')) is int and result['executed_actions'] > 0
             and data['effective_model'] == ['gpt-6.2-sol'] and data['effective_effort'] == ['xhigh'])
    if not valid:
        return {**data, 'excluded': 'No valid, active, completed episode with attested model settings'}
    rows = [json.loads(line) for line in files['episode.jsonl'].splitlines() if line]
    classified = classify(rows, result)
    calls = [json.loads(line) for line in files['calls.jsonl'].splitlines() if line]
    classified['tool_wall_covered'] = _add_tool_wall(classified, rows, calls)
    return {**data, **classified}


def _add_tool_wall(classified, episode_rows, ledger):
    """Join each native decision to a controller ledger record or leave durations missing."""
    assignments = classified.get('decisions_by_step', [])
    if not classified['stage_evidence_complete'] or not assignments:
        return False
    outcomes = [row for row in episode_rows if row.get('event') in OUTCOMES]
    calls = [row for row in ledger if row.get('stateful') and row.get('summary', {}).get('status')]
    if len(calls) != len(outcomes) or len(outcomes) != len(assignments):
        return False
    for row, phase, call in zip(outcomes, assignments, calls):
        commands = row.get('action', {}).get('commands', [])
        seconds = call.get('elapsed_s')
        command_matches = len(commands) == 1 and commands[0]['kind'] == NATIVE_COMMAND_KINDS.get(call['tool'])
        feedback_matches = call['summary']['status'] == row.get('observation', {}).get('feedback', {}).get('status')
        if (not command_matches or not feedback_matches or phase['step'] != row['step']
                or type(seconds) not in (float, int) or not isfinite(seconds) or seconds < 0):
            return False
    for stats in classified['stages'].values():
        stats.update(tool_wall_s=0., repeat_tool_wall_s=0.)
    for phase, call in zip(assignments, calls):
        stats = classified['stages'][phase['stage']]
        stats['tool_wall_s'] += call['elapsed_s']
        if phase['repeat']:
            stats['repeat_tool_wall_s'] += call['elapsed_s']
    return True


def analyze(manifest_path, *, project_root=None, archive_root=None, alpha=.5, beta=.5):
    manifest, manifest_hash = _load_manifest(Path(manifest_path))
    project = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    collection = Path(archive_root).resolve() if archive_root else project
    eligible, excluded = [], []
    for entry in manifest['episodes']:
        archive_name = entry['episode_id'] if archive_root else entry['archive']
        archive = (collection / archive_name).resolve()
        _require(archive.is_relative_to(collection), 'Episode archive resolves outside the registered collection')
        record = _record(archive, entry, manifest['layout_fingerprints'][entry['layout_id']])
        (excluded if 'excluded' in record else eligible).append(record)

    def score(rows):
        return aggregate(rows, STAGES, alpha=alpha, beta=beta)

    baseline = [row for row in eligible if row['archive_arm'] == 'A']
    return {'schema_version': SCHEMA_VERSION, 'kind': 'l2-01-bottleneck-analysis', 'task_id': TASK,
            'role': 'development', 'source_manifest_sha256': manifest_hash, 'primary_cohort': 'v0',
            'layout_fingerprints': manifest['layout_fingerprints'],
            'primary_episode_ids': [row['episode_id'] for row in baseline],
            'analysis': score(baseline),
            'cohort_analyses': {
                'v0_by_layout': {layout: score([r for r in baseline if r['layout_id'] == layout])
                                 for layout in manifest['layout_fingerprints']},
                'all_archived_arms': score(eligible),
            },
            'episodes': eligible, 'excluded_episodes': excluded,
            'method': {
                'primary_cohort': 'Unassisted V0 episodes only. Other arms are a descriptive sensitivity check.',
                'stage_evidence': 'Offline native assessment and controller events. No raw oracle state is passed to the policy.',
                'repeat_decision': 'A logged rejection, timeout, collision block, failed close, lost grasp, '
                                   'same-arm same-kind retry after a controller failure, or action to regain a milestone. '
                                   'Each decision is counted at most once.',
                'first_observed_setback': 'First recorded action failure or grasp loss. It is separate from the first '
                                          'incomplete stage of a failed episode used for F.',
                'stage_llm_cost': None,
                'stage_llm_cost_reason': 'Recorded provider requests do not identify one physical phase each.',
                'test_layout': 'These previously inspected physical layouts are development data for this method.',
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path, help='Alternative root that contains each registered episode ID')
    parser.add_argument('--alpha', type=float, default=.5)
    parser.add_argument('--beta', type=float, default=.5)
    args = parser.parse_args()
    if not all(isfinite(v) and v >= 0 for v in (args.alpha, args.beta)) or args.alpha + args.beta <= 0:
        parser.error('Set finite nonnegative weights with a positive sum')
    report = analyze(args.manifest, archive_root=args.archive_root, alpha=args.alpha, beta=args.beta)
    with args.out.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
