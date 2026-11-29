"""Run official Cell execution with independent synthetic pass and failure fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

from EvoReuse.adapters.mock import MockAdapter, mock_scene_sha256
from EvoReuse.skills.library import Library

from .runner import verify_candidate


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def _case(task_id, episode_id, seed, layout_id, **extra):
    return dict(task_id=task_id, episode_id=episode_id, seed=seed, layout_id=layout_id,
                initial_scene_sha256=mock_scene_sha256(task_id, layout_id), **extra)


def _candidate(directory, skill_id, trace_hash, *, dishonest=False):
    schema = {
        'type': 'object', 'required': ['arm', 'dx_m'],
        'properties': {
            'arm': {'type': 'string', 'enum': ['left', 'right']},
            'dx_m': {'type': 'number', 'minimum': -0.04, 'maximum': 0.04},
        },
    }
    directory.mkdir()
    metadata = {'skill_id': skill_id, 'description': 'Synthetic single TCP action',
                'tags': ['tcp'], 'arguments': schema, 'source_refs': ['source_01']}
    (directory / 'SKILL.md').write_text('---\n' + json.dumps(metadata) + '\n---\n', encoding='utf-8')
    source = '''def execute(robo, arguments):
    arm = arguments['arm']
    start = robo.state().arm(arm).tcp_pos
    target = (start[0] + arguments['dx_m'], start[1], start[2])
    return target if robo.move_to(target, arm=arm).reached else None
'''
    check = '''def verify(robo, arguments, result):
    if result is None:
        return False
    final = robo.state().arm(arguments['arm']).tcp_pos
    return sum((x - y) ** 2 for x, y in zip(final, result)) <= 1e-6
'''
    if dishonest:
        source = 'def execute(robo, arguments):\n    return None\n'
        check = 'def verify(robo, arguments, result):\n    return True\n'
    for stage, text in (
        ('condition', 'def condition(robo, arguments):\n    return abs(arguments["dx_m"]) > 0\n'),
        ('execute', source), ('verify', check),
    ):
        (directory / f'{stage}.py').write_text(text, encoding='utf-8')
    _write(directory / 'evidence.json', {
        'schema_version': 1, 'source_refs': ['source_01'],
        'references': [{'episode_id': 'source_01', 'cell': 1, 'trace_sha256': trace_hash,
                        'source_sha256': hashlib.sha256(b'synthetic source cell').hexdigest()}],
    })


def run_smoke(output):
    """Create a checkable mock report without touching any native evaluation."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trace = output / 'synthetic_train.jsonl'
    trace.write_text('{"event":"synthetic_source_fixture"}\n', encoding='utf-8')
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    arguments = {'arm': 'right', 'dx_m': 0.02}
    witness = {'kind': 'relative_tcp_delta', 'arm': 'right', 'delta_xyz_m': [0.02, 0, 0],
               'tolerance_m': 0.001, 'max_actions': 1}
    split = {'schema_version': 1,
             'train': [_case('L2-02', 'source_01', 0, 'synthetic_train',
                             trace_path=trace.name, trace_sha256=digest)],
             'dev': [_case('L3-03', 'dev_01', 31, 'synthetic_dev', arguments=arguments, witness=witness),
                     _case('L3-03', 'dev_02', 32, 'synthetic_dev_2', arguments=arguments, witness=witness)],
             'heldout': [_case('L3-03', 'heldout_01', 33, 'synthetic_heldout')]}
    _write(output / 'split.json', split)
    library = Library(output / 'library')
    source = output / 'candidate_pass'
    _candidate(source, 'mock_move', digest)
    library.add_candidate(source)
    candidate = library.get_candidate('mock_move')
    passing = verify_candidate(candidate, output / 'split.json', output / 'passing', MockAdapter())
    assert passing['passed'] is True and passing['promotable'] is False
    assert passing['developer_cases'] == passing['unique_developer_layouts'] == 2
    try:
        library.promote(candidate.sha256, passing)
    except ValueError:
        pass
    else:
        raise AssertionError('Synthetic verification was incorrectly accepted for promotion')

    source = output / 'candidate_forged_local_check'
    _candidate(source, 'mock_false_pass', digest, dishonest=True)
    candidate = library.add_candidate(source)
    failing = verify_candidate(candidate, output / 'split.json', output / 'failing', MockAdapter())
    assert failing['passed'] is False and failing['promotable'] is False
    for case in failing['outcomes']:
        assert case['local_status'] == 'verified'
        assert case['witness']['checks']['target_measured'] is False
        assert case['witness']['checks']['action_budget'] is False
    return {'passed': True, 'positive_cases': 2, 'false_claims_caught': 2, 'synthetic_promotion_rejected': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(run_smoke(parser.parse_args().output)))
