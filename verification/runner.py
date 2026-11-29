"""Independent witness verification through the official Python Cell executor."""

from copy import deepcopy
import json
from pathlib import Path
import time

from EvoReuse.runtime.skill_cell import SIGNATURES, build_skill_cell, execute_skill, skill_status

from .split import IDENTITY, SHA256, attest_sources, digest_file, load_split


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _identity(case):
    return {key: case[key] for key in sorted(IDENTITY)}


def _check_source_evidence(skill, sources):
    """Bind the verifier's checked trace digests to the proposal's citations."""
    evidence = json.loads(skill.read('evidence.json'))
    expected = {source['episode_id']: source['trace_sha256'] for source in sources}
    if (not isinstance(evidence, dict) or not isinstance(evidence.get('source_refs'), list)
            or tuple(evidence['source_refs']) != tuple(skill.source_refs)):
        raise ValueError('Candidate evidence and skill manifest disagree about source_refs')
    citations = evidence.get('references')
    if not isinstance(citations, list) or not citations:
        raise ValueError('Candidate evidence must cite training trace cells')
    seen = set()
    for citation in citations:
        if not isinstance(citation, dict):
            raise ValueError('Malformed candidate citation')
        episode, cell = citation.get('episode_id'), citation.get('cell')
        source_digest = citation.get('source_sha256')
        if (not isinstance(episode, str) or episode not in expected or type(cell) is not int or cell < 0
                or not isinstance(source_digest, str) or not SHA256.fullmatch(source_digest)
                or citation.get('trace_sha256') != expected[episode]):
            raise ValueError('Candidate citation is not bound to its checked training trace')
        if (episode, cell) in seen:
            raise ValueError('Duplicate candidate citation')
        seen.add((episode, cell))
    if {episode for episode, _ in seen} != set(expected):
        raise ValueError('Every candidate training source must have a cited cell')


def _check_witness(value):
    if not isinstance(value, dict) or set(value) != {'checks', 'measurements'}:
        raise ValueError('Independent witness must provide checks and measurements')
    checks, measurements = value['checks'], value['measurements']
    if (not isinstance(checks, dict) or not checks
            or any(not isinstance(key, str) or type(passed) is not bool for key, passed in checks.items())
            or not isinstance(measurements, dict)):
        raise ValueError('Independent witness requires nonempty, named Boolean checks and measurements')
    return all(checks.values())


def verify_candidate(skill, split_path, output, adapter):
    """Verify candidate sources through a trusted adapter before any promotion.

    The adapter supplies `name`, `evidence_kind`, `validate_case(case)`, and
    `open(case, workspace)` returning a context-managed episode. Each episode
    supplies `toolkit`, a measured `initial_scene_sha256`, and `collect()`
    returning `(witness, trace)`. The witness has separate named Boolean checks
    and measurements. Only a trusted native adapter can mark a pass promotable.
    """
    split = load_split(split_path)
    sources = attest_sources(split, skill.source_refs)
    if not isinstance(skill.sha256, str) or not SHA256.fullmatch(skill.sha256):
        raise ValueError('Candidate lacks its frozen library SHA-256')
    _check_source_evidence(skill, sources)
    if adapter.evidence_kind not in {'native', 'synthetic'}:
        raise ValueError('Adapter evidence kind must be native or synthetic')

    definition = {stage: skill.read(stage + '.py') for stage in SIGNATURES}
    for case in split.roles['dev']:
        adapter.validate_case(deepcopy(case))
        build_skill_cell(definition, skill.arguments, case['arguments'])

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'split.json').write_bytes(split.source)
    outcomes = []
    for index, case in enumerate(split.roles['dev'], start=1):
        directory = output / f'case_{index:03d}'
        directory.mkdir()
        started = time.perf_counter()
        measured_scene = local_status = feedback = witness = trace = error = None
        passed = False
        try:
            with adapter.open(deepcopy(case), directory / 'workspace') as episode:
                measured_scene = episode.initial_scene_sha256
                if measured_scene != case['initial_scene_sha256']:
                    raise ValueError('Reset scene does not match the registered developer layout')
                result = execute_skill(episode.toolkit, definition, skill.arguments, deepcopy(case['arguments']))
                feedback = result.result
                local_status = skill_status(feedback)
                witness, trace = episode.collect()
                native_passed = _check_witness(witness)
                if not isinstance(trace, list) or not trace:
                    raise ValueError('Trusted adapter did not provide a trace')
                _write_json(directory / 'trace.json', trace)
                passed = (local_status == 'verified' and native_passed
                          and not episode.toolkit.sandbox_flags and len(episode.toolkit.turns) == 1)
        except Exception as exc:
            passed = False
            error = f'{type(exc).__name__}: {exc}'

        trace_path = directory / 'trace.json'
        outcome = {
            **_identity(case),
            'passed': passed, 'local_status': local_status, 'witness': witness, 'error': error,
            'measured_initial_scene_sha256': measured_scene,
            'trace': str(trace_path.relative_to(output)) if trace_path.is_file() else None,
            'trace_sha256': digest_file(trace_path) if trace_path.is_file() else None,
            'wall_s': time.perf_counter() - started,
        }
        _write_json(directory / 'cell_result.json', {'feedback': feedback, 'local_status': local_status})
        _write_json(directory / 'outcome.json', outcome)
        outcomes.append(outcome)

    passed = all(outcome['passed'] for outcome in outcomes)
    report = {
        'schema_version': 1, 'adapter': adapter.name, 'evidence_kind': adapter.evidence_kind,
        'skill_id': skill.skill_id, 'skill_sha256': skill.sha256,
        'split': 'split.json', 'split_sha256': split.sha256, 'training_sources': sources,
        'passed': passed, 'promotable': passed and adapter.evidence_kind == 'native',
        'split_scope': 'dev_with_registered_heldout' if split.roles['heldout'] else 'dev_only',
        'registered_heldout_cases': len(split.roles['heldout']),
        'developer_cases': len(outcomes),
        'unique_developer_layouts': len({case['initial_scene_sha256'] for case in split.roles['dev']}),
        'outcomes': outcomes,
    }
    _write_json(output / 'verification.json', report)
    return report
