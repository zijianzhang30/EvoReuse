"""Publish and search evidence-backed text candidates in a development-only catalog."""

import argparse
import json
from pathlib import Path

from EvoReuse.retrieval.search import rank_skills
from EvoReuse.skills.library import (
    MAX_SKILLS, MAX_SNAPSHOT_BYTES, SkillSummary, _digest, _directory, _is_digest,
    _json_bytes, _json_object, _publish, _read_bytes, _string, _strings, _summary,
    _write_files,
)


KIND = 'development_text_candidate_catalog'
STATUS = 'pending_independent_verification'
CATEGORIES = ('execution', 'recovery')
SCOPES = ('task_specific', 'cross_layout', 'cross_task_hypothesis')
ELIGIBILITY = ('text_only', 'candidate_for_execution')
PACKAGE_LIMITS = {'SKILL.md': 128_000, 'evidence.json': 64_000}
INDEX_FIELDS = {'skill_id', 'description', 'tags', 'sha256', 'category', 'transfer_scope',
                'representation', 'status', 'executable_eligibility', 'source_tasks'}


def _select(data, field, allowed):
    value = data.get(field)
    if value not in allowed:
        raise ValueError(f'{field} must be one of {allowed}')
    return value


def _package_digest(files):
    return _digest(_json_bytes({name: _digest(content) for name, content in files.items()}))


def _format_items(items):
    return '\n'.join(f'- {item}' for item in items)


def _make_candidate(card, synthesis_sha256):
    if not isinstance(card, dict):
        raise ValueError('A text candidate must be an object')
    summary = _summary(card, '')
    category = _select(card, 'category', CATEGORIES)
    trigger = _string(card.get('trigger'), 'trigger', 3200)
    strategy = _strings(card.get('strategy'), 'strategy', count=12, length=1600)
    witness = _string(card.get('public_witness'), 'public_witness', 3200)
    stops = _strings(card.get('stop_conditions'), 'stop_conditions', count=12, length=1600)
    if not strategy or not stops:
        raise ValueError('A text candidate needs a strategy and stop conditions')

    scope, eligibility, validation = (card.get(key) for key in (
        'transfer_scope', 'executable_eligibility', 'independent_validation',
    ))
    if not all(isinstance(item, dict) for item in (scope, eligibility, validation)):
        raise ValueError('A text candidate needs transfer scope, execution eligibility, and a validation plan')
    scope_level = _select(scope, 'level', SCOPES)
    scope_text = _string(scope.get('scope'), 'transfer scope', 2400)
    limits = _strings(scope.get('limits'), 'transfer limits', count=12, length=1200)
    eligible = _select(eligibility, 'status', ELIGIBILITY)
    eligibility_reason = _string(eligibility.get('reason'), 'execution eligibility reason', 2400)
    setup, measure, negative = (_string(validation.get(key), key, 3200) for key in (
        'setup', 'success_measure', 'negative_case',
    ))

    evidence = card.get('evidence')
    sources = card.get('source_candidates')
    if (not isinstance(evidence, list) or not 1 <= len(evidence) <= 32
            or not isinstance(sources, list) or not 1 <= len(sources) <= MAX_SKILLS):
        raise ValueError('A text candidate needs bounded evidence and synthesis sources')
    references = set()
    source_tasks = set()
    evidence_lines = []
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError('Evidence references must be objects')
        evidence_id = _string(item.get('evidence_id'), 'evidence_id', 320)
        episode_id = _string(item.get('episode_id'), 'episode_id', 320)
        task_id = _string(item.get('task_id'), 'task_id', 80)
        decision, cell = item.get('decision'), item.get('cell')
        role = _select(item, 'role', ('support', 'failure', 'counterexample'))
        observation = _string(item.get('observation'), 'observation', 2400)
        if type(decision) is not int or decision < 0 or (cell is not None and (type(cell) is not int or cell < 0)):
            raise ValueError('Evidence needs a nonnegative decision and an optional nonnegative Cell number')
        references.add(episode_id)
        source_tasks.add(task_id)
        cell_label = f', Cell {cell}' if cell is not None else ''
        evidence_lines.append(f'`{evidence_id}` · {task_id} · `{episode_id}` · decision {decision}'
                              f'{cell_label} · {role}\n  {observation}')

    meta = {**summary.as_dict(), 'category': category, 'transfer_scope': scope_level,
            'representation': 'text', 'status': STATUS, 'executable_eligibility': eligible,
            'source_tasks': sorted(source_tasks)}
    meta.pop('sha256')
    front = {**meta, 'schema_version': 1, 'source_refs': sorted(references)}
    sections = (
        f'# {summary.skill_id}\n\n{summary.description}',
        f'## When to use\n\n{trigger}',
        f'## Strategy\n\n{_format_items(strategy)}',
        f'## Public success evidence\n\n{witness}',
        f'## Stop conditions\n\n{_format_items(stops)}',
        f'## Transfer scope\n\n{scope_text}\n\n{_format_items(limits)}'.rstrip(),
        f'## Executable eligibility\n\n{eligibility_reason}',
        f'## Independent validation plan\n\n{_format_items((setup, measure, negative))}',
        f'## Source evidence\n\n{_format_items(evidence_lines)}',
    )
    markdown = b'---\n' + _json_bytes(front) + b'\n---\n\n' + '\n\n'.join(sections).encode('utf-8') + b'\n'
    record = {'schema_version': 1, 'skill_id': summary.skill_id, 'partition': 'development',
              'representation': 'text', 'status': STATUS, 'synthesis_sha256': synthesis_sha256,
              'source_refs': sorted(references), 'source_candidates': sources, 'evidence': evidence,
              'transfer_scope': scope, 'executable_eligibility': eligibility, 'independent_validation': validation}
    files = {'SKILL.md': markdown, 'evidence.json': _json_bytes(record)}
    if any(len(data) > PACKAGE_LIMITS[name] for name, data in files.items()):
        raise ValueError(f'Text candidate {summary.skill_id} exceeds the skill package size limit')
    return {**meta, 'sha256': _package_digest(files)}, files


def load_catalog(directory):
    directory = Path(directory)
    _directory(directory)
    _directory(directory / 'skills')
    index = _json_object(_read_bytes(directory / 'index.json', MAX_SNAPSHOT_BYTES), 'index.json')
    digest = index.pop('sha256', None)
    entries = index.get('skills')
    if (set(index) != {'schema_version', 'kind', 'partition', 'synthesis_sha256', 'skills'}
            or type(index.get('schema_version')) is not int or index['schema_version'] != 1
            or index.get('kind') != KIND or index.get('partition') != 'development'
            or not _is_digest(index.get('synthesis_sha256')) or digest != _digest(_json_bytes(index))
            or not isinstance(entries, list) or len(entries) > MAX_SKILLS):
        raise ValueError('Invalid development text catalog index')
    ids = []
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != INDEX_FIELDS or not _is_digest(entry['sha256'])
                or entry['representation'] != 'text' or entry['status'] != STATUS):
            raise ValueError('Invalid index entry for a development text candidate')
        _select(entry, 'category', CATEGORIES)
        _select(entry, 'transfer_scope', SCOPES)
        _select(entry, 'executable_eligibility', ELIGIBILITY)
        if not _strings(entry['source_tasks'], 'source_tasks', count=32, length=80):
            raise ValueError('Text catalog entry needs at least one source task')
        ids.append(_summary(entry, entry['sha256']).skill_id)
    if ids != sorted(set(ids)):
        raise ValueError('Text catalog requires one candidate version per skill ID')
    return {**index, 'sha256': digest}


def export_synthesis(synthesis, output):
    """Atomically publish one catalog. Repeating identical input verifies the existing output."""
    output = Path(output).absolute()
    raw = _read_bytes(Path(synthesis), 4_000_000)
    data = _json_object(raw, 'accepted synthesis')
    cards = data.get('candidates')
    if (type(data.get('schema_version')) is not int or data['schema_version'] != 1
            or data.get('partition') != 'development' or data.get('stage') != 'synthesis'
            or not isinstance(cards, list) or len(cards) > MAX_SKILLS):
        raise ValueError('Expected an accepted development synthesis')
    digest = _digest(raw)
    packages = [_make_candidate(card, digest) for card in cards]
    packages.sort(key=lambda package: package[0]['skill_id'])
    entries = [entry for entry, _ in packages]
    if len({entry['skill_id'] for entry in entries}) != len(entries):
        raise ValueError('Expected unique synthesized skill IDs')
    manifest = {'schema_version': 1, 'kind': KIND, 'partition': 'development',
                'synthesis_sha256': digest, 'skills': entries}
    index = {**manifest, 'sha256': _digest(_json_bytes(manifest))}
    index_data = _json_bytes(index)
    if len(index_data) > MAX_SNAPSHOT_BYTES:
        raise ValueError('Text catalog index exceeds its size limit')

    def build(stage):
        skill_dir = stage / 'skills'
        skill_dir.mkdir()
        for entry, content in packages:
            _write_files(skill_dir / entry['sha256'], content)
        skill_dir.chmod(0o555)
        _write_files(stage, {'index.json': index_data})

    try:
        _publish(output, build)
    except FileExistsError:
        if load_catalog(output) != index:
            raise ValueError('A different text catalog already exists; choose a new destination') from None
        for entry in entries:
            _read_package(output, entry)
    return index


def search_text_candidates(directory, query, limit=5, *, category=None):
    entries = {entry['sha256']: entry for entry in load_catalog(directory)['skills']
               if category is None or entry['category'] == category}
    summaries = [SkillSummary(entry['skill_id'], entry['description'],
                              (*entry['tags'], entry['category'], *entry['source_tasks']), digest)
                 for digest, entry in entries.items()]
    return tuple(entries[item.sha256] for item in rank_skills(summaries, query, limit))


def _read_package(directory, entry):
    package = Path(directory) / 'skills' / entry['sha256']
    _directory(package)
    files = {name: _read_bytes(package / name, limit) for name, limit in PACKAGE_LIMITS.items()}
    if _package_digest(files) != entry['sha256']:
        raise ValueError(f'Text candidate package hash mismatch: {package}')
    return files


def inspect_text_candidate(directory, skill_id):
    for entry in load_catalog(directory)['skills']:
        if skill_id in (entry['skill_id'], entry['sha256']):
            files = _read_package(directory, entry)
            return {**entry, 'skill_markdown': files['SKILL.md'].decode('utf-8'),
                    'evidence': _json_object(files['evidence.json'], 'evidence.json')}
    raise KeyError(skill_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--synthesis', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    search = commands.add_parser('search')
    search.add_argument('--library', type=Path, required=True)
    search.add_argument('--query', required=True)
    search.add_argument('--limit', type=int, default=5)
    search.add_argument('--category', choices=CATEGORIES)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('--library', type=Path, required=True)
    inspect.add_argument('--skill-id', required=True)
    args = parser.parse_args()
    if args.command == 'export':
        result = export_synthesis(args.synthesis, args.output)
    elif args.command == 'search':
        result = search_text_candidates(args.library, args.query, args.limit, category=args.category)
    else:
        result = inspect_text_candidate(args.library, args.skill_id)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
