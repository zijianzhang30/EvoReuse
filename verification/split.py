"""Parse and attest development-only evaluation assignments."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


ROLES = ('train', 'dev', 'heldout')
IDENTITY = {'episode_id', 'task_id', 'seed', 'layout_id', 'initial_scene_sha256'}
EXTRA = {'train': {'trace_path', 'trace_sha256'}, 'dev': {'arguments', 'witness'}, 'heldout': set()}
SHA256 = re.compile(r'[0-9a-f]{64}\Z')


@dataclass(frozen=True)
class Split:
    directory: Path
    source: bytes
    sha256: str
    roles: dict


def digest_file(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(64 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def _unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError('Duplicate key in split manifest')
    return result


def _invalid_constant(value):
    raise ValueError(f'Nonfinite JSON constant in split manifest: {value}')


def _identifier(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip() == value


def _validate_case(case, role):
    if not isinstance(case, dict) or set(case) != IDENTITY | EXTRA[role]:
        raise ValueError(f'{role} row requires exactly {sorted(IDENTITY | EXTRA[role])}')
    if not all(_identifier(case[key]) for key in ('episode_id', 'task_id', 'layout_id')):
        raise ValueError(f'{role} row requires nonempty episode_id, task_id and layout_id')
    if type(case['seed']) is not int or case['seed'] < 0:
        raise ValueError(f'{role} seed must be a nonnegative integer')
    if not isinstance(case['initial_scene_sha256'], str) or not SHA256.fullmatch(case['initial_scene_sha256']):
        raise ValueError(f'{role} row requires a measured initial-scene SHA-256')
    if role == 'train':
        if not _identifier(case['trace_path']) or Path(case['trace_path']).is_absolute():
            raise ValueError('Training trace_path must be relative to the split directory')
        if not isinstance(case['trace_sha256'], str) or not SHA256.fullmatch(case['trace_sha256']):
            raise ValueError('Training trace_sha256 must be a SHA-256')
    if role == 'dev' and (not isinstance(case['arguments'], dict) or not isinstance(case['witness'], dict)
                          or not case['witness']):
        raise ValueError('Developer cases need arguments and an independent witness specification')


def load_split(path, *, require_heldout=False):
    """Validate assignment identities without opening dev or held-out artifacts.

    Developer-only verification may run before a held-out layout can be
    registered. Scored comparison entry points should require that split.
    """
    path = Path(path)
    source = path.read_bytes()
    payload = json.loads(source.decode('utf-8'), object_pairs_hook=_unique_object,
                         parse_constant=_invalid_constant)
    if (not isinstance(payload, dict) or set(payload) != {'schema_version', *ROLES}
            or type(payload['schema_version']) is not int or payload['schema_version'] != 1):
        raise ValueError('Expected split schema_version=1 with train, dev and heldout partitions')
    ids, assignments, layouts, scene_roles = set(), {}, {}, {}
    for role in ROLES:
        rows = payload[role]
        if not isinstance(rows, list):
            raise ValueError(f'{role} must be a case list')
        if not rows and (role != 'heldout' or require_heldout):
            raise ValueError(f'{role} must be a nonempty case list')
        for case in rows:
            _validate_case(case, role)
            episode = case['episode_id']
            if episode in ids:
                raise ValueError(f'Duplicate episode_id across the split: {episode}')
            ids.add(episode)
            assignment = (case['task_id'], case['seed'], case['layout_id'])
            layout = (case['task_id'], case['layout_id'])
            scene = case['initial_scene_sha256']
            for previous, key, label in (
                (assignments, assignment, 'task/seed/layout'),
                (layouts, layout, 'task/layout'),
                (scene_roles, scene, 'measured scene fingerprint'),
            ):
                if previous.setdefault(key, role) != role:
                    raise ValueError(f'{label} crosses split partitions: {key}')
    return Split(path.resolve().parent, source, hashlib.sha256(source).hexdigest(),
                 {role: tuple(payload[role]) for role in ROLES})


def attest_sources(split, source_refs):
    """Resolve every cited source to a hashed, accessible training artifact."""
    refs = tuple(source_refs)
    if not refs or any(not _identifier(ref) for ref in refs) or len(set(refs)) != len(refs):
        raise ValueError('Candidate source_refs must identify distinct training episodes')
    train = {row['episode_id']: row for row in split.roles['train']}
    records = []
    for ref in refs:
        if ref not in train:
            raise ValueError(f'Unknown or non-training candidate source: {ref}')
        source = train[ref]
        trace = (split.directory / source['trace_path']).resolve()
        if not trace.is_relative_to(split.directory) or not trace.is_file():
            raise ValueError(f'Training trace escapes the split directory or is unavailable: {ref}')
        if digest_file(trace) != source['trace_sha256']:
            raise ValueError(f'Training trace hash does not match the manifest: {ref}')
        records.append(dict(source))
    return records
