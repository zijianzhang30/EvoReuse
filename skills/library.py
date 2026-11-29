"""Local content-addressed skill storage and verified, read-only snapshots."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import mkdtemp

from EvoReuse.retrieval.search import rank_skills


SKILL_FILES = {
    'SKILL.md': 24_000,
    'execute.py': 12_000,
    'condition.py': 12_000,
    'verify.py': 12_000,
    'evidence.json': 64_000,
}
VERIFICATION_FILE = 'verification.json'
MAX_SKILLS = 256
MAX_REPORT_BYTES = 256_000
MAX_SNAPSHOT_BYTES = 512_000
SCHEMA_VERSION = 1
SKILL_ID = re.compile(r'[a-z][a-z0-9_-]{0,63}\Z')
DIGEST = re.compile(r'[0-9a-f]{64}\Z')


def _digest(data):
    return sha256(data).hexdigest()


def _json_bytes(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(',', ':')).encode('utf-8')
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError('Expected finite JSON data') from error


def _json_object(text, name):
    def unique_pairs(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f'{name} contains duplicate key {key!r}')
            fields[key] = value
        return fields

    def check(value, depth=0):
        if depth > 20:
            raise ValueError(f'{name} exceeds the JSON nesting limit')
        if isinstance(value, (dict, list)):
            for child in (value.values() if isinstance(value, dict) else value):
                check(child, depth + 1)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f'{name} contains a nonfinite number')

    try:
        data = json.loads(text, object_pairs_hook=unique_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f'{name} must be a finite UTF-8 JSON object') from error
    if not isinstance(data, dict):
        raise ValueError(f'{name} must be a JSON object')
    check(data)
    return data


def _directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f'Expected a real directory: {path}')


def _read_bytes(path, limit):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'Expected a regular skill file: {path}')
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f'Expected a nonempty regular file no larger than {limit} bytes: {path}')
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f'File exceeded its size limit while reading: {path}')
    return data


def _string(value, name, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'{name} must be nonempty text of at most {limit} characters')
    return value


def _strings(value, name, *, count, length):
    if not isinstance(value, list) or len(value) > count:
        raise ValueError(f'{name} must be a list of at most {count} strings')
    items = tuple(_string(item, name, length) for item in value)
    if len(set(items)) != len(items):
        raise ValueError(f'{name} cannot contain duplicate values')
    return items


def _identifier(value):
    if not isinstance(value, str) or SKILL_ID.fullmatch(value) is None:
        raise ValueError('skill_id must be a lowercase identifier of at most 64 characters')
    return value


def _is_digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


@dataclass(frozen=True)
class SkillSummary:
    skill_id: str
    description: str
    tags: tuple[str, ...]
    sha256: str

    def as_dict(self):
        return dict(skill_id=self.skill_id, description=self.description, tags=list(self.tags), sha256=self.sha256)


@dataclass(frozen=True)
class Skill(SkillSummary):
    path: Path
    notes: str
    source_refs: tuple[str, ...]
    _arguments: dict = field(repr=False, compare=False)
    _content: dict[str, bytes] = field(repr=False, compare=False)

    @property
    def arguments(self):
        return deepcopy(self._arguments)

    def read(self, filename):
        """Return the checked UTF-8 contents of a declared package file."""
        if filename not in self._content:
            raise ValueError(f'Unknown skill package file: {filename}')
        return self._content[filename].decode('utf-8')


def _summary(fields, digest):
    return SkillSummary(_identifier(fields.get('skill_id')),
                        _string(fields.get('description'), 'description', 320),
                        _strings(fields.get('tags'), 'tags', count=16, length=48), digest)


def _manifest(data):
    try:
        lines = data.decode('utf-8').splitlines()
    except UnicodeDecodeError as error:
        raise ValueError('SKILL.md must be UTF-8') from error
    if not lines or lines[0] != '---' or '---' not in lines[1:]:
        raise ValueError('SKILL.md requires JSON front matter between --- lines')
    end = lines.index('---', 1)
    front = '\n'.join(lines[1:end])
    if len(front.encode('utf-8')) > 12_000:
        raise ValueError('SKILL.md front matter exceeds 12 KB')
    fields = _json_object(front, 'SKILL.md front matter')
    required = {'skill_id', 'description', 'tags', 'arguments'}
    if not required <= fields.keys() or fields.keys() - (required | {'notes', 'source_refs'}):
        raise ValueError('Invalid SKILL.md manifest fields')
    arguments = fields['arguments']
    if not isinstance(arguments, dict) or arguments.get('type') != 'object':
        raise ValueError('arguments must be an object JSON Schema')
    notes = fields.get('notes', '\n'.join(lines[end + 1:]).strip())
    if notes:
        _string(notes, 'notes', 8_000)
    if not isinstance(notes, str):
        raise ValueError('notes must be text')
    refs = _strings(fields.get('source_refs', []), 'source_refs', count=24, length=320)
    return fields, arguments, notes, refs


def _passed_outcome(row):
    if not isinstance(row, dict) or row.get('passed') is not True or row.get('local_status') != 'verified':
        return False
    witness = row.get('witness')
    if not isinstance(witness, dict) or not isinstance(witness.get('measurements'), dict):
        return False
    checks = witness.get('checks')
    return (isinstance(row.get('episode_id'), str) and bool(row['episode_id'])
            and _is_digest(row.get('initial_scene_sha256'))
            and row.get('measured_initial_scene_sha256') == row['initial_scene_sha256']
            and _is_digest(row.get('trace_sha256'))
            and isinstance(checks, dict) and bool(checks) and all(value is True for value in checks.values()))


def _verification(data, digest, skill_id):
    report = _json_object(data, VERIFICATION_FILE)
    outcomes = report.get('outcomes')
    if (type(report.get('schema_version')) is not int or report['schema_version'] != SCHEMA_VERSION
            or report.get('passed') is not True or report.get('promotable') is not True
            or report.get('evidence_kind') != 'native' or report.get('skill_sha256') != digest
            or report.get('skill_id') != skill_id
            or not _is_digest(report.get('split_sha256')) or not isinstance(outcomes, list) or not outcomes
            or type(report.get('developer_cases')) is not int or report['developer_cases'] != len(outcomes)
            or not all(_passed_outcome(row) for row in outcomes)
            or len({row['episode_id'] for row in outcomes}) != len(outcomes)):
        raise ValueError('Promotion requires all passing native outcomes bound to the exact skill and split')
    return report


def _load_skill(path, *, expected=None, verification_sha256=None):
    _directory(path)
    content = {name: _read_bytes(path / name, limit) for name, limit in SKILL_FILES.items()}
    digest = _digest(_json_bytes({name: _digest(data) for name, data in content.items()}))
    if expected is not None and digest != expected:
        raise ValueError(f'Skill content hash mismatch: {path}')
    fields, arguments, notes, refs = _manifest(content['SKILL.md'])
    summary = _summary(fields, digest)
    _json_object(content['evidence.json'], 'evidence.json')
    from EvoReuse.runtime.skill_cell import validate_source

    for stage in ('condition', 'execute', 'verify'):
        filename = f'{stage}.py'
        validate_source(stage, content[filename].decode('utf-8'))
    if verification_sha256 is not None:
        data = _read_bytes(path / VERIFICATION_FILE, MAX_REPORT_BYTES)
        if _digest(data) != verification_sha256:
            raise ValueError(f'Verification report hash mismatch: {path}')
        _verification(data, digest, summary.skill_id)
        content[VERIFICATION_FILE] = data
    return Skill(summary.skill_id, summary.description, summary.tags, digest, path, notes, refs, arguments, content)


def _write_files(path, files):
    path.mkdir(exist_ok=True)
    for name, data in files.items():
        target = path / name
        target.write_bytes(data)
        target.chmod(0o444)
    path.chmod(0o555)


def _publish(destination, build):
    """Install a completed directory in one rename. Keep previous data on failure."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    _directory(destination.parent)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    stage = Path(mkdtemp(prefix='.stage-', dir=destination.parent))
    try:
        build(stage)
        try:
            stage.rename(destination)
        except OSError as error:
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY} or destination.exists() or destination.is_symlink():
                raise FileExistsError(destination) from error
            raise
    finally:
        if stage.exists():
            stage.chmod(0o755)
            for path in stage.rglob('*'):
                if path.is_dir():
                    path.chmod(0o755)
            shutil.rmtree(stage)


@dataclass(frozen=True)
class Snapshot:
    path: Path
    sha256: str
    skills: tuple[SkillSummary, ...]
    _verification_digests: tuple[str, ...] = field(repr=False)

    def search(self, query, limit=5):
        """Rank verified summaries only. Code and evidence are loaded by get()."""
        return rank_skills(self.skills, query, limit)

    def get(self, skill_id):
        for item, verification_digest in zip(self.skills, self._verification_digests):
            if item.skill_id == skill_id:
                path = self.path / 'skills' / item.sha256
                skill = _load_skill(path, expected=item.sha256, verification_sha256=verification_digest)
                if skill.skill_id != item.skill_id or skill.description != item.description or skill.tags != item.tags:
                    raise ValueError(f'Snapshot metadata differs from package: {skill_id}')
                return skill
        raise KeyError(skill_id)


def load_snapshot(path):
    """Open a frozen verified index without loading the executable skill packages."""
    path = Path(path).absolute()
    _directory(path)
    _directory(path / 'skills')
    manifest = _json_object(_read_bytes(path / 'snapshot.json', MAX_SNAPSHOT_BYTES), 'snapshot.json')
    digest = manifest.pop('sha256', None)
    entries = manifest.get('skills')
    if (set(manifest) != {'schema_version', 'kind', 'skills'}
            or type(manifest.get('schema_version')) is not int or manifest['schema_version'] != SCHEMA_VERSION
            or manifest.get('kind') != 'verified_snapshot' or digest != _digest(_json_bytes(manifest))
            or not isinstance(entries, list) or len(entries) > MAX_SKILLS):
        raise ValueError('Invalid verified snapshot index')
    summaries, reports = [], []
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {'skill_id', 'description', 'tags', 'sha256', 'verification_sha256'}
                or not _is_digest(entry['sha256']) or not _is_digest(entry['verification_sha256'])):
            raise ValueError('Invalid verified snapshot entry')
        item = _summary(entry, entry['sha256'])
        package = path / 'skills' / item.sha256
        _directory(package)
        verification = _read_bytes(package / VERIFICATION_FILE, MAX_REPORT_BYTES)
        if _digest(verification) != entry['verification_sha256']:
            raise ValueError(f'Verification report hash mismatch: {package}')
        _verification(verification, item.sha256, item.skill_id)
        summaries.append(item)
        reports.append(entry['verification_sha256'])
    ids = [item.skill_id for item in summaries]
    if ids != sorted(set(ids)):
        raise ValueError('Snapshot must contain unique skill IDs sorted by identifier')
    return Snapshot(path, digest, tuple(summaries), tuple(reports))


class Library:
    """Mutable development catalog. Evaluation should receive a Snapshot only."""

    def __init__(self, root):
        self.root = Path(root).absolute()

    def _locate(self, collection, skill_id):
        _directory(self.root)
        root = self.root / collection
        _directory(root)
        if _is_digest(skill_id):
            return root / skill_id
        _identifier(skill_id)
        matches = []
        for path in self._package_paths(collection):
            _directory(path)
            fields, _, _, _ = _manifest(_read_bytes(path / 'SKILL.md', SKILL_FILES['SKILL.md']))
            if fields['skill_id'] == skill_id:
                matches.append(path)
        if len(matches) != 1:
            raise KeyError(f'{skill_id}: expected one {collection} version, found {len(matches)}; use a content hash')
        return matches[0]

    def _package_paths(self, collection):
        if self.root.exists() or self.root.is_symlink():
            _directory(self.root)
        root = self.root / collection
        if not root.exists() and not root.is_symlink():
            return []
        _directory(root)
        paths = []
        for path in root.iterdir():
            if _is_digest(path.name):
                paths.append(path)
                if len(paths) > MAX_SKILLS:
                    raise ValueError(f'{collection} exceeds {MAX_SKILLS} stored skill versions')
        return sorted(paths)

    def add_candidate(self, source):
        skill = _load_skill(Path(source).absolute())
        if self.root.exists() or self.root.is_symlink():
            _directory(self.root)
        destination = self.root / 'candidates' / skill.sha256
        try:
            _publish(destination, lambda stage: _write_files(stage, skill._content))
        except FileExistsError:
            pass  # Equal content is idempotent. Always validate the existing files.
        return _load_skill(destination, expected=skill.sha256)

    def get_candidate(self, skill_id):
        path = self._locate('candidates', skill_id)
        return _load_skill(path, expected=path.name)

    def get_verified(self, skill_id):
        path = self._locate('verified', skill_id)
        _directory(path)
        digest = _digest(_read_bytes(path / VERIFICATION_FILE, MAX_REPORT_BYTES))
        return _load_skill(path, expected=path.name, verification_sha256=digest)

    def promote(self, candidate_id, verification):
        skill = self.get_candidate(candidate_id)
        data = _json_bytes(verification)
        if len(data) > MAX_REPORT_BYTES:
            raise ValueError('Verification report exceeds its size limit')
        _verification(data, skill.sha256, skill.skill_id)
        destination = self.root / 'verified' / skill.sha256
        files = {**skill._content, VERIFICATION_FILE: data}
        try:
            _publish(destination, lambda stage: _write_files(stage, files))
        except FileExistsError:
            pass  # Repeating an identical promotion is safe. A changed report is refused below.
        return _load_skill(destination, expected=skill.sha256, verification_sha256=_digest(data))

    def freeze(self, destination=None, *, skills=None):
        """Package chosen verified versions into an independent immutable snapshot."""
        versions = [path.name for path in self._package_paths('verified')] if skills is None else list(skills)
        if len(versions) > MAX_SKILLS:
            raise ValueError(f'Snapshot accepts at most {MAX_SKILLS} skill versions')
        packages = sorted((self.get_verified(version) for version in versions), key=lambda item: item.skill_id)
        ids = [package.skill_id for package in packages]
        if len(set(ids)) != len(ids):
            raise ValueError('Select one verified version per skill ID when freezing a snapshot')
        rows = [{**package.as_dict(), 'verification_sha256': _digest(package._content[VERIFICATION_FILE])}
                for package in packages]
        index = dict(schema_version=SCHEMA_VERSION, kind='verified_snapshot', skills=rows)
        digest = _digest(_json_bytes(index))
        default = destination is None
        path = self.root / 'snapshots' / digest if default else Path(destination).absolute()

        def build(stage):
            library = stage / 'skills'
            library.mkdir()
            for package in packages:
                _write_files(library / package.sha256, package._content)
            library.chmod(0o555)
            _write_files(stage, {'snapshot.json': _json_bytes({**index, 'sha256': digest})})

        try:
            _publish(path, build)
        except FileExistsError:
            if not default:
                raise
        snapshot = load_snapshot(path)
        if snapshot.sha256 != digest:
            raise ValueError('Frozen snapshot content differs from the requested version')
        return snapshot
