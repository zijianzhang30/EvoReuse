"""Plan and attest L2-01 local qualification with the existing V0 verification path."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import dist, hypot, isfinite
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile

from EvoReuse.analysis.bottleneck import _load_manifest
from EvoReuse.experiments.marker_scaling_queue import DEVELOPMENT_LAYOUTS
from EvoReuse.runtime.acquisition_dev import FIXTURE_STEPS, P01_SCENE, _setup_source
from EvoReuse.runtime.skill_cell import build_skill_cell
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library, load_snapshot
from EvoReuse.verification.acquisition_report import collect as replay_qualification
from EvoReuse.verification.object_witness import validate_object_witness


PROJECT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT / 'configs/object_dev/marker_autocap_p01_setup.py'
FIXTURE_SHA256 = '602f0ae1d7ba49109e06495bd36d9de50b94b381c0bdabe9f93377c4c690d8e5'
CONTINUATION = PROJECT / 'outputs/marker_composition_20261128/snapshot'
CONTINUATION_SHA256 = '5cc516be8686b9746e8dd6e1667a47eed556a6bc134f756d9abace892c47968d'
SEEDS = (151, 152)
MAX_ACTIONS = 12
MAX_TOTAL_ACTIONS = 30
BINDING_FIELDS = {'target_stage', 'arguments', 'public_evidence', 'expected_delta_xyz_m'}

# These overview patches and tolerances come from archived P01 qualification at
# the identical fixture boundary. The d13 staged-left profile is intentionally absent.
OBJECT_PROFILES = {
    'acquire_body': dict(arm='right', object_pixel=[688, 650], anchor_pixel=[732, 767],
                         delta_xyz_m=[0, 0, .028], tolerance_m=.006,
                         patch_radius_px=3, search_radius_px=36),
    'lift_assembly': dict(arm='right', object_pixel=[674, 662], anchor_pixel=[739, 783],
                          delta_xyz_m=[0, 0, .08], tolerance_m=.006, follow_tolerance_m=.006,
                          patch_radius_px=5, search_radius_px=145),
    'separate_cap': dict(arm='left', object_pixel=[481, 741], anchor_pixel=[526, 697],
                          delta_xyz_m=[.01531, .00803, .00789], tolerance_m=.005, follow_tolerance_m=.005,
                          patch_radius_px=7, search_radius_px=80),
}


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _write_once(path, value):
    content = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    try:
        with path.open('xb') as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f'Registered qualification artifact changed: {path}')


def _update_progress(path, value):
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_sources(skill, validation, episode_ids, packet_sha):
    evidence = json.loads(skill.read('evidence.json'))
    if (not skill.source_refs or not set(skill.source_refs) <= episode_ids
            or evidence.get('validation_plan') != validation or evidence.get('source_packet_sha256') != packet_sha):
        raise ValueError('Candidate evidence does not match the frozen development cohort and validation proposal')


def _arguments(skill, validation, binding):
    proposed = validation['proposed_arguments']
    from_frame = set(validation['parameters_from_developer_frame'])
    supplemental = binding.get('arguments', {})
    if 'arguments_error' in validation or not isinstance(supplemental, dict):
        raise ValueError('Candidate has an invalid argument proposal')
    if set(supplemental) - from_frame or set(supplemental) & (proposed or {}).keys():
        raise ValueError('Developer binding may only supply previously unbound frame parameters')
    if from_frame - supplemental.keys() or (proposed is None and not supplemental):
        raise ValueError('Candidate arguments are unbound to a development observation')
    arguments = {**(proposed or {}), **supplemental}
    build_skill_cell(skill_sources(skill), skill.arguments, arguments)
    return arguments


def _witness(stage, binding, plan_directory):
    delta = binding.get('expected_delta_xyz_m')
    if stage == 'establish_dual_grasp':
        if delta is not None:
            raise ValueError('The stock dual-grasp witness uses its pinned independent continuation')
        snapshot = load_snapshot(CONTINUATION)
        if snapshot.sha256 != CONTINUATION_SHA256:
            raise ValueError('The registered P01 continuation snapshot has changed')
        snapshot.get('marker_uncap')
        return {'mode': stage, 'continuation_snapshot': relpath(CONTINUATION, plan_directory),
                'continuation_snapshot_sha256': CONTINUATION_SHA256}, None
    if stage == 'separate_cap' and delta is None:
        return {'mode': stage}, None
    profile = OBJECT_PROFILES[stage]
    object_witness = {'kind': 'relative_object_follow', 'camera': 'overview', 'anchor_tolerance_m': .004,
                      **profile}
    if delta is not None:
        if (not isinstance(delta, list) or len(delta) != 3
                or any(type(item) not in (int, float) or not isfinite(item) for item in delta)):
            raise ValueError('Expected a preregistered finite displacement vector in world metres')
        if stage == 'separate_cap':
            reference = profile['delta_xyz_m']
            length = hypot(*delta)
            if not length or dist([component/length for component in delta],
                                  [component/hypot(*reference) for component in reference]) > .1:
                raise ValueError('Partial separation must follow the registered cap axis')
        elif delta[0] != 0 or delta[1] != 0 or delta[2] <= 0:
            raise ValueError('The registered lift witness only measures upward displacement')
        object_witness['delta_xyz_m'] = delta
    validate_object_witness(object_witness)
    effect = 'partial_axial_motion' if stage == 'separate_cap' else None
    return {'mode': 'object_displacement', 'object_witness': object_witness}, effect


def prepare(extraction, development_manifest, output, bindings=None):
    """Pin all applicable proposals before starting any model-free P01 reset."""
    extraction, development_manifest, output = (path.resolve() for path in (extraction, development_manifest, output))
    development, development_sha = _load_manifest(development_manifest)
    if (development['layout_fingerprints'] != DEVELOPMENT_LAYOUTS or len(development['episodes']) != 10
            or any(row['arm'] != 'A' or row['seed'] in SEEDS for row in development['episodes'])):
        raise ValueError('Qualification requires the complete, previously registered V0 development cohort')
    if _digest(FIXTURE) != FIXTURE_SHA256 or development['layout_fingerprints']['l2_01_p01'] != P01_SCENE:
        raise ValueError('The registered P01 setup or scene identity changed')
    extraction_summary = _read(extraction / 'summary.json')
    packet = _read(extraction / 'evidence_packet.json')
    packet_sha = sha256(json.dumps(packet, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    episode_ids = {entry['episode_id'] for entry in development['episodes']}
    if (packet.get('development_phase_metrics', {}).get('source_manifest_sha256') != development_sha
            or len(packet['episodes']) != len(episode_ids)
            or {row['episode_id'] for row in packet['episodes']} != episode_ids):
        raise ValueError('The extracted evidence packet is not bound to this complete development cohort')
    status_path = extraction / 'candidate_status.json'
    status = _read(status_path)
    library = Library(Path(extraction_summary['candidate_library']).resolve())
    binding_rows = _read(bindings) if bindings is not None else {}
    if (not isinstance(status, list) or [row['position'] for row in status] != list(range(1, len(status)+1))
            or extraction_summary['proposed'] != len(status)
            or extraction_summary['registered'] != sum(row['status'] == 'candidate' for row in status)
            or not isinstance(binding_rows, dict)
            or not binding_rows.keys() <= {row['candidate_sha256'] for row in status if row['status'] == 'candidate'}):
        raise ValueError('Candidate disposition or developer bindings do not match the extraction registration')

    output.mkdir(parents=True, exist_ok=True)
    directory = output / 'plans'
    directory.mkdir(exist_ok=True)
    protocol_path = output / 'protocol.json'
    _write_once(protocol_path, {
        'schema_version': 1, 'task_id': 'L2-01', 'kind': 'marker_scaling_local_qualification',
        'development_manifest_sha256': development_sha, 'candidate_status_sha256': _digest(status_path),
        'qualification': {
            'layout_id': 'l2_01_p01', 'initial_scene_sha256': P01_SCENE, 'seeds': SEEDS,
            'fixture_steps': FIXTURE_STEPS, 'fixture_sha256': FIXTURE_SHA256,
            'max_candidate_native_decisions': MAX_ACTIONS, 'max_native_decisions': MAX_TOTAL_ACTIONS,
            'process_wall_s': 5400, 'native_wall_s': 0, 'model_requests_per_attempt': 0,
            'witness_thresholds': 'stock R5 public RGB-D calibration',
            'promotion': 'both independent model-free resets must pass public RGB-D replay',
        },
    })
    if bindings is not None:
        _write_once(output / 'development_bindings.json', binding_rows)
    candidates = []
    for row in status:
        record = {**row, 'jobs': []}
        candidates.append(record)
        if row['status'] != 'candidate':
            continue
        digest = row['candidate_sha256']
        skill = library.get_candidate(digest)
        if skill.skill_id != row['skill_id']:
            raise ValueError('Candidate name and immutable library package disagree')
        validation = row['validation']
        _validate_sources(skill, validation, episode_ids, packet_sha)
        binding = binding_rows.get(digest, {})
        try:
            if (not isinstance(binding, dict) or binding.keys() - BINDING_FIELDS
                    or (binding and (not isinstance(binding.get('public_evidence'), str)
                                     or not binding['public_evidence'].strip()))):
                raise ValueError('A developer binding must cite public P01 evidence and use only registered fields')
            target = binding.get('target_stage', validation['stage'])
            if target not in FIXTURE_STEPS:
                raise ValueError('The stock P01 harness has no independent witness for this proposed stage')
            arguments = _arguments(skill, validation, binding)
            witness, effect = _witness(target, binding, directory)
        except (KeyError, TypeError, ValueError, OSError) as error:
            record.update(status='not_scheduled', reason=str(error))
            continue
        record.update(status='scheduled', target_stage=target,
                      argument_provenance='developer_binding' if binding else 'extraction_proposal')
        for seed in SEEDS:
            run_id = f'mscale_qual_c{row["position"]:03d}_seed{seed}'
            plan = {
                'seed': seed, 'native_layout': 'l2_01_p01', 'max_candidate_decisions': MAX_ACTIONS,
                'target_stage': target, 'fixture_steps': FIXTURE_STEPS[target],
                'library': relpath(library.root, directory), 'candidate_sha256': digest,
                'fixture_source': relpath(FIXTURE, directory), 'fixture_sha256': FIXTURE_SHA256,
                'arguments': arguments, 'witness': witness, 'argument_provenance': record['argument_provenance'],
                'pre_registered_public_evidence': binding.get('public_evidence'),
            }
            if effect:
                plan['target_effect'] = effect
            _setup_source(plan, directory)
            destination = directory / f'{run_id}.json'
            _write_once(destination, plan)
            record['jobs'].append({'run_id': run_id, 'seed': seed, 'plan': str(destination.relative_to(output)),
                                   'plan_sha256': _digest(destination), 'archive': f'L2-01_{run_id}'})
    registration = {
        'schema_version': 1, 'task_id': 'L2-01', 'development_manifest': relpath(development_manifest, output),
        'development_manifest_sha256': development_sha, 'protocol_sha256': _digest(protocol_path),
        'candidate_library': relpath(library.root, output), 'candidate_status_sha256': _digest(status_path),
        'source_packet_sha256': packet_sha,
        'binding_sha256': _digest(output / 'development_bindings.json') if bindings is not None else None,
        'candidates': candidates,
    }
    _write_once(output / 'qualification.json', registration)
    return registration


def _optional_json(path):
    try:
        return _read(path)
    except (FileNotFoundError, json.JSONDecodeError):
        # Native jobs write summary files before their launcher records its exit.
        return {}


def _trial(skill, job, qualification, archive_root, logs, development, protocol):
    plan = qualification / job['plan']
    if _digest(plan) != job['plan_sha256']:
        raise ValueError('A preregistered native qualification plan changed')
    archive = archive_root / job['archive']
    assessment = archive / 'acquisition_verification/result.json'
    live = _optional_json(assessment)
    result = _optional_json(archive / 'result.json')
    generation = _optional_json(archive / 'generation.json')
    metrics = _optional_json(archive / 'metrics.json')
    exit_status = logs / f'{job["run_id"]}.exit' if logs else None
    exit_text = exit_status.read_text().strip() if exit_status is not None and exit_status.is_file() else ''
    exit_code = int(exit_text) if exit_text else None
    row = {**job, 'state': 'pending', 'exit_code': exit_code, 'native_wall_s': result.get('wall_time_s'),
           'session_wall_s': metrics.get('session_wall_s'), 'first_frame_to_result_s': metrics.get('first_frame_to_result_s'),
           'qualification_wall_s': live.get('wall_s'), 'model_requests': 0 if generation.get('runtime') == 'none' else None,
           'input_tokens': 0 if generation.get('runtime') == 'none' else None,
           'output_tokens': 0 if generation.get('runtime') == 'none' else None,
           'model_request_wall_s': 0 if generation.get('runtime') == 'none' else None, 'server_inference_s': None,
           'local_status': live.get('status'), 'native_decisions': result.get('decisions'),
           'setup_decisions': live.get('setup_decisions'), 'probe_decisions': live.get('probe_decisions'),
           'candidate_decisions': live.get('candidate', {}).get('native_decisions'),
           'candidate_feedback': live.get('candidate', {}).get('feedback'),
           'witness_checks': live.get('witness', {}).get('checks'), 'witness_measurements': live.get('witness', {}).get('measurements'),
           'archive_path': str(archive), 'reason': None}
    if not result and exit_code is None:
        return row, None
    if exit_code not in (None, 0) or not live or not live.get('passed'):
        row.update(state='failed', reason=live.get('error') or result.get('error') or live.get('status')
                   or ('qualification process failed' if exit_code else 'no complete public verification result'))
        return row, None
    try:
        receipt = replay_qualification(skill, archive, plan, development, protocol)
    except (KeyError, OSError, TypeError, ValueError) as error:
        row.update(state='failed_independent_replay', reason=str(error))
        return row, None
    row['state'] = 'verified'
    return row, receipt


def _combined(receipts, registration_sha):
    sources = receipts[0]['training_sources']
    if any(receipt['training_sources'] != sources for receipt in receipts):
        raise ValueError('Independent replay receipts disagree on the candidate source traces')
    return {**receipts[0], 'split_sha256': registration_sha, 'developer_cases': len(receipts),
            'individual_plan_sha256': [receipt['split_sha256'] for receipt in receipts],
            'outcomes': [row for receipt in receipts for row in receipt['outcomes']]}


def collect(qualification, archive_root, logs=None, *, freeze=False):
    """Keep every disposition and freeze only candidates with both independent receipts."""
    qualification, archive_root = qualification.resolve(), archive_root.resolve()
    index = qualification / 'qualification.json'
    registration = _read(index)
    digest = _digest(index)
    protocol = qualification / 'protocol.json'
    development = (qualification / registration['development_manifest']).resolve()
    if (_digest(protocol) != registration['protocol_sha256']
            or _digest(development) != registration['development_manifest_sha256']):
        raise ValueError('The qualification protocol or development evidence registration changed')
    library = Library(qualification / registration['candidate_library'])
    receipt_directory = qualification / 'receipts'
    receipt_directory.mkdir(exist_ok=True)
    candidates, verified, selected = [], {}, {}
    for record in registration['candidates']:
        candidate = {**record, 'trials': []}
        candidates.append(candidate)
        if record['status'] != 'scheduled':
            continue
        skill = library.get_candidate(record['candidate_sha256'])
        receipts = []
        for job in record['jobs']:
            trial, receipt = _trial(skill, job, qualification, archive_root, logs, development, protocol)
            candidate['trials'].append(trial)
            if receipt is not None:
                _write_once(receipt_directory / f'{job["run_id"]}.json', receipt)
                receipts.append(receipt)
        if len(receipts) == len(SEEDS):
            if skill.skill_id in selected:
                candidate['status'] = 'verified_duplicate_skill_id'
            else:
                selected[skill.skill_id] = skill.sha256
                verified[skill.sha256] = _combined(receipts, digest)
                candidate['status'] = 'verified'
        elif any(trial['state'] == 'pending' for trial in candidate['trials']):
            candidate['status'] = 'pending'
        else:
            candidate['status'] = 'qualification_failed'

    trials = [row for candidate in candidates for row in candidate['trials']]
    complete = all(row['state'] != 'pending' for row in trials)
    report = {'qualification_sha256': digest, 'protocol_sha256': registration['protocol_sha256'],
              'task_id': 'L2-01', 'qualification_geometry': 'two resets of the same native P01 development layout',
              'states': dict(Counter(row['state'] for row in trials)), 'candidates': candidates,
              'complete': complete, 'verified_skills': len(verified), 'snapshot': None, 'snapshot_sha256': None}
    for key in ('session_wall_s', 'native_wall_s', 'first_frame_to_result_s', 'qualification_wall_s', 'model_requests', 'input_tokens',
                'output_tokens', 'model_request_wall_s', 'server_inference_s'):
        values = [row[key] for row in trials if type(row[key]) in (int, float) and isfinite(row[key])]
        report[key] = {'observed_total': sum(values) if values else None, 'coverage': len(values),
                       'complete_total': sum(values) if len(values) == len(trials) else None}
    if freeze and complete and verified:
        for skill_sha, receipt in verified.items():
            library.promote(skill_sha, receipt)
        destination = qualification / 'snapshot'
        snapshot = (load_snapshot(destination) if destination.exists()
                    else library.freeze(destination, skills=verified))
        if ({skill.sha256 for skill in snapshot.skills} != set(verified)
                or any(json.loads(snapshot.get(skill.skill_id).read('verification.json')) != verified[skill.sha256]
                       for skill in snapshot.skills)):
            raise ValueError('Frozen snapshot does not agree with the independently replayed qualification')
        report.update(snapshot=str(destination), snapshot_sha256=snapshot.sha256)
    if freeze and complete:
        _write_once(qualification / 'summary.json', report)
    else:
        _update_progress(qualification / 'progress.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('--extraction', required=True, type=Path)
    preparation.add_argument('--development-manifest', required=True, type=Path)
    preparation.add_argument('--output', required=True, type=Path)
    preparation.add_argument('--bindings', type=Path)
    collection = commands.add_parser('collect')
    collection.add_argument('--qualification', required=True, type=Path)
    collection.add_argument('--archive-root', required=True, type=Path)
    collection.add_argument('--launch-logs', type=Path)
    collection.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        registration = prepare(args.extraction.resolve(), args.development_manifest.resolve(),
                               args.output.resolve(), args.bindings)
        result = {'candidates': len(registration['candidates']),
                  'plans': sum(len(candidate['jobs']) for candidate in registration['candidates'])}
    else:
        report = collect(args.qualification.resolve(), args.archive_root.resolve(), args.launch_logs, freeze=args.freeze)
        result = {key: report[key] for key in ('complete', 'states', 'verified_skills', 'snapshot', 'snapshot_sha256')}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
