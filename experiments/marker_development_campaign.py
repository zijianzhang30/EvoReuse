"""Finish the bounded L2-01 RSI campaign, then evaluate EvoReuse on the ten development cases."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from EvoReuse.experiments.marker_development_reuse import register, run
from EvoReuse.experiments.marker_development_reuse_report import summarize
from EvoReuse.experiments.marker_hybrid_promotion import collect
from EvoReuse.experiments.marker_scaling_pipeline import _run_qualification, _status
from EvoReuse.experiments.marker_scaling_queue import write_plan
from EvoReuse.skills.library import Library, load_snapshot


INITIAL_SHA = '46f84f0bb02bf5fb4c98b9f98c4e1909add94a223b77b6dcee6e5dd428ac78d4'
FALLBACK_SHA = '5cc516be8686b9746e8dd6e1667a47eed556a6bc134f756d9abace892c47968d'
ROUND_SEEDS = {1: (181, 182), 2: (183, 184)}


def _read(path):
    return json.loads(path.read_bytes())


def _round_status(directory, number, exit_code):
    status = directory/'status.json'
    if not status.is_file():
        directory.mkdir(exist_ok=True)
        write_plan(status, {'round': number, 'candidate_sha256': None, 'status': 'process_error',
                            'error': f'RSI process exited {exit_code} before registration'})
    return _read(status)


def _qualify(directory, number, status, template, launcher, archive, prior_libraries):
    if status['status'] != 'candidate_ready':
        write_plan(directory/'qualification_status.json', {'status': 'not_registered', 'verified': False, 'trials': []})
        return None, []
    qualification = directory/'qualification'
    (qualification/'plans').mkdir(parents=True)
    candidate = Library(directory/'library').get_candidate(status['candidate_sha256'])
    trials = []
    for seed in ROUND_SEEDS[number]:
        run_id = f'mscale_hybrid_seed{seed}'
        location = qualification/f'plans/{run_id}.json'
        # The standard hybrid harness uses raw current landmarks and the
        # identical planner and perceptions available in the development comparison.
        write_plan(location, {**template, 'seed': seed, 'candidate_sha256': candidate.sha256, 'library': '../../library'})
        trials.append((archive/f'L2-01_{run_id}', location))
    logs = _run_qualification(directory, qualification, launcher)
    outcomes = []
    for native_run, plan in trials:
        result = native_run/'hybrid_grasp/result.json'
        data = _read(result) if result.is_file() else {}
        outcomes.append({'run_id': native_run.name, 'exit_code': int((logs/f'{plan.stem}.exit').read_text()),
                         'status': data.get('status', 'missing_result'), 'passed': data.get('passed') is True,
                         'candidate_status': data.get('candidate', {}).get('local_status'),
                         'witness_status': data.get('witness', {}).get('status'),
                         'first_frame_to_result_s': _read(native_run/'metrics.json').get('first_frame_to_result_s')
                         if (native_run/'metrics.json').is_file() else None})
    selected = None
    decision = {'status': 'qualification_failed', 'verified': False, 'trials': outcomes}
    if all(row['passed'] and row['exit_code'] == 0 for row in outcomes):
        try:
            proof = collect(candidate, trials, 2, prior_libraries)
        except (KeyError, TypeError, ValueError, OSError) as error:
            decision.update(status='independent_replay_failed', error=str(error))
        else:
            write_plan(directory/'verification.json', proof)
            selected = (candidate, proof)
            decision.update(status='verified', verified=True)
    write_plan(directory/'qualification_status.json', decision)
    return selected, [item for item, _ in trials if (item/'hybrid_grasp/result.json').is_file()]


def _freeze(out, fallback_path, current):
    historic = load_snapshot(fallback_path)
    if historic.sha256 != FALLBACK_SHA or [item.skill_id for item in historic.skills] != ['marker_uncap']:
        raise ValueError('The pre-existing independently verified P01 fallback snapshot changed')
    old = historic.get('marker_uncap')
    versions = [(old, json.loads(old.read('verification.json')), 'historical_verified_P01', None)]
    if current is not None:
        skill, proof, iteration = current
        versions.append((skill, proof, 'current_RSI_verified', iteration))
    library = Library(out/'library')
    records = []
    for item, proof, provenance, iteration in versions:
        candidate = library.add_candidate(item.path)
        if candidate.sha256 != item.sha256:
            raise ValueError('Skill package changed while freezing')
        verified = library.promote(candidate.sha256, proof)
        records.append({'skill_id': verified.skill_id, 'sha256': verified.sha256, 'origin': provenance,
                        'rsi_round': iteration, 'local_verified_cases': proof['developer_cases']})
    snapshot = library.freeze(out/'frozen_snapshot')
    write_plan(out/'frozen_receipt.json', {'snapshot_sha256': snapshot.sha256, 'skills': records,
               'fallback_snapshot_sha256': historic.sha256, 'scope': 'development_comparison'})
    return snapshot.path


def campaign(out):
    study = out.parent
    project = Path(__file__).resolve().parents[1]
    base = project.parent
    policy_archive = project/'runs/eval'
    qualification_archive = project/'runs/smoke'
    codex = base/'pyrua_lean/deps/codex-0.171.0/node_modules/.bin/codex'
    profile = base/'pyrua_lean/private/codex-personal-v0'
    initial = study/'hybrid_grasp_development'
    prior_library, prior_sha = initial/'library', INITIAL_SHA
    template = _read(initial/'plans/mscale_hybrid_seed173.json')
    if template.get('perception'):
        raise ValueError('Qualification must use the baseline-equivalent public API path')
    initial_trials = [qualification_archive/f'L2-01_mscale_hybrid_seed{seed}' for seed in (173, 174, 175)]
    trials = list(initial_trials)
    candidates = []
    qualified = None
    for iteration in (1, 2):
        directory = out/f'rsi/round{iteration}'
        if iteration == 1:
            exit_code = int((out/'rsi_first.exit').read_text())
        else:
            _status(out, 'rsi_round2_model')
            command = [sys.executable, '-m', 'EvoReuse.extraction.marker_hybrid_rsi', '--round', '2',
                       '--prior-library', str(prior_library), '--prior-candidate-sha256', prior_sha,
                       '--out', str(directory), '--codex', str(codex), '--profile', str(profile),
                       '--previous-round', str(out/'rsi/round1')]
            for observed in trials:
                command += ['--trial', str(observed)]
            with (out/'rsi_second.log').open('xb') as log:
                exit_code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        status = _round_status(directory, iteration, exit_code)
        _status(out, f'rsi_round{iteration}_qualification', registration=status['status'])
        accepted, observed = _qualify(directory, iteration, status, template, project/'experiments/run_marker_hybrid_trial.sh',
                                     qualification_archive, [Library(initial/'library'), *map(Library, candidates)])
        trials.extend(observed)
        if accepted:
            qualified = (*accepted, iteration)
        if status['status'] == 'candidate_ready':
            prior_library, prior_sha = directory/'library', status['candidate_sha256']
            candidates.append(prior_library)

    _status(out, 'freezing_verified_library', new_candidate_verified=qualified is not None)
    snapshot_path = _freeze(out, project/'outputs/marker_composition_20261128/snapshot', qualified)
    baseline_plan = study/'development.json'
    online_plan = out/'reuse.json'
    register(baseline_plan, snapshot_path, online_plan)
    run_logs = out/'reuse_logs'
    _status(out, 'running_development_reuse', new_candidate_verified=qualified is not None)
    run(online_plan, snapshot_path, run_logs, profile)

    validate = [item/'hybrid_grasp/result.json' for item in trials]
    validate.extend(item/'cap_extraction_verification/result.json' for item in sorted(qualification_archive.glob('L2-01_mscale_cap_*'))
                    if (item/'cap_extraction_verification/result.json').is_file())
    validate.extend(item/'acquisition_verification/result.json' for item in sorted(qualification_archive.glob('L2-01_mscale_qual_c001_*'))
                    if (item/'acquisition_verification/result.json').is_file())
    rsi_cost = [study/'extraction/extraction_cost.json', study/'cap_extraction/revision/extraction_cost.json',
                *(out/f'rsi/round{iteration}/extraction_cost.json' for iteration in (1, 2))]
    sam3 = [study/'hybrid_sam3_offline/summary.json', initial_trials[-1]/'hybrid_grasp/mask_refinement/predictions.json']

    def write_report(name):
        report = summarize(baseline_plan, online_plan, policy_archive,
                           rsi_cost=[path for path in rsi_cost if path.is_file()],
                           sam3_cost=[path for path in sam3 if path.is_file()], validation_cost=validate,
                           historical_source_archive=policy_archive/'L2-01_evoreuse_marker_p01_seed2_20261128b_D',
                           historical_qualification_archive=qualification_archive/'L2-01_marker_composition_p01_live_20261128')
        write_plan(out/name, report)
        return report

    first = write_report('report_first_attempts.json')
    duplicates = set(first['by_arm']['D']['duplicate_valid_cases'])
    retry = [item for item in first['by_arm']['D']['missing_or_duplicate_valid_cases'] if item not in duplicates]
    if retry:
        _status(out, 'retrying_invalid_development_attempts', cases=retry)
        run(online_plan, snapshot_path, run_logs, profile, attempt=2, selected=retry)
    final = write_report('report.json')
    matched = final['pairing']['matched']
    _status(out, 'complete' if matched == 10 else 'incomplete_development_reuse', matched_pairs=matched,
            new_candidate_verified=qualified is not None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    out = parser.parse_args().directory.resolve()
    try:
        campaign(out)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        prior = out/'pipeline_status.json'
        _status(out, 'blocked', at=_read(prior)['stage'] if prior.is_file() else None, reason=str(error))
        raise
