"""Qualify GPT-localized, executable dual grasp from the P01 development fixture."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from EvoReuse.experiments.marker_cap_trial import FIXTURE_DECISIONS, FIXTURE_SHA, SKILL_DECISIONS, _arms, _fixture_checks, _observation, fixture_cell
from EvoReuse.experiments.study import initial_fingerprint
from EvoReuse.runtime.acquisition_dev import P01_SCENE, _run_candidate
from EvoReuse.runtime.object_dev import _capture, _write
from EvoReuse.runtime.skill_cell import build_skill_cell
from EvoReuse.runtime.toolkit import skill_sources
from EvoReuse.skills.library import Library


SKILL_ID = 'gpt_localized_marker_dual_grasp'
PURPOSE = 'development_gpt_localized_dual_grasp'
MODEL = 'gpt-6.2-sol'
EFFORT = 'xhigh'
LANDMARK_TIMEOUT_S = 420


def prepare(directory, seeds, *, use_mask_refinement=False):
    """Publish the Skill and pin the two reset trials before any model request."""
    from pyrualean.sandbox import blocked_names
    from EvoReuse.experiments.marker_hybrid_skill import ARGUMENT_SCHEMA, sources

    package = directory/'package'
    package.mkdir(parents=True, exist_ok=False)
    program = sources()
    example = dict(body_row=100, body_col=100, cap_row=101, cap_col=101)
    # A schema-only compile check. No example data is registered for live runs.
    cell = build_skill_cell(program, ARGUMENT_SCHEMA, example)
    ast.parse(cell)
    if blocked_names(cell):
        raise ValueError('The hybrid Skill uses names disallowed by the official Cell sandbox')
    spec = {'skill_id': SKILL_ID, 'description': 'Establish a stable dual hold on a capped marker.',
            'tags': ['L2-01', 'RGB-D', 'bimanual grasp'], 'arguments': ARGUMENT_SCHEMA}
    (package/'SKILL.md').write_text('---\n'+json.dumps(spec, indent=2)+'\n---\n\n'
                                   'GPT supplies visible current overview landmarks. The Skill recovers world geometry, '
                                   'tries bounded cap grasp poses through the native planner, and checks a short proof motion.\n')
    for phase, code in program.items():
        (package/f'{phase}.py').write_text(code.rstrip()+'\n')
    _write(package/'evidence.json', {'schema_version': 1, 'phase': 'development', 'design': 'GPT landmarks plus native executable pose search',
           'historical_reference': {'episode_id': 'L2-01_acq_qual_C_dual_probe_seed52_20261128',
                                    'overview_fixture_step': 8, 'native_accepted_reference_steps': [10, 13],
                                    'episode_sha256': 'aced67343328b32f83c4c41209d76cc07dd0265206f07145779ff75a2eedb686'},
           'calibration_scope': 'Public RGB-D and measured arm poses; no simulator object state included.'})
    library = Library(directory/'library')
    skill = library.add_candidate(package)
    for seed in seeds:
        plan = {'schema_version': 1, 'purpose': PURPOSE, 'layout_id': 'l2_01_p01', 'seed': seed,
                'scene_sha256': P01_SCENE, 'fixture_sha256': FIXTURE_SHA, 'fixture_decisions': FIXTURE_DECISIONS,
                'skill_decisions': SKILL_DECISIONS, 'candidate_sha256': skill.sha256, 'library': '../library',
                'localizer': {'model': MODEL, 'reasoning_effort': EFFORT, 'timeout_s': LANDMARK_TIMEOUT_S,
                              'source': 'fresh_after_fixture_overview_rgb'}}
        if use_mask_refinement:
            plan['perception'] = 'experiment_sam3_overview_and_holder_wrist'
        path = directory/f'plans/mscale_hybrid_seed{seed}.json'
        path.parent.mkdir(exist_ok=True)
        with path.open('x') as output:
            json.dump(plan, output, indent=2)
            output.write('\n')
    print(skill.sha256)


def run_trial(args, toolkit, backend, plan_path):
    from EvoReuse.experiments.marker_hybrid_landmarks import select_landmarks
    from EvoReuse.experiments.marker_hybrid_witness import MarkerHybridWitness

    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    scene = initial_fingerprint(args.output, 'native_initial_poses')
    localizer = plan['localizer']
    perception = plan.get('perception')
    if (not args.smoke or args.task != 'L2-01' or args.seed != plan['seed']
            or (args.max_decisions, args.budget_s, args.native_wall_s) != (30, 5400, 0)
            or plan['purpose'] != PURPOSE or plan['layout_id'] != 'l2_01_p01'
            or plan['scene_sha256'] != P01_SCENE or scene != P01_SCENE
            or plan['fixture_sha256'] != FIXTURE_SHA or plan['fixture_decisions'] != FIXTURE_DECISIONS
            or plan['skill_decisions'] != SKILL_DECISIONS
            or perception not in (None, 'experiment_sam3_overview_and_holder_wrist') or localizer != {'model': MODEL,
                'reasoning_effort': EFFORT, 'timeout_s': LANDMARK_TIMEOUT_S, 'source': 'fresh_after_fixture_overview_rgb'}):
        raise ValueError('Expected the pinned P01 development layout, model and action budgets')
    skill = Library((plan_path.parent/plan['library']).resolve()).get_candidate(plan['candidate_sha256'])
    if skill.skill_id != SKILL_ID:
        raise ValueError('Expected the registered hybrid Skill')

    output = args.output/'hybrid_grasp'
    output.mkdir()
    (output/'plan.json').write_bytes(raw)
    started = time.perf_counter()
    result = {'schema_version': 1, 'task_id': args.task, 'scene_sha256': scene, 'seed': args.seed,
              'candidate_sha256': skill.sha256, 'skill_id': skill.skill_id, 'passed': False,
              'plan_sha256': sha256(raw).hexdigest()}
    reset = toolkit.robo.state()
    prepared = toolkit.execute_tool('python', {'code': fixture_cell()}).result
    _write(output/'setup_feedback.json', prepared)
    ready = toolkit.robo.state()
    gates = _fixture_checks(reset, ready, backend.host.decisions)
    gates['setup_cell_clean'] = not (toolkit.sandbox_flags or any(
        key in prepared for key in ('exception', 'error', 'episode_finished')))
    result.update(fixture_checks=gates, setup_decisions=backend.host.decisions, start_arms=_arms(ready))
    model_output = output/'landmarks'
    if not all(gates.values()):
        result['status'] = 'fixture_failed'
    else:
        result['before'] = _observation(toolkit, output/'before')
        try:
            selected = select_landmarks(output/'before/overview.png', model_output,
                                       Path(os.environ['EVO_HYBRID_CODEX_BIN']), Path(os.environ['EVO_HYBRID_CODEX_HOME']),
                                       timeout_s=LANDMARK_TIMEOUT_S,
                                       expected_sha256=result['before']['overview']['sha256'],
                                       crop_box=_holder_crop(output/'before/overview.geometry.json', ready.arm('right').tcp_pos))
        except (OSError, RuntimeError, ValueError) as error:
            result.update(status='model_localizer_error', error=str(error)[:500])
        else:
            result['localization'] = selected
            if selected['status'] != 'selected':
                result['status'] = f'localization_{selected["status"]}'
            elif len(selected['metadata']['thread_ids']) != 1:
                result['status'] = 'localization_session_unattested'
            elif toolkit.robo.state().step != ready.step or backend.host.decisions != FIXTURE_DECISIONS:
                result['status'] = 'frame_no_longer_current'
            elif perception:
                try:
                    refined = _refine_live(toolkit, output, selected['arguments'], ready.step)
                except (OSError, RuntimeError, ValueError) as error:
                    result.update(status='segmentation_error', error=str(error)[:500])
                else:
                    result['refinement'] = refined
                    if refined['status'] != 'refined':
                        result['status'] = 'refinement_abstained'
                    elif refined['metrics']['views']['right_wrist']['status'] != 'corroborating':
                        result['status'] = 'wrist_did_not_corroborate'
                    elif toolkit.robo.state().step != ready.step or backend.host.decisions != FIXTURE_DECISIONS:
                        result['status'] = 'frame_no_longer_current'
                    else:
                        result.update(_verify_grasp(toolkit, backend, skill, refined['arguments'], output, MarkerHybridWitness))
            else:
                result.update(_verify_grasp(toolkit, backend, skill, selected['arguments'], output, MarkerHybridWitness))
    cost_path = model_output/'extraction_cost.json'
    cost = json.loads(cost_path.read_bytes()) if cost_path.is_file() else {}
    if cost:
        cost.update(models=cost.get('effective_models'), reasoning_efforts=cost.get('effective_efforts'))
    result.update(model_telemetry=cost, model_python_cells=0, wall_s=time.perf_counter()-started)
    _write(output/'result.json', result)
    return {'runtime': 'codex_landmarks', 'status': 'engineering_check', 'model_telemetry': cost,
            'thread_ids': result.get('localization', {}).get('metadata', {}).get('thread_ids'),
            'evoreuse_hybrid_grasp_passed': result['passed']}


def _holder_crop(path, tcp_pos):
    """Crop around the measured holder TCP, leaving both object parts to GPT."""
    meta = json.loads(path.read_bytes())['camera_meta']
    extrinsic = np.asarray(meta['extrinsic_matrix'])
    intrinsic = np.asarray(meta['intrinsic_matrix'])
    x, y, z = (np.asarray(tcp_pos)-extrinsic[:3, 3]) @ extrinsic[:3, :3]
    if not np.isfinite([x, y, z]).all() or z >= -.01:
        return None
    u, v, w = intrinsic @ [x, -y, -z]
    row, col = round(v/w), round(u/w)
    height, width = meta['shape'][:2]
    if not (0 <= row < height and 0 <= col < width):
        return None
    radius = 190
    return max(0, row-radius), max(0, col-radius), min(height, row+radius), min(width, col+radius)


def _refine_live(toolkit, output, points, step):
    from PIL import Image
    from EvoReuse.experiments.marker_hybrid_geometry import GeometryView, refine_landmarks
    from EvoReuse.experiments.marker_hybrid_sam3 import DenseSAM3

    position = output/'mask_refinement'
    position.mkdir()
    _capture(toolkit, output/'holder_wrist', ('right_wrist',), {'camera': 'right_wrist', 'arm': 'right'})

    views = {}
    for camera, directory in (('overview', output/'before'), ('right_wrist', output/'holder_wrist')):
        geometry = json.loads((directory/f'{camera}.geometry.json').read_bytes())
        if geometry['step'] != step or any(geometry['camera_meta']['distortion']):
            raise ValueError('Both views must have aligned depth and share the localization tick')
        meta = geometry['camera_meta']
        with Image.open(directory/f'{camera}.png') as frame:
            rgb = np.array(frame.convert('RGB'))
        views[camera] = (rgb, np.load(directory/f'{camera}.depth.npy', allow_pickle=False),
                         np.array(meta['intrinsic_matrix']), np.array(meta['extrinsic_matrix']))
    started = time.perf_counter()
    with DenseSAM3(os.environ['PYRUALEAN_SAM3_CHECKPOINT'], python=os.environ['PYRUALEAN_SAM3_PYTHON'],
                  official_source=os.environ['EVO_HYBRID_UPSTREAM_SOURCE'], log_path=position/'worker.log') as worker:
        requests = (('overview', 'marker', {'point': (points['body_row'], points['body_col'])}),
                    ('overview', 'cap', {'point': (points['cap_row'], points['cap_col'])}),
                    ('right_wrist', 'marker', {'text_prompt': 'black marker barrel'}))
        masks = {camera: {} for camera in views}
        records = []
        for camera, label, query in requests:
            detected = worker.segment(views[camera][0], **query)
            mask = detected.pop('mask')
            record = {'camera': camera, 'label': label, 'query': query, **detected}
            if detected['found']:
                artifact = position/f'{camera}_{label}.npz'
                np.savez_compressed(artifact, mask=mask)
                record.update(mask_file=artifact.name, mask_file_sha256=sha256(artifact.read_bytes()).hexdigest())
                masks[camera][label] = mask
            records.append(record)
            _write(position/'predictions.json', records)

    ref = refine_landmarks(GeometryView('overview', *views['overview'], masks['overview']), points, auxiliary=(
        GeometryView('right_wrist', *views['right_wrist'], masks['right_wrist']),))
    ref.update(sam3_calls=len(records), perception_wall_s=time.perf_counter()-started)
    _write(position/'refinement.json', ref)
    return ref


def _verify_grasp(toolkit, backend, skill, arguments, output, witness_type):
    build_skill_cell(skill_sources(skill), skill.arguments, arguments)
    witness = witness_type(toolkit.robo)
    execute = backend.execute_tool
    closures = []

    def observe(name, values):
        closing = (name in {'set_gripper', 'gripper'} and values.get('arm') == 'left'
                   and values.get('opening') == 0)
        if not closing:
            return execute(name, values)
        witness.observe_preclose(toolkit.robo)
        record = {'index': len(closures)+1, 'preclose_step': toolkit.robo.state().step}
        closures.append(record)
        outcome = execute(name, values)
        feedback = outcome.get('log', {}).get('result', {})
        record.update(status=feedback.get('status'), native_decision=backend.host.decisions)
        if record['status'] == 'completed':
            witness.observe_close(toolkit.robo)
            record['frames'] = _observation(toolkit, output/f'close_{record["index"]:02d}')
        return outcome

    with patch.object(backend, 'execute_tool', observe):
        candidate = _run_candidate(toolkit, backend, skill, arguments, SKILL_DECISIONS)
    after = _observation(toolkit, output/'after')
    evidence = witness.collect(toolkit.robo)
    not_full_task = not toolkit.robo.state().terminated
    passed = (all(candidate['checks'].values()) and candidate['local_status'] == 'verified'
              and evidence['status'] == 'verified' and not_full_task)
    return {'status': 'verified' if passed else 'local_dual_grasp_not_verified', 'candidate': candidate,
            'closing_attempts': closures, 'after': after, 'witness': evidence,
            'full_task_terminal': not not_full_task, 'passed': passed}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=int, action='append')
    parser.add_argument('--mask-refinement', action='store_true')
    options = parser.parse_args()
    if len(options.seed) != len(set(options.seed)) or min(options.seed) < 0:
        parser.error('Use distinct nonnegative seeds')
    prepare(options.directory, options.seed, use_mask_refinement=options.mask_refinement)
