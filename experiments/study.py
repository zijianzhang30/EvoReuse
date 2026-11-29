"""Register blinded held-out cases and check the matching invariants."""

import argparse
import hashlib
import json
from pathlib import Path

from EvoReuse.runtime.marker_holdout import LAYOUT_ID as MARKER_HOLDOUT_LAYOUT
from EvoReuse.skills.library import load_snapshot
from EvoReuse.verification.split import _validate_case, load_split


ARMS = ('A','B','C','D')
SKILL_USE_ARMS = ('A','B','C')
MODEL = 'gpt-6.2-sol'
EFFORT = 'xhigh'
NATIVE_LAYOUT_VARIANTS = {'l2_01_p01': ('L2-01','L2-01_v3'),
                          'l3_04_v3': ('L3-04','L3-04_v3')}
ACQUISITION_LAYOUTS = frozenset({MARKER_HOLDOUT_LAYOUT})


def runtime_fingerprint():
    project = Path(__file__).resolve().parents[1]
    paths = ['experiments/launch.py','experiments/study.py','runtime/run_pyrualean_r5.py',
             'runtime/toolkit.py','runtime/skill_cell.py','skills/library.py',
             'retrieval/__init__.py','retrieval/search.py','runtime/marker_holdout.py',
             'configs/marker_holdout_a.json']
    hashes = {name:hashlib.sha256((project/name).read_bytes()).hexdigest() for name in paths}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def register(split_path, snapshot_path, output, max_decisions, wall_s, *, development=None,
             pose_fingerprint=False, paired=False, recommend_skill=None):
    split = load_split(split_path,require_heldout=development is None)
    snapshot = load_snapshot(snapshot_path)
    if not snapshot.skills or max_decisions <= 0 or wall_s <= 0:
        raise ValueError('Register a verified snapshot and positive shared budgets')
    sources_and_dev = [*split.roles['train'],*split.roles['dev']]
    for summary in snapshot.skills:
        report = json.loads(snapshot.get(summary.skill_id).read('verification.json'))
        sources_and_dev.extend(report['training_sources'])
        sources_and_dev.extend(report['outcomes'])
    known_tasks = {row['task_id'] for row in sources_and_dev}
    known_scenes = {row['initial_scene_sha256'] for row in sources_and_dev}
    scope = 'heldout'
    cases = split.roles['heldout']
    if development is not None:
        scope, cases = 'development', development
        if not isinstance(cases,list) or not cases:
            raise ValueError('Supply one or more independent online development resets')
        for row in cases:
            _validate_case(row,'heldout')
        known_layouts = {(row['task_id'],row['seed'],row['layout_id']) for row in sources_and_dev}
        if any((row['task_id'],row['seed'],row['layout_id']) in known_layouts for row in cases):
            raise ValueError('Online development requires a new task/seed/layout assignment')
        heldout_tasks = {row['task_id'] for row in split.roles['heldout']}
        if any(row['task_id'] in heldout_tasks for row in cases):
            raise ValueError('An online development case overlaps the held-out tasks')
    elif any(row['task_id'] in known_tasks for row in cases):
        raise ValueError('Held-out tasks must be absent from extraction and development')
    if any(row['initial_scene_sha256'] in known_scenes for row in cases):
        raise ValueError('The reset fingerprint overlaps training or previous development')
    if len({row['episode_id'] for row in cases}) != len(cases):
        raise ValueError('Register distinct episode IDs')
    if recommend_skill is not None:
        if paired or scope != 'development' or any(row['task_id'] != 'L2-01' for row in cases):
            raise ValueError('Register the recommendation diagnostic as a separate L2-01 development study')
        snapshot.get(recommend_skill)
    arms = list(SKILL_USE_ARMS) if recommend_skill else ['A','D'] if paired else list(ARMS)
    plan = {'schema_version':1,'arms':arms,'snapshot_sha256':snapshot.sha256,'split_sha256':split.sha256,
            'model':MODEL,'reasoning_effort':EFFORT,'budget':{'motion_decisions':max_decisions,'process_wall_s':wall_s},
            'scope':scope,'scene_fingerprint':'native_initial_poses' if pose_fingerprint else 'overview_png',
            'runtime_sha256':runtime_fingerprint(),
            'cases':list(cases)}
    if recommend_skill:
        plan['recommended_skill_id'] = recommend_skill
    return _write_plan(output, plan)


def register_composition(snapshot_path, output, cases, skill_id, phase, max_decisions, wall_s):
    snapshot = load_snapshot(snapshot_path)
    skill = snapshot.get(skill_id)
    if len(snapshot.skills) != 1 or phase not in {'development', 'heldout'}:
        raise ValueError('The marker composition study requires one frozen Skill and a known phase')
    if not isinstance(cases, list) or not cases or max_decisions <= 0 or wall_s != 5400:
        raise ValueError('Supply marker cases, a positive decision budget and the native launcher wall budget')
    report = json.loads(skill.read('verification.json'))
    known = report['training_sources'] + report['outcomes']
    prior_layouts = {row['layout_id'] for row in known if row['task_id'] == 'L2-01'}
    prior_scenes = {row['initial_scene_sha256'] for row in known}
    if not prior_layouts or not prior_scenes or any(row['task_id'] != 'L2-01' for row in known):
        raise ValueError('The frozen Skill must have L2-01-only development evidence')
    for case in cases:
        _validate_case(case, 'heldout')
        if case['task_id'] != 'L2-01' or case['layout_id'] not in {'l2_01_p01', 'baseline'}:
            raise ValueError('Composition uses only the registered native L2-01 layouts')
        if phase == 'heldout' and (case['layout_id'] in prior_layouts or case['initial_scene_sha256'] in prior_scenes):
            raise ValueError('The independent case overlaps Skill development geometry')
        if phase == 'development' and (case['layout_id'] not in prior_layouts or case['initial_scene_sha256'] not in prior_scenes):
            raise ValueError('Online development must use the Skill development layout')
        if any((case['seed'], case['layout_id']) == (row['seed'], row['layout_id']) for row in known):
            raise ValueError('Online marker cases need new reset seeds within their layout')
    if len({row['episode_id'] for row in cases}) != len(cases) or len({(row['seed'], row['layout_id']) for row in cases}) != len(cases):
        raise ValueError('Register distinct marker resets and episode IDs')
    plan = {'schema_version': 1, 'scope': 'composition', 'composition_phase': phase,
            'composition_skill_id': skill_id, 'arms': list(SKILL_USE_ARMS),
            'snapshot_sha256': snapshot.sha256, 'split_sha256': report['split_sha256'],
            'model': MODEL, 'reasoning_effort': EFFORT, 'scene_fingerprint': 'native_initial_poses',
            'budget': {'motion_decisions': max_decisions, 'process_wall_s': wall_s, 'native_wall_s': 0},
            'runtime_sha256': runtime_fingerprint(), 'cases': cases}
    return _write_plan(output, plan)


def register_acquisition(snapshot_b, snapshot_c, protocol_path, development_path,
                         source_packet_path, bottleneck_path, cases, output):
    """Lock one frozen library per extraction strategy for paired L2-01 comparisons."""
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    scored = protocol['scored_evaluation']
    if (protocol.get('schema_version') != 1 or protocol.get('task_id') != 'L2-01'
            or scored.get('model') != MODEL or scored.get('reasoning_effort') != EFFORT
            or type(scored.get('motion_decisions')) is not int or scored['motion_decisions'] <= 0
            or scored.get('process_wall_s') != 5400 or scored.get('native_wall_s') != 0):
        raise ValueError('Supply the L2-01 acquisition protocol with a common supported score budget')
    development_bytes = development_path.read_bytes()
    development = json.loads(development_bytes)
    development_sha = hashlib.sha256(development_bytes).hexdigest()
    bottleneck_bytes = bottleneck_path.read_bytes()
    bottleneck = json.loads(bottleneck_bytes)
    bottleneck_sha = hashlib.sha256(bottleneck_bytes).hexdigest()
    packet = json.loads(source_packet_path.read_text())
    source_ids = [row['episode_id'] for row in packet['episodes']]
    if (development.get('task_id') != 'L2-01' or development.get('role') != 'development'
            or bottleneck.get('task_id') != 'L2-01' or bottleneck.get('role') != 'development'
            or bottleneck.get('source_manifest_sha256') != development_sha
            or not source_ids or len(source_ids) != len(set(source_ids))
            or set(source_ids) != set(bottleneck.get('primary_episode_ids', []))
            or packet.get('partition') != 'train'):
        raise ValueError('Both acquisition arms require the same registered L2-01 development packet')
    packet_sha = hashlib.sha256(json.dumps(packet, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    development_layouts = set(development['layout_fingerprints'])
    development_scenes = set(development['layout_fingerprints'].values())
    snapshots = {'A': None}
    for arm, path in (('B', snapshot_b), ('C', snapshot_c)):
        snapshot = load_snapshot(path)
        snapshots[arm] = snapshot.sha256
        for summary in snapshot.skills:
            skill = snapshot.get(summary.skill_id)
            evidence = json.loads(skill.read('evidence.json'))
            if (evidence.get('source_packet_sha256') != packet_sha
                    or evidence.get('bottleneck_analysis_sha256') != (bottleneck_sha if arm == 'C' else None)
                    or not set(skill.source_refs) <= set(source_ids)):
                raise ValueError(f'Arm {arm} contains a skill outside its registered extraction strategy')
            report = json.loads(skill.read('verification.json'))
            for row in (*report['training_sources'], *report['outcomes']):
                if row['task_id'] != 'L2-01':
                    raise ValueError('Acquisition evaluation uses only L2-01 skill evidence')
                development_layouts.add(row['layout_id'])
                development_scenes.add(row['initial_scene_sha256'])
    if not isinstance(cases, list) or not cases:
        raise ValueError('Supply at least one previously unused native marker geometry')
    for case in cases:
        _validate_case(case, 'heldout')
        if case['layout_id'] in development_layouts or case['initial_scene_sha256'] in development_scenes:
            raise ValueError('Acquisition evaluation geometry overlaps development or skill qualification')
        if case['task_id'] != 'L2-01' or case['layout_id'] not in ACQUISITION_LAYOUTS:
            raise ValueError('Acquisition cases require a registered L2-01 held-out variant')
    if (len({row['episode_id'] for row in cases}) != len(cases)
            or len({(row['layout_id'], row['seed']) for row in cases}) != len(cases)):
        raise ValueError('Register distinct held-out episode IDs and layout/seed pairs')
    plan = {'schema_version': 1, 'scope': 'acquisition', 'arms': list(SKILL_USE_ARMS),
            'snapshot_sha256_by_arm': snapshots, 'source_packet_sha256': packet_sha,
            'development_manifest_sha256': development_sha, 'bottleneck_analysis_sha256': bottleneck_sha,
            'acquisition_protocol_sha256': hashlib.sha256(protocol_bytes).hexdigest(),
            'model': MODEL, 'reasoning_effort': EFFORT, 'scene_fingerprint': 'native_initial_poses',
            'budget': {name: scored[name] for name in ('motion_decisions', 'process_wall_s', 'native_wall_s')},
            'runtime_sha256': runtime_fingerprint(), 'cases': cases}
    return _write_plan(output, plan)


def arm_snapshot(plan, arm, path):
    expected = plan['snapshot_sha256_by_arm'][arm] if plan.get('scope') == 'acquisition' else plan['snapshot_sha256']
    if expected is None:
        if path is not None:
            raise ValueError('Unassisted acquisition arm A must omit a skill snapshot')
        return None
    if path is None:
        raise ValueError('This arm requires its registered frozen skill snapshot')
    snapshot = load_snapshot(Path(path))
    if snapshot.sha256 != expected:
        raise ValueError('The selected snapshot does not match the frozen study plan for this arm')
    return snapshot


def _write_plan(output, plan):
    with output.open('x',encoding='utf-8') as destination:
        json.dump(plan,destination,indent=2,ensure_ascii=False)
        destination.write('\n')
    return hashlib.sha256(output.read_bytes()).hexdigest()


def get_case(plan_path, expected_sha, case_id):
    contents = plan_path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected_sha:
        raise ValueError('Study plan fingerprint mismatch')
    plan = json.loads(contents)
    if 'runtime_sha256' in plan and plan['runtime_sha256'] != runtime_fingerprint():
        raise ValueError('Online EvoReuse source differs from the registered study')
    composition = (plan.get('scope') == 'composition' and plan.get('composition_skill_id')
                   and plan.get('composition_phase') in {'development', 'heldout'})
    diagnostic = plan.get('recommended_skill_id') and plan.get('scope') == 'development'
    acquisition = plan.get('scope') == 'acquisition'
    allowed = (SKILL_USE_ARMS,) if acquisition or composition or diagnostic else (ARMS, ('A', 'D'))
    if plan['model'] != MODEL or plan['reasoning_effort'] != EFFORT or tuple(plan['arms']) not in allowed:
        raise ValueError('Invalid model settings or arms in the registered comparison')
    case = next((item for item in plan['cases'] if item['episode_id']==case_id),None)
    if case is None:
        raise ValueError('Unknown registered case')
    return plan,case


def initial_fingerprint(output, method):
    if method == 'overview_png':
        return hashlib.sha256((output/'initial/overview.png').read_bytes()).hexdigest()
    if method == 'native_initial_poses':
        poses = json.loads((output/'scene.json').read_text())['household']['initial_poses']
        if not poses:
            raise ValueError('Native reset manifest lacks object poses')
        return hashlib.sha256(json.dumps(poses,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    raise ValueError('Unknown initial scene fingerprint method')


def verify_launch(plan,case,args):
    if args.task != case['task_id'] or args.seed != case['seed'] or args.model != plan['model'] or args.reasoning != plan['reasoning_effort']:
        raise ValueError('Live model, task or seed differs from the registered case')
    if args.max_decisions != plan['budget']['motion_decisions'] or args.budget_s != plan['budget']['process_wall_s']:
        raise ValueError('Live budgets differ from the registered comparison')
    if 'native_wall_s' in plan['budget'] and args.native_wall_s != plan['budget']['native_wall_s']:
        raise ValueError('Live native wall budget differs from the registered comparison')
    if args.smoke or args.fixed_source is not None or args.skill is not None:
        raise ValueError('A scored comparison requires a fresh online episode with the registered skill arm')
    observed = initial_fingerprint(args.output,plan.get('scene_fingerprint','overview_png'))
    if observed != case['initial_scene_sha256']:
        raise ValueError('Actual reset differs from the registered layout fingerprint')
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',type=Path)
    parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--motion-decisions',type=int)
    parser.add_argument('--wall-s',type=int)
    parser.add_argument('--development-cases',type=Path)
    parser.add_argument('--pose-fingerprint',action='store_true')
    parser.add_argument('--paired',action='store_true',help='Register arms A and D only')
    parser.add_argument('--recommend-skill',help='Register A/B/C marker development diagnostics using this C recommendation')
    parser.add_argument('--composition-skill')
    parser.add_argument('--composition-phase', choices=('development', 'heldout'))
    parser.add_argument('--composition-cases', type=Path)
    parser.add_argument('--acquisition-cases', type=Path)
    parser.add_argument('--acquisition-snapshot-b', type=Path)
    parser.add_argument('--acquisition-snapshot-c', type=Path)
    parser.add_argument('--acquisition-protocol', type=Path)
    parser.add_argument('--acquisition-development-manifest', type=Path)
    parser.add_argument('--acquisition-source-packet', type=Path)
    parser.add_argument('--acquisition-bottleneck-report', type=Path)
    args=parser.parse_args()
    acquisition_paths = (args.acquisition_snapshot_b, args.acquisition_snapshot_c, args.acquisition_protocol,
                         args.acquisition_development_manifest, args.acquisition_source_packet,
                         args.acquisition_bottleneck_report)
    if args.acquisition_cases or any(acquisition_paths):
        if (not args.acquisition_cases or not all(acquisition_paths) or args.snapshot or args.split
                or args.development_cases or args.recommend_skill or args.paired or args.pose_fingerprint
                or args.composition_skill or args.composition_phase or args.composition_cases
                or args.motion_decisions is not None or args.wall_s is not None):
            parser.error('Acquisition takes its own cases, protocol, evidence packet, development manifest and two snapshots')
        cases = json.loads(args.acquisition_cases.read_text())
        print(register_acquisition(*acquisition_paths, cases, args.out))
        return
    if args.snapshot is None:
        parser.error('Specify --snapshot for non-acquisition studies')
    decisions = 60 if args.motion_decisions is None else args.motion_decisions
    wall_s = 5400 if args.wall_s is None else args.wall_s
    if args.composition_skill:
        if (not args.composition_cases or not args.composition_phase or args.split or args.development_cases
                or args.recommend_skill or args.paired or args.pose_fingerprint):
            parser.error('Composition takes its own cases and phase')
        cases = json.loads(args.composition_cases.read_text())
        print(register_composition(args.snapshot, args.out, cases, args.composition_skill,
                                   args.composition_phase, decisions, wall_s))
        return
    if args.split is None or args.composition_cases or args.composition_phase:
        parser.error('Specify --split for non-composition studies')
    development = json.loads(args.development_cases.read_text()) if args.development_cases else None
    print(register(args.split,args.snapshot,args.out,decisions,wall_s,
                   development=development,pose_fingerprint=args.pose_fingerprint,paired=args.paired,
                   recommend_skill=args.recommend_skill))


if __name__ == '__main__':
    main()
