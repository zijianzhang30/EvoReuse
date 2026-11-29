"""Use the live V0 Cell executor and independent measured TCP witness."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil

from EvoReuse.skills.library import Library
from EvoReuse.verification.runner import verify_candidate
from EvoReuse.verification.witness import relative_tcp_witness, validate_relative_tcp_witness


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _poses(state):
    return {side: state.arm(side).tcp_pos for side in ('left', 'right')}


class LiveEpisode:
    def __init__(self, toolkit, scene_digest, specification):
        self.toolkit = toolkit
        self.initial_scene_sha256 = scene_digest
        self.witness_spec = specification
        self.before = toolkit.robo.state()
        self.offset = len(toolkit.robo._ledger.records)
        self.decisions = toolkit.robo._backend.host.decisions

    def collect(self):
        after = self.toolkit.robo.state()
        records = self.toolkit.robo._ledger.records[self.offset:]
        actions = []
        for record in records:
            if record.stateful:
                actions.append({'tool':record.tool,'arm':record.kwargs.get('arm'),
                                'target_xyz':record.kwargs.get('xyz'),
                                'status':record.summary.get('status'),'reached':record.summary.get('reached')})
        arm = self.witness_spec['arm']
        witness = relative_tcp_witness(
            _poses(self.before),_poses(after),actions,self.witness_spec,
            orientations_before={arm:self.before.arm(arm).tcp_quat_wxyz},
            orientations_after={arm:after.arm(arm).tcp_quat_wxyz},
        )
        decisions = self.toolkit.robo._backend.host.decisions-self.decisions
        witness['checks'].update(native_reached=all(x['reached'] is True for x in actions),
                                 native_budget_accounted=decisions==len(actions))
        witness['measurements']['native_decisions'] = decisions
        trace = [{'event':'before','tcp':_poses(self.before)},*actions,{'event':'after','tcp':_poses(after)}]
        return witness,trace


class LiveAdapter:
    name = 'frozen-v0-r5-native'
    evidence_kind = 'native'

    def __init__(self, toolkit, scene_digest):
        self.toolkit, self.scene_digest = toolkit, scene_digest

    def validate_case(self, case):
        validate_relative_tcp_witness(case['witness'])

    @contextmanager
    def open(self, case, workspace):
        yield LiveEpisode(self.toolkit,self.scene_digest,case['witness'])


def native_verify(args, toolkit, plan_path):
    plan = json.loads(plan_path.read_text())
    dev = plan['dev']
    if not args.smoke or args.task != dev['task_id'] or args.seed != dev['seed']:
        raise ValueError('The V0 development episode does not match the declared development case')
    if dev['witness']['arm'] not in plan['available_manipulation_arms']:
        raise ValueError('The development witness arm must be independently approved')
    profile = json.loads((args.output/'task_card.json').read_text())
    actual_arms = profile['facts']['Manipulation arms'].split(', ')
    if dev['witness']['arm'] not in actual_arms:
        raise ValueError('The witness arm is not a native manipulation arm for this case')
    root = plan_path.parent
    skill = Library(root/plan['library']).get_candidate(plan['candidate_id'])
    scene_digest = sha(args.output/'initial/overview.png')
    inputs = args.output/'verification_inputs'
    inputs.mkdir()
    train = []
    for source in plan['train']:
        row = dict(source)
        trace = (root/row['trace_path']).resolve()
        if sha(trace) != row['trace_sha256']:
            raise ValueError('Training evidence changed since the development plan was declared')
        filename = f'train_{len(train)}.jsonl'
        shutil.copyfile(trace,inputs/filename)
        train.append({**row,'trace_path':filename})
    split = {'schema_version':1,'train':train,'dev':[{**dev,'episode_id':args.output.name,
                                                    'initial_scene_sha256':scene_digest}], 'heldout':[]}
    split_path = inputs/'split.json'
    split_path.write_text(json.dumps(split,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report = verify_candidate(skill,split_path,args.output/'evoreuse_verification',LiveAdapter(toolkit,scene_digest))
    return {'runtime':'none','status':'engineering_check','evoreuse_verified':report['passed']}
