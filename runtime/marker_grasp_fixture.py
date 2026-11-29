"""Reproduce only the right-arm barrel clamp through the native R5 Cell API."""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
from math import dist, isfinite
from pathlib import Path

from EvoReuse.analysis.marker_stages import _state as marker_state
from EvoReuse.experiments.study import initial_fingerprint


REGISTRATION = Path(__file__).resolve().parents[1] / 'configs' / 'marker_grasp_fixtures.json'
REGISTRATION_SHA256 = '114be46676ab04a58b9f16fcd3b1db9dba1f68a6b46e1da3c2631580f2a02b1e'
NATIVE_LAYOUTS = {'l2_01_p01': 'L2-01_v3', 'baseline': 'L2-01'}
NATIVE_ROLES = {'right': 'left', 'left': 'right'}
STABLE_TICKS = 4


@dataclass(frozen=True)
class FixtureAction:
    tool: str
    values: tuple
    status: str
    reached: bool


@dataclass(frozen=True)
class MarkerGraspFixture:
    layout_id: str
    native_experiment_id: str
    scene_sha256: str
    source_archive: str
    source_calls_sha256: str
    source_episode_sha256: str
    call_indices: tuple[int, ...]
    holder_tcp_xyz: tuple[float, ...]
    actions: tuple[FixtureAction, ...]

    @property
    def registration_sha256(self):
        return REGISTRATION_SHA256

    @property
    def native_variant(self):
        return ('L2-01', self.native_experiment_id) if self.layout_id != 'baseline' else None

    @property
    def decisions(self):
        return len(self.actions)

    def cell_source(self):
        actions = [(action.tool, action.values, action.status, action.reached) for action in self.actions]
        return f'def prepare_right_grasp():\n    actions = {actions!r}\n' + '''    for tool, values, status, reached in actions:
        if tool == 'move_to':
            result = robo.move_to(values[0], arm='right', quat_wxyz=values[1])
        elif values[0] == 0:
            result = robo.set_gripper('right', robo.CLOSE)
        else:
            result = robo.set_gripper('right', robo.OPEN, opening=values[0])
        if result.status != status or result.reached != reached:
            raise ValueError('The native right-arm fixture diverged from its registered prefix')
prepare_right_grasp()
del prepare_right_grasp
'''

    def prepare(self, args, toolkit, backend):
        """Execute the hash-pinned prefix and audit the start gate off-policy."""
        if (args.task != 'L2-01' or args.layout != 'baseline' or backend.arms != NATIVE_ROLES
                or backend.host.config.experiment_id != self.native_experiment_id
                or backend.host.decisions != 0):
            raise ValueError('Use a fresh registered L2-01 native scene with the expected API arm roles')
        scene = initial_fingerprint(args.output, 'native_initial_poses')
        if scene != self.scene_sha256:
            raise ValueError('Actual native reset does not match the registered grasp fixture')

        before = toolkit.robo.state()
        flags = len(toolkit.sandbox_flags)
        ledger_offset = len(toolkit.robo._ledger.records)
        source = self.cell_source()
        response = toolkit.execute_tool('python', {'code': source}).result
        if any(key in response for key in ('exception', 'error', 'episode_finished')):
            raise RuntimeError(f'Native right-grasp fixture failed: {response}')
        calls = [record for record in toolkit.robo._ledger.records[ledger_offset:] if record.stateful]
        if (backend.host.decisions != self.decisions or len(calls) != self.decisions
                or len(toolkit.sandbox_flags) != flags or any(
                    call.tool != step.tool or call.kwargs.get('arm') != 'right'
                    or call.summary.get('status') != step.status or call.summary.get('reached') != step.reached
                    or not call.ok or call.error is not None
                    for call, step in zip(calls, self.actions))):
            raise RuntimeError('The setup Cell did not reproduce the original right-arm decisions')

        after = toolkit.robo.state()
        left_before, left_after = before.arm('left'), after.arm('left')
        holder = after.arm('right')
        left_drift = dist(left_before.tcp_pos, left_after.tcp_pos)
        joint_drift = dist(left_before.joints, left_after.joints)
        aperture_drift = abs(left_before.gripper - left_after.gripper)
        holder_pose_residual = dist(holder.tcp_pos, self.holder_tcp_xyz)
        if (after.terminated or after.truncated or after.decisions != self.decisions
                or left_drift > .002 or joint_drift > .02 or aperture_drift > .02
                or left_after.gripper < .25 or not .12 <= holder.gripper <= .39
                or holder_pose_residual > .004):
            raise RuntimeError('The public state does not match the parked-left, right-barrel-grip start')
        gate = _native_start_gate(args.output / 'episode.jsonl', self.decisions, after.step)
        return {
            'layout_id': self.layout_id, 'native_experiment_id': self.native_experiment_id,
            'scene_sha256': scene, 'registration_sha256': self.registration_sha256,
            'source_archive': self.source_archive, 'source_calls_sha256': self.source_calls_sha256,
            'source_episode_sha256': self.source_episode_sha256, 'source_call_indices': self.call_indices,
            'setup_cell_sha256': sha256(source.encode()).hexdigest(), 'setup_feedback': response,
            'setup_decisions': self.decisions, 'setup_end_tick': after.step,
            'left_tcp_drift_m': left_drift, 'left_joints_drift_rad': joint_drift,
            'left_opening_drift': aperture_drift, 'left_opening': left_after.gripper,
            'right_opening': holder.gripper, 'right_archive_tcp_error_m': holder_pose_residual,
            'offline_native_start_gate': gate,
        }


def _native_start_gate(trace, closing_step, end_tick):
    """Attest stable body-only contact. Keep these native labels out of the skill."""
    terminal = None
    ticks = deque(maxlen=STABLE_TICKS)
    started_closing = False
    with trace.open() as stream:
        for row in map(json.loads, stream):
            if row['event'] == 'decision' and row['step'] == closing_step:
                started_closing = True
            elif row['event'] == 'physics' and started_closing:
                ticks.append(row)
            elif row['event'] == 'transition' and row['step'] == closing_step:
                terminal = row
                break
    expected = list(range(end_tick - STABLE_TICKS + 1, end_tick + 1))
    if terminal is None or [row['tick'] for row in ticks] != expected:
        raise RuntimeError('Native trace lacks the final consecutive closing observations')
    for row in (*ticks, terminal):
        observed = marker_state(row)
        metrics = row['evaluation']['metrics']
        joined = metrics['criteria'].get('tip_in_cap_cavity')
        unassigned_contacts = (metrics['objects']['body']['fingers'][NATIVE_ROLES['left']],
                               *metrics['objects']['cap']['fingers'].values())
        if not observed.body_held or observed.cap_held or observed.lifted or observed.separated or joined is not True:
            raise RuntimeError('The native start gate requires stable body-only grasp before lift or cap approach')
        if any(not isfinite(force) or force > .05 for pair in unassigned_contacts for force in pair):
            raise RuntimeError('The native start gate found contact outside the designated right-arm body grasp')
    body = [row['evaluation']['metrics']['objects']['body'] for row in ticks]
    drift = max(dist(body[0]['pose'][:3], sample['pose'][:3]) for sample in body)
    minimum = min(min(sample['fingers'][NATIVE_ROLES['right']]) for sample in body)
    if not isfinite(drift) or drift > .002:
        raise RuntimeError('The native barrel contact was not stable over the final closing observations')
    return {'consecutive_ticks': expected, 'body_contacts_min_n': minimum, 'body_drift_m': drift,
            'right_body_only': True, 'cap_joined': True, 'assembly_lifted': False}


def load_fixture(layout_id):
    """Load the registered P01 or native-default development fixture."""
    raw = REGISTRATION.read_bytes()
    if sha256(raw).hexdigest() != REGISTRATION_SHA256:
        raise ValueError('The grasp fixture registration changed')
    document = json.loads(raw)
    if document['schema_version'] != 1 or document['task'] != 'L2-01' or layout_id not in NATIVE_LAYOUTS:
        raise ValueError('Unknown L2-01 grasp development fixture')
    entry = document['fixtures'][layout_id]
    if entry['native_experiment_id'] != NATIVE_LAYOUTS[layout_id]:
        raise ValueError('Fixture layout does not match its registered native experiment')
    actions = []
    for row in entry['actions']:
        if row['tool'] == 'move_to':
            values = (tuple(row['xyz']), tuple(row['quat_wxyz']))
        elif row['tool'] == 'set_gripper':
            values = (row['opening'],)
        else:
            raise ValueError('Only right-arm native pose and jaw commands may prepare a grasp fixture')
        actions.append(FixtureAction(row['tool'], values, row['status'], row['reached']))
    closing = FixtureAction('set_gripper', (0.,), 'completed', False)
    if not actions or actions[-1] != closing or closing in actions[:-1]:
        raise ValueError('The fixture must stop at its first stable barrel closure')
    source = entry['source']
    return MarkerGraspFixture(layout_id, entry['native_experiment_id'], entry['scene_sha256'], source['archive'],
                              source['calls_sha256'], source['episode_sha256'], tuple(source['call_indices']),
                              tuple(entry['holder_tcp_xyz']), tuple(actions))
