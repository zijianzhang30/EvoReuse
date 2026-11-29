"""Deterministic synthetic motion fixture; its results never authorize promotion."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math

from pyrualean._robot import RobotBase
from pyrualean.arms import ArmToolkit


from EvoReuse.verification.witness import (
    ARMS, MAX_DELTA_M, relative_tcp_witness, validate_relative_tcp_witness, xyz_vector,
)


def _reset_state(task_id, layout_id):
    key = json.dumps([task_id, layout_id], separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    pattern = hashlib.sha256(key).digest()
    offsets = tuple((value - 128) / 10_000 for value in pattern[:6])
    return {
        'left': (0.20 + offsets[0], -0.18 + offsets[1], 0.90 + offsets[2]),
        'right': (0.20 + offsets[3], 0.18 + offsets[4], 0.90 + offsets[5]),
    }


def _scene_digest(positions):
    canonical = json.dumps(positions, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def mock_scene_sha256(task_id, layout_id):
    """Fingerprint the actual synthetic reset positions, independently of seed labels."""
    return _scene_digest(_reset_state(task_id, layout_id))


@dataclass(frozen=True)
class _Arm:
    tcp_pos: tuple
    tcp_quat_wxyz: tuple


@dataclass(frozen=True)
class _State:
    task: str
    tcp: dict
    terminated: bool = False
    truncated: bool = False

    def arm(self, name):
        return _Arm(self.tcp[name]['xyz'], self.tcp[name]['quat_wxyz'])

    @property
    def right(self):
        return self.arm('right')

    @property
    def left(self):
        return self.arm('left')


@dataclass(frozen=True)
class _Move:
    reached: bool
    ok: bool
    status: str
    final_xyz: tuple
    dist_to_target_m: float
    orientation_error_deg: float
    blocked: bool = False
    truncated: bool = False
    terminated: bool = False


class _MockBackend:
    def __init__(self, case):
        self.task = case['task_id']
        self.initial = _reset_state(self.task, case['layout_id'])
        self.positions = self.initial.copy()
        self.trace = [{'event': 'reset', 'positions': self.initial.copy()}]
        self.commands = []
        self.steps = 0

    def _state(self):
        return {'task': self.task,
                'tcp': {arm: {'xyz': xyz, 'quat_wxyz': (1, 0, 0, 0)} for arm, xyz in self.positions.items()}}

    def execute_tool(self, name, arguments):
        if name == 'view_env_state':
            if arguments['step'] != -1:
                raise ValueError('Only the latest state is available')
            self.trace.append({'event': 'observe', 'positions': self.positions.copy()})
            return {'state': self._state()}
        if name != 'move_to':
            raise ValueError(f'Unsupported mock primitive: {name}')

        arm = arguments['arm']
        target = xyz_vector(arguments['xyz'])
        quaternion = arguments['quat_wxyz']
        fixed_orientation = quaternion is None or tuple(quaternion) in ((1,0,0,0),(-1,0,0,0))
        accepted = (len(self.commands) < 8 and math.dist(self.initial[arm], target) <= MAX_DELTA_M + 1e-9
                    and fixed_orientation)
        if accepted:
            self.positions[arm] = target
            self.steps += 1
        status = 'completed' if accepted else 'rejected'
        evidence = {'event': 'motion', 'tool': 'move_to', 'arm': arm, 'target_xyz': target,
                    'status': status, 'final_xyz': self.positions[arm]}
        self.commands.append(evidence)
        self.trace.append(evidence)
        return {'state': self._state(), 'log': {'result': {
            'ok': accepted, 'reached': accepted, 'status': status, 'final_xyz': self.positions[arm],
            'dist_to_target_m': math.dist(self.positions[arm], target), 'orientation_error_deg': 0.0}}}

    def solved(self):
        return False

    def env_steps(self):
        return self.steps

    def cancel(self):
        pass


class _MockRobot(RobotBase):
    """Minimal real ArmToolkit-compatible implementation of R5 public state and motion."""

    def _state_from_envelope(self, envelope):
        return _State(**envelope['state'])

    def _summary_dict(self):
        return self._current_state().tcp

    def move_to(self, xyz, arm='right', quat_wxyz=None):
        if arm not in ARMS:
            raise ValueError('Use the left or right arm')
        return self._stateful('move_to', {'xyz': xyz, 'arm': arm, 'quat_wxyz': quat_wxyz},
                              lambda payload: _Move(**payload))


@dataclass
class _Episode:
    toolkit: ArmToolkit
    backend: _MockBackend
    specification: dict

    @property
    def initial_scene_sha256(self):
        return _scene_digest(self.backend.initial)

    def collect(self):
        backend = self.backend
        positions = backend.positions.copy()
        orientation = {arm: (1, 0, 0, 0) for arm in ARMS}
        witness = relative_tcp_witness(backend.initial, positions, backend.commands, self.specification,
                                       orientations_before=orientation, orientations_after=orientation)
        return witness, [*backend.trace, {'event': 'synthetic_readback', 'positions': positions}]



class MockAdapter:
    """Run one bounded synthetic TCP displacement in the official Python Cell tool."""

    name = 'mock-r5-tcp'
    evidence_kind = 'synthetic'

    def validate_case(self, case):
        validate_relative_tcp_witness(case['witness'])

    @contextmanager
    def open(self, case, workspace):
        backend = _MockBackend(case)
        toolkit = ArmToolkit(_MockRobot(backend), arm='cells', workspace=workspace,
                             max_turns=1, images='none', feedback='rich')
        yield _Episode(toolkit, backend, case['witness'])
