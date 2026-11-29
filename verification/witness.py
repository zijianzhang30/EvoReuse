"""Independent, task-level predicates for bounded TCP validation cases."""

import math


ARMS = ('left', 'right')
MAX_DELTA_M = 0.06


def xyz_vector(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 3
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
        raise ValueError('Expected three finite Cartesian coordinates')
    return tuple(map(float, values))


def validate_relative_tcp_witness(specification):
    required = {'kind', 'arm', 'delta_xyz_m', 'tolerance_m', 'max_actions'}
    optional = {'other_arm_tolerance_m', 'orientation_tolerance_deg', 'motion_bound_m'}
    if (not isinstance(specification, dict) or not required <= specification.keys()
            or specification.keys() - required - optional):
        raise ValueError('Witness needs kind, arm, delta_xyz_m, tolerance_m and max_actions')
    if specification['kind'] != 'relative_tcp_delta' or specification['arm'] not in ARMS:
        raise ValueError('Witness requires a relative_tcp_delta on the left or right arm')
    length = math.hypot(*xyz_vector(specification['delta_xyz_m']))
    if not 0 < length <= MAX_DELTA_M:
        raise ValueError('Witness displacement must be positive and within 0.06 m')
    bound = specification.get('motion_bound_m', MAX_DELTA_M)
    if type(bound) not in (int, float) or not length <= bound <= MAX_DELTA_M:
        raise ValueError('Witness motion bound must include the displacement and be at most 0.06 m')
    tolerance = specification['tolerance_m']
    if type(tolerance) not in (int, float) or not 0 < tolerance < length:
        raise ValueError('Witness tolerance must be positive and smaller than the displacement')
    other_tolerance = specification.get('other_arm_tolerance_m', tolerance)
    if type(other_tolerance) not in (int, float) or not 0 <= other_tolerance < length:
        raise ValueError('Other-arm tolerance must be nonnegative and smaller than the displacement')
    if 'orientation_tolerance_deg' in specification:
        angle = specification['orientation_tolerance_deg']
        if type(angle) not in (int, float) or not 0 <= angle <= 180:
            raise ValueError('Orientation tolerance must be between 0 and 180 degrees')
    if type(specification['max_actions']) is not int or not 1 <= specification['max_actions'] <= 8:
        raise ValueError('Witness max_actions must be an integer between 1 and 8')


def _unit_quaternion(values):
    if (not isinstance(values, (tuple, list)) or len(values) != 4
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
        raise ValueError('Expected four finite WXYZ quaternion coordinates')
    norm = math.hypot(*values)
    if not math.isclose(norm, 1.0, abs_tol=1e-3):
        raise ValueError('Expected a normalized measured WXYZ quaternion')
    return tuple(value / norm for value in values)


def relative_tcp_witness(before, after, actions, specification, *,
                         orientations_before=None, orientations_after=None):
    """Judge measured positions and trusted action records independently of the skill output.

    Positions map left/right to XYZ in metres. Include every submitted motion
    in `actions`; each record contains tool, arm, status, and target_xyz.
    For recorded measured endpoints, also provide final_xyz. If requested,
    `orientations_before` and `orientations_after` map arm to measured WXYZ.
    """
    validate_relative_tcp_witness(specification)
    before = {arm: xyz_vector(before[arm]) for arm in ARMS}
    after = {arm: xyz_vector(after[arm]) for arm in ARMS}
    arm = specification['arm']
    other = 'left' if arm == 'right' else 'right'
    delta = xyz_vector(specification['delta_xyz_m'])
    expected = tuple(start + increment for start, increment in zip(before[arm], delta))
    tolerance = specification['tolerance_m']
    bound = specification.get('motion_bound_m', MAX_DELTA_M)
    other_drift = math.dist(before[other], after[other])
    error = math.dist(after[arm], expected)

    scope = all(record.get('tool') == 'move_to' and record.get('arm') == arm for record in actions)
    bounded_targets = scope and all(
        math.dist(before[arm], xyz_vector(record.get('target_xyz'))) <= bound + 1e-9
        for record in actions
    )
    target_error = math.dist(expected, xyz_vector(actions[-1].get('target_xyz'))) if actions and scope else None
    measured_endpoints = [after[arm], *(xyz_vector(record['final_xyz']) for record in actions
                                       if record.get('arm') == arm and record.get('final_xyz') is not None)]
    peak_displacement = max(math.dist(before[arm], endpoint) for endpoint in measured_endpoints)
    checks = {
        'target_measured': error <= tolerance,
        'action_budget': 1 <= len(actions) <= specification['max_actions'],
        'only_witness_arm_commanded': scope,
        'other_arm_within_tolerance': other_drift <= specification.get('other_arm_tolerance_m', tolerance),
        'all_actions_accepted': all(record.get('status') == 'completed' for record in actions),
        'final_command_matches_specification': target_error is not None and target_error <= 1e-6,
        'targets_within_envelope': bounded_targets,
        'endpoints_within_envelope': peak_displacement <= bound + tolerance,
    }
    measurements = {
        'expected_xyz_m': expected, 'measured_xyz_m': after[arm], 'position_error_m': error,
        'other_arm_displacement_m': other_drift, 'peak_endpoint_displacement_m': peak_displacement,
        'final_target_error_m': target_error, 'requested_actions': len(actions),
    }
    if 'orientation_tolerance_deg' in specification:
        if orientations_before is None or orientations_after is None:
            raise ValueError('Orientation witness requires independent before and after orientations')
        start = _unit_quaternion(orientations_before[arm])
        final = _unit_quaternion(orientations_after[arm])
        distances = math.dist(start, final), math.dist(start, tuple(-value for value in final))
        angle_error = math.degrees(4 * math.atan2(min(distances), max(distances)))
        measurements['orientation_error_deg'] = angle_error
        checks['orientation_measured'] = angle_error <= specification['orientation_tolerance_deg']
    return {'checks': checks, 'measurements': measurements}
