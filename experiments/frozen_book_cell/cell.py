def _result(status, stage, reason, evidence=None):
    result = {'status': status, 'stage': stage, 'reason': reason}
    if evidence is not None:
        result['evidence'] = evidence
    return result


def _qmul(a, b):
    w, x, y, z = a
    s, i, j, k = b
    return np.array([w*s-x*i-y*j-z*k, w*i+x*s+y*k-z*j,
                     w*j-x*k+y*s+z*i, w*k+x*j-y*i+z*s])


def _axisq(axis, angle):
    q = np.zeros(4)
    q[0] = math.cos(angle / 2)
    q[axis + 1] = math.sin(angle / 2)
    return q


def _orientation(heading, slope, roll):
    pitched = _qmul(_axisq(2, heading), _axisq(1, -math.atan(slope)))
    return _qmul(pitched, _axisq(0, roll))


def _paper(rgb, p):
    return ((np.min(rgb, axis=-1) >= p['paper_rgb'][0]) &
            (np.ptp(rgb, axis=-1) <= p['paper_rgb'][1]))


def _height(plane, origin, xy):
    return (xy - origin) @ plane[:2] + plane[2]


def _cover_plane(points, origin, gradient, p):
    if len(points) < 24:
        return None
    xy = points[:, :2] - origin
    residual = points[:, 2] - xy @ gradient
    base = np.min(residual)
    bins = np.floor((residual - base) / p['plane_bin']).astype(int)
    peak = np.argmax(np.bincount(bins))
    plane = np.array([gradient[0], gradient[1], base + (peak + .5)*p['plane_bin']])
    for tolerance in (2*p['plane_band'], p['plane_band']):
        good = np.abs(points[:, 2] - _height(plane, origin, points[:, :2])) < tolerance
        if np.count_nonzero(good) < 24:
            return None
        design = np.column_stack((xy[good], np.ones(np.count_nonzero(good))))
        plane, _, rank, _ = np.linalg.lstsq(design, points[good, 2], rcond=None)
        if rank < 3:
            return None
    return plane


def _book(points, plane, origin, ref_y, positive_edge, p):
    if len(points) < 40:
        return None
    lo, hi = np.quantile(points[:, 1], [.12, .87])
    if hi - lo < 6*p['edge_slice']:
        return None
    slices = []
    for y in np.linspace(lo, hi, 15):
        band = points[np.abs(points[:, 1] - y) < p['edge_slice']]
        if len(band) >= 5:
            q = .99 if positive_edge else .01
            slices.append([np.median(band[:, 1]) - ref_y, np.quantile(band[:, 0], q)])
    if len(slices) < 5:
        return None
    samples = np.asarray(slices)
    fit = np.polyfit(samples[:, 0], samples[:, 1], 1)
    errors = samples[:, 1] - np.polyval(fit, samples[:, 0])
    centered = np.abs(errors - np.median(errors))
    good = centered <= max(p['edge_slice'], 3*np.median(centered))
    if np.count_nonzero(good) >= 5:
        fit = np.polyfit(samples[good, 0], samples[good, 1], 1)
    slope, edge_x = fit
    rear = np.array([slope, 1.0]) / math.sqrt(1 + slope*slope)
    across = np.array([rear[1], -rear[0]])
    base = np.array([edge_x, ref_y])
    delta = points[:, :2] - base
    strip = np.abs(delta @ across) < p['rear_strip']
    if np.count_nonzero(strip) < 12:
        return None
    corner = base + rear*np.quantile(delta[strip] @ rear, .994)
    return {'plane': plane, 'origin': origin, 'corner': corner,
            'rear': rear, 'across': across, 'edge_x': float(edge_x)}


def _scene(robo, p, ref_y=None):
    world = np.asarray(robo.world_map('overview'))
    rgb = np.asarray(robo.image('overview'), dtype=float)
    finite = np.all(np.isfinite(world), axis=-1)
    red, green, blue = rgb[::3, ::3].transpose(2, 0, 1)
    cyan = ((green > 52) & (green - red > 19) & (blue - red > 33) &
            (blue - red > .38*blue) & (blue >= green - 12))
    box = world[::3, ::3][cyan & finite[::3, ::3]]
    if len(box) < 30:
        return None
    center = np.median(box, axis=0)
    box = box[np.all(np.abs(box - center) < p['box_cluster'], axis=1)]
    if len(box) < 30:
        return None
    origin = np.median(box[:, :2], axis=0)
    lid_z = np.quantile(box[:, 2], .95)
    low, high = p['cover_above_box']
    with np.errstate(invalid='ignore'):
        region = (np.all(np.abs(world[:, :, :2] - origin) < p['scene_xy'], axis=-1) &
                  (world[:, :, 2] > lid_z + low) & (world[:, :, 2] < lid_z + high))
    valid = finite & _paper(rgb, p) & region
    sparse = world[::3, ::3]
    keep = valid[::3, ::3]
    neighboring = keep[:-1, :-1] & keep[:-1, 1:] & keep[1:, :-1]
    anchors = sparse[:-1, :-1][neighboring]
    horizontal = sparse[:-1, 1:][neighboring] - anchors
    vertical = sparse[1:, :-1][neighboring] - anchors
    normals = np.cross(horizontal, vertical)
    nonvertical = np.abs(normals[:, 2]) > 1e-9
    gradients = -normals[nonvertical, :2] / normals[nonvertical, 2, None]
    planar = np.max(np.abs(gradients), axis=1) < p['cover_slope_limit']
    gradients = gradients[planar]
    coarse = anchors[nonvertical][planar]
    if len(coarse) < 48:
        return None
    top_plane = _cover_plane(coarse, origin, np.median(gradients, axis=0), p)
    if top_plane is None:
        return None
    full = world[valid]
    full_gap = _height(top_plane, origin, full[:, :2]) - full[:, 2]
    top_points = full[np.abs(full_gap) < p['plane_band']]
    if len(top_points) < 40:
        return None
    split_x = np.median(top_points[:, 0])
    gap_low, gap_high = p['cover_gap']
    coarse_gap = _height(top_plane, origin, coarse[:, :2]) - coarse[:, 2]
    mid_mask = (coarse[:, 0] > split_x) & (coarse_gap > gap_low) & (coarse_gap < gap_high)
    middle_plane = _cover_plane(coarse[mid_mask], origin, top_plane[:2], p)
    if middle_plane is None:
        return None
    mid_residual = full[:, 2] - _height(middle_plane, origin, full[:, :2])
    middle_points = full[(full[:, 0] > split_x) & (full_gap > gap_low) &
                         (full_gap < gap_high) & (np.abs(mid_residual) < p['plane_band'])]
    if ref_y is None:
        ref_y = float(np.median(top_points[:, 1]))
    top = _book(top_points, top_plane, origin, ref_y, False, p)
    middle = _book(middle_points, middle_plane, origin, ref_y, True, p)
    if top is None or middle is None:
        return None
    return {'right': top, 'left': middle, 'ref_y': ref_y}


def _targets(scene, p):
    targets = {}
    across = scene['right']['across']
    heading = math.atan2(across[1], across[0]) - math.pi/2 + p['heading_bias']
    forward = np.array([math.cos(heading), math.sin(heading)])
    lateral = np.array([-forward[1], forward[0]])
    for index, side in enumerate(('right', 'left')):
        book = scene[side]
        inset, back, below = p[side + '_grasp']
        xy = book['corner'] + inset*book['across'] + back*book['rear']
        z = _height(book['plane'], book['origin'], xy) - below
        grasp = np.array([xy[0], xy[1], z])
        slope = book['plane'][:2] @ forward + p['pitch_bias'][index]
        roll = math.pi/2 if side == 'right' else -math.pi/2
        poses = {'grasp': grasp, 'quat': _orientation(heading, slope, roll)}
        for name in ('standoff', 'near'):
            back, cross, up = p[side + '_' + name]
            xy = grasp[:2] - back*forward + cross*lateral
            poses[name] = np.array([xy[0], xy[1], grasp[2] + up])
        targets[side] = poses
    return targets


def _wrist_view(robo, side, cover, p):
    points = np.asarray(robo.world_map(side + '_wrist'))[::3, ::3].reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    delta = points[:, :2] - cover['corner']
    view = points[np.all(np.abs(delta) < p['wrist_patch'], axis=1)]
    residual = view[:, 2] - _height(cover['plane'], cover['origin'], view[:, :2])
    return int(np.count_nonzero(np.abs(residual) < 2*p['plane_band']))


def _move(robo, side, xyz, quat, stage):
    m = robo.move_to(xyz.tolist(), arm=side, quat_wxyz=quat.tolist())
    s = robo.state()
    evidence = {'arm': side, 'native_status': m.status, 'reached': bool(m.reached)}
    if m.truncated or s.truncated:
        return _result('recovery_needed', stage, 'Native motion was truncated.', evidence)
    if m.terminated or s.terminated:
        return _result('recovery_needed', stage, 'Native motion terminated before the corrective turn.', evidence)
    if m.blocked or not m.reached:
        return _result('recovery_needed', stage, 'The native planner or controller did not reach the observed target.', evidence)
    return None


def _gripper(robo, side, close, p):
    if close:
        g = robo.set_gripper(side, robo.CLOSE)
        stage = side + '_grasp'
    else:
        g = robo.set_gripper(side, robo.OPEN, opening=p['open_command'])
        stage = side + '_open'
    s = robo.state()
    evidence = {'arm': side, 'native_status': g.status}
    if s.terminated or s.truncated:
        return _result('recovery_needed', stage, 'Native gripper action ended the episode.', evidence)
    opening = s.opening[side] if g.opening is None else g.opening
    evidence['opening'] = float(opening)
    if close:
        lo, hi = p['contact_opening']
        if g.status != 'completed' or not lo < opening < hi:
            return _result('recovery_needed', stage, 'Closure did not show the archived partial-opening contact proxy.', evidence)
    elif g.status != 'completed' or not opening > p['open_min']:
        return _result('recovery_needed', stage, 'The jaws did not open sufficiently for the rear approach.', evidence)
    return None


def _resume_ready(robo, p):
    s = robo.state()
    if s.terminated or s.truncated:
        return False
    if s.decisions == 0:
        return True
    arms = ('right', 'left')
    heads = []
    for roll_sign, side in zip((1, -1), arms):
        if not p['resume_opening'][0] < s.opening[side] < p['resume_opening'][1]:
            return False
        q = np.asarray(s.arm(side).tcp_quat_wxyz, dtype=float)
        qnorm = np.linalg.norm(q)
        if not np.isfinite(qnorm) or qnorm == 0:
            return False
        w, x, y, z = q / qnorm
        if roll_sign*2*(y*z + w*x) < .9:
            return False
        h = np.array([1 - 2*(y*y + z*z), 2*(x*y + w*z)])
        hnorm = np.linalg.norm(h)
        if hnorm < .9:
            return False
        heads.append(h / hnorm)
    if heads[0] @ heads[1] < math.cos(p['resume_yaw_match']):
        return False
    forward = heads[0] + heads[1]
    forward /= np.linalg.norm(forward)
    across = np.array([-forward[1], forward[0]])
    rgb = np.asarray(robo.image('overview'), dtype=float)[::2, ::2]
    world = np.asarray(robo.world_map('overview'))[::2, ::2]
    points = world[_paper(rgb, p) & np.all(np.isfinite(world), axis=-1)]
    slopes = []
    for side in arms:
        delta = points - np.asarray(s.arm(side).tcp_pos)
        u = delta[:, :2] @ across
        v = delta[:, :2] @ forward
        dz = delta[:, 2]
        local = ((np.abs(u) < 4*p['rear_strip']) & (v > -.025) & (v < .23) &
                 (dz > .002) & (dz < .023))
        a = np.column_stack((u[local], v[local], dz[local]))
        edge = []
        for v_slice in np.linspace(.046, .196, 13):
            band = a[np.abs(a[:, 1] - v_slice) < 2*p['edge_slice']]
            if len(band) >= 5:
                q = .01 if side == 'right' else .99
                edge.append([np.median(band[:, 1]), np.quantile(band[:, 0], q)])
        if len(edge) < 8:
            return False
        edge = np.asarray(edge)
        line = np.polyfit(edge[:, 0], edge[:, 1], 1)
        side_points = a[np.abs(a[:, 0] - np.polyval(line, a[:, 1])) < p['rear_strip']]
        if len(side_points) < 15:
            return False
        rear = float(np.quantile(side_points[:, 1], .012))
        cross = float(np.polyval(line, rear))
        cross_lo, cross_hi = p['resume_' + side + '_edge']
        rear_lo, rear_hi = p['resume_rear_edge']
        if not (cross_lo < cross < cross_hi and rear_lo < rear < rear_hi):
            return False
        slopes.append(float(line[0]))
    spread = math.atan(slopes[0]) - math.atan(slopes[1])
    return bool(p['resume_spread'][0] < spread < p['resume_spread'][1])


def _turn(robo, origin, quat, p, evidence):
    stage = 'right_corrective_turn'
    angle, lift = p['right_turn']
    xyz = origin + np.array([0.0, 0.0, lift])
    target_quat = _qmul(_axisq(2, math.radians(angle)), quat)
    m = robo.move_to(xyz.tolist(), arm='right', quat_wxyz=target_quat.tolist())
    s = robo.state()
    evidence['native_status'] = m.status
    evidence['reached'] = bool(m.reached)
    evidence['terminated'] = bool(m.terminated or s.terminated)
    evidence['truncated'] = bool(m.truncated or s.truncated)
    angle_error = m.orientation_error_deg
    if angle_error is not None and np.isfinite(angle_error):
        evidence['turn_error_deg'] = round(float(angle_error), 3)
    if evidence['truncated']:
        return _result('recovery_needed', stage, 'Native feedback truncated the corrective turn.', evidence)
    if evidence['terminated']:
        if (not m.blocked and (m.status == 'executing' or m.reached) and
                angle_error is not None and np.isfinite(angle_error) and angle_error < abs(angle)):
            return _result('completed', stage, 'Native termination during the progressing corrective turn matches the archived completion event.', evidence)
        return _result('recovery_needed', stage, 'Native termination gave an ambiguous corrective-turn outcome.', evidence)
    return _result('recovery_needed', stage, 'The corrective turn returned without the native completion event seen in the trace.', evidence)


def prepare(robo, parameters):
    p = parameters
    s = robo.state()
    if s.terminated or s.truncated:
        return _result('recovery_needed', 'entry', 'The native episode has already stopped.')
    if s.decisions != 0:
        if not _resume_ready(robo, p):
            return _result('recovery_needed', 'entry', 'The live state does not show the two rear contacts and fourth-pull cover geometry needed for the corrective turn.')
        right = robo.state().arm('right')
        q = np.asarray(right.tcp_quat_wxyz, dtype=float)
        return _turn(robo, np.asarray(right.tcp_pos, dtype=float), q / np.linalg.norm(q), p,
                     {'entry': 'fourth_pull', 'opening': {side: float(s.opening[side]) for side in ('right', 'left')}})

    scene = _scene(robo, p)
    if scene is None:
        return _result('recovery_needed', 'localize_stack', 'Overview RGB-D did not resolve the two cover planes and their rear edges above the cyan box.')
    targets = _targets(scene, p)
    arms = ('right', 'left')
    for side in arms:
        pose = targets[side]
        failure = _move(robo, side, pose['standoff'], pose['quat'], side + '_standoff')
        if failure is not None:
            return failure
    standoff_views = [_wrist_view(robo, side, scene[side], p) for side in arms]
    for side in arms:
        failure = _gripper(robo, side, False, p)
        if failure is not None:
            return failure
    for side in arms:
        pose = targets[side]
        failure = _move(robo, side, pose['near'], pose['quat'], side + '_near')
        if failure is not None:
            return failure
    for side in arms:
        pose = targets[side]
        failure = _move(robo, side, pose['grasp'], pose['quat'], side + '_grasp_approach')
        if failure is not None:
            return failure
        failure = _gripper(robo, side, True, p)
        if failure is not None:
            return failure
    grasp_views = [_wrist_view(robo, side, scene[side], p) for side in arms]
    s = robo.state()
    left_start = np.array(s.arm('left').tcp_pos, dtype=float)
    right_start = np.array(s.arm('right').tcp_pos, dtype=float)
    ref_y = scene['ref_y']
    before = _scene(robo, p, ref_y)
    if before is None:
        before = scene
    initial_edges = np.array([before[side]['edge_x'] for side in ('left', 'right')])
    middle = scene['left']
    across = middle['across']
    pull_axis = np.array([1.0, across[1]/across[0], middle['plane'][0]])
    evidence = {'standoff_wrist_cover_points': standoff_views,
                'grasp_wrist_cover_points': grasp_views, 'edge_shift_mm': []}
    shift = None
    for distance in p['left_pull']:
        xyz = left_start + distance*pull_axis
        failure = _move(robo, 'left', xyz, targets['left']['quat'], 'left_pull')
        if failure is not None:
            failure['evidence']['target_displacement_mm'] = round(1000*distance, 1)
            failure['evidence']['edge_shift_mm'] = evidence['edge_shift_mm']
            return failure
        s = robo.state()
        openings = {side: float(s.opening[side]) for side in arms}
        evidence['opening'] = openings
        lo, hi = p['contact_opening']
        if any(not lo < openings[side] < hi for side in arms):
            return _result('recovery_needed', 'left_pull', 'A gripper left the observed contact-opening range during the pull.', evidence)
        observed = _scene(robo, p, ref_y)
        shift = None
        if observed is None:
            evidence['edge_shift_mm'].append(None)
        else:
            edges = np.array([observed[side]['edge_x'] for side in ('left', 'right')])
            shift = edges - initial_edges
            evidence['edge_shift_mm'].append([round(1000*float(d), 2) for d in shift])
    if shift is None or shift[0] - shift[1] < p['differential_shift_min']:
        if not _resume_ready(robo, p):
            return _result('recovery_needed', 'verify_fourth_pull', 'The overview did not establish that the middle cover advanced relative to the top cover for the corrective turn.', evidence)
        evidence['fourth_pull_pose_observed'] = True
    return _turn(robo, right_start, targets['right']['quat'], p, evidence)

prepare(robo, {'paper_rgb': [120, 48], 'box_cluster': [0.23, 0.24, 0.095], 'scene_xy': [0.3, 0.36], 'cover_above_box': [0.007, 0.087], 'cover_gap': [0.012, 0.032], 'cover_slope_limit': 0.24, 'plane_bin': 0.002, 'plane_band': 0.0021, 'edge_slice': 0.0025, 'rear_strip': 0.016, 'heading_bias': -0.039, 'pitch_bias': [-0.004, 0.0], 'right_grasp': [0.018, 0.006, 0.013], 'left_grasp': [-0.0085, 0.0065, 0.0111], 'right_standoff': [0.051, 0.001, 0.0137], 'left_standoff': [0.0385, 0.001, 0.02425], 'right_near': [0.02, 0.0, -0.00025], 'left_near': [0.0165, 0.0, -0.00015], 'open_command': 0.52, 'open_min': 0.43, 'contact_opening': [0.15, 0.45], 'left_pull': [0.017, 0.037, 0.059, 0.079], 'right_turn': [-10.0, 0.004], 'wrist_patch': [0.028, 0.055], 'differential_shift_min': 0.012, 'resume_opening': [0.24, 0.35], 'resume_yaw_match': 0.058, 'resume_right_edge': [-0.035, -0.007], 'resume_left_edge': [-0.003, 0.024], 'resume_rear_edge': [0.005, 0.032], 'resume_spread': [0.3, 0.46]})
