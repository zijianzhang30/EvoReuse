def condition(robo, arguments):
    p = arguments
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
    paper = (np.min(rgb, axis=-1) >= p['paper_rgb'][0]) & (np.ptp(rgb, axis=-1) <= p['paper_rgb'][1])
    points = world[paper & np.all(np.isfinite(world), axis=-1)]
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
