def _scene(robo):
    W = np.asarray(robo.world_map('overview'))[::2, ::2]
    I = np.asarray(robo.image('overview'))[::2, ::2, :3].astype(float)
    r, g, b = np.moveaxis(I, 2, 0)
    valid = np.isfinite(W).all(axis=2)
    blue = W[valid & (g-r > 34) & (b-r > 49) & (b >= g-10)]
    if len(blue) < 100:
        raise ValueError('Blue support has insufficient depth')
    blue = blue[np.linalg.norm(blue[:, :2]-np.median(blue[:, :2], axis=0), axis=1) < .22]
    if len(blue) < 100:
        raise ValueError('Blue support is spatially ambiguous')
    ref = np.quantile(blue, [.1, .9], axis=0).mean(axis=0)
    lid = np.quantile(blue[:, 2], .92)
    near = valid & (np.linalg.norm(W[:, :, :2]-ref[:2], axis=2) < .33) & (W[:, :, 2] > lid+.006) & (W[:, :, 2] < lid+.112)
    low = I.min(axis=2)
    spread = I.max(axis=2)-low
    A, B = W[1:, :-1]-W[:-1, :-1], W[:-1, 1:]-W[:-1, :-1]
    N = np.cross(A, B)
    good = (abs(N[:, :, 2]) > 1e-8) & (np.linalg.norm(N[:, :, :2], axis=2) < .29*abs(N[:, :, 2])) & (np.linalg.norm(A, axis=2) < .008) & (np.linalg.norm(B, axis=2) < .008) & (near & (low > 141) & (spread < 65))[:-1, :-1]
    P = W[:-1, :-1][good]
    if len(P) < 400:
        raise ValueError('White covers have insufficient planar depth')
    grad = np.median(-N[good][:, :2]/N[good][:, 2:3], axis=0)
    h = P[:, 2]-P[:, :2]@grad
    counts, bins = np.histogram(h, bins=np.arange(h.min()-.001, h.max()+.004, .002))
    j = np.argmax(np.convolve(counts, [1, 2, 1], mode='same'))
    top = P[abs(h-(bins[j]+bins[j+1])/2) < .0045]
    pt = np.linalg.lstsq(np.c_[top[:, :2], np.ones(len(top))], top[:, 2], rcond=None)[0]
    dz = P[:, 2]-P[:, :2]@pt[:2]-pt[2]
    top = P[abs(dz) < .0018]
    if len(top) < 350 or np.linalg.norm(pt[:2]) > .23:
        raise ValueError('Top cover plane is ambiguous')
    sample = top[::max(1, len(top)//2200), :2]
    best = np.inf
    for angle in np.linspace(0, np.pi/2, 71):
        e = np.r_[np.cos(angle), np.sin(angle)]
        f = np.r_[-e[1], e[0]]
        spans = np.diff(np.quantile(sample@np.column_stack((e, f)), [.004, .996], axis=0), axis=0)[0]
        if spans.prod() < best:
            best, u = spans.prod(), e if spans[0] < spans[1] else f
    mid = P[(dz < -.011) & (dz > -.031)]
    lo, hi = np.quantile(top[:, :2]@u, [.004, .996])
    x = mid[:, :2]@u
    plus = np.count_nonzero((x > hi+.004) & (x < hi+.125))
    minus = np.count_nonzero((x < lo-.004) & (x > lo-.125))
    if max(plus, minus) < 95 or min(plus, minus) > .65*max(plus, minus):
        raise ValueError('Middle cover does not have an unambiguous exposed side')
    if minus > plus:
        u = -u
    v = np.r_[-u[1], u[0]]
    camera = np.asarray(robo.camera_meta('overview')['extrinsic_matrix'])[:2, 3]
    if (top[:, :2].mean(axis=0)-camera)@v < 0:
        v = -v
    lo, hi = np.quantile(top[:, :2]@u, [.003, .997])
    front, back = np.quantile(top[:, :2]@v, [.003, .997])
    width, length = hi-lo, back-front
    if not (.098 < width < .181 and .165 < length < .279):
        raise ValueError('Top cover dimensions are ambiguous')
    yc = (front+back)/2
    x, y = mid[:, :2]@u, mid[:, :2]@v
    mid = mid[(x > hi+.004) & (x < hi+.125) & (y > front-.033) & (y < back+.033)]
    if len(mid) < 95:
        raise ValueError('Middle cover is occluded')
    pm = np.linalg.lstsq(np.c_[mid[:, :2], np.ones(len(mid))], mid[:, 2], rcond=None)[0]
    mid = mid[abs(mid[:, 2]-mid[:, :2]@pm[:2]-pm[2]) < .0022]
    x, y = mid[:, :2]@u, mid[:, :2]@v
    strips = []
    for f in (.17, .31, .69, .82):
        station = front+f*length
        xs = x[abs(y-station) < .035*length]
        if len(xs) >= 13:
            strips.append([station-yc, np.quantile(xs, .985)])
    if len(strips) < 3 or np.linalg.norm(pm[:2]-pt[:2]) > .16:
        raise ValueError('Middle edge is missing in three separated strips')
    F = np.asarray(strips)
    slope, edge = np.linalg.lstsq(np.c_[F[:, 0], np.ones(len(F))], F[:, 1], rcond=None)[0]
    if abs(slope) > .27 or np.max(abs(F[:, 1]-slope*F[:, 0]-edge)) > .0045:
        raise ValueError('Middle edge strips disagree')
    D = W[near & (low > 91) & (spread < 76)]
    x, y = D[:, :2]@u, D[:, :2]@v
    h = D[:, 2]-D[:, :2]@pt[:2]-pt[2]
    bottom = (h > -.060) & (h < -.034) & (y > front-.035) & (y < front+.038) & (x > lo-.025) & (x < hi+.025)
    if np.count_nonzero(bottom) < 65:
        raise ValueError('Bottom book front is occluded')
    marks = []
    for a, b in ((.21, .43), (.53, .75)):
        lane = bottom & (x > lo+a*width) & (x < lo+b*width)
        if np.count_nonzero(lane) < 14:
            raise ValueError('Bottom book front is missing in one lane')
        y0 = np.quantile(y[lane], .13)
        z0 = np.median(D[lane & (abs(y-y0) < .006), 2])
        marks.append(np.r_[(lo+(a+b)*width/2)*u+y0*v, z0])
    support = np.quantile(x[bottom], .98)-(edge-.95*width)
    center = (lo+hi)/2*u+yc*v
    middle = edge*u+yc*v
    K = np.array([np.r_[center, center@pt[:2]+pt[2]], np.r_[middle, middle@pm[:2]+pm[2]], *marks, ref])
    if not np.isfinite(K).all():
        raise ValueError('Stack landmarks have missing depth')
    return K, u, v, pt, pm, lo, hi, front, back, edge, slope, support


def _quat(R):
    a, b, c = R[0]
    d, e, f = R[1]
    g, h, i = R[2]
    K = np.array([[a-e-i,b+d,c+g,h-f], [b+d,e-a-i,f+h,c-g], [c+g,f+h,i-a-e,d-b], [h-f,c-g,d-b,a+e+i]])/3
    q = np.linalg.eigh(K)[1][:, -1][[3, 0, 1, 2]]
    return q if q[0] >= 0 else -q


def _goal(scene, side, variant, phase, p):
    _, u, v, pt, pm, lo, hi, front, back, edge, slope, _ = scene
    angle = np.deg2rad(p[side+'_yaw_deg'][variant])
    pitch = np.deg2rad(p[side+'_pitch_deg'][variant])
    station = front+p[side+'_station'][variant]*(back-front)
    if side == 'right':
        pl = pt
        xy = lo*u+station*v
        if variant == 2:
            xy = (lo+.15*(hi-lo))*u+back*v
        planar = np.sin(angle)*u-np.cos(angle)*v
    else:
        pl = pm
        xy = (edge+slope*(station-(front+back)/2))*u+station*v
        planar = -np.sin(angle)*u-np.cos(angle)*v
    n = np.r_[-pl[:2], 1.]
    n /= np.linalg.norm(n)
    a = np.r_[planar, pl[:2]@planar]
    a /= np.linalg.norm(a)
    t = np.cos(pitch)*a-np.sin(pitch)*n
    b = -np.cos(pitch)*n-np.sin(pitch)*a
    c = np.cross(t, b)
    tip = np.r_[xy, xy@pl[:2]+pl[2]]-.010*n
    if phase == 'high':
        tip = tip-.024*a+p['high_clearance_m']*n
    else:
        tip = tip-p['standoff_m']*a
    return tip-.017*t-.003*c, _quat(np.column_stack((t, b, c)))


def _registered(s, scene, side):
    _, u, v, pt, pm, lo, hi, front, back, edge, slope, _ = scene
    arm = s.arm(side)
    w, x, y, z = arm.tcp_quat_wxyz
    a = np.r_[1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
    c = np.r_[2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)]
    tip = np.asarray(arm.tcp_pos)+.017*a+.003*c
    pl = pt if side == 'right' else pm
    n = np.r_[-pl[:2], 1.]
    n /= np.linalg.norm(n)
    a -= (a@n)*n
    a /= np.linalg.norm(a)
    du, dv = a[:2]@u, a[:2]@v
    tx, ty = tip[:2]@u, tip[:2]@v
    yc = (front+back)/2
    if side == 'left' and du-slope*dv < -.55:
        gap = (edge+slope*(ty-yc)-tx)/(du-slope*dv)
        lane = .27 < (ty+gap*dv-front)/(back-front) < .75
    elif side == 'right' and du > .35:
        gap = (lo-tx)/du
        lane = .67 < (ty+gap*dv-front)/(back-front) < .98
    elif side == 'right' and abs(du) < .30 and dv < -.85:
        gap = (back-ty)/dv
        lane = .07 < (tx+gap*du-lo)/(hi-lo) < .37
    else:
        return False
    return bool(lane and .004 <= gap <= .016 and -.015 <= tip[2]-tip[:2]@pl[:2]-pl[2] <= -.006 and .32 <= s.opening[side] <= .48)


def _report(status, stage, reason, evidence=''):
    print(status, stage, reason, evidence)
    return {'status': status, 'stage': stage, 'reason': reason, 'evidence': evidence}


def prepare(robo, parameters):
    stage, first, calls = 'localize', '', 0
    try:
        scene = _scene(robo)
        initial, axis, normal = scene[0], scene[1], scene[3][:2]
        if not (.016 <= scene[9]-scene[6] <= .061 and scene[11] >= .073):
            return _report('recovery_needed', stage, 'Middle overhang or lower support is outside the usable range')
        for side in ('right', 'left'):
            stage, first = side+'_approach', ''
            opening = parameters[side+'_opening']
            staged = False
            for variant in range(3):
                for phase in ('high', 'open', 'low'):
                    s = robo.state()
                    if s.terminated or s.truncated or s.decisions >= 17 or s.step >= 18000 or calls >= 15:
                        return _report('recovery_needed', stage, first or 'Preparation limit or native terminal stop')
                    if phase == 'open' and abs(s.opening[side]-opening) <= .012:
                        continue
                    calls += 1
                    if phase == 'open':
                        m = robo.set_gripper(side, robo.OPEN, opening=opening)
                    else:
                        goal, q = _goal(scene, side, variant, phase, parameters)
                        m = robo.move_to(goal.tolist(), arm=side, quat_wxyz=q.tolist())
                    s = robo.state()
                    if s.terminated or s.truncated or m.truncated or (phase != 'open' and m.terminated):
                        return _report('recovery_needed', stage, 'Native terminal stop', phase)
                    finding = phase+' '+str(m.status)+' after '+str(m.steps_used)+' steps'
                    scene = _scene(robo)
                    if np.max(np.linalg.norm(scene[0]-initial, axis=1)) > .006 or np.linalg.norm(scene[1]-axis) > .053 or np.linalg.norm(scene[3][:2]-normal) > .052:
                        return _report('recovery_needed', stage, 'A book or the support shifted during staging', finding)
                    if phase == 'open':
                        if abs(s.opening[side]-opening) > .018:
                            return _report('recovery_needed', stage, 'Measured opening missed the staging band', finding)
                    elif m.blocked or not m.reached:
                        msg = str(m.message)
                        if m.status == 'rejected' and m.steps_used == 0 and not m.blocked and 'goal_ik_not_found' in msg and 'start_collision' not in msg:
                            first = first or finding+' for an edge approach'
                            break
                        return _report('recovery_needed', stage, finding, msg[:110])
                else:
                    if _registered(s, scene, side):
                        staged = True
                        break
                    first = first or 'Measured open jaw missed the observed edge standoff'
            if not staged:
                return _report('recovery_needed', stage, first or 'No candidate produced a usable standoff')
        stage = 'ready_check'
        s = robo.state()
        scene = _scene(robo)
        if s.terminated or s.truncated or s.decisions > 17 or s.step >= 18000 or not (.016 <= scene[9]-scene[6] <= .061 and scene[11] >= .073) or not all(_registered(s, scene, side) for side in ('right', 'left')):
            return _report('recovery_needed', stage, 'Both open jaws and supported extraction must be visible at handoff')
        evidence = 'overhang_mm='+str(round(1000*(scene[9]-scene[6])))+' overlap_mm='+str(round(1000*scene[11]))+' calls='+str(calls)
        return _report('ready', stage, 'Open jaws registered at the top and middle book edges', evidence)
    except (ValueError, IndexError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError, np.linalg.LinAlgError) as exc:
        return _report('recovery_needed', stage, str(exc)[:116], first)
