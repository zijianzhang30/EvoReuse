"""Build the landmark-guided, locally calibrated L2-01 cap-grasp Skill."""

from inspect import getsource

from EvoReuse.runtime.skill_cell import validate_source


_PIXELS = ('body_row', 'body_col', 'cap_row', 'cap_col', 'collar_row', 'collar_col')
ARGUMENT_SCHEMA = {
    'type': 'object',
    'properties': {name: {'type': 'integer', 'minimum': 4, 'maximum': 4091}
                   for name in _PIXELS},
    'required': list(_PIXELS[:4]),
    'additionalProperties': False,
}


def sources():
    return {phase.__name__: validate_source(phase.__name__, getsource(phase))
            for phase in (condition, execute, verify)}


def condition(robo, arguments):
    if ('collar_row' in arguments) != ('collar_col' in arguments):
        print('hybrid cap expects paired optional collar pixel coordinates')
        return False
    state = robo.state()
    holder, receiver = state.arm('right'), state.arm('left')
    if (not .12 <= holder.gripper <= .39 or receiver.gripper < .28
            or np.linalg.norm(np.subtract(receiver.tcp_pos, holder.tcp_pos)) < .16):
        print('hybrid cap expects right barrel hold and parked open left arm')
        return False
    shape, world = robo.image('overview'), robo.world_map(camera='overview')
    depth = robo.depth('overview')
    pixels = [(arguments['body_row'], arguments['body_col']),
              (arguments['cap_row'], arguments['cap_col'])]
    if 'collar_row' in arguments:
        pixels.append((arguments['collar_row'], arguments['collar_col']))
    if (shape.shape[:2] != world.shape[:2] or depth.shape != world.shape[:2]
            or robo.state().step != state.step):
        print('hybrid cap RGB-D and robot state must share the same tick')
        return False
    points = []
    for row, col in pixels:
        if not (4 <= row < depth.shape[0]-4 and 4 <= col < depth.shape[1]-4):
            print('hybrid cap landmark outside overview', row, col)
            return False
        z = float(depth[row, col])
        patch = depth[row-2:row+3, col-2:col+3]
        point = world[row, col]
        if not np.isfinite(point).all() or z <= 0 or np.count_nonzero(abs(patch-z) < .008) < 9:
            print('hybrid cap landmark depth has insufficient local support', row, col)
            return False
        points.append(point)
    body, cap = points[:2]
    span = float(np.linalg.norm(cap-body))
    if (not .055 <= span <= .105 or abs(float(cap[2]-body[2])) > .62*span
            or not .015 <= np.linalg.norm(np.subtract(body, holder.tcp_pos)) <= .075
            or not .14 <= np.linalg.norm(np.subtract(cap, receiver.tcp_pos)) <= .31):
        print('hybrid cap landmarks disagree with visible held marker geometry', round(span, 4))
        return False
    if any(float(shape[row-2:row+3, col-2:col+3].mean()) > 155 for row, col in pixels[:2]):
        print('hybrid cap body and distal-cap marks must lie on the darker marker surface')
        return False
    rgb = shape.astype(float)
    blue = ((rgb[:,:,1]-rgb[:,:,0] > 35) & (rgb[:,:,2]-rgb[:,:,0] > 45)
            & np.isfinite(world[:,:,2]) & (depth > 0))
    if int(blue.sum()) < 100 or float(min(body[2], cap[2]))-float(np.median(world[:,:,2][blue])) < .035:
        print('hybrid cap marker and tabletop clearance are unconfirmed')
        return False
    axis = (cap-body)/span
    if len(points) == 3:
        delta = points[2]-body
        along = float(delta@axis)
        if not .26*span <= along <= .78*span or np.linalg.norm(delta-along*axis) > .012:
            print('hybrid cap collar is inconsistent with the other landmarks')
            return False
    strip = body + np.linspace(.12, .88, 21)[:,None] * (cap-body)
    meta = robo.camera_meta('overview')
    ext, intr = np.array(meta['extrinsic_matrix']), np.array(meta['intrinsic_matrix'])
    local = (strip-ext[:3,3]) @ ext[:3,:3]
    if np.any(local[:,2] >= -.01):
        return False
    uv = np.rint(np.column_stack((intr[1,2]+intr[1,1]*local[:,1]/local[:,2],
                                  intr[0,2]-intr[0,0]*local[:,0]/local[:,2]))).astype(int)
    if np.any(uv < 0) or np.any(uv >= np.array(depth.shape)):
        return False
    surface = world[uv[:,0],uv[:,1]]
    aligned = np.isfinite(surface).all(axis=1) & (np.linalg.norm(surface-strip, axis=1) < .011)
    if int(aligned.sum()) < 16:
        print('hybrid cap connected barrel and cap are not visible', int(aligned.sum()))
        return False
    return True


def execute(robo, arguments):
    start = robo.state()
    holder = start.arm('right')
    hand = np.array(holder.tcp_pos)
    world = robo.world_map(camera='overview')
    body = world[arguments['body_row'], arguments['body_col']].copy()
    cap = world[arguments['cap_row'], arguments['cap_col']].copy()
    axis = (cap-body).astype(float)
    span = np.linalg.norm(axis)
    if not np.isfinite(span) or not .055 <= span <= .105 or robo.state().step != start.step:
        print('hybrid cap marker changed before motion')
        return None
    axis /= span
    up = np.array([0.,0.,1.])-axis[2]*axis
    up /= np.linalg.norm(up)
    cross_axis = np.cross(up, axis)
    basis = np.column_stack((axis, cross_axis, up))
    # Approach frames measured in marker coordinates from a successful public
    # development staging move and reached cap contact. The distal landmark,
    # axis and gravity frame are re-grounded each call.
    offsets = np.array([[.01608,.04694,-.00683],[-.00346,.01220,-.00750]])
    rotations = ((.267399,-.296351,.662914,-.633418), (.188379,-.258145,.631822,-.706170))
    nominal = cap + offsets @ basis.T
    if (np.linalg.norm(nominal[0]-np.array(start.arm('left').tcp_pos)) > .29
            or np.linalg.norm(nominal[0]-nominal[1]) > .060
            or np.linalg.norm(nominal[1]-hand) < .067):
        print('hybrid cap local approach geometry outside bounded corridor')
        return None
    sky = world[:,:,2]
    rgb = robo.image('overview').astype(float)
    blue = ((rgb[:,:,1]-rgb[:,:,0] > 35) & (rgb[:,:,2]-rgb[:,:,0] > 45)
            & np.isfinite(sky))
    if int(blue.sum()) < 100:
        return None
    tray = float(np.median(sky[blue]))
    opened = robo.set_gripper('left', robo.OPEN, opening=.43)
    if (opened.status != 'completed' or opened.truncated
            or robo.state().arm('left').gripper < .39):
        print('hybrid cap left opening failed', opened.status)
        return None

    in_contact = False
    for trial, (retarget, roll) in enumerate((((0.,0.,0.),0.), ((.003,.002,.002),5.),
                                              ((-.003,.003,.001),-5.))):
        replan = False
        for phase, (origin, relative) in enumerate(zip(nominal, rotations)):
            state = robo.state()
            right, left = state.arm('right'), state.arm('left')
            if (np.linalg.norm(np.subtract(right.tcp_pos, hand)) > .003
                    or abs(np.array(right.tcp_quat_wxyz) @ holder.tcp_quat_wxyz) < .999
                    or abs(right.gripper-holder.gripper) > .035 or left.gripper < .39):
                print('hybrid cap holder drift or receiver opening lost')
                return None
            live = robo.world_map(camera='overview')
            live_body = live[arguments['body_row'],arguments['body_col']]
            live_cap = live[arguments['cap_row'],arguments['cap_col']]
            if (not np.isfinite([live_body,live_cap]).all()
                    or max(np.linalg.norm(live_body-body),np.linalg.norm(live_cap-cap)) > .005
                    or robo.state().step != state.step):
                print('hybrid cap stationary landmarks obscured or moved')
                return None
            target = origin + basis @ retarget
            if (target[2] < tray+.055 or np.linalg.norm(target-hand) < .067
                    or np.linalg.norm(np.subtract(target,left.tcp_pos)) > (.29 if phase == 0 else .065)):
                print('hybrid cap planned pose leaves measured corridor', trial, phase)
                return None
            w,x,y,z = np.array(relative)/np.linalg.norm(relative)
            local_rot = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                                  [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                                  [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
            r = math.radians(roll)
            roll_rot = np.array([[1.,0.,0.],[0.,math.cos(r),-math.sin(r)],
                                 [0.,math.sin(r),math.cos(r)]])
            a,b,c,d,e,f,g,h,i = (basis @ local_rot @ roll_rot).ravel()
            qmat = np.array([[a-e-i,b+d,c+g,h-f],[b+d,e-a-i,f+h,c-g],
                             [c+g,f+h,i-a-e,d-b],[h-f,c-g,d-b,a+e+i]])
            quat = tuple(np.linalg.eigh(qmat)[1][[3,0,1,2],-1])
            move = robo.move_to(tuple(target), arm='left', quat_wxyz=quat)
            print('hybrid cap approach', trial, phase, move.status, move.dist_to_target_m)
            if (move.status == 'completed' and move.reached and not move.blocked and not move.truncated
                    and move.dist_to_target_m is not None and move.dist_to_target_m <= .004
                    and move.orientation_error_deg is not None and move.orientation_error_deg <= 4.):
                continue
            after = robo.state().arm('left')
            unchanged = (np.linalg.norm(np.subtract(after.tcp_pos,left.tcp_pos)) < .0015
                         and abs(np.array(after.tcp_quat_wxyz) @ left.tcp_quat_wxyz) > .9998
                         and abs(after.gripper-left.gripper) < .025)
            if move.status != 'rejected' or move.reached or move.blocked or move.truncated or not unchanged:
                return None
            replan = True
            break
        if not replan:
            in_contact = True
            break
    if not in_contact:
        print('hybrid cap contact search exhausted')
        return None
    before_close = robo.state().arm('left')
    if before_close.gripper < .39:
        return None
    closed = robo.set_gripper('left', robo.CLOSE)
    state = robo.state()
    receiver, right = state.arm('left'), state.arm('right')
    if (closed.status != 'completed' or closed.truncated
            or not .12 <= receiver.gripper <= .39 or before_close.gripper-receiver.gripper < .045
            or not .12 <= right.gripper <= .39 or abs(right.gripper-holder.gripper) > .035
            or np.linalg.norm(np.subtract(right.tcp_pos, hand)) > .003):
        print('hybrid cap close has no retained obstructed grip', closed.status)
        return None
    # Register both visible surfaces at closure. Use several small public
    # patch references around the caller landmarks, in case one is occluded.
    close_world = robo.world_map(camera='overview')
    close_rgb = robo.image('overview')
    meta = robo.camera_meta('overview')
    ext, intr = np.array(meta['extrinsic_matrix']), np.array(meta['intrinsic_matrix'])
    refs = []
    for point, row, col in ((body, arguments['body_row'], arguments['body_col']),
                            (cap, arguments['cap_row'], arguments['cap_col'])):
        stamps = []
        for dy,dx in ((0,0),(0,3),(0,-3),(3,0),(-3,0),(3,3),(-3,-3)):
            r,c = row+dy,col+dx
            if not (2 <= r < close_world.shape[0]-2 and 2 <= c < close_world.shape[1]-2):
                continue
            anchor = close_world[r,c]
            xyz = close_world[r-2:r+3,c-2:c+3]
            patch = close_rgb[r-2:r+3,c-2:c+3].astype(float)
            valid = np.isfinite(xyz).all(axis=2) & (np.linalg.norm(xyz-anchor,axis=2) < .004)
            if (not np.isfinite(anchor).all() or np.linalg.norm(anchor-point) > .006
                    or int(valid.sum()) < 12 or np.ptp(patch[valid],axis=0).max() < 25):
                continue
            iy,ix = np.nonzero(valid)
            stamps.append((anchor.copy(), xyz[valid]-anchor, patch[valid], iy-2, ix-2))
        if not stamps:
            print('hybrid cap closure lacks visible probe landmarks')
            return None
        refs.append(stamps)
    if robo.state().step != state.step:
        print('hybrid cap proof references and TCP are out of sync')
        return None
    # Exactly one 7 mm proof, no repeat pull or full separation attempt.
    destination = np.array(receiver.tcp_pos)+.007*axis
    probe = robo.move_to(tuple(destination), arm='left', quat_wxyz=receiver.tcp_quat_wxyz)
    print('hybrid cap one bounded probe', probe.status, probe.dist_to_target_m)
    if (probe.status != 'completed' or not probe.reached or probe.blocked or probe.truncated
            or probe.dist_to_target_m is None or probe.dist_to_target_m > .0025):
        return None
    return {'axis':axis,'refs':refs,'left_close':np.array(receiver.tcp_pos),
            'right_hold':hand,'openings':[right.gripper,receiver.gripper],
            'close_step':state.step,'ext':ext,'intr':intr}


def verify(robo, arguments, result):
    if result is None:
        return False
    state = robo.state()
    holder, receiver = state.arm('right'), state.arm('left')
    axis = result['axis']
    movement = np.subtract(receiver.tcp_pos,result['left_close'])
    length = float(np.linalg.norm(movement))
    if (state.step <= result['close_step'] or not .005 <= length <= .012
            or float(movement@axis) < .85*length
            or np.linalg.norm(np.subtract(holder.tcp_pos,result['right_hold'])) > .004
            or any(not .12 <= arm.gripper <= .39 or abs(arm.gripper-opening) > .035
                   for arm, opening in zip((holder,receiver),result['openings']))):
        print('hybrid cap proof failed measured jaws or bounded probe', round(length,4))
        return False
    world = robo.world_map(camera='overview')
    rgb = robo.image('overview')
    meta = robo.camera_meta('overview')
    ext, intr = np.array(meta['extrinsic_matrix']), np.array(meta['intrinsic_matrix'])
    if (not np.allclose(ext,result['ext'],rtol=0,atol=1e-6)
            or not np.allclose(intr,result['intr'],rtol=0,atol=1e-6)
            or robo.state().step != state.step):
        return False
    # Texture, local calibrated geometry and separation between competing
    # matches all matter. Jaw obstruction and TCP movement alone never pass.
    grid = np.indices((19,19)).reshape(2,-1).T-9
    bounds = np.array(world.shape[:2])
    for index, references in enumerate(result['refs']):
        expected = movement if index else np.zeros(3)
        found = []
        for anchor, geometry, ink, rows, cols in references:
            local = (anchor+expected-ext[:3,3]) @ ext[:3,:3]
            if local[2] >= -.01:
                continue
            row = round(float(intr[1,2]+intr[1,1]*local[1]/local[2]))
            col = round(float(intr[0,2]-intr[0,0]*local[0]/local[2]))
            centers = np.array([row,col])+grid
            ir = centers[:,0,None]+rows
            ic = centers[:,1,None]+cols
            inside = ((centers>=0)&(centers<bounds)).all(axis=1)
            fit = inside & ((ir>=0)&(ir<bounds[0])&(ic>=0)&(ic<bounds[1])).all(axis=1)
            centers = np.clip(centers,0,bounds-1)
            ir,ic = np.clip(ir,0,bounds[0]-1),np.clip(ic,0,bounds[1]-1)
            xyz = world[centers[:,0],centers[:,1]]
            offset = xyz-anchor
            relative = world[ir,ic]-xyz[:,None]
            color = np.max(abs(rgb[ir,ic].astype(float)-ink[None]),axis=2)
            score = ((np.linalg.norm(relative-geometry[None],axis=2)<.0025)&(color<36)).mean(axis=1)
            score[~fit | ~(np.linalg.norm(offset-expected,axis=1)<.010)] = 0.
            best = int(np.argmax(score))
            rivals = (score>=score[best]-.08)&(np.linalg.norm(offset-offset[best],axis=1)>.004)
            if score[best] >= .75 and not np.any(rivals):
                found.append(offset[best])
        if not found:
            print('hybrid cap proof landmark not uniquely observed', index)
            return False
        values = np.array(found)
        if index:
            if not ((values@axis >= .004)
                    & (np.linalg.norm(values-expected,axis=1) <= .0035)).all():
                print('hybrid cap did not follow the bounded axial TCP move')
                return False
        elif not (np.linalg.norm(values,axis=1) <= .004).all():
            print('hybrid cap barrel moved during the probe')
            return False
    return True
