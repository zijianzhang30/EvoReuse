def execute(robo, arguments):
    camera = 'overview'
    cap_arm, body_arm = 'left', 'right'
    capture = robo.state()
    if capture.terminated or capture.truncated:
        return None
    origins = [capture.arm(side) for side in (body_arm, cap_arm)]
    qi = np.asarray([arm.tcp_quat_wxyz for arm in origins], dtype=float)
    qi /= np.linalg.norm(qi, axis=1)[:, None]
    qw, qx, qy, qz = qi.T
    approach = np.stack((1-2*(qy*qy+qz*qz), 2*(qx*qy+qw*qz), 2*(qx*qz-qw*qy)), axis=1)
    tcp_initial = np.asarray([arm.tcp_pos for arm in origins], dtype=float)
    # Public R5 tool geometry: the pinch is approximately 10 mm along tool +X.
    jaw = tcp_initial+.010*approach
    origin = jaw[0]
    span = float(np.linalg.norm(jaw[1]-jaw[0]))
    if not .060 <= span <= .145:
        return None
    prior = (jaw[1]-origin)/span
    camera_meta = robo.camera_meta(camera)
    K = np.asarray(camera_meta['intrinsic_matrix'], dtype=float)
    T = np.asarray(camera_meta['extrinsic_matrix'], dtype=float)
    if (K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or np.any(camera_meta['distortion'])
            or np.max(abs(T[:3, :3].T@T[:3, :3]-np.eye(3))) > .001):
        return None

    trace = []
    initial_grip = np.asarray([arm.gripper for arm in origins], dtype=float)
    rail = .002*np.arange(int((span+.048+.035)/.002)+1)
    for phase in range(3):
        state = robo.state()
        arms = [state.arm(side) for side in (body_arm, cap_arm)]
        tcp = np.asarray([arm.tcp_pos for arm in arms], dtype=float)
        grip = np.asarray([arm.gripper for arm in arms], dtype=float)
        q = np.asarray([arm.tcp_quat_wxyz for arm in arms], dtype=float)
        if (not np.isfinite(tcp).all() or not np.isfinite(q).all() or state.truncated
                or np.linalg.norm(tcp[0]-tcp_initial[0]) > .003
                or not np.all((grip >= .12) & (grip <= .39)) or np.max(abs(grip-initial_grip)) > .035
                or np.min(abs(np.sum(q*qi, axis=1))) < .99965):
            print('stop: brace pose, jaws or orientation changed')
            return None
        img, depth = robo.image(camera), robo.depth(camera)
        surface = robo.world_map(camera)
        if (surface.shape != img.shape or img.shape != (*depth.shape, 3)
                or list(img.shape) != camera_meta['shape'] or robo.state().step != state.step
                or robo.camera_meta(camera) != camera_meta):
            print('stop: incompatible public RGB-D capture')
            return None

        # Fit the long surface between jaw neighborhoods. Short gripper edges and
        # the table fall outside the radial corridor or lack longitudinal support.
        if phase == 0:
            finite = np.isfinite(surface).all(axis=2)
            delta = surface[finite]-origin
            gray = img[finite].mean(axis=1)
            axial = delta@prior
            radial = np.linalg.norm(delta-axial[:, None]*prior, axis=1)
            support = (axial >= .018) & (axial <= span-.012) & (radial <= .013) & (gray < 158)
            points = delta[support]
            if len(points) < 150 or np.ptp(axial[support]) < .035:
                print('stop: pen shaft not visible between grasps')
                return None
            centered = points-np.median(points, axis=0)
            eig, basis = np.linalg.eigh(centered.T@centered/len(centered))
            axis = basis[:, 2]
            if axis@prior < 0:
                axis = -axis
            if axis@prior < .985 or eig[2] < 9*eig[1]:
                print('stop: shaft fit is not long and aligned with staged grips')
                return None
            xyz_ray = origin+rail[:, None]*axis
            axes_camera = (xyz_ray-T[:3, 3])@T[:3, :3]
            depths_ray = -axes_camera[:, 2]
            if np.any(depths_ray <= .05):
                return None
            px = np.rint(np.stack((K[1, 2]-K[1, 1]*axes_camera[:, 1]/depths_ray,
                                   K[0, 2]+K[0, 0]*axes_camera[:, 0]/depths_ray), axis=1)).astype(int)
            if np.any(px < 1) or np.any(px >= np.asarray(depth.shape)-1):
                print('stop: pen or separation path leaves the public view')
                return None
            # The projected span bounds a small working rectangle around the tube.
            low = np.maximum(0, px.min(axis=0)-60)
            high = np.minimum(depth.shape, px.max(axis=0)+61)
            region = (slice(low[0], high[0]), slice(low[1], high[1]))

        cloud, colors = surface[region], img[region]
        finite = np.isfinite(cloud).all(axis=2)
        cloud = cloud[finite]-origin
        colors = colors[finite].astype(float)
        axial = cloud@axis
        radial = np.linalg.norm(cloud-axial[:, None]*axis, axis=1)
        tube = (axial >= 0) & (axial <= rail[-1]) & (radial <= .014)
        labels = np.rint(axial[tube]/.002).astype(int)
        colors = colors[tube]
        red, green, blue = colors.T
        total = np.bincount(labels, minlength=len(rail))
        collar_color = (red >= 110) & (green-red >= 7) & (blue-red >= 12)
        silver = np.bincount(labels, weights=collar_color, minlength=len(rail))
        dark = np.bincount(labels, weights=colors.mean(axis=1) < 54, minlength=len(rail))
        collar = ((total >= 15) & (silver >= .55*total) & (rail >= .51*span) & (rail <= .80*span))
        collar_bins = np.flatnonzero(collar)
        if len(collar_bins) < 3 or np.max(np.diff(collar_bins)) > 2 or np.ptp(rail[collar]) > .016:
            print('stop: visible bright collar is missing or ambiguous')
            return None
        collar_position = float(np.average(rail[collar], weights=silver[collar]))
        collar_i = int(collar_bins[np.argmin(abs(rail[collar]-collar_position))])
        measured_depth = depth[px[:, 0], px[:, 1]]
        residual = measured_depth-depths_ray
        dark_shell = (total >= 15) & (dark >= .55*total) & (residual <= -.0049) & (residual >= -.021)
        sustained_shell = np.r_[np.lib.stride_tricks.sliding_window_view(dark_shell, 4).all(axis=1),
                                [False, False, False]]
        mouth_bins = np.flatnonzero(sustained_shell & (rail >= rail[collar_bins[-1]]+.0018))
        if not len(mouth_bins):
            print('stop: contiguous cap shell unavailable')
            return None
        mouth_i = int(mouth_bins[0])
        mouth_position = float(rail[mouth_i])
        cap_jaw = (tcp[1]+.010*approach[1]-origin)@axis
        if not .012 <= cap_jaw-mouth_position <= .042:
            print('stop: observed cap shell not in the grasp neighborhood')
            return None
        collar_xyz = surface[tuple(px[collar_i])]
        cap_i = mouth_i+2
        cap_xyz = surface[tuple(px[cap_i])]
        if not np.isfinite([collar_xyz, cap_xyz]).all():
            return None

        # Count an aperture only when consecutive rays have observed background
        # behind the previous contour. Missing depth or foreground is not clearance.
        clear = ((rail >= rail[collar_bins[-1]]+.012) & (rail < mouth_position-.002)
                 & (total < 6) & np.isfinite(measured_depth) & (residual >= .025))
        indices = np.flatnonzero(clear)
        groups = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
        gap = max(groups, key=len)
        trace.append({'step': state.step, 'collar_m': collar_position, 'cap_mouth_m': mouth_position,
                      'visible_gap_m': len(gap)*.002, 'tcp_axial_m': float((tcp[1]-tcp_initial[1])@axis)})
        print('public cap, collar, visible gap (m)', mouth_position, collar_position, len(gap)*.002)

        if phase == 0:
            if not .002 <= mouth_position-collar_position <= .017 or len(gap) >= 3:
                print('stop: this is not an assembled, staged marker')
                return None
            starting_collar = collar_xyz.copy()
            # Size the two bounded pulls from the observed cap mouth to the jaw.
            purchase = cap_jaw-mouth_position
            probe_m = float(np.clip(.68*purchase, .014, .020))
            travel_m = float(np.clip(probe_m+.94*purchase, .036, .048))
        else:
            previous, latest = trace[-2:]
            cap_advance = latest['cap_mouth_m']-previous['cap_mouth_m']
            tcp_advance = latest['tcp_axial_m']-previous['tcp_axial_m']
            side_error = tcp[1]-tcp_initial[1]-latest['tcp_axial_m']*axis
            if (np.linalg.norm(collar_xyz-starting_collar) > .003 or abs(collar_position-trace[0]['collar_m']) > .003
                    or np.linalg.norm(side_error) > .0035 or not .006 <= tcp_advance <= .031
                    or cap_advance < .006 or abs(cap_advance-tcp_advance) > .0055):
                print('stop: measured cap motion does not follow axial approach or body moved')
                return None
            if (len(gap) >= 4 and mouth_position-trace[0]['cap_mouth_m'] >= .026
                    and abs(mouth_position-trace[0]['cap_mouth_m']-latest['tcp_axial_m']) <= .006):
                return {'trace': trace, 'camera_meta': camera_meta, 'axis': axis.tolist(),
                        'body_tcp': tcp[0].tolist(), 'cap_tcp': tcp[1].tolist(),
                        'initial_body_surface': starting_collar.tolist(), 'body_pixel': px[collar_i].tolist(),
                        'cap_pixel': px[cap_i].tolist(), 'body_surface': collar_xyz.tolist(),
                        'cap_surface': cap_xyz.tolist(), 'gap_pixels': px[gap].tolist(),
                        'gap_ray_depth_m': depths_ray[gap].tolist()}
        if state.terminated or phase == 2:
            return None
        distance = probe_m if phase == 0 else travel_m
        goal = tcp_initial[1]+distance*axis
        m = robo.move_to(goal.tolist(), arm=cap_arm, quat_wxyz=qi[1].tolist())
        if (m.blocked or m.truncated or m.status not in ('completed', 'executing')
                or (not m.terminated and (not m.reached or m.dist_to_target_m is None or m.dist_to_target_m > .004))):
            print('stop: native pull declined or missed', m.status)
            return None
    return None
