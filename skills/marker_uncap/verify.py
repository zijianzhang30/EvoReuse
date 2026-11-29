def verify(robo, arguments, result):
    if result is None or len(result['trace']) not in (2, 3):
        return False
    state = robo.state()
    start, end = result['trace'][0], result['trace'][-1]
    body, cap = state.arm('right'), state.arm('left')
    if (state.step != end['step'] or state.truncated or not .12 <= body.gripper <= .39
            or not .12 <= cap.gripper <= .39
            or np.linalg.norm(np.asarray(body.tcp_pos)-result['body_tcp']) > .001
            or np.linalg.norm(np.asarray(cap.tcp_pos)-result['cap_tcp']) > .001
            or end['visible_gap_m'] < .008 or end['cap_mouth_m']-start['cap_mouth_m'] < .026
            or abs(end['cap_mouth_m']-start['cap_mouth_m']-end['tcp_axial_m']) > .006):
        return False
    camera = 'overview'
    if robo.camera_meta(camera) != result['camera_meta']:
        return False
    img, depth = robo.image(camera), robo.depth(camera)
    for name in ('body', 'cap'):
        r, c = result[name+'_pixel']
        point = robo.back_project(r, c, camera=camera)
        if point.step != state.step or np.linalg.norm(np.asarray(point.xyz)-result[name+'_surface']) > .002:
            return False
    body_surface = np.asarray(result['body_surface'])
    cap_surface = np.asarray(result['cap_surface'])
    if (np.linalg.norm(body_surface-result['initial_body_surface']) > .003
            or (cap_surface-body_surface)@np.asarray(result['axis']) < .025):
        return False
    rows, cols = np.asarray(result['gap_pixels'], dtype=int).T
    ray_depth = np.asarray(result['gap_ray_depth_m'])
    actual = depth[rows, cols]
    return bool(len(rows) >= 4 and img.shape == (*depth.shape, 3)
                and np.all(np.isfinite(actual) & (actual-ray_depth >= .025))
                and robo.state().step == state.step)
