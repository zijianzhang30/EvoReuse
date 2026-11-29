def condition(robo, arguments):
    if arguments:
        return False
    state = robo.state()
    cap, body = state.arm('left'), state.arm('right')
    xyz = np.asarray([cap.tcp_pos, body.tcp_pos], dtype=float)
    quaternions = np.asarray([cap.tcp_quat_wxyz, body.tcp_quat_wxyz], dtype=float)
    return bool(not state.truncated and xyz.shape == (2, 3) and np.isfinite(xyz).all()
                and .065 <= np.linalg.norm(xyz[0]-xyz[1]) <= .140
                and quaternions.shape == (2, 4) and np.isfinite(quaternions).all()
                and np.max(abs(np.linalg.norm(quaternions, axis=1)-1)) <= .01
                and .12 <= cap.gripper <= .39 and .12 <= body.gripper <= .39)
