"""Stage an open right-hand grasp at the upper edge of a seated bottle cap."""

def frame(robo, camera, stride):
    xyz = np.asarray(robo.world_map(camera))[::stride,::stride,:3]
    rgb = np.asarray(robo.image(camera))[::stride,::stride,:3].astype(float)
    depth = np.asarray(robo.depth(camera))[::stride,::stride]
    valid = np.isfinite(xyz).all(axis=-1)&np.isfinite(depth)&(depth>0)
    return xyz,rgb,valid

def top_band(points):
    if len(points)<14:
        return None
    levels,counts = np.unique(np.rint(points[:,2]/.001),return_counts=True)
    v = points[abs(points[:,2]-.001*levels[counts.argmax()])<.0013]
    if len(v)<14:
        return None
    lo,hi = np.quantile(v[:,:2],[.035,.965],axis=0)
    return np.r_[(lo+hi)/2,np.median(v[:,2])],hi-lo,len(v)

def locate(robo, settings):
    xyz,rgb,valid = frame(robo,'overview',2)
    p,c = xyz[valid],rgb[valid]
    if len(p)<500:
        return None,'insufficient overview RGB-D coverage'
    levels,counts = np.unique(np.rint(p[:,2]/.003),return_counts=True)
    k = counts.argmax()
    if counts[k]<.025*len(p):
        return None,'no dominant horizontal support height'
    table = float(np.median(p[abs(p[:,2]-.003*levels[k])<.0015,2]))
    height = xyz[...,2]-table
    low,high = settings['cap_height_m']
    rows,cols = np.nonzero(valid&(height>low)&(height<high))
    inner = (rows>0)&(cols>0)&(rows<xyz.shape[0]-1)&(cols<xyz.shape[1]-1)
    rows,cols = rows[inner],cols[inner]
    center = xyz[rows,cols]
    flat = np.ones(len(center),dtype=bool)
    for dr,dc in ((0,1),(0,-1),(1,0),(-1,0)):
        d = xyz[rows+dr,cols+dc]-center
        flat &= valid[rows+dr,cols+dc]&(abs(d[:,2])<.00085)&(np.linalg.norm(d,axis=1)<.007)
    top = center[flat]
    colors = rgb[rows[flat],cols[flat]]
    if len(top)<24:
        return None,'no supported cap-height plane in overview'
    cell = np.array([.014,.014,.0015])
    bins,counts = np.unique(np.floor(top/cell).astype(int),axis=0,return_counts=True)
    candidates = []
    r,g,b = c.T
    teal = (g>60)&(g-r>13)&(b-r>9)&(b>.72*g)&(g>.73*b)
    neutral = (colors.min(axis=1)>116)&(np.ptp(colors,axis=1)<58)
    for k in np.argsort(counts)[-40:][::-1]:
        if counts[k]<5:
            break
        seed = (bins[k]+.5)*cell
        local = (np.linalg.norm(top[:,:2]-seed[:2],axis=1)<.033)&(abs(top[:,2]-seed[2])<.0016)
        fit = top_band(top[local])
        if fit is None:
            continue
        cap,span,n = fit
        if n<24 or min(span)<.024 or max(span)>.047 or min(span)<.68*max(span):
            continue
        rt = np.linalg.norm(top[:,:2]-cap[:2],axis=1)
        disk = local&(abs(top[:,2]-cap[2])<.0012)
        radii = rt[disk]
        if len(radii)<24 or np.quantile(radii,.95)>.0245 or np.count_nonzero(radii<.009)<5:
            continue
        delta = p-cap
        rad = np.linalg.norm(delta[:,:2],axis=1)
        upper = (rad<.040)&(delta[:,2]>-.078)&(delta[:,2]<-.039)
        lower = (rad<.043)&(delta[:,2]>-.135)&(delta[:,2]<-.092)
        foot = (rad>.033)&(rad<.080)&(abs(p[:,2]-table)<.0035)
        if min(np.count_nonzero(upper),np.count_nonzero(lower))<24 or np.count_nonzero(foot)<20:
            continue
        if max(np.ptp(p[upper,:2],axis=0))<.018 or max(np.ptp(p[lower,:2],axis=0))<.020:
            continue
        collar = (rad<.031)&(delta[:,2]>-.059)&(delta[:,2]<-.015)
        chroma = min(1.,float(np.count_nonzero(collar&teal))/32.)
        light = float(np.mean(neutral[disk]))
        score = .60*light+.20*chroma+.12*min(1.,n/180.)+.08*(min(span)/max(span))
        if light>=.42:
            candidates.append((float(score),cap))
    distinct = []
    for k in np.argsort([item[0] for item in candidates])[::-1]:
        score,cap = candidates[k]
        if not any(np.linalg.norm(cap-old[1])<.019 for old in distinct):
            distinct.append((score,cap))
    if not distinct:
        return None,'cap-height planes lack a compact pale top over a supported bottle column'
    if len(distinct)>1 and distinct[0][0]-distinct[1][0]<settings['candidate_margin']:
        return None,'multiple bottle-shaped cap candidates have similar overview support'
    return distinct[0][1],''

def reacquire(robo, baseline):
    for camera,stride in (('overview',2),('right_wrist',3)):
        xyz,rgb,valid = frame(robo,camera,stride)
        good = valid&(rgb.min(axis=-1)>115)&(np.ptp(rgb,axis=-1)<58)
        v = xyz[good]
        d = v-baseline
        fit = top_band(v[(np.linalg.norm(d[:,:2],axis=1)<.027)&(abs(d[:,2])<.004)])
        if fit is not None and min(fit[1])>=.011 and abs(fit[0][2]-baseline[2])<=.0025 and np.linalg.norm(fit[0][:2]-baseline[:2])<=.012:
            return np.r_[baseline[:2],fit[0][2]]
    return None

def multiply(a,b):
    w,v = a[0],a[1:]
    t,u = b[0],b[1:]
    return np.r_[w*t-v@u,w*u+t*v+np.cross(v,u)]

def attitude(heading,pitch):
    z,y = (heading-math.pi/2)/2,pitch/2
    return multiply(np.array([math.cos(z),0.,0.,math.sin(z)]),np.array([math.cos(y),0.,math.sin(y),0.]))

def forward(q):
    w,x,y,z = q
    return np.array([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])

def aligned(robo):
    s = robo.state()
    a = s.arm('right')
    p,q = np.asarray(a.tcp_pos),np.asarray(a.tcp_quat_wxyz)
    n = np.linalg.norm(q)
    if not (s.decisions<=32 and .76<=s.opening['right']<=1.01 and np.isfinite(p).all() and .99<=n<=1.01):
        return False
    f = forward(q/n)
    if not -.98<f[2]<-.73:
        return False
    hand = p+.013*f
    fits = []
    for camera,stride in (('overview',2),('right_wrist',3)):
        xyz,rgb,valid = frame(robo,camera,stride)
        if camera=='overview':
            body = xyz[valid]
        d = xyz-hand
        good = valid&(rgb.min(axis=-1)>115)&(np.ptp(rgb,axis=-1)<58)&(np.linalg.norm(d[...,:2],axis=-1)<.027)&(d[...,2]>-.010)&(d[...,2]<.005)
        fit = top_band(xyz[good])
        if fit is None:
            continue
        top,span,count = fit
        delta = top-hand
        if min(span)>=.011 and np.linalg.norm(delta[:2])<=.011 and -.007<=delta[2]<=.0035:
            fits.append((top,span,count))
    if not fits or (len(fits)==1 and (fits[0][2]<30 or min(fits[0][1])<.014)):
        return False
    if len(fits)==2 and (abs(fits[0][0][2]-fits[1][0][2])>.003 or np.linalg.norm(fits[0][0][:2]-fits[1][0][:2])>.015):
        return False
    cap = fits[0][0]
    d = body-cap
    near = np.linalg.norm(d[:,:2],axis=1)<.043
    return bool(all(np.count_nonzero(near&(d[:,2]>lo)&(d[:,2]<hi))>=24 for lo,hi in ((-.078,-.039),(-.135,-.092))))

def finish(status,stage,reason,evidence=''):
    print(status,stage,reason,evidence)
    return {'status':status,'stage':stage,'reason':reason,'evidence':evidence}

def guard(robo,used,settings):
    s = robo.state()
    try:
        seconds = float(s.time_s)
    except AttributeError:
        seconds = float(s.step)
    return not (s.terminated or s.truncated or s.decisions>=settings['prepare_decisions'] or used>=settings['prepare_calls'] or seconds>=settings['prepare_seconds'])

def move(robo,goal,q):
    m = robo.move_to(goal.tolist(),arm='right',quat_wxyz=q.tolist())
    s = robo.state()
    if m.terminated or m.truncated or s.terminated or s.truncated:
        return 'stop','native terminal stop'
    a = s.arm('right')
    if m.reached and not m.blocked and np.linalg.norm(np.asarray(a.tcp_pos)-goal)<=.004 and abs(np.asarray(a.tcp_quat_wxyz)@q)>=.9975:
        return 'reached',str(m.status)
    detail = str(m.status)
    try:
        detail += ' '+str(m.message)
    except AttributeError:
        pass
    if 'start_collision' in detail:
        return 'stop','planner reports an invalid measured start'
    if m.blocked or m.steps_used!=0:
        return 'stop','blocked motion or incomplete endpoint: '+str(m.status)[:45]
    return 'reject',str(m.status)[:45]

def prepare(robo,parameters):
    used,stage = 0,'localize'
    try:
        if not guard(robo,used,parameters):
            return finish('recovery_needed',stage,'native stop or preparation budget reached')
        baseline,reason = locate(robo,parameters)
        if baseline is None:
            return finish('recovery_needed',stage,reason)
        s = robo.state()
        a = s.arm('right')
        reset,qreset = np.asarray(a.tcp_pos),np.asarray(a.tcp_quat_wxyz)
        delta = baseline[:2]-reset[:2]
        if not (np.isfinite(reset).all() and .99<=np.linalg.norm(qreset)<=1.01 and .045<np.linalg.norm(delta)<.65):
            return finish('recovery_needed','transit','reset arm pose is outside the staging envelope')
        bearing = math.atan2(float(delta[0]),float(-delta[1]))
        cap = baseline.copy()
        stage = 'open'
        if s.opening['right']<.81:
            if not guard(robo,used,parameters):
                return finish('recovery_needed',stage,'native stop or preparation budget reached')
            m = robo.set_gripper('right',robo.OPEN,opening=parameters['open_fraction'])
            used += 1
            s = robo.state()
            cap = reacquire(robo,baseline)
            if m.terminated or m.truncated or s.terminated or s.truncated or m.blocked or s.opening['right']<.76:
                return finish('recovery_needed',stage,'right jaws did not reach the needed open state')
            if cap is None:
                return finish('recovery_needed',stage,'localized top cannot be confirmed after jaw opening')
        stage = 'transit'
        transit = np.r_[reset[:2]+parameters['transit_fraction']*delta,max(reset[2]+.025,cap[2]+parameters['transit_clearance_m'])]
        detail = ''
        for q in (qreset/np.linalg.norm(qreset),attitude(bearing-math.radians(54),math.radians(60))):
            if not guard(robo,used,parameters):
                return finish('recovery_needed',stage,'native stop or preparation budget reached',detail)
            outcome,detail = move(robo,transit,q)
            used += 1
            cap = reacquire(robo,baseline)
            if outcome=='stop' or cap is None:
                return finish('recovery_needed',stage,detail if outcome=='stop' else 'seated cap top lost after transit')
            if outcome=='reached':
                break
        else:
            return finish('recovery_needed',stage,'both elevated transit attitudes rejected',detail)
        stage = 'hover'
        for h,pitch,offset in zip(parameters['hover_clearance_m'],parameters['hover_pitch_deg'],parameters['hover_offset_deg']):
            if not guard(robo,used,parameters):
                return finish('recovery_needed',stage,'hover search budget reached',detail)
            q = attitude(bearing-math.radians(offset),math.radians(pitch))
            outcome,detail = move(robo,cap+np.array([0.,0.,h]),q)
            used += 1
            cap = reacquire(robo,baseline)
            if outcome=='stop' or cap is None:
                return finish('recovery_needed',stage,detail if outcome=='stop' else 'seated cap top lost after hover attempt')
            if outcome=='reached':
                break
        else:
            return finish('recovery_needed',stage,'bounded tilted hover goals rejected',detail)
        stage = 'capture_alignment'
        for h,pitch,offset in zip(parameters['capture_height_m'],parameters['capture_pitch_deg'],parameters['capture_offset_deg']):
            if not guard(robo,used,parameters):
                return finish('recovery_needed',stage,'capture search budget reached',detail)
            q = attitude(bearing-math.radians(offset),math.radians(pitch))
            goal = cap+np.array([0.,0.,h])-.013*forward(q)
            outcome,detail = move(robo,goal,q)
            used += 1
            cap = reacquire(robo,baseline)
            if outcome=='stop' or cap is None:
                return finish('recovery_needed',stage,detail if outcome=='stop' else 'seated cap top lost near the open jaws')
            if outcome=='reached' and aligned(robo):
                dz = np.asarray(robo.state().arm('right').tcp_pos)[2]-cap[2]
                return finish('ready',stage,'open upper-cap alignment and bottle column confirmed','TCP %.0f mm above observed cap, %d native calls'%(1000*dz,used))
        return finish('recovery_needed',stage,'no reachable capture pose passed live alignment',detail)
    except Exception as exc:
        return finish('recovery_needed',stage,'public observation or native call failed',str(exc)[:105])
