def condition(robo, arguments):
    try:
        s = robo.state()
        a = s.arm('right')
        p,q = np.asarray(a.tcp_pos),np.asarray(a.tcp_quat_wxyz)
        n = np.linalg.norm(q)
        if not (s.decisions<=32 and .76<=s.opening['right']<=1.01 and np.isfinite(p).all() and .99<=n<=1.01):
            return False
        w,x,y,z = q/n
        f = np.array([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
        if not -.98<f[2]<-.73:
            return False
        hand = p+.013*f
        fits = []
        for camera,stride in (('overview',2),('right_wrist',3)):
            xyz = np.asarray(robo.world_map(camera))[::stride,::stride,:3]
            rgb = np.asarray(robo.image(camera))[::stride,::stride,:3].astype(float)
            depth = np.asarray(robo.depth(camera))[::stride,::stride]
            valid = np.isfinite(xyz).all(axis=-1)&np.isfinite(depth)&(depth>0)
            if camera=='overview':
                body = xyz[valid]
            d = xyz-hand
            good = valid&(rgb.min(axis=-1)>115)&(np.ptp(rgb,axis=-1)<58)&(np.linalg.norm(d[...,:2],axis=-1)<.027)&(d[...,2]>-.010)&(d[...,2]<.005)
            v = xyz[good]
            if len(v)<14:
                continue
            levels,counts = np.unique(np.rint(v[:,2]/.001),return_counts=True)
            v = v[abs(v[:,2]-.001*levels[counts.argmax()])<.0013]
            if len(v)<14:
                continue
            lo,hi = np.quantile(v[:,:2],[.035,.965],axis=0)
            top = np.r_[(lo+hi)/2,np.median(v[:,2])]
            delta = top-hand
            if min(hi-lo)>=.011 and np.linalg.norm(delta[:2])<=.011 and -.007<=delta[2]<=.0035:
                fits.append((top,hi-lo,len(v)))
        if not fits or (len(fits)==1 and (fits[0][2]<30 or min(fits[0][1])<.014)):
            return False
        if len(fits)==2 and (abs(fits[0][0][2]-fits[1][0][2])>.003 or np.linalg.norm(fits[0][0][:2]-fits[1][0][:2])>.015):
            return False
        d = body-fits[0][0]
        near = np.linalg.norm(d[:,:2],axis=1)<.043
        return bool(all(np.count_nonzero(near&(d[:,2]>lo)&(d[:,2]<hi))>=24 for lo,hi in ((-.078,-.039),(-.135,-.092))))
    except Exception:
        return False
