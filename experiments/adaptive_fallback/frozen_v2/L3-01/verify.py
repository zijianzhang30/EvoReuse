def verify(robo, arguments, result):
    try:
        if result.get('status')!='complete':
            return False
        seat,old,local = (np.asarray(result[k],dtype=float) for k in ('seat','cap','local'))
        anchors = np.asarray(result['anchors'],dtype=float)
        follow = np.asarray(result['follow'],dtype=float)
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (seat,old,local)) or anchors.shape!=(12,5) or not np.isfinite(anchors).all():
            return False
        if follow.shape!=(2,3) or not np.isfinite(follow).all() or np.min(follow[:,:2])<.003 or np.max(abs(follow[:,0]-follow[:,1]))>.0037 or np.max(follow[:,2])>.007:
            return False
        s = robo.state()
        a = s.arm('right')
        p,q = np.asarray(a.tcp_pos),np.asarray(a.tcp_quat_wxyz)
        g = float(s.opening['right'])
        n = np.linalg.norm(q)
        if not (np.isfinite(p).all() and .99<=n<=1.01 and .43<=g<=.75 and abs(g-result['opening'])<=.05):
            return False
        w,x,y,z = q/n
        R = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
        hand = p+.013*R[:,0]
        tops,lows = [],[]
        for cam,stride in (('overview',2),('right_wrist',3)):
            v = np.asarray(robo.world_map(cam))[::stride,::stride,:3]
            c = np.asarray(robo.image(cam))[::stride,::stride,:3].astype(float)
            d = np.asarray(robo.depth(cam))[::stride,::stride]
            ok = np.isfinite(v).all(axis=-1)&np.isfinite(d)&(d>0)
            if cam=='overview':
                rr,cc = anchors[:,:2].astype(int).T
                if np.any(rr<0) or np.any(cc<0) or np.any(rr>=v.shape[0]) or np.any(cc>=v.shape[1]):
                    return False
                stable = ok[rr,cc]&(np.linalg.norm(v[rr,cc]-anchors[:,2:],axis=1)<=.003)
                if min(np.count_nonzero(stable[:6]),np.count_nonzero(stable[6:]))<4:
                    return False
                ov = v[ok]
            white = ok&(c.min(axis=-1)>115)&(np.ptp(c,axis=-1)<58)
            rel = v-hand
            near = white&(np.linalg.norm(rel[...,:2],axis=-1)<.028)&(rel[...,2]>-.018)&(rel[...,2]<.010)
            rr,cc = np.nonzero(near[1:-1,1:-1])
            rr,cc = rr+1,cc+1
            ax = v[rr,cc+1]-v[rr,cc-1]
            ay = v[rr+1,cc]-v[rr-1,cc]
            normal = np.cross(ax,ay)
            nz = normal[:,2]
            good = (abs(nz)>1e-9)&(abs(nz)>.84*np.linalg.norm(normal,axis=1))&(np.linalg.norm(ax,axis=1)<.009)&(np.linalg.norm(ay,axis=1)<.009)
            pts = v[rr[good],cc[good]]
            if len(pts)<14:
                continue
            slopes = normal[good,:2]/nz[good,None]
            h = pts[:,2]+np.sum((pts[:,:2]-hand[:2])*slopes,axis=1)
            levels,num = np.unique(np.rint(h/.0013),return_counts=True)
            use = abs(h-.0013*levels[num.argmax()])<.0015
            slope = np.median(slopes[use],axis=0)
            use &= np.linalg.norm(slopes-slope,axis=1)<.28
            if np.count_nonzero(use)<14:
                continue
            lo,hi = np.quantile(pts[use,:2],[.035,.965],axis=0)
            xy = (lo+hi)/2
            top = np.r_[xy,np.median(h[use])-(xy-hand[:2])@slope]
            if min(hi-lo)<.010 or np.linalg.norm(xy-hand[:2])>.015:
                continue
            tops.append(top)
            if top[2]-seat[2]>.015:
                shell = v[white]-top
                radius = np.linalg.norm(shell[:,:2],axis=1)
                height = shell[:,2]+shell[:,:2]@slope
                skirt = shell[(radius>.009)&(radius<.024)&(height>-.024)&(height<-.004)]
                if len(skirt)>=15 and max(np.ptp(skirt[:,:2],axis=0))>=.016:
                    lows.append(float(top[2]+np.quantile(skirt[:,2],.10)))
        if not tops or not lows or max(lows)-min(lows)>.005:
            return False
        if len(tops)==2 and (abs(tops[0][2]-tops[1][2])>.0038 or np.linalg.norm(tops[0][:2]-tops[1][:2])>.018):
            return False
        now = np.mean(tops,axis=0)
        if now[2]-seat[2]<=.020 or np.linalg.norm(now-old)>.006 or np.linalg.norm((now-p)@R-local)>.006:
            return False
        d = ov-seat
        rad = np.linalg.norm(d[:,:2],axis=1)
        ring = d[(rad>.008)&(rad<.022)&(d[:,2]>-.022)&(d[:,2]<.002)]
        levels,num = np.unique(np.rint(ring[:,2]/.0015),return_counts=True)
        for k in np.flatnonzero(num>=7)[-10:][::-1]:
            h = .0015*levels[k]
            arc = ring[abs(ring[:,2]-h)<.00145]
            sector = np.floor((np.arctan2(arc[:,1],arc[:,0])+math.pi)*4/math.pi)
            core = np.count_nonzero((rad<.007)&(abs(d[:,2]-h)<.00145))
            if len(arc)>=12 and len(np.unique(sector))>=3 and max(np.ptp(arc[:,:2],axis=0))>=.017 and core<.55*len(arc):
                mouth = float(seat[2]+np.median(arc[:,2]))
                skirt = float(np.median(lows))
                gap = skirt-mouth
                return bool(.030<=gap<=.050 and abs(mouth-result['mouth'])<=.003 and abs(skirt-result['skirt'])<=.004 and abs(gap-result['gap'])<=.004)
        return False
    except Exception:
        return False
