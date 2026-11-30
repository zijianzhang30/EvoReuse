def verify(robo, arguments, result):
    try:
        if result['status']!='measured':
            return False
        start,end = np.asarray(result['start']),np.asarray(result['end'])
        u,v,pt0 = (np.asarray(a) for a in result['frame'][:3])
        lo,hi,front,back = result['frame'][3]
        width,length = hi-lo,back-front
        yc = (front+back)/2
        if start.shape!=(12,3) or end.shape!=(2,3) or not np.isfinite(start).all() or not np.isfinite(end).all():
            return False
        if not (.098<width<.181 and .165<length<.279 and np.isfinite(pt0).all() and abs(u@v)<.01 and abs(np.linalg.norm(u)-1)<.01 and abs(np.linalg.norm(v)-1)<.01):
            return False
        W = np.asarray(robo.world_map('overview'))[::2,::2]
        I = np.asarray(robo.image('overview'))[::2,::2,:3].astype(float)
        r,g,b = np.moveaxis(I,2,0)
        valid = np.isfinite(W).all(axis=2)
        B = W[valid&(g-r>34)&(b-r>49)&(b>=g-10)]
        if len(B)<100:
            return False
        B = B[np.linalg.norm(B[:,:2]-np.median(B[:,:2],axis=0),axis=1)<.22]
        if len(B)<100:
            return False
        ref = np.quantile(B,[.1,.9],axis=0).mean(axis=0)
        lid = np.quantile(B[:,2],.92)
        near = valid&(np.linalg.norm(W[:,:,:2]-ref[:2],axis=2)<.33)&(W[:,:,2]>lid+.006)&(W[:,:,2]<lid+.112)
        low = I.min(axis=2)
        spread = I.max(axis=2)-low
        A,B = W[1:,:-1]-W[:-1,:-1],W[:-1,1:]-W[:-1,:-1]
        N = np.cross(A,B)
        good = (abs(N[:,:,2])>1e-8)&(np.linalg.norm(N[:,:,:2],axis=2)<.29*abs(N[:,:,2]))&(np.linalg.norm(A,axis=2)<.008)&(np.linalg.norm(B,axis=2)<.008)&(near&(low>141)&(spread<65))[:-1,:-1]
        P = W[:-1,:-1][good]
        if len(P)<400:
            return False
        dz = P[:,2]-P[:,:2]@pt0[:2]-pt0[2]
        T = P[abs(dz)<.008]
        X,Y = T[:,:2]@u,T[:,:2]@v
        T = T[(X>lo-.015)&(X<hi+.015)&(Y>front-.015)&(Y<back+.015)]
        if len(T)<350:
            return False
        pt = np.linalg.lstsq(np.c_[T[:,:2],np.ones(len(T))],T[:,2],rcond=None)[0]
        T = P[abs(P[:,2]-P[:,:2]@pt[:2]-pt[2])<.0018]
        if len(T)<350 or np.linalg.norm(pt[:2])>.23:
            return False
        X,Y = T[:,:2]@u,T[:,:2]@v
        keep = (X>lo-.015)&(X<hi+.015)&(Y>front-.015)&(Y<back+.015)
        top = []
        for f in (.25,.58):
            y = front+f*length
            xs = X[keep&(abs(Y-y)<.035*length)]
            if len(xs)<35:
                return False
            for x in np.quantile(xs,[.007,.993]):
                xy = x*u+y*v
                top.append(np.r_[xy,xy@pt[:2]+pt[2]])
        for f in (.26,.64):
            x = lo+f*width
            ys = Y[keep&(abs(X-x)<.055*width)]
            if len(ys)<35:
                return False
            xy = x*u+np.quantile(ys,.012)*v
            top.append(np.r_[xy,xy@pt[:2]+pt[2]])
        M = P[(dz<-.011)&(dz>-.031)]
        X,Y = M[:,:2]@u,M[:,:2]@v
        M = M[(X>hi+.004)&(X<hi+.125)&(Y>front-.033)&(Y<back+.033)]
        if len(M)<95:
            return False
        pm = np.linalg.lstsq(np.c_[M[:,:2],np.ones(len(M))],M[:,2],rcond=None)[0]
        M = M[abs(M[:,2]-M[:,:2]@pm[:2]-pm[2])<.0022]
        X,Y = M[:,:2]@u,M[:,:2]@v
        strips = []
        for f in (.17,.31,.69,.82):
            y = front+f*length
            xs = X[abs(Y-y)<.035*length]
            if len(xs)>=13:
                strips.append([y-yc,np.quantile(xs,.985)])
        if len(strips)<3 or np.linalg.norm(pm[:2]-pt[:2])>.16:
            return False
        F = np.asarray(strips)
        sl,edge = np.linalg.lstsq(np.c_[F[:,0],np.ones(len(F))],F[:,1],rcond=None)[0]
        if abs(sl)>.27 or np.max(abs(F[:,1]-sl*F[:,0]-edge))>.0045:
            return False
        inset = edge+sl*(Y-yc)-X
        ys = Y[(inset>.002)&(inset<.019)]
        if len(ys)<25:
            return False
        yf = np.quantile(ys,.025)
        xy = edge*u+yc*v
        mid = np.r_[xy,xy@pm[:2]+pm[2]]
        xy = (edge+sl*(yf-yc))*u+yf*v
        corner = np.r_[xy,xy@pm[:2]+pm[2]]
        out = u-sl*v
        axis = np.r_[out,pm[:2]@out]
        axis /= np.linalg.norm(axis)
        D = W[near&(low>91)&(spread<76)]
        X,Y = D[:,:2]@u,D[:,:2]@v
        dh = D[:,2]-D[:,:2]@pt0[:2]-pt0[2]
        use = (dh>-.060)&(dh<-.034)&(Y>front-.035)&(Y<front+.038)&(X>lo-.025)&(X<hi+.025)
        if np.count_nonzero(use)<65 or np.quantile(X[use],.98)-(edge-.95*width)<.017:
            return False
        bottom = []
        for aa,bb in ((.21,.43),(.53,.75)):
            lane = use&(X>lo+aa*width)&(X<lo+bb*width)
            if np.count_nonzero(lane)<14:
                return False
            y = np.quantile(Y[lane],.13)
            z = np.median(D[lane&(abs(Y-y)<.006),2])
            bottom.append(np.r_[(lo+(aa+bb)*width/2)*u+y*v,z])
        K = np.array([*top,mid,corner,axis,*bottom,ref])
        d = K-start
        travel = float(d[6]@start[8])
        s = robo.state()
        right,left = s.arm('right'),s.arm('left')
        jaws = np.array([s.opening['right'],s.opening['left']])
        relative = mid-np.asarray(result['seated'])
        tcp = np.asarray(left.tcp_pos)-np.asarray(result['pull_tcp'])
        return bool(np.isfinite(K).all() and .046<=travel<=.055 and abs(travel-result['travel_m'])<=.005 and np.max(np.linalg.norm(K[6:8]-end,axis=1))<=.006 and np.max(np.linalg.norm(d[[0,1,2,3,4,5,9,10,11]],axis=1))<=.008 and np.linalg.norm(d[8])<=.105 and np.linalg.norm(d[6]-travel*start[8])<=.009 and np.linalg.norm(d[7]-d[6])<=.012 and relative@start[8]>=.042 and np.linalg.norm(relative-tcp)<=.013 and np.all((jaws>=.09)&(jaws<=.43)) and np.max(abs(jaws-result['jaws']))<=.032 and np.linalg.norm(np.asarray(right.tcp_pos)-result['brace'])<=.005 and abs(np.asarray(right.tcp_quat_wxyz)@result['brace_q'])>=.9986 and abs(np.asarray(left.tcp_quat_wxyz)@result['pull_q'])>=.9986)
    except (ValueError, IndexError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError, np.linalg.LinAlgError):
        return False
