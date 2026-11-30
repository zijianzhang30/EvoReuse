def condition(robo, arguments):
    try:
        s = robo.state()
        if s.decisions > 30 or s.step >= 18000:
            return False
        W = np.asarray(robo.world_map('overview'))[::2, ::2]
        I = np.asarray(robo.image('overview'))[::2, ::2, :3].astype(float)
        r,g,b = np.moveaxis(I,2,0)
        valid = np.isfinite(W).all(axis=2)
        blue = W[valid & (g-r>34) & (b-r>49) & (b>=g-10)]
        if len(blue)<100:
            return False
        blue = blue[np.linalg.norm(blue[:,:2]-np.median(blue[:,:2],axis=0),axis=1)<.22]
        if len(blue)<100:
            return False
        ref = np.quantile(blue,[.1,.9],axis=0).mean(axis=0)
        lid = np.quantile(blue[:,2],.92)
        near = valid & (np.linalg.norm(W[:,:,:2]-ref[:2],axis=2)<.33) & (W[:,:,2]>lid+.006) & (W[:,:,2]<lid+.112)
        low = I.min(axis=2)
        spread = I.max(axis=2)-low
        A,B = W[1:,:-1]-W[:-1,:-1], W[:-1,1:]-W[:-1,:-1]
        N = np.cross(A,B)
        good = (abs(N[:,:,2])>1e-8) & (np.linalg.norm(N[:,:,:2],axis=2)<.29*abs(N[:,:,2])) & (np.linalg.norm(A,axis=2)<.008) & (np.linalg.norm(B,axis=2)<.008) & (near & (low>141) & (spread<65))[:-1,:-1]
        P = W[:-1,:-1][good]
        if len(P)<400:
            return False
        grad = np.median(-N[good][:,:2]/N[good][:,2:3],axis=0)
        h = P[:,2]-P[:,:2]@grad
        counts,bins = np.histogram(h,bins=np.arange(h.min()-.001,h.max()+.004,.002))
        j = np.argmax(np.convolve(counts,[1,2,1],mode='same'))
        T = P[abs(h-(bins[j]+bins[j+1])/2)<.0045]
        pt = np.linalg.lstsq(np.c_[T[:,:2],np.ones(len(T))],T[:,2],rcond=None)[0]
        dz = P[:,2]-P[:,:2]@pt[:2]-pt[2]
        T = P[abs(dz)<.0018]
        if len(T)<350 or np.linalg.norm(pt[:2])>.23:
            return False
        sample = T[::max(1,len(T)//2200),:2]
        best = np.inf
        for angle in np.linspace(0,np.pi/2,71):
            e = np.r_[np.cos(angle),np.sin(angle)]
            f = np.r_[-e[1],e[0]]
            spans = np.diff(np.quantile(sample@np.column_stack((e,f)),[.004,.996],axis=0),axis=0)[0]
            if spans.prod()<best:
                best,u = spans.prod(), e if spans[0]<spans[1] else f
        M = P[(dz<-.011)&(dz>-.031)]
        lo,hi = np.quantile(T[:,:2]@u,[.004,.996])
        X = M[:,:2]@u
        plus = np.count_nonzero((X>hi+.004)&(X<hi+.125))
        minus = np.count_nonzero((X<lo-.004)&(X>lo-.125))
        if max(plus,minus)<95 or min(plus,minus)>.65*max(plus,minus):
            return False
        if minus>plus:
            u = -u
        v = np.r_[-u[1],u[0]]
        camera = np.asarray(robo.camera_meta('overview')['extrinsic_matrix'])[:2,3]
        if (T[:,:2].mean(axis=0)-camera)@v<0:
            v = -v
        lo,hi = np.quantile(T[:,:2]@u,[.003,.997])
        front,back = np.quantile(T[:,:2]@v,[.003,.997])
        width,length = hi-lo,back-front
        yc = (front+back)/2
        if not (.098<width<.181 and .165<length<.279):
            return False
        X,Y = M[:,:2]@u, M[:,:2]@v
        M = M[(X>hi+.004)&(X<hi+.125)&(Y>front-.033)&(Y<back+.033)]
        if len(M)<95:
            return False
        pm = np.linalg.lstsq(np.c_[M[:,:2],np.ones(len(M))],M[:,2],rcond=None)[0]
        M = M[abs(M[:,2]-M[:,:2]@pm[:2]-pm[2])<.0022]
        X,Y = M[:,:2]@u,M[:,:2]@v
        strips = []
        for f in (.17,.31,.69,.82):
            y = front+f*length
            Z = X[abs(Y-y)<.035*length]
            if len(Z)>=13:
                strips.append([y-yc,np.quantile(Z,.985)])
        if len(strips)<3 or np.linalg.norm(pm[:2]-pt[:2])>.16:
            return False
        F = np.asarray(strips)
        sl,edge = np.linalg.lstsq(np.c_[F[:,0],np.ones(len(F))],F[:,1],rcond=None)[0]
        if not (.016<=edge-hi<=.061 and abs(sl)<=.27 and np.max(abs(F[:,1]-sl*F[:,0]-edge))<=.0045):
            return False
        D = W[near&(low>91)&(spread<76)]
        X,Y = D[:,:2]@u,D[:,:2]@v
        dh = D[:,2]-D[:,:2]@pt[:2]-pt[2]
        use = (dh>-.060)&(dh<-.034)&(Y>front-.035)&(Y<front+.038)&(X>lo-.025)&(X<hi+.025)
        if np.count_nonzero(use)<65 or np.quantile(X[use],.98)-(edge-.95*width)<.073:
            return False
        for aa,bb in ((.21,.43),(.53,.75)):
            lane = use&(X>lo+aa*width)&(X<lo+bb*width)
            if np.count_nonzero(lane)<14:
                return False
            yy = np.quantile(Y[lane],.13)
            if not np.any(lane & (abs(Y-yy)<.006)):
                return False
        for side,pl in (('right',pt),('left',pm)):
            arm = s.arm(side)
            w,x,y,z = arm.tcp_quat_wxyz
            a = np.r_[1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]
            c = np.r_[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]
            tip = np.asarray(arm.tcp_pos)+.017*a+.003*c
            n = np.r_[-pl[:2],1.]
            n /= np.linalg.norm(n)
            a -= (a@n)*n
            a /= np.linalg.norm(a)
            du,dv = a[:2]@u,a[:2]@v
            tx,ty = tip[:2]@u,tip[:2]@v
            if side=='left' and du-sl*dv<-.55:
                gap = (edge+sl*(ty-yc)-tx)/(du-sl*dv)
                lane = .27<(ty+gap*dv-front)/length<.75
            elif side=='right' and du>.35:
                gap = (lo-tx)/du
                lane = .67<(ty+gap*dv-front)/length<.98
            elif side=='right' and abs(du)<.30 and dv<-.85:
                gap = (back-ty)/dv
                lane = .07<(tx+gap*du-lo)/width<.37
            else:
                return False
            if not (lane and .004<=gap<=.016 and -.015<=tip[2]-tip[:2]@pl[:2]-pl[2]<=-.006 and .32<=s.opening[side]<=.48):
                return False
        return True
    except (ValueError, IndexError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError, np.linalg.LinAlgError):
        return False
