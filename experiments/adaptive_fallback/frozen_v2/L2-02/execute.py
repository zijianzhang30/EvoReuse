def execute(robo, arguments):
	stage, fault, first = 'right_seat', '', ''
	travel, draws = 0., 0
	retried = feedback_stop = False
	try:
		norm, lstsq, quantile = np.linalg.norm, np.linalg.lstsq, np.quantile
		entry = robo.state()
		limit = 29 if entry.decisions <= 17 else 39
		if entry.terminated or entry.truncated or entry.decisions > 30 or entry.step >= 18000:
			raise ValueError('Entry unavailable')
		for tick in range(14):
			s = robo.state()
			W = np.asarray(robo.world_map('overview'))[::2,::2]
			I = np.asarray(robo.image('overview'))[::2,::2,:3].astype(float)
			r,g,b = np.moveaxis(I,2,0)
			valid = np.isfinite(W).all(axis=2)
			B = W[valid&(g-r>34)&(b-r>49)&(b>=g-10)]
			if len(B)<100:
				raise ValueError('Blue support depth missing')
			B = B[norm(B[:,:2]-np.median(B[:,:2],axis=0),axis=1)<.22]
			if len(B)<100:
				raise ValueError('Blue support ambiguous')
			ref = quantile(B,[.1,.9],axis=0).mean(axis=0)
			lid = quantile(B[:,2],.92)
			near = valid&(norm(W[:,:,:2]-ref[:2],axis=2)<.33)
			near &= (W[:,:,2]>lid+.006)&(W[:,:,2]<lid+.112)
			low, high = I.min(axis=2), I.max(axis=2)
			spread = high-low
			base = W[:-1,:-1]
			A,B = W[1:,:-1]-base,W[:-1,1:]-base
			N = np.cross(A,B)
			nz = abs(N[:,:,2])
			good = ((nz>1e-8)&(norm(N[:,:,:2],axis=2)<.29*nz)
				&(norm(A,axis=2)<.008)&(norm(B,axis=2)<.008)
				&(near&(low>141)&(spread<65))[:-1,:-1])
			P = base[good]
			if len(P)<400:
				raise ValueError('White depth low')
			if tick==0:
				normals = N[good]
				grad = np.median(-normals[:,:2]/normals[:,2:3],axis=0)
				h = P[:,2]-P[:,:2]@grad
				counts,bins = np.histogram(h,bins=np.arange(h.min()-.001,h.max()+.004,.002))
				j = np.argmax(np.convolve(counts,[1,2,1],mode='same'))
				T = P[abs(h-(bins[j]+bins[j+1])/2)<.0045]
				pt0 = lstsq(np.c_[T[:,:2],np.ones(len(T))],T[:,2],rcond=None)[0]
			dz = P[:,2]-P[:,:2]@pt0[:2]-pt0[2]
			T = P[abs(dz)<.008]
			if tick:
				X,Y = T[:,:2]@u,T[:,:2]@v
				T = T[(X>lo-.015)&(X<hi+.015)&(Y>front-.015)&(Y<back+.015)]
			if len(T)<350:
				raise ValueError('Top outside band')
			pt = lstsq(np.c_[T[:,:2],np.ones(len(T))],T[:,2],rcond=None)[0]
			z = P[:,2]-P[:,:2]@pt[:2]-pt[2]
			T = P[abs(z)<.0018]
			M = P[(dz<-.011)&(dz>-.031)]
			if len(T)<350 or norm(pt[:2])>.23:
				raise ValueError('Top plane ambiguous')
			if tick==0:
				sample = T[::max(1,len(T)//2200),:2]
				best = np.inf
				for angle in np.linspace(0,np.pi/2,71):
					e = np.r_[np.cos(angle),np.sin(angle)]
					f = np.r_[-e[1],e[0]]
					bounds = quantile(sample@np.column_stack((e,f)),[.004,.996],axis=0)
					spans = np.diff(bounds,axis=0)[0]
					area = spans.prod()
					if area<best:
						best,u = area,e if spans[0]<spans[1] else f
				lo,hi = quantile(T[:,:2]@u,[.004,.996])
				X = M[:,:2]@u
				plus = ((X>hi+.004)&(X<hi+.125)).sum()
				minus = ((X<lo-.004)&(X>lo-.125)).sum()
				most = max(plus,minus)
				if most<95 or min(plus,minus)>.65*most:
					raise ValueError('Middle overhang ambiguous')
				if minus>plus:
					u = -u
				v = np.r_[-u[1],u[0]]
				cam = np.asarray(robo.camera_meta('overview')['extrinsic_matrix'])[:2,3]
				if (T[:,:2].mean(axis=0)-cam)@v<0:
					v = -v
				lo,hi = quantile(T[:,:2]@u,[.003,.997])
				front,back = quantile(T[:,:2]@v,[.003,.997])
				width,length = hi-lo,back-front
				yc = (front+back)/2
				if not (.098<width<.181 and .165<length<.279):
					raise ValueError('Top size ambiguous')
			X,Y = T[:,:2]@u,T[:,:2]@v
			keep = (X>lo-.015)&(X<hi+.015)&(Y>front-.015)&(Y<back+.015)
			top = []
			band = .035*length
			for f in (.25,.58):
				y = front+f*length
				xs = X[keep&(abs(Y-y)<band)]
				if len(xs)<35:
					raise ValueError('Top sides occluded')
				for x in quantile(xs,[.007,.993]):
					xy = x*u+y*v
					top.append(np.r_[xy,xy@pt[:2]+pt[2]])
			for f in (.26,.64):
				x = lo+f*width
				ys = Y[keep&(abs(X-x)<.055*width)]
				if len(ys)<35:
					raise ValueError('Top front occluded')
				xy = x*u+quantile(ys,.012)*v
				top.append(np.r_[xy,xy@pt[:2]+pt[2]])
			X,Y = M[:,:2]@u,M[:,:2]@v
			M = M[(X>hi+.004)&(X<hi+.125)&(Y>front-.033)&(Y<back+.033)]
			if len(M)<95:
				raise ValueError('Middle surface occluded')
			pm = lstsq(np.c_[M[:,:2],np.ones(len(M))],M[:,2],rcond=None)[0]
			M = M[abs(M[:,2]-M[:,:2]@pm[:2]-pm[2])<.0022]
			X,Y = M[:,:2]@u,M[:,:2]@v
			strips = []
			for f in (.17,.31,.69,.82):
				y = front+f*length
				xs = X[abs(Y-y)<band]
				if len(xs)>=13:
					strips.append([y-yc,quantile(xs,.985)])
			if len(strips)<3 or norm(pm[:2]-pt[:2])>.16:
				raise ValueError('Middle edge uncertain')
			F = np.asarray(strips)
			sl,edge = lstsq(np.c_[F[:,0],np.ones(len(F))],F[:,1],rcond=None)[0]
			if abs(sl)>.27 or np.max(abs(F[:,1]-sl*F[:,0]-edge))>.0045:
				raise ValueError('Middle strips disagree')
			inset = edge+sl*(Y-yc)-X
			ys = Y[(inset>.002)&(inset<.019)]
			if len(ys)<25:
				raise ValueError('Middle corner occluded')
			yf = quantile(ys,.025)
			xy = edge*u+yc*v
			mid = np.r_[xy,xy@pm[:2]+pm[2]]
			xy = (edge+sl*(yf-yc))*u+yf*v
			corner = np.r_[xy,xy@pm[:2]+pm[2]]
			out = u-sl*v
			axis = np.r_[out,pm[:2]@out]
			axis /= norm(axis)
			D = W[near&(low>91)&(spread<76)]
			X,Y = D[:,:2]@u,D[:,:2]@v
			dh = D[:,2]-D[:,:2]@pt0[:2]-pt0[2]
			use = (dh>-.060)&(dh<-.034)&(Y>front-.035)&(Y<front+.038)&(X>lo-.025)&(X<hi+.025)
			if use.sum()<65:
				raise ValueError('Bottom occluded')
			overlap = quantile(X[use],.98)-(edge-.95*width)
			bottom = []
			for aa,bb in ((.21,.43),(.53,.75)):
				lane = use&(X>lo+aa*width)&(X<lo+bb*width)
				if lane.sum()<14:
					raise ValueError('Bottom lane missing')
				y = quantile(Y[lane],.13)
				z = np.median(D[lane&(abs(Y-y)<.006),2])
				bottom.append(np.r_[(lo+(aa+bb)*width/2)*u+y*v,z])

			K = np.array([*top,mid,corner,axis,*bottom,ref])
			jaws = np.array([s.opening['right'],s.opening['left']])
			right,left = s.arm('right'),s.arm('left')
			lp,lq = np.asarray(left.tcp_pos),np.asarray(left.tcp_quat_wxyz)
			rp,rq = np.asarray(right.tcp_pos),np.asarray(right.tcp_quat_wxyz)
			if not np.isfinite(K).all():
				raise ValueError('Invalid landmarks')
			if tick==0:
				start,pull,opened = K.copy(),axis.copy(),jaws.copy()
				if not (.016<=edge-hi<=.061 and overlap>=.073 and np.all((jaws>=.32)&(jaws<=.48))):
					raise ValueError('Invalid stack or jaws')
			d = K-start
			travel = float(d[6]@pull)
			if fault:
				raise ValueError(fault)
			if np.max(norm(d[[0,1,2,3,4,5,9,10,11]],axis=1))>.008:
				raise ValueError('Top, bottom or tray moved')
			if not draws and max(norm(d[6]),norm(d[7]))>.008:
				raise ValueError('Middle moved early')
			if stage in ('left_seat','left_close','left_review','draw'):
				if norm(rp-brace)>.005 or abs(rq@brace_q)<.9986 or abs(jaws[0]-right_g)>.04:
					raise ValueError('Right brace shifted')

			if draws:
				motion = mid-seated
				local = mid-prev_edge
				tcp_step = lp-prev_tcp
				if not (.09<=jaws[1]<=.43 and abs(jaws[1]-left_g)<=.045
					and abs(lq@pull_q)>=.9986 and overlap>=.017):
					raise ValueError('Left grip, wrist or support shifted')
				if not (local@pull>=max(.0015,.35*(tcp_step@pull))
					and norm(local-tcp_step)<=.009 and norm(motion-(lp-pull_tcp))<=.013):
					raise ValueError('Middle failed TCP tracking')
				if (norm(d[8])>.105 or norm(d[6]-travel*pull)>.009
					or norm(d[7]-d[6])>.012):
					raise ValueError('Middle landmarks disagree')
				if .046<=travel<=.055 and motion@pull>=.042:
					print('measured',round(travel*1000),'mm',draws,'pulls')
					return {'status':'measured','travel_m':round(travel,5),
						'frame':[u.tolist(),v.tolist(),pt0.tolist(),[float(lo),float(hi),float(front),float(back)]],
						'start':start.round(6).tolist(),'end':K[6:8].round(6).tolist(),
						'jaws':jaws.tolist(),'brace':brace.tolist(),'brace_q':brace_q.tolist(),
						'pull_tcp':pull_tcp.tolist(),'pull_q':pull_q.tolist(),'seated':seated.tolist()}
				if travel>.055 or draws>=4:
					raise ValueError('Draw outside target')
			if s.terminated or s.truncated or feedback_stop or s.decisions>=limit or s.step>=19200 or tick==13:
				raise ValueError('Stopped before target')

			if stage=='draw':
				step = .016 if draws==0 else float(np.clip(.050-travel,.004,.017))
				if overlap<step+.017:
					raise ValueError('Draw support low')
				prev_edge,prev_tcp = mid.copy(),lp.copy()
				goal = lp+step*pull
				m = robo.move_to(goal.tolist(),arm='left',quat_wxyz=pull_q.tolist())
				draws += 1
			else:
				side = 'right' if stage.startswith('right') else 'left'
				i = 0 if side=='right' else 1
				p,q,pl = (rp,rq,pt) if i==0 else (lp,lq,pm)
				w,x,y,z = q
				a = np.r_[1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)]
				c = np.r_[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]
				tip = p+.017*a+.003*c
				n = np.r_[-pl[:2],1.]
				n /= norm(n)
				a -= (a@n)*n
				a /= norm(a)
				du,dv = a[:2]@u,a[:2]@v
				tx,ty = tip[:2]@u,tip[:2]@v
				bite = .016 if i==0 and retried else .012
				if i==1 and du-sl*dv<-.55:
					gap = (edge+sl*(ty-yc)-tx)/(du-sl*dv)
					lane = .27<(ty+gap*dv-front)/length<.75
				elif i==0 and du>.35:
					gap = (lo-tx)/du
					lane = .67<(ty+gap*dv-front)/length<.98
				elif i==0 and abs(du)<.30 and dv<-.85:
					gap = (back-ty)/dv
					lane = .07<(tx+gap*du-lo)/width<.37
					bite = .009 if retried else .005
				else:
					raise ValueError(side+' wrist misses layer')
				if not (lane and -.016<=tip[2]-tip[:2]@pl[:2]-pl[2]<=-.005):
					raise ValueError(side+' jaw off layer')
				if stage.endswith('_review'):
					jaw = float(jaws[i])
					print(stage,'jaw',round(jaw,3),'gap/draw mm',round(gap*1000),round(travel*1000))
					if not (-.024<=gap<=.001):
						raise ValueError(side+' jaw outside seat window')
					if .09<=jaw<=.43 and opened[i]-jaw>=.014:
						if i==0:
							brace,brace_q,right_g = rp.copy(),rq.copy(),jaw
							stage = 'left_seat'
						else:
							seated,pull_tcp,pull_q,left_g = mid.copy(),lp.copy(),lq.copy(),jaw
							stage = 'draw'
						continue
					if i==0 and jaw<.085 and not retried:
						first = f'Right close empty: {round(jaw,3)}'
						retried = True
						offset,next_stage = gap-.010, 'right_reopen'
					else:
						raise ValueError(side+' no pinch at '+str(round(jaw,3)))
				elif stage=='right_reopen':
					if not .005<=gap<=.016:
						raise ValueError('Right retreat out of range')
					m = robo.set_gripper(side,robo.OPEN,opening=float(opened[0]))
					feedback_stop = bool(m.truncated)
					stage = 'right_seat'
					continue
				elif stage.endswith('_seat'):
					if not (.003<=gap<=.017 and .32<=jaws[i]<=.48):
						raise ValueError(side+' standoff unavailable')
					offset,next_stage = gap+bite, side+'_close'
				else:
					if not (-bite-.005<=gap<=-bite+.004 and .32<=jaws[i]<=.48):
						raise ValueError(side+' missed seat window')
					m = robo.set_gripper(side,robo.CLOSE)
					feedback_stop = bool(m.truncated)
					stage = side+'_review'
					continue
				m = robo.move_to((p+offset*a).tolist(),arm=side,quat_wxyz=q.tolist())
				stage = next_stage
			feedback_stop = bool(m.terminated or m.truncated)
			if m.blocked or (not m.reached and not feedback_stop):
				fault = f'Motion {m.status!s} after {m.steps_used!s} steps'
		raise ValueError('Observations exhausted')
	except (ValueError, IndexError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError, np.linalg.LinAlgError) as exc:
		reason = (fault or str(exc))[:108]
		print(stage,first,reason,'middle_mm',round(travel*1000))
		return {'status':'recovery_needed','stage':stage,'reason':reason,'first':first,'travel_m':round(travel,5)}
