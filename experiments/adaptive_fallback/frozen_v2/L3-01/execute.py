def execute(robo, arguments):
	phase, pending = 'close', ''
	seat = None
	high, rewound, alt = False, False, False
	sweep = 0
	follow = []
	reason, evidence = 'action budget reached', ''
	try:
		for i in range(24):
			s = robo.state()
			a = s.arm('right')
			p, q = np.asarray(a.tcp_pos), np.asarray(a.tcp_quat_wxyz)
			g = float(s.opening['right'])
			n = np.linalg.norm(q)
			if not (np.isfinite(p).all() and .99 <= n <= 1.01):
				reason = 'invalid right TCP pose'
				break
			q = q/n
			w, x, y, z = q
			R = np.array([
				[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
				[2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
				[2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
			])
			hand = p+.013*R[:, 0]

			fits, lows = [], []
			for cam, stride in (('overview', 2), ('right_wrist', 3)):
				v = np.asarray(robo.world_map(cam))[::stride, ::stride, :3]
				c = np.asarray(robo.image(cam))[::stride, ::stride, :3].astype(float)
				d = np.asarray(robo.depth(cam))[::stride, ::stride]
				ok = np.isfinite(v).all(axis=-1) & np.isfinite(d) & (d > 0)
				if cam == 'overview':
					grid, valid, ov = v, ok, v[ok]
				white = ok & (c.min(axis=-1) > 115) & (np.ptp(c, axis=-1) < 58)
				rel = v-hand
				near = white & (np.linalg.norm(rel[..., :2], axis=-1) < .028) & (rel[..., 2] > -.018) & (rel[..., 2] < .010)
				rr, cc = np.nonzero(near[1:-1, 1:-1])
				rr, cc = rr+1, cc+1
				ax = v[rr, cc+1]-v[rr, cc-1]
				ay = v[rr+1, cc]-v[rr-1, cc]
				normal = np.cross(ax, ay)
				nz = normal[:, 2]
				good = ((abs(nz) > 1e-9) & (abs(nz) > .84*np.linalg.norm(normal, axis=1))
				        & (np.linalg.norm(ax, axis=1) < .009)
				        & (np.linalg.norm(ay, axis=1) < .009))
				pts = v[rr[good], cc[good]]
				if len(pts) < 14:
					continue
				slopes = normal[good, :2]/nz[good, None]
				h = pts[:, 2]+np.sum((pts[:, :2]-hand[:2])*slopes, axis=1)
				levels, num = np.unique(np.rint(h/.0013), return_counts=True)
				use = abs(h-.0013*levels[num.argmax()]) < .0015
				slope = np.median(slopes[use], axis=0)
				use &= np.linalg.norm(slopes-slope, axis=1) < .28
				if np.count_nonzero(use) < 14:
					continue
				lo, hi = np.quantile(pts[use, :2], [.035, .965], axis=0)
				xy = (lo+hi)/2
				top = np.r_[xy, np.median(h[use])-(xy-hand[:2])@slope]
				if min(hi-lo) < .010 or np.linalg.norm(xy-hand[:2]) > .015:
					continue
				fits.append((top, slope))
				if seat is not None and top[2]-seat[2] > .015:
					shell = v[white]-top
					radius = np.linalg.norm(shell[:, :2], axis=1)
					height = shell[:, 2]+shell[:, :2]@slope
					skirt = shell[(radius > .009) & (radius < .024) & (height > -.024) & (height < -.004)]
					if len(skirt) >= 15 and max(np.ptp(skirt[:, :2], axis=0)) >= .016:
						lows.append(float(top[2]+np.quantile(skirt[:, 2], .10)))

			if not fits:
				reason = 'cap plane missing'
				break
			tops, slopes = zip(*fits)
			if len(tops) == 2:
				delta = tops[0]-tops[1]
				if abs(delta[2]) > .0038 or np.linalg.norm(delta[:2]) > .018:
					reason = 'cap planes disagree'
					break
			cap, slope = np.mean(tops, axis=0), np.mean(slopes, axis=0)
			hand_delta = cap-hand
			if seat is None:
				if not (.76 <= g <= 1.01 and -.98 < R[2, 0] < -.73
				        and np.linalg.norm(hand_delta[:2]) <= .011
				        and -.007 <= hand_delta[2] <= .0035):
					reason = 'open cap alignment missing'
					break
				seat, q0 = cap.copy(), q.copy()
				bias = float(np.clip(hand[2]-cap[2], .001, .0035))
				stroke = float(cap[2])
				rows = []
				rel = grid-seat
				near = valid & (np.linalg.norm(rel[..., :2], axis=-1) < .043)
				for lo, hi in ((-.078, -.039), (-.135, -.092)):
					hits = np.argwhere(near & (rel[..., 2] > lo) & (rel[..., 2] < hi))
					if len(hits) >= 24:
						k = hits[np.linspace(2, len(hits)-3, 6).astype(int)]
						rows.extend(np.c_[k, grid[k[:, 0], k[:, 1]]].tolist())
				if len(rows) != 12:
					reason = 'fixed bottle bands missing'
					break
				anchors = np.asarray(rows)
				rr0, cc0 = anchors[:, :2].astype(int).T
				side = seat[:2]-np.asarray(s.arm('left').tcp_pos)[:2]
				back = -R[:2, 0]/np.linalg.norm(R[:2, 0])+.55*side/max(np.linalg.norm(side), .001)
				back /= np.linalg.norm(back)

			stable = valid[rr0, cc0] & (np.linalg.norm(grid[rr0, cc0]-anchors[:, 2:], axis=1) <= .003)
			if min(np.count_nonzero(stable[:6]), np.count_nonzero(stable[6:])) < 4:
				reason = 'bottle landmarks moved or occluded'
				break
			rise = float(cap[2]-seat[2])
			held = .43 <= g <= .75
			terminal = s.terminated or s.truncated
			evidence = 'cap top rise %.1f mm, jaw %.3f'%(1000*rise, g)
			if pending:
				terminal = terminal or m.terminated or m.truncated
				reached = m.reached and not m.blocked
				zero = not reached and m.steps_used == 0 and not terminal and not m.blocked
				detail = str(m.status)
				try:
					detail += ' '+str(m.message)
				except AttributeError:
					pass
				invalid = 'start_collision' in detail
				dz = float(cap[2]-before[2])
				lateral = np.linalg.norm(cap[:2]-seat[:2])
				rewind_ok = not rewound and lateral < .010 and rise < .013
				if m.blocked or (pending in ('turn', 'probe', 'lift') and (not held or abs(g-before_g) > .075)):
					reason = 'blocked or changed loaded opening during '+pending
					break
				if pending == 'open':
					if terminal or g < .76 or np.linalg.norm(cap-before) > .007:
						reason = 'open reset failed or cap moved'
						break
					phase = 'reseat'
				elif pending == 'reseat':
					if terminal or not reached or g < .76 or abs(dz) > .003 or lateral > .012:
						reason = 'reset capture pose failed'
						break
					phase = 'close'
				elif pending == 'close':
					if terminal or not held or abs(dz) > .0035 or lateral > .012:
						reason = 'closure lost cap at seat'
						break
					stroke, sweep, alt, phase = float(cap[2]), 0, False, 'turn'
				elif pending == 'turn':
					if reached and not terminal and np.linalg.norm(p-goal) <= .004 and abs(q@target_q) >= .9975:
						if not (-.0017 <= dz <= .0048 and lateral <= .014 and np.linalg.norm(slope) < .34):
							reason = 'cap left thread path'
							break
						sweep += angle
						alt = False
						if sweep >= 64 and cap[2]-stroke >= .00125:
							phase = 'probe'
						elif sweep >= 84:
							if rewind_ok:
								rewound, reset, phase = True, 'rewind', 'open'
							else:
								reason = 'turn without thread advance'
								break
					elif zero and invalid and sweep == 0 and not high and not rewound:
						high, reset, phase = True, 'high', 'open'
					elif zero and not invalid and not alt:
						alt = True
					elif zero and not invalid and sweep >= 45 and cap[2]-stroke >= .00125:
						alt, phase = False, 'probe'
					elif zero and not invalid and rewind_ok and sweep >= 24:
						rewound, reset, phase = True, 'rewind', 'open'
					else:
						reason = 'loaded turn rejected: '+detail[:95]
						break
				elif pending in ('probe', 'lift'):
					predicted = p+R@local_before
					err = float(np.linalg.norm(cap-predicted))
					expected = float(predicted[2]-before[2])
					if (reached or terminal) and dz >= .003 and expected >= .003 and abs(dz-expected) <= .0037 and err <= .007:
						follow.append([dz, expected, err])
						alt, phase = False, 'lift'
					elif zero and not invalid and not alt:
						alt = True
					elif pending == 'probe' and reached and not terminal and rewind_ok and abs(dz) < .003 and np.linalg.norm(slope) < .28:
						rewound, reset, phase = True, 'rewind', 'open'
					else:
						reason = 'cap failed to follow '+pending
						break

			mouth = gap = None
			if rise > .020 and lows and max(lows)-min(lows) <= .005:
				d = ov-seat
				rad = np.linalg.norm(d[:, :2], axis=1)
				ring = d[(rad > .008) & (rad < .022) & (d[:, 2] > -.022) & (d[:, 2] < .002)]
				levels, num = np.unique(np.rint(ring[:, 2]/.0015), return_counts=True)
				for k in np.flatnonzero(num >= 7)[-10:][::-1]:
					h = .0015*levels[k]
					arc = ring[abs(ring[:, 2]-h) < .00145]
					sector = np.floor((np.arctan2(arc[:, 1], arc[:, 0])+math.pi)*4/math.pi)
					core = np.count_nonzero((rad < .007) & (abs(d[:, 2]-h) < .00145))
					if (len(arc) >= 12 and len(np.unique(sector)) >= 3
					    and max(np.ptp(arc[:, :2], axis=0)) >= .017
					    and core < .55*len(arc)):
						mouth = float(seat[2]+np.median(arc[:, 2]))
						break
				if mouth is not None:
					skirt = float(np.median(lows))
					gap = skirt-mouth
			if gap is not None and .030 <= gap <= .050 and held and len(follow) >= 2:
				print('cap clearance %.1f mm; fixed bottle and two observed lift increments'%(1000*gap))
				return {
					'status':'complete', 'seat':seat.tolist(), 'anchors':anchors.tolist(),
					'cap':cap.tolist(), 'local':((cap-p)@R).tolist(), 'mouth':mouth,
					'skirt':skirt, 'gap':gap, 'opening':g, 'follow':follow[-2:]
				}
			if terminal:
				reason = 'native stop before clearance confirmed'
				break
			try:
				seconds = float(s.time_s)
			except AttributeError:
				seconds = float(s.step)
			if i == 23 or s.decisions >= 37 or seconds >= 1550:
				reason = 'decision or time reserve reached'
				break
			if phase == 'lift' and (len(follow) >= 6 or rise >= .047 or (gap is not None and gap > .050)):
				reason = 'clearance unresolved or outside 30-50 mm'
				break

			pending, before, before_g = phase, cap.copy(), g
			local_before = (cap-p)@R
			if phase == 'close':
				if g < .76 or np.linalg.norm(hand_delta[:2]) > .011 or not -.007 <= hand_delta[2] <= .0035:
					reason = 'cap outside open-jaw capture'
					break
				m = robo.set_gripper('right', robo.CLOSE)
				continue
			if phase == 'open':
				m = robo.set_gripper('right', robo.OPEN, opening=.86)
				continue
			contact = hand.copy()
			yaw = pitch = 0.
			if phase == 'reseat':
				q = q0.copy()
				yaw = math.radians(-28 if reset == 'rewind' else 0)
				bias = .0045 if reset == 'high' else .002
				contact = np.r_[seat[:2], cap[2]+bias]
			elif phase == 'turn':
				angle = 16 if alt else 23
				yaw = math.radians(angle)
				pitch = math.radians(-7 if alt else (-4 if sweep >= 40 else 0))
				contact = np.r_[seat[:2], np.clip(cap[2]+bias, hand[2]-.001, hand[2]+.0015)+.0028*yaw]
			elif phase == 'probe':
				pitch = math.radians(-12 if alt else 0)
				contact[2] += .0085
			else:
				lift = float(np.clip(.038-gap, .004, .012) if gap is not None else np.clip(.044-rise, .004, .012))
				contact[2] += lift
				if alt:
					pitch = math.radians(-9)
					lead = cap[:2]+.025*back
					clear = np.linalg.norm(ov[:, :2]-lead, axis=1) < .006
					if np.count_nonzero(clear & (ov[:, 2] > cap[2]-.004) & (ov[:, 2] < cap[2]+lift+.007)) > 12:
						reason = 'side-up lift obstructed'
						break
					contact[:2] += .008*back

			c, t = math.cos(yaw/2), math.sin(yaw/2)
			u = np.array([0., 0., t])
			q = np.r_[c*q[0]-u@q[1:], c*q[1:]+q[0]*u+np.cross(u, q[1:])]
			c, t = math.cos(pitch/2), math.sin(pitch/2)
			u = np.array([0., t, 0.])
			q = np.r_[c*q[0]-u@q[1:], c*q[1:]+q[0]*u+np.cross(q[1:], u)]
			target_q = q/np.linalg.norm(q)
			w, x, y, z = target_q
			goal = contact-.013*np.array([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)])
			if not np.isfinite(goal).all() or np.linalg.norm(goal-p) > .034:
				reason = 'target outside position envelope'
				break
			m = robo.move_to(goal.tolist(), arm='right', quat_wxyz=target_q.tolist())
	except Exception as exc:
		reason = 'observation or native call failed: '+str(exc)[:80]
	print('recovery_needed', pending or phase, reason, evidence)
	return {'status':'recovery_needed', 'stage':pending or phase, 'reason':reason, 'evidence':evidence}
