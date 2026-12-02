def run_policy(mcp, params):
    state = mcp.get_robot_state()
    if state["episode_finished"]:
        return {"status": "already_finished", "remaining_steps": state["remaining_steps"]}
    table, episode = state["table_z_m"], state["episode_id"]
    guide = state["coordinate_frame"]["workspace_reach_guide_m"]
    arms, remaining = state["arms"], state["remaining_steps"]
    left, right = "left", "right"
    high = "cam_high"
    cameras = (high, "cam_right_wrist", "cam_left_wrist")
    pi = 3.141592653589793
    turns = [i*pi/8 for i in range(-8, 8)]
    serial, finished, unresolved = 0, False, []
    report = {"left_pickup": False, "handoff": False, "pan_pickup": False,
              "placements": [], "strokes": [], "parked": False}
    tracks = []
    def add(p, q, k=1):
        return (p[0]+k*q[0], p[1]+k*q[1])
    def sub(p, q):
        return add(p, q, -1)
    def dot(p, q):
        return p[0]*q[0]+p[1]*q[1]
    def length(p):
        return dot(p, p)**0.5
    def dist(p, q):
        return length(sub(p, q))
    def unit(p):
        return add((0, 0), p, 1/max(0.00001, length(p)))
    def side(p):
        return (-p[1], p[0])
    def clip(x, lo, hi):
        return max(lo, min(hi, x))
    def wrap(a):
        return (a+pi) % (2*pi)-pi
    def rot(v, a):
        k = round(a/(pi/2))
        x = a-k*pi/2
        c = 1-x*x*(0.5-x*x*(1/24-x*x/720))
        s = x*(1-x*x*(1/6-x*x*(1/120-x*x/5040)))
        u = add((c*v[0], c*v[1]), side(v), s)
        return (u, side(u), (-u[0], -u[1]), (u[1], -u[0]))[k % 4]
    def tip(a):
        return tuple(arms[a]["fingertip_xyz_m"][:2])
    def height(a):
        return arms[a]["fingertip_xyz_m"][2]-table
    def yaw(a):
        return arms[a]["in_jaw_yaw_rad"]
    def held(a):
        return arms[a]["gripper_cmd"] < 0.1 and arms[a]["finger_width_m"] > 0.005
    rest = {a: tip(a) for a in arms}
    across = unit(sub(arms[right]["base_xyz_m"], arms[left]["base_xyz_m"]))
    def reach(a, p):
        g = guide[a+"_arm"]
        return g["x"][0] <= p[0] <= g["x"][1] and g["y"][0] <= p[1] <= g["y"][1]
    def update(r):
        nonlocal arms, remaining, finished
        arms = r.get("arms", arms)
        remaining = r.get("remaining_steps", remaining)
        finished = r.get("episode_finished", finished)
    def command(tool, tag, **args):
        nonlocal serial
        if finished or unresolved:
            return False
        serial += 1
        cid = episode+("-sweep-finish" if tag == "finish" else "-"+tag+"-"+str(serial))
        ok = ("ok", "committed", "completed", "applied")
        try:
            r = tool(command_id=cid, **args)
        except Exception:
            r = {"receipt": "unknown"}
        if "unknown" in (r.get("status"), r.get("receipt")):
            unresolved.append(cid)
            ledger = mcp.query_command_status(command_id=cid)
            update(mcp.get_robot_state())
            result = ledger.get("result") or {}
            if not any(v in ok for v in (ledger.get("state"), ledger.get("receipt"), result.get("receipt"))):
                return False
            unresolved.pop()
            return result.get("status", "ok") in ok
        update(r)
        return r.get("status") in ok
    def room(cost, reserve=115):
        return not finished and not unresolved and remaining >= reserve+cost
    def move(a, p, h, angle, over=0, opening=None, reserve=115):
        travel = dist(tip(a), p)+abs(height(a)-h)+2*max(0, over-max(h, height(a)))
        if not reach(a, p) or not room(12+155*travel+4*abs(wrap(angle-yaw(a))), reserve):
            return False
        args = {"arm": a, "x": p[0], "y": p[1], "z": table+h, "in_jaw_yaw_rad": wrap(angle)}
        if over:
            args["transit_z"] = table+max(over, h)
        if opening is not None:
            args["gripper"] = opening
        return (command(mcp.move_eef, "move", **args) and dist(tip(a), p) < 0.018
                and abs(height(a)-h) < 0.013)
    def grip(a, opening, reserve=115):
        return (room(16, reserve) and command(mcp.set_gripper, "grip", arm=a, open_ratio=opening,
                hold_steps=5) and (arms[a]["finger_width_m"] > 0.065 if opening else held(a)))
    def detect(words, cam, h, threshold):
        return mcp.detect_objects(queries=words, camera=cam, plane_z_offset_m=h,
                                  threshold=threshold).get("objects", [])
    def parts(box, words, cam, h):
        r = mcp.detect_object_parts(bbox_px=list(box), part_queries=words, camera=cam,
                                    plane_z_offset_m=h, threshold=0.12)
        return [o for o in (r.get("parts") or r.get("objects") or []) if o.get("center_xy_m")]
    def pose(kind, expected=None, h=0.012):
        brush = kind == "broom"
        for cam in cameras:
            best, score = None, -100
            for o in detect(["brush", "broom"] if brush else ["dustpan", "pan"], cam, h, 0.15):
                l, w = o["extent_major_m"], o["extent_minor_m"]
                if not (0.09 < l < 0.39 and (0.014 < w < 0.114 if brush else 0.076 < w < 0.25)):
                    continue
                v = o["score"]-0.19*abs(l/w-(3.7 if brush else 1.65))
                if expected is not None:
                    v -= 3.5*dist(o["center_xy_m"], expected)
                if v > score:
                    best, score = o, v
            if best is None:
                continue
            o = best
            n, e = tuple(o["neg_end_xy_m"]), tuple(o["pos_end_xy_m"])
            if o["end_width_neg_m"] > o["end_width_pos_m"]:
                n, e = e, n
            c, d = tuple(o["center_xy_m"]), unit(sub(e, n))
            if not brush:
                e = add(e, d, clip((o["extent_major_m"]-dist(n, e))*0.53, 0.006, 0.038))
            candidates = [(dist(q["center_xy_m"], e), tuple(q["center_xy_m"])) for q in
                          parts(o["bbox_px"], ["bristles" if brush else "straight front lip"], cam, h)
                          if dot(sub(q["center_xy_m"], c), d) > 0]
            if candidates and min(candidates)[0] < (0.052 if brush else 0.035):
                e = min(candidates)[1]
            return n, e, c, d, max(o["extent_minor_m"], o["end_width_pos_m"], o["end_width_neg_m"]), o["major_axis_rad"]
        return None
    def handle(s, f):
        return add(s[0], sub(s[2], s[0]), f)
    def pickup(kind, arm, first=None, expected=None):
        trials = ((0.009, 0.55), (0.015, 0.30), (0.012, 0.70)) if kind == "broom" else (
                  (0.012, 0.16), (0.009, 0.33), (0.014, 0.06))
        for h, f in trials:
            s = first or pose(kind, expected, h)
            first = None
            if not s or not room(42):
                continue
            angle = s[5]+round((yaw(arm)-s[5])/pi)*pi
            if move(arm, handle(s, f), h, angle, 0.076, 1):
                p, a, z = tip(arm), yaw(arm), height(arm)
                if grip(arm, 0) and move(arm, p, 0.047, a) and held(arm):
                    return s, p, a, z
                expected = s[2]
                if not grip(arm, 1) or not move(arm, tip(arm), 0.072, yaw(arm)):
                    break
        return None
    def stage(item, donor, receiver, obstacles):
        s, origin, initial, h = item
        xs, ys = guide["shared_handoff_x"], guide[receiver+"_arm"]["y"]
        plans = []
        for fx in (0.18, 0.50, 0.82):
            for fy in (0.22, 0.43, 0.64):
                p = (xs[0]+fx*(xs[1]-xs[0]), ys[0]+fy*(ys[1]-ys[0]))
                for t in turns:
                    ends = [add(p, rot(sub(q, origin), t)) for q in s[:3]]
                    if reach(receiver, ends[0]) and reach(donor, p):
                        gap = min([1]+[dist(q, e)-r for q, r in obstacles for e in ends])
                        cost = dist(p, origin)+dist(p, rest[receiver])+0.035*abs(t)+8*max(0, 0.035-gap)
                        plans.append((cost, p, t))
        for _, p, t in sorted(plans)[:6]:
            if held(donor) and move(donor, p, h, initial+t, 0.082):
                c = add(tip(donor), rot(sub(s[2], origin), yaw(donor)-initial))
                if grip(donor, 1) and move(donor, rest[donor], 0.105, yaw(donor), 0.11):
                    return c
                break
        return None
    def scan(thorough):
        hits = []
        for cam in cameras:
            for o in detect(["cube", "block"], cam, 0.012, 0.10):
                l, w = o["extent_major_m"], o["extent_minor_m"]
                if 0.010 <= w <= 0.038 and w <= l <= 0.048 and l/w < 2.1:
                    if cam == high or o["score"] >= 0.24:
                        hits.append((o["score"]+(0.45 if cam == high else 0), tuple(o["center_xy_m"])))
        if thorough or not hits:
            for x in (0, 205, 410):
                for y in (0, 145, 290):
                    for o in parts((x, y, min(640, x+250), min(480, y+195)),
                                   ["colored cube", "toy block"], high, 0.012):
                        b = o.get("bbox_px")
                        if b:
                            w, h = b[2]-b[0], b[3]-b[1]
                            if 4 <= min(w, h) and max(w, h) <= min(24, 2*min(w, h)):
                                hits.append((o.get("score", 0.2)+0.35, tuple(o["center_xy_m"])))
        seen = []
        for _, p in sorted(hits, reverse=True):
            if (reach(left, p) or reach(right, p)) and all(dist(p, q) > 0.016 for q in seen):
                seen.append(p)
        return seen
    def inside(p, geom):
        m, d, w = geom
        v = sub(p, m)
        return -0.76*w < dot(v, d) < -0.012 and abs(dot(v, side(d))) < 0.39*w
    def observe(thorough, stroke=None):
        seen = scan(thorough)
        pairs = sorted((dist(tr["p"], p), i, j) for i, tr in enumerate(tracks) for j, p in enumerate(seen))
        used, matched = set(), set()
        for delta, i, j in pairs:
            if delta < 0.024 and i not in matched and j not in used:
                tracks[i]["p"] = seen[j]
                matched.add(i)
                used.add(j)
        if stroke:
            i, p, end = stroke
            u = unit(sub(end, p))
            options = [(dist(q, end), j) for j, q in enumerate(seen) if j not in used
                       and 0 < dot(sub(q, p), u) <= dist(end, p)+0.034
                       and abs(dot(sub(q, p), side(u))) < 0.030]
            if i not in matched and options:
                j = min(options)[1]
                tracks[i]["p"] = seen[j]
                matched.add(i)
                used.add(j)
        for i, tr in enumerate(tracks):
            tr["visible"] = i in matched
        tracks.extend({"p": q, "visible": True, "tries": 0} for j, q in enumerate(seen) if j not in used)
        return seen
    def lane(p, geom, anchor, brush, attempt):
        m, d, w = geom
        v = sub(p, m)
        f, cross = dot(v, d), dot(v, side(d))
        if f < -0.011 or (f < 0.014 and abs(cross) > 0.47*w):
            return None
        end = add(add(m, d, -min(0.060, 0.34*w)), side(d), clip(cross, -0.22*w, 0.22*w))
        u = unit(sub(end, p))
        if -dot(u, d) < 0.50:
            return None
        start = add(p, u, -(0.037+0.004*attempt))
        s, origin, initial, h = brush
        best = None
        for t in turns:
            edge = add(rot(sub(s[1], origin), t), u, min(0.016, 0.21*s[4]))
            a, b = sub(start, edge), sub(end, edge)
            near = add(a, u, clip(dot(sub(anchor, a), u), 0, dist(a, b)))
            if not reach(right, a) or not reach(right, b) or dist(near, anchor) < 0.142:
                continue
            cost = (0.18*abs(dot(rot(s[3], t), u))+0.26*dist(tip(right), a)
                    +0.015*abs(wrap(initial+t-yaw(right)))+1.5*max(0, 0.13-dot(sub(near, anchor), across)))
            row = (cost, a, b, initial+t, end, u)
            if best is None or row < best:
                best = row
        return best
    def place(pan, brush, old=None):
        s, origin, initial, h = pan
        points = [tr["p"] for tr in tracks if old is None or not inside(tr["p"], old)]
        plans = []
        for t in turns:
            d = rot(s[3], t)
            if not points:
                break
            front = min(dot(q, d) for q in points)
            crosses = sorted(dot(q, side(d)) for q in points)
            for q in points:
                for f, c in ((front, (crosses[0]+crosses[-1])/2), (dot(q, d), dot(q, side(d)))):
                    m = add(add((0, 0), d, f-0.036), side(d), c)
                    anchor = sub(m, rot(sub(s[1], origin), t))
                    geom = (m, d, s[4])
                    if not reach(left, anchor) or dist(anchor, tip(right)) < 0.145 or any(inside(v, geom) for v in points):
                        continue
                    rows = [lane(v, geom, anchor, brush, 0) for v in points]
                    costs = [row[0] for row in rows if row]
                    if costs:
                        cost = (sum(costs)/len(costs)-0.65*len(costs)+0.44*dist(anchor, tip(left))
                                +0.022*abs(wrap(initial+t-yaw(left)))+sum(abs(dot(sub(v,m), side(d))) for v in points)/len(points))
                        plans.append((cost, anchor, t))
        for _, p, t in sorted(set(plans))[:8]:
            if move(left, p, h, initial+t, 0.076) and held(left):
                dt = yaw(left)-initial
                m, c = [add(tip(left), rot(sub(q, origin), dt)) for q in (s[1], s[2])]
                geom = (m, rot(s[3], dt), s[4])
                obs = pose("dustpan", c)
                if obs and dist(obs[1], m) < 0.035 and dot(obs[3], geom[1]) > 0.85:
                    geom = (obs[1], obs[3], obs[4])
                if old:
                    for tr in tracks:
                        if inside(tr["p"], old):
                            v = sub(tr["p"], old[0])
                            tr["p"] = add(add(geom[0], geom[1], dot(v, old[1])), side(geom[1]), dot(v, side(old[1])))
                            tr["visible"] = False
                report["placements"].append({"mouth": geom[0], "brace_width": arms[left]["finger_width_m"]})
                return geom
        return None
    brush = pan = geom = None
    try:
        points = observe(True)
        fixed, s = pose("dustpan"), pose("broom")
        obstacles = [(q, 0.032) for q in points]+([(fixed[2], 0.12), (fixed[0], 0.035)] if fixed else [])
        if s and not reach(left, handle(s, 0.55)) and reach(right, handle(s, 0.55)):
            item = pickup("broom", right, s)
            c = stage(item, right, left, obstacles) if item else None
            s = pose("broom", c) if c else None
        item = pickup("broom", left, s) if s else None
        if item:
            report["left_pickup"] = True
            c = stage(item, left, right, obstacles)
            brush = pickup("broom", right, expected=c) if c else None
        if brush:
            report.update({"handoff": True, "transfer_mode": "table_assisted"})
            move(right, rest[right], 0.095, yaw(right), 0.10)
            fixed = pose("dustpan", fixed[2] if fixed else None)
            if fixed and not reach(left, handle(fixed, 0.16)) and room(245):
                saved = add(tip(right), rot(sub(brush[0][2], brush[1]), yaw(right)-brush[2]))
                if move(right, tip(right), brush[3], yaw(right)) and grip(right, 1):
                    brush = None
                    item = pickup("dustpan", right, fixed)
                    c = stage(item, right, left, [(saved, 0.12)]+[(p, 0.03) for p in points]) if item else None
                    fixed = pose("dustpan", c) if c else None
                    brush = pickup("broom", right, expected=saved) if fixed else None
            pan = pickup("dustpan", left, fixed) if fixed and brush and held(right) else None
        if pan:
            report["pan_pickup"] = True
            observe(True)
            geom = place(pan, brush)
        relocations, covered = 0, set()
        while geom and held(left) and held(right) and room(67):
            rows = []
            m, d, w = geom
            for i, tr in enumerate(tracks):
                p, n = tr["p"], tr["tries"]
                if inside(p, geom) or n >= 3:
                    continue
                row = lane(p, geom, tip(left), brush, n)
                if row:
                    u, end = row[5], row[4]
                    group = sum(1 for q in tracks if not inside(q["p"], geom) and
                                0 <= dot(sub(q["p"], p), u) <= dist(end, p) and abs(dot(sub(q["p"], p), side(u))) < 0.026)
                    rows.append((0.30*n+0.07*(not tr["visible"])-0.10*group+row[0], i, p, n, row))
            if not rows:
                pending = [tr for tr in tracks if tr["visible"] and not inside(tr["p"], geom)]
                if pending and relocations < 2 and room(125):
                    relocations += 1
                    new = place(pan, brush, geom)
                    if new:
                        geom, covered = new, set()
                        for tr in pending:
                            tr["tries"] = 0
                        observe(True)
                        continue
                # Cover gaps between small detections and either end of the observed cluster.
                depth = max([0.048]+[dot(sub(tr["p"], m), d)+0.018 for tr in tracks])
                for k in (0, -1, 1, -2, 2):
                    p = add(add(m, d, depth), side(d), k*0.22*w)
                    row = lane(p, geom, tip(left), brush, 0)
                    if k not in covered and row:
                        rows.append((row[0], -1, p, k, row))
            if not rows:
                break
            _, i, p, n, (_, a, b, angle, end, u) = min(rows)
            if i >= 0:
                tracks[i]["tries"] += 1
            else:
                covered.add(n)
            h = clip(brush[3]-0.0015*(n if i >= 0 else 1), 0.005, 0.012)
            ready = move(right, a, h, angle, 0.064) and held(left) and held(right)
            if ready:
                s, origin, initial, _ = brush
                head, c = [add(tip(right), rot(sub(q, origin), yaw(right)-initial)) for q in (s[1], s[2])]
                obs = pose("broom", c, h)
                if obs and dist(c, obs[2]) < 0.038 and 0.010 < dist(head, obs[1]) < 0.042:
                    error = sub(head, obs[1])
                    aa, bb = add(a, error), add(b, error)
                    if reach(right, aa) and reach(right, bb) and min(dist(aa, tip(left)), dist(bb, tip(left))) > 0.15:
                        ready = move(right, aa, h, yaw(right))
                        b = bb
            swept = ready and move(right, b, h+0.002, yaw(right)) and held(right) and held(left)
            if swept:
                move(right, a, 0.072, yaw(right), 0.077)
            seen = observe(True, (i, p, end) if swept and i >= 0 else None)
            q = tracks[i]["p"] if i >= 0 and tracks[i]["visible"] else None
            progress = dot(sub(q, p), u) if q is not None else None
            if swept and progress is not None and progress > 0.025 and not inside(q, geom):
                tracks[i]["tries"] = max(1, tracks[i]["tries"]-1)
            report["strokes"].append({"target": p, "path_completed": swept, "progress_m": progress,
                                      "target_in_pan": inside(q, geom) if q is not None else None,
                                      "visible_in_pan": sum(inside(v, geom) for v in seen)})
    except Exception as error:
        report["execution_error"] = str(error)
    if not finished and not unresolved:
        if brush and held(right):
            move(right, rest[right], brush[3], yaw(right), 0.080, reserve=80)
        if pan and held(left):
            if height(left) > pan[3]+0.007:
                move(left, tip(left), pan[3], yaw(left), reserve=78)
            if height(left) <= pan[3]+0.007:
                grip(left, 1, reserve=60)
        for attempt in range(2):
            command(mcp.go_home, "home", transit_z=table+0.155)
            update(mcp.get_robot_state())
            report["parked"] = all(arms[a]["finger_width_m"] > 0.065 and
                                   max(abs(j) for j in arms[a]["joints_rad"]) < 0.10 for a in arms)
            if report["parked"] or not room(56, 0):
                break
        if report["parked"] and command(mcp.finish_episode, "finish", park_at_home=True):
            return {"status": "finalized", "observations": report}
    return {"status": "incomplete", "observations": report, "remaining_steps": remaining,
            "unresolved_commands": unresolved}
