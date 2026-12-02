def run_policy(mcp, params):
    pi = 3.141592653589793
    arms = ("left", "right")
    kinds = ("shoe", "car", "hammer", "syringe")
    aliases = {"toothbrush": "syringe", "tube": "syringe", "sneaker": "shoe"}
    names = {"a sneaker": "shoe", "a toy car": "car", "a claw hammer": "hammer",
             "a syringe": "syringe", "an electric toothbrush": "syringe", "a tube": "syringe"}
    labels = {"shoe": ("toe box", "heel opening"), "car": ("front hood", "rear bumper"),
              "hammer": ("hammer head", "handle end"), "syringe": ("narrow tip", "handle end")}
    descriptions = {"shoe": ("toe of a sneaker", "heel and ankle opening of a sneaker"),
                    "car": ("front of a car with hood and headlights", "rear of a car with taillights"),
                    "hammer": ("metal hammer head", "end of a wooden handle"),
                    "syringe": ("narrow working tip", "thick handle or plunger")}
    height = {"shoe": 0.027, "car": 0.021, "hammer": 0.009, "syringe": 0.012}
    plane = {"shoe": 0.033, "car": 0.026, "hammer": 0.012, "syringe": 0.015}
    state = mcp.get_robot_state()
    if state.get("episode_finished"):
        return {"status": "episode_ended"}
    episode, table = state["episode_id"], state["table_z_m"]
    guide = state["coordinate_frame"]["workspace_reach_guide_m"]
    limits = {a: guide[a + "_arm"] for a in arms}
    home = {a: list(state["arms"][a]["fingertip_xyz_m"]) for a in arms}
    high = min(table + 0.232, min(limits[a]["z"][1] for a in arms) - 0.006)
    serial, uncertain = 0, False
    result = {k: "unlocated" for k in kinds}
    failures = {k: 0 for k in kinds}
    attempts = {k: 0 for k in kinds}
    deposited, events = {}, []

    def wrap(x):
        return (x + pi) % (2*pi) - pi

    def dist(p, q):
        return sum((x-y)**2 for x, y in zip(p, q))**0.5

    def detection_score(o):
        return o["score"]

    def first_item(entry):
        return entry[0]

    def fits(a, p):
        return all(limits[a][s][0] <= v <= limits[a][s][1] for s, v in zip(("x", "y"), p))

    def fresh():
        nonlocal state, uncertain
        state = mcp.get_robot_state()
        if state["episode_id"] != episode:
            uncertain = True
            raise ValueError("episode_changed")
        return state

    def unknown(r):
        return any(r.get(s) == "unknown" for s in ("status", "receipt", "receipt_status"))

    def committed(r):
        return any(r.get(s) in ("committed", "applied", "completed")
                   for s in ("status", "receipt", "receipt_status"))

    def act(tool, args):
        nonlocal serial, uncertain
        if uncertain or state.get("episode_finished"):
            raise ValueError("actuation_unavailable")
        serial += 1
        cid = episode + "-pack-" + str(serial)
        try:
            r = tool(command_id=cid, **args)
        except Exception:
            r = {"receipt": "unknown"}
        if unknown(r):
            uncertain = True
            r = mcp.query_command_status(command_id=cid)
            fresh()
            if committed(r):
                uncertain = False
                return
            uncertain = not any(r.get(s) in ("not_applied", "refused", "rejected", "limit_refusal")
                                for s in ("receipt", "status", "receipt_status"))
            raise ValueError("receipt_unresolved" if uncertain else "command_refused")
        if "arms" in r and "remaining_steps" in r:
            state.update({s: r[s] for s in ("arms", "remaining_steps", "episode_finished") if s in r})
        else:
            fresh()
        if r.get("status", "ok") not in ("ok", "success", "applied", "completed"):
            raise ValueError(str(r.get("status")))

    def hand(a):
        return state["arms"][a]

    def held(a):
        return hand(a)["gripper_cmd"] < 0.1 and 0.005 < hand(a)["finger_width_m"] < 0.086

    def move(a, xy, z, yaw, transit=None, opening=None):
        p = hand(a)["fingertip_xyz_m"]
        length = dist(p, [xy[0], xy[1], z]) if transit is None else (
            abs(p[2]-transit) + dist(p[:2], xy) + abs(transit-z))
        if state["remaining_steps"] < 87 + int(20 + 108*length):
            raise ValueError("home_reserve")
        args = {"arm": a, "x": xy[0], "y": xy[1], "z": z, "in_jaw_yaw_rad": wrap(yaw)}
        if transit is not None:
            args["transit_z"] = transit
        if opening is not None:
            args["gripper"] = opening
        act(mcp.move_eef, args)
        if dist(hand(a)["fingertip_xyz_m"], [xy[0], xy[1], z]) > 0.027:
            raise ValueError("position_missed")

    def grip(a, ratio):
        if state["remaining_steps"] < 104:
            raise ValueError("home_reserve")
        act(mcp.set_gripper, {"arm": a, "open_ratio": ratio, "hold_steps": 4})
        if ratio and hand(a)["finger_width_m"] < 0.074:
            raise ValueError("opening_obstructed")

    def detect(words, z, threshold):
        return mcp.detect_objects(queries=list(words), camera="cam_high",
                                  plane_z_offset_m=z, threshold=threshold).get("objects", [])

    def box_pose():
        boxes = detect(("box",), 0.09, 0.16)
        if not boxes:
            return None
        box = dict(max(boxes, key=detection_score))
        x, y, r, b = box["bbox_px"]
        w, h = r-x, b-y
        px, py = x+0.51*w, y+0.67*h
        parts = mcp.detect_object_parts(bbox_px=box["bbox_px"], part_queries=["inside bottom of box"],
                                        plane_z_offset_m=0.009).get("parts", [])
        for part in sorted(parts, key=detection_score, reverse=True):
            l, t, rr, bb = part["bbox_px"]
            u, v = (l+rr)/2, (t+bb)/2
            if (0.18*w < rr-l < 0.78*w and 0.09*h < bb-t < 0.55*h and
                    abs(u-px) < 0.20*w and abs(v-py) < 0.16*h):
                px, py = (px+2*u)/3, (py+2*v)/3
                break
        sample = mcp.classify_crop(bbox_px=[px-4, py-4, px+4, py+4], prompts=["cardboard", "wood"],
                                   split_axis_rad=0.0, plane_z_offset_m=0.009)
        ends = [sample.get(e, {}).get("center_xy_m") for e in ("positive_end", "negative_end")]
        if all(ends):
            box["center_xy_m"] = [(u+v)/2 for u, v in zip(*ends)]
        return box

    def objects():
        items = {}
        pool = detect(kinds + ("toothbrush", "tube", "object"), 0.015, 0.19)
        for k in kinds:
            queries = (k, "tube", "toothbrush") if k == "syringe" else (k,)
            specific = detect(queries, plane[k], 0.15)
            candidates = [(o, True) for o in specific] + [(o, False) for o in pool
                          if aliases.get(o["query"], o["query"]) in (k, "object")]
            ranked = []
            for o, calibrated in candidates:
                if not 0.045 < o["extent_major_m"] < 0.255:
                    continue
                merit = o["score"] + 0.09*calibrated
                if o["query"] == "object" or o["score"] < 0.45 or k in ("hammer", "syringe"):
                    c = mcp.classify_crop(bbox_px=o["bbox_px"],
                                          prompts=list(names) + ["a robot gripper", "a cardboard box"])
                    if names.get(c.get("top_prompt")) != k:
                        continue
                    merit += 0.12
                ranked.append((merit, o))
            if ranked:
                items[k] = max(ranked, key=first_item)[1]
        return items

    def front(k, o):
        wp, wn = o["end_width_pos_m"], o["end_width_neg_m"]
        shape = (wp-wn)/max(0.001, wp, wn)
        if k in ("hammer", "syringe") and abs(shape) > (0.22 if k == "hammer" else 0.32):
            return (1 if (shape if k == "hammer" else -shape) > 0 else -1), True
        part_vote = 0.0
        pair = labels[k]
        parts = mcp.detect_object_parts(bbox_px=o["bbox_px"], part_queries=list(pair),
                                        plane_z_offset_m=plane[k]).get("parts", [])
        for label in pair:
            votes = []
            for p in parts:
                if p.get("query") == label:
                    along = sum((v-c)*u for v, c, u in zip(p["center_xy_m"], o["center_xy_m"],
                                                            o["major_axis_vec"])) / o["extent_major_m"]
                    if 0.13 < abs(along) < 0.68:
                        votes.append(along*p["score"])
            if votes:
                part_vote += max(votes, key=abs) * (1 if label == pair[0] else -1)
        pair = descriptions[k]
        split = mcp.classify_crop(bbox_px=o["bbox_px"], prompts=list(pair),
                                  split_axis_rad=o["major_axis_rad"], plane_z_offset_m=plane[k])
        vote = 2.5*part_vote
        for end, sign in (("positive_end", 1), ("negative_end", -1)):
            for s in split.get(end, {}).get("scores", []):
                if s["prompt"] == pair[0]:
                    vote += sign*s["prob"]
        return (1 if vote >= 0 else -1), abs(vote) >= 0.09

    def inside(box, p):
        dx, dy = [x-y for x, y in zip(p, box["center_xy_m"])]
        u, v = box["major_axis_vec"]
        return (abs(dx*u+dy*v) < 0.26*box["extent_major_m"] and
                abs(dy*u-dx*v) < 0.31*box["extent_minor_m"])

    def stage(box, items, k):
        lo, hi = guide["shared_handoff_x"]
        bottom = max(limits[a]["y"][0] for a in arms)
        top = min(limits[a]["y"][1] for a in arms)
        obstacles = [box["bbox_xy_m"]] + [o["bbox_xy_m"] for n, o in items.items() if n != k]
        o = items[k]
        u, v = o["major_axis_vec"]
        length, width = o["extent_major_m"], o["extent_minor_m"]
        hx = 0.5*(abs(u)*length+abs(v)*width)+0.018
        hy = 0.5*(abs(v)*length+abs(u)*width)+0.018
        points = [[lo+(hi-lo)*i/8, bottom+(top-bottom)*j/12] for i in range(1, 8)
                  for j in range(1, 12)]
        free = [p for p in points if all(not (l-hx < p[0] < r+hx and t-hy < p[1] < b+hy)
                                         for l, t, r, b in obstacles)]

        def stage_cost(p):
            return (dist(p, o["center_xy_m"])+dist(p, box["center_xy_m"])
                    + 0.6*abs(p[0]-(lo+hi)/2))

        return min(free, key=stage_cost) if free else None

    def plan(k, o, box, items, sign):
        c = o["center_xy_m"]
        u, v = o["major_axis_vec"]
        # Interpolate between observed ends to avoid the hammer's head-biased centroid.
        head = o["pos_end_xy_m"] if sign == 1 else o["neg_end_xy_m"]
        tail = o["neg_end_xy_m"] if sign == 1 else o["pos_end_xy_m"]
        fraction = {"hammer": (0.48, 0.32, 0.60), "syringe": (0.34, 0.46, 0.25),
                    "car": (0.50, 0.40, 0.62), "shoe": (0.47, 0.60, 0.36)}[k][failures[k] % 3]
        cx, cy = box["center_xy_m"]
        row = {"shoe": -0.020, "car": 0.020, "hammer": -0.008, "syringe": 0.008}[k]
        shared = stage(box, items, k)
        plans = []
        for f in (fraction, 0.35, 0.65, 0.23, 0.76):
            pick = [t+f*(h-t) for h, t in zip(head, tail)]
            dx, dy = pick[0]-c[0], pick[1]-c[1]
            off = [-sign*(dx*u+dy*v), sign*(dx*v-dy*u)]
            for a in arms:
                if not fits(a, pick):
                    continue
                for direct, dest in [(True, [cx+x, cy+row]) for x in (0, -0.016, 0.016)] + [(False, shared)]:
                    if dest is None:
                        continue
                    d = off if direct else [dx, dy]
                    drop = [p+s for p, s in zip(dest, d)]
                    if not fits(a, drop):
                        continue
                    if not direct and not any(fits(b, [cx+off[0], cy+row+off[1]]) for b in arms if b != a):
                        continue
                    cost = (dist(hand(a)["fingertip_xyz_m"][:2], pick)*0.3 + dist(pick, drop)
                            + abs(f-fraction)*0.36 + (abs(dest[0]-cx)*2 if direct else 1))
                    plans.append((cost, a, pick, drop, direct))
        return min(plans, key=first_item) if plans else None

    def transfer(k, o, box, route, sign):
        _, a, pick, drop, direct = route
        axis = o["major_axis_rad"]
        rotation = wrap(pi-axis-(pi if sign < 0 else 0)) if direct else 0

        def yaw_distance(y):
            return abs(wrap(y-hand(a)["in_jaw_yaw_rad"]))

        yaw = min((wrap(axis), wrap(axis+pi)), key=yaw_distance)
        z = table+max(0.005, height[k]+(0, -0.004, 0.005)[failures[k] % 3])
        if inside(box, pick):
            z += 0.014
        move(a, pick, z, yaw, high, 1.0)
        h = hand(a)
        if h["finger_width_m"] < 0.070:
            raise ValueError("approach_obstructed")
        grip(a, 0)
        if not held(a):
            raise ValueError("empty_grasp")
        actual = hand(a)["in_jaw_yaw_rad"]
        pos = hand(a)["fingertip_xyz_m"]
        altitude = high if direct or inside(box, pick) else table+0.14
        move(a, pos[:2], altitude, actual)
        if not held(a):
            raise ValueError("lost_on_lift")
        if direct:
            live_box = box_pose()
            if live_box:
                drop = [d+n-b for d, n, b in zip(drop, live_box["center_xy_m"], box["center_xy_m"])]
            if not fits(a, drop):
                raise ValueError("box_moved_out_of_reach")
        if abs(rotation) > 2.35:
            move(a, pos[:2], altitude, actual+rotation/2)
            if not held(a):
                raise ValueError("lost_during_rotation")
        target = wrap(actual+rotation)
        move(a, drop, altitude, target)
        if not held(a):
            raise ValueError("lost_in_transit")
        measured = hand(a)["in_jaw_yaw_rad"]
        if direct and abs(wrap(target-measured)) > 0.35:
            move(a, drop, altitude, target)
            if not held(a):
                raise ValueError("lost_during_rotation")
        # Open above the sidewalls. Retreat vertically before traveling past either flap.
        release_z = table + (0.143+height[k]*0.5 if direct else height[k]+0.005)
        move(a, drop, release_z, hand(a)["in_jaw_yaw_rad"])
        retained = held(a)
        grip(a, 1)
        if direct:
            deposited[k] = list(drop)
        return "box_release" if direct and retained else "stage_release" if retained else "contact_release"

    try:
        box, items = box_pose(), objects()
        for turn in range(18):
            if not box or uncertain or state.get("episode_finished") or state["remaining_steps"] < 224:
                break
            choices = []
            for k, o in items.items():
                if failures[k] >= 3:
                    continue
                within = inside(box, o["center_xy_m"])
                sign, reliable = front(k, o)
                angle = wrap(o["major_axis_rad"]+(pi if sign < 0 else 0)-pi)
                if within:
                    result[k] = "inside_heading_unconfirmed" if not reliable else (
                        "verified" if abs(angle) < 0.50 else "inside_heading_mismatch")
                    if result[k] != "inside_heading_mismatch" or (k in deposited and attempts[k] >= 2):
                        continue
                route = plan(k, o, box, items, sign)
                if route:
                    priority = (int(within), failures[k], int(not route[4]), int(result[k] != "staged"),
                                int(k not in ("shoe", "car")), route[0])
                    choices.append((priority, k, sign, route))
                elif not within:
                    result[k] = "no_reachable_route"
            if not choices:
                break
            _, k, sign, route = min(choices, key=first_item)
            _, a, pick, drop, direct = route
            attempts[k] += 1
            try:
                outcome = transfer(k, items[k], box, route, sign)
            except Exception as err:
                outcome = str(err)
            if uncertain or state.get("episode_finished"):
                break
            if outcome == "home_reserve":
                result[k] = outcome
                break
            # A retained object after an interrupted carry goes back to its observed grasp site.
            if held(a):
                move(a, pick, table+(0.15 if inside(box, pick) else height[k]+0.006),
                     hand(a)["in_jaw_yaw_rad"], high)
            if hand(a)["gripper_cmd"] < 0.9:
                grip(a, 1)
            move(a, home[a][:2], high, hand(a)["in_jaw_yaw_rad"], high)
            box, items = box_pose(), objects()
            if k in items and box and inside(box, items[k]["center_xy_m"]):
                s, reliable = front(k, items[k])
                angle = wrap(items[k]["major_axis_rad"]+(pi if s < 0 else 0)-pi)
                outcome = ("inside_heading_unconfirmed" if not reliable else
                           "verified" if abs(angle) < 0.50 else "inside_heading_mismatch")
            elif outcome == "stage_release" and k in items and all(fits(b, items[k]["center_xy_m"]) for b in arms):
                outcome = "staged"
            elif outcome in ("box_release", "stage_release", "contact_release"):
                outcome = "outside_after_release" if k in items else "release_visually_unconfirmed"
            if outcome not in ("staged", "verified"):
                failures[k] += 1
            result[k] = outcome
            events.append((k, a, outcome))
    except Exception as err:
        events.append(("execution", str(err)))

    report = {"objects": result, "attempts": attempts, "events": events}
    if uncertain or fresh().get("episode_finished"):
        report["status"] = "receipt_unresolved" if uncertain else "episode_ended"
        return report
    act(mcp.go_home, {"transit_z": high})
    fresh()
    if not all(hand(a)["finger_width_m"] >= 0.074 and
               dist(hand(a)["fingertip_xyz_m"], home[a]) < 0.035 for a in arms):
        report["status"] = "home_unverified"
        return report
    try:
        box, items = box_pose(), objects()
        for k in kinds:
            if k not in items or not box:
                if k in deposited or result[k].startswith("inside") or result[k] == "verified":
                    result[k] = "release_visually_unconfirmed"
            elif inside(box, items[k]["center_xy_m"]):
                s, reliable = front(k, items[k])
                angle = wrap(items[k]["major_axis_rad"]+(pi if s < 0 else 0)-pi)
                result[k] = ("inside_heading_unconfirmed" if not reliable else
                             "verified" if abs(angle) < 0.50 else "inside_heading_mismatch")
            elif k in deposited or result[k] == "verified" or result[k].startswith("inside"):
                result[k] = "outside_after_release"
    except Exception as err:
        events.append(("final_observation", str(err)))
        for k in kinds:
            if result[k] == "verified":
                result[k] = "final_observation_unconfirmed"
    cid = episode + "-pack-finish"
    try:
        receipt = mcp.finish_episode(command_id=cid, park_at_home=True)
    except Exception:
        receipt = {"receipt": "unknown"}
    if unknown(receipt):
        receipt = mcp.query_command_status(command_id=cid)
    report["finalization"] = receipt
    report["status"] = ("receipt_unresolved" if unknown(receipt) else
                        "finalization_unconfirmed" if not committed(receipt) else
                        "verified" if all(result[k] == "verified" for k in kinds) else "partial")
    return report
