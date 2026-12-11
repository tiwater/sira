def run_policy(sdk):
    def remaining():
        s = sdk.get_state()
        return max(0, min(450, s["max_steps"]) - s["steps_used"])

    def grip(action, steps=10):
        count = min(steps, remaining())
        if count > 0:
            return sdk.set_gripper(action, steps=count)
        return {}

    # Control translation directly: a pose-controller convergence failure
    # must not prevent the fingers from reaching the actual grasp height.
    def translate(goal, closed, limit=45, tolerance=0.008, reserve=0):
        used = 0
        while used < limit and remaining() > reserve:
            s = sdk.get_state()
            p = s["eef_pos"]
            delta = [goal[i] - p[i] for i in range(3)]
            if sqrt(sum(v * v for v in delta)) < tolerance:
                return True
            scale = max(1.0, max(abs(v) for v in delta) / 0.025)
            action = [
                max(-0.65, min(0.65, 16.0 * delta[i] / scale))
                for i in range(3)
            ]
            count = min(3, limit - used, remaining() - reserve)
            if count <= 0:
                break
            sdk.step_raw(
                action + [0.0, 0.0, 0.0, 1.0 if closed else -1.0],
                steps=count,
            )
            used += count
        p = sdk.get_state()["eef_pos"]
        return sqrt(sum((goal[i] - p[i]) ** 2 for i in range(3))) < 0.018

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [
        n for n in objects
        if "black" in n.lower() and "bowl" in n.lower()
    ]
    plates = [n for n in objects if "plate" in n.lower()]
    ramekins = [n for n in objects if "ramekin" in n.lower()]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    region = None
    for name in state["sites"]:
        label = name.lower()
        if "between" in label and "plate" in label and "ramekin" in label:
            region = state["sites"][name]
            break

    target = bowls[0]
    plate = plates[0]
    best = 1000000.0
    for pn in plates:
        p = objects[pn]["pos"]
        for rn in ramekins:
            r = objects[rn]["pos"]
            vx = r[0] - p[0]
            vy = r[1] - p[1]
            length = max(vx * vx + vy * vy, 0.000001)
            for bn in bowls:
                b = objects[bn]["pos"]
                t = ((b[0] - p[0]) * vx + (b[1] - p[1]) * vy) / length
                clipped = max(0.0, min(1.0, t))
                score = (
                    (b[0] - p[0] - clipped * vx) ** 2
                    + (b[1] - p[1] - clipped * vy) ** 2
                    + 0.15 * length * (t - 0.5) ** 2
                    + length * (t - clipped) ** 2
                )
                if region is not None:
                    score += 2.0 * (
                        (b[0] - region[0]) ** 2
                        + (b[1] - region[1]) ** 2
                    )
                if score < best:
                    best = score
                    target = bn
                    plate = pn

    source_z = objects[target]["pos"][2]
    plate_z = objects[plate]["pos"][2]
    resting_height = max(0.012, min(0.065, source_z - plate_z + 0.009))
    grasped = False

    for attempt in range(3):
        if remaining() < 150:
            break

        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        hover = max(bowl[2] + 0.12, eef[2])
        translate([eef[0], eef[1], hover], False, 25, 0.012, 115)
        grip("open", 8)

        # A rim grasp is available when the bowl exceeds the finger span.
        yaw = sdk.get_state()["eef_yaw"]
        shift = 0.0 if attempt == 0 else (0.038 if attempt == 1 else -0.038)
        ox = -sin(yaw) * shift
        oy = cos(yaw) * shift
        translate(
            [bowl[0] + ox, bowl[1] + oy, hover],
            False, 50, 0.008, 115,
        )
        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0] - ox, eef[1] - bowl[1] - oy) > 0.02:
            continue

        height = 0.006 if attempt == 0 else 0.018
        goal = [bowl[0] + ox, bowl[1] + oy, bowl[2] + height]
        translate(goal, False, 55, 0.006, 105)
        state = sdk.get_state()
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - goal[0], eef[1] - goal[1]) > 0.022
            or abs(eef[2] - goal[2]) > 0.022
        ):
            continue

        before = list(state["objects"][target]["pos"])
        grip("close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        translate(
            [eef[0], eef[1], eef[2] + 0.10],
            True, 38, 0.01, 90,
        )
        state = sdk.get_state()
        lifted = state["objects"][target]["pos"]
        if lifted[2] - before[2] > 0.04:
            grasped = True
            break

    if not grasped:
        grip("open", 6)
        return {"status": "failed", "reason": "No verified bowl lift"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    p = state["objects"][plate]["pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    safe_z = max(eef[2], p[2] + resting_height + 0.10 - offset[2])
    translate([eef[0], eef[1], safe_z], True, 25, 0.012, 60)
    translate(
        [p[0] - offset[0], p[1] - offset[1], safe_z],
        True, 65, 0.009, 55,
    )

    for correction in range(3):
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        p = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        dx = p[0] - bowl[0]
        dy = p[1] - bowl[1]
        if hypot(dx, dy) < 0.012:
            break
        if bowl[2] < source_z + 0.03:
            return {"status": "failed", "reason": "Bowl lost during transfer"}
        translate(
            [eef[0] + dx, eef[1] + dy, eef[2]],
            True, 20, 0.007, 50,
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    p = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    if hypot(bowl[0] - p[0], bowl[1] - p[1]) > 0.03:
        return {"status": "failed", "reason": "Could not align bowl over plate"}

    translate(
        [
            eef[0] + p[0] - bowl[0],
            eef[1] + p[1] - bowl[1],
            eef[2] + p[2] + resting_height + 0.006 - bowl[2],
        ],
        True, 45, 0.008, 28,
    )
    grip("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    translate(
        [eef[0], eef[1], eef[2] + 0.10],
        False, 25, 0.015, 5,
    )
    grip("open", 5)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    p = state["objects"][plate]["pos"]
    alignment = hypot(bowl[0] - p[0], bowl[1] - p[1])
    height = bowl[2] - p[2]
    return {
        "status": "done" if alignment < 0.04 and 0.0 < height < 0.085 else "failed",
        "object": target,
        "plate_alignment_error_m": alignment,
    }
