def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return state["max_steps"] - state["steps_used"]

    def move(pos, yaw, grip, steps=40, tol=0.008):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(steps, budget), tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        budget = remaining()
        if budget > 0:
            sdk.set_gripper(action, steps=min(steps, budget))

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    target = None
    plate_name = None
    ramekin_name = None
    best = 1000000.0
    for pname in plates:
        p = objects[pname]["pos"]
        for rname in ramekins:
            r = objects[rname]["pos"]
            vx = r[0] - p[0]
            vy = r[1] - p[1]
            length2 = max(vx * vx + vy * vy, 0.000001)
            for name in bowls:
                b = objects[name]["pos"]
                t = ((b[0] - p[0]) * vx + (b[1] - p[1]) * vy) / length2
                clipped = min(1.0, max(0.0, t))
                distance2 = (
                    (b[0] - p[0] - clipped * vx) ** 2
                    + (b[1] - p[1] - clipped * vy) ** 2
                )
                score = distance2 + 0.02 * (t - 0.5) ** 2
                if t < 0.0 or t > 1.0:
                    score += 0.1
                if score < best:
                    best = score
                    target = name
                    plate_name = pname
                    ramekin_name = rname

    p = objects[plate_name]["pos"]
    r = objects[ramekin_name]["pos"]
    vx = r[0] - p[0]
    vy = r[1] - p[1]
    length = max(hypot(vx, vy), 0.000001)
    nx = -vy / length
    ny = vx / length

    # Pinch one wall: a centered grasp can close inside the hollow bowl.
    directions = [(nx, ny), (-nx, -ny), (nx, ny)]
    held = False
    initial_z = objects[target]["pos"][2]
    yaw = state["eef_yaw"]

    for attempt in range(3):
        if remaining() < 135:
            break
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        baseline = bowl[2]
        dx, dy = directions[attempt]
        radius = [0.045, 0.045, 0.055][attempt]
        yaw = atan2(dy, dx) - pi / 2.0
        while yaw - state["eef_yaw"] > pi / 2.0:
            yaw -= pi
        while yaw - state["eef_yaw"] < -pi / 2.0:
            yaw += pi

        clearance = max(
            bowl[2],
            state["objects"][plate_name]["pos"][2],
            state["objects"][ramekin_name]["pos"][2]
        ) + 0.15
        grip("open", 6)
        eef = sdk.get_state()["eef_pos"]
        if eef[2] < clearance - 0.015:
            move([eef[0], eef[1], clearance], yaw, "open", 30)
        bowl = sdk.get_state()["objects"][target]["pos"]
        approach = [bowl[0] + radius * dx, bowl[1] + radius * dy, clearance]
        if not move(approach, yaw, "open", 40):
            continue

        bowl = sdk.get_state()["objects"][target]["pos"]
        grasp = [
            bowl[0] + radius * dx,
            bowl[1] + radius * dy,
            bowl[2] + [0.005, 0.012, -0.003][attempt]
        ]
        move(grasp, yaw, "open", 35, 0.005)
        eef = sdk.get_state()["eef_pos"]
        if hypot(eef[0] - grasp[0], eef[1] - grasp[1]) > 0.018:
            continue
        if abs(eef[2] - grasp[2]) > 0.025:
            continue

        grip("close", 16)
        eef = sdk.get_state()["eef_pos"]
        move([eef[0], eef[1], eef[2] + 0.09], yaw, "close", 30)
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        if bowl[2] > baseline + 0.045:
            held = True
            break
        grip("open", 6)

    if not held:
        return {"status": "failed", "reason": "Rim grasp did not lift bowl", "object": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - bowl[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.14 + offset[2])
    move([eef[0], eef[1], carry_z], yaw, "close", 25)
    if not move(
        [plate[0] + offset[0], plate[1] + offset[1], carry_z],
        yaw, "close", 50
    ):
        return {"status": "failed", "reason": "Transport incomplete", "object": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    if bowl[2] < initial_z + 0.035:
        return {"status": "failed", "reason": "Bowl slipped", "object": target}

    # Use the measured grasp offset, including the deliberate rim offset.
    for stage in range(2):
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        offset = [eef[i] - bowl[i] for i in range(3)]
        height = [0.065, 0.035][stage]
        move(
            [plate[0] + offset[0], plate[1] + offset[1],
             plate[2] + height + offset[2]],
            yaw, "close", 30, 0.006
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.04:
        return {"status": "failed", "reason": "Bowl not aligned over plate", "object": target}
    if remaining() < 12:
        return {"status": "failed", "reason": "Insufficient release budget"}

    grip("open", 12)
    eef = sdk.get_state()["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, "open", 25)
    grip("open", 10)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and plate[2] - 0.025 <= bowl[2] <= plate[2] + 0.065
        and state["gripper_width"] > 0.045
    ):
        return {"status": "done", "object": target}
    return {"status": "failed", "reason": "Placement verification failed", "object": target}
