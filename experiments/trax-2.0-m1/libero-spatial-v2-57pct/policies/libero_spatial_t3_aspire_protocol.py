def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, action, limit=35, tol=0.009):
        budget = min(limit, remaining())
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=action, max_steps=budget, tol=tol
        )
        return result["reached"]

    def grip(action, steps=10):
        budget = min(steps, remaining())
        if budget > 0:
            return sdk.set_gripper(action, steps=budget)
        return {"gripper_width": 0.0, "grasped_hint": False}

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    boxes = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not boxes or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for bowl in bowls:
        for box in boxes:
            bp = objects[bowl]["pos"]
            cp = objects[box]["pos"]
            distance = hypot(bp[0] - cp[0], bp[1] - cp[1])
            score = distance + (0.15 if bp[2] < cp[2] else 0.0)
            candidates.append((score, bowl))
    target = sorted(candidates)[0][1]
    plate = plates[0]
    yaw = state["eef_yaw"]
    held = False

    # Pinch one wall of the bowl: a centered grasp can close inside
    # the cavity or collide with a diameter wider than the open fingers.
    attempts = [
        (0.043, 0.008, 0.0),
        (-0.043, 0.000, 0.0),
        (0.043, -0.010, pi / 2.0),
    ]

    for radial_offset, height_offset, rotation in attempts:
        if remaining() < 155:
            break

        grasp_yaw = yaw + rotation
        state = sdk.get_state()
        bp = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        clear_z = max(eef[2], bp[2] + 0.14)

        # Retreat before opening so a failed contact cannot sweep the bowl.
        move([eef[0], eef[1], clear_z], grasp_yaw, "close", 22)
        grip("open", 8)

        state = sdk.get_state()
        bp = list(state["objects"][target]["pos"])
        radial = [-sin(grasp_yaw), cos(grasp_yaw)]
        gx = bp[0] + radial_offset * radial[0]
        gy = bp[1] + radial_offset * radial[1]
        if not move([gx, gy, clear_z], grasp_yaw, "open", 32):
            continue

        state = sdk.get_state()
        bp = list(state["objects"][target]["pos"])
        gx = bp[0] + radial_offset * radial[0]
        gy = bp[1] + radial_offset * radial[1]
        move(
            [gx, gy, bp[2] + height_offset],
            grasp_yaw, "open", 30, 0.006
        )

        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - gx, eef[1] - gy) > 0.018:
            continue
        if abs(eef[2] - (bp[2] + height_offset)) > 0.025:
            continue

        before = list(state["objects"][target]["pos"])
        grip("close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move(
            [eef[0], eef[1], eef[2] + 0.105],
            grasp_yaw, "close", 28
        )
        state = sdk.get_state()
        after = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        held = (
            after[2] - before[2] > 0.045
            and hypot(after[0] - eef[0], after[1] - eef[1]) < 0.10
        )
        if held:
            yaw = grasp_yaw
            break

    if not held:
        return {"status": "failed", "reason": "No verified bowl lift"}

    state = sdk.get_state()
    bp = state["objects"][target]["pos"]
    pp = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    offset = [bp[i] - eef[i] for i in range(3)]
    travel_z = max(eef[2], pp[2] + 0.17 - offset[2])
    move([eef[0], eef[1], travel_z], yaw, "close", 20)

    state = sdk.get_state()
    pp = state["objects"][plate]["pos"]
    reached = move(
        [pp[0] - offset[0], pp[1] - offset[1], travel_z],
        yaw, "close", 45
    )
    state = sdk.get_state()
    bp = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    new_offset = [bp[i] - eef[i] for i in range(3)]
    drift = sqrt(sum((new_offset[i] - offset[i]) ** 2 for i in range(3)))
    if drift > 0.045:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    pp = state["objects"][plate]["pos"]
    if not reached or hypot(bp[0] - pp[0], bp[1] - pp[1]) > 0.018:
        move(
            [eef[0] + pp[0] - bp[0], eef[1] + pp[1] - bp[1], eef[2]],
            yaw, "close", 24, 0.006
        )

    state = sdk.get_state()
    bp = state["objects"][target]["pos"]
    pp = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    if remaining() < 40:
        return {"status": "failed", "reason": "Insufficient release budget"}

    # Release just above the supporting surface instead of insisting on
    # a pose that may be blocked by bowl-to-plate contact.
    move(
        [
            eef[0] + pp[0] - bp[0],
            eef[1] + pp[1] - bp[1],
            eef[2] + pp[2] + 0.045 - bp[2],
        ],
        yaw, "close", 30, 0.007
    )
    state = sdk.get_state()
    bp = state["objects"][target]["pos"]
    pp = state["objects"][plate]["pos"]
    if hypot(bp[0] - pp[0], bp[1] - pp[1]) > 0.035:
        return {"status": "failed", "reason": "Bowl not aligned with plate"}
    if bp[2] - pp[2] > 0.10:
        return {"status": "failed", "reason": "Bowl too high for release"}

    grip("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, "open", 24)
    grip("open", 14)

    state = sdk.get_state()
    bp = state["objects"][target]["pos"]
    pp = state["objects"][plate]["pos"]
    success = (
        hypot(bp[0] - pp[0], bp[1] - pp[1]) < 0.045
        and -0.015 < bp[2] - pp[2] < 0.075
        and state["gripper_width"] > 0.04
    )
    return {
        "status": "done" if success else "failed",
        "target": target,
        "reason": "Placement verified" if success else "Placement verification failed",
    }
