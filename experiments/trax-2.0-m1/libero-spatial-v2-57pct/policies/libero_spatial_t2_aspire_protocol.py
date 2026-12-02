def run_policy(sdk):
    def move(pos, yaw, grip, limit=40, tol=0.009):
        state = sdk.get_state()
        remaining = state["max_steps"] - state["steps_used"]
        if remaining <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(limit, remaining), tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        state = sdk.get_state()
        remaining = state["max_steps"] - state["steps_used"]
        if remaining <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, remaining))
        return True

    state = sdk.get_state()
    bowls = []
    plates = []
    for name in state["objects"]:
        if "black_bowl" in name:
            bowls.append(name)
        if "plate" in name:
            plates.append(name)
    if not bowls or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    center = None
    for name in state["sites"]:
        if "table" in name and "center" in name:
            center = state["sites"][name]
            break
    if center is None and "table_top" in state["sites"]:
        center = state["sites"]["table_top"]
    if center is None:
        for name in state["fixtures"]:
            if "table" in name:
                center = state["fixtures"][name]["pos"]
                break
    if center is None:
        positions = []
        for name in state["objects"]:
            positions.append(state["objects"][name]["pos"])
        center = [
            sum([p[0] for p in positions]) / len(positions),
            sum([p[1] for p in positions]) / len(positions)
        ]

    bowl = bowls[0]
    best = None
    for name in bowls:
        pos = state["objects"][name]["pos"]
        distance = hypot(pos[0] - center[0], pos[1] - center[1])
        if best is None or distance < best:
            best = distance
            bowl = name

    source = state["objects"][bowl]["pos"]
    plate = plates[0]
    best = None
    for name in plates:
        pos = state["objects"][name]["pos"]
        distance = hypot(pos[0] - source[0], pos[1] - source[1])
        if best is None or distance < best:
            best = distance
            plate = name

    base_yaw = state["eef_yaw"]
    held = False
    offset = [0.0, 0.0, 0.0]

    # A centered grasp can span the bowl's full diameter and slip.
    # Pinch one rim instead, with the fingers straddling its wall.
    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 185:
            break

        source = list(state["objects"][bowl]["pos"])
        target = state["objects"][plate]["pos"]
        yaw = base_yaw
        if attempt == 2:
            yaw += pi / 2
        side = 1.0
        if attempt == 1:
            side = -1.0
        radius = 0.043
        radial = [-sin(yaw) * side, cos(yaw) * side]
        clearance = max(source[2], target[2]) + 0.15
        eef = state["eef_pos"]

        move([eef[0], eef[1], max(eef[2], clearance)],
             yaw, "open", 25)
        grip("open", 6)

        state = sdk.get_state()
        source = list(state["objects"][bowl]["pos"])
        grasp_x = source[0] + radius * radial[0]
        grasp_y = source[1] + radius * radial[1]
        if not move([grasp_x, grasp_y, clearance],
                    yaw, "open", 35):
            continue

        source = list(sdk.get_state()["objects"][bowl]["pos"])
        grasp_x = source[0] + radius * radial[0]
        grasp_y = source[1] + radius * radial[1]
        grasp_z = source[2] + 0.008
        if attempt == 2:
            grasp_z += 0.012

        # Contact may prevent the final millimeters of descent;
        # inspect the achieved pose instead of skipping closure.
        move([grasp_x, grasp_y, grasp_z], yaw, "open", 32, 0.006)
        state = sdk.get_state()
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - grasp_x, eef[1] - grasp_y) > 0.018
            or abs(eef[2] - grasp_z) > 0.025
        ):
            continue

        grip("close", 14)
        state = sdk.get_state()
        lift_start = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        move([eef[0], eef[1], eef[2] + 0.10],
             yaw, "close", 32, 0.008)

        state = sdk.get_state()
        pos = state["objects"][bowl]["pos"]
        eef = state["eef_pos"]
        if (
            pos[2] - lift_start[2] > 0.055
            and hypot(pos[0] - eef[0], pos[1] - eef[1]) < 0.095
        ):
            offset = [pos[i] - eef[i] for i in range(3)]
            held = True
            break
        grip("open", 6)

    if not held:
        return {"status": "failed", "reason": "Rim grasp did not lift bowl"}

    state = sdk.get_state()
    target = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    carry_z = max(eef[2], target[2] + 0.13 - offset[2])
    move([eef[0], eef[1], carry_z], yaw, "close", 20)
    if not move(
        [target[0] - offset[0], target[1] - offset[1], carry_z],
        yaw, "close", 48, 0.008
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    measured = [pos[i] - eef[i] for i in range(3)]
    if max([abs(measured[i] - offset[i]) for i in range(3)]) > 0.035:
        return {"status": "failed", "reason": "Bowl slipped during transport"}
    offset = measured
    target = state["objects"][plate]["pos"]

    move(
        [target[0] - offset[0], target[1] - offset[1],
         target[2] + 0.045 - offset[2]],
        yaw, "close", 32, 0.006
    )
    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if hypot(pos[0] - target[0], pos[1] - target[1]) > 0.025:
        eef = state["eef_pos"]
        move(
            [eef[0] + target[0] - pos[0],
             eef[1] + target[1] - pos[1], eef[2]],
            yaw, "close", 18, 0.006
        )

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if (
        hypot(pos[0] - target[0], pos[1] - target[1]) > 0.035
        or pos[2] - target[2] > 0.085
    ):
        return {"status": "failed", "reason": "Unsafe release pose"}

    if not grip("open", 14):
        return {"status": "failed", "reason": "Step budget exhausted"}
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.13], yaw, "open", 25)
    grip("open", 10)

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if (
        hypot(pos[0] - target[0], pos[1] - target[1]) < 0.045
        and -0.015 < pos[2] - target[2] < 0.07
        and state["eef_pos"][2] - pos[2] > 0.075
    ):
        return {"status": "done", "object": bowl, "target": plate}
    return {"status": "failed", "reason": "Final placement verification failed"}
