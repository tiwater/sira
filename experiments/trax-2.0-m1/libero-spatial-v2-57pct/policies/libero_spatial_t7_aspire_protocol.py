def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, grip, steps=30, tol=0.009):
        budget = remaining()
        if budget > 0:
            sdk.move_to(
                pos, yaw=yaw, gripper=grip,
                max_steps=min(steps, budget), tol=tol
            )
        return sdk.get_state()

    def actuate(action, steps=10):
        budget = remaining()
        if budget > 0:
            sdk.set_gripper(action, steps=min(steps, budget))
        return sdk.get_state()

    state = sdk.get_state()
    objects = state["objects"]
    bowls = sorted([
        name for name in objects
        if "black" in name and "bowl" in name
    ])
    plates = sorted([name for name in objects if "plate" in name])
    anchors = [
        state["sites"][name] for name in state["sites"]
        if "stove" in name and
        ("burner" in name or "cook" in name)
    ]
    if not anchors:
        anchors = [
            state["fixtures"][name]["pos"]
            for name in state["fixtures"] if "stove" in name
        ]
    if not anchors:
        anchors = [
            state["sites"][name] for name in state["sites"]
            if "stove" in name
        ]
    if not bowls or not plates or not anchors:
        return {"status": "failed", "reason": "Missing task entities"}

    bowl = bowls[0]
    best = None
    for name in bowls:
        pos = objects[name]["pos"]
        for anchor in anchors:
            distance = sum((pos[i] - anchor[i]) ** 2 for i in range(3))
            if best is None or distance < best:
                best = distance
                bowl = name

    plate = plates[0]
    source = list(objects[bowl]["pos"])
    yaw = state["eef_yaw"]
    safe_z = max(
        state["eef_pos"][2],
        source[2] + 0.15,
        objects[plate]["pos"][2] + 0.16
    )
    held = False
    offset = [0.0, 0.0, 0.0]

    # Small incidental lifts indicate contact, not a secure grasp.
    # Engage the rim lower, and test both possible jaw-axis conventions.
    for attempt in range(3):
        if remaining() < 145:
            break

        state = actuate("open", 6)
        eef = state["eef_pos"]
        move([eef[0], eef[1], safe_z], yaw, -1, 20)

        state = sdk.get_state()
        pos = state["objects"][bowl]["pos"]
        if attempt == 1:
            radial = [cos(yaw), sin(yaw)]
        else:
            side = 1 if attempt == 0 else -1
            radial = [-side * sin(yaw), side * cos(yaw)]

        radius = 0.055
        x = pos[0] + radius * radial[0]
        y = pos[1] + radius * radial[1]
        state = move([x, y, safe_z], yaw, -1, 28)
        if hypot(state["eef_pos"][0] - x, state["eef_pos"][1] - y) > 0.02:
            continue

        pos = state["objects"][bowl]["pos"]
        x = pos[0] + radius * radial[0]
        y = pos[1] + radius * radial[1]
        grasp_z = pos[2] - (0.008 if attempt < 2 else 0.018)
        state = move([x, y, grasp_z], yaw, -1, 30, 0.006)
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - x, eef[1] - y) > 0.018
            or abs(eef[2] - grasp_z) > 0.02
        ):
            continue

        before = list(state["objects"][bowl]["pos"])
        state = actuate("close", 12)
        eef = list(state["eef_pos"])
        state = move(
            [eef[0], eef[1], eef[2] + 0.075],
            yaw, 1, 22, 0.008
        )
        pos = state["objects"][bowl]["pos"]
        if pos[2] - before[2] < 0.04:
            continue

        relative = [
            pos[i] - state["eef_pos"][i] for i in range(3)
        ]
        eef = state["eef_pos"]
        state = move(
            [eef[0], eef[1], max(safe_z, eef[2] + 0.04)],
            yaw, 1, 20
        )
        pos = state["objects"][bowl]["pos"]
        offset = [
            pos[i] - state["eef_pos"][i] for i in range(3)
        ]
        drift = sqrt(sum(
            (offset[i] - relative[i]) ** 2 for i in range(3)
        ))
        if pos[2] - before[2] > 0.065 and drift < 0.025:
            held = True
            break

    if not held:
        actuate("open", 6)
        return {"status": "failed", "reason": "No verified grasp"}

    if remaining() < 70:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    target = state["objects"][plate]["pos"]
    transit_z = max(
        eef[2],
        source[2] + 0.12 - offset[2],
        target[2] + 0.14 - offset[2]
    )
    move([eef[0], eef[1], transit_z], yaw, 1, 15)
    state = move(
        [target[0] - offset[0], target[1] - offset[1], transit_z],
        yaw, 1, min(45, max(1, remaining() - 50)), 0.008
    )

    for correction in range(2):
        pos = state["objects"][bowl]["pos"]
        eef = state["eef_pos"]
        target = state["objects"][plate]["pos"]
        current_offset = [pos[i] - eef[i] for i in range(3)]
        if sqrt(sum(
            (current_offset[i] - offset[i]) ** 2 for i in range(3)
        )) > 0.035:
            return {"status": "failed", "reason": "Grasp slipped"}
        if hypot(pos[0] - target[0], pos[1] - target[1]) < 0.012:
            break
        if remaining() < 60:
            break
        state = move(
            [
                eef[0] + target[0] - pos[0],
                eef[1] + target[1] - pos[1],
                eef[2]
            ],
            yaw, 1, min(18, remaining() - 45), 0.006
        )

    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    if (
        hypot(pos[0] - target[0], pos[1] - target[1]) > 0.025
        or remaining() < 35
    ):
        return {"status": "failed", "reason": "Placement alignment incomplete"}

    offset = [pos[i] - eef[i] for i in range(3)]
    state = move(
        [
            target[0] - offset[0],
            target[1] - offset[1],
            target[2] + 0.028 - offset[2]
        ],
        yaw, 1, min(32, remaining() - 23), 0.006
    )
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if (
        hypot(pos[0] - target[0], pos[1] - target[1]) > 0.03
        or pos[2] - target[2] > 0.065
    ):
        return {"status": "failed", "reason": "Placement descent incomplete"}

    state = actuate("open", 8)
    eef = state["eef_pos"]
    move(
        [eef[0], eef[1], eef[2] + 0.09],
        yaw, -1, min(15, max(1, remaining() - 6))
    )
    if remaining() > 0:
        sdk.step_raw(
            [0, 0, 0, 0, 0, 0, -1],
            steps=min(10, remaining())
        )

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    success = (
        hypot(pos[0] - target[0], pos[1] - target[1]) < 0.035
        and 0.0 < pos[2] - target[2] < 0.065
    )
    return {
        "status": "done" if success else "failed",
        "bowl": bowl,
        "plate": plate,
        "steps_used": state["steps_used"]
    }
