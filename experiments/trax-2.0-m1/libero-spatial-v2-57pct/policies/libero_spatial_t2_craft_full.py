def policy_move(sdk, pos, yaw, gripper, limit=55, tol=0.01):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos,
        yaw=yaw,
        gripper=gripper,
        max_steps=min(limit, remaining),
        tol=tol,
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def approach_move(sdk, pos, yaw, grip, limit, tol):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - 150
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    sites = state["sites"]
    if "table_top" in sites:
        center = sites["table_top"]
    else:
        positions = [objects[name]["pos"] for name in objects]
        center = [
            sum(pos[0] for pos in positions) / len(positions),
            sum(pos[1] for pos in positions) / len(positions),
        ]

    bowl = bowls[0]
    best_distance = float("inf")
    for name in bowls:
        pos = objects[name]["pos"]
        distance = hypot(pos[0] - center[0], pos[1] - center[1])
        if distance < best_distance:
            best_distance = distance
            bowl = name

    plate = plates[0]
    best_distance = float("inf")
    for name in plates:
        pos = objects[name]["pos"]
        source = objects[bowl]["pos"]
        distance = hypot(pos[0] - source[0], pos[1] - source[1])
        if distance < best_distance:
            best_distance = distance
            plate = name

    held = False
    offset = [0.0, 0.0, 0.0]
    attempted_angles = []
    yaw = state["eef_yaw"]

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 210:
            break

        source = list(state["objects"][bowl]["pos"])
        target = state["objects"][plate]["pos"]
        neighbors = []
        for name in state["objects"]:
            if name != bowl:
                neighbors.append(state["objects"][name]["pos"])
        for name in state["fixtures"]:
            neighbors.append(state["fixtures"][name]["pos"])

        # The SDK exposes positions, not collision extents. Maximize the
        # minimum world-space distance to every other object and fixture.
        best_clearance = -1.0
        angle = 0.0
        for index in range(144):
            candidate = 2.0 * pi * index / 144
            distinct = True
            for previous in attempted_angles:
                separation = abs(
                    atan2(sin(candidate - previous), cos(candidate - previous))
                )
                if separation < pi / 6:
                    distinct = False
            if distinct:
                grasp_x = source[0] + 0.04 * cos(candidate)
                grasp_y = source[1] + 0.04 * sin(candidate)
                clearance_score = float("inf")
                for neighbor in neighbors:
                    clearance_score = min(
                        clearance_score,
                        hypot(grasp_x - neighbor[0], grasp_y - neighbor[1]),
                    )
                if clearance_score > best_clearance:
                    best_clearance = clearance_score
                    angle = candidate

        attempted_angles.append(angle)
        # Probe-supported rim pinch: radius 0.04 m, Z offset 0.02 m,
        # jaws perpendicular to the world radial direction.
        yaw = atan2(sin(angle + pi / 2), cos(angle + pi / 2))
        clearance = max(source[2], target[2]) + 0.18

        if not approach_move(
            sdk,
            [state["eef_pos"][0], state["eef_pos"][1], clearance],
            state["eef_yaw"],
            "open",
            35,
            0.01,
        ):
            continue
        if not policy_grip(sdk, "open", 8):
            break

        source = list(sdk.get_state()["objects"][bowl]["pos"])
        grasp_x = source[0] + 0.04 * cos(angle)
        grasp_y = source[1] + 0.04 * sin(angle)
        if not approach_move(
            sdk, [grasp_x, grasp_y, clearance], yaw, "open", 40, 0.008
        ):
            continue

        source = list(sdk.get_state()["objects"][bowl]["pos"])
        grasp_x = source[0] + 0.04 * cos(angle)
        grasp_y = source[1] + 0.04 * sin(angle)
        if not approach_move(
            sdk,
            [grasp_x, grasp_y, source[2] + 0.02],
            yaw,
            "open",
            40,
            0.004,
        ):
            continue

        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 185:
            break
        if not policy_grip(sdk, "close", 16):
            break

        before_lift = sdk.get_state()
        lift_start = list(before_lift["objects"][bowl]["pos"])
        eef = before_lift["eef_pos"]
        approach_move(
            sdk,
            [eef[0], eef[1], eef[2] + 0.09],
            yaw,
            "close",
            40,
            0.006,
        )
        lifted = sdk.get_state()
        bowl_pos = lifted["objects"][bowl]["pos"]
        eef = lifted["eef_pos"]
        if (
            bowl_pos[2] - lift_start[2] >= 0.03
            and lifted["gripper_width"] < 0.05
            and hypot(bowl_pos[0] - eef[0], bowl_pos[1] - eef[1]) < 0.08
        ):
            offset = [bowl_pos[i] - eef[i] for i in range(3)]
            held = True
            break

        # Release an unverified pinch before attempting another radial angle.
        policy_grip(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    target = state["objects"][plate]["pos"]
    carry_height = max(
        state["eef_pos"][2],
        target[2] + 0.16 - offset[2],
    )
    destination = [
        target[0] - offset[0],
        target[1] - offset[1],
        carry_height,
    ]
    if not policy_move(sdk, destination, yaw, "close", 60, 0.008):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    if abs((bowl_pos[2] - eef[2]) - offset[2]) > 0.04:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    target = state["objects"][plate]["pos"]
    placement = [
        target[0] - offset[0],
        target[1] - offset[1],
        target[2] + 0.025 - offset[2],
    ]
    if not policy_move(sdk, placement, yaw, "close", 50, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    if not policy_grip(sdk, "open", 18):
        return {"status": "failed", "reason": "Step budget exhausted"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk,
        [eef[0], eef[1], eef[2] + 0.13],
        yaw,
        "open",
        35,
    )
    policy_grip(sdk, "open", 12)

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    aligned = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) < 0.045
    supported_height = -0.015 < bowl_pos[2] - plate_pos[2] < 0.07
    released = state["eef_pos"][2] - bowl_pos[2] > 0.075

    if aligned and supported_height and released:
        return {"status": "done", "object": bowl, "target": plate}
    return {"status": "failed", "reason": "Final placement verification failed"}
