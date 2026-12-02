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

    bowl = min(
        bowls,
        key=lambda name: (
            (objects[name]["pos"][0] - center[0]) ** 2
            + (objects[name]["pos"][1] - center[1]) ** 2
        ),
    )
    plate = min(
        plates,
        key=lambda name: (
            (objects[name]["pos"][0] - objects[bowl]["pos"][0]) ** 2
            + (objects[name]["pos"][1] - objects[bowl]["pos"][1]) ** 2
        ),
    )

    yaw = state["eef_yaw"]
    held = False
    offset = [0.0, 0.0, 0.0]

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 145:
            break

        source = list(state["objects"][bowl]["pos"])
        target = state["objects"][plate]["pos"]
        clearance = max(source[2], target[2]) + 0.18

        if not policy_move(
            sdk,
            [state["eef_pos"][0], state["eef_pos"][1], clearance],
            yaw,
            "open",
            40,
        ):
            continue

        policy_grip(sdk, "open", 8)
        if not policy_move(
            sdk, [source[0], source[1], clearance], yaw, "open", 45
        ):
            continue

        source = list(sdk.get_state()["objects"][bowl]["pos"])
        grasp_height = source[2] + [0.025, 0.01, 0.04][attempt]
        if not policy_move(
            sdk,
            [source[0], source[1], grasp_height],
            yaw,
            "open",
            45,
            0.006,
        ):
            continue

        policy_grip(sdk, "close", 16)
        before_lift = sdk.get_state()
        lift_start = list(before_lift["objects"][bowl]["pos"])
        eef = before_lift["eef_pos"]
        policy_move(
            sdk,
            [eef[0], eef[1], clearance],
            yaw,
            "close",
            50,
            0.008,
        )

        lifted = sdk.get_state()
        bowl_pos = lifted["objects"][bowl]["pos"]
        eef = lifted["eef_pos"]
        if (
            bowl_pos[2] - lift_start[2] > 0.045
            and hypot(bowl_pos[0] - eef[0], bowl_pos[1] - eef[1]) < 0.08
        ):
            offset = [bowl_pos[i] - eef[i] for i in range(3)]
            held = True
            break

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
