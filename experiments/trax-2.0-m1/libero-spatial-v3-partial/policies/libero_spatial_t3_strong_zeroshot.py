def policy_move(sdk, position, yaw, gripper, limit=45, tolerance=0.012):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        position,
        yaw=yaw,
        gripper=gripper,
        max_steps=min(limit, remaining),
        tol=tolerance,
    )
    return result["reached"]


def policy_gripper(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = []
    boxes = []
    plates = []

    for name in objects:
        if "black_bowl" in name:
            bowls.append(name)
        if "cookies" in name or "cookie_box" in name:
            boxes.append(name)
        if "plate" in name:
            plates.append(name)

    if not bowls or not boxes or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    bowl_name = bowls[0]
    best_score = 1000000.0
    for candidate in bowls:
        bowl = objects[candidate]["pos"]
        for box_name in boxes:
            box = objects[box_name]["pos"]
            score = (
                (bowl[0] - box[0]) ** 2
                + (bowl[1] - box[1]) ** 2
                + 0.2 * (bowl[2] - box[2]) ** 2
            )
            if bowl[2] < box[2] - 0.025:
                score += 1.0
            if score < best_score:
                best_score = score
                bowl_name = candidate

    plate_name = plates[0]
    grasped = False
    yaw = state["eef_yaw"]

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 155:
            break

        bowl = list(state["objects"][bowl_name]["pos"])
        plate = state["objects"][plate_name]["pos"]
        yaw = state["objects"][bowl_name]["yaw"] + attempt * pi / 2.0
        clearance = max(bowl[2] + 0.16, plate[2] + 0.18)
        eef = state["eef_pos"]

        policy_gripper(sdk, "open", 8)
        if not policy_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            yaw, "open", 30
        ):
            continue

        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance], yaw, "open", 40
        ):
            continue

        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        grasp_height = bowl[2] + [0.025, 0.01, 0.04][attempt]

        if not policy_move(
            sdk, [bowl[0], bowl[1], grasp_height],
            yaw, "open", 35, 0.006
        ):
            continue

        policy_gripper(sdk, "close", 15)
        before = sdk.get_state()
        original_height = before["objects"][bowl_name]["pos"][2]
        eef = before["eef_pos"]

        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.11],
            yaw, "close", 35, 0.008
        )
        lifted = sdk.get_state()
        lifted_bowl = lifted["objects"][bowl_name]["pos"]
        lifted_eef = lifted["eef_pos"]

        if (
            lifted_bowl[2] - original_height > 0.055
            and hypot(
                lifted_bowl[0] - lifted_eef[0],
                lifted_bowl[1] - lifted_eef[1],
            ) < 0.085
        ):
            grasped = True
            break

    if not grasped:
        return {"status": "failed", "reason": "Bowl did not follow the gripper"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    transit_height = max(bowl[2], plate[2] + 0.15)
    target = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        transit_height - offset[2],
    ]

    if not policy_move(sdk, target, yaw, "close", 50, 0.008):
        return {"status": "failed", "reason": "Could not reach above the plate"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    if abs((bowl[2] - eef[2]) - offset[2]) > 0.045:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    plate = state["objects"][plate_name]["pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    target = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        plate[2] + 0.035 - offset[2],
    ]
    if not policy_move(sdk, target, yaw, "close", 40, 0.006):
        return {"status": "failed", "reason": "Could not lower the bowl"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    target = [
        eef[0] + plate[0] - bowl[0],
        eef[1] + plate[1] - bowl[1],
        eef[2] + plate[2] + 0.015 - bowl[2],
    ]
    policy_move(sdk, target, yaw, "close", 20, 0.006)

    if not policy_gripper(sdk, "open", 15):
        return {"status": "failed", "reason": "No time remaining to release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 25
    )
    policy_gripper(sdk, "open", 10)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    supported_height = -0.015 < bowl[2] - plate[2] < 0.065

    if centered and supported_height:
        return {"status": "done", "object": bowl_name, "target": plate_name}
    return {"status": "failed", "reason": "Final bowl pose is outside the plate"}
