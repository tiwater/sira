def policy_move(sdk, pos, yaw, gripper, limit=45, tol=0.01):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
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


def policy_gripper(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    plates = []
    ramekins = []
    bowls = []

    for name in objects:
        if "plate" in name:
            plates.append(name)
        if "ramekin" in name:
            ramekins.append(name)
        if "black_bowl" in name:
            bowls.append(name)

    if not plates or not ramekins or not bowls:
        return {"status": "failed", "reason": "Required objects unavailable"}

    plate_name = plates[0]
    plate = objects[plate_name]["pos"]
    ramekin = objects[ramekins[0]]["pos"]
    vx = ramekin[0] - plate[0]
    vy = ramekin[1] - plate[1]
    length_squared = max(vx * vx + vy * vy, 0.000001)
    region = None
    for name in state["sites"]:
        if "between_plate_ramekin" in name:
            region = state["sites"][name]
            break

    target_name = None
    best_score = 1000000.0
    for name in bowls:
        pos = objects[name]["pos"]
        t = ((pos[0] - plate[0]) * vx + (pos[1] - plate[1]) * vy) / length_squared
        clipped = max(0.0, min(1.0, t))
        px = plate[0] + clipped * vx
        py = plate[1] + clipped * vy
        score = (pos[0] - px) ** 2 + (pos[1] - py) ** 2
        score += 0.12 * length_squared * (t - 0.5) ** 2
        if t <= 0.0 or t >= 1.0:
            score += length_squared
        if region is not None:
            score += 0.25 * (
                (pos[0] - region[0]) ** 2 + (pos[1] - region[1]) ** 2
            )
        if score < best_score:
            best_score = score
            target_name = name

    grasped = False
    yaw = state["eef_yaw"]
    original_height = objects[target_name]["pos"][2]

    for attempt in range(3):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        if remaining < 155:
            break

        bowl = state["objects"][target_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        clearance = max(bowl[2], plate[2]) + 0.16
        if attempt == 1:
            yaw += pi / 2.0
        grasp_height = bowl[2] + (0.025 if attempt != 2 else 0.012)

        eef = state["eef_pos"]
        if eef[2] < clearance - 0.02:
            policy_move(sdk, [eef[0], eef[1], clearance], yaw, -1, 30)
        policy_gripper(sdk, "open", 8)
        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance], yaw, -1, 45
        ):
            continue

        state = sdk.get_state()
        bowl = state["objects"][target_name]["pos"]
        if not policy_move(
            sdk, [bowl[0], bowl[1], grasp_height], yaw, -1, 40, 0.007
        ):
            continue

        before = sdk.get_state()["objects"][target_name]["pos"]
        policy_gripper(sdk, "close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, 1, 40
        )
        lifted = sdk.get_state()
        bowl_after = lifted["objects"][target_name]["pos"]
        eef_after = lifted["eef_pos"]
        if (
            bowl_after[2] - before[2] > 0.055
            and hypot(bowl_after[0] - eef_after[0],
                      bowl_after[1] - eef_after[1]) < 0.085
        ):
            grasped = True
            break

    if not grasped:
        return {"status": "failed", "reason": "Could not verify a lifted bowl"}

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    travel_height = max(eef[2], plate[2] + 0.17 - offset[2])
    destination = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        travel_height,
    ]
    if not policy_move(sdk, destination, yaw, 1, 55, 0.009):
        return {"status": "failed", "reason": "Could not reach above plate"}

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < original_height + 0.045:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    offset = [bowl[i] - eef[i] for i in range(3)]
    placement = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        plate[2] + 0.025 - offset[2],
    ]
    if not policy_move(sdk, placement, yaw, 1, 45, 0.008):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    policy_gripper(sdk, "open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, -1, 30)
    policy_gripper(sdk, "open", 12)

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    supported_height = plate[2] - 0.025 < bowl[2] < plate[2] + 0.065
    if centered and supported_height:
        return {"status": "done", "object": target_name}
    return {"status": "failed", "reason": "Final bowl pose is outside plate"}
