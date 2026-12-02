def policy_move(sdk, pos, yaw, grip, limit=45, tol=0.008):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos,
        yaw=yaw,
        gripper=grip,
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
    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    ramekins = [name for name in objects if "ramekin" in name.lower()]
    plates = [name for name in objects if "plate" in name.lower()]
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    best_score = 1000000.0
    bowl_name = bowls[0]
    ramekin_name = ramekins[0]
    for candidate in bowls:
        bowl = objects[candidate]["pos"]
        for support in ramekins:
            ramekin = objects[support]["pos"]
            distance = hypot(bowl[0] - ramekin[0], bowl[1] - ramekin[1])
            height = bowl[2] - ramekin[2]
            score = distance + 0.3 * abs(height - 0.035)
            if height < 0.005:
                score += 0.2
            if score < best_score:
                best_score = score
                bowl_name = candidate
                ramekin_name = support

    plate_name = plates[0]
    bowl = objects[bowl_name]["pos"]
    ramekin = objects[ramekin_name]["pos"]
    if hypot(bowl[0] - ramekin[0], bowl[1] - ramekin[1]) > 0.12:
        return {"status": "failed", "reason": "No bowl identified on ramekin"}

    yaw = state["eef_yaw"]
    grasped = False

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 175:
            break

        bowl = list(state["objects"][bowl_name]["pos"])
        plate = state["objects"][plate_name]["pos"]
        clearance = max(bowl[2], plate[2]) + 0.16

        if not policy_move(
            sdk,
            [state["eef_pos"][0], state["eef_pos"][1], clearance],
            yaw,
            None,
            35,
        ):
            continue

        policy_grip(sdk, "open", 8)
        if not policy_move(sdk, [bowl[0], bowl[1], clearance], yaw, -1, 40):
            continue

        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        grasp_z = bowl[2] + 0.012 - 0.009 * attempt
        if not policy_move(sdk, [bowl[0], bowl[1], grasp_z], yaw, -1, 40, 0.005):
            continue

        policy_grip(sdk, "close", 14)
        before = sdk.get_state()
        before_bowl = list(before["objects"][bowl_name]["pos"])
        eef = before["eef_pos"]
        policy_move(sdk, [eef[0], eef[1], eef[2] + 0.11], yaw, 1, 35)

        lifted = sdk.get_state()
        lifted_bowl = lifted["objects"][bowl_name]["pos"]
        eef_rise = lifted["eef_pos"][2] - before["eef_pos"][2]
        bowl_rise = lifted_bowl[2] - before_bowl[2]
        if (
            bowl_rise > 0.045
            and abs(bowl_rise - eef_rise) < 0.035
            and hypot(
                lifted_bowl[0] - lifted["eef_pos"][0],
                lifted_bowl[1] - lifted["eef_pos"][1],
            ) < 0.085
        ):
            grasped = True
            break

    if not grasped:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(bowl[2], plate[2] + 0.15) - offset[2]

    if not policy_move(sdk, [eef[0], eef[1], carry_z], yaw, 1, 25):
        return {"status": "failed", "reason": "Could not reach carry clearance"}

    if not policy_move(
        sdk,
        [plate[0] - offset[0], plate[1] - offset[1], carry_z],
        yaw,
        1,
        55,
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    if abs((bowl[2] - eef[2]) - offset[2]) > 0.04:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    target = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        plate[2] + 0.027 - offset[2],
    ]
    if not policy_move(sdk, target, yaw, 1, 45, 0.006):
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        if (
            hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035
            or abs(bowl[2] - plate[2] - 0.027) > 0.025
        ):
            return {"status": "failed", "reason": "Placement pose not reached"}

    if not policy_grip(sdk, "open", 15):
        return {"status": "failed", "reason": "No steps remaining for release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, -1, 30)
    policy_grip(sdk, "open", 12)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and -0.005 < bowl[2] - plate[2] < 0.065
        and state["eef_pos"][2] - bowl[2] > 0.06
    )
    return {
        "status": "done" if placed else "failed",
        "object": bowl_name,
        "target": plate_name,
        "reason": "Placement verified" if placed else "Placement verification failed",
    }
