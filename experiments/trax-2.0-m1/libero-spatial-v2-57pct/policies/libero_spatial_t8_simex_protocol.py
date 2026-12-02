def policy_move(sdk, target, yaw, gripper, limit=45, tol=0.008):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.move_to(
        target, yaw=yaw, gripper=gripper,
        max_steps=min(limit, remaining), tol=tol
    )
    pos = sdk.get_state()["eef_pos"]
    error = 0.0
    for i in range(3):
        error += (pos[i] - target[i]) ** 2
    return sqrt(error) <= max(tol, 0.015)


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def closest_object(objects, names, reference):
    selected = names[0]
    best_distance = hypot(
        objects[selected]["pos"][0] - reference[0],
        objects[selected]["pos"][1] - reference[1]
    )
    for name in names:
        pos = objects[name]["pos"]
        distance = hypot(pos[0] - reference[0], pos[1] - reference[1])
        if distance < best_distance:
            selected = name
            best_distance = distance
    return selected


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    plates = []
    bowls = []
    for name in sorted(list(objects)):
        if "plate" in name.lower():
            plates.append(name)
        if "black" in name.lower() and "bowl" in name.lower():
            bowls.append(name)
    if not plates or not bowls:
        return {"status": "failed", "reason": "Required objects unavailable"}

    reference = objects[plates[0]]["pos"]
    if "main_table_plate_region" in sites:
        reference = sites["main_table_plate_region"]
    plate = closest_object(objects, plates, reference)

    reference = objects[plate]["pos"]
    if "main_table_next_to_plate_region" in sites:
        reference = sites["main_table_next_to_plate_region"]
    else:
        for name in sorted(list(sites)):
            if "next_to_plate" in name.lower():
                reference = sites[name]
                break
    bowl = closest_object(objects, bowls, reference)

    yaw = state["eef_yaw"]
    held = False
    starting_z = objects[bowl]["pos"][2]

    for attempt in range(2):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 175:
            break

        bowl_pos = list(state["objects"][bowl]["pos"])
        plate_pos = state["objects"][plate]["pos"]
        eef = list(state["eef_pos"])
        clearance = max(bowl_pos[2], plate_pos[2]) + 0.14

        policy_grip(sdk, "open", 6)
        if eef[2] < clearance - 0.015:
            policy_move(
                sdk, [eef[0], eef[1], clearance],
                yaw, "open", 40, 0.012
            )
        state = sdk.get_state()
        bowl_pos = list(state["objects"][bowl]["pos"])
        if not policy_move(
            sdk, [bowl_pos[0], bowl_pos[1], clearance],
            yaw, "open", 55, 0.010
        ):
            return {
                "status": "failed",
                "reason": "Could not align above bowl",
                "object": bowl,
                "target": plate
            }

        policy_move(
            sdk, [bowl_pos[0], bowl_pos[1], bowl_pos[2] + 0.065],
            yaw, "open", 25, 0.010
        )
        state = sdk.get_state()
        bowl_pos = list(state["objects"][bowl]["pos"])
        starting_z = bowl_pos[2]
        grasp_height = 0.022 if attempt == 0 else 0.010
        grasp_target = [
            bowl_pos[0], bowl_pos[1], bowl_pos[2] + grasp_height
        ]
        policy_move(sdk, grasp_target, yaw, "open", 25, 0.006)

        state = sdk.get_state()
        eef = state["eef_pos"]
        bowl_pos = state["objects"][bowl]["pos"]
        if hypot(eef[0] - bowl_pos[0], eef[1] - bowl_pos[1]) > 0.018:
            policy_move(
                sdk, [bowl_pos[0], bowl_pos[1], eef[2]],
                yaw, "open", 15, 0.008
            )

        policy_grip(sdk, "close", 18)
        state = sdk.get_state()
        eef = list(state["eef_pos"])
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.045],
            yaw, "close", 25, 0.006
        )
        state = sdk.get_state()
        if state["objects"][bowl]["pos"][2] - starting_z > 0.022:
            eef = list(state["eef_pos"])
            policy_move(
                sdk, [eef[0], eef[1], max(clearance, eef[2] + 0.075)],
                yaw, "close", 30, 0.010
            )
            state = sdk.get_state()
            if state["objects"][bowl]["pos"][2] - starting_z > 0.060:
                held = True
                break

        policy_grip(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Bowl did not lift", "object": bowl}

    state = sdk.get_state()
    eef = list(state["eef_pos"])
    bowl_pos = list(state["objects"][bowl]["pos"])
    plate_pos = list(state["objects"][plate]["pos"])
    offset = [
        eef[0] - bowl_pos[0],
        eef[1] - bowl_pos[1],
        eef[2] - bowl_pos[2]
    ]
    transit_z = max(eef[2], plate_pos[2] + offset[2] + 0.13)

    policy_move(
        sdk, [eef[0], eef[1], transit_z],
        yaw, "close", 20, 0.010
    )
    policy_move(
        sdk,
        [plate_pos[0] + offset[0], plate_pos[1] + offset[1], transit_z],
        yaw, "close", 45, 0.008
    )

    for correction in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 55:
            break
        eef = list(state["eef_pos"])
        bowl_pos = list(state["objects"][bowl]["pos"])
        plate_pos = list(state["objects"][plate]["pos"])
        error_x = plate_pos[0] - bowl_pos[0]
        error_y = plate_pos[1] - bowl_pos[1]
        if bowl_pos[2] < starting_z + 0.045:
            return {"status": "failed", "reason": "Bowl slipped during transport"}
        if hypot(error_x, error_y) <= 0.009:
            break
        policy_move(
            sdk, [eef[0] + error_x, eef[1] + error_y, eef[2]],
            yaw, "close", 18, 0.005
        )

    for height in [0.075, 0.040, 0.025]:
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 40:
            break
        eef = list(state["eef_pos"])
        bowl_pos = list(state["objects"][bowl]["pos"])
        plate_pos = list(state["objects"][plate]["pos"])
        error_x = plate_pos[0] - bowl_pos[0]
        error_y = plate_pos[1] - bowl_pos[1]
        if hypot(error_x, error_y) > 0.035:
            return {"status": "failed", "reason": "Bowl is not centered over plate"}
        target = [
            eef[0] + error_x,
            eef[1] + error_y,
            eef[2] + plate_pos[2] + height - bowl_pos[2]
        ]
        policy_move(sdk, target, yaw, "close", 22, 0.005)

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    if (
        hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) > 0.025
        or bowl_pos[2] - plate_pos[2] > 0.060
        or bowl_pos[2] - plate_pos[2] < -0.015
    ):
        return {"status": "failed", "reason": "Release pose not reached"}

    if not policy_grip(sdk, "open", 12):
        return {"status": "failed", "reason": "Step budget exhausted"}

    state = sdk.get_state()
    eef = list(state["eef_pos"])
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 25, 0.012
    )
    policy_grip(sdk, "open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) < 0.035
    settled = -0.015 <= bowl_pos[2] - plate_pos[2] <= 0.055
    if centered and settled:
        return {"status": "done", "object": bowl, "target": plate}
    return {
        "status": "failed",
        "reason": "Final bowl pose is not on the plate",
        "object": bowl,
        "target": plate,
        "bowl_pos": list(bowl_pos),
        "plate_pos": list(plate_pos)
    }
