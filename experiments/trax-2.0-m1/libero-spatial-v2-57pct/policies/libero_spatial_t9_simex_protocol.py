def policy_move(sdk, pos, yaw, gripper, limit=40, tol=0.008):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=gripper,
        max_steps=min(limit, remaining), tol=tol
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
    fixtures = state["fixtures"]
    sites = state["sites"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    cabinets = [name for name in fixtures if "wooden_cabinet" in name]
    if not bowls or not plates or not cabinets:
        return {"status": "failed", "reason": "Required entities unavailable"}

    bowl = bowls[0]
    cabinet = cabinets[0]
    best_score = 1000000.0
    for cabinet_name in cabinets:
        reference = fixtures[cabinet_name]["pos"]
        if cabinet_name + "_top_side" in sites:
            reference = sites[cabinet_name + "_top_side"]
        elif cabinet_name + "_top_region" in sites:
            reference = sites[cabinet_name + "_top_region"]
        for bowl_name in bowls:
            pos = objects[bowl_name]["pos"]
            score = sum((pos[i] - reference[i]) ** 2 for i in range(3))
            if score < best_score:
                best_score = score
                bowl = bowl_name
                cabinet = cabinet_name

    plate = plates[0]
    if "main_table_plate_region" in sites:
        reference = sites["main_table_plate_region"]
        best_plate_score = 1000000.0
        for plate_name in plates:
            pos = objects[plate_name]["pos"]
            score = sum((pos[i] - reference[i]) ** 2 for i in range(3))
            if score < best_plate_score:
                best_plate_score = score
                plate = plate_name

    initial = list(objects[bowl]["pos"])
    bottom_offset = 0.035
    if cabinet + "_top_region" in sites:
        measured = initial[2] - sites[cabinet + "_top_region"][2]
        if 0.015 <= measured <= 0.055:
            bottom_offset = measured

    base_yaw = state["eef_yaw"]
    yaw = base_yaw
    held = False

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 205:
            break
        pos = list(state["objects"][bowl]["pos"])
        yaw = base_yaw + (pi / 2 if attempt == 1 else 0.0)
        grasp_offset = [-0.018, -0.026, -0.006][attempt]
        clearance = max(state["eef_pos"][2], pos[2] + 0.11)

        if not policy_move(
            sdk, [state["eef_pos"][0], state["eef_pos"][1], clearance],
            yaw, "open", 30
        ):
            continue
        policy_gripper(sdk, "open", 8)
        if not policy_move(
            sdk, [pos[0], pos[1], clearance],
            yaw, "open", 40, 0.006
        ):
            continue

        pos = list(sdk.get_state()["objects"][bowl]["pos"])
        if not policy_move(
            sdk, [pos[0], pos[1], pos[2] + 0.045],
            yaw, "open", 25, 0.005
        ):
            continue

        pos = list(sdk.get_state()["objects"][bowl]["pos"])
        target = [pos[0], pos[1], pos[2] + grasp_offset]
        policy_move(sdk, target, yaw, "open", 30, 0.004)
        state = sdk.get_state()
        eef = state["eef_pos"]
        pos = state["objects"][bowl]["pos"]
        if (
            hypot(eef[0] - pos[0], eef[1] - pos[1]) > 0.014
            or abs(eef[2] - target[2]) > 0.018
        ):
            continue

        bowl_before = list(pos)
        eef_before = list(eef)
        policy_gripper(sdk, "close", 20)
        policy_move(
            sdk, [eef_before[0], eef_before[1], eef_before[2] + 0.045],
            yaw, "close", 22, 0.005
        )
        state = sdk.get_state()
        rise = state["objects"][bowl]["pos"][2] - bowl_before[2]
        eef_rise = state["eef_pos"][2] - eef_before[2]
        if rise > 0.018 and abs(rise - eef_rise) < 0.025:
            eef = list(state["eef_pos"])
            policy_move(
                sdk, [eef[0], eef[1], eef_before[2] + 0.14],
                yaw, "close", 30, 0.007
            )
            state = sdk.get_state()
            rise = state["objects"][bowl]["pos"][2] - bowl_before[2]
            eef_rise = state["eef_pos"][2] - eef_before[2]
            if rise > 0.085 and abs(rise - eef_rise) < 0.03:
                held = True
                break
        policy_gripper(sdk, "open", 10)

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    grasp_offset = [bowl_pos[i] - eef[i] for i in range(3)]
    transit_height = max(initial[2] + 0.12, plate_pos[2] + 0.15)
    transit_z = max(eef[2], transit_height - grasp_offset[2])

    policy_move(
        sdk, [eef[0], eef[1], transit_z],
        yaw, "close", 30, 0.008
    )
    state = sdk.get_state()
    if state["objects"][bowl]["pos"][2] < initial[2] + 0.075:
        return {"status": "failed", "reason": "Insufficient cabinet clearance"}

    for waypoint in range(3):
        state = sdk.get_state()
        eef = state["eef_pos"]
        bowl_pos = state["objects"][bowl]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        offset = [bowl_pos[i] - eef[i] for i in range(3)]
        if sum((offset[i] - grasp_offset[i]) ** 2 for i in range(3)) > 0.0016:
            return {"status": "failed", "reason": "Bowl slipped during transport"}
        fraction = 1.0 / (3 - waypoint)
        target = [
            eef[0] + fraction * (plate_pos[0] - bowl_pos[0]),
            eef[1] + fraction * (plate_pos[1] - bowl_pos[1]),
            transit_z
        ]
        policy_move(sdk, target, yaw, "close", 25, 0.007)

    for stage in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 35:
            return {"status": "failed", "reason": "Insufficient placement budget"}
        eef = state["eef_pos"]
        bowl_pos = state["objects"][bowl]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        offset = [bowl_pos[i] - eef[i] for i in range(3)]
        if sum((offset[i] - grasp_offset[i]) ** 2 for i in range(3)) > 0.0016:
            return {"status": "failed", "reason": "Bowl slipped before placement"}
        clearance = [0.065, 0.025, 0.006][stage]
        target = [
            plate_pos[0] - offset[0],
            plate_pos[1] - offset[1],
            plate_pos[2] + bottom_offset + clearance - offset[2]
        ]
        policy_move(sdk, target, yaw, "close", 30, 0.004)

        state = sdk.get_state()
        bowl_pos = state["objects"][bowl]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        lateral = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1])
        if lateral > 0.012:
            eef = state["eef_pos"]
            policy_move(
                sdk,
                [
                    eef[0] + plate_pos[0] - bowl_pos[0],
                    eef[1] + plate_pos[1] - bowl_pos[1],
                    eef[2]
                ],
                yaw, "close", 15, 0.004
            )

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    lateral = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1])
    gap = bowl_pos[2] - plate_pos[2]
    if lateral > 0.02 or gap > bottom_offset + 0.025 or gap < 0.005:
        return {"status": "failed", "reason": "Release pose not verified"}

    if not policy_gripper(sdk, "open", 14):
        return {"status": "failed", "reason": "No steps remaining to release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.10],
        yaw, "open", 22, 0.01
    )
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining > 0:
        sdk.step_raw([0, 0, 0, 0, 0, 0, -1], steps=min(15, remaining))

    state = sdk.get_state()
    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    horizontal_error = hypot(
        final_bowl[0] - final_plate[0], final_bowl[1] - final_plate[1]
    )
    vertical_gap = final_bowl[2] - final_plate[2]
    placed = horizontal_error < 0.035 and 0.005 < vertical_gap < 0.075
    return {
        "status": "done" if placed else "failed",
        "object": bowl,
        "cabinet": cabinet,
        "plate": plate,
        "horizontal_error_m": horizontal_error,
        "vertical_gap_m": vertical_gap
    }
