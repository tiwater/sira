def policy_move(sdk, pos, yaw, grip, limit=35, tol=0.008):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    eef = sdk.get_state()["eef_pos"]
    return hypot(eef[0] - pos[0], eef[1] - pos[1]) < 0.018 and abs(eef[2] - pos[2]) < 0.020


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining < steps:
        return False
    sdk.set_gripper(action, steps=steps)
    return True


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted([name for name in objects if "black_bowl" in name])
    ramekins = sorted([name for name in objects if "ramekin" in name])
    plates = sorted([name for name in objects if "plate" in name])
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    selection_site = ""
    if "main_table_next_to_ramekin_region" in sites:
        selection_site = "main_table_next_to_ramekin_region"
    else:
        matches = sorted([
            name for name in sites
            if name.endswith("next_to_ramekin_region")
        ])
        if len(matches) == 1:
            selection_site = matches[0]

    if selection_site:
        reference = sites[selection_site]
    elif len(ramekins) == 1:
        reference = objects[ramekins[0]]["pos"]
    else:
        return {"status": "failed", "reason": "Ambiguous ramekin reference"}

    candidates = sorted([
        (
            hypot(
                objects[name]["pos"][0] - reference[0],
                objects[name]["pos"][1] - reference[1]
            ),
            name
        )
        for name in bowls
    ])
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.025:
        return {"status": "failed", "reason": "Ambiguous bowl grounding"}
    target = candidates[0][1]

    plate_site = ""
    if "main_table_plate_region" in sites:
        plate_site = "main_table_plate_region"
        reference = sites[plate_site]
        ranked_plates = sorted([
            (
                hypot(
                    objects[name]["pos"][0] - reference[0],
                    objects[name]["pos"][1] - reference[1]
                ),
                name
            )
            for name in plates
        ])
        plate_name = ranked_plates[0][1]
    elif len(plates) == 1:
        plate_name = plates[0]
    else:
        return {"status": "failed", "reason": "Ambiguous plate grounding"}

    grounding = {
        "target": target,
        "plate": plate_name,
        "selection_site": selection_site,
        "plate_site": plate_site,
        "initial_bowl_pos": list(objects[target]["pos"]),
        "initial_plate_pos": list(objects[plate_name]["pos"]),
        "selection_distance": candidates[0][0]
    }

    grasped = False
    grasp_heights = [0.030, 0.015, 0.045]
    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 170:
            break

        bowl = list(state["objects"][target]["pos"])
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        clearance = max(bowl[2], plate[2]) + 0.18
        yaw = state["objects"][target]["yaw"] + (attempt % 2) * pi / 2

        policy_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            yaw, "open", 25
        )
        policy_grip(sdk, "open", 8)
        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance],
            yaw, "open", 35
        ):
            continue

        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        policy_move(
            sdk, [bowl[0], bowl[1], bowl[2] + 0.080],
            yaw, "open", 22, 0.006
        )
        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        original_z = bowl[2]
        grasp_pos = [bowl[0], bowl[1], bowl[2] + grasp_heights[attempt]]
        if not policy_move(sdk, grasp_pos, yaw, "open", 25, 0.005):
            continue

        policy_grip(sdk, "close", 16)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.085],
            yaw, "close", 25, 0.006
        )
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        if (
            bowl[2] > original_z + 0.045
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.060
            and state["gripper_width"] > 0.010
        ):
            grasped = True
            break

    if not grasped:
        grounding["status"] = "failed"
        grounding["reason"] = "Selected bowl did not follow the gripper"
        return grounding

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - bowl[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.15 + offset[2])
    policy_move(sdk, [eef[0], eef[1], carry_z], yaw, "close", 22)
    policy_move(
        sdk, [plate[0] + offset[0], plate[1] + offset[1], carry_z],
        yaw, "close", 45
    )

    for height in [0.070, 0.035, 0.020]:
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 50:
            break
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        if bowl[2] < original_z + 0.025 and height == 0.070:
            grounding["status"] = "failed"
            grounding["reason"] = "Bowl lost during transport"
            return grounding
        error_x = plate[0] - bowl[0]
        error_y = plate[1] - bowl[1]
        if hypot(error_x, error_y) > 0.020:
            policy_move(
                sdk, [eef[0] + error_x, eef[1] + error_y, eef[2]],
                yaw, "close", 20, 0.005
            )
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025:
            break
        policy_move(
            sdk,
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                plate[2] + height + offset[2]
            ],
            yaw, "close", 22, 0.005
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.030
        or bowl[2] > plate[2] + 0.065
        or bowl[2] < plate[2] - 0.025
    ):
        grounding["status"] = "failed"
        grounding["reason"] = "Release pose not verified"
        return grounding

    if not policy_grip(sdk, "open", 12):
        grounding["status"] = "failed"
        grounding["reason"] = "Insufficient release budget"
        return grounding
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.13],
        yaw, "open", 25
    )
    policy_grip(sdk, "open", 8)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.040
        and plate[2] - 0.025 < bowl[2] < plate[2] + 0.065
        and state["gripper_width"] > 0.040
        and state["eef_pos"][2] - bowl[2] > 0.100
    )
    grounding["status"] = "done" if placed else "failed"
    grounding["placement_verified"] = placed
    grounding["final_bowl_pos"] = list(bowl)
    grounding["final_plate_pos"] = list(plate)
    return grounding
