def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, gripper, limit=35, tol=0.012, reserve=0):
        budget = remaining() - reserve
        if budget <= 0:
            return False
        sdk.move_to(
            list(pos), yaw=yaw, gripper=gripper,
            max_steps=min(limit, budget), tol=tol
        )
        actual = sdk.get_state()["eef_pos"]
        return sqrt(sum((actual[i] - pos[i]) ** 2 for i in range(3))) <= tol

    def grip(action, steps=12):
        if remaining() < steps:
            return False
        sdk.set_gripper(action, steps=steps)
        return True

    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted([
        name for name in objects if "black" in name and "bowl" in name
    ])
    plates = sorted([name for name in objects if "plate" in name])
    anchors = sorted([
        name for name in sites if "stove" in name and "burner" in name
    ])
    if not anchors:
        anchors = sorted([
            name for name in sites
            if "stove" in name and "cook_region" in name
        ])
    if not bowls or not plates or not anchors:
        return {"status": "failed", "reason": "Missing grounding evidence"}

    candidates = []
    for bowl_name in bowls:
        pos = objects[bowl_name]["pos"]
        for site_name in anchors:
            anchor = sites[site_name]
            horizontal = hypot(pos[0] - anchor[0], pos[1] - anchor[1])
            vertical = pos[2] - anchor[2]
            if horizontal < 0.10 and -0.025 < vertical < 0.10:
                candidates.append((
                    horizontal ** 2 + vertical ** 2, bowl_name, site_name
                ))
    if not candidates:
        return {"status": "failed", "reason": "No black bowl at stove surface"}

    selected = sorted(candidates)[0]
    bowl = selected[1]
    source_site = selected[2]
    plate_regions = sorted([
        name for name in sites
        if "plate" in name and "region" in name
        and "next_to" not in name and "between" not in name
    ])
    plate = plates[0]
    if plate_regions:
        matches = sorted([
            (
                sum(
                    (objects[name]["pos"][i] - sites[region][i]) ** 2
                    for i in range(3)
                ),
                name
            )
            for name in plates for region in plate_regions
        ])
        plate = matches[0][1]
    elif len(plates) > 1:
        return {"status": "failed", "reason": "Ambiguous destination plate"}

    initial = list(objects[bowl]["pos"])
    result = {
        "status": "failed",
        "bowl": bowl,
        "plate": plate,
        "source_site": source_site,
        "source_pos": list(initial),
        "source_site_pos": list(sites[source_site]),
        "target_pos": list(objects[plate]["pos"]),
        "grasp_attempts": []
    }
    grasped = False
    original_yaw = state["eef_yaw"]
    grasp_yaw = original_yaw

    for attempt in range(3):
        if remaining() < 185:
            break
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        grasp_yaw = original_yaw
        if attempt == 1:
            grasp_yaw = state["objects"][bowl]["yaw"]
        if attempt == 2:
            grasp_yaw = state["objects"][bowl]["yaw"] + pi / 2

        approach_z = max(eef[2], pos[2] + 0.15)
        grip("open", 8)
        if eef[2] < pos[2] + 0.11:
            if not move(
                [eef[0], eef[1], approach_z],
                state["eef_yaw"], -1, 25, 0.018, 150
            ):
                continue
        if not move(
            [pos[0], pos[1], approach_z],
            grasp_yaw, -1, 40, 0.014, 140
        ):
            continue

        pos = list(sdk.get_state()["objects"][bowl]["pos"])
        height = [0.045, 0.032, 0.060][attempt]
        if not move(
            [pos[0], pos[1], pos[2] + height],
            grasp_yaw, -1, 35, 0.008, 120
        ):
            continue

        state = sdk.get_state()
        before = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        if hypot(eef[0] - before[0], eef[1] - before[1]) > 0.02:
            continue

        grip("close", 16)
        state = sdk.get_state()
        closed_width = state["gripper_width"]
        eef = list(state["eef_pos"])
        move(
            [eef[0], eef[1], eef[2] + 0.09],
            grasp_yaw, 1, 30, 0.012, 100
        )
        state = sdk.get_state()
        after = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        lift = after[2] - before[2]
        result["grasp_attempts"].append({
            "height_offset": height,
            "yaw": grasp_yaw,
            "closed_width": closed_width,
            "lift": lift
        })
        if (
            lift > 0.045
            and hypot(after[0] - eef[0], after[1] - eef[1]) < 0.07
        ):
            grasped = True
            break
        grip("open", 8)

    if not grasped:
        result["reason"] = "Grounded bowl did not follow verification lift"
        result["steps_used"] = sdk.get_state()["steps_used"]
        return result

    state = sdk.get_state()
    pos = list(state["objects"][bowl]["pos"])
    eef = list(state["eef_pos"])
    offset = [pos[i] - eef[i] for i in range(3)]
    target = list(state["objects"][plate]["pos"])
    clearance = max(
        eef[2], initial[2] + 0.14 - offset[2],
        target[2] + 0.14 - offset[2]
    )
    if not move(
        [eef[0], eef[1], clearance],
        grasp_yaw, 1, 25, 0.018, 75
    ):
        result["reason"] = "Lift clearance unreachable"
        return result

    target = list(sdk.get_state()["objects"][plate]["pos"])
    if not move(
        [target[0] - offset[0], target[1] - offset[1], clearance],
        grasp_yaw, 1, 55, 0.012, 55
    ):
        result["reason"] = "Transport target unreachable"
        return result

    for height in [0.065, 0.025]:
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        target = list(state["objects"][plate]["pos"])
        current_offset = [pos[i] - eef[i] for i in range(3)]
        if sqrt(sum(
            (current_offset[i] - offset[i]) ** 2 for i in range(3)
        )) > 0.045:
            result["reason"] = "Grasp lost during transport"
            return result
        if not move(
            [
                eef[0] + target[0] - pos[0],
                eef[1] + target[1] - pos[1],
                eef[2] + target[2] + height - pos[2]
            ],
            grasp_yaw, 1, 30, 0.009, 30
        ):
            state = sdk.get_state()
            pos = state["objects"][bowl]["pos"]
            target = state["objects"][plate]["pos"]
            if (
                hypot(pos[0] - target[0], pos[1] - target[1]) > 0.025
                or pos[2] - target[2] > 0.055
            ):
                result["reason"] = "Placement pose unreachable"
                return result

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if (
        hypot(pos[0] - target[0], pos[1] - target[1]) > 0.025
        or not -0.005 < pos[2] - target[2] < 0.06
    ):
        result["reason"] = "Invalid release pose"
        return result
    if not grip("open", 12):
        result["reason"] = "No release budget"
        return result

    state = sdk.get_state()
    eef = list(state["eef_pos"])
    move(
        [eef[0], eef[1], eef[2] + 0.12],
        grasp_yaw, -1, 22, 0.018, 6
    )
    if remaining() > 0:
        sdk.step_raw(
            [0, 0, 0, 0, 0, 0, -1], steps=min(10, remaining())
        )

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    centered = hypot(pos[0] - target[0], pos[1] - target[1]) < 0.04
    supported = -0.005 < pos[2] - target[2] < 0.065
    result["status"] = "done" if centered and supported else "failed"
    if result["status"] == "failed":
        result["reason"] = "Final bowl pose outside plate support region"
    result["final_bowl_pos"] = list(pos)
    result["final_plate_pos"] = list(target)
    result["steps_used"] = state["steps_used"]
    return result
