def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return min(450, state["max_steps"]) - state["steps_used"]

    def move(pos, yaw, grip, limit=45, tol=0.008):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(limit, budget), tol=tol
        )
        return result["reached"]

    def gripper(action, steps=12):
        budget = remaining()
        if budget <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, budget))
        return True

    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = [
        name for name in objects
        if "black" in name and "bowl" in name
    ]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not plates:
        return {"status": "failed", "reason": "Missing bowl or plate"}

    stove_sites = [
        name for name in sites
        if "stove" in name and "burner" in name
    ]
    if not stove_sites:
        stove_sites = [
            name for name in sites
            if "stove" in name and "cook_region" in name
        ]
    if not stove_sites:
        stove_sites = [
            name for name in sites if "stove" in name
        ]
    anchors = [sites[name] for name in stove_sites]
    if not anchors:
        anchors = [
            state["fixtures"][name]["pos"]
            for name in state["fixtures"]
            if "stove" in name
        ]
    if not anchors:
        return {"status": "failed", "reason": "Missing stove reference"}

    def stove_distance(name):
        pos = objects[name]["pos"]
        return min(
            (pos[0] - anchor[0]) ** 2
            + (pos[1] - anchor[1]) ** 2
            + (pos[2] - anchor[2]) ** 2
            for anchor in anchors
        )

    bowl = sorted(bowls, key=stove_distance)[0]
    plate = sorted(plates)[0]
    initial_pos = list(objects[bowl]["pos"])
    grasped = False
    grasp_yaw = state["eef_yaw"]

    for attempt in range(3):
        if remaining() < 165:
            break

        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        grasp_yaw = state["objects"][bowl]["yaw"] + attempt * pi / 2
        approach_z = max(state["eef_pos"][2], pos[2] + 0.15)

        if not move(
            [state["eef_pos"][0], state["eef_pos"][1], approach_z],
            grasp_yaw, -1, 25
        ):
            continue
        gripper("open", 8)
        if not move([pos[0], pos[1], approach_z], grasp_yaw, -1, 40):
            continue

        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        grasp_height = pos[2] + (0.012 if attempt != 1 else 0.002)
        if not move(
            [pos[0], pos[1], grasp_height],
            grasp_yaw, -1, 40, 0.006
        ):
            continue

        gripper("close", 16)
        state = sdk.get_state()
        before = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        move(
            [eef[0], eef[1], eef[2] + 0.11],
            grasp_yaw, 1, 35
        )
        state = sdk.get_state()
        after = state["objects"][bowl]["pos"]
        if (
            after[2] - before[2] > 0.045
            and hypot(
                after[0] - state["eef_pos"][0],
                after[1] - state["eef_pos"][1]
            ) < 0.09
        ):
            grasped = True
            break
        gripper("open", 8)

    if not grasped:
        return {"status": "failed", "reason": "Bowl did not follow lift"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    target = state["objects"][plate]["pos"]

    clearance = max(
        eef[2],
        initial_pos[2] + 0.16 - offset[2],
        target[2] + 0.18 - offset[2]
    )
    if not move(
        [eef[0], eef[1], clearance], grasp_yaw, 1, 30
    ):
        return {"status": "failed", "reason": "Could not reach clearance"}

    if not move(
        [target[0] - offset[0], target[1] - offset[1], clearance],
        grasp_yaw, 1, 55
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    if bowl_pos[2] < target[2] + 0.07:
        return {"status": "failed", "reason": "Grasp lost during transport"}

    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    target = state["objects"][plate]["pos"]
    placement = [
        target[0] - offset[0],
        target[1] - offset[1],
        target[2] + 0.032 - offset[2]
    ]
    if not move(placement, grasp_yaw, 1, 45, 0.006):
        state = sdk.get_state()
        current = state["objects"][bowl]["pos"]
        if (
            hypot(current[0] - target[0], current[1] - target[1]) > 0.025
            or abs(current[2] - (target[2] + 0.032)) > 0.025
        ):
            return {"status": "failed", "reason": "Placement pose unreachable"}

    if not gripper("open", 15):
        return {"status": "failed", "reason": "No budget to release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], grasp_yaw, -1, 30)

    if remaining() > 0:
        sdk.step_raw(
            [0, 0, 0, 0, 0, 0, -1],
            steps=min(15, remaining())
        )

    state = sdk.get_state()
    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    centered = hypot(
        final_bowl[0] - final_plate[0],
        final_bowl[1] - final_plate[1]
    ) < 0.045
    supported_height = 0.005 < final_bowl[2] - final_plate[2] < 0.065

    return {
        "status": "done" if centered and supported_height else "failed",
        "bowl": bowl,
        "plate": plate,
        "steps_used": state["steps_used"]
    }
