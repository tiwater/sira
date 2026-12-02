def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, grip, limit=45, tol=0.008):
        budget = min(limit, remaining())
        if budget < 1:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip, max_steps=budget, tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        budget = min(steps, remaining())
        if budget > 0:
            return sdk.set_gripper(action, steps=budget)
        return {"gripper_width": 0.0, "grasped_hint": False}

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    boxes = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not boxes or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    pairs = []
    for bowl_name in bowls:
        for box_name in boxes:
            bowl_pos = objects[bowl_name]["pos"]
            box_pos = objects[box_name]["pos"]
            score = hypot(
                bowl_pos[0] - box_pos[0], bowl_pos[1] - box_pos[1]
            ) + 0.25 * abs(bowl_pos[2] - box_pos[2])
            pairs.append((score, bowl_name, box_name))
    pairs = sorted(pairs)
    target = pairs[0][1]
    plate = plates[0]
    yaw = state["eef_yaw"]
    held = False

    for height_offset in [0.025, 0.012, 0.040]:
        if remaining() < 180:
            break

        grip("open", 10)
        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        plate_pos = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        travel_z = max(eef[2], bowl_pos[2] + 0.16, plate_pos[2] + 0.18)

        if not move([eef[0], eef[1], travel_z], yaw, "open", 30):
            continue
        if not move(
            [bowl_pos[0], bowl_pos[1], travel_z], yaw, "open", 45
        ):
            continue

        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        if not move(
            [bowl_pos[0], bowl_pos[1], bowl_pos[2] + height_offset],
            yaw, "open", 40, 0.005
        ):
            continue

        grip("close", 16)
        state = sdk.get_state()
        before = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        move([eef[0], eef[1], eef[2] + 0.12], yaw, "close", 35)

        state = sdk.get_state()
        after = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        held = (
            after[2] - before[2] > 0.055
            and hypot(after[0] - eef[0], after[1] - eef[1]) < 0.075
        )
        if held:
            break

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    carry_z = max(eef[2], plate_pos[2] + 0.16 - offset[2])

    if not move([eef[0], eef[1], carry_z], yaw, "close", 25):
        return {"status": "failed", "reason": "Could not reach carry height"}

    if not move(
        [plate_pos[0] - offset[0], plate_pos[1] - offset[1], carry_z],
        yaw, "close", 50
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    if bowl_pos[2] < plate_pos[2] + 0.06:
        return {"status": "failed", "reason": "Bowl lost during transport"}

    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    placement = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        plate_pos[2] + 0.022 - offset[2]
    ]
    if remaining() < 45:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    if not move(placement, yaw, "close", 40, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    grip("open", 14)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, "open", 25)
    grip("open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) < 0.045
    settled = -0.015 < bowl_pos[2] - plate_pos[2] < 0.065
    released = state["gripper_width"] > 0.04
    return {
        "status": "done" if centered and settled and released else "failed",
        "target": target,
        "reason": "Placement verified" if centered and settled and released
                  else "Placement verification failed"
    }
