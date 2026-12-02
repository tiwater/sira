def policy_move(sdk, pos, yaw, grip, steps=50, tol=0.012):
    state = sdk.get_state()
    remaining = min(state["max_steps"], 450) - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos,
        yaw=yaw,
        gripper=grip,
        max_steps=min(steps, remaining),
        tol=tol,
    )
    return result["reached"]


def policy_gripper(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = min(state["max_steps"], 450) - state["steps_used"]
    if remaining > 0:
        return sdk.set_gripper(action, steps=min(steps, remaining))
    return {"gripper_width": state["gripper_width"], "grasped_hint": False}


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    plates = [name for name in objects if "plate" in name]

    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects are missing"}

    target = bowls[0]
    best_distance = float("inf")
    for bowl in bowls:
        pos = objects[bowl]["pos"]
        for ramekin in ramekins:
            ref = objects[ramekin]["pos"]
            distance = hypot(pos[0] - ref[0], pos[1] - ref[1])
            if distance < best_distance:
                best_distance = distance
                target = bowl

    plate = plates[0]
    initial_bowl = list(objects[target]["pos"])
    initial_plate = list(objects[plate]["pos"])
    support_z = state["sites"].get("table_top", initial_bowl)[2]
    resting_offset = initial_bowl[2] - support_z
    grasped = False

    for attempt in range(3):
        state = sdk.get_state()
        remaining = min(state["max_steps"], 450) - state["steps_used"]
        if remaining < 165:
            break

        bowl_pos = list(state["objects"][target]["pos"])
        plate_pos = state["objects"][plate]["pos"]
        yaw = state["eef_yaw"] + (pi / 2 if attempt == 1 else 0.0)
        grasp_height = bowl_pos[2] + [0.025, 0.015, 0.04][attempt]
        travel_height = max(bowl_pos[2], plate_pos[2], support_z) + 0.19

        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], travel_height], yaw, "open", 35
        )
        policy_gripper(sdk, "open", 6)
        if not policy_move(
            sdk,
            [bowl_pos[0], bowl_pos[1], travel_height],
            yaw,
            "open",
            45,
        ):
            continue

        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        grasp_height = bowl_pos[2] + [0.025, 0.015, 0.04][attempt]
        if not policy_move(
            sdk,
            [bowl_pos[0], bowl_pos[1], grasp_height],
            yaw,
            "open",
            45,
            0.006,
        ):
            continue

        before_lift = list(sdk.get_state()["objects"][target]["pos"])
        policy_gripper(sdk, "close", 16)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk,
            [eef[0], eef[1], travel_height],
            yaw,
            "close",
            45,
        )
        state = sdk.get_state()
        lifted = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        if (
            lifted[2] - before_lift[2] > 0.055
            and hypot(lifted[0] - eef[0], lifted[1] - eef[1]) < 0.085
        ):
            grasped = True
            break

    if not grasped:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    travel_height = max(eef[2], plate_pos[2] + 0.18 - offset[2])
    destination = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        travel_height,
    ]
    if not policy_move(sdk, destination, yaw, "close", 60, 0.008):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    if bowl_pos[2] < before_lift[2] + 0.04:
        return {"status": "failed", "reason": "Bowl slipped during transfer"}

    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    release_bowl_z = plate_pos[2] + max(0.012, resting_offset + 0.012)
    destination = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        release_bowl_z - offset[2],
    ]
    if not policy_move(sdk, destination, yaw, "close", 50, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    policy_gripper(sdk, "open", 16)
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.13], yaw, "open", 35
    )
    policy_gripper(sdk, "open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) < 0.045
    supported = -0.015 < bowl_pos[2] - plate_pos[2] < 0.065
    if centered and supported:
        return {"status": "done", "object": target, "destination": plate}
    return {"status": "failed", "reason": "Final bowl placement was not verified"}
