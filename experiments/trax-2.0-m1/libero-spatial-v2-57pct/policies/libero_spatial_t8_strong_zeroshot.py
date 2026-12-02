def policy_move(sdk, pos, yaw, gripper, limit=45, tol=0.008):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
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
    plates = [name for name in objects if "plate" in name.lower()]
    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    if not plates or not bowls:
        return {"status": "failed", "reason": "Required objects unavailable"}

    plate = plates[0]
    plate_pos = objects[plate]["pos"]
    regions = [
        name for name in state["sites"]
        if "next_to_plate" in name.lower()
    ]
    reference = state["sites"][regions[0]] if regions else plate_pos
    bowl = min(
        bowls,
        key=lambda name: (
            (objects[name]["pos"][0] - reference[0]) ** 2
            + (objects[name]["pos"][1] - reference[1]) ** 2
        ),
    )

    held = False
    yaw = state["eef_yaw"]

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 155:
            break

        bowl_pos = list(state["objects"][bowl]["pos"])
        plate_pos = state["objects"][plate]["pos"]
        starting_z = bowl_pos[2]
        yaw = state["objects"][bowl]["yaw"] + attempt * pi / 2
        grasp_height = [0.025, 0.012, 0.038][attempt]
        offset = 0.0 if attempt < 2 else 0.025
        grasp_x = bowl_pos[0] + offset * cos(yaw)
        grasp_y = bowl_pos[1] + offset * sin(yaw)
        clearance = max(bowl_pos[2], plate_pos[2]) + 0.17

        if not policy_move(
            sdk,
            [state["eef_pos"][0], state["eef_pos"][1], clearance],
            yaw,
            "open",
            30,
        ):
            continue

        if not policy_move(
            sdk, [grasp_x, grasp_y, clearance], yaw, "open", 40
        ):
            continue

        state = sdk.get_state()
        bowl_pos = list(state["objects"][bowl]["pos"])
        grasp_x = bowl_pos[0] + offset * cos(yaw)
        grasp_y = bowl_pos[1] + offset * sin(yaw)
        starting_z = bowl_pos[2]

        if not policy_move(
            sdk,
            [grasp_x, grasp_y, bowl_pos[2] + grasp_height],
            yaw,
            "open",
            40,
            0.006,
        ):
            continue

        policy_grip(sdk, "close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk,
            [eef[0], eef[1], eef[2] + 0.12],
            yaw,
            "close",
            35,
        )
        state = sdk.get_state()
        lifted = state["objects"][bowl]["pos"]
        if lifted[2] - starting_z > 0.055:
            held = True
            break
        policy_grip(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Bowl did not lift"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    grasp_offset = [eef[i] - bowl_pos[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    transit_z = max(eef[2], plate_pos[2] + grasp_offset[2] + 0.14)

    if not policy_move(
        sdk,
        [eef[0], eef[1], transit_z],
        yaw,
        "close",
        25,
    ):
        return {"status": "failed", "reason": "Could not reach clearance"}

    if not policy_move(
        sdk,
        [
            plate_pos[0] + grasp_offset[0],
            plate_pos[1] + grasp_offset[1],
            transit_z,
        ],
        yaw,
        "close",
        50,
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    plate_pos = state["objects"][plate]["pos"]
    if bowl_pos[2] < starting_z + 0.045:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    grasp_offset = [eef[i] - bowl_pos[i] for i in range(3)]
    release_pos = [
        plate_pos[0] + grasp_offset[0],
        plate_pos[1] + grasp_offset[1],
        plate_pos[2] + 0.025 + grasp_offset[2],
    ]
    if not policy_move(
        sdk, release_pos, yaw, "close", 45, 0.006
    ):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    if not policy_grip(sdk, "open", 15):
        return {"status": "failed", "reason": "Step budget exhausted"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, "open", 30
    )
    policy_grip(sdk, "open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(
        bowl_pos[0] - plate_pos[0],
        bowl_pos[1] - plate_pos[1],
    ) < 0.045
    settled = -0.015 <= bowl_pos[2] - plate_pos[2] <= 0.065
    if centered and settled:
        return {"status": "done", "object": bowl, "target": plate}
    return {
        "status": "failed",
        "reason": "Final bowl pose is not on the plate",
        "object": bowl,
    }
