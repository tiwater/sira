def policy_move(sdk, pos, yaw, gripper, limit=55, tol=0.01):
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
    sites = state["sites"]
    fixtures = state["fixtures"]

    bowls = [
        name for name in objects
        if "black_bowl" in name
    ]
    plates = [name for name in objects if "plate" in name]
    cabinets = [name for name in fixtures if "wooden_cabinet" in name]

    if not bowls or not plates or not cabinets:
        return {"status": "failed", "reason": "Required entities unavailable"}

    cabinet = cabinets[0]
    reference = fixtures[cabinet]["pos"]
    for suffix in ["_top_region", "_top_side"]:
        if cabinet + suffix in sites:
            reference = sites[cabinet + suffix]

    bowl = min(
        bowls,
        key=lambda name: (
            (objects[name]["pos"][0] - reference[0]) ** 2
            + (objects[name]["pos"][1] - reference[1]) ** 2
            + 0.5 * (objects[name]["pos"][2] - reference[2]) ** 2
        ),
    )
    plate = plates[0]
    initial = list(objects[bowl]["pos"])

    bottom_offset = 0.03
    support_name = cabinet + "_top_region"
    if support_name in sites:
        measured = initial[2] - sites[support_name][2]
        if 0.015 <= measured <= 0.055:
            bottom_offset = measured

    yaw = state["eef_yaw"]
    held = False

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 150:
            break

        pos = list(state["objects"][bowl]["pos"])
        grasp_yaw = yaw + (pi / 2 if attempt == 1 else 0.0)
        height_offset = [0.015, 0.0, 0.03][attempt]
        clearance = max(state["eef_pos"][2], pos[2] + 0.14)

        if not policy_move(
            sdk,
            [state["eef_pos"][0], state["eef_pos"][1], clearance],
            grasp_yaw,
            "open",
            35,
        ):
            continue

        if not policy_move(
            sdk, [pos[0], pos[1], clearance],
            grasp_yaw, "open", 50,
        ):
            continue

        pos = list(sdk.get_state()["objects"][bowl]["pos"])
        if not policy_move(
            sdk, [pos[0], pos[1], pos[2] + height_offset],
            grasp_yaw, "open", 40, 0.006,
        ):
            continue

        policy_gripper(sdk, "close", 15)
        before = sdk.get_state()
        bowl_before = list(before["objects"][bowl]["pos"])
        eef_before = list(before["eef_pos"])

        policy_move(
            sdk,
            [eef_before[0], eef_before[1], eef_before[2] + 0.12],
            grasp_yaw,
            "close",
            40,
            0.008,
        )

        after = sdk.get_state()
        bowl_after = after["objects"][bowl]["pos"]
        rise = bowl_after[2] - bowl_before[2]
        eef_rise = after["eef_pos"][2] - eef_before[2]
        if rise > 0.055 and abs(rise - eef_rise) < 0.04:
            held = True
            yaw = grasp_yaw
            break
        policy_gripper(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    transit_z = max(
        eef[2],
        initial[2] + 0.15 - offset[2],
        plate_pos[2] + 0.15 - offset[2],
    )

    if not policy_move(
        sdk, [eef[0], eef[1], transit_z], yaw, "close", 35
    ):
        return {"status": "failed", "reason": "Could not clear cabinet"}

    if not policy_move(
        sdk,
        [
            plate_pos[0] - offset[0],
            plate_pos[1] - offset[1],
            transit_z,
        ],
        yaw,
        "close",
        60,
        0.008,
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    current_offset = [bowl_pos[i] - eef[i] for i in range(3)]
    if sum((current_offset[i] - offset[i]) ** 2 for i in range(3)) > 0.0025:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    plate_pos = state["objects"][plate]["pos"]
    target = [
        plate_pos[0] - current_offset[0],
        plate_pos[1] - current_offset[1],
        plate_pos[2] + bottom_offset + 0.012 - current_offset[2],
    ]
    if not policy_move(sdk, target, yaw, "close", 55, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    if not policy_gripper(sdk, "open", 15):
        return {"status": "failed", "reason": "No steps remaining to release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 30,
    )

    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining > 0:
        sdk.step_raw([0, 0, 0, 0, 0, 0, -1], steps=min(15, remaining))

    state = sdk.get_state()
    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    horizontal_error = hypot(
        final_bowl[0] - final_plate[0],
        final_bowl[1] - final_plate[1],
    )
    vertical_gap = final_bowl[2] - final_plate[2]
    placed = horizontal_error < 0.045 and 0.005 < vertical_gap < 0.075
    return {
        "status": "done" if placed else "failed",
        "object": bowl,
        "horizontal_error_m": horizontal_error,
        "vertical_gap_m": vertical_gap,
    }
