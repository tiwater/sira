def policy_move(sdk, pos, yaw, gripper, limit=55, tol=0.01):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0 or limit <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=gripper,
        max_steps=min(limit, remaining), tol=tol,
    )
    return result["reached"]


def policy_gripper(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def approach_move(sdk, pos, yaw, grip, limit, tol=0.01):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - 190
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def placement_move(sdk, pos, yaw, limit, reserve, tol):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - reserve
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, "close", min(limit, available), tol)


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

    cabinet = cabinets[0]
    reference = fixtures[cabinet]["pos"]
    for suffix in ["_top_region", "_top_side"]:
        if cabinet + suffix in sites:
            reference = sites[cabinet + suffix]

    bowl = bowls[0]
    best_distance = float("inf")
    for name in bowls:
        pos = objects[name]["pos"]
        distance = sum((pos[i] - reference[i]) ** 2 for i in range(3))
        if distance < best_distance:
            best_distance = distance
            bowl = name
    plate = plates[0]
    initial = list(objects[bowl]["pos"])

    bottom_offset = 0.03
    if cabinet + "_top_region" in sites:
        measured = initial[2] - sites[cabinet + "_top_region"][2]
        if 0.015 <= measured <= 0.055:
            bottom_offset = measured

    obstacle_z = max(initial[2], objects[plate]["pos"][2])
    for name in objects:
        obstacle_z = max(obstacle_z, objects[name]["pos"][2])
    for name in fixtures:
        obstacle_z = max(obstacle_z, fixtures[name]["pos"][2])
    for name in sites:
        obstacle_z = max(obstacle_z, sites[name][2])

    # Preserve the verified upstream grasp and helper behavior.
    held = False
    yaw = -pi / 2.0
    for attempt in range(2):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 235:
            break

        radius = 0.04
        z_offset = 0.02
        yaw = -pi / 2.0
        if attempt == 1:
            yaw = 0.0

        policy_gripper(sdk, "open", 8)
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        clearance_z = max(eef[2], obstacle_z + 0.16)
        approach_move(
            sdk, [eef[0], eef[1], clearance_z],
            yaw, "open", 28, 0.015,
        )

        pos = list(sdk.get_state()["objects"][bowl]["pos"])
        approach_move(
            sdk, [pos[0], pos[1] - radius, clearance_z],
            yaw, "open", 42, 0.012,
        )

        pos = list(sdk.get_state()["objects"][bowl]["pos"])
        approach_move(
            sdk, [pos[0], pos[1] - radius, pos[2] + 0.065],
            yaw, "open", 23, 0.01,
        )
        for correction in range(2):
            state = sdk.get_state()
            pos = list(state["objects"][bowl]["pos"])
            contact = [pos[0], pos[1] - radius, pos[2] + z_offset]
            approach_move(sdk, contact, yaw, "open", 26, 0.006)
            state = sdk.get_state()
            pos = state["objects"][bowl]["pos"]
            eef = state["eef_pos"]
            lateral_error = hypot(eef[0] - pos[0], eef[1] - (pos[1] - radius))
            height_error = abs(eef[2] - (pos[2] + z_offset))
            if lateral_error <= 0.014 and height_error <= 0.018:
                break

        if lateral_error > 0.025 or height_error > 0.03:
            continue

        before = sdk.get_state()
        bowl_before = list(before["objects"][bowl]["pos"])
        policy_gripper(sdk, "close", 18)
        closed = sdk.get_state()
        eef_before = list(closed["eef_pos"])
        policy_move(
            sdk,
            [eef_before[0], eef_before[1], eef_before[2] + 0.075],
            yaw, "close", 28, 0.008,
        )
        after = sdk.get_state()
        rise = after["objects"][bowl]["pos"][2] - bowl_before[2]
        eef_rise = after["eef_pos"][2] - eef_before[2]
        if (
            rise >= 0.03
            and after["gripper_width"] < 0.05
            and abs(rise - eef_rise) < 0.035
        ):
            held = True
            break

        if rise > 0.01:
            policy_move(sdk, eef_before, yaw, "close", 22, 0.008)
        policy_gripper(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    transit_z = max(eef[2], obstacle_z + 0.16 - offset[2])

    reached = placement_move(
        sdk, [eef[0], eef[1], transit_z], yaw, 30, 125, 0.01
    )
    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    if not reached and bowl_pos[2] - bottom_offset < obstacle_z + 0.04:
        eef = state["eef_pos"]
        placement_move(
            sdk, [eef[0], eef[1], transit_z], yaw, 18, 125, 0.012
        )
        state = sdk.get_state()
        bowl_pos = state["objects"][bowl]["pos"]
        if bowl_pos[2] - bottom_offset < obstacle_z + 0.04:
            return {"status": "failed", "reason": "Insufficient cabinet clearance"}

    # Refresh grasp compensation after lifting; judge object alignment directly.
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    placement_move(
        sdk,
        [plate_pos[0] - offset[0], plate_pos[1] - offset[1], transit_z],
        yaw, 55, 100, 0.008,
    )

    for correction in range(2):
        state = sdk.get_state()
        bowl_pos = state["objects"][bowl]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        current_offset = [bowl_pos[i] - eef[i] for i in range(3)]
        if sum((current_offset[i] - offset[i]) ** 2 for i in range(3)) > 0.0016:
            return {"status": "failed", "reason": "Bowl slipped during transport"}
        horizontal_error = hypot(
            bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
        )
        if horizontal_error <= 0.018:
            break
        available = state["max_steps"] - state["steps_used"] - 100
        if available <= 0:
            break
        placement_move(
            sdk,
            [
                plate_pos[0] - current_offset[0],
                plate_pos[1] - current_offset[1],
                eef[2],
            ],
            yaw, 18, 100, 0.008,
        )

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    if hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) > 0.035:
        return {"status": "failed", "reason": "Could not align over plate"}

    eef = state["eef_pos"]
    current_offset = [bowl_pos[i] - eef[i] for i in range(3)]
    placement_move(
        sdk,
        [
            plate_pos[0] - current_offset[0],
            plate_pos[1] - current_offset[1],
            plate_pos[2] + bottom_offset + 0.055 - current_offset[2],
        ],
        yaw, 30, 70, 0.008,
    )

    # Recompute the held-object offset for each short seating correction.
    for correction in range(3):
        state = sdk.get_state()
        bowl_pos = state["objects"][bowl]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        current_offset = [bowl_pos[i] - eef[i] for i in range(3)]
        horizontal_error = hypot(
            bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
        )
        seating_error = bowl_pos[2] - plate_pos[2] - bottom_offset
        if correction > 0 and horizontal_error <= 0.02 and abs(seating_error) <= 0.018:
            break
        if state["max_steps"] - state["steps_used"] <= 44:
            break

        desired_height = plate_pos[2] + bottom_offset + 0.004
        if horizontal_error > 0.025:
            desired_height = max(
                bowl_pos[2], plate_pos[2] + bottom_offset + 0.04
            )
        placement_move(
            sdk,
            [
                plate_pos[0] - current_offset[0],
                plate_pos[1] - current_offset[1],
                desired_height - current_offset[2],
            ],
            yaw, 30 if correction == 0 else 16, 44, 0.005,
        )

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    horizontal_error = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1])
    seating_error = bowl_pos[2] - plate_pos[2] - bottom_offset
    if horizontal_error > 0.02 or abs(seating_error) > 0.018:
        return {"status": "failed", "reason": "Bowl not seated over plate"}

    if not policy_gripper(sdk, "open", 12):
        return {"status": "failed", "reason": "No steps remaining to release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    remaining = state["max_steps"] - state["steps_used"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.10],
        yaw, "open", min(20, max(0, remaining - 12)),
    )

    state = sdk.get_state()
    resting = list(state["objects"][bowl]["pos"])
    remaining = state["max_steps"] - state["steps_used"]
    if remaining < 8:
        return {"status": "failed", "reason": "Insufficient settling verification"}
    sdk.step_raw([0, 0, 0, 0, 0, 0, -1], steps=min(12, remaining))

    state = sdk.get_state()
    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    horizontal_error = hypot(final_bowl[0] - final_plate[0], final_bowl[1] - final_plate[1])
    vertical_gap = final_bowl[2] - final_plate[2]
    drift = sqrt(sum((final_bowl[i] - resting[i]) ** 2 for i in range(3)))
    placed = horizontal_error < 0.035 and 0.005 < vertical_gap < 0.075 and drift < 0.008
    return {
        "status": "done" if placed else "failed",
        "object": bowl,
        "horizontal_error_m": horizontal_error,
        "vertical_gap_m": vertical_gap,
        "settling_drift_m": drift,
    }
