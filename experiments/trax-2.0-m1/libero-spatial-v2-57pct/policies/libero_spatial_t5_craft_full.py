def policy_move(sdk, pos, yaw, grip, limit=45, tol=0.008):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0 or limit <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol,
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining < steps:
        return False
    sdk.set_gripper(action, steps=steps)
    return True


def approach_move(sdk, pos, yaw, grip, limit, reserve, tol=0.012):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - reserve
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def free_space_angle(state, bowl_name, attempted):
    bowl = state["objects"][bowl_name]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != bowl_name:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site in state["sites"]:
            if site.startswith(name):
                obstacles.append(state["sites"][site])

    best_angle = None
    best_score = -1000000.0
    for index in range(180):
        angle = 2.0 * pi * index / 180.0
        separated = True
        for previous in attempted:
            difference = abs(atan2(sin(angle - previous), cos(angle - previous)))
            if difference < pi / 6.0:
                separated = False
        if not separated:
            continue

        x = bowl[0] + 0.04 * cos(angle)
        y = bowl[1] + 0.04 * sin(angle)
        z = bowl[2] + 0.02
        clearance = 1000000.0
        # The SDK exposes positions, not collision extents. Score every
        # neighbor using the minimum distance to the vertical approach.
        for obstacle in obstacles:
            nearest_z = min(max(obstacle[2], z), z + 0.14)
            distance = sqrt(
                (x - obstacle[0]) ** 2
                + (y - obstacle[1]) ** 2
                + (nearest_z - obstacle[2]) ** 2
            )
            clearance = min(clearance, distance)
        if clearance > best_score:
            best_score = clearance
            best_angle = angle
    return best_angle


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    ramekins = [name for name in objects if "ramekin" in name.lower()]
    plates = [name for name in objects if "plate" in name.lower()]
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    best_score = 1000000.0
    bowl_name = bowls[0]
    ramekin_name = ramekins[0]
    for candidate in bowls:
        bowl = objects[candidate]["pos"]
        for support in ramekins:
            ramekin = objects[support]["pos"]
            distance = hypot(bowl[0] - ramekin[0], bowl[1] - ramekin[1])
            height = bowl[2] - ramekin[2]
            score = distance + 0.3 * abs(height - 0.035)
            if height < 0.005:
                score += 0.2
            if score < best_score:
                best_score = score
                bowl_name = candidate
                ramekin_name = support

    plate_name = plates[0]
    bowl = objects[bowl_name]["pos"]
    ramekin = objects[ramekin_name]["pos"]
    if hypot(bowl[0] - ramekin[0], bowl[1] - ramekin[1]) > 0.12:
        return {"status": "failed", "reason": "No bowl identified on ramekin"}

    attempted = []
    grasped = False
    yaw = state["eef_yaw"]
    placement_reserve = 182

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < placement_reserve + 85:
            break

        bowl = list(state["objects"][bowl_name]["pos"])
        plate = state["objects"][plate_name]["pos"]
        clearance_z = max(bowl[2], plate[2]) + 0.16
        eef = state["eef_pos"]

        raised = approach_move(
            sdk, [eef[0], eef[1], clearance_z], yaw, None,
            30, placement_reserve + 54,
        )
        state = sdk.get_state()
        if not raised and state["eef_pos"][2] < clearance_z - 0.025:
            continue
        if not policy_grip(sdk, "open", 8):
            break

        state = sdk.get_state()
        angle = free_space_angle(state, bowl_name, attempted)
        if angle is None:
            break
        attempted.append(angle)

        # Probe-grounded radial pinch; object yaw is never used.
        raw_yaw = angle + pi / 2.0
        yaw = state["eef_yaw"] + atan2(
            sin(raw_yaw - state["eef_yaw"]),
            cos(raw_yaw - state["eef_yaw"]),
        )
        bowl = list(state["objects"][bowl_name]["pos"])
        contact = [
            bowl[0] + 0.04 * cos(angle),
            bowl[1] + 0.04 * sin(angle),
            bowl[2] + 0.02,
        ]
        approach_move(
            sdk, [contact[0], contact[1], clearance_z], yaw, -1,
            35, placement_reserve + 54,
        )
        state = sdk.get_state()
        if (
            hypot(
                state["eef_pos"][0] - contact[0],
                state["eef_pos"][1] - contact[1],
            ) > 0.025
            or state["eef_pos"][2] < contact[2] + 0.06
        ):
            continue

        bowl = list(state["objects"][bowl_name]["pos"])
        contact = [
            bowl[0] + 0.04 * cos(angle),
            bowl[1] + 0.04 * sin(angle),
            bowl[2] + 0.02,
        ]
        approach_move(
            sdk, contact, yaw, -1, 32,
            placement_reserve + 42, 0.008,
        )
        state = sdk.get_state()
        live_bowl = state["objects"][bowl_name]["pos"]
        live_contact = [
            live_bowl[0] + 0.04 * cos(angle),
            live_bowl[1] + 0.04 * sin(angle),
            live_bowl[2] + 0.02,
        ]
        eef = state["eef_pos"]
        xy_error = hypot(eef[0] - live_contact[0], eef[1] - live_contact[1])
        z_error = eef[2] - live_contact[2]
        yaw_error = abs(atan2(
            sin(state["eef_yaw"] - yaw), cos(state["eef_yaw"] - yaw)
        ))

        # Contact may stop the servo short of its strict convergence tolerance.
        if xy_error > 0.025 or z_error < -0.015 or z_error > 0.035:
            continue
        if yaw_error > 0.25:
            continue

        if not policy_grip(sdk, "close", 12):
            break
        before = sdk.get_state()
        before_bowl = list(before["objects"][bowl_name]["pos"])
        before_eef = list(before["eef_pos"])
        approach_move(
            sdk,
            [before_eef[0], before_eef[1], before_eef[2] + 0.10],
            yaw, 1, 30, placement_reserve, 0.01,
        )
        lifted = sdk.get_state()
        lifted_bowl = lifted["objects"][bowl_name]["pos"]
        bowl_rise = lifted_bowl[2] - before_bowl[2]
        eef_rise = lifted["eef_pos"][2] - before_eef[2]
        if (
            bowl_rise >= 0.03
            and abs(bowl_rise - eef_rise) < 0.035
            and lifted["gripper_width"] < 0.05
            and hypot(
                lifted_bowl[0] - lifted["eef_pos"][0],
                lifted_bowl[1] - lifted["eef_pos"][1],
            ) < 0.085
        ):
            grasped = True
            break

        # Return an unverified partial lift before opening for another angle.
        if bowl_rise > 0.008:
            approach_move(
                sdk, before_eef, yaw, 1, 20, placement_reserve + 8,
            )
        policy_grip(sdk, "open", 8)

    if not grasped:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(bowl[2], plate[2] + 0.15) - offset[2]

    if not policy_move(sdk, [eef[0], eef[1], carry_z], yaw, 1, 25):
        return {"status": "failed", "reason": "Could not reach carry clearance"}

    if not policy_move(
        sdk,
        [plate[0] - offset[0], plate[1] - offset[1], carry_z],
        yaw, 1, 55,
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    if abs((bowl[2] - eef[2]) - offset[2]) > 0.04:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    target = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        plate[2] + 0.027 - offset[2],
    ]
    if not policy_move(sdk, target, yaw, 1, 45, 0.006):
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        if (
            hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035
            or abs(bowl[2] - plate[2] - 0.027) > 0.025
        ):
            return {"status": "failed", "reason": "Placement pose not reached"}

    if not policy_grip(sdk, "open", 15):
        return {"status": "failed", "reason": "No steps remaining for release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, -1, 30)
    policy_grip(sdk, "open", 12)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and -0.005 < bowl[2] - plate[2] < 0.065
        and state["eef_pos"][2] - bowl[2] > 0.06
    )
    return {
        "status": "done" if placed else "failed",
        "object": bowl_name,
        "target": plate_name,
        "reason": "Placement verified" if placed else "Placement verification failed",
    }
