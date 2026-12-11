def policy_move(sdk, pos, yaw, grip, limit=60, tol=0.01):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def approach_move(sdk, pos, yaw, grip, limit, tol):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - 150
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def free_space_angle(state, target, tried):
    bowl = state["objects"][target]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != target:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site in state["sites"]:
            if name in site:
                obstacles.append(state["sites"][site])

    best_angle = None
    best_clearance = -1.0
    for index in range(144):
        angle = 2.0 * pi * index / 144.0
        separated = True
        for previous in tried:
            difference = abs(atan2(sin(angle - previous), cos(angle - previous)))
            if difference < pi / 2.0:
                separated = False
        if not separated:
            continue
        x = bowl[0] + 0.04 * cos(angle)
        y = bowl[1] + 0.04 * sin(angle)
        clearance = 1000000.0
        for obstacle in obstacles:
            clearance = min(clearance, hypot(x - obstacle[0], y - obstacle[1]))
        if clearance > best_clearance:
            best_clearance = clearance
            best_angle = angle
    return best_angle


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    plate_name = sorted(plates)[0]
    ramekin_name = sorted(ramekins)[0]
    plate = objects[plate_name]["pos"]
    ramekin = objects[ramekin_name]["pos"]
    vx = ramekin[0] - plate[0]
    vy = ramekin[1] - plate[1]
    length2 = max(vx * vx + vy * vy, 0.000001)
    region = None
    for name in state["sites"]:
        if "between" in name and "plate" in name and "ramekin" in name:
            region = state["sites"][name]
            break

    target = None
    best_score = 1000000.0
    for name in bowls:
        pos = objects[name]["pos"]
        fraction = ((pos[0] - plate[0]) * vx + (pos[1] - plate[1]) * vy) / length2
        clipped = min(1.0, max(0.0, fraction))
        dx = pos[0] - plate[0] - clipped * vx
        dy = pos[1] - plate[1] - clipped * vy
        score = dx * dx + dy * dy + 0.02 * (fraction - 0.5) ** 2
        if region is not None:
            score += 0.5 * ((pos[0] - region[0]) ** 2 + (pos[1] - region[1]) ** 2)
        if score < best_score:
            best_score = score
            target = name

    held = False
    tried = []
    yaw = state["eef_yaw"]
    initial_z = state["objects"][target]["pos"][2]

    # Preserve the primary grasp; allow one distinct, clearance-ranked fallback.
    for attempt in range(2):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 205:
            break

        bowl = state["objects"][target]["pos"]
        plate = state["objects"][plate_name]["pos"]
        clearance_z = max(bowl[2], plate[2]) + 0.18
        eef = state["eef_pos"]
        approach_move(
            sdk, [eef[0], eef[1], clearance_z],
            state["eef_yaw"], "open", 25, 0.015
        )
        state = sdk.get_state()
        if state["eef_pos"][2] < clearance_z - 0.03:
            break
        policy_grip(sdk, "open", 6)

        state = sdk.get_state()
        angle = free_space_angle(state, target, tried)
        if angle is None:
            break
        tried.append(angle)

        desired_yaw = angle + pi / 2.0
        yaw = state["eef_yaw"] + atan2(
            sin(desired_yaw - state["eef_yaw"]),
            cos(desired_yaw - state["eef_yaw"])
        )
        bowl = state["objects"][target]["pos"]
        gx = bowl[0] + 0.04 * cos(angle)
        gy = bowl[1] + 0.04 * sin(angle)
        approach_move(sdk, [gx, gy, clearance_z], yaw, "open", 30, 0.012)

        state = sdk.get_state()
        eef = state["eef_pos"]
        yaw_error = abs(atan2(sin(state["eef_yaw"] - yaw), cos(state["eef_yaw"] - yaw)))
        if (
            hypot(eef[0] - gx, eef[1] - gy) > 0.025
            or eef[2] < clearance_z - 0.03
            or yaw_error > 0.25
        ):
            # Failed overhead convergence previously consumed every attempt.
            # Separate translation from rotation and use parallel-jaw symmetry.
            current_yaw = state["eef_yaw"]
            approach_move(
                sdk, [gx, gy, clearance_z],
                current_yaw, "open", 18, 0.012
            )
            state = sdk.get_state()
            current_yaw = state["eef_yaw"]
            rotation = 0.5 * atan2(
                sin(2.0 * (desired_yaw - current_yaw)),
                cos(2.0 * (desired_yaw - current_yaw))
            )
            yaw = current_yaw + rotation
            approach_move(sdk, [gx, gy, clearance_z], yaw, "open", 18, 0.012)

        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - gx, eef[1] - gy) > 0.025:
            continue
        if eef[2] < clearance_z - 0.03:
            continue

        bowl = state["objects"][target]["pos"]
        initial_z = bowl[2]
        contact = [
            bowl[0] + 0.04 * cos(angle),
            bowl[1] + 0.04 * sin(angle),
            bowl[2] + 0.02,
        ]
        approach_move(sdk, contact, yaw, "open", 32, 0.009)

        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        contact = [
            bowl[0] + 0.04 * cos(angle),
            bowl[1] + 0.04 * sin(angle),
            bowl[2] + 0.02,
        ]
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - contact[0], eef[1] - contact[1]) > 0.012
            or abs(eef[2] - contact[2]) > 0.015
        ):
            approach_move(sdk, contact, yaw, "open", 14, 0.01)

        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        xy_error = hypot(
            eef[0] - bowl[0] - 0.04 * cos(angle),
            eef[1] - bowl[1] - 0.04 * sin(angle)
        )
        z_error = abs(eef[2] - bowl[2] - 0.02)
        yaw_error = abs(atan2(sin(state["eef_yaw"] - yaw), cos(state["eef_yaw"] - yaw)))
        if xy_error > 0.02 or z_error > 0.025 or yaw_error > 0.25:
            continue
        if state["max_steps"] - state["steps_used"] < 190:
            break

        policy_grip(sdk, "close", 12)
        state = sdk.get_state()
        closed_width = state["gripper_width"]
        eef = state["eef_pos"]
        approach_move(
            sdk, [eef[0], eef[1], eef[2] + 0.085],
            yaw, "close", 25, 0.01
        )
        state = sdk.get_state()
        lift = state["objects"][target]["pos"][2] - initial_z
        # Secure probe pinches can be nearly as narrow as empty closure.
        if lift >= 0.03 and closed_width < 0.05:
            eef = state["eef_pos"]
            approach_move(
                sdk, [eef[0], eef[1], max(clearance_z, eef[2])],
                yaw, "close", 20, 0.012
            )
            state = sdk.get_state()
            if state["objects"][target]["pos"][2] - initial_z >= 0.03:
                held = True
                break

        # Release an insecure pinch only after returning the bowl to support.
        state = sdk.get_state()
        descent = state["objects"][target]["pos"][2] - initial_z
        if descent >= 0.015:
            eef = state["eef_pos"]
            policy_move(
                sdk, [eef[0], eef[1], eef[2] - descent],
                yaw, "close", 20, 0.012
            )
            state = sdk.get_state()
            if state["objects"][target]["pos"][2] - initial_z >= 0.025:
                return {
                    "status": "failed",
                    "reason": "Insecure grasp could not be returned to support",
                    "object": target,
                }
        policy_grip(sdk, "open", 6)

    if not held:
        return {
            "status": "failed",
            "reason": "Could not verify a secure narrow-pinch lift",
            "object": target,
        }

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - bowl[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.18 + offset[2])
    if not policy_move(
        sdk,
        [plate[0] + offset[0], plate[1] + offset[1], carry_z],
        yaw, "close", 65, 0.008
    ):
        return {"status": "failed", "reason": "Could not reach above plate", "object": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < initial_z + 0.03:
        return {"status": "failed", "reason": "Bowl slipped during transport", "object": target}
    offset = [eef[i] - bowl[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    placement = [
        plate[0] + offset[0],
        plate[1] + offset[1],
        plate[2] + 0.025 + offset[2],
    ]
    if not policy_move(sdk, placement, yaw, "close", 55, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate", "object": target}

    if not policy_grip(sdk, "open", 14):
        return {"status": "failed", "reason": "Step budget exhausted before release"}

    eef = sdk.get_state()["eef_pos"]
    policy_move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, "open", 35)
    policy_grip(sdk, "open", 10)
    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    supported_height = plate[2] - 0.025 <= bowl[2] <= plate[2] + 0.065
    released = state["gripper_width"] > 0.045
    if centered and supported_height and released:
        return {"status": "done", "object": target}
    return {"status": "failed", "reason": "Final placement verification failed", "object": target}
