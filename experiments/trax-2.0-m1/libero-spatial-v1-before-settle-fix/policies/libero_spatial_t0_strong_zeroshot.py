def policy_move(sdk, pos, yaw, grip, limit=50, tol=0.008):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos,
        yaw=yaw,
        gripper=grip,
        max_steps=min(limit, remaining),
        tol=tol,
    )
    return result["reached"]


def policy_gripper(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining > 0:
        return sdk.set_gripper(action, steps=min(steps, remaining))
    return {}


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    plates = [name for name in objects if "plate" in name.lower()]
    ramekins = [name for name in objects if "ramekin" in name.lower()]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    plate = plates[0]
    ramekin = ramekins[0]
    plate_pos = objects[plate]["pos"]
    ramekin_pos = objects[ramekin]["pos"]
    vx = ramekin_pos[0] - plate_pos[0]
    vy = ramekin_pos[1] - plate_pos[1]
    length_squared = max(vx * vx + vy * vy, 0.000001)
    region = None
    for name in state["sites"]:
        if "between" in name and "plate" in name and "ramekin" in name:
            region = state["sites"][name]
            break

    target = bowls[0]
    best_score = 1000000.0
    for name in bowls:
        pos = objects[name]["pos"]
        t = (
            (pos[0] - plate_pos[0]) * vx
            + (pos[1] - plate_pos[1]) * vy
        ) / length_squared
        clipped = max(0.0, min(1.0, t))
        dx = pos[0] - plate_pos[0] - clipped * vx
        dy = pos[1] - plate_pos[1] - clipped * vy
        score = dx * dx + dy * dy
        score += 0.1 * length_squared * (t - 0.5) * (t - 0.5)
        if region is not None:
            score += 0.25 * (
                (pos[0] - region[0]) ** 2
                + (pos[1] - region[1]) ** 2
            )
        if score < best_score:
            target = name
            best_score = score

    initial_yaw = state["eef_yaw"]
    grasped = False
    for attempt in range(2):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        if remaining < 170:
            break
        bowl_pos = list(state["objects"][target]["pos"])
        plate_pos = state["objects"][plate]["pos"]
        yaw = initial_yaw + attempt * pi / 2.0
        safe_z = max(bowl_pos[2], plate_pos[2]) + 0.17

        policy_gripper(sdk, "open", 8)
        eef = sdk.get_state()["eef_pos"]
        if not policy_move(
            sdk, [eef[0], eef[1], max(eef[2], safe_z)],
            yaw, "open", 35
        ):
            return {"status": "failed", "reason": "Unable to reach clearance"}
        if not policy_move(
            sdk, [bowl_pos[0], bowl_pos[1], safe_z],
            yaw, "open", 45
        ):
            continue

        bowl_pos = list(sdk.get_state()["objects"][target]["pos"])
        grasp_z = bowl_pos[2] + (0.012 if attempt == 0 else -0.003)
        if not policy_move(
            sdk, [bowl_pos[0], bowl_pos[1], grasp_z],
            yaw, "open", 40, 0.005
        ):
            continue

        policy_gripper(sdk, "close", 16)
        closed_state = sdk.get_state()
        closed_pos = list(closed_state["objects"][target]["pos"])
        eef = closed_state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.13],
            yaw, "close", 40
        )
        lifted = sdk.get_state()
        lifted_pos = lifted["objects"][target]["pos"]
        rise = lifted_pos[2] - closed_pos[2]
        if rise > 0.055:
            grasped = True
            break
        policy_gripper(sdk, "open", 8)

    if not grasped:
        return {"status": "failed", "reason": "Bowl did not lift"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    transit_z = max(eef[2], plate_pos[2] + 0.16 - offset[2])
    destination = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        transit_z,
    ]
    if not policy_move(sdk, destination, yaw, "close", 55):
        return {"status": "failed", "reason": "Unable to reach plate"}

    state = sdk.get_state()
    plate_pos = state["objects"][plate]["pos"]
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    if bowl_pos[2] < plate_pos[2] + 0.06:
        return {"status": "failed", "reason": "Bowl lost during transfer"}
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    placement = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        plate_pos[2] + 0.025 - offset[2],
    ]
    if not policy_move(sdk, placement, yaw, "close", 45, 0.006):
        return {"status": "failed", "reason": "Unable to lower bowl onto plate"}

    policy_gripper(sdk, "open", 16)
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 30
    )
    policy_gripper(sdk, "open", 15)

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    xy_error = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1])
    height = bowl_pos[2] - plate_pos[2]
    placed = xy_error < 0.045 and -0.015 < height < 0.075
    return {
        "status": "done" if placed else "failed",
        "object": target,
        "plate_alignment_error_m": xy_error,
    }
