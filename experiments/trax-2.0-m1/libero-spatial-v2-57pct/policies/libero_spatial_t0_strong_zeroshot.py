def policy_move(sdk, pos, yaw, grip, limit=60, tol=0.01):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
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
    yaw = state["eef_yaw"]
    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 170:
            break
        bowl = state["objects"][target]["pos"]
        initial_z = bowl[2]
        plate = state["objects"][plate_name]["pos"]
        clearance = max(bowl[2], plate[2]) + 0.18
        yaw = state["objects"][target]["yaw"] + attempt * pi / 2.0

        policy_grip(sdk, "open", 8)
        eef = sdk.get_state()["eef_pos"]
        if eef[2] < clearance - 0.02:
            if not policy_move(sdk, [eef[0], eef[1], clearance], yaw, "open", 40):
                continue
        if not policy_move(sdk, [bowl[0], bowl[1], clearance], yaw, "open", 55):
            continue

        bowl = sdk.get_state()["objects"][target]["pos"]
        grasp_z = bowl[2] + [0.02, 0.005, 0.035][attempt]
        if not policy_move(sdk, [bowl[0], bowl[1], grasp_z], yaw, "open", 45, 0.006):
            continue
        policy_grip(sdk, "close", 16)
        eef = sdk.get_state()["eef_pos"]
        policy_move(sdk, [eef[0], eef[1], clearance], yaw, "close", 50, 0.01)
        state = sdk.get_state()
        lifted = state["objects"][target]["pos"]
        if lifted[2] > initial_z + 0.065:
            held = True
            break
        policy_grip(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Could not verify a successful lift", "object": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - bowl[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.18 + offset[2])
    if not policy_move(
        sdk,
        [plate[0] + offset[0], plate[1] + offset[1], carry_z],
        yaw,
        "close",
        65,
        0.008,
    ):
        return {"status": "failed", "reason": "Could not reach above plate", "object": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < initial_z + 0.045:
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
