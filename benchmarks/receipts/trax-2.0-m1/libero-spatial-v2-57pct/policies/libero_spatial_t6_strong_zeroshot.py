def policy_move(sdk, pos, yaw, grip, limit=50, tol=0.01):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining < 1:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining > 0:
        sdk.set_gripper(action, steps=min(steps, remaining))


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    cookies = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]

    if not bowls or not cookies or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    pairs = [
        (
            sum(
                (objects[bowl]["pos"][axis] -
                 objects[cookie]["pos"][axis]) ** 2
                for axis in range(2)
            ),
            bowl,
            cookie
        )
        for bowl in bowls for cookie in cookies
    ]
    chosen = min(pairs)
    bowl_name = chosen[1]
    cookie_name = chosen[2]
    plate_name = min(
        plates,
        key=lambda name: sum(
            (objects[name]["pos"][axis] -
             objects[bowl_name]["pos"][axis]) ** 2
            for axis in range(2)
        )
    )
    yaw = state["eef_yaw"]
    held = False

    for attempt in range(3):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        if remaining < 175:
            break

        bowl = list(state["objects"][bowl_name]["pos"])
        cookie = state["objects"][cookie_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        dx = bowl[0] - cookie[0]
        dy = bowl[1] - cookie[1]
        distance = max(hypot(dx, dy), 0.001)
        offset = 0.0 if attempt == 0 else 0.025
        gx = bowl[0] + offset * dx / distance
        gy = bowl[1] + offset * dy / distance
        gz = bowl[2] + (0.025 if attempt < 2 else 0.012)
        if attempt > 0:
            yaw = atan2(dy, dx)

        clearance = max(bowl[2], plate[2], cookie[2]) + 0.17
        eef = state["eef_pos"]
        if not policy_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            yaw, "open", 35
        ):
            continue
        policy_grip(sdk, "open", 8)
        if not policy_move(sdk, [gx, gy, clearance], yaw, "open", 40):
            continue
        if not policy_move(sdk, [gx, gy, gz], yaw, "open", 40, 0.006):
            continue

        before = sdk.get_state()["objects"][bowl_name]["pos"][2]
        policy_grip(sdk, "close", 15)
        policy_move(
            sdk, [gx, gy, clearance], yaw, "close", 45, 0.01
        )
        lifted = sdk.get_state()
        live_bowl = lifted["objects"][bowl_name]["pos"]
        if live_bowl[2] - before > 0.055:
            held = True
            break
        policy_grip(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl pickup"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.18 - offset[2])
    target = [plate[0] - offset[0], plate[1] - offset[1], carry_z]

    if not policy_move(sdk, target, yaw, "close", 60, 0.008):
        return {"status": "failed", "reason": "Plate approach incomplete"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    plate = state["objects"][plate_name]["pos"]
    if bowl[2] < plate[2] + 0.05:
        return {"status": "failed", "reason": "Bowl lost during transport"}

    offset = [bowl[i] - eef[i] for i in range(3)]
    target = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        plate[2] + 0.022 - offset[2]
    ]
    if not policy_move(sdk, target, yaw, "close", 45, 0.006):
        return {"status": "failed", "reason": "Placement descent incomplete"}

    policy_grip(sdk, "open", 15)
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 30
    )
    policy_grip(sdk, "open", 12)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    seated = plate[2] - 0.015 <= bowl[2] <= plate[2] + 0.065
    released = state["gripper_width"] > 0.05
    if centered and seated and released:
        return {"status": "done", "object": bowl_name, "target": plate_name}
    return {"status": "failed", "reason": "Final placement could not be verified"}
