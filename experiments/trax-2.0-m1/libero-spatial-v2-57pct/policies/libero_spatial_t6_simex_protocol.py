def policy_remaining(sdk):
    state = sdk.get_state()
    return max(0, min(450, state["max_steps"]) - state["steps_used"])


def policy_move(sdk, pos, yaw, grip, limit=40, tol=0.01):
    remaining = policy_remaining(sdk)
    if remaining <= 0 or limit <= 0:
        return False
    sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    eef = sdk.get_state()["eef_pos"]
    return (
        hypot(eef[0] - pos[0], eef[1] - pos[1]) <= max(tol, 0.015)
        and abs(eef[2] - pos[2]) <= max(tol, 0.018)
    )


def policy_grip(sdk, action, steps=12):
    remaining = policy_remaining(sdk)
    if remaining > 0:
        return sdk.set_gripper(action, steps=min(steps, remaining))
    return {"gripper_width": 0.0, "grasped_hint": False}


def policy_position(state, name):
    pos = state["objects"][name]["pos"]
    site_name = name + "_default_site"
    if site_name in state["sites"]:
        site = state["sites"][site_name]
        if sum((site[i] - pos[i]) ** 2 for i in range(3)) < 0.0004:
            return list(site)
    return list(pos)


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = [name for name in objects if "black_bowl" in name]
    cookies = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not cookies or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for name in bowls:
        bowl = policy_position(state, name)
        for cookie_name in cookies:
            cookie = policy_position(state, cookie_name)
            distance = hypot(bowl[0] - cookie[0], bowl[1] - cookie[1])
            region_error = 0.0
            if "main_table_next_to_box_region" in sites:
                region = sites["main_table_next_to_box_region"]
                region_error = hypot(bowl[0] - region[0], bowl[1] - region[1])
            candidates.append((distance + region_error, name, cookie_name))
    chosen = min(candidates)
    bowl_name = chosen[1]
    cookie_name = chosen[2]

    bowl = policy_position(state, bowl_name)
    plate_reference = bowl
    if "main_table_plate_region" in sites:
        plate_reference = sites["main_table_plate_region"]
    plate_name = min([
        (hypot(objects[name]["pos"][0] - plate_reference[0],
               objects[name]["pos"][1] - plate_reference[1]), name)
        for name in plates
    ])[1]

    initial_yaw = state["eef_yaw"]
    yaw = initial_yaw
    held = False

    for attempt in range(3):
        if policy_remaining(sdk) < 155:
            break

        state = sdk.get_state()
        bowl = policy_position(state, bowl_name)
        cookie = policy_position(state, cookie_name)
        plate = policy_position(state, plate_name)
        dx = bowl[0] - cookie[0]
        dy = bowl[1] - cookie[1]
        distance = max(hypot(dx, dy), 0.001)
        ux = dx / distance
        uy = dy / distance
        yaw = initial_yaw if attempt == 0 else atan2(dy, dx)
        if attempt == 2:
            yaw = yaw + pi / 2
        lateral = 0.0 if attempt < 2 else 0.032
        height = 0.060 if attempt == 0 else 0.043
        clearance = max(bowl[2], cookie[2], plate[2]) + 0.18

        policy_grip(sdk, "open", 8)
        eef = sdk.get_state()["eef_pos"]
        approach_z = clearance if attempt == 0 else bowl[2] + 0.105
        policy_move(
            sdk, [eef[0], eef[1], max(eef[2], approach_z)],
            yaw, "open", 30, 0.015
        )
        state = sdk.get_state()
        bowl = policy_position(state, bowl_name)
        gx = bowl[0] + lateral * ux
        gy = bowl[1] + lateral * uy
        policy_move(
            sdk, [gx, gy, approach_z], yaw, "open", 35, 0.012
        )
        eef = sdk.get_state()["eef_pos"]
        if hypot(eef[0] - gx, eef[1] - gy) > 0.025:
            continue

        if attempt == 0:
            policy_move(
                sdk, [gx, gy, bowl[2] + 0.095],
                yaw, "open", 20, 0.01
            )
        state = sdk.get_state()
        bowl = policy_position(state, bowl_name)
        gx = bowl[0] + lateral * ux
        gy = bowl[1] + lateral * uy
        gz = bowl[2] + height
        policy_move(sdk, [gx, gy, gz], yaw, "open", 28, 0.006)

        state = sdk.get_state()
        eef = state["eef_pos"]
        if (hypot(eef[0] - gx, eef[1] - gy) > 0.018
                or abs(eef[2] - gz) > 0.025):
            continue

        before = policy_position(state, bowl_name)[2]
        policy_grip(sdk, "close", 16)
        eef = sdk.get_state()["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.065],
            yaw, "close", 24, 0.008
        )
        state = sdk.get_state()
        if policy_position(state, bowl_name)[2] - before < 0.035:
            policy_grip(sdk, "open", 6)
            continue

        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], max(clearance, eef[2] + 0.06)],
            yaw, "close", 24, 0.012
        )
        state = sdk.get_state()
        if policy_position(state, bowl_name)[2] - before > 0.065:
            held = True
            break
        policy_grip(sdk, "open", 6)

    if not held:
        return {
            "status": "failed", "reason": "Could not verify bowl pickup",
            "object": bowl_name, "target": plate_name
        }

    for stage in range(3):
        state = sdk.get_state()
        bowl = policy_position(state, bowl_name)
        plate = policy_position(state, plate_name)
        eef = state["eef_pos"]
        offset = [bowl[i] - eef[i] for i in range(3)]
        error = hypot(bowl[0] - plate[0], bowl[1] - plate[1])
        if error < 0.012:
            break
        remaining = policy_remaining(sdk)
        if remaining <= 60:
            break
        carry_z = max(eef[2], plate[2] + 0.14 - offset[2])
        policy_move(
            sdk,
            [plate[0] - offset[0], plate[1] - offset[1], carry_z],
            yaw, "close", min(55 if stage == 0 else 20, remaining - 60),
            0.01 if stage == 0 else 0.006
        )

    state = sdk.get_state()
    bowl = policy_position(state, bowl_name)
    plate = policy_position(state, plate_name)
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.028:
        return {"status": "failed", "reason": "Transport alignment not verified"}

    for height in [0.040, 0.025]:
        remaining = policy_remaining(sdk)
        if remaining <= 24:
            break
        state = sdk.get_state()
        bowl = policy_position(state, bowl_name)
        plate = policy_position(state, plate_name)
        eef = state["eef_pos"]
        offset = [bowl[i] - eef[i] for i in range(3)]
        policy_move(
            sdk,
            [plate[0] - offset[0], plate[1] - offset[1],
             plate[2] + height - offset[2]],
            yaw, "close", min(32, remaining - 24), 0.006
        )

    state = sdk.get_state()
    bowl = policy_position(state, bowl_name)
    plate = policy_position(state, plate_name)
    if (hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.028
            or bowl[2] > plate[2] + 0.060
            or bowl[2] < plate[2] - 0.015):
        return {"status": "failed", "reason": "Release pose not verified"}

    policy_grip(sdk, "open", 10)
    eef = sdk.get_state()["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", min(22, max(0, policy_remaining(sdk) - 4)), 0.015
    )
    policy_grip(sdk, "open", 4)

    state = sdk.get_state()
    bowl = policy_position(state, bowl_name)
    plate = policy_position(state, plate_name)
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.040
    seated = plate[2] - 0.015 <= bowl[2] <= plate[2] + 0.065
    if centered and seated and state["gripper_width"] > 0.05:
        return {"status": "done", "object": bowl_name, "target": plate_name}
    return {
        "status": "failed",
        "reason": "Final placement could not be verified",
        "object": bowl_name,
        "target": plate_name
    }
