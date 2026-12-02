def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, action, steps=25, tol=0.008):
        budget = remaining()
        if budget > 0:
            return sdk.move_to(
                pos, yaw=yaw, gripper=action,
                max_steps=min(steps, budget), tol=tol
            )
        return {"reached": False}

    def grip(action, steps=8):
        if remaining() > 0:
            return sdk.set_gripper(action, steps=min(steps, remaining()))
        return {"grasped_hint": False}

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    cookies = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not cookies or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    pairs = []
    for name in bowls:
        for cookie_name in cookies:
            bowl = objects[name]["pos"]
            cookie = objects[cookie_name]["pos"]
            pairs.append((
                hypot(bowl[0] - cookie[0], bowl[1] - cookie[1]),
                name, cookie_name
            ))
    pair = sorted(pairs)[0]
    bowl_name = pair[1]
    cookie_name = pair[2]
    bowl = objects[bowl_name]["pos"]
    plate_name = sorted([
        (hypot(bowl[0] - objects[name]["pos"][0],
               bowl[1] - objects[name]["pos"][1]), name)
        for name in plates
    ])[0][1]

    held = False
    yaw = state["eef_yaw"]
    initial_height = bowl[2]

    # Preserve the successful outer-rim approach, then vary depth before
    # spending time rotating to a different side of the bowl.
    for attempt in range(4):
        if remaining() < 170:
            break

        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        cookie = state["objects"][cookie_name]["pos"]
        angle = atan2(bowl[1] - cookie[1], bowl[0] - cookie[0])
        angle += [0.0, 0.0, 0.65, -0.65][attempt]
        radius = [0.045, 0.040, 0.045, 0.038][attempt]
        depth = [0.010, -0.005, 0.0, 0.008][attempt]

        desired = angle - pi / 2
        current = state["eef_yaw"]
        difference = atan2(sin(desired - current), cos(desired - current))
        if difference > pi / 2:
            difference -= pi
        if difference < -pi / 2:
            difference += pi
        yaw = current + difference

        grip("open", 5)
        state = sdk.get_state()
        eef = state["eef_pos"]
        clearance = max(bowl[2] + 0.105, cookie[2] + 0.075)
        if eef[2] < clearance - 0.012:
            move([eef[0], eef[1], clearance], yaw, "open", 18)

        gx = bowl[0] + radius * cos(angle)
        gy = bowl[1] + radius * sin(angle)
        move([gx, gy, clearance], yaw, "open", 30)

        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - gx, eef[1] - gy) > 0.018:
            move([gx, gy, clearance], yaw, "open", 12)
        state = sdk.get_state()
        if hypot(state["eef_pos"][0] - gx, state["eef_pos"][1] - gy) > 0.024:
            continue

        bowl = list(state["objects"][bowl_name]["pos"])
        gx = bowl[0] + radius * cos(angle)
        gy = bowl[1] + radius * sin(angle)
        gz = bowl[2] + depth
        move([gx, gy, gz + 0.030], yaw, "open", 16)
        move([gx, gy, gz], yaw, "open", 18, 0.004)

        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - gx, eef[1] - gy) > 0.020:
            continue
        if abs(eef[2] - gz) > 0.020:
            continue

        before = list(state["objects"][bowl_name]["pos"])
        grip("close", 12)
        state = sdk.get_state()
        start_eef = list(state["eef_pos"])
        start_bowl = list(state["objects"][bowl_name]["pos"])
        relative = [start_bowl[i] - start_eef[i] for i in range(3)]

        # A short lift checks coupling before a larger lift can strip
        # a shallow rim grasp.
        move(
            [start_eef[0], start_eef[1], start_eef[2] + 0.030],
            yaw, "close", 14, 0.005
        )
        state = sdk.get_state()
        lifted = list(state["objects"][bowl_name]["pos"])
        eef = list(state["eef_pos"])
        rise = lifted[2] - before[2]
        drift = sqrt(sum(
            (lifted[i] - eef[i] - relative[i]) ** 2 for i in range(3)
        ))

        if rise > 0.008 and drift < 0.022:
            grip("close", 5)
            relative = [lifted[i] - eef[i] for i in range(3)]
            move([eef[0], eef[1], eef[2] + 0.055],
                 yaw, "close", 20, 0.006)
            state = sdk.get_state()
            lifted = state["objects"][bowl_name]["pos"]
            eef = state["eef_pos"]
            drift = sqrt(sum(
                (lifted[i] - eef[i] - relative[i]) ** 2 for i in range(3)
            ))
            if lifted[2] - before[2] > 0.040 and drift < 0.024:
                held = True
                break

        # Put a partially lifted bowl down before releasing and retrying.
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        if bowl[2] > before[2] + 0.012:
            move([eef[0], eef[1], eef[2] - (bowl[2] - before[2])],
                 yaw, "close", 12)
        grip("open", 5)

    if not held:
        return {"status": "failed", "reason": "No verified bowl grasp"}

    state = sdk.get_state()
    bowl = list(state["objects"][bowl_name]["pos"])
    eef = list(state["eef_pos"])
    plate = state["objects"][plate_name]["pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    travel_z = max(initial_height + 0.14, plate[2] + 0.14, bowl[2])
    for name in state["objects"]:
        if name != bowl_name:
            travel_z = max(travel_z, state["objects"][name]["pos"][2] + 0.075)

    move([eef[0], eef[1], travel_z - offset[2]], yaw, "close", 20)
    state = sdk.get_state()
    plate = state["objects"][plate_name]["pos"]
    move(
        [plate[0] - offset[0], plate[1] - offset[1], travel_z - offset[2]],
        yaw, "close", min(42, max(1, remaining() - 52))
    )

    for adjustment in range(2):
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        plate = state["objects"][plate_name]["pos"]
        drift = sqrt(sum(
            (bowl[i] - eef[i] - offset[i]) ** 2 for i in range(3)
        ))
        if drift > 0.045:
            return {"status": "failed", "reason": "Bowl slipped during transport"}
        dx = plate[0] - bowl[0]
        dy = plate[1] - bowl[1]
        if hypot(dx, dy) < 0.012 or remaining() <= 49:
            break
        move([eef[0] + dx, eef[1] + dy, eef[2]],
             yaw, "close", min(14, remaining() - 45), 0.005)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.030:
        return {"status": "failed", "reason": "Could not center bowl over plate"}

    for height in [0.075, 0.035]:
        if remaining() <= 21:
            break
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        move([
            eef[0] + plate[0] - bowl[0],
            eef[1] + plate[1] - bowl[1],
            eef[2] + min(0.0, plate[2] + height - bowl[2])
        ], yaw, "close", min(20, remaining() - 21), 0.005)

    grip("open", 8)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.09],
         yaw, "open", min(15, max(1, remaining() - 4)))
    grip("open", 4)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    seated = plate[2] - 0.015 <= bowl[2] <= plate[2] + 0.065
    if centered and seated and state["gripper_width"] > 0.05:
        return {"status": "done", "object": bowl_name, "target": plate_name}
    return {"status": "failed", "reason": "Released placement could not be verified"}
