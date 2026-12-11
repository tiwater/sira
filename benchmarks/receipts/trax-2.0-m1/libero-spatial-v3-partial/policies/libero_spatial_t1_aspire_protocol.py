def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return min(450, state["max_steps"]) - state["steps_used"]

    def move(pos, yaw, grip, steps=35, tol=0.009):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(steps, budget), tol=tol
        )
        return result["reached"]

    def gripper(action, steps=10):
        budget = remaining()
        if budget > 0:
            return sdk.set_gripper(action, steps=min(steps, budget))
        return {"grasped_hint": False}

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects missing"}

    target = bowls[0]
    nearest = float("inf")
    for bowl in bowls:
        for ramekin in ramekins:
            pos = objects[bowl]["pos"]
            ref = objects[ramekin]["pos"]
            distance = hypot(pos[0] - ref[0], pos[1] - ref[1])
            if distance < nearest:
                nearest = distance
                target = bowl
    plate = plates[0]
    rest_z = objects[target]["pos"][2]
    plate_rest_z = objects[plate]["pos"][2]
    held = False
    yaw = state["eef_yaw"]

    # Pinch one wall: the bowl's full rim is wider than the open fingers.
    for attempt in range(3):
        if remaining() < 145:
            break
        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        best_score = -float("inf")
        direction = 0.0
        for index in range(12):
            angle = index * pi / 6.0
            px = bowl_pos[0] + 0.055 * cos(angle)
            py = bowl_pos[1] + 0.055 * sin(angle)
            clearance = 1.0
            for name in state["objects"]:
                if name != target:
                    other = state["objects"][name]["pos"]
                    clearance = min(clearance, hypot(px - other[0], py - other[1]))
            score = clearance - 0.12 * hypot(px - eef[0], py - eef[1])
            if score > best_score:
                best_score = score
                direction = angle

        if attempt == 2:
            direction += pi / 3.0
        radius = [0.043, 0.052, 0.040][attempt]
        height = [0.025, 0.012, 0.008][attempt]
        yaw = direction - pi / 2.0
        if attempt == 1:
            yaw = direction

        safe_z = max(bowl_pos[2], state["objects"][plate]["pos"][2]) + 0.16
        move([eef[0], eef[1], safe_z], yaw, "open", 25)
        gripper("open", 5)
        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        px = bowl_pos[0] + radius * cos(direction)
        py = bowl_pos[1] + radius * sin(direction)
        if not move([px, py, safe_z], yaw, "open", 30):
            continue
        move([px, py, bowl_pos[2] + height], yaw, "open", 35, 0.005)
        state = sdk.get_state()
        actual = state["eef_pos"]
        live_bowl = state["objects"][target]["pos"]
        if hypot(actual[0] - px, actual[1] - py) > 0.018:
            continue
        if abs(actual[2] - (bowl_pos[2] + height)) > 0.025:
            continue

        before = list(live_bowl)
        gripper("close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move([eef[0], eef[1], eef[2] + 0.09], yaw, "close", 30, 0.008)
        state = sdk.get_state()
        lifted = state["objects"][target]["pos"]
        if lifted[2] - before[2] > 0.045:
            held = True
            break
        gripper("open", 5)

    if not held:
        return {"status": "failed", "reason": "Rim grasp did not lift bowl"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    safe_z = max(eef[2], plate_pos[2] + 0.14 - offset[2])
    if not move([eef[0], eef[1], safe_z], yaw, "close", 25):
        return {"status": "failed", "reason": "Could not establish clearance"}

    state = sdk.get_state()
    plate_pos = state["objects"][plate]["pos"]
    if not move(
        [plate_pos[0] - offset[0], plate_pos[1] - offset[1], safe_z],
        yaw, "close", 45, 0.007
    ):
        return {"status": "failed", "reason": "Transfer incomplete"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    if bowl_pos[2] < rest_z + 0.04:
        return {"status": "failed", "reason": "Bowl slipped"}
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]

    # Preserve the bowl's resting origin height relative to the common table.
    release_z = rest_z + (plate_pos[2] - plate_rest_z) + 0.025
    destination = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        release_z - offset[2]
    ]
    move(destination, yaw, "close", 40, 0.006)
    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    if hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) > 0.035:
        return {"status": "failed", "reason": "Bowl not centered for release"}
    if bowl_pos[2] > release_z + 0.035:
        return {"status": "failed", "reason": "Bowl too high for release"}

    gripper("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, "open", 25)
    gripper("open", 10)
    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) < 0.045
    supported = -0.015 < bowl_pos[2] - plate_pos[2] < 0.07
    if centered and supported:
        return {"status": "done", "object": target, "destination": plate}
    return {"status": "failed", "reason": "Placement not verified"}
