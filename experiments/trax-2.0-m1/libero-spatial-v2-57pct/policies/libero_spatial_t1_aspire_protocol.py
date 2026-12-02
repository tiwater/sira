def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return state["max_steps"] - state["steps_used"]

    def move(pos, yaw, grip, steps=40, tol=0.009):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(steps, budget), tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        budget = remaining()
        if budget <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, budget))
        return True

    state = sdk.get_state()
    bowls = []
    ramekins = []
    plates = []
    for name in state["objects"]:
        if "black_bowl" in name:
            bowls.append(name)
        if "ramekin" in name:
            ramekins.append(name)
        if "plate" in name:
            plates.append(name)
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    target = bowls[0]
    neighbor = ramekins[0]
    best = float("inf")
    for name in bowls:
        bowl = state["objects"][name]["pos"]
        for other in ramekins:
            ramekin = state["objects"][other]["pos"]
            distance = hypot(bowl[0] - ramekin[0], bowl[1] - ramekin[1])
            if distance < best:
                best = distance
                target = name
                neighbor = other

    bowl = state["objects"][target]["pos"]
    plate_name = plates[0]
    best = float("inf")
    for name in plates:
        plate = state["objects"][name]["pos"]
        distance = hypot(bowl[0] - plate[0], bowl[1] - plate[1])
        if distance < best:
            best = distance
            plate_name = name

    plate = state["objects"][plate_name]["pos"]
    resting_height = max(0.025, min(0.065, bowl[2] - plate[2] + 0.008))
    grasped = False
    yaw = state["eef_yaw"]

    # A centered closure can miss a wide, hollow bowl. Pinch one wall,
    # approaching the rim on the side away from the neighboring ramekin.
    for attempt in range(4):
        if remaining() < 145:
            break
        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        ramekin = state["objects"][neighbor]["pos"]
        angle = atan2(bowl[1] - ramekin[1], bowl[0] - ramekin[0])
        angle = angle + [0.0, 0.0, pi / 2, -pi / 2][attempt]
        radius = [0.040, 0.045, 0.038, 0.045][attempt]
        height = [0.008, -0.012, -0.008, 0.020][attempt]
        yaw = angle - pi / 2
        current_yaw = state["eef_yaw"]
        while yaw - current_yaw > pi / 2:
            yaw = yaw - pi
        while yaw - current_yaw < -pi / 2:
            yaw = yaw + pi

        clearance = max(bowl[2], state["objects"][plate_name]["pos"][2]) + 0.17
        for name in ramekins:
            clearance = max(clearance, state["objects"][name]["pos"][2] + 0.13)

        eef = state["eef_pos"]
        move([eef[0], eef[1], max(eef[2], clearance)],
             current_yaw, "open", 30)
        grip("open", 7)

        grasp_x = bowl[0] + radius * cos(angle)
        grasp_y = bowl[1] + radius * sin(angle)
        if not move([grasp_x, grasp_y, clearance], yaw, "open", 40):
            continue

        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        grasp_x = bowl[0] + radius * cos(angle)
        grasp_y = bowl[1] + radius * sin(angle)
        grasp_z = bowl[2] + height
        move([grasp_x, grasp_y, grasp_z], yaw, "open", 35, 0.005)
        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - grasp_x, eef[1] - grasp_y) > 0.018:
            continue
        if abs(eef[2] - grasp_z) > 0.025:
            continue

        grip("close", 15)
        state = sdk.get_state()
        baseline = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        move([eef[0], eef[1], eef[2] + 0.095], yaw, "close", 30, 0.008)
        state = sdk.get_state()
        lifted = state["objects"][target]["pos"]
        if lifted[2] - baseline[2] > 0.045:
            offset = [
                state["eef_pos"][i] - lifted[i] for i in range(3)
            ]
            eef = state["eef_pos"]
            move([eef[0], eef[1], max(clearance, eef[2] + 0.025)],
                 yaw, "close", 25)
            state = sdk.get_state()
            lifted = state["objects"][target]["pos"]
            new_offset = [
                state["eef_pos"][i] - lifted[i] for i in range(3)
            ]
            drift = sqrt(sum(
                (new_offset[i] - offset[i]) ** 2 for i in range(3)
            ))
            if lifted[2] - baseline[2] > 0.06 and drift < 0.025:
                grasped = True
                break
        grip("open", 8)

    if not grasped:
        return {"status": "failed", "reason": "No verified rim grasp", "target": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - bowl[i] for i in range(3)]
    transport_z = max(eef[2], plate[2] + 0.16 + offset[2])

    if not move(
        [plate[0] + offset[0], plate[1] + offset[1], transport_z],
        yaw, "close", 55, 0.008
    ):
        return {"status": "failed", "reason": "Transport incomplete", "target": target}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    current_offset = [eef[i] - bowl[i] for i in range(3)]
    if sqrt(sum((current_offset[i] - offset[i]) ** 2 for i in range(3))) > 0.04:
        return {"status": "failed", "reason": "Grasp lost during transport"}

    plate = state["objects"][plate_name]["pos"]
    placement = [
        plate[0] + current_offset[0],
        plate[1] + current_offset[1],
        plate[2] + resting_height + current_offset[2],
    ]
    move(placement, yaw, "close", 40, 0.006)
    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035:
        return {"status": "failed", "reason": "Placement alignment incomplete"}
    if bowl[2] > plate[2] + resting_height + 0.035:
        return {"status": "failed", "reason": "Placement descent incomplete"}

    if not grip("open", 16):
        return {"status": "failed", "reason": "No release budget"}
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.13], yaw, "open", 30)
    grip("open", 12)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.04
        and plate[2] - 0.015 < bowl[2] < plate[2] + 0.085
        and state["gripper_width"] > 0.04
        and state["eef_pos"][2] - bowl[2] > 0.08
    )
    return {
        "status": "done" if placed else "failed",
        "target": target,
        "placement_verified": placed,
    }
