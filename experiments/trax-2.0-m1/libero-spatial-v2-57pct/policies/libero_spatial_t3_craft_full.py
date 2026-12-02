def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, grip, limit=45, tol=0.008):
        budget = min(limit, remaining())
        if budget < 1:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip, max_steps=budget, tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        budget = min(steps, remaining())
        if budget > 0:
            return sdk.set_gripper(action, steps=budget)
        return {"gripper_width": 0.0, "grasped_hint": False}

    def approach_move(pos, yaw, action, limit, tol=0.008):
        budget = min(limit, remaining() - 150)
        if budget < 1:
            return False
        return move(pos, yaw, action, budget, tol)

    def approach_grip(action, steps):
        budget = min(steps, remaining() - 150)
        if budget < 1:
            return False
        grip(action, budget)
        return True

    def angle_distance(a, b):
        return abs(atan2(sin(a - b), cos(a - b)))

    def rank_angles(state, target, radius, z_offset, tried):
        bowl = state["objects"][target]["pos"]
        neighbors = []
        for name in state["objects"]:
            if name != target:
                neighbors.append(state["objects"][name]["pos"])
        for name in state["fixtures"]:
            neighbors.append(state["fixtures"][name]["pos"])

        candidates = []
        for index in range(72):
            angle = 2.0 * pi * index / 72.0
            if any(angle_distance(angle, old) < pi / 4.0 for old in tried):
                continue
            ux = cos(angle)
            uy = sin(angle)
            clearance = 1000.0
            # The SDK exposes centers, not collision geometry. This is a
            # conservative sampled center-distance proxy, not mesh clearance.
            # Include every neighbor, including the bowl's supporting box.
            for neighbor in neighbors:
                for radial in [radius, radius + 0.025, radius + 0.05]:
                    for tangent in [-0.039, 0.0, 0.039]:
                        x = bowl[0] + radial * ux - tangent * uy
                        y = bowl[1] + radial * uy + tangent * ux
                        z = bowl[2] + z_offset
                        distance = sqrt(
                            (x - neighbor[0]) ** 2
                            + (y - neighbor[1]) ** 2
                            + (z - neighbor[2]) ** 2
                        )
                        clearance = min(clearance, distance)
            candidates.append((-clearance, angle))
        return sorted(candidates)

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    boxes = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not boxes or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    pairs = []
    for bowl_name in bowls:
        for box_name in boxes:
            bowl_pos = objects[bowl_name]["pos"]
            box_pos = objects[box_name]["pos"]
            score = hypot(
                bowl_pos[0] - box_pos[0], bowl_pos[1] - box_pos[1]
            ) + 0.25 * abs(bowl_pos[2] - box_pos[2])
            pairs.append((score, bowl_name, box_name))
    pairs = sorted(pairs)
    target = pairs[0][1]
    plate = plates[0]
    yaw = state["eef_yaw"]
    held = False
    tried = []
    verified_lift = 0.0

    for attempt in range(3):
        if remaining() < 235:
            break

        # Only use radius/height pairs that produced secure probe lifts.
        radius = 0.045 if attempt == 2 else 0.04
        z_offset = 0.025 if attempt == 2 else 0.02
        state = sdk.get_state()
        eef = list(state["eef_pos"])
        bowl_pos = state["objects"][target]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        travel_z = max(eef[2], bowl_pos[2] + 0.16, plate_pos[2] + 0.18)

        # Retract before opening or rotating after an unsuccessful contact.
        approach_move(
            [eef[0], eef[1], travel_z], yaw, "open", 25, 0.012
        )
        if not approach_grip("open", 8):
            break

        state = sdk.get_state()
        candidates = rank_angles(state, target, radius, z_offset, tried)
        if not candidates:
            break
        angle = candidates[0][1]
        tried.append(angle)
        # Successful probes used jaws perpendicular to the WORLD radial.
        desired_yaw = angle + pi / 2.0
        yaw = state["eef_yaw"] + atan2(
            sin(desired_yaw - state["eef_yaw"]),
            cos(desired_yaw - state["eef_yaw"])
        )
        bowl_pos = list(state["objects"][target]["pos"])
        grasp_x = bowl_pos[0] + radius * cos(angle)
        grasp_y = bowl_pos[1] + radius * sin(angle)
        approach_move(
            [grasp_x, grasp_y, travel_z], yaw, "open", 35, 0.010
        )

        state = sdk.get_state()
        if (
            hypot(state["eef_pos"][0] - grasp_x,
                  state["eef_pos"][1] - grasp_y) > 0.025
            or state["eef_pos"][2] < bowl_pos[2] + 0.08
        ):
            continue

        bowl_pos = list(state["objects"][target]["pos"])
        grasp = [
            bowl_pos[0] + radius * cos(angle),
            bowl_pos[1] + radius * sin(angle),
            bowl_pos[2] + z_offset
        ]
        approach_move(grasp, yaw, "open", 35, 0.008)
        state = sdk.get_state()
        eef = state["eef_pos"]
        xy_error = hypot(eef[0] - grasp[0], eef[1] - grasp[1])
        z_error = eef[2] - grasp[2]
        yaw_error = angle_distance(state["eef_yaw"], yaw)

        # Contact may prevent strict convergence. Use actual pose bounds
        # instead of aborting solely because move_to returned reached=False.
        if xy_error > 0.018 or z_error > 0.025 or z_error < -0.015:
            continue
        if yaw_error > 0.20 or remaining() < 195:
            continue

        before_z = state["objects"][target]["pos"][2]
        if not approach_grip("close", 14):
            break
        state = sdk.get_state()
        eef = list(state["eef_pos"])
        approach_move(
            [eef[0], eef[1], eef[2] + 0.10],
            yaw, "close", 30, 0.010
        )
        state = sdk.get_state()
        after = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        verified_lift = after[2] - before_z
        held = (
            verified_lift >= 0.03
            and state["gripper_width"] < 0.05
            and hypot(after[0] - eef[0], after[1] - eef[1]) < 0.08
        )
        if held:
            break

        # Return any fragile partial lift before releasing for another angle.
        if verified_lift > 0.012:
            approach_move(
                [eef[0], eef[1], eef[2] - verified_lift],
                yaw, "close", 18, 0.012
            )
        approach_grip("open", 8)

    if not held:
        return {
            "status": "failed",
            "reason": "Could not verify secure bowl lift",
            "lift_m": verified_lift,
            "attempts": len(tried)
        }

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    carry_z = max(eef[2], plate_pos[2] + 0.16 - offset[2])

    if not move([eef[0], eef[1], carry_z], yaw, "close", 25):
        return {"status": "failed", "reason": "Could not reach carry height"}

    if not move(
        [plate_pos[0] - offset[0], plate_pos[1] - offset[1], carry_z],
        yaw, "close", 50
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    plate_pos = state["objects"][plate]["pos"]
    if bowl_pos[2] < plate_pos[2] + 0.06:
        return {"status": "failed", "reason": "Bowl lost during transport"}

    offset = [bowl_pos[i] - eef[i] for i in range(3)]
    placement = [
        plate_pos[0] - offset[0],
        plate_pos[1] - offset[1],
        plate_pos[2] + 0.022 - offset[2]
    ]
    if remaining() < 45:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    if not move(placement, yaw, "close", 40, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    grip("open", 14)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, "open", 25)
    grip("open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) < 0.045
    settled = -0.015 < bowl_pos[2] - plate_pos[2] < 0.065
    released = state["gripper_width"] > 0.04
    return {
        "status": "done" if centered and settled and released else "failed",
        "target": target,
        "lift_m": verified_lift,
        "reason": "Placement verified" if centered and settled and released
                  else "Placement verification failed"
    }
