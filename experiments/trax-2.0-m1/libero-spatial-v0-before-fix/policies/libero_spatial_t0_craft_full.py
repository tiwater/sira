def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects not found"}

    plate_name = plates[0]
    plate = objects[plate_name]["pos"]
    ramekin = objects[ramekins[0]]["pos"]
    vx = ramekin[0] - plate[0]
    vy = ramekin[1] - plate[1]
    length2 = max(vx * vx + vy * vy, 0.000001)
    regions = [
        name for name in state["sites"]
        if "between" in name and "plate" in name and "ramekin" in name
    ]

    def target_score(name):
        pos = objects[name]["pos"]
        t = ((pos[0] - plate[0]) * vx + (pos[1] - plate[1]) * vy) / length2
        projection = min(1.0, max(0.0, t))
        score = (
            (pos[0] - plate[0] - projection * vx) ** 2
            + (pos[1] - plate[1] - projection * vy) ** 2
            + 0.1 * length2 * (t - 0.5) ** 2
        )
        if regions:
            region = state["sites"][regions[0]]
            score += (pos[0] - region[0]) ** 2 + (pos[1] - region[1]) ** 2
        return score

    bowl_name = sorted(bowls, key=target_score)[0]
    initial_bowl_z = objects[bowl_name]["pos"][2]
    initial_plate_z = plate[2]
    limit = min(450, state["max_steps"])
    grasp_yaw = state["eef_yaw"]

    def remaining():
        return max(0, limit - sdk.get_state()["steps_used"])

    def move(pos, yaw, action, steps, tolerance=0.012):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=action,
            max_steps=budget, tol=tolerance
        )
        return result["reached"]

    def grip(action, steps):
        budget = min(steps, remaining())
        if budget > 0:
            sdk.set_gripper(action, steps=budget)

    def rim_target(current, height):
        pose = current["objects"][bowl_name]
        bowl = pose["pos"]
        angle = pose["yaw"]
        return [
            bowl[0] + 0.045 * cos(angle),
            bowl[1] + 0.045 * sin(angle),
            bowl[2] + height
        ]

    held = False
    lift_reference = initial_bowl_z
    for attempt in range(2):
        if remaining() < 225:
            break

        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        clearance = max(bowl[2], plate[2]) + 0.155

        move(
            [eef[0], eef[1], max(eef[2], clearance)],
            grasp_yaw, None, 24
        )
        grip("open", 8)
        state = sdk.get_state()
        target = rim_target(state, 0.0)
        move(
            [target[0], target[1], clearance],
            grasp_yaw, "open", 32,
            0.012 if attempt == 0 else 0.004
        )

        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - target[0], eef[1] - target[1]) > 0.025:
            continue

        if attempt == 0:
            target = rim_target(state, 0.065)
            move(target, grasp_yaw, "open", 20, 0.010)
            move(
                [target[0], target[1], target[2] - 0.053],
                grasp_yaw, "open", 26, 0.008
            )
        else:
            move(rim_target(state, 0.065), grasp_yaw, "open", 18, 0.004)

            # Align above the rim before entering contact. Keep the empirically
            # successful local X offset; do not search farther out on the bowl.
            state = sdk.get_state()
            target = rim_target(state, 0.040)
            move(target, grasp_yaw, "open", 12, 0.003)

            state = sdk.get_state()
            target = rim_target(state, 0.024)
            move(target, grasp_yaw, "open", 12, 0.003)

            state = sdk.get_state()
            target = rim_target(state, 0.012)
            move(target, grasp_yaw, "open", 12, 0.003)

            state = sdk.get_state()
            target = rim_target(state, 0.012)
            eef = state["eef_pos"]
            lateral_error = hypot(eef[0] - target[0], eef[1] - target[1])
            contact_height = eef[2] - state["objects"][bowl_name]["pos"][2]

            if lateral_error > 0.006 or contact_height > 0.030:
                # Correct contact deflection with an open, upward retreat,
                # then realign before descending again.
                move(
                    [eef[0], eef[1], max(eef[2], target[2] + 0.043)],
                    grasp_yaw, "open", 8, 0.004
                )
                state = sdk.get_state()
                target = rim_target(state, 0.055)
                move(target, grasp_yaw, "open", 8, 0.003)
                state = sdk.get_state()
                target = rim_target(state, 0.012)
                move(target, grasp_yaw, "open", 14, 0.003)

        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        target = rim_target(state, 0.012)
        eef = state["eef_pos"]
        lateral_error = hypot(eef[0] - target[0], eef[1] - target[1])
        height = eef[2] - bowl[2]
        if (
            lateral_error > (0.025 if attempt == 0 else 0.012)
            or height > (0.080 if attempt == 0 else 0.055)
            or height < -0.020
        ):
            continue

        lift_reference = bowl[2]
        grip("close", 16 if attempt == 0 else 20)
        state = sdk.get_state()
        eef = state["eef_pos"]

        if attempt == 0:
            move(
                [eef[0], eef[1], eef[2] + 0.100],
                grasp_yaw, "close", 30
            )
        else:
            lift_start = eef[2]
            move(
                [eef[0], eef[1], lift_start + 0.035],
                grasp_yaw, "close", 12, 0.005
            )
            state = sdk.get_state()
            bowl = state["objects"][bowl_name]["pos"]
            if (
                state["gripper_width"] >= 0.005
                or bowl[2] - lift_reference >= 0.012
            ):
                eef = state["eef_pos"]
                move(
                    [eef[0], eef[1], lift_start + 0.100],
                    grasp_yaw, "close", 22, 0.008
                )

        state = sdk.get_state()
        lifted = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        width = state["gripper_width"]
        held = (
            lifted[2] - lift_reference >= 0.030
            and 0.005 <= width <= 0.060
            and hypot(lifted[0] - eef[0], lifted[1] - eef[1]) < 0.090
        )
        if held:
            break

        if lifted[2] > lift_reference + 0.015:
            move(
                [eef[0], eef[1],
                 eef[2] - (lifted[2] - lift_reference) + 0.008],
                grasp_yaw, "close", 18
            )
        grip("open", 8)

    if not held:
        return {"status": "failed", "reason": "Rim grasp failed lift and width verification"}

    def placement_move(pos, steps, tolerance):
        budget = min(steps, max(0, remaining() - 38))
        if budget <= 0:
            return False
        return move(pos, grasp_yaw, "close", budget, tolerance)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    safe_z = max(initial_bowl_z, plate[2]) + 0.100
    if bowl[2] < safe_z - 0.006:
        placement_move(
            [eef[0], eef[1], eef[2] + safe_z - bowl[2]],
            20, 0.006
        )

    for segment in range(3):
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        error = hypot(plate[0] - bowl[0], plate[1] - bowl[1])
        if error <= 0.008:
            break
        if remaining() < 85:
            break
        offset = [bowl[i] - eef[i] for i in range(3)]
        distance = min(error, 0.075)
        fraction = distance / max(error, 0.000001)
        placement_move(
            [
                eef[0] + fraction * (plate[0] - bowl[0]),
                eef[1] + fraction * (plate[1] - bowl[1]),
                max(eef[2], safe_z - offset[2])
            ],
            24, 0.005
        )

        current = sdk.get_state()
        current_bowl = current["objects"][bowl_name]["pos"]
        current_eef = current["eef_pos"]
        offset_change = sqrt(sum(
            (current_bowl[i] - current_eef[i] - offset[i]) ** 2
            for i in range(3)
        ))
        if (
            current_bowl[2] < lift_reference + 0.025
            or (
                current["gripper_width"] < 0.005
                and offset_change > 0.040
            )
        ):
            return {"status": "failed", "reason": "Object no longer follows gripper"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.008:
        placement_move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2]
            ],
            18, 0.004
        )

    for seating_height in [0.040, 0.018, 0.008]:
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        expected_z = plate[2] + initial_bowl_z - initial_plate_z
        lateral_error = hypot(bowl[0] - plate[0], bowl[1] - plate[1])
        if lateral_error > 0.025:
            return {"status": "failed", "reason": "Plate alignment not reached"}
        if remaining() <= 38:
            break
        target_z = expected_z + seating_height
        placement_move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2] + min(0.0, target_z - bowl[2])
            ],
            22 if seating_height == 0.040 else 14,
            0.004
        )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    expected_z = plate[2] + initial_bowl_z - initial_plate_z
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025
        or bowl[2] > expected_z + 0.045
        or bowl[2] < expected_z - 0.020
        or remaining() < 30
    ):
        return {"status": "failed", "reason": "Seating pose not reached"}

    grip("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move(
        [eef[0], eef[1], eef[2] + 0.100],
        grasp_yaw, "open", min(18, max(0, remaining() - 8)), 0.010
    )
    grip("open", min(8, remaining()))

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    expected_z = plate[2] + initial_bowl_z - initial_plate_z
    aligned = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.035
    settled = expected_z - 0.015 <= bowl[2] <= expected_z + 0.040
    released = state["gripper_width"] > 0.050
    clear = state["eef_pos"][2] - bowl[2] > 0.060
    success = aligned and settled and released and clear
    return {
        "status": "done" if success else "failed",
        "object": bowl_name,
        "reason": "Placement pose verified" if success else "Placement verification failed"
    }
