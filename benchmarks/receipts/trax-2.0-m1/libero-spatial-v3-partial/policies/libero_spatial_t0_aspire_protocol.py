def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return min(450, state["max_steps"]) - state["steps_used"]

    def move(pos, yaw, grip, steps=30, tol=0.008):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(steps, budget), tol=tol
        )
        return result["reached"]

    def grip(action, steps=10):
        budget = remaining()
        if budget > 0:
            return sdk.set_gripper(action, steps=min(steps, budget))
        return None

    state = sdk.get_state()
    objects = state["objects"]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    bowls = [name for name in objects if "black_bowl" in name]
    if not plates or not ramekins or not bowls:
        return {"status": "failed", "reason": "Required objects unavailable"}

    plate_name = plates[0]
    plate = objects[plate_name]["pos"]
    ramekin = objects[ramekins[0]]["pos"]
    vx = ramekin[0] - plate[0]
    vy = ramekin[1] - plate[1]
    length = max(vx * vx + vy * vy, 0.000001)
    region = None
    for name in state["sites"]:
        if "between_plate_ramekin" in name:
            region = state["sites"][name]
            break

    target = bowls[0]
    best = 1000000.0
    for name in bowls:
        pos = objects[name]["pos"]
        t = ((pos[0] - plate[0]) * vx + (pos[1] - plate[1]) * vy) / length
        clipped = max(0.0, min(1.0, t))
        score = (
            (pos[0] - plate[0] - clipped * vx) ** 2
            + (pos[1] - plate[1] - clipped * vy) ** 2
            + 0.12 * length * (t - 0.5) ** 2
        )
        if t <= 0.0 or t >= 1.0:
            score += length
        if region is not None:
            score += (
                (pos[0] - region[0]) ** 2
                + (pos[1] - region[1]) ** 2
            )
        if score < best:
            best = score
            target = name

    initial_height = objects[target]["pos"][2]
    initial_plate_height = plate[2]
    base_yaw = state["eef_yaw"]
    held = False

    # Deep negative offsets can stop against the support before closing.
    # Try accessible grasp planes and verify attachment through actual motion.
    for attempt in range(3):
        if remaining() < 155:
            break

        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        yaw = base_yaw
        radial = 0.0
        height = 0.025
        if attempt == 1:
            height = 0.045
            yaw += pi / 2.0
        if attempt == 2:
            height = 0.025
            radial = 0.035

        clearance = max(eef[2], bowl[2] + 0.15)
        move([eef[0], eef[1], clearance], yaw, 1, 20)
        grip("open", 8)

        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        # Panda fingers close along the rotated local y axis.
        gx = bowl[0] - radial * sin(yaw)
        gy = bowl[1] + radial * cos(yaw)
        if not move([gx, gy, clearance], yaw, -1, 30):
            continue

        move([gx, gy, bowl[2] + 0.065], yaw, -1, 22)
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        gx = bowl[0] - radial * sin(yaw)
        gy = bowl[1] + radial * cos(yaw)
        gz = bowl[2] + height
        move([gx, gy, gz], yaw, -1, 22, 0.006)

        state = sdk.get_state()
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - gx, eef[1] - gy) > 0.025
            or eef[2] > gz + 0.035
        ):
            continue

        before = list(state["objects"][target]["pos"])
        grip("close", 16)
        state = sdk.get_state()
        start_eef = list(state["eef_pos"])
        move(
            [start_eef[0], start_eef[1], start_eef[2] + 0.055],
            yaw, 1, 22, 0.006
        )

        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        rise = bowl[2] - before[2]
        eef_rise = eef[2] - start_eef[2]
        if rise > 0.018 and rise > 0.45 * max(eef_rise, 0.001):
            previous_bowl = list(bowl)
            previous_eef = list(eef)
            move([eef[0], eef[1], eef[2] + 0.065], yaw, 1, 24)
            state = sdk.get_state()
            bowl = state["objects"][target]["pos"]
            eef = state["eef_pos"]
            relative_change = sqrt(sum(
                (
                    (bowl[i] - eef[i])
                    - (previous_bowl[i] - previous_eef[i])
                ) ** 2
                for i in range(3)
            ))
            if (
                bowl[2] - before[2] > 0.06
                and relative_change < 0.025
                and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.10
            ):
                held = True
                break

    if not held:
        return {"status": "failed", "reason": "No stable bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    travel_z = max(eef[2], plate[2] + 0.15 - offset[2])
    move([eef[0], eef[1], travel_z], yaw, 1, 18)

    move(
        [plate[0] - offset[0], plate[1] - offset[1], travel_z],
        yaw, 1, 40
    )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < initial_height + 0.04:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    resting_offset = max(0.018, initial_height - initial_plate_height + 0.01)
    for stage in range(2):
        if remaining() < 32:
            break
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        desired_height = plate[2] + resting_offset
        desired_height += 0.045 if stage == 0 else 0.008
        move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2] + desired_height - bowl[2],
            ],
            yaw, 1, 25, 0.006
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035:
        return {"status": "failed", "reason": "Placement alignment incomplete"}

    grip("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, -1, 22)
    grip("open", 12)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and plate[2] - 0.015 < bowl[2] < plate[2] + resting_offset + 0.025
    ):
        return {"status": "done", "object": target}
    return {"status": "failed", "reason": "Bowl did not settle on plate"}
