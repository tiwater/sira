def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects missing"}

    plate_name = plates[0]
    plate = objects[plate_name]["pos"]
    ramekin = objects[ramekins[0]]["pos"]
    vx = ramekin[0] - plate[0]
    vy = ramekin[1] - plate[1]
    length2 = max(vx * vx + vy * vy, 0.000001)

    def selection_score(name):
        p = objects[name]["pos"]
        t = ((p[0] - plate[0]) * vx + (p[1] - plate[1]) * vy) / length2
        u = max(0.0, min(1.0, t))
        return (
            (p[0] - plate[0] - u * vx) ** 2
            + (p[1] - plate[1] - u * vy) ** 2
            + 0.15 * length2 * (t - 0.5) ** 2
        )

    bowl_name = sorted(bowls, key=selection_score)[0]
    initial_bowl = list(objects[bowl_name]["pos"])
    resting_difference = initial_bowl[2] - plate[2]
    limit = min(450, state["max_steps"])

    def remaining():
        return max(0, limit - sdk.get_state()["steps_used"])

    def move(pos, yaw, action, budget, tolerance=0.008):
        count = min(budget, remaining())
        if count > 0:
            sdk.move_to(
                pos, yaw=yaw, gripper=action,
                max_steps=count, tol=tolerance
            )
        return sdk.get_state()

    def grip(action, budget):
        count = min(budget, remaining())
        if count > 0:
            sdk.set_gripper(action, steps=count)
        return sdk.get_state()

    # Start with a centered grasp. For rim grasps, offset along the
    # Panda's finger-closing axis, which is local Y rather than local X.
    base_yaw = state["eef_yaw"]
    configurations = [
        (base_yaw, 0.0, 0.025),
        (base_yaw + pi / 2.0, 0.0, 0.005),
        (base_yaw, 0.040, 0.020),
        (base_yaw, -0.040, 0.005),
    ]
    held = False
    grasp_yaw = base_yaw

    for yaw, rim, height in configurations:
        if remaining() < 155:
            break

        state = sdk.get_state()
        eef = state["eef_pos"]
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        safe_z = max(bowl[2], plate[2]) + 0.14

        # Clear the rim before opening or changing the approach.
        state = move(
            [eef[0], eef[1], max(eef[2], safe_z)],
            state["eef_yaw"], "close", 16
        )
        state = grip("open", 7)
        bowl = state["objects"][bowl_name]["pos"]
        ox = -rim * sin(yaw)
        oy = rim * cos(yaw)
        state = move(
            [bowl[0] + ox, bowl[1] + oy, safe_z],
            yaw, "open", 24
        )
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0] - ox, eef[1] - bowl[1] - oy) > 0.02:
            continue

        state = move(
            [bowl[0] + ox, bowl[1] + oy, bowl[2] + 0.065],
            yaw, "open", 13, 0.006
        )
        bowl = state["objects"][bowl_name]["pos"]
        state = move(
            [bowl[0] + ox, bowl[1] + oy, bowl[2] + height],
            yaw, "open", 19, 0.005
        )

        # Contact can prevent exact pose convergence; test the grasp
        # physically instead of rejecting it from position error alone.
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0] - ox, eef[1] - bowl[1] - oy) > 0.03:
            continue

        before = list(bowl)
        state = grip("close", 13)
        eef = state["eef_pos"]
        state = move(
            [eef[0], eef[1], eef[2] + 0.065],
            yaw, "close", 19, 0.007
        )
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        if bowl[2] - before[2] < 0.025:
            continue

        previous_bowl = list(bowl)
        previous_eef = list(eef)
        state = move(
            [eef[0], eef[1], eef[2] + 0.035],
            yaw, "close", 12, 0.005
        )
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        tracking_error = sqrt(sum(
            ((bowl[i] - previous_bowl[i]) -
             (eef[i] - previous_eef[i])) ** 2
            for i in range(3)
        ))
        # A thin rim can be held with a nearly closed gripper.
        held = (
            bowl[2] - before[2] > 0.045
            and tracking_error < 0.018
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.10
        )
        if held:
            grasp_yaw = yaw
            break

    if not held:
        grip("open", 5)
        return {"status": "failed", "reason": "No verified bowl lift"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    desired_bowl_z = plate[2] + resting_difference + 0.13
    transport_z = max(eef[2], desired_bowl_z - offset[2])

    state = move(
        [eef[0], eef[1], transport_z],
        grasp_yaw, "close", 15
    )
    plate = state["objects"][plate_name]["pos"]
    state = move(
        [plate[0] - offset[0], plate[1] - offset[1], transport_z],
        grasp_yaw, "close", 32, 0.007
    )

    for correction in range(3):
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        if bowl[2] < initial_bowl[2] + 0.025:
            return {"status": "failed", "reason": "Bowl slipped"}
        error = hypot(bowl[0] - plate[0], bowl[1] - plate[1])
        if error < 0.012 or remaining() < 65:
            break
        state = move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2],
            ],
            grasp_yaw, "close", 10, 0.005
        )

    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.03:
        return {"status": "failed", "reason": "Plate alignment failed"}

    for clearance in [0.055, 0.020]:
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        target_z = plate[2] + resting_difference + clearance
        budget = min(20, max(0, remaining() - 27))
        state = move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2] + target_z - bowl[2],
            ],
            grasp_yaw, "close", budget, 0.006
        )

    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    expected_z = plate[2] + resting_difference
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035
        or bowl[2] > expected_z + 0.065
        or remaining() < 18
    ):
        return {"status": "failed", "reason": "Release pose not reached"}

    state = grip("open", 9)
    eef = state["eef_pos"]
    state = move(
        [eef[0], eef[1], eef[2] + 0.11],
        grasp_yaw, "open", min(17, max(0, remaining() - 7))
    )
    state = grip("open", min(7, remaining()))
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    expected_z = plate[2] + resting_difference
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.035
        and expected_z - 0.015 <= bowl[2] <= expected_z + 0.05
        and state["gripper_width"] > 0.05
    )
    return {
        "status": "done" if placed else "failed",
        "object": bowl_name,
        "reason": "Placement verified" if placed else "Placement not verified",
    }
