def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def distance(a, b):
        return sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))

    def move(target, yaw, gripper, steps, tolerance=0.012):
        budget = remaining()
        if budget > 0:
            sdk.move_to(
                target,
                yaw=yaw,
                gripper=gripper,
                max_steps=min(steps, budget),
                tol=tolerance,
            )
        return sdk.get_state()

    def grip(action, steps):
        if remaining() > 0:
            sdk.set_gripper(action, steps=min(steps, remaining()))
        return sdk.get_state()

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    supports = [name for name in objects if "ramekin" in name.lower()]
    plates = [name for name in objects if "plate" in name.lower()]
    if not bowls or not supports or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for bowl_name in bowls:
        for support_name in supports:
            bowl = objects[bowl_name]["pos"]
            support = objects[support_name]["pos"]
            lateral = hypot(bowl[0] - support[0], bowl[1] - support[1])
            score = lateral + (0.25 if bowl[2] <= support[2] else 0.0)
            candidates.append((score, bowl_name, support_name))
    selected = sorted(candidates)[0]
    bowl_name = selected[1]
    support_name = selected[2]
    plate_name = sorted(plates)[0]
    bowl = objects[bowl_name]["pos"]
    support = objects[support_name]["pos"]
    if hypot(bowl[0] - support[0], bowl[1] - support[1]) > 0.12:
        return {"status": "failed", "reason": "Supported bowl not identified"}

    initial_yaw = state["eef_yaw"]
    diagnostics = []
    grasped = False
    offset = None

    # The repeated descent stalls indicate contact above the requested
    # center pose. Grasp at the upper wall instead of forcing deeper.
    attempts = [
        (0.0, 0.052, initial_yaw),
        (0.040, 0.045, initial_yaw),
        (-0.040, 0.045, initial_yaw),
    ]

    for rim_offset, grasp_height, yaw in attempts:
        if remaining() < 155:
            break

        state = grip("open", 6)
        bowl = list(state["objects"][bowl_name]["pos"])
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        clearance = max(bowl[2] + 0.15, plate[2] + 0.17, eef[2])
        if eef[2] < clearance - 0.015:
            state = move([eef[0], eef[1], clearance], yaw, -1, 25)

        # Rim offsets follow the gripper's closing direction.
        dx = -sin(yaw) * rim_offset
        dy = cos(yaw) * rim_offset
        bowl = list(state["objects"][bowl_name]["pos"])
        state = move(
            [bowl[0] + dx, bowl[1] + dy, clearance],
            yaw, -1, 48,
        )
        bowl = list(state["objects"][bowl_name]["pos"])
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0] - dx, eef[1] - bowl[1] - dy) > 0.025:
            diagnostics.append({"phase": "approach", "reached": False})
            continue

        target = [bowl[0] + dx, bowl[1] + dy, bowl[2] + grasp_height]
        state = move(target, yaw, -1, 30, 0.008)
        eef = state["eef_pos"]
        bowl = state["objects"][bowl_name]["pos"]
        lateral = hypot(eef[0] - bowl[0] - dx, eef[1] - bowl[1] - dy)
        relative_height = eef[2] - bowl[2]
        diagnostics.append({
            "phase": "grasp_pose",
            "lateral_error": lateral,
            "relative_height": relative_height,
        })
        if lateral > 0.028 or not 0.025 < relative_height < 0.085:
            continue

        # Close at the measured contact pose, including modest vertical
        # convergence errors caused by the bowl or its support.
        state = grip("close", 12)
        before_bowl = list(state["objects"][bowl_name]["pos"])
        before_support = list(state["objects"][support_name]["pos"])
        before_eef = list(state["eef_pos"])
        before_offset = [before_bowl[i] - before_eef[i] for i in range(3)]

        state = move(
            [before_eef[0], before_eef[1], before_eef[2] + 0.105],
            yaw, 1, 30, 0.010,
        )
        bowl = list(state["objects"][bowl_name]["pos"])
        support = state["objects"][support_name]["pos"]
        eef = state["eef_pos"]
        current_offset = [bowl[i] - eef[i] for i in range(3)]
        rise = bowl[2] - before_bowl[2]
        support_rise = support[2] - before_support[2]
        relative_error = distance(current_offset, before_offset)
        diagnostics.append({
            "phase": "lift",
            "bowl_rise": rise,
            "support_rise": support_rise,
            "relative_error": relative_error,
        })
        if (
            rise > 0.045
            and rise - support_rise > 0.030
            and relative_error < 0.035
        ):
            grasped = True
            offset = current_offset
            break

        # Lower any partial grasp before opening and trying another rim.
        if rise > 0.025 or support_rise > 0.025:
            move(before_eef, yaw, 1, 20)
        grip("open", 6)

    if not grasped:
        return {
            "status": "failed",
            "reason": "No verified independent bowl grasp",
            "diagnostics": diagnostics,
        }

    state = sdk.get_state()
    eef = state["eef_pos"]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.14 - offset[2])
    if carry_z > eef[2] + 0.012:
        state = move([eef[0], eef[1], carry_z], yaw, 1, 20)

    plate = state["objects"][plate_name]["pos"]
    state = move(
        [plate[0] - offset[0], plate[1] - offset[1], carry_z],
        yaw, 1, min(65, max(1, remaining() - 55)), 0.010,
    )
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    plate = state["objects"][plate_name]["pos"]
    current_offset = [bowl[i] - eef[i] for i in range(3)]
    if distance(current_offset, offset) > 0.040:
        return {"status": "failed", "reason": "Grasp lost during transport"}

    lateral = hypot(bowl[0] - plate[0], bowl[1] - plate[1])
    if lateral > 0.025 and remaining() > 70:
        state = move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                carry_z,
            ],
            yaw, 1, 20, 0.008,
        )

    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035:
        return {"status": "failed", "reason": "Transport incomplete"}
    if remaining() < 35:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    current_offset = [bowl[i] - eef[i] for i in range(3)]
    state = move(
        [
            plate[0] - current_offset[0],
            plate[1] - current_offset[1],
            plate[2] + 0.040 - current_offset[2],
        ],
        yaw, 1, min(35, remaining() - 25), 0.008,
    )
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035
        or not 0.0 < bowl[2] - plate[2] < 0.085
    ):
        return {"status": "failed", "reason": "Release position not reached"}

    state = grip("open", 8)
    eef = state["eef_pos"]
    move(
        [eef[0], eef[1], eef[2] + 0.12],
        yaw, -1, min(25, max(1, remaining() - 6)), 0.015,
    )
    state = grip("open", 6)
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and -0.005 < bowl[2] - plate[2] < 0.065
        and state["eef_pos"][2] - bowl[2] > 0.065
    )
    return {
        "status": "done" if placed else "failed",
        "reason": "Placement verified" if placed else "Placement verification failed",
        "object": bowl_name,
        "target": plate_name,
        "diagnostics": diagnostics,
    }
