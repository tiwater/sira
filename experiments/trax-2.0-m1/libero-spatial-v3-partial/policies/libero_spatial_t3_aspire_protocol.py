def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return state["max_steps"] - state["steps_used"]

    def move(position, yaw, grip, steps=35, tolerance=0.012):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            position,
            yaw=yaw,
            gripper=grip,
            max_steps=min(steps, budget),
            tol=tolerance,
        )
        return result["reached"]

    def gripper(action, steps=12):
        budget = remaining()
        if budget <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, budget))
        return True

    def distance(a, b):
        return sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))

    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    boxes = [
        name for name in objects
        if "cookie" in name
    ]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not boxes or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    bowl_name = bowls[0]
    best = 1000000.0
    for name in bowls:
        bowl = objects[name]["pos"]
        for box_name in boxes:
            box = objects[box_name]["pos"]
            score = hypot(bowl[0] - box[0], bowl[1] - box[1])
            if bowl[2] <= box[2]:
                score += 0.3
            if score < best:
                best = score
                bowl_name = name

    plate_name = plates[0]
    initial_yaw = state["eef_yaw"]
    held = False

    # Keep a reachable wrist orientation. A circular bowl does not require
    # matching its object-frame yaw.
    for attempt in range(4):
        if remaining() < 145:
            break

        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        eef = state["eef_pos"]
        yaw = initial_yaw
        if attempt == 3:
            yaw += pi / 2.0

        clearance = bowl[2] + 0.135
        move(
            [eef[0], eef[1], max(eef[2], clearance)],
            yaw, "close" if attempt else "open", 22,
        )
        gripper("open", 7)

        # Try the narrow lower body first, then pinch a single rim wall.
        radial_offset = 0.0
        height_offset = 0.012
        if attempt == 1:
            radial_offset = 0.043
            height_offset = 0.035
        elif attempt == 2:
            radial_offset = -0.043
            height_offset = 0.025
        elif attempt == 3:
            radial_offset = 0.043
            height_offset = 0.03

        dx = -sin(yaw) * radial_offset
        dy = cos(yaw) * radial_offset
        approach = [bowl[0] + dx, bowl[1] + dy, clearance]
        move(approach, yaw, "open", 30)

        state = sdk.get_state()
        eef = state["eef_pos"]
        if hypot(eef[0] - approach[0], eef[1] - approach[1]) > 0.03:
            continue

        bowl = list(state["objects"][bowl_name]["pos"])
        target = [
            bowl[0] + dx,
            bowl[1] + dy,
            bowl[2] + height_offset,
        ]
        move(target, yaw, "open", 28, 0.008)

        state = sdk.get_state()
        eef = state["eef_pos"]
        # Contact can prevent move_to from reporting reached. Judge the
        # actual pose before discarding an otherwise useful grasp.
        if (
            hypot(eef[0] - target[0], eef[1] - target[1]) > 0.028
            or abs(eef[2] - target[2]) > 0.045
        ):
            continue

        baseline = list(state["objects"][bowl_name]["pos"])
        gripper("close", 16)
        state = sdk.get_state()
        eef = list(state["eef_pos"])
        move([eef[0], eef[1], eef[2] + 0.105], yaw, "close", 28, 0.012)

        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        if (
            bowl[2] > baseline[2] + 0.045
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.10
        ):
            held = True
            break

    if not held:
        return {"status": "failed", "reason": "No verified bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    safe_height = max(bowl[2], plate[2] + 0.16)

    move(
        [eef[0], eef[1], safe_height - offset[2]],
        yaw, "close", 20,
    )
    move(
        [
            plate[0] - offset[0],
            plate[1] - offset[1],
            safe_height - offset[2],
        ],
        yaw, "close", 45, 0.012,
    )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    current_offset = [bowl[i] - eef[i] for i in range(3)]
    if distance(current_offset, offset) > 0.045:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    for correction in range(2):
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.012:
            break
        move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2],
            ],
            yaw, "close", 18, 0.008,
        )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035:
        return {"status": "failed", "reason": "Could not align bowl with plate"}

    eef = state["eef_pos"]
    move(
        [
            eef[0] + plate[0] - bowl[0],
            eef[1] + plate[1] - bowl[1],
            eef[2] + plate[2] + 0.045 - bowl[2],
        ],
        yaw, "close", 30, 0.008,
    )

    # Release above the support surface instead of forcing the bowl through it.
    if remaining() < 10:
        return {"status": "failed", "reason": "Insufficient release budget"}
    gripper("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.12], yaw, "open", 24)
    gripper("open", 12)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and -0.015 < bowl[2] - plate[2] < 0.065
    ):
        return {"status": "done", "object": bowl_name, "target": plate_name}
    return {"status": "failed", "reason": "Bowl did not settle on plate"}
