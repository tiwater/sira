def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return state["max_steps"] - state["steps_used"]

    def move(target, yaw, grip, budget=40, tolerance=0.012):
        available = remaining()
        if available <= 0:
            return False
        sdk.move_to(
            target,
            yaw=yaw,
            gripper=grip,
            max_steps=min(budget, available),
            tol=tolerance,
        )
        state = sdk.get_state()
        return sqrt(sum(
            (state["eef_pos"][i] - target[i]) ** 2 for i in range(3)
        )) < max(tolerance, 0.022)

    def grip(action, steps=12):
        available = remaining()
        if available <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, available))
        return True

    state = sdk.get_state()
    bowls = [
        name for name in state["objects"]
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    plates = [
        name for name in state["objects"]
        if "plate" in name.lower()
    ]
    if not bowls or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    bowl = bowls[0]
    plate = plates[0]
    best_distance = float("inf")
    for candidate_plate in plates:
        reference = state["objects"][candidate_plate]["pos"]
        for site_name in state["sites"]:
            if "next_to_plate" in site_name.lower():
                reference = state["sites"][site_name]
                break
        for candidate_bowl in bowls:
            pos = state["objects"][candidate_bowl]["pos"]
            distance = hypot(pos[0] - reference[0], pos[1] - reference[1])
            if distance < best_distance:
                best_distance = distance
                bowl = candidate_bowl
                plate = candidate_plate

    base_yaw = state["eef_yaw"]
    held = False
    support_z = state["objects"][bowl]["pos"][2]
    yaw = base_yaw

    # Previous attempts barely displaced the bowl. Grasp its narrower lower
    # body, and verify a small lift before spending steps on transport.
    heights = [-0.018, -0.032, 0.002]
    for attempt in range(3):
        if remaining() < 155:
            break

        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        support_z = pos[2]
        yaw = base_yaw + (pi / 2 if attempt == 1 else 0.0)
        eef = state["eef_pos"]
        clearance = max(
            pos[2] + 0.105,
            state["objects"][plate]["pos"][2] + 0.105,
        )

        grip("open", 8)
        if eef[2] < clearance - 0.02:
            move([eef[0], eef[1], clearance], yaw, "open", 25, 0.018)

        move([pos[0], pos[1], clearance], yaw, "open", 40, 0.01)
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = state["eef_pos"]
        if hypot(eef[0] - pos[0], eef[1] - pos[1]) > 0.022:
            continue

        target = [pos[0], pos[1], pos[2] + heights[attempt]]
        move(target, yaw, "open", 40, 0.007)
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = state["eef_pos"]

        # Track any small displacement caused by the approach.
        if hypot(pos[0] - eef[0], pos[1] - eef[1]) > 0.009:
            move(
                [pos[0], pos[1], pos[2] + heights[attempt]],
                yaw, "open", 15, 0.007,
            )
            state = sdk.get_state()
            pos = list(state["objects"][bowl]["pos"])
            eef = state["eef_pos"]

        if (
            hypot(eef[0] - pos[0], eef[1] - pos[1]) > 0.022
            or eef[2] > pos[2] + 0.025
            or eef[2] < pos[2] - 0.055
        ):
            continue

        support_z = pos[2]
        grip("close", 18)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move(
            [eef[0], eef[1], eef[2] + 0.065],
            yaw, "close", 28, 0.009,
        )
        state = sdk.get_state()
        lifted = state["objects"][bowl]["pos"][2] - support_z

        if lifted > 0.032:
            eef = state["eef_pos"]
            move(
                [eef[0], eef[1], eef[2] + 0.055],
                yaw, "close", 22, 0.012,
            )
            state = sdk.get_state()
            if state["objects"][bowl]["pos"][2] > support_z + 0.065:
                held = True
                break

        # Put down a partial grasp before opening and retrying.
        if lifted > 0.012:
            state = sdk.get_state()
            eef = state["eef_pos"]
            pos = state["objects"][bowl]["pos"]
            move(
                [eef[0], eef[1], eef[2] + support_z - pos[2] + 0.005],
                yaw, "close", 18, 0.012,
            )
        grip("open", 8)

    if not held:
        return {"status": "failed", "reason": "No verified bowl lift"}

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - pos[i] for i in range(3)]
    transit_z = max(eef[2], plate_pos[2] + offset[2] + 0.12)
    move(
        [plate_pos[0] + offset[0], plate_pos[1] + offset[1], transit_z],
        yaw, "close", 50, 0.012,
    )

    for correction in range(2):
        state = sdk.get_state()
        pos = state["objects"][bowl]["pos"]
        plate_pos = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        dx = plate_pos[0] - pos[0]
        dy = plate_pos[1] - pos[1]
        if pos[2] < support_z + 0.035:
            return {"status": "failed", "reason": "Bowl slipped during transport"}
        if hypot(dx, dy) < 0.012:
            break
        move(
            [eef[0] + dx, eef[1] + dy, eef[2]],
            yaw, "close", 22, 0.008,
        )

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    if hypot(pos[0] - plate_pos[0], pos[1] - plate_pos[1]) > 0.03:
        return {"status": "failed", "reason": "Could not center bowl"}

    move(
        [
            eef[0] + plate_pos[0] - pos[0],
            eef[1] + plate_pos[1] - pos[1],
            eef[2] + plate_pos[2] + 0.035 - pos[2],
        ],
        yaw, "close", 38, 0.01,
    )

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    if (
        hypot(pos[0] - plate_pos[0], pos[1] - plate_pos[1]) > 0.035
        or pos[2] > plate_pos[2] + 0.08
    ):
        return {"status": "failed", "reason": "Placement pose not reached"}

    if not grip("open", 15):
        return {"status": "failed", "reason": "Step budget exhausted"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    move(
        [eef[0], eef[1], eef[2] + 0.11],
        yaw, "open", 25, 0.02,
    )
    grip("open", 12)

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    if (
        hypot(pos[0] - plate_pos[0], pos[1] - plate_pos[1]) < 0.04
        and -0.015 <= pos[2] - plate_pos[2] <= 0.065
    ):
        return {"status": "done", "object": bowl, "target": plate}
    return {"status": "failed", "reason": "Bowl did not settle on plate"}
