def policy_move(sdk, pos, yaw, gripper, limit=45, tol=0.012):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0 or limit <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=gripper,
        max_steps=min(limit, remaining), tol=tol,
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def approach_move(sdk, pos, yaw, grip, limit, tol=0.012):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - 167
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def free_space_angle(state, bowl, previous):
    center = state["objects"][bowl]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != bowl:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site in state["sites"]:
            if name in site:
                obstacles.append(state["sites"][site])

    best_angle = 0.0
    best_score = -float("inf")
    for index in range(72):
        angle = 2.0 * pi * index / 72
        distinct = True
        for used_angle in previous:
            difference = 0.5 * abs(atan2(
                sin(2.0 * (angle - used_angle)),
                cos(2.0 * (angle - used_angle)),
            ))
            if difference < pi / 6.0:
                distinct = False
        if not distinct:
            continue

        # The successful grasp is centered. Score the surrounding approach
        # corridor to choose its world-frame direction, not a rim offset.
        clearance = float("inf")
        for distance in [0.025, 0.05, 0.075, 0.10]:
            x = center[0] + distance * cos(angle)
            y = center[1] + distance * sin(angle)
            for point in obstacles:
                clearance = min(clearance, hypot(x - point[0], y - point[1]))
        if not obstacles:
            clearance = 1.0
        if clearance > best_score:
            best_score = clearance
            best_angle = angle
    return best_angle


def run_policy(sdk):
    state = sdk.get_state()
    language = state["task_language"].lower()
    if "bowl" not in language or "plate" not in language or "next to" not in language:
        return {"status": "failed", "reason": "Unsupported spatial relation"}

    objects = state["objects"]
    plates = sorted([name for name in objects if "plate" in name.lower()])
    bowls = sorted([
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ])
    if not plates or not bowls:
        return {"status": "failed", "reason": "Required objects unavailable"}

    regions = sorted([
        name for name in state["sites"]
        if "next_to_plate" in name.lower()
    ])
    plate = plates[0]
    bowl = bowls[0]
    best_score = float("inf")
    for plate_name in plates:
        plate_pos = objects[plate_name]["pos"]
        for bowl_name in bowls:
            bowl_pos = objects[bowl_name]["pos"]
            separation = hypot(
                bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1],
            )
            score = separation + abs(bowl_pos[2] - plate_pos[2])
            if regions:
                score = min([
                    sqrt(sum(
                        (bowl_pos[index] - state["sites"][region][index]) ** 2
                        for index in range(3)
                    ))
                    for region in regions
                ]) + 0.1 * separation
            if score < best_score:
                best_score = score
                plate = plate_name
                bowl = bowl_name

    held = False
    previous = []
    starting_z = objects[bowl]["pos"][2]
    yaw = state["eef_yaw"]

    for attempt in range(3):
        state = sdk.get_state()
        available = state["max_steps"] - state["steps_used"] - 167
        if available < 85:
            break

        angle = free_space_angle(state, bowl, previous)
        previous.append(angle)
        # Probe-supported radius=0, z_offset=0, jaw_rel=0.
        desired_yaw = angle - 0.001
        yaw = state["eef_yaw"] + 0.5 * atan2(
            sin(2.0 * (desired_yaw - state["eef_yaw"])),
            cos(2.0 * (desired_yaw - state["eef_yaw"])),
        )
        bowl_pos = list(state["objects"][bowl]["pos"])
        eef = state["eef_pos"]
        clearance = max(
            bowl_pos[2] + 0.15,
            state["objects"][plate]["pos"][2] + 0.15,
        )
        path_x = bowl_pos[0] - eef[0]
        path_y = bowl_pos[1] - eef[1]
        path_squared = path_x * path_x + path_y * path_y
        for fixture in state["fixtures"]:
            points = [state["fixtures"][fixture]["pos"]]
            for site in state["sites"]:
                if fixture in site:
                    points.append(state["sites"][site])
            for point in points:
                fraction = 0.0
                if path_squared > 0.000001:
                    fraction = max(0.0, min(1.0, (
                        (point[0] - eef[0]) * path_x
                        + (point[1] - eef[1]) * path_y
                    ) / path_squared))
                if hypot(
                    point[0] - eef[0] - fraction * path_x,
                    point[1] - eef[1] - fraction * path_y,
                ) < 0.12:
                    clearance = max(clearance, point[2] + 0.10)

        policy_grip(sdk, "open", 10)
        approach_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            state["eef_yaw"], "open", 18, 0.012,
        )
        # Finish yaw alignment above contact before descending.
        approach_move(
            sdk, [bowl_pos[0], bowl_pos[1], clearance],
            yaw, "open", 32, 0.004,
        )
        state = sdk.get_state()
        bowl_pos = list(state["objects"][bowl]["pos"])
        starting_z = bowl_pos[2]
        approach_move(
            sdk, [bowl_pos[0], bowl_pos[1], bowl_pos[2] + 0.065],
            yaw, "open", 20, 0.004,
        )

        # Reacquire the center during descent; a single stalled move left
        # the baseline 46–56 mm from the target before closure.
        for refinement in range(4):
            state = sdk.get_state()
            available = state["max_steps"] - state["steps_used"] - 167
            if available <= 34:
                break
            bowl_pos = list(state["objects"][bowl]["pos"])
            approach_move(
                sdk, bowl_pos, yaw, "open",
                min(10, available - 34), 0.003,
            )
            state = sdk.get_state()
            bowl_pos = state["objects"][bowl]["pos"]
            eef = state["eef_pos"]
            if sqrt(sum(
                (eef[index] - bowl_pos[index]) ** 2
                for index in range(3)
            )) < 0.008:
                break

        # Actuate despite contact-limited convergence; width alone never
        # establishes a grasp.
        policy_grip(sdk, "close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.09],
            yaw, "close", 20, 0.008,
        )
        state = sdk.get_state()
        lift = state["objects"][bowl]["pos"][2] - starting_z
        if lift >= 0.03 and state["gripper_width"] < 0.05:
            held = True
            break

        if lift > 0.01:
            eef = state["eef_pos"]
            approach_move(
                sdk, [eef[0], eef[1], eef[2] - lift],
                yaw, "close", 12, 0.012,
            )
        policy_grip(sdk, "open", 8)

    if not held:
        return {"status": "failed", "reason": "No verified narrow-pinch lift"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    grasp_offset = [eef[index] - bowl_pos[index] for index in range(3)]
    plate_pos = state["objects"][plate]["pos"]
    transit_z = max(eef[2], plate_pos[2] + grasp_offset[2] + 0.14)

    if not policy_move(
        sdk, [eef[0], eef[1], transit_z], yaw, "close", 25,
    ):
        return {"status": "failed", "reason": "Could not reach clearance"}

    if not policy_move(
        sdk,
        [
            plate_pos[0] + grasp_offset[0],
            plate_pos[1] + grasp_offset[1],
            transit_z,
        ],
        yaw, "close", 50,
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    eef = state["eef_pos"]
    plate_pos = state["objects"][plate]["pos"]
    if bowl_pos[2] - starting_z < 0.03:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    grasp_offset = [eef[index] - bowl_pos[index] for index in range(3)]
    release_pos = [
        plate_pos[0] + grasp_offset[0],
        plate_pos[1] + grasp_offset[1],
        plate_pos[2] + 0.025 + grasp_offset[2],
    ]
    if not policy_move(sdk, release_pos, yaw, "close", 45, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    if not policy_grip(sdk, "open", 15):
        return {"status": "failed", "reason": "Step budget exhausted"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, "open", 30)
    policy_grip(sdk, "open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    centered = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1],
    ) < 0.045
    settled = -0.015 <= bowl_pos[2] - plate_pos[2] <= 0.065
    if centered and settled:
        return {"status": "done", "object": bowl, "target": plate}
    return {
        "status": "failed",
        "reason": "Final bowl pose is not on the plate",
        "object": bowl,
    }
