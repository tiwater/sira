def remaining_steps(sdk):
    state = sdk.get_state()
    return max(0, min(450, state["max_steps"]) - state["steps_used"])


def move(sdk, position, yaw, grip, steps=35, tolerance=0.01):
    budget = remaining_steps(sdk)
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


def actuate(sdk, action, steps=12):
    budget = remaining_steps(sdk)
    if budget <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, budget))
    return True


def angle_difference(a, b):
    return atan2(sin(a - b), cos(a - b))


def select_target(state):
    objects = state["objects"]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    bowls = [name for name in objects if "black_bowl" in name]
    if not plates or not ramekins or not bowls:
        return None

    region = None
    for name in state["sites"]:
        if "between_plate_ramekin" in name:
            region = state["sites"][name]
            break

    best = None
    best_score = 1000000.0
    for plate_name in plates:
        plate = objects[plate_name]["pos"]
        for ramekin_name in ramekins:
            ramekin = objects[ramekin_name]["pos"]
            vx = ramekin[0] - plate[0]
            vy = ramekin[1] - plate[1]
            length_squared = max(vx * vx + vy * vy, 0.000001)
            for bowl_name in bowls:
                bowl = objects[bowl_name]["pos"]
                t = ((bowl[0] - plate[0]) * vx +
                     (bowl[1] - plate[1]) * vy) / length_squared
                clipped = min(1.0, max(0.0, t))
                score = (
                    (bowl[0] - plate[0] - clipped * vx) ** 2
                    + (bowl[1] - plate[1] - clipped * vy) ** 2
                    + 0.12 * length_squared * (t - 0.5) ** 2
                )
                if t <= 0.0 or t >= 1.0:
                    score += length_squared
                if region is not None:
                    score += hypot(
                        bowl[0] - region[0], bowl[1] - region[1]
                    ) ** 2
                if score < best_score:
                    best_score = score
                    best = [bowl_name, plate_name]
    return best


def free_space_angle(state, target_name, radius, attempted):
    bowl = state["objects"][target_name]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != target_name:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site_name in state["sites"]:
            if name in site_name:
                obstacles.append(state["sites"][site_name])

    # The SDK exposes positions, not collision extents. Maximize the minimum
    # planar distance to every exposed neighbor and fixture landmark.
    best_angle = None
    best_clearance = -1.0
    for index in range(180):
        angle = 2.0 * pi * index / 180.0
        distinct = True
        for previous in attempted:
            if abs(angle_difference(angle, previous)) < pi / 6.0:
                distinct = False
        if not distinct:
            continue
        x = bowl[0] + radius * cos(angle)
        y = bowl[1] + radius * sin(angle)
        clearance = 1000000.0
        for obstacle in obstacles:
            clearance = min(
                clearance, hypot(x - obstacle[0], y - obstacle[1])
            )
        if clearance > best_clearance:
            best_clearance = clearance
            best_angle = angle
    return best_angle


def aligned_yaw(angle, current):
    # Probe success: radial angle 3*pi/2, yaw 0, jaw-relative angle pi/2.
    yaw = angle + pi / 2.0
    best_yaw = yaw
    best_rotation = 1000000.0
    for turn in range(-4, 5):
        candidate = yaw + turn * pi
        rotation = abs(candidate - current)
        if rotation < best_rotation:
            best_rotation = rotation
            best_yaw = candidate
    return atan2(sin(best_yaw), cos(best_yaw))


def run_policy(sdk):
    state = sdk.get_state()
    selection = select_target(state)
    if selection is None:
        return {"status": "failed", "reason": "Required objects unavailable"}
    target_name, plate_name = selection
    initial_height = state["objects"][target_name]["pos"][2]
    attempted = []
    grasped = False
    yaw = state["eef_yaw"]
    lift_reference = initial_height

    for attempt in range(3):
        if remaining_steps(sdk) < 205:
            break

        # Both configurations are successful measured narrow rim pinches.
        radius = 0.04 if attempt < 2 else 0.045
        z_offset = 0.02 if attempt < 2 else 0.025
        state = sdk.get_state()
        bowl = state["objects"][target_name]["pos"]
        angle = free_space_angle(state, target_name, radius, attempted)
        if angle is None:
            break
        attempted.append(angle)
        yaw = aligned_yaw(angle, state["eef_yaw"])

        eef = state["eef_pos"]
        approach_z = max(bowl[2] + 0.14, eef[2])
        # Retreat vertically before rotating or moving laterally.
        move(sdk, [eef[0], eef[1], approach_z],
             state["eef_yaw"], -1, 24)
        actuate(sdk, "open", 6)

        state = sdk.get_state()
        bowl = state["objects"][target_name]["pos"]
        x = bowl[0] + radius * cos(angle)
        y = bowl[1] + radius * sin(angle)
        move(sdk, [x, y, approach_z], yaw, -1, 30, 0.012)
        state = sdk.get_state()
        if hypot(state["eef_pos"][0] - x, state["eef_pos"][1] - y) > 0.03:
            continue

        bowl = state["objects"][target_name]["pos"]
        contact = [
            bowl[0] + radius * cos(angle),
            bowl[1] + radius * sin(angle),
            bowl[2] + z_offset,
        ]
        move(sdk, contact, yaw, -1, 32, 0.008)

        # Contact can prevent the controller from reporting strict convergence.
        # Use measured position errors and still actuate at a reachable rim.
        state = sdk.get_state()
        bowl = state["objects"][target_name]["pos"]
        contact = [
            bowl[0] + radius * cos(angle),
            bowl[1] + radius * sin(angle),
            bowl[2] + z_offset,
        ]
        eef = state["eef_pos"]
        xy_error = hypot(eef[0] - contact[0], eef[1] - contact[1])
        z_error = abs(eef[2] - contact[2])
        if xy_error > 0.014 or z_error > 0.018:
            move(sdk, contact, yaw, -1, 10, 0.008)
            state = sdk.get_state()
            eef = state["eef_pos"]
            xy_error = hypot(eef[0] - contact[0], eef[1] - contact[1])
            z_error = abs(eef[2] - contact[2])
        if xy_error > 0.028 or z_error > 0.035:
            continue

        lift_reference = state["objects"][target_name]["pos"][2]
        actuate(sdk, "close", 12)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move(sdk, [eef[0], eef[1], eef[2] + 0.10], yaw, 1, 28)
        actuate(sdk, "close", 5)
        state = sdk.get_state()
        bowl = state["objects"][target_name]["pos"]
        eef = state["eef_pos"]
        if (
            bowl[2] - lift_reference >= 0.03
            and bowl[2] - initial_height >= 0.03
            and state["gripper_width"] < 0.05
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.09
        ):
            grasped = True
            break
        actuate(sdk, "open", 7)

    if not grasped:
        return {"status": "failed", "reason": "No verified narrow lifted grasp"}

    if remaining_steps(sdk) < 100:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    travel_z = max(eef[2], plate[2] + 0.13 - offset[2])

    move(sdk, [eef[0], eef[1], travel_z], yaw, 1, 18)
    destination = [plate[0] - offset[0], plate[1] - offset[1], travel_z]
    move(sdk, destination, yaw, 1, 36, 0.009)

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if bowl[2] - lift_reference < 0.03:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.018:
        move(
            sdk,
            [eef[0] + plate[0] - bowl[0],
             eef[1] + plate[1] - bowl[1], eef[2]],
            yaw, 1, 16, 0.008,
        )

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if (
        bowl[2] - lift_reference < 0.03
        or hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.03
    ):
        return {"status": "failed", "reason": "Bowl not securely above plate"}

    placement = [
        eef[0] + plate[0] - bowl[0],
        eef[1] + plate[1] - bowl[1],
        eef[2] + plate[2] + 0.025 - bowl[2],
    ]
    move(sdk, placement, yaw, 1, 30, 0.008)
    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.035
        or bowl[2] > plate[2] + 0.07
    ):
        return {"status": "failed", "reason": "Placement pose not reached"}

    actuate(sdk, "open", 10)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, -1, 22)
    actuate(sdk, "open", 8)

    state = sdk.get_state()
    bowl = state["objects"][target_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and plate[2] - 0.025 < bowl[2] < plate[2] + 0.065
    ):
        return {"status": "done", "object": target_name}
    return {"status": "failed", "reason": "Released bowl is outside plate"}
