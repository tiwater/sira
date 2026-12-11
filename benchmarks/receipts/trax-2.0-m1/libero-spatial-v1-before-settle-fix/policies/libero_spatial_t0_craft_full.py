def policy_move(sdk, pos, yaw, grip, limit=50, tol=0.008):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_gripper(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining > 0:
        return sdk.set_gripper(action, steps=min(steps, remaining))
    return {}


def policy_angle(state, target, tried):
    bowl = state["objects"][target]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != target:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site in state["sites"]:
            if name in site:
                obstacles.append(state["sites"][site])

    best_angle = None
    best_clearance = -1.0
    for index in range(360):
        angle = 2.0 * pi * index / 360.0
        distinct = True
        for previous in tried:
            separation = abs(atan2(sin(angle - previous), cos(angle - previous)))
            if separation < pi / 3.0:
                distinct = False
        if distinct:
            x = bowl[0] + 0.045 * cos(angle)
            y = bowl[1] + 0.045 * sin(angle)
            clearance = 1000000.0
            for obstacle in obstacles:
                clearance = min(
                    clearance, hypot(x - obstacle[0], y - obstacle[1])
                )
            if clearance > best_clearance:
                best_clearance = clearance
                best_angle = angle
    return best_angle, best_clearance


def policy_pose(state, name):
    if name in state["objects"]:
        return state["objects"][name]["pos"]
    return state["fixtures"][name]["pos"]


def run_policy(sdk):
    state = sdk.get_state()
    language = state["task_language"].lower()
    if not all(word in language for word in ["black", "bowl", "between", "plate", "ramekin"]):
        return {"status": "failed", "reason": "Unexpected task relation"}

    objects = state["objects"]
    entities = list(objects) + [
        name for name in state["fixtures"] if name not in objects
    ]
    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    plates = [name for name in entities if "plate" in name.lower()]
    ramekins = [name for name in entities if "ramekin" in name.lower()]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    regions = [
        state["sites"][name] for name in state["sites"]
        if all(word in name.lower() for word in ["between", "plate", "ramekin"])
    ]
    target = None
    plate = None
    best_score = 1000000.0
    for plate_name in plates:
        plate_pos = policy_pose(state, plate_name)
        for ramekin_name in ramekins:
            ramekin_pos = policy_pose(state, ramekin_name)
            vx = ramekin_pos[0] - plate_pos[0]
            vy = ramekin_pos[1] - plate_pos[1]
            length_squared = vx * vx + vy * vy
            if length_squared < 0.0001:
                continue
            for name in bowls:
                pos = objects[name]["pos"]
                t = (
                    (pos[0] - plate_pos[0]) * vx
                    + (pos[1] - plate_pos[1]) * vy
                ) / length_squared
                if t <= 0.0 or t >= 1.0:
                    continue
                perpendicular = hypot(
                    pos[0] - plate_pos[0] - t * vx,
                    pos[1] - plate_pos[1] - t * vy
                )
                score = perpendicular * perpendicular
                score += 0.1 * length_squared * (t - 0.5) ** 2
                if regions:
                    score += 0.25 * min(
                        (pos[0] - region[0]) ** 2
                        + (pos[1] - region[1]) ** 2
                        for region in regions
                    )
                if score < best_score:
                    best_score = score
                    target = name
                    plate = plate_name

    if target is None:
        return {"status": "failed", "reason": "No bowl satisfies between relation"}

    tried = []
    grasped = False
    measured_lift = 0.0
    for attempt in range(2):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        if remaining < 235:
            break

        policy_gripper(sdk, "open", 6)
        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        angle, clearance = policy_angle(state, target, tried)
        if angle is None:
            break
        tried.append(angle)

        yaw = state["eef_yaw"] + atan2(
            sin(angle - state["eef_yaw"]),
            cos(angle - state["eef_yaw"])
        )
        safe_z = max(bowl_pos[2], policy_pose(state, plate)[2]) + 0.15
        eef = state["eef_pos"]
        if eef[2] < safe_z - 0.02:
            policy_move(
                sdk, [eef[0], eef[1], safe_z],
                state["eef_yaw"], "open", 20, 0.02
            )

        policy_move(
            sdk,
            [
                bowl_pos[0] + 0.045 * cos(angle),
                bowl_pos[1] + 0.045 * sin(angle),
                safe_z,
            ],
            yaw, "open", 30, 0.015
        )
        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        contact = [
            bowl_pos[0] + 0.045 * cos(angle),
            bowl_pos[1] + 0.045 * sin(angle),
            bowl_pos[2] + 0.025,
        ]
        eef = state["eef_pos"]
        if hypot(eef[0] - contact[0], eef[1] - contact[1]) > 0.035:
            policy_move(
                sdk, [contact[0], contact[1], safe_z],
                yaw, "open", 18, 0.02
            )

        policy_move(sdk, contact, yaw, "open", 32, 0.006)
        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        contact = [
            bowl_pos[0] + 0.045 * cos(angle),
            bowl_pos[1] + 0.045 * sin(angle),
            bowl_pos[2] + 0.025,
        ]
        eef = state["eef_pos"]
        error = sqrt(sum((eef[i] - contact[i]) ** 2 for i in range(3)))
        if error > 0.01:
            policy_move(sdk, contact, yaw, "open", 12, 0.006)

        state = sdk.get_state()
        bowl_pos = list(state["objects"][target]["pos"])
        before_close_z = bowl_pos[2]
        policy_gripper(sdk, "close", 14)
        closed_state = sdk.get_state()
        closed_z = closed_state["objects"][target]["pos"][2]
        eef = closed_state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.13],
            yaw, "close", 30, 0.012
        )
        lifted = sdk.get_state()
        measured_lift = lifted["objects"][target]["pos"][2] - max(
            before_close_z, closed_z
        )
        if measured_lift >= 0.03:
            grasped = True
            break
        policy_gripper(sdk, "open", 6)

    if not grasped:
        return {
            "status": "failed",
            "reason": "No verified bowl lift",
            "lift_m": measured_lift,
            "attempts": len(tried),
        }

    # Downstream repair: limit transport increments and measure offset
    # after each increment instead of commanding one long lateral sweep.
    state = sdk.get_state()
    yaw = state["eef_yaw"]
    initial_offset = [
        state["objects"][target]["pos"][i] - state["eef_pos"][i]
        for i in range(3)
    ]
    if sqrt(sum(value * value for value in initial_offset)) > 0.18:
        return {"status": "failed", "reason": "Lift did not retain bowl"}

    carry_height = max(
        state["objects"][target]["pos"][2],
        policy_pose(state, plate)[2] + 0.095
    )
    previous_bowl = list(state["objects"][target]["pos"])
    previous_eef = list(state["eef_pos"])
    detached_count = 0

    for correction in range(32):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        bowl_pos = state["objects"][target]["pos"]
        plate_pos = policy_pose(state, plate)
        eef = state["eef_pos"]
        offset = [bowl_pos[i] - eef[i] for i in range(3)]
        separation = sqrt(sum(value * value for value in offset))
        bowl_motion = sqrt(sum(
            (bowl_pos[i] - previous_bowl[i]) ** 2 for i in range(3)
        ))
        hand_motion = sqrt(sum(
            (eef[i] - previous_eef[i]) ** 2 for i in range(3)
        ))
        if hand_motion > 0.012 and bowl_motion < 0.003:
            detached_count += 1
        else:
            detached_count = 0
        if separation > 0.20 or detached_count >= 2:
            return {"status": "failed", "reason": "Bowl detached during transport"}

        dx = plate_pos[0] - bowl_pos[0]
        dy = plate_pos[1] - bowl_pos[1]
        xy_error = hypot(dx, dy)
        if xy_error < 0.010 and bowl_pos[2] >= plate_pos[2] + 0.065:
            break
        if remaining <= 100:
            break

        previous_bowl = list(bowl_pos)
        previous_eef = list(eef)
        dz = max(0.0, carry_height - bowl_pos[2])
        # Establish vertical clearance before applying lateral motion.
        if bowl_pos[2] < plate_pos[2] + 0.075:
            dx = 0.0
            dy = 0.0
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        scale = min(1.0, 0.025 / max(distance, 0.0001))
        destination = [
            eef[0] + scale * dx,
            eef[1] + scale * dy,
            eef[2] + scale * dz,
        ]
        policy_move(
            sdk, destination, yaw, "close",
            min(10, remaining - 100), 0.004
        )

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = policy_pose(state, plate)
    if hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) > 0.035:
        return {"status": "failed", "reason": "Bowl not aligned over plate"}

    # Reserve release and retreat time; stop descending once seated.
    for seating in range(9):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        bowl_pos = state["objects"][target]["pos"]
        plate_pos = policy_pose(state, plate)
        eef = state["eef_pos"]
        dx = plate_pos[0] - bowl_pos[0]
        dy = plate_pos[1] - bowl_pos[1]
        xy_error = hypot(dx, dy)
        height = bowl_pos[2] - plate_pos[2]
        if height <= 0.020 and xy_error < 0.014:
            break
        if remaining <= 42:
            break
        lateral_scale = min(1.0, 0.018 / max(xy_error, 0.0001))
        descent = min(0.025, max(0.0, height - 0.012))
        if xy_error > 0.020:
            descent = 0.0
        placement = [
            eef[0] + lateral_scale * dx,
            eef[1] + lateral_scale * dy,
            eef[2] - descent,
        ]
        policy_move(
            sdk, placement, yaw, "close",
            min(12, remaining - 42), 0.005
        )
        after = sdk.get_state()
        after_bowl = after["objects"][target]["pos"]
        after_plate = policy_pose(after, plate)
        after_error = hypot(
            after_bowl[0] - after_plate[0],
            after_bowl[1] - after_plate[1]
        )
        after_height = after_bowl[2] - after_plate[2]
        if (
            descent > 0.008
            and abs(after_bowl[2] - bowl_pos[2]) < 0.003
            and -0.015 < after_height < 0.045
            and after_error < 0.018
        ):
            break

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = policy_pose(state, plate)
    xy_error = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1])
    height = bowl_pos[2] - plate_pos[2]
    if xy_error > 0.035 or height > 0.065 or height < -0.015:
        return {
            "status": "failed",
            "reason": "Placement outside release envelope",
            "plate_alignment_error_m": xy_error,
            "height_m": height,
        }

    policy_gripper(sdk, "open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 20, 0.015
    )
    policy_gripper(sdk, "open", 10)

    state = sdk.get_state()
    bowl_pos = state["objects"][target]["pos"]
    plate_pos = policy_pose(state, plate)
    xy_error = hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1])
    height = bowl_pos[2] - plate_pos[2]
    placed = (
        xy_error < 0.045
        and -0.015 < height < 0.075
        and state["gripper_width"] > 0.05
    )
    return {
        "status": "done" if placed else "failed",
        "object": target,
        "plate_alignment_error_m": xy_error,
        "height_m": height,
        "verified_lift_m": measured_lift,
    }
