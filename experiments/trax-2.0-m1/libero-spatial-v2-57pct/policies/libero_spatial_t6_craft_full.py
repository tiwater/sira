def policy_move(sdk, pos, yaw, grip, limit=50, tol=0.012):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining <= 0 or limit <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = min(450, state["max_steps"]) - state["steps_used"]
    if remaining > 0:
        sdk.set_gripper(action, steps=min(steps, remaining))


def segment_distance(point, start, end):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    fraction = 0.0
    if length_squared > 0.000001:
        fraction = max(
            0.0,
            min(
                1.0,
                ((point[0] - start[0]) * dx
                 + (point[1] - start[1]) * dy) / length_squared
            )
        )
    return hypot(
        point[0] - start[0] - fraction * dx,
        point[1] - start[1] - fraction * dy
    )


def free_space_angle(state, target_name, tried):
    center = state["objects"][target_name]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != target_name:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site_name in state["sites"]:
            if name in site_name:
                obstacles.append(state["sites"][site_name])

    candidates = []
    for index in range(72):
        angle = 2.0 * pi * index / 72.0
        # A parallel-jaw pinch repeats after pi, so retry a distinct axis.
        if any(
            abs(sin(angle - previous)) < sin(pi / 6.0)
            for previous in tried
        ):
            continue

        direction = [cos(angle), sin(angle)]
        entry = [
            center[0] + 0.10 * direction[0],
            center[1] + 0.10 * direction[1]
        ]
        inner = [
            center[0] + 0.025 * direction[0],
            center[1] + 0.025 * direction[1]
        ]
        jaw_a = [
            center[0] + 0.039 * direction[0],
            center[1] + 0.039 * direction[1]
        ]
        jaw_b = [
            center[0] - 0.039 * direction[0],
            center[1] - 0.039 * direction[1]
        ]
        clearance = 1000.0
        for obstacle in obstacles:
            clearance = min(
                clearance,
                segment_distance(obstacle, inner, entry),
                segment_distance(obstacle, jaw_a, jaw_b)
            )
        candidates.append((clearance, -index, angle))
    if candidates:
        return max(candidates)[2]
    return 0.0


def contact_move(sdk, target, yaw, limit):
    state = sdk.get_state()
    # Preserve closure, lift verification and the existing placement sequence.
    available = min(450, state["max_steps"]) - state["steps_used"] - 194
    if available <= 0:
        return False
    return policy_move(
        sdk, target, yaw, "open", min(limit, available), 0.009
    )


def run_policy(sdk):
    state = sdk.get_state()
    language = state["task_language"]
    objects = state["objects"]
    sites = state["sites"]
    fixtures = state["fixtures"]
    bowls = [name for name in objects if "black_bowl" in name]
    cookies = [name for name in objects if "cookie" in name]
    plates = [name for name in objects if "plate" in name]

    if not bowls or not cookies or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}
    if "next to" not in language or "cookie" not in language:
        return {"status": "failed", "reason": "Unsupported spatial relation"}

    relation_sites = [
        name for name in sites
        if "next_to" in name and ("box" in name or "cookie" in name)
    ]
    box_sites = [
        name for name in sites
        if ("box_region" in name or "cookie_region" in name)
        and "next_to" not in name
    ]
    candidates = []
    for candidate_name in bowls:
        bowl = objects[candidate_name]["pos"]
        for cookie_name in cookies:
            cookie = objects[cookie_name]["pos"]
            score = (
                hypot(bowl[0] - cookie[0], bowl[1] - cookie[1])
                + 0.5 * abs(bowl[2] - cookie[2])
            )
            if relation_sites:
                score += 4.0 * min(
                    hypot(bowl[0] - sites[name][0], bowl[1] - sites[name][1])
                    + 0.5 * abs(bowl[2] - sites[name][2])
                    for name in relation_sites
                )
            if box_sites:
                score += min(
                    hypot(cookie[0] - sites[name][0], cookie[1] - sites[name][1])
                    for name in box_sites
                )
            for fixture_name in fixtures:
                for site_name in sites:
                    if fixture_name in site_name and (
                        "cook_region" in site_name
                        or "burner" in site_name
                        or "top_region" in site_name
                        or "middle_region" in site_name
                        or "bottom_region" in site_name
                    ):
                        support = sites[site_name]
                        if (
                            hypot(bowl[0] - support[0], bowl[1] - support[1]) < 0.07
                            and abs(bowl[2] - support[2]) < 0.06
                        ):
                            score += 0.15
            candidates.append((score, candidate_name))
    bowl_name = min(candidates)[1]

    plate_sites = [
        name for name in sites
        if "plate_region" in name
        and "next_to" not in name and "between" not in name
    ]
    if plate_sites:
        plate_name = min(
            (
                min(
                    hypot(
                        objects[name]["pos"][0] - sites[site_name][0],
                        objects[name]["pos"][1] - sites[site_name][1]
                    )
                    for site_name in plate_sites
                ),
                name
            )
            for name in plates
        )[1]
    else:
        plate_name = min(
            (
                hypot(
                    objects[name]["pos"][0] - objects[bowl_name]["pos"][0],
                    objects[name]["pos"][1] - objects[bowl_name]["pos"][1]
                ),
                name
            )
            for name in plates
        )[1]

    # The only successful task-specific probe used a center pinch:
    # radius=0, z_offset=0, jaw_rel=0, measured yaw residual=0.001.
    radius_m = 0.0
    z_offset_m = 0.0
    jaw_rel_rad = 0.0
    tried = []
    held = False

    for attempt in range(3):
        state = sdk.get_state()
        remaining = min(450, state["max_steps"]) - state["steps_used"]
        if remaining < 245:
            break

        angle = free_space_angle(state, bowl_name, tried)
        tried.append(angle)
        yaw = angle + jaw_rel_rad + 0.001
        yaw = atan2(sin(yaw), cos(yaw))
        bowl = list(state["objects"][bowl_name]["pos"])
        eef = list(state["eef_pos"])
        transit_z = max(eef[2], bowl[2] + 0.16)

        for fixture_name in state["fixtures"]:
            for site_name in state["sites"]:
                if fixture_name in site_name:
                    landmark = state["sites"][site_name]
                    if segment_distance(landmark, eef, bowl) < 0.14:
                        transit_z = max(transit_z, landmark[2] + 0.07)

        # Fully open at clearance height; the previous eight-step opening
        # left only 0.058 m available before the next descent.
        policy_move(
            sdk, [eef[0], eef[1], transit_z],
            yaw, "open", 22, 0.018
        )
        policy_grip(sdk, "open", 18)
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])

        # Approach from the world-space sector selected against every
        # neighboring object and fixture, then converge to the center.
        entry = [
            bowl[0] + 0.075 * cos(angle),
            bowl[1] + 0.075 * sin(angle),
            transit_z
        ]
        contact_move(sdk, entry, yaw, 26)
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        contact_move(
            sdk,
            [bowl[0], bowl[1], bowl[2] + 0.085],
            yaw, 23
        )

        before = sdk.get_state()["objects"][bowl_name]["pos"][2]
        for descent in range(3):
            state = sdk.get_state()
            bowl = list(state["objects"][bowl_name]["pos"])
            target = [
                bowl[0] + radius_m * cos(angle),
                bowl[1] + radius_m * sin(angle),
                bowl[2] + z_offset_m
            ]
            contact_move(sdk, target, yaw, 12)
            state = sdk.get_state()
            eef = state["eef_pos"]
            live_bowl = state["objects"][bowl_name]["pos"]
            error = sqrt(sum(
                (eef[axis] - live_bowl[axis]) ** 2
                for axis in range(3)
            ))
            if error < 0.012:
                break

        # A contact-limited move may return False; always actuate and test
        # actual object motion instead of aborting on that convergence flag.
        policy_grip(sdk, "close", 16)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk,
            [eef[0], eef[1], max(eef[2] + 0.10, before + 0.13)],
            yaw, "close", 28, 0.012
        )
        state = sdk.get_state()
        lift = state["objects"][bowl_name]["pos"][2] - before
        if lift >= 0.03 and state["gripper_width"] < 0.05:
            policy_grip(sdk, "close", 4)
            state = sdk.get_state()
            if (
                state["objects"][bowl_name]["pos"][2] - before >= 0.03
                and state["gripper_width"] < 0.05
            ):
                held = True
                break
        policy_grip(sdk, "open", 18)

    if not held:
        return {"status": "failed", "reason": "Could not verify bowl pickup"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[axis] - eef[axis] for axis in range(3)]
    plate = state["objects"][plate_name]["pos"]
    carry_z = max(eef[2], plate[2] + 0.18 - offset[2])
    target = [plate[0] - offset[0], plate[1] - offset[1], carry_z]

    policy_move(sdk, target, yaw, "close", 60, 0.012)
    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if bowl[2] < plate[2] + 0.05:
        return {"status": "failed", "reason": "Bowl lost during transport"}
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.04:
        return {"status": "failed", "reason": "Plate approach incomplete"}

    eef = state["eef_pos"]
    offset = [bowl[axis] - eef[axis] for axis in range(3)]
    target = [
        plate[0] - offset[0],
        plate[1] - offset[1],
        plate[2] + 0.022 - offset[2]
    ]
    policy_move(sdk, target, yaw, "close", 45, 0.01)
    policy_grip(sdk, "open", 15)
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 25, 0.015
    )
    policy_grip(sdk, "open", 10)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    centered = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    seated = plate[2] - 0.015 <= bowl[2] <= plate[2] + 0.065
    released = state["gripper_width"] > 0.05
    if centered and seated and released:
        return {"status": "done", "object": bowl_name, "target": plate_name}
    return {"status": "failed", "reason": "Final placement could not be verified"}
