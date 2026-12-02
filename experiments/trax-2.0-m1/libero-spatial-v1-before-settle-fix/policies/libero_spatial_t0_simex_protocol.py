def policy_remaining(sdk):
    state = sdk.get_state()
    return max(0, min(450, state["max_steps"]) - state["steps_used"])


def policy_move(sdk, position, yaw, grip, steps=35, tol=0.008):
    remaining = policy_remaining(sdk)
    if remaining <= 0:
        return False
    sdk.move_to(position, yaw=yaw, gripper=grip,
                max_steps=min(remaining, steps), tol=tol)
    actual = sdk.get_state()["eef_pos"]
    return sum((actual[i] - position[i]) ** 2 for i in range(3)) < 0.0004


def policy_gripper(sdk, action, steps=15):
    remaining = policy_remaining(sdk)
    if remaining > 0:
        return sdk.set_gripper(action, steps=min(remaining, steps))
    return {}


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted(n for n in objects
                   if "black" in n.lower() and "bowl" in n.lower())
    plates = sorted(n for n in objects if "plate" in n.lower())
    ramekins = sorted(n for n in objects if "ramekin" in n.lower())
    regions = sorted(n for n in sites
                     if "between" in n.lower()
                     and "plate" in n.lower()
                     and "ramekin" in n.lower())
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for plate in plates:
        p = objects[plate]["pos"]
        for ramekin in ramekins:
            r = objects[ramekin]["pos"]
            vx = r[0] - p[0]
            vy = r[1] - p[1]
            length = vx * vx + vy * vy
            if length < 0.000001:
                continue
            for bowl in bowls:
                b = objects[bowl]["pos"]
                t = ((b[0] - p[0]) * vx + (b[1] - p[1]) * vy) / length
                perpendicular = hypot(b[0] - p[0] - t * vx,
                                      b[1] - p[1] - t * vy)
                score = perpendicular ** 2 + 0.02 * length * (t - 0.5) ** 2
                if not 0.0 < t < 1.0:
                    score += 1.0
                region_name = ""
                region_error = 0.0
                if regions:
                    distances = sorted(
                        (hypot(b[0] - sites[n][0], b[1] - sites[n][1]), n)
                        for n in regions
                    )
                    region_error, region_name = distances[0]
                    score += region_error ** 2
                candidates.append((score, bowl, plate, ramekin,
                                   region_name, t, perpendicular, region_error))
    if not candidates:
        return {"status": "failed", "reason": "No valid object relation"}

    candidates = sorted(candidates)
    selected = candidates[0]
    target = selected[1]
    plate = selected[2]
    grounding = {
        "object": target,
        "plate": plate,
        "ramekin": selected[3],
        "region": selected[4],
        "segment_fraction": selected[5],
        "distance_from_segment_m": selected[6],
        "distance_from_region_m": selected[7],
        "initial_object_pos": list(objects[target]["pos"]),
        "initial_plate_pos": list(objects[plate]["pos"]),
    }
    if not 0.0 < selected[5] < 1.0 or selected[6] > 0.075:
        return {"status": "failed", "reason": "Ambiguous between relation",
                "grounding": grounding}

    original_height = objects[target]["pos"][2]
    resting_difference = original_height - objects[plate]["pos"][2]
    initial_yaw = state["eef_yaw"]
    attempts = []
    grasped = False

    for attempt in range(2):
        if policy_remaining(sdk) < 185:
            break
        state = sdk.get_state()
        b = list(state["objects"][target]["pos"])
        p = state["objects"][plate]["pos"]
        e = list(state["eef_pos"])
        yaw = initial_yaw + attempt * pi / 2.0
        safe_z = max(b[2], p[2]) + 0.18
        policy_gripper(sdk, "open", 10)
        policy_move(sdk, [e[0], e[1], max(e[2], safe_z)],
                    yaw, "open", 25)
        policy_move(sdk, [b[0], b[1], safe_z], yaw, "open", 35)
        b = list(sdk.get_state()["objects"][target]["pos"])
        policy_move(sdk, [b[0], b[1], b[2] + 0.085],
                    yaw, "open", 25)
        b = list(sdk.get_state()["objects"][target]["pos"])
        grasp_height = 0.045 if attempt == 0 else 0.030
        policy_move(sdk, [b[0], b[1], b[2] + grasp_height],
                    yaw, "open", 30, 0.005)
        state = sdk.get_state()
        e = state["eef_pos"]
        b = state["objects"][target]["pos"]
        if hypot(e[0] - b[0], e[1] - b[1]) > 0.018:
            attempts.append({"attempt": attempt, "reason": "Alignment failed"})
            continue

        before = list(b)
        closure = policy_gripper(sdk, "close", 20)
        e = list(sdk.get_state()["eef_pos"])
        policy_move(sdk, [e[0], e[1], e[2] + 0.065],
                    yaw, "close", 25)
        state = sdk.get_state()
        rise = state["objects"][target]["pos"][2] - before[2]
        attempts.append({"attempt": attempt, "probe_lift_m": rise,
                         "closure": closure,
                         "grasp_height_offset_m": grasp_height})
        if rise < 0.025:
            policy_gripper(sdk, "open", 8)
            continue

        e = list(state["eef_pos"])
        policy_move(sdk, [e[0], e[1], max(e[2], safe_z)],
                    yaw, "close", 25)
        state = sdk.get_state()
        if state["objects"][target]["pos"][2] - before[2] >= 0.065:
            grasped = True
            break
        policy_gripper(sdk, "open", 8)

    if not grasped:
        return {"status": "failed", "reason": "Selected bowl did not lift",
                "grounding": grounding, "attempts": attempts}

    state = sdk.get_state()
    b = state["objects"][target]["pos"]
    e = state["eef_pos"]
    p = state["objects"][plate]["pos"]
    offset = [b[i] - e[i] for i in range(3)]
    transit_z = max(e[2], p[2] + 0.14 - offset[2])
    policy_move(sdk, [e[0], e[1], transit_z], yaw, "close", 20)
    policy_move(sdk, [p[0] - offset[0], p[1] - offset[1], transit_z],
                yaw, "close", 40)

    for clearance in [0.065, 0.032, 0.015]:
        if policy_remaining(sdk) < 48:
            break
        state = sdk.get_state()
        b = state["objects"][target]["pos"]
        p = state["objects"][plate]["pos"]
        e = state["eef_pos"]
        if abs((b[2] - e[2]) - offset[2]) > 0.04:
            return {"status": "failed", "reason": "Bowl lost during transfer",
                    "grounding": grounding, "attempts": attempts}
        desired_z = p[2] + max(0.012, resting_difference + clearance)
        policy_move(sdk,
                    [e[0] + p[0] - b[0], e[1] + p[1] - b[1],
                     e[2] + desired_z - b[2]],
                    yaw, "close", 24, 0.005)

    state = sdk.get_state()
    b = state["objects"][target]["pos"]
    p = state["objects"][plate]["pos"]
    error = hypot(b[0] - p[0], b[1] - p[1])
    if error > 0.025 or b[2] - p[2] > 0.065:
        return {"status": "failed", "reason": "Placement approach incomplete",
                "grounding": grounding, "attempts": attempts,
                "plate_alignment_error_m": error}

    policy_gripper(sdk, "open", 15)
    e = list(sdk.get_state()["eef_pos"])
    policy_move(sdk, [e[0], e[1], e[2] + 0.12],
                yaw, "open", 25)
    policy_gripper(sdk, "open", 10)
    state = sdk.get_state()
    b = state["objects"][target]["pos"]
    p = state["objects"][plate]["pos"]
    error = hypot(b[0] - p[0], b[1] - p[1])
    height = b[2] - p[2]
    return {
        "status": "done" if error < 0.04 and -0.015 < height < 0.075 else "failed",
        "grounding": grounding,
        "attempts": attempts,
        "plate_alignment_error_m": error,
        "height_above_plate_m": height,
        "final_object_pos": list(b),
        "final_plate_pos": list(p),
    }
