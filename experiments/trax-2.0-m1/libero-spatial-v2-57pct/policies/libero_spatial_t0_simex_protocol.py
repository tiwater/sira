def policy_move(sdk, pos, yaw, grip, limit=35, tol=0.006):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"] or result["pos_err_m"] <= 0.012


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted([name for name in objects if "black_bowl" in name])
    plates = sorted([name for name in objects if "plate" in name])
    ramekins = sorted([name for name in objects if "ramekin" in name])
    regions = sorted([
        name for name in sites
        if "between" in name and "plate" in name and "ramekin" in name
    ])
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for bowl_name in bowls:
        bowl = objects[bowl_name]["pos"]
        for plate_name in plates:
            plate = objects[plate_name]["pos"]
            for ramekin_name in ramekins:
                ramekin = objects[ramekin_name]["pos"]
                vx = ramekin[0] - plate[0]
                vy = ramekin[1] - plate[1]
                length2 = vx * vx + vy * vy
                if length2 < 0.0001:
                    continue
                fraction = (
                    (bowl[0] - plate[0]) * vx
                    + (bowl[1] - plate[1]) * vy
                ) / length2
                if fraction <= 0.0 or fraction >= 1.0:
                    continue
                perpendicular2 = (
                    (bowl[0] - plate[0] - fraction * vx) ** 2
                    + (bowl[1] - plate[1] - fraction * vy) ** 2
                )
                score = perpendicular2 + 0.05 * length2 * (fraction - 0.5) ** 2
                region_name = ""
                if regions:
                    region_distances = sorted([
                        (
                            (bowl[0] - sites[name][0]) ** 2
                            + (bowl[1] - sites[name][1]) ** 2,
                            name
                        )
                        for name in regions
                    ])
                    score += 4.0 * region_distances[0][0]
                    region_name = region_distances[0][1]
                candidates.append((score, bowl_name, plate_name, region_name))

    if not candidates:
        return {"status": "failed", "reason": "No bowl verified between landmarks"}

    candidates = sorted(candidates)
    target = candidates[0][1]
    destination = candidates[0][2]
    grounding = {
        "object": target,
        "destination": destination,
        "region": candidates[0][3],
        "initial_object_pos": list(objects[target]["pos"]),
        "initial_destination_pos": list(objects[destination]["pos"]),
    }

    held = False
    initial_z = objects[target]["pos"][2]
    yaw = state["eef_yaw"]

    # Object/default-site positions are reference points, not exposed rim heights.
    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 155:
            break
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][destination]["pos"]
        initial_z = bowl[2]
        clearance = max(bowl[2], plate[2]) + 0.17
        desired_yaw = state["objects"][target]["yaw"]
        if attempt == 1:
            desired_yaw += pi / 2.0
        yaw = state["eef_yaw"] + (
            (desired_yaw - state["eef_yaw"] + pi / 2.0) % pi - pi / 2.0
        )

        policy_grip(sdk, "open", 8)
        eef = sdk.get_state()["eef_pos"]
        if eef[2] < clearance - 0.01:
            if not policy_move(
                sdk, [eef[0], eef[1], clearance], yaw, "open", 30
            ):
                continue
        bowl = sdk.get_state()["objects"][target]["pos"]
        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance], yaw, "open", 35
        ):
            continue

        bowl = sdk.get_state()["objects"][target]["pos"]
        grasp = [bowl[0], bowl[1], bowl[2] + [0.045, 0.055, 0.032][attempt]]
        if not policy_move(sdk, grasp, yaw, "open", 35, 0.004):
            continue
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0], eef[1] - bowl[1]) > 0.012:
            continue

        policy_grip(sdk, "close", 18)
        eef = sdk.get_state()["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.07],
            yaw, "close", 28, 0.005
        )
        state = sdk.get_state()
        lifted = state["objects"][target]["pos"]
        if lifted[2] > initial_z + 0.035 and state["gripper_width"] > 0.01:
            eef = state["eef_pos"]
            policy_move(
                sdk,
                [eef[0], eef[1], eef[2] + max(0.0, clearance - lifted[2])],
                yaw, "close", 25
            )
            state = sdk.get_state()
            if state["objects"][target]["pos"][2] > initial_z + 0.075:
                held = True
                break

        policy_grip(sdk, "open", 8)

    if not held:
        return {
            "status": "failed",
            "reason": "Grounded target did not lift",
            "grounding": grounding,
        }

    for segment in range(6):
        state = sdk.get_state()
        remaining = state["max_steps"] - state["steps_used"]
        if remaining < 70:
            break
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][destination]["pos"]
        eef = state["eef_pos"]
        if bowl[2] < initial_z + 0.045:
            return {"status": "failed", "reason": "Target slipped", "grounding": grounding}
        dx = plate[0] - bowl[0]
        dy = plate[1] - bowl[1]
        distance = hypot(dx, dy)
        if distance < 0.006:
            break
        scale = min(1.0, 0.07 / max(distance, 0.0001))
        policy_move(
            sdk,
            [
                eef[0] + scale * dx,
                eef[1] + scale * dy,
                eef[2] + max(0.0, plate[2] + 0.12 - bowl[2]),
            ],
            yaw, "close", min(25, remaining - 65), 0.004
        )

    for stage in range(5):
        state = sdk.get_state()
        remaining = state["max_steps"] - state["steps_used"]
        bowl = state["objects"][target]["pos"]
        plate = state["objects"][destination]["pos"]
        eef = state["eef_pos"]
        if remaining < 34:
            break
        dx = plate[0] - bowl[0]
        dy = plate[1] - bowl[1]
        if hypot(dx, dy) > 0.025:
            policy_move(
                sdk, [eef[0] + dx, eef[1] + dy, eef[2]],
                yaw, "close", min(22, remaining - 30), 0.004
            )
            continue
        dz = plate[2] + 0.018 - bowl[2]
        if abs(dz) < 0.006 and hypot(dx, dy) < 0.012:
            break
        policy_move(
            sdk,
            [eef[0] + dx, eef[1] + dy, eef[2] + max(-0.04, dz)],
            yaw, "close", min(22, remaining - 30), 0.004
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][destination]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.022
        or not plate[2] - 0.015 <= bowl[2] <= plate[2] + 0.045
    ):
        return {"status": "failed", "reason": "Placement misaligned", "grounding": grounding}

    if not policy_grip(sdk, "open", 10):
        return {"status": "failed", "reason": "Release budget exhausted"}
    eef = sdk.get_state()["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.10],
        yaw, "open", 16, 0.01
    )
    policy_grip(sdk, "open", 4)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][destination]["pos"]
    success = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.035
        and plate[2] - 0.015 <= bowl[2] <= plate[2] + 0.055
        and state["gripper_width"] > 0.045
    )
    return {
        "status": "done" if success else "failed",
        "grounding": grounding,
        "final_object_pos": list(bowl),
        "final_destination_pos": list(plate),
    }
