def policy_remaining(sdk):
    state = sdk.get_state()
    return max(0, min(450, state["max_steps"]) - state["steps_used"])


def policy_move(sdk, pos, yaw, grip, limit=35, tol=0.008):
    remaining = policy_remaining(sdk)
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_gripper(sdk, action, steps=12):
    remaining = policy_remaining(sdk)
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def policy_pose(state, name):
    site = name + "_default_site"
    if site in state["sites"]:
        return list(state["sites"][site])
    return list(state["objects"][name]["pos"])


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    plates = sorted([name for name in objects if "plate" in name])
    ramekins = sorted([name for name in objects if "ramekin" in name])
    bowls = sorted([name for name in objects if "black_bowl" in name])
    regions = sorted([
        name for name in sites if "between_plate_ramekin" in name
    ])
    if not plates or not ramekins or not bowls:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for plate_name in plates:
        plate = policy_pose(state, plate_name)
        for ramekin_name in ramekins:
            ramekin = policy_pose(state, ramekin_name)
            vx = ramekin[0] - plate[0]
            vy = ramekin[1] - plate[1]
            length_squared = vx * vx + vy * vy
            if length_squared < 0.000001:
                continue
            for bowl_name in bowls:
                bowl = policy_pose(state, bowl_name)
                t = ((bowl[0] - plate[0]) * vx
                     + (bowl[1] - plate[1]) * vy) / length_squared
                lateral_squared = (
                    (bowl[0] - plate[0] - t * vx) ** 2
                    + (bowl[1] - plate[1] - t * vy) ** 2
                )
                if t <= 0.0 or t >= 1.0 or lateral_squared > 0.0036:
                    continue
                region_name = None
                region_distance = 0.0
                if regions:
                    region_distance = 1000000.0
                    for name in regions:
                        region = sites[name]
                        distance = ((bowl[0] - region[0]) ** 2
                                    + (bowl[1] - region[1]) ** 2)
                        if distance < region_distance:
                            region_distance = distance
                            region_name = name
                score = lateral_squared + region_distance
                score += 0.03 * length_squared * (t - 0.5) ** 2
                candidates.append((
                    score, bowl_name, plate_name, ramekin_name,
                    region_name, t, sqrt(lateral_squared)
                ))

    if not candidates:
        return {"status": "failed", "reason": "No bowl satisfies between relation"}

    candidates = sorted(candidates)
    selected = candidates[0]
    target_name = selected[1]
    plate_name = selected[2]
    bowl = policy_pose(state, target_name)
    plate = policy_pose(state, plate_name)
    grounding = {
        "object": target_name,
        "object_site": target_name + "_default_site",
        "destination": plate_name,
        "destination_site": plate_name + "_default_site",
        "ramekin": selected[3],
        "region": selected[4],
        "segment_fraction": selected[5],
        "lateral_error_m": selected[6],
        "initial_object_pos": list(bowl),
        "initial_destination_pos": list(plate)
    }

    initial_yaw = state["eef_yaw"]
    original_height = bowl[2]
    grasped = False
    yaw = initial_yaw

    for attempt in range(3):
        if policy_remaining(sdk) < 155:
            break
        state = sdk.get_state()
        bowl = policy_pose(state, target_name)
        plate = policy_pose(state, plate_name)
        eef = state["eef_pos"]
        clearance = max(bowl[2], plate[2]) + 0.16
        policy_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            yaw, -1, 24, 0.012
        )
        policy_gripper(sdk, "open", 8)
        yaw = initial_yaw + (pi / 2.0 if attempt == 1 else 0.0)
        bowl = policy_pose(sdk.get_state(), target_name)
        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance],
            yaw, -1, 38, 0.009
        ):
            continue

        height_offset = 0.045
        if attempt == 1:
            height_offset = 0.060
        if attempt == 2:
            height_offset = 0.030

        bowl = policy_pose(sdk.get_state(), target_name)
        policy_move(
            sdk, [bowl[0], bowl[1], bowl[2] + 0.085],
            yaw, -1, 20, 0.007
        )
        bowl = policy_pose(sdk.get_state(), target_name)
        grasp_pos = [bowl[0], bowl[1], bowl[2] + height_offset]
        policy_move(sdk, grasp_pos, yaw, -1, 26, 0.005)
        state = sdk.get_state()
        eef = state["eef_pos"]
        bowl = policy_pose(state, target_name)
        if (hypot(eef[0] - bowl[0], eef[1] - bowl[1]) > 0.015
                or abs(eef[2] - grasp_pos[2]) > 0.015):
            continue

        before = list(bowl)
        policy_gripper(sdk, "close", 16)
        eef = sdk.get_state()["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.065],
            yaw, 1, 25, 0.007
        )
        state = sdk.get_state()
        bowl = policy_pose(state, target_name)
        eef = state["eef_pos"]
        if (bowl[2] - before[2] > 0.035
                and state["gripper_width"] > 0.010
                and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.060):
            policy_move(
                sdk, [eef[0], eef[1], max(clearance, eef[2] + 0.055)],
                yaw, 1, 22, 0.009
            )
            state = sdk.get_state()
            bowl = policy_pose(state, target_name)
            if bowl[2] - before[2] > 0.070:
                grasped = True
                break

    if not grasped:
        return {
            "status": "failed",
            "reason": "Grounded bowl did not follow lift",
            "grounding": grounding
        }

    for stage in range(3):
        if policy_remaining(sdk) < 32:
            return {
                "status": "failed",
                "reason": "Insufficient placement budget",
                "grounding": grounding
            }
        state = sdk.get_state()
        bowl = policy_pose(state, target_name)
        plate = policy_pose(state, plate_name)
        eef = state["eef_pos"]
        offset = [bowl[i] - eef[i] for i in range(3)]
        height = plate[2] + 0.13
        if stage == 1:
            height = plate[2] + 0.065
        if stage == 2:
            height = plate[2] + 0.030
        target_z = height - offset[2]
        if stage == 0:
            target_z = max(eef[2], target_z)
        elif hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025:
            return {
                "status": "failed",
                "reason": "Transport alignment failed",
                "grounding": grounding
            }
        policy_move(
            sdk,
            [plate[0] - offset[0], plate[1] - offset[1], target_z],
            yaw, 1, min(35, policy_remaining(sdk) - 27), 0.006
        )
        state = sdk.get_state()
        bowl = policy_pose(state, target_name)
        if stage == 0 and bowl[2] < original_height + 0.045:
            return {
                "status": "failed",
                "reason": "Bowl slipped during transport",
                "grounding": grounding
            }

    state = sdk.get_state()
    bowl = policy_pose(state, target_name)
    plate = policy_pose(state, plate_name)
    grounding["release_object_pos"] = list(bowl)
    grounding["release_destination_pos"] = list(plate)
    if (hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025
            or bowl[2] > plate[2] + 0.055
            or bowl[2] < plate[2] - 0.020
            or policy_remaining(sdk) < 20):
        return {
            "status": "failed",
            "reason": "Release pose not reached",
            "grounding": grounding
        }

    policy_gripper(sdk, "open", 10)
    eef = sdk.get_state()["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.10],
        yaw, -1, 20, 0.010
    )
    policy_gripper(sdk, "open", 8)
    state = sdk.get_state()
    bowl = policy_pose(state, target_name)
    plate = policy_pose(state, plate_name)
    if (hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.035
            and plate[2] - 0.020 < bowl[2] < plate[2] + 0.060
            and state["gripper_width"] > 0.050):
        return {"status": "done", "object": target_name, "grounding": grounding}
    return {
        "status": "failed",
        "reason": "Final bowl pose outside plate",
        "grounding": grounding
    }
