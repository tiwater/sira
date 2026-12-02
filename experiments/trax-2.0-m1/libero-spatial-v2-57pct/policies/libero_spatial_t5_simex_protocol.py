def policy_pose(state, name):
    return list(state["objects"][name]["pos"])


def policy_move(sdk, pos, yaw, grip, limit=40, tol=0.008, reserve=0):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"] - reserve
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_grip(sdk, action, steps=12):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining < steps:
        return False
    sdk.set_gripper(action, steps=steps)
    return True


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted(
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    )
    ramekins = sorted(name for name in objects if "ramekin" in name.lower())
    plates = sorted(name for name in objects if "plate" in name.lower())
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for bowl_name in bowls:
        bowl = policy_pose(state, bowl_name)
        for ramekin_name in ramekins:
            support = policy_pose(state, ramekin_name)
            distance = hypot(bowl[0] - support[0], bowl[1] - support[1])
            height = bowl[2] - support[2]
            if distance < 0.065 and 0.008 < height < 0.11:
                candidates.append((
                    distance + 0.2 * abs(height - 0.035),
                    bowl_name, ramekin_name
                ))
    candidates = sorted(candidates)
    if not candidates:
        return {"status": "failed", "reason": "No black bowl above a ramekin"}
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.008:
        return {"status": "failed", "reason": "Ambiguous source grounding"}

    bowl_name = candidates[0][1]
    ramekin_name = candidates[0][2]
    plate_name = plates[0]
    if len(plates) > 1:
        region = sites.get("main_table_plate_region")
        if region is None:
            return {"status": "failed", "reason": "Ambiguous target plate"}
        ranked = sorted(
            (hypot(objects[name]["pos"][0] - region[0],
                   objects[name]["pos"][1] - region[1]), name)
            for name in plates
        )
        if ranked[1][0] - ranked[0][0] < 0.02:
            return {"status": "failed", "reason": "Ambiguous target grounding"}
        plate_name = ranked[0][1]

    grounding = {
        "source": bowl_name,
        "support": ramekin_name,
        "target": plate_name,
        "source_pos": policy_pose(state, bowl_name),
        "support_pos": policy_pose(state, ramekin_name),
        "target_pos": policy_pose(state, plate_name),
        "source_site": sites.get(bowl_name + "_default_site"),
        "target_site": sites.get(plate_name + "_default_site"),
        "target_region": sites.get("main_table_plate_region"),
    }
    for name in [bowl_name, plate_name]:
        site = sites.get(name + "_default_site")
        pos = policy_pose(state, name)
        if site is not None:
            if sqrt(sum((site[i] - pos[i]) ** 2 for i in range(3))) > 0.025:
                return {
                    "status": "failed",
                    "reason": "Object and default site disagree",
                    "grounding": grounding,
                }

    initial_yaw = state["eef_yaw"]
    attempts = []
    grasped = False
    heights = [0.012, -0.002, 0.025]

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 185:
            break
        bowl = policy_pose(state, bowl_name)
        plate = policy_pose(state, plate_name)
        yaw = initial_yaw if attempt < 2 else initial_yaw + pi / 2
        clearance = max(bowl[2], plate[2]) + 0.13
        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            yaw, None, 30, 0.012
        )
        policy_grip(sdk, "open", 8)
        policy_move(
            sdk, [bowl[0], bowl[1], clearance],
            yaw, -1, 45, 0.008
        )
        state = sdk.get_state()
        bowl = policy_pose(state, bowl_name)
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0], eef[1] - bowl[1]) > 0.018:
            attempts.append({"reason": "Pregrasp alignment failed"})
            continue

        policy_move(
            sdk, [bowl[0], bowl[1], bowl[2] + 0.055],
            yaw, -1, 22, 0.006
        )
        state = sdk.get_state()
        bowl = policy_pose(state, bowl_name)
        grasp_z = bowl[2] + heights[attempt]
        policy_move(
            sdk, [bowl[0], bowl[1], grasp_z],
            yaw, -1, 30, 0.004
        )
        contact = sdk.get_state()
        bowl = policy_pose(contact, bowl_name)
        eef = contact["eef_pos"]
        if (
            hypot(eef[0] - bowl[0], eef[1] - bowl[1]) > 0.018
            or abs(eef[2] - grasp_z) > 0.02
        ):
            attempts.append({
                "reason": "Grasp approach blocked",
                "eef_pos": list(eef),
                "bowl_pos": bowl,
                "desired_z": grasp_z,
            })
            continue

        policy_grip(sdk, "close", 14)
        before = sdk.get_state()
        before_bowl = policy_pose(before, bowl_name)
        before_support = policy_pose(before, ramekin_name)
        before_eef = list(before["eef_pos"])
        policy_move(
            sdk, [before_eef[0], before_eef[1], before_eef[2] + 0.075],
            yaw, 1, 27, 0.006
        )
        lifted = sdk.get_state()
        bowl = policy_pose(lifted, bowl_name)
        support = policy_pose(lifted, ramekin_name)
        bowl_rise = bowl[2] - before_bowl[2]
        eef_rise = lifted["eef_pos"][2] - before_eef[2]
        support_rise = support[2] - before_support[2]
        attempts.append({
            "grasp_height": heights[attempt],
            "bowl_rise": bowl_rise,
            "eef_rise": eef_rise,
            "support_rise": support_rise,
            "gripper_width": lifted["gripper_width"],
        })
        if (
            bowl_rise > 0.04
            and abs(bowl_rise - eef_rise) < 0.025
            and support_rise < 0.018
            and hypot(bowl[0] - lifted["eef_pos"][0],
                      bowl[1] - lifted["eef_pos"][1]) < 0.06
        ):
            grasped = True
            break
        if bowl_rise > 0.02 or support_rise > 0.018:
            policy_move(sdk, before_eef, yaw, 1, 22, 0.008)
        policy_grip(sdk, "open", 8)

    if not grasped:
        return {
            "status": "failed",
            "reason": "Grounded bowl grasp unverified",
            "grounding": grounding,
            "attempts": attempts,
        }

    state = sdk.get_state()
    bowl = policy_pose(state, bowl_name)
    plate = policy_pose(state, plate_name)
    support = policy_pose(state, ramekin_name)
    eef = state["eef_pos"]
    reference_offset = [bowl[i] - eef[i] for i in range(3)]
    carry_z = max(bowl[2], plate[2] + 0.13, support[2] + 0.15)
    policy_move(
        sdk, [eef[0], eef[1], carry_z - reference_offset[2]],
        yaw, 1, 25, 0.008, 45
    )
    state = sdk.get_state()
    bowl = policy_pose(state, bowl_name)
    if bowl[2] < max(plate[2] + 0.08, support[2] + 0.09):
        return {"status": "failed", "reason": "Insufficient clearance",
                "grounding": grounding, "attempts": attempts}

    plate = policy_pose(state, plate_name)
    eef = state["eef_pos"]
    policy_move(
        sdk,
        [eef[0] + plate[0] - bowl[0],
         eef[1] + plate[1] - bowl[1],
         carry_z - reference_offset[2]],
        yaw, 1, 55, 0.006, 45
    )

    for height in [0.065, 0.032]:
        state = sdk.get_state()
        bowl = policy_pose(state, bowl_name)
        plate = policy_pose(state, plate_name)
        eef = state["eef_pos"]
        offset = [bowl[i] - eef[i] for i in range(3)]
        if sqrt(sum((offset[i] - reference_offset[i]) ** 2 for i in range(3))) > 0.04:
            return {"status": "failed", "reason": "Grasp slipped",
                    "grounding": grounding, "attempts": attempts}
        if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025:
            policy_move(
                sdk,
                [eef[0] + plate[0] - bowl[0],
                 eef[1] + plate[1] - bowl[1], eef[2]],
                yaw, 1, 25, 0.005, 45
            )
            state = sdk.get_state()
            bowl = policy_pose(state, bowl_name)
            plate = policy_pose(state, plate_name)
            eef = state["eef_pos"]
            if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025:
                return {"status": "failed", "reason": "Target alignment failed"}
        policy_move(
            sdk,
            [eef[0] + plate[0] - bowl[0],
             eef[1] + plate[1] - bowl[1],
             eef[2] + plate[2] + height - bowl[2]],
            yaw, 1, 28, 0.005, 40
        )

    state = sdk.get_state()
    bowl = policy_pose(state, bowl_name)
    plate = policy_pose(state, plate_name)
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025
        or not 0.01 < bowl[2] - plate[2] < 0.06
    ):
        return {"status": "failed", "reason": "Release pose unverified",
                "grounding": grounding, "attempts": attempts}

    if not policy_grip(sdk, "open", 12):
        return {"status": "failed", "reason": "No release budget"}
    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.11],
        yaw, -1, 23, 0.01, 5
    )
    policy_grip(sdk, "open", 5)
    state = sdk.get_state()
    bowl = policy_pose(state, bowl_name)
    plate = policy_pose(state, plate_name)
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.04
        and -0.005 < bowl[2] - plate[2] < 0.06
        and state["eef_pos"][2] - bowl[2] > 0.065
    )
    return {
        "status": "done" if placed else "failed",
        "reason": "Placement verified geometrically" if placed else "Placement verification failed",
        "grounding": grounding,
        "attempts": attempts,
        "final_object_pos": bowl,
        "final_target_pos": plate,
    }
