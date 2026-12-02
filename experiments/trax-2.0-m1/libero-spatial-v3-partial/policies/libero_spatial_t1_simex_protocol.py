def policy_remaining(sdk):
    state = sdk.get_state()
    return max(0, min(450, state["max_steps"]) - state["steps_used"])


def policy_move(sdk, position, yaw, grip, steps=35, tol=0.008):
    remaining = policy_remaining(sdk)
    if remaining <= 0:
        return False
    sdk.move_to(
        position, yaw=yaw, gripper=grip,
        max_steps=min(steps, remaining), tol=tol
    )
    actual = sdk.get_state()["eef_pos"]
    return sqrt(sum((actual[i] - position[i]) ** 2 for i in range(3))) < max(tol, 0.012)


def policy_gripper(sdk, action, steps=12):
    remaining = policy_remaining(sdk)
    if remaining > 0:
        return sdk.set_gripper(action, steps=min(steps, remaining))
    return {"grasped_hint": False}


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted([name for name in objects if "black_bowl" in name])
    ramekins = sorted([name for name in objects if "ramekin" in name])
    plates = sorted([name for name in objects if "plate" in name])
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects are missing"}

    source_regions = sorted([
        name for name in sites
        if "next_to_ramekin" in name and "region" in name
    ])
    candidates = []
    for name in bowls:
        position = objects[name]["pos"]
        proximity = min(
            hypot(
                position[0] - objects[ramekin]["pos"][0],
                position[1] - objects[ramekin]["pos"][1]
            )
            for ramekin in ramekins
        )
        region_distance = proximity
        if source_regions:
            region_distance = min(
                hypot(position[0] - sites[region][0],
                      position[1] - sites[region][1])
                for region in source_regions
            )
        candidates.append((region_distance, proximity, name))
    candidates = sorted(candidates)
    target = candidates[0][2]

    plate_regions = sorted([
        name for name in sites
        if name.endswith("_plate_region")
        and "next_to" not in name
        and "between" not in name
    ])
    plate_candidates = []
    for name in plates:
        position = objects[name]["pos"]
        distance = 0.0
        if plate_regions:
            distance = min(
                hypot(position[0] - sites[region][0],
                      position[1] - sites[region][1])
                for region in plate_regions
            )
        plate_candidates.append((distance, name))
    plate = sorted(plate_candidates)[0][1]

    initial_bowl = list(objects[target]["pos"])
    initial_plate = list(objects[plate]["pos"])
    table_z = sites.get("table_top", initial_bowl)[2]
    grounding = {
        "object": target,
        "destination": plate,
        "initial_object_position": initial_bowl,
        "initial_destination_position": initial_plate,
        "source_regions": source_regions,
        "candidate_scores": candidates,
        "destination_uses_live_object_pose": True,
    }

    yaw = state["eef_yaw"]
    grasped = False
    attempts = []

    for attempt in range(3):
        if policy_remaining(sdk) < 155:
            break

        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        approach_z = max(table_z, bowl[2]) + 0.15
        policy_gripper(sdk, "open", 8)

        if eef[2] < approach_z - 0.015:
            policy_move(
                sdk, [eef[0], eef[1], approach_z],
                yaw, "open", 25, 0.01
            )

        radial_offset = 0.0
        grasp_height = 0.008
        if attempt == 1:
            radial_offset = 0.038
            grasp_height = 0.028
        if attempt == 2:
            radial_offset = -0.038
            grasp_height = 0.018

        offset_x = radial_offset * cos(yaw)
        offset_y = radial_offset * sin(yaw)
        bowl = list(sdk.get_state()["objects"][target]["pos"])
        if not policy_move(
            sdk,
            [bowl[0] + offset_x, bowl[1] + offset_y, approach_z],
            yaw, "open", 45, 0.008
        ):
            return {
                "status": "failed",
                "reason": "Source approach incomplete",
                "grounding": grounding,
            }

        bowl = list(sdk.get_state()["objects"][target]["pos"])
        grasp_z = max(table_z + 0.006, bowl[2] + grasp_height)
        policy_move(
            sdk,
            [bowl[0] + offset_x, bowl[1] + offset_y, bowl[2] + 0.065],
            yaw, "open", 20, 0.007
        )
        policy_move(
            sdk,
            [bowl[0] + offset_x, bowl[1] + offset_y, grasp_z],
            yaw, "open", 25, 0.005
        )

        state = sdk.get_state()
        eef = state["eef_pos"]
        bowl = list(state["objects"][target]["pos"])
        if (
            hypot(eef[0] - bowl[0] - offset_x,
                  eef[1] - bowl[1] - offset_y) > 0.02
            or abs(eef[2] - grasp_z) > 0.025
        ):
            attempts.append({"attempt": attempt, "reason": "Grasp pose not reached"})
            continue

        before_lift = list(bowl)
        closure = policy_gripper(sdk, "close", 18)
        eef = sdk.get_state()["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.09],
            yaw, "close", 28, 0.008
        )

        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        lift = bowl[2] - before_lift[2]
        grasped = (
            lift > 0.045
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.085
        )
        attempts.append({
            "attempt": attempt,
            "lift": lift,
            "gripper_width": state["gripper_width"],
            "grasped_hint": closure.get("grasped_hint", False),
        })
        if grasped:
            break

    if not grasped:
        policy_gripper(sdk, "open", 8)
        return {
            "status": "failed",
            "reason": "Grounded bowl did not lift",
            "grounding": grounding,
            "attempts": attempts,
        }

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    travel_z = max(
        eef[2], max(table_z, destination[2]) + 0.14 - offset[2]
    )
    policy_move(
        sdk, [eef[0], eef[1], travel_z],
        yaw, "close", 22, 0.01
    )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < before_lift[2] + 0.04:
        return {
            "status": "failed", "reason": "Bowl slipped after lifting",
            "grounding": grounding, "attempts": attempts,
        }

    policy_move(
        sdk,
        [eef[0] + destination[0] - bowl[0],
         eef[1] + destination[1] - bowl[1], travel_z],
        yaw, "close", 45, 0.006
    )

    for correction in range(2):
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        destination = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        error_x = destination[0] - bowl[0]
        error_y = destination[1] - bowl[1]
        if hypot(error_x, error_y) < 0.01:
            break
        if policy_remaining(sdk) < 65:
            break
        policy_move(
            sdk, [eef[0] + error_x, eef[1] + error_y, eef[2]],
            yaw, "close", 15, 0.005
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    if (
        hypot(bowl[0] - destination[0], bowl[1] - destination[1]) > 0.025
        or bowl[2] < before_lift[2] + 0.035
    ):
        return {
            "status": "failed", "reason": "Transfer not verified",
            "grounding": grounding,
        }

    for clearance in [0.045, 0.018]:
        remaining = policy_remaining(sdk)
        if remaining <= 30:
            break
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        destination = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        policy_move(
            sdk,
            [eef[0] + destination[0] - bowl[0],
             eef[1] + destination[1] - bowl[1],
             eef[2] + destination[2] + clearance - bowl[2]],
            yaw, "close", min(25, remaining - 30), 0.005
        )

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    centered = hypot(bowl[0] - destination[0], bowl[1] - destination[1]) < 0.025
    near_surface = -0.01 < bowl[2] - destination[2] < 0.055
    if not centered or not near_surface or policy_remaining(sdk) < 15:
        return {
            "status": "failed", "reason": "Release pose not reached",
            "grounding": grounding,
        }

    policy_gripper(sdk, "open", 10)
    eef = sdk.get_state()["eef_pos"]
    if policy_remaining(sdk) > 8:
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.12],
            yaw, "open", min(22, policy_remaining(sdk) - 8), 0.01
        )
    policy_gripper(sdk, "open", 8)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    centered = hypot(bowl[0] - destination[0], bowl[1] - destination[1]) < 0.04
    supported = -0.015 < bowl[2] - destination[2] < 0.065
    released = state["gripper_width"] > 0.05
    verified = centered and supported and released
    return {
        "status": "done" if verified else "failed",
        "reason": "Placement verified" if verified else "Placement not verified",
        "grounding": grounding,
        "attempts": attempts,
        "final_bowl_position": list(bowl),
        "final_plate_position": list(destination),
    }
