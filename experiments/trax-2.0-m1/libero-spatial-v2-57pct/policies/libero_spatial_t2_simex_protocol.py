def run_policy(sdk):
    def move(pos, yaw, grip, limit=40, tol=0.01):
        state = sdk.get_state()
        remaining = state["max_steps"] - state["steps_used"]
        if remaining <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(limit, remaining), tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        state = sdk.get_state()
        remaining = state["max_steps"] - state["steps_used"]
        if remaining <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, remaining))
        return True

    def nearest(names, objects, region):
        return sorted(
            names,
            key=lambda name: (
                (objects[name]["pos"][0] - region[0]) ** 2
                + (objects[name]["pos"][1] - region[1]) ** 2
            )
        )

    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    center = None
    center_site = None
    for name in [
        "main_table_center_region", "main_table_table_center_region",
        "table_center", "table_top"
    ]:
        if name in sites:
            center = list(sites[name])
            center_site = name
            break
    if center is None:
        return {"status": "failed", "reason": "Table center unavailable"}

    ranked = nearest(bowls, objects, center)
    bowl = ranked[0]
    if len(ranked) > 1:
        first = objects[ranked[0]]["pos"]
        second = objects[ranked[1]]["pos"]
        first_distance = hypot(first[0] - center[0], first[1] - center[1])
        second_distance = hypot(second[0] - center[0], second[1] - center[1])
        if second_distance - first_distance < 0.025:
            return {
                "status": "failed",
                "reason": "Ambiguous center bowl",
                "candidates": ranked,
                "region": center_site
            }

    plate = plates[0]
    if len(plates) > 1:
        if "main_table_plate_region" not in sites:
            return {"status": "failed", "reason": "Ambiguous plate target"}
        plate = nearest(plates, objects, sites["main_table_plate_region"])[0]

    grounding = {
        "object": bowl,
        "target": plate,
        "source_region": center_site,
        "source_position": list(objects[bowl]["pos"]),
        "target_position": list(objects[plate]["pos"])
    }
    for name in [bowl, plate]:
        site = name + "_default_site"
        if site in sites:
            pos = objects[name]["pos"]
            if sum((pos[i] - sites[site][i]) ** 2 for i in range(3)) > 0.04 ** 2:
                return {
                    "status": "failed",
                    "reason": "Object and default site disagree",
                    "grounding": grounding
                }

    initial_yaw = state["eef_yaw"]
    held = False
    offset = [0.0, 0.0, 0.0]
    yaw = initial_yaw

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 175:
            break

        source = list(state["objects"][bowl]["pos"])
        target = state["objects"][plate]["pos"]
        clearance = max(source[2], target[2]) + 0.17
        eef = state["eef_pos"]
        move([eef[0], eef[1], max(eef[2], clearance)], yaw, "open", 25)
        grip("open", 8)
        yaw = initial_yaw + [0.0, pi / 2.0, 0.0][attempt]

        source = list(sdk.get_state()["objects"][bowl]["pos"])
        move([source[0], source[1], clearance], yaw, "open", 45, 0.012)
        state = sdk.get_state()
        eef = state["eef_pos"]
        source = list(state["objects"][bowl]["pos"])
        if hypot(eef[0] - source[0], eef[1] - source[1]) > 0.025:
            continue

        grasp_height = source[2] + [0.025, 0.012, 0.04][attempt]
        move([source[0], source[1], grasp_height], yaw, "open", 40, 0.006)
        state = sdk.get_state()
        eef = state["eef_pos"]
        source = list(state["objects"][bowl]["pos"])
        if (
            hypot(eef[0] - source[0], eef[1] - source[1]) > 0.02
            or abs(eef[2] - grasp_height) > 0.025
        ):
            continue

        grip("close", 18)
        state = sdk.get_state()
        baseline = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        move([eef[0], eef[1], eef[2] + 0.10], yaw, "close", 32, 0.008)
        state = sdk.get_state()
        current = state["objects"][bowl]["pos"]
        eef = state["eef_pos"]
        if (
            current[2] - baseline[2] > 0.055
            and hypot(current[0] - eef[0], current[1] - eef[1]) < 0.065
        ):
            offset = [current[i] - eef[i] for i in range(3)]
            held = True
            break

    if not held:
        return {
            "status": "failed",
            "reason": "Could not verify bowl grasp",
            "grounding": grounding
        }

    state = sdk.get_state()
    target = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    carry_height = max(eef[2], target[2] + 0.13 - offset[2])
    move([eef[0], eef[1], carry_height], yaw, "close", 22)
    move(
        [target[0] - offset[0], target[1] - offset[1], carry_height],
        yaw, "close", 50, 0.008
    )

    for height in [0.07, 0.035, 0.018]:
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 48:
            break
        current = state["objects"][bowl]["pos"]
        target = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        measured = [current[i] - eef[i] for i in range(3)]
        if sum((measured[i] - offset[i]) ** 2 for i in range(3)) > 0.04 ** 2:
            return {
                "status": "failed",
                "reason": "Bowl slipped",
                "grounding": grounding
            }
        offset = measured
        if hypot(current[0] - target[0], current[1] - target[1]) > 0.025:
            move(
                [target[0] - offset[0], target[1] - offset[1], eef[2]],
                yaw, "close", 22, 0.006
            )
            state = sdk.get_state()
            current = state["objects"][bowl]["pos"]
            target = state["objects"][plate]["pos"]
            if hypot(current[0] - target[0], current[1] - target[1]) > 0.025:
                return {
                    "status": "failed",
                    "reason": "Could not align above plate",
                    "grounding": grounding
                }
        move(
            [target[0] - offset[0], target[1] - offset[1],
             target[2] + height - offset[2]],
            yaw, "close", 24, 0.006
        )

    state = sdk.get_state()
    current = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if (
        hypot(current[0] - target[0], current[1] - target[1]) > 0.025
        or not -0.015 < current[2] - target[2] < 0.055
    ):
        return {
            "status": "failed",
            "reason": "Placement alignment failed",
            "grounding": grounding
        }

    grip("open", 14)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.14], yaw, "open", 25)
    grip("open", 8)

    state = sdk.get_state()
    current = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    success = (
        hypot(current[0] - target[0], current[1] - target[1]) < 0.04
        and -0.015 < current[2] - target[2] < 0.07
        and state["eef_pos"][2] - current[2] > 0.075
        and state["gripper_width"] > 0.04
    )
    return {
        "status": "done" if success else "failed",
        "reason": "Placement verified" if success else "Final placement verification failed",
        "grounding": grounding,
        "object": bowl,
        "target": plate
    }
