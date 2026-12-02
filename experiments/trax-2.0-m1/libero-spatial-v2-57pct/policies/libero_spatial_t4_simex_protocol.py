def policy_move(sdk, pos, yaw, grip, limit=35, tol=0.012):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol
    )
    return result["reached"]


def policy_grip(sdk, action, steps=10):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining < 1:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    fixtures = state["fixtures"]
    candidates = []
    for cabinet_name in fixtures:
        region_name = cabinet_name + "_top_region"
        if "wooden_cabinet" in cabinet_name and region_name in sites:
            region = sites[region_name]
            for bowl_name in objects:
                if "black_bowl" in bowl_name:
                    bowl = objects[bowl_name]["pos"]
                    distance = sum(
                        [(bowl[i] - region[i]) ** 2 for i in range(3)]
                    )
                    candidates.append(
                        (distance, cabinet_name, region_name, bowl_name)
                    )
    plates = sorted([name for name in objects if "plate" in name])
    if not candidates or not plates:
        return {"status": "failed", "reason": "Required entities unavailable"}

    candidates = sorted(candidates)
    distance, cabinet_name, region_name, bowl_name = candidates[0]
    if distance > 0.0225:
        return {"status": "failed", "reason": "No bowl near top drawer region"}

    plate_name = plates[0]
    if "main_table_plate_region" in sites:
        target = sites["main_table_plate_region"]
        ranked = sorted([
            (
                sum([(objects[name]["pos"][i] - target[i]) ** 2
                     for i in range(3)]),
                name,
            )
            for name in plates
        ])
        plate_name = ranked[0][1]

    region = sites[region_name]
    cabinet = fixtures[cabinet_name]
    side_name = cabinet_name + "_top_side"
    back = sites[side_name] if side_name in sites else cabinet["pos"]
    dx = region[0] - back[0]
    dy = region[1] - back[1]
    length = hypot(dx, dy)
    outward = (
        [dx / length, dy / length] if length > 0.025
        else [sin(cabinet["yaw"]), -cos(cabinet["yaw"])]
    )
    cabinet_top = back[2] if side_name in sites else region[2] + 0.04
    base_yaw = atan2(outward[1], outward[0])
    selection = {
        "object": bowl_name,
        "region": region_name,
        "target": plate_name,
        "initial_object_pos": list(objects[bowl_name]["pos"]),
        "initial_region_pos": list(region),
        "initial_target_pos": list(objects[plate_name]["pos"]),
    }
    held = False
    yaw = base_yaw

    for attempt in range(2):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 205:
            break
        bowl = list(state["objects"][bowl_name]["pos"])
        yaw = base_yaw if attempt == 0 else base_yaw + pi / 2
        clearance = max(cabinet_top + 0.10, bowl[2] + 0.15)
        eef = state["eef_pos"]
        policy_grip(sdk, "open", 6)
        policy_move(sdk, [eef[0], eef[1], clearance],
                    yaw, "open", 22)
        front = [
            bowl[0] + outward[0] * 0.09,
            bowl[1] + outward[1] * 0.09,
            clearance,
        ]
        policy_move(sdk, front, yaw, "open", 30)
        bowl = list(sdk.get_state()["objects"][bowl_name]["pos"])
        offset = 0.025 if attempt == 0 else 0.035
        grasp = [
            bowl[0] + outward[0] * offset,
            bowl[1] + outward[1] * offset,
            bowl[2] + 0.018,
        ]
        policy_move(
            sdk, [grasp[0], grasp[1], clearance],
            yaw, "open", 25, 0.01
        )
        policy_move(sdk, grasp, yaw, "open", 32, 0.006)
        state = sdk.get_state()
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - grasp[0], eef[1] - grasp[1]) > 0.02
            or abs(eef[2] - grasp[2]) > 0.023
        ):
            continue

        before = list(state["objects"][bowl_name]["pos"])
        policy_grip(sdk, "close", 12)
        eef = list(sdk.get_state()["eef_pos"])
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.065],
            yaw, "close", 22, 0.008
        )
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        held = (
            bowl[2] - before[2] > 0.03
            and hypot(
                bowl[0] - state["eef_pos"][0],
                bowl[1] - state["eef_pos"][1],
            ) < 0.09
            and state["gripper_width"] > 0.009
        )
        if held:
            break
        policy_grip(sdk, "open", 6)

    if not held:
        selection["status"] = "failed"
        selection["reason"] = "Selected drawer bowl did not follow gripper"
        return selection

    state = sdk.get_state()
    bowl = list(state["objects"][bowl_name]["pos"])
    eef = list(state["eef_pos"])
    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    safe_z = max(
        cabinet_top + 0.07 - offset[2],
        eef[2],
        plate[2] + 0.15 - offset[2],
    )
    policy_move(
        sdk,
        [eef[0] + 0.07 * outward[0],
         eef[1] + 0.07 * outward[1], safe_z],
        yaw, "close", 30, 0.012,
    )
    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    if sqrt(sum([(bowl[i] - eef[i] - offset[i]) ** 2
                 for i in range(3)])) > 0.045:
        selection["status"] = "failed"
        selection["reason"] = "Selected bowl lost during extraction"
        return selection

    plate = state["objects"][plate_name]["pos"]
    reached = policy_move(
        sdk,
        [plate[0] - offset[0], plate[1] - offset[1], safe_z],
        yaw, "close", 45, 0.012,
    )
    if not reached:
        selection["status"] = "failed"
        selection["reason"] = "Plate approach not reached"
        return selection

    for height in [0.065, 0.025]:
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 24:
            break
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        policy_move(
            sdk,
            [eef[0] + plate[0] - bowl[0],
             eef[1] + plate[1] - bowl[1],
             eef[2] + plate[2] + height - bowl[2]],
            yaw, "close",
            min(30, state["max_steps"] - state["steps_used"] - 22),
            0.008,
        )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.03
        or not -0.01 < bowl[2] - plate[2] < 0.075
    ):
        selection["status"] = "failed"
        selection["reason"] = "Release alignment not achieved"
        return selection

    policy_grip(sdk, "open", 10)
    eef = list(sdk.get_state()["eef_pos"])
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.09],
        yaw, "open", 16,
    )
    policy_grip(sdk, "open", 6)
    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and -0.015 < bowl[2] - plate[2] < 0.065
    )
    selection["status"] = "done" if placed else "failed"
    selection["reason"] = (
        "Placement verified" if placed else "Placement not verified"
    )
    selection["final_object_pos"] = list(bowl)
    selection["final_target_pos"] = list(plate)
    return selection
