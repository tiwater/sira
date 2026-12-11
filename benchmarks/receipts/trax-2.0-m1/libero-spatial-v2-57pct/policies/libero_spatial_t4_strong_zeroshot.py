def policy_move(sdk, pos, yaw, grip, limit=45, tol=0.012):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    result = sdk.move_to(
        pos,
        yaw=yaw,
        gripper=grip,
        max_steps=min(limit, remaining),
        tol=tol,
    )
    return result["reached"]


def policy_grip(sdk, action, steps=10):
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
    cabinets = [name for name in state["fixtures"] if "wooden_cabinet" in name]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]

    if not cabinets or not bowls or not plates:
        return {"status": "failed", "reason": "Required scene entities unavailable"}

    cabinet_name = cabinets[0]
    cabinet = state["fixtures"][cabinet_name]
    region_names = [
        name for name in sites
        if cabinet_name in name and "top_region" in name
    ]
    if not region_names:
        return {"status": "failed", "reason": "Top drawer region unavailable"}

    region = sites[region_names[0]]
    bowl_name = min(
        bowls,
        key=lambda name: sum(
            (objects[name]["pos"][i] - region[i]) ** 2 for i in range(3)
        ),
    )
    plate_name = plates[0]

    side_names = [
        name for name in sites
        if cabinet_name in name and "top_side" in name
    ]
    back = sites[side_names[0]] if side_names else cabinet["pos"]
    dx = region[0] - back[0]
    dy = region[1] - back[1]
    distance = hypot(dx, dy)
    if distance > 0.025:
        outward = [dx / distance, dy / distance]
    else:
        outward = [sin(cabinet["yaw"]), -cos(cabinet["yaw"])]
    yaw = atan2(outward[1], outward[0])
    cabinet_top = back[2] if side_names else region[2] + 0.05
    held = False

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 135:
            break

        bowl = list(state["objects"][bowl_name]["pos"])
        clearance = max(cabinet_top + 0.11, bowl[2] + 0.15)
        policy_grip(sdk, "open", 8)

        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance], yaw, "open", 45
        ):
            continue

        offset = 0.0 if attempt < 2 else 0.025
        grasp = [
            bowl[0] + offset * outward[0],
            bowl[1] + offset * outward[1],
            bowl[2] + (0.015 if attempt == 0 else 0.005),
        ]
        if not policy_move(sdk, grasp, yaw, "open", 35, 0.008):
            policy_move(
                sdk, [grasp[0], grasp[1], clearance], yaw, "open", 25
            )
            continue

        policy_grip(sdk, "close", 12)
        before = list(sdk.get_state()["objects"][bowl_name]["pos"])
        policy_move(
            sdk,
            [grasp[0], grasp[1], grasp[2] + 0.085],
            yaw,
            "close",
            30,
        )
        state = sdk.get_state()
        after = state["objects"][bowl_name]["pos"]
        held = (
            after[2] - before[2] > 0.035
            and hypot(
                after[0] - state["eef_pos"][0],
                after[1] - state["eef_pos"][1],
            ) < 0.10
        )
        if held:
            break

    if not held:
        return {"status": "failed", "reason": "Could not verify a bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    grasp_offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    safe_z = max(cabinet_top + 0.13, eef[2], plate[2] + 0.22)

    if not policy_move(
        sdk, [eef[0], eef[1], safe_z], yaw, "close", 35
    ):
        return {"status": "failed", "reason": "Drawer extraction obstructed"}

    state = sdk.get_state()
    plate = state["objects"][plate_name]["pos"]
    destination = [
        plate[0] - grasp_offset[0],
        plate[1] - grasp_offset[1],
        safe_z,
    ]
    if not policy_move(sdk, destination, yaw, "close", 55):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    if abs(bowl[2] - state["eef_pos"][2] - grasp_offset[2]) > 0.05:
        return {"status": "failed", "reason": "Bowl lost during transport"}

    plate = state["objects"][plate_name]["pos"]
    destination = [
        plate[0] - grasp_offset[0],
        plate[1] - grasp_offset[1],
        plate[2] + 0.025 - grasp_offset[2],
    ]
    if not policy_move(sdk, destination, yaw, "close", 40, 0.008):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    if not policy_grip(sdk, "open", 12):
        return {"status": "failed", "reason": "Step budget exhausted"}

    policy_move(
        sdk,
        [destination[0], destination[1], destination[2] + 0.12],
        yaw,
        "open",
        25,
    )
    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.055
        and -0.015 < bowl[2] - plate[2] < 0.075
    )
    return {
        "status": "done" if placed else "failed",
        "object": bowl_name,
        "reason": "Placement verified" if placed else "Placement not verified",
    }
