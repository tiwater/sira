def policy_move(sdk, pos, yaw, grip, limit=55, tol=0.01):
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
    bowls = [name for name in objects if "black_bowl" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    ramekin = objects[ramekins[0]]["pos"]
    target = sorted(
        bowls,
        key=lambda name: (
            (objects[name]["pos"][0] - ramekin[0]) ** 2
            + (objects[name]["pos"][1] - ramekin[1]) ** 2
        ),
    )[0]
    plate_name = plates[0]
    grasped = False
    yaw = state["eef_yaw"]

    for attempt in range(3):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 150:
            break

        bowl = list(state["objects"][target]["pos"])
        plate = state["objects"][plate_name]["pos"]
        yaw = state["objects"][target]["yaw"] + attempt * pi / 2
        clearance = max(bowl[2], plate[2], ramekin[2]) + 0.18
        eef = state["eef_pos"]

        policy_grip(sdk, "open", 8)
        if not policy_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            yaw, "open", 35
        ):
            continue
        if not policy_move(
            sdk, [bowl[0], bowl[1], clearance], yaw, "open", 50
        ):
            continue

        grasp_height = bowl[2] + [0.025, 0.012, 0.04][attempt]
        if not policy_move(
            sdk, [bowl[0], bowl[1], grasp_height],
            yaw, "open", 40, 0.006
        ):
            continue

        policy_grip(sdk, "close", 14)
        before_lift = sdk.get_state()
        original_z = before_lift["objects"][target]["pos"][2]
        eef = before_lift["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], clearance],
            yaw, "close", 45, 0.008
        )
        lifted = sdk.get_state()
        lifted_bowl = lifted["objects"][target]["pos"]
        lifted_eef = lifted["eef_pos"]
        if (
            lifted_bowl[2] - original_z > 0.055
            and hypot(
                lifted_bowl[0] - lifted_eef[0],
                lifted_bowl[1] - lifted_eef[1],
            ) < 0.085
        ):
            grasped = True
            break

    if not grasped:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [eef[i] - bowl[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    transport_z = max(eef[2], plate[2] + 0.17 + offset[2])

    if not policy_move(
        sdk,
        [plate[0] + offset[0], plate[1] + offset[1], transport_z],
        yaw, "close", 65, 0.008
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < plate[2] + 0.045:
        return {"status": "failed", "reason": "Bowl lost during transport"}

    offset = [eef[i] - bowl[i] for i in range(3)]
    placement = [
        plate[0] + offset[0],
        plate[1] + offset[1],
        plate[2] + 0.018 + offset[2],
    ]
    if not policy_move(sdk, placement, yaw, "close", 50, 0.006):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.045:
        return {"status": "failed", "reason": "Bowl is not aligned with plate"}

    if not policy_grip(sdk, "open", 16):
        return {"status": "failed", "reason": "No steps available to release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.13],
        yaw, "open", 35, 0.012
    )
    policy_grip(sdk, "open", 10)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    placed = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
        and plate[2] - 0.025 < bowl[2] < plate[2] + 0.065
        and state["gripper_width"] > 0.04
    )
    return {
        "status": "done" if placed else "failed",
        "target": target,
        "placement_verified": placed,
    }
