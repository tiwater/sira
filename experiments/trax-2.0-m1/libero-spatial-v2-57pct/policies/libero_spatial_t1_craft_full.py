def policy_move(sdk, pos, yaw, grip, limit=55, tol=0.01):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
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
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def approach_move(sdk, pos, yaw, grip, limit, tol):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - 150
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def route_height(state, start, finish):
    height = max(start[2], finish[2]) + 0.16
    for name in state["objects"]:
        height = max(height, state["objects"][name]["pos"][2] + 0.16)
    for name in state["fixtures"]:
        height = max(height, state["fixtures"][name]["pos"][2] + 0.16)

    dx = finish[0] - start[0]
    dy = finish[1] - start[1]
    length_squared = dx * dx + dy * dy
    for name in state["sites"]:
        pos = state["sites"][name]
        fraction = 0.0
        if length_squared > 0.000001:
            fraction = max(0.0, min(
                1.0,
                ((pos[0] - start[0]) * dx +
                 (pos[1] - start[1]) * dy) / length_squared
            ))
        distance = hypot(
            pos[0] - start[0] - fraction * dx,
            pos[1] - start[1] - fraction * dy
        )
        if distance < 0.18:
            height = max(height, pos[2] + 0.16)
    return height


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    target = bowls[0]
    nearest_distance = 1000000.0
    for name in bowls:
        for ramekin_name in ramekins:
            bowl = objects[name]["pos"]
            ramekin = objects[ramekin_name]["pos"]
            distance = hypot(bowl[0] - ramekin[0], bowl[1] - ramekin[1])
            if distance < nearest_distance:
                nearest_distance = distance
                target = name

    plate_name = plates[0]
    yaw = 0.0
    grasped = False

    # Use measured world-frame contacts, independent of object yaw.
    # The second contact is the other empirically successful narrow pinch.
    contacts = [(0.0, -0.04, 0.02), (0.0, 0.0, 0.0)]
    for attempt in range(2):
        state = sdk.get_state()
        if state["max_steps"] - state["steps_used"] < 220:
            break

        radial = contacts[attempt]
        bowl = list(state["objects"][target]["pos"])
        eef = state["eef_pos"]
        clearance = route_height(state, bowl, bowl)
        policy_grip(sdk, "open", 5)
        approach_move(
            sdk, [eef[0], eef[1], max(eef[2], clearance)],
            state["eef_yaw"], "open", 25, 0.015
        )
        state = sdk.get_state()
        if state["eef_pos"][2] < clearance - 0.035:
            return {"status": "failed", "reason": "Approach clearance unavailable"}

        bowl = list(state["objects"][target]["pos"])
        hover = [bowl[0] + radial[0], bowl[1] + radial[1], clearance]
        approach_move(sdk, hover, yaw, "open", 55, 0.012)

        # Continue the same approach after a timeout; do not select a new angle.
        state = sdk.get_state()
        if hypot(
            state["eef_pos"][0] - hover[0],
            state["eef_pos"][1] - hover[1]
        ) > 0.025:
            approach_move(sdk, hover, yaw, "open", 25, 0.015)

        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        contact = [
            bowl[0] + radial[0],
            bowl[1] + radial[1],
            bowl[2] + radial[2],
        ]
        eef = state["eef_pos"]
        if hypot(eef[0] - contact[0], eef[1] - contact[1]) > 0.03:
            return {"status": "failed", "reason": "Could not align approach"}

        approach_move(
            sdk, [contact[0], contact[1], contact[2] + 0.055],
            yaw, "open", 22, 0.012
        )
        approach_move(sdk, contact, yaw, "open", 32, 0.008)

        # A false reached flag alone must not suppress contact actuation.
        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        contact = [
            bowl[0] + radial[0],
            bowl[1] + radial[1],
            bowl[2] + radial[2],
        ]
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - contact[0], eef[1] - contact[1]) > 0.015
            or abs(eef[2] - contact[2]) > 0.012
        ):
            approach_move(sdk, contact, yaw, "open", 16, 0.01)

        state = sdk.get_state()
        eef = state["eef_pos"]
        bowl = state["objects"][target]["pos"]
        if (
            hypot(
                eef[0] - bowl[0] - radial[0],
                eef[1] - bowl[1] - radial[1]
            ) > 0.025
            or abs(eef[2] - bowl[2] - radial[2]) > 0.03
        ):
            continue

        original_z = bowl[2]
        policy_grip(sdk, "close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        policy_move(
            sdk, [eef[0], eef[1], eef[2] + 0.08],
            yaw, "close", 30, 0.01
        )
        state = sdk.get_state()
        bowl = state["objects"][target]["pos"]
        eef = state["eef_pos"]
        lift_delta = bowl[2] - original_z
        if (
            lift_delta >= 0.03
            and state["gripper_width"] < 0.05
            and hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.085
        ):
            grasped = True
            break

        if lift_delta > 0.01:
            if not policy_move(
                sdk, [eef[0], eef[1], eef[2] - lift_delta],
                yaw, "close", 25, 0.012
            ):
                return {"status": "failed", "reason": "Insecure grasp lowering failed"}
        policy_grip(sdk, "open", 8)

    if not grasped:
        return {"status": "failed", "reason": "Could not verify bowl grasp"}

    state = sdk.get_state()
    bowl = list(state["objects"][target]["pos"])
    plate = list(state["objects"][plate_name]["pos"])
    eef = state["eef_pos"]
    offset = [eef[index] - bowl[index] for index in range(3)]
    clearance = route_height(state, bowl, plate)
    transport_z = max(eef[2], clearance + max(0.0, offset[2]))

    # Complete the vertical lift before any lateral transport.
    if not policy_move(
        sdk, [eef[0], eef[1], transport_z],
        yaw, "close", 35, 0.012
    ):
        return {"status": "failed", "reason": "Transport clearance unavailable"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    if bowl[2] < clearance - 0.025:
        return {"status": "failed", "reason": "Bowl failed clearance check"}

    plate = state["objects"][plate_name]["pos"]
    if not policy_move(
        sdk, [plate[0] + offset[0], plate[1] + offset[1], transport_z],
        yaw, "close", 55, 0.008
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    # Correct using the actual bowl center, retaining the measured grasp offset.
    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    if bowl[2] < clearance - 0.03:
        return {"status": "failed", "reason": "Bowl lost during transport"}
    offset = [eef[index] - bowl[index] for index in range(3)]

    for height in [0.07, 0.018]:
        state = sdk.get_state()
        plate = state["objects"][plate_name]["pos"]
        placement = [
            plate[0] + offset[0],
            plate[1] + offset[1],
            plate[2] + height + offset[2],
        ]
        policy_move(sdk, placement, yaw, "close", 28, 0.006)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025
        or not plate[2] - 0.015 < bowl[2] < plate[2] + 0.04
    ):
        return {"status": "failed", "reason": "Seating pose not verified"}

    if not policy_grip(sdk, "open", 14):
        return {"status": "failed", "reason": "No steps available for release"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    policy_move(
        sdk, [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", 25, 0.012
    )
    before = sdk.get_state()
    first = list(before["objects"][target]["pos"])
    first_plate = list(before["objects"][plate_name]["pos"])
    if not policy_grip(sdk, "open", 10):
        return {"status": "failed", "reason": "No settling verification budget"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    plate = state["objects"][plate_name]["pos"]
    stable = (
        hypot(
            (bowl[0] - plate[0]) - (first[0] - first_plate[0]),
            (bowl[1] - plate[1]) - (first[1] - first_plate[1])
        ) < 0.006
        and abs((bowl[2] - plate[2]) - (first[2] - first_plate[2])) < 0.006
    )
    placed = (
        stable
        and hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.04
        and plate[2] - 0.025 < bowl[2] < plate[2] + 0.065
        and state["gripper_width"] > 0.04
    )
    return {
        "status": "done" if placed else "failed",
        "target": target,
        "placement_verified": placed,
    }
