def policy_move(sdk, pos, yaw, grip, limit=45, tol=0.012):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0 or limit <= 0:
        return False
    result = sdk.move_to(
        pos, yaw=yaw, gripper=grip,
        max_steps=min(limit, remaining), tol=tol,
    )
    return result["reached"]


def policy_grip(sdk, action, steps=10):
    state = sdk.get_state()
    remaining = state["max_steps"] - state["steps_used"]
    if remaining <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, remaining))
    return True


def approach_move(sdk, pos, yaw, grip, limit, tol=0.012):
    state = sdk.get_state()
    available = state["max_steps"] - state["steps_used"] - 167
    if available <= 0:
        return False
    return policy_move(sdk, pos, yaw, grip, min(limit, available), tol)


def free_space_angle(state, bowl_name, attempted_angles):
    bowl = state["objects"][bowl_name]["pos"]
    neighbors = []
    for name in state["objects"]:
        if name != bowl_name:
            neighbors.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        neighbors.append(state["fixtures"][name]["pos"])
        for site_name in state["sites"]:
            if name in site_name and (
                "side" in site_name
                or "handle" in site_name
                or "burner" in site_name
            ):
                neighbors.append(state["sites"][site_name])

    best_angle = None
    best_clearance = -1.0
    for index in range(144):
        angle = 2.0 * pi * index / 144.0
        if all(
            cos(angle - previous) <= cos(pi / 3.0)
            for previous in attempted_angles
        ):
            contact_x = bowl[0] + 0.04 * cos(angle)
            contact_y = bowl[1] + 0.04 * sin(angle)
            clearance = float("inf")
            for neighbor in neighbors:
                clearance = min(
                    clearance,
                    hypot(contact_x - neighbor[0], contact_y - neighbor[1]),
                )
            if clearance > best_clearance:
                best_clearance = clearance
                best_angle = angle
    return best_angle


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
    regions = [
        name for name in sites
        if cabinet_name in name and "top_region" in name
    ]
    if not regions:
        return {"status": "failed", "reason": "Top drawer region unavailable"}

    region = sites[regions[0]]
    bowl_name = bowls[0]
    nearest_distance = float("inf")
    for name in bowls:
        position = objects[name]["pos"]
        distance = sum((position[i] - region[i]) ** 2 for i in range(3))
        if distance < nearest_distance:
            nearest_distance = distance
            bowl_name = name

    plate_name = plates[0]
    side_names = [
        name for name in sites
        if cabinet_name in name and "top_side" in name
    ]
    cabinet_top = sites[side_names[0]][2] if side_names else region[2] + 0.05

    held = False
    attempted_angles = []
    yaw = state["eef_yaw"]
    radius = 0.04
    z_offset = 0.02
    transport_reserve = 167
    lift_delta = 0.0

    for attempt in range(3):
        state = sdk.get_state()
        available = state["max_steps"] - state["steps_used"] - transport_reserve
        if available < 76:
            break

        angle = free_space_angle(state, bowl_name, attempted_angles)
        if angle is None:
            break
        attempted_angles.append(angle)
        yaw = atan2(sin(angle + pi / 2.0), cos(angle + pi / 2.0))
        bowl = list(state["objects"][bowl_name]["pos"])
        grasp = [
            bowl[0] + radius * cos(angle),
            bowl[1] + radius * sin(angle),
            bowl[2] + z_offset,
        ]
        clearance_z = max(cabinet_top + 0.11, bowl[2] + 0.15)
        policy_grip(sdk, "open", 8)

        state = sdk.get_state()
        available = state["max_steps"] - state["steps_used"] - transport_reserve
        approach_move(
            sdk, [grasp[0], grasp[1], clearance_z], yaw, "open",
            min(45, available - 62),
        )

        state = sdk.get_state()
        eef = state["eef_pos"]
        aligned = (
            hypot(eef[0] - grasp[0], eef[1] - grasp[1]) <= 0.035
            and abs(eef[2] - clearance_z) <= 0.04
        )
        if not aligned:
            continue

        bowl = list(state["objects"][bowl_name]["pos"])
        grasp = [
            bowl[0] + radius * cos(angle),
            bowl[1] + radius * sin(angle),
            bowl[2] + z_offset,
        ]
        available = state["max_steps"] - state["steps_used"] - transport_reserve
        contact_limit = min(35, available - 42)
        if contact_limit <= 0:
            break
        approach_move(sdk, grasp, yaw, "open", contact_limit, 0.008)

        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        eef = state["eef_pos"]
        live_grasp = [
            bowl[0] + radius * cos(angle),
            bowl[1] + radius * sin(angle),
            bowl[2] + z_offset,
        ]
        xy_error = hypot(eef[0] - live_grasp[0], eef[1] - live_grasp[1])
        z_error = abs(eef[2] - live_grasp[2])
        yaw_error = abs(atan2(sin(state["eef_yaw"] - yaw), cos(state["eef_yaw"] - yaw)))
        yaw_error = min(yaw_error, abs(pi - yaw_error))

        # Measured stalled residuals of 0.024-0.030 m must not veto actuation.
        positioned = xy_error <= 0.035 and z_error <= 0.035 and yaw_error <= 0.30
        available = state["max_steps"] - state["steps_used"] - transport_reserve
        if not positioned and available > 42:
            approach_move(
                sdk, live_grasp, yaw, "open", min(10, available - 42), 0.008
            )
            state = sdk.get_state()
            bowl = list(state["objects"][bowl_name]["pos"])
            eef = state["eef_pos"]
            live_grasp = [
                bowl[0] + radius * cos(angle),
                bowl[1] + radius * sin(angle),
                bowl[2] + z_offset,
            ]
            yaw_error = abs(
                atan2(sin(state["eef_yaw"] - yaw), cos(state["eef_yaw"] - yaw))
            )
            yaw_error = min(yaw_error, abs(pi - yaw_error))
            positioned = (
                hypot(eef[0] - live_grasp[0], eef[1] - live_grasp[1]) <= 0.035
                and abs(eef[2] - live_grasp[2]) <= 0.035
                and yaw_error <= 0.30
            )

        if not positioned:
            approach_move(
                sdk, [eef[0], eef[1], max(clearance_z, eef[2])],
                yaw, "open", 20,
            )
            continue

        # Closing and the verification lift were reserved before descent.
        before_close_z = bowl[2]
        if not policy_grip(sdk, "close", 12):
            break
        state = sdk.get_state()
        before = list(state["objects"][bowl_name]["pos"])
        lift_start = list(state["eef_pos"])
        approach_move(
            sdk, [lift_start[0], lift_start[1], lift_start[2] + 0.085],
            yaw, "close", 30, 0.008,
        )
        state = sdk.get_state()
        after = state["objects"][bowl_name]["pos"]
        lift_delta = after[2] - before[2]
        held = (
            lift_delta >= 0.03
            and after[2] - before_close_z >= 0.03
            and state["gripper_width"] < 0.05
            and hypot(
                after[0] - state["eef_pos"][0],
                after[1] - state["eef_pos"][1],
            ) < 0.10
        )
        if held:
            break

        if lift_delta > 0.01:
            returned = policy_move(sdk, lift_start, yaw, "close", 20, 0.008)
            state = sdk.get_state()
            if not returned and state["objects"][bowl_name]["pos"][2] > before[2] + 0.015:
                return {"status": "failed", "reason": "Insecure lift could not be lowered"}
        policy_grip(sdk, "open", 8)
        state = sdk.get_state()
        eef = state["eef_pos"]
        approach_move(
            sdk, [eef[0], eef[1], max(clearance_z, eef[2])],
            yaw, "open", 25,
        )

    if not held:
        return {"status": "failed", "reason": "Could not verify a bowl grasp"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    grasp_offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    safe_z = max(cabinet_top + 0.13, eef[2], plate[2] + 0.22)

    if not policy_move(sdk, [eef[0], eef[1], safe_z], yaw, "close", 35):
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
        sdk, [destination[0], destination[1], destination[2] + 0.12],
        yaw, "open", 25,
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
