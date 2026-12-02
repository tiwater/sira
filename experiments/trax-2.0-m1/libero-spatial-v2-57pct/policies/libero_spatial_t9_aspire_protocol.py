def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return state["max_steps"] - state["steps_used"]

    def move(pos, yaw, grip, limit=35, tol=0.012):
        budget = remaining()
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip,
            max_steps=min(limit, budget), tol=tol
        )
        return result["reached"]

    def gripper(action, steps=12):
        budget = remaining()
        if budget <= 0:
            return False
        sdk.set_gripper(action, steps=min(steps, budget))
        return True

    state = sdk.get_state()
    bowls = []
    plates = []
    cabinets = []
    for name in state["objects"]:
        if "black_bowl" in name:
            bowls.append(name)
        if "plate" in name:
            plates.append(name)
    for name in state["fixtures"]:
        if "wooden_cabinet" in name:
            cabinets.append(name)

    if not bowls or not plates or not cabinets:
        return {"status": "failed", "reason": "Required entities unavailable"}

    cabinet = cabinets[0]
    reference = state["fixtures"][cabinet]["pos"]
    support = None
    for suffix in ["_top_side", "_top_region"]:
        key = cabinet + suffix
        if key in state["sites"]:
            reference = state["sites"][key]
            support = reference

    bowl = bowls[0]
    best = 1000000.0
    for name in bowls:
        pos = state["objects"][name]["pos"]
        distance = (
            (pos[0] - reference[0]) ** 2
            + (pos[1] - reference[1]) ** 2
            + (pos[2] - reference[2]) ** 2
        )
        if distance < best:
            best = distance
            bowl = name

    plate = plates[0]
    initial = list(state["objects"][bowl]["pos"])
    bottom_offset = 0.03
    if support is not None:
        measured = initial[2] - support[2]
        if 0.015 <= measured <= 0.055:
            bottom_offset = measured

    # A centered closure can leave both fingers inside the bowl.
    # Offset the grasp toward a rim so one finger enters the bowl
    # while the other closes against its exterior.
    base_yaw = state["eef_yaw"]
    held = False
    grasp_offset = None
    yaw = base_yaw

    for attempt in range(3):
        if remaining() < 160:
            break

        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = state["eef_pos"]
        yaw = base_yaw
        if attempt == 1:
            yaw = base_yaw + pi / 2
        if attempt == 2:
            yaw = base_yaw - pi / 2

        radius = [0.043, 0.048, 0.036][attempt]
        height = [0.018, 0.008, 0.0][attempt]
        direction = [-sin(yaw), cos(yaw)]
        if (
            direction[0] * (eef[0] - pos[0])
            + direction[1] * (eef[1] - pos[1])
        ) < 0:
            direction = [-direction[0], -direction[1]]

        clearance = max(eef[2], pos[2] + 0.13)
        move([eef[0], eef[1], clearance], yaw, "open", 25)
        gripper("open", 6)

        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        target_x = pos[0] + radius * direction[0]
        target_y = pos[1] + radius * direction[1]
        move([target_x, target_y, clearance], yaw, "open", 32)

        state = sdk.get_state()
        if hypot(
            state["eef_pos"][0] - target_x,
            state["eef_pos"][1] - target_y
        ) > 0.025:
            continue

        pos = list(state["objects"][bowl]["pos"])
        target = [
            pos[0] + radius * direction[0],
            pos[1] + radius * direction[1],
            pos[2] + height,
        ]
        move(target, yaw, "open", 32, 0.006)
        state = sdk.get_state()
        eef = state["eef_pos"]
        if (
            hypot(eef[0] - target[0], eef[1] - target[1]) > 0.025
            or abs(eef[2] - target[2]) > 0.035
        ):
            continue

        gripper("close", 14)
        before = sdk.get_state()
        bowl_before = list(before["objects"][bowl]["pos"])
        eef_before = list(before["eef_pos"])
        move(
            [eef_before[0], eef_before[1], eef_before[2] + 0.10],
            yaw, "close", 30, 0.01
        )

        after = sdk.get_state()
        bowl_after = after["objects"][bowl]["pos"]
        eef_after = after["eef_pos"]
        rise = bowl_after[2] - bowl_before[2]
        eef_rise = eef_after[2] - eef_before[2]
        lateral_change = hypot(
            (bowl_after[0] - eef_after[0])
            - (bowl_before[0] - eef_before[0]),
            (bowl_after[1] - eef_after[1])
            - (bowl_before[1] - eef_before[1])
        )
        if (
            rise > 0.045
            and abs(rise - eef_rise) < 0.035
            and lateral_change < 0.035
        ):
            held = True
            grasp_offset = [
                bowl_after[i] - eef_after[i] for i in range(3)
            ]
            break
        gripper("open", 6)

    if not held:
        return {"status": "failed", "reason": "Rim grasp did not lift bowl"}

    state = sdk.get_state()
    eef = state["eef_pos"]
    plate_pos = state["objects"][plate]["pos"]
    transit_z = max(
        eef[2],
        initial[2] + 0.14 - grasp_offset[2],
        plate_pos[2] + 0.14 - grasp_offset[2],
    )
    move([eef[0], eef[1], transit_z], yaw, "close", 25)

    state = sdk.get_state()
    if state["objects"][bowl]["pos"][2] < initial[2] + 0.07:
        return {"status": "failed", "reason": "Insufficient cabinet clearance"}

    plate_pos = state["objects"][plate]["pos"]
    move(
        [
            plate_pos[0] - grasp_offset[0],
            plate_pos[1] - grasp_offset[1],
            transit_z,
        ],
        yaw, "close", 55, 0.008
    )

    state = sdk.get_state()
    eef = state["eef_pos"]
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    current_offset = [bowl_pos[i] - eef[i] for i in range(3)]
    if sum(
        (current_offset[i] - grasp_offset[i]) ** 2 for i in range(3)
    ) > 0.0016:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    if hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) > 0.018:
        move(
            [
                eef[0] + plate_pos[0] - bowl_pos[0],
                eef[1] + plate_pos[1] - bowl_pos[1],
                eef[2],
            ],
            yaw, "close", 22, 0.007
        )

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    eef = state["eef_pos"]
    if hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    ) > 0.035:
        return {"status": "failed", "reason": "Could not align with plate"}

    target = [
        eef[0] + plate_pos[0] - bowl_pos[0],
        eef[1] + plate_pos[1] - bowl_pos[1],
        eef[2] + plate_pos[2] + bottom_offset + 0.012 - bowl_pos[2],
    ]
    move(target, yaw, "close", min(40, max(1, remaining() - 30)), 0.007)

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    if (
        hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) > 0.035
        or bowl_pos[2] - plate_pos[2] > bottom_offset + 0.055
    ):
        return {"status": "failed", "reason": "Could not reach release pose"}

    gripper("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.10], yaw, "open", 20)
    budget = remaining()
    if budget > 0:
        sdk.step_raw([0, 0, 0, 0, 0, 0, -1], steps=min(12, budget))

    state = sdk.get_state()
    bowl_pos = state["objects"][bowl]["pos"]
    plate_pos = state["objects"][plate]["pos"]
    horizontal_error = hypot(
        bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]
    )
    vertical_gap = bowl_pos[2] - plate_pos[2]
    return {
        "status": "done" if (
            horizontal_error < 0.045 and 0.005 < vertical_gap < 0.075
        ) else "failed",
        "object": bowl,
        "horizontal_error_m": horizontal_error,
        "vertical_gap_m": vertical_gap,
    }
