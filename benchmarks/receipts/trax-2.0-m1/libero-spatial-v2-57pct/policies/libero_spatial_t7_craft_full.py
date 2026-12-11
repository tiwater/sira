def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return min(450, state["max_steps"]) - state["steps_used"]

    def move(pos, yaw, grip, limit=45, tol=0.012):
        budget = remaining()
        if budget <= 0 or limit <= 0:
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

    def approach_move(pos, yaw, grip, limit, tol=0.012):
        available = remaining() - 175
        if available <= 0:
            return False
        return move(pos, yaw, grip, min(limit, available), tol)

    def nearest_jaw_yaw(desired, current):
        return current + 0.5 * atan2(
            sin(2 * (desired - current)),
            cos(2 * (desired - current))
        )

    state = sdk.get_state()
    objects = state["objects"]
    fixtures = state["fixtures"]
    sites = state["sites"]
    language = state["task_language"].lower()
    if "stove" not in language:
        return {"status": "failed", "reason": "Expected stove spatial relation"}

    bowls = [
        name for name in objects
        if "black" in name.lower() and "bowl" in name.lower()
    ]
    plates = [name for name in objects if "plate" in name.lower()]
    if not bowls or not plates:
        return {"status": "failed", "reason": "Missing bowl or plate"}

    anchors = [
        sites[name] for name in sites
        if "stove" in name.lower() and "burner" in name.lower()
    ]
    if not anchors:
        anchors = [
            sites[name] for name in sites
            if "stove" in name.lower() and "cook_region" in name.lower()
        ]
    if not anchors:
        anchors = [
            fixtures[name]["pos"] for name in fixtures
            if "stove" in name.lower()
        ]
        anchors += [
            objects[name]["pos"] for name in objects
            if "stove" in name.lower()
        ]
    if not anchors:
        return {"status": "failed", "reason": "Missing live stove reference"}

    def stove_distance(name):
        pos = objects[name]["pos"]
        return min(
            (pos[0] - anchor[0]) ** 2
            + (pos[1] - anchor[1]) ** 2
            + 2 * (pos[2] - anchor[2]) ** 2
            for anchor in anchors
        )

    bowl = sorted(bowls, key=stove_distance)[0]
    plate_anchors = [
        sites[name] for name in sites
        if "plate_region" in name.lower()
        and "next_to" not in name.lower()
    ]

    def plate_distance(name):
        pos = objects[name]["pos"]
        return min(
            [
                sum((pos[i] - anchor[i]) ** 2 for i in range(3))
                for anchor in plate_anchors
            ] + [10.0]
        )

    plate = sorted(plates, key=plate_distance)[0]
    initial_pos = list(objects[bowl]["pos"])
    grasped = False
    grasp_yaw = state["eef_yaw"]

    # Preserve the upstream grasp and helper routines for this selective repair.
    for attempt in range(2):
        if remaining() < 285:
            break
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        eef = list(state["eef_pos"])
        desired_yaw = pi / 2 if attempt == 0 else 0.0
        grasp_yaw = nearest_jaw_yaw(desired_yaw, state["eef_yaw"])
        hover_z = pos[2] + 0.13
        gripper("open", 8)

        if eef[2] < pos[2] + 0.08:
            approach_move(
                [eef[0], eef[1], hover_z],
                state["eef_yaw"], -1, 20, 0.02
            )

        approach_move(
            [pos[0] + 0.04, pos[1], hover_z],
            grasp_yaw, -1, 50, 0.015
        )
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        contact = [pos[0] + 0.04, pos[1], pos[2] + 0.02]
        approach_move(contact, grasp_yaw, -1, 45, 0.012)

        state = sdk.get_state()
        eef = state["eef_pos"]
        pos = state["objects"][bowl]["pos"]
        contact = [pos[0] + 0.04, pos[1], pos[2] + 0.02]
        error = sqrt(sum((eef[i] - contact[i]) ** 2 for i in range(3)))
        if error > 0.012 and remaining() > 235:
            approach_move(contact, grasp_yaw, -1, 12, 0.01)

        before_z = sdk.get_state()["objects"][bowl]["pos"][2]
        gripper("close", 18)
        state = sdk.get_state()
        closed_width = state["gripper_width"]
        eef = list(state["eef_pos"])
        approach_move(
            [eef[0], eef[1], eef[2] + 0.11],
            grasp_yaw, 1, 32, 0.012
        )
        state = sdk.get_state()
        lifted = state["objects"][bowl]["pos"]
        lift = lifted[2] - before_z
        if (
            lift >= 0.03
            and closed_width < 0.05
            and state["gripper_width"] < 0.05
            and hypot(
                lifted[0] - state["eef_pos"][0],
                lifted[1] - state["eef_pos"][1]
            ) < 0.09
        ):
            grasped = True
            break

        if lift > 0.01:
            eef = state["eef_pos"]
            approach_move(
                [eef[0], eef[1], eef[2] - lift],
                grasp_yaw, 1, 20, 0.015
            )
        gripper("open", 8)

    if not grasped:
        return {
            "status": "failed",
            "reason": "Bowl did not follow narrow-pinch lift",
            "bowl": bowl,
            "steps_used": sdk.get_state()["steps_used"]
        }

    # Estimate clearance along the actual transfer corridor. Remote cabinet
    # tops must not force an unnecessary global-height excursion.
    state = sdk.get_state()
    pos = list(state["objects"][bowl]["pos"])
    target = list(state["objects"][plate]["pos"])
    start = list(pos)
    path_x = target[0] - start[0]
    path_y = target[1] - start[1]
    path_length_squared = path_x * path_x + path_y * path_y

    def near_transfer(point, margin):
        fraction = 0.0
        if path_length_squared > 0.000001:
            fraction = max(
                0.0,
                min(
                    1.0,
                    (
                        (point[0] - start[0]) * path_x
                        + (point[1] - start[1]) * path_y
                    ) / path_length_squared
                )
            )
        return hypot(
            point[0] - start[0] - fraction * path_x,
            point[1] - start[1] - fraction * path_y
        ) < margin

    clearance_heights = [initial_pos[2], target[2]]
    for name in state["objects"]:
        if name != bowl and name != plate:
            point = state["objects"][name]["pos"]
            if near_transfer(point, 0.12):
                clearance_heights.append(point[2] + 0.06)
    for name in state["fixtures"]:
        point = state["fixtures"][name]["pos"]
        if near_transfer(point, 0.15):
            clearance_heights.append(point[2] + 0.06)
    for name in state["sites"]:
        if (
            bowl not in name
            and ("top" in name.lower() or "burner" in name.lower())
            and near_transfer(state["sites"][name], 0.12)
        ):
            clearance_heights.append(state["sites"][name][2])

    transport_z = max(pos[2], max(clearance_heights) + 0.075)
    if remaining() < 130:
        return {"status": "failed", "reason": "Insufficient transfer budget"}

    eef = state["eef_pos"]
    move(
        [eef[0], eef[1], eef[2] + transport_z - pos[2]],
        grasp_yaw, 1, min(25, remaining() - 105), 0.01
    )

    # Use measured object displacement, updating offset after every motion.
    for correction in range(4):
        state = sdk.get_state()
        pos = state["objects"][bowl]["pos"]
        target = state["objects"][plate]["pos"]
        eef = state["eef_pos"]
        xy_error = hypot(pos[0] - target[0], pos[1] - target[1])
        if xy_error <= 0.009 and pos[2] >= transport_z - 0.02:
            break
        available = remaining() - 85
        if available <= 0:
            break
        move(
            [
                eef[0] + target[0] - pos[0],
                eef[1] + target[1] - pos[1],
                eef[2] + transport_z - pos[2]
            ],
            grasp_yaw, 1,
            min(40 if correction == 0 else 10, available), 0.006
        )

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if hypot(pos[0] - target[0], pos[1] - target[1]) > 0.022:
        return {"status": "failed", "reason": "Transfer alignment failed"}

    # First approach the plate in one bounded move, leaving a fixed budget
    # for fine alignment, opening, retreat, and two settling observations.
    eef = state["eef_pos"]
    available = remaining() - 62
    if available > 0:
        move(
            [
                eef[0] + target[0] - pos[0],
                eef[1] + target[1] - pos[1],
                eef[2] + target[2] + 0.055 - pos[2]
            ],
            grasp_yaw, 1, min(30, available), 0.007
        )

    release_ready = False
    contact_stalls = 0
    for correction in range(6):
        state = sdk.get_state()
        pos = list(state["objects"][bowl]["pos"])
        target = list(state["objects"][plate]["pos"])
        eef = list(state["eef_pos"])
        xy_error = hypot(pos[0] - target[0], pos[1] - target[1])
        height = pos[2] - target[2]

        if xy_error <= 0.012 and 0.006 <= height <= 0.025:
            release_ready = True
            break
        if (
            contact_stalls >= 2
            and xy_error <= 0.012
            and 0.006 <= height <= 0.050
        ):
            release_ready = True
            break
        available = remaining() - 42
        if available <= 0:
            break
        if height < -0.005 or xy_error > 0.060:
            return {"status": "failed", "reason": "Lost seating alignment"}

        # Correct lateral error before making the final downward motion.
        descent = 0.0
        if xy_error <= 0.016:
            descent = min(0.025, max(0.0, height - 0.014))
        move(
            [
                eef[0] + target[0] - pos[0],
                eef[1] + target[1] - pos[1],
                eef[2] - descent
            ],
            grasp_yaw, 1, min(10, available), 0.004
        )
        after = sdk.get_state()
        after_pos = after["objects"][bowl]["pos"]
        if descent >= 0.008 and pos[2] - after_pos[2] < 0.003:
            contact_stalls += 1
        else:
            contact_stalls = 0

    state = sdk.get_state()
    pos = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    xy_error = hypot(pos[0] - target[0], pos[1] - target[1])
    height = pos[2] - target[2]

    # A short centered gravity seating is preferable to exhausting the
    # horizon while demanding an uncalibrated exact object-origin height.
    release_ready = release_ready or (
        xy_error <= 0.014 and 0.004 <= height <= 0.040
    )
    if not release_ready or remaining() < 32:
        return {
            "status": "failed",
            "reason": "No safe centered release",
            "xy_error_m": xy_error,
            "height_m": height,
            "steps_used": state["steps_used"]
        }

    gripper("open", 12)
    state = sdk.get_state()
    eef = list(state["eef_pos"])
    move(
        [eef[0], eef[1], eef[2] + 0.085],
        grasp_yaw, -1, min(16, remaining() - 16), 0.012
    )

    if remaining() < 12:
        return {"status": "failed", "reason": "Insufficient settling budget"}

    sdk.step_raw([0, 0, 0, 0, 0, 0, -1], steps=min(8, remaining() - 6))
    state = sdk.get_state()
    previous = list(state["objects"][bowl]["pos"])
    previous_plate = list(state["objects"][plate]["pos"])
    sdk.step_raw([0, 0, 0, 0, 0, 0, -1], steps=min(8, remaining()))
    state = sdk.get_state()

    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    centered = hypot(
        final_bowl[0] - final_plate[0],
        final_bowl[1] - final_plate[1]
    ) <= 0.025
    supported = 0.0 <= final_bowl[2] - final_plate[2] <= 0.050
    stable = (
        sqrt(sum(
            (final_bowl[i] - previous[i]) ** 2 for i in range(3)
        )) < 0.004
        and sqrt(sum(
            (final_plate[i] - previous_plate[i]) ** 2 for i in range(3)
        )) < 0.004
    )
    released = state["gripper_width"] > 0.055

    return {
        "status": "done" if centered and supported and stable and released else "failed",
        "bowl": bowl,
        "plate": plate,
        "centered": centered,
        "supported": supported,
        "stable": stable,
        "released": released,
        "steps_used": state["steps_used"]
    }
