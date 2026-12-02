def remaining_steps(sdk):
    state = sdk.get_state()
    return max(0, min(450, state["max_steps"]) - state["steps_used"])


def move(sdk, position, yaw, grip, steps=35, tolerance=0.01):
    budget = remaining_steps(sdk)
    if budget <= 0:
        return False
    result = sdk.move_to(
        position,
        yaw=yaw,
        gripper=grip,
        max_steps=min(steps, budget),
        tol=tolerance,
    )
    return result["reached"]


def actuate(sdk, action, steps=12):
    budget = remaining_steps(sdk)
    if budget <= 0:
        return False
    sdk.set_gripper(action, steps=min(steps, budget))
    return True


def angle_difference(a, b):
    return abs(atan2(sin(a - b), cos(a - b)))


def free_space_angle(state, target, radius, attempted):
    bowl = state["objects"][target]["pos"]
    obstacles = []
    for name in state["objects"]:
        if name != target:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site in state["sites"]:
            if site.startswith(name):
                obstacles.append(state["sites"][site])

    best_angle = None
    best_clearance = -1.0
    # Geometry exposes points, not collision meshes: maximize the minimum
    # planar distance to every available neighbor/fixture point.
    for index in range(180):
        angle = 2.0 * pi * index / 180.0
        if any(angle_difference(angle, previous) < pi / 6.0 for previous in attempted):
            continue
        x = bowl[0] + radius * cos(angle)
        y = bowl[1] + radius * sin(angle)
        clearance = min(
            [hypot(x - point[0], y - point[1]) for point in obstacles]
            + [10.0]
        )
        if clearance > best_clearance:
            best_clearance = clearance
            best_angle = angle
    return best_angle


def segment_distance(point, start, end):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    fraction = 0.0
    if length_squared > 0.000001:
        fraction = max(
            0.0,
            min(
                1.0,
                ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy)
                / length_squared,
            ),
        )
    return hypot(
        point[0] - start[0] - fraction * dx,
        point[1] - start[1] - fraction * dy,
    )


def transport_height(state, target, plate, offset):
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    height = max(bowl[2], destination[2] + 0.15)
    for name in state["objects"]:
        if name != target:
            point = state["objects"][name]["pos"]
            if segment_distance(point, bowl, destination) < 0.14:
                height = max(height, point[2] + 0.15)
    for name in state["fixtures"]:
        points = [state["fixtures"][name]["pos"]]
        for site in state["sites"]:
            if site.startswith(name):
                points.append(state["sites"][site])
        for point in points:
            if segment_distance(point, bowl, destination) < 0.18:
                height = max(height, point[2] + 0.15)
    return max(state["eef_pos"][2], height - offset[2])


def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    plates = [name for name in objects if "plate" in name]
    if not bowls or not ramekins or not plates:
        return {"status": "failed", "reason": "Required objects are missing"}

    candidates = []
    for bowl in bowls:
        for ramekin in ramekins:
            a = objects[bowl]["pos"]
            b = objects[ramekin]["pos"]
            candidates.append((hypot(a[0] - b[0], a[1] - b[1]), bowl))
    target = sorted(candidates)[0][1]
    plate = plates[0]
    attempted = []
    grasped = False
    baseline_z = objects[target]["pos"][2]

    # Best measured secure pinch; both offsets remain probe-grounded.
    radius = 0.045
    z_offset = 0.025

    for attempt in range(3):
        if remaining_steps(sdk) < 185:
            break
        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        angle = free_space_angle(state, target, radius, attempted)
        if angle is None:
            break
        attempted.append(angle)

        # Probe: radial angle +pi/2 used yaw -pi/2 (jaw_rel_rad=0).
        yaw = atan2(sin(angle - pi), cos(angle - pi))
        high_z = max(
            bowl[2] + 0.15,
            state["objects"][plate]["pos"][2] + 0.15,
        )
        eef = state["eef_pos"]
        move(sdk, [eef[0], eef[1], high_z], yaw, "open", 25)
        actuate(sdk, "open", 5)
        bowl = list(sdk.get_state()["objects"][target]["pos"])
        x = bowl[0] + radius * cos(angle)
        y = bowl[1] + radius * sin(angle)
        move(sdk, [x, y, high_z], yaw, "open", 32)

        state = sdk.get_state()
        bowl = list(state["objects"][target]["pos"])
        contact = [
            bowl[0] + radius * cos(angle),
            bowl[1] + radius * sin(angle),
            bowl[2] + z_offset,
        ]
        move(sdk, contact, yaw, "open", 38, 0.008)
        state = sdk.get_state()
        eef = state["eef_pos"]
        xy_error = hypot(eef[0] - contact[0], eef[1] - contact[1])
        z_error = abs(eef[2] - contact[2])
        if xy_error > 0.018 or z_error > 0.025:
            move(sdk, contact, yaw, "open", 12, 0.012)
            state = sdk.get_state()
            eef = state["eef_pos"]
            xy_error = hypot(eef[0] - contact[0], eef[1] - contact[1])
            z_error = abs(eef[2] - contact[2])

        # Contact can prevent exact OSC convergence. Close using live
        # positional bounds, rather than aborting on reached=False.
        if xy_error > 0.025 or z_error > 0.035:
            continue

        baseline_z = state["objects"][target]["pos"][2]
        actuate(sdk, "close", 14)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move(
            sdk,
            [eef[0], eef[1], eef[2] + 0.085],
            yaw,
            "close",
            30,
            0.009,
        )
        state = sdk.get_state()
        lift = state["objects"][target]["pos"][2] - baseline_z
        if lift >= 0.03 and state["gripper_width"] < 0.05:
            grasped = True
            break

        # Return a fragile or partial grasp to its support before reopening.
        if lift > 0.012:
            eef = state["eef_pos"]
            move(
                sdk,
                [eef[0], eef[1], eef[2] - lift],
                yaw,
                "close",
                20,
            )
        actuate(sdk, "open", 6)

    if not grasped:
        return {"status": "failed", "reason": "No verified narrow-pinch lift"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    high_z = transport_height(state, target, plate, offset)
    if not move(sdk, [eef[0], eef[1], high_z], yaw, "close", 32):
        return {"status": "failed", "reason": "Transport clearance not reached"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    if bowl[2] - baseline_z < 0.03:
        return {"status": "failed", "reason": "Bowl slipped before transport"}
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    destination = state["objects"][plate]["pos"]
    if not move(
        sdk,
        [destination[0] - offset[0], destination[1] - offset[1], high_z],
        yaw,
        "close",
        45,
        0.01,
    ):
        return {"status": "failed", "reason": "Plate approach not reached"}

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    eef = state["eef_pos"]
    if bowl[2] - baseline_z < 0.03:
        return {"status": "failed", "reason": "Bowl slipped during transport"}
    offset = [bowl[i] - eef[i] for i in range(3)]
    destination = state["objects"][plate]["pos"]
    release = [
        destination[0] - offset[0],
        destination[1] - offset[1],
        destination[2] + 0.012 - offset[2],
    ]
    move(sdk, release, yaw, "close", 38, 0.008)
    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    if (
        hypot(bowl[0] - destination[0], bowl[1] - destination[1]) > 0.035
        or abs(bowl[2] - destination[2]) > 0.045
        or remaining_steps(sdk) < 18
    ):
        return {"status": "failed", "reason": "Release pose not verified"}

    actuate(sdk, "open", 10)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move(sdk, [eef[0], eef[1], eef[2] + 0.12], yaw, "open", 24)
    actuate(sdk, "open", 8)

    state = sdk.get_state()
    bowl = state["objects"][target]["pos"]
    destination = state["objects"][plate]["pos"]
    centered = hypot(bowl[0] - destination[0], bowl[1] - destination[1]) < 0.045
    supported = -0.015 < bowl[2] - destination[2] < 0.065
    if centered and supported and state["gripper_width"] > 0.05:
        return {"status": "done", "object": target, "destination": plate}
    return {"status": "failed", "reason": "Final placement not verified"}
