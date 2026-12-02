def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(position, yaw, grip, steps=35, tolerance=0.01):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        return sdk.move_to(
            position, yaw=yaw, gripper=grip,
            max_steps=budget, tol=tolerance
        )["reached"]

    def actuate(action, steps=12):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        sdk.set_gripper(action, steps=budget)
        return True

    def distance(a, b):
        return hypot(a[0] - b[0], a[1] - b[1])

    def angle_distance(a, b):
        return abs(atan2(sin(a - b), cos(a - b)))

    def choose_angle(state, bowl, previous):
        source = state["objects"][bowl]["pos"]
        obstacles = []
        for name in state["objects"]:
            if name != bowl:
                obstacles.append(state["objects"][name]["pos"])
        for name in state["fixtures"]:
            obstacles.append(state["fixtures"][name]["pos"])
            for site in state["sites"]:
                if name in site:
                    obstacles.append(state["sites"][site])

        best_angle = None
        best_clearance = -1.0
        for index in range(180):
            angle = 2.0 * pi * index / 180.0
            distinct = True
            for used in previous:
                if angle_distance(angle, used) < pi / 3.0:
                    distinct = False
            if not distinct:
                continue
            point = [
                source[0] + 0.04 * cos(angle),
                source[1] + 0.04 * sin(angle),
                source[2] + 0.02,
            ]
            clearance = 10.0
            for obstacle in obstacles:
                clearance = min(clearance, distance(point, obstacle))
            if clearance > best_clearance:
                best_clearance = clearance
                best_angle = angle
        return best_angle

    def attachment(state, bowl):
        obj = state["objects"][bowl]["pos"]
        hand = state["eef_pos"]
        return [obj[index] - hand[index] for index in range(3)]

    def attached(state, bowl, offset):
        current = attachment(state, bowl)
        error = sqrt(sum(
            (current[index] - offset[index]) ** 2
            for index in range(3)
        ))
        return error < 0.025 and state["gripper_width"] < 0.05

    state = sdk.get_state()
    bowls = []
    plates = []
    for name in state["objects"]:
        if "black_bowl" in name:
            bowls.append(name)
        if "plate" in name:
            plates.append(name)
    if not bowls or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    if len(bowls) > 1 and "table_top" not in state["sites"]:
        return {"status": "failed", "reason": "Table center unavailable"}

    center = state["sites"].get(
        "table_top", state["objects"][bowls[0]]["pos"]
    )
    bowl = bowls[0]
    for name in bowls:
        if distance(state["objects"][name]["pos"], center) < distance(
            state["objects"][bowl]["pos"], center
        ):
            bowl = name

    plate = plates[0]
    region = state["sites"].get(
        "main_table_plate_region", state["objects"][plate]["pos"]
    )
    for name in plates:
        if distance(state["objects"][name]["pos"], region) < distance(
            state["objects"][plate]["pos"], region
        ):
            plate = name

    previous = []
    held = False
    yaw = state["eef_yaw"]
    for attempt in range(3):
        if remaining() < 235:
            break
        state = sdk.get_state()
        source = list(state["objects"][bowl]["pos"])
        baseline_z = source[2]
        angle = choose_angle(state, bowl, previous)
        if angle is None:
            break
        previous.append(angle)

        yaw = angle
        while yaw > pi / 2.0:
            yaw -= pi
        while yaw < -pi / 2.0:
            yaw += pi

        actuate("open", 6)
        hand = sdk.get_state()["eef_pos"]
        approach_z = max(source[2], center[2]) + 0.15
        if hand[2] < approach_z - 0.015:
            move([hand[0], hand[1], approach_z], yaw, -1, 20)

        grasp = [
            source[0] + 0.04 * cos(angle),
            source[1] + 0.04 * sin(angle),
            source[2] + 0.02,
        ]
        move([grasp[0], grasp[1], approach_z], yaw, -1, 30)
        state = sdk.get_state()
        if distance(state["eef_pos"], grasp) > 0.025:
            continue

        source = list(state["objects"][bowl]["pos"])
        baseline_z = source[2]
        grasp = [
            source[0] + 0.04 * cos(angle),
            source[1] + 0.04 * sin(angle),
            source[2] + 0.02,
        ]
        move(grasp, yaw, -1, 32, 0.008)
        state = sdk.get_state()
        hand = state["eef_pos"]
        if distance(hand, grasp) > 0.018 or abs(hand[2] - grasp[2]) > 0.025:
            move(grasp, yaw, -1, 12, 0.01)
            state = sdk.get_state()
            hand = state["eef_pos"]

        if distance(hand, grasp) <= 0.025 and abs(hand[2] - grasp[2]) <= 0.04:
            before_close_z = state["objects"][bowl]["pos"][2]
            actuate("close", 12)
            state = sdk.get_state()
            hand = state["eef_pos"]
            move([hand[0], hand[1], hand[2] + 0.10], yaw, 1, 28)
            state = sdk.get_state()
            lift_reference = max(baseline_z, before_close_z)
            lift = state["objects"][bowl]["pos"][2] - lift_reference
            if lift >= 0.03 and state["gripper_width"] < 0.05:
                offset = attachment(state, bowl)
                actuate("close", 4)
                state = sdk.get_state()
                if (
                    state["objects"][bowl]["pos"][2] - lift_reference >= 0.03
                    and attached(state, bowl, offset)
                ):
                    offset = attachment(state, bowl)
                    held = True
                    break

            current = state["objects"][bowl]["pos"]
            if current[2] > baseline_z + 0.015:
                hand = state["eef_pos"]
                move(
                    [hand[0], hand[1],
                     hand[2] - (current[2] - baseline_z)],
                    yaw, 1, 20
                )
        actuate("open", 6)

    if not held:
        return {"status": "failed", "reason": "No verified narrow-pinch lift"}

    state = sdk.get_state()
    target = state["objects"][plate]["pos"]
    carried = state["objects"][bowl]["pos"]
    hand = state["eef_pos"]
    travel_z = max(carried[2], target[2] + 0.15, center[2] + 0.15)

    dx = target[0] - carried[0]
    dy = target[1] - carried[1]
    length_squared = dx * dx + dy * dy
    obstacles = []
    for name in state["objects"]:
        if name != bowl:
            obstacles.append(state["objects"][name]["pos"])
    for name in state["fixtures"]:
        obstacles.append(state["fixtures"][name]["pos"])
        for site in state["sites"]:
            if name in site:
                obstacles.append(state["sites"][site])
    for obstacle in obstacles:
        fraction = 0.0
        if length_squared > 0.000001:
            fraction = max(0.0, min(1.0, (
                (obstacle[0] - carried[0]) * dx
                + (obstacle[1] - carried[1]) * dy
            ) / length_squared))
        nearest = [carried[0] + fraction * dx, carried[1] + fraction * dy]
        if distance(obstacle, nearest) < 0.12:
            travel_z = max(travel_z, obstacle[2] + 0.13)

    if remaining() < 135:
        return {"status": "failed", "reason": "Insufficient transport and seating budget"}

    move(
        [hand[0], hand[1], travel_z - offset[2]],
        yaw, 1, min(25, remaining() - 110), 0.008
    )
    state = sdk.get_state()
    if not attached(state, bowl, offset):
        return {"status": "failed", "reason": "Grasp lost during clearance lift"}
    if state["objects"][bowl]["pos"][2] < travel_z - 0.02:
        return {"status": "failed", "reason": "Transport clearance unavailable"}

    offset = attachment(state, bowl)
    target = state["objects"][plate]["pos"]
    move(
        [target[0] - offset[0], target[1] - offset[1], travel_z - offset[2]],
        yaw, 1, min(45, remaining() - 85), 0.008
    )

    # Correct the live bowl center, retaining the measured wrist orientation.
    for correction in range(3):
        state = sdk.get_state()
        if not attached(state, bowl, offset):
            return {"status": "failed", "reason": "Grasp lost during transport"}
        carried = state["objects"][bowl]["pos"]
        target = state["objects"][plate]["pos"]
        if distance(carried, target) <= 0.009:
            break
        budget = min(14, remaining() - 85)
        if budget <= 0:
            break
        offset = attachment(state, bowl)
        hand = state["eef_pos"]
        move(
            [
                hand[0] + target[0] - carried[0],
                hand[1] + target[1] - carried[1],
                max(hand[2], travel_z - offset[2]),
            ],
            yaw, 1, budget, 0.005
        )

    state = sdk.get_state()
    carried = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if not attached(state, bowl, offset):
        return {"status": "failed", "reason": "Grasp lost before descent"}
    if distance(carried, target) > 0.018:
        return {"status": "failed", "reason": "Plate alignment unavailable"}

    # Approach the plate with room to correct before rim contact.
    offset = attachment(state, bowl)
    move(
        [
            target[0] - offset[0],
            target[1] - offset[1],
            target[2] + 0.065 - offset[2],
        ],
        yaw, 1, min(30, remaining() - 55), 0.006
    )

    for correction in range(2):
        state = sdk.get_state()
        carried = state["objects"][bowl]["pos"]
        target = state["objects"][plate]["pos"]
        if not attached(state, bowl, offset):
            return {"status": "failed", "reason": "Grasp lost during descent"}
        if distance(carried, target) <= 0.010:
            break
        budget = min(12, remaining() - 55)
        if budget <= 0:
            break
        offset = attachment(state, bowl)
        hand = state["eef_pos"]
        move(
            [
                hand[0] + target[0] - carried[0],
                hand[1] + target[1] - carried[1],
                max(hand[2], target[2] + 0.065 - offset[2]),
            ],
            yaw, 1, budget, 0.004
        )

    state = sdk.get_state()
    carried = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if distance(carried, target) > 0.018 or not attached(state, bowl, offset):
        return {"status": "failed", "reason": "Pre-seating alignment not verified"}

    # Freeze the airborne offset during contact to avoid chasing compliance.
    offset = attachment(state, bowl)
    seat_position = [
        target[0] - offset[0],
        target[1] - offset[1],
        target[2] + 0.025 - offset[2],
    ]
    move(
        seat_position, yaw, 1,
        min(24, remaining() - 36), 0.005
    )

    state = sdk.get_state()
    carried = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    height = carried[2] - target[2]
    if distance(carried, target) <= 0.018 and height > 0.040:
        budget = min(12, remaining() - 36)
        if budget > 0 and attached(state, bowl, offset):
            hand = state["eef_pos"]
            move(
                [
                    hand[0] + target[0] - carried[0],
                    hand[1] + target[1] - carried[1],
                    hand[2] - min(0.025, height - 0.025),
                ],
                yaw, 1, budget, 0.005
            )

    state = sdk.get_state()
    carried = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if (
        distance(carried, target) > 0.025
        or not -0.010 <= carried[2] - target[2] <= 0.045
        or remaining() < 30
    ):
        return {"status": "failed", "reason": "Placement pose or release budget not verified"}

    actuate("open", 12)
    state = sdk.get_state()
    if state["gripper_width"] <= 0.045:
        actuate("open", min(6, remaining() - 18))
        state = sdk.get_state()
    if state["gripper_width"] <= 0.045:
        return {"status": "failed", "reason": "Release opening not verified"}

    hand = state["eef_pos"]
    move(
        [hand[0], hand[1], hand[2] + 0.12],
        yaw, -1, min(20, remaining() - 8), 0.01
    )
    before_settle = list(sdk.get_state()["objects"][bowl]["pos"])
    actuate("open", min(8, remaining()))

    state = sdk.get_state()
    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    if (
        distance(final_bowl, final_plate) < 0.035
        and -0.015 < final_bowl[2] - final_plate[2] < 0.055
        and distance(final_bowl, before_settle) < 0.008
        and abs(final_bowl[2] - before_settle[2]) < 0.008
        and state["gripper_width"] > 0.045
        and state["eef_pos"][2] - final_bowl[2] > 0.07
    ):
        return {"status": "done", "object": bowl, "target": plate}
    return {"status": "failed", "reason": "Final placement not verified"}
