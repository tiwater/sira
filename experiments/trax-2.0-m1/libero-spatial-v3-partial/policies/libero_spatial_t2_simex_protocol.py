def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def position(state, name):
        site = name + "_default_site"
        if site in state["sites"]:
            return list(state["sites"][site])
        return list(state["objects"][name]["pos"])

    def distance_xy(a, b):
        return hypot(a[0] - b[0], a[1] - b[1])

    def move(pos, yaw, action, steps=35, tol=0.008, reserve=0):
        budget = min(steps, max(0, remaining() - reserve))
        if budget <= 0:
            return False
        sdk.move_to(pos, yaw=yaw, gripper=action, max_steps=budget, tol=tol)
        hand = sdk.get_state()["eef_pos"]
        return sqrt(sum((hand[i] - pos[i]) ** 2 for i in range(3))) < max(tol, 0.012)

    def grip(action, steps=12):
        budget = min(steps, remaining())
        if budget > 0:
            return sdk.set_gripper(action, steps=budget)
        return {}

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

    center = state["sites"].get("main_table_center_region")
    if center is None:
        center = state["sites"].get("table_top")
    if center is None and len(bowls) > 1:
        return {"status": "failed", "reason": "Table center unavailable"}

    bowl = bowls[0]
    if center is not None:
        for name in bowls:
            if distance_xy(position(state, name), center) < distance_xy(position(state, bowl), center):
                bowl = name

    plate_region = state["sites"].get("main_table_plate_region")
    if len(plates) > 1 and plate_region is None:
        return {"status": "failed", "reason": "Plate selection ambiguous"}
    plate = plates[0]
    if plate_region is not None:
        for name in plates:
            if distance_xy(position(state, name), plate_region) < distance_xy(position(state, plate), plate_region):
                plate = name

    initial_source = position(state, bowl)
    initial_target = position(state, plate)
    grounding = {
        "object": bowl,
        "object_site": bowl + "_default_site",
        "source": initial_source,
        "target": plate,
        "target_site": plate + "_default_site",
        "target_position": initial_target,
    }
    if center is None:
        center = list(initial_source)

    held = False
    initial_yaw = state["eef_yaw"]
    offset = [0.0, 0.0, 0.0]
    grasp_heights = [0.055, 0.040, 0.070]

    for attempt in range(3):
        if remaining() < 175:
            break
        state = sdk.get_state()
        source = position(state, bowl)
        target = position(state, plate)
        yaw = initial_yaw + (attempt % 2) * pi / 2
        clearance = max(source[2], target[2], center[2]) + 0.18
        hand = list(state["eef_pos"])

        if hand[2] < clearance - 0.012:
            move([hand[0], hand[1], clearance], state["eef_yaw"], -1, 25)
        grip("open", 10)
        if not move([source[0], source[1], clearance], yaw, -1, 35):
            state = sdk.get_state()
            if distance_xy(state["eef_pos"], position(state, bowl)) > 0.02:
                continue

        state = sdk.get_state()
        source = position(state, bowl)
        grasp_pos = [source[0], source[1], source[2] + grasp_heights[attempt]]
        move(grasp_pos, yaw, -1, 35, 0.005)

        state = sdk.get_state()
        source = position(state, bowl)
        hand = list(state["eef_pos"])
        if distance_xy(hand, source) > 0.008:
            move([source[0], source[1], grasp_pos[2]], yaw, -1, 12, 0.005)

        state = sdk.get_state()
        hand = list(state["eef_pos"])
        before = position(state, bowl)
        if distance_xy(hand, before) > 0.02:
            continue

        grip("close", 18)
        state = sdk.get_state()
        hand = list(state["eef_pos"])
        move([hand[0], hand[1], hand[2] + 0.065], yaw, 1, 25)
        state = sdk.get_state()
        lifted = position(state, bowl)
        hand = list(state["eef_pos"])

        if lifted[2] - before[2] < 0.035:
            grip("open", 8)
            move([hand[0], hand[1], clearance], yaw, -1, 20)
            continue

        first_offset = [lifted[i] - hand[i] for i in range(3)]
        move([hand[0], hand[1], hand[2] + 0.055], yaw, 1, 20)
        state = sdk.get_state()
        lifted = position(state, bowl)
        hand = list(state["eef_pos"])
        offset = [lifted[i] - hand[i] for i in range(3)]
        if (
            lifted[2] - before[2] > 0.075
            and all(abs(offset[i] - first_offset[i]) < 0.02 for i in range(3))
        ):
            held = True
            break

        grip("open", 8)

    if not held:
        return {
            "status": "failed",
            "reason": "Selected bowl did not follow the gripper",
            "grounding": grounding,
        }

    state = sdk.get_state()
    target = position(state, plate)
    carried = position(state, bowl)
    hand = list(state["eef_pos"])
    travel_z = max(carried[2], target[2] + 0.14, center[2] + 0.14)
    move([hand[0], hand[1], travel_z - offset[2]], yaw, 1, 20, reserve=75)

    state = sdk.get_state()
    carried = position(state, bowl)
    hand = list(state["eef_pos"])
    measured = [carried[i] - hand[i] for i in range(3)]
    if (
        carried[2] < target[2] + 0.085
        or any(abs(measured[i] - offset[i]) > 0.025 for i in range(3))
    ):
        return {"status": "failed", "reason": "Lift lost", "grounding": grounding}

    offset = measured
    target = position(state, plate)
    move(
        [target[0] - offset[0], target[1] - offset[1], travel_z - offset[2]],
        yaw, 1, 45, 0.008, reserve=65
    )

    state = sdk.get_state()
    carried = position(state, bowl)
    hand = list(state["eef_pos"])
    measured = [carried[i] - hand[i] for i in range(3)]
    if any(abs(measured[i] - offset[i]) > 0.03 for i in range(3)):
        return {"status": "failed", "reason": "Grasp lost in transit", "grounding": grounding}

    for height in [0.065, 0.030, 0.014]:
        if remaining() <= 30:
            break
        state = sdk.get_state()
        target = position(state, plate)
        carried = position(state, bowl)
        hand = list(state["eef_pos"])
        if distance_xy(carried, target) > 0.018:
            move(
                [hand[0] + target[0] - carried[0],
                 hand[1] + target[1] - carried[1], hand[2]],
                yaw, 1, 18, 0.005, reserve=45
            )
            state = sdk.get_state()
            target = position(state, plate)
            carried = position(state, bowl)
            hand = list(state["eef_pos"])
        if distance_xy(carried, target) > 0.03:
            return {"status": "failed", "reason": "Placement misaligned", "grounding": grounding}
        offset = [carried[i] - hand[i] for i in range(3)]
        move(
            [target[0] - offset[0], target[1] - offset[1],
             target[2] + height - offset[2]],
            yaw, 1, 22, 0.005, reserve=30
        )

    state = sdk.get_state()
    carried = position(state, bowl)
    target = position(state, plate)
    if (
        distance_xy(carried, target) > 0.025
        or carried[2] - target[2] > 0.055
        or carried[2] - target[2] < -0.015
    ):
        return {"status": "failed", "reason": "Release pose unavailable", "grounding": grounding}

    grip("open", 10)
    state = sdk.get_state()
    hand = list(state["eef_pos"])
    move([hand[0], hand[1], hand[2] + 0.12], yaw, -1, 16, 0.01)
    grip("open", 4)

    state = sdk.get_state()
    final_bowl = position(state, bowl)
    final_plate = position(state, plate)
    if (
        distance_xy(final_bowl, final_plate) < 0.04
        and -0.015 < final_bowl[2] - final_plate[2] < 0.06
        and state["gripper_width"] > 0.045
    ):
        return {"status": "done", "object": bowl, "target": plate, "grounding": grounding}
    return {
        "status": "failed",
        "reason": "Final placement could not be verified",
        "grounding": grounding,
        "final_bowl": final_bowl,
        "final_plate": final_plate,
    }
