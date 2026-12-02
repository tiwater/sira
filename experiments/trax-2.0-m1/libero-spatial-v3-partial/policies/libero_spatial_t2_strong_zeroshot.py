def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(pos, yaw, grip, steps=45, tol=0.012):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip, max_steps=budget, tol=tol
        )
        return result["reached"]

    def grip(action, steps=12):
        budget = min(steps, remaining())
        if budget > 0:
            sdk.set_gripper(action, steps=budget)

    def distance_xy(a, b):
        return hypot(a[0] - b[0], a[1] - b[1])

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

    sites = state["sites"]
    if "table_top" not in sites and len(bowls) > 1:
        return {"status": "failed", "reason": "Cannot identify table center"}

    center = sites.get("table_top", state["objects"][bowls[0]]["pos"])
    bowl = bowls[0]
    for name in bowls:
        if distance_xy(state["objects"][name]["pos"], center) < distance_xy(
            state["objects"][bowl]["pos"], center
        ):
            bowl = name

    plate = plates[0]
    if "main_table_plate_region" in sites:
        region = sites["main_table_plate_region"]
        for name in plates:
            if distance_xy(state["objects"][name]["pos"], region) < distance_xy(
                state["objects"][plate]["pos"], region
            ):
                plate = name

    held = False
    yaw = state["eef_yaw"]
    for attempt in range(3):
        if remaining() < 175:
            break
        state = sdk.get_state()
        source = list(state["objects"][bowl]["pos"])
        target = state["objects"][plate]["pos"]
        yaw = state["objects"][bowl]["yaw"] + attempt * pi / 2
        height = max(source[2], target[2], center[2]) + 0.16

        grip("open", 8)
        if not move([source[0], source[1], height], yaw, -1, 45):
            continue

        state = sdk.get_state()
        source = list(state["objects"][bowl]["pos"])
        grasp_height = source[2] + 0.018 - attempt * 0.006
        if not move(
            [source[0], source[1], grasp_height], yaw, -1, 40, 0.006
        ):
            continue
        grip("close", 14)

        state = sdk.get_state()
        before = list(state["objects"][bowl]["pos"])
        hand = state["eef_pos"]
        move([hand[0], hand[1], hand[2] + 0.11], yaw, 1, 35, 0.01)
        state = sdk.get_state()
        lifted = state["objects"][bowl]["pos"]
        if lifted[2] - before[2] > 0.055:
            hand = state["eef_pos"]
            offset = [lifted[i] - hand[i] for i in range(3)]
            held = True
            break

    if not held:
        return {"status": "failed", "reason": "Could not verify a grasp"}

    state = sdk.get_state()
    target = state["objects"][plate]["pos"]
    carried = state["objects"][bowl]["pos"]
    travel_z = max(carried[2], target[2] + 0.14, center[2] + 0.14)
    hand = state["eef_pos"]

    if hand[2] + offset[2] < travel_z - 0.01:
        if not move(
            [hand[0], hand[1], travel_z - offset[2]], yaw, 1, 25
        ):
            return {"status": "failed", "reason": "Could not reach clearance"}

    if not move(
        [
            target[0] - offset[0],
            target[1] - offset[1],
            travel_z - offset[2],
        ],
        yaw,
        1,
        55,
        0.008,
    ):
        return {"status": "failed", "reason": "Could not reach plate"}

    state = sdk.get_state()
    carried = state["objects"][bowl]["pos"]
    hand = state["eef_pos"]
    if abs((carried[2] - hand[2]) - offset[2]) > 0.045:
        return {"status": "failed", "reason": "Grasp lost during transport"}
    offset = [carried[i] - hand[i] for i in range(3)]
    target = state["objects"][plate]["pos"]

    if remaining() < 45:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    if not move(
        [
            target[0] - offset[0],
            target[1] - offset[1],
            target[2] + 0.025 - offset[2],
        ],
        yaw,
        1,
        40,
        0.008,
    ):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    state = sdk.get_state()
    if distance_xy(
        state["objects"][bowl]["pos"], state["objects"][plate]["pos"]
    ) > 0.035:
        return {"status": "failed", "reason": "Bowl is not aligned with plate"}

    grip("open", 12)
    state = sdk.get_state()
    hand = state["eef_pos"]
    move([hand[0], hand[1], hand[2] + 0.12], yaw, -1, 25)
    grip("open", 10)

    state = sdk.get_state()
    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    aligned = distance_xy(final_bowl, final_plate) < 0.045
    supported_height = -0.015 < final_bowl[2] - final_plate[2] < 0.065
    released = state["gripper_width"] > 0.045
    if aligned and supported_height and released:
        return {"status": "done", "object": bowl, "target": plate}
    return {"status": "failed", "reason": "Final placement could not be verified"}
