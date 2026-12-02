def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(position, yaw, gripper, steps=35, tol=0.01):
        budget = min(steps, remaining())
        if budget > 0:
            sdk.move_to(
                position, yaw=yaw, gripper=gripper,
                max_steps=budget, tol=tol
            )
        return sdk.get_state()

    def grip(action, steps=12):
        budget = min(steps, remaining())
        if budget > 0:
            sdk.set_gripper(action, steps=budget)
        return sdk.get_state()

    def distance(a, b):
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
    center = sites.get("table_top")
    for name in sites:
        if "center" in name and "table" in name:
            center = sites[name]
            break
    if center is None:
        if len(bowls) > 1:
            return {"status": "failed", "reason": "Table center unavailable"}
        center = state["objects"][bowls[0]]["pos"]

    bowl = bowls[0]
    for name in bowls:
        if distance(state["objects"][name]["pos"], center) < distance(
            state["objects"][bowl]["pos"], center
        ):
            bowl = name

    plate = plates[0]
    region = sites.get("main_table_plate_region")
    if region is not None:
        for name in plates:
            if distance(state["objects"][name]["pos"], region) < distance(
                state["objects"][plate]["pos"], region
            ):
                plate = name

    held = False
    initial = list(state["objects"][bowl]["pos"])
    base_yaw = state["eef_yaw"]

    # Pinch one wall of the bowl: a centered closure can miss its rim.
    for attempt in range(3):
        if remaining() < 155:
            break
        state = sdk.get_state()
        source = list(state["objects"][bowl]["pos"])
        target = state["objects"][plate]["pos"]
        yaw = base_yaw
        if attempt == 0:
            dx = -sin(yaw) * 0.038
            dy = cos(yaw) * 0.038
            dz = 0.008
        elif attempt == 1:
            dx = sin(yaw) * 0.038
            dy = -cos(yaw) * 0.038
            dz = 0.002
        else:
            yaw = base_yaw + pi / 2
            dx = -sin(yaw) * 0.032
            dy = cos(yaw) * 0.032
            dz = -0.005

        hand = state["eef_pos"]
        clearance = max(source[2], target[2]) + 0.14

        # Release and rise before moving laterally to another grasp.
        grip("open", 6)
        if hand[2] < clearance - 0.025:
            move([hand[0], hand[1], clearance], yaw, -1, 20)
        state = move(
            [source[0] + dx, source[1] + dy, clearance],
            yaw, -1, 30
        )
        if distance(
            state["eef_pos"], [source[0] + dx, source[1] + dy]
        ) > 0.025:
            continue

        source = list(state["objects"][bowl]["pos"])
        grasp = [source[0] + dx, source[1] + dy, source[2] + dz]
        state = move(grasp, yaw, -1, 32, 0.006)

        # Contact can prevent the controller from reporting "reached".
        hand = state["eef_pos"]
        if distance(hand, grasp) > 0.022 or abs(hand[2] - grasp[2]) > 0.03:
            continue

        before = list(state["objects"][bowl]["pos"])
        grip("close", 16)
        state = sdk.get_state()
        hand = list(state["eef_pos"])
        state = move(
            [hand[0], hand[1], hand[2] + 0.09],
            yaw, 1, 25, 0.008
        )
        lifted = list(state["objects"][bowl]["pos"])
        hand = list(state["eef_pos"])
        if lifted[2] - before[2] < 0.04:
            continue

        offset = [lifted[i] - hand[i] for i in range(3)]
        state = move(
            [hand[0], hand[1], hand[2] + 0.025],
            yaw, 1, 12, 0.008
        )
        carried = state["objects"][bowl]["pos"]
        hand = state["eef_pos"]
        relative = [carried[i] - hand[i] for i in range(3)]
        if (
            carried[2] - before[2] > 0.05
            and max(abs(relative[i] - offset[i]) for i in range(3)) < 0.02
        ):
            offset = relative
            held = True
            break

    if not held:
        return {"status": "failed", "reason": "No stable grasp verified"}

    if remaining() < 75:
        return {"status": "failed", "reason": "Insufficient placement budget"}

    state = sdk.get_state()
    target = state["objects"][plate]["pos"]
    hand = state["eef_pos"]
    travel = max(hand[2], target[2] + 0.12 - offset[2])
    state = move([hand[0], hand[1], travel], yaw, 1, 18)
    state = move(
        [target[0] - offset[0], target[1] - offset[1], travel],
        yaw, 1, 40, 0.008
    )

    carried = state["objects"][bowl]["pos"]
    hand = state["eef_pos"]
    relative = [carried[i] - hand[i] for i in range(3)]
    if max(abs(relative[i] - offset[i]) for i in range(3)) > 0.035:
        return {"status": "failed", "reason": "Grasp slipped during transport"}

    target = state["objects"][plate]["pos"]
    if distance(carried, target) > 0.018:
        state = move(
            [
                hand[0] + target[0] - carried[0],
                hand[1] + target[1] - carried[1],
                hand[2],
            ],
            yaw, 1, 18, 0.006
        )

    carried = state["objects"][bowl]["pos"]
    hand = state["eef_pos"]
    offset = [carried[i] - hand[i] for i in range(3)]
    target = state["objects"][plate]["pos"]
    state = move(
        [
            target[0] - offset[0],
            target[1] - offset[1],
            target[2] + 0.035 - offset[2],
        ],
        yaw, 1, min(30, max(0, remaining() - 30)), 0.008
    )

    carried = state["objects"][bowl]["pos"]
    target = state["objects"][plate]["pos"]
    if distance(carried, target) > 0.03 or carried[2] - target[2] > 0.075:
        return {"status": "failed", "reason": "Placement pose not reached"}

    state = grip("open", 10)
    hand = state["eef_pos"]
    move([hand[0], hand[1], hand[2] + 0.12], yaw, -1, 18)
    state = grip("open", 8)

    final_bowl = state["objects"][bowl]["pos"]
    final_plate = state["objects"][plate]["pos"]
    if (
        distance(final_bowl, final_plate) < 0.04
        and -0.015 < final_bowl[2] - final_plate[2] < 0.065
        and state["gripper_width"] > 0.045
    ):
        return {"status": "done", "object": bowl, "target": plate}
    return {"status": "failed", "reason": "Final placement not verified"}
