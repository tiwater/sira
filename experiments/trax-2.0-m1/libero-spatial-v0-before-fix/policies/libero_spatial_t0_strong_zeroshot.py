def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    bowls = [name for name in objects if "black_bowl" in name]
    plates = [name for name in objects if "plate" in name]
    ramekins = [name for name in objects if "ramekin" in name]
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects not found"}

    plate_name = plates[0]
    plate = objects[plate_name]["pos"]
    ramekin = objects[ramekins[0]]["pos"]
    vx = ramekin[0] - plate[0]
    vy = ramekin[1] - plate[1]
    length2 = max(vx * vx + vy * vy, 0.000001)
    regions = [
        name for name in state["sites"]
        if "between" in name and "plate" in name and "ramekin" in name
    ]

    def target_score(name):
        pos = objects[name]["pos"]
        t = ((pos[0] - plate[0]) * vx + (pos[1] - plate[1]) * vy) / length2
        projection = min(1.0, max(0.0, t))
        dx = pos[0] - plate[0] - projection * vx
        dy = pos[1] - plate[1] - projection * vy
        score = dx * dx + dy * dy + 0.1 * length2 * (t - 0.5) ** 2
        if regions:
            region = state["sites"][regions[0]]
            score += (pos[0] - region[0]) ** 2 + (pos[1] - region[1]) ** 2
        return score

    bowl_name = sorted(bowls, key=target_score)[0]
    initial_bowl_z = objects[bowl_name]["pos"][2]
    initial_plate_z = plate[2]
    limit = min(450, state["max_steps"])

    def remaining():
        return limit - sdk.get_state()["steps_used"]

    def move(pos, yaw, grip, steps):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=grip, max_steps=budget, tol=0.008
        )
        return result["reached"]

    def grip(action, steps):
        budget = min(steps, remaining())
        if budget > 0:
            sdk.set_gripper(action, steps=budget)

    held = False
    grasp_yaw = state["eef_yaw"]
    for attempt in range(2):
        if remaining() < 160:
            break
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        clearance = max(bowl[2], plate[2]) + 0.17
        grasp_yaw = state["eef_yaw"] + attempt * pi / 2.0

        if not move(
            [state["eef_pos"][0], state["eef_pos"][1], clearance],
            grasp_yaw, None, 35
        ):
            continue
        grip("open", 8)
        if not move([bowl[0], bowl[1], clearance], grasp_yaw, "open", 45):
            continue

        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        grasp_z = bowl[2] + (0.012 if attempt == 0 else 0.002)
        if not move([bowl[0], bowl[1], grasp_z], grasp_yaw, "open", 40):
            continue

        before = sdk.get_state()["objects"][bowl_name]["pos"]
        grip("close", 15)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move([eef[0], eef[1], clearance], grasp_yaw, "close", 40)
        state = sdk.get_state()
        lifted = state["objects"][bowl_name]["pos"]
        if (
            lifted[2] - before[2] > 0.055
            and hypot(lifted[0] - state["eef_pos"][0],
                      lifted[1] - state["eef_pos"][1]) < 0.075
        ):
            held = True
            break

    if not held:
        return {"status": "failed", "reason": "Bowl did not follow the lift"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    plate = state["objects"][plate_name]["pos"]
    transport_z = max(eef[2], plate[2] + 0.17 - offset[2])
    if not move(
        [plate[0] - offset[0], plate[1] - offset[1], transport_z],
        grasp_yaw, "close", 55
    ):
        return {"status": "failed", "reason": "Could not reach above plate"}

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    if bowl[2] < initial_bowl_z + 0.045:
        return {"status": "failed", "reason": "Bowl slipped during transport"}

    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    offset = [bowl[i] - eef[i] for i in range(3)]
    release_bowl_z = plate[2] + initial_bowl_z - initial_plate_z + 0.025
    if not move(
        [plate[0] - offset[0], plate[1] - offset[1],
         release_bowl_z - offset[2]],
        grasp_yaw, "close", 45
    ):
        return {"status": "failed", "reason": "Could not lower bowl onto plate"}

    grip("open", 15)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.13], grasp_yaw, "open", 30)
    grip("open", 15)

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    aligned = hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.045
    expected_z = plate[2] + initial_bowl_z - initial_plate_z
    settled = expected_z - 0.015 <= bowl[2] <= expected_z + 0.065
    return {
        "status": "done" if aligned and settled else "failed",
        "object": bowl_name,
        "reason": "Placement pose verified" if aligned and settled else "Placement pose not verified"
    }
