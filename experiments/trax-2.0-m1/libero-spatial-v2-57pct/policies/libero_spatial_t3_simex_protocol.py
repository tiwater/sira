def run_policy(sdk):
    def remaining():
        state = sdk.get_state()
        return max(0, min(450, state["max_steps"]) - state["steps_used"])

    def move(point, yaw, action, steps=30, tol=0.008):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        return sdk.move_to(
            point, yaw=yaw, gripper=action, max_steps=budget, tol=tol
        )["reached"]

    def grip(action, steps=12):
        budget = min(steps, remaining())
        if budget > 0:
            return sdk.set_gripper(action, steps=budget)
        return {"gripper_width": 0.0, "grasped_hint": False}

    def position(state, name):
        return list(state["objects"][name]["pos"])

    state = sdk.get_state()
    objects = state["objects"]
    bowls = sorted([name for name in objects if "black_bowl" in name])
    boxes = sorted([name for name in objects if "cookie" in name])
    plates = sorted([name for name in objects if "plate" in name])
    if not bowls or not boxes or not plates:
        return {"status": "failed", "reason": "Required objects unavailable"}

    candidates = []
    for bowl in bowls:
        bowl_pos = position(state, bowl)
        for box in boxes:
            box_pos = position(state, box)
            lateral = hypot(bowl_pos[0] - box_pos[0], bowl_pos[1] - box_pos[1])
            vertical = bowl_pos[2] - box_pos[2]
            if lateral < 0.085 and -0.015 < vertical < 0.16:
                candidates.append((lateral + 0.2 * abs(vertical), bowl, box))

    candidates = sorted(candidates)
    if not candidates:
        return {"status": "failed", "reason": "No black bowl on cookie box"}

    target = candidates[0][1]
    box = candidates[0][2]
    for candidate in candidates[1:]:
        if candidate[1] != target and candidate[0] - candidates[0][0] < 0.01:
            return {"status": "failed", "reason": "Ambiguous source grounding"}

    if len(plates) == 1:
        plate = plates[0]
    elif "main_table_plate_region" in state["sites"]:
        region = state["sites"]["main_table_plate_region"]
        ranked = sorted([
            (hypot(objects[name]["pos"][0] - region[0],
                   objects[name]["pos"][1] - region[1]), name)
            for name in plates
        ])
        plate = ranked[0][1]
    else:
        return {"status": "failed", "reason": "Ambiguous destination grounding"}

    grounding = {
        "bowl": target,
        "support": box,
        "plate": plate,
        "bowl_origin": position(state, target),
        "support_origin": position(state, box),
        "plate_origin": position(state, plate)
    }
    for name in [target, box, plate]:
        site = name + "_default_site"
        if site in state["sites"]:
            grounding[site] = list(state["sites"][site])

    yaw = state["eef_yaw"]
    attempts = []
    held = False

    # Default sites identify object origins, not necessarily finger contact heights.
    for height_offset in [0.055, 0.04, 0.075]:
        if remaining() < 165:
            break
        state = sdk.get_state()
        bowl_pos = position(state, target)
        eef = state["eef_pos"]
        travel_z = max(eef[2], bowl_pos[2] + 0.17)

        move([eef[0], eef[1], travel_z], yaw, "open", 25, 0.012)
        grip("open", 8)
        move([bowl_pos[0], bowl_pos[1], travel_z], yaw, "open", 32)

        state = sdk.get_state()
        bowl_pos = position(state, target)
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl_pos[0], eef[1] - bowl_pos[1]) > 0.018:
            continue

        grasp_point = [bowl_pos[0], bowl_pos[1], bowl_pos[2] + height_offset]
        move(grasp_point, yaw, "open", 35, 0.006)
        state = sdk.get_state()
        eef = state["eef_pos"]
        if sqrt(sum((eef[i] - grasp_point[i]) ** 2 for i in range(3))) > 0.018:
            attempts.append({"height_offset": height_offset, "reason": "Approach blocked"})
            continue

        before = position(state, target)
        box_before = position(state, box)
        closed = grip("close", 18)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move([eef[0], eef[1], eef[2] + 0.085], yaw, "close", 28)

        state = sdk.get_state()
        bowl_pos = position(state, target)
        eef = state["eef_pos"]
        lift = bowl_pos[2] - before[2]
        box_lift = position(state, box)[2] - box_before[2]
        attempts.append({
            "height_offset": height_offset,
            "bowl_lift": lift,
            "box_lift": box_lift,
            "closed_width": closed["gripper_width"]
        })
        held = (
            lift > 0.045
            and box_lift < 0.025
            and hypot(bowl_pos[0] - eef[0], bowl_pos[1] - eef[1]) < 0.065
            and state["gripper_width"] > 0.012
        )
        if held:
            break
        grip("open", 8)

    if not held:
        return {
            "status": "failed",
            "reason": "Grasp not verified",
            "grounding": grounding,
            "attempts": attempts
        }

    state = sdk.get_state()
    bowl_pos = position(state, target)
    plate_pos = position(state, plate)
    eef = state["eef_pos"]
    reference_offset = [bowl_pos[i] - eef[i] for i in range(3)]
    carry_z = max(eef[2], plate_pos[2] + 0.14 - reference_offset[2],
                  grounding["support_origin"][2] + 0.14 - reference_offset[2])
    move([eef[0], eef[1], carry_z], yaw, "close", 23)
    move([plate_pos[0] - reference_offset[0],
          plate_pos[1] - reference_offset[1], carry_z],
         yaw, "close", 40)

    for height in [0.06, 0.022]:
        if remaining() < 42:
            break
        state = sdk.get_state()
        bowl_pos = position(state, target)
        plate_pos = position(state, plate)
        eef = state["eef_pos"]
        offset = [bowl_pos[i] - eef[i] for i in range(3)]
        drift = sqrt(sum((offset[i] - reference_offset[i]) ** 2 for i in range(3)))
        if drift > 0.035:
            return {
                "status": "failed",
                "reason": "Grasp lost during transport",
                "grounding": grounding,
                "attempts": attempts
            }
        move([plate_pos[0] - offset[0],
              plate_pos[1] - offset[1],
              plate_pos[2] + height - offset[2]],
             yaw, "close", min(30, remaining() - 36), 0.006)

    state = sdk.get_state()
    bowl_pos = position(state, target)
    plate_pos = position(state, plate)
    if (hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) > 0.025
            or not -0.008 < bowl_pos[2] - plate_pos[2] < 0.05):
        return {
            "status": "failed",
            "reason": "Release pose not verified",
            "grounding": grounding,
            "attempts": attempts
        }

    grip("open", 12)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move([eef[0], eef[1], eef[2] + 0.10], yaw, "open", 20, 0.012)
    grip("open", 8)

    state = sdk.get_state()
    bowl_pos = position(state, target)
    plate_pos = position(state, plate)
    success = (
        hypot(bowl_pos[0] - plate_pos[0], bowl_pos[1] - plate_pos[1]) < 0.04
        and -0.01 < bowl_pos[2] - plate_pos[2] < 0.055
        and state["gripper_width"] > 0.04
    )
    return {
        "status": "done" if success else "failed",
        "reason": "Placement verified" if success else "Placement verification failed",
        "grounding": grounding,
        "attempts": attempts,
        "bowl_final": bowl_pos,
        "plate_final": plate_pos
    }
