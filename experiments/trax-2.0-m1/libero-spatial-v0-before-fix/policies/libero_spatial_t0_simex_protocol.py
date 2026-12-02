def run_policy(sdk):
    state = sdk.get_state()
    objects = state["objects"]
    sites = state["sites"]
    bowls = sorted([name for name in objects if "black_bowl" in name])
    plates = sorted([name for name in objects if "plate" in name])
    ramekins = sorted([name for name in objects if "ramekin" in name])
    regions = sorted([
        name for name in sites
        if "between" in name and "plate" in name and "ramekin" in name
    ])
    if not bowls or not plates or not ramekins:
        return {"status": "failed", "reason": "Required objects missing"}

    candidates = []
    for bowl_name in bowls:
        bowl = objects[bowl_name]["pos"]
        for plate_name in plates:
            plate = objects[plate_name]["pos"]
            for ramekin_name in ramekins:
                ramekin = objects[ramekin_name]["pos"]
                vx = ramekin[0] - plate[0]
                vy = ramekin[1] - plate[1]
                length2 = max(vx * vx + vy * vy, 0.000001)
                t = ((bowl[0] - plate[0]) * vx +
                     (bowl[1] - plate[1]) * vy) / length2
                cross = hypot(
                    bowl[0] - plate[0] - t * vx,
                    bowl[1] - plate[1] - t * vy
                )
                score = cross + sqrt(length2) * max(0.0, -t, t - 1.0)
                score += 0.015 * abs(t - 0.5)
                region_name = ""
                if regions:
                    region_name = min(
                        regions,
                        key=lambda name: hypot(
                            bowl[0] - sites[name][0],
                            bowl[1] - sites[name][1]
                        )
                    )
                    score += hypot(
                        bowl[0] - sites[region_name][0],
                        bowl[1] - sites[region_name][1]
                    )
                candidates.append([
                    score, bowl_name, plate_name, ramekin_name,
                    region_name, t, cross
                ])

    candidates = sorted(candidates)
    selected = candidates[0]
    bowl_name = selected[1]
    plate_name = selected[2]
    initial_bowl = list(objects[bowl_name]["pos"])
    initial_plate = list(objects[plate_name]["pos"])
    limit = min(450, state["max_steps"])
    base_yaw = state["eef_yaw"]
    diagnostics = [{
        "stage": "grounding",
        "object": bowl_name,
        "object_site": bowl_name + "_default_site",
        "object_pos": initial_bowl,
        "target": plate_name,
        "target_pos": initial_plate,
        "ramekin": selected[3],
        "region": selected[4],
        "segment_fraction": selected[5],
        "segment_distance": selected[6],
        "candidates": candidates
    }]

    def remaining():
        return max(0, limit - sdk.get_state()["steps_used"])

    def move(pos, yaw, action, steps, tolerance=0.01):
        budget = min(steps, remaining())
        if budget <= 0:
            return False
        result = sdk.move_to(
            pos, yaw=yaw, gripper=action,
            max_steps=budget, tol=tolerance
        )
        return result["reached"]

    def grip(action, steps):
        budget = min(steps, remaining())
        if budget > 0:
            return sdk.set_gripper(action, steps=budget)
        return {"gripper_width": 0.0, "grasped_hint": False}

    held = False
    yaw = base_yaw
    for attempt in range(3):
        if remaining() < 145:
            break
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        clearance = max(bowl[2], plate[2]) + 0.16
        yaw = base_yaw + (pi / 2.0 if attempt == 1 else 0.0)
        move(
            [eef[0], eef[1], max(eef[2], clearance)],
            yaw, "open", 22
        )
        grip("open", 7)
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        move([bowl[0], bowl[1], clearance], yaw, "open", 32)
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        eef = state["eef_pos"]
        if hypot(eef[0] - bowl[0], eef[1] - bowl[1]) > 0.02:
            diagnostics.append({"stage": "approach", "attempt": attempt})
            continue

        offset = [0.025, 0.012, 0.04][attempt]
        move(
            [bowl[0], bowl[1], bowl[2] + 0.075],
            yaw, "open", 18, 0.008
        )
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        move(
            [bowl[0], bowl[1], bowl[2] + offset],
            yaw, "open", 28, 0.006
        )
        state = sdk.get_state()
        bowl = list(state["objects"][bowl_name]["pos"])
        eef = list(state["eef_pos"])
        if hypot(eef[0] - bowl[0], eef[1] - bowl[1]) > 0.02:
            diagnostics.append({"stage": "grasp_alignment", "attempt": attempt})
            continue
        before = list(bowl)
        closure = grip("close", 16)
        state = sdk.get_state()
        eef = state["eef_pos"]
        move(
            [eef[0], eef[1], eef[2] + 0.09],
            yaw, "close", 28, 0.009
        )
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        eef = state["eef_pos"]
        lift = bowl[2] - before[2]
        held = (
            lift > 0.035 and
            hypot(bowl[0] - eef[0], bowl[1] - eef[1]) < 0.06
        )
        diagnostics.append({
            "stage": "grasp",
            "attempt": attempt,
            "offset": offset,
            "lift": lift,
            "gripper_width": state["gripper_width"],
            "grasped_hint": closure["grasped_hint"]
        })
        if held:
            break
        grip("open", 6)

    if not held:
        return {
            "status": "failed",
            "reason": "Selected bowl did not lift",
            "diagnostics": diagnostics
        }

    if remaining() < 90:
        return {
            "status": "failed",
            "reason": "Insufficient placement budget",
            "diagnostics": diagnostics
        }

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    eef = state["eef_pos"]
    transport_z = max(initial_bowl[2], plate[2]) + 0.13
    move(
        [eef[0], eef[1], eef[2] + max(0.0, transport_z - bowl[2])],
        yaw, "close", 20
    )
    for stage in range(2):
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        if bowl[2] < initial_bowl[2] + 0.03:
            return {
                "status": "failed",
                "reason": "Bowl slipped",
                "diagnostics": diagnostics
            }
        if hypot(plate[0] - bowl[0], plate[1] - bowl[1]) < 0.009:
            break
        if remaining() < 65:
            break
        move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2] + max(0.0, transport_z - bowl[2])
            ],
            yaw, "close", min(32, remaining() - 48), 0.007
        )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    if hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025:
        return {
            "status": "failed",
            "reason": "Target alignment failed",
            "diagnostics": diagnostics
        }

    for height in [0.05, 0.018]:
        if remaining() < 30:
            break
        state = sdk.get_state()
        bowl = state["objects"][bowl_name]["pos"]
        plate = state["objects"][plate_name]["pos"]
        eef = state["eef_pos"]
        resting_z = plate[2] + initial_bowl[2] - initial_plate[2]
        move(
            [
                eef[0] + plate[0] - bowl[0],
                eef[1] + plate[1] - bowl[1],
                eef[2] + resting_z + height - bowl[2]
            ],
            yaw, "close", min(25, remaining() - 25), 0.008
        )

    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    resting_z = plate[2] + initial_bowl[2] - initial_plate[2]
    if (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) > 0.025 or
        bowl[2] > resting_z + 0.06 or remaining() < 15
    ):
        return {
            "status": "failed",
            "reason": "Release pose not verified",
            "diagnostics": diagnostics
        }

    grip("open", 10)
    state = sdk.get_state()
    eef = state["eef_pos"]
    move(
        [eef[0], eef[1], eef[2] + 0.12],
        yaw, "open", min(20, max(0, remaining() - 5)), 0.012
    )
    grip("open", min(8, remaining()))
    state = sdk.get_state()
    bowl = state["objects"][bowl_name]["pos"]
    plate = state["objects"][plate_name]["pos"]
    resting_z = plate[2] + initial_bowl[2] - initial_plate[2]
    verified = (
        hypot(bowl[0] - plate[0], bowl[1] - plate[1]) < 0.035 and
        resting_z - 0.01 <= bowl[2] <= resting_z + 0.045
    )
    return {
        "status": "done" if verified else "failed",
        "reason": "Placement pose verified" if verified else "Placement not verified",
        "object": bowl_name,
        "target": plate_name,
        "object_pos": list(bowl),
        "target_pos": list(plate),
        "diagnostics": diagnostics
    }
