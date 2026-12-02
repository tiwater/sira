def run_policy(mcp, params):
    params = params or {}
    task_id = params.get("task_id", "pick_and_place_zone")
    required_targets = {
        "pick_green_and_place_zone": "green_cylinder",
        "lift_red_object": "red_cylinder",
    }
    target_id = required_targets.get(task_id) or params.get("target_object_id")
    if target_id is None and task_id != "pick_ambiguous_cylinder":
        target_id = "red_cylinder"

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def observe():
        return mcp.get_robot_state(), mcp.get_scene_objects()

    def find_object(scene):
        matches = [
            obj for obj in scene.get("objects", [])
            if obj.get("id") == target_id
        ]
        require(len(matches) == 1, "Target object is missing or ambiguous")
        return matches[0]

    def held(state, scene):
        return (
            state.get("grasped_object_id") == target_id
            and find_object(scene).get("grasped") is True
        )

    def reachable(xyz):
        radius = (
            (xyz[0] - base[0]) ** 2 + (xyz[1] - base[1]) ** 2
        ) ** 0.5
        return (
            bounds["radial_from_base_min_m"] <= radius
            <= bounds["radial_from_base_max_m"]
            and bounds["z_min_m"] <= xyz[2] <= bounds["z_max_m"]
        )

    def move(xyz, carrying=False):
        require(reachable(xyz), "Required pose is outside the workspace")
        result = mcp.move_ee(
            x=xyz[0], y=xyz[1], z=xyz[2], steps=80
        )
        state, scene = observe()
        if isinstance(result, dict):
            require(
                result.get("status") != "limit_refusal"
                and not result.get("limit_refusal"),
                "Motion was refused",
            )
        if carrying:
            require(held(state, scene), "Target was lost during transport")
        # Each caller checks the physical effect needed by its next stage.
        # Cartesian tracking error alone is not a task failure.
        return state, scene

    def released(state, scene):
        return (
            state.get("grasped_object_id") is None
            and not find_object(scene).get("grasped")
            and state["gripper_open_ratio"] >= 0.9
        )

    def placement_ready(state, scene):
        obj = find_object(scene)
        zone = scene["zones"][zone_name]
        error = sum(
            (obj["world_m"][i] - zone[i]) ** 2 for i in (0, 1)
        ) ** 0.5
        return (
            held(state, scene)
            and error <= 0.028
            and obj["height_above_table_m"] <= resting_height + 0.020
        )

    outcome = {"status": "failed", "task_id": task_id}
    acted = False
    state = scene = None
    try:
        state, scene = observe()
        if target_id is None:
            cylinders = [
                obj for obj in scene.get("objects", [])
                if "cylinder" in str(obj.get("appearance", "")).lower()
                or "cylinder" in str(obj.get("id", "")).lower()
            ]
            require(
                len(cylinders) == 1,
                "Ambiguous cylinder task requires target_object_id",
            )
            target_id = cylinders[0]["id"]

        obj = find_object(scene)
        require(
            state.get("grasped_object_id") in (None, target_id),
            "A different object is already held",
        )
        bounds = state["workspace_bounds_m"]
        base = state["base_pos_m"]
        table_z = scene["table_top_z_m"]
        resting_height = obj["height_above_table_m"]
        safe_z = min(
            bounds["z_max_m"],
            max(table_z + 0.16, obj["world_m"][2] + 0.10),
        )
        zone_name = (
            "station_pad" if task_id == "place_and_activate_station"
            else params.get("target_zone_id", "target_zone_a")
        )
        if task_id == "pick_green_and_place_zone":
            zone_name = "target_zone_a"
        if task_id != "lift_red_object":
            require(
                zone_name in scene.get("zones", {}),
                "Destination zone is missing",
            )

        acted = True
        if not held(state, scene):
            mcp.set_gripper(open_ratio=1.0)
            state, scene = observe()
            require(released(state, scene), "Gripper did not open")

            for attempt in range(2):
                obj = find_object(scene)
                state, scene = move([
                    obj["world_m"][0], obj["world_m"][1], safe_z
                ])
                require(
                    state["ee_pos_m"][2] >= table_z + 0.09,
                    "Approach clearance was not established",
                )
                obj = find_object(scene)
                x, y, z = obj["world_m"]
                state, scene = move([
                    x, y, max(bounds["z_min_m"], z + 0.017)
                ])

                # Close only near the live intended target, and only when
                # another object is not closer to the gripper.
                obj = find_object(scene)
                ee = state["ee_pos_m"]

                def distance(other):
                    return sum(
                        (other["world_m"][i] - ee[i]) ** 2
                        for i in range(3)
                    ) ** 0.5

                target_distance = distance(obj)
                others = [
                    distance(other) for other in scene.get("objects", [])
                    if other["id"] != target_id
                ]
                if target_distance > 0.045 or (
                    others and min(others) <= target_distance
                ):
                    continue

                mcp.set_gripper(open_ratio=0.0)
                state, scene = observe()
                if state.get("grasped_object_id") not in (None, target_id):
                    mcp.set_gripper(open_ratio=1.0)
                    state, scene = observe()
                    raise ValueError("Unexpected grasp released; transport prohibited")
                if held(state, scene):
                    break
                mcp.set_gripper(open_ratio=1.0)
                state, scene = observe()
                require(released(state, scene), "Gripper did not reopen")
            require(held(state, scene), "Target grasp was not established")

        # Transport requires measured object clearance and a maintained hold.
        for attempt in range(2):
            ee = state["ee_pos_m"]
            state, scene = move([ee[0], ee[1], safe_z], carrying=True)
            obj = find_object(scene)
            if obj["height_above_table_m"] >= resting_height + 0.045:
                break
        require(
            obj["height_above_table_m"] >= resting_height + 0.045,
            "Target did not lift cleanly",
        )

        if task_id != "lift_red_object":
            offset = [
                obj["world_m"][i] - state["ee_pos_m"][i]
                for i in range(3)
            ]
            zone = scene["zones"][zone_name]
            state, scene = move([
                zone[0] - offset[0], zone[1] - offset[1], safe_z
            ], carrying=True)
            require(
                find_object(scene)["height_above_table_m"]
                >= resting_height + 0.045,
                "Transport clearance was lost",
            )

            # Recompute from live object-to-gripper geometry. Small IK errors
            # are acceptable when the object is already safely over the zone.
            for attempt in range(3):
                obj = find_object(scene)
                zone = scene["zones"][zone_name]
                ee = state["ee_pos_m"]
                desired_center = [
                    zone[0], zone[1], zone[2] + resting_height + 0.003
                ]
                command = [
                    ee[i] + desired_center[i] - obj["world_m"][i]
                    for i in range(3)
                ]
                command[2] = min(
                    bounds["z_max_m"], max(bounds["z_min_m"], command[2])
                )
                state, scene = move(command, carrying=True)
                if placement_ready(state, scene):
                    break
            require(
                placement_ready(state, scene),
                "Target is not yet in a safe release position",
            )

            mcp.set_gripper(open_ratio=1.0)
            state, scene = observe()
            require(released(state, scene), "Target release was not established")

            # Retract vertically from the observed pose after release.
            ee = state["ee_pos_m"]
            state, scene = move([ee[0], ee[1], safe_z])
            require(
                state["ee_pos_m"][2] >= table_z + 0.09,
                "Retraction clearance was not established",
            )
            obj = find_object(scene)
            zone = scene["zones"][zone_name]
            zone_error = sum(
                (obj["world_m"][i] - zone[i]) ** 2 for i in (0, 1)
            ) ** 0.5
            require(
                released(state, scene) and zone_error <= 0.032,
                "Released target missed its zone",
            )

            if task_id == "place_and_activate_station":
                command_id = params.get("command_id")
                require(
                    bool(command_id),
                    "Station activation requires a stable command_id",
                )
                receipt = mcp.activate_workstation(command_id=command_id)
                if receipt.get("status") == "unknown":
                    receipt = mcp.query_command_status(command_id=command_id)
                    require(
                        receipt.get("status") != "unknown",
                        "Station command remains unresolved",
                    )
                scene = mcp.get_scene_objects()
                require(
                    scene.get("workstation", {}).get("active") is True,
                    "Station activation was not observed",
                )

        outcome = {
            "status": "pending_verification",
            "picked": target_id,
            "task_id": task_id,
        }
    except Exception as exc:
        outcome["detail"] = str(exc)
    finally:
        if acted:
            try:
                # Never carry a failed placement away from its destination
                # merely to satisfy cleanup. Home is safe after release.
                state, scene = observe()
                if state.get("grasped_object_id") is None:
                    mcp.go_home()
                    state, scene = observe()
                    require(
                        state.get("grasped_object_id") is None,
                        "Unexpected grasp during final retraction",
                    )
                elif task_id != "lift_red_object":
                    outcome["cleanup_detail"] = (
                        "Home deferred because an object remains held"
                    )
            except Exception as exc:
                outcome["status"] = "failed"
                outcome["retraction_error"] = str(exc)

    try:
        verification = mcp.verify_task(task_id=task_id)
        outcome["verification"] = verification
        if outcome["status"] == "pending_verification":
            outcome["status"] = (
                "completed" if verification.get("passed") else "failed"
            )
    except Exception as exc:
        outcome["status"] = "failed"
        outcome["verification_error"] = str(exc)
    return outcome
