def run_policy(mcp, params):
    def pause(reason, state):
        return {
            "status": "paused_for_operator",
            "reason": reason,
            "required_kind": "environment_clearance",
            "policy_state": state,
        }

    def count(counts, zone, category):
        return counts.get(zone, {}).get(category, 0)

    def compile_goals(plan):
        legs = plan["legs"]
        staged = plan["mode"] in ("ordered_sequence", "ordered_revisit")
        if plan["mode"] == "transfer":
            delivered = set()
            for leg in legs:
                cat = leg["category"]
                if (cat, leg["source_zone"]) in delivered:
                    staged = True
                delivered.add((cat, leg["target_receptacle"]))

        if not staged and plan.get("target_counts"):
            goals = [
                (row["category"], row["source_zone"],
                 row["target_receptacle"], row["count"])
                for row in plan["target_counts"]
            ]
            return [], goals

        # A revisit consumes a previous delivery. Only the net outstanding
        # deliveries at each receptacle are required in the final view.
        balance = {}
        incoming = {}
        stages = []
        for leg in legs:
            cat = leg["category"]
            src = leg["source_zone"]
            dst = leg["target_receptacle"]
            balance[cat, src] = max(0, balance.get((cat, src), 0) - 1)
            balance[cat, dst] = balance.get((cat, dst), 0) + 1
            incoming[cat, dst] = src
            stages.append((cat, src, dst, balance[cat, dst]))

        goals = [
            (cat, incoming[cat, dst], dst, amount)
            for (cat, dst), amount in balance.items()
            if amount and (cat, dst) in incoming
        ]
        return stages if staged else [], goals

    def scene_counts(obs, state, pending):
        visible = obs["zone_category_counts"]
        counts = {zone: dict(row) for zone, row in visible.items()}
        previous = state.get("counts", {})
        totals = state.setdefault("visible_peaks", {})
        categories = set(totals)
        for row in visible.values():
            categories.update(row)

        for cat in sorted(categories):
            seen = sum(row.get(cat, 0) for row in visible.values())
            totals[cat] = max(totals.get(cat, 0), seen)
            missing = totals[cat] - seen
            if not missing or obs.get("unaccounted_table_3d_clusters", 0):
                continue

            # Retain earlier evidence for a hidden item only when measured
            # pile height supports occlusion and its location is unambiguous.
            possible = []
            for zone, rec in obs["receptacles"].items():
                if rec.get("pile_max_height_m", 0) < 0.036:
                    continue
                expected = count(previous, zone, cat)
                if pending and pending["category"] == cat:
                    src = pending["source"]
                    if (pending["phase"] == "place_sent"
                            and count(visible, src, cat) < pending["source_visible"]):
                        if zone == pending["destination"]:
                            expected += 1
                        if zone == src:
                            expected -= 1
                gap = expected - count(visible, zone, cat)
                if gap > 0:
                    possible.append((zone, gap))
            if len(possible) == 1:
                zone, gap = possible[0]
                counts.setdefault(zone, {})[cat] = (
                    count(visible, zone, cat) + min(missing, gap)
                )
        return counts

    resume = params.get("hitl_resume") or {}
    committed = resume.get("committed_non_idempotent_tools") or []
    state = resume.get("policy_state") or params.get("policy_state") or {}

    # The four production schemas expose expected_step_seq for motion.
    # They expose neither a command_id argument nor a receipt-query tool.
    # Journal each dispatch before issuing it and preserve uncertain receipts.
    def command_key(tool, seq):
        return tool + "/" + str(seq)

    def dispatched(tool, seq):
        key = command_key(tool, seq)
        if key in state["sent"] or key in committed:
            return True
        for entry in committed:
            if isinstance(entry, dict):
                if entry.get("command_id") == key:
                    return True
                if (entry.get("tool", entry.get("name")) == tool
                        and entry.get("expected_step_seq") == seq):
                    return True
        return False

    def mark(tool, seq):
        state["sent"].append(command_key(tool, seq))

    def place(pending, seq):
        if dispatched("place_on_receptacle_3d", seq):
            return pause("Placement was already dispatched at this step", state)
        pending["phase"] = "place_sent"
        mark("place_on_receptacle_3d", seq)
        receipt = mcp.place_on_receptacle_3d(
            drop_xy=pending["slot"],
            yaw_rad=pending["place_yaw"],
            expected_step_seq=seq,
        )
        if receipt.get("status") == "unknown":
            return pause("Placement receipt unknown", state)
        return None

    while True:
        obs = mcp.observe_workcell_rgbd()
        if obs.get("status") != "ok":
            return {
                "status": "paused_for_operator",
                "reason": obs.get("status"),
                "required_kind": "environment_clearance",
            }

        plan = obs["parsed_plan"]
        scene = obs.get("cursor", {}).get("scene_id")
        epoch = obs.get("cursor", {}).get("epoch")
        if (state.get("plan") != plan or state.get("scene") != scene
                or state.get("epoch") != epoch):
            state = {
                "plan": plan, "scene": scene, "epoch": epoch,
                "stage": 0, "sent": [], "attempts": {}, "pending": None,
            }
        params["policy_state"] = state
        seq = obs["step_seq"]
        pending = state["pending"]

        if obs["gripper_holding"]:
            if not pending or pending["phase"] != "pick_sent":
                return pause("Held object needs placement reconciliation", state)
            result = place(pending, seq)
            if result:
                return result
            continue

        if obs["arm_occluding_workspace"]:
            if obs["steps_remaining"] <= 0 or dispatched("retract_clear_view", seq):
                return pause("Unable to establish a clear view", state)
            mark("retract_clear_view", seq)
            receipt = mcp.retract_clear_view(expected_step_seq=seq)
            if receipt.get("status") == "unknown":
                return pause("Retraction receipt unknown", state)
            continue

        counts = scene_counts(obs, state, pending)
        state["counts"] = counts
        state["pending"] = None
        stages, goals = compile_goals(plan)
        excluded = plan.get("excluded_categories") or []
        if any(goal[0] in excluded for goal in stages + goals):
            return pause("Plan requests movement of an excluded category", state)

        while state["stage"] < len(stages):
            cat, src, dst, need = stages[state["stage"]]
            if count(counts, dst, cat) < need:
                break
            state["stage"] += 1

        if state["stage"] < len(stages):
            outstanding = [stages[state["stage"]]]
        else:
            outstanding = [
                goal for goal in goals
                if count(counts, goal[2], goal[0]) < goal[3]
            ]
        if not outstanding:
            return {"status": "completed", "zone_category_counts": counts}

        # Placement includes the lift and clear-view retreat. Reserve a full
        # nominal pick/place cycle before starting another acquisition.
        if obs["steps_remaining"] < 55:
            return pause("Insufficient steps for another pick and placement", state)
        if dispatched("pick_object_3d", seq):
            return pause("Acquisition was already dispatched at this step", state)

        choices = []
        for index, goal in enumerate(outstanding):
            cat, src, dst, need = goal
            rec = obs["receptacles"].get(dst, {})
            slots = rec.get("free_drop_slots_xy") or []
            yaws = rec.get("free_drop_yaws_rad") or []
            if not slots or not yaws:
                continue

            objects = [obj for obj in obs["objects"] if obj["category"] == cat]
            matches = [obj for obj in objects if obj["current_zone"] == src]
            if (not matches and src != "table"
                    and plan["mode"] in ("transfer", "ordered_revisit")):
                matches = [obj for obj in objects if obj["current_zone"] == "table"]

            for obj in matches:
                track = str(obj["track_id"])
                group = str(state["stage"]) + "/" + cat + "/" + src + "/" + dst
                attempt = group + "/" + track
                rank = (
                    state["attempts"].get(group, 0),
                    state["attempts"].get(attempt, 0),
                    index, -obj["jaw_clearance_m"], track,
                )
                choices.append((rank, obj, dst, slots[0], yaws[0], group, attempt))

        if not choices:
            return pause("No visible requested source and drop-slot pair", state)

        def choice_rank(choice):
            return choice[0]

        rank, obj, dst, slot, yaw, group, attempt = min(choices, key=choice_rank)
        for key in (group, attempt):
            state["attempts"][key] = state["attempts"].get(key, 0) + 1

        src = obj["current_zone"]
        cat = obj["category"]
        pending = {
            "category": cat, "track_id": obj["track_id"],
            "source": src, "destination": dst,
            "source_visible": count(obs["zone_category_counts"], src, cat),
            "slot": list(slot), "place_yaw": yaw, "phase": "pick_sent",
        }
        state["pending"] = pending
        mark("pick_object_3d", seq)
        pick = mcp.pick_object_3d(
            target_xyz=obj["grasp_xyz"],
            yaw_rad=obj["grasp_yaw_rad"],
            expected_step_seq=seq,
        )
        if pick.get("grasped") is True:
            result = place(pending, pick["step_seq"])
            if result:
                return result
        elif pick.get("status") == "unknown":
            return pause("Acquisition receipt unknown", state)
