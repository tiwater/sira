def run_policy(mcp, params):
    """Task-neutral, zero-fabrication closed-loop tabletop manipulation policy."""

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
        legs = plan.get("legs") or []
        staged = plan.get("mode") in ("ordered_sequence", "ordered_revisit")
        if plan.get("mode") == "transfer":
            delivered = set()
            sources = {}
            for leg in legs:
                cat = leg["category"]
                src = leg["source_zone"]
                dst = leg["target_receptacle"]
                if (cat, src) in delivered or sources.get((cat, dst), src) != src:
                    staged = True
                delivered.add((cat, dst))
                sources[cat, dst] = src

        if not staged and plan.get("target_counts"):
            goals = [
                (
                    row["category"],
                    row["source_zone"],
                    row["target_receptacle"],
                    row["count"],
                )
                for row in plan["target_counts"]
            ]
            return [], goals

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

    def exclusion_work(obs, plan, counts, state):
        excluded = plan.get("excluded_categories") or []
        if not excluded:
            return [], "Missing exclusion criteria"

        routes = {}
        rows = plan.get("target_counts") or plan.get("legs") or []
        minimum = {}
        for row in rows:
            src = row["source_zone"]
            dst = row["target_receptacle"]
            routes.setdefault(src, {}).setdefault(dst, []).append(row["category"])
            if row["category"] not in excluded:
                minimum[dst] = minimum.get(dst, 0) + row.get("count", 1)

        if not routes:
            src = plan.get("source_zone") or "table"
            dst = plan.get("target_receptacle")
            if not dst:
                instruction = obs.get("instruction", "").lower().strip().rstrip(".!?")
                named = [
                    zone
                    for zone in obs["receptacles"]
                    if any(
                        instruction.endswith(prep + zone.replace("_", " "))
                        for prep in (" on the ", " onto the ", " to the ", " on ", " onto ", " to ")
                    )
                ]
                if len(named) != 1:
                    return [], "Cannot identify the exclusion destination"
                dst = named[0]
            routes[src] = {dst: []}
            minimum[dst] = 1

        work = []
        incoming = {}
        for src, destinations in routes.items():
            for dst in destinations:
                if dst == src or dst not in obs["receptacles"]:
                    return [], "Missing or ambiguous exclusion route"
                incoming.setdefault(dst, 0)
            for cat, amount in counts.get(src, {}).items():
                if not amount or cat in excluded:
                    continue
                matches = [dst for dst, cats in destinations.items() if cat in cats]
                if not matches and len(destinations) == 1:
                    matches = list(destinations)
                if len(matches) != 1:
                    return [], "Cannot route a visible non-excluded category"
                dst = matches[0]
                incoming[dst] += amount
                work.append((cat, src, dst, count(counts, dst, cat) + amount))

        expected = state.setdefault("exclusion_totals", {})
        for dst, remaining in incoming.items():
            present = sum(
                amount
                for cat, amount in counts.get(dst, {}).items()
                if cat not in excluded
            )
            if not obs.get("arm_occluding_workspace"):
                expected[dst] = max(expected.get(dst, 0), minimum.get(dst, 0), present + remaining)
            if not work and present < expected.get(dst, minimum.get(dst, 1)):
                return [], "Destination inventory does not account for all eligible items"

        if not work:
            if "table" in routes and obs.get("unaccounted_table_3d_clusters", 0) != 0:
                return [], "Unclassified table clusters prevent exclusion verification"
            for src in routes:
                if obs["receptacles"].get(src, {}).get("pile_max_height_m", 0) >= 0.036:
                    return [], "A source pile may conceal another eligible item"
        return work, None

    resume = params.get("hitl_resume") or {}
    committed = resume.get("committed_non_idempotent_tools") or []
    state = resume.get("policy_state") or params.get("policy_state") or {}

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
                if (
                    entry.get("tool", entry.get("name")) == tool
                    and entry.get("expected_step_seq") == seq
                ):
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
        pending["place_ok"] = receipt.get("ok") is True
        return None

    def choice_rank(choice):
        return choice[0]

    def future_table_departures(stages, stage_idx, cat):
        total = 0
        for s_cat, s_src, _, _ in stages[stage_idx + 1 :]:
            if s_cat == cat and s_src == "table":
                total += 1
        return total

    obs = mcp.observe_workcell_rgbd()
    if obs.get("status") != "ok":
        return pause(obs.get("status") or "Insufficient observability", state)

    for turn in range(obs["steps_remaining"] + 1):
        if turn:
            obs = mcp.observe_workcell_rgbd()
        if obs.get("status") != "ok":
            return pause(obs.get("status") or "Insufficient observability", state)

        plan = obs["parsed_plan"]
        scene = obs.get("cursor", {}).get("scene_id")
        epoch = obs.get("cursor", {}).get("epoch")
        if (
            state.get("plan") != plan
            or state.get("scene") != scene
            or state.get("epoch") != epoch
        ):
            state = {
                "plan": plan,
                "scene": scene,
                "epoch": epoch,
                "stage": 0,
                "sent": [],
                "attempts": {},
                "pending": None,
                "moved_tracks": {},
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

        occluded_at_budget_end = False
        if obs["arm_occluding_workspace"]:
            if obs["steps_remaining"] > 0 and not dispatched("retract_clear_view", seq):
                mark("retract_clear_view", seq)
                receipt = mcp.retract_clear_view(expected_step_seq=seq)
                if receipt.get("status") == "unknown":
                    return pause("Retraction receipt unknown", state)
                continue
            occluded_at_budget_end = True

        # Strictly sensor-backed counts: zero inferred or fabricated scene state.
        previous = state.get("counts", {})
        counts = {zone: dict(row) for zone, row in obs["zone_category_counts"].items()}
        initial = state.setdefault("initial_counts", previous or counts)
        stages, goals = compile_goals(plan)
        excluded = plan.get("excluded_categories") or []

        if stages and pending and pending["phase"] == "place_sent":
            stage = state["stage"]
            if stage >= len(stages):
                return pause("Pending placement has no corresponding stage", state)
            cat, src, dst, need = stages[stage]
            if (cat, dst) != (pending["category"], pending["destination"]):
                return pause("Pending placement differs from the active stage", state)
            locations = [
                obj["current_zone"]
                for obj in obs["objects"]
                if obj["track_id"] == pending["track_id"] and obj["category"] == cat
            ]
            moved_by_count = (
                count(counts, dst, cat) > count(previous, dst, cat)
                and count(counts, pending["actual_source"], cat) < pending["source_visible"]
            )
            if locations == [dst] or (not locations and moved_by_count):
                state["stage"] += 1
                state["moved_tracks"][cat] = str(pending["track_id"])
            elif locations == [src] or locations == ["table"] or locations == [pending["actual_source"]]:
                # Item remained at source or spilled onto table; keep stage active for closed-loop recovery.
                pass
            else:
                return pause("Cannot verify the active stage placement", state)

        state["counts"] = counts
        state["pending"] = None

        if plan["mode"] == "exclude_distractor":
            outstanding, reason = exclusion_work(obs, plan, counts, state)
            if reason:
                if occluded_at_budget_end:
                    return pause("Unable to establish a clear view", state)
                return pause(reason, state)
        else:
            if not goals or any(goal[0] in excluded for goal in stages + goals):
                return pause("Missing or conflicting requested goals", state)
            if state["stage"] < len(stages):
                outstanding = [stages[state["stage"]]]
            else:
                if plan["mode"] == "transfer" and not stages:
                    goals = [
                        (cat, src, dst, need + count(initial, dst, cat))
                        for cat, src, dst, need in goals
                    ]
                outstanding = [
                    goal
                    for goal in goals
                    if count(counts, goal[2], goal[0]) < goal[3]
                ]
                if stages and outstanding:
                    if occluded_at_budget_end:
                        return pause("Unable to establish a clear view", state)
                    return pause("Final inventory does not verify the executed stages", state)

        if not outstanding:
            if obs.get("unaccounted_table_3d_clusters", 0) != 0 and plan["mode"] == "exclude_distractor":
                return pause("Unclassified table clusters prevent completion verification", state)
            return {"status": "completed", "zone_category_counts": counts}

        if occluded_at_budget_end:
            return pause("Unable to establish a clear view", state)
        if obs["steps_remaining"] < 52:
            return pause("Insufficient steps for another pick and placement", state)
        if dispatched("pick_object_3d", seq):
            return pause("Acquisition was already dispatched at this step", state)

        choices = []
        for index, goal in enumerate(outstanding):
            cat, src, dst, need = goal
            rec = obs["receptacles"].get(dst, {})
            slots = rec.get("free_drop_slots_xy") or []
            yaws = rec.get("free_drop_yaws_rad") or []
            if not slots or not yaws or cat in excluded:
                continue

            # Primary source candidates
            matching_objs = [
                (0, obj)
                for obj in obs["objects"]
                if obj["category"] == cat and obj["current_zone"] == src
            ]

            # Closed-loop spill-to-table recovery when source receptacle is empty of `cat`
            if not matching_objs and src != "table":
                allow_spill = plan["mode"] == "transfer"
                if not allow_spill and stages:
                    # Excess objects on table beyond future planned table departures are spilled items
                    allow_spill = count(counts, "table", cat) > future_table_departures(
                        stages, state["stage"], cat
                    )
                if allow_spill:
                    preferred_tid = state.get("moved_tracks", {}).get(cat)
                    for obj in obs["objects"]:
                        if obj["category"] == cat and obj["current_zone"] == "table":
                            spill_prio = 1 if str(obj["track_id"]) == preferred_tid else 2
                            matching_objs.append((spill_prio, obj))

            for spill_prio, obj in matching_objs:
                track = str(obj["track_id"])
                actual_src = obj["current_zone"]
                group = str(state["stage"]) + "/" + cat + "/" + actual_src + "/" + dst
                attempt = group + "/" + track
                tries = state["attempts"].get(attempt, 0)
                height_m = obj.get("height_above_support_m")
                if height_m is None:
                    height_m = obj.get("top_z_m", 0.03) - obj.get("support_z_m", 0.0)
                is_thin_on_rec = (actual_src != "table") and (height_m < 0.025)
                depths = (-0.011, -0.014, -0.009, -0.012) if is_thin_on_rec else (-0.008, -0.011, -0.014, -0.006)
                yaw_offsets = (0.0, 0.0, 0.14, -0.14)
                if tries >= len(depths):
                    continue
                rank = (
                    spill_prio,
                    state["attempts"].get(group, 0),
                    tries,
                    index,
                    -obj["jaw_clearance_m"],
                    track,
                )
                cand_yaw = obj["grasp_yaw_rad"] + yaw_offsets[tries]
                if cand_yaw > 1.5708:
                    cand_yaw -= 3.1416
                elif cand_yaw < -1.5708:
                    cand_yaw += 3.1416
                choices.append((rank, obj, actual_src, dst, slots[0], yaws[0], group, attempt, depths[tries], cand_yaw))

        if not choices:
            return pause("No visible requested source and drop-slot pair", state)

        rank, obj, actual_src, dst, slot, yaw, group, attempt, offset, grasp_yaw = min(choices, key=choice_rank)
        for key in (group, attempt):
            state["attempts"][key] = state["attempts"].get(key, 0) + 1

        cat = obj["category"]
        pending = {
            "category": cat,
            "track_id": obj["track_id"],
            "source": actual_src,
            "actual_source": actual_src,
            "destination": dst,
            "source_visible": count(obs["zone_category_counts"], actual_src, cat),
            "slot": list(slot),
            "place_yaw": yaw,
            "phase": "pick_sent",
        }
        state["pending"] = pending
        mark("pick_object_3d", seq)
        pick = mcp.pick_object_3d(
            target_xyz=obj["grasp_xyz"],
            yaw_rad=grasp_yaw,
            z_offset_m=offset,
            expected_step_seq=seq,
        )
        if pick.get("grasped") is True:
            result = place(pending, pick["step_seq"])
            if result:
                return result
        elif pick.get("status") == "unknown":
            return pause("Acquisition receipt unknown", state)

    return pause("Observation and motion budget exhausted", state)
