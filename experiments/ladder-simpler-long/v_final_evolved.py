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
                (row["category"], row["source_zone"],
                 row["target_receptacle"], row["count"])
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

    def hidden_exclusion_deliveries(obs, state, pending):
        deliveries = state.setdefault("exclusion_deliveries", {})
        locations = {
            str(obj["track_id"]): (obj["category"], obj["current_zone"])
            for obj in obs["objects"]
        }
        for track, record in list(deliveries.items()):
            cat, dst = record
            if track in locations and locations[track] != (cat, dst):
                del deliveries[track]

        visible = obs["zone_category_counts"]
        if (pending and pending["phase"] == "place_sent"
                and pending.get("place_ok") is True
                and obs.get("unaccounted_table_3d_clusters") == 0):
            track = str(pending["track_id"])
            cat = pending["category"]
            src = pending["source"]
            dst = pending["destination"]
            before = pending.get("visible_before")
            source_lost_one = count(visible, src, cat) + 1 == pending["source_visible"]
            # An unseen release can explain one missing source track only if
            # the rest of the visible inventory agrees with that movement.
            consistent = before is not None and all(
                count(visible, zone, category) == count(before, zone, category)
                for zone in set(before) | set(visible)
                for category in set(before.get(zone, {})) | set(visible.get(zone, {}))
                if category != cat or zone not in (src, dst)
            )
            if source_lost_one and (
                locations.get(track) == (cat, dst)
                or (track not in locations and consistent)
            ):
                deliveries[track] = [cat, dst]

        hidden = {}
        for track, record in deliveries.items():
            if track not in locations:
                cat, dst = record
                row = hidden.setdefault(cat, {})
                row[dst] = row.get(dst, 0) + 1
        return hidden

    def scene_counts(obs, state, pending):
        visible = obs["zone_category_counts"]
        counts = {zone: dict(row) for zone, row in visible.items()}
        previous = state.get("counts", {})
        totals = state.setdefault("visible_peaks", {})
        hidden = {}
        if state["plan"]["mode"] == "exclude_distractor":
            hidden = hidden_exclusion_deliveries(obs, state, pending)
        categories = set(totals)
        for row in visible.values():
            categories.update(row)

        for cat in sorted(categories):
            seen = sum(row.get(cat, 0) for row in visible.values())
            totals[cat] = max(totals.get(cat, 0), seen)
            missing = totals[cat] - seen
            if not missing or obs.get("unaccounted_table_3d_clusters", 0):
                continue

            # Count each released track once, only while it is absent from
            # the detections and the measured category deficit can cover it.
            released = hidden.get(cat, {})
            amount = sum(released.values())
            if amount and amount <= missing:
                for zone, number in released.items():
                    counts.setdefault(zone, {})[cat] = count(visible, zone, cat) + number
                missing -= amount
            if not missing:
                continue

            possible = []
            for zone, rec in obs["receptacles"].items():
                if rec.get("pile_max_height_m", 0) < 0.036:
                    continue
                expected = count(previous, zone, cat)
                if pending and pending["category"] == cat:
                    src = pending["source"]
                    if (pending.get("place_ok")
                            and count(visible, src, cat) < pending["source_visible"]):
                        if zone == pending["destination"]:
                            expected += 1
                        if zone == src:
                            expected -= 1
                gap = expected - count(counts, zone, cat)
                if gap > 0:
                    possible.append((zone, gap))
            if len(possible) == 1:
                zone, gap = possible[0]
                counts.setdefault(zone, {})[cat] = (
                    count(counts, zone, cat) + min(missing, gap)
                )
        return counts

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
                    zone for zone in obs["receptacles"]
                    if any(instruction.endswith(prep + zone.replace("_", " "))
                           for prep in (" on the ", " onto the ", " to the ",
                                        " on ", " onto ", " to "))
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
            present = sum(amount for cat, amount in counts.get(dst, {}).items()
                          if cat not in excluded)
            expected[dst] = max(expected.get(dst, 0), minimum.get(dst, 0),
                                present + remaining)
            if not work and present < expected[dst]:
                return [], "Destination inventory does not account for the eligible items"

        if not work:
            if "table" in routes and obs.get("unaccounted_table_3d_clusters") != 0:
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
        pending["place_ok"] = receipt.get("ok") is True
        return None

    def choice_rank(choice):
        return choice[0]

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

        previous = state.get("counts", {})
        counts = scene_counts(obs, state, pending)
        initial = state.setdefault("initial_counts", previous or counts)
        stages, goals = compile_goals(plan)
        excluded = plan.get("excluded_categories") or []

        if stages and pending and pending["phase"] == "place_sent":
            stage = state["stage"]
            if stage >= len(stages):
                return pause("Pending placement has no corresponding stage", state)
            cat, src, dst, need = stages[stage]
            if (cat, src, dst) != (pending["category"], pending["source"],
                                   pending["destination"]):
                return pause("Pending placement differs from the active stage", state)
            locations = [
                obj["current_zone"] for obj in obs["objects"]
                if obj["track_id"] == pending["track_id"] and obj["category"] == cat
            ]
            moved_by_count = (
                count(counts, dst, cat) > count(previous, dst, cat)
                and count(obs["zone_category_counts"], src, cat) < pending["source_visible"]
            )
            if locations == [dst] or (not locations and moved_by_count):
                state["stage"] += 1
            elif locations != [src]:
                return pause("Cannot verify the active stage placement", state)

        state["counts"] = counts
        state["pending"] = None
        if plan["mode"] == "exclude_distractor":
            outstanding, reason = exclusion_work(obs, plan, counts, state)
            if reason:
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
                    goal for goal in goals
                    if count(counts, goal[2], goal[0]) < goal[3]
                ]
                if stages and outstanding:
                    return pause("Final inventory does not verify the executed stages", state)

        if not outstanding:
            return {"status": "completed", "zone_category_counts": counts}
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
            if not slots or not yaws or cat in excluded:
                continue
            for obj in obs["objects"]:
                if obj["category"] != cat or obj["current_zone"] != src:
                    continue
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

        rank, obj, dst, slot, yaw, group, attempt = min(choices, key=choice_rank)
        tries = state["attempts"].get(attempt, 0)
        for key in (group, attempt):
            state["attempts"][key] = state["attempts"].get(key, 0) + 1

        src = obj["current_zone"]
        cat = obj["category"]
        offset = -0.008
        if cat == "spoon" and src in obs["receptacles"]:
            depths = (-0.012, -0.014, -0.010)
            if tries >= len(depths):
                return pause("Spoon grasp depths exhausted for this track", state)
            offset = depths[tries]

        pending = {
            "category": cat, "track_id": obj["track_id"],
            "source": src, "destination": dst,
            "source_visible": count(obs["zone_category_counts"], src, cat),
            "slot": list(slot), "place_yaw": yaw, "phase": "pick_sent",
        }
        if plan["mode"] == "exclude_distractor":
            pending["visible_before"] = {
                zone: dict(row) for zone, row in obs["zone_category_counts"].items()
            }
        state["pending"] = pending
        mark("pick_object_3d", seq)
        pick = mcp.pick_object_3d(
            target_xyz=obj["grasp_xyz"],
            yaw_rad=obj["grasp_yaw_rad"],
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
