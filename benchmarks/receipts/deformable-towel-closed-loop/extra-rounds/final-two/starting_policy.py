def run_policy(mcp, params):
    def call(name, arguments):
        if name == "observe_workcell_rgbd":
            return mcp.observe_workcell_rgbd()
        if name == "extract_from_bin_to_work_zone":
            return mcp.extract_from_bin_to_work_zone(**arguments)
        if name == "peel_flatten_flap":
            return mcp.peel_flatten_flap(**arguments)
        if name == "scoop_fold_arc":
            return mcp.scoop_fold_arc(**arguments)
        if name == "transfer_packet_to_output_tray":
            return mcp.transfer_packet_to_output_tray(**arguments)
        if name == "recirculate_to_input_bin":
            return mcp.recirculate_to_input_bin(**arguments)
        if name == "query_command_status":
            return mcp.query_command_status(**arguments)

    def paused(reason):
        return {"status": "paused_for_operator", "reason": reason}

    def fold_count(zone):
        area = zone["area_ratio"]
        if area <= 0.375:
            return 2
        if area <= 0.75:
            if zone["short_span_m"] <= 0.70 * zone["long_span_m"]:
                return 1
        return 0

    def travel(src, dst):
        return [
            (dst[0][i] + dst[1][i] - src[0][i] - src[1][i]) / 2
            for i in range(2)
        ]

    def parallel_score(vector, axis):
        length_sq = vector[0] ** 2 + vector[1] ** 2
        if length_sq == 0:
            return float("inf")
        dot = vector[0] * axis[0] + vector[1] * axis[1]
        return dot * dot / length_sq

    def on_tray(obs):
        tray = obs["output_tray"]
        offset = tray.get("offset_from_tray_center_m")
        bbox = tray.get("bbox_area_ratio")
        return (
            tray["present"]
            and obs["dominant_zone"] == "output_tray"
            and offset is not None and 0 <= offset <= 0.075
            and bbox is not None and 0.15 <= bbox <= 0.44
            and 0 < tray["area_ratio"] <= 0.44
        )

    resume = params.get("hitl_resume") or {}
    committed = resume.get("committed_non_idempotent_tools") or []
    previous_cycle_returned = "recirculate_to_input_bin" in committed

    stage = None
    previous_area = None
    previous_span = None
    previous_seq = None
    first_axis = None
    attempted_axis = None
    folds = None
    peels = 0
    attempts = 0
    budget = params.get("max_actions", 12)
    reply = {}
    command_id = None

    while True:
        obs = call("observe_workcell_rgbd", {})
        if obs.get("status") != "ok":
            return {
                "status": "paused_for_operator",
                "reason": obs.get("status"),
                "required_kind": "environment_clearance",
            }

        zone = obs["dominant_zone"]
        seq = obs["step_seq"]
        work = obs["work_zone"]
        status = reply.get("status") or ""
        reason = reply.get("reason") or ""
        slipped = (
            reply.get("slipped_mid_arc") or reply.get("slipped_mid_drape")
            or "slip" in status or "slip" in reason
        )
        stale = status == "stale_step_seq" or reason == "stale_step_seq"

        if stage == "return":
            if (
                zone != "input_bin" or not obs["input_bin"]["present"]
                or seq <= previous_seq
                or reply.get("ok") is False
                or reply.get("found") is False
                or reply.get("receipt") in ("unknown", "failed", "rejected", "pending")
                or status in ("unknown", "failed", "rejected", "pending")
            ):
                result = paused("recirculation_unconfirmed")
                result["command_id"] = command_id
                return result
            previous_cycle_returned = True

        if zone == "output_tray" and (stage is not None or previous_cycle_returned):
            if (stage == "transfer" and seq > previous_seq and not stale) or (
                stage is None and previous_cycle_returned
            ):
                if on_tray(obs):
                    return {
                        "status": "completed",
                        "step_seq": seq,
                        "previous_cycle_returned": previous_cycle_returned,
                    }
            return paused("tray_packet_geometry_unconfirmed")

        if reply.get("ok") is False and stage != "return" and not slipped and not stale:
            return paused(reason or status or "action_refused")

        if attempts >= budget:
            return paused("action_budget_exhausted")

        args = {"expected_step_seq": seq}
        if zone == "output_tray" and obs["output_tray"]["present"]:
            command_id = str(params.get("command_prefix", "cycle")) + "-return-" + str(seq)
            args = {"command_id": command_id}
            tool = "recirculate_to_input_bin"
            stage = "return"

        elif zone == "input_bin" and obs["input_bin"]["present"]:
            pair = obs["input_bin"].get("grasp_pair_xyz")
            if not pair or len(pair) != 2:
                return paused("bin_grasp_pair_unavailable")
            args.update(
                grasp_a_xyz=pair[0],
                grasp_b_xyz=pair[1],
                place_center_xy=[0.0, 0.0],
            )
            tool = "extract_from_bin_to_work_zone"
            stage = "extract"
            folds = None
            first_axis = None
            peels = 0

        elif zone == "work_zone" and work["present"]:
            area = work["area_ratio"]
            span = work["long_span_m"]
            short = work["short_span_m"]
            if not area or not span or not short:
                return paused("work_geometry_unavailable")

            flap = work.get("flap_pull")
            if stage == "extract":
                folds = 0
            elif folds is None:
                folds = 0 if flap else fold_count(work)
                if folds == 2 and short <= 0.70 * span:
                    folds = 1
            elif stage == "fold" and seq > previous_seq and not stale:
                contracted = (
                    area <= 0.78 * previous_area
                    or span <= 0.78 * previous_span
                    or (area < 0.90 * previous_area and fold_count(work) == folds + 1)
                )
                if contracted and (folds == 1 or not flap):
                    if folds == 0 or area <= 0.44:
                        if folds == 0:
                            first_axis = attempted_axis
                        folds += 1

            if folds == 0 and flap and budget - attempts > 4 and peels < 2:
                args.update(from_xyz=flap["from_xyz"], to_xy=flap["to_xy"])
                tool = "peel_flatten_flap"
                stage = "peel"
                peels += 1

            elif folds < 2:
                src = work.get("fold_src_corners")
                dst = work.get("fold_dst_corners")
                if not src or not dst or len(src) != 2 or len(dst) != 2:
                    return paused("fold_corners_unavailable")

                axis = travel(src, dst)
                other_src = [src[0], dst[0]]
                other_dst = [src[1], dst[1]]
                other_axis = travel(other_src, other_dst)

                if folds == 1:
                    if first_axis is None:
                        switch = sum(v * v for v in other_axis) > sum(
                            v * v for v in axis
                        )
                    else:
                        switch = parallel_score(other_axis, first_axis) < parallel_score(
                            axis, first_axis
                        )
                    if switch:
                        src, dst = other_src, other_dst

                elif flap and obs["input_bin"]["present"]:
                    # When an entire edge is raised, scoop it onto the lower
                    # edge so the first fold also brings the bin-side cloth in.
                    if min(p[2] for p in other_dst) > max(p[2] for p in other_src):
                        src, dst = other_dst, other_src
                    elif min(p[2] for p in other_src) > max(p[2] for p in other_dst):
                        src, dst = other_src, other_dst
                    elif min(p[2] for p in dst) > max(p[2] for p in src):
                        src, dst = dst, src

                attempted_axis = travel(src, dst)
                args.update(src_a=src[0], src_b=src[1], dst_a=dst[0], dst_b=dst[1])
                tool = "scoop_fold_arc"
                previous_area = area
                previous_span = span
                stage = "fold"

            else:
                if area > 0.44:
                    folds = min(1, fold_count(work))
                    stage = "recover"
                    continue
                pair = work.get("packet_grip_pair_xyz")
                if not pair or len(pair) != 2:
                    return paused("packet_grip_pair_unavailable")
                args.update(
                    grip_a_xyz=pair[0],
                    grip_b_xyz=pair[1],
                    tray_target_xy=[0.37, 0.0],
                )
                tool = "transfer_packet_to_output_tray"
                stage = "transfer"
        else:
            return paused("towel_pose_unresolved")

        previous_seq = seq
        reply = call(tool, args)
        attempts += 1
        if stage == "return" and reply.get("receipt") == "unknown":
            ledger = call("query_command_status", {"command_id": command_id})
            if (
                ledger.get("found") is True
                and ledger.get("command_id") == command_id
                and ledger.get("receipt") == "done"
            ):
                reply = ledger
