def run_policy(mcp, params):
    def paused(reason):
        return {"status": "paused_for_operator", "reason": reason}

    def valid_pair(points, size):
        return (
            points is not None and len(points) == 2
            and all(p is not None and len(p) >= size for p in points)
        )

    def travel(src, dst):
        return [
            (dst[0][i] - src[0][i] + dst[1][i] - src[1][i]) / 2
            for i in range(2)
        ]

    def norm2(v):
        return v[0] * v[0] + v[1] * v[1]

    def alignment(v, axis):
        return (v[0] * axis[0] + v[1] * axis[1]) ** 2 / (
            norm2(v) * norm2(axis)
        )

    def tray_confirmed(tray):
        offset = tray.get("offset_from_tray_center_m")
        z = tray.get("z_max_m")
        area = tray.get("area_ratio")
        bbox = tray.get("bbox_area_ratio")
        long = tray.get("long_span_m")
        short = tray.get("short_span_m")
        if (
            offset is None or not 0 <= offset <= 0.075
            or z is None or not 0.010 <= z <= 0.135
            or area is None or not 0 < area <= 0.44
            or bbox is None or not 0.15 <= bbox <= 0.46
            or long is None or short is None or not 0 < short <= long
        ):
            return False
        # A slightly inflated RGB-D box also needs compact cloth and spans.
        return bbox <= 0.44 or (
            area <= 0.32 and long <= 0.180 and short <= 0.140
        )

    resume = params.get("hitl_resume") or {}
    returned = "recirculate_to_input_bin" in (
        resume.get("committed_non_idempotent_tools") or []
    )
    return_sent = returned
    command_id = resume.get("command_id")
    pending_return = command_id is not None and not returned
    if pending_return:
        return_sent = True

    stage = None
    before_seq = None
    before_area = None
    before_long = None
    before_short = None
    attempted_axis = None
    first_axis = None
    folds = 0
    peels = 0
    attempts = 0
    budget = params.get("max_actions", 12)
    reply = {}

    while True:
        obs = mcp.observe_workcell_rgbd()
        if obs.get("status") != "ok":
            return {
                "status": "paused_for_operator",
                "reason": obs.get("status"),
                "required_kind": "environment_clearance",
            }

        seq = obs["step_seq"]
        zone = obs["dominant_zone"]
        work = obs["work_zone"]
        tray = obs["output_tray"]
        status = reply.get("status") or ""
        reason = reply.get("reason") or ""
        stale = "stale_step_seq" in (status, reason)
        slipped = (
            reply.get("slipped_mid_arc") or reply.get("slipped_mid_drape")
            or "slip" in status or "slip" in reason
        )
        advanced = before_seq is not None and seq > before_seq

        if pending_return or stage == "return":
            if pending_return or reply.get("receipt") == "unknown":
                ledger = mcp.query_command_status(command_id=command_id)
                confirmed = (
                    ledger.get("found") is True
                    and ledger.get("command_id") == command_id
                    and ledger.get("receipt") == "done"
                )
            else:
                confirmed = (
                    reply.get("receipt", status) == "done"
                    and reply.get("ok") is not False
                )
            if not (
                confirmed and (pending_return or advanced)
                and zone == "input_bin" and obs["input_bin"]["present"]
            ):
                result = paused("recirculation_unconfirmed")
                result["command_id"] = command_id
                return result
            pending_return = False
            returned = True
            stage = None
        elif stage is not None:
            if reply.get("ok") is False and not slipped and not stale:
                return paused(reason or status or "action_refused")
            if not advanced and not stale:
                return paused("action_state_unconfirmed")

        if zone == "output_tray" and tray["present"]:
            arrived = stage == "transfer" and advanced and not stale
            if arrived or (stage is None and returned):
                if tray_confirmed(tray):
                    return {
                        "status": "completed",
                        "step_seq": seq,
                        "previous_cycle_returned": returned,
                    }
                # A failed placement can use the chute for one fresh drape
                # if this invocation still has a return and a full retry left.
                if return_sent or budget - attempts < 5:
                    return paused("tray_packet_geometry_unconfirmed")
            elif stage is not None or return_sent:
                return paused("tray_transition_unconfirmed")

        if attempts >= budget:
            return paused("action_budget_exhausted")

        if zone == "output_tray" and tray["present"]:
            command_id = (
                str(params.get("command_prefix", "cycle")) + "-return-" + str(seq)
            )
            return_sent = True
            stage = "return"
            try:
                reply = mcp.recirculate_to_input_bin(command_id=command_id)
            except Exception:
                reply = {"receipt": "unknown"}

        elif zone == "input_bin" and obs["input_bin"]["present"]:
            pair = obs["input_bin"].get("grasp_pair_xyz")
            if not valid_pair(pair, 3):
                return paused("bin_grasp_pair_unavailable")
            folds = 0
            first_axis = None
            peels = 0
            stage = "extract"
            reply = mcp.extract_from_bin_to_work_zone(
                grasp_a_xyz=pair[0], grasp_b_xyz=pair[1],
                place_center_xy=[0.0, 0.0], expected_step_seq=seq,
            )

        elif zone == "work_zone" and work["present"]:
            area = work.get("area_ratio")
            long = work.get("long_span_m")
            short = work.get("short_span_m")
            flap = work.get("flap_pull")
            if not (area and area > 0 and long and short and 0 < short <= long):
                return paused("work_geometry_unavailable")

            if stage == "fold" and advanced and not stale:
                # A turned packet can exchange its long and short axes.
                # Compare sorted spans and projected area across the action.
                contracted = (
                    area <= 0.78 * before_area
                    or (area < 0.90 * before_area and (
                        long <= 0.90 * before_long
                        or short <= 0.90 * before_short
                    ))
                )
                if contracted and not slipped:
                    if folds == 0 and not flap:
                        folds = 1
                        first_axis = attempted_axis
                    elif folds == 1 and area <= 0.44 and not flap:
                        folds = 2

            if flap and peels < 2 and budget - attempts >= 4 - folds:
                source = flap.get("from_xyz")
                target = flap.get("to_xy")
                if not source or not target:
                    return paused("flap_geometry_unavailable")
                stage = "peel"
                peels += 1
                reply = mcp.peel_flatten_flap(
                    from_xyz=source, to_xy=target, expected_step_seq=seq,
                )

            elif folds < 2:
                src = work.get("fold_src_corners")
                dst = work.get("fold_dst_corners")
                if not valid_pair(src, 3) or not valid_pair(dst, 3):
                    return paused("fold_corners_unavailable")
                other_src = [src[0], dst[0]]
                other_dst = [src[1], dst[1]]
                axis = travel(src, dst)
                other_axis = travel(other_src, other_dst)

                if folds == 1:
                    if norm2(other_axis) > 0 and (
                        norm2(axis) == 0 or
                        alignment(other_axis, first_axis) < alignment(axis, first_axis)
                    ):
                        src, dst = other_src, other_dst
                elif flap and obs["input_bin"]["present"]:
                    if min(p[2] for p in other_dst) > max(p[2] for p in other_src):
                        src, dst = other_dst, other_src
                    elif min(p[2] for p in other_src) > max(p[2] for p in other_dst):
                        src, dst = other_src, other_dst
                    elif min(p[2] for p in dst) > max(p[2] for p in src):
                        src, dst = dst, src

                attempted_axis = travel(src, dst)
                if norm2(attempted_axis) == 0:
                    return paused("fold_corners_unavailable")
                if folds == 1 and alignment(attempted_axis, first_axis) > 0.25:
                    return paused("fold_axes_inconsistent")

                before_area, before_long, before_short = area, long, short
                stage = "fold"
                reply = mcp.scoop_fold_arc(
                    src_a=src[0], src_b=src[1], dst_a=dst[0], dst_b=dst[1],
                    expected_step_seq=seq,
                )

            else:
                if flap or area > 0.44:
                    return paused("work_packet_geometry_unconfirmed")
                pair = work.get("packet_grip_pair_xyz")
                if not valid_pair(pair, 3):
                    return paused("packet_grip_pair_unavailable")
                stage = "transfer"
                reply = mcp.transfer_packet_to_output_tray(
                    grip_a_xyz=pair[0], grip_b_xyz=pair[1],
                    tray_target_xy=[0.37, 0.0], expected_step_seq=seq,
                )
        else:
            return paused("towel_pose_unresolved")

        before_seq = seq
        attempts += 1
