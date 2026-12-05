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

    def paused(reason):
        return {"status": "paused_for_operator", "reason": reason}

    def fold_count(zone):
        # Area is normalized to the unfolded towel. Use the midpoints
        # between the nominal full, half, and quarter footprints.
        area = zone["area_ratio"]
        if area <= 0.375:
            return 2
        if area <= 0.75:
            # A draped towel can also occupy about 0.70 of its full area.
            # A half-fold has one distinctly shortened dimension.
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
        if not tray["present"] or obs["dominant_zone"] != "output_tray":
            return False
        bounds = obs["zones"]["output_tray"]
        center = tray.get("centroid_xyz")
        return (
            center is not None
            and bounds["x_range_m"][0] <= center[0] <= bounds["x_range_m"][1]
            and bounds["y_range_m"][0] <= center[1] <= bounds["y_range_m"][1]
            and 0 < tray["area_ratio"] <= 0.375
        )

    # The terminal state is a packet on the tray. A recorded return-chute
    # command belongs to an earlier cycle and must never be replayed here.
    resume = params.get("hitl_resume") or {}
    committed = resume.get("committed_non_idempotent_tools") or []
    if "recirculate_to_input_bin" in committed:
        previous_cycle_returned = True
    else:
        previous_cycle_returned = False

    stage = None
    previous_area = None
    previous_span = None
    previous_gap = None
    first_axis = None
    folds = None
    peels = 0
    attempts = 0
    budget = params.get("max_actions", 12)

    while True:
        obs = call("observe_workcell_rgbd", {})
        if obs.get("status") != "ok":
            return {
                "status": "paused_for_operator",
                "reason": obs.get("status"),
                "required_kind": "environment_clearance",
            }

        if on_tray(obs):
            return {
                "status": "completed",
                "step_seq": obs["step_seq"],
                "previous_cycle_returned": previous_cycle_returned,
            }

        zone = obs["dominant_zone"]
        work = obs["work_zone"]
        if stage == "transfer" and zone == "output_tray":
            return paused("tray_packet_geometry_unconfirmed")
        if attempts >= budget:
            return paused("action_budget_exhausted")

        args = {"expected_step_seq": obs["step_seq"]}
        if zone == "input_bin" and obs["input_bin"]["present"]:
            pair = obs["input_bin"]["grasp_pair_xyz"]
            if len(pair) != 2:
                return paused("bin_grasp_pair_unavailable")
            args.update(
                grasp_a_xyz=pair[0],
                grasp_b_xyz=pair[1],
                place_center_xy=obs["zones"]["work_zone"]["center_xy"],
            )
            tool = "extract_from_bin_to_work_zone"
            stage = "extract"
            folds = None
            first_axis = None
            peels = 0

        elif zone == "work_zone" and work["present"]:
            area = work["area_ratio"]
            span = work["long_span_m"]
            gap = work.get("max_corner_gap_m", 0)
            if stage == "extract":
                folds = 0
            elif folds is None:
                folds = fold_count(work)
            elif stage == "fold":
                # Reobserve before advancing or retrying. The long span
                # may stay constant if the other dimension was folded.
                if area <= 0.78 * previous_area or span <= 0.78 * previous_span:
                    folds += 1
                elif area < 0.90 * previous_area and fold_count(work) == folds + 1:
                    folds += 1
                elif area < 0.90 * previous_area:
                    return paused("partial_fold_geometry")

            flap = work.get("flap_pull")
            improving = stage != "peel" or gap < previous_gap
            if (
                folds == 0 and flap and peels < 3 and improving
                and (peels == 0 or gap > 0.025)
            ):
                args.update(from_xyz=flap["from_xyz"], to_xy=flap["to_xy"])
                tool = "peel_flatten_flap"
                stage = "peel"
                peels += 1
                previous_gap = gap

            elif folds < 2:
                src = work["fold_src_corners"]
                dst = work["fold_dst_corners"]
                if len(src) != 2 or len(dst) != 2:
                    return paused("fold_corners_unavailable")

                axis = travel(src, dst)
                if folds == 1:
                    other_src = [src[0], dst[0]]
                    other_dst = [src[1], dst[1]]
                    other_axis = travel(other_src, other_dst)
                    if first_axis is None:
                        # On resume, halve the longer remaining dimension.
                        switch = sum(v * v for v in other_axis) > sum(
                            v * v for v in axis
                        )
                    else:
                        switch = parallel_score(other_axis, first_axis) < parallel_score(
                            axis, first_axis
                        )
                    if switch:
                        src, dst = other_src, other_dst
                else:
                    first_axis = axis

                args.update(src_a=src[0], src_b=src[1], dst_a=dst[0], dst_b=dst[1])
                tool = "scoop_fold_arc"
                previous_area = area
                previous_span = span
                stage = "fold"

            else:
                pair = work["packet_grip_pair_xyz"]
                if len(pair) != 2:
                    return paused("packet_grip_pair_unavailable")
                args.update(
                    grip_a_xyz=pair[0],
                    grip_b_xyz=pair[1],
                    tray_target_xy=obs["zones"]["output_tray"]["center_xy"],
                )
                tool = "transfer_packet_to_output_tray"
                stage = "transfer"
        else:
            return paused("towel_pose_unresolved")

        reply = call(tool, args)
        attempts += 1
        if reply.get("ok") is False:
            obs = call("observe_workcell_rgbd", {})
            if obs.get("status") != "ok":
                return {
                    "status": "paused_for_operator",
                    "reason": obs.get("status"),
                    "required_kind": "environment_clearance",
                }
            if on_tray(obs):
                return {"status": "completed", "step_seq": obs["step_seq"]}
            return paused(reply.get("reason") or reply.get("status") or "action_refused")
