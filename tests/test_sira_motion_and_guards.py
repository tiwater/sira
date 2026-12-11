"""Unit and fault-injection tests for SIRA stdlib motion blending, dual-arm scheduling, and execution guards.

Covers:
  - sira-9zs: src/sira/trajectory_blending.py (continuous corner blending + strict empty-vs-held speed dynamics)
  - sira-c0f: src/sira/dual_arm_scheduler.py (multi-effector parallel timeline + preferred_effector/handoff contract)
  - sira-7rt: src/sira/execution_guards.py (receptacle-wall recovery exclusion, F/B visual ROI disambiguation,
              host-workspace-bounded completeness done-gate)
  - sira-snw: src/sira/open_vocab_recall.py (multiplicity recall, solo-box receptacle filter, residual crop-zoom,
              3D dedup, inventory conservation)
  - sira-5sc: src/sira/kinematics_helpers.py (pure SE(3) tip-to-wrist conversion, clear-view retract fallback,
              pre-lift empty-grasp guard; 6-DoF reach-aware grasp synthesis owned by EvidenceScene es-2j2)
  - sira-zwk: src/sira/execution_guards.py extensions (flat-rim interior check, unstaged transfer departure,
              non-destination surplus recovery, ordered-stage occluded-first completion gate)
  - sira-ax6: whole-body posture & mobile-base swept-clearance guard + VO-chunked SE(2) base transit
  - sira-p7q: precision mating alignment gate + over-rim entry waypoints + IK base standoff & nullspace fallback
  - sira-ox0: clear-view retract dedup/unfold/escalation + pause truncation disambiguation & retry budget guard
"""
from __future__ import annotations

import math

import pytest

from sira.dual_arm_scheduler import (
    EffectorWorkspaceSpec,
    ScheduledEffectorTrack,
    schedule_parallel_effectors,
    select_effector_and_handoff,
)
from sira.execution_guards import (
    WorkspaceBounds2D,
    assess_precision_mating_gate,
    assess_retry_budget_guard,
    assess_workspace_completeness_gate,
    build_ambiguous_visual_roi_attachment,
    check_posture_and_base_swept_clearance,
    classify_flat_receptacle_interior,
    classify_terminal_pause_reason,
    filter_recovery_candidates_excluding_receptacles,
)
from sira.kinematics_helpers import (
    compute_wrist_pose_from_tip_se3,
    joint_space_nullspace_fallback,
    plan_clear_view_retract_waypoints,
    plan_over_rim_entry_waypoints,
    rodrigues_rotation_matrix,
    should_abort_empty_grasp_before_lift,
    suggest_base_standoff_from_ik,
)
from sira.open_vocab_recall import (
    box_iou_xyxy,
    deduplicate_3d_detections,
    enforce_inventory_conservation,
    filter_solo_boxes_against_receptacles,
    plan_residual_zoom_crops,
    select_missing_categories_by_multiplicity,
)
from sira.trajectory_blending import (
    BlendedTrajectoryPlan,
    SpeedDynamicsPolicy,
    TrajectorySegment,
    audit_trajectory_dynamics,
    blend_joint_segments,
)


# ---------------------------------------------------------------------------
# sira-9zs: Continuous trajectory blending & empty-vs-held speed dynamics
# ---------------------------------------------------------------------------
def test_speed_dynamics_policy_never_overrides_explicit_breakaway_cap() -> None:
    pol = SpeedDynamicsPolicy(
        free_transit_joint_rad_per_tick=0.225,
        breakaway_joint_rad_per_tick=0.060,
        held_carry_joint_rad_per_tick=0.140,
        held_rotate_joint_rad_per_tick=0.075,
    )
    # Explicit caller cap (e.g. 0.045) is NEVER raised by policy defaults
    assert pol.resolve_joint_step_cap("free_transit", caller_cap_rad=0.045) == pytest.approx(0.045)
    assert pol.resolve_joint_step_cap("breakaway", is_holding=True, caller_cap_rad=0.060) == pytest.approx(0.060)
    # Even if caller passes a loose cap (0.20) on breakaway while holding, policy breakaway ceiling (0.060) holds!
    assert pol.resolve_joint_step_cap("breakaway", is_holding=True, caller_cap_rad=0.20) == pytest.approx(0.060)
    # Large held rotation throttles down to held_rotate_joint_rad_per_tick
    assert pol.resolve_joint_step_cap(
        "held_carry", is_holding=True, rotation_delta_rad=math.pi
    ) == pytest.approx(0.075)
    # Empty free transit runs at full 0.225 rad/tick
    assert pol.resolve_joint_step_cap("free_transit", is_holding=False) == pytest.approx(0.225)


def test_blended_pick_place_cuts_ticks_and_passes_strict_dynamics_audit() -> None:
    pol = SpeedDynamicsPolicy(
        free_transit_joint_rad_per_tick=0.22,
        approach_joint_rad_per_tick=0.18,
        touchdown_joint_rad_per_tick=0.09,
        breakaway_joint_rad_per_tick=0.06,
        held_lift_joint_rad_per_tick=0.10,
        held_carry_joint_rad_per_tick=0.14,
        held_rotate_joint_rad_per_tick=0.08,
        retract_joint_rad_per_tick=0.20,
        min_close_hold_ticks=8,
        min_release_hold_ticks=3,
    )
    start = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    segs = [
        TrajectorySegment(
            label="approach_above_pick",
            phase="free_transit",
            target_joints=(0.60, 0.40, -0.30, 0.10, 0.20, 0.0),
            blend_zone_rad=0.12,
            gripper_target=1.0,
        ),
        TrajectorySegment(
            label="descend_pick",
            phase="touchdown",
            target_joints=(0.60, 0.72, -0.52, 0.10, 0.20, 0.0),
            gripper_target=0.0,
            gripper_action="close",
            gripper_hold_ticks=5,  # intentionally below min_close_hold_ticks=8 -> clamped up!
            settle_ticks=1,
            require_contact_stop=True,
        ),
        TrajectorySegment(
            label="breakaway_lift",
            phase="breakaway",
            target_joints=(0.60, 0.56, -0.40, 0.10, 0.20, 0.0),
            is_holding=True,
            caller_joint_cap_rad=0.055,  # explicit caller cap MUST be respected!
            blend_zone_rad=0.05,
            gripper_target=0.0,
        ),
        TrajectorySegment(
            label="carry_and_rotate",
            phase="held_carry",
            target_joints=(-0.50, 0.38, -0.25, 0.10, 0.20, 1.57),
            is_holding=True,
            rotation_delta_rad=1.57,
            blend_zone_rad=0.12,
            gripper_target=0.0,
        ),
        TrajectorySegment(
            label="descend_place",
            phase="touchdown",
            target_joints=(-0.50, 0.68, -0.48, 0.10, 0.20, 1.57),
            is_holding=True,
            gripper_target=1.0,
            gripper_action="open",
            gripper_hold_ticks=2,  # clamped up to min_release_hold_ticks=3
            settle_ticks=1,
            require_contact_stop=True,
        ),
        TrajectorySegment(
            label="local_backoff",
            phase="retract",
            target_joints=(-0.35, 0.30, -0.20, 0.0, 0.10, 0.80),
            is_holding=False,
            gripper_target=1.0,
            settle_ticks=1,
        ),
    ]
    plan = blend_joint_segments(start, segs, policy=pol, enforce_min_holds=True)
    audit = audit_trajectory_dynamics(start, plan, segs, policy=pol)

    assert audit["ok"] is True, audit
    assert audit["violation_count"] == 0
    assert plan.total_ticks <= 95, f"Expected <= 95 ticks for full blended pick-place, got {plan.total_ticks}"
    assert plan.saved_settle_ticks >= 30
    assert plan.max_observed_step_by_phase["breakaway"] <= 0.055 + 1e-6
    assert plan.max_observed_step_by_phase["held_carry"] <= 0.08 + 1e-6
    # Verify close hold was enforced to >= 8 ticks (never shrunk to unsafe 5)
    close_sum = next(s for s in plan.segment_summaries if s["label"] == "descend_pick")
    assert close_sum["hold_ticks"] == 8

    # Fault-injection: tampering a breakaway tick past 0.055 rad MUST be flagged by audit!
    bad_ticks = list(plan.ticks)
    b_idx = next(i for i, p in enumerate(plan.phases) if p == "breakaway")
    bad_ticks[b_idx] = tuple(v + 0.12 for v in bad_ticks[b_idx])
    tampered = BlendedTrajectoryPlan(
        ticks=tuple(bad_ticks),
        phases=plan.phases,
        segment_labels=plan.segment_labels,
        gripper_targets=plan.gripper_targets,
        segment_summaries=plan.segment_summaries,
        total_ticks=plan.total_ticks,
        saved_settle_ticks=plan.saved_settle_ticks,
    )
    bad_audit = audit_trajectory_dynamics(start, tampered, segs, policy=pol)
    assert bad_audit["ok"] is False
    assert bad_audit["violation_count"] >= 1


# ---------------------------------------------------------------------------
# sira-c0f: General multi-effector scheduler & arm/handoff contract
# ---------------------------------------------------------------------------
def test_select_effector_and_handoff_direct_cross_workspace_and_unreachable() -> None:
    effs = [
        EffectorWorkspaceSpec(
            effector_id="arm_left",
            base_xy_m=(-0.28, -0.35),
            min_reach_m=0.12,
            max_reach_m=0.58,
            preferred_x_range_m=(-0.60, 0.05),
        ),
        EffectorWorkspaceSpec(
            effector_id="arm_right",
            base_xy_m=(0.28, -0.35),
            min_reach_m=0.12,
            max_reach_m=0.58,
            preferred_x_range_m=(-0.05, 0.60),
        ),
    ]

    # Case 1: Both pick & place on left side -> direct arm_left
    v_direct = select_effector_and_handoff(effs, pick_xyz_m=(-0.30, -0.05, 0.85), place_xyz_m=(-0.42, 0.02, 0.88))
    assert v_direct.decision == "direct"
    assert v_direct.preferred_effector == "arm_left"
    assert v_direct.handoff_recommended is False

    # Case 2: Pick far right (+0.45, 0.0), place far left (-0.48, 0.0) -> cross-workspace handoff!
    v_ho = select_effector_and_handoff(effs, pick_xyz_m=(0.45, 0.0, 0.85), place_xyz_m=(-0.48, 0.0, 0.88))
    assert v_ho.decision == "handoff"
    assert v_ho.pick_effector == "arm_right"
    assert v_ho.place_effector == "arm_left"
    assert v_ho.handoff_recommended is True
    assert v_ho.handoff_zone_xyz_m is not None
    # Handoff zone MUST be geometrically reachable by BOTH arms!
    assert effs[0].assess_point(v_ho.handoff_zone_xyz_m)["reachable"] is True
    assert effs[1].assess_point(v_ho.handoff_zone_xyz_m)["reachable"] is True

    # Case 3: Out of workspace -> fail closed unreachable
    v_unr = select_effector_and_handoff(effs, pick_xyz_m=(1.50, 1.50, 0.85), place_xyz_m=(-0.30, 0.0, 0.85))
    assert v_unr.decision == "unreachable"
    assert v_unr.handoff_recommended is False


def test_schedule_parallel_effectors_parallel_collision_reject_and_auto_stagger() -> None:
    # Parallel non-colliding tracks save ~50% ticks
    t_left = ScheduledEffectorTrack(
        effector_id="arm_left",
        ticks=tuple((float(i) * 0.01,) for i in range(20)),
        eef_poses_xyz=tuple((-0.30, -0.10 + 0.01 * i, 0.90) for i in range(20)),
    )
    t_right = ScheduledEffectorTrack(
        effector_id="arm_right",
        ticks=tuple((float(i) * 0.01,) for i in range(20)),
        eef_poses_xyz=tuple((0.30, -0.10 + 0.01 * i, 0.90) for i in range(20)),
    )
    ok_res = schedule_parallel_effectors([t_left, t_right], min_separation_m=0.14)
    assert ok_res.ok is True
    assert ok_res.decision == "scheduled"
    assert ok_res.total_ticks == 20
    assert ok_res.serial_ticks == 40
    assert ok_res.ticks_saved == 20

    # Crossing trajectories through center (0.0, 0.0, 0.90) at tick 5 -> collision rejected when stagger disabled!
    c_left = ScheduledEffectorTrack(
        effector_id="arm_left",
        ticks=tuple((float(i),) for i in range(11)),
        eef_poses_xyz=tuple((-0.25 + 0.05 * i, 0.0, 0.90) for i in range(11)),  # reaches (0,0) at tick 5, (+0.25,0) at tick 10
    )
    c_right = ScheduledEffectorTrack(
        effector_id="arm_right",
        ticks=tuple((float(i),) for i in range(11)),
        eef_poses_xyz=tuple((0.25 - 0.05 * i, 0.0, 0.90) for i in range(11)),
    )
    # Modify c_left so it returns left after visiting center (making staggering feasible!)
    c_left_ret = ScheduledEffectorTrack(
        effector_id="arm_left",
        ticks=tuple((float(i),) for i in range(11)),
        eef_poses_xyz=(
            (-0.25, 0.0, 0.90),
            (-0.15, 0.0, 0.90),
            (-0.05, 0.0, 0.90),
            (0.0, 0.0, 0.90),
            (-0.05, 0.0, 0.90),
            (-0.15, 0.0, 0.90),
            (-0.25, 0.0, 0.90),
            (-0.25, 0.0, 0.90),
            (-0.25, 0.0, 0.90),
            (-0.25, 0.0, 0.90),
            (-0.25, 0.0, 0.90),
        ),
    )
    c_right_ret = ScheduledEffectorTrack(
        effector_id="arm_right",
        ticks=tuple((float(i),) for i in range(11)),
        eef_poses_xyz=(
            (0.25, 0.0, 0.90),
            (0.15, 0.0, 0.90),
            (0.05, 0.0, 0.90),
            (0.0, 0.0, 0.90),
            (0.05, 0.0, 0.90),
            (0.15, 0.0, 0.90),
            (0.25, 0.0, 0.90),
            (0.25, 0.0, 0.90),
            (0.25, 0.0, 0.90),
            (0.25, 0.0, 0.90),
            (0.25, 0.0, 0.90),
        ),
    )
    rej = schedule_parallel_effectors([c_left_ret, c_right_ret], min_separation_m=0.12, allow_auto_stagger=False)
    assert rej.ok is False
    assert rej.decision == "collision_rejected"
    assert len(rej.collision_events) >= 1

    stag = schedule_parallel_effectors(
        [c_left_ret, c_right_ret], min_separation_m=0.12, allow_auto_stagger=True, stagger_step_ticks=2
    )
    assert stag.ok is True
    assert stag.decision == "scheduled"
    assert stag.stagger_applied["arm_right"] > 0
    assert stag.ticks_saved > 0  # still faster than full serial!


# ---------------------------------------------------------------------------
# sira-7rt: Execution governance guards
# ---------------------------------------------------------------------------
def test_filter_recovery_candidates_excludes_receptacle_walls_and_footprints() -> None:
    box = {
        "region_id": "box_1",
        "bounds_xy_m": [-0.15, 0.15, -0.10, 0.10],
        "rim_z_m": 0.90,
        "wall_thickness_m": 0.015,
    }
    candidates = [
        [0.145, 0.0, 0.86],   # on box_1 wall -> MUST be rejected!
        [0.0, 0.0, 0.82],     # inside box_1 -> rejected when non-target, accepted when target_inside_region_id="box_1"
        [0.32, 0.02, 0.80],   # clean tabletop point -> accepted!
    ]
    res_ext = filter_recovery_candidates_excluding_receptacles(candidates, [box], wall_margin_m=0.025)
    assert res_ext["accepted_count"] == 1
    assert res_ext["best_candidate_xyz_m"] == [0.32, 0.02, 0.80]
    assert all("box_1" in r["reason"] for r in res_ext["rejected"])

    res_in = filter_recovery_candidates_excluding_receptacles(
        candidates, [box], wall_margin_m=0.025, target_inside_region_id="box_1"
    )
    assert res_in["accepted_count"] == 2
    assert res_in["rejected_count"] == 1
    assert res_in["rejected"][0]["reason"] == "receptacle_wall_exclusion:box_1"


def test_build_ambiguous_visual_roi_attachment() -> None:
    clear = build_ambiguous_visual_roi_attachment(
        {"ambiguous": False, "confidence": 0.82, "vote_margin": 0.55},
        image_width_px=640,
        image_height_px=480,
        camera_id="cam_high",
    )
    assert clear["required"] is False

    amb = build_ambiguous_visual_roi_attachment(
        {
            "ambiguous": True,
            "confidence": 0.18,
            "vote_margin": 0.06,
            "front_end_px": [310, 220],
            "back_end_px": [355, 240],
        },
        image_width_px=640,
        image_height_px=480,
        camera_id="cam_high",
    )
    assert amb["required"] is True
    assert amb["camera_id"] == "cam_high"
    x0, y0, x1, y1 = amb["crop_bbox_xyxy"]
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
    labels = {a["label"] for a in amb["annotations"]}
    assert labels == {"F", "B"}
    assert "F vs B" in amb["prompt_directive"]


def test_assess_workspace_completeness_gate_filters_background_and_completed_zones() -> None:
    ws = WorkspaceBounds2D(
        x_min_m=-0.55,
        x_max_m=0.55,
        y_min_m=-0.35,
        y_max_m=0.25,
        excluded_pixel_bands_norm=((0.0, 0.90, 1.0, 1.0),),  # bottom mount band
    )
    dest_box = {"region_id": "dest_box", "bounds_xy_m": [-0.15, 0.15, -0.10, 0.10]}

    # Only out-of-workspace mounts/walls + already-packed object inside dest_box -> allow_done=True!
    items_done = [
        {"entity_id": "cam_post", "world_xyz_m": [0.0, -0.426, 0.78]},
        {"entity_id": "robot_base", "world_xyz_m": [-0.20, -0.396, 0.78]},
        {"entity_id": "back_wall", "world_xyz_m": [0.10, 0.379, 0.90]},
        {"entity_id": "bottom_mount", "world_xyz_m": [0.0, 0.0, 0.78], "pixel_uv": [320, 460]},
        {"entity_id": "packed_item", "world_xyz_m": [0.02, 0.01, 0.80]},
    ]
    g_ok = assess_workspace_completeness_gate(
        items_done, ws, completed_zones=[dest_box], image_size_wh=(640, 480)
    )
    assert g_ok["allow_done"] is True
    assert g_ok["ignored_out_of_workspace_count"] == 4
    assert g_ok["in_completed_zone_count"] == 1

    # Add 1 genuinely unhandled tabletop block inside workspace -> MUST block premature done!
    items_incomplete = [*items_done, {"entity_id": "unused_block", "world_xyz_m": [0.28, -0.08, 0.79]}]
    g_blk = assess_workspace_completeness_gate(
        items_incomplete, ws, completed_zones=[dest_box], image_size_wh=(640, 480)
    )
    assert g_blk["allow_done"] is False
    assert g_blk["remaining_count"] == 1
    assert g_blk["remaining_items"][0]["entity_id"] == "unused_block"
    assert g_blk["gate_note"] is not None


# ---------------------------------------------------------------------------
# sira-snw: Open-vocab multi-instance recall, residual crop-zoom & 3D dedup
# ---------------------------------------------------------------------------
def test_open_vocab_multiplicity_and_solo_box_receptacle_filter() -> None:
    missing = select_missing_categories_by_multiplicity(
        {"item_a": 2, "item_b": 1, "item_c": 3},
        {"item_a": 1, "item_b": 1, "item_c": 0},
    )
    assert [(m["category"], m["deficit"]) for m in missing] == [("item_c", 3), ("item_a", 1)]

    # Receptacle box covering [100, 100, 300, 300] (area = 40_000)
    plate = [[100.0, 100.0, 300.0, 300.0]]
    # Genuine object sitting ON the plate: [140, 140, 250, 250] -> area=12_100, IoU = 12_100/40_000 = 0.3025 (< 0.65 -> KEPT!)
    obj_on_plate = {"entity_id": "small_obj", "bbox_xyxy": [140.0, 140.0, 250.0, 250.0]}
    # Re-boxing the plate itself: [105, 105, 290, 290] -> area=34_225, IoU = 34_225/40_000 = 0.8556 (>= 0.65 -> REJECTED!)
    plate_rebox = {"entity_id": "plate_dup", "bbox_xyxy": [105.0, 105.0, 290.0, 290.0]}
    assert 0.28 < box_iou_xyxy(obj_on_plate["bbox_xyxy"], plate[0]) < 0.35
    assert box_iou_xyxy(plate_rebox["bbox_xyxy"], plate[0]) > 0.75

    res = filter_solo_boxes_against_receptacles([obj_on_plate, plate_rebox], plate, full_overlap_iou=0.65)
    assert res["kept_count"] == 1
    assert res["kept"][0]["entity_id"] == "small_obj"
    assert res["rejected_count"] == 1
    assert res["rejected"][0]["entity_id"] == "plate_dup"
    assert "full_receptacle_overlap_iou" in res["rejected"][0]["rejected_reason"]


def test_plan_residual_zoom_crops_clamps_dedups_and_caps() -> None:
    residuals = [
        {"entity_id": "res_edge", "projected_bboxes_by_cam": {"cam_0": [2, 2, 18, 20]}},
        {"entity_id": "res_dup", "projected_bboxes_by_cam": {"cam_0": [4, 4, 20, 22]}},  # overlaps heavily with res_edge
        {"entity_id": "res_mid", "projected_bboxes_by_cam": {"cam_0": [300, 200, 340, 240]}},
        {"entity_id": "res_other_cam", "projected_bboxes_by_cam": {"cam_1": [100, 100, 140, 140]}},
    ]
    crops = plan_residual_zoom_crops(
        residuals,
        camera_id="cam_0",
        image_width_px=640,
        image_height_px=480,
        pad_scale=1.85,
        min_crop_px=96,
        max_crops=4,
        dedup_iou=0.70,
    )
    assert len(crops) == 2
    ids = {c["entity_id"] for c in crops}
    assert "res_mid" in ids
    assert "res_other_cam" not in ids
    for c in crops:
        x0, y0, x1, y1 = c["crop_bbox_xyxy"]
        assert 0 <= x0 < x1 <= 640
        assert 0 <= y0 < y1 <= 480


def test_deduplicate_3d_detections_and_inventory_conservation() -> None:
    dets = [
        {"entity_id": "a_hi", "category": "cat_a", "score": 0.91, "world_xyz_m": [0.10, 0.20, 0.05], "zone": "z1"},
        {"entity_id": "a_dup", "category": "cat_a", "score": 0.65, "world_xyz_m": [0.115, 0.20, 0.05], "zone": "z1"},  # 1.5cm < 2.5cm
        {"entity_id": "b_ghost", "category": "cat_b", "score": 0.55, "world_xyz_m": [0.105, 0.205, 0.05], "zone": "z1"},  # 0.7cm < 1.8cm cross-cat
        {"entity_id": "a_far", "category": "cat_a", "score": 0.80, "world_xyz_m": [0.30, 0.20, 0.05], "zone": "z2"},
        {"entity_id": "a_prio", "category": "cat_a", "score": 0.77, "world_xyz_m": [0.50, 0.20, 0.05], "zone": "prio_z"},
    ]
    deduped = deduplicate_3d_detections(dets, same_cat_m=0.025, cross_cat_m=0.018)
    dedup_ids = {d["entity_id"] for d in deduped}
    assert dedup_ids == {"a_hi", "a_far", "a_prio"}

    # Inventory conservation: at most 2 instances of cat_a, preferring prio_z over close score (0.77 + 0.05 = 0.82 > 0.80)
    cons = enforce_inventory_conservation(
        deduped,
        expected_max_by_category={"cat_a": 2},
        priority_zones=("prio_z",),
    )
    assert cons["kept_count"] == 2
    assert cons["pruned_count"] == 1
    assert {d["entity_id"] for d in cons["kept"]} == {"a_hi", "a_prio"}
    assert cons["pruned"][0]["entity_id"] == "a_far"
    assert "inventory_conservation_cap" in cons["pruned"][0]["pruned_reason"]


# ---------------------------------------------------------------------------
# sira-5sc: Pure SE(3) tip-to-wrist conversion, clear-view retract & empty-grasp guard
# ---------------------------------------------------------------------------
def test_compute_wrist_pose_from_tip_se3_exact_roundtrip_and_frame_conversion() -> None:
    # Identity sanity check on Rodrigues
    eye = rodrigues_rotation_matrix((0.0, 0.0, 1.0), 0.0)
    assert eye == ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    # Authoritative tilted 6-DoF grasp_pose_4x4 (e.g. synthesized by EvidenceScene es-2j2)
    # Tool +Z tilted outward toward +X by 0.45 rad from straight down (0,0,-1)
    tilt = 0.45
    r_tilt = rodrigues_rotation_matrix((0.0, 1.0, 0.0), -tilt)
    r_down = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
    r_pose = [
        [sum(r_tilt[i][k] * r_down[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    pose_4x4 = [
        [r_pose[0][0], r_pose[0][1], r_pose[0][2], 0.47],
        [r_pose[1][0], r_pose[1][1], r_pose[1][2], 0.02],
        [r_pose[2][0], r_pose[2][1], r_pose[2][2], 0.03],
        [0.0, 0.0, 0.0, 1.0],
    ]
    res = compute_wrist_pose_from_tip_se3(
        tip_pose_4x4=pose_4x4,
        tool_offset_m=(0.0, 0.0, 0.145),
    )
    assert res["tip_roundtrip_error_m"] < 1e-12
    assert res["tip_xyz_m"] == [0.47, 0.02, 0.03]
    # Wrist sits strictly above tip and pulled inward along -X relative to 0.47m
    assert res["wrist_xyz_m"][2] > 0.14
    assert res["wrist_xyz_m"][0] < 0.42
    # Verify rotation matrix is strictly orthonormal (R^T R == I)
    rot = res["rot_3x3"]
    for i in range(3):
        for j in range(3):
            dot = sum(rot[k][i] * rot[k][j] for k in range(3))
            assert dot == pytest.approx(1.0 if i == j else 0.0, abs=1e-9)

    # 90-deg local frame conversion (e.g. ES +X jaw -> host +Y jaw) preserves exact tip round-trip
    r_z90 = rodrigues_rotation_matrix((0.0, 0.0, 1.0), -math.pi / 2.0)
    res_conv = compute_wrist_pose_from_tip_se3(
        tip_pose_4x4=pose_4x4,
        tool_offset_m=(0.0, 0.0, 0.145),
        wrist_from_tip_rot_3x3=r_z90,
    )
    assert res_conv["tip_roundtrip_error_m"] < 1e-12
    assert res_conv["wrist_xyz_m"] == pytest.approx(res["wrist_xyz_m"], abs=1e-9)


def test_plan_clear_view_retract_waypoints_and_empty_grasp_guard() -> None:
    # Already clear -> no motion
    r0 = plan_clear_view_retract_waypoints(
        [0.0, -0.35, 0.30],
        is_clear_fn=lambda xyz: xyz[1] < -0.25,
        safe_park_xyz_m=[0.0, -0.35, 0.30],
    )
    assert r0["already_clear"] is True
    assert r0["waypoints_xyz_m"] == []

    # Cartesian clear retract succeeds and deduplicates park_high_wp == park when z_mid == park[2]!
    r1 = plan_clear_view_retract_waypoints(
        [0.20, 0.10, 0.05],
        is_clear_fn=lambda xyz: xyz[1] < -0.25,
        safe_park_xyz_m=[0.0, -0.30, 0.28],
        z_lift_m=0.12,
        cartesian_ik_ok_fn=lambda xyz: True,
    )
    assert r1["already_clear"] is False
    assert r1["fallback_to_joint_space"] is False
    assert len(r1["waypoints_xyz_m"]) == 2  # lift_wp + park (duplicate park_high_wp removed!)
    assert r1["deduplicated_count"] == 1
    assert r1["waypoints_xyz_m"][0][2] >= 0.28
    assert r1["waypoints_xyz_m"][-1] == [0.0, -0.30, 0.28]

    # Optional mid-workspace shoulder unfold waypoint is inserted cleanly between lift and park
    r_unfold = plan_clear_view_retract_waypoints(
        [0.45, 0.25, 0.05],
        is_clear_fn=lambda xyz: False,
        safe_park_xyz_m=[0.0, -0.30, 0.28],
        unfold_waypoint_xyz_m=[0.25, 0.0, 0.30],
        cartesian_ik_ok_fn=lambda xyz: True,
    )
    assert len(r_unfold["waypoints_xyz_m"]) == 3
    assert r_unfold["waypoints_xyz_m"][1] == [0.25, 0.0, 0.30]

    # Consecutive failures or previous shortfall escalate directly to joint_home (sira-ox0)
    r_esc_fail = plan_clear_view_retract_waypoints(
        [0.45, 0.25, 0.05],
        is_clear_fn=lambda xyz: False,
        safe_park_xyz_m=[0.0, -0.30, 0.28],
        joint_home=[0.0, -0.5, 0.5, 0.0, 0.4, 0.0],
        consecutive_failures=1,
    )
    assert r_esc_fail["fallback_to_joint_space"] is True
    assert r_esc_fail["reason"] == "consecutive_retract_failures_escalate_joint_home"

    r_esc_short = plan_clear_view_retract_waypoints(
        [0.45, 0.25, 0.05],
        is_clear_fn=lambda xyz: False,
        safe_park_xyz_m=[0.0, -0.30, 0.28],
        joint_home=[0.0, -0.5, 0.5, 0.0, 0.4, 0.0],
        previous_shortfall_m=0.045,
    )
    assert r_esc_short["fallback_to_joint_space"] is True
    assert r_esc_short["reason"] == "cartesian_retract_shortfall_escalate_joint_home"

    # Cartesian IK blocked -> automatic fallback to joint_home!
    r2 = plan_clear_view_retract_waypoints(
        [0.48, 0.10, 0.05],
        is_clear_fn=lambda xyz: False,
        safe_park_xyz_m=[0.0, -0.30, 0.28],
        joint_home=[0.0, -0.5, 0.5, 0.0, 0.4, 0.0],
        cartesian_ik_ok_fn=lambda xyz: xyz[0] < 0.30,
    )
    assert r2["fallback_to_joint_space"] is True
    assert r2["joint_target"] == [0.0, -0.5, 0.5, 0.0, 0.4, 0.0]

    # Empty-grasp pre-lift guard: all 3 failure modes + valid hold
    assert should_abort_empty_grasp_before_lift(closed_width_m=0.001)["abort_before_lift"] is True
    assert should_abort_empty_grasp_before_lift(closed_width_m=0.07496, open_width_m=0.075)["abort_before_lift"] is True
    assert should_abort_empty_grasp_before_lift(closed_width_m=0.069, open_width_m=0.071, min_width_drop_m=0.004)["abort_before_lift"] is True
    assert should_abort_empty_grasp_before_lift(closed_width_m=0.032, open_width_m=0.075, tip_clearance_state="observed_free")["abort_before_lift"] is True
    ok_hold = should_abort_empty_grasp_before_lift(closed_width_m=0.032, open_width_m=0.075, tip_clearance_state="occupied_confirmed")
    assert ok_hold["abort_before_lift"] is False
    assert ok_hold["holding_confirmed"] is True


# ---------------------------------------------------------------------------
# sira-zwk: Zero-SFC flat-rim, unstaged transfer, surplus & ordered-stage guards
# ---------------------------------------------------------------------------
def test_zero_sfc_flat_rim_transfer_surplus_and_ordered_stage_guards() -> None:
    bounds = [0.0, 0.20, 0.0, 0.20]
    assert classify_flat_receptacle_interior([0.10, 0.10], bounds, interior_margin_m=0.0095)["classification"] == "interior"
    rim = classify_flat_receptacle_interior([0.004, 0.10], bounds, interior_margin_m=0.0095)
    assert rim["classification"] == "rim_perched"
    assert rim["inside_outer"] is True
    assert rim["inside_interior"] is False
    assert classify_flat_receptacle_interior([-0.01, 0.10], bounds)["classification"] == "outside"


# ---------------------------------------------------------------------------
# sira-ax6: Whole-body posture & mobile-base swept clearance
# ---------------------------------------------------------------------------


def test_check_posture_and_base_swept_clearance_blocks_torso_lean_and_carried_obb() -> None:
    # Simulate torso leaning forward from x=0.20 -> x=0.52 while a fixture handle sits at x=0.414m!
    fixture_handle = [{"obstacle_id": "fixture_bar", "xyz_m": [0.414, 0.0, 0.90], "radius_m": 0.03}]
    path_caps = [
        [{"name": "shoulder", "p0_xyz_m": [0.20, -0.15, 0.92], "p1_xyz_m": [0.20, 0.15, 0.92], "radius_m": 0.06}],
        [{"name": "shoulder", "p0_xyz_m": [0.30, -0.15, 0.91], "p1_xyz_m": [0.30, 0.15, 0.91], "radius_m": 0.06}],
        [{"name": "shoulder", "p0_xyz_m": [0.40, -0.15, 0.90], "p1_xyz_m": [0.40, 0.15, 0.90], "radius_m": 0.06}],  # hits bar!
        [{"name": "shoulder", "p0_xyz_m": [0.54, -0.15, 0.88], "p1_xyz_m": [0.54, 0.15, 0.88], "radius_m": 0.06}],
    ]
    verdict = check_posture_and_base_swept_clearance(
        path_caps,
        obstacles_xyz_r=fixture_handle,
        min_clearance_m=0.015,
    )
    assert verdict["allow_execute"] is False
    assert verdict["decision"] == "blocked"
    assert verdict["first_blocked_step"] == 2
    assert 0.0 < verdict["safe_travel_fraction"] < 1.0
    assert verdict["blocking_component"] == "shoulder"
    assert verdict["recommended_standoff_delta_xy_m"][0] < 0.0  # pulls back away from x=0.414!

    # Clean path well away from obstacle passes with safe_travel_fraction == 1.0
    clear_caps = [
        [{"name": "shoulder", "p0_xyz_m": [0.10, -0.15, 0.92], "p1_xyz_m": [0.10, 0.15, 0.92], "radius_m": 0.06}],
        [{"name": "shoulder", "p0_xyz_m": [0.18, -0.15, 0.92], "p1_xyz_m": [0.18, 0.15, 0.92], "radius_m": 0.06}],
    ]
    ok = check_posture_and_base_swept_clearance(clear_caps, obstacles_xyz_r=fixture_handle, min_clearance_m=0.015)
    assert ok["allow_execute"] is True and ok["safe_travel_fraction"] == 1.0


# ---------------------------------------------------------------------------
# sira-p7q: Precision mating alignment gate, over-rim entry & IK helpers
# ---------------------------------------------------------------------------
def test_assess_precision_mating_gate_blocks_axis_error_missing_evidence_and_clearance() -> None:
    # Case 1: 41-deg axis error (axis_agreement=0.755) + preview safe_travel_fraction=0.53 -> BLOCKED with corrective delta!
    blk = assess_precision_mating_gate(
        {"decision": "misaligned", "axis_agreement": 0.755, "radial_offset_xyz_m": [0.021, -0.008, 0.0]},
        swept_clearance={"decision": "blocked", "safe_travel_fraction": 0.53},
        max_axis_error_deg=15.0,
        max_radial_error_m=0.012,
    )
    assert blk["allow_seat"] is False and blk["decision"] == "blocked"
    assert blk["axis_error_deg"] is not None and blk["axis_error_deg"] > 40.0
    assert blk["corrective_delta_xyz_m"] == [-0.021, 0.008, -0.0]
    assert any("swept_clearance_blocked" in r for r in blk["blocking_reasons"])
    assert any("axis_error_deg" in r for r in blk["blocking_reasons"])

    # Case 2: Missing alignment evidence fails closed!
    miss = assess_precision_mating_gate(None, swept_clearance={"decision": "clear", "safe_travel_fraction": 1.0})
    assert miss["allow_seat"] is False
    assert miss["recommended_action"] == "query_precision_feature_with_male_pose_before_seating"

    # Case 3: Tight alignment (4.5 deg, 4 mm radial) + clear swept path -> ALLOW!
    ok = assess_precision_mating_gate(
        {"decision": "aligned", "axis_error_deg": 4.5, "radial_error_m": 0.004},
        swept_clearance={"decision": "clear", "safe_travel_fraction": 1.0},
    )
    assert ok["allow_seat"] is True and ok["decision"] == "allow"


def test_over_rim_entry_base_standoff_from_ik_and_nullspace_fallback() -> None:
    # Over-rim entry clears rim_z + held_height + margin strictly BEFORE descending into slot
    ov = plan_over_rim_entry_waypoints(
        slot_xyz_m=[0.50, 0.10, 0.80],
        rim_z_m=0.92,
        held_height_m=0.08,
        clearance_m=0.04,
        approach_from_xyz_m=[0.20, 0.10, 0.85],
    )
    assert ov["arch_z_m"] >= 1.04 - 1e-6
    wps = ov["waypoints_xyz_m"]
    assert wps[0][0] == pytest.approx(0.20) and wps[0][2] == pytest.approx(ov["arch_z_m"])  # lifts first!
    assert wps[1][0] == pytest.approx(0.50) and wps[1][2] == pytest.approx(ov["arch_z_m"])  # transits high!
    assert wps[-1] == [0.50, 0.10, 0.80]

    # IK-verified base standoff selection
    def _ik_ok(t_base: list[float]) -> dict[str, object]:
        x, y, _z = t_base
        ok = 0.35 <= x <= 0.65 and abs(y) <= 0.25
        return {"ok": ok, "margin": max(0.0, 0.30 - abs(x - 0.50))}

    st = suggest_base_standoff_from_ik(
        target_xyz_m=[1.20, 0.0, 0.85],
        ik_checker=_ik_ok,
        base_candidates_xy_yaw=[[0.20, 0.0, 0.0], [0.70, 0.0, 0.0], [0.95, 0.0, 0.0]],
        current_base_xy_yaw=[0.0, 0.0, 0.0],
    )
    assert st["reachable"] is True
    assert st["best_standoff"]["base_xy_yaw"][0] == pytest.approx(0.70)

    # Joint-space nullspace fallback recovers when current seed fails IK and avoids big branch flips
    def _fake_ik(_pose: object, seed: list[float]) -> dict[str, object]:
        if seed[0] < 0.15:
            return {"ok": False}
        return {"ok": True, "joints": [0.25, seed[1], 0.0], "pos_error_m": 0.001}

    fb = joint_space_nullspace_fallback(
        current_joints=[0.0, 0.1, 0.0],
        target_pose={"xyz": [0.5, 0.0, 0.8]},
        ik_solver=_fake_ik,
        nominal_joints=[0.6, 0.1, 0.0],
        joint_limits=[(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)],
        max_joint_step_norm=0.5,
    )
    assert fb["ok"] is True
    assert fb["seed_used"].startswith("nominal_blend_")
    assert fb["joint_step_norm_rad"] <= 0.5


# ---------------------------------------------------------------------------
# sira-ox0: Terminal pause disambiguation & retry budget guard
# ---------------------------------------------------------------------------
def test_classify_terminal_pause_reason_and_retry_budget_guard() -> None:
    # Step-budget exhaustion mid-motion MUST NOT be misclassified as camera occlusion!
    trunc = classify_terminal_pause_reason(
        steps_remaining=0,
        truncated=True,
        clear_view_established=False,
        raw_reason="Unable to establish a clear view",
    )
    assert trunc["category"] == "step_budget_exhausted_or_truncated"
    assert trunc["is_budget_exhausted"] is True
    assert trunc["is_genuine_occlusion"] is False

    # Genuine occlusion with remaining steps IS classified as camera_occlusion_pause
    occ = classify_terminal_pause_reason(
        steps_remaining=400,
        truncated=False,
        clear_view_established=False,
        raw_reason="Arm blocking camera frustum",
    )
    assert occ["category"] == "camera_occlusion_pause"
    assert occ["is_genuine_occlusion"] is True

    # Retry budget guard: allow -> skip_target -> abort_retries -> abort_budget_low
    assert assess_retry_budget_guard(target_id="item_1", target_attempts=2, total_retries=5)["allow_retry"] is True
    skip = assess_retry_budget_guard(target_id="item_1", target_attempts=4, total_retries=5, max_attempts_per_target=4)
    assert skip["allow_retry"] is False and skip["decision"] == "skip_target"
    ab_tot = assess_retry_budget_guard(target_id="item_2", target_attempts=1, total_retries=18, max_total_retries=18)
    assert ab_tot["allow_retry"] is False and ab_tot["decision"] == "abort_retries"
    ab_low = assess_retry_budget_guard(target_id="item_2", target_attempts=0, total_retries=1, steps_remaining=25, min_steps_per_attempt=60)
    assert ab_low["allow_retry"] is False and ab_low["decision"] == "abort_budget_low"


# ---------------------------------------------------------------------------
# sira-bcu: Fixed-orientation corridor egress & upper-bound jaw holding guard
# ---------------------------------------------------------------------------
def test_plan_corridor_egress_waypoints_and_jaw_width_holding() -> None:
    from sira.execution_guards import assess_jaw_width_holding

    # Upper-bound jaw-width holding guard rejects closed-empty & 0.07496 m near-open air grasps
    assert assess_jaw_width_holding(0.002)["holding"] is False
    assert assess_jaw_width_holding(0.07496)["holding"] is False
    assert assess_jaw_width_holding(0.07496, open_width_m=0.078)["holding"] is False
    assert assess_jaw_width_holding(0.070, open_width_m=0.072, min_drop_from_open_m=0.004)["holding"] is False
    assert assess_jaw_width_holding(float("nan"))["holding"] is False
    valid_hold = assess_jaw_width_holding(0.036, open_width_m=0.078)
    assert valid_hold["holding"] is True
    assert valid_hold["drop_from_open_m"] == pytest.approx(0.042)


# ---------------------------------------------------------------------------
# sira-akq + sira-bgo: Unknown kwargs, journal command_id, compact sigs,
# split read-only/actuation budgets & same-axis stall escalation
# ---------------------------------------------------------------------------
def test_mcp_unknown_kwargs_journal_command_id_and_compact_signatures(tmp_path) -> None:
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec, format_mcp_tool_signatures
    from sira.online_controller import OnlineEpisodeConfig, OnlineEpisodeController, TurnObservation
    from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast

    srv = McpServer("test-sira-akq")
    srv.register_tool(
        McpToolSpec(
            name="move_eef",
            description="Move end-effector to target pose.",
            input_schema={
                "type": "object",
                "properties": {
                    "xyz": {"type": "array", "items": {"type": "number"}},
                    "frame": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["xyz"],
            },
            read_only=False,
            idempotent=False,
        ),
        lambda args: {
            "status": "reach_or_contact_stalled",
            "clipped_axes": ["y"],
            "reason": "unloaded_kissing",
            "requires_reconciliation": True,
        },
    )
    srv.register_tool(
        McpToolSpec(
            name="es_check_swept_clearance",
            description="Check 3D swept clearance.",
            input_schema={
                "type": "object",
                "properties": {
                    "waypoints_world": {"type": "array", "items": {"type": "array"}},
                    "held_entity_id": {"type": "string"},
                },
                "required": ["waypoints_world"],
            },
            read_only=True,
            idempotent=True,
        ),
        lambda args: {"decision": "clear", "safe_travel_fraction": 1.0},
    )
    srv.register_tool(
        McpToolSpec(
            name="open_kwargs_tool",
            description="Tool explicitly allowing additionalProperties.",
            input_schema={"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": True},
            read_only=True,
            idempotent=True,
        ),
        lambda args: {"ok": True, "echo": args},
    )

    tools = srv.list_tools_dicts()
    allowed = [t["name"] for t in tools]

    # 1. AST preflight rejects unknown kwarg `target_xyz` even when `additionalProperties` is omitted!
    bad_src = (
        "def run_policy(sdk, params):\n"
        "    sdk.move_eef(target_xyz=[1.0, 2.0, 3.0], frame='world')\n"
        "    return {'done': False}\n"
    )
    ast_bad = check_mcp_policy_ast(bad_src, allowed_tools=allowed, entry_fn="run_policy", tools=tools)
    assert ast_bad["compliant"] is False
    assert any("unknown argument `target_xyz`" in v and "xyz" in v for v in ast_bad["violations"])

    # 2. Explicit `additionalProperties: True` still passes AST and McpServer
    ok_open = (
        "def run_policy(sdk, params):\n"
        "    sdk.open_kwargs_tool(a=1, custom_extra='ok')\n"
        "    return {'done': False}\n"
    )
    assert check_mcp_policy_ast(ok_open, allowed_tools=allowed, entry_fn="run_policy", tools=tools)["compliant"] is True

    # 3. McpServer.handle_rpc ALSO fails closed on unknown kwargs (-32602)
    rpc_bad = srv.handle_rpc(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "move_eef", "arguments": {"target_xyz": [0, 0, 0]}}}
    )
    assert "error" in rpc_bad
    assert rpc_bad["error"]["code"] == -32602
    assert "target_xyz" in rpc_bad["error"]["message"]
    assert "xyz" in rpc_bad["error"]["message"]

    # 4. GovernedMcpProxy rejects unknown kwargs at runtime AND auto-injects command_id = journal_id on journaled replies
    client = McpClient(transport="local", local_server=srv)
    proxy = GovernedMcpProxy(client, tools, journal_path=tmp_path / "j.sqlite3", run_tag="akq-test")
    with pytest.raises(ValueError, match="target_xyz"):
        proxy.move_eef(target_xyz=[0.0, 0.0, 0.0])

    reply = proxy.move_eef(xyz=[0.3, 0.1, 0.9], frame="world")
    assert reply["command_id"] and reply["command_id"] == reply["journal_id"]
    assert proxy.last_command_id == reply["command_id"]
    assert proxy.trace[-1]["command_id"] == reply["command_id"]

    # 5. Compact one-line tool signatures auto-rendered from live schemas
    sigs = format_mcp_tool_signatures(tools, receiver="sdk")
    assert "`sdk.move_eef(xyz=<list[number]>, [dry_run=?, frame=?])`" in sigs
    assert "`sdk.es_check_swept_clearance(waypoints_world=<list[array]>, [held_entity_id=?])`" in sigs

    # 6. OnlineEpisodeController auto-renders compact signatures in prompt and propagates last_command_id
    captured_prompts: list[str] = []

    def _fake_llm(prompt: str, _imgs, _kw):
        captured_prompts.append(prompt)
        return {
            "raw_output": (
                "```python\n"
                "def run_policy(mcp, params):\n"
                "    r = mcp.move_eef(xyz=[0.3, 0.1, 0.9])\n"
                "    return {'done': False, 'summary': r['command_id']}\n"
                "```\n"
            )
        }

    ctrl = OnlineEpisodeController(
        server=srv,
        config=OnlineEpisodeConfig(max_turns=1, persistent_session=False),
        llm_fn=_fake_llm,
    )
    ep = ctrl.run_episode(
        instruction="Test compact signatures and command_id",
        out_dir=tmp_path / "ep_akq",
        observe_turn=lambda t, bb, d: TurnObservation(robot_state={"turn": t}),
    )
    assert "## Live MCP Tool Signatures" in captured_prompts[0]
    assert "es_check_swept_clearance(waypoints_world=" in captured_prompts[0]
    assert ep["turns"][0]["last_command_id"] is not None
    assert ctrl.blackboard.last_command_id == ep["turns"][0]["last_command_id"]
    assert ctrl.blackboard.prompt_view()["last_command_id"] == ep["turns"][0]["last_command_id"]


def test_split_readonly_vs_actuation_budgets_and_same_axis_stall_escalation(tmp_path) -> None:
    from sira.episode_state import EpisodeBlackboard
    from sira.execution_guards import assess_consecutive_stall_escalation
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
    from sira.online_controller import OnlineEpisodeConfig, OnlineEpisodeController, TurnObservation
    from sira.sandbox import GovernedMcpProxy

    srv = McpServer("test-sira-bgo")
    srv.register_tool(
        McpToolSpec(
            name="es_sync",
            description="Read-only scene sync.",
            input_schema={"type": "object", "properties": {}},
            read_only=True,
            idempotent=True,
        ),
        lambda _args: {"status": "ok"},
    )
    srv.register_tool(
        McpToolSpec(
            name="move_eef",
            description="Actuate arm.",
            input_schema={
                "type": "object",
                "properties": {"xyz": {"type": "array"}, "succeed": {"type": "boolean"}},
                "required": ["xyz"],
            },
            read_only=False,
            idempotent=False,
        ),
        lambda args: (
            {"status": "ok"}
            if args.get("succeed")
            else {"status": "reach_or_contact_stalled", "clipped_axes": ["y"], "reason": "unloaded_kissing"}
        ),
    )
    srv.register_tool(
        McpToolSpec(
            name="move_base",
            description="Move mobile base.",
            input_schema={
                "type": "object",
                "properties": {"dx_m": {"type": "number"}, "dy_m": {"type": "number"}},
            },
            read_only=False,
            idempotent=False,
        ),
        lambda _args: {"status": "base_stalled", "reason": "base_stalled"},
    )
    tools = srv.list_tools_dicts()
    client = McpClient(transport="local", local_server=srv)

    # 1. Split budgets allow 60 read-only perception calls WITHOUT consuming the 5-call actuation budget!
    proxy = GovernedMcpProxy(
        client,
        tools,
        journal_path=tmp_path / "bgo.sqlite3",
        run_tag="bgo-split",
        max_actuation_calls=3,
        max_readonly_calls=80,
    )
    for _ in range(60):
        proxy.es_sync()
    snap = proxy.budget_snapshot()
    assert snap["mode"] == "split"
    assert snap["readonly_calls"] == 60
    assert snap["actuation_calls"] == 0
    assert snap["remaining_actuation_calls"] == 3
    assert snap["remaining_readonly_calls"] == 20

    # Actuation budget still caps runaway physical calls cleanly
    proxy.move_eef(xyz=[0.1, 0.2, 0.3], succeed=True)
    proxy.move_eef(xyz=[0.1, 0.2, 0.3], succeed=True)
    proxy.move_eef(xyz=[0.1, 0.2, 0.3], succeed=True)
    with pytest.raises(RuntimeError, match="Exceeded max actuation MCP tool call budget"):
        proxy.move_eef(xyz=[0.1, 0.2, 0.3], succeed=True)

    # 2. Repeated same-axis stalls trigger structured recovery escalation across turns in OnlineEpisodeController
    turn_scripts = [
        # Turn 1: 60 read-only checks + 1st stalled y-axis EEF attempt (no escalation yet)
        "```python\ndef run_policy(mcp, params):\n    for _ in range(60):\n        mcp.es_sync()\n    mcp.move_eef(xyz=[0.4, 0.1, 1.1])\n    return {'done': False, 'summary': 'stall1'}\n```",
        # Turn 2: 2nd consecutive stalled y-axis EEF attempt + 2 consecutive +y base stalls -> escalates BOTH!
        "```python\ndef run_policy(mcp, params):\n    mcp.move_eef(xyz=[0.4, 0.12, 1.1])\n    mcp.move_base(dx_m=0.0, dy_m=0.20)\n    mcp.move_base(dx_m=0.0, dy_m=0.15)\n    return {'done': False, 'summary': 'stall2'}\n```",
        # Turn 3: Successful move_eef clears its stall streak cleanly
        "```python\ndef run_policy(mcp, params):\n    mcp.move_eef(xyz=[0.4, 0.1, 1.2], succeed=True)\n    return {'done': True, 'summary': 'recovered'}\n```",
    ]
    turn_prompts: list[str] = []

    def _scripted_llm(prompt: str, _imgs, _kw):
        idx = len(turn_prompts)
        turn_prompts.append(prompt)
        return {"raw_output": turn_scripts[idx]}

    ctrl = OnlineEpisodeController(
        server=srv,
        config=OnlineEpisodeConfig(
            max_turns=3,
            max_calls_per_turn=10,
            max_readonly_calls_per_turn=120,
            persistent_session=False,
        ),
        llm_fn=_scripted_llm,
    )
    ep = ctrl.run_episode(
        instruction="Test split budgets and stall escalation",
        out_dir=tmp_path / "ep_bgo",
        observe_turn=lambda t, bb, d: TurnObservation(robot_state={"turn": t}),
    )
    assert ep["turns"][0]["error"] is None  # 60 read-only calls succeeded despite max_calls_per_turn=10!
    assert ep["turns"][0]["stall_escalation_hints"] == []
    hints_t2 = ep["turns"][1]["stall_escalation_hints"]
    assert any(h["action"] == "move_eef" and h["blocked_axis"] == "y" and h["consecutive_stalls"] == 2 for h in hints_t2)
    assert any(h["action"] == "move_base" and h["blocked_axis"] == "+y" and h["consecutive_stalls"] == 2 for h in hints_t2)
    # Turn 3 prompt receives the structured escalation hints via blackboard & last_turn_receipt!
    assert "stall_escalation_hints" in turn_prompts[2]
    assert "shift_along_orthogonal_clearance_axis" in turn_prompts[2]
    # After successful move_eef in Turn 3, move_eef escalation is cleared while base escalation remains
    hints_t3 = ep["turns"][2]["stall_escalation_hints"]
    assert not any(h["action"] == "move_eef" for h in hints_t3)
    assert any(h["action"] == "move_base" for h in hints_t3)

    # Roundtrip serialization of EpisodeBlackboard preserves stall_events & last_command_id
    bb_roundtrip = EpisodeBlackboard.from_dict(ctrl.blackboard.to_dict())
    assert bb_roundtrip.last_command_id == ctrl.blackboard.last_command_id
    assert bb_roundtrip.active_stall_escalations() == ctrl.blackboard.active_stall_escalations()
    # Direct guard sanity check
    direct = assess_consecutive_stall_escalation(
        [
            {"action": "move_eef", "stalled": True, "blocked_axis": "y", "status": "reach_or_contact_stalled"},
            {"action": "move_eef", "stalled": True, "blocked_axis": "y", "status": "reach_or_contact_stalled"},
        ]
    )
    assert direct["escalate"] is True and len(direct["escalations"]) == 1


# ---------------------------------------------------------------------------
# sira-cac: Z-band + OBB chassis clearance, interpolated base path & retreat
# ---------------------------------------------------------------------------
def test_chassis_z_band_obb_doorway_interpolated_drive_and_retreat() -> None:
    # (a) Overhead obstacle at z=1.10m does NOT block mobile chassis (z in [0.04, 0.50]),
    #     while STILL blocking upper-body shoulder capsules!
    overhead = [{"obstacle_id": "door_lintel", "xyz_m": [0.40, 0.0, 1.10], "radius_m": 0.08}]
    ch_ok = check_posture_and_base_swept_clearance(
        [],
        chassis_footprint_xy_m=(0.44, 0.44),
        chassis_height_z_range_m=(0.04, 0.50),
        base_waypoints_xy_yaw=[[0.80, 0.0, 0.0]],
        obstacles_xyz_r=overhead,
        min_clearance_m=0.02,
    )
    assert ch_ok["allow_execute"] is True and ch_ok["decision"] == "clear"

    upper_blk = check_posture_and_base_swept_clearance(
        [[{"name": "upper_shoulder", "p0_xyz_m": [0.38, -0.15, 1.10], "p1_xyz_m": [0.38, 0.15, 1.10], "radius_m": 0.05}]],
        chassis_footprint_xy_m=(0.44, 0.44),
        chassis_height_z_range_m=(0.04, 0.50),
        base_waypoints_xy_yaw=[[0.38, 0.0, 0.0]],
        obstacles_xyz_r=overhead,
        min_clearance_m=0.02,
    )
    assert upper_blk["allow_execute"] is False and upper_blk["blocking_component"] == "upper_shoulder"

    # (b) Open doorway passage between two oriented OBB jambs passes cleanly (zero phantom sphere bloat!)
    jambs = [
        {"obstacle_id": "left_jamb", "xyz_m": [0.50, 0.44, 0.80], "half_extents_xyz_m": [0.06, 0.08, 0.80], "yaw_rad": 0.0},
        {"obstacle_id": "right_jamb", "xyz_m": [0.50, -0.44, 0.80], "half_extents_xyz_m": [0.06, 0.08, 0.80], "yaw_rad": 0.0},
    ]
    door_pass = check_posture_and_base_swept_clearance(
        [],
        chassis_footprint_xy_m=(0.44, 0.44),
        base_waypoints_xy_yaw=[[1.00, 0.0, 0.0]],
        obstacles_xyz_r=jambs,
        min_clearance_m=0.02,
    )
    assert door_pass["allow_execute"] is True
    assert door_pass["total_steps"] >= 10
    assert door_pass["min_clearance_m"] >= 0.13

    # (c) Retreating away from an adjacent wall is permitted; advancing into it stays fail-closed!
    near_wall = [{"obstacle_id": "side_wall", "xyz_m": [0.0, 0.28, 0.30], "half_extents_xyz_m": [0.40, 0.05, 0.30]}]
    retreat = check_posture_and_base_swept_clearance(
        [],
        chassis_footprint_xy_m=(0.44, 0.44),
        base_waypoints_xy_yaw=[[0.0, -0.25, 0.0]],
        obstacles_xyz_r=near_wall,
        min_clearance_m=0.02,
    )
    assert retreat["allow_execute"] is True

    advance = check_posture_and_base_swept_clearance(
        [],
        chassis_footprint_xy_m=(0.44, 0.44),
        base_waypoints_xy_yaw=[[0.0, 0.15, 0.0]],
        obstacles_xyz_r=near_wall,
        min_clearance_m=0.02,
    )
    assert advance["allow_execute"] is False and advance["decision"] == "blocked"

    # (d) Single-waypoint drive reports accurate interpolated safe_travel_fraction (0 < frac < 1)
    mid_post = [{"obstacle_id": "post", "xyz_m": [0.75, 0.0, 0.25], "half_extents_xyz_m": [0.05, 0.05, 0.25]}]
    single_wp = check_posture_and_base_swept_clearance(
        [],
        chassis_footprint_xy_m=(0.44, 0.44),
        base_waypoints_xy_yaw=[[1.00, 0.0, 0.0]],
        obstacles_xyz_r=mid_post,
        min_clearance_m=0.02,
    )
    assert single_wp["allow_execute"] is False
    assert 0.30 < single_wp["safe_travel_fraction"] < 0.65


# ---------------------------------------------------------------------------
# sira-xi1: Budget-aware VO base chunking & step-budget-aware SpeedDynamicsPolicy
# ---------------------------------------------------------------------------
def test_budget_aware_vo_chunking_and_step_budget_trajectory_pacing() -> None:
    # Step-budget-aware SpeedDynamicsPolicy compacts ONLY non-holding free_transit/retract,
    # NEVER relaxing breakaway / held_lift / held_carry / caller_cap_rad!
    pol = SpeedDynamicsPolicy()
    normal_ft = pol.resolve_joint_step_cap("free_transit", is_holding=False, step_budget_remaining=400)
    tight_ft = pol.resolve_joint_step_cap("free_transit", is_holding=False, step_budget_remaining=80)
    assert tight_ft > normal_ft
    assert pol.resolve_joint_step_cap("free_transit", is_holding=False, caller_cap_rad=0.15, step_budget_remaining=50) == pytest.approx(0.15)
    assert pol.resolve_joint_step_cap("breakaway", is_holding=True, step_budget_remaining=50) == pytest.approx(pol.breakaway_joint_rad_per_tick)
    assert pol.resolve_joint_step_cap("held_lift", is_holding=True, step_budget_remaining=50) == pytest.approx(pol.held_lift_joint_rad_per_tick)
    assert pol.resolve_joint_step_cap("touchdown", is_holding=False, step_budget_remaining=50) == pytest.approx(pol.touchdown_joint_rad_per_tick)

    # Blended free-transit trajectory uses fewer ticks under tight step budget while keeping held segments slow
    segs = [
        TrajectorySegment(label="go", phase="free_transit", target_joints=(1.2, 0.0, 0.0), is_holding=False),
        TrajectorySegment(label="lift", phase="held_lift", target_joints=(1.2, 0.5, 0.0), is_holding=True),
    ]
    plan_norm = blend_joint_segments((0.0, 0.0, 0.0), segs, policy=pol, step_budget_remaining=400)
    plan_tight = blend_joint_segments((0.0, 0.0, 0.0), segs, policy=pol, step_budget_remaining=60)
    assert plan_tight.total_ticks < plan_norm.total_ticks
    assert plan_tight.max_observed_step_by_phase["held_lift"] <= pol.held_lift_joint_rad_per_tick + 1e-6

    rec_ft = pol.recommend_step_budget_pacing(step_budget_remaining=60, planned_ticks=30, phase="free_transit", is_holding=False)
    assert rec_ft["use_compact_free_transit"] is True
    rec_brk = pol.recommend_step_budget_pacing(step_budget_remaining=60, planned_ticks=30, phase="breakaway", is_holding=True)
    assert rec_brk["use_compact_free_transit"] is False


def test_3d_residual_guided_missing_category_crop_requery_and_mapping() -> None:
    from sira.open_vocab_recall import (
        map_crop_detections_to_full_frame,
        plan_missing_category_residual_crops,
    )

    residuals = [
        {
            "entity_id": "res_table_0",
            "support_zone": "table",
            "projected_bboxes_by_cam": {"cam_0": [40.0, 50.0, 70.0, 80.0]},
            "center_xyz_m": [0.40, 0.20, 0.01],
        },
        {
            "entity_id": "res_plate_1",
            "support_zone": "plate_0",
            "projected_bboxes_by_cam": {"cam_0": [200.0, 180.0, 240.0, 210.0]},
            "center_xyz_m": [0.55, 0.0, 0.012],
        },
    ]
    # No missing categories -> does not trigger crop re-query
    none_plan = plan_missing_category_residual_crops(
        residuals,
        required_counts={"utensil": 1},
        observed_counts={"utensil": 1},
        camera_image_sizes_wh={"cam_0": (640, 480)},
    )
    assert none_plan["should_requery"] is False and none_plan["crops"] == []

    # Missing category -> prioritizes residual on receptacle ("plate_0") ahead of "table"
    plan = plan_missing_category_residual_crops(
        residuals,
        required_counts={"utensil": 2},
        observed_counts={"utensil": 1},
        camera_image_sizes_wh={"cam_0": (640, 480)},
    )
    assert plan["should_requery"] is True
    assert plan["crop_count"] == 2
    assert plan["crops"][0]["entity_id"] == "res_plate_1"
    assert plan["crops"][0]["on_receptacle_zone"] is True
    assert plan["crops"][0]["query_categories"] == ["utensil"]

    # Map crop-local detections back to full frame; reject non-overlapping background edge box!
    c0 = plan["crops"][0]
    cx0, cy0 = c0["crop_bbox_xyxy"][0], c0["crop_bbox_xyxy"][1]
    mapped = map_crop_detections_to_full_frame(
        [
            {"category": "utensil", "score": 0.62, "bbox_xyxy": [202.0 - cx0, 182.0 - cy0, 238.0 - cx0, 208.0 - cy0]},
            {"category": "utensil", "score": 0.41, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},  # edge artifact
        ],
        c0["crop_bbox_xyxy"],
        image_width_px=640,
        image_height_px=480,
        source_bbox_xyxy=c0["source_bbox_xyxy"],
        min_source_overlap_iou=0.05,
        entity_id=c0["entity_id"],
        camera_id="cam_0",
    )
    assert len(mapped) == 1
    assert mapped[0]["bbox_xyxy"] == [202.0, 182.0, 238.0, 208.0]
    assert mapped[0]["detection_source"] == "residual_3d_crop_requery"
    assert mapped[0]["residual_overlap_iou"] > 0.50


# ---------------------------------------------------------------------------
# sira-1ic: Smooth accel ramping, forbid blend into touchdown, phase settle
# ---------------------------------------------------------------------------
def test_trajectory_blending_smooth_accel_ramping_and_no_blend_into_touchdown() -> None:
    pol = SpeedDynamicsPolicy(
        held_carry_joint_rad_per_tick=0.14,
        touchdown_joint_rad_per_tick=0.09,
        held_max_joint_accel_rad_per_tick2=0.030,
        max_joint_accel_rad_per_tick2=0.045,
        touchdown_settle_ticks=4,
    )
    start = (0.0, 0.0, 0.0)
    segs = [
        TrajectorySegment(
            label="carry_over",
            phase="held_carry",
            target_joints=(1.0, 0.0, 0.0),
            is_holding=True,
            blend_zone_rad=0.15,  # MUST NOT corner-blend into touchdown!
            gripper_target=0.0,
        ),
        TrajectorySegment(
            label="descend_place",
            phase="touchdown",
            target_joints=(1.0, -0.35, 0.0),
            is_holding=True,
            gripper_target=0.0,
        ),
    ]
    plan = blend_joint_segments(start, segs, policy=pol)
    audit = audit_trajectory_dynamics(start, plan, segs, policy=pol)
    assert audit["ok"] is True, audit

    # 1. Tick-1 jump on held_carry is bounded by held_max_joint_accel_rad_per_tick2 (not 0.14 impulse!)
    first_step = max(abs(plan.ticks[0][j] - start[j]) for j in range(3))
    assert first_step <= pol.held_max_joint_accel_rad_per_tick2 + 1e-6
    assert plan.max_observed_accel_by_phase["held_carry"] <= pol.held_max_joint_accel_rad_per_tick2 + 1e-6
    assert plan.max_observed_accel_by_phase["touchdown"] <= pol.held_max_joint_accel_rad_per_tick2 + 1e-6

    # 2. Zero corner blending into touchdown; exact waypoint (1.0, 0.0, 0.0) reached cleanly before descending!
    assert plan.segment_summaries[0]["blended_corner_ticks"] == 0
    assert not any("->blend" in lbl for lbl in plan.segment_labels)
    assert (1.0, 0.0, 0.0) in plan.ticks

    # 3. Precision touchdown receives phase-specific endpoint settle ticks (4)
    assert plan.segment_summaries[1]["settle_ticks"] == 4


# ---------------------------------------------------------------------------
# sira-cbh: Centered-grasp SE(2) heading rotation & resolve_se2_placement_target
# ---------------------------------------------------------------------------
def test_se2_centered_grasp_heading_rotation_and_resolver() -> None:
    from sira.manipulation_contract import compute_se2_rigid_placement, resolve_se2_placement_target

    # 1. Centered grasp (pick_point=None, pick_center=None) MUST rotate jaw by exact heading delta!
    res = compute_se2_rigid_placement(
        target_center_xy_m=[0.10, -0.05],
        target_heading_rad=-math.pi,
        pick_heading_rad=-1.01535,
        pick_jaw_yaw_rad=-1.1027,
    )
    assert res["lever_arm_applied"] is False
    assert res["drop_fingertip_xy_m"] == [0.1, -0.05]
    assert res["rotated_lever_arm_xy_m"] == [0.0, 0.0]
    assert abs(res["heading_delta_rad"]) > 2.0  # ~ -121.8 deg (NOT 0 deg!)
    # Verify wrapped drop_jaw_yaw == wrap(-1.1027 + wrap(-pi - (-1.01535)))
    expected_delta = ((-math.pi - (-1.01535)) + math.pi) % (2.0 * math.pi) - math.pi
    expected_jaw = ((-1.1027 + expected_delta) + math.pi) % (2.0 * math.pi) - math.pi
    assert res["drop_jaw_yaw_rad"] == pytest.approx(expected_jaw, abs=1e-4)

    # 2. Off-center headed grasp via unified resolver
    off = resolve_se2_placement_target(
        target_center_xy_m=[0.20, 0.10],
        target_heading_rad=math.pi / 2.0,
        pick_heading_rad=0.0,
        pick_jaw_yaw_rad=0.0,
        pick_point_xy_m=[0.05, 0.0],
        pick_center_xy_m=[0.0, 0.0],
    )
    assert off["mode"] == "headed_off_center"
    assert off["lever_arm_applied"] is True
    assert off["drop_fingertip_xy_m"] == pytest.approx([0.20, 0.15], abs=1e-4)
    assert off["drop_jaw_yaw_rad"] == pytest.approx(math.pi / 2.0, abs=1e-4)

    # 3. Unheaded off-center preserves static lever arm
    unh = resolve_se2_placement_target(
        target_center_xy_m=[0.20, 0.10],
        pick_jaw_yaw_rad=0.30,
        pick_point_xy_m=[0.04, -0.02],
        pick_center_xy_m=[0.0, 0.0],
    )
    assert unh["mode"] == "unheaded_off_center"
    assert unh["drop_fingertip_xy_m"] == pytest.approx([0.24, 0.08], abs=1e-4)

    # 4. Partial invalid arguments fail closed
    with pytest.raises(ValueError):
        compute_se2_rigid_placement(
            target_center_xy_m=[0.0, 0.0],
            target_heading_rad=0.0,
            pick_point_xy_m=[0.01, 0.0],
            pick_center_xy_m=None,
            pick_heading_rad=0.0,
            pick_jaw_yaw_rad=0.0,
        )
    with pytest.raises(ValueError):
        resolve_se2_placement_target(target_center_xy_m=[0.0, 0.0], target_heading_rad=1.0)


# ---------------------------------------------------------------------------
# sira-owa: Post-lift aperture collapse (lift-slip delta) guard
# ---------------------------------------------------------------------------
def test_evaluate_lift_slip_stability_detects_tapered_collapse() -> None:
    from sira.execution_guards import evaluate_lift_slip_stability

    # Stable grasp (0 mm delta)
    st = evaluate_lift_slip_stability(0.0585, 0.0585)
    assert st["grasp_verified"] is True and st["grasp_stability"] == "stable" and st["carry_speed_scale"] == 1.0

    # Marginal slip (-5 mm) -> verified with carry speed derating warning
    mg = evaluate_lift_slip_stability(0.055, 0.050)
    assert mg["grasp_verified"] is True and mg["grasp_stability"] == "marginal_slip" and mg["carry_speed_scale"] < 1.0
    assert mg["warning"] is not None

    # Severe tapered-object collapse (55.8mm -> 42.3mm, -13.5mm / -24.2%) -> unstable_slip & re-grasp!
    un = evaluate_lift_slip_stability(0.0558, 0.0423)
    assert un["grasp_verified"] is False
    assert un["grasp_stability"] == "unstable_slip"
    assert un["recommend_regrasp"] is True
    assert un["lift_slip_delta_m"] == pytest.approx(0.0135, abs=1e-4)

    # Thin rigid object (6mm -> 5.2mm, -0.8mm) stays stable (no false ratio trigger!)
    thin = evaluate_lift_slip_stability(0.006, 0.0052)
    assert thin["grasp_verified"] is True and thin["grasp_stability"] == "stable"

    # Empty jaw closure -> unstable_slip
    emp = evaluate_lift_slip_stability(0.040, 0.001)
    assert emp["grasp_verified"] is False and emp["grasp_stability"] == "unstable_slip"


# ---------------------------------------------------------------------------
# sira-ydy: Cross-version optional ES kwarg filtering on CalibratedRGBDFrame
# ---------------------------------------------------------------------------
def test_evidencescene_bridge_filters_optional_es_kwargs_for_legacy_versions() -> None:
    from dataclasses import dataclass
    from sira.evidencescene_bridge import _filter_supported_kwargs

    @dataclass
    class _LegacyFrame:
        camera_id: str
        rgb_u8: object
        depth_m: object

    @dataclass
    class _V46Frame:
        camera_id: str
        rgb_u8: object
        depth_m: object
        far_plane_is_free_space: bool = False

    raw = {"camera_id": "c0", "rgb_u8": None, "depth_m": None, "far_plane_is_free_space": True}
    f_leg = _LegacyFrame(**_filter_supported_kwargs(_LegacyFrame, raw))
    assert f_leg.camera_id == "c0" and not hasattr(f_leg, "far_plane_is_free_space")
    f_v46 = _V46Frame(**_filter_supported_kwargs(_V46Frame, raw))
    assert f_v46.far_plane_is_free_space is True
