"""Unit tests for SIRA's TransportEvidenceAdapter consuming EvidenceScene."""

import numpy as np
import pytest

pytest.importorskip("evidencescene.spatial_relations")

from evidencescene.spatial_relations import (
    CalibratedCameraObservation,
    quat_wxyz_to_rotation_matrix,
)
from sira.transport_perception import (
    TransportEvidenceAdapter,
    compensate_placement_target,
    panda_wrist_valid_mask,
    parse_single_object_instruction,
)


def _render_view(
    *,
    camera_id: str,
    observation_id: str,
    cam_pos: tuple[float, float, float],
    cam_quat_wxyz: tuple[float, float, float, float],
    intrinsics: np.ndarray,
    boxes: list[tuple[tuple[float, float, float, float, float, float], tuple[int, int, int]]],
    observation_ns: int = 100,
    camera_role: str = "static",
    zero_depth_rect: tuple[int, int, int, int] | None = None,
) -> CalibratedCameraObservation:
    w, h = 128, 128
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dirs_cam = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
    rot = quat_wxyz_to_rotation_matrix(cam_quat_wxyz)
    origin = np.asarray(cam_pos, dtype=np.float64)
    dirs_w = dirs_cam @ rot.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = (0.0 - origin[2]) / dirs_w[..., 2]
    t_best = np.where((t_plane > 0.05) & np.isfinite(t_plane), t_plane, 4.0)
    rgb = np.full((h, w, 3), 185, dtype=np.uint8)
    for (x0, x1, y0, y1, z0, z1), color in boxes:
        bmin, bmax = np.array([x0, y0, z0]), np.array([x1, y1, z1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (bmin - origin) / dirs_w
            t1 = (bmax - origin) / dirs_w
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_best)
        t_best = np.where(hit, tmin, t_best)
        rgb[hit] = np.asarray(color, dtype=np.uint8)
    depth = t_best.copy()
    if zero_depth_rect is not None:
        rx0, ry0, rx1, ry1 = zero_depth_rect
        depth[ry0:ry1, rx0:rx1] = 0.0
    return CalibratedCameraObservation(
        camera_id=camera_id,
        observation_id=observation_id,
        rgb=rgb,
        depth_m=depth,
        intrinsics_matrix=intrinsics,
        camera_position_m=cam_pos,
        camera_quaternion_wxyz=cam_quat_wxyz,
        sensor_clock_id="sim_step",
        observation_ns=observation_ns,
        camera_convention="opengl",
        min_depth_m=0.05,
        max_depth_m=5.0,
        camera_role=camera_role,
    )


def _basket():
    cx, cy, half, wall, rim = 0.0, 0.26, 0.095, 0.015, 0.14
    col = (220, 220, 220)
    return [
        ((cx - half, cx - half + wall, cy - half, cy + half, 0.0, rim), col),
        ((cx + half - wall, cx + half, cy - half, cy + half, 0.0, rim), col),
        ((cx - half, cx + half, cy - half, cy - half + wall, 0.0, rim), col),
        ((cx - half, cx + half, cy + half - wall, cy + half, 0.0, rim), col),
    ]


def test_parse_single_object_instruction_and_panda_mask():
    assert parse_single_object_instruction("pick up the alphabet soup and place it in the basket") == (
        "alphabet soup",
        "basket",
    )
    assert parse_single_object_instruction("pick up the tomato sauce and place it in the basket") == (
        "tomato sauce",
        "basket",
    )
    assert parse_single_object_instruction("put the cream cheese in the bowl.") == ("cream cheese", "bowl")
    d = np.full((256, 256), 0.30, dtype=np.float64)
    d[10, 10] = 0.08
    m = panda_wrist_valid_mask(d, mask_bottom_rows=36, min_object_depth_m=0.105)
    assert not m[250, 100]
    assert not m[10, 10]
    assert m[100, 100]


def test_sira_adapter_continuation_refuses_occluded_and_dispatches_reobs():
    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    k_w = np.array([[90.0, 0.0, 64.0], [0.0, 90.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = (0.8966, 0.0, 0.65), (0.6182, 0.3432, 0.3432, 0.6182)
    obj1 = ((-0.08, -0.02, -0.18, -0.12, 0.0, 0.09), (30, 80, 200))
    obj2 = ((0.06, 0.12, -0.16, -0.10, 0.0, 0.08), (200, 140, 30))

    v_f0 = _render_view(
        camera_id="agentview",
        observation_id="f0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [obj1, obj2],
        observation_ns=100,
        camera_role="static",
    )
    v_w0 = _render_view(
        camera_id="robot0_eye_in_hand",
        observation_id="w0",
        cam_pos=(-0.05, -0.15, 0.42),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_w,
        boxes=_basket() + [obj1, obj2],
        observation_ns=100,
        camera_role="wrist",
    )
    pw = v_f0.depth_to_world()
    p1v, p1u = np.where((pw[..., 0] > -0.07) & (pw[..., 0] < -0.03) & (pw[..., 1] > -0.17) & (pw[..., 1] < -0.13) & (pw[..., 2] > 0.05))
    p2v, p2u = np.where((pw[..., 0] > 0.07) & (pw[..., 0] < 0.11) & (pw[..., 1] > -0.15) & (pw[..., 1] < -0.11) & (pw[..., 2] > 0.04))

    adapter = TransportEvidenceAdapter("sira-test", destination_region_id="basket", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=2)
    adapter.register_initial_scene(
        {"agentview": v_f0, "robot0_eye_in_hand": v_w0},
        region_camera_id="agentview",
        entity_bindings={
            "obj1": ("agentview", (int(np.median(p1u)), int(np.median(p1v)))),
            "obj2": ("agentview", (int(np.median(p2u)), int(np.median(p2v)))),
        },
    )

    # 1. After obj1 is placed inside basket, continuation verifies obj2 + fresh free drop clearance!
    obj1_in = ((-0.055, -0.005, 0.22, 0.27, 0.0, 0.09), (30, 80, 200))
    v_f1 = _render_view(
        camera_id="agentview",
        observation_id="f1",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [obj1_in, obj2],
        observation_ns=200,
        camera_role="static",
    )
    v_w1 = _render_view(
        camera_id="robot0_eye_in_hand",
        observation_id="w1",
        cam_pos=(0.0, 0.26, 0.40),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_w,
        boxes=_basket() + [obj1_in, obj2],
        observation_ns=200,
        camera_role="wrist",
    )
    r1 = adapter.ingest_observations({"agentview": v_f1, "robot0_eye_in_hand": v_w1}, reference_pose_xyz_m=(0.0, 0.26, 0.30))

    rel = adapter.verify_release_outcome("obj1", cursor=r1, decision_ns=210, decision_clock_id="sim_step", maximum_age_ns=50)
    assert rel.confirmed_placed, rel

    cont = adapter.query_verified_continuation(["obj1"], cursor=r1, decision_ns=210, decision_clock_id="sim_step", maximum_age_ns=50)
    assert cont.ok and cont.decision == "yes"
    payload = cont.to_mcp_targets_payload()
    assert payload["ok"] is True
    assert [s["label"] for s in payload["sources"]] == ["obj2"]
    assert payload["destination"] is not None

    # 2. Occluded destination (zero depth over basket) -> refuses continuation with ok=False!
    v_f_occ = _render_view(
        camera_id="agentview",
        observation_id="f2_occ",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [obj1_in, obj2],
        observation_ns=300,
        camera_role="static",
        zero_depth_rect=(0, 0, 128, 128),
    )
    v_w_occ = _render_view(
        camera_id="robot0_eye_in_hand",
        observation_id="w2_occ",
        cam_pos=(0.0, 0.26, 0.40),
        cam_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        intrinsics=k_w,
        boxes=_basket() + [obj1_in, obj2],
        observation_ns=300,
        camera_role="wrist",
        zero_depth_rect=(0, 0, 128, 128),
    )
    r_occ = adapter.ingest_observations({"agentview": v_f_occ, "robot0_eye_in_hand": v_w_occ})
    cont_occ = adapter.query_verified_continuation(["obj1"], cursor=r_occ, decision_ns=310, decision_clock_id="sim_step", maximum_age_ns=50)
    assert not cont_occ.ok and cont_occ.decision == "unknown"
    assert cont_occ.to_mcp_targets_payload() == {"ok": False}

    # 3. 3D grasp refinement via EvidenceScene certifies safe table-cleared grasp geometry on r1!
    grasp2 = adapter.refine_source_grasp("obj2", cursor=r1, decision_ns=210, decision_clock_id="sim_step", maximum_age_ns=50)
    assert grasp2.decision == "ready", grasp2
    assert grasp2.safe_top_reference_xyz_m is not None
    assert grasp2.table_clearance_m is not None and grasp2.table_clearance_m >= 0.018 - 1e-6

    # 4. v3.3 AffordanceAnalyzer via TransportEvidenceAdapter:
    #    - custom runtime object prior registration
    #    - prior-vs-geometry conflict interception
    #    - directional sub-region free-space query (back vs front relative to agentview)
    adapter.register_object_prior(
        {
            "spec_id": "custom_test_block",
            "aliases": ["obj2", "test block"],
            "geometry_archetype": "cuboid_box",
            "expected_height_range_m": [0.05, 0.11],
            "expected_footprint_range_m": [0.03, 0.09],
            "affordances": [
                {
                    "affordance_type": "grasp_body",
                    "target_part": "body",
                    "approach_mode": "top_down",
                }
            ],
        }
    )
    aff_ok = adapter.query_affordances("obj2", cursor=r1, decision_ns=210, decision_clock_id="sim_step", maximum_age_ns=50)
    assert aff_ok.decision == "ready", aff_ok
    assert aff_ok.prior_consistency.status == "consistent", aff_ok.prior_consistency
    assert aff_ok.best_proposal is not None and aff_ok.best_proposal.affordance_type == "grasp_body"

    # Mismatched tall-bottle prior on 8 cm block -> conflict abstention + reobservation hint!
    aff_conflict = adapter.query_affordances(
        "obj2",
        prior_label_or_spec_id="tall_bottle",
        cursor=r1,
        decision_ns=210,
        decision_clock_id="sim_step",
        maximum_age_ns=50,
    )
    assert aff_conflict.decision == "unknown", aff_conflict
    assert aff_conflict.prior_consistency.status == "conflict", aff_conflict.prior_consistency
    assert aff_conflict.reobservation_hint is not None

    back_clr = adapter.find_free_space_in_subregion(
        "back",
        observer_camera_id="agentview",
        cursor=r1,
        min_clearance_m=0.01,
        decision_ns=210,
        decision_clock_id="sim_step",
        maximum_age_ns=50,
    )
    front_clr = adapter.find_free_space_in_subregion(
        "front",
        observer_camera_id="agentview",
        cursor=r1,
        min_clearance_m=0.01,
        decision_ns=210,
        decision_clock_id="sim_step",
        maximum_age_ns=50,
    )
    assert back_clr.ok and front_clr.ok, (back_clr, front_clr)
    assert back_clr.point_xyz_m[0] < front_clr.point_xyz_m[0]

    # 5. Lightweight Route-B 2D->3D part projection + compensate_placement_target + conflict recovery!
    parts_3d = adapter.project_part_hints_to_3d(
        {"knob": (int(np.median(p2u)), int(np.median(p2v)))},
        cursor=r1,
        default_camera_id="agentview",
        patch_radius_px=2,
    )
    assert "knob" in parts_3d and len(parts_3d["knob"]) >= 3
    knob_res = adapter.query_affordances_with_conflict_recovery(
        "obj2",
        intent="turn",
        part_hints_2d={"knob": {"camera_id": "agentview", "point_uv": (int(np.median(p2u)), int(np.median(p2v)))}},
        cursor=r1,
        decision_ns=210,
        decision_clock_id="sim_step",
        maximum_age_ns=50,
    )
    assert knob_res.decision == "ready" and knob_res.best_proposal.affordance_type == "rotate_control", knob_res
    comp = compensate_placement_target((0.0, 0.25, 0.10), aff_ok.best_proposal)
    assert len(comp) == 3

    # Prior conflict on tall bottle -> SIRA conflict recovery discovers & rebinds the true 9cm soup can!
    tall_bottle = ((-0.08, -0.02, -0.18, -0.12, 0.0, 0.165), (190, 40, 40))
    soup_can = ((0.06, 0.12, -0.16, -0.10, 0.0, 0.090), (40, 100, 200))
    v_cf = _render_view(
        camera_id="agentview",
        observation_id="cf0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [tall_bottle, soup_can],
        observation_ns=400,
        camera_role="static",
    )
    pw_cf = v_cf.depth_to_world()
    bv, bu = np.where((pw_cf[..., 0] > -0.07) & (pw_cf[..., 0] < -0.03) & (pw_cf[..., 1] > -0.17) & (pw_cf[..., 1] < -0.13) & (pw_cf[..., 2] > 0.11))
    cf_adapter = TransportEvidenceAdapter("sira-conflict", destination_region_id="basket", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=2)
    r_cf = cf_adapter.register_initial_scene(
        {"agentview": v_cf},
        region_camera_id="agentview",
        entity_bindings={"alphabet soup": ("agentview", (int(np.median(bu)), int(np.median(bv))))},
    )
    recov = cf_adapter.query_affordances_with_conflict_recovery(
        "alphabet soup",
        allow_unique_physical_fallback=True,
        cursor=r_cf,
        decision_ns=410,
        decision_clock_id="sim_step",
        maximum_age_ns=50,
    )
    assert recov.decision == "ready", recov
    assert recov.metrics.get("recovered_from_prior_conflict") is True
    assert recov.best_proposal is not None and recov.best_proposal.grasp_xyz_m[0] > 0.04  # Rebound to the true soup can!


def test_sira_affordance_primitives_pick_prismatic_and_knob():
    """Unit test SIRA's execute_affordance_pick_and_place, execute_prismatic_push_or_pull, and execute_rotary_knob_turn."""
    from sira.affordance_primitives import (
        execute_affordance_pick_and_place,
        execute_prismatic_push_or_pull,
        execute_rotary_knob_turn,
    )

    class _MockHost:
        def __init__(self):
            self.xyz = [0.0, 0.0, 0.30]
            self.w = 0.06
            self.moves = []

        def state(self):
            return {"xyz": list(self.xyz), "width": self.w}

        def move(self, xyz, grip):
            self.xyz = [float(v) for v in xyz]
            self.moves.append((list(self.xyz), grip))
            return {"ok": True}

        def grip(self, val):
            self.w = 0.08 if val < 0 else 0.04
            return {"width": self.w}

    k_fix = np.array([[155.0, 0.0, 64.0], [0.0, 155.0, 64.0], [0.0, 0.0, 1.0]])
    fix_pos, fix_q = (0.8966, 0.0, 0.65), (0.6182, 0.3432, 0.3432, 0.6182)
    can = ((0.08, 0.14, 0.02, 0.08, 0.0, 0.09), (40, 100, 200))
    drawer_open = ((-0.25, 0.07, -0.25, -0.08, 0.0, 0.10), (140, 110, 80))
    drawer_closed = ((-0.25, -0.05, -0.25, -0.08, 0.0, 0.10), (140, 110, 80))

    v0 = _render_view(
        camera_id="agentview",
        observation_id="p0",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [can, drawer_open],
        observation_ns=100,
    )
    v1_closed = _render_view(
        camera_id="agentview",
        observation_id="p1",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [can, drawer_closed],
        observation_ns=200,
    )
    pw0 = v0.depth_to_world()
    cv, cu = np.where((pw0[..., 0] > 0.09) & (pw0[..., 0] < 0.13) & (pw0[..., 1] > 0.03) & (pw0[..., 1] < 0.07) & (pw0[..., 2] > 0.05))
    dv, du = np.where((pw0[..., 0] > 0.062) & (pw0[..., 0] < 0.078) & (pw0[..., 1] > -0.22) & (pw0[..., 1] < -0.11) & (pw0[..., 2] > 0.03) & (pw0[..., 2] < 0.08))
    uv_can = (int(np.median(cu)), int(np.median(cv)))
    uv_drawer = (int(np.median(du)), int(np.median(dv)))

    adapter = TransportEvidenceAdapter("prim-test", destination_region_id="basket", workspace_bounds_xy_m=(-0.35, 0.35, -0.45, 0.45), patch_radius=2)
    r0 = adapter.register_initial_scene(
        {"agentview": v0},
        region_camera_id="agentview",
        entity_bindings={"tomato sauce": ("agentview", uv_can)},
    )
    assert adapter.register_prismatic_fixture("drawer", camera_id="agentview", front_face_pixel_uv=uv_drawer, pull_normal_xy=(1.0, 0.0), baseline_state="open", cursor=r0)

    host = _MockHost()
    pick_out = execute_affordance_pick_and_place(
        host, adapter, lambda _: {"agentview": v0}, entity_id="tomato sauce", cursor=r0
    )
    assert pick_out.ok and pick_out.affordance_type == "grasp_body", pick_out

    push_out = execute_prismatic_push_or_pull(
        host, adapter, lambda _: {"agentview": v1_closed}, fixture_id="drawer", target_state="closed", cursor=r0
    )
    assert push_out.ok and push_out.post_verdict.decision == "closed", push_out

    v2_post = _render_view(
        camera_id="agentview",
        observation_id="p2",
        cam_pos=fix_pos,
        cam_quat_wxyz=fix_q,
        intrinsics=k_fix,
        boxes=_basket() + [can, drawer_closed],
        observation_ns=300,
    )
    knob_out = execute_rotary_knob_turn(
        host,
        adapter,
        lambda _: {"agentview": v2_post},
        entity_id="tomato sauce",
        part_hints_2d={"knob": {"camera_id": "agentview", "point_uv": uv_can}},
        cursor=r0,
    )
    assert knob_out.ok and knob_out.affordance_type == "rotate_control", knob_out


def test_reactive_pick_and_place_recovers_from_midflight_snatch_and_moving_destination():
    """End-to-end SIRA + EvidenceScene v3.4 reactive pick-and-place under human snatch, hand intrusion, and moving target."""
    from sira.affordance_primitives import execute_reactive_pick_and_place

    k_top = np.array([[180.0, 0.0, 64.0], [0.0, 180.0, 64.0], [0.0, 0.0, 1.0]])
    cam_pos, cam_q = (0.0, 0.0, 0.72), (1.0, 0.0, 0.0, 0.0)

    def _box_at(cx: float, cy: float, half_w: float, h: float, color: tuple[int, int, int]):
        return ((cx - half_w, cx + half_w, cy - half_w, cy + half_w, 0.0, h), color)

    # Scenario 1: Mid-flight human snatch + temporary hand hovering + relocation to new table spot!
    can_start = _box_at(-0.10, -0.06, 0.032, 0.09, (215, 45, 45))
    can_reloc = _box_at(-0.12, 0.12, 0.032, 0.09, (215, 45, 45))
    plate_pos = (0.12, 0.06, 0.025)
    plate_box = _box_at(plate_pos[0], plate_pos[1], 0.065, 0.025, (45, 80, 210))
    human_hand = ((-0.17, -0.02, 0.06, 0.18, 0.15, 0.25), (220, 175, 145))

    v0 = _render_view(
        camera_id="top",
        observation_id="rx_0",
        cam_pos=cam_pos,
        cam_quat_wxyz=cam_q,
        intrinsics=k_top,
        boxes=[can_start, plate_box],
        observation_ns=100,
    )
    u_c, v_c, _ = v0.project_world_to_pixel((-0.10, -0.06, 0.09))
    u_p, v_p, _ = v0.project_world_to_pixel((plate_pos[0], plate_pos[1], 0.025))

    adapter = TransportEvidenceAdapter("reactive-snatch", destination_region_id="plate", workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), patch_radius=2)
    r0 = adapter.register_initial_scene(
        {"top": v0},
        region_camera_id="top",
        entity_bindings={
            "tomato sauce": ("top", (int(round(u_c)), int(round(v_c)))),
            "blue plate": ("top", (int(round(u_p)), int(round(v_p)))),
        },
    )

    class _SnatchHost:
        def __init__(self):
            self.xyz = [0.0, 0.0, 0.30]
            self.w = 0.08
            self.snatched = False
            self.held_now = False
            self.snatch_trigger_moves = 0
            self.obs_tick = 1
            self.hand_frames_left = 0

        def state(self):
            return {"xyz": list(self.xyz), "width": self.w}

        def move(self, xyz, grip):
            self.xyz = [float(v) for v in xyz]
            if self.held_now and grip == 1 and not self.snatched:
                self.snatch_trigger_moves += 1
                # On the 3rd transport move, simulate a human snatching the can out of the moving gripper!
                if self.snatch_trigger_moves >= 3:
                    self.snatched = True
                    self.held_now = False
                    self.w = 0.0004
                    self.hand_frames_left = 2  # Human hand hovers briefly for 2 frames!
            return {"ok": True}

        def grip(self, val):
            if val < 0:
                self.w = 0.08
                self.held_now = False
            else:
                # Only succeeds if gripper is near the can's CURRENT true position!
                true_xy = (-0.12, 0.12) if self.snatched else (-0.10, -0.06)
                if float(np.hypot(self.xyz[0] - true_xy[0], self.xyz[1] - true_xy[1])) < 0.045:
                    self.w = 0.045
                    self.held_now = True
                else:
                    self.w = 0.0005
                    self.held_now = False
            return {"width": self.w}

        def observe(self, tag: str):
            self.obs_tick += 1
            boxes = [plate_box]
            if not self.held_now:
                boxes.append(can_reloc if self.snatched else can_start)
            if self.hand_frames_left > 0:
                self.hand_frames_left -= 1
                boxes.append(human_hand)
            return {
                "top": _render_view(
                    camera_id="top",
                    observation_id=f"{tag}_{self.obs_tick}",
                    cam_pos=cam_pos,
                    cam_quat_wxyz=cam_q,
                    intrinsics=k_top,
                    boxes=boxes,
                    observation_ns=100 + self.obs_tick * 50,
                )
            }

    host1 = _SnatchHost()
    res1 = execute_reactive_pick_and_place(
        host1,
        adapter,
        host1.observe,
        entity_id="tomato sauce",
        target_xyz_m=plate_pos,
        destination_entity_id="blue plate",
        max_recoveries=2,
        cursor=r0,
    )
    assert res1.ok is True, res1
    assert res1.details["snatch_recoveries"] == 1, res1.details
    assert res1.details["intruder_pauses"] >= 1, res1.details
    assert abs(res1.details["final_drop_xyz_m"][0] - plate_pos[0]) < 0.025

    # Scenario 2: Destination plate slides 12cm mid-flight -> SIRA live-servos drop XY to new plate pose!
    plate_new_xy = (0.12, -0.08)
    plate_moved_box = _box_at(plate_new_xy[0], plate_new_xy[1], 0.065, 0.025, (45, 80, 210))

    adapter2 = TransportEvidenceAdapter("reactive-moving-dest", destination_region_id="plate", workspace_bounds_xy_m=(-0.35, 0.35, -0.35, 0.35), patch_radius=2)
    r0_2 = adapter2.register_initial_scene(
        {"top": v0},
        region_camera_id="top",
        entity_bindings={
            "tomato sauce": ("top", (int(round(u_c)), int(round(v_c)))),
            "blue plate": ("top", (int(round(u_p)), int(round(v_p)))),
        },
    )

    class _MovingDestHost:
        def __init__(self):
            self.xyz = [0.0, 0.0, 0.30]
            self.w = 0.08
            self.held_now = False
            self.plate_moved = False
            self.obs_tick = 1

        def state(self):
            return {"xyz": list(self.xyz), "width": self.w}

        def move(self, xyz, grip):
            self.xyz = [float(v) for v in xyz]
            if self.held_now and grip == 1 and self.xyz[2] > 0.16:
                self.plate_moved = True
            return {"ok": True}

        def grip(self, val):
            self.w = 0.08 if val < 0 else 0.045
            self.held_now = val > 0
            return {"width": self.w}

        def observe(self, tag: str):
            self.obs_tick += 1
            boxes = [plate_moved_box if self.plate_moved else plate_box]
            if not self.held_now:
                boxes.append(can_start)
            return {
                "top": _render_view(
                    camera_id="top",
                    observation_id=f"{tag}_{self.obs_tick}",
                    cam_pos=cam_pos,
                    cam_quat_wxyz=cam_q,
                    intrinsics=k_top,
                    boxes=boxes,
                    observation_ns=100 + self.obs_tick * 50,
                )
            }

    host2 = _MovingDestHost()
    res2 = execute_reactive_pick_and_place(
        host2,
        adapter2,
        host2.observe,
        entity_id="tomato sauce",
        target_xyz_m=plate_pos,
        destination_entity_id="blue plate",
        cursor=r0_2,
    )
    assert res2.ok is True, res2
    assert res2.details["dest_updates"] >= 1, res2.details
    assert abs(res2.details["final_drop_xyz_m"][0] - plate_new_xy[0]) < 0.025, res2.details
    assert abs(res2.details["final_drop_xyz_m"][1] - plate_new_xy[1]) < 0.025, res2.details
