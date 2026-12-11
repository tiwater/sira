"""Tests for SIRA unified product core:
- `FailedHotspotRegistry` + `EpisodeBlackboard` (`src/sira/episode_state.py`)
- `SiraEvidenceSceneBridge` (`src/sira/evidencescene_bridge.py`) live on EvidenceScene 4.0+
- `SiraAgentEngine.run_online_episode` & `execute_compiled_policy` (`src/sira/online_controller.py`)

Covers happy paths AND failure, broken-session fallback, AST rejection,
unknown-outcome reconciliation, subgoal gate blocking, blank-wall VO abstention,
and `exclude_mask` swept-clearance collision priority.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sira.agent_engine import SiraAgentEngine
from sira.episode_state import EpisodeBlackboard, FailedHotspotRegistry
from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from sira.mcp_protocol import McpServer, McpToolSpec
from sira.online_controller import OnlineEpisodeConfig, TurnObservation


def _build_synthetic_rgbd_frame(
    *,
    camera_id: str = "cam_head",
    width: int = 240,
    height: int = 180,
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 0.85),
    cam_yaw_deg: float = 0.0,
    box_center: tuple[float, float, float] | None = (0.55, 0.0, 0.06),
    box_half_ext: tuple[float, float, float] = (0.06, 0.06, 0.06),
    extra_boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]], ...] = (),
    textured: bool = True,
    exclude_mask: np.ndarray | None = None,
) -> CalibratedRGBDFrame:
    """Render a calibrated tabletop + optional box RGB-D frame in world frame (+Z up)."""
    fx = fy = 220.0
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Rigidly mounted camera: moves with base translation & yaw
    yaw = math.radians(cam_yaw_deg)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    o = np.asarray(cam_pos, dtype=np.float64)
    z_cam = np.array([0.55 * cyw, 0.55 * syw, -0.80], dtype=np.float64)
    z_cam /= np.linalg.norm(z_cam)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_cam
    T[:3, 1] = y_cam
    T[:3, 2] = z_cam
    T[:3, 3] = o

    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    dirs_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    dirs_w = np.einsum("ij,hwj->hwi", T[:3, :3], dirs_cam)

    # Intersect z = 0 table plane
    t_plane = np.where(dirs_w[..., 2] < -1e-4, -o[2] / np.minimum(dirs_w[..., 2], -1e-4), 3.0)
    t_plane = np.clip(t_plane, 0.15, 3.0)
    pts_w = o[None, None, :] + t_plane[..., None] * dirs_w

    # Ray-AABB intersection for optional box + extra boxes
    t_hit = t_plane.copy()
    box_color_mask: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    all_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]] = []
    if box_center is not None:
        all_boxes.append((box_center, box_half_ext, (210, 55, 45)))
    all_boxes.extend(extra_boxes)
    for bc_raw, bh_raw, col in all_boxes:
        bc = np.asarray(bc_raw, dtype=np.float64)
        bh = np.asarray(bh_raw, dtype=np.float64)
        bmin, bmax = bc - bh, bc + bh
        inv_d = np.where(np.abs(dirs_w) > 1e-8, 1.0 / np.where(np.abs(dirs_w) > 1e-8, dirs_w, 1e-8), 1e9)
        t1 = (bmin[None, None, :] - o[None, None, :]) * inv_d
        t2 = (bmax[None, None, :] - o[None, None, :]) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=-1)
        tmax = np.min(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < t_hit)
        t_hit = np.where(hit, tmin, t_hit)
        box_color_mask.append((hit, col))

    # Convert ray t to camera optical Z depth (dirs_cam[..., 2] == 1)
    depth_m = t_hit.astype(np.float64)
    pts_hit = o[None, None, :] + t_hit[..., None] * dirs_w

    if textured:
        # Rich deterministic spatial checkerboard + sinusoidal texture for VO observability
        chk = (((np.floor(pts_hit[..., 0] * 18.0) + np.floor(pts_hit[..., 1] * 18.0)) % 2) * 70.0)
        wave = 40.0 * np.sin(pts_hit[..., 0] * 42.0) * np.cos(pts_hit[..., 1] * 37.0)
        r = np.clip(115 + chk + wave, 10, 245)
        g = np.clip(110 + chk - 0.5 * wave, 10, 245)
        b = np.clip(120 + 0.7 * chk + 0.8 * wave, 10, 245)
        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        for hit_mask, col in box_color_mask:
            rgb[hit_mask] = np.array(col, dtype=np.uint8)
    else:
        rgb = np.full((height, width, 3), 180, dtype=np.uint8)

    return CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_m,
        intrinsics_3x3=K,
        world_from_camera_4x4=T,
        exclude_mask=exclude_mask,
    )


def test_failed_hotspot_registry_and_blackboard_roundtrip() -> None:
    reg = FailedHotspotRegistry(cluster_radius_m=0.04, max_entries=8)
    reg.record_failure(effector_id="left", action="grasp_object", xyz_m=[0.10, 0.20, 0.80], reason="slip", turn=1)
    reg.record_failure(
        effector_id="left",
        action="grasp_object",
        xyz_m=[0.11, 0.21, 0.80],
        reason="empty_jaw",
        turn=2,
        detail={"grip_guard": "thin_object"},
    )
    items = reg.export()
    assert len(items) == 1
    assert items[0]["fail_count"] == 2
    assert items[0]["last_turn"] == 2
    assert items[0]["detail"]["grip_guard"] == "thin_object"
    assert reg.is_near_hotspot(xyz_m=[0.105, 0.205, 0.80], effector_id="left") is not None

    bb = EpisodeBlackboard()
    assert "failed_hotspots" not in bb.prompt_view()
    bb.advance_turn(3)
    bb.record_failed_hotspot(effector_id="right", action="place_at", xyz_m=[0.3, -0.1, 0.78], reason="dropped")
    pv = bb.prompt_view()
    assert len(pv["failed_hotspots"]) == 1
    restored = EpisodeBlackboard.from_dict(bb.to_dict())
    assert len(restored.hotspots.export()) == 1
    assert restored.clear_failed_hotspot(effector_id="right", xy_m=[0.31, -0.10]) == 1
    assert "failed_hotspots" not in restored.prompt_view()



def _assert_honest_affordance(aff: dict[str, Any], *, expect_members: bool = True) -> None:
    """Assert the affordance plumbing and an HONEST verdict rather than a fixed `ready`.

    Certification is perception-dependent since the EvidenceScene wording change (4d1ae28e / 2a68cf69): a candidate
    may claim `ready` only when every surface whose exclusion is needed is inside the bound contact envelope AND
    attributable to the target from evidence at the bound cursor. On fixtures where that evidence is absent the
    honest verdict is `unknown` (or `blocked` on a measured sweep), and it must carry a machine-readable reason.
    """
    status = aff.get("status") or aff.get("decision")
    assert status in ("ready", "unknown", "blocked"), aff
    if status != "ready":
        assert str(aff.get("reason") or "").strip(), f"a non-ready verdict must carry a machine-readable reason: {aff}"
    if expect_members:
        assert aff.get("candidates") or aff.get("proposals"), aff


def test_sira_evidencescene_bridge_v4_pillars_and_safety_invariants() -> None:
    bridge = SiraEvidenceSceneBridge(scene_id="unified_test", frame_id="world")
    assert bridge.available is True
    assert bridge.capabilities()["pillars"]

    # Turn 1: ingest tabletop + box atomically with 4D tracking (single revision + 1, zero static false intruder!)
    # Phase 2 dfc476a0 oblique scanline bridging keeps the 12 cm box a single entity at default 8 mm voxel!
    f1 = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.06))
    r1 = bridge.ingest_bundle(
        [f1],
        turn=1,
        stride=1,
        plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
        effector_poses_world={"arm_0": [0.20, 0.0, 0.35]},
        run_tracking=True,
    )
    assert r1["status"] == "ok"
    assert r1["cursor"] is not None
    assert r1["cursor"]["scene_id"] == "unified_test"
    assert r1["cursor"]["revision"] == 1
    assert r1["cursor"] == r1["ingest_cursor"]
    assert r1["support_plane_z_m"] == pytest.approx(0.0, abs=1e-4)
    assert r1["reference_poses_xyz_m"]["arm_0"] == pytest.approx([0.20, 0.0, 0.35], abs=1e-4)
    assert r1["intruder_detected"] is False
    assert r1["entity_count"] == 1
    assert isinstance(r1.get("ingest_timing_ms"), dict) and r1["ingest_timing_ms"]
    assert bridge.scene_id == "unified_test"
    assert bridge.scene_id == bridge.runtime.store.snapshot().cursor.scene_id
    assert bridge.evaluator.scene_id == "unified_test"
    ents = bridge.get_entity_summary()
    assert len(ents) == 1

    # Public View-plane metadata (zero private _resolve_record needed!)
    vmeta = bridge.views_metadata(turn=1)
    assert vmeta["camera_ids"] == ["cam_head"]
    assert vmeta["reference_poses_xyz_m"]["arm_0"] == pytest.approx([0.20, 0.0, 0.35], abs=1e-4)

    # Pillar 5 single-source truth: bind_entity atomically promotes obj_0 -> red_box,
    # and query_entity_affordances + register_region + find_free_space work with zero double-ingest!
    proj = bridge.project_preview_points("cam_head", {"box_top": [0.55, 0.0, 0.12]})
    assert proj is not None and proj["points"]["box_top"]["pixel_uv"] is not None
    u_px, v_px = [int(round(c)) for c in proj["points"]["box_top"]["pixel_uv"]]
    bound = bridge.bind_entity("red_box", "cam_head", (u_px, v_px))
    assert bound["status"] == "ok" and bound["decision"] == "bound", bound
    # 12 cm box exceeds explicit 8 cm jaw -> insufficient_grasp_geometry (ungraspable_exceeds_jaw_width=True);
    # with 16 cm jaw -> ready with best_proposal!
    aff_narrow = bridge.query_entity_affordances("red_box", intent="grasp", max_jaw_width_m=0.08)
    assert aff_narrow.get("decision") == "insufficient_grasp_geometry", aff_narrow
    assert aff_narrow.get("ungraspable_exceeds_jaw_width") is True, aff_narrow
    aff = bridge.query_entity_affordances("red_box", intent="grasp", max_jaw_width_m=0.16)
    # Certification is perception-dependent; the plumbing must still produce candidates (see the helper).
    _assert_honest_affordance(aff)
    _members = aff.get("candidates") or aff.get("proposals") or ()
    assert _members and _members[0].get("grasp_xyz_m") is not None, aff

    reg_out = bridge.register_region(
        {
            "region_id": "table_zone",
            "mode": "support_surface",
            "support_plane_z_m": 0.0,
            "floor_z_m": 0.0,
            "rim_z_m": 0.0,
            "outer_bounds_xy_m": [0.30, 0.80, -0.25, 0.25],
            "interior_bounds_xy_m": [0.35, 0.75, -0.20, 0.20],
            "center_xy_m": [0.55, 0.0],
        }
    )
    assert reg_out["status"] == "ok" and reg_out["decision"] == "registered"
    free_out = bridge.find_free_space("table_zone", require_post_baseline=False)
    assert free_out.get("cursor") is not None
    cont_out = bridge.verify_containment("red_box", region_id="table_zone", require_post_baseline=False)
    assert cont_out.get("cursor") is not None

    # Pillar 2: swept clearance hitting the box MUST report blocked even when waypoints[0] is in exclude_mask
    excl = np.zeros((180, 240), dtype=bool)
    excl[:50, :50] = True
    f1_masked = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.06), exclude_mask=excl)
    bridge.ingest_bundle([f1_masked], turn=2, stride=1, run_tracking=False)
    ver_blk = bridge.check_swept_clearance(
        [[0.20, -0.25, 0.35], [0.55, 0.0, 0.06]],
        tool_radius_m=0.03,
        tool_length_m=0.05,
        unknown_policy="conservative",
    )
    assert ver_blk["decision"] == "blocked"
    assert ver_blk["first_blocking_xyz_m"] is not None

    # Pillar 3: precision feature query returns structured bimodal + cursor
    pf = bridge.query_precision_feature(roi_center_xyz_m=[0.55, 0.0, 0.06], radius_m=0.09)
    assert pf["status"] == "ok"
    assert pf["cursor"] is not None

    # Turn 3: move box -> Pillar 1 structured delta detects change
    f3 = _build_synthetic_rgbd_frame(box_center=(0.64, 0.09, 0.06))
    bridge.ingest_bundle([f3], turn=3, stride=1, run_tracking=True)
    delta = bridge.compute_scene_delta(before_turn=1, after_turn=3)
    assert delta["status"] == "ok"
    assert len(delta["changed_entity_ids"]) >= 1

    # Pillar 4: textured mobile-base motion (both WITH and WITHOUT commanded prior!)
    # MUST be admitted with rank=6 and recover the true displacement, while blank-wall MUST abstain!
    assert bridge.scene_id == bridge.runtime.store.snapshot().cursor.scene_id
    f_moved_true = _build_synthetic_rgbd_frame(cam_pos=(0.06, 0.01, 0.85), box_center=(0.64, 0.09, 0.06), textured=True)
    f_moved_base = CalibratedRGBDFrame(
        camera_id=f_moved_true.camera_id,
        rgb_u8=f_moved_true.rgb_u8,
        depth_m=f_moved_true.depth_m,
        intrinsics_3x3=f_moved_true.intrinsics_3x3,
        world_from_camera_4x4=f3.world_from_camera_4x4,
    )
    vo_ok = bridge.align_vo_frame(f_moved_base, commanded_delta_xy_yaw_deg=[0.05, 0.0, 0.0])
    assert vo_ok["valid"] is True and vo_ok["status"] == "admitted", vo_ok
    assert vo_ok["observability_status"] == "sufficient"
    assert vo_ok["observability_rank"] == 6
    assert abs(vo_ok["forward_m"] - 0.06) < 0.015, vo_ok
    assert abs(vo_ok["left_m"] - 0.01) < 0.015, vo_ok

    # Without commanded prior, pose_source must coerce from 'calibrated_known' -> 'unknown' so VO still runs!
    vo_no_prior = bridge.align_vo_frame(f_moved_base)
    assert vo_no_prior["valid"] is True and vo_no_prior["status"] == "admitted", vo_no_prior
    assert vo_no_prior["observability_rank"] == 6

    # verify_contact MUST work on BOTH current cursor (turn 3) AND retained historical cursor (turn 1)
    # without raising RevisionConflict!
    vc_now = bridge.verify_contact(
        {
            "action": "touch",
            "contact_point_xyz_m": [0.64, 0.09, 0.12],
            "contact_detected": True,
            "observation_ns": 123456789,
            "clock_id": "host_monotonic",
        },
        expected_cursor=bridge.cursor_for_turn(3),
    )
    assert isinstance(vc_now, dict) and vc_now.get("cursor") is not None
    assert vc_now["cursor"]["revision"] == bridge.cursor_for_turn(3)["revision"]

    vc_hist = bridge.verify_contact(
        {
            "action": "touch",
            "contact_point_xyz_m": [0.55, 0.0, 0.12],
            "contact_detected": True,
            "observation_ns": 123456700,
            "clock_id": "host_monotonic",
        },
        expected_cursor=bridge.cursor_for_turn(1),
    )
    assert isinstance(vc_hist, dict) and vc_hist.get("cursor") is not None
    assert vc_hist["cursor"]["revision"] == bridge.cursor_for_turn(1)["revision"]

    # Real dynamic intruder detection: static turn 1 -> intruder_detected=False;
    # genuinely new foreign obstacle appearing beside tracked entity -> intruder_detected=True!
    from evidencescene.volumetric import EntityMaskHint2D

    intr_bridge = SiraEvidenceSceneBridge(scene_id="intruder_test", frame_id="world", clock_id="sim")
    f_clean = _build_synthetic_rgbd_frame(box_center=(0.55, -0.08, 0.04), box_half_ext=(0.035, 0.035, 0.04))
    mug_mask = (f_clean.rgb_u8[:, :, 0] > 180) & (f_clean.rgb_u8[:, :, 1] < 80)
    r_clean = intr_bridge.ingest_bundle(
        [f_clean],
        turn=1,
        observation_ns=100_000_000,
        stride=1,
        mask_hints=[EntityMaskHint2D("cam_head", mug_mask, hint_id="h0", source_id="test", entity_id_hint="red_box")],
        run_tracking=True,
        detect_intruders=True,
    )
    assert r_clean["cursor"]["revision"] == 1
    assert r_clean["intruder_detected"] is False, r_clean

    f_with_intruder = _build_synthetic_rgbd_frame(
        box_center=(0.55, -0.08, 0.04),
        box_half_ext=(0.035, 0.035, 0.04),
        extra_boxes=(((0.55, 0.04, 0.09), (0.04, 0.04, 0.05), (210, 175, 145)),),
    )
    r_intr = intr_bridge.ingest_bundle(
        [f_with_intruder],
        turn=2,
        observation_ns=133_000_000,
        stride=1,
        mask_hints=[EntityMaskHint2D("cam_head", mug_mask, hint_id="h1", source_id="test", entity_id_hint="red_box")],
        run_tracking=True,
        detect_intruders=True,
    )
    assert r_intr["status"] == "ok"
    assert r_intr["cursor"]["revision"] == 2
    assert r_intr["intruder_detected"] is True, r_intr
    assert r_intr["intruder_count"] >= 1, r_intr
    assert any(ev["kind"] == "intruder_interference" for ev in r_intr["tracking_events"]), r_intr

    f_blank = _build_synthetic_rgbd_frame(cam_pos=(0.03, 0.0, 0.85), box_center=None, textured=False)
    vo_blank = bridge.align_vo_frame(f_blank, commanded_delta_xy_yaw_deg=[0.03, 0.0, 0.0])
    assert vo_blank["valid"] is False
    assert vo_blank["status"] == "abstained"

    # Base epoch bump resets held bindings & cursors cleanly
    bridge.mark_effector_held("arm_0", near_xyz_m=[0.64, 0.09, 0.06], max_radius_m=0.20)
    bridge.ingest_bundle([f3], turn=6, stride=1, base_motion_epoch=1, run_tracking=False)
    assert bridge.held_entities == {}
    assert bridge.cursor_for_turn(1) is None


def test_governed_proxy_enforces_v4_decision_blocks_and_scene_cursor(tmp_path: Path) -> None:
    from sira.mcp_protocol import McpClient
    from sira.sandbox import GovernedMcpProxy
    from sira.robo_std import mat3_to_quat as mat3_to_quat_xyzw, mat3_to_quat_wxyz, quat_to_mat3 as quat_xyzw_to_mat3
    from sira.spatial_contract import extract_entity_list

    # 1. Schema v2 entity_states_3d extraction
    ents = extract_entity_list({"entity_states_3d": {"obj_1": {"visibility": "visible"}}})
    assert len(ents) == 1 and ents[0]["entity_id"] == "obj_1"

    # 2. Pure-stdlib SO(3) math round-trip
    R = quat_xyzw_to_mat3([0.0, 0.0, math.sin(0.35), math.cos(0.35)])
    q_xyzw = mat3_to_quat_xyzw(R)
    q_wxyz = mat3_to_quat_wxyz(R)
    assert abs(q_wxyz[0] - q_xyzw[3]) < 1e-9

    # 3. GovernedMcpProxy catches ES v4 decision='blocked' + scene_cursor and blocks non-idempotent actuation
    srv = McpServer("v4-gate-host", "0.1.0")
    cur_v1 = {"scene_id": "sc_v4", "epoch": 1, "revision": 3}
    cur_v2 = {"scene_id": "sc_v4", "epoch": 1, "revision": 4}
    srv.register_tool(
        McpToolSpec(name="check_clearance", description="v4 clearance", input_schema={"type": "object", "properties": {}}, read_only=True, idempotent=True),
        lambda args: {"decision": "blocked", "scene_cursor": cur_v1, "reason": "measured_wall"},
    )
    srv.register_tool(
        McpToolSpec(name="reobserve_clear", description="v4 clear", input_schema={"type": "object", "properties": {}}, read_only=True, idempotent=True),
        lambda args: {"decision": "clear", "scene_cursor": cur_v2},
    )
    srv.register_tool(
        McpToolSpec(name="move_arm", description="actuate", input_schema={"type": "object", "properties": {}}, read_only=False, idempotent=False),
        lambda args: {"status": "ok"},
    )
    client = McpClient(transport="local", local_server=srv)
    _, list_resp, _ = client.rpc("tools/list", {})
    specs = list(list_resp["result"]["tools"])
    proxy = GovernedMcpProxy(client, specs, journal_path=tmp_path / "gate.sqlite3", run_tag="v4-gate")

    # Case A: acting right after decision='blocked' MUST flag acted_after_perception_block!
    proxy.check_clearance()
    assert proxy.last_spatial_cursor == cur_v1
    assert len(proxy.perception_blocks) == 1
    assert proxy.perception_blocks[0]["code"] == "decision_blocked"
    assert proxy._unresolved_perception_block is True
    proxy.move_arm()
    assert proxy.acted_after_perception_block is True

    # Case B: re-observing with decision='clear' clears the block so actuation stays clean!
    proxy2 = GovernedMcpProxy(client, specs, journal_path=tmp_path / "gate2.sqlite3", run_tag="v4-gate2")
    proxy2.check_clearance()
    assert proxy2._unresolved_perception_block is True
    proxy2.reobserve_clear()
    assert proxy2.last_spatial_cursor == cur_v2
    assert proxy2._unresolved_perception_block is False
    ok_act = proxy2.move_arm()
    assert ok_act["status"] == "ok"
    assert proxy2.acted_after_perception_block is False


def _make_mock_mcp_server() -> tuple[McpServer, dict[str, Any]]:
    state: dict[str, Any] = {
        "steps": 0,
        "unknown_pending": False,
        "reconciled": False,
        "finalized": False,
    }

    def get_robot_state(args: dict[str, Any]) -> dict[str, Any]:
        return {"status": "ok", "steps": state["steps"], "reconciled": state["reconciled"]}

    def act_unknown_once(args: dict[str, Any]) -> dict[str, Any]:
        state["steps"] += 10
        if not state["unknown_pending"] and not state["reconciled"]:
            state["unknown_pending"] = True
            return {"status": "unknown", "receipt": "unknown", "command_id": args.get("command_id", "cmd-1")}
        return {"status": "ok", "receipt": "confirmed", "command_id": args.get("command_id", "cmd-ok")}

    def query_command_status(args: dict[str, Any]) -> dict[str, Any]:
        state["unknown_pending"] = False
        state["reconciled"] = True
        return {"status": "ok", "command_status": "committed", "command_id": args.get("command_id", "cmd-1")}

    def reset_task(args: dict[str, Any]) -> dict[str, Any]:
        return {"status": "forbidden_dev_tool"}

    srv = McpServer("mock-sira-host", "0.1.0")
    srv.register_tool(
        McpToolSpec(
            name="get_robot_state",
            description="Read robot state",
            input_schema={"type": "object", "properties": {}},
            read_only=True,
            idempotent=True,
        ),
        get_robot_state,
    )
    srv.register_tool(
        McpToolSpec(
            name="act_unknown_once",
            description="Non-idempotent physical action",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}},
            read_only=False,
            idempotent=False,
            requires_reconciliation=True,
        ),
        act_unknown_once,
    )
    srv.register_tool(
        McpToolSpec(
            name="query_command_status",
            description="Reconcile unknown physical receipt",
            input_schema={"type": "object", "properties": {"command_id": {"type": "string"}}},
            read_only=True,
            idempotent=True,
        ),
        query_command_status,
    )
    srv.register_tool(
        McpToolSpec(
            name="reset_task",
            description="Dev-only reset",
            input_schema={"type": "object", "properties": {}},
            read_only=False,
            idempotent=False,
            destructive=True,
        ),
        reset_task,
    )
    return srv, state


def test_sira_agent_engine_online_episode_reconciliation_subgoal_gate_and_fallback(tmp_path: Path) -> None:
    srv, state = _make_mock_mcp_server()
    bb = EpisodeBlackboard()
    bb.declare_subgoal(subgoal_id="sg1", description="Place target on surface")

    calls: list[dict[str, Any]] = []

    def fake_llm(prompt: str, images: tuple[Path, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        idx = len(calls)
        calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        # Turn 1: AST violation attempting forbidden dev-only tool `reset_task` -> cleanly rejected
        if idx == 0:
            return {
                "raw_output": "```python\ndef run_policy(mcp, params):\n    mcp.reset_task()\n    return {'done': False}\n```",
                "session_id": "sid-1",
            }
        # Turn 2: persistent resume fails -> controller must fall back to full prompt with session_id=None
        if idx == 1:
            assert kwargs.get("session_id") == "sid-1"
            raise RuntimeError("simulated_broken_codex_thread")
        if idx == 2:
            assert kwargs.get("session_id") is None
            # Dispatch non-idempotent action returning unknown receipt and try to report done=True -> MUST BE BLOCKED!
            return {
                "raw_output": (
                    "```python\ndef run_policy(mcp, params):\n"
                    "    mcp.act_unknown_once(command_id='c1')\n"
                    "    params['state']['tried'] = True\n"
                    "    return {'done': True, 'summary': 'premature_done_with_unknown'}\n```"
                ),
                "session_id": "sid-2",
            }
        # Turn 3 (resumed sid-2): reconcile unknown receipt, STILL unverified subgoal -> MUST BE BLOCKED!
        if idx == 3:
            assert kwargs.get("session_id") == "sid-2"
            assert "reconciliation_required" in prompt
            return {
                "raw_output": (
                    "```python\ndef run_policy(mcp, params):\n"
                    "    mcp.query_command_status(command_id='c1')\n"
                    "    return {'done': True, 'summary': 'reconciled_but_unverified_subgoal'}\n```"
                ),
                "session_id": "sid-2",
            }
        # Turn 4: after external EvidenceScene cursor verifies sg1, done=True is allowed!
        return {
            "raw_output": (
                "```python\ndef run_policy(mcp, params):\n"
                "    mcp.get_robot_state()\n"
                "    return {'done': True, 'summary': 'verified_complete'}\n```"
            ),
            "session_id": "sid-2",
        }

    def observe(turn_idx: int, blackboard: EpisodeBlackboard, turns_dir: Path) -> TurnObservation:
        if turn_idx == 4:
            blackboard.verify_subgoal(
                subgoal_id="sg1",
                proof_cursor={"epoch": 0, "revision": 4},
                proof_verdict="verified",
                proof_summary="confirmed",
            )
        return TurnObservation(
            robot_state={"steps": state["steps"]},
            scene_cursor={"epoch": 0, "revision": turn_idx},
            step_count=state["steps"],
        )

    def finalize(client: Any, specs: Any, journal: Path, blackboard: EpisodeBlackboard) -> dict[str, Any]:
        state["finalized"] = True
        return {"finalized": True, "journal_exists": journal.is_file()}

    summary = SiraAgentEngine.run_online_episode(
        instruction="Complete the verified placement.",
        out_dir=tmp_path / "ep_unified",
        observe_turn=observe,
        server=srv,
        blackboard=bb,
        config=OnlineEpisodeConfig(max_turns=6, persistent_session=True, retry_backoff_s=0.0),
        on_finalize=finalize,
        llm_fn=fake_llm,
    )

    assert summary["engine"] == "SiraAgentEngine.run_online_episode"
    assert summary["actor_done"] is True
    assert summary["turns_executed"] == 4
    assert summary["pending_unknown_events"] == 1
    assert summary["session_resumed_turns"] == 2  # turns 3 and 4 resumed sid-2
    assert summary["turns"][0]["ast_compliant"] is False
    assert "ast_rejected" in str(summary["turns"][0]["error"])
    assert summary["turns"][1]["done_allowed"] is False
    assert "unreconciled_unknown" in str(summary["turns"][1]["governance_note"])
    assert summary["turns"][2]["done_allowed"] is False
    assert "unverified_declared_subgoals" in str(summary["turns"][2]["governance_note"])
    assert summary["turns"][3]["done_allowed"] is True
    assert state["finalized"] is True
    assert (tmp_path / "ep_unified" / "intents.sqlite3").is_file()
    assert (tmp_path / "ep_unified" / "episode_summary.json").is_file()
    assert summary["blackboard_final"]["vars"]["tried"] is True


def test_sira_agent_engine_execute_compiled_policy_ast_and_journal(tmp_path: Path) -> None:
    srv, _ = _make_mock_mcp_server()
    bad = SiraAgentEngine.execute_compiled_policy(
        source="import os\ndef run_policy(mcp, params):\n    return {'ok': True}\n",
        journal_path=tmp_path / "j1.sqlite3",
        server=srv,
    )
    assert bad["ast_compliant"] is False

    good = SiraAgentEngine.execute_compiled_policy(
        source="def run_policy(mcp, params):\n    st = mcp.get_robot_state()\n    return {'steps': st['steps']}\n",
        journal_path=tmp_path / "j2.sqlite3",
        server=srv,
        params={"mode": "compiled"},
    )
    assert good["ast_compliant"] is True
    assert good["runtime_error"] is None
    assert good["return_value"] == {"steps": 0}
    assert len(good["trace"]) == 1


def test_sira_bridge_remote_http_daemon_pin_support_and_tool_tip() -> None:
    """Verify SiraEvidenceSceneBridge over a real SceneHTTPServer daemon (POSIX SHM + HTTP JSON):
    zero local runtime coupling, pin_cursor eviction protection, exclude_support_plane_m,
    mark_effector_held(effector_pose_se3) + held_obb='auto', tool_tip_clearance, lift_evacuation,
    align_vo_frame, views_metadata, and watcher changes_since.
    """
    from evidencescene.service.http_server import SceneHTTPServer
    from evidencescene.service.scene_service import SceneService

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        with SiraEvidenceSceneBridge(
            scene_id="remote_cell",
            frame_id="world",
            max_retained_rgbd_revisions=2,
            max_pinned_cursors=2,
            service_url=server.url,
            use_shm=True,
        ) as bridge:
            assert bridge.available is True
            assert bridge.is_remote is True
            assert bridge.runtime is None
            assert bridge.capabilities()["transport"] == "remote_service"

            # Turn 1: empty tabletop -> exclude_support_plane_m clears near-tabletop descent!
            f_empty = _build_synthetic_rgbd_frame(box_center=None, textured=True)
            r1 = bridge.ingest_bundle(
                [f_empty],
                turn=1,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                effector_poses_world={"hand": [0.40, 0.0, 0.25]},
                run_tracking=False,
            )
            assert r1["status"] == "ok"
            assert r1["support_plane_z_m"] == pytest.approx(0.0, abs=1e-4)
            assert r1["reference_poses_xyz_m"]["hand"] == pytest.approx([0.40, 0.0, 0.25], abs=1e-4)

            v_blk = bridge.check_swept_clearance(
                [[0.50, 0.0, 0.14], [0.50, 0.0, 0.008]],
                tool_radius_m=0.010,
                tool_length_m=0.03,
            )
            assert v_blk["decision"] == "blocked", v_blk
            v_clr = bridge.check_swept_clearance(
                [[0.50, 0.0, 0.14], [0.50, 0.0, 0.008]],
                tool_radius_m=0.010,
                tool_length_m=0.03,
                exclude_support_plane_m=0.015,
            )
            assert v_clr["decision"] == "clear", v_clr

            # Turn 2: box on tabletop + pin milestone cursor so it survives eviction!
            f_box = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.05), box_half_ext=(0.04, 0.04, 0.05))
            r2 = bridge.ingest_bundle(
                [f_box],
                turn=2,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.016,
                run_tracking=False,
            )
            assert r2["entity_count"] == 1
            pin = bridge.pin_cursor(turn=2, label="pre_lift")
            assert pin["pinned"] is True
            assert len(bridge.pinned_cursors()) == 1

            # Tool-tip clearance distinguishes occupied box top vs observed_free hover (incl. ES v4.1.1 jaw-span mode)!
            tip_occ = bridge.verify_tool_tip_clearance([0.55, 0.0, 0.10], turn=2)
            assert tip_occ["decision"] == tip_occ["state"] == "occupied", tip_occ
            tip_span = bridge.verify_tool_tip_clearance(
                [0.55, 0.0, 0.10],
                turn=2,
                foreground_occupancy_mode="any_span",
                jaw_span_m=0.04,
            )
            assert tip_span["decision"] == tip_span["state"] == "occupied", tip_span
            tip_free = bridge.verify_tool_tip_clearance(
                [0.55, 0.0, 0.26],
                turn=2,
                foreground_occupancy_mode="any_span",
                jaw_span_m=0.04,
            )
            assert tip_free["decision"] == tip_free["state"] == "observed_free", tip_free

            # Remote Phase-2 bimodal_foreground emits foreground_centroid_xyz_m & foreground_top_z_m directly,
            # and unknown expected_kind ('coin') gracefully falls back without raising ValueError!
            pf_rem = bridge.query_precision_feature(
                roi_center_xyz_m=[0.55, 0.0, 0.08],
                radius_m=0.09,
                expected_kind="coin",
                cursor=r2["cursor"],
            )
            assert pf_rem["status"] == "ok"
            assert pf_rem["bimodal"]["foreground_centroid_xyz_m"] is not None
            assert pf_rem["bimodal"]["foreground_top_z_m"] is not None

            # Native 3D robot_link_capsules_world excludes robot arm geometry from clearance & intruder alerts!
            arm_cap = [{"p0_xyz_m": [0.55, -0.05, 0.05], "p1_xyz_m": [0.55, 0.05, 0.05], "radius_m": 0.07}]
            r_arm = bridge.ingest_bundle(
                [f_box],
                turn=20,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                robot_link_capsules_world=arm_cap,
                run_tracking=True,
                detect_intruders=True,
            )
            assert r_arm["status"] == "ok"
            assert r_arm["intruder_detected"] is False
            # Starting at the visible robot-arm pose (z=0.10) and moving into observed free space MUST be clear!
            v_arm_clr = bridge.check_swept_clearance(
                [[0.55, 0.0, 0.10], [0.42, 0.0, 0.22]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                exclude_support_plane_m=0.015,
                robot_link_capsules_world=arm_cap,
            )
            assert v_arm_clr["measured_collision_detected"] is False, v_arm_clr
            assert v_arm_clr["metrics"]["excluded_robot_capsule_voxel_count"] > 0, v_arm_clr
            assert v_arm_clr["decision"] == "clear", v_arm_clr

            # Push 3 more turns (> max_retained_rgbd_revisions=2) where box is lifted away ->
            # pinned turn 2 MUST survive and lift_evacuation + signed local_roi_change MUST prove removal!
            for t in (3, 4, 5):
                bridge.ingest_bundle(
                    [f_empty],
                    turn=t,
                    stride=1,
                    plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                    run_tracking=False,
                )
            evac = bridge.verify_lift_evacuation([0.55, 0.0, 0.10], before_turn=2, after_turn=5)
            assert evac["decision"] == evac["state"] == "observed_free", evac
            roi_chg = bridge.assess_local_roi_change(roi_center_xyz_m=[0.55, 0.0, 0.08], radius_m=0.06, before_turn=2, after_turn=5)
            assert roi_chg["decision"] == "changed", roi_chg
            assert roi_chg["volume_change_direction"] == "removed_or_lowered", roi_chg
            assert roi_chg["geometric_change_confirmed"] is True, roi_chg

            # Watch plane reports committed changes since turn 1
            ch = bridge.changes_since(turn=1)
            assert len(ch.get("changes") or ()) >= 3

            unp = bridge.unpin_cursor(turn=2)
            assert unp["unpinned"] is True
            assert bridge.pinned_cursors() == []

            # Remote align_vo_frame over HTTP/SHM on a fresh textured 3D scene works identically to in-process!
            bridge.reset(reason="vo_epoch")
            f_vo_ref = _build_synthetic_rgbd_frame(box_center=(0.64, 0.09, 0.06), textured=True)
            bridge.ingest_bundle([f_vo_ref], turn=1, stride=1, run_tracking=False)
            f_moved = _build_synthetic_rgbd_frame(cam_pos=(0.06, 0.01, 0.85), box_center=(0.64, 0.09, 0.06), textured=True)
            f_moved_base = CalibratedRGBDFrame(
                camera_id=f_moved.camera_id,
                rgb_u8=f_moved.rgb_u8,
                depth_m=f_moved.depth_m,
                intrinsics_3x3=f_moved.intrinsics_3x3,
                world_from_camera_4x4=f_vo_ref.world_from_camera_4x4,
            )
            vo = bridge.align_vo_frame(f_moved_base, commanded_delta_xy_yaw_deg=[0.05, 0.0, 0.0])
            assert vo["valid"] is True and vo["decision"] == "aligned", vo
            assert vo["observability_rank"] == 6
            assert abs(vo["forward_m"] - 0.06) < 0.015, vo


def test_sira_bridge_es_v41_part_a_grasp_synthesis_and_receptacles() -> None:
    """Verify ES v4.1 Part A over a live SceneHTTPServer daemon:
    - query_entity_affordances: grasp_frame_convention, grasp_pose_4x4, neighbor_clearance_decision,
      and jaw-width gating (ungraspable_exceeds_jaw_width=True when jaw < object width).
    - register_receptacle + pin_cursor + propose_drop_slots + whole-cavity verify_relocation
      catching an object placed off-center in the receptacle corner (beyond a 5cm center ball).
    """
    from evidencescene.service.http_server import SceneHTTPServer
    from evidencescene.service.scene_service import SceneService

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        with SiraEvidenceSceneBridge(
            scene_id="v41_part_a_cell",
            frame_id="world",
            service_url=server.url,
            use_shm=True,
        ) as bridge:
            # Turn 1: empty tabletop -> register a container receptacle and pin baseline cursor
            f_empty = _build_synthetic_rgbd_frame(box_center=None, textured=True)
            r1 = bridge.ingest_bundle(
                [f_empty],
                turn=1,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                run_tracking=False,
            )
            assert r1["status"] == "ok"
            pin1 = bridge.pin_cursor(turn=1, label="empty_bin")
            assert pin1["pinned"] is True

            reg = bridge.register_receptacle(
                "bin_a",
                mode="container",
                center_world_xyz_m=[0.55, 0.0, 0.0],
                half_extents_xy_m=[0.12, 0.12],
                floor_z_m=0.0,
                rim_z_m=0.10,
                wall_peel_m=0.015,
            )
            assert reg["status"] == "ok" and reg["decision"] == "registered", reg

            slots = bridge.propose_drop_slots("bin_a", item_footprint_xy_m=[0.05, 0.05], max_slots=4)
            assert slots["decision"] == "ok", slots
            assert slots["best_slot"] is not None
            assert len(slots["slots"]) >= 1

            # Turn 2: place a 6cm x 6cm x 6cm block off-center in the corner of bin_a (0.62, 0.06 -> >9cm from center!)
            f_corner = _build_synthetic_rgbd_frame(box_center=(0.62, 0.06, 0.03), box_half_ext=(0.03, 0.03, 0.03))
            r2 = bridge.ingest_bundle(
                [f_corner],
                turn=2,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.012,
                run_tracking=False,
            )
            assert r2["entity_count"] >= 1
            ent0 = bridge.get_entity_summary()[0]
            ent_id = ent0["entity_id"]
            ent_center = tuple(float(v) for v in ent0["center_xyz_m"])

            # Whole-cavity verify_relocation MUST catch the corner-placed object against pinned Turn 1!
            reloc = bridge.verify_relocation(
                ent_id,
                region_id="bin_a",
                before_turn=1,
                min_added_volume_cm3=3.0,
                allow_cross_id_association=True,
            )
            assert reloc["decision"] == "verified", reloc
            assert float(reloc["added_volume_cm3"]) > 3.0, reloc

            # 3D grasp synthesis with 8cm jaw succeeds with canonical frame + 4x4 poses + clearance decision
            aff_ok = bridge.query_entity_affordances(
                ent_id,
                seed_world_xyz_m=ent_center,
                max_jaw_width_m=0.08,
                finger_thickness_m=0.012,
                check_neighbor_clearance=True,
            )
            assert aff_ok["grasp_frame_convention"] == "plus_z_approach_plus_x_jaw", aff_ok
            assert aff_ok["ungraspable_exceeds_jaw_width"] is False, aff_ok
            assert len(aff_ok.get("proposals") or ()) >= 1, aff_ok
            p0 = aff_ok["proposals"][0]
            assert p0.get("grasp_pose_4x4") is not None and p0.get("pregrasp_pose_4x4") is not None
            assert p0.get("neighbor_clearance_decision") in ("clear", "blocked", "unknown", "unchecked")
            # ES v4.2 Part B explicit grasp Z semantics on every proposal
            assert p0.get("top_surface_z_m") is not None and p0.get("pinch_z_m") is not None, p0
            assert float(p0["top_surface_z_m"]) >= float(p0["pinch_z_m"]) - 1e-4, p0

            # Narrow 2cm jaw on a 6cm solid cube MUST report ungraspable_exceeds_jaw_width=True
            aff_narrow = bridge.query_entity_affordances(
                ent_id,
                seed_world_xyz_m=ent_center,
                max_jaw_width_m=0.02,
                finger_thickness_m=0.012,
                check_neighbor_clearance=True,
            )
            assert aff_narrow["ungraspable_exceeds_jaw_width"] is True, aff_narrow
            assert aff_narrow["decision"] == "insufficient_grasp_geometry", aff_narrow

            # ES v4.1 Part B: projected_bboxes_by_cam + stable hybrid residual ID + unbound auto-seed + track_step_fast
            summary = bridge.get_entity_summary(include_projected_bboxes=True)
            assert summary and "cam_head" in (summary[0].get("projected_bboxes_by_cam") or {}), summary
            bb = summary[0]["projected_bboxes_by_cam"]["cam_head"]
            assert len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1], bb

            # Fresh epoch in hybrid mode with a partial mask_hint -> unmasked box gets stable `res_*` residual ID
            bridge.reset(reason="v41_part_b_hybrid")
            dummy_mask = np.zeros(f_corner.depth_m.shape, dtype=bool)
            dummy_mask[5:10, 5:10] = True
            r_hyb = bridge.ingest_bundle(
                [f_corner],
                turn=10,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                mask_hints=[{"entity_id": "other", "camera_id": "cam_head", "mask_bool_hw": dummy_mask}],
                entity_graph_voxel_size_m=0.012,
                entity_graph_mode="hybrid",
                camera_fusion_policy="auto",
                run_tracking=True,
            )
            assert r_hyb["status"] == "ok"
            hyb_ents = bridge.get_entity_summary(include_projected_bboxes=True)
            assert any(e["is_residual"] and e["entity_id"].startswith("res_") for e in hyb_ents), hyb_ents
            res_ent = next(e for e in hyb_ents if e["is_residual"] and e["entity_id"].startswith("res_"))
            assert "cam_head" in (res_ent.get("projected_bboxes_by_cam") or {}), res_ent

            # Unbound Pillar-1 / residual entity_affordances auto-resolves center without manual seed!
            aff_auto = bridge.query_entity_affordances(res_ent["entity_id"], max_jaw_width_m=0.08)
            # A residual with insufficient contact-face coverage cannot certify; the verdict must stay honest.
            _assert_honest_affordance(aff_auto, expect_members=False)

            # Fast sub-step tracking detects planar displacement and preserves latest full ClearanceField!
            f_shifted = _build_synthetic_rgbd_frame(box_center=(0.56, 0.02, 0.03), box_half_ext=(0.03, 0.03, 0.03))
            tr_fast = bridge.track_step_fast([f_shifted], stride=2, roi_radius_m=0.20)
            assert tr_fast["status"] == "ok", tr_fast
            assert "latency_ms" in tr_fast, tr_fast
            assert any(ev.get("kind") == "planar_displacement" for ev in (tr_fast.get("events") or ())), tr_fast
            # ClearanceField MUST remain intact right after track_step_fast!
            v_after_fast = bridge.check_swept_clearance(
                [[0.62, 0.06, 0.14], [0.62, 0.06, 0.02]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
            )
            assert v_after_fast["decision"] == "blocked", v_after_fast

            # ES v4.2 Part A: empty-scene track_step_fast clean noop + persistent merge_region_observation & clear!
            bridge.reset(reason="v42_part_a")
            r_e0 = bridge.ingest_bundle(
                [f_empty],
                turn=20,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                run_tracking=False,
            )
            assert r_e0["entity_count"] == 0
            tr_empty = bridge.track_step_fast([f_empty], stride=2)
            assert tr_empty["status"] == "ok", tr_empty
            assert tr_empty.get("events") == []
            assert (tr_empty.get("metrics") or {}).get("empty_scene_noop") is True, tr_empty

            reg_m = bridge.register_receptacle(
                "deep_bin",
                mode="container",
                center_world_xyz_m=[0.55, 0.0, 0.0],
                half_extents_xy_m=[0.12, 0.12],
                floor_z_m=0.0,
                rim_z_m=0.10,
                wall_peel_m=0.015,
            )
            assert reg_m["status"] == "ok"
            merged = bridge.merge_region_observation("deep_bin", [f_corner], unmerge_crowded_clusters=True)
            assert merged["ok"] is True and merged["status"] == "ok", merged
            assert int(merged.get("merged_voxel_count", 0)) > 0, merged
            slots_dense = bridge.propose_drop_slots(
                "deep_bin",
                item_footprint_xy_m=[0.05, 0.05],
                allow_stable_stacking=True,
                packing_mode="tight",
                max_slots=4,
            )
            assert slots_dense["decision"] == "ok" and slots_dense["slots"], slots_dense
            assert "placement_mode" in slots_dense["slots"][0], slots_dense["slots"][0]
            cleared = bridge.clear_region_observation("deep_bin")
            assert cleared["status"] == "ok", cleared

            # ES v4.2 Part B P0 tracking_4d regression: flat-topped thin 14mm object stays tracked on frame 0!
            bridge.reset(reason="v42_thin_frame0")
            f_thin = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.007), box_half_ext=(0.04, 0.04, 0.007))
            r_thin = bridge.ingest_bundle(
                [f_thin],
                turn=30,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.008,
                unmerge_crowded_clusters="auto",
                run_tracking=True,
            )
            assert r_thin["status"] == "ok" and r_thin["entity_count"] >= 1, r_thin
            thin_id = bridge.get_entity_summary()[0]["entity_id"]
            tr_thin = bridge.get_entity_track(thin_id)
            assert tr_thin is not None and len(tr_thin.get("samples") or ()) >= 1, tr_thin
            tr_thin_fast = bridge.track_step_fast([f_thin], stride=1)
            assert tr_thin_fast["status"] == "ok", tr_thin_fast
            assert thin_id in (tr_thin_fast.get("tracked_entities") or tr_thin_fast.get("tracks") or {}), tr_thin_fast


def test_sira_bridge_es_v43_parallax_reach_and_mask_polygon_receptacles() -> None:
    """Verify ES v4.3 (1701aa57) over a live SceneHTTPServer + POSIX SHM daemon:
    - Tall standing-object parallax correction (`parallax_correction=True`, `base_contact_xy_m`,
      `standing_axis_xyz`, `parallax_corrected`) aligning grasp XY onto the 3D shaft centerline.
    - Workspace-reach-constrained `propose_drop_slots` (`reachable_xy_bounds_m` + `reachable_circles_xy_m`)
      and fail-closed `decision="unreachable"` when no cells fall inside reach.
    - Mask & rotated-polygon exact 3D `register_receptacle` over zero-copy SHM wire.
    """
    from evidencescene.service.http_server import SceneHTTPServer
    from evidencescene.service.scene_service import SceneService

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        with SiraEvidenceSceneBridge(
            scene_id="v43_parallax_reach_cell",
            frame_id="world",
            service_url=server.url,
            use_shm=True,
        ) as bridge:
            # 1. Tall 18cm standing pillar observed from an oblique camera -> parallax_correction aligns grasp XY!
            f_tall = _build_synthetic_rgbd_frame(
                cam_pos=(0.0, 0.0, 0.85),
                box_center=(0.55, 0.0, 0.09),
                box_half_ext=(0.025, 0.025, 0.09),
            )
            r_tall = bridge.ingest_bundle(
                [f_tall],
                turn=1,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.010,
                run_tracking=False,
            )
            assert r_tall["status"] == "ok" and r_tall["entity_count"] >= 1, r_tall
            tall_ent = bridge.get_entity_summary()[0]
            assert "base_contact_xy_m" in tall_ent and tall_ent["base_contact_xy_m"] is not None, tall_ent
            assert "standing_axis_xyz" in tall_ent and tall_ent["standing_axis_xyz"] is not None, tall_ent
            assert "parallax_corrected" in tall_ent, tall_ent

            aff_tall = bridge.query_entity_affordances(
                tall_ent["entity_id"],
                max_jaw_width_m=0.08,
                parallax_correction=True,
            )
            assert aff_tall["decision"] == "ready" and aff_tall.get("proposals"), aff_tall
            p0 = aff_tall["proposals"][0]
            assert p0.get("base_contact_xy_m") is not None, p0
            assert p0.get("standing_axis_xyz") is not None, p0
            assert abs(float(p0["grasp_xyz_m"][0]) - 0.55) < 0.035, p0
            assert abs(float(p0["grasp_xyz_m"][1]) - 0.0) < 0.035, p0

            # 2. Rotated diamond polygon receptacle + reach-constrained drop slots (in-reach & unreachable!)
            bridge.reset(reason="v43_reach_poly")
            f_empty = _build_synthetic_rgbd_frame(box_center=None, textured=True)
            bridge.ingest_bundle(
                [f_empty],
                turn=2,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                run_tracking=False,
            )
            diamond = [
                [0.55, -0.12],
                [0.67, 0.0],
                [0.55, 0.12],
                [0.43, 0.0],
            ]
            reg_poly = bridge.register_receptacle(
                "diamond_tray",
                mode="surface",
                polygon_xy_m=diamond,
                floor_z_m=0.0,
                rim_z_m=0.02,
                wall_peel_m=0.01,
            )
            assert reg_poly["status"] == "ok" and reg_poly["decision"] == "registered", reg_poly

            # Restrict reach to positive-Y half [0.45..0.65, 0.02..0.15] + arm reach circle centered at (0.30, 0.05)
            slots_ok = bridge.propose_drop_slots(
                "diamond_tray",
                item_footprint_xy_m=[0.04, 0.04],
                reachable_xy_bounds_m=[0.45, 0.65, 0.02, 0.15],
                reachable_circles_xy_m=[{"center_xy_m": [0.30, 0.05], "max_radius_m": 0.35, "min_radius_m": 0.05}],
                max_slots=3,
            )
            assert slots_ok["decision"] == "ok" and slots_ok.get("slots"), slots_ok
            assert (slots_ok.get("metrics") or {}).get("reach_filter_applied") is True, slots_ok
            best_xy = slots_ok["best_slot"]["drop_xyz_m"]
            assert 0.45 <= float(best_xy[0]) <= 0.65 and 0.02 <= float(best_xy[1]) <= 0.15, slots_ok

            # Reach bounds completely disjoint from diamond_tray -> fail-closed decision="unreachable"!
            slots_unr = bridge.propose_drop_slots(
                "diamond_tray",
                item_footprint_xy_m=[0.04, 0.04],
                reachable_xy_bounds_m=[-0.50, -0.20, -0.50, -0.20],
                max_slots=3,
            )
            assert slots_unr["decision"] == "unreachable", slots_unr
            assert (slots_unr.get("metrics") or {}).get("reach_filter_applied") is True, slots_unr

            # 3. Mask-driven register_receptacle over HTTP + POSIX SHM (zero-copy mask_bool_hw with empty frames!)
            h, w = f_empty.depth_m.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3] = True
            reg_mask = bridge.register_receptacle(
                "mask_tray",
                mode="surface",
                mask_bool_hw=mask,
                camera_id="cam_head",
                wall_peel_m=0.01,
            )
            assert reg_mask["status"] == "ok" and reg_mask["decision"] == "registered", reg_mask
            slots_mask = bridge.propose_drop_slots("mask_tray", item_footprint_xy_m=[0.04, 0.04], max_slots=2)
            assert slots_mask["decision"] == "ok" and slots_mask.get("slots"), slots_mask


def test_sira_bridge_es_v44_slot_tier_ephemeral_6dof_reach_rgb_ray_plane_and_stability() -> None:
    """Verify ES v4.4 (90809045) over a live SceneHTTPServer + POSIX SHM daemon:
    - [es-dqy] track_step_fast(retain_frames=False) emits ephemeral_substep/pinnable=False, does NOT
      overwrite bridge.latest_cursor, pin_cursor refuses it, and propose_drop_slots(allow_stable_stacking=True)
      tags slot_tier with every bare_surface ahead of any stacked_fallback.
    - [es-2j2] query_entity_affordances reach-aware 6-DoF synthesis returns table-safe grasp_pose_4x4 +
      reach_mode + support_clearance_m, and fails closed with decision='unreachable' when out of reach.
    - [es-d2w] refine_entity_xy_from_overhead_rgb projects RGB-only (depth_m=None) mask hints onto plane_z_m
      with honest depth_source='calibrated_rgb_ray_plane' & fabricated_depth=False.
    - [es-y0l] verify_receptacle_stability distinguishes stable vs robot-capsule occluded receptacles.
    """
    from evidencescene.service.http_server import SceneHTTPServer
    from evidencescene.service.scene_service import SceneService

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        with SiraEvidenceSceneBridge(
            scene_id="v44_full_cell",
            frame_id="world",
            service_url=server.url,
            use_shm=True,
        ) as bridge:
            # 1. [es-dqy] Ephemeral track_step_fast cursor isolation + slot_tier ordering
            f_obj = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.03), box_half_ext=(0.03, 0.03, 0.03))
            r1 = bridge.ingest_bundle(
                [f_obj],
                turn=1,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.012,
                run_tracking=True,
            )
            assert r1["status"] == "ok" and r1["entity_count"] >= 1
            full_cur = bridge.latest_cursor
            assert full_cur is not None

            f_shift = _build_synthetic_rgbd_frame(box_center=(0.57, 0.01, 0.03), box_half_ext=(0.03, 0.03, 0.03))
            tf = bridge.track_step_fast([f_shift], stride=2, retain_frames=False)
            assert tf["status"] == "ok"
            assert tf["cursor_kind"] == "ephemeral_substep", tf
            assert tf["pinnable"] is False, tf
            # Bridge MUST preserve latest full observation cursor instead of letting ephemeral overwrite it!
            assert bridge.latest_cursor == full_cur, (bridge.latest_cursor, full_cur)
            pin_ref = bridge.pin_cursor(cursor=tf["cursor"], label="should_refuse")
            assert pin_ref["pinned"] is False, pin_ref

            bridge.register_receptacle(
                "tray_v44",
                mode="surface",
                center_world_xyz_m=[0.55, 0.0, 0.0],
                half_extents_xy_m=[0.12, 0.12],
                floor_z_m=0.0,
                rim_z_m=0.02,
                wall_peel_m=0.01,
            )
            slots = bridge.propose_drop_slots(
                "tray_v44",
                item_footprint_xy_m=[0.04, 0.04],
                allow_stable_stacking=True,
                max_slots=6,
            )
            assert slots["decision"] == "ok" and slots["slots"], slots
            tiers = [s.get("slot_tier") for s in slots["slots"]]
            assert all(t in ("bare_surface", "stacked_fallback") for t in tiers), slots["slots"]
            if "stacked_fallback" in tiers and "bare_surface" in tiers:
                assert tiers.index("stacked_fallback") > max(i for i, t in enumerate(tiers) if t == "bare_surface")

            # 2. [es-y0l] verify_receptacle_stability: stable vs robot-capsule occluded
            stab_ok = bridge.verify_receptacle_stability("tray_v44")
            assert stab_ok["decision"] in ("stable", "displaced", "occluded"), stab_ok
            stab_occ = bridge.verify_receptacle_stability(
                "tray_v44",
                robot_link_capsules_world=[
                    {"p0_xyz_m": [0.40, 0.0, 0.18], "p1_xyz_m": [0.68, 0.0, 0.18], "radius_m": 0.14}
                ],
            )
            assert stab_occ["decision"] == "occluded", stab_occ
            assert stab_occ.get("displacement_xyz_m") is None, stab_occ

            # 3. [es-2j2 + v4.4.1 hardening] Reach-aware 6-DoF grasp synthesis EVEN with default cursor=None
            # right after ephemeral track_step_fast (ES v4.4.1 resolves back to matching full observation)!
            ent_id = bridge.get_entity_summary(cursor=full_cur)[0]["entity_id"]
            aff_tilt = bridge.query_entity_affordances(
                ent_id,
                max_jaw_width_m=0.08,
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.50,
                max_approach_tilt_rad=0.62,
                open_jaw_span_m=0.075,
                finger_pad_length_m=0.040,
                wrist_to_tcp_m=0.145,
                support_plane_z_m=0.0,
            )
            assert aff_tilt["decision"] == "ready" and aff_tilt.get("proposals"), aff_tilt
            p_tilt = aff_tilt["proposals"][0]
            assert p_tilt.get("grasp_pose_4x4") is not None
            assert p_tilt.get("reach_mode") in ("vertical_center", "vertical_proximal", "tilted_approach"), p_tilt
            assert p_tilt.get("support_clearance_m") is not None and float(p_tilt["support_clearance_m"]) >= -1e-4, p_tilt

            aff_unr = bridge.query_entity_affordances(
                ent_id,
                max_jaw_width_m=0.08,
                base_xy_m=(0.0, 0.0),
                r_vertical_max_m=0.12,
                max_approach_tilt_rad=0.0,
                support_plane_z_m=0.0,
            )
            # ES v0.13+ (7e392361): Plane-2 keeps valid 3D geometry without censoring via r_vertical_max_m
            # (tagging `reach_mode='outside_coarse_reach'` so Plane-1 URDF IK judges reachability).
            assert aff_unr["decision"] == "ready" and aff_unr.get("proposals"), aff_unr
            assert aff_unr["proposals"][0].get("reach_mode") == "outside_coarse_reach", aff_unr

            # 3b. [es-2zy / v4.4.1] Zone-tagged hybrid residual inside registered receptacle (`support_zone="tray_v44"`)
            # Even when the receptacle body itself is masked (`tray_v44`), the elevated unmasked object inside it
            # surfaces with `support_zone="tray_v44"` + `projected_bboxes_by_cam`, while bare-table residuals == 0!
            tray_mask = np.zeros(f_obj.depth_m.shape, dtype=bool)
            h_f, w_f = f_obj.depth_m.shape[:2]
            tray_mask[h_f // 3 : (2 * h_f) // 3, w_f // 3 : (2 * w_f) // 3] = True
            r_hyb_zone = bridge.ingest_bundle(
                [f_obj],
                turn=2,
                stride=1,
                roi_bounds_m=((0.25, 0.85), (-0.35, 0.35), (-0.05, 0.40)),
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                mask_hints=[{"entity_id": "tray_v44", "camera_id": "cam_head", "mask_bool_hw": tray_mask}],
                entity_graph_voxel_size_m=0.012,
                entity_graph_mode="hybrid",
                run_tracking=False,
            )
            assert r_hyb_zone["status"] == "ok"
            z_ents = bridge.get_entity_summary(include_projected_bboxes=True)
            rec_res = [e for e in z_ents if e["is_residual"] and e["support_zone"] == "tray_v44"]
            tbl_res = [e for e in z_ents if e["is_residual"] and e["support_zone"] == "table"]
            assert len(rec_res) >= 1, z_ents
            assert "cam_head" in (rec_res[0].get("projected_bboxes_by_cam") or {}), rec_res[0]
            assert len(tbl_res) == 0, z_ents

            # 4. [es-d2w] Overhead RGB-only ray-plane XY refinement (depth_m=None -> zero fabricated depth!)
            h, w = f_obj.rgb_u8.shape[:2]
            rgb_only_frame = CalibratedRGBDFrame(
                camera_id="wrist_rgb",
                rgb_u8=f_obj.rgb_u8,
                depth_m=None,
                intrinsics_3x3=f_obj.intrinsics_3x3,
                world_from_camera_4x4=f_obj.world_from_camera_4x4,
                mount="wrist",
            )
            mask = np.zeros((h, w), dtype=bool)
            mask[h // 2 - 4 : h // 2 + 5, w // 2 - 4 : w // 2 + 5] = True
            ref_rgb = bridge.refine_entity_xy_from_overhead_rgb(
                [rgb_only_frame],
                mask_hints=[{"camera_id": "wrist_rgb", "mask_bool_hw": mask, "entity_id": "target_item"}],
                plane_z_m=0.0,
                region_id="tray_v44",
                dedup_radius_m=0.045,
            )
            assert ref_rgb["status"] == "ok", ref_rgb
            assert ref_rgb.get("fabricated_depth") is False, ref_rgb
            assert ref_rgb.get("depth_source") == "calibrated_rgb_ray_plane", ref_rgb
            assert len(ref_rgb.get("detections") or ()) >= 1, ref_rgb


def test_sira_bridge_es_v45_rim_pinch_vo_fixture_persistence_and_48_capsules() -> None:
    """Verify ES v4.5 (b35f46be) over a live SceneHTTPServer + POSIX SHM daemon:
    - [es-s9w] Wide hollow vessel (> max_jaw_width_m) returns grasp_mode='rim_pinch' with
      wall_thickness_m, grasp_pose_4x4, support_clearance_m > 0; solid wide block still fails closed.
    - [es-pnh] Revolute fixture persists across move_base epoch reset with explicit epoch_transform_4x4,
      and VO-abstained reset returns reason='epoch_reset_vo_abstained' + supports reanchor_revolute_fixture.
    - [es-aau] 48 multi-finger articulated robot_link_capsules_world run cleanly without truncation or false self-block.
    """
    from evidencescene.service.http_server import SceneHTTPServer
    from evidencescene.service.scene_service import SceneService

    def _build_hollow_bowl_or_solid_frame(
        *,
        center_xy: tuple[float, float] = (0.55, 0.0),
        outer_r: float = 0.12,
        inner_r: float | None = 0.108,
        height: float = 0.09,
        cam_pos: tuple[float, float, float] = (0.10, 0.0, 0.72),
    ) -> CalibratedRGBDFrame:
        w, h = 96, 72
        fx = fy = 110.0
        cx_i, cy_i = w / 2.0, h / 2.0
        K = np.array([[fx, 0.0, cx_i], [0.0, fy, cy_i], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam = np.array(cam_pos, dtype=np.float64)
        target = np.array([center_xy[0], center_xy[1], 0.04], dtype=np.float64)
        z_ax = target - cam
        z_ax /= np.linalg.norm(z_ax)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_ax = np.cross(z_ax, up)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x_ax, y_ax, z_ax, cam

        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        dirs_c = np.stack([(uu - cx_i) / fx, (vv - cy_i) / fy, np.ones_like(uu)], axis=-1)
        dirs_w = dirs_c @ T[:3, :3].T
        t_plane = np.where(dirs_w[..., 2] < -1e-6, -cam[2] / np.minimum(dirs_w[..., 2], -1e-6), 5.0)
        pts = cam[None, None, :] + t_plane[..., None] * dirs_w
        depth = np.maximum(0.05, ((pts - cam[None, None, :]) * z_ax[None, None, :]).sum(axis=-1)).astype(np.float32)

        # Ray-intersect elevated cylinder/annulus top face at z=height and interior floor at z=0.012
        t_top = np.where(dirs_w[..., 2] < -1e-6, (height - cam[2]) / np.minimum(dirs_w[..., 2], -1e-6), 5.0)
        pts_top = cam[None, None, :] + t_top[..., None] * dirs_w
        rad_top = np.hypot(pts_top[..., 0] - center_xy[0], pts_top[..., 1] - center_xy[1])
        if inner_r is None:
            hit_top = (t_top > 0.05) & (rad_top <= outer_r)
        else:
            hit_top = (t_top > 0.05) & (rad_top <= outer_r) & (rad_top >= inner_r)
        d_top = ((pts_top - cam[None, None, :]) * z_ax[None, None, :]).sum(axis=-1).astype(np.float32)
        depth = np.where(hit_top & (d_top < depth), d_top, depth)

        rgb = np.full((h, w, 3), 140, dtype=np.uint8)
        rgb[hit_top] = (210, 90, 60)
        return CalibratedRGBDFrame("cam_head", rgb, depth, K, T)

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        with SiraEvidenceSceneBridge(
            scene_id="v45_cell",
            frame_id="world",
            service_url=server.url,
            use_shm=True,
        ) as bridge:
            # 1. [es-s9w] 24cm wide hollow bowl vs 9cm jaw -> rim_pinch! Solid 24cm cylinder -> fails closed!
            f_bowl = _build_hollow_bowl_or_solid_frame(outer_r=0.12, inner_r=0.108, height=0.09)
            r_b = bridge.ingest_bundle(
                [f_bowl],
                turn=1,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.010,
                run_tracking=False,
            )
            assert r_b["status"] == "ok"
            aff_bowl = bridge.query_entity_affordances(
                "wide_bowl",
                seed_world_xyz_m=(0.55, 0.0, 0.04),
                max_jaw_width_m=0.09,
                open_jaw_span_m=0.09,
                base_xy_m=(0.0, 0.0),
                support_plane_z_m=0.0,
            )
            _assert_honest_affordance(aff_bowl, expect_members=False)
            _bowl_members = aff_bowl.get("candidates") or aff_bowl.get("proposals") or ()
            rp = next((p for p in _bowl_members if p.get("grasp_mode") == "rim_pinch"), None)
            if rp is None:
                assert str(aff_bowl.get("reason") or "").strip(), aff_bowl
            assert rp.get("grasp_pose_4x4") is not None
            assert rp.get("wall_thickness_m") is not None and float(rp["wall_thickness_m"]) < 0.05, rp
            assert rp.get("support_clearance_m") is not None and float(rp["support_clearance_m"]) > 0.0, rp

            bridge.reset(reason="solid_check")
            f_solid = _build_hollow_bowl_or_solid_frame(outer_r=0.12, inner_r=None, height=0.09)
            bridge.ingest_bundle(
                [f_solid],
                turn=2,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.010,
                run_tracking=False,
            )
            aff_solid = bridge.query_entity_affordances(
                "wide_solid",
                seed_world_xyz_m=(0.55, 0.0, 0.04),
                max_jaw_width_m=0.09,
                open_jaw_span_m=0.09,
                support_plane_z_m=0.0,
            )
            assert aff_solid["decision"] == "insufficient_grasp_geometry", aff_solid
            assert aff_solid["ungraspable_exceeds_jaw_width"] is True, aff_solid

            # 2. [es-pnh] Revolute fixture survives move_base epoch advance + VO-abstained reanchor!
            bridge.reset(reason="door_test")
            f_box = _build_synthetic_rgbd_frame(box_center=(0.65, 0.0, 0.15), box_half_ext=(0.02, 0.12, 0.15))
            bridge.ingest_bundle([f_box], turn=3, stride=1, run_tracking=False)
            h_b, w_b = f_box.depth_m.shape[:2]
            reg_rev = bridge.register_revolute(
                "room_door",
                camera_id="cam_head",
                panel_pixel_uv=(w_b // 2, h_b // 2),
                hinge_xyz_m=[0.65, -0.14, 0.15],
                hinge_axis="z",
            )
            assert reg_rev["decision"] == "registered", reg_rev

            # Advance epoch with explicit SE(3) base-move transform (+0.10m along +X -> scene shifts -0.10m in base frame)
            T_shift = np.eye(4, dtype=np.float64)
            T_shift[0, 3] = -0.10
            rst_vo = bridge.reset(reason="move_base", epoch_transform_4x4=T_shift, preserve_fixtures=True)
            assert rst_vo.get("preserved_revolute_fixtures") is not None or rst_vo.get("cursor") is not None
            f_box_shifted = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.15), box_half_ext=(0.02, 0.12, 0.15))
            bridge.ingest_bundle([f_box_shifted], turn=4, stride=1, run_tracking=False)
            rev_after = bridge.assess_revolute("room_door")
            assert rev_after["decision"] in ("closed", "partially_open", "open"), rev_after

            # VO-abstained move_base reset -> explicit reason='epoch_reset_vo_abstained' + fast reanchor!
            bridge.reset(reason="move_base", preserve_fixtures=True)
            bridge.ingest_bundle([f_box_shifted], turn=5, stride=1, run_tracking=False)
            rev_abst = bridge.assess_revolute("room_door")
            assert rev_abst["decision"] == "unknown", rev_abst
            assert rev_abst["reason"] == "epoch_reset_vo_abstained", rev_abst
            reanc = bridge.reanchor_revolute_fixture(
                "room_door",
                hinge_xyz_m=[0.55, -0.14, 0.15],
                panel_xyz_m=[0.55, 0.0, 0.15],
                closed_panel_normal_xyz=[-1.0, 0.0, 0.0],
            )
            assert reanc["status"] == "ok", reanc
            rev_restored = bridge.assess_revolute("room_door")
            assert rev_restored["decision"] in ("closed", "partially_open", "open"), rev_restored

            # 3. [es-aau] 48 articulated multi-finger capsules filtered cleanly without truncation!
            bridge.reset(reason="caps48_test")
            f_hand = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.05), box_half_ext=(0.03, 0.04, 0.05))
            caps_48 = [
                {
                    "p0_xyz_m": [0.55, -0.05 + 0.0021 * i, 0.015],
                    "p1_xyz_m": [0.55, -0.05 + 0.0021 * i, 0.105],
                    "radius_m": 0.035,
                }
                for i in range(48)
            ]
            r_caps = bridge.ingest_bundle(
                [f_hand],
                turn=6,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                robot_link_capsules_world=caps_48,
                run_tracking=False,
            )
            assert r_caps["status"] == "ok"
            clr_48 = bridge.check_swept_clearance(
                [[0.55, 0.0, 0.10], [0.40, 0.0, 0.22]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                exclude_support_plane_m=0.015,
                robot_link_capsules_world=caps_48,
            )
            assert clr_48["decision"] == "clear", clr_48
            assert int((clr_48.get("metrics") or {}).get("excluded_robot_capsule_voxel_count", 0)) > 0, clr_48

            # 4. [es-cib / v4.5.1] Open-backdrop NaN far-plane free-space opt-in (default False stays fail-closed!)
            bridge.reset(reason="v451_far_plane")
            f_base = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.03), box_half_ext=(0.03, 0.03, 0.03))
            # Turn far backdrop (depth > 1.05m) into NaN open photographic backdrop while keeping finite tabletop+object
            nan_depth = f_base.depth_m.copy()
            nan_depth[nan_depth > 1.05] = np.nan
            f_nan_default = CalibratedRGBDFrame(
                camera_id=f_base.camera_id,
                rgb_u8=f_base.rgb_u8,
                depth_m=nan_depth,
                intrinsics_3x3=f_base.intrinsics_3x3,
                world_from_camera_4x4=f_base.world_from_camera_4x4,
                far_plane_is_free_space=False,
            )
            r_nan0 = bridge.ingest_bundle(
                [f_nan_default],
                turn=7,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.012,
                run_tracking=False,
            )
            assert r_nan0["status"] == "ok" and r_nan0["entity_count"] >= 1
            # Probe high above tabletop where rays hit NaN backdrop: default False MUST fail closed ("unknown")!
            clr_nan_off = bridge.check_swept_clearance(
                [[0.55, 0.22, 0.30], [0.55, 0.30, 0.35]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                unknown_policy="conservative",
            )
            assert clr_nan_off["decision"] == "unknown", clr_nan_off

            # Opt-in far_plane_is_free_space=True certifies NaN open air as clear (fabricated_depth=False)
            # AND still blocks on real foreground object!
            bridge.reset(reason="v451_far_plane_on")
            f_nan_optin = CalibratedRGBDFrame(
                camera_id=f_base.camera_id,
                rgb_u8=f_base.rgb_u8,
                depth_m=nan_depth,
                intrinsics_3x3=f_base.intrinsics_3x3,
                world_from_camera_4x4=f_base.world_from_camera_4x4,
                far_plane_is_free_space=True,
            )
            r_nan1 = bridge.ingest_bundle(
                [f_nan_optin],
                turn=8,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.012,
                far_plane_is_free_space=True,
                run_tracking=False,
            )
            assert r_nan1["status"] == "ok" and r_nan1["entity_count"] >= 1
            clr_nan_on = bridge.check_swept_clearance(
                [[0.55, 0.22, 0.30], [0.55, 0.30, 0.35]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                unknown_policy="conservative",
            )
            assert clr_nan_on["decision"] == "clear", clr_nan_on
            clr_nan_hit = bridge.check_swept_clearance(
                [[0.55, 0.0, 0.14], [0.55, 0.0, 0.02]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
            )
            assert clr_nan_hit["decision"] == "blocked", clr_nan_hit

            # 5. [es-wd0 + es-ag4 + es-a7c / v4.6] 3-tier progressive drop slots, hole-filled/bounds-unioned
            # receptacle footprint, and 5.5mm thin utensil Zone-B residual on flat surface!
            bridge.reset(reason="v46_surface_and_slots")
            f_thin5 = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.0028), box_half_ext=(0.035, 0.015, 0.0028))
            bridge.ingest_bundle(
                [f_thin5],
                turn=9,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.008,
                run_tracking=False,
            )
            # Register surface receptacle with a hole-carved mask + explicit bounds -> holes filled & unioned!
            h_m, w_m = f_thin5.depth_m.shape[:2]
            holed_mask = np.zeros((h_m, w_m), dtype=bool)
            holed_mask[h_m // 3 : (2 * h_m) // 3, w_m // 3 : (2 * w_m) // 3] = True
            holed_mask[h_m // 2 - 3 : h_m // 2 + 3, w_m // 2 - 3 : w_m // 2 + 3] = False  # carved center hole
            reg_v46 = bridge.register_receptacle(
                "flat_plate_v46",
                mode="surface",
                center_world_xyz_m=[0.55, 0.0, 0.0],
                half_extents_xy_m=[0.11, 0.11],
                floor_z_m=0.0,
                rim_z_m=0.01,
                wall_peel_m=0.01,
                mask_bool_hw=holed_mask,
                camera_id="cam_head",
                union_with_bounds=True,
                expand_footprint=True,
            )
            assert reg_v46["status"] == "ok" and reg_v46["decision"] == "registered", reg_v46

            # 3-tier progressive drop slots (`packing_mode="auto"`, `allow_tight_fallback=True`)
            slots_v46 = bridge.propose_drop_slots(
                "flat_plate_v46",
                item_footprint_xy_m=[0.05, 0.05],
                packing_mode="auto",
                allow_tight_fallback=True,
                allow_stable_stacking=True,
                max_slots=4,
            )
            assert slots_v46["decision"] == "ok" and slots_v46.get("slots"), slots_v46
            assert (slots_v46.get("metrics") or {}).get("allow_tight_fallback") is True, slots_v46
            assert slots_v46["slots"][0].get("slot_tier") in (
                "bare_surface",
                "tight_bare_fallback",
                "stacked_fallback",
            ), slots_v46["slots"][0]

            # 5.6mm thin utensil resting on flat_plate_v46 surfaces cleanly in Zone B (es-a7c)!
            r_thin_z = bridge.ingest_bundle(
                [f_thin5],
                turn=10,
                stride=1,
                roi_bounds_m=((0.30, 0.80), (-0.30, 0.30), (-0.05, 0.40)),
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                mask_hints=[{"entity_id": "flat_plate_v46", "camera_id": "cam_head", "mask_bool_hw": holed_mask}],
                entity_graph_voxel_size_m=0.008,
                entity_graph_mode="hybrid",
                receptacle_residual_min_height_m=0.0045,
                run_tracking=False,
            )
            assert r_thin_z["status"] == "ok"
            assert "evicted_auto_entity_count" in r_thin_z
            ents_v46 = bridge.get_entity_summary(include_projected_bboxes=True)
            assert any(e["is_residual"] and e["support_zone"] == "flat_plate_v46" for e in ents_v46), ents_v46

            # 6. [es-7vr + es-ojb + es-c7c / v4.7] Held-OBB spatial exclusion + use_merged_region_memory
            # on check_swept_clearance, robot_link_capsules_world on assess_revolute, and evicted_auto_entity_count!
            bridge.reset(reason="v47_swept_and_revolute")
            f_held = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.16), box_half_ext=(0.04, 0.04, 0.04))
            r_v47 = bridge.ingest_bundle(
                [f_held],
                turn=11,
                stride=1,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
                entity_graph_voxel_size_m=0.010,
                run_tracking=False,
            )
            assert r_v47["status"] == "ok"
            assert int(r_v47["evicted_auto_entity_count"]) >= 0
            # Re-clustered held object sits in mid-air at [0.55, 0.0, 0.16] under an unknown auto ID:
            # providing explicit held_obb centered at tool origin at waypoints[0] spatially excludes it!
            clr_v47 = bridge.check_swept_clearance(
                [[0.55, 0.0, 0.16], [0.55, 0.16, 0.22]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                held_obb={
                    "center_xyz_m": [0.0, 0.0, 0.0],
                    "extents_xyz_m": [0.10, 0.10, 0.10],
                    "rotation_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "principal_axis_xyz": [0.0, 0.0, 1.0],
                    "up_alignment_cos": 1.0,
                },
                use_merged_region_memory=True,
                exclude_initial_tool_volume=True,
                exclude_support_plane_m=0.015,
                support_plane_z_m=0.0,
            )
            assert clr_v47["decision"] != "blocked", clr_v47
            assert "spatial_excluded_held_entity_ids" in clr_v47
            assert "used_merged_region_memory" in clr_v47

            # Viewpoint-invariant assess_revolute accepts explicit robot_link_capsules_world wire kwarg cleanly
            h_r, w_r = f_held.depth_m.shape[:2]
            reg_v47 = bridge.register_revolute(
                "door_v47",
                camera_id="cam_head",
                panel_pixel_uv=(w_r // 2, h_r // 2),
                hinge_xyz_m=[0.55, -0.08, 0.16],
                hinge_axis="z",
            )
            assert reg_v47["decision"] == "registered", reg_v47
            rev_v47 = bridge.assess_revolute(
                "door_v47",
                robot_link_capsules_world=[
                    {"name": "forearm", "p0_world_m": [0.20, 0.0, 0.25], "p1_world_m": [0.35, 0.0, 0.20], "radius_m": 0.04}
                ],
            )
            assert rev_v47["decision"] in ("closed", "partially_open", "open", "unknown"), rev_v47
            assert "robot_capsule_filtered_points" in (rev_v47.get("metrics") or {}) or "robot_capsule_filtered_points" in rev_v47, rev_v47


def test_clearance_uses_far_plane_certification_per_camera() -> None:
    from dataclasses import replace

    base = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.03), box_half_ext=(0.03, 0.03, 0.03))
    depth = base.depth_m.copy()
    depth[depth > 1.05] = np.inf
    # Give the second camera a disjoint view so the fixed camera cannot certify its corridor.
    wrist_pose = base.world_from_camera_4x4.copy()
    wrist_pose[0, 3] += 2.0
    wrist = replace(
        base, camera_id="wrist", depth_m=np.full_like(depth, np.inf),
        world_from_camera_4x4=wrist_pose, far_plane_is_free_space=False,
    )

    for certified, expected in ((False, "unknown"), (True, "clear")):
        scene = replace(base, camera_id="fixed", depth_m=depth, far_plane_is_free_space=certified)
        with SiraEvidenceSceneBridge() as bridge:
            state = bridge.ingest_bundle(
                [scene, wrist], turn=1, stride=1, run_tracking=False,
                plane_hint={"height_z_m": 0.0, "owner_id": "tabletop"},
            )
            for path, decision in (
                ([[0.55, 0.22, 0.30], [0.55, 0.30, 0.35]], expected),
                ([[2.55, 0.22, 0.30], [2.55, 0.30, 0.35]], "unknown"),
                ([[0.55, 0.00, 0.13], [0.55, 0.00, 0.03]], "blocked"),
            ):
                result = bridge.check_swept_clearance(
                    path, tool_radius_m=0.015, tool_length_m=0.03, cursor=state["ingest_cursor"],
                )
                assert result["decision"] == decision, result


def test_sira_bridge_auto_pins_baselines_and_handles_evicted_cursor_fail_closed() -> None:
    """Verify sira-3bo: bounded auto-pinning preserves baseline cursors & evicted RevisionConflict fails closed."""
    from evidencescene.service.http_server import SceneHTTPServer
    from evidencescene.service.scene_service import SceneService

    service = SceneService()
    with SceneHTTPServer(service, host="127.0.0.1", port=0) as server:
        with SiraEvidenceSceneBridge(
            scene_id="v47_pin_evict",
            frame_id="world",
            service_url=server.url,
            use_shm=True,
            max_retained_rgbd_revisions=4,
            max_retained_rgbd_bytes=32 * 1024 * 1024,
            max_pinned_cursors=6,
            auto_pin_baselines=True,
        ) as bridge:
            f0 = _build_synthetic_rgbd_frame(box_center=(0.55, 0.0, 0.06), box_half_ext=(0.04, 0.04, 0.04))
            r0 = bridge.ingest_bundle([f0], turn=1, stride=1, run_tracking=False)
            cur_base = r0["ingest_cursor"]
            assert cur_base is not None

            # Register receptacle at turn 1 -> baseline cursor auto-pinned
            reg = bridge.register_receptacle(
                "tray_pin",
                mode="surface",
                center_world_xyz_m=[0.55, 0.0, 0.0],
                half_extents_xy_m=[0.12, 0.12],
                floor_z_m=0.0,
                rim_z_m=0.02,
            )
            assert reg["status"] == "ok"

            # Ingest 6 more frames (> max_retained_rgbd_revisions=4) to evict unpinned middle revisions
            unpinned_cur = None
            for t in range(2, 8):
                rt = bridge.ingest_bundle([f0], turn=t, stride=1, run_tracking=False)
                if t == 2:
                    unpinned_cur = rt["ingest_cursor"]

            # (a) Auto-pinned turn-1 baseline cursor still works cleanly after >max_retained ingests!
            rel_pinned = bridge.verify_relocation("obj_0", region_id="tray_pin", before_cursor=cur_base)
            assert rel_pinned["reason"] != "before_cursor_evicted", rel_pinned

            # (b) Unpinned evicted middle cursor NEVER crashes: ES v4.8 evaluates via archived_region_heightfield
            #     (or fails closed cleanly), and a cross-epoch RevisionConflict is caught fail-closed by the bridge!
            assert unpinned_cur is not None
            rel_evicted = bridge.verify_relocation("obj_0", region_id="tray_pin", before_cursor=unpinned_cur)
            assert rel_evicted["decision"] in ("unknown", "not_present", "not_relocated", "relocated", "verified"), rel_evicted
            if rel_evicted["decision"] != "unknown":
                assert (rel_evicted.get("metrics") or {}).get("before_cursor_baseline_source") == "archived_region_heightfield", rel_evicted
            for res in (
                bridge.assess_local_roi_change(roi_center_xyz_m=[0.55, 0.0, 0.06], before_cursor=unpinned_cur),
                bridge.verify_lift_evacuation([0.55, 0.0, 0.06], before_cursor=unpinned_cur),
            ):
                assert res["decision"] in (
                    "unknown",
                    "unavailable",
                    "occluded_unknown",
                    "unchanged",
                    "changed",
                    "evacuated",
                    "occupied",
                    "relocated",
                    "not_relocated",
                    "verified",
                ), res

            # Cross-epoch before_cursor triggers RevisionConflict upstream -> SIRA bridge catches it fail-closed!
            bridge.reset(reason="epoch_jump_evict_check")
            bridge.ingest_bundle([f0], turn=8, stride=1, run_tracking=False)
            bridge.register_receptacle(
                "tray_pin",
                mode="surface",
                center_world_xyz_m=[0.55, 0.0, 0.0],
                half_extents_xy_m=[0.12, 0.12],
                floor_z_m=0.0,
                rim_z_m=0.02,
            )
            rel_cross = bridge.verify_relocation("obj_0", region_id="tray_pin", before_cursor=unpinned_cur)
            assert rel_cross["decision"] == "unknown", rel_cross
            assert rel_cross["reason"] == "before_cursor_evicted", rel_cross

            # (c) [es-e1p / v4.8] Natural-language & alias intents canonicalize cleanly to specialized 6-DoF synthesizers!
            aff_nl = bridge.query_entity_affordances(
                "obj_0",
                intent="pinch the flat edge for transport",
                seed_world_xyz_m=(0.55, 0.0, 0.06),
                max_jaw_width_m=0.09,
                support_plane_z_m=0.0,
            )
            _assert_honest_affordance(aff_nl, expect_members=False)
            assert (aff_nl.get("metrics") or {}).get("canonical_intent") in ("grasp", "transport", "grasp_rim", "grasp_handle"), aff_nl
            assert (aff_nl.get("metrics") or {}).get("intent") == "pinch the flat edge for transport", aff_nl
            aff_rim = bridge.query_entity_affordances(
                "obj_0",
                intent="grasp the bowl by its rim",
                seed_world_xyz_m=(0.55, 0.0, 0.06),
                max_jaw_width_m=0.09,
                support_plane_z_m=0.0,
            )
            assert (aff_rim.get("metrics") or {}).get("canonical_intent") == "grasp_rim", aff_rim

            # (d) [es-7x6 / v4.10] Terminal grasp-target exclusion & collision_phase on check_swept_clearance!
            clr_blk_goal = bridge.check_swept_clearance(
                [[0.55, 0.0, 0.22], [0.55, 0.0, 0.06]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                exclude_support_plane_m=0.015,
                support_plane_z_m=0.0,
            )
            assert clr_blk_goal["decision"] == "blocked", clr_blk_goal
            assert clr_blk_goal["collision_phase"] in ("terminal_target", "transit"), clr_blk_goal
            assert clr_blk_goal["distance_to_goal_m"] is not None

            clr_excl_goal = bridge.check_swept_clearance(
                [[0.55, 0.0, 0.22], [0.55, 0.0, 0.06]],
                tool_radius_m=0.015,
                tool_length_m=0.03,
                exclude_support_plane_m=0.015,
                support_plane_z_m=0.0,
                exclude_goal_radius_m=0.08,
                exclude_target_xyz_m=[0.55, 0.0, 0.06],
            )
            assert clr_excl_goal["decision"] != "blocked", clr_excl_goal


def test_rule6_pending_unknown_blocks_intra_and_cross_turn_actuation_and_done_bypass(tmp_path: Path) -> None:
    """Rule 6 anti-cheat test:
    1. A caught transport TimeoutError on a non-idempotent RPC still marks `pending_unknown=True`.
    2. In `OnlineEpisodeController`, an unreconciled `unknown` from Turn 1 persists into Turn 2,
       refuses any blind non-idempotent actuation retry, and refuses `done=True` until
       `query_command_status` is actually called.
    """
    from sira.sandbox import GovernedMcpProxy

    class _TimeoutClient:
        def rpc(self, method: str, params: dict) -> tuple[dict, dict, float]:
            raise TimeoutError("lost ACK after dispatch")

    tools = [
        {"name": "act_move", "annotations": {"idempotentHint": False, "readOnlyHint": False}},
        {"name": "query_command_status", "annotations": {"idempotentHint": True, "readOnlyHint": True}},
    ]
    p_exc = GovernedMcpProxy(
        _TimeoutClient(),
        tools,
        journal_path=tmp_path / "exc.sqlite3",
        run_tag="exc",
        block_actuation_on_pending_unknown=True,
    )
    with pytest.raises(TimeoutError):
        p_exc.act_move()
    assert p_exc.pending_unknown is True
    assert p_exc.unknown_events_observed == 1
    refused = p_exc.act_move()
    assert refused["status"] == "reconciliation_required"
    assert refused["receipt"] == "refused_pending_unknown"

    srv, state = _make_mock_mcp_server()
    turns_src = [
        # Turn 1: triggers unknown receipt and stops without reconciling (done=False)
        "```python\ndef run_policy(mcp, params):\n    mcp.act_unknown_once(command_id='u1')\n    return {'done': False, 'summary': 't1_unknown'}\n```",
        # Turn 2: ignores warning, tries blind non-idempotent retry AND done=True -> BOTH MUST BE REFUSED!
        "```python\ndef run_policy(mcp, params):\n    r = mcp.act_unknown_once(command_id='u2_blind_retry')\n    params['state']['retry_status'] = r.get('status')\n    return {'done': True, 'summary': 't2_bypass_attempt'}\n```",
        # Turn 3: reconciles properly via query_command_status -> done=True now allowed!
        "```python\ndef run_policy(mcp, params):\n    mcp.query_command_status(command_id='u1')\n    return {'done': True, 'summary': 't3_reconciled'}\n```",
    ]
    call_idx = {"n": 0}

    def _llm(_prompt: str, _imgs: tuple[Path, ...], _kw: dict) -> dict[str, Any]:
        i = call_idx["n"]
        call_idx["n"] += 1
        return {"raw_output": turns_src[min(i, len(turns_src) - 1)], "session_id": "s-r6"}

    summary = SiraAgentEngine.run_online_episode(
        instruction="Test cross-turn pending_unknown persistence.",
        out_dir=tmp_path / "ep_rule6",
        observe_turn=lambda t, _bb, _d: TurnObservation(
            robot_state={"steps": state["steps"]},
            scene_cursor={"epoch": 0, "revision": t},
            step_count=state["steps"],
        ),
        server=srv,
        config=OnlineEpisodeConfig(max_turns=5, enforce_subgoal_done_gate=False),
        llm_fn=_llm,
    )
    assert summary["turns_executed"] == 3
    assert summary["blackboard_final"]["vars"]["retry_status"] == "reconciliation_required"
    assert summary["turns"][1]["done_allowed"] is False
    assert "unreconciled_unknown" in str(summary["turns"][1]["governance_note"])
    assert summary["turns"][2]["done_allowed"] is True
    assert summary["actor_done"] is True



def test_payload_hypothesis_preserves_measured_occupancy(monkeypatch) -> None:
    with SiraEvidenceSceneBridge(scene_id="payload_hypothesis", frame_id="world") as bridge:
        frame = _build_synthetic_rgbd_frame()
        bridge.ingest_bundle([frame], turn=1, stride=1, plane_hint={"height_z_m": 0.0, "owner_id": "table"})
        entities = bridge.get_entity_states()["entity_states_3d"]
        eid, entity = next(iter(entities.items()))
        center = np.array(entity["obb"]["center_xyz_m"])
        start = center + [0.15, 0.0, 0.0]
        path = [start.tolist(), (start + [0.05, 0.0, 0.0]).tolist()]
        queries = []
        original_query = bridge.scene.queries.check_clearance

        def capture(query, **kwargs):
            queries.append(query)
            return original_query(query, **kwargs)

        monkeypatch.setattr(bridge.scene.queries, "check_clearance", capture)
        initial_cursor = bridge.latest_cursor
        hypothesis = bridge.check_swept_clearance(path, effector_id="right", held_entity_id=eid)
        assert hypothesis["held_entity_ids_excluded"] == []
        assert queries[-1].held_entity_ids == ()
        assert not queries[-1].exclude_initial_held_volume
        assert np.allclose(queries[-1].held_obb["center_xyz_m"], center - start)
        assert bridge.check_swept_clearance(path, effector_id="right", held_entity_id="missing")["decision"] == "unknown"

        pose = np.eye(4)
        pose[:3, 3] = start
        assert bridge.mark_effector_held("right", entity_id=eid, effector_pose_se3=pose) == eid
        confirmed = bridge.check_swept_clearance(path, effector_id="right", held_entity_id=eid)
        assert confirmed["held_entity_ids_excluded"] == [eid]
        assert queries[-1].held_entity_ids == (eid,)
        assert queries[-1].exclude_initial_held_volume
        historical = bridge.check_swept_clearance(path, effector_id="right", held_entity_id=eid, cursor=initial_cursor)
        assert historical["held_entity_ids_excluded"] == []
        assert not queries[-1].exclude_initial_held_volume


def test_unconfirmed_exclude_entity_ids_authority_boundary_public_mcp() -> None:
    """Authority boundary: caller exclude_entity_ids never bypasses unconfirmed hold, never removes foreign occupancy, and never certifies operational motion via public MCP while preserving confirmed holds."""
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.mcp_protocol import McpClient
    from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle

    def _two_obj_frame() -> CalibratedRGBDFrame:
        h, w = 120, 160
        fx = fy = 160.0
        cx, cy = w / 2.0, h / 2.0
        depth = np.full((h, w), 0.70, dtype=np.float32)
        rgb = np.full((h, w, 3), 210, dtype=np.uint8)
        depth[52:68, 42:58] = 0.60; rgb[52:68, 42:58] = (200, 40, 40)   # left target
        depth[52:68, 96:112] = 0.60; rgb[52:68, 96:112] = (40, 40, 200) # right foreign obstacle
        return CalibratedRGBDFrame(
            camera_id="overhead", rgb_u8=rgb, depth_m=depth,
            intrinsics_3x3=np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
            world_from_camera_4x4=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.70], [0.0, 0.0, 0.0, 1.0]]),
        )

    class _StubHostDriver:
        def __init__(self, eef_xyz: list[float]) -> None:
            self.eef_xyz = list(eef_xyz)
        def get_embodiment_spec(self) -> EmbodimentSpec:
            return EmbodimentSpec(embodiment_id="auth-boundary-stub", frame_id="world", arms=("right",))
        def reset(self, task_id: str, seed: int = 0) -> str:
            return "test"
        def read_raw_sensors(self) -> RawSensorBundle:
            return RawSensorBundle(
                instruction="test", step_id=0, remaining_steps=50,
                eef_poses_by_arm={"right": {"xyz_m": list(self.eef_xyz), "rot_3x3": np.eye(3).tolist()}},
                gripper_widths_by_arm={"right": 0.08},
            )
        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            return ActuatorReceipt(ok=True, status="done", physical_steps=0)
        def verify_episode(self) -> dict[str, Any]:
            return {"passed": False}

    # 1. Single-object arch repro via public MCP (preview_motion & es_check_swept_clearance)
    with SiraEvidenceSceneBridge(scene_id="auth_boundary_mcp", frame_id="world") as bridge:
        bridge.ingest_bundle([_build_synthetic_rgbd_frame()], turn=1, stride=1, plane_hint={"height_z_m": 0.0, "owner_id": "table"})
        eid, entity = next(iter(bridge.get_entity_states()["entity_states_3d"].items()))
        center = np.array(entity["obb"]["center_xyz_m"])
        p_center = [center.tolist(), (center + [0.05, 0.0, 0.0]).tolist()]
        p_off15 = [(center + [0.15, 0.0, 0.0]).tolist(), (center + [0.20, 0.0, 0.0]).tolist()]
        p_free = [(center + [0.16, 0.16, 0.12]).tolist(), (center + [0.20, 0.16, 0.12]).tolist()]

        drv = _StubHostDriver(center.tolist())
        host = SiraCanonicalMcpHost(drv, es_bridge=bridge, include_harness_tools=False)
        srv = host.build_mcp_server()
        client = McpClient(transport="local", local_server=srv)
        client.rpc("initialize", {})

        def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
            _, rep, _ = client.rpc("tools/call", {"name": tool, "arguments": arguments})
            return rep

        # Public MCP preview_motion rejects caller exclude_entity_ids at schema boundary
        r_prev_rej = call("preview_motion", {"arm": "right", "waypoints_xyz_m": p_center, "held_entity_id": eid, "exclude_entity_ids": [eid]})
        assert "error" in r_prev_rej
        # Direct host call also never passes caller exclude_entity_ids through
        d_center = host._handle_preview_motion({"arm": "right", "waypoints_xyz_m": p_center, "held_entity_id": eid, "exclude_entity_ids": [eid]})["swept_clearance"]
        assert d_center["decision"] == "blocked" and d_center["safe_travel_distance_m"] == 0.0 and d_center["held_entity_ids_excluded"] == []
        assert d_center["operational_motion_certified"] is False

        # Public MCP preview_motion without exclusion: blocked/0m at center, unknown/0m at 15cm offset
        r_pm_c = call("preview_motion", {"arm": "right", "waypoints_xyz_m": p_center, "held_entity_id": eid})["result"]["structuredContent"]["swept_clearance"]
        assert r_pm_c["decision"] == "blocked" and r_pm_c["safe_travel_distance_m"] == 0.0 and r_pm_c["held_entity_ids_excluded"] == []
        drv.eef_xyz = (center + [0.15, 0.0, 0.0]).tolist()
        host._latest_sensors = drv.read_raw_sensors()
        r_pm_15 = call("preview_motion", {"arm": "right", "waypoints_xyz_m": p_off15, "held_entity_id": eid})["result"]["structuredContent"]["swept_clearance"]
        assert r_pm_15["decision"] == "unknown" and r_pm_15["safe_travel_distance_m"] == 0.0 and r_pm_15["held_entity_ids_excluded"] == []

        # Public MCP es_check_swept_clearance with unconfirmed exclude_entity_ids=[eid]: NEVER clear
        r_es_c = call("es_check_swept_clearance", {"effector_id": "right", "waypoints": p_center, "held_entity_id": eid, "exclude_entity_ids": [eid]})["result"]["structuredContent"]
        assert r_es_c["decision"] == "blocked" and r_es_c["safe_travel_distance_m"] == 0.0 and r_es_c["held_entity_ids_excluded"] == []
        assert r_es_c["operational_motion_certified"] is False
        r_es_15 = call("es_check_swept_clearance", {"effector_id": "right", "waypoints": p_off15, "held_entity_id": eid, "exclude_entity_ids": [eid]})["result"]["structuredContent"]
        assert r_es_15["decision"] == "unknown" and r_es_15["safe_travel_distance_m"] == 0.0 and r_es_15["held_entity_ids_excluded"] == []
        assert r_es_15["operational_motion_certified"] is False
        # Even on otherwise free path, hypothetical unconfirmed exclusion cannot certify operational motion (never clear)
        r_es_free = call("es_check_swept_clearance", {"effector_id": "right", "waypoints": p_free, "exclude_entity_ids": [eid]})["result"]["structuredContent"]
        assert r_es_free["decision"] == "unknown" and r_es_free["unknown_cause"] == "hypothetical_exclusion_not_certified"
        assert r_es_free["safe_travel_distance_m"] == 0.0 and r_es_free["operational_motion_certified"] is False

        # Confirmed hold path is preserved via both public MCP preview_motion and es_check_swept_clearance
        pose = np.eye(4); pose[:3, 3] = center + [0.15, 0.0, 0.0]
        assert bridge.mark_effector_held("right", entity_id=eid, effector_pose_se3=pose) == eid
        r_pm_ok = call("preview_motion", {"arm": "right", "waypoints_xyz_m": p_off15, "held_entity_id": eid})["result"]["structuredContent"]["swept_clearance"]
        assert r_pm_ok["decision"] == "clear" and r_pm_ok["held_entity_ids_excluded"] == [eid]
        r_es_ok = call("es_check_swept_clearance", {"effector_id": "right", "waypoints": p_off15, "held_entity_id": eid})["result"]["structuredContent"]
        assert r_es_ok["decision"] == "clear" and r_es_ok["held_entity_ids_excluded"] == [eid]

    # 2. Foreign obstacle occupancy is ALWAYS retained even when caller passes exclude_entity_ids=[foreign]
    with SiraEvidenceSceneBridge(scene_id="auth_foreign_retain", frame_id="world") as bridge2:
        bridge2.ingest_bundle([_two_obj_frame()], turn=1, stride=1, plane_hint={"height_z_m": 0.0, "owner_id": "table"})
        ents = sorted(bridge2.get_entity_states()["entity_states_3d"].items(), key=lambda kv: kv[1]["obb"]["center_xyz_m"][0])
        assert len(ents) >= 2
        e_held, st_held = ents[0]
        e_foreign, st_foreign = ents[-1]
        c_held = np.array(st_held["obb"]["center_xyz_m"])
        c_for = np.array(st_foreign["obb"]["center_xyz_m"])
        pose_h = np.eye(4); pose_h[:3, 3] = c_held
        drv2 = _StubHostDriver(c_held.tolist())
        host2 = SiraCanonicalMcpHost(drv2, es_bridge=bridge2, include_harness_tools=False)
        assert bridge2.mark_effector_held("right", entity_id=e_held, effector_pose_se3=pose_h) == e_held
        client2 = McpClient(transport="local", local_server=host2.build_mcp_server())
        client2.rpc("initialize", {})
        _, rep_for, _ = client2.rpc("tools/call", {"name": "es_check_swept_clearance", "arguments": {
            "effector_id": "right", "waypoints": [c_held.tolist(), c_for.tolist()],
            "held_entity_id": e_held, "exclude_entity_ids": [e_foreign],
        }})
        clr_for = rep_for["result"]["structuredContent"]
        assert clr_for["decision"] == "blocked" and clr_for["blocking_entity_id"] == e_foreign
        assert clr_for["operational_motion_certified"] is False

