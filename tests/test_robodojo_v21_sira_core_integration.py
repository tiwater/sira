"""Pure-CPU hard-gate integration tests verifying `benchmarks.robodojo` v2.1 delegates cleanly
to official SIRA stdlib core modules:
  - `sira.trajectory_blending` (`SpeedDynamicsPolicy`, `blend_joint_segments`, `audit_trajectory_dynamics`)
  - `sira.dual_arm_scheduler` (`EffectorWorkspaceSpec`, `select_effector_and_handoff`, `schedule_parallel_effectors`)
  - `sira.execution_guards` (`filter_recovery_candidates_excluding_receptacles`, `build_ambiguous_visual_roi_attachment`, `WorkspaceBounds2D`)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def test_robodojo_v21_blended_step_budget_breakaway_cap_preferred_arm_and_heading_roi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end pure-CPU hard gate:
    1) `detect_objects` exposes `preferred_arm` via `sira.dual_arm_scheduler.select_effector_and_handoff`;
    2) `estimate_heading_axis` auto-renders a zoomed F/B visual disambiguation overlay (`overlay_rendered=True`)
       via `sira.execution_guards.build_ambiguous_visual_roi_attachment`;
    3) Blended `grasp_object` + `place_held_object(retreat_mode='local_backoff')` completes in <= 105 ticks total
       (vs 155-216 ticks in v2.0) AND breakaway joint velocity never exceeds 0.062 rad/tick;
    4) `grasp_object` `top_face_recovery` refuses shifts into a registered receptacle wall via
       `sira.execution_guards.filter_recovery_candidates_excluding_receptacles`;
    5) `move_dual_arms` schedules parallel/staggered dual-arm trajectories via `sira.dual_arm_scheduler`.
    """
    from benchmarks.robodojo.mcp_embodiment import (
        USD_TO_CV,
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(tmp_path / "rd_v21")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)

    def _stub_det(pil_im: Any, queries: Any, threshold: float) -> list[dict[str, Any]]:
        w, h = pil_im.size
        m = np.zeros((h, w), dtype=bool)
        m[205:245, 420:470] = True  # Right side of table -> preferred_arm MUST be 'right'
        return [{"label": "bottle", "score": 0.91, "box": [420.0, 205.0, 470.0, 245.0], "mask": m}]

    vis = CalibratedVisionOwner(root, kin, detector=_stub_det)
    rpc = FakeRoboDojoRPC(kin, tmp_path / "sim_v21", max_steps=600)
    host = RoboDojoBimanualMcpHost(
        robodojo_root=root,
        episode_factory=lambda t, s: RoboDojoEpisodeHandle(rpc, sim_dir=tmp_path / f"ep_{s}", task_id=t, layout_seed=s),
        vision=vis,
        kinematics=kin,
        published_panel_mode=False,
    )
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": args})
        assert "error" not in resp, resp
        return json.loads(resp["result"]["content"][0]["text"])

    # 1. `detect_objects` exposes `preferred_arm`
    det = _call("detect_objects", {"queries": ["bottle"]})
    assert det["count"] == 1
    assert det["objects"][0]["preferred_arm"] == "right", det["objects"][0]

    # 2. `estimate_heading_axis` auto-renders zoomed F/B overlay when ambiguous
    host._latest_overlay_png = None
    hd = _call(
        "estimate_heading_axis",
        {"bbox_px": [175.0, 200.0, 245.0, 240.0], "positive_prompts": ["front"], "negative_prompts": ["back"]},
    )
    assert hd["ambiguous"] is True and hd["overlay_rendered"] is True, hd
    assert host._latest_overlay_png is not None and len(host._latest_overlay_png) > 200

    # 3. Hard step-budget & breakaway velocity gate on blended grasp + place
    seen_breakaway_max: list[float] = []
    orig_blended = kin.plan_blended_waypoint_trajectory

    def _spy_blended(*args: Any, **kwargs: Any) -> Any:
        acts, diag = orig_blended(*args, **kwargs)
        if isinstance(diag, dict):
            phase_max = diag.get("max_observed_step_by_phase") or {}
            if "breakaway" in phase_max:
                seen_breakaway_max.append(float(phase_max["breakaway"]))
        return acts, diag

    monkeypatch.setattr(kin, "plan_blended_waypoint_trajectory", _spy_blended)
    g = _call(
        "grasp_object",
        {
            "arm": "left",
            "x": -0.22,
            "y": -0.12,
            "z": tz + 0.02,
            "in_jaw_yaw_rad": 0.0,
            "use_wrist_cam_servo": False,
            "grip_guard": "none",
        },
    )
    assert g["status"] == "ok", g
    assert seen_breakaway_max and max(seen_breakaway_max) <= 0.062, seen_breakaway_max

    p = _call(
        "place_held_object",
        {
            "arm": "left",
            "target_center_xy_m": [-0.04, -0.08],
            "release_z": tz + 0.03,
            "in_jaw_yaw_rad": 0.0,
            "monitor_held_slip": False,
            "retreat_mode": "local_backoff",
        },
    )
    assert p["status"] == "ok" and p["released"] is True, p
    combined_steps = int(g["executed_steps"]) + int(p["executed_steps"])
    assert combined_steps <= 105, (
        f"Expected blended grasp+place <= 105 ticks, got g={g['executed_steps']} + p={p['executed_steps']} = {combined_steps}"
    )

    # 4. Receptacle-wall recovery exclusion guard inside `grasp_object`
    # Register a box right next to (-0.25, -0.12) at x in [-0.21, 0.04], y in [-0.18, 0.06]
    _call(
        "register_receptacle",
        {
            "receptacle_id": "dest_box",
            "mode": "container",
            "bounds_xy_m": [-0.21, 0.04, -0.18, 0.06],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.10,
        },
    )
    # Fault-inject: descent stalls high (dz >= 8mm) and wrist-cam recovery suggests drifting onto the box wall (-0.19, -0.12)
    orig_tel = kin.eef_telemetry
    stall_triggered = {"n": 0}

    def _mock_stall_tel(arm: str, q: Any, root_m: Any) -> dict[str, Any]:
        out = orig_tel(arm, q, root_m)
        if arm == "left" and stall_triggered["n"] < 1 and abs(out["fingertip_xyz_m"][2] - (tz + 0.02)) < 0.008:
            stall_triggered["n"] += 1
            out = {**out, "fingertip_xyz_m": [out["fingertip_xyz_m"][0], out["fingertip_xyz_m"][1], tz + 0.036]}
        return out

    monkeypatch.setattr(kin, "eef_telemetry", _mock_stall_tel)
    monkeypatch.setattr(
        vis,
        "refine_grasp_with_wrist_cam",
        lambda *_a, **_kw: {"refined": True, "xy_m": [-0.19, -0.12], "z_m": tz + 0.02, "in_jaw_yaw_rad": 0.0, "xy_shift_m": 0.06},
    )
    g_rec = _call(
        "grasp_object",
        {
            "arm": "left",
            "x": -0.25,
            "y": -0.12,
            "z": tz + 0.02,
            "in_jaw_yaw_rad": 0.0,
            "use_wrist_cam_servo": False,
            "grip_guard": "rigid_object",
        },
    )
    monkeypatch.setattr(kin, "eef_telemetry", orig_tel)
    # Recovery MUST refuse drifting onto dest_box wall!
    assert g_rec["top_face_recovery_attempted"] is False, g_rec

    # 5. Synchronized dual-arm motion via official `sira.dual_arm_scheduler.schedule_parallel_effectors`
    dm = _call(
        "move_dual_arms",
        {
            "left_target_xyz": [-0.26, -0.14, tz + 0.14],
            "left_yaw_rad": 0.0,
            "left_gripper": 1.0,
            "right_target_xyz": [0.26, -0.14, tz + 0.14],
            "right_yaw_rad": 0.0,
            "right_gripper": 1.0,
            "allow_stagger_on_collision": True,
        },
    )
    assert dm["status"] == "ok", dm


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision; this case was already failing against the host's pinned evidencescene before the fixture trim (commit f0218d3).")
def test_v21_es43_standing_parallax_reachable_drop_slots_and_mask_register_receptacle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live pure-CPU end-to-end ES v4.3 (`1701aa57`) integration gate via RoboDojo MCP server (no ES mock!):
    1) `es-8o4`: `query_entity_affordances(..., bbox_px=..., parallax_correction=True)` forwards
       `parallax_correction=True` + `entity_mask_by_camera` to live ES v4.3 and recovers the true shaft XY
       on a 16 cm tall standing cylinder under oblique `cam_high` (`base_contact_xy_m`, `standing_axis_xyz`,
       `parallax_corrected=True`, `preferred_arm="left"`).
    2) `es-n91`: `propose_drop_slots` on a receptacle straddling `x=-0.58` runs live ES v4.3 workspace-reach
       filtering (`metrics["reach_filter_applied"] is True`), returning ONLY reachable interior slots (`x >= -0.58`,
       `"left" in reachable_arms`); and a fully unreachable bin fails closed (`decision == "unreachable"`).
    3) `es-n91`: `register_receptacle(query=...)` resolves SAM3 mask -> passes `mask_bool_hw` + `camera_id="cam_high"`
       for live ES v4.3 3D mask hull fit (`fit_source == "mask_rgbd"` when calibrated 3D depth exists, clean
       planar `polygon_xy_m` fallback when monocular/depthless), and explicit rotated `polygon_xy_m` works natively.
    """
    pytest.importorskip("evidencescene")

    from benchmarks.robodojo.mcp_embodiment import (
        USD_TO_CV,
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(tmp_path / "rd_es43")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)

    rpc = FakeRoboDojoRPC(kin, tmp_path / "sim_es43", max_steps=600)
    rpc.request("reset", seed=0)
    obs0 = rpc.request("teacher_observation")
    cam_h, cam_w = np.asarray(obs0["cam_high"]).shape[:2]

    # Calibrated cam_high projection helper (OpenGL/USD -> OpenCV pinhole frame) for exact synthetic 3D clouds & masks
    vis_probe = CalibratedVisionOwner(root, kin, detector=lambda *_a, **_kw: [])
    cam_pose, intrinsic = vis_probe.camera_calibration("cam_high", obs0)
    t_cam_from_world = np.linalg.inv(np.asarray(cam_pose, dtype=np.float64) @ USD_TO_CV)

    def _project_pts_to_mask(pts_xyz: np.ndarray, *, dilate_px: int = 2) -> tuple[np.ndarray, list[float]]:
        pts_h = np.concatenate([pts_xyz, np.ones((len(pts_xyz), 1), dtype=np.float64)], axis=1)
        p_cam = (t_cam_from_world @ pts_h.T).T[:, :3]
        valid = p_cam[:, 2] > 0.05
        p_cam = p_cam[valid]
        uv = (intrinsic @ p_cam.T).T
        us = np.round(uv[:, 0] / uv[:, 2]).astype(int)
        vs = np.round(uv[:, 1] / uv[:, 2]).astype(int)
        in_im = (us >= 0) & (us < cam_w) & (vs >= 0) & (vs < cam_h)
        us, vs = us[in_im], vs[in_im]
        mask = np.zeros((cam_h, cam_w), dtype=bool)
        for du in range(-dilate_px, dilate_px + 1):
            for dv in range(-dilate_px, dilate_px + 1):
                uu = np.clip(us + du, 0, cam_w - 1)
                vv = np.clip(vs + dv, 0, cam_h - 1)
                mask[vv, uu] = True
        ys, xs = np.nonzero(mask)
        return mask, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    # Synthetic 16 cm tall standing cylinder at true shaft center (-0.16, -0.04)
    cyl_cx, cyl_cy, cyl_r = -0.16, -0.04, 0.024
    thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    zs_cyl = np.linspace(tz + 0.005, tz + 0.165, 28)
    cyl_pts = np.array(
        [
            [cyl_cx + cyl_r * np.cos(th), cyl_cy + cyl_r * np.sin(th), z_v]
            for z_v in zs_cyl
            for th in thetas
        ],
        dtype=np.float64,
    )
    # Include cap top surface points and surrounding tabletop points
    top_rs = np.linspace(0.0, cyl_r, 5)
    cap_pts = np.array(
        [
            [cyl_cx + r_v * np.cos(th), cyl_cy + r_v * np.sin(th), tz + 0.165]
            for r_v in top_rs
            for th in thetas[::2]
        ],
        dtype=np.float64,
    )
    tbl_xs = np.linspace(-0.75, 0.40, 58)
    tbl_ys = np.linspace(-0.22, 0.16, 28)
    tx_g, ty_g = np.meshgrid(tbl_xs, tbl_ys, indexing="ij")
    tbl_pts = np.column_stack([tx_g.ravel(), ty_g.ravel(), np.full(tx_g.size, tz, dtype=np.float64)])
    # Keep tabletop points outside cylinder footprint
    tbl_pts = tbl_pts[np.hypot(tbl_pts[:, 0] - cyl_cx, tbl_pts[:, 1] - cyl_cy) > (cyl_r + 0.012)]

    # Synthetic 3D container rim + floor on right side: x in [0.18, 0.34], y in [-0.12, 0.04], rim at tz + 0.08
    box_wall_pts: list[list[float]] = []
    for z_w in np.linspace(tz + 0.015, tz + 0.080, 10):
        for s_w in np.linspace(0.18, 0.34, 18):
            box_wall_pts.append([s_w, -0.12, z_w])
            box_wall_pts.append([s_w, 0.04, z_w])
        for s_w in np.linspace(-0.12, 0.04, 18):
            box_wall_pts.append([0.18, s_w, z_w])
            box_wall_pts.append([0.34, s_w, z_w])
    bx_f, by_f = np.meshgrid(np.linspace(0.19, 0.33, 12), np.linspace(-0.11, 0.03, 12), indexing="ij")
    box_floor_pts = np.column_stack([bx_f.ravel(), by_f.ravel(), np.full(bx_f.size, tz + 0.002, dtype=np.float64)])
    box_3d_pts = np.vstack([np.asarray(box_wall_pts, dtype=np.float64), box_floor_pts])

    cyl_mask, cyl_bbox = _project_pts_to_mask(np.vstack([cyl_pts, cap_pts]), dilate_px=2)
    box_mask, box_bbox = _project_pts_to_mask(box_3d_pts, dilate_px=2)
    # Monocular tray mask on a corner with NO injected depth points
    mono_mask = np.zeros((cam_h, cam_w), dtype=bool)
    mono_mask[310:360, 470:535] = True
    mono_bbox = [470.0, 310.0, 535.0, 360.0]

    def _stub_det(pil_im: Any, queries: Any, threshold: float) -> list[dict[str, Any]]:
        q_join = " ".join(str(q).lower() for q in queries)
        if "cylinder" in q_join or "bottle" in q_join:
            return [{"label": "tall cylinder", "score": 0.94, "box": cyl_bbox, "mask": cyl_mask}]
        if "mono_tray" in q_join:
            return [{"label": "mono_tray", "score": 0.90, "box": mono_bbox, "mask": mono_mask}]
        if "bin" in q_join:
            return [{"label": "bin", "score": 0.92, "box": box_bbox, "mask": box_mask}]
        return []

    vis = CalibratedVisionOwner(root, kin, detector=_stub_det)
    host = RoboDojoBimanualMcpHost(
        robodojo_root=root,
        episode_factory=lambda t, s: RoboDojoEpisodeHandle(rpc, sim_dir=tmp_path / f"ep_{s}", task_id=t, layout_seed=s),
        vision=vis,
        kinematics=kin,
        published_panel_mode=False,
    )
    assert host.es_bridge.available is True
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": args})
        assert "error" not in resp, resp
        return json.loads(resp["result"]["content"][0]["text"])

    # --- 1. ES v4.3 (`es-8o4`) standing-object parallax correction via MCP `query_entity_affordances` ---
    det_cyl = _call("detect_objects", {"queries": ["tall cylinder"]})
    assert det_cyl["count"] == 1

    # Ingest calibrated 3D point cloud into LIVE ES v4.3 AFTER `detect_objects` (cylinder + tabletop + right-side container)
    all_pts = np.vstack([cyl_pts, cap_pts, tbl_pts, box_3d_pts])
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=all_pts,
        extra_mask_hints=[
            {
                "camera_id": "cam_high",
                "mask_bool_hw": cyl_mask,
                "bbox_xyxy": cyl_bbox,
                "hint_id": "cyl_hint",
                "source_id": "sam3_detector",
                "confidence": 0.94,
                "label": "tall cylinder",
            },
            {
                "camera_id": "cam_high",
                "mask_bool_hw": mono_mask,
                "bbox_xyxy": mono_bbox,
                "hint_id": "mono_tray_hint",
                "source_id": "sam3_detector",
                "confidence": 0.90,
                "label": "mono_tray",
            },
        ],
        force=True,
    )

    seen_qea_kwargs: list[dict[str, Any]] = []
    orig_qea = host.es_bridge.query_entity_affordances

    def _spy_qea(eid: str, **kw: Any) -> dict[str, Any]:
        seen_qea_kwargs.append({"entity_id": eid, **kw})
        return orig_qea(eid, **kw)

    monkeypatch.setattr(host.es_bridge, "query_entity_affordances", _spy_qea)
    aff = _call(
        "query_entity_affordances",
        {
            "bbox_px": cyl_bbox,
            "seed_world_xyz_m": [cyl_cx, cyl_cy, tz + 0.08],
            "parallax_correction": True,
        },
    )
    monkeypatch.setattr(host.es_bridge, "query_entity_affordances", orig_qea)

    assert seen_qea_kwargs and seen_qea_kwargs[-1]["parallax_correction"] is True
    assert seen_qea_kwargs[-1]["entity_mask_by_camera"] is not None
    assert "cam_high" in seen_qea_kwargs[-1]["entity_mask_by_camera"]
    assert aff["status"] in ("ok", "ready") and aff["best_proposal"] is not None, aff
    bp = aff["best_proposal"]
    assert bp["parallax_corrected"] is True, bp
    assert bp["base_contact_xy_m"] is not None and len(bp["base_contact_xy_m"]) == 2, bp
    assert bp["standing_axis_xyz"] is not None and len(bp["standing_axis_xyz"]) == 3, bp
    # Parallax-corrected grasp XY MUST track the true shaft center (-0.16, -0.04) within 2.5 cm!
    assert abs(float(bp["grasp_xyz_m"][0]) - cyl_cx) <= 0.025, bp
    assert abs(float(bp["grasp_xyz_m"][1]) - cyl_cy) <= 0.025, bp
    assert "left" in bp["reachable_arms"] and bp["preferred_arm"] == "left", bp

    # --- 2. LIVE ES v4.3 (`es-n91`) native workspace-reach-constrained `propose_drop_slots` ---
    reg_straddle = _call(
        "register_receptacle",
        {
            "receptacle_id": "edge_straddle_bin",
            "mode": "container",
            "bounds_xy_m": [-0.72, -0.44, -0.12, 0.10],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.14,
        },
    )
    assert reg_straddle["status"] == "ok", reg_straddle
    sl_straddle = _call(
        "propose_drop_slots",
        {"region_id": "edge_straddle_bin", "item_footprint_xy_m": [0.06, 0.06]},
    )
    assert sl_straddle["decision"] == "ok" and sl_straddle["best_slot"] is not None, sl_straddle
    assert sl_straddle["metrics"]["reach_filter_applied"] is True, sl_straddle
    for sl in sl_straddle["slots"]:
        sx, sy = float(sl["center_xy_m"][0]), float(sl["center_xy_m"][1])
        assert -0.58 <= sx <= -0.44, sl
        assert -0.12 <= sy <= 0.10, sl
    assert "left" in sl_straddle["best_slot"]["reachable_arms"]
    assert sl_straddle["best_slot"]["preferred_arm"] == "left"

    # Completely out-of-reach (yet visible in cam_high!) bin MUST fail closed natively in ES v4.3 (`decision == "unreachable"`)
    _call(
        "register_receptacle",
        {
            "receptacle_id": "far_unreach_bin",
            "mode": "container",
            "bounds_xy_m": [-0.74, -0.60, -0.10, 0.08],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.14,
        },
    )
    sl_far = _call(
        "propose_drop_slots",
        {"region_id": "far_unreach_bin", "item_footprint_xy_m": [0.06, 0.06]},
    )
    assert sl_far["decision"] == "unreachable", sl_far
    assert sl_far["slots"] == [] and sl_far["best_slot"] is None, sl_far
    assert sl_far["metrics"]["reach_filter_applied"] is True, sl_far

    # --- 3. LIVE ES v4.3 (`es-n91`) mask/query & rotated polygon `register_receptacle` ---
    # 3a. 3D calibrated mask fit (`query="bin"` -> SAM3 mask -> ES v4.3 `mask_bool_hw` + `camera_id="cam_high"`)
    reg_mask3d = _call(
        "register_receptacle",
        {"receptacle_id": "mask_bin_3d", "mode": "container", "query": "bin"},
    )
    assert reg_mask3d["status"] == "ok" and reg_mask3d["decision"] == "registered", reg_mask3d
    rec_m3d = reg_mask3d["receptacle"]
    assert rec_m3d is not None and (rec_m3d.get("metrics") or {}).get("fit_source") == "mask_rgbd", rec_m3d
    assert rec_m3d.get("outer_polygon_xy_m") and rec_m3d.get("interior_polygon_xy_m"), rec_m3d
    ob = rec_m3d["outer_bounds_xy_m"]
    assert 0.14 <= float(ob[0]) <= 0.22 and 0.30 <= float(ob[1]) <= 0.38, rec_m3d
    assert -0.16 <= float(ob[2]) <= -0.08 and 0.00 <= float(ob[3]) <= 0.08, rec_m3d

    # 3b. Monocular depthless mask fallback (`query="mono_tray"` -> calibrated ray-plane projection:
    # ES v4.3-4.9 falls back to `polygon`; ES v4.10+ `es-4b8` handles it natively as `mask_rgbd+calibrated_projection`)
    reg_mono = _call(
        "register_receptacle",
        {"receptacle_id": "mask_bin_mono", "mode": "tray", "query": "mono_tray", "rim_z_m": tz + 0.04},
    )
    assert reg_mono["status"] == "ok" and reg_mono["decision"] == "registered", reg_mono
    rec_mono = reg_mono["receptacle"]
    assert rec_mono is not None and (rec_mono.get("metrics") or {}).get("fit_source") in (
        "polygon",
        "mask_rgbd+calibrated_projection",
    ), rec_mono
    assert rec_mono.get("outer_polygon_xy_m"), rec_mono

    # 3c. Explicit rotated `polygon_xy_m`
    rot_poly = [[0.08, -0.14], [0.20, -0.04], [0.10, 0.08], [-0.02, -0.02]]
    reg_poly = _call(
        "register_receptacle",
        {
            "receptacle_id": "rot_tray",
            "mode": "tray",
            "polygon_xy_m": rot_poly,
            "floor_z_m": tz,
            "rim_z_m": tz + 0.05,
        },
    )
    assert reg_poly["status"] == "ok" and (reg_poly["receptacle"].get("metrics") or {}).get("fit_source") == "polygon", reg_poly
    sl_poly = _call(
        "propose_drop_slots",
        {"region_id": "rot_tray", "item_footprint_xy_m": [0.04, 0.04]},
    )
    assert sl_poly["decision"] == "ok" and sl_poly["best_slot"] is not None, sl_poly
    assert sl_poly["metrics"]["has_interior_polygon"] is True, sl_poly
    assert sl_poly["metrics"]["reach_filter_applied"] is True, sl_poly


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision; this case was already failing against the host's pinned evidencescene before the fixture trim (commit f0218d3).")
def test_v21_es44_stability_slot_tier_reach_aware_6dof_and_overhead_rgb(
    tmp_path: Path,
) -> None:
    """Live pure-CPU end-to-end ES v4.4 (`90809045`) integration gate via RoboDojo MCP server (no ES mock!):
    1) `es-y0l`: `verify_receptacle_stability` distinguishes unoccluded `"stable"`, genuine rigid `"displaced"`
       (with accurate `displacement_xyz_m`), and one-sided clipped / arm-occluded `"occluded"`
       (`displacement_xyz_m=None` + `reobservation_hint`).
    2) `es-dqy`: `propose_drop_slots` strictly ranks `"bare_surface"` ahead of `"stacked_fallback"` via `slot_tier`,
       and `track_step_fast` ephemeral ticks never overwrite `es_bridge.latest_cursor`.
    3) `es-2j2`: `query_entity_affordances` passes ARX X5 reach parameters (`base_xy_m`, `r_vertical_max_m`,
       `max_approach_tilt_rad`) to ES v4.4 and computes pure SE(3) `wrist_pose_se3` via `sira.kinematics_helpers`.
    4) `es-d2w`: `refine_entity_xy_from_overhead_rgb` performs calibrated RGB-only ray-plane XY refinement with
       `fabricated_depth=False`.
    """
    pytest.importorskip("evidencescene")

    from benchmarks.robodojo.mcp_embodiment import (
        USD_TO_CV,
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(tmp_path / "rd_es44")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)

    rpc = FakeRoboDojoRPC(kin, tmp_path / "sim_es44", max_steps=600)
    rpc.request("reset", seed=0)
    obs0 = rpc.request("teacher_observation")
    cam_h, cam_w = np.asarray(obs0["cam_high"]).shape[:2]

    vis_probe = CalibratedVisionOwner(root, kin, detector=lambda *_a, **_kw: [])
    cam_pose, K = vis_probe.camera_calibration("cam_high", obs0)
    t_cw = np.linalg.inv(np.asarray(cam_pose, dtype=np.float64) @ USD_TO_CV)

    def _project_pts_to_mask(pts_xyz: np.ndarray, *, dilate_px: int = 2) -> tuple[np.ndarray, list[float]]:
        pts_h = np.concatenate([pts_xyz, np.ones((len(pts_xyz), 1), dtype=np.float64)], axis=1)
        p_cam = (t_cw @ pts_h.T).T[:, :3]
        p_cam = p_cam[p_cam[:, 2] > 0.05]
        uv = (K @ p_cam.T).T
        us = np.round(uv[:, 0] / uv[:, 2]).astype(int)
        vs = np.round(uv[:, 1] / uv[:, 2]).astype(int)
        in_im = (us >= 0) & (us < cam_w) & (vs >= 0) & (vs < cam_h)
        us, vs = us[in_im], vs[in_im]
        mask = np.zeros((cam_h, cam_w), dtype=bool)
        for du in range(-dilate_px, dilate_px + 1):
            for dv in range(-dilate_px, dilate_px + 1):
                mask[np.clip(vs + dv, 0, cam_h - 1), np.clip(us + du, 0, cam_w - 1)] = True
        ys, xs = np.nonzero(mask)
        return mask, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    def _box_pts(cx: float, cy: float, hx: float = 0.08, hy: float = 0.06, rim_h: float = 0.08) -> np.ndarray:
        pts: list[list[float]] = []
        for zw in np.linspace(tz + 0.015, tz + rim_h, 8):
            for s in np.linspace(cx - hx, cx + hx, 16):
                pts.append([s, cy - hy, zw])
                pts.append([s, cy + hy, zw])
            for s in np.linspace(cy - hy, cy + hy, 14):
                pts.append([cx - hx, s, zw])
                pts.append([cx + hx, s, zw])
        gx, gy = np.meshgrid(np.linspace(cx - hx + 0.01, cx + hx - 0.01, 10), np.linspace(cy - hy + 0.01, cy + hy - 0.01, 8), indexing="ij")
        fl = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, tz + 0.002, dtype=np.float64)])
        return np.vstack([np.asarray(pts, dtype=np.float64), fl])

    # Dynamic container cloud + mask for stability states (stable -> displaced -> clipped)
    box0_cx, box0_cy = 0.06, 0.04
    box0_pts = _box_pts(box0_cx, box0_cy)
    box0_mask, box0_bbox = _project_pts_to_mask(box0_pts)
    box_disp_pts = _box_pts(box0_cx + 0.045, box0_cy)
    box_disp_mask, box_disp_bbox = _project_pts_to_mask(box_disp_pts)
    # Clipped mask: cut off top 45% of box0_mask (simulating arm clipping one edge!)
    box_clip_mask = box0_mask.copy()
    cut_v = int(box0_bbox[1] + 0.45 * (box0_bbox[3] - box0_bbox[1]))
    box_clip_mask[:cut_v, :] = False
    c_ys, c_xs = np.nonzero(box_clip_mask)
    box_clip_bbox = [float(c_xs.min()), float(c_ys.min()), float(c_xs.max()), float(c_ys.max())]

    # Far-edge elongated tool past vertical reach r_vertical_max_m=0.58 from left base (-0.30, -0.45)
    # Centered at (-0.44, 0.14): radial distance ~ 0.606 m > 0.58 m, proximal end extends down to y=0.06 (r=0.529 m!)
    bar_x = np.linspace(-0.46, -0.42, 8)
    bar_y = np.linspace(0.06, 0.22, 24)
    bar_z = np.linspace(tz + 0.005, tz + 0.032, 6)
    bx_g, by_g, bz_g = np.meshgrid(bar_x, bar_y, bar_z, indexing="ij")
    far_bar_pts = np.column_stack([bx_g.ravel(), by_g.ravel(), bz_g.ravel()])
    far_bar_mask, far_bar_bbox = _project_pts_to_mask(far_bar_pts)

    # Tabletop cloud for clean heightfield visibility
    tx, ty = np.meshgrid(np.linspace(-0.60, 0.40, 42), np.linspace(-0.20, 0.24, 24), indexing="ij")
    tbl_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, tz, dtype=np.float64)])

    det_mode = {"box": "stable"}

    def _stub_det(pil_im: Any, queries: Any, threshold: float) -> list[dict[str, Any]]:
        q_join = " ".join(str(q).lower() for q in queries)
        if "bar" in q_join:
            return [{"label": "bar", "score": 0.93, "box": far_bar_bbox, "mask": far_bar_mask}]
        if "box" in q_join:
            if det_mode["box"] == "displaced":
                return [{"label": "box", "score": 0.93, "box": box_disp_bbox, "mask": box_disp_mask}]
            if det_mode["box"] == "clipped":
                return [{"label": "box", "score": 0.91, "box": box_clip_bbox, "mask": box_clip_mask}]
            return [{"label": "box", "score": 0.94, "box": box0_bbox, "mask": box0_mask}]
        return []

    vis = CalibratedVisionOwner(root, kin, detector=_stub_det)
    host = RoboDojoBimanualMcpHost(
        robodojo_root=root,
        episode_factory=lambda t, s: RoboDojoEpisodeHandle(rpc, sim_dir=tmp_path / f"ep_{s}", task_id=t, layout_seed=s),
        vision=vis,
        kinematics=kin,
        published_panel_mode=False,
    )
    assert host.es_bridge.available is True
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": args})
        assert "error" not in resp, resp
        return json.loads(resp["result"]["content"][0]["text"])

    # Ingest initial scene (box0 + far_bar + tabletop) & register `stab_box`
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([box0_pts, far_bar_pts, tbl_pts]),
        force=True,
    )
    reg = _call("register_receptacle", {"receptacle_id": "stab_box", "mode": "container", "query": "box"})
    assert reg["status"] == "ok" and reg["decision"] == "registered", reg

    # --- 1. ES v4.4 (`es-y0l`) `verify_receptacle_stability`: stable -> displaced -> clipped occluded ---
    st_ok = _call("verify_receptacle_stability", {"region_id": "stab_box", "query": "box"})
    assert st_ok["decision"] == "stable", st_ok

    det_mode["box"] = "displaced"
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([box_disp_pts, far_bar_pts, tbl_pts]),
        force=True,
    )
    st_disp = _call("verify_receptacle_stability", {"region_id": "stab_box", "query": "box"})
    assert st_disp["decision"] == "displaced", st_disp
    assert st_disp["displacement_xyz_m"] is not None
    assert abs(float(st_disp["displacement_xyz_m"][0]) - 0.045) <= 0.015, st_disp

    det_mode["box"] = "clipped"
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([box0_pts, far_bar_pts, tbl_pts]),
        force=True,
    )
    st_clip = _call("verify_receptacle_stability", {"region_id": "stab_box", "query": "box"})
    assert st_clip["decision"] == "occluded", st_clip
    assert st_clip["displacement_xyz_m"] is None, st_clip
    assert st_clip["reobservation_hint"] is not None, st_clip

    # --- 2. ES v4.4 (`es-dqy`) `slot_tier` bare-first ordering & ephemeral `track_step_fast` cursor shielding ---
    # Register a cavity with a flat 4 cm block covering the right half and bare floor on the left half
    blk_x, blk_y = np.meshgrid(np.linspace(0.08, 0.20, 12), np.linspace(-0.08, 0.04, 12), indexing="ij")
    blk_pts = np.column_stack([blk_x.ravel(), blk_y.ravel(), np.full(blk_x.size, tz + 0.042, dtype=np.float64)])
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([blk_pts, far_bar_pts, tbl_pts]),
        force=True,
    )
    _call(
        "register_receptacle",
        {
            "receptacle_id": "tier_box",
            "mode": "container",
            "bounds_xy_m": [-0.04, 0.22, -0.10, 0.06],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.14,
        },
    )
    sl_tier = _call(
        "propose_drop_slots",
        {
            "region_id": "tier_box",
            "item_footprint_xy_m": [0.05, 0.05],
            "max_slots": 4,
            "allow_stable_stacking": True,
        },
    )
    assert sl_tier["decision"] == "ok" and sl_tier["best_slot"] is not None, sl_tier
    assert sl_tier["best_slot"]["slot_tier"] == "bare_surface", sl_tier["best_slot"]
    seen_stacked = False
    for sl in sl_tier["slots"]:
        assert sl["slot_tier"] in ("bare_surface", "stacked_fallback"), sl
        if sl["slot_tier"] == "stacked_fallback":
            seen_stacked = True
        else:
            assert not seen_stacked, f"bare_surface appeared after stacked_fallback: {sl_tier['slots']}"

    cur_before_ft = dict(host.es_bridge.latest_cursor or {})
    ft_res = host._track_step_fast_on_obs(host.active_episode, host.active_episode.obs)
    assert ft_res is not None
    assert host.es_bridge.latest_cursor == cur_before_ft, (cur_before_ft, host.es_bridge.latest_cursor)

    # --- 3. ES v4.4 (`es-2j2`) reach-aware 6-DoF grasp synthesis + `sira.kinematics_helpers` SE(3) wrist pose ---
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([far_bar_pts, tbl_pts]),
        extra_mask_hints=[
            {
                "camera_id": "cam_high",
                "mask_bool_hw": far_bar_mask,
                "bbox_xyxy": far_bar_bbox,
                "hint_id": "far_bar_hint",
                "source_id": "sam3_detector",
                "confidence": 0.93,
                "label": "bar",
            }
        ],
        force=True,
    )
    aff_far = _call(
        "query_entity_affordances",
        {
            "bbox_px": far_bar_bbox,
            "seed_world_xyz_m": [-0.44, 0.14, tz + 0.02],
            "arm": "left",
            "max_approach_tilt_rad": 0.55,
        },
    )
    assert aff_far["status"] in ("ok", "ready") and aff_far["best_proposal"] is not None, aff_far
    assert (aff_far.get("metrics") or {}).get("reach_constrained") is True, aff_far
    bp_far = aff_far["best_proposal"]
    assert bp_far["approach_mode"] in ("top_down", "vertical_proximal", "tilted_reach"), bp_far
    if bp_far.get("grasp_pose_4x4") is not None:
        assert bp_far["wrist_pose_se3"] is not None
        assert float(bp_far["wrist_pose_se3"]["tip_roundtrip_error_m"]) < 1e-10

    # --- 4. ES v4.4 (`es-d2w`) RGB-only overhead ray-plane XY refinement (zero fabricated depth) ---
    det_mode["box"] = "stable"
    ref_rgb = _call(
        "refine_entity_xy_from_overhead_rgb",
        {"queries": ["box"], "plane_z_offset_m": 0.015},
    )
    assert ref_rgb["status"] == "ok", ref_rgb
    assert ref_rgb["fabricated_depth"] is False, ref_rgb
    assert ref_rgb["depth_source"] == "calibrated_rgb_ray_plane", ref_rgb
    assert ref_rgb["refined_xy_m"] is not None and len(ref_rgb["refined_xy_m"]) == 2, ref_rgb

    # --- 5. ES v4.4.1 (`es-2zy`) `support_zone` ("table" vs "<region_id>") surfaced on `get_scene_summary` ---
    sc_sum = _call("get_scene_summary", {"include_delta": False})
    assert sc_sum["status"] == "ok" and sc_sum["stereo_verified_entities_3d"], sc_sum
    assert all("support_zone" in ent for ent in sc_sum["stereo_verified_entities_3d"]), sc_sum["stereo_verified_entities_3d"]
    assert any(ent.get("support_zone") == "table" for ent in sc_sum["stereo_verified_entities_3d"]), sc_sum["stereo_verified_entities_3d"]

    # --- 6. ES v4.5 (`es-s9w`) native thin-wall `grasp_mode="rim_pinch"` on a 14 cm wide hollow bowl ---
    bowl_cx, bowl_cy = -0.18, -0.02
    r_out, r_in = 0.070, 0.062  # 14 cm outer diameter (> 8.46 cm ARX X5 jaw span!), 8 mm thin wall
    th_b = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    bowl_pts_list: list[list[float]] = []
    for zw in np.linspace(tz + 0.008, tz + 0.062, 12):
        for rr in (r_in, 0.5 * (r_in + r_out), r_out):
            for th in th_b:
                bowl_pts_list.append([bowl_cx + rr * np.cos(th), bowl_cy + rr * np.sin(th), zw])
    for rr in np.linspace(0.0, r_in - 0.006, 6):
        for th in th_b[::2]:
            bowl_pts_list.append([bowl_cx + rr * np.cos(th), bowl_cy + rr * np.sin(th), tz + 0.006])
    bowl_pts = np.asarray(bowl_pts_list, dtype=np.float64)
    bowl_mask, bowl_bbox = _project_pts_to_mask(bowl_pts, dilate_px=2)
    tbl_no_bowl = tbl_pts[np.hypot(tbl_pts[:, 0] - bowl_cx, tbl_pts[:, 1] - bowl_cy) > (r_out + 0.015)]
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([bowl_pts, tbl_no_bowl]),
        extra_mask_hints=[
            {
                "camera_id": "cam_high",
                "mask_bool_hw": bowl_mask,
                "bbox_xyxy": bowl_bbox,
                "hint_id": "wide_bowl_hint",
                "source_id": "sam3_detector",
                "confidence": 0.95,
                "label": "bowl",
            }
        ],
        force=True,
    )
    aff_rim = _call(
        "query_entity_affordances",
        {
            "bbox_px": bowl_bbox,
            "seed_world_xyz_m": [bowl_cx, bowl_cy, tz + 0.04],
            "arm": "left",
        },
    )
    assert aff_rim["status"] in ("ok", "ready") and aff_rim["best_proposal"] is not None, aff_rim
    bp_rim = aff_rim["best_proposal"]
    assert bp_rim["grasp_mode"] == "rim_pinch", bp_rim
    assert bp_rim["recommended_grip_guard"] == "thin_object", bp_rim
    assert bp_rim["recommended_use_wrist_cam_servo"] is False, bp_rim
    assert bp_rim.get("wall_thickness_m") is not None and float(bp_rim["wall_thickness_m"]) <= 0.03, bp_rim
    assert bp_rim.get("wrist_pose_se3") is not None and float(bp_rim["wrist_pose_se3"]["tip_roundtrip_error_m"]) < 1e-10
    # Verify ARX X5 jaw-closing axis is radial (dot product with radial vector from bowl center -> grasp point ~ 1.0!)
    rad_v = np.array([float(bp_rim["grasp_xyz_m"][0]) - bowl_cx, float(bp_rim["grasp_xyz_m"][1]) - bowl_cy], dtype=float)
    rad_v /= max(float(np.linalg.norm(rad_v)), 1e-6)
    arx_y = float(bp_rim["arx_in_jaw_yaw_rad"])
    arx_close = np.array([-np.sin(arx_y), np.cos(arx_y)], dtype=float)
    assert abs(float(np.dot(rad_v, arx_close))) >= 0.85, (rad_v, arx_close, bp_rim)
