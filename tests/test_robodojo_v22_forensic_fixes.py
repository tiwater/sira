"""Pure-CPU regression tests for RoboDojo v2.2 thin-host fixes (H1 & H2) wired to SIRA Core
`sira-1ic`, `sira-cbh`, `sira-owa`, `sira-ydy` and forward-compatible `es-7x6` hook.

Evidence tier: pure-CPU synthetic/fixture unit & integration tests (zero GPU, zero IsaacSim).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


def _render_projected_polygon_on_rgb(
    shape_hw: tuple[int, int],
    cam_pose: np.ndarray,
    intrinsic: np.ndarray,
    pts_world_3d: np.ndarray,
    *,
    bg_rgb: tuple[int, int, int] = (120, 75, 45),
    fg_rgb: tuple[int, int, int] = (242, 242, 242),
) -> np.ndarray:
    """Render a clean pinhole-projected 3D polygon onto an RGB frame."""
    from benchmarks.robodojo.mcp_embodiment import _pinhole_project

    h, w = shape_hw
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = bg_rgb
    uvs = []
    for pt in pts_world_3d:
        uv = _pinhole_project(np.asarray(pt, dtype=float), cam_pose, intrinsic)
        if uv is not None:
            uvs.append([int(round(float(uv[0]))), int(round(float(uv[1])))])
    if len(uvs) >= 3:
        cv2.fillPoly(rgb, [np.asarray(uvs, dtype=np.int32)], fg_rgb)
    return rgb


def test_h1_wrist_cam_servo_surface_z_parallax_quality_gate_and_clipped_slab(tmp_path: Path) -> None:
    """Verify H1 fixes in `CalibratedVisionOwner.refine_grasp_with_wrist_cam`:
    1) Compact 40mm-tall object with +13mm oblique cam_high parallax + stereo surface Z:
       backprojects onto triangulated `z_surf` and selects true medial center (< 4mm error)
       instead of snapping onto a negative-quality edge/corner candidate or picking up ~9mm parallax.
    2) Wide elongated slab whose back jaw edge is clipped at the wrist image border abstains
       (`refined=False`, `clipped_jaw_edge=True`) rather than shifting -28mm toward the front edge.
    3) Unclipped elongated slab still centers cleanly (`slab_cross_section_centered=True`).
    """
    from benchmarks.robodojo.mcp_embodiment import (
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        _pinhole_project,
    )
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(tmp_path / "rd_h1")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)
    rpc = FakeRoboDojoRPC(kin, tmp_path / "sim_h1", max_steps=400)
    vis = CalibratedVisionOwner(root, kin, detector=None)

    # Move left arm to straight-down hover over (-0.18, -0.07, tz + 0.115) with jaw yaw ~ 1.57
    true_xy = np.array([-0.180, -0.070], dtype=float)
    z_top = tz + 0.040
    z_pinch = tz + 0.014
    q_hover, diag = kin.solve_ik(
        kin.default_roots["left"],
        [float(true_xy[0]), float(true_xy[1] + 0.013), tz + 0.115],
        math.pi / 2.0,
        max_tilt_rad=0.95,
    )
    assert q_hover is not None, diag
    act = np.zeros((1, 14), dtype=np.float32)
    act[0, 0:6] = q_hover.astype(np.float32)
    act[0, 6] = 1.0
    act[0, 13] = 1.0
    rpc.request("chunk_step", actions=act.tolist())
    obs = dict(rpc.request("teacher_observation"))

    w_pose, w_K = vis.camera_calibration("cam_left_wrist", obs)
    h_pose, h_K = vis.camera_calibration("cam_high", obs)

    # 1. Render a 40mm-tall 52mm x 37mm white block top face at z = z_top centered at true_xy
    bx, by = 0.0185, 0.026
    block_top_3d = np.array(
        [
            [true_xy[0] - bx, true_xy[1] - by, z_top],
            [true_xy[0] + bx, true_xy[1] - by, z_top],
            [true_xy[0] + bx, true_xy[1] + by, z_top],
            [true_xy[0] - bx, true_xy[1] + by, z_top],
        ],
        dtype=float,
    )
    obs["cam_left_wrist"] = _render_projected_polygon_on_rgb((480, 640), w_pose, w_K, block_top_3d)
    obs["cam_high"] = _render_projected_polygon_on_rgb((480, 640), h_pose, h_K, block_top_3d)
    head_uv = _pinhole_project(np.array([true_xy[0], true_xy[1], z_top]), h_pose, h_K)
    assert head_uv is not None

    # Nominal xy has +13mm cam_high height-parallax bias in +Y (the exact build_tower T05_L failure mode!)
    res_blk = vis.refine_grasp_with_wrist_cam(
        obs,
        arm="left",
        nominal_xy_m=[float(true_xy[0]), float(true_xy[1] + 0.013)],
        nominal_z_m=z_pinch,
        nominal_yaw_rad=math.pi / 2.0,
        head_uv_px=[float(head_uv[0]), float(head_uv[1])],
        target_query=None,
    )
    assert res_blk["refined"] is True, res_blk
    assert res_blk["stereo_triangulated"] is True, res_blk
    assert res_blk["surface_z_m"] is not None and abs(res_blk["surface_z_m"] - z_top) <= 0.005, res_blk
    err_blk_m = math.hypot(res_blk["xy_m"][0] - true_xy[0], res_blk["xy_m"][1] - true_xy[1])
    assert err_blk_m <= 0.005, f"Expected <=5mm centering on 40mm tall block, got {err_blk_m*1000:.1f}mm: {res_blk}"

    # 2. Clipped wide slab touching top border of cam_left_wrist -> MUST abstain (`clipped_jaw_edge=True`)
    q_slab, _ = kin.solve_ik(
        kin.default_roots["left"],
        [0.0, -0.274, tz + 0.12],
        0.0,
        max_tilt_rad=0.95,
    )
    assert q_slab is not None
    act2 = np.zeros((1, 14), dtype=np.float32)
    act2[0, 0:6] = q_slab.astype(np.float32)
    act2[0, 6] = 1.0
    act2[0, 13] = 1.0
    rpc.request("chunk_step", actions=act2.tolist())
    obs_slab = dict(rpc.request("teacher_observation"))
    ws_pose, ws_K = vis.camera_calibration("cam_left_wrist", obs_slab)
    hs_pose, hs_K = vis.camera_calibration("cam_high", obs_slab)

    # Render a slab extending well past the wrist top/side border so its jaw-axis edge is clipped
    slab_clipped_3d = np.array(
        [
            [-0.12, -0.305, tz + 0.012],
            [+0.12, -0.305, tz + 0.012],
            [+0.12, -0.050, tz + 0.012],
            [-0.12, -0.050, tz + 0.012],
        ],
        dtype=float,
    )
    obs_slab["cam_left_wrist"] = _render_projected_polygon_on_rgb((480, 640), ws_pose, ws_K, slab_clipped_3d)
    obs_slab["cam_high"] = _render_projected_polygon_on_rgb((480, 640), hs_pose, hs_K, slab_clipped_3d)
    res_clip = vis.refine_grasp_with_wrist_cam(
        obs_slab,
        arm="left",
        nominal_xy_m=[0.0, -0.274],
        nominal_z_m=tz + 0.008,
        nominal_yaw_rad=0.0,
        head_uv_px=None,
        target_query=None,
    )
    assert res_clip["refined"] is False and res_clip.get("clipped_jaw_edge") is True, res_clip
    assert res_clip["reason"] == "slab_jaw_edge_clipped_or_occluded", res_clip

    # 3. Fully visible unclipped slab (60mm wide, 160mm long) centered at y=-0.274 -> MUST center cleanly!
    q_slab_hi, _ = kin.solve_ik(
        kin.default_roots["left"],
        [0.0, -0.274, tz + 0.18],
        0.0,
        max_tilt_rad=0.95,
    )
    assert q_slab_hi is not None
    act3 = np.zeros((1, 14), dtype=np.float32)
    act3[0, 0:6] = q_slab_hi.astype(np.float32)
    act3[0, 6] = 1.0
    act3[0, 13] = 1.0
    rpc.request("chunk_step", actions=act3.tolist())
    obs_unclip = dict(rpc.request("teacher_observation"))
    wu_pose, wu_K = vis.camera_calibration("cam_left_wrist", obs_unclip)
    hu_pose, hu_K = vis.camera_calibration("cam_high", obs_unclip)
    slab_clean_3d = np.array(
        [
            [-0.08, -0.304, tz + 0.012],
            [+0.08, -0.304, tz + 0.012],
            [+0.08, -0.244, tz + 0.012],
            [-0.08, -0.244, tz + 0.012],
        ],
        dtype=float,
    )
    obs_unclip["cam_left_wrist"] = _render_projected_polygon_on_rgb((480, 640), wu_pose, wu_K, slab_clean_3d)
    obs_unclip["cam_high"] = _render_projected_polygon_on_rgb((480, 640), hu_pose, hu_K, slab_clean_3d)
    res_clean = vis.refine_grasp_with_wrist_cam(
        obs_unclip,
        arm="left",
        nominal_xy_m=[0.0, -0.264],  # +10mm nominal error
        nominal_z_m=tz + 0.012,
        nominal_yaw_rad=0.0,
        head_uv_px=None,
        target_query=None,
    )
    assert res_clean["refined"] is True and res_clean["slab_cross_section_centered"] is True, res_clean
    assert abs(res_clean["xy_m"][1] - (-0.274)) <= 0.004, res_clean


def test_h2_se2_centered_heading_lift_slip_guard_blending_and_es7x6_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify H2 thin-host wiring to SIRA Core (`sira-cbh`, `sira-owa`, `sira-1ic`) + `es-7x6` hook:
    1) `place_held_object` with `target_heading_rad` + `pick_heading_rad` + `pick_jaw_yaw_rad` and
       `pick_point_xy_m=None` (centered grasp) applies exact heading rotation (`se2_placement_mode='headed_centered'`),
       and partial/inconsistent SE(2) args fail closed with `limit_refusal` (`physical_steps=0`).
    2) `grasp_object` delegates to `evaluate_lift_slip_stability`:
       - `55.8mm -> 42.3mm` collapse fails closed (`grasp_verified=False`, `grasp_stability='unstable_slip'`,
         `recommend_regrasp=True`, `carry_speed_scale=0.35`, no mid-air drop reopen).
       - `56.0mm -> 50.0mm` marginal slip sets `grasp_stability='marginal_slip'`, `carry_speed_scale=0.55`,
         and derates `place_held_object` `held_carry` step speed automatically, resetting to `1.0` after release.
    3) `plan_blended_waypoint_trajectory` exposes bounded `max_observed_accel_by_phase` (`<= 0.036` held).
    4) `preview_motion` forwards `exclude_entity_ids`/`exclude_goal_radius_m` when supported by ES bridge
       and ignores `collision_phase='terminal_target'` while strictly blocking `collision_phase='transit'`.
    5) `sira.sandbox.validate_policy_ast` accepts `place.get('halt_reason')`, `g.get('grasp_stability')`,
       `parts.get('parts')` and rejects `parts.get('objects')`.
    """
    from benchmarks.robodojo.mcp_embodiment import (
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.manipulation_contract import wrap_angle_rad
    from sira.mcp_protocol import McpClient
    from sira.sandbox import check_mcp_policy_ast
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(tmp_path / "rd_h2")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)
    vis = CalibratedVisionOwner(root, kin, detector=None)
    rpc = FakeRoboDojoRPC(kin, tmp_path / "sim_h2", max_steps=800)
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

    # 1a. Centered-grasp heading rotation (exact pack_objects_into_box T02 sneaker parameters!)
    pick_heading = -1.01535
    target_heading = -math.pi
    pick_jaw = -1.1027
    expected_drop_yaw = wrap_angle_rad(pick_jaw + wrap_angle_rad(target_heading - pick_heading))
    p_centered = _call(
        "place_held_object",
        {
            "arm": "right",
            "target_center_xy_m": [0.12, -0.06],
            "release_z": tz + 0.04,
            "target_heading_rad": target_heading,
            "pick_heading_rad": pick_heading,
            "pick_jaw_yaw_rad": pick_jaw,
            "monitor_held_slip": False,
            "retreat_mode": "none",
        },
    )
    assert p_centered["status"] == "ok" and p_centered["released"] is True, p_centered
    assert p_centered["se2_placement_mode"] == "headed_centered", p_centered
    assert p_centered["halted_early"] is False and p_centered["halt_reason"] == "", p_centered
    assert p_centered["applied_lever_arm_xy_m"] == [0.0, 0.0], p_centered
    assert abs(wrap_angle_rad(p_centered["drop_jaw_yaw_rad"] - expected_drop_yaw)) < 1e-3, (
        f"Expected drop_jaw_yaw={expected_drop_yaw:.4f}, got {p_centered['drop_jaw_yaw_rad']}"
    )

    # 1b. Fail-closed on partial lever-arm or missing pick_heading_rad (0 physical steps!)
    p_bad_partial = _call(
        "place_held_object",
        {
            "arm": "right",
            "target_center_xy_m": [0.12, -0.06],
            "release_z": tz + 0.04,
            "pick_point_xy_m": [0.20, -0.10],
        },
    )
    assert p_bad_partial["status"] == "limit_refusal" and p_bad_partial["physical_steps"] == 0, p_bad_partial
    p_bad_heading = _call(
        "place_held_object",
        {
            "arm": "right",
            "target_center_xy_m": [0.12, -0.06],
            "release_z": tz + 0.04,
            "target_heading_rad": -math.pi,
        },
    )
    assert p_bad_heading["status"] == "limit_refusal" and p_bad_heading["physical_steps"] == 0, p_bad_heading

    # 2a. Post-lift aperture collapse (`55.8mm -> 42.3mm`, exact cover_blocks T02 failure!)
    orig_get_state = host.get_robot_state
    width_seq: list[float] = []

    def _mock_state_widths() -> dict[str, Any]:
        st = orig_get_state()
        if width_seq:
            w_val = width_seq.pop(0)
            st = json.loads(json.dumps(st))
            st["arms"]["left"]["finger_width_m"] = w_val
        return st

    monkeypatch.setattr(host, "get_robot_state", _mock_state_widths)
    reopen_calls: list[str] = []
    orig_grip = host._exec_gripper_in_composite

    def _spy_grip(ep: Any, *, arm: str, open_ratio: float, hold_steps: int | None = None, req_prefix: str) -> int:
        if "reopen" in req_prefix:
            reopen_calls.append(req_prefix)
        return orig_grip(ep, arm=arm, open_ratio=open_ratio, hold_steps=hold_steps, req_prefix=req_prefix)

    monkeypatch.setattr(host, "_exec_gripper_in_composite", _spy_grip)
    # Sequence inside grasp_object: rob_closed (0.0558), rob_mid (0.0423), rob final (0.0423)
    width_seq[:] = [0.0558, 0.0423, 0.0423]
    g_slip = _call(
        "grasp_object",
        {
            "arm": "left",
            "x": -0.22,
            "y": -0.14,
            "z": tz + 0.025,
            "in_jaw_yaw_rad": 1.57,
            "use_wrist_cam_servo": False,
            "grip_guard": "non_empty",
        },
    )
    assert g_slip["grasp_verified"] is False, g_slip
    assert g_slip["grasp_stability"] == "unstable_slip", g_slip
    assert g_slip["recommend_regrasp"] is True, g_slip
    assert abs(g_slip["lift_slip_delta_m"] - 0.0135) < 1e-4, g_slip
    assert abs(g_slip["carry_speed_scale"] - 0.35) < 1e-4, g_slip
    assert g_slip["failure_reason"].startswith("post_lift_aperture_collapse"), g_slip
    assert not reopen_calls, f"Must not reopen mid-air when fw_lift=42.3mm (>1.2mm): {reopen_calls}"

    # 2b. Marginal slip (`56.0mm -> 50.0mm`) -> certifies with carry_speed_scale=0.55 and derates carry speed!
    width_seq[:] = [0.0560, 0.0500, 0.0500]
    g_marg = _call(
        "grasp_object",
        {
            "arm": "left",
            "x": -0.22,
            "y": -0.14,
            "z": tz + 0.025,
            "in_jaw_yaw_rad": 1.57,
            "use_wrist_cam_servo": False,
            "grip_guard": "non_empty",
        },
    )
    assert g_marg["grasp_verified"] is True, g_marg
    assert g_marg["grasp_stability"] == "marginal_slip", g_marg
    assert abs(g_marg["carry_speed_scale"] - 0.55) < 1e-4, g_marg

    seen_scales: list[float] = []
    seen_held_caps: list[float] = []
    seen_held_accels: list[float] = []
    orig_blend = kin.plan_blended_waypoint_trajectory

    def _spy_blend(*args: Any, **kwargs: Any) -> Any:
        seen_scales.append(float(kwargs.get("carry_speed_scale", 1.0)))
        acts, diag = orig_blend(*args, **kwargs)
        if isinstance(diag, dict):
            ms = diag.get("max_observed_step_by_phase") or {}
            ma = diag.get("max_observed_accel_by_phase") or {}
            if "held_carry" in ms:
                seen_held_caps.append(float(ms["held_carry"]))
            if "held_carry" in ma:
                seen_held_accels.append(float(ma["held_carry"]))
        return acts, diag

    monkeypatch.setattr(kin, "plan_blended_waypoint_trajectory", _spy_blend)
    monkeypatch.setattr(host, "get_robot_state", orig_get_state)
    p_marg = _call(
        "place_held_object",
        {
            "arm": "left",
            "target_center_xy_m": [-0.08, -0.10],
            "release_z": tz + 0.03,
            "in_jaw_yaw_rad": 1.57,
            "monitor_held_slip": False,
            "retreat_mode": "none",
        },
    )
    assert p_marg["status"] == "ok" and p_marg["released"] is True, p_marg
    assert any(abs(s - 0.55) < 1e-4 for s in seen_scales), seen_scales
    assert seen_held_caps and max(seen_held_caps) <= 0.13 * 0.55 + 0.002, seen_held_caps
    assert seen_held_accels and max(seen_held_accels) <= 0.036, seen_held_accels
    assert host.active_episode.last_grasp_carry_speed_scale["left"] == 1.0

    # 3. `preview_motion` version-safe `es-7x6` hook (terminal_target vs transit + legacy bridge compat)
    class _FakeESBridgeV410:
        available = True
        has_ingested = True

        def __init__(self, phase: str) -> None:
            self.phase = phase
            self.last_kwargs: dict[str, Any] = {}

        def check_swept_clearance(
            self,
            waypoints: Any,
            *,
            capsules: Any = None,
            effector_id: str = "",
            exclude_support_plane_m: float = 0.012,
            support_plane_z_m: float = 0.765,
            robot_link_capsules_world: Any = None,
            unknown_policy: str = "conservative",
            step_m: float = 0.012,
            exclude_entity_ids: Any = (),
            exclude_goal_radius_m: float | None = None,
            exclude_target_xyz_m: Any = None,
        ) -> dict[str, Any]:
            self.last_kwargs = {
                "exclude_entity_ids": list(exclude_entity_ids),
                "exclude_goal_radius_m": exclude_goal_radius_m,
                "exclude_target_xyz_m": exclude_target_xyz_m,
            }
            return {
                "decision": "blocked",
                "collision_phase": self.phase,
                "blocking_entity_id": "res_0013",
                "first_blocking_xyz_m": [-0.20, -0.14, tz + 0.03],
                "min_clearance_m": -0.004,
            }

        def verify_tool_tip_clearance(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"decision": "clear", "state": "clear"}

    monkeypatch.setattr(host, "_sync_evidencescene", lambda *_a, **_kw: {})
    b_term = _FakeESBridgeV410("terminal_target")
    monkeypatch.setattr(host, "es_bridge", b_term)
    prev_term = _call(
        "preview_motion",
        {
            "arm": "left",
            "x": -0.20,
            "y": -0.14,
            "z": tz + 0.03,
            "gripper": 1.0,
            "exclude_entity_ids": ["res_0013"],
            "exclude_goal_radius_m": 0.05,
            "render_overlay": False,
        },
    )
    assert prev_term["feasible"] is True and prev_term["clean"] is True, prev_term
    assert prev_term["obstacle_hits"] == [], prev_term
    assert b_term.last_kwargs["exclude_entity_ids"] == ["res_0013"]
    assert abs(float(b_term.last_kwargs["exclude_goal_radius_m"]) - 0.05) < 1e-6
    assert b_term.last_kwargs["exclude_target_xyz_m"] == [-0.20, -0.14, tz + 0.03]

    b_transit = _FakeESBridgeV410("transit")
    monkeypatch.setattr(host, "es_bridge", b_transit)
    prev_tr = _call(
        "preview_motion",
        {
            "arm": "left",
            "x": -0.20,
            "y": -0.14,
            "z": tz + 0.03,
            "gripper": 1.0,
            "render_overlay": False,
        },
    )
    assert prev_tr["feasible"] is True and prev_tr["clean"] is False, prev_tr
    assert len(prev_tr["obstacle_hits"]) == 1 and prev_tr["obstacle_hits"][0]["collision_phase"] == "transit"

    # 4. AST outputSchema validation (eliminating gate6-v21 T07/T08 rejections)
    _, list_resp, _ = client.rpc("tools/list", {})
    tools_catalog = list_resp["result"]["tools"]
    allowed_names = [t["name"] for t in tools_catalog]
    good_src = """
def run_policy(mcp, params):
    parts = mcp.detect_object_parts(bbox_px=[10, 10, 80, 80], part_queries=["head"])
    p_list = parts.get("parts") or []
    g = mcp.grasp_object(arm="left", x=-0.2, y=-0.1, z=0.79, in_jaw_yaw_rad=0.0)
    stab = g.get("grasp_stability")
    re = g.get("recommend_regrasp")
    pl = mcp.place_held_object(arm="left", target_center_xy_m=[0.0, -0.1], release_z=0.80)
    hr = pl.get("halt_reason")
    mode = pl.get("se2_placement_mode")
    return {"done": False, "summary": f"{len(p_list)} {stab} {re} {hr} {mode}", "working_memory": {}, "next_focus": "ok"}
"""
    chk_good = check_mcp_policy_ast(good_src, allowed_tools=allowed_names, tools=tools_catalog)
    assert chk_good["compliant"] is True, chk_good

    bad_src = """
def run_policy(mcp, params):
    parts = mcp.detect_object_parts(bbox_px=[10, 10, 80, 80], part_queries=["head"])
    bad = parts.get("objects")
    return {"done": False, "summary": str(bad), "working_memory": {}, "next_focus": "ok"}
"""
    chk_bad = check_mcp_policy_ast(bad_src, allowed_tools=allowed_names, tools=tools_catalog)
    assert chk_bad["compliant"] is False, f"Expected AST schema validator to reject invalid `objects` key: {chk_bad}"


def test_v22_es410_sparse_receptacle_recessed_cone_guard_and_swept_goal_exclusion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live pure-CPU end-to-end ES v4.10 (`da739d94`) integration gate via RoboDojo MCP (no ES mock!):
    1) `es-4b8`: sparse 1-corner stereo wall inside a container mask fuses calibrated mask projection
       (`fit_source == "mask_rgbd+calibrated_projection"`, `partial_3d_coverage=True`, full opening span
       preserved, no 4.8cm sliver collapse), and recessed containers (`floor_z_m < support_plane_z_m`)
       preserve `recessed_container=True` and full cavity height `>= 0.30m`.
    2) `es-q56`: standing bottle mask whose sparse-stereo points sit displaced outside the mask
       base-to-top cone fails closed (`decision == "unknown"`) with populated `reobservation_hint`
       (never certifying `decision == "ready"` in empty air!).
    3) `es-7x6`: `preview_motion` approaching the target standing bottle with open jaws succeeds cleanly
       (`clean=True`, `excluded_goal_voxel_count > 0`) while a genuine mid-transit obstacle blocks with
       `collision_phase == "transit"`.
    """
    es = pytest.importorskip("evidencescene")
    import inspect

    from benchmarks.robodojo.mcp_embodiment import (
        USD_TO_CV,
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    if "exclude_goal_radius_m" not in inspect.signature(SiraEvidenceSceneBridge.check_swept_clearance).parameters:
        pytest.skip("SiraEvidenceSceneBridge lacks es-7x6 parameters")
    # Skip only if pinned ES is pre-v4.10 (lacks es-7x6 SceneQueries.swept_clearance exclude_goal_radius_m)
    from evidencescene.client.scene_client import SceneQueries

    sq_fn = getattr(SceneQueries, "check_clearance", getattr(SceneQueries, "swept_clearance", None))
    if sq_fn is None or "exclude_goal_radius_m" not in inspect.signature(sq_fn).parameters:
        pytest.skip(f"EvidenceScene {getattr(es, '__version__', '?')} is pre-v4.10")

    root = _write_robodojo_fixture(tmp_path / "rd_es410")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)

    rpc = FakeRoboDojoRPC(kin, tmp_path / "sim_es410", max_steps=600)
    rpc.request("reset", seed=0)
    obs0 = rpc.request("teacher_observation")
    cam_h, cam_w = np.asarray(obs0["cam_high"]).shape[:2]

    vis_probe = CalibratedVisionOwner(root, kin, detector=lambda *_a, **_kw: [])
    cam_pose, intrinsic = vis_probe.camera_calibration("cam_high", obs0)
    t_cam_from_world = np.linalg.inv(np.asarray(cam_pose, dtype=np.float64) @ USD_TO_CV)

    def _proj_mask(pts_xyz: np.ndarray, *, dilate_px: int = 2) -> tuple[np.ndarray, list[float]]:
        pts_h = np.concatenate([pts_xyz, np.ones((len(pts_xyz), 1), dtype=np.float64)], axis=1)
        p_cam = (t_cam_from_world @ pts_h.T).T[:, :3]
        p_cam = p_cam[p_cam[:, 2] > 0.05]
        uv = (intrinsic @ p_cam.T).T
        us = np.round(uv[:, 0] / uv[:, 2]).astype(int)
        vs = np.round(uv[:, 1] / uv[:, 2]).astype(int)
        ok = (us >= 0) & (us < cam_w) & (vs >= 0) & (vs < cam_h)
        us, vs = us[ok], vs[ok]
        m = np.zeros((cam_h, cam_w), dtype=bool)
        for du in range(-dilate_px, dilate_px + 1):
            for dv in range(-dilate_px, dilate_px + 1):
                m[np.clip(vs + dv, 0, cam_h - 1), np.clip(us + du, 0, cam_w - 1)] = True
        ys, xs = np.nonzero(m)
        return m, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    # 1. Sparse 1-corner stereo wall inside a 22x22cm container mask (`es-4b8`)
    full_box_pts: list[list[float]] = []
    for z_w in np.linspace(tz + 0.01, tz + 0.12, 8):
        for s_w in np.linspace(0.06, 0.28, 22):
            full_box_pts.append([s_w, -0.14, z_w])
            full_box_pts.append([s_w, 0.08, z_w])
        for s_w in np.linspace(-0.14, 0.08, 22):
            full_box_pts.append([0.06, s_w, z_w])
            full_box_pts.append([0.28, s_w, z_w])
    full_box_mask_raw, full_box_bbox = _proj_mask(np.asarray(full_box_pts, dtype=np.float64), dilate_px=2)
    from scipy import ndimage as _ndi

    full_box_mask = np.asarray(_ndi.binary_fill_holes(full_box_mask_raw), dtype=bool)
    sparse_corner_pts = np.array(
        [
            [x, y, z]
            for x in np.linspace(0.06, 0.095, 6)
            for y in np.linspace(-0.14, -0.09, 6)
            for z in np.linspace(tz + 0.03, tz + 0.11, 5)
        ],
        dtype=np.float64,
    )

    # 2. Standing bottle mask at (-0.16, -0.04) + displaced stereo cluster +15cm behind along cam_high ray (`es-q56`)
    cyl_cx, cyl_cy, cyl_r = -0.16, -0.04, 0.024
    thetas = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    cyl_true_pts = np.array(
        [
            [cyl_cx + cyl_r * np.cos(th), cyl_cy + cyl_r * np.sin(th), z]
            for z in np.linspace(tz + 0.005, tz + 0.18, 20)
            for th in thetas
        ],
        dtype=np.float64,
    )
    cyl_mask, cyl_bbox = _proj_mask(cyl_true_pts, dilate_px=2)
    displaced_pts = np.array(
        [
            [cyl_cx - 0.02 + 0.02 * np.cos(th), cyl_cy + 0.15 + 0.02 * np.sin(th), z]
            for z in np.linspace(tz + 0.13, tz + 0.17, 6)
            for th in thetas
        ],
        dtype=np.float64,
    )

    tx, ty = np.meshgrid(np.linspace(-0.70, 0.45, 52), np.linspace(-0.24, 0.20, 24), indexing="ij")
    tbl_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, tz, dtype=np.float64)])
    # Opaque box occludes tabletop rays behind it in cam_high (no x-ray tabletop depth inside sparse_box mask!)
    tbl_h = np.concatenate([tbl_pts, np.ones((len(tbl_pts), 1), dtype=np.float64)], axis=1)
    tbl_cam = (t_cam_from_world @ tbl_h.T).T[:, :3]
    tbl_uv = (intrinsic @ tbl_cam.T).T
    tbl_u = np.round(tbl_uv[:, 0] / np.maximum(tbl_uv[:, 2], 1e-6)).astype(int)
    tbl_v = np.round(tbl_uv[:, 1] / np.maximum(tbl_uv[:, 2], 1e-6)).astype(int)
    in_im_t = (tbl_cam[:, 2] > 0.05) & (tbl_u >= 0) & (tbl_u < cam_w) & (tbl_v >= 0) & (tbl_v < cam_h)
    occ_by_box = np.zeros(len(tbl_pts), dtype=bool)
    occ_by_box[in_im_t] = full_box_mask[tbl_v[in_im_t], tbl_u[in_im_t]]
    tbl_pts_sparse = tbl_pts[~occ_by_box]

    def _stub_det(pil_im: Any, queries: Any, threshold: float) -> list[dict[str, Any]]:
        qj = " ".join(str(q).lower() for q in queries)
        if "sparse_box" in qj:
            return [{"label": "sparse_box", "score": 0.93, "box": full_box_bbox, "mask": full_box_mask}]
        if "bottle" in qj:
            return [{"label": "bottle", "score": 0.94, "box": cyl_bbox, "mask": cyl_mask}]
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

    # Ingest sparse corner + displaced bottle + tabletop with foreground mask hints (matches real RoboDojo pipeline)
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([sparse_corner_pts, displaced_pts, tbl_pts_sparse]),
        extra_mask_hints=[
            {
                "camera_id": "cam_high",
                "mask_bool_hw": full_box_mask,
                "bbox_xyxy": full_box_bbox,
                "hint_id": "sparse_box_hint",
                "source_id": "sam3_detector",
                "confidence": 0.93,
                "label": "sparse_box",
            },
            {
                "camera_id": "cam_high",
                "mask_bool_hw": cyl_mask,
                "bbox_xyxy": cyl_bbox,
                "hint_id": "bottle_hint",
                "source_id": "sam3_detector",
                "confidence": 0.94,
                "label": "bottle",
            },
        ],
        force=True,
    )

    # --- 1a. `es-4b8`: sparse-stereo partial-hull fusion prevents 4.8cm sliver collapse ---
    # Simulate a low-texture cardboard box whose stereo triangulator only finds 1 corner wall (`sparse_corner_pts`)
    orig_collect_stereo = vis.collect_stereo_points_for_bboxes
    monkeypatch.setattr(vis, "collect_stereo_points_for_bboxes", lambda *_a, **_kw: np.empty((0, 3), dtype=np.float64))
    reg_sparse = _call(
        "register_receptacle",
        {"receptacle_id": "sparse_box", "query": "sparse_box", "mode": "container"},
    )
    monkeypatch.setattr(vis, "collect_stereo_points_for_bboxes", orig_collect_stereo)
    assert reg_sparse["status"] == "ok" and reg_sparse["decision"] == "registered", reg_sparse
    rec_sp = reg_sparse["receptacle"]
    m_sp = rec_sp.get("metrics") or {}
    assert m_sp.get("partial_3d_coverage") is True, rec_sp
    assert m_sp.get("mask_projection_fused") is True, rec_sp
    assert m_sp.get("fit_source") == "mask_rgbd+calibrated_projection", rec_sp
    assert m_sp.get("reobservation_hint") is not None, rec_sp
    assert m_sp.get("fabricated_depth") is False, rec_sp
    ob_sp = rec_sp["outer_bounds_xy_m"]
    assert (float(ob_sp[1]) - float(ob_sp[0])) >= 0.16, f"Sparse box X collapsed: {ob_sp}"
    assert (float(ob_sp[3]) - float(ob_sp[2])) >= 0.16, f"Sparse box Y collapsed: {ob_sp}"

    # --- 1b. `es-4b8`: recessed container (`floor_z < table_z`) preserves deep cavity height ---
    reg_recess = _call(
        "register_receptacle",
        {
            "receptacle_id": "recessed_dustbin",
            "mode": "container",
            "bounds_xy_m": [-0.52, -0.34, -0.10, 0.08],
            "floor_z_m": tz - 0.35,
        },
    )
    assert reg_recess["status"] == "ok" and reg_recess["decision"] == "registered", reg_recess
    rec_rc = reg_recess["receptacle"]
    assert float(rec_rc["floor_z_m"]) <= tz - 0.30, rec_rc
    assert float(rec_rc["rim_z_m"]) >= tz - 0.01, rec_rc
    assert float(rec_rc["cavity_height_m"]) >= 0.30, rec_rc
    assert (rec_rc.get("metrics") or {}).get("recessed_container") is True, rec_rc

    # --- 2. `es-q56`: standing bottle mask vs displaced sparse-stereo points fails closed with reobservation_hint ---
    _call("detect_objects", {"queries": ["bottle"]})
    aff_bad = _call(
        "query_entity_affordances",
        {
            "bbox_px": cyl_bbox,
            "seed_world_xyz_m": [cyl_cx - 0.02, cyl_cy + 0.15, tz + 0.15],
            "parallax_correction": True,
        },
    )
    assert aff_bad["decision"] == "unknown", aff_bad
    assert aff_bad["best_proposal"] is None, aff_bad
    assert aff_bad["reobservation_hint"] is not None, aff_bad
    assert len(aff_bad["reobservation_hint"].get("recommended_viewpoint_xyz_m") or ()) == 3, aff_bad

    # --- 3. `es-7x6`: `preview_motion` terminal grasp-target exclusion vs genuine mid-transit obstacle ---
    # 3a. Target bottle at (-0.16, -0.04) approached at top grasp Z (tz + 0.16) with open jaws -> CLEAN!
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([cyl_true_pts, tbl_pts]),
        force=True,
    )
    pm_tgt = _call(
        "preview_motion",
        {
            "arm": "left",
            "x": cyl_cx,
            "y": cyl_cy,
            "z": tz + 0.16,
            "in_jaw_yaw_rad": 0.0,
            "gripper": 1.0,
            "gripper_phase": "before_descent",
            "render_overlay": False,
        },
    )
    assert pm_tgt["feasible"] is True and pm_tgt["clean"] is True, pm_tgt
    sc_tgt = pm_tgt["swept_clearance"]
    assert sc_tgt["decision"] == "clear", sc_tgt
    assert int((sc_tgt.get("metrics") or {}).get("excluded_goal_voxel_count") or 0) > 0, sc_tgt
    assert abs(float((sc_tgt.get("metrics") or {}).get("exclude_goal_radius_m") or 0.0) - 0.045) < 1e-6, sc_tgt

    # 3b. Genuine mid-transit pillar midway along the arm's approach path -> BLOCKED (`collision_phase == "transit"`)!
    st_arm = _call("get_robot_state", {})
    cur_l = st_arm["arms"]["left"]["fingertip_xyz_m"]
    mid_x = 0.5 * (float(cur_l[0]) + cyl_cx)
    mid_y = 0.5 * (float(cur_l[1]) + cyl_cy)
    pillar_pts = np.array(
        [
            [mid_x + 0.03 * np.cos(th), mid_y + 0.03 * np.sin(th), z]
            for z in np.linspace(tz + 0.01, tz + 0.28, 28)
            for th in thetas
        ],
        dtype=np.float64,
    )
    host._sync_evidencescene(
        host.active_episode,
        stereo_points_xyz=np.vstack([cyl_true_pts, pillar_pts, tbl_pts]),
        force=True,
    )
    pm_blk = _call(
        "preview_motion",
        {
            "arm": "left",
            "x": cyl_cx,
            "y": cyl_cy,
            "z": tz + 0.16,
            "in_jaw_yaw_rad": 0.0,
            "gripper": 1.0,
            "gripper_phase": "before_descent",
            "render_overlay": False,
        },
    )
    assert pm_blk["feasible"] is True and pm_blk["clean"] is False, pm_blk
    sc_blk = pm_blk["swept_clearance"]
    assert sc_blk["decision"] == "blocked", sc_blk
    assert sc_blk["collision_phase"] == "transit", sc_blk
    assert pm_blk["obstacle_hits"] and pm_blk["obstacle_hits"][0]["collision_phase"] == "transit", pm_blk
