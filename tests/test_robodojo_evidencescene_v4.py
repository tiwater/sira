"""Live EvidenceScene v4.0.0 GA Pillars 1-5 CPU integration tests via unified `SiraEvidenceSceneBridge`."""
from __future__ import annotations

from typing import Any

import numpy as np

from benchmarks.robodojo.mcp_embodiment import (
    USD_TO_CV,
    build_arx_x5_swept_capsules,
    build_robodojo_rgbd_frames,
    eef_yaw_pose_se3,
)
from sira.evidencescene_bridge import SiraEvidenceSceneBridge
import pytest


def _make_synthetic_robodojo_scene(
    *,
    obj_center_xy: tuple[float, float] = (0.04, -0.14),
    obj_half_xy: tuple[float, float] = (0.055, 0.036),
    obj_top_z: float = 0.815,
    table_z: float = 0.765,
    include_stereo_points: bool = True,
    extra_obstacle_xy_z: tuple[float, float, float] | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    """Build calibrated OpenGL cam_high RGB + exact stereo points (zero fabricated depth)."""
    h, w = 120, 160
    K = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pos = np.array([0.0, -0.52, 1.36], dtype=np.float64)
    z_cv = np.array([0.0, 0.38, -0.595], dtype=np.float64)
    z_cv /= np.linalg.norm(z_cv)
    x_cv = np.cross(np.array([0.0, 0.0, 1.0]), z_cv)
    x_cv = -x_cv / np.linalg.norm(x_cv)
    y_cv = np.cross(z_cv, x_cv)
    T_wc_cv = np.eye(4, dtype=np.float64)
    T_wc_cv[:3, 0] = x_cv
    T_wc_cv[:3, 1] = y_cv
    T_wc_cv[:3, 2] = z_cv
    T_wc_cv[:3, 3] = cam_pos
    T_wc_gl = T_wc_cv @ USD_TO_CV

    yy, xx = np.mgrid[0:h, 0:w]
    d_cv = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx, dtype=float)], axis=-1)
    d_w = d_cv @ T_wc_cv[:3, :3].T
    rgb = np.full((h, w, 3), [132, 82, 46], dtype=np.uint8)

    t_obj = (obj_top_z - cam_pos[2]) / d_w[..., 2]
    pts_obj = cam_pos + d_w * t_obj[..., None]
    mask_obj = (
        (np.abs(pts_obj[..., 0] - obj_center_xy[0]) <= obj_half_xy[0])
        & (np.abs(pts_obj[..., 1] - obj_center_xy[1]) <= obj_half_xy[1])
    )
    rgb[mask_obj] = [235, 224, 175]

    stereo_pts_list: list[np.ndarray] = []
    if include_stereo_points:
        ox = np.linspace(obj_center_xy[0] - obj_half_xy[0] + 0.005, obj_center_xy[0] + obj_half_xy[0] - 0.005, 9)
        oy = np.linspace(obj_center_xy[1] - obj_half_xy[1] + 0.005, obj_center_xy[1] + obj_half_xy[1] - 0.005, 7)
        gx, gy = np.meshgrid(ox, oy)
        stereo_pts_list.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, obj_top_z)], axis=1))

    if extra_obstacle_xy_z is not None:
        ex, ey, ez = extra_obstacle_xy_z
        t_ob = (ez - cam_pos[2]) / d_w[..., 2]
        pts_ob = cam_pos + d_w * t_ob[..., None]
        mask_ob = (np.abs(pts_ob[..., 0] - ex) <= 0.03) & (np.abs(pts_ob[..., 1] - ey) <= 0.03)
        rgb[mask_ob] = [50, 90, 210]
        if include_stereo_points:
            bx = np.linspace(ex - 0.025, ex + 0.025, 6)
            by = np.linspace(ey - 0.025, ey + 0.025, 6)
            gbx, gby = np.meshgrid(bx, by)
            stereo_pts_list.append(np.stack([gbx.ravel(), gby.ravel(), np.full(gbx.size, ez)], axis=1))

    stereo_pts = np.vstack(stereo_pts_list) if stereo_pts_list else None
    obs = {"cam_high": rgb}
    return obs, T_wc_gl, K, stereo_pts


def test_evidencescene_v4_zero_fabrication_monocular_foreground_unknown() -> None:
    """Foreground without stereo depth MUST stay valid_mask=False (never fabricated as table or fake height)."""
    from evidencescene.spatial_runtime import PlaneHint

    bridge = SiraEvidenceSceneBridge(scene_id="rd_test_zero_fab", frame_id="sim_world", clock_id="robodojo_sim")
    assert bridge.available is True
    obs, T_gl, K, _ = _make_synthetic_robodojo_scene(include_stereo_points=False)

    def _cal(cam: str, _obs: Any) -> tuple[np.ndarray, np.ndarray]:
        return T_gl, K

    def _rmask(shape: tuple[int, int], _obs: Any, _p: np.ndarray, _k: np.ndarray) -> np.ndarray:
        m = np.zeros(shape, dtype=bool)
        m[105:, :] = True
        return m

    frames, mask_hints, fg_2d = build_robodojo_rgbd_frames(
        obs,
        table_z_m=0.765,
        camera_calibration_fn=_cal,
        robot_mask_fn=_rmask,
        stereo_points_xyz=None,
    )
    assert len(frames) == 1
    assert len(fg_2d) >= 1
    f0 = frames[0]
    assert f0.valid_mask is not None
    x0, y0, x1, y1 = [int(v) for v in fg_2d[0]["bbox_px"]]
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    assert bool(f0.valid_mask[cy, cx]) is False
    assert float(f0.depth_m[cy, cx]) == 0.0

    bridge.ingest_bundle(
        frames,
        observation_ns=1_000_000_000,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=-0.765, rmse_m=0.003),
        mask_hints=mask_hints,
        stride=1,
        run_tracking=False,
    )
    assert bridge.version.startswith("0.13.")
    assert bridge.get_entity_summary() == []


def test_evidencescene_v4_pillars_1_2_3_4_via_unified_sira_bridge() -> None:
    """Verify live EvidenceScene v4.0.0 GA Pillars 1-4 directly through unified `SiraEvidenceSceneBridge`."""
    from evidencescene.spatial_runtime import PlaneHint

    bridge = SiraEvidenceSceneBridge(scene_id="rd_test_v4", frame_id="sim_world", clock_id="robodojo_sim")
    assert bridge.available is True
    obs1, T_gl, K, pts1 = _make_synthetic_robodojo_scene(
        obj_center_xy=(0.04, -0.14),
        obj_top_z=0.815,
        extra_obstacle_xy_z=(-0.18, -0.14, 0.915),
    )

    def _cal(cam: str, _obs: Any) -> tuple[np.ndarray, np.ndarray]:
        return T_gl, K

    def _rmask(shape: tuple[int, int], _obs: Any, _p: np.ndarray, _k: np.ndarray) -> np.ndarray:
        m = np.zeros(shape, dtype=bool)
        m[108:, :] = True
        return m

    frames1, mh1, _ = build_robodojo_rgbd_frames(
        obs1,
        table_z_m=0.765,
        camera_calibration_fn=_cal,
        robot_mask_fn=_rmask,
        stereo_points_xyz=pts1,
    )
    ing1 = bridge.ingest_bundle(
        frames1,
        turn=1,
        observation_ns=1_000_000_000,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=-0.765, rmse_m=0.003),
        mask_hints=mh1,
        stride=1,
        entity_graph_min_points=10,
        run_tracking=False,
    )
    assert ing1["status"] == "ok"
    assert ing1["entity_count"] >= 1
    states = bridge.get_entity_states()["entity_states_3d"]
    first_state = next(iter(states.values()))
    assert abs(float(first_state["height"]["support_plane_z_m"]) - 0.765) < 0.01
    assert 0.01 < float(first_state["height"]["clearance_above_support_m"]) < 0.30

    # Pillar 2: swept clearance using 3-capsule Dual ARX X5 geometry enforces blocked > unknown > clear
    caps_wide = build_arx_x5_swept_capsules(open_width_m=0.088)
    verdict_blocked = bridge.check_swept_clearance(
        [[-0.18, -0.14, 0.98], [-0.18, -0.14, 0.85]],
        capsules=caps_wide,
        default_rotation_3x3=np.eye(3),  # fixed orientation for this synthetic translation
        unknown_policy="conservative",
        step_m=0.012,
    )
    assert verdict_blocked["decision"] == "blocked"
    assert verdict_blocked["first_blocking_xyz_m"] is not None

    caps_narrow = build_arx_x5_swept_capsules(open_width_m=0.04)
    verdict_clear = bridge.check_swept_clearance(
        [[0.22, -0.14, 0.88], [0.22, -0.14, 0.80]],
        capsules=caps_narrow,
        default_rotation_3x3=np.eye(3),  # fixed orientation for this synthetic translation
        unknown_policy="conservative",
        step_m=0.012,
    )
    assert verdict_clear["decision"] == "clear"
    assert verdict_clear["observed_free_ratio"] >= 0.95

    verdict_unknown = bridge.check_swept_clearance(
        [[0.22, -0.14, 0.98], [0.22, -0.14, 0.96]],
        capsules=caps_narrow,
        default_rotation_3x3=np.eye(3),  # fixed orientation for this synthetic translation
        unknown_policy="conservative",
        step_m=0.012,
    )
    assert verdict_unknown["decision"] == "unknown"

    # Pillar 3: bimodal foreground + precision feature via unified bridge
    pf = bridge.query_precision_feature(roi_center_xyz_m=[0.04, -0.14, 0.79], radius_m=0.09)
    assert pf["status"] == "ok"
    assert pf["bimodal"]["is_bimodal"] is True
    assert pf["bimodal"]["observability"] == "sufficient"
    assert pf["precision_feature"] is not None

    # Pillar 4: mark held -> relocate -> release -> atomic ingest + track_step + Pillar 1 compute_scene_delta
    held_id = bridge.mark_effector_held("right", near_xyz_m=[0.04, -0.14, 0.815])
    assert held_id is not None

    obs2, _, _, pts2 = _make_synthetic_robodojo_scene(
        obj_center_xy=(0.12, -0.14),
        obj_top_z=0.815,
        extra_obstacle_xy_z=(-0.18, -0.14, 0.915),
    )
    bridge.mark_effector_released("right", release_xyz_m=[0.12, -0.14, 0.815])
    frames2, mh2, _ = build_robodojo_rgbd_frames(
        obs2,
        table_z_m=0.765,
        camera_calibration_fn=_cal,
        robot_mask_fn=_rmask,
        stereo_points_xyz=pts2,
    )
    ing2 = bridge.ingest_bundle(
        frames2,
        turn=2,
        observation_ns=2_000_000_000,
        plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=-0.765, rmse_m=0.003),
        mask_hints=mh2,
        stride=1,
        entity_graph_min_points=10,
        run_tracking=True,
        effector_poses_world={"left": [-0.30, -0.20, 0.92], "right": [0.30, -0.20, 0.92]},
        detect_intruders=False,
    )
    assert ing2["status"] == "ok"
    delta = bridge.compute_scene_delta(before_cursor=ing1["ingest_cursor"], after_cursor=ing2["ingest_cursor"])
    assert delta["status"] == "ok"
    assert delta["before_cursor"]["revision"] < delta["after_cursor"]["revision"]


def test_evidencescene_0a217c3e_support_exclusion_roi_crop_hybrid_contacts_and_auto_held_obb() -> None:
    """Verify evidencescene@0a217c3e upgrades: tabletop clearance, far-wall ROI crop, hybrid 2D contacts, auto held_obb, planar_ledge."""
    bridge = SiraEvidenceSceneBridge(
        scene_id="rd_test_0a217c3e",
        frame_id="sim_world",
        workspace_bounds_xy_m=(-0.58, 0.58, -0.40, 0.26),
        clock_id="robodojo_sim",
    )
    assert bridge.available is True

    # 1. Sparse/no-stereo foreground object + far-wall stereo artifact at y=0.33m (outside workspace ROI y<=0.26m)
    obs_mono, T_gl, K, _ = _make_synthetic_robodojo_scene(
        obj_center_xy=(0.04, -0.14),
        obj_top_z=0.815,
        include_stereo_points=False,
    )
    far_wall_x = np.linspace(-0.35, 0.35, 16)
    far_wall_pts = np.stack([far_wall_x, np.full_like(far_wall_x, 0.33), np.full_like(far_wall_x, 0.81)], axis=1)

    def _cal(cam: str, _obs: Any) -> tuple[np.ndarray, np.ndarray]:
        return T_gl, K

    def _rmask(shape: tuple[int, int], _obs: Any, _p: np.ndarray, _k: np.ndarray) -> np.ndarray:
        m = np.zeros(shape, dtype=bool)
        m[108:, :] = True
        return m

    frames_m, mh_m, _ = build_robodojo_rgbd_frames(
        obs_mono,
        table_z_m=0.765,
        camera_calibration_fn=_cal,
        robot_mask_fn=_rmask,
        stereo_points_xyz=far_wall_pts,
    )
    ing_m = bridge.ingest_bundle(
        frames_m,
        turn=1,
        observation_ns=1_000_000_000,
        roi_bounds_m=((-0.58, 0.58), (-0.40, 0.26), (0.740, 1.185)),
        plane_hint={"owner_id": "tabletop", "height_z_m": 0.765, "rmse_m": 0.003},
        mask_hints=mh_m,
        stride=1,
        entity_graph_min_points=10,
        entity_graph_mode="hybrid",
        robot_link_capsules_world=[
            {"p0_xyz_m": [-0.30, -0.45, 0.765], "p1_xyz_m": [-0.28, -0.30, 0.92], "radius_m": 0.055},
        ],
        run_tracking=False,
    )
    assert ing_m["status"] == "ok"
    # Far wall at y=0.33m is cropped out by roi_bounds_m (zero spurious far-wall 3D entities!)
    assert bridge.get_entity_summary() == []
    # Sparse-stereo tabletop object is reported honestly via monocular_2d_table_contacts without fabricating Z!
    contacts = ing_m.get("monocular_2d_table_contacts") or []
    assert len(contacts) >= 1
    assert contacts[0]["height_z_observed"] is False
    assert abs(float(contacts[0]["support_plane_z_m"]) - 0.765) < 0.01

    # 2. Empty tabletop descent to z=0.770 (5mm above table_z=0.765) with exclude_support_plane_m=0.012 must NOT false-block!
    caps = build_arx_x5_swept_capsules(jaw_axis_world=None, open_width_m=0.088)
    wps_empty_table = [
        eef_yaw_pose_se3([-0.22, -0.14, 0.87], 0.0),
        eef_yaw_pose_se3([-0.22, -0.14, 0.770], 0.0),
    ]
    ver_tbl = bridge.check_swept_clearance(
        wps_empty_table,
        capsules=caps,
        effector_id="left",
        exclude_support_plane_m=0.012,
        support_plane_z_m=0.765,
        unknown_policy="conservative",
        step_m=0.012,
    )
    assert ver_tbl["decision"] == "clear"

    # 3. Stereo-verified block + effector_pose_se3 auto held_obb!
    obs_s, _, _, pts_s = _make_synthetic_robodojo_scene(
        obj_center_xy=(0.04, -0.14),
        obj_half_xy=(0.045, 0.045),
        obj_top_z=0.815,
        include_stereo_points=True,
    )
    frames_s, mh_s, _ = build_robodojo_rgbd_frames(
        obs_s,
        table_z_m=0.765,
        camera_calibration_fn=_cal,
        robot_mask_fn=_rmask,
        stereo_points_xyz=pts_s,
    )
    ing_s = bridge.ingest_bundle(
        frames_s,
        turn=2,
        observation_ns=2_000_000_000,
        roi_bounds_m=((-0.58, 0.58), (-0.40, 0.26), (0.740, 1.185)),
        plane_hint={"owner_id": "tabletop", "height_z_m": 0.765, "rmse_m": 0.003},
        mask_hints=mh_s,
        stride=1,
        entity_graph_min_points=10,
        entity_graph_mode="hybrid",
        run_tracking=False,
    )
    assert ing_s["status"] == "ok" and ing_s["entity_count"] >= 1

    held_id = bridge.mark_effector_held(
        "right",
        near_xyz_m=[0.04, -0.14, 0.815],
        effector_pose_se3=eef_yaw_pose_se3([0.04, -0.14, 0.815], 0.0),
    )
    assert held_id is not None
    assert held_id in bridge._held_has_local_obb
    ver_held = bridge.check_swept_clearance(
        [
            eef_yaw_pose_se3([0.04, -0.14, 0.90], 0.0),
            eef_yaw_pose_se3([0.16, -0.14, 0.90], 0.5),
        ],
        capsules=caps,
        effector_id="right",
        exclude_support_plane_m=0.012,
        support_plane_z_m=0.765,
        unknown_policy="conservative",
        step_m=0.012,
    )
    assert ver_held["decision"] in ("clear", "unknown")
    assert held_id in ver_held["held_entity_ids_excluded"]
    assert ver_held["metrics"]["auto_held_obb_entity_id"] == held_id
    assert ver_held["metrics"]["excluded_support_voxel_count"] > 0
    assert ver_held["metrics"]["excluded_held_voxel_count"] > 0

    # 4. Top-down 6.6cm flat-topped cube is classified natively as `planar_ledge` (not `thin_wall`)
    from sira.evidencescene_bridge import CalibratedRGBDFrame

    b_ledge = SiraEvidenceSceneBridge(scene_id="rd_test_planar_ledge", frame_id="sim_world", clock_id="robodojo_sim")
    K_td = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose_td = np.eye(4, dtype=np.float64)
    pose_td[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    pose_td[:3, 3] = [0.0, 0.0, 1.50]
    rgb_td = np.full((480, 640, 3), 120, dtype=np.uint8)
    rgb_td[200:260, 290:350] = [200, 40, 40]
    depth_td = np.full((480, 640), 1.50 - 0.765, dtype=np.float32)
    depth_td[200:260, 290:350] = 1.50 - 0.805
    b_ledge.ingest_bundle(
        [
            CalibratedRGBDFrame(
                camera_id="cam_high",
                rgb_u8=rgb_td,
                depth_m=depth_td,
                valid_mask=np.ones((480, 640), dtype=bool),
                exclude_mask=np.zeros((480, 640), dtype=bool),
                intrinsics_3x3=K_td,
                world_from_camera_4x4=pose_td,
            )
        ],
        turn=1,
        stride=3,
        plane_hint={"owner_id": "tabletop", "height_z_m": 0.765},
        run_tracking=False,
    )
    pf = b_ledge.query_precision_feature(roi_center_xyz_m=[0.0, 0.0, 0.79], radius_m=0.08)
    assert pf["status"] == "ok"
    assert pf["precision_feature"] is not None
    assert pf["precision_feature"]["kind"] == "planar_ledge"


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision; this case was already failing against the host's pinned evidencescene before the fixture trim (commit f0218d3).")
def test_v18_es411_grasp_frame_conversion_affordances_receptacle_slots_relocation_fast_track_and_any_span(
    tmp_path: Any,
) -> None:
    """Pure-CPU verification of RoboDojo v1.8 on EvidenceScene v4.1.1 (77e834f4):
    1) Exact 0-deg alignment between ES `plus_z_approach_plus_x_jaw` and ARX X5 `in_jaw_yaw_rad` (no 90-deg offset);
    2) `query_entity_affordances` (max_jaw_width_m=0.0846, finger_thickness_m=0.003, check_neighbor_clearance=True);
    3) `register_receptacle` -> `propose_drop_slots` -> whole-cavity `verify_relocation` (`added_volume_cm3`);
    4) Live `track_step_fast` inside `sweep_eef(..., retract_z=...)` preserving ClearanceField intact;
    5) `projected_bboxes_by_cam` + stable `res_*` IDs in `get_scene_summary` + `verify_tool_tip_clearance(any_span)`.
    """
    import json
    import math
    from pathlib import Path

    from benchmarks.robodojo.mcp_embodiment import (
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
        es_grasp_proposal_to_arx_in_jaw_yaw_rad,
    )
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    # --- 1. Exact mathematical proof: ES `plus_z_approach_plus_x_jaw` -> ARX X5 `in_jaw_yaw_rad` (zero 90-deg offset!) ---
    for board_major_deg in (0.0, 30.0, 90.0, -45.0, 135.0):
        # Board major axis = board_major_deg; jaws must close PERPENDICULAR at board_major_deg + 90 deg
        close_rad = math.radians(board_major_deg + 90.0)
        jx, jy = math.cos(close_rad), math.sin(close_rad)
        # ES grasp_pose_4x4 puts jaw-closing axis in column 0 (+X)
        pose_es = [
            [jx, -jy, 0.0, 0.0],
            [jy, jx, 0.0, -0.14],
            [0.0, 0.0, -1.0, 0.78],
            [0.0, 0.0, 0.0, 1.0],
        ]
        arx_yaw, close_xy = es_grasp_proposal_to_arx_in_jaw_yaw_rad(
            {"grasp_pose_4x4": pose_es, "jaw_yaw_rad": close_rad}
        )
        T_arx = eef_yaw_pose_se3([0.0, -0.14, 0.78], arx_yaw)
        # ARX local +Y column MUST equal the ES jaw-closing axis (jx, jy, 0) to machine precision!
        arx_close = T_arx[:3, 1]
        assert abs(float(arx_close[0]) - jx) < 1e-6, (board_major_deg, arx_close, (jx, jy))
        assert abs(float(arx_close[1]) - jy) < 1e-6, (board_major_deg, arx_close, (jx, jy))
        # And ARX finger-pad plane (+X) must align parallel with board_major_deg (mod 180 deg)
        pad_vec = T_arx[:2, 0]
        maj_vec = np.array([math.cos(math.radians(board_major_deg)), math.sin(math.radians(board_major_deg))])
        assert abs(float(np.dot(pad_vec, maj_vec))) > 0.9999
        assert abs(close_xy[0] - jx) < 1e-4 and abs(close_xy[1] - jy) < 1e-4

    # --- Build live RoboDojo MCP host backed by ES v4.1.1 ---
    dojo = _write_robodojo_fixture(Path(tmp_path) / "dojo_v18")
    kin = BimanualKinematicsPlanner(dojo)
    rpc = FakeRoboDojoRPC(kin, Path(tmp_path) / "sim_v18", max_steps=600)
    vis = CalibratedVisionOwner(dojo, kin)
    host = RoboDojoBimanualMcpHost(
        robodojo_root=dojo,
        episode_factory=lambda t, s: RoboDojoEpisodeHandle(
            rpc, sim_dir=Path(tmp_path) / f"ep_v18_{s}", task_id=t, layout_seed=s
        ),
        vision=vis,
        kinematics=kin,
        published_panel_mode=False,
    )
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)
    ep = host.active_episode

    def _call_mcp(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
        assert "error" not in resp, resp
        return json.loads(resp["result"]["content"][0]["text"])

    # Inject calibrated stereo points for a thin 60mm-wide elongated slab along +X at (-0.16, -0.14)
    # (18cm long along X, 6.0cm wide along Y, 2.8cm tall above table_z) -> fits 84.6mm ARX jaws across Y!
    tz = float(kin.table_z_m)
    sx = np.linspace(-0.25, -0.07, 25)
    sy = np.linspace(-0.17, -0.11, 11)
    gx, gy = np.meshgrid(sx, sy)
    slab_pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, tz + 0.028)], axis=1)
    # Also inject a compact unhinted residual object at (+0.18, -0.12) (no matching 2D color blob!)
    rx_u = np.linspace(0.155, 0.205, 10)
    ry_u = np.linspace(-0.145, -0.095, 10)
    grx, gry = np.meshgrid(rx_u, ry_u)
    res_pts = np.stack([grx.ravel(), gry.ravel(), np.full(grx.size, tz + 0.045)], axis=1)
    all_pts = np.vstack([slab_pts, res_pts])

    # Render brown wood background + matching cream slab ONLY (leaving res_pts unhinted -> stable res_* residual ID!)
    from benchmarks.robodojo.mcp_embodiment import plane_projection

    hi_pose, hi_K = vis.camera_calibration("cam_high", ep.obs)
    H_slab = plane_projection(hi_pose, hi_K, tz + 0.028)
    wood_img = np.full((480, 640, 3), [132, 82, 48], dtype=np.uint8)
    poly_slab = np.array([[-0.25, -0.17, 1.0], [-0.07, -0.17, 1.0], [-0.07, -0.11, 1.0], [-0.25, -0.11, 1.0]]).T
    uv_s = H_slab @ poly_slab
    uv_s_pts = (uv_s[:2] / uv_s[2]).T
    import cv2

    cv2.fillConvexPoly(wood_img, np.rint(uv_s_pts).astype(np.int32), (236, 224, 198))
    ep.obs["cam_high"] = wood_img
    rpc.cam_high = wood_img.copy()

    # Override stereo collector to return our exact calibrated 3D points (no fabricated depth in vision)
    state_pts: dict[str, np.ndarray] = {"pts": all_pts}
    vis.collect_stereo_points_for_bboxes = lambda *_a, **_kw: state_pts["pts"]  # type: ignore[method-assign]

    # --- 2. Pillar D: get_scene_summary returns ES v4.1.1 projected_bboxes_by_cam + stable res_* IDs ---
    ss = _call_mcp("get_scene_summary", {"include_delta": True, "force_refresh": True})
    assert ss["status"] == "ok"
    assert ss["evidencescene_version"].startswith("0.13."), ss["evidencescene_version"]
    ents = ss["stereo_verified_entities_3d"]
    assert len(ents) >= 2, ss
    assert all("projected_bboxes_by_cam" in e and "cam_high" in e["projected_bboxes_by_cam"] for e in ents), ents
    assert ss["residual_entities_count"] >= 1, ss
    assert any(str(e["entity_id"]).startswith("res_") for e in ss["residual_entities_3d"]), ss["residual_entities_3d"]

    # --- 3. Pillar A: query_entity_affordances on thin 60mm slab (ARX X5 0-deg jaw-frame conversion + neighbor clearance) ---
    slab_ent = min(ents, key=lambda e: math.hypot(e["center_xyz_m"][0] - (-0.16), e["center_xyz_m"][1] - (-0.14)))
    aff = _call_mcp(
        "query_entity_affordances",
        {
            "entity_id": slab_ent["entity_id"],
            "max_jaw_width_m": 0.0846,
            "finger_thickness_m": 0.003,
            "check_neighbor_clearance": True,
        },
    )
    assert aff["status"] in ("ok", "ready") and aff["decision"] == "ready", aff
    assert aff["grasp_frame_convention"] == "plus_z_approach_plus_x_jaw"
    bp = aff["best_proposal"]
    assert bp is not None
    assert bp["required_jaw_width_m"] <= 0.0846
    # Slab runs along +X -> ARX finger pads MUST run along +X (`sin(arx_in_jaw_yaw_rad) ~ 0`), NOT rotated 90 deg!
    assert abs(math.sin(float(bp["arx_in_jaw_yaw_rad"]))) < 0.25, bp
    assert "left" in bp["reachable_arms"], bp

    # --- 4. Pillar B: register_receptacle -> propose_drop_slots -> whole-cavity verify_relocation ---
    # Register an empty 22cm x 18cm box cavity centered at (0.0, -0.02)
    reg = _call_mcp(
        "register_receptacle",
        {
            "receptacle_id": "dest_box",
            "mode": "container",
            "bounds_xy_m": [-0.11, 0.11, -0.11, 0.07],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.09,
        },
    )
    assert reg["status"] == "ok" and reg["decision"] == "registered", reg
    assert reg["baseline_cursor"] is not None

    slots_empty = _call_mcp(
        "propose_drop_slots",
        {"region_id": "dest_box", "item_footprint_xy_m": [0.06, 0.04], "max_slots": 4},
    )
    assert slots_empty["status"] == "ok" and slots_empty["decision"] == "ok", slots_empty
    assert len(slots_empty["slots"]) >= 1
    assert slots_empty["best_slot"] is not None
    assert len(slots_empty["best_slot"]["reachable_arms"]) >= 1

    # Simulate dropping an object inside dest_box (adds a 6cm x 5cm x 4.5cm = 135 cm^3 solid volume!)
    dx_b = np.linspace(-0.04, 0.02, 7)
    dy_b = np.linspace(-0.05, 0.00, 6)
    gdx, gdy = np.meshgrid(dx_b, dy_b)
    dropped_pts = np.stack([gdx.ravel(), gdy.ravel(), np.full(gdx.size, tz + 0.048)], axis=1)
    state_pts["pts"] = np.vstack([all_pts, dropped_pts])

    ver_rel = _call_mcp(
        "verify_relocation",
        {
            "entity_id": slab_ent["entity_id"],
            "region_id": "dest_box",
            "target_xyz_m": [-0.01, -0.025, tz + 0.048],
            "min_added_volume_cm3": 3.0,
        },
    )
    assert ver_rel["status"] in ("ok", "verified") and ver_rel["decision"] == "verified", ver_rel
    assert float(ver_rel["added_volume_cm3"]) >= 3.0, ver_rel

    # --- 5. Pillar D: verify_tool_tip_clearance(any_span) + preview_motion tool_tip_clearance ---
    ttc_occ = _call_mcp(
        "verify_tool_tip_clearance",
        {
            "tool_center_xyz_m": [-0.16, -0.14, tz + 0.026],
            "foreground_occupancy_mode": "any_span",
            "jaw_span_m": 0.0846,
            "in_jaw_yaw_rad": 0.0,
        },
    )
    assert ttc_occ["status"] in ("ok", "occupied") and ttc_occ["state"] == "occupied", ttc_occ
    ttc_free = _call_mcp(
        "verify_tool_tip_clearance",
        {
            "tool_center_xyz_m": [-0.36, -0.16, tz + 0.085],
            "foreground_occupancy_mode": "any_span",
            "jaw_span_m": 0.0846,
            "in_jaw_yaw_rad": 0.0,
        },
    )
    assert ttc_free["status"] in ("ok", "observed_free", "marginal_free") and ttc_free["state"] in ("observed_free", "marginal_free"), ttc_free

    pm = _call_mcp(
        "preview_motion",
        {
            "arm": "left",
            "x": -0.16,
            "y": -0.14,
            "z": tz + 0.03,
            "in_jaw_yaw_rad": 0.0,
            "render_overlay": False,
        },
    )
    assert pm["feasible"] is True
    assert pm["tool_tip_clearance"] is not None
    assert pm["tool_tip_clearance"]["foreground_occupancy_mode"] == "any_span"

    # --- 6. Pillar C: live track_step_fast inside sweep_eef(..., retract_z=...) preserving ClearanceField ---
    mv_start = _call_mcp(
        "move_eef",
        {"arm": "left", "x": -0.26, "y": -0.14, "z": tz + 0.02, "in_jaw_yaw_rad": 0.0, "gripper": 0.0},
    )
    assert mv_start["status"] == "ok"
    sw = _call_mcp(
        "sweep_eef",
        {
            "arm": "left",
            "waypoints_xyz": [[-0.22, -0.14, tz + 0.02], [-0.18, -0.14, tz + 0.02]],
            "in_jaw_yaw_rad": 0.0,
            "gripper": 0.0,
            "guard_mode": "sliding_align",
            "stop_on_hard_abort": False,
            "retract_z": tz + 0.14,
        },
    )
    assert sw["status"] == "ok", sw
    assert sw.get("fast_tracking") is not None, sw
    assert sw["fast_tracking"]["calls"] >= 1
    assert sw["fast_tracking"]["preserved_clearance_field"] is True
    # Local vertical retract_z lifted cleanly without calling go_home()!
    assert abs(float(sw["arms"]["left"]["fingertip_xyz_m"][2]) - (tz + 0.14)) < 0.012

    # --- 7. Reset clears episode-local receptacle baseline cursors cleanly ---
    assert len(host._es_receptacle_baseline_cursors) == 1
    host.reset_task(task_id="stack_bowls", seed=0)
    assert len(host._es_receptacle_baseline_cursors) == 0


def test_v19_drop_slots_ik_ranking_grasp_tol_retract_backoff_es42_region_merge_and_mask_hints(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-CPU verification of RoboDojo v1.9 fixes on EvidenceScene v4.2 (4cda15ec):
    1) `propose_drop_slots` reads ES `drop_xyz_m` (not `[0,0]`), accurately tags far unreachable slots as
       `reachable_arms=[]`, exposes both `drop_xyz_m` & `center_xy_m`, and ranks reachable slots first;
    2) `grasp_object` preflight IK uses `pos_tol_m=0.0055` (aligned with `plan_arm_trajectory`/`place_held_object`);
    3) `sweep_eef(..., retract_z=..., retract_backoff_m=0.09)` lifts vertically AND backs off toward arm base;
    4) ES v4.2 `merge_region_observation` persists close-up interior cavity occupancy across subsequent
       empty-stereo retracted ingests for `propose_drop_slots` + `verify_relocation`;
    5) `detect_objects` caches frame-hash-verified mask hints, feeds them into `ingest_bundle`, and
       `build_robodojo_rgbd_frames` keeps un-triangulated masked pixels `valid_mask=False` (zero fabrication).
    """
    import json
    from pathlib import Path

    from benchmarks.robodojo.mcp_embodiment import (
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(Path(tmp_path) / "rd_v19")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)

    # Synthetic detector emitting a SAM3-style boolean mask on cam_high
    def _stub_det(pil_im: Any, queries: Any, threshold: float) -> list[dict[str, Any]]:
        w, h = pil_im.size
        m_left = np.zeros((h, w), dtype=bool)
        m_left[205:236, 178:238] = True
        return [{"label": str(queries[0]) if queries else "block", "score": 0.92, "box": [178.0, 205.0, 238.0, 236.0], "mask": m_left}]

    vis = CalibratedVisionOwner(root, kin, detector=_stub_det)
    rpcs: list[FakeRoboDojoRPC] = []

    def _factory(task_id: str, seed: int) -> RoboDojoEpisodeHandle:
        sim_d = Path(tmp_path) / f"ep_{len(rpcs) + 1}" / "sim"
        ctrl_d = Path(tmp_path) / f"ep_{len(rpcs) + 1}" / "ctrl"
        rpc = FakeRoboDojoRPC(kin, sim_d, task_id=task_id, max_steps=600)
        rpcs.append(rpc)
        return RoboDojoEpisodeHandle(
            rpc,
            sim_dir=sim_d,
            controller_dir=ctrl_d,
            task_id=task_id,
            layout_seed=seed,
        )

    host = RoboDojoBimanualMcpHost(
        robodojo_root=root,
        episode_factory=_factory,
        vision=vis,
        kinematics=kin,
        default_task_id="pack_objects_into_box",
        default_seed=0,
        published_panel_mode=False,
    )
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _call_mcp(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
        assert "error" not in resp, resp
        return json.loads(resp["result"]["content"][0]["text"])

    # --- 1. `detect_objects` caches mask hints & keeps un-triangulated masked pixels valid_mask=False ---
    state_pts: dict[str, np.ndarray] = {"obj": np.zeros((0, 3), dtype=np.float64), "cav": np.zeros((0, 3), dtype=np.float64)}
    monkeypatch.setattr(vis, "collect_stereo_points_for_bboxes", lambda obs, bboxes, **kw: state_pts["obj"].copy())
    monkeypatch.setattr(vis, "collect_cavity_stereo_points", lambda obs, **kw: state_pts["cav"].copy())

    det = _call_mcp("detect_objects", {"queries": ["yellow block"]})
    assert det["status"] == "ok" and det["count"] == 1
    ep = host.active_episode
    hints = vis.latest_detection_mask_hints(ep.obs, camera="cam_high")
    assert len(hints) == 1 and hints[0]["source_id"] == "sam3_detector"
    frames_no_stereo, mh_out, _ = build_robodojo_rgbd_frames(
        ep.obs,
        table_z_m=tz,
        camera_calibration_fn=vis.camera_calibration,
        robot_mask_fn=vis.robot_exclusion_mask,
        stereo_points_xyz=None,
        extra_mask_hints=hints,
        include_auto_foreground_masks=False,
    )
    f_high = next(f for f in frames_no_stereo if f.camera_id == "cam_high")
    assert f_high.valid_mask is not None
    # Un-triangulated detector-masked pixels MUST remain valid_mask=False (zero fabrication!)
    assert not bool(np.any(f_high.valid_mask[hints[0]["mask_bool_hw"]]))
    assert any(getattr(h, "source_id", "") == "sam3_detector" for h in mh_out)

    # --- 2. `propose_drop_slots` reads real `drop_xyz_m` and accurately rejects unreachable far-left edge ---
    # Register a far-left receptacle extending into unreachable (x=-0.95, y=+0.35) beyond arm IK reach
    reg_far = _call_mcp(
        "register_receptacle",
        {
            "receptacle_id": "far_edge_bin",
            "mode": "container",
            "bounds_xy_m": [-0.99, -0.85, 0.28, 0.42],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.14,
        },
    )
    assert reg_far["status"] == "ok"
    # Even if ES proposes slots inside far_edge_bin (via stubbed slots), IK MUST check drop_xyz_m (NOT [0,0]!)
    orig_pds = host.es_bridge.propose_drop_slots
    monkeypatch.setattr(
        host.es_bridge,
        "propose_drop_slots",
        lambda rid, **kw: {
            "status": "ok",
            "decision": "ok",
            "region_id": rid,
            "visible_cavity_fraction": 0.9,
            "slots": [
                {"slot_index": 0, "drop_xyz_m": [-0.95, 0.35, tz + 0.05], "release_z_m": tz + 0.05, "clearance_m": 0.06, "score": 0.95},
                {"slot_index": 1, "drop_xyz_m": [-0.24, -0.10, tz + 0.05], "release_z_m": tz + 0.05, "clearance_m": 0.05, "score": 0.80},
            ],
            "cursor": host.es_bridge.latest_cursor,
        }
        if rid == "far_edge_bin"
        else orig_pds(rid, **kw),
    )
    slots_far = _call_mcp("propose_drop_slots", {"region_id": "far_edge_bin", "item_footprint_xy_m": [0.05, 0.05]})
    assert slots_far["status"] == "ok" and len(slots_far["slots"]) == 2
    # Reachable slot (-0.24, -0.10) MUST be ranked ahead of unreachable (-0.95, 0.35) into best_slot!
    assert abs(float(slots_far["best_slot"]["drop_xyz_m"][0]) + 0.24) < 1e-3
    assert slots_far["best_slot"]["center_xy_m"] == [-0.24, -0.1]
    assert "left" in slots_far["best_slot"]["reachable_arms"]
    unreach_slot = next(s for s in slots_far["slots"] if abs(s["drop_xyz_m"][0] + 0.95) < 1e-3)
    assert unreach_slot["reachable_arms"] == []

    # --- 3. ES v4.2 `merge_region_observation` persists cavity occupancy across retracted empty-stereo views ---
    # Paint a realistic cardboard container over `merge_box` in `cam_high` so retracted monocular `cam_high`
    # sees container foreground (`valid_mask=False`, cannot observe raw interior floor depth without stereo).
    import cv2

    ep_box = host.active_episode
    hp_box, hk_box = vis.camera_calibration("cam_high", ep_box.obs)
    from benchmarks.robodojo.mcp_embodiment import _pinhole_project

    uvs_box = [
        _pinhole_project(np.array([cx, cy, cz], dtype=float), hp_box, hk_box)
        for cx in (-0.12, 0.12)
        for cy in (-0.12, 0.06)
        for cz in (tz, tz + 0.09)
    ]
    uvs_ok = [u for u in uvs_box if u is not None]
    bx0 = max(0, int(min(u[0] for u in uvs_ok)))
    by0 = max(0, int(min(u[1] for u in uvs_ok)))
    bx1 = min(639, int(max(u[0] for u in uvs_ok)))
    by1 = min(479, int(max(u[1] for u in uvs_ok)))
    cv2.rectangle(rpcs[0].cam_high, (bx0, by0), (bx1, by1), (170, 128, 86), -1)
    ep_box.obs["cam_high"] = rpcs[0].cam_high.copy()

    # Baseline wrist peek observes empty cavity floor at `z = tz + 0.002` before any item is dropped
    gx_f, gy_f = np.meshgrid(np.linspace(-0.09, 0.09, 10), np.linspace(-0.09, 0.03, 8))
    state_pts["cav"] = np.stack([gx_f.ravel(), gy_f.ravel(), np.full(gx_f.size, tz + 0.002)], axis=1)
    reg_box = _call_mcp(
        "register_receptacle",
        {
            "receptacle_id": "merge_box",
            "mode": "container",
            "bounds_xy_m": [-0.12, 0.12, -0.12, 0.06],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.09,
        },
    )
    assert reg_box["status"] == "ok" and reg_box["baseline_cursor"] is not None

    # Populate dense verified cavity stereo points (simulating close-up wrist peek after dropping item!)
    gx_c, gy_c = np.meshgrid(np.linspace(-0.07, -0.01, 8), np.linspace(-0.07, -0.01, 8))
    state_pts["cav"] = np.vstack(
        [
            state_pts["cav"],
            np.stack([gx_c.ravel(), gy_c.ravel(), np.full(gx_c.size, tz + 0.048)], axis=1),
        ]
    )
    m_res = _call_mcp("merge_region_observation", {"region_id": "merge_box", "focus_arm": "left"})
    assert m_res["ok"] is True and m_res["cavity_stereo_points_count"] >= gx_c.size, m_res
    assert int(m_res.get("merged_voxel_count", 0)) >= 10, m_res

    # Now wrist retracts: retracted monocular `cam_high` has ZERO cavity stereo points — ES v4.2 memory persists!
    state_pts["cav"] = np.zeros((0, 3), dtype=np.float64)
    state_pts["obj"] = np.zeros((0, 3), dtype=np.float64)
    ver_persisted = _call_mcp(
        "verify_relocation",
        {
            "entity_id": "dropped_item",
            "region_id": "merge_box",
            "target_xyz_m": [-0.04, -0.04, tz + 0.048],
            "min_added_volume_cm3": 3.0,
        },
    )
    assert ver_persisted["status"] in ("ok", "verified") and ver_persisted["decision"] == "verified", ver_persisted
    assert float(ver_persisted["added_volume_cm3"]) >= 3.0
    # And `propose_drop_slots` after retract STILL uses persisted memory & avoids the occupied (-0.04, -0.04) side!
    slots_after_merge = _call_mcp("propose_drop_slots", {"region_id": "merge_box", "item_footprint_xy_m": [0.05, 0.05]})
    assert slots_after_merge["status"] == "ok" and slots_after_merge["decision"] == "ok", slots_after_merge
    assert slots_after_merge["best_slot"] is not None
    bs_xy = slots_after_merge["best_slot"]["center_xy_m"]
    assert float(np.hypot(bs_xy[0] + 0.04, bs_xy[1] + 0.04)) >= 0.030, slots_after_merge["best_slot"]

    # --- 4. `grasp_object` preflight IK uses pos_tol_m=0.0055 ---
    seen_pos_tols: list[float] = []
    orig_solve_ik = kin.solve_ik

    def _spy_solve_ik(*args: Any, **kwargs: Any) -> Any:
        if "pos_tol_m" in kwargs:
            seen_pos_tols.append(float(kwargs["pos_tol_m"]))
        return orig_solve_ik(*args, **kwargs)

    monkeypatch.setattr(kin, "solve_ik", _spy_solve_ik)
    _ = host.grasp_object(
        arm="left",
        x=-0.22,
        y=-0.12,
        z=tz + 0.02,
        in_jaw_yaw_rad=0.0,
        use_wrist_cam_servo=False,
        grip_guard="none",
    )
    assert any(abs(t - 0.0055) < 1e-6 for t in seen_pos_tols), seen_pos_tols
    monkeypatch.setattr(kin, "solve_ik", orig_solve_ik)

    # --- 5. `sweep_eef(..., retract_z=..., retract_backoff_m=0.09)` lifts AND backs off toward arm base ---
    mv0 = _call_mcp(
        "move_eef",
        {"arm": "left", "x": -0.18, "y": -0.12, "z": tz + 0.02, "in_jaw_yaw_rad": 0.0, "gripper": 0.0},
    )
    assert mv0["status"] == "ok"
    sw = _call_mcp(
        "sweep_eef",
        {
            "arm": "left",
            "waypoints_xyz": [[-0.14, -0.12, tz + 0.02], [-0.10, -0.12, tz + 0.02]],
            "in_jaw_yaw_rad": 0.0,
            "gripper": 0.0,
            "guard_mode": "sliding_align",
            "stop_on_hard_abort": False,
            "retract_z": tz + 0.14,
            "retract_backoff_m": 0.09,
        },
    )
    assert sw["status"] == "ok", sw
    end_xyz = sw["arms"]["left"]["fingertip_xyz_m"]
    assert abs(float(end_xyz[2]) - (tz + 0.14)) < 0.015
    # Left base is at (-0.30, -0.45): backing off from (-0.10, -0.12) MUST pull x < -0.12 and y < -0.15!
    assert float(end_xyz[0]) < -0.12 and float(end_xyz[1]) < -0.15, end_xyz

    # Reset clears receptacle metadata & detector mask cache cleanly
    host.reset_task(task_id="stack_bowls", seed=0)
    assert len(host._es_receptacle_meta) == 0
    assert len(vis._last_detection_masks) == 0


def test_v20_adaptive_transit_single_call_sweep_tight_packing_shift_guard_heading_and_edge_fallback(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-CPU verification of RoboDojo v2.0 architectural upgrades on EvidenceScene v4.2.1 (f1d3c899):
    1) `_choose_adaptive_transit_z` uses clearance-checked local ~table_z+0.165 on clear tabletop and raises when blocked;
    2) Single-call `sweep_eef(..., approach_z=..., retract_z=..., retract_backoff_m=0.09, gripper=0.0)` closes gripper
       BEFORE descending, executes push, lifts & backs off in one step-efficient call;
    3) `propose_drop_slots` wires ES v4.2.1 `packing_mode="tight"` & `allow_stable_stacking=False`, plus clamps
       far-edge receptacles strictly inside the peeled IK-reachable interior (`clamped_for_reach=True`);
    4) `place_held_object(..., verify_destination_before_release=True)` abstains (`destination_check_occluded=True`)
       on arm-clipped bbox shrinkage/single-edge distortion instead of shoving drops onto a container rim;
    5) `estimate_heading_axis` exposes `ambiguous=True`, `recommended_action="inspect_with_observe_roi"`,
       and `front_end_px`/`back_end_px` when visual cue votes are weak/zero;
    6) `query_entity_affordances` exposes ES v4.2.1 `recommended_grasp_z_m`, `pinch_z_m`, and `top_surface_z_m`.
    """
    import json
    from pathlib import Path

    from benchmarks.robodojo.mcp_embodiment import (
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from sira.mcp_protocol import McpClient
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    root = _write_robodojo_fixture(Path(tmp_path) / "rd_v20")
    kin = BimanualKinematicsPlanner(root)
    tz = float(kin.table_z_m)
    vis = CalibratedVisionOwner(root, kin)
    rpcs: list[FakeRoboDojoRPC] = []

    def _factory(task_id: str, seed: int) -> RoboDojoEpisodeHandle:
        sim_d = Path(tmp_path) / f"ep_v20_{len(rpcs) + 1}" / "sim"
        ctrl_d = Path(tmp_path) / f"ep_v20_{len(rpcs) + 1}" / "ctrl"
        rpc = FakeRoboDojoRPC(kin, sim_d, task_id=task_id, max_steps=600)
        rpcs.append(rpc)
        return RoboDojoEpisodeHandle(
            rpc,
            sim_dir=sim_d,
            controller_dir=ctrl_d,
            task_id=task_id,
            layout_seed=seed,
        )

    host = RoboDojoBimanualMcpHost(
        robodojo_root=root,
        episode_factory=_factory,
        vision=vis,
        kinematics=kin,
        default_task_id="pack_objects_into_box",
        default_seed=0,
        published_panel_mode=False,
    )
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _call_mcp(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": arguments})
        assert "error" not in resp, resp
        return json.loads(resp["result"]["content"][0]["text"])

    ep = host.active_episode
    _call_mcp("get_scene_summary", {"include_delta": False, "force_refresh": True})

    # --- 1. Adaptive ES-clearance-checked local transit_z ---
    z_clear, _ = host._choose_adaptive_transit_z(
        ep,
        arm="left",
        start_xyz=[-0.28, -0.18, tz + 0.02],
        goal_xyz=[-0.10, -0.12, tz + 0.02],
        start_yaw=0.0,
        goal_yaw=0.0,
        base_min_z=tz + 0.08,
    )
    assert z_clear <= tz + 0.175, f"Expected low local transit_z on clear tabletop, got {z_clear}"

    # When ES swept_clearance reports `blocked` below 0.985m, adaptive transit MUST climb until clear!
    orig_swept = host.es_bridge.check_swept_clearance

    def _mock_blocked_low(wps: Any, **kw: Any) -> dict[str, Any]:
        z_wp = float(np.asarray(wps[0])[2, 3])
        if z_wp < 0.985:
            return {"status": "ok", "decision": "blocked", "first_blocking_xyz_m": [-0.18, -0.14, 0.95]}
        return {"status": "ok", "decision": "clear", "first_blocking_xyz_m": None}

    monkeypatch.setattr(host.es_bridge, "check_swept_clearance", _mock_blocked_low)
    z_raised, ver_raised = host._choose_adaptive_transit_z(
        ep,
        arm="left",
        start_xyz=[-0.28, -0.18, tz + 0.02],
        goal_xyz=[-0.10, -0.12, tz + 0.02],
        start_yaw=0.0,
        goal_yaw=0.0,
        base_min_z=tz + 0.08,
    )
    assert z_raised >= 0.985 and ver_raised is not None and ver_raised["decision"] == "clear", (z_raised, ver_raised)
    monkeypatch.setattr(host.es_bridge, "check_swept_clearance", orig_swept)

    # --- 2. Single-call sweep_eef(approach_z=..., retract_z=..., retract_backoff_m=0.09, gripper=0.0) ---
    # Start directly from open home pose (no prior move_eef!) and execute closed-finger approach + push + retract in 1 call
    rec_chunks: list[np.ndarray] = []
    orig_req = rpcs[0].request

    def _spy_req(op: str, **kw: Any) -> dict[str, Any]:
        if op == "chunk_step" and kw.get("actions") is not None:
            rec_chunks.append(np.asarray(kw["actions"], dtype=float).copy())
        return orig_req(op, **kw)

    monkeypatch.setattr(rpcs[0], "request", _spy_req)
    sw = _call_mcp(
        "sweep_eef",
        {
            "arm": "left",
            "waypoints_xyz": [[-0.20, -0.12, tz + 0.02], [-0.12, -0.12, tz + 0.02]],
            "in_jaw_yaw_rad": 0.0,
            "gripper": 0.0,
            "guard_mode": "sliding_align",
            "stop_on_hard_abort": False,
            "approach_z": tz + 0.14,
            "retract_z": tz + 0.14,
            "retract_backoff_m": 0.09,
        },
    )
    monkeypatch.setattr(rpcs[0], "request", orig_req)
    assert sw["status"] == "ok", sw
    assert int(sw["executed_steps"]) < 65, f"Single-call approach+sweep+retract should be step-efficient, got {sw['executed_steps']}"
    assert len(rec_chunks) >= 1
    all_acts = np.vstack(rec_chunks)
    # First 6 steps MUST ramp left gripper down to 0.0 BEFORE arm starts moving/descending!
    assert float(all_acts[5, 6]) <= 0.05, all_acts[:7, 6]
    assert float(np.max(np.abs(all_acts[5, :6] - all_acts[0, :6]))) < 1e-4
    end_xyz = sw["arms"]["left"]["fingertip_xyz_m"]
    assert abs(float(end_xyz[2]) - (tz + 0.14)) < 0.015
    assert float(end_xyz[0]) < -0.13 and float(end_xyz[1]) < -0.14, end_xyz

    # --- 3. ES v4.3 tight packing + native workspace-reach forwarding & fail-closed unreachable ---
    seen_pds_kwargs: list[dict[str, Any]] = []
    orig_pds = host.es_bridge.propose_drop_slots

    def _spy_pds(rid: str, **kw: Any) -> dict[str, Any]:
        seen_pds_kwargs.append({"region_id": rid, **kw})
        if rid == "edge_bin_reach":
            return {
                "status": "ok",
                "decision": "ok",
                "region_id": rid,
                "visible_cavity_fraction": 0.8,
                "metrics": {"reach_filter_applied": True, "reachable_cell_count": 24},
                "slots": [
                    {
                        "slot_index": 0,
                        "drop_xyz_m": [-0.48, 0.02, tz + 0.08],
                        "release_z_m": tz + 0.08,
                        "clearance_m": 0.04,
                        "score": 0.9,
                        "placement_mode": "floor",
                    },
                ],
                "cursor": host.es_bridge.latest_cursor,
            }
        if rid == "edge_bin_unreach":
            return {
                "status": "ok",
                "decision": "unreachable",
                "region_id": rid,
                "visible_cavity_fraction": 0.6,
                "metrics": {"reach_filter_applied": True, "reachable_cell_count": 0},
                "slots": [],
                "reason": "no_reachable_interior_drop_slot_available",
                "cursor": host.es_bridge.latest_cursor,
            }
        return orig_pds(rid, **kw)

    monkeypatch.setattr(host.es_bridge, "propose_drop_slots", _spy_pds)
    _call_mcp(
        "register_receptacle",
        {
            "receptacle_id": "edge_bin_reach",
            "mode": "container",
            "bounds_xy_m": [-0.72, -0.44, -0.10, 0.12],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.14,
        },
    )
    sl_edge = _call_mcp(
        "propose_drop_slots",
        {"region_id": "edge_bin_reach", "item_footprint_xy_m": [0.06, 0.06]},
    )
    assert seen_pds_kwargs[-1]["packing_mode"] == "tight"
    assert seen_pds_kwargs[-1]["allow_stable_stacking"] is False
    assert seen_pds_kwargs[-1]["reachable_xy_bounds_m"] == (-0.58, 0.58, -0.36, 0.25)
    assert len(seen_pds_kwargs[-1]["reachable_circles_xy_m"]) == 2
    assert sl_edge["decision"] == "ok" and sl_edge["best_slot"] is not None, sl_edge
    assert sl_edge["metrics"]["reach_filter_applied"] is True
    bs = sl_edge["best_slot"]
    assert "left" in bs["reachable_arms"]
    assert bs["preferred_arm"] == "left"
    assert "clamped_for_reach" not in bs

    # Completely unreachable receptacle MUST fail closed (`decision == "unreachable"`, zero fabricated slots!)
    _call_mcp(
        "register_receptacle",
        {
            "receptacle_id": "edge_bin_unreach",
            "mode": "container",
            "bounds_xy_m": [-0.96, -0.78, 0.04, 0.26],
            "floor_z_m": tz,
            "rim_z_m": tz + 0.14,
        },
    )
    sl_unreach = _call_mcp(
        "propose_drop_slots",
        {"region_id": "edge_bin_unreach", "item_footprint_xy_m": [0.06, 0.06]},
    )
    assert sl_unreach["decision"] == "unreachable" and sl_unreach["best_slot"] is None and sl_unreach["slots"] == []
    assert sl_unreach["metrics"]["reach_filter_applied"] is True
    monkeypatch.setattr(host.es_bridge, "propose_drop_slots", orig_pds)

    # --- 4. `place_held_object` verify_destination_before_release rigid-bbox / arm-clip guard ---
    _call_mcp(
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
    det_calls = {"n": 0}
    orig_det = vis.detect_objects
    orig_rmask = vis.robot_exclusion_mask

    def _mock_clipped_box(obs: Any, queries: Any, **kw: Any) -> dict[str, Any]:
        det_calls["n"] += 1
        if det_calls["n"] == 1:
            return {"status": "ok", "objects": [{"query": "box", "center_xy_m": [-0.04, -0.06], "bbox_px": [260.0, 180.0, 380.0, 300.0]}]}
        # Arm clips top edge by +42 px (area shrinks 35%, single-edge clip) -> fake -7.1 cm Y centroid shift!
        return {"status": "ok", "objects": [{"query": "box", "center_xy_m": [-0.04, -0.131], "bbox_px": [260.0, 222.0, 380.0, 300.0]}]}

    monkeypatch.setattr(vis, "detect_objects", _mock_clipped_box)
    monkeypatch.setattr(vis, "robot_exclusion_mask", lambda shape, *_a, **_kw: np.zeros(shape, dtype=bool))
    pl = _call_mcp(
        "place_held_object",
        {
            "arm": "left",
            "target_center_xy_m": [-0.04, -0.06],
            "release_z": tz + 0.05,
            "destination_query": "box",
            "verify_destination_before_release": True,
            "monitor_held_slip": False,
            "retreat_to_home_xy": True,
        },
    )
    monkeypatch.setattr(vis, "detect_objects", orig_det)
    monkeypatch.setattr(vis, "robot_exclusion_mask", orig_rmask)
    assert pl["status"] == "ok" and pl["released"] is True, pl
    assert pl["destination_check_occluded"] is True, pl
    assert pl["destination_adjusted"] is False, pl
    assert float(pl["destination_shift_m"]) == 0.0, pl

    # --- 5. `estimate_heading_axis` ambiguity transparency when cues give 0 evidence ---
    hd = _call_mcp(
        "estimate_heading_axis",
        {
            "bbox_px": [175.0, 200.0, 245.0, 240.0],
            "positive_prompts": ["front bumper"],
            "negative_prompts": ["rear tail"],
        },
    )
    assert hd["status"] == "ok", hd
    assert hd["ambiguous"] is True
    assert hd["recommended_action"] == "inspect_with_observe_roi"
    assert float(hd["parts_vote"]) == 0.0 and float(hd["clip_vote"]) == 0.0
    assert isinstance(hd["front_end_px"], list) and len(hd["front_end_px"]) == 2
    assert isinstance(hd["back_end_px"], list) and len(hd["back_end_px"]) == 2

    # --- 6. `query_entity_affordances` exposes ES v4.2.1 pinch_z_m / top_surface_z_m / recommended_grasp_z_m ---
    orig_qea = host.es_bridge.query_entity_affordances
    monkeypatch.setattr(
        host.es_bridge,
        "query_entity_affordances",
        lambda eid, **kw: {
            "status": "ok",
            "decision": "ready",
            "entity_id": eid,
            "proposals": [
                {
                    "grasp_xyz_m": [-0.18, -0.12, tz + 0.14],
                    "grasp_pose_4x4": [
                        [0.0, -1.0, 0.0, -0.18],
                        [1.0, 0.0, 0.0, -0.12],
                        [0.0, 0.0, -1.0, tz + 0.14],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    "jaw_yaw_rad": 1.5708,
                    "required_jaw_width_m": 0.052,
                    "top_surface_z_m": tz + 0.16,
                    "pinch_z_m": tz + 0.115,
                    "neighbor_clearance_decision": "clear",
                    "score": 0.92,
                }
            ],
            "cursor": host.es_bridge.latest_cursor,
        },
    )
    aff = _call_mcp("query_entity_affordances", {"entity_id": "tall_bottle", "seed_world_xyz_m": [-0.18, -0.12, tz + 0.12]})
    monkeypatch.setattr(host.es_bridge, "query_entity_affordances", orig_qea)
    assert aff["status"] in ("ok", "ready") and aff["decision"] == "ready", aff
    bp = aff["best_proposal"]
    assert bp is not None
    assert abs(float(bp["pinch_z_m"]) - (tz + 0.115)) < 1e-4
    assert abs(float(bp["top_surface_z_m"]) - (tz + 0.16)) < 1e-4
    assert abs(float(bp["recommended_grasp_z_m"]) - (tz + 0.115)) < 1e-4
    assert "left" in bp["reachable_arms"]



