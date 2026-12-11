"""Task-agnostic calibrated bimanual + RGB MCP embodiment for Dual ARX X5 (RoboDojo).

Exposes the RoboDojo Dual ARX X5 tabletop cell as a standard TRAX MCP JSON-RPC 2.0
server (`McpServer`) so unmodified `SiraAgentEngine` (`src/sira/agent_engine.py`) or
a frozen Separate-track SIRA agent can discover tools, observe calibrated cameras,
execute AST-sandboxed policies (`def run_policy(mcp, params):`), journal intents in
SQLite, and actuate with zero task-specific scripts or simulator ground-truth leakage.

Producer & State Ownership (`docs/architecture.md` §4, `ADR 0008` & `EvidenceScene v3.5`):
  1. Perception Owner (`CalibratedVisionOwner` + `evidencescene.spatial_state.SceneStore`):
     Owns camera intrinsics/extrinsics from `RoboDojo/env_cfg/camera/` + `X5A.urdf`,
     `SceneStore` cursor/epoch publication (`SceneCursor` + `observation_freshness`),
     open-vocabulary 2D detections (read-only HTTP SAM3 mask segmentation or local
     GroundingDINO + GrabCut foreground contours with analytical 3D robot-link masking),
     calibrated pixel-to-plane projection (`measure_pixel`), plane-sweep multi-view
     stereo 3D region elevation (`measure_region_3d`), and tri-state occlusion-aware
     post-release assessment (`decision: "yes" | "no" | "unknown"` + `reobservation_hint`).
     Never reads `scene_layout.json`, `scene_query`, PhysX contact truth, meshes, or rewards.
  2. Policy & Governance (`SiraAgentEngine` / `sira_agent_runner` + `GovernedMcpProxy`):
     AST-sandboxed Python policies + SQLite WAL intent journal + query-first reconciliation.
  3. Host Actuation (`RoboDojoBimanualMcpHost`): Owns URDF `ArmFK`, Gram-Schmidt jaw IK,
     continuous `RobotSelfCollision` + inter-arm sphere clearance preflight (`limit_refusal`
     before dispatch), chunk-level proprioceptive contact guarding (`sira.contact_guard`),
     mid-carry encoder slip abort, `chunk_step` execution, `check_ack` reconciliation,
     and episode commit.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

from sira.contact_guard import ProprioceptiveContactMonitor, resolve_guard_spec
from sira.dual_arm_scheduler import (
    EffectorWorkspaceSpec,
    ScheduledEffectorTrack,
    schedule_parallel_effectors,
    select_effector_and_handoff,
)
from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from sira.execution_guards import (
    WorkspaceBounds2D,
    build_ambiguous_visual_roi_attachment,
    evaluate_lift_slip_stability,
    filter_recovery_candidates_excluding_receptacles,
)
from sira.kinematics_helpers import compute_wrist_pose_from_tip_se3
from sira.manipulation_contract import (
    AntipodalGraspCandidate,
    Receptacle3DCalibration,
    compute_se2_rigid_placement,
    plan_linear_push_strokes,
    resolve_se2_placement_target,
    triangulate_two_rays_3d,
    wrap_angle_rad,
)
from sira.mcp_protocol import McpResourceSpec, McpServer, McpToolSpec
from sira.trajectory_blending import (
    SpeedDynamicsPolicy,
    TrajectorySegment,
    blend_joint_segments,
)

try:
    from evidencescene.spatial_state import (
        ImageCandidate as _ESImageCandidate,
        SceneStore as _ESSceneStore,
        SemanticObservation as _ESSemanticObservation,
        observation_freshness as _es_observation_freshness,
    )
    from evidencescene.spatial_relations import (
        CalibratedCameraObservation as _ESCalibratedCameraObservation,
        SpatialRelationEvaluator as _ESSpatialRelationEvaluator,
    )
    from evidencescene.affordance import (
        AffordanceAnalyzer as _ESAffordanceAnalyzer,
        ObjectKnowledgeRegistry as _ESObjectKnowledgeRegistry,
    )
except Exception:  # pragma: no cover - optional fallback when evidencescene C/Py pkg absent
    _ESImageCandidate = None  # type: ignore[assignment,misc]
    _ESSceneStore = None  # type: ignore[assignment,misc]
    _ESSemanticObservation = None  # type: ignore[assignment,misc]
    _es_observation_freshness = None  # type: ignore[assignment]
    _ESCalibratedCameraObservation = None  # type: ignore[assignment,misc]
    _ESSpatialRelationEvaluator = None  # type: ignore[assignment,misc]
    _ESAffordanceAnalyzer = None  # type: ignore[assignment,misc]
    _ESObjectKnowledgeRegistry = None  # type: ignore[assignment,misc]

from .eef_development import save_new
from .joint_prefix import check_ack, parked_at_rest, retain_gripper_timing
from .native_outcome import validated_outcome
from .object_registration import plane_projection, project

ARMS: tuple[str, str] = ("left", "right")
CAMERAS: tuple[str, str, str] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ROBODOJO_SPEED_POLICY = SpeedDynamicsPolicy(
    free_transit_joint_rad_per_tick=0.24,
    approach_joint_rad_per_tick=0.18,
    touchdown_joint_rad_per_tick=0.10,
    breakaway_joint_rad_per_tick=0.06,
    held_lift_joint_rad_per_tick=0.11,
    held_carry_joint_rad_per_tick=0.13,
    held_rotate_joint_rad_per_tick=0.09,
    release_joint_rad_per_tick=0.10,
    retract_joint_rad_per_tick=0.24,
    min_close_hold_ticks=10,
    min_release_hold_ticks=2,
    endpoint_settle_ticks=2,
)
ROBODOJO_WORKSPACE_BOUNDS_2D = WorkspaceBounds2D(
    x_min_m=-0.55,
    x_max_m=0.55,
    y_min_m=-0.35,
    y_max_m=0.25,
    excluded_pixel_bands_norm=((0.0, 0.975, 1.0, 1.0),),
)
ROBODOJO_EFFECTOR_SPECS: tuple[EffectorWorkspaceSpec, ...] = (
    EffectorWorkspaceSpec(
        effector_id="left",
        base_xy_m=(-0.30, -0.45),
        min_reach_m=0.12,
        max_reach_m=0.64,
        preferred_x_range_m=(-0.56, 0.12),
        preferred_y_range_m=(-0.36, 0.25),
        nominal_z_range_m=(0.74, 1.02),
    ),
    EffectorWorkspaceSpec(
        effector_id="right",
        base_xy_m=(0.30, -0.45),
        min_reach_m=0.12,
        max_reach_m=0.64,
        preferred_x_range_m=(-0.12, 0.56),
        preferred_y_range_m=(-0.36, 0.25),
        nominal_z_range_m=(0.74, 1.02),
    ),
)


def _fg_2d_within_robodojo_workspace(
    comp: Mapping[str, Any],
    *,
    image_width_px: int = 640,
    image_height_px: int = 480,
) -> bool:
    xy = comp.get("approx_table_xy_m")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2:
        return False
    if not ROBODOJO_WORKSPACE_BOUNDS_2D.contains_world(xy):
        return False
    bbox = comp.get("bbox_px")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            cx = 0.5 * (bx0 + bx1)
            if ROBODOJO_WORKSPACE_BOUNDS_2D.is_pixel_excluded((cx, by1), (image_width_px, image_height_px)):
                return False
            if by0 <= 0.177 * float(image_height_px) and by1 <= 0.260 * float(image_height_px):
                return False
        except Exception:
            pass
    return True


def _gripper_ramp_schedule(cur_ratio: float, target_ratio: float, *, hold_steps: int | None = None) -> list[float]:
    c_r = max(0.0, min(1.0, float(cur_ratio)))
    t_r = max(0.0, min(1.0, float(target_ratio)))
    closing = t_r < c_r - 1e-3
    r_n = 5 if closing else 4
    h_n = (
        max(1, int(hold_steps))
        if hold_steps is not None
        else (ROBODOJO_SPEED_POLICY.min_close_hold_ticks if closing else ROBODOJO_SPEED_POLICY.min_release_hold_ticks)
    )
    return [c_r + ((i + 1) / float(r_n)) * (t_r - c_r) for i in range(r_n)] + [t_r] * h_n
USD_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
EVIDENCE_SOURCE = "simulator"
GRIP_GUARD_MIN_WIDTH_M: dict[str, float] = {
    "none": 0.0,
    "thin_object": 0.0008,
    "non_empty": 0.0018,
    "rigid_object": 0.0040,
    "wide_object": 0.0080,
}


def _table_ray_depth_map(
    height: int,
    width: int,
    world_from_cam_cv: np.ndarray,
    intrinsic: np.ndarray,
    table_z_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact optical-axis depth (`z_opt`) where each pixel ray intersects `z = table_z_m`."""
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    R_wc = np.asarray(world_from_cam_cv[:3, :3], dtype=np.float64)
    cam_pos = np.asarray(world_from_cam_cv[:3, 3], dtype=np.float64)
    yy, xx = np.mgrid[0:height, 0:width]
    d_cv = np.stack([(xx - cx) / max(fx, 1e-6), (yy - cy) / max(fy, 1e-6), np.ones_like(xx, dtype=np.float64)], axis=-1)
    d_w = d_cv @ R_wc.T
    dz = d_w[..., 2]
    ok = dz < -0.04
    z_opt = np.zeros_like(dz)
    z_opt[ok] = (float(table_z_m) - float(cam_pos[2])) / dz[ok]
    in_rng = ok & (z_opt >= 0.08) & (z_opt <= 3.5)
    pts_w = cam_pos[None, None, :] + d_w * np.where(in_rng, z_opt, 0.0)[..., None]
    in_table = (
        in_rng
        & (pts_w[..., 0] >= -0.68)
        & (pts_w[..., 0] <= 0.68)
        & (pts_w[..., 1] >= -0.48)
        & (pts_w[..., 1] <= 0.42)
    )
    return np.where(in_table, z_opt, 0.0).astype(np.float64), in_table


def _detect_table_foreground_components(
    rgb_u8: np.ndarray,
    table_valid_mask: np.ndarray,
    robot_mask: np.ndarray,
    *,
    min_area_px: int = 45,
    max_components: int = 16,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Fast CPU-only Lab color-distance tabletop foreground segmentation (zero external model dependency)."""
    h, w = rgb_u8.shape[:2]
    usable = table_valid_mask & (~robot_mask)
    if int(np.count_nonzero(usable)) < 400:
        return np.zeros((h, w), dtype=bool), []
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    samples = lab[usable]
    med = np.median(samples, axis=0)
    mad = np.maximum(np.median(np.abs(samples - med), axis=0), np.array([6.0, 3.0, 3.0], dtype=np.float32))
    d_l = np.abs(lab[..., 0] - med[0]) / max(float(mad[0]) * 2.4, 18.0)
    d_a = np.abs(lab[..., 1] - med[1]) / max(float(mad[1]) * 2.2, 8.5)
    d_b = np.abs(lab[..., 2] - med[2]) / max(float(mad[2]) * 2.2, 8.5)
    fg = usable & (np.sqrt(0.45 * d_l * d_l + 1.15 * d_a * d_a + 1.15 * d_b * d_b) >= 1.55)
    fg_u8 = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    fg_clean = (fg_u8 > 0) & (~robot_mask)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_clean.astype(np.uint8), connectivity=8)
    comps: list[dict[str, Any]] = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            continue
        x0, y0 = int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP])
        bw, bh = int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT])
        if bw > int(0.75 * w) and bh > int(0.75 * h):
            continue
        comps.append(
            {
                "component_id": f"fg_{idx}",
                "area_px": area,
                "bbox_px": [float(x0), float(y0), float(x0 + bw), float(y0 + bh)],
                "centroid_px": [round(float(centroids[idx][0]), 1), round(float(centroids[idx][1]), 1)],
                "mask": (labels == idx),
            }
        )
    comps.sort(key=lambda c: -c["area_px"])
    return fg_clean, comps[:max_components]


def build_robodojo_rgbd_frames(
    obs: Mapping[str, Any],
    *,
    table_z_m: float,
    camera_calibration_fn: Callable[[str, Mapping[str, Any]], tuple[np.ndarray, np.ndarray]],
    robot_mask_fn: Callable[[tuple[int, int], Mapping[str, Any], np.ndarray, np.ndarray], np.ndarray],
    stereo_points_xyz: Sequence[Sequence[float]] | np.ndarray | None = None,
    extra_mask_hints: Sequence[Mapping[str, Any]] | None = None,
    cameras: Sequence[str] = CAMERAS,
    include_auto_foreground_masks: bool = True,
) -> tuple[list[CalibratedRGBDFrame], list[Any], list[dict[str, Any]]]:
    """Convert RoboDojo OpenGL RGB cameras + verified stereo inliers into `CalibratedRGBDFrame` for `SiraEvidenceSceneBridge`.

    Zero-fabrication invariant (`AGENTS.md`):
    - Non-robot tabletop background pixels receive exact calibrated ray-plane depth (`z = table_z_m`).
    - Verified multi-view stereo 3D inliers splat optical depth (`valid_mask = True`).
    - Un-triangulated monocular foreground pixels remain `valid_mask = False, depth_m = 0.0`.
    """
    try:
        from evidencescene.spatial_runtime import EntityMaskHint2D as _ESMaskHint2D  # type: ignore[import-not-found]
    except Exception:
        _ESMaskHint2D = None

    pts_stereo: np.ndarray | None = None
    if stereo_points_xyz is not None and len(stereo_points_xyz) > 0:
        arr = np.asarray(stereo_points_xyz, dtype=np.float64).reshape(-1, 3)
        finite = np.isfinite(arr).all(axis=1)
        if np.any(finite):
            pts_stereo = arr[finite]

    frames: list[CalibratedRGBDFrame] = []
    mask_hints: list[Any] = []
    fg_2d_summary: list[dict[str, Any]] = []

    for cam in cameras:
        if cam not in obs:
            continue
        rgb = np.asarray(obs[cam], dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            continue
        h, w = rgb.shape[:2]
        cam_pose_gl, K = camera_calibration_fn(cam, obs)
        T_wc_cv = np.asarray(cam_pose_gl, dtype=np.float64) @ USD_TO_CV
        T_cw_cv = np.linalg.inv(T_wc_cv)
        rmask = np.asarray(robot_mask_fn((h, w), obs, cam_pose_gl, K), dtype=bool)
        table_depth, table_valid = _table_ray_depth_map(h, w, T_wc_cv, K, table_z_m)

        fg_mask = np.zeros((h, w), dtype=bool)
        if cam == "cam_high" and include_auto_foreground_masks:
            fg_mask, comps = _detect_table_foreground_components(rgb, table_valid, rmask)
            for idx_c, comp in enumerate(comps):
                bx0, by0, bx1, by1 = comp["bbox_px"]
                if _ESMaskHint2D is not None:
                    mask_hints.append(
                        _ESMaskHint2D(
                            camera_id=cam,
                            mask_bool_hw=comp["mask"],
                            bbox_xyxy=(bx0, by0, bx1, by1),
                            hint_id=f"fg_{idx_c}",
                            source_id="tabletop_fg_lab",
                            entity_id_hint=None,
                            confidence=0.75,
                        )
                    )
                cu, cv_p = comp["centroid_px"]
                d_cv = np.array(
                    [(cu - float(K[0, 2])) / max(float(K[0, 0]), 1e-6), (cv_p - float(K[1, 2])) / max(float(K[1, 1]), 1e-6), 1.0],
                    dtype=np.float64,
                )
                d_w = T_wc_cv[:3, :3] @ d_cv
                xy_tbl: list[float] | None = None
                if d_w[2] < -0.05:
                    t_hit = (float(table_z_m) + 0.015 - float(T_wc_cv[2, 3])) / float(d_w[2])
                    if 0.08 <= t_hit <= 3.5:
                        pw = T_wc_cv[:3, 3] + t_hit * d_w
                        xy_tbl = [round(float(pw[0]), 4), round(float(pw[1]), 4)]
                fg_entry = {
                    "component_id": comp["component_id"],
                    "bbox_px": comp["bbox_px"],
                    "area_px": comp["area_px"],
                    "approx_table_xy_m": xy_tbl,
                }
                if _fg_2d_within_robodojo_workspace(fg_entry, image_width_px=int(w), image_height_px=int(h)):
                    fg_2d_summary.append(fg_entry)

        # Union verified detector masks for this camera into `fg_mask` so low-contrast detected
        # objects do not receive fabricated tabletop background depth when un-triangulated.
        if extra_mask_hints:
            for mh in extra_mask_hints:
                if str(mh.get("camera_id") or "cam_high") != cam:
                    continue
                m_arr = mh.get("mask_bool_hw")
                if m_arr is not None:
                    mb = np.asarray(m_arr, dtype=bool)
                    if mb.shape == (h, w):
                        fg_mask |= mb & (~rmask)

        depth_m = np.where(table_valid & (~rmask) & (~fg_mask), table_depth, 0.0).astype(np.float64)
        valid_mask = (table_valid & (~rmask) & (~fg_mask)).copy()

        if pts_stereo is not None and len(pts_stereo) > 0:
            pts_h = np.concatenate([pts_stereo, np.ones((len(pts_stereo), 1), dtype=np.float64)], axis=1)
            pts_c = (T_cw_cv @ pts_h.T).T
            z_c = pts_c[:, 2]
            in_front = z_c > 0.04
            if np.any(in_front):
                pts_c_ok = pts_c[in_front]
                z_ok = z_c[in_front]
                us = np.rint(float(K[0, 0]) * (pts_c_ok[:, 0] / z_ok) + float(K[0, 2])).astype(int)
                vs = np.rint(float(K[1, 1]) * (pts_c_ok[:, 1] / z_ok) + float(K[1, 2])).astype(int)
                splat_r = 3 if cam == "cam_high" else 4
                for u_i, v_i, z_i in zip(us, vs, z_ok):
                    if not (0 <= u_i < w and 0 <= v_i < h) or rmask[v_i, u_i]:
                        continue
                    v0, v1 = max(0, v_i - splat_r), min(h, v_i + splat_r + 1)
                    u0, u1 = max(0, u_i - splat_r), min(w, u_i + splat_r + 1)
                    patch_r = rmask[v0:v1, u0:u1]
                    patch_v = valid_mask[v0:v1, u0:u1]
                    patch_d = depth_m[v0:v1, u0:u1]
                    upd = (~patch_r) & ((~patch_v) | (float(z_i) < patch_d))
                    patch_d[upd] = float(z_i)
                    patch_v[upd] = True

        fy = float(K[1, 1])
        frames.append(
            CalibratedRGBDFrame(
                camera_id=cam,
                rgb_u8=rgb,
                depth_m=depth_m,
                intrinsics_3x3=np.asarray(K, dtype=np.float64),
                world_from_camera_4x4=T_wc_cv,
                mount="fixed_world" if cam == "cam_high" else "wrist",
                fovy_deg=float(2.0 * math.degrees(math.atan2(0.5 * h, max(fy, 1e-6)))),
                aspect=float(w) / max(1.0, float(h)),
                valid_mask=valid_mask,
                exclude_mask=rmask,
                pose_source="calibrated_known",
            )
        )

    if extra_mask_hints and _ESMaskHint2D is not None:
        for idx_e, mh in enumerate(extra_mask_hints):
            bbox_raw = mh.get("bbox_xyxy") or mh.get("bbox_px")
            bbox_tup = tuple(float(v) for v in bbox_raw) if bbox_raw is not None and len(bbox_raw) == 4 else None
            mask_arr = mh.get("mask_bool_hw")
            mask_hints.append(
                _ESMaskHint2D(
                    camera_id=str(mh.get("camera_id") or "cam_high"),
                    mask_bool_hw=np.asarray(mask_arr, dtype=bool) if mask_arr is not None else None,
                    bbox_xyxy=bbox_tup,
                    hint_id=str(mh.get("hint_id") or f"det_{idx_e}"),
                    source_id=str(mh.get("source_id") or "sam3_detector"),
                    entity_id_hint=mh.get("entity_id_hint"),
                    confidence=float(mh.get("confidence", 0.85)),
                )
            )

    return frames, mask_hints, fg_2d_summary


def build_arx_x5_swept_capsules(
    *,
    jaw_axis_world: Sequence[float] | None = None,
    open_width_m: float = 0.088,
) -> list[Any]:
    """Return 3-capsule Dual ARX X5 finger + wrist housing geometry for `SiraEvidenceSceneBridge.check_swept_clearance`."""
    from evidencescene.spatial_runtime import Capsule3D  # type: ignore[import-not-found]

    j_ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if jaw_axis_world is not None and len(jaw_axis_world) == 3:
        cand = np.asarray(jaw_axis_world, dtype=np.float64)
        nrm = float(np.linalg.norm(cand))
        if np.isfinite(cand).all() and nrm > 1e-6:
            j_ax = cand / nrm
    half_w = max(0.006, 0.5 * float(open_width_m))
    f_a = half_w * j_ax
    f_b = -half_w * j_ax
    return [
        Capsule3D(
            p0_local_m=(float(f_a[0]), float(f_a[1]), float(f_a[2])),
            p1_local_m=(float(f_a[0]), float(f_a[1]), float(f_a[2] + 0.075)),
            radius_m=0.009,
        ),
        Capsule3D(
            p0_local_m=(float(f_b[0]), float(f_b[1]), float(f_b[2])),
            p1_local_m=(float(f_b[0]), float(f_b[1]), float(f_b[2] + 0.075)),
            radius_m=0.009,
        ),
        Capsule3D(
            p0_local_m=(0.0, 0.0, 0.088),
            p1_local_m=(0.0, 0.0, 0.155),
            radius_m=0.036,
        ),
    ]


def eef_yaw_pose_se3(xyz_m: Sequence[float], in_jaw_yaw_rad: float) -> np.ndarray:
    """World-aligned fingertip SE(3) with local `+Y` along jaw closing axis and local `+Z` world up."""
    c = math.cos(float(in_jaw_yaw_rad))
    s = math.sin(float(in_jaw_yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3] = float(xyz_m[0])
    T[1, 3] = float(xyz_m[1])
    T[2, 3] = float(xyz_m[2])
    return T


def es_grasp_proposal_to_arx_in_jaw_yaw_rad(proposal: Mapping[str, Any]) -> tuple[float, list[float]]:
    """Convert an EvidenceScene v4.1.1 grasp proposal (`plus_z_approach_plus_x_jaw`) into ARX X5 `in_jaw_yaw_rad`.

    In ES v4.1.1 (`grasp_frame_convention="plus_z_approach_plus_x_jaw"`):
      - Column 0 (`+X` of `grasp_pose_4x4`) is the unit jaw-closing axis `(jx, jy, jz)`.
      - `jaw_yaw_rad` is `atan2(jy, jx)` (the jaw-closing axis angle in world XY).
    In RoboDojo Dual ARX X5 (`eef_yaw_pose_se3`):
      - `in_jaw_yaw_rad` is the parallel finger-pad plane angle, so the jaw-closing axis is
        `(-sin(in_jaw_yaw_rad), cos(in_jaw_yaw_rad))`.
    Equating `(-sin(yaw), cos(yaw)) == (jx, jy)` yields `yaw = wrap_angle_rad(atan2(jy, jx) - pi/2)` (0 deg error).
    Returns `(in_jaw_yaw_rad, [jx_unit, jy_unit])`.
    """
    jx: float | None = None
    jy: float | None = None
    pose = proposal.get("grasp_pose_4x4")
    if isinstance(pose, (list, tuple)) and len(pose) >= 3:
        try:
            cx = float(pose[0][0])
            cy = float(pose[1][0])
            n_xy = math.hypot(cx, cy)
            if math.isfinite(n_xy) and n_xy > 1e-4:
                jx, jy = cx / n_xy, cy / n_xy
        except Exception:
            jx, jy = None, None
    if jx is None or jy is None:
        es_yaw = float(proposal.get("jaw_yaw_rad", 0.0))
        jx, jy = math.cos(es_yaw), math.sin(es_yaw)
    arx_yaw = wrap_angle_rad(math.atan2(jy, jx) - 0.5 * math.pi)
    return arx_yaw, [round(jx, 5), round(jy, 5)]


def build_arx_x5_robot_link_capsules_world(
    kinematics: BimanualKinematicsPlanner,
    obs: Mapping[str, Any],
    *,
    margin_m: float = 0.014,
) -> list[dict[str, Any]]:
    """Return URDF-FK world-frame link capsules for both ARX X5 arms (native ES v4 robot exclusion)."""
    if "states" not in obs:
        return []
    st = np.asarray(obs["states"], dtype=np.float64).reshape(-1)
    if st.size < 14 or not np.isfinite(st[:14]).all():
        return []
    seg_radii = (0.056, 0.052, 0.048, 0.042, 0.038, 0.036, 0.032)
    capsules: list[dict[str, Any]] = []
    for idx_a, arm in enumerate(ARMS):
        q = st[7 * idx_a : 7 * idx_a + 6]
        root = kinematics.arm_root(arm, obs)
        links = kinematics.fk.all_link_transforms(q)
        chain_names = [kinematics.base_link] + [str(edge[4]) for edge in kinematics.fk._chain]
        pts_w: list[np.ndarray] = []
        for lname in chain_names:
            if lname in links:
                pts_w.append((root @ links[lname])[:3, 3])
        if kinematics.ee_link in links:
            w_ee = root @ links[kinematics.ee_link]
            pts_w.append(w_ee[:3, 3] + w_ee[:3, :3] @ kinematics.anchor_link6)
        for seg_i in range(len(pts_w) - 1):
            p0 = pts_w[seg_i]
            p1 = pts_w[seg_i + 1]
            if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
                continue
            r_base = seg_radii[min(seg_i, len(seg_radii) - 1)]
            capsules.append(
                {
                    "p0_xyz_m": [round(float(v), 5) for v in p0],
                    "p1_xyz_m": [round(float(v), 5) for v in p1],
                    "radius_m": round(float(r_base + margin_m), 4),
                }
            )
    return capsules


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pose_matrix(position: Sequence[float], quaternion_wxyz: Sequence[float]) -> np.ndarray:
    pos = np.asarray(position, dtype=float)
    wxyz = np.asarray(quaternion_wxyz, dtype=float)
    norm = float(np.linalg.norm(wxyz))
    if pos.shape != (3,) or wxyz.shape != (4,) or not np.isfinite(pos).all() or norm < 1e-8:
        raise ValueError("Invalid 3D pose or quaternion_wxyz")
    wxyz = wxyz / norm
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]]).as_matrix()
    mat[:3, 3] = pos
    return mat


def _local_camera_pose(camera_cfg: Mapping[str, Any]) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[:3, 3] = np.asarray(camera_cfg["pos"], dtype=float)
    ori = list(camera_cfg["ori"])
    if len(ori) == 3:
        mat[:3, :3] = Rotation.from_euler("XYZ", ori, degrees=True).as_matrix()
    else:
        q = np.asarray(ori, dtype=float)
        mat[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return mat


def _pinhole_project(point_xyz: np.ndarray, cam_to_world: np.ndarray, intrinsic: np.ndarray, near: float = 0.005) -> np.ndarray | None:
    v = USD_TO_CV @ np.linalg.inv(cam_to_world) @ np.r_[point_xyz, 1.0]
    if not np.isfinite(v).all() or v[2] <= near:
        return None
    px = intrinsic @ v[:3]
    return px[:2] / px[2]


def _pixel_to_world_ray(
    uv_px: Sequence[float], cam_to_world: np.ndarray, intrinsic: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    u, v = float(uv_px[0]), float(uv_px[1])
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    d_cv = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
    d_usd = np.array([d_cv[0], -d_cv[1], -d_cv[2]], dtype=float)
    d_world = cam_to_world[:3, :3] @ d_usd
    norm = max(float(np.linalg.norm(d_world)), 1e-9)
    return cam_to_world[:3, 3].copy(), d_world / norm


def _reachable_arms_for_xy(xy_m: Sequence[float]) -> tuple[str, ...]:
    x, y = float(xy_m[0]), float(xy_m[1])
    out: list[str] = []
    if -0.56 <= x <= 0.12 and -0.36 <= y <= 0.25:
        out.append("left")
    if -0.12 <= x <= 0.56 and -0.36 <= y <= 0.25:
        out.append("right")
    return tuple(out)


def _finger_visual_anchor(urdf_path: Path) -> np.ndarray:
    """Compute invariant midpoint of distal finger collision bounds in link6 frame from URDF + binary STL."""
    root = ET.parse(urdf_path).getroot()
    tips: list[np.ndarray] = []
    for joint_name, sign in (("joint7", 1.0), ("joint8", -1.0)):
        joint = root.find(f"joint[@name='{joint_name}']")
        if joint is None or joint.get("type") != "prismatic":
            raise ValueError(f"Missing prismatic finger joint {joint_name} in {urdf_path}")
        axis_el = joint.find("axis")
        axis = np.fromstring(axis_el.get("xyz", "0 0 0"), sep=" ") if axis_el is not None else np.zeros(3)
        if not np.allclose(axis, [0.0, sign, 0.0]):
            raise ValueError(f"Unexpected finger axis for {joint_name}: {axis}")
        origin_el = joint.find("origin")
        offset = np.fromstring(origin_el.get("xyz", "0 0 0"), sep=" ") if origin_el is not None else np.zeros(3)
        child_link = joint.find("child").get("link")
        link = root.find(f"link[@name='{child_link}']")
        mesh_rel = link.find("collision/geometry/mesh").get("filename")
        mesh_path = (urdf_path.parent / mesh_rel).resolve()
        if mesh_path.is_file():
            raw = mesh_path.read_bytes()
            tri_count = struct.unpack_from("<I", raw, 80)[0]
            if len(raw) == 84 + 50 * tri_count:
                stl_dt = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
                verts = np.frombuffer(raw, offset=84, count=tri_count, dtype=stl_dt)["vertices"].reshape(-1, 3)
                lo, hi = verts.min(axis=0), verts.max(axis=0)
                tip = 0.5 * (lo + hi)
                tip[0] = hi[0]
                tips.append(offset + tip)
                continue
        # Fallback only if STL meshes are absent in a lightweight unit-test fixture
        tips.append(offset + np.array([0.071, 0.0, 0.0], dtype=float))
    return np.mean(tips, axis=0)


class URDFChainFK:
    """Robot-only forward kinematics over a URDF chain (supports intermediate link transforms)."""

    def __init__(self, urdf_path: Path, joint_names: Sequence[str], base_link: str = "base_link", tip_link: str = "link6") -> None:
        self.urdf_path = Path(urdf_path)
        self.joint_names = list(joint_names)
        root = ET.parse(self.urdf_path).getroot()
        self._edges = {j.find("child").get("link"): j for j in root.findall("joint")}
        self._chain = self._build_chain(base_link, tip_link)
        moving = [name for name, kind, _, _, _ in self._chain if kind != "fixed"]
        if self.joint_names and set(moving) != set(self.joint_names):
            raise ValueError(f"URDF moving joints {moving} != configured {self.joint_names}")

    def _build_chain(self, base: str, tip: str) -> list[tuple[str, str, np.ndarray, np.ndarray, str]]:
        chain: list[tuple[str, str, np.ndarray, np.ndarray, str]] = []
        cur = tip
        while cur != base:
            j = self._edges[cur]
            orig = j.find("origin")
            xyz = np.fromstring(orig.get("xyz", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
            rpy = np.fromstring(orig.get("rpy", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
            t = np.eye(4, dtype=float)
            t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            t[:3, 3] = xyz
            ax_el = j.find("axis")
            ax = np.fromstring(ax_el.get("xyz", "1 0 0"), sep=" ") if ax_el is not None else np.array([1.0, 0.0, 0.0])
            chain.insert(0, (j.get("name"), j.get("type"), t, ax, cur))
            cur = j.find("parent").get("link")
        return chain

    def matrix(self, q: Sequence[float]) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        if arr.shape != (len(self.joint_names),) or not np.isfinite(arr).all():
            raise ValueError("Invalid joint angle vector")
        vals = dict(zip(self.joint_names, arr))
        t = np.eye(4, dtype=float)
        for name, kind, orig, ax, _ in self._chain:
            motion = np.eye(4, dtype=float)
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(ax * vals[name]).as_matrix()
            t = t @ orig @ motion
        return t

    def all_link_transforms(self, q: Sequence[float], extra_links: Sequence[str] = ()) -> dict[str, np.ndarray]:
        arr = np.asarray(q, dtype=float)
        vals = dict(zip(self.joint_names, arr))
        transforms: dict[str, np.ndarray] = {"base_link": np.eye(4, dtype=float)}
        t = np.eye(4, dtype=float)
        for name, kind, orig, ax, child in self._chain:
            motion = np.eye(4, dtype=float)
            if kind in ("revolute", "continuous"):
                motion[:3, :3] = Rotation.from_rotvec(ax * vals[name]).as_matrix()
            t = t @ orig @ motion
            transforms[child] = t.copy()
        for link in extra_links:
            if link in transforms or link not in self._edges:
                continue
            sub = self._build_chain("base_link", link)
            tl = np.eye(4, dtype=float)
            for name, kind, orig, ax, child in sub:
                motion = np.eye(4, dtype=float)
                if kind in ("revolute", "continuous") and name in vals:
                    motion[:3, :3] = Rotation.from_rotvec(ax * vals[name]).as_matrix()
                tl = tl @ orig @ motion
                transforms[child] = tl.copy()
        return transforms


def _load_template_constants(template_py: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for node in ast.parse(template_py.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


class BimanualKinematicsPlanner:
    """Robot-only kinematics, Gram-Schmidt jaw IK, self-collision, and inter-arm sphere guard."""

    def __init__(self, robodojo_root: Path) -> None:
        self.robodojo_root = Path(robodojo_root)
        robot_dir = self.robodojo_root / "Assets" / "Robots" / "x5"
        robot_cfg = yaml.safe_load((robot_dir / "robot_config.yml").read_text(encoding="utf-8"))
        self.urdf_path = (robot_dir / robot_cfg["urdf_path"]).resolve()
        self.urdf_sha256 = _sha256_file(self.urdf_path)
        self.joint_names: list[str] = list(robot_cfg["arm_joints_name"])
        self.base_link: str = str(robot_cfg["base_link"])
        self.ee_link: str = str(robot_cfg["ee_link"])
        self.fk = URDFChainFK(self.urdf_path, self.joint_names, self.base_link, self.ee_link)
        self.anchor_link6 = _finger_visual_anchor(self.urdf_path)

        dual_cfg = yaml.safe_load((self.robodojo_root / "env_cfg" / "robot" / "dual_x5.yml").read_text(encoding="utf-8"))
        robots_list = dual_cfg["robots"]
        self.default_roots: dict[str, np.ndarray] = {}
        for idx, arm in enumerate(ARMS):
            rc = robots_list[idx]
            self.default_roots[arm] = _pose_matrix(rc["default_root_pos"], rc["default_root_rot"])
        self.table_z_m = float(robots_list[0]["default_root_pos"][2])

        # Joint limits capped to single revolution [-3.05, +3.05] to prevent multi-turn windup
        urdf_limits = {
            j.get("name"): j.find("limit")
            for j in ET.parse(self.urdf_path).getroot().findall("joint")
        }
        lows = [max(-3.05, float(urdf_limits[n].get("lower"))) for n in self.joint_names]
        highs = [min(3.05, float(urdf_limits[n].get("upper"))) for n in self.joint_names]
        self.bounds = (np.asarray(lows, dtype=float), np.asarray(highs, dtype=float))

        # Load robot collision spheres & ignore pairs from curobo.yml
        curobo_data = yaml.safe_load((robot_dir / "curobo.yml").read_text(encoding="utf-8"))["robot_cfg"]["kinematics"]
        self.collision_spheres: dict[str, list[tuple[np.ndarray, float]]] = {}
        for link_name, items in (curobo_data.get("collision_spheres") or {}).items():
            self.collision_spheres[link_name] = [
                (np.asarray(entry["center"], dtype=float), float(entry["radius"]))
                for entry in items
            ]
        self.self_collision_ignore: dict[str, set[str]] = {
            k: set(v or []) for k, v in (curobo_data.get("self_collision_ignore") or {}).items()
        }
        self.self_collision_buffer: dict[str, float] = {
            k: float(v) for k, v in (curobo_data.get("self_collision_buffer") or {}).items()
        }

        # Optional native FCL convex self-collision guard when running in RoboDojo simulator venv
        self._native_guard: Any | None = None
        usd_path = robot_dir / "ARX.usd"
        if usd_path.is_file():
            try:
                from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision

                self._native_guard = RobotSelfCollision(
                    self.urdf_path,
                    robot_dir / "curobo.yml",
                    self.joint_names,
                    self.base_link,
                    usd=usd_path,
                )
            except Exception:
                self._native_guard = None

    def arm_root(self, arm: str, obs: Mapping[str, Any] | None = None) -> np.ndarray:
        if obs is not None and "eef_positions" in obs and "eef_quaternions_wxyz" in obs and "states" in obs:
            idx = ARMS.index(arm)
            q = np.asarray(obs["states"], dtype=float)[7 * idx : 7 * idx + 6]
            live_pose = _pose_matrix(obs["eef_positions"][idx], obs["eef_quaternions_wxyz"][idx])
            return live_pose @ np.linalg.inv(self.fk.matrix(q))
        return self.default_roots[arm].copy()

    def eef_telemetry(self, arm: str, q: Sequence[float], root: np.ndarray) -> dict[str, Any]:
        mat = root @ self.fk.matrix(q)
        R = mat[:3, :3]
        tip = mat[:3, 3] + R @ self.anchor_link6
        d = R[:, 0]
        jaw_y = R[:, 1]
        # Horizontal in-jaw heading perpendicular to horizontal jaw closing vector:
        # When R[:,1] = [-sin(yaw), cos(yaw), *], yaw = atan2(-R[0,1], R[1,1]).
        in_jaw_yaw = float(math.atan2(-jaw_y[0], jaw_y[1]))
        tilt = float(math.acos(max(-1.0, min(1.0, -float(d[2])))))
        jaw_z = max(-1.0, min(1.0, float(jaw_y[2])))
        eff_horiz_open = 0.088 * math.sqrt(max(0.0, 1.0 - jaw_z * jaw_z))
        z_skew = 0.088 * abs(jaw_z)
        return {
            "fingertip_xyz_m": [round(float(v), 4) for v in tip],
            "link6_xyz_m": [round(float(v), 4) for v in mat[:3, 3]],
            "in_jaw_yaw_rad": round(in_jaw_yaw, 4),
            "tilt_from_topdown_rad": round(tilt, 4),
            "jaw_axis_world": [round(float(v), 4) for v in jaw_y],
            "effective_horizontal_jaw_width_m": round(eff_horiz_open, 4),
            "fingertip_z_skew_m": round(z_skew, 4),
        }

    def world_spheres(self, arm_root_mat: np.ndarray, q: Sequence[float]) -> dict[str, list[tuple[np.ndarray, float]]]:
        links = self.fk.all_link_transforms(q, extra_links=tuple(self.collision_spheres.keys()))
        out: dict[str, list[tuple[np.ndarray, float]]] = {}
        for link_name, sp_list in self.collision_spheres.items():
            if link_name not in links:
                continue
            world_t = arm_root_mat @ links[link_name]
            R, p = world_t[:3, :3], world_t[:3, 3]
            out[link_name] = [(p + R @ c, r) for c, r in sp_list]
        # Add distal finger pinch envelope around anchor_link6
        if "link6" in links:
            w6 = arm_root_mat @ links["link6"]
            tip = w6[:3, 3] + w6[:3, :3] @ self.anchor_link6
            out.setdefault("fingertip_envelope", []).append((tip, 0.022))
        return out

    def check_sphere_self_collision(self, root_mat: np.ndarray, q: Sequence[float]) -> tuple[bool, float, str]:
        ws = self.world_spheres(root_mat, q)
        link_names = [k for k in ws if k != "fingertip_envelope"]
        min_gap = float("inf")
        worst_pair = ""
        for i, la in enumerate(link_names):
            ignored = self.self_collision_ignore.get(la, set())
            buf_a = self.self_collision_buffer.get(la, 0.0)
            for lb in link_names[i + 1 :]:
                if lb in ignored or la in self.self_collision_ignore.get(lb, set()):
                    continue
                buf = 0.5 * (buf_a + self.self_collision_buffer.get(lb, 0.0))
                for ca, ra in ws[la]:
                    for cb, rb in ws[lb]:
                        gap = float(np.linalg.norm(ca - cb)) - (ra + rb + buf)
                        if gap < min_gap:
                            min_gap = gap
                            worst_pair = f"{la}<->{lb}"
        return (min_gap > 0.0), min_gap, worst_pair

    def check_inter_arm_clearance(
        self,
        root_left: np.ndarray,
        q_left: Sequence[float],
        root_right: np.ndarray,
        q_right: Sequence[float],
        min_clearance_m: float = 0.020,
    ) -> tuple[bool, float, str]:
        ws_l = self.world_spheres(root_left, q_left)
        ws_r = self.world_spheres(root_right, q_right)
        min_gap = float("inf")
        worst = ""
        for la, sps_l in ws_l.items():
            for lb, sps_r in ws_r.items():
                for ca, ra in sps_l:
                    for cb, rb in sps_r:
                        gap = float(np.linalg.norm(ca - cb)) - (ra + rb)
                        if gap < min_gap:
                            min_gap = gap
                            worst = f"left.{la}<->right.{lb}"
        return (min_gap >= min_clearance_m), min_gap, worst

    def check_config_collision(
        self,
        root_mat: np.ndarray,
        q: Sequence[float],
        *,
        arm: str | None = None,
        peer_root_mat: np.ndarray | None = None,
        q_peer: Sequence[float] | None = None,
        self_margin_m: float = 0.001,
        inter_margin_m: float = 0.020,
    ) -> tuple[bool, str]:
        q_arr = np.asarray(q, dtype=float)
        if self._native_guard is not None:
            det = (
                self.kinematics_guard_clearance(q_arr)
                if hasattr(self, "kinematics_guard_clearance")
                else self._native_guard.clearance_details(q_arr)
            )
            gap_native = float(det.get("gap_m", 1.0))
            if gap_native <= self_margin_m:
                return False, f"self_collision: gap={gap_native:.4f}m <= {self_margin_m:.3f}m"
        ok_self, gap_self, pair_self = self.check_sphere_self_collision(root_mat, q_arr)
        sphere_thresh = max(0.0, self_margin_m - 0.001)
        if (not ok_self) or gap_self <= sphere_thresh:
            return False, f"self_collision_spheres: {pair_self} gap={gap_self:.4f}m"
        if peer_root_mat is not None and q_peer is not None and arm in ARMS:
            ok_inter, gap_inter, pair_inter = self.check_inter_arm_clearance(
                root_mat if arm == "left" else peer_root_mat,
                q_arr if arm == "left" else q_peer,
                peer_root_mat if arm == "left" else root_mat,
                q_peer if arm == "left" else q_arr,
                min_clearance_m=inter_margin_m,
            )
            if not ok_inter:
                return False, f"inter_arm_collision: {pair_inter} clearance={gap_inter:.4f}m < {inter_margin_m:.3f}m"
        return True, ""

    def solve_ik(
        self,
        root_mat: np.ndarray,
        target_xyz: Sequence[float],
        in_jaw_yaw_rad: float,
        *,
        q_seed: Sequence[float] | None = None,
        max_tilt_rad: float = 1.00,
        pos_tol_m: float = 0.0035,
        arm: str | None = None,
        peer_root_mat: np.ndarray | None = None,
        q_peer: Sequence[float] | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        target = np.asarray(target_xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all() or not math.isfinite(in_jaw_yaw_rad):
            return None, {"reason": "non_finite_target"}
        if target[2] < self.table_z_m - 0.012:
            return None, {
                "reason": f"table_collision_z: requested z={target[2]:.3f}m is below support plane {self.table_z_m - 0.012:.3f}m",
            }
        jaw_xy = np.array([-math.sin(in_jaw_yaw_rad), math.cos(in_jaw_yaw_rad)], dtype=float)
        is_high_transit = float(target[2]) >= self.table_z_m + 0.185
        eff_max_tilt = float(max_tilt_rad)
        min_down = math.cos(max(0.05, min(1.42, eff_max_tilt)))

        best_diag: dict[str, Any] = {"reason": "ik_did_not_converge"}
        best_pos_err = float("inf")
        first_collision_reason = ""

        def _solve_from_seed(
            seed_vec: np.ndarray, ref_vec: np.ndarray, topdown_weight: float, *, allow_tilt_rad: float | None = None
        ) -> tuple[np.ndarray, bool, dict[str, Any]]:
            nonlocal best_pos_err, best_diag
            lim_tilt = eff_max_tilt if allow_tilt_rad is None else float(allow_tilt_rad)
            lim_down = math.cos(max(0.05, min(1.42, lim_tilt)))
            td_xy_weight = max(1.15, float(topdown_weight) * 4.5) if allow_tilt_rad is None else 0.35

            def residual(v: np.ndarray) -> np.ndarray:
                m = root_mat @ self.fk.matrix(v)
                R = m[:3, :3]
                p = m[:3, 3] + R @ self.anchor_link6
                d = R[:, 0]
                y_xy = R[:2, 1]
                y_xy_unit = y_xy / max(float(np.linalg.norm(y_xy)), 1e-6)
                down_pen = max(0.0, float(d[2]) + lim_down)
                return np.r_[
                    (p - target) * 26.0,
                    (y_xy_unit - jaw_xy) * 3.2,
                    down_pen * 12.0,
                    float(d[0]) * td_xy_weight,
                    float(d[1]) * td_xy_weight,
                    (v - ref_vec) * 0.02,
                ]

            fit = least_squares(residual, seed_vec, bounds=self.bounds, max_nfev=95)
            m = root_mat @ self.fk.matrix(fit.x)
            R = m[:3, :3]
            p = m[:3, 3] + R @ self.anchor_link6
            d = R[:, 0]
            y_xy = R[:2, 1]
            y_xy_unit = y_xy / max(float(np.linalg.norm(y_xy)), 1e-6)
            pos_err = float(np.linalg.norm(p - target))
            jaw_err = float(math.acos(max(-1.0, min(1.0, float(np.dot(y_xy_unit, jaw_xy))))))
            tilt = float(math.acos(max(-1.0, min(1.0, -float(d[2])))))
            diag = {
                "pos_err_m": round(pos_err, 5),
                "jaw_err_rad": round(jaw_err, 5),
                "tilt_rad": round(tilt, 4),
            }
            if pos_err < best_pos_err:
                best_pos_err = pos_err
                best_diag = diag
            ik_ok = pos_err <= float(pos_tol_m) and jaw_err <= 0.10 and tilt <= lim_tilt + 0.04
            return fit.x.astype(float), ik_ok, diag

        q_seed_clipped: np.ndarray | None = None
        if q_seed is not None:
            q_seed_clipped = np.clip(np.asarray(q_seed, dtype=float), *self.bounds)
            sol0, ik_ok0, diag0 = _solve_from_seed(q_seed_clipped, q_seed_clipped, 0.18)
            if ik_ok0:
                col_ok0, col_reason0 = self.check_config_collision(
                    root_mat,
                    sol0,
                    arm=arm,
                    peer_root_mat=peer_root_mat,
                    q_peer=q_peer,
                    self_margin_m=0.002,
                    inter_margin_m=0.0205,
                )
                if col_ok0:
                    return sol0, diag0
                first_collision_reason = col_reason0

        alt_seeds: list[np.ndarray] = []
        if q_seed_clipped is not None:
            qs = q_seed_clipped
            alt_seeds.extend(
                [
                    np.clip(np.array([qs[0], qs[1], qs[2], qs[3], -qs[4], -1.55], dtype=float), *self.bounds),
                    np.clip(np.array([qs[0], qs[1], qs[2], qs[3], -qs[4], 1.55], dtype=float), *self.bounds),
                    np.clip(np.array([qs[0], qs[1], qs[2], qs[3], 0.0, 0.0], dtype=float), *self.bounds),
                    np.clip(np.array([qs[0], qs[1], qs[2], qs[3], 0.35, -2.60], dtype=float), *self.bounds),
                    np.clip(np.array([qs[0], qs[1], qs[2], qs[3], -0.35, 2.60], dtype=float), *self.bounds),
                ]
            )
        alt_seeds.extend(
            [
                np.clip(np.array([0.0, 0.9, 1.2, -0.5, 0.0, 0.0], dtype=float), *self.bounds),
                np.clip(np.array([0.0, 0.95, 1.25, -0.65, 0.25, -1.55], dtype=float), *self.bounds),
                np.clip(np.array([0.0, 0.95, 1.25, -0.65, -0.25, 1.55], dtype=float), *self.bounds),
                np.clip(np.array([0.45, 1.15, 1.45, -0.75, 0.2, 0.0], dtype=float), *self.bounds),
                np.clip(np.array([-0.45, 1.15, 1.45, -0.75, -0.2, 0.0], dtype=float), *self.bounds),
                np.clip(np.array([0.0, 0.75, 1.05, -0.45, 0.0, -1.55], dtype=float), *self.bounds),
                np.clip(np.array([0.0, 0.75, 1.05, -0.45, 0.0, 1.55], dtype=float), *self.bounds),
                np.zeros(6, dtype=float),
            ]
        )

        valid_candidates: list[tuple[float, np.ndarray, dict[str, Any]]] = []
        for seed in alt_seeds:
            sol, ik_ok, diag = _solve_from_seed(seed, seed, 0.26)
            if not ik_ok:
                continue
            col_ok, col_reason = self.check_config_collision(
                root_mat,
                sol,
                arm=arm,
                peer_root_mat=peer_root_mat,
                q_peer=q_peer,
                self_margin_m=0.002,
                inter_margin_m=0.0205,
            )
            if col_ok:
                dq_cost = float(np.linalg.norm(sol - q_seed_clipped)) if q_seed_clipped is not None else 0.0
                tilt_pen = 1.2 * max(0.0, float(diag["tilt_rad"]) - 0.55)
                valid_candidates.append((dq_cost + tilt_pen, sol, diag))
            elif not first_collision_reason:
                first_collision_reason = col_reason

        if valid_candidates:
            valid_candidates.sort(key=lambda item: item[0])
            return valid_candidates[0][1], valid_candidates[0][2]

        # Only relax tilt at high transit Z if no upright solution was kinematically feasible
        if is_high_transit and eff_max_tilt < 1.25:
            relaxed_tilt = 1.25
            for seed in ([q_seed_clipped] if q_seed_clipped is not None else []) + alt_seeds[:6]:
                sol, ik_ok, diag = _solve_from_seed(seed, seed, 0.22, allow_tilt_rad=relaxed_tilt)
                if not ik_ok:
                    continue
                col_ok, col_reason = self.check_config_collision(
                    root_mat,
                    sol,
                    arm=arm,
                    peer_root_mat=peer_root_mat,
                    q_peer=q_peer,
                    self_margin_m=0.002,
                    inter_margin_m=0.0205,
                )
                if col_ok:
                    dq_cost = float(np.linalg.norm(sol - q_seed_clipped)) if q_seed_clipped is not None else 0.0
                    valid_candidates.append((dq_cost + float(diag["tilt_rad"]), sol, diag))
                elif not first_collision_reason:
                    first_collision_reason = col_reason
            if valid_candidates:
                valid_candidates.sort(key=lambda item: item[0])
                return valid_candidates[0][1], valid_candidates[0][2]

        if first_collision_reason:
            best_diag["reason"] = first_collision_reason
            return None, best_diag

        best_diag["reason"] = (
            f"unreachable_ik: target {[round(float(v), 3) for v in target]} "
            f"(pos_err={best_diag.get('pos_err_m', -1):.4f}m, jaw_err={best_diag.get('jaw_err_rad', -1):.3f}rad)"
        )
        return None, best_diag

    def plan_arm_trajectory(
        self,
        *,
        arm: str,
        obs: Mapping[str, Any],
        target_xyz: Sequence[float],
        in_jaw_yaw_rad: float | None = None,
        max_tilt_rad: float = 0.95,
        gripper: float | None = None,
        commanded_grippers: Mapping[str, float] | None = None,
        commanded_arm_q: Mapping[str, np.ndarray] | None = None,
        transit_z: float | None = None,
        max_joint_step_rad: float | None = None,
        gripper_phase: str = "after_move",
        goal_pos_tol_m: float = 0.0055,
        is_breakaway: bool = False,
        endpoint_settle_steps: int | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        if arm not in ARMS:
            return None, {"violated_limit": f"invalid_arm: expected 'left' or 'right', got {arm!r}"}
        g_phase = str(gripper_phase or "after_move").strip().lower()
        if g_phase not in ("after_move", "before_descent"):
            return None, {"violated_limit": f"invalid_gripper_phase: expected 'after_move' or 'before_descent', got {gripper_phase!r}"}
        side = ARMS.index(arm)
        peer_side = 1 - side
        peer_arm = ARMS[peer_side]

        state = np.asarray(obs["states"], dtype=float)
        q_start = state[7 * side : 7 * side + 6].copy()
        q_peer_meas = state[7 * peer_side : 7 * peer_side + 6].copy()
        q_peer = q_peer_meas.copy()
        if commanded_arm_q and peer_arm in commanded_arm_q:
            q_peer_cmd = np.asarray(commanded_arm_q[peer_arm], dtype=float)
            if q_peer_cmd.shape == (6,) and float(np.max(np.abs(q_peer_cmd - q_peer_meas))) <= 0.22:
                q_peer = q_peer_cmd.copy()
        grip_now = float(commanded_grippers[arm]) if commanded_grippers and arm in commanded_grippers else float(state[7 * side + 6])
        grip_peer = float(commanded_grippers[peer_arm]) if commanded_grippers and peer_arm in commanded_grippers else float(state[7 * peer_side + 6])
        grip_target = grip_now if gripper is None else float(gripper)
        if not (0.0 <= grip_target <= 1.0):
            return None, {"violated_limit": f"gripper_range: expected [0.0, 1.0], got {grip_target}"}

        root_active = self.arm_root(arm, obs)
        root_peer = self.arm_root(peer_arm, obs)
        cur_tel = self.eef_telemetry(arm, q_start, root_active)
        tip_start = np.asarray(cur_tel["fingertip_xyz_m"], dtype=float)
        tip_goal = np.asarray(target_xyz, dtype=float)
        yaw_goal = float(cur_tel["in_jaw_yaw_rad"]) if in_jaw_yaw_rad is None else float(in_jaw_yaw_rad)
        holding_obj = grip_now < 0.85

        def _knots_to_samples(
            knots: list[np.ndarray], seg_dist_m: float = 0.0, seg_dz_m: float = 0.0, seg_dyaw: float = 0.0
        ) -> list[np.ndarray]:
            if len(knots) < 2:
                return [knots[0].copy()] if knots else []
            if holding_obj:
                if is_breakaway:
                    ph = "breakaway"
                elif seg_dz_m < -0.015:
                    ph = "touchdown"
                elif seg_dz_m > 0.030:
                    ph = "held_lift"
                else:
                    ph = "held_carry"
            else:
                ph = "approach" if seg_dz_m < -0.015 else "free_transit"
            segs = [
                TrajectorySegment(
                    label=f"k{ki}",
                    phase=ph,
                    target_joints=tuple(float(v) for v in knots[ki]),
                    is_holding=holding_obj,
                    caller_joint_cap_rad=max_joint_step_rad,
                    rotation_delta_rad=seg_dyaw / max(1, len(knots) - 1),
                    blend_zone_rad=0.06 if ki < len(knots) - 1 else 0.0,
                    settle_ticks=0,
                )
                for ki in range(1, len(knots))
            ]
            plan = blend_joint_segments(
                tuple(float(v) for v in knots[0]),
                segs,
                policy=ROBODOJO_SPEED_POLICY,
                enforce_min_holds=False,
            )
            if not plan.ticks:
                return [knots[-1].copy()]
            return [np.asarray(p, dtype=float) for p in plan.ticks]

        def _validate_samples(samples: np.ndarray) -> tuple[bool, dict[str, Any]]:
            stride = max(1, len(samples) // 24)
            sample_indices = sorted(set([0, len(samples) - 1, *range(0, len(samples), stride)]))
            for idx in sample_indices:
                ok_cfg, reason_cfg = self.check_config_collision(
                    root_active,
                    samples[idx],
                    arm=arm,
                    peer_root_mat=root_peer,
                    q_peer=q_peer,
                    self_margin_m=0.001,
                    inter_margin_m=0.020,
                )
                if not ok_cfg:
                    return False, {"violated_limit": f"{reason_cfg} at sample {idx}"}
            return True, {}

        def _try_build_arm_path(cand_tz: float | None) -> tuple[np.ndarray | None, dict[str, Any]]:
            waypoints_xyz: list[np.ndarray] = []
            if cand_tz is not None:
                tz = float(cand_tz)
                if tz < max(tip_start[2], tip_goal[2]) - 0.005:
                    tz = max(tip_start[2], tip_goal[2])
                if abs(tz - tip_start[2]) > 0.006:
                    waypoints_xyz.append(np.array([tip_start[0], tip_start[1], tz], dtype=float))
                if float(np.linalg.norm(tip_goal[:2] - tip_start[:2])) > 0.006:
                    waypoints_xyz.append(np.array([tip_goal[0], tip_goal[1], tz], dtype=float))
            waypoints_xyz.append(tip_goal)

            q_prev = q_start.copy()
            yaw_prev = float(cur_tel["in_jaw_yaw_rad"])
            arm_segments: list[np.ndarray] = []
            p_prev = tip_start.copy()

            for seg_idx, p_next in enumerate(waypoints_xyz):
                is_final = seg_idx == len(waypoints_xyz) - 1
                yaw_next = yaw_goal if (is_final or len(waypoints_xyz) > 1 and seg_idx >= 1) else yaw_prev
                dist_m = float(np.linalg.norm(p_next - p_prev))
                dyaw = abs(float(math.atan2(math.sin(yaw_next - yaw_prev), math.cos(yaw_next - yaw_prev))))
                n_via = max(1, int(math.ceil(max(dist_m / 0.035, dyaw / 0.45))))
                dyaw_signed = float(math.atan2(math.sin(yaw_next - yaw_prev), math.cos(yaw_next - yaw_prev)))
                q_knots = [q_prev.copy()]
                for k in range(1, n_via + 1):
                    alpha = k / n_via
                    pk = p_prev + alpha * (p_next - p_prev)
                    yk = yaw_prev + alpha * dyaw_signed
                    is_goal_knot = is_final and (k == n_via)
                    qk, diag = self.solve_ik(
                        root_active,
                        pk,
                        yk,
                        q_seed=q_knots[-1],
                        max_tilt_rad=min(0.96, float(max_tilt_rad)) if grip_now < 0.85 else (max_tilt_rad if is_goal_knot else max(float(max_tilt_rad), 1.15)),
                        pos_tol_m=float(goal_pos_tol_m) if is_goal_knot else 0.012,
                        arm=arm,
                        peer_root_mat=root_peer,
                        q_peer=q_peer,
                    )
                    if qk is None:
                        return None, {"violated_limit": diag["reason"], "diagnostics": diag}
                    q_knots.append(qk)

                seg_dz = float(p_next[2] - p_prev[2])
                seg_samples = _knots_to_samples(q_knots, dist_m, seg_dz, dyaw)
                seg_ok, _ = _validate_samples(np.asarray(seg_samples, dtype=float))
                if not seg_ok:
                    # Mid-segment nullspace branch jump grazed collision; re-seed backwards from destination branch
                    q_back_rev = [q_knots[-1]]
                    back_ok = True
                    for k in range(n_via - 1, -1, -1):
                        alpha = k / n_via
                        pk = p_prev + alpha * (p_next - p_prev)
                        yk = yaw_prev + alpha * dyaw_signed
                        qk_b, _ = self.solve_ik(
                            root_active,
                            pk,
                            yk,
                            q_seed=q_back_rev[-1],
                            max_tilt_rad=max_tilt_rad,
                            arm=arm,
                            peer_root_mat=root_peer,
                            q_peer=q_peer,
                        )
                        if qk_b is None:
                            back_ok = False
                            break
                        q_back_rev.append(qk_b)
                    if back_ok:
                        q_back = list(reversed(q_back_rev))
                        cand_knots = [q_prev.copy(), *q_back]
                        cand_seg = _knots_to_samples(cand_knots, dist_m, seg_dz, dyaw)
                        ok_b, _ = _validate_samples(np.asarray(cand_seg, dtype=float))
                        if ok_b:
                            seg_samples = cand_seg
                            q_knots = cand_knots
                        elif min(float(p_prev[2]), float(p_next[2])) >= self.table_z_m + 0.10:
                            q_mid = np.clip(
                                np.array(
                                    [
                                        0.5 * (q_prev[0] + q_back[0][0]),
                                        0.85,
                                        1.15,
                                        -0.50,
                                        0.0,
                                        0.5 * (q_prev[5] + q_back[0][5]),
                                    ],
                                    dtype=float,
                                ),
                                *self.bounds,
                            )
                            cand_knots2 = [q_prev.copy(), q_mid, *q_back]
                            cand_seg2 = _knots_to_samples(cand_knots2, dist_m, seg_dz, dyaw)
                            ok_b2, _ = _validate_samples(np.asarray(cand_seg2, dtype=float))
                            if ok_b2:
                                seg_samples = cand_seg2
                                q_knots = cand_knots2

                arm_segments.extend(seg_samples)
                p_prev = p_next
                yaw_prev = yaw_next
                q_prev = q_knots[-1]

            if not arm_segments:
                arm_segments = [q_start.copy(), q_start.copy()]
            cand_path = np.asarray(arm_segments, dtype=float)
            ok_full, full_err = _validate_samples(cand_path)
            if not ok_full:
                return None, full_err
            return cand_path, {}

        if transit_z is None:
            arm_path, err_diag = _try_build_arm_path(None)
            if arm_path is None:
                return None, err_diag
        else:
            req_tz = float(transit_z)
            min_tz = max(float(tip_start[2]), float(tip_goal[2]), self.table_z_m + 0.16, req_tz - 0.025)
            tz_cands = [req_tz]
            cur_c = req_tz - 0.0125
            while cur_c >= min_tz - 1e-6:
                tz_cands.append(cur_c)
                cur_c -= 0.0125
            arm_path = None
            err_diag = {"violated_limit": "unreachable_ik"}
            for cand_tz in tz_cands:
                arm_path, err_diag = _try_build_arm_path(cand_tz)
                if arm_path is not None:
                    break
            if arm_path is None:
                return None, err_diag

        # Compose full 14-DoF action block preserving commanded setpoints on BOTH arms
        full_actions = np.repeat(state[None, :], len(arm_path), axis=0).astype(np.float32)
        full_actions[:, 7 * side : 7 * side + 6] = arm_path.astype(np.float32)
        full_actions[:, 7 * peer_side : 7 * peer_side + 6] = q_peer.astype(np.float32)
        full_actions[:, 7 * peer_side + 6] = grip_peer
        eff_settle = (
            max(0, int(endpoint_settle_steps))
            if endpoint_settle_steps is not None
            else ROBODOJO_SPEED_POLICY.endpoint_settle_ticks
        )
        if abs(grip_target - grip_now) > 1e-3 and g_phase == "before_descent":
            g_sched = _gripper_ramp_schedule(grip_now, grip_target)
            pre_ramp = np.repeat(state[None, :], len(g_sched), axis=0).astype(np.float32)
            pre_ramp[:, 7 * side : 7 * side + 6] = q_start.astype(np.float32)
            pre_ramp[:, 7 * peer_side : 7 * peer_side + 6] = q_peer.astype(np.float32)
            pre_ramp[:, 7 * peer_side + 6] = grip_peer
            pre_ramp[:, 7 * side + 6] = np.asarray(g_sched, dtype=np.float32)
            full_actions[:, 7 * side + 6] = grip_target
            blocks = [pre_ramp, full_actions]
            if eff_settle > 0:
                blocks.append(np.repeat(full_actions[-1:, :], eff_settle, axis=0))
            full_actions = np.vstack(blocks)
        elif abs(grip_target - grip_now) > 1e-3:
            full_actions[:, 7 * side + 6] = grip_now
            g_sched = _gripper_ramp_schedule(grip_now, grip_target)
            g_blk = np.repeat(full_actions[-1:, :], len(g_sched), axis=0)
            g_blk[:, 7 * side + 6] = np.asarray(g_sched, dtype=np.float32)
            full_actions = np.vstack([full_actions, g_blk])
        else:
            full_actions[:, 7 * side + 6] = grip_now
            if eff_settle > 0:
                settle = np.repeat(full_actions[-1:, :], eff_settle, axis=0)
                full_actions = np.vstack([full_actions, settle])

        return full_actions, {
            "planned_frames": int(len(full_actions)),
            "target_telemetry": self.eef_telemetry(arm, arm_path[-1], root_active),
        }

    def plan_blended_waypoint_trajectory(
        self,
        *,
        arm: str,
        obs: Mapping[str, Any],
        waypoints: Sequence[Mapping[str, Any]],
        commanded_grippers: Mapping[str, float] | None = None,
        commanded_arm_q: Mapping[str, np.ndarray] | None = None,
        gripper: float | None = None,
        endpoint_settle_steps: int = 2,
        max_tilt_rad: float = 0.96,
        carry_speed_scale: float = 1.0,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Plan ONE continuous multi-segment trajectory via official `sira.trajectory_blending.blend_joint_segments`."""
        if not waypoints:
            return None, {"violated_limit": "empty_waypoints"}
        side = ARMS.index(arm)
        peer_side = 1 - side
        peer_arm = ARMS[peer_side]
        state = np.asarray(obs["states"], dtype=float)
        q_start = state[7 * side : 7 * side + 6].copy()
        q_peer = state[7 * peer_side : 7 * peer_side + 6].copy()
        if commanded_arm_q is not None and peer_arm in commanded_arm_q:
            q_pc = np.asarray(commanded_arm_q[peer_arm], dtype=float)
            if q_pc.shape == (6,) and float(np.max(np.abs(q_pc - q_peer))) <= 0.22:
                q_peer = q_pc.copy()
        root_active = self.arm_root(arm, obs)
        root_peer = self.arm_root(peer_arm, obs)
        cur_tel = self.eef_telemetry(arm, q_start, root_active)
        grip_now = (
            float(commanded_grippers[arm])
            if commanded_grippers is not None and arm in commanded_grippers
            else float(np.clip(state[7 * side + 6], 0.0, 1.0))
        )
        grip_peer = (
            float(commanded_grippers[peer_arm])
            if commanded_grippers is not None and peer_arm in commanded_grippers
            else float(np.clip(state[7 * peer_side + 6], 0.0, 1.0))
        )
        grip_val = grip_now if gripper is None else float(gripper)
        holding_flag = grip_val < 0.85

        _REGIME_TO_PHASE = {
            "empty_free": "free_transit",
            "empty_descent": "approach",
            "held_breakaway": "breakaway",
            "held_carry": "held_carry",
            "held_touchdown": "touchdown",
            "free_transit": "free_transit",
            "approach": "approach",
            "touchdown": "touchdown",
            "breakaway": "breakaway",
            "held_lift": "held_lift",
            "held_rotate": "held_rotate",
            "release": "release",
            "retract": "retract",
        }

        traj_segs: list[TrajectorySegment] = []
        p_prev = np.asarray(cur_tel["fingertip_xyz_m"], dtype=float)
        yaw_prev = float(cur_tel["in_jaw_yaw_rad"])
        q_prev = q_start.copy()

        for w_idx, wp in enumerate(waypoints):
            is_last = w_idx == len(waypoints) - 1
            raw_reg = str(wp.get("regime") or ("held_carry" if holding_flag else "free_transit"))
            phase = _REGIME_TO_PHASE.get(raw_reg, "held_carry" if holding_flag else "free_transit")
            is_hold_seg = bool(holding_flag or phase in ("breakaway", "held_lift", "held_carry", "held_rotate", "touchdown"))
            cap_j = float(wp["max_joint_step_rad"]) if wp.get("max_joint_step_rad") is not None else None
            eff_scale = max(0.20, min(1.0, float(carry_speed_scale)))
            if is_hold_seg and eff_scale < 0.999:
                scaled_cap = max(
                    ROBODOJO_SPEED_POLICY.min_step_rad_floor,
                    ROBODOJO_SPEED_POLICY.phase_cap_rad(phase) * eff_scale,
                )
                cap_j = scaled_cap if cap_j is None else min(cap_j, scaled_cap)
            hold_after = int(wp.get("hold_after_steps") or 0)
            if wp.get("q") is not None:
                q_goal = np.asarray(wp["q"], dtype=float)
                if q_goal.shape != (6,):
                    return None, {"violated_limit": "invalid_joint_target"}
                tel_g = self.eef_telemetry(arm, q_goal, root_active)
                p_next = np.asarray(tel_g["fingertip_xyz_m"], dtype=float)
                yaw_next = float(tel_g["in_jaw_yaw_rad"])
                dyaw_abs = abs(wrap_angle_rad(yaw_next - yaw_prev))
                traj_segs.append(
                    TrajectorySegment(
                        label=f"wp{w_idx}",
                        phase=phase,
                        target_joints=tuple(float(v) for v in q_goal),
                        is_holding=is_hold_seg,
                        caller_joint_cap_rad=cap_j,
                        rotation_delta_rad=dyaw_abs,
                        blend_zone_rad=0.10 if (not is_last and hold_after == 0) else 0.0,
                        settle_ticks=hold_after,
                        gripper_target=grip_val,
                    )
                )
                p_prev, yaw_prev, q_prev = p_next, yaw_next, q_goal
                continue

            p_next = np.asarray(wp["xyz"], dtype=float)
            yaw_next = yaw_prev if wp.get("yaw") is None else wrap_angle_rad(float(wp["yaw"]))
            dist_m = float(np.linalg.norm(p_next - p_prev))
            dyaw_signed = wrap_angle_rad(yaw_next - yaw_prev)
            dyaw_abs = abs(dyaw_signed)
            if dist_m < 0.003 and dyaw_abs < 0.02:
                continue
            n_via = max(1, int(math.ceil(max(dist_m / 0.045, dyaw_abs / 0.45))))
            pos_tol = float(wp.get("pos_tol_m") or (0.0055 if is_last else 0.011))
            seg_tilt = min(0.96, float(max_tilt_rad)) if holding_flag else (float(max_tilt_rad) if is_last else max(float(max_tilt_rad), 1.15))
            q_seed_cur = q_prev.copy()
            for k in range(1, n_via + 1):
                alpha = k / n_via
                pk = p_prev + alpha * (p_next - p_prev)
                yk = wrap_angle_rad(yaw_prev + alpha * dyaw_signed)
                is_goal_k = is_last and (k == n_via)
                qk, diag = self.solve_ik(
                    root_active,
                    pk,
                    yk,
                    q_seed=q_seed_cur,
                    max_tilt_rad=seg_tilt,
                    pos_tol_m=pos_tol if is_goal_k else max(pos_tol, 0.011),
                    arm=arm,
                    peer_root_mat=root_peer,
                    q_peer=q_peer,
                )
                if qk is None:
                    return None, {"violated_limit": str(diag.get("reason") or "blended_ik_unreachable"), "waypoint_index": w_idx}
                is_end_of_wp = k == n_via
                traj_segs.append(
                    TrajectorySegment(
                        label=f"wp{w_idx}_k{k}",
                        phase=phase,
                        target_joints=tuple(float(v) for v in qk),
                        is_holding=is_hold_seg,
                        caller_joint_cap_rad=cap_j,
                        rotation_delta_rad=dyaw_abs if (is_hold_seg and dyaw_abs >= ROBODOJO_SPEED_POLICY.large_rotation_threshold_rad) else (dyaw_abs / n_via),
                        blend_zone_rad=0.10 if (not is_goal_k and (not is_end_of_wp or hold_after == 0)) else 0.0,
                        settle_ticks=(hold_after if is_end_of_wp else 0),
                        gripper_target=grip_val,
                        require_contact_stop=(is_goal_k and phase in ("touchdown", "approach")),
                    )
                )
                q_seed_cur = qk
            p_prev, yaw_prev, q_prev = p_next, yaw_next, q_seed_cur

        if not traj_segs:
            full_noop = np.repeat(state[None, :], 1, axis=0).astype(np.float32)
            full_noop[:, 7 * side : 7 * side + 6] = q_start.astype(np.float32)
            full_noop[:, 7 * peer_side : 7 * peer_side + 6] = q_peer.astype(np.float32)
            full_noop[:, 7 * side + 6] = grip_val
            full_noop[:, 7 * peer_side + 6] = grip_peer
            return full_noop, {
                "planned_frames": 1,
                "max_observed_step_by_phase": {},
                "max_observed_accel_by_phase": {},
                "saved_settle_ticks": 0,
                "target_telemetry": self.eef_telemetry(arm, q_start, root_active),
            }

        # Apply endpoint settle on final segment only
        if endpoint_settle_steps > 0:
            last_s = traj_segs[-1]
            traj_segs[-1] = TrajectorySegment(
                label=last_s.label,
                phase=last_s.phase,
                target_joints=last_s.target_joints,
                is_holding=last_s.is_holding,
                caller_joint_cap_rad=last_s.caller_joint_cap_rad,
                rotation_delta_rad=last_s.rotation_delta_rad,
                blend_zone_rad=0.0,
                settle_ticks=int(last_s.settle_ticks) + int(endpoint_settle_steps),
                gripper_target=last_s.gripper_target,
                require_contact_stop=last_s.require_contact_stop,
            )

        plan = blend_joint_segments(
            tuple(float(v) for v in q_start),
            traj_segs,
            policy=ROBODOJO_SPEED_POLICY,
            enforce_min_holds=False,
        )
        arm_path = np.asarray(plan.ticks, dtype=float)
        stride = max(1, len(arm_path) // 24)
        for idx in sorted(set([0, len(arm_path) - 1, *range(0, len(arm_path), stride)])):
            ok_cfg, reason_cfg = self.check_config_collision(
                root_active,
                arm_path[idx],
                arm=arm,
                peer_root_mat=root_peer,
                q_peer=q_peer,
                self_margin_m=0.001,
                inter_margin_m=0.020,
            )
            if not ok_cfg:
                return None, {"violated_limit": f"{reason_cfg} at sample {idx}"}

        full_actions = np.repeat(state[None, :], len(arm_path), axis=0).astype(np.float32)
        full_actions[:, 7 * side : 7 * side + 6] = arm_path.astype(np.float32)
        full_actions[:, 7 * peer_side : 7 * peer_side + 6] = q_peer.astype(np.float32)
        full_actions[:, 7 * side + 6] = grip_val
        full_actions[:, 7 * peer_side + 6] = grip_peer
        return full_actions, {
            "planned_frames": int(len(full_actions)),
            "saved_settle_ticks": int(plan.saved_settle_ticks),
            "max_observed_step_by_phase": dict(plan.max_observed_step_by_phase),
            "max_observed_accel_by_phase": dict(getattr(plan, "max_observed_accel_by_phase", {}) or {}),
            "target_telemetry": self.eef_telemetry(arm, arm_path[-1], root_active),
        }


def _make_sam3_http_detector(
    sam3_url: str,
    *,
    timeout_s: float = 45.0,
    max_per_prompt: int = 4,
) -> Callable[[Image.Image, Sequence[str], float], list[dict[str, Any]]]:
    """Build a read-only open-vocabulary SAM3 HTTP detector returning boxes and decoded boolean masks."""
    endpoint = f"{str(sam3_url).rstrip('/')}/segment"

    def _run(rgb: Image.Image, labels: Sequence[str], threshold: float) -> list[dict[str, Any]]:
        clean = list(dict.fromkeys(str(q).strip() for q in labels if str(q).strip()))
        if not clean:
            return []
        buf = io.BytesIO()
        rgb.convert("RGB").save(buf, format="PNG")
        payload = {
            "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "prompts": clean,
            "confidence": float(threshold),
            "max_per_prompt": int(max_per_prompt),
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"SAM3 server error: {data.get('error', 'unknown')}")
        w, h = rgb.size
        out: list[dict[str, Any]] = []
        for det in data.get("detections") or []:
            bx = det.get("bbox_px")
            if not isinstance(bx, list) or len(bx) != 4:
                continue
            item: dict[str, Any] = {
                "label": str(det.get("prompt") or ""),
                "score": float(det.get("score", 0.0)),
                "box": [float(v) for v in bx],
            }
            mask_b64 = det.get("mask_png_base64")
            if isinstance(mask_b64, str) and mask_b64:
                m_img = Image.open(io.BytesIO(base64.b64decode(mask_b64))).convert("L")
                if m_img.size != (w, h):
                    m_img = m_img.resize((w, h), Image.NEAREST)
                item["mask"] = np.asarray(m_img, dtype=np.uint8) > 127
            out.append(item)
        return out

    return _run


def _make_fast_stereo_http_estimator(
    fast_stereo_url: str,
    *,
    timeout_s: float = 45.0,
) -> Callable[..., dict[str, Any]]:
    """Build a read-only HTTP client for a fail-closed C-Fast-FoundationStereo server (`check_lr_consistency=True`)."""
    endpoint = f"{str(fast_stereo_url).rstrip('/')}/stereo_rectified"

    def _run(
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        fx_px: float,
        baseline_m: float,
        min_depth_m: float = 0.05,
        max_depth_m: float = 2.0,
        check_lr_consistency: bool = True,
    ) -> dict[str, Any]:
        buf_l = io.BytesIO()
        buf_r = io.BytesIO()
        Image.fromarray(np.asarray(left_rgb, dtype=np.uint8)).convert("RGB").save(buf_l, format="PNG")
        Image.fromarray(np.asarray(right_rgb, dtype=np.uint8)).convert("RGB").save(buf_r, format="PNG")
        payload = {
            "left_png_base64": base64.b64encode(buf_l.getvalue()).decode("ascii"),
            "right_png_base64": base64.b64encode(buf_r.getvalue()).decode("ascii"),
            "fx_px": float(fx_px),
            "baseline_m": float(baseline_m),
            "min_depth_m": float(min_depth_m),
            "max_depth_m": float(max_depth_m),
            "check_lr_consistency": bool(check_lr_consistency),
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(f"FastFoundationStereo server error: {data.get('error', 'unknown')}")
        scale = float(data.get("depth_u16_scale", 10000.0))
        d_img = Image.open(io.BytesIO(base64.b64decode(str(data["depth_u16_png_base64"]))))
        m_img = Image.open(io.BytesIO(base64.b64decode(str(data["valid_mask_png_base64"])))).convert("L")
        depth_m = (np.asarray(d_img, dtype=np.float32) / max(1.0, scale)).astype(np.float32)
        valid_mask = np.asarray(m_img, dtype=np.uint8) > 127
        depth_m = np.where(valid_mask, depth_m, 0.0).astype(np.float32)
        return {
            "depth_m": depth_m,
            "valid_mask": np.ascontiguousarray(valid_mask, dtype=np.bool_),
            "valid_fraction": float(data.get("valid_fraction", float(np.mean(valid_mask)) if valid_mask.size else 0.0)),
            "latency_ms": float(data.get("latency_ms", 0.0)),
            "provider": str(data.get("provider", "http")),
            "model_id": str(data.get("model_id", "nvidia/C-Fast-FoundationStereo")),
        }

    return _run


def _wrap_fast_stereo_estimator(estimator_obj: Any) -> Callable[..., dict[str, Any]]:
    """Wrap either an EvidenceScene `FastFoundationStereoEstimator` instance or a compatible callable."""
    if hasattr(estimator_obj, "estimate_depth") and callable(estimator_obj.estimate_depth):
        def _run(
            left_rgb: np.ndarray,
            right_rgb: np.ndarray,
            *,
            fx_px: float,
            baseline_m: float,
            min_depth_m: float = 0.05,
            max_depth_m: float = 2.0,
            check_lr_consistency: bool = True,
        ) -> dict[str, Any]:
            res = estimator_obj.estimate_depth(
                np.asarray(left_rgb, dtype=np.uint8),
                np.asarray(right_rgb, dtype=np.uint8),
                fx_px=float(fx_px),
                baseline_m=float(baseline_m),
                min_depth_m=float(min_depth_m),
                max_depth_m=float(max_depth_m),
                check_lr_consistency=bool(check_lr_consistency),
            )
            return {
                "depth_m": np.asarray(res.depth_m, dtype=np.float32),
                "valid_mask": np.asarray(res.valid_mask, dtype=np.bool_),
                "valid_fraction": float(res.valid_fraction),
                "latency_ms": float(res.latency_ms),
                "provider": str(res.provider),
                "model_id": str(res.model_id),
            }

        return _run
    if callable(estimator_obj):
        return estimator_obj
    raise TypeError(f"Unsupported fast_stereo_estimator object: {type(estimator_obj).__name__}")


def _voxel_subsample_points_3d(pts_xyz: np.ndarray, *, voxel_m: float = 0.005, max_points: int = 3200) -> np.ndarray:
    """Deterministic voxel-grid centroid subsampling preserving metric 3D geometry without altering density balance."""
    arr = np.asarray(pts_xyz, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if len(arr) <= max_points and voxel_m <= 0.0:
        return arr.copy()
    v = max(1e-4, float(voxel_m))
    keys = np.floor(arr / v).astype(np.int64)
    _, first_idx = np.unique(keys, axis=0, return_index=True)
    sub = arr[np.sort(first_idx)]
    if len(sub) > int(max_points):
        step = max(1, len(sub) // int(max_points))
        sub = sub[::step][: int(max_points)]
    return np.ascontiguousarray(sub, dtype=np.float64)


def _compute_fusiello_rectified_stereo_world_points(
    *,
    rgb_a: np.ndarray,
    pose_a_usd: np.ndarray,
    K_a: np.ndarray,
    robot_mask_a: np.ndarray | None,
    rgb_b: np.ndarray,
    pose_b_usd: np.ndarray,
    K_b: np.ndarray,
    robot_mask_b: np.ndarray | None,
    stereo_fn: Callable[..., dict[str, Any]],
    table_z_m: float,
    rect_wh: tuple[int, int] = (320, 240),
    min_baseline_m: float = 0.024,
    max_baseline_m: float = 0.22,
    max_rel_rot_deg: float = 15.0,
    max_forward_ratio: float = 0.30,
) -> dict[str, Any]:
    """Exact Fusiello-Trucco-Verri SO(3) epipolar rectification + fail-closed L-R stereo 3D backprojection.

    Strictly rejects non-rectifiable epipole-inside-image pairs (e.g., wide forward translation
    between overhead and wrist views) instead of fabricating depth.
    """
    img0 = np.asarray(rgb_a, dtype=np.uint8)
    img1 = np.asarray(rgb_b, dtype=np.uint8)
    if img0.ndim != 3 or img1.ndim != 3 or img0.shape[:2] != img1.shape[:2]:
        return {"valid": False, "reason": "image_shape_mismatch", "points_world": np.zeros((0, 3), dtype=np.float64)}
    h, w = int(img0.shape[0]), int(img0.shape[1])

    T0_cv = np.asarray(pose_a_usd, dtype=np.float64) @ USD_TO_CV
    T1_cv = np.asarray(pose_b_usd, dtype=np.float64) @ USD_TO_CV
    c0, R0 = T0_cv[:3, 3].copy(), T0_cv[:3, :3].copy()
    c1, R1 = T1_cv[:3, 3].copy(), T1_cv[:3, :3].copy()
    K0 = np.asarray(K_a, dtype=np.float64).reshape(3, 3)
    K1 = np.asarray(K_b, dtype=np.float64).reshape(3, 3)
    rob0 = (
        np.asarray(robot_mask_a, dtype=bool)
        if robot_mask_a is not None
        else np.zeros((h, w), dtype=bool)
    )
    rob1 = (
        np.asarray(robot_mask_b, dtype=bool)
        if robot_mask_b is not None
        else np.zeros((h, w), dtype=bool)
    )

    b_vec = c1 - c0
    baseline_m = float(np.linalg.norm(b_vec))
    if not (float(min_baseline_m) <= baseline_m <= float(max_baseline_m)):
        return {
            "valid": False,
            "reason": f"baseline_out_of_range:{baseline_m:.4f}m",
            "baseline_m": baseline_m,
            "points_world": np.zeros((0, 3), dtype=np.float64),
        }

    R_rel = R1.T @ R0
    cos_rot = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
    rel_rot_deg = math.degrees(math.acos(cos_rot))
    if rel_rot_deg > float(max_rel_rot_deg):
        return {
            "valid": False,
            "reason": f"relative_rotation_too_large:{rel_rot_deg:.2f}deg",
            "baseline_m": baseline_m,
            "rel_rot_deg": rel_rot_deg,
            "points_world": np.zeros((0, 3), dtype=np.float64),
        }

    z_avg = R0[:, 2] + R1[:, 2]
    z_norm = float(np.linalg.norm(z_avg))
    if z_norm < 1e-6:
        return {"valid": False, "reason": "degenerate_optical_axes", "points_world": np.zeros((0, 3), dtype=np.float64)}
    z_avg = z_avg / z_norm
    e1 = b_vec / baseline_m
    forward_ratio = abs(float(np.dot(e1, z_avg)))
    if forward_ratio > float(max_forward_ratio):
        return {
            "valid": False,
            "reason": f"epipole_too_close_forward_ratio:{forward_ratio:.3f}",
            "baseline_m": baseline_m,
            "rel_rot_deg": rel_rot_deg,
            "forward_ratio": forward_ratio,
            "points_world": np.zeros((0, 3), dtype=np.float64),
        }

    y_avg = R0[:, 1] + R1[:, 1]
    y_norm = float(np.linalg.norm(y_avg))
    y_avg = (y_avg / y_norm) if y_norm > 1e-6 else R0[:, 1]

    e2 = np.cross(z_avg, e1)
    e2_norm = float(np.linalg.norm(e2))
    if e2_norm < 1e-6:
        return {"valid": False, "reason": "collinear_baseline_and_optical_axis", "points_world": np.zeros((0, 3), dtype=np.float64)}
    e2 = e2 / e2_norm
    # Canonical left-to-right ordering keeps rectified images upright and guarantees u_L - u_R = f*b/Z > 0
    swapped = False
    if float(np.dot(e2, y_avg)) < 0.0:
        img0, c0, R0, K0, rob0, img1, c1, R1, K1, rob1 = img1, c1, R1, K1, rob1, img0, c0, R0, K0, rob0
        e1 = -e1
        e2 = -e2
        swapped = True
    e3 = np.cross(e1, e2)
    e3 = e3 / max(1e-9, float(np.linalg.norm(e3)))
    R_rect = np.column_stack([e1, e2, e3])

    R_r0 = R_rect.T @ R0
    R_r1 = R_rect.T @ R1
    w_r, h_r = int(rect_wh[0]), int(rect_wh[1])
    scale = min(float(w_r) / float(w), float(h_r) / float(h))
    fx_r = 0.5 * (float(K0[0, 0]) + float(K1[0, 0])) * scale
    fy_r = 0.5 * (float(K0[1, 1]) + float(K1[1, 1])) * scale
    K_r = np.array([[fx_r, 0.0, 0.5 * w_r], [0.0, fy_r, 0.5 * h_r], [0.0, 0.0, 1.0]], dtype=np.float64)

    m0x, m0y = cv2.initUndistortRectifyMap(K0, None, R_r0, K_r, (w_r, h_r), cv2.CV_32FC1)
    m1x, m1y = cv2.initUndistortRectifyMap(K1, None, R_r1, K_r, (w_r, h_r), cv2.CV_32FC1)
    in0 = (m0x >= 1.0) & (m0x <= float(w - 2)) & (m0y >= 1.0) & (m0y <= float(h - 2))
    in1 = (m1x >= 1.0) & (m1x <= float(w - 2)) & (m1y >= 1.0) & (m1y <= float(h - 2))
    if float(np.mean(in0)) < 0.30 or float(np.mean(in1)) < 0.30:
        return {
            "valid": False,
            "reason": "insufficient_rectified_overlap",
            "baseline_m": baseline_m,
            "rel_rot_deg": rel_rot_deg,
            "points_world": np.zeros((0, 3), dtype=np.float64),
        }

    rect0 = cv2.remap(img0, m0x, m0y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rect1 = cv2.remap(img1, m1x, m1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rob0_r = cv2.remap(rob0.astype(np.uint8), m0x, m0y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) > 0
    rob1_r = cv2.remap(rob1.astype(np.uint8), m1x, m1y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) > 0

    est = stereo_fn(
        rect0,
        rect1,
        fx_px=float(fx_r),
        baseline_m=float(baseline_m),
        min_depth_m=0.05,
        max_depth_m=1.6,
        check_lr_consistency=True,
    )
    depth_m = np.asarray(est["depth_m"], dtype=np.float32)
    valid = np.asarray(est["valid_mask"], dtype=bool) & in0 & (~rob0_r) & (depth_m > 0.04)

    # Also enforce right-view in-bounds + non-robot mask at the matched disparity pixel u_R = u_L - fx*b/Z
    vs, us = np.nonzero(valid)
    if len(vs) < 30:
        return {
            "valid": False,
            "reason": "insufficient_lr_consistent_pixels",
            "baseline_m": baseline_m,
            "rel_rot_deg": rel_rot_deg,
            "valid_fraction": float(est.get("valid_fraction", 0.0)),
            "latency_ms": float(est.get("latency_ms", 0.0)),
            "points_world": np.zeros((0, 3), dtype=np.float64),
        }
    ds = depth_m[vs, us].astype(np.float64)
    disp = (fx_r * baseline_m) / np.maximum(ds, 1e-4)
    ur = np.rint(us.astype(np.float64) - disp).astype(np.int32)
    keep_r = (ur >= 0) & (ur < w_r)
    vs = vs[keep_r]
    us = us[keep_r]
    ds = ds[keep_r]
    ur = ur[keep_r]
    ok_r = in1[vs, ur] & (~rob1_r[vs, ur])
    vs, us, ds = vs[ok_r], us[ok_r], ds[ok_r]
    if len(vs) < 30:
        return {
            "valid": False,
            "reason": "insufficient_non_robot_stereo_pixels",
            "baseline_m": baseline_m,
            "rel_rot_deg": rel_rot_deg,
            "points_world": np.zeros((0, 3), dtype=np.float64),
        }

    pts_r = np.column_stack(
        [
            (us.astype(np.float64) - K_r[0, 2]) * ds / fx_r,
            (vs.astype(np.float64) - K_r[1, 2]) * ds / fy_r,
            ds,
        ]
    )
    pts_w = c0[None, :] + pts_r @ R_rect.T
    z_ok = (pts_w[:, 2] >= float(table_z_m) - 0.015) & (pts_w[:, 2] <= float(table_z_m) + 0.38)
    pts_w = np.ascontiguousarray(pts_w[z_ok], dtype=np.float64)
    return {
        "valid": len(pts_w) >= 30,
        "reason": "" if len(pts_w) >= 30 else "no_points_in_workspace_z",
        "points_world": pts_w,
        "point_count": int(len(pts_w)),
        "baseline_m": round(baseline_m, 4),
        "rel_rot_deg": round(rel_rot_deg, 2),
        "forward_ratio": round(forward_ratio, 3),
        "swapped_lr": swapped,
        "valid_fraction": round(float(est.get("valid_fraction", 0.0)), 4),
        "latency_ms": round(float(est.get("latency_ms", 0.0)), 2),
        "provider": str(est.get("provider", "unknown")),
        "model_id": str(est.get("model_id", "nvidia/C-Fast-FoundationStereo")),
    }


class CalibratedVisionOwner:
    """Perception owner: calibrated RGB cameras + open-vocabulary detector (SAM3 masks or GrabCut contours)."""

    def __init__(
        self,
        robodojo_root: Path,
        kinematics: BimanualKinematicsPlanner,
        *,
        detector: Callable[[Image.Image, Sequence[str], float], list[dict[str, Any]]] | None = None,
        detector_path: Path | None = None,
        sam3_url: str | None = None,
        fast_stereo_url: str | None = None,
        fast_stereo_estimator: Any | None = None,
        clip_scorer: Callable[[Sequence[Image.Image], Sequence[str]], list[list[float]]] | None = None,
        clip_path: Path | None = None,
        dinov2_encoder: Callable[[Sequence[np.ndarray]], np.ndarray] | None = None,
        dinov2_path: Path | None = None,
    ) -> None:
        self.robodojo_root = Path(robodojo_root)
        self.kinematics = kinematics
        self._detector = detector
        self._detector_path = Path(detector_path) if detector_path is not None else None
        self._sam3_url = str(sam3_url).strip() if sam3_url and str(sam3_url).strip() else None
        self._fast_stereo_url = (
            str(fast_stereo_url).strip() if fast_stereo_url and str(fast_stereo_url).strip() else None
        )
        self._fast_stereo_fn: Callable[..., dict[str, Any]] | None = (
            _wrap_fast_stereo_estimator(fast_stereo_estimator)
            if fast_stereo_estimator is not None
            else (_make_fast_stereo_http_estimator(self._fast_stereo_url) if self._fast_stereo_url is not None else None)
        )
        self._wrist_stereo_episode_id: str | None = None
        self._wrist_stereo_epoch: int = -1
        self._wrist_stereo_history: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
        self._wrist_stereo_pair_cache: dict[tuple[str, int, int, int], dict[str, Any]] = {}
        self._dense_stereo_points_by_epoch: dict[int, list[np.ndarray]] = {}
        self._clip_scorer = clip_scorer
        self._clip_path = Path(clip_path) if clip_path is not None else None
        self._dinov2_encoder = dinov2_encoder
        self._dinov2_path = Path(dinov2_path) if dinov2_path is not None else None
        self._wm_contexts: dict[str, dict[str, Any]] = {}
        self._wm_seq = 0
        self._planar_templates: dict[str, dict[str, Any]] = {}
        self._planar_seq = 0
        self._det_frame_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}
        self._seg_frame_cache: dict[tuple[str, int, int, int, int], tuple[np.ndarray, str]] = {}
        self._last_detection_masks: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._cache_frame_order: list[str] = []
        self._affordance_registry = _ESObjectKnowledgeRegistry() if _ESObjectKnowledgeRegistry is not None else None

        template_consts = _load_template_constants(self.robodojo_root / "env_cfg" / "camera" / "template.py")
        cam_cfg = yaml.safe_load((self.robodojo_root / "env_cfg" / "camera" / "camera_config.yml").read_text(encoding="utf-8"))
        robot_cfg = yaml.safe_load((self.robodojo_root / "Assets" / "Robots" / "x5" / "robot_config.yml").read_text(encoding="utf-8"))

        self.wrist_link6_to_camera = URDFChainFK(
            self.kinematics.urdf_path, [], base_link="link6", tip_link="camera"
        ).matrix([])
        wrist_cam_entry = (robot_cfg.get("camera") or [{}])[0]
        self.wrist_local_pose = _local_camera_pose(
            {"pos": wrist_cam_entry.get("pos", [0.0, 0.0, 0.001]), "ori": wrist_cam_entry.get("ori", [0.0, -80.0, -90.0])}
        )

        head_entry = cam_cfg["cam_head"]["camera"]
        head_spec = template_consts[{"Gemini_345Lg": "GEMINI_345LG", "d435": "D435"}[head_entry["type"]]]
        wrist_spec = template_consts[{"Gemini_345Lg": "GEMINI_345LG", "d435": "D435"}[wrist_cam_entry.get("type", "d435")]]

        self.head_pose = _local_camera_pose(head_entry)
        self.head_intrinsic = self._build_intrinsic(head_spec)
        self.wrist_intrinsic = self._build_intrinsic(wrist_spec)

    @property
    def has_fast_stereo(self) -> bool:
        return self._fast_stereo_fn is not None

    def clear_wrist_stereo_history(self) -> None:
        self._wrist_stereo_episode_id = None
        self._wrist_stereo_epoch = -1
        self._wrist_stereo_history = {"left": [], "right": []}
        self._wrist_stereo_pair_cache.clear()
        self._dense_stereo_points_by_epoch.clear()

    def record_wrist_observation(
        self,
        obs: Mapping[str, Any],
        *,
        episode_id: str,
        tick: int,
        scene_epoch: int,
    ) -> None:
        """Record calibrated static-scene wrist camera snapshots for motion-parallax dense stereo."""
        ep_s = str(episode_id)
        sc_ep = int(scene_epoch)
        if self._wrist_stereo_episode_id != ep_s:
            self.clear_wrist_stereo_history()
            self._wrist_stereo_episode_id = ep_s
            self._wrist_stereo_epoch = sc_ep
        elif self._wrist_stereo_epoch != sc_ep:
            # Static-scene epoch changed (contact/grasp/placement): discard prior-epoch frames & points
            self._wrist_stereo_epoch = sc_ep
            self._wrist_stereo_history = {"left": [], "right": []}
            self._wrist_stereo_pair_cache.clear()
            self._dense_stereo_points_by_epoch.clear()

        for arm_name, cam_name in (("left", "cam_left_wrist"), ("right", "cam_right_wrist")):
            if cam_name not in obs or "states" not in obs:
                continue
            hist = self._wrist_stereo_history[arm_name]
            if hist and int(hist[-1]["tick"]) == int(tick):
                continue
            rgb = np.asarray(obs[cam_name], dtype=np.uint8)
            h, w = rgb.shape[:2]
            pose_u, K_mat = self.camera_calibration(cam_name, obs)
            rob_m = self.robot_exclusion_mask((h, w), obs, pose_u, K_mat)
            hist.append(
                {
                    "tick": int(tick),
                    "scene_epoch": sc_ep,
                    "arm": arm_name,
                    "camera": cam_name,
                    "rgb": rgb.copy(),
                    "pose_usd": pose_u.copy(),
                    "K": K_mat.copy(),
                    "robot_mask": rob_m.copy(),
                }
            )
            if len(hist) > 10:
                del hist[0]

    def cached_dense_stereo_points(self, scene_epoch: int | None = None, *, max_points: int = 3200) -> np.ndarray:
        """Return verified static-scene FastFoundationStereo 3D world points for the active epoch."""
        ep_key = self._wrist_stereo_epoch if scene_epoch is None else int(scene_epoch)
        chunks = self._dense_stereo_points_by_epoch.get(ep_key) or []
        if not chunks:
            return np.zeros((0, 3), dtype=np.float64)
        stacked = np.vstack(chunks)
        return _voxel_subsample_points_3d(stacked, voxel_m=0.005, max_points=max_points)

    def estimate_dense_wrist_stereo(
        self,
        obs: Mapping[str, Any],
        *,
        arm: str | None = None,
        episode_id: str = "",
        tick: int = -1,
        scene_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Run fail-closed FastFoundationStereo on the best geometrically rectifiable static-scene wrist pair."""
        if self._fast_stereo_fn is None:
            return {"valid": False, "reason": "fast_stereo_not_configured", "points_world": np.zeros((0, 3), dtype=np.float64)}
        ep_key = self._wrist_stereo_epoch if scene_epoch is None else int(scene_epoch)
        if episode_id and tick >= 0:
            self.record_wrist_observation(obs, episode_id=episode_id, tick=tick, scene_epoch=ep_key)

        arms_to_check = [arm] if arm in ARMS else list(ARMS)
        best_pair: tuple[float, str, dict[str, Any], dict[str, Any]] | None = None
        for a_name in arms_to_check:
            hist = [f for f in self._wrist_stereo_history.get(a_name, []) if int(f["scene_epoch"]) == ep_key]
            if len(hist) < 2:
                continue
            cur_f = hist[-1]
            T1 = cur_f["pose_usd"] @ USD_TO_CV
            c1, R1 = T1[:3, 3], T1[:3, :3]
            for prev_f in hist[:-1]:
                T0 = prev_f["pose_usd"] @ USD_TO_CV
                c0, R0 = T0[:3, 3], T0[:3, :3]
                b_vec = c1 - c0
                b = float(np.linalg.norm(b_vec))
                if not (0.025 <= b <= 0.18):
                    continue
                cos_r = max(-1.0, min(1.0, 0.5 * (float(np.trace(R1.T @ R0)) - 1.0)))
                rot_deg = math.degrees(math.acos(cos_r))
                if rot_deg > 14.0:
                    continue
                z_avg = R0[:, 2] + R1[:, 2]
                z_n = float(np.linalg.norm(z_avg))
                if z_n < 1e-6:
                    continue
                fwd = abs(float(np.dot(b_vec / b, z_avg / z_n)))
                if fwd > 0.28:
                    continue
                # Prefer baseline near 5.5cm, near-zero relative rotation, and minimal forward epipole drift
                cost = abs(b - 0.055) * 12.0 + rot_deg * 0.06 + fwd * 2.5
                if best_pair is None or cost < best_pair[0]:
                    best_pair = (cost, a_name, prev_f, cur_f)

        if best_pair is None:
            return {"valid": False, "reason": "no_rectifiable_static_wrist_pair", "points_world": np.zeros((0, 3), dtype=np.float64)}

        _, a_name, f0, f1 = best_pair
        cache_key = (a_name, ep_key, int(f0["tick"]), int(f1["tick"]))
        if cache_key in self._wrist_stereo_pair_cache:
            return self._wrist_stereo_pair_cache[cache_key]

        try:
            res = _compute_fusiello_rectified_stereo_world_points(
                rgb_a=f0["rgb"],
                pose_a_usd=f0["pose_usd"],
                K_a=f0["K"],
                robot_mask_a=f0["robot_mask"],
                rgb_b=f1["rgb"],
                pose_b_usd=f1["pose_usd"],
                K_b=f1["K"],
                robot_mask_b=f1["robot_mask"],
                stereo_fn=self._fast_stereo_fn,
                table_z_m=float(self.kinematics.table_z_m),
                rect_wh=(320, 240),
            )
        except Exception as exc:
            res = {
                "valid": False,
                "reason": f"fast_stereo_error:{type(exc).__name__}:{exc}",
                "points_world": np.zeros((0, 3), dtype=np.float64),
            }
        res["arm"] = a_name
        res["ticks"] = [int(f0["tick"]), int(f1["tick"])]
        self._wrist_stereo_pair_cache[cache_key] = res
        if res.get("valid") and len(res.get("points_world", ())) > 0:
            self._dense_stereo_points_by_epoch.setdefault(ep_key, []).append(
                _voxel_subsample_points_3d(res["points_world"], voxel_m=0.004, max_points=3600)
            )
        return res

    @staticmethod
    def _build_intrinsic(spec: Mapping[str, Any]) -> np.ndarray:
        w, h = spec["resolution"]
        fx = float(w) * float(spec["focal_length"]) / float(spec["horizontal_aperture"])
        fy = float(h) * float(spec["focal_length"]) / float(spec["vertical_aperture"])
        return np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)

    def _ensure_detector(self) -> Callable[[Image.Image, Sequence[str], float], list[dict[str, Any]]]:
        if self._detector is not None:
            return self._detector
        if self._sam3_url is not None:
            raw_sam3 = _make_sam3_http_detector(self._sam3_url)

            def _run_sam3(rgb: Image.Image, labels: Sequence[str], threshold: float) -> list[dict[str, Any]]:
                clean = list(dict.fromkeys(str(q).strip() for q in labels if str(q).strip()))
                if not clean:
                    return []
                rgb_bytes = rgb.tobytes()
                f_key = f"sam3:{rgb.size[0]}x{rgb.size[1]}:" + hashlib.blake2b(rgb_bytes, digest_size=12).hexdigest()
                if f_key not in self._cache_frame_order:
                    self._cache_frame_order.append(f_key)
                    if len(self._cache_frame_order) > 16:
                        evict = self._cache_frame_order.pop(0)
                        for ck in [k for k in self._det_frame_cache if k[0] == evict]:
                            self._det_frame_cache.pop(ck, None)
                        for sk in [k for k in self._seg_frame_cache if k[0] == evict]:
                            self._seg_frame_cache.pop(sk, None)
                req_thr = float(threshold)
                missing = [
                    q
                    for q in clean
                    if (f_key, q) not in self._det_frame_cache or self._det_frame_cache[(f_key, q)][0] > req_thr + 1e-6
                ]
                if missing:
                    run_thr = min(0.16, req_thr)
                    dets_raw = raw_sam3(rgb, missing, run_thr)
                    grouped: dict[str, list[dict[str, Any]]] = {q: [] for q in missing}
                    for item in dets_raw:
                        lbl = str(item.get("label") or "")
                        if lbl in grouped:
                            grouped[lbl].append(item)
                    for q, rows in grouped.items():
                        self._det_frame_cache[(f_key, q)] = (run_thr, rows)
                out: list[dict[str, Any]] = []
                for q in clean:
                    _, q_rows = self._det_frame_cache[(f_key, q)]
                    for item in q_rows:
                        if float(item["score"]) >= req_thr:
                            out.append(dict(item))
                return out

            self._detector = _run_sam3
            return self._detector
        if self._detector_path is None:
            raise RuntimeError("No open-vocabulary detector configured on CalibratedVisionOwner")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(self._detector_path, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(self._detector_path, local_files_only=True).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        def _run(rgb: Image.Image, labels: Sequence[str], threshold: float) -> list[dict[str, Any]]:
            clean = list(dict.fromkeys(q.strip().lower() for q in labels if str(q).strip()))
            if not clean:
                return []
            rgb_bytes = rgb.tobytes()
            f_key = f"{rgb.size[0]}x{rgb.size[1]}:" + hashlib.blake2b(rgb_bytes, digest_size=12).hexdigest()
            if f_key not in self._cache_frame_order:
                self._cache_frame_order.append(f_key)
                if len(self._cache_frame_order) > 16:
                    evict = self._cache_frame_order.pop(0)
                    for ck in [k for k in self._det_frame_cache if k[0] == evict]:
                        self._det_frame_cache.pop(ck, None)
                    for sk in [k for k in self._seg_frame_cache if k[0] == evict]:
                        self._seg_frame_cache.pop(sk, None)
            req_thr = float(threshold)
            missing: list[str] = []
            for q in clean:
                cached = self._det_frame_cache.get((f_key, q))
                if cached is None or cached[0] > req_thr + 1e-6:
                    missing.append(q)
            if missing:
                run_thr = min(0.10, req_thr)
                # Micro-batch at most 2 queries per Swin-B forward pass so peak activation VRAM stays <0.65 GiB on 15 GB GPUs
                for b_start in range(0, len(missing), 2):
                    batch_q = missing[b_start : b_start + 2]
                    inputs = processor(
                        images=[rgb] * len(batch_q),
                        text=[f"{q}." for q in batch_q],
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
                    with torch.inference_mode():
                        outputs = model(**inputs)
                    res = processor.post_process_grounded_object_detection(
                        outputs,
                        inputs["input_ids"],
                        target_sizes=[rgb.size[::-1]] * len(batch_q),
                        threshold=run_thr,
                        text_threshold=min(0.25, run_thr),
                    )
                    for q, r in zip(batch_q, res):
                        q_rows = [
                            {"label": q, "score": float(sc), "box": [float(v) for v in bx.tolist()]}
                            for bx, sc in zip(r["boxes"], r["scores"])
                        ]
                        self._det_frame_cache[(f_key, q)] = (run_thr, q_rows)
                    del inputs, outputs, res
                if device == "cuda":
                    torch.cuda.empty_cache()
            out: list[dict[str, Any]] = []
            for q in clean:
                _, q_rows = self._det_frame_cache[(f_key, q)]
                for item in q_rows:
                    if float(item["score"]) >= req_thr:
                        out.append(dict(item))
            return out

        self._detector = _run
        return self._detector

    def _ensure_clip_scorer(self) -> Callable[[Sequence[Image.Image], Sequence[str]], list[list[float]]]:
        if self._clip_scorer is not None:
            return self._clip_scorer
        if self._clip_path is None or not self._clip_path.exists():
            raise RuntimeError("No local CLIP model configured on CalibratedVisionOwner")
        import torch
        from transformers import CLIPModel, CLIPProcessor

        processor = CLIPProcessor.from_pretrained(self._clip_path, local_files_only=True)
        model = CLIPModel.from_pretrained(self._clip_path, local_files_only=True).eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        def _score(images: Sequence[Image.Image], prompts: Sequence[str]) -> list[list[float]]:
            inp = processor(text=list(prompts), images=list(images), return_tensors="pt", padding=True, truncation=True)
            inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
            with torch.inference_mode():
                probs = model(**inp).logits_per_image.softmax(dim=-1).cpu().tolist()
            return [[float(p) for p in row] for row in probs]

        self._clip_scorer = _score
        return self._clip_scorer

    def camera_calibration(self, camera: str, obs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        if camera == "cam_high":
            return self.head_pose.copy(), self.head_intrinsic.copy()
        if camera in ("cam_left_wrist", "cam_right_wrist"):
            side = 0 if camera == "cam_left_wrist" else 1
            eef = _pose_matrix(obs["eef_positions"][side], obs["eef_quaternions_wxyz"][side])
            cam_pose = eef @ self.wrist_link6_to_camera @ self.wrist_local_pose
            return cam_pose, self.wrist_intrinsic.copy()
        raise ValueError(f"Unsupported camera {camera!r}; expected one of {CAMERAS}")

    def robot_exclusion_mask(self, image_shape: tuple[int, int], obs: Mapping[str, Any], cam_pose: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
        """Analytical 3D URDF link-capsule + sphere projection mask so robot arms are never mistaken for tabletop objects."""
        h, w = image_shape[:2]
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        state = np.asarray(obs["states"], dtype=float)
        fx = float(intrinsic[0, 0])
        inv_cam = np.linalg.inv(cam_pose)

        def _proj(pt_xyz: np.ndarray) -> tuple[tuple[int, int], float] | None:
            v = USD_TO_CV @ inv_cam @ np.r_[pt_xyz, 1.0]
            if not np.isfinite(v).all() or v[2] <= 0.04:
                return None
            uv = (intrinsic @ v[:3])[:2] / v[2]
            return (int(round(float(uv[0]))), int(round(float(uv[1]))),), float(v[2])

        chain_links = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6")
        for side, arm in enumerate(ARMS):
            q = state[7 * side : 7 * side + 6]
            root = self.kinematics.arm_root(arm, obs)
            links = self.kinematics.fk.all_link_transforms(q, extra_links=("camera_base", "camera"))
            # Draw thick projected capsules along the arm skeleton + both finger jaws
            prev_px: tuple[int, int] | None = None
            for lk in chain_links:
                if lk not in links:
                    continue
                wt = root @ links[lk]
                pr = _proj(wt[:3, 3])
                if pr is not None:
                    pt_px, depth = pr
                    rad_px = max(5, int(round(fx * 0.028 / depth)))
                    cv2.circle(mask_u8, pt_px, rad_px, 1, -1)
                    if prev_px is not None:
                        cv2.line(mask_u8, prev_px, pt_px, 1, max(8, rad_px * 2))
                    prev_px = pt_px
            if "link6" in links:
                w6 = root @ links["link6"]
                p6 = _proj(w6[:3, 3])
                g_open = float(state[7 * side + 6])
                for fy_sign in (-0.038 * g_open, 0.038 * g_open):
                    tip_pt = w6[:3, 3] + w6[:3, :3] @ (self.kinematics.anchor_link6 + np.array([0.0, fy_sign, 0.0]))
                    ptip = _proj(tip_pt)
                    if p6 is not None and ptip is not None:
                        cv2.line(mask_u8, p6[0], ptip[0], 1, 5)
            ws = self.kinematics.world_spheres(root, q)
            for lk_name, sp_list in ws.items():
                if lk_name == "fingertip_envelope":
                    continue
                for center_xyz, radius_m in sp_list:
                    pr = _proj(center_xyz)
                    if pr is not None:
                        px_r = max(3, int(round(fx * radius_m / pr[1])))
                        cv2.circle(mask_u8, pr[0], px_r, 1, -1)
        # Mask the calibrated overhead camera mounting post at the rear table edge (below cam_head x,y)
        hx, hy = float(self.head_pose[0, 3]), float(self.head_pose[1, 3])
        for hz in (self.kinematics.table_z_m, self.kinematics.table_z_m + 0.04, self.kinematics.table_z_m + 0.08):
            pr_post = _proj(np.array([hx, hy - 0.02, hz], dtype=float))
            if pr_post is not None:
                post_r = max(8, int(round(fx * 0.055 / pr_post[1])))
                cv2.circle(mask_u8, pr_post[0], post_r, 1, -1)
        return mask_u8.astype(bool)

    def _arm_hand_keypoints_px(self, obs: Mapping[str, Any], cam_pose: np.ndarray, intrinsic: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Return [(wrist_uv, tip_uv, gripper_open_cmd), ...] for analytical robot-hand box rejection."""
        state = np.asarray(obs["states"], dtype=float)
        out: list[tuple[np.ndarray, np.ndarray, float]] = []
        for side, arm in enumerate(ARMS):
            q = state[7 * side : 7 * side + 6]
            root = self.kinematics.arm_root(arm, obs)
            w6 = root @ self.kinematics.fk.matrix(q)
            p_wrist = _pinhole_project(w6[:3, 3], cam_pose, intrinsic)
            p_tip = _pinhole_project(w6[:3, 3] + w6[:3, :3] @ self.kinematics.anchor_link6, cam_pose, intrinsic)
            if p_wrist is not None and p_tip is not None:
                out.append((p_wrist, p_tip, float(state[7 * side + 6])))
        return out

    @staticmethod
    def _nms_boxes(detections: Sequence[Mapping[str, Any]], iou_thresh: float = 0.62, cross_label_iou: float = 0.74) -> list[dict[str, Any]]:
        ordered = sorted((dict(d) for d in detections), key=lambda d: float(d["score"]), reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            bx = cand["box"]
            a_area = max(1e-6, (bx[2] - bx[0]) * (bx[3] - bx[1]))
            dup = False
            for prev in kept:
                pb = prev["box"]
                ix0, iy0 = max(bx[0], pb[0]), max(bx[1], pb[1])
                ix1, iy1 = min(bx[2], pb[2]), min(bx[3], pb[3])
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    b_area = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                    iou = inter / (a_area + b_area - inter)
                    thresh = iou_thresh if prev["label"] == cand["label"] else cross_label_iou
                    if iou >= thresh:
                        prev.setdefault("matched_queries", [prev["label"]])
                        if cand["label"] not in prev["matched_queries"]:
                            prev["matched_queries"].append(cand["label"])
                        dup = True
                        break
            if not dup:
                cand["matched_queries"] = [cand["label"]]
                kept.append(cand)
        return kept

    def _segment_foreground(
        self,
        rgb: np.ndarray,
        box: Sequence[float],
        robot_mask: np.ndarray,
    ) -> tuple[np.ndarray, str]:
        """Background-agnostic GrabCut contour extraction inside `box` with robot mask excluded."""
        h, w = rgb.shape[:2]
        x0 = max(0, min(w - 2, int(round(float(box[0])))))
        y0 = max(0, min(h - 2, int(round(float(box[1])))))
        x1 = max(x0 + 2, min(w, int(round(float(box[2])))))
        y1 = max(y0 + 2, min(h, int(round(float(box[3])))))
        bw, bh = x1 - x0, y1 - y0
        pad = max(8, int(round(0.25 * max(bw, bh))))
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)

        crop = cv2.cvtColor(rgb[cy0:cy1, cx0:cx1], cv2.COLOR_RGB2BGR)
        rob_crop = robot_mask[cy0:cy1, cx0:cx1]
        ch, cw = crop.shape[:2]

        gc_mask = np.full((ch, cw), cv2.GC_BGD, dtype=np.uint8)
        bx0, by0 = x0 - cx0, y0 - cy0
        bx1, by1 = x1 - cx0, y1 - cy0
        gc_mask[by0:by1, bx0:bx1] = cv2.GC_PR_FGD
        # Probable background margin right outside the box
        m_out = max(2, pad // 2)
        ox0, oy0 = max(0, bx0 - m_out), max(0, by0 - m_out)
        ox1, oy1 = min(cw, bx1 + m_out), min(ch, by1 + m_out)
        ring = np.zeros((ch, cw), dtype=bool)
        ring[oy0:oy1, ox0:ox1] = True
        ring[by0:by1, bx0:bx1] = False
        gc_mask[ring] = cv2.GC_PR_BGD
        gc_mask[rob_crop] = cv2.GC_BGD

        method = "grabcut_contour"
        fg_crop = np.zeros((ch, cw), dtype=bool)
        if min(bw, bh) >= 8 and int(np.count_nonzero(gc_mask == cv2.GC_BGD)) >= 20 and int(np.count_nonzero(gc_mask == cv2.GC_PR_FGD)) >= 20:
            try:
                cv2.setRNGSeed(0)
                bgd_model = np.zeros((1, 65), dtype=np.float64)
                fgd_model = np.zeros((1, 65), dtype=np.float64)
                cv2.grabCut(crop, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
                cand = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
                cand &= ~rob_crop
                # Keep components overlapping the detector box
                inside = np.zeros_like(cand)
                inside[by0:by1, bx0:bx1] = True
                n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
                for lbl in range(1, n_comp):
                    if stats[lbl, cv2.CC_STAT_AREA] >= 20 and np.any((labels == lbl) & inside):
                        fg_crop |= labels == lbl
            except cv2.error:
                fg_crop.fill(False)

        box_area = max(1, bw * bh)
        if int(np.count_nonzero(fg_crop)) < max(20, int(0.06 * box_area)):
            # Fallback to non-robot detector bbox support (e.g. hollow container or tiny object)
            method = "bbox_projection_fallback"
            fg_crop.fill(False)
            fg_crop[by0:by1, bx0:bx1] = ~rob_crop[by0:by1, bx0:bx1]

        full_mask = np.zeros((h, w), dtype=bool)
        full_mask[cy0:cy1, cx0:cx1] = fg_crop
        return full_mask, method

    def detect_objects(
        self,
        obs: Mapping[str, Any],
        queries: Sequence[str],
        *,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
        threshold: float = 0.26,
    ) -> dict[str, Any]:
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        plane_z = float(self.kinematics.table_z_m + float(plane_z_offset_m))
        homography = plane_projection(cam_pose, intrinsic, plane_z)
        inv_h = np.linalg.inv(homography)
        robot_mask = self.robot_exclusion_mask(rgb.shape[:2], obs, cam_pose, intrinsic)
        hand_kps = self._arm_hand_keypoints_px(obs, cam_pose, intrinsic)

        detector = self._ensure_detector()
        raw_dets = detector(Image.fromarray(rgb), list(queries), float(threshold))
        dets = self._nms_boxes(raw_dets)
        seg_f_key = f"{rgb.shape[1]}x{rgb.shape[0]}:" + hashlib.blake2b(rgb.tobytes(), digest_size=12).hexdigest()

        objects: list[dict[str, Any]] = []
        kept_masks: list[np.ndarray] = []
        det_mask_records: list[dict[str, Any]] = []
        for det in dets:
            bx = det["box"]
            x0, y0, x1, y1 = [int(round(v)) for v in bx]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(rgb.shape[1], max(x0 + 1, x1)), min(rgb.shape[0], max(y0 + 1, y1))
            # Reject whole-scene background detections (>78% of image width and >65% of image height)
            if (x1 - x0) > 0.78 * rgb.shape[1] and (y1 - y0) > 0.65 * rgb.shape[0]:
                continue
            box_rob_frac = float(np.mean(robot_mask[y0:y1, x0:x1]))
            if box_rob_frac > 0.55:
                continue
            # Reject large robot-arm boxes that enclose both wrist and fingertip
            if (x1 - x0) * (y1 - y0) > 8000 and box_rob_frac > 0.26 and any(
                g_open > 0.65
                and x0 - 4 <= pw[0] <= x1 + 4
                and y0 - 4 <= pw[1] <= y1 + 4
                and x0 - 4 <= pt[0] <= x1 + 4
                and y0 - 4 <= pt[1] <= y1 + 4
                for pw, pt, g_open in hand_kps
            ):
                continue
            if y1 >= rgb.shape[0] - 5 and box_rob_frac > 0.22:
                continue

            raw_det_mask = det.get("mask")
            used_detector_mask = False
            if raw_det_mask is not None:
                m_arr = np.asarray(raw_det_mask, dtype=bool)
                if m_arr.shape == rgb.shape[:2]:
                    cand_mask = m_arr & (~robot_mask)
                    if int(np.count_nonzero(cand_mask)) >= 8:
                        fg_mask = cand_mask
                        seg_method = "sam3_mask"
                        used_detector_mask = True

            if not used_detector_mask:
                seg_cache_key = (seg_f_key, x0, y0, x1, y1)
                cached_seg = self._seg_frame_cache.get(seg_cache_key)
                if cached_seg is not None:
                    fg_mask, seg_method = cached_seg
                else:
                    fg_mask, seg_method = self._segment_foreground(rgb, bx, robot_mask)
                    if seg_f_key in self._cache_frame_order:
                        self._seg_frame_cache[seg_cache_key] = (fg_mask, seg_method)
            fg_count = int(np.count_nonzero(fg_mask))
            if fg_count < 8:
                continue
            dup_or_subpart = False
            for pm in kept_masks:
                inter_px = int(np.count_nonzero(fg_mask & pm))
                if inter_px == 0:
                    continue
                union_px = max(1, int(np.count_nonzero(fg_mask | pm)))
                if (inter_px / union_px) >= 0.55:
                    dup_or_subpart = True
                    break
                # Suppress lower-scoring sub-part patches contained inside an already-segmented
                # homogeneous object (while preserving distinct-colored items inside containers).
                pm_count = int(np.count_nonzero(pm))
                if (inter_px / fg_count) >= 0.72 and fg_count < 0.55 * pm_count:
                    outer = pm & ~fg_mask
                    if int(np.count_nonzero(outer)) >= 20:
                        fg_rgb = rgb[fg_mask].mean(axis=0)
                        out_rgb = rgb[outer].mean(axis=0)
                        if float(np.linalg.norm(fg_rgb - out_rgb)) < 24.0:
                            dup_or_subpart = True
                            break
            if dup_or_subpart:
                continue
            ys, xs = np.nonzero(fg_mask)
            kept_masks.append(fg_mask)
            # Subsample dense pixel clouds for fast vectorized planar projection
            if len(xs) > 2500:
                step = max(1, len(xs) // 2500)
                xs, ys = xs[::step], ys[::step]
            pts_h = inv_h @ np.vstack([xs.astype(float), ys.astype(float), np.ones(len(xs), dtype=float)])
            valid = np.abs(pts_h[2]) > 1e-7
            if int(np.count_nonzero(valid)) < 8:
                continue
            xy_world = (pts_h[:2, valid] / pts_h[2, valid]).T  # (N, 2)

            center_xy = np.median(xy_world, axis=0)
            min_xy = np.quantile(xy_world, 0.02, axis=0)
            max_xy = np.quantile(xy_world, 0.98, axis=0)

            centered = xy_world - xy_world.mean(axis=0)
            eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
            major_vec = eigvecs[:, -1]
            # Canonicalize undirected major axis into [-pi/2, +pi/2) unless brightness breaks symmetry
            gray = rgb[ys[valid], xs[valid]].mean(axis=1)
            proj_major = centered @ major_vec
            minor_vec = np.array([-major_vec[1], major_vec[0]], dtype=float)
            proj_minor = centered @ minor_vec

            pos_mask = proj_major >= 0.0
            if np.any(pos_mask) and np.any(~pos_mask):
                contrast = float(gray[pos_mask].mean() - gray[~pos_mask].mean())
                if contrast < -4.0:
                    major_vec = -major_vec
                    proj_major = -proj_major
                    minor_vec = np.array([-major_vec[1], major_vec[0]], dtype=float)
                    proj_minor = centered @ minor_vec

            q_maj_lo, q_maj_hi = np.quantile(proj_major, [0.02, 0.98])
            q_min_lo, q_min_hi = np.quantile(proj_minor, [0.02, 0.98])
            ext_major = float(max(0.005, q_maj_hi - q_maj_lo))
            ext_minor = float(max(0.005, q_min_hi - q_min_lo))

            # End-width & end-centroid measurements (outer 25% of each end along major_axis_vec)
            top_mask = proj_major >= q_maj_lo + 0.75 * (q_maj_hi - q_maj_lo)
            bot_mask = proj_major <= q_maj_lo + 0.25 * (q_maj_hi - q_maj_lo)
            top_end = proj_minor[top_mask]
            bot_end = proj_minor[bot_mask]
            end_w_pos = float(np.ptp(top_end)) if len(top_end) >= 4 else ext_minor
            end_w_neg = float(np.ptp(bot_end)) if len(bot_end) >= 4 else ext_minor
            pos_end_xy = xy_world[top_mask].mean(axis=0) if np.any(top_mask) else (center_xy + 0.35 * ext_major * major_vec)
            neg_end_xy = xy_world[bot_mask].mean(axis=0) if np.any(bot_mask) else (center_xy - 0.35 * ext_major * major_vec)

            major_rad = float(math.atan2(float(major_vec[1]), float(major_vec[0])))
            grasp_cands = self._compute_medial_antipodal_grasps(
                xy_world=xy_world,
                mean_xy=xy_world.mean(axis=0),
                proj_major=proj_major,
                proj_minor=proj_minor,
                major_vec=major_vec,
                minor_vec=minor_vec,
                q_maj_lo=float(q_maj_lo),
                q_maj_hi=float(q_maj_hi),
                fallback_center_xy=center_xy,
                fallback_width_m=ext_minor,
                fallback_yaw_rad=major_rad,
            )

            spec = self._affordance_registry.resolve(det["label"]) if self._affordance_registry is not None else None
            prior_consistency = "no_prior"
            avoid_parts: list[str] = []
            preferred_affordance = "grasp_body"
            if spec is not None:
                avoid_parts = list(spec.avoid_parts)
                if spec.affordances:
                    preferred_affordance = str(spec.affordances[0].affordance_type)
                tol_m = 0.022
                dim_conflict = False
                if spec.minor_width_range_m is not None:
                    w_lo, w_hi = spec.minor_width_range_m
                    if ext_minor < w_lo - tol_m or ext_minor > w_hi + tol_m:
                        dim_conflict = True
                if spec.major_length_range_m is not None:
                    l_lo, l_hi = spec.major_length_range_m
                    if ext_major < l_lo - tol_m or ext_major > l_hi + tol_m:
                        dim_conflict = True
                if not dim_conflict:
                    prior_consistency = "consistent"
                elif spec.constraint_strength == "advisory":
                    prior_consistency = "advisory_mismatch"
                else:
                    prior_consistency = "conflict"

            # Structural handle vs bulky-head/blade ranking (EvidenceScene v3.3 Route-A + Catalog prior):
            # When an object has handle/head asymmetry (either via catalog `has_handle`/`avoid_parts` or >=1.65x end-width ratio),
            # prefer reachable grasp candidates on the narrower uniform shaft away from the bulky head/working end.
            asymmetric_tool = max(end_w_pos, end_w_neg) >= 1.65 * max(0.008, min(end_w_pos, end_w_neg)) and ext_major >= 0.11
            wants_shaft = bool(
                (spec is not None and (spec.has_handle or any(p in ("head", "tip", "blade") for p in avoid_parts)))
                or asymmetric_tool
            )
            if wants_shaft and len(grasp_cands) > 1 and abs(end_w_pos - end_w_neg) >= 0.010:
                head_sign = 1.0 if end_w_pos > end_w_neg else -1.0

                def _shaft_key(c: Mapping[str, Any]) -> tuple[bool, bool, float]:
                    af = float(c.get("along_fraction", 0.0))
                    on_shaft = (head_sign * af) <= -0.05 and float(c.get("width_m", 0.05)) <= 0.045
                    return (len(c.get("reachable_arms") or ()) > 0, on_shaft, float(c.get("quality_score", 0.0)))

                grasp_cands = sorted(grasp_cands, key=_shaft_key, reverse=True)
                if (head_sign * float(grasp_cands[0].get("along_fraction", 0.0))) <= -0.05:
                    preferred_affordance = "grasp_handle"

            best_g = grasp_cands[0]
            grasp_offset_xy = [
                round(float(best_g["xy_m"][0] - float(center_xy[0])), 4),
                round(float(best_g["xy_m"][1] - float(center_xy[1])), 4),
            ]
            opening_check = "fits" if ext_minor <= 0.080 else "too_wide_pinch_rim"
            across_yaw_rad = round(wrap_angle_rad(major_rad), 4)
            rim_grasp_candidates: list[dict[str, Any]] = []
            if ext_minor > 0.070:
                rx = max(0.020, 0.46 * float(max_xy[0] - min_xy[0]))
                ry = max(0.020, 0.46 * float(max_xy[1] - min_xy[1]))
                cx_m, cy_m = float(center_xy[0]), float(center_xy[1])
                for r_name, r_xy, r_yaw in (
                    ("left_rim", [cx_m - rx, cy_m], math.pi * 0.5),
                    ("right_rim", [cx_m + rx, cy_m], math.pi * 0.5),
                    ("near_rim", [cx_m, cy_m - ry], 0.0),
                    ("far_rim", [cx_m, cy_m + ry], 0.0),
                ):
                    r_arms = list(_reachable_arms_for_xy(r_xy))
                    if r_arms:
                        rim_grasp_candidates.append(
                            {
                                "rim_side": r_name,
                                "xy_m": [round(r_xy[0], 4), round(r_xy[1], 4)],
                                "in_jaw_yaw_rad": round(wrap_angle_rad(r_yaw), 4),
                                "reachable_arms": r_arms,
                                "recommended_grip_guard": "thin_object",
                            }
                        )
            objects.append(
                {
                    "query": det["label"],
                    "score": round(float(det["score"]), 3),
                    "bbox_px": [round(float(v), 1) for v in bx],
                    "center_xy_m": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
                    "bbox_xy_m": [
                        round(float(min_xy[0]), 4),
                        round(float(min_xy[1]), 4),
                        round(float(max_xy[0]), 4),
                        round(float(max_xy[1]), 4),
                    ],
                    "extent_major_m": round(ext_major, 4),
                    "extent_minor_m": round(ext_minor, 4),
                    "major_axis_rad": round(major_rad, 4),
                    "across_yaw_rad": across_yaw_rad,
                    "opening_check": opening_check,
                    "major_axis_vec": [round(float(major_vec[0]), 4), round(float(major_vec[1]), 4)],
                    "end_width_pos_m": round(end_w_pos, 4),
                    "end_width_neg_m": round(end_w_neg, 4),
                    "pos_end_xy_m": [round(float(pos_end_xy[0]), 4), round(float(pos_end_xy[1]), 4)],
                    "neg_end_xy_m": [round(float(neg_end_xy[0]), 4), round(float(neg_end_xy[1]), 4)],
                    "best_grasp_xy_m": best_g["xy_m"],
                    "best_grasp_width_m": best_g["width_m"],
                    "best_grasp_yaw_rad": best_g["in_jaw_yaw_rad"],
                    "grasp_offset_from_center_xy_m": grasp_offset_xy,
                    "affordance_spec_id": spec.spec_id if spec is not None else "",
                    "preferred_affordance": preferred_affordance,
                    "avoid_parts": avoid_parts,
                    "prior_consistency": prior_consistency,
                    "reachable_arms": best_g["reachable_arms"],
                    "preferred_arm": select_effector_and_handoff(
                        ROBODOJO_EFFECTOR_SPECS,
                        pick_xyz_m=[float(best_g["xy_m"][0]), float(best_g["xy_m"][1]), plane_z],
                        ik_checker=(lambda eid, _pt, _ra=best_g["reachable_arms"]: eid in _ra) if best_g["reachable_arms"] else None,
                    ).preferred_effector,
                    "grasp_candidates": grasp_cands[:3],
                    "rim_grasp_candidates": rim_grasp_candidates,
                    "segmentation_method": seg_method,
                }
            )
            lbl_slug = "".join(ch if ch.isalnum() else "_" for ch in str(det["label"]).lower()).strip("_")[:24] or "obj"
            det_mask_records.append(
                {
                    "camera_id": str(camera),
                    "mask_bool_hw": fg_mask.copy(),
                    "bbox_xyxy": [round(float(v), 1) for v in bx],
                    "hint_id": f"det_{len(det_mask_records)}_{lbl_slug}",
                    "source_id": "sam3_detector" if seg_method == "sam3_mask" else "detect_objects_fg",
                    "confidence": round(float(det["score"]), 3),
                    "label": str(det["label"]),
                }
            )

        if det_mask_records:
            mask_k = (str(camera), seg_f_key)
            self._last_detection_masks[mask_k] = det_mask_records
            while len(self._last_detection_masks) > 4:
                self._last_detection_masks.pop(next(iter(self._last_detection_masks)))

        objects.sort(key=lambda o: (-o["score"], o["center_xy_m"][0]))
        return {
            "status": "ok",
            "camera": camera,
            "evidence_kind": "planar_rgb_projection",
            "projected_plane_z_m": round(plane_z, 4),
            "count": len(objects),
            "objects": objects,
        }

    def latest_detection_mask_hints(
        self,
        obs: Mapping[str, Any],
        *,
        camera: str = "cam_high",
    ) -> list[dict[str, Any]]:
        """Return frame-hash-verified `EntityMaskHint2D` dicts cached from `detect_objects` on the exact live frame."""
        if camera not in obs or not self._last_detection_masks:
            return []
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            return []
        f_key = f"{rgb.shape[1]}x{rgb.shape[0]}:" + hashlib.blake2b(rgb.tobytes(), digest_size=12).hexdigest()
        return list(self._last_detection_masks.get((str(camera), f_key)) or ())

    def detect_object_parts(
        self,
        obs: Mapping[str, Any],
        bbox_px: Sequence[float],
        part_queries: Sequence[str],
        *,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
        threshold: float = 0.18,
    ) -> dict[str, Any]:
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        if len(bbox_px) != 4:
            return {"status": "error", "detail": "bbox_px must be [x0, y0, x1, y1]"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in bbox_px]
        bw, bh = max(8.0, x1 - x0), max(8.0, y1 - y0)
        pad = max(12.0, 0.22 * max(bw, bh))
        cx0 = max(0, int(math.floor(x0 - pad)))
        cy0 = max(0, int(math.floor(y0 - pad)))
        cx1 = min(w, int(math.ceil(x1 + pad)))
        cy1 = min(h, int(math.ceil(y1 + pad)))
        if cx1 - cx0 < 8 or cy1 - cy0 < 8:
            return {"status": "ok", "parts": [], "count": 0}

        crop_pil = Image.fromarray(rgb[cy0:cy1, cx0:cx1])
        scale = 2.5
        up_w, up_h = int(round(crop_pil.width * scale)), int(round(crop_pil.height * scale))
        up_pil = crop_pil.resize((up_w, up_h), Image.BICUBIC)

        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        plane_z = float(self.kinematics.table_z_m + float(plane_z_offset_m))
        inv_h = np.linalg.inv(plane_projection(cam_pose, intrinsic, plane_z))

        detector = self._ensure_detector()
        raw_parts = detector(up_pil, list(part_queries), float(threshold))
        parts: list[dict[str, Any]] = []
        for item in self._nms_boxes(raw_parts, iou_thresh=0.55):
            ub = item["box"]
            fx0 = cx0 + ub[0] / scale
            fy0 = cy0 + ub[1] / scale
            fx1 = cx0 + ub[2] / scale
            fy1 = cy0 + ub[3] / scale
            px_c = [0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)]
            p_mask = item.get("mask")
            if p_mask is not None:
                pm_arr = np.asarray(p_mask, dtype=bool)
                if pm_arr.ndim == 2 and int(np.count_nonzero(pm_arr)) >= 8:
                    pys, pxs = np.nonzero(pm_arr)
                    px_c = [cx0 + float(np.median(pxs)) / scale, cy0 + float(np.median(pys)) / scale]
            xy = project(inv_h, px_c)
            parts.append(
                {
                    "query": item["label"],
                    "score": round(float(item["score"]), 3),
                    "bbox_px": [round(fx0, 1), round(fy0, 1), round(fx1, 1), round(fy1, 1)],
                    "center_xy_m": [round(float(xy[0]), 4), round(float(xy[1]), 4)],
                }
            )
        parts.sort(key=lambda p: -p["score"])
        return {
            "status": "ok",
            "camera": camera,
            "projected_plane_z_m": round(plane_z, 4),
            "count": len(parts),
            "parts": parts,
        }

    def classify_crop(
        self,
        obs: Mapping[str, Any],
        bbox_px: Sequence[float],
        prompts: Sequence[str],
        *,
        split_axis_rad: float | None = None,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        clean_prompts = [str(p).strip() for p in prompts if str(p).strip()]
        if len(bbox_px) != 4 or not clean_prompts:
            return {"status": "error", "detail": "bbox_px [x0,y0,x1,y1] and non-empty prompts required"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = rgb.shape[:2]
        x0 = max(0, min(w - 2, int(round(float(bbox_px[0]) - 6))))
        y0 = max(0, min(h - 2, int(round(float(bbox_px[1]) - 6))))
        x1 = max(x0 + 2, min(w, int(round(float(bbox_px[2]) + 6))))
        y1 = max(y0 + 2, min(h, int(round(float(bbox_px[3]) + 6))))
        crop = rgb[y0:y1, x0:x1]
        if self._clip_scorer is None and (self._clip_path is None or not self._clip_path.exists()):
            return {
                "status": "unavailable",
                "camera": camera,
                "detail": "Local CLIP model not configured; determine class or heading directly from the camera image.",
            }
        scorer = self._ensure_clip_scorer()

        if split_axis_rad is None:
            probs = scorer([Image.fromarray(crop)], clean_prompts)[0]
            scores = sorted(
                [{"prompt": p, "prob": round(float(pr), 4)} for p, pr in zip(clean_prompts, probs)],
                key=lambda d: -d["prob"],
            )
            return {"status": "ok", "camera": camera, "top_prompt": scores[0]["prompt"], "scores": scores}

        # Split along world horizontal unit vector [cos(split_axis_rad), sin(split_axis_rad)]
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        plane_z = float(self.kinematics.table_z_m + float(plane_z_offset_m))
        hom = plane_projection(cam_pose, intrinsic, plane_z)
        inv_h = np.linalg.inv(hom)
        c_world = project(inv_h, [0.5 * (x0 + x1), 0.5 * (y0 + y1)])
        u_world = np.array([math.cos(float(split_axis_rad)), math.sin(float(split_axis_rad))], dtype=float)
        p_pos_px = project(hom, c_world + 0.04 * u_world)
        p_neg_px = project(hom, c_world - 0.04 * u_world)
        dir_px = p_pos_px - p_neg_px
        norm_px = max(float(np.linalg.norm(dir_px)), 1e-6)
        u_px = dir_px / norm_px

        cx_px, cy_px = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw_px, bh_px = float(x1 - x0), float(y1 - y0)
        span_along = max(12.0, abs(u_px[0]) * bw_px + abs(u_px[1]) * bh_px)
        span_across = max(12.0, abs(u_px[1]) * bw_px + abs(u_px[0]) * bh_px)
        side_len = max(24, int(math.ceil(max(span_along, span_across) + 12.0)))
        angle_deg = math.degrees(math.atan2(float(u_px[1]), float(u_px[0])))
        rot_mat = cv2.getRotationMatrix2D((cx_px, cy_px), angle_deg, 1.0)
        rot_mat[0, 2] += 0.5 * side_len - cx_px
        rot_mat[1, 2] += 0.5 * side_len - cy_px
        aligned = cv2.warpAffine(rgb, rot_mat, (side_len, side_len), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mid = 0.5 * side_len
        ry0 = max(0, int(round(mid - 0.52 * span_across)))
        ry1 = min(side_len, max(ry0 + 6, int(round(mid + 0.52 * span_across))))
        px0 = max(0, int(round(mid - 0.05 * span_along)))
        px1 = min(side_len, max(px0 + 6, int(round(mid + 0.52 * span_along))))
        nx0 = max(0, int(round(mid - 0.52 * span_along)))
        nx1 = min(side_len, max(nx0 + 6, int(round(mid + 0.05 * span_along))))
        pos_img = aligned[ry0:ry1, px0:px1]
        neg_img = aligned[ry0:ry1, nx0:nx1]

        pos_probs, neg_probs = scorer([Image.fromarray(pos_img), Image.fromarray(neg_img)], clean_prompts)
        pos_xy = project(inv_h, [cx_px + 0.25 * (x1 - x0) * u_px[0], cy_px + 0.25 * (y1 - y0) * u_px[1]])
        neg_xy = project(inv_h, [cx_px - 0.25 * (x1 - x0) * u_px[0], cy_px - 0.25 * (y1 - y0) * u_px[1]])
        return {
            "status": "ok",
            "camera": camera,
            "split_axis_rad": round(float(split_axis_rad), 4),
            "positive_end": {
                "center_xy_m": [round(float(pos_xy[0]), 4), round(float(pos_xy[1]), 4)],
                "scores": [{"prompt": p, "prob": round(float(pr), 4)} for p, pr in zip(clean_prompts, pos_probs)],
            },
            "negative_end": {
                "center_xy_m": [round(float(neg_xy[0]), 4), round(float(neg_xy[1]), 4)],
                "scores": [{"prompt": p, "prob": round(float(pr), 4)} for p, pr in zip(clean_prompts, neg_probs)],
            },
        }

    def _ensure_dinov2_encoder(self) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
        if self._dinov2_encoder is not None:
            return self._dinov2_encoder
        if self._dinov2_path is not None and self._dinov2_path.exists():
            try:
                import torch
                import torch.nn.functional as F
                from transformers import AutoModel
            except ImportError:
                torch = None  # type: ignore[assignment]
            if torch is not None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.bfloat16 if device == "cuda" else torch.float32
                model = AutoModel.from_pretrained(self._dinov2_path, local_files_only=True, dtype=dtype).eval().to(device)
                mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

                def _encode_dino(crops_u8: Sequence[np.ndarray]) -> np.ndarray:
                    if not crops_u8:
                        return np.zeros((0, 384), dtype=np.float32)
                    resized = [cv2.resize(c, (112, 112), interpolation=cv2.INTER_LINEAR) for c in crops_u8]
                    arr = np.stack(resized, axis=0)
                    batch = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    b_norm = ((batch - mean) / std).to(dtype)
                    with torch.inference_mode():
                        out = model(pixel_values=b_norm).last_hidden_state.float()
                        cls_tok = F.normalize(out[:, 0, :], dim=-1)
                        grid = out[:, 1:, :].permute(0, 2, 1).reshape(len(crops_u8), -1, 8, 8)
                        ctr_tok = F.normalize(grid[:, :, 2:6, 2:6].mean(dim=(2, 3)), dim=-1)
                        desc = F.normalize(0.5 * cls_tok + 0.5 * ctr_tok, dim=-1)
                    return desc.cpu().numpy().astype(np.float32)

                self._dinov2_encoder = _encode_dino
                return self._dinov2_encoder

        # Lightweight deterministic patch descriptor fallback for offline unit-test fixtures without HF weights
        def _encode_fallback(crops_u8: Sequence[np.ndarray]) -> np.ndarray:
            vecs = []
            for c in crops_u8:
                small = cv2.resize(c, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                v = small.reshape(-1) - float(np.mean(small))
                nrm = float(np.linalg.norm(v))
                vecs.append(v / max(nrm, 1e-6))
            return np.stack(vecs, axis=0).astype(np.float32) if vecs else np.zeros((0, 432), dtype=np.float32)

        self._dinov2_encoder = _encode_fallback
        return self._dinov2_encoder

    @staticmethod
    def _box_subroi_crops(rgb: np.ndarray, box_bbox_px: Sequence[float]) -> tuple[tuple[int, int, int, int], list[np.ndarray]]:
        h, w = rgb.shape[:2]
        bx0 = max(0, min(w - 6, int(round(float(box_bbox_px[0])))))
        by0 = max(0, min(h - 6, int(round(float(box_bbox_px[1])))))
        bx1 = max(bx0 + 6, min(w, int(round(float(box_bbox_px[2])))))
        by1 = max(by0 + 6, min(h, int(round(float(box_bbox_px[3])))))
        bw, bh = bx1 - bx0, by1 - by0
        crops: list[np.ndarray] = []
        for gy in range(3):
            for gx in range(3):
                sx0 = max(bx0, int(round(bx0 + (gx * 0.28) * bw)))
                sy0 = max(by0, int(round(by0 + (gy * 0.28) * bh)))
                sx1 = min(bx1, max(sx0 + 4, int(round(bx0 + (0.44 + gx * 0.28) * bw))))
                sy1 = min(by1, max(sy0 + 4, int(round(by0 + (0.44 + gy * 0.28) * bh))))
                crops.append(rgb[sy0:sy1, sx0:sx1].copy())
        return (bx0, by0, bx1, by1), crops

    def wm_capture_pick_context(
        self,
        obs: Mapping[str, Any],
        *,
        episode_id: str,
        step_id: int,
        object_bbox_px: Sequence[float],
        box_bbox_px: Sequence[float],
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        if len(object_bbox_px) != 4 or len(box_bbox_px) != 4:
            return {"status": "error", "detail": "object_bbox_px and box_bbox_px must each have 4 numbers"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        robot_mask = self.robot_exclusion_mask(rgb.shape[:2], obs, cam_pose, intrinsic)
        fg_mask, _ = self._segment_foreground(rgb, object_bbox_px, robot_mask)

        h, w = rgb.shape[:2]
        ox0 = max(0, min(w - 4, int(round(float(object_bbox_px[0]) - 4))))
        oy0 = max(0, min(h - 4, int(round(float(object_bbox_px[1]) - 4))))
        ox1 = max(ox0 + 4, min(w, int(round(float(object_bbox_px[2]) + 4))))
        oy1 = max(oy0 + 4, min(h, int(round(float(object_bbox_px[3]) + 4))))
        obj_crop = rgb[oy0:oy1, ox0:ox1].copy()
        sub_fg = fg_mask[oy0:oy1, ox0:ox1]
        if int(np.count_nonzero(sub_fg)) >= 12:
            obj_crop[~sub_fg] = np.array([124, 116, 104], dtype=np.uint8)

        box_bounds, box_crops = self._box_subroi_crops(rgb, box_bbox_px)
        enc = self._ensure_dinov2_encoder()
        all_vecs = enc([obj_crop, *box_crops])
        v_obj = all_vecs[0]
        z_box = all_vecs[1:]

        self._wm_seq += 1
        ctx_id = f"wm_{episode_id}_{step_id}_{self._wm_seq}"
        if len(self._wm_contexts) >= 24:
            oldest = next(iter(self._wm_contexts))
            self._wm_contexts.pop(oldest, None)
        self._wm_contexts[ctx_id] = {
            "episode_id": str(episode_id),
            "step_id": int(step_id),
            "camera": camera,
            "box_bounds": box_bounds,
            "v_obj": v_obj,
            "z_box": z_box,
        }
        return {
            "status": "ok",
            "context_id": ctx_id,
            "episode_id": str(episode_id),
            "captured_step_id": int(step_id),
            "camera": camera,
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }

    def wm_verify_box_deposit(
        self,
        obs: Mapping[str, Any],
        *,
        episode_id: str,
        step_id: int,
        context_id: str,
        box_bbox_px: Sequence[float],
        drop_xy_m: Sequence[float],
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        ctx = self._wm_contexts.get(str(context_id))
        if ctx is None:
            return {"status": "error", "detail": f"Unknown context_id {context_id!r}"}
        if str(ctx["episode_id"]) != str(episode_id):
            return {
                "status": "limit_refusal",
                "violated_limit": "episode_identity_drift",
                "detail": f"Context episode {ctx['episode_id']} != active episode {episode_id}",
            }
        if int(step_id) <= int(ctx["step_id"]):
            return {
                "status": "limit_refusal",
                "violated_limit": "stale_observation_step",
                "detail": f"Post-deposit step_id {step_id} must advance beyond pre-pick step_id {ctx['step_id']}",
            }
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        if len(drop_xy_m) != 2:
            return {"status": "error", "detail": "drop_xy_m must be [x, y]"}

        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = rgb.shape[:2]
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        plane_z = float(self.kinematics.table_z_m + 0.022)
        hom = plane_projection(cam_pose, intrinsic, plane_z)
        drop_px = project(hom, [float(drop_xy_m[0]), float(drop_xy_m[1])])
        du, dv = float(drop_px[0]), float(drop_px[1])

        ref_bounds = ctx["box_bounds"] if len(box_bbox_px) != 4 else box_bbox_px
        (bx0, by0, bx1, by1), after_crops = self._box_subroi_crops(rgb, ref_bounds)
        in_box_px = (bx0 - 12.0 <= du <= bx1 + 12.0) and (by0 - 12.0 <= dv <= by1 + 12.0)

        rad_px = max(20, int(round(0.24 * min(bx1 - bx0, by1 - by0))))
        lx0 = max(0, min(w - 6, int(round(du - rad_px))))
        ly0 = max(0, min(h - 6, int(round(dv - rad_px))))
        lx1 = max(lx0 + 6, min(w, int(round(du + rad_px))))
        ly1 = max(ly0 + 6, min(h, int(round(dv + rad_px))))
        loc_crop = rgb[ly0:ly1, lx0:lx1].copy()

        robot_mask = self.robot_exclusion_mask((h, w), obs, cam_pose, intrinsic)
        box_occ = float(np.mean(robot_mask[by0:by1, bx0:bx1])) if (by1 > by0 and bx1 > bx0) else 0.0
        loc_occ = float(np.mean(robot_mask[ly0:ly1, lx0:lx1])) if (ly1 > ly0 and lx1 > lx0) else 0.0
        occ_ratio = max(box_occ, loc_occ)
        hand_over_box = any(
            (bx0 - 8.0 <= float(uv[0]) <= bx1 + 8.0 and by0 - 8.0 <= float(uv[1]) <= by1 + 8.0)
            for w_uv, t_uv, _ in self._arm_hand_keypoints_px(obs, cam_pose, intrinsic)
            for uv in (w_uv, t_uv)
        )
        occluded = bool(hand_over_box or loc_occ > 0.14 or box_occ > 0.18)

        enc = self._ensure_dinov2_encoder()
        vecs_after = enc([loc_crop, *after_crops])
        v_loc = vecs_after[0]
        z_after = vecs_after[1:]
        z_before = ctx["z_box"]

        surprises = [float(1.0 - np.dot(z_before[i], z_after[i])) for i in range(min(len(z_before), len(z_after)))]
        rel_x = max(0, min(2, int(3.0 * (du - bx0) / max(1.0, float(bx1 - bx0)))))
        rel_y = max(0, min(2, int(3.0 * (dv - by0) / max(1.0, float(by1 - by0)))))
        near_indices = [
            gy * 3 + gx
            for gy in range(max(0, rel_y - 1), min(3, rel_y + 2))
            for gx in range(max(0, rel_x - 1), min(3, rel_x + 2))
        ]
        drop_surprise = max((surprises[i] for i in near_indices), default=max(surprises, default=0.0))
        proto_cos = float(np.dot(v_loc, ctx["v_obj"]))
        corroborated = bool((not occluded) and in_box_px and drop_surprise >= 0.045 and proto_cos >= 0.34)
        decision = "unknown" if occluded else ("yes" if corroborated else "no")
        reobs_hint = (
            {
                "missing_evidence": ["unoccluded_receptacle_view"],
                "recommended_action": "retract_arm_clear_of_receptacle",
            }
            if occluded
            else None
        )
        return {
            "status": "ok",
            "context_id": str(context_id),
            "episode_id": str(episode_id),
            "step_id": int(step_id),
            "decision": decision,
            "occluded_by_robot": occluded,
            "robot_occlusion_ratio": round(occ_ratio, 4),
            "reobservation_hint": reobs_hint,
            "drop_px": [round(du, 1), round(dv, 1)],
            "drop_inside_box_roi": in_box_px,
            "drop_patch_surprise": round(drop_surprise, 4),
            "object_proto_cosine": round(proto_cos, 4),
            "deposit_corroborated": corroborated,
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }

    def _compute_medial_antipodal_grasps(
        self,
        *,
        xy_world: np.ndarray,
        mean_xy: np.ndarray,
        proj_major: np.ndarray,
        proj_minor: np.ndarray,
        major_vec: np.ndarray,
        minor_vec: np.ndarray,
        q_maj_lo: float,
        q_maj_hi: float,
        fallback_center_xy: np.ndarray,
        fallback_width_m: float,
        fallback_yaw_rad: float,
        max_jaw_width_m: float = 0.074,
    ) -> list[dict[str, Any]]:
        """Category-agnostic medial-axis cross-section antipodal grasp solver.

        Scans cross-sections along BOTH orthogonal principal axes (`major_vec` and `minor_vec`)
        so T-shaped / wide-pan objects (where pan width exceeds handle length) still lock onto
        narrow parallel-sided handles/waists within `max_jaw_width_m`.
        """
        candidates: list[AntipodalGraspCandidate] = []
        axes_to_scan = (
            (major_vec, minor_vec, proj_major, proj_minor),
            (minor_vec, -major_vec, proj_minor, -proj_major),
        )
        for ax_u, ax_v, p_along, p_lat in axes_to_scan:
            a_lo, a_hi = float(np.quantile(p_along, 0.02)), float(np.quantile(p_along, 0.98))
            span = max(0.006, a_hi - a_lo)
            n_stations = 9
            stations_s = np.linspace(a_lo + 0.12 * span, a_hi - 0.12 * span, n_stations)
            half_win = max(0.004, 0.09 * span)
            axis_yaw = float(math.atan2(float(ax_u[1]), float(ax_u[0])))

            raw_stations: list[tuple[float, np.ndarray, float, float]] = []
            for s_val in stations_s:
                mask_s = np.abs(p_along - s_val) <= half_win
                if int(np.count_nonzero(mask_s)) < 4:
                    continue
                lat = p_lat[mask_s]
                lo_lat = float(np.quantile(lat, 0.04))
                hi_lat = float(np.quantile(lat, 0.96))
                w_val = max(0.004, hi_lat - lo_lat)
                mid_lat = 0.5 * (lo_lat + hi_lat)
                pt_xy = mean_xy + float(s_val) * ax_u + mid_lat * ax_v
                along_frac = float((s_val - 0.5 * (a_lo + a_hi)) / max(0.006, 0.5 * span))
                raw_stations.append((float(s_val), pt_xy, w_val, along_frac))

            for idx, (s_val, pt_xy, w_val, along_frac) in enumerate(raw_stations):
                if w_val > max_jaw_width_m:
                    continue
                if len(raw_stations) >= 3:
                    i_lo = max(0, idx - 1)
                    i_hi = min(len(raw_stations) - 1, idx + 1)
                    ds = max(0.005, abs(raw_stations[i_hi][0] - raw_stations[i_lo][0]))
                    taper = abs(raw_stations[i_hi][2] - raw_stations[i_lo][2]) / ds
                    chord = raw_stations[i_hi][1] - raw_stations[i_lo][1]
                    if float(np.linalg.norm(chord)) >= 0.006:
                        local_yaw = float(math.atan2(float(chord[1]), float(chord[0])))
                    else:
                        local_yaw = axis_yaw
                else:
                    taper = 0.0
                    local_yaw = axis_yaw

                wide_pen = 5.5 * max(0.0, w_val - 0.044)
                thin_shaft_bonus = 0.24 if 0.008 <= w_val <= 0.032 else 0.0
                qual = 1.0 - 1.8 * min(0.5, taper) - wide_pen - 0.20 * abs(along_frac) + thin_shaft_bonus
                reach = _reachable_arms_for_xy(pt_xy)
                candidates.append(
                    AntipodalGraspCandidate(
                        xy_m=(float(pt_xy[0]), float(pt_xy[1])),
                        width_m=w_val,
                        in_jaw_yaw_rad=local_yaw,
                        along_fraction=along_frac,
                        taper_slope=taper,
                        quality_score=qual,
                        reachable_arms=reach,
                    )
                )

        candidates.sort(key=lambda c: (len(c.reachable_arms) > 0, c.quality_score), reverse=True)
        deduped: list[dict[str, Any]] = []
        for c in candidates:
            if any(math.hypot(c.xy_m[0] - prev["xy_m"][0], c.xy_m[1] - prev["xy_m"][1]) < 0.016 for prev in deduped):
                continue
            deduped.append(c.to_dict())
            if len(deduped) >= 3:
                break

        if not deduped:
            fb = AntipodalGraspCandidate(
                xy_m=(float(fallback_center_xy[0]), float(fallback_center_xy[1])),
                width_m=min(max_jaw_width_m, max(0.005, float(fallback_width_m))),
                in_jaw_yaw_rad=float(fallback_yaw_rad),
                along_fraction=0.0,
                taper_slope=0.0,
                quality_score=0.0,
                reachable_arms=_reachable_arms_for_xy(fallback_center_xy),
            )
            deduped.append(fb.to_dict())
        return deduped

    def triangulate_stereo_point(
        self,
        obs: Mapping[str, Any],
        uv_a_px: Sequence[float],
        camera_a: str,
        uv_b_px: Sequence[float],
        camera_b: str,
        *,
        max_skew_m: float = 0.035,
    ) -> dict[str, Any]:
        """Exact two-camera calibrated ray triangulation (`triangulate_two_rays_3d`), zero heuristic height assumptions."""
        if camera_a not in obs or camera_b not in obs:
            return {"status": "error", "valid": False, "detail": f"Cameras {camera_a!r}/{camera_b!r} unavailable"}
        if camera_a == camera_b:
            return {"status": "error", "valid": False, "detail": "Stereo triangulation requires two distinct cameras"}
        if len(uv_a_px) != 2 or len(uv_b_px) != 2:
            return {"status": "error", "valid": False, "detail": "uv_a_px and uv_b_px must each be [u, v]"}
        pose_a, K_a = self.camera_calibration(camera_a, obs)
        pose_b, K_b = self.camera_calibration(camera_b, obs)
        oa, da = _pixel_to_world_ray(uv_a_px, pose_a, K_a)
        ob, db = _pixel_to_world_ray(uv_b_px, pose_b, K_b)
        tri = triangulate_two_rays_3d(oa, da, ob, db, max_skew_m=float(max_skew_m))
        return {"status": "ok", "evidence_source": EVIDENCE_SOURCE, "authoritative_completion": False, **tri}

    def measure_region_3d(
        self,
        obs: Mapping[str, Any],
        bbox_px: Sequence[float],
        *,
        primary_camera: str = "cam_high",
        secondary_camera: str = "auto",
        max_skew_m: float = 0.020,
    ) -> dict[str, Any]:
        """Rotation- and scale-invariant multi-view plane-sweep stereo 3D region & rim measurement.

        Strictly calibrated projective geometry (`triangulate_two_rays_3d` + metric world-plane
        homography ZNCC across calibrated cameras). Returns `valid=False, decision='unknown'` with a
        read-only `reobservation_hint` whenever stereo overlap or texture is insufficient — never
        fabricates or assumes heuristic Z heights.
        """
        if primary_camera not in obs:
            return {"status": "error", "valid": False, "decision": "unavailable", "detail": f"Camera {primary_camera!r} unavailable"}
        if len(bbox_px) != 4:
            return {"status": "error", "valid": False, "decision": "unavailable", "detail": "bbox_px must be [x0, y0, x1, y1]"}
        if secondary_camera == "auto":
            sec_cams = [c for c in CAMERAS if c != primary_camera and c in obs]
        elif secondary_camera in obs and secondary_camera != primary_camera:
            sec_cams = [secondary_camera]
        else:
            sec_cams = []
        if not sec_cams:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "inlier_count": 0,
                "reason": "no_secondary_camera_available",
                "reobservation_hint": {
                    "missing_evidence": ["secondary_camera_view"],
                    "recommended_camera_role": "wrist",
                    "detail": "At least two calibrated cameras are required for stereo 3D measurement.",
                },
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        rgb_a = np.asarray(obs[primary_camera], dtype=np.uint8)
        ha, wa = rgb_a.shape[:2]
        pose_a, K_a = self.camera_calibration(primary_camera, obs)
        rob_a = self.robot_exclusion_mask((ha, wa), obs, pose_a, K_a)

        x0 = max(8, min(wa - 10, int(math.floor(float(bbox_px[0]) - 4))))
        y0 = max(8, min(ha - 10, int(math.floor(float(bbox_px[1]) - 4))))
        x1 = max(x0 + 6, min(wa - 8, int(math.ceil(float(bbox_px[2]) + 4))))
        y1 = max(y0 + 6, min(ha - 8, int(math.ceil(float(bbox_px[3]) + 4))))

        gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray_a[y0:y1, x0:x1], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_a[y0:y1, x0:x1], cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        mag[rob_a[y0:y1, x0:x1]] = 0.0

        fg_mask_roi, _ = self._segment_foreground(rgb_a, bbox_px, rob_a)
        flat_order = np.argsort(mag.ravel())[::-1]
        kp_uv: list[tuple[float, float]] = []
        roi_w = x1 - x0
        for flat_idx in flat_order:
            if float(mag.ravel()[flat_idx]) < 10.0:
                break
            ry, rx = divmod(int(flat_idx), roi_w)
            ua, va = float(x0 + rx), float(y0 + ry)
            if any(math.hypot(ua - pu, va - pv) < 6.0 for pu, pv in kp_uv):
                continue
            kp_uv.append((ua, va))
            if len(kp_uv) >= 48:
                break
        # Supplement edge keypoints with interior foreground samples so smooth rim surfaces beyond sharp depth discontinuities also match
        gy_s, gx_s = np.mgrid[y0:y1:6, x0:x1:6]
        for ua_s, va_s in zip(gx_s.ravel(), gy_s.ravel()):
            if len(kp_uv) >= 84:
                break
            if fg_mask_roi[int(va_s), int(ua_s)] and not rob_a[int(va_s), int(ua_s)]:
                if not any(math.hypot(float(ua_s) - pu, float(va_s) - pv) < 5.0 for pu, pv in kp_uv):
                    kp_uv.append((float(ua_s), float(va_s)))

        if len(kp_uv) < 5:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "inlier_count": 0,
                "reason": "insufficient_gradient_features_in_roi",
                "reobservation_hint": {
                    "missing_evidence": ["textured_edge_features"],
                    "recommended_camera_role": "wrist",
                    "detail": "Move wrist camera closer (`z ~ table_z_m + 0.20`) for higher-resolution edge stereo.",
                },
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        table_z = float(self.kinematics.table_z_m)
        z_grid = np.linspace(table_z - 0.004, table_z + 0.28, 72)
        nz = len(z_grid)
        grid_1d = np.linspace(-0.009, 0.009, 7)
        ox_g, oy_g = np.meshgrid(grid_1d, grid_1d)
        offs_xy = np.column_stack([ox_g.ravel(), oy_g.ravel()])  # (49, 2)
        npatch = len(offs_xy)

        rays_a = [_pixel_to_world_ray(uv, pose_a, K_a) for uv in kp_uv]
        oa = rays_a[0][0]
        da_arr = np.asarray([r[1] for r in rays_a], dtype=np.float64)  # (M, 3)
        valid_ray = np.abs(da_arr[:, 2]) > 1e-4
        kp_arr = np.asarray(kp_uv, dtype=np.float64)[valid_ray]
        da_arr = da_arr[valid_ray]
        m_cnt = len(da_arr)
        if m_cnt < 5:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "inlier_count": 0,
                "reason": "degenerate_primary_rays",
                "reobservation_hint": None,
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        # World patch coordinates: horizontal tangent (z=const) for flat tops/rims AND vertical fronto-parallel tangent
        # for standing cylinders/walls viewed across large pitch changes between overhead and wrist cameras.
        t_mat = (z_grid[None, :] - oa[2]) / da_arr[:, 2:3]  # (M, Nz)
        centers_w = oa[None, None, :] + t_mat[:, :, None] * da_arr[:, None, :]  # (M, Nz, 3)
        pts_w_h = np.empty((m_cnt, nz, npatch, 3), dtype=np.float64)
        pts_w_h[..., 0] = centers_w[:, :, None, 0] + offs_xy[None, None, :, 0]
        pts_w_h[..., 1] = centers_w[:, :, None, 1] + offs_xy[None, None, :, 1]
        pts_w_h[..., 2] = centers_w[:, :, None, 2]
        flat_pts_h = pts_w_h.reshape(-1, 3)

        def _project_batch(pts3: np.ndarray, c2w: np.ndarray, K_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            w2c = USD_TO_CV @ np.linalg.inv(c2w)
            p_cv = (pts3 @ w2c[:3, :3].T) + w2c[:3, 3]
            z_cv = p_cv[:, 2]
            z_safe = np.where(z_cv > 0.02, z_cv, 1.0)
            u_p = (K_mat[0, 0] * p_cv[:, 0] / z_safe) + K_mat[0, 2]
            v_p = (K_mat[1, 1] * p_cv[:, 1] / z_safe) + K_mat[1, 2]
            return u_p.astype(np.float32), v_p.astype(np.float32), z_cv > 0.02

        def _eval_zncc_plane(
            flat_pts_in: np.ndarray,
            img_b_f: np.ndarray,
            hb: int,
            wb: int,
            pose_b: np.ndarray,
            K_b: np.ndarray,
            rob_b: np.ndarray,
            cached_a: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        ) -> np.ndarray:
            if cached_a is None:
                ua_l, va_l, zok_al = _project_batch(flat_pts_in, pose_a, K_a)
                sa = cv2.remap(
                    img_a_f,
                    ua_l.reshape(m_cnt * nz, npatch),
                    va_l.reshape(m_cnt * nz, npatch),
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).reshape(m_cnt, nz, npatch * 3)
                zma = sa - sa.mean(axis=2, keepdims=True)
                stda = np.sqrt(np.mean(zma * zma, axis=2))
                nrma = np.linalg.norm(zma, axis=2, keepdims=True)
            else:
                zok_al, zma, stda, nrma = cached_a
            ub_l, vb_l, zok_bl = _project_batch(flat_pts_in, pose_b, K_b)
            in_bl = (
                zok_al
                & zok_bl
                & (ub_l >= 4.0)
                & (ub_l <= wb - 5.0)
                & (vb_l >= 4.0)
                & (vb_l <= hb - 5.0)
            )
            ui_bl = np.clip(np.rint(ub_l).astype(int), 0, wb - 1)
            vi_bl = np.clip(np.rint(vb_l).astype(int), 0, hb - 1)
            in_bl &= ~rob_b[vi_bl, ui_bl]
            p_val = in_bl.reshape(m_cnt, nz, npatch).all(axis=2) & (stda >= 4.2)
            if not np.any(p_val):
                return np.full((m_cnt, nz), -1.0, dtype=np.float32)
            sb = cv2.remap(
                img_b_f,
                ub_l.reshape(m_cnt * nz, npatch),
                vb_l.reshape(m_cnt * nz, npatch),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(m_cnt, nz, npatch * 3)
            zmb = sb - sb.mean(axis=2, keepdims=True)
            nrmb = np.linalg.norm(zmb, axis=2, keepdims=True)
            den = np.maximum(1e-6, (nrma * nrmb)[..., 0])
            z_out = np.sum(zma * zmb, axis=2) / den
            return np.where(p_val, z_out, -1.0)

        ua_all, va_all, zok_a = _project_batch(flat_pts_h, pose_a, K_a)
        img_a_f = rgb_a.astype(np.float32)
        samp_a = cv2.remap(
            img_a_f,
            ua_all.reshape(m_cnt * nz, npatch),
            va_all.reshape(m_cnt * nz, npatch),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(m_cnt, nz, npatch * 3)
        mean_a = samp_a.mean(axis=2, keepdims=True)
        zm_a = samp_a - mean_a
        std_a = np.sqrt(np.mean(zm_a * zm_a, axis=2))
        norm_a = np.linalg.norm(zm_a, axis=2, keepdims=True)
        cached_h = (zok_a, zm_a, std_a, norm_a)

        best_cam: str | None = None
        best_inliers: list[np.ndarray] = []

        for cam_b in sec_cams:
            rgb_b = np.asarray(obs[cam_b], dtype=np.uint8)
            hb, wb = rgb_b.shape[:2]
            pose_b, K_b = self.camera_calibration(cam_b, obs)
            rob_b = self.robot_exclusion_mask((hb, wb), obs, pose_b, K_b)
            img_b_f = rgb_b.astype(np.float32)

            zncc_h = _eval_zncc_plane(flat_pts_h, img_b_f, hb, wb, pose_b, K_b, rob_b, cached_a=cached_h)

            # Vertical fronto-parallel world patch facing the midpoint ray of (cam_a, cam_b)
            cam_mid_xy = 0.5 * (oa[:2] + pose_b[:2, 3])
            c_mid_xy = np.median(centers_w[:, nz // 2, :2], axis=0)
            n_xy = cam_mid_xy - c_mid_xy
            n_xy_norm = float(np.linalg.norm(n_xy))
            if n_xy_norm > 1e-4:
                n_xy = n_xy / n_xy_norm
                u_vert = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)
            else:
                u_vert = np.array([1.0, 0.0], dtype=np.float64)
            pts_w_v = np.empty((m_cnt, nz, npatch, 3), dtype=np.float64)
            pts_w_v[..., 0] = centers_w[:, :, None, 0] + offs_xy[None, None, :, 0] * u_vert[0]
            pts_w_v[..., 1] = centers_w[:, :, None, 1] + offs_xy[None, None, :, 0] * u_vert[1]
            pts_w_v[..., 2] = centers_w[:, :, None, 2] + offs_xy[None, None, :, 1]
            zncc_v = _eval_zncc_plane(pts_w_v.reshape(-1, 3), img_b_f, hb, wb, pose_b, K_b, rob_b, cached_a=None)
            zncc = np.maximum(zncc_h, zncc_v)

            cam_inliers: list[np.ndarray] = []
            for i_m in range(m_cnt):
                row_z = zncc[i_m]
                k_best = int(np.argmax(row_z))
                peak = float(row_z[k_best])
                if peak < 0.68:
                    continue
                far_mask = np.abs(z_grid - z_grid[k_best]) >= 0.024
                second_peak = float(np.max(row_z[far_mask])) if np.any(far_mask) else -1.0
                if second_peak > -0.5 and (peak - second_peak) < 0.04:
                    continue
                c_pt = centers_w[i_m, k_best]
                uv_b_ctr = _pinhole_project(c_pt, pose_b, K_b)
                if uv_b_ctr is None:
                    continue
                ob, db = _pixel_to_world_ray(uv_b_ctr, pose_b, K_b)
                tri = triangulate_two_rays_3d(
                    oa,
                    da_arr[i_m],
                    ob,
                    db,
                    max_skew_m=float(max_skew_m),
                    min_parallax_rad=0.08,
                )
                if tri.get("valid"):
                    t_xyz = np.asarray(tri["xyz_m"], dtype=float)
                    if table_z - 0.008 <= t_xyz[2] <= table_z + 0.30:
                        cam_inliers.append(t_xyz)

            if len(cam_inliers) > len(best_inliers):
                best_inliers = cam_inliers
                best_cam = cam_b

        # Merge any verified static-scene FastFoundationStereo 3D points projecting inside this ROI
        dense_roi_pts: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        dense_all = self.cached_dense_stereo_points(max_points=4800)
        if len(dense_all) > 0:
            du, dv, dz_ok = _project_batch(dense_all, pose_a, K_a)
            in_roi = (
                dz_ok
                & (du >= float(x0))
                & (du <= float(x1))
                & (dv >= float(y0))
                & (dv <= float(y1))
                & (dense_all[:, 2] >= table_z + 0.005)
                & (dense_all[:, 2] <= table_z + 0.30)
            )
            if np.any(in_roi):
                ui_d = np.clip(np.rint(du[in_roi]).astype(int), 0, wa - 1)
                vi_d = np.clip(np.rint(dv[in_roi]).astype(int), 0, ha - 1)
                keep_d = ~rob_a[vi_d, ui_d]
                if np.any(fg_mask_roi):
                    fg_hits = fg_mask_roi[vi_d, ui_d]
                    if int(np.count_nonzero(keep_d & fg_hits)) >= 8:
                        keep_d &= fg_hits
                dense_roi_pts = dense_all[in_roi][keep_d]

        stereo_source = "multiview_zncc"
        if len(dense_roi_pts) >= 12:
            pts3d = (
                np.vstack([np.asarray(best_inliers, dtype=float), dense_roi_pts])
                if best_inliers
                else dense_roi_pts
            )
            stereo_source = "fast_foundation_stereo+multiview" if best_inliers else "fast_foundation_stereo"
            if best_cam is None:
                best_cam = "fast_foundation_stereo_motion_parallax"
        elif len(best_inliers) >= 5 and best_cam is not None:
            pts3d = np.asarray(best_inliers, dtype=float)
        else:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "inlier_count": len(best_inliers) + int(len(dense_roi_pts)),
                "secondary_camera": best_cam,
                "reason": "insufficient_stereo_epipolar_inliers",
                "reobservation_hint": self._build_wrist_reobservation_hint(
                    obs, bbox_px, primary_camera=primary_camera, missing_evidence=["stereo_multiview_overlap"]
                ),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        rim_pct = 90.0 if len(pts3d) >= 16 else 85.0
        rim_z = float(np.percentile(pts3d[:, 2], rim_pct))
        med_z = float(np.median(pts3d[:, 2]))
        height_above_tbl = max(0.0, rim_z - table_z)
        fg_mask, _ = self._segment_foreground(rgb_a, bbox_px, rob_a)
        ys_fg, xs_fg = np.nonzero(fg_mask)
        # Upper-surface 3D points eliminate oblique front-wall projection bias on tall objects
        top_band_z = rim_z - max(0.015, 0.25 * height_above_tbl)
        top_pts = pts3d[pts3d[:, 2] >= top_band_z]
        use_3d_top_center = (height_above_tbl > 0.025) and (len(top_pts) >= 6)
        inv_h = np.linalg.inv(plane_projection(pose_a, K_a, rim_z))
        if len(xs_fg) >= 12 and not use_3d_top_center:
            pts_h = inv_h @ np.vstack([xs_fg.astype(float), ys_fg.astype(float), np.ones(len(xs_fg))])
            xy_cal = (pts_h[:2] / pts_h[2]).T
            c_xy = np.median(xy_cal, axis=0)
            q_min = np.quantile(xy_cal, 0.02, axis=0)
            q_max = np.quantile(xy_cal, 0.98, axis=0)
            centered_cal = xy_cal - xy_cal.mean(axis=0)
            _, evecs_cal = np.linalg.eigh(np.cov(centered_cal.T))
            maj_v_cal = evecs_cal[:, -1]
            min_v_cal = np.array([-maj_v_cal[1], maj_v_cal[0]], dtype=float)
            cal_yaw = float(math.atan2(float(maj_v_cal[1]), float(maj_v_cal[0])))
            p_maj_c = centered_cal @ maj_v_cal
            p_min_c = centered_cal @ min_v_cal
            cal_ext_maj = float(max(0.020, np.quantile(p_maj_c, 0.98) - np.quantile(p_maj_c, 0.02)))
            cal_ext_min = float(max(0.020, np.quantile(p_min_c, 0.98) - np.quantile(p_min_c, 0.02)))
        else:
            src_xy = top_pts[:, :2] if len(top_pts) >= 6 else pts3d[:, :2]
            c_xy = np.median(src_xy, axis=0)
            q_min = np.quantile(src_xy, 0.02, axis=0) if len(src_xy) >= 8 else np.min(src_xy, axis=0)
            q_max = np.quantile(src_xy, 0.98, axis=0) if len(src_xy) >= 8 else np.max(src_xy, axis=0)
            if len(src_xy) >= 6:
                centered_3d = src_xy - src_xy.mean(axis=0)
                _, evecs_3d = np.linalg.eigh(np.cov(centered_3d.T))
                maj_v_3d = evecs_3d[:, -1]
                min_v_3d = np.array([-maj_v_3d[1], maj_v_3d[0]], dtype=float)
                cal_yaw = float(math.atan2(float(maj_v_3d[1]), float(maj_v_3d[0])))
                p_maj_3 = centered_3d @ maj_v_3d
                p_min_3 = centered_3d @ min_v_3d
                cal_ext_maj = float(max(0.020, np.quantile(p_maj_3, 0.98) - np.quantile(p_maj_3, 0.02)))
                cal_ext_min = float(max(0.020, np.quantile(p_min_3, 0.98) - np.quantile(p_min_3, 0.02)))
            else:
                cal_yaw = 0.0
                cal_ext_maj = float(max(0.020, q_max[0] - q_min[0]))
                cal_ext_min = float(max(0.020, q_max[1] - q_min[1]))

        safe_rel_z = max(table_z + 0.035, rim_z + 0.025)
        return {
            "status": "ok",
            "valid": True,
            "decision": "yes",
            "inlier_count": int(len(pts3d)),
            "stereo_source": stereo_source,
            "primary_camera": primary_camera,
            "secondary_camera": best_cam,
            "rim_z_m": round(rim_z, 4),
            "surface_median_z_m": round(med_z, 4),
            "height_above_table_m": round(height_above_tbl, 4),
            "safe_release_z_m": round(safe_rel_z, 4),
            "calibrated_center_xy_m": [round(float(c_xy[0]), 4), round(float(c_xy[1]), 4)],
            "calibrated_bbox_xy_m": [
                round(float(q_min[0]), 4),
                round(float(q_min[1]), 4),
                round(float(q_max[0]), 4),
                round(float(q_max[1]), 4),
            ],
            "calibrated_major_axis_rad": round(cal_yaw, 4),
            "calibrated_extent_major_m": round(cal_ext_maj, 4),
            "calibrated_extent_minor_m": round(cal_ext_min, 4),
            "reobservation_hint": None,
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }

    def _build_wrist_reobservation_hint(
        self,
        obs: Mapping[str, Any],
        bbox_px: Sequence[float],
        *,
        primary_camera: str = "cam_high",
        missing_evidence: Sequence[str] = ("stereo_multiview_overlap",),
    ) -> dict[str, Any]:
        """Compute a kinematically reachable wrist-camera observation viewpoint over `bbox_px`."""
        table_z = float(self.kinematics.table_z_m)
        vz = min(1.000, round(table_z + 0.220, 4))
        est_xy = [0.0, -0.05]
        if primary_camera in obs and len(bbox_px) == 4:
            pose_a, K_a = self.camera_calibration(primary_camera, obs)
            u_mid = 0.5 * (float(bbox_px[0]) + float(bbox_px[2]))
            v_mid = 0.5 * (float(bbox_px[1]) + float(bbox_px[3]))
            inv_h = np.linalg.inv(plane_projection(pose_a, K_a, table_z + 0.05))
            pt_h = inv_h @ np.array([u_mid, v_mid, 1.0], dtype=float)
            if abs(float(pt_h[2])) > 1e-7:
                est_xy = [float(pt_h[0] / pt_h[2]), float(pt_h[1] / pt_h[2])]

        st = np.asarray(obs["states"], dtype=float)
        best_arm = "left" if est_xy[0] <= 0.0 else "right"
        best_xyz = [round(est_xy[0], 4), round(est_xy[1], 4), round(vz, 4)]
        best_dist = 1e9
        for arm in ARMS:
            side = ARMS.index(arm)
            peer_side = 1 - side
            root_a = self.kinematics.arm_root(arm, obs)
            root_p = self.kinematics.arm_root(ARMS[peer_side], obs)
            q_seed = st[7 * side : 7 * side + 6]
            q_peer = st[7 * peer_side : 7 * peer_side + 6]
            # Try exact XY, then slight backoff toward arm base so wrist camera angled forward sees the ROI cleanly
            base_xy = root_a[:2, 3]
            vec_to_base = np.array([float(base_xy[0]) - est_xy[0], float(base_xy[1]) - est_xy[1]], dtype=float)
            vn = float(np.linalg.norm(vec_to_base))
            u_dir = (vec_to_base / vn) if vn > 1e-4 else np.array([0.0, -1.0], dtype=float)
            for back_m in (0.0, 0.05, 0.10, 0.15):
                cx = float(est_xy[0] + back_m * u_dir[0])
                cy = float(est_xy[1] + back_m * u_dir[1])
                for z_try in (vz, min(0.995, table_z + 0.200)):
                    q_sol, _ = self.kinematics.solve_ik(
                        root_a,
                        [cx, cy, z_try],
                        0.0,
                        q_seed=q_seed,
                        max_tilt_rad=0.95,
                        arm=arm,
                        peer_root_mat=root_p,
                        q_peer=q_peer,
                    )
                    if q_sol is not None:
                        d_arm = math.hypot(cx - float(base_xy[0]), cy - float(base_xy[1])) + 2.0 * back_m
                        if d_arm < best_dist:
                            best_dist = d_arm
                            best_arm = arm
                            best_xyz = [round(cx, 4), round(cy, 4), round(float(z_try), 4)]
                        break
                if best_dist < 1e8 and best_arm == arm:
                    break

        return {
            "missing_evidence": list(missing_evidence),
            "recommended_camera_role": "wrist",
            "recommended_arm": best_arm,
            "recommended_camera_id": f"cam_{best_arm}_wrist",
            "recommended_viewpoint_xyz_m": best_xyz,
            "detail": (
                f"Move `{best_arm}` arm via `move_eef(arm={best_arm!r}, x={best_xyz[0]}, y={best_xyz[1]}, "
                f"z={best_xyz[2]}, in_jaw_yaw_rad=0.0)` so `cam_{best_arm}_wrist` overlaps `{primary_camera}`, then re-query."
            ),
        }

    def query_object_affordances(
        self,
        obs: Mapping[str, Any],
        bbox_px: Sequence[float],
        *,
        label: str = "",
        intent: str = "grasp",
        avoid_parts: Sequence[str] = (),
        primary_camera: str = "cam_high",
        secondary_camera: str = "auto",
        max_skew_m: float = 0.022,
        step_id: int = 0,
    ) -> dict[str, Any]:
        """EvidenceScene v3.3 3D structural affordance & prior-consistency query from calibrated multi-view stereo.

        Builds a sparse/semi-dense stereo `CalibratedCameraObservation` strictly from verified multi-view
        ZNCC + ray-triangulated 3D surface points (zero fabricated object depth), then delegates to
        `evidencescene.affordance.AffordanceAnalyzer` + `ObjectKnowledgeRegistry`. Abstains with
        `valid=False, decision='unknown'` and a reachable `reobservation_hint` when stereo overlap is absent.
        """
        if _ESCalibratedCameraObservation is None or _ESSpatialRelationEvaluator is None or _ESAffordanceAnalyzer is None:
            return {"status": "error", "valid": False, "decision": "unavailable", "reason": "evidencescene_v33_unavailable"}
        if primary_camera not in obs or len(bbox_px) != 4:
            return {"status": "error", "valid": False, "decision": "unavailable", "reason": "invalid_camera_or_bbox"}
        if secondary_camera == "auto":
            sec_cams = [c for c in CAMERAS if c != primary_camera and c in obs]
        elif secondary_camera in obs and secondary_camera != primary_camera:
            sec_cams = [secondary_camera]
        else:
            sec_cams = []
        if not sec_cams:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "reason": "no_secondary_camera_available",
                "reobservation_hint": self._build_wrist_reobservation_hint(
                    obs, bbox_px, primary_camera=primary_camera, missing_evidence=["secondary_camera_view"]
                ),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        rgb_a = np.asarray(obs[primary_camera], dtype=np.uint8)
        ha, wa = rgb_a.shape[:2]
        pose_a, K_a = self.camera_calibration(primary_camera, obs)
        rob_a = self.robot_exclusion_mask((ha, wa), obs, pose_a, K_a)
        table_z = float(self.kinematics.table_z_m)

        fg_mask, _ = self._segment_foreground(rgb_a, bbox_px, rob_a)
        x0 = max(8, min(wa - 10, int(math.floor(float(bbox_px[0]) - 8))))
        y0 = max(8, min(ha - 10, int(math.floor(float(bbox_px[1]) - 8))))
        x1 = max(x0 + 8, min(wa - 8, int(math.ceil(float(bbox_px[2]) + 8))))
        y1 = max(y0 + 8, min(ha - 8, int(math.ceil(float(bbox_px[3]) + 8))))

        # Sample a 3px stride grid across foreground pixels inside bbox_px for plane-sweep stereo reconstruction
        gy_idx, gx_idx = np.mgrid[y0:y1:3, x0:x1:3]
        cand_u = gx_idx.ravel().astype(float)
        cand_v = gy_idx.ravel().astype(float)
        in_fg = fg_mask[gy_idx.ravel(), gx_idx.ravel()] & (~rob_a[gy_idx.ravel(), gx_idx.ravel()])
        cand_u = cand_u[in_fg]
        cand_v = cand_v[in_fg]
        if len(cand_u) > 260:
            step_s = max(1, len(cand_u) // 260)
            cand_u = cand_u[::step_s]
            cand_v = cand_v[::step_s]
        if len(cand_u) < 8:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "reason": "insufficient_foreground_pixels",
                "reobservation_hint": self._build_wrist_reobservation_hint(
                    obs, bbox_px, primary_camera=primary_camera, missing_evidence=["unoccluded_foreground"]
                ),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        m_cnt = len(cand_u)
        oa = pose_a[:3, 3].astype(float)
        da_list = [_pixel_to_world_ray((float(u), float(v)), pose_a, K_a)[1] for u, v in zip(cand_u, cand_v)]
        da_arr = np.asarray(da_list, dtype=float)
        valid_ray = da_arr[:, 2] < -0.08
        cand_u = cand_u[valid_ray]
        cand_v = cand_v[valid_ray]
        da_arr = da_arr[valid_ray]
        m_cnt = len(cand_u)
        if m_cnt < 8:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "reason": "invalid_viewing_rays",
                "reobservation_hint": self._build_wrist_reobservation_hint(obs, bbox_px, primary_camera=primary_camera),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        z_grid = np.linspace(table_z, table_z + 0.26, 53, dtype=float)
        nz = len(z_grid)
        t_vals = (z_grid[None, :] - oa[2]) / da_arr[:, 2:3]
        centers_w = oa[None, None, :] + t_vals[:, :, None] * da_arr[:, None, :]
        offs = np.linspace(-0.008, 0.008, 5, dtype=float)
        ox_g, oy_g = np.meshgrid(offs, offs)
        patch_xy = np.stack([ox_g.ravel(), oy_g.ravel(), np.zeros(25, dtype=float)], axis=-1)
        npatch = len(patch_xy)
        pts_w = centers_w[:, :, None, :] + patch_xy[None, None, :, :]
        flat_pts = pts_w.reshape(-1, 3)

        def _proj_b(pts3: np.ndarray, c2w: np.ndarray, K_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            w2c = USD_TO_CV @ np.linalg.inv(c2w)
            p_cv = (pts3 @ w2c[:3, :3].T) + w2c[:3, 3]
            z_cv = p_cv[:, 2]
            z_safe = np.where(z_cv > 0.02, z_cv, 1.0)
            u_p = (K_mat[0, 0] * p_cv[:, 0] / z_safe) + K_mat[0, 2]
            v_p = (K_mat[1, 1] * p_cv[:, 1] / z_safe) + K_mat[1, 2]
            return u_p.astype(np.float32), v_p.astype(np.float32), z_cv > 0.02

        ua_all, va_all, zok_a = _proj_b(flat_pts, pose_a, K_a)
        samp_a = cv2.remap(
            rgb_a.astype(np.float32),
            ua_all.reshape(m_cnt * nz, npatch),
            va_all.reshape(m_cnt * nz, npatch),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(m_cnt, nz, npatch * 3)
        zm_a = samp_a - samp_a.mean(axis=2, keepdims=True)
        std_a = np.sqrt(np.mean(zm_a * zm_a, axis=2))
        norm_a = np.linalg.norm(zm_a, axis=2, keepdims=True)

        best_cam: str | None = None
        best_matches: list[tuple[int, int, np.ndarray]] = []
        for cam_b in sec_cams:
            rgb_b = np.asarray(obs[cam_b], dtype=np.uint8)
            hb, wb = rgb_b.shape[:2]
            pose_b, K_b = self.camera_calibration(cam_b, obs)
            rob_b = self.robot_exclusion_mask((hb, wb), obs, pose_b, K_b)
            ub_all, vb_all, zok_b = _proj_b(flat_pts, pose_b, K_b)
            in_b = (
                zok_a
                & zok_b
                & (ub_all >= 4.0)
                & (ub_all <= wb - 5.0)
                & (vb_all >= 4.0)
                & (vb_all <= hb - 5.0)
            )
            ui_b = np.clip(np.rint(ub_all).astype(int), 0, wb - 1)
            vi_b = np.clip(np.rint(vb_all).astype(int), 0, hb - 1)
            in_b &= ~rob_b[vi_b, ui_b]
            patch_valid = in_b.reshape(m_cnt, nz, npatch).all(axis=2) & (std_a >= 4.5)
            samp_b = cv2.remap(
                rgb_b.astype(np.float32),
                ub_all.reshape(m_cnt * nz, npatch),
                vb_all.reshape(m_cnt * nz, npatch),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(m_cnt, nz, npatch * 3)
            zm_b = samp_b - samp_b.mean(axis=2, keepdims=True)
            norm_b = np.linalg.norm(zm_b, axis=2, keepdims=True)
            zncc = np.sum(zm_a * zm_b, axis=2) / np.maximum(1e-6, (norm_a * norm_b)[..., 0])
            zncc = np.where(patch_valid, zncc, -1.0)

            cam_matches: list[tuple[int, int, np.ndarray]] = []
            for i_m in range(m_cnt):
                row_z = zncc[i_m]
                k_best = int(np.argmax(row_z))
                if float(row_z[k_best]) < 0.68:
                    continue
                c_pt = centers_w[i_m, k_best]
                uv_b_ctr = _pinhole_project(c_pt, pose_b, K_b)
                if uv_b_ctr is None:
                    continue
                ob, db = _pixel_to_world_ray(uv_b_ctr, pose_b, K_b)
                tri = triangulate_two_rays_3d(oa, da_arr[i_m], ob, db, max_skew_m=float(max_skew_m), min_parallax_rad=0.07)
                if tri.get("valid"):
                    t_xyz = np.asarray(tri["xyz_m"], dtype=float)
                    if table_z - 0.008 <= t_xyz[2] <= table_z + 0.30:
                        cam_matches.append((int(round(cand_u[i_m])), int(round(cand_v[i_m])), t_xyz))
            if len(cam_matches) > len(best_matches):
                best_matches = cam_matches
                best_cam = cam_b

        if len(best_matches) < 8 or best_cam is None:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "inlier_count": len(best_matches),
                "secondary_camera": best_cam,
                "reason": "insufficient_stereo_epipolar_inliers",
                "reobservation_hint": self._build_wrist_reobservation_hint(
                    obs, bbox_px, primary_camera=primary_camera, missing_evidence=["stereo_multiview_overlap"]
                ),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        # Populate calibrated depth map ONLY at stereo-verified foreground pixels + non-foreground support plane
        w2c_a = USD_TO_CV @ np.linalg.inv(pose_a)
        depth_map = np.zeros((ha, wa), dtype=np.float64)
        valid_mask = np.zeros((ha, wa), dtype=bool)

        # Calibrated background table plane outside foreground mask & robot mask (strictly observed free support)
        bg_box_y0 = max(4, y0 - 80)
        bg_box_y1 = min(ha - 4, y1 + 40)
        bg_box_x0 = max(4, x0 - 60)
        bg_box_x1 = min(wa - 4, x1 + 60)
        by_g, bx_g = np.mgrid[bg_box_y0:bg_box_y1:1, bg_box_x0:bg_box_x1:1]
        bg_sel = (~fg_mask[by_g, bx_g]) & (~rob_a[by_g, bx_g])
        if np.any(bg_sel):
            bu = bx_g[bg_sel].astype(float)
            bv = by_g[bg_sel].astype(float)
            inv_table = np.linalg.inv(plane_projection(pose_a, K_a, table_z))
            ph_t = inv_table @ np.vstack([bu, bv, np.ones(len(bu))])
            xy_t = (ph_t[:2] / ph_t[2]).T
            pts_t = np.column_stack([xy_t, np.full(len(bu), table_z, dtype=float)])
            z_opt_t = ((pts_t @ w2c_a[:3, :3].T) + w2c_a[:3, 3])[:, 2]
            ok_t = z_opt_t > 0.05
            depth_map[by_g[bg_sel][ok_t], bx_g[bg_sel][ok_t]] = z_opt_t[ok_t]
            valid_mask[by_g[bg_sel][ok_t], bx_g[bg_sel][ok_t]] = True

        # Splat each stereo-verified 3D point onto its 5x5 pixel neighborhood inside fg_mask
        pts3_all = np.asarray([m[2] for m in best_matches], dtype=float)
        z_opt_fg = ((pts3_all @ w2c_a[:3, :3].T) + w2c_a[:3, 3])[:, 2]
        for (ui, vi, _), z_v in zip(best_matches, z_opt_fg):
            if z_v <= 0.05:
                continue
            for dv in (-2, -1, 0, 1, 2):
                for du in (-2, -1, 0, 1, 2):
                    vv, uu = vi + dv, ui + du
                    if 0 <= vv < ha and 0 <= uu < wa and fg_mask[vv, uu]:
                        if (not valid_mask[vv, uu]) or z_v < depth_map[vv, uu]:
                            depth_map[vv, uu] = float(z_v)
                            valid_mask[vv, uu] = True

        q_xyzw = Rotation.from_matrix(pose_a[:3, :3]).as_quat()
        cam_quat_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
        obs_ns = int(step_id) * 1_000_000
        cal_obs = _ESCalibratedCameraObservation(
            camera_id=primary_camera,
            observation_id=f"stereo_{primary_camera}_{step_id}",
            rgb=rgb_a,
            depth_m=depth_map,
            intrinsics_matrix=K_a,
            camera_position_m=(float(pose_a[0, 3]), float(pose_a[1, 3]), float(pose_a[2, 3])),
            camera_quaternion_wxyz=cam_quat_wxyz,
            sensor_clock_id="robodojo_sim_tick",
            observation_ns=obs_ns,
            camera_convention="opengl",
            min_depth_m=0.05,
            max_depth_m=4.0,
            valid_mask=valid_mask,
            camera_role="static" if primary_camera == "cam_high" else "wrist",
        )

        # Also build secondary wrist CalibratedCameraObservation from the same stereo-verified 3D surface points
        # so overhead wrist-camera ray free-space certifies the vertical approach corridor directly!
        rgb_b_best = np.asarray(obs[best_cam], dtype=np.uint8)
        hb_best, wb_best = rgb_b_best.shape[:2]
        pose_b_best, K_b_best = self.camera_calibration(best_cam, obs)
        w2c_b = USD_TO_CV @ np.linalg.inv(pose_b_best)
        depth_b = np.zeros((hb_best, wb_best), dtype=np.float64)
        valid_b = np.zeros((hb_best, wb_best), dtype=bool)
        p_cv_b = (pts3_all @ w2c_b[:3, :3].T) + w2c_b[:3, 3]
        for p_b in p_cv_b:
            zb = float(p_b[2])
            if zb <= 0.04:
                continue
            ub_i = int(round(K_b_best[0, 0] * float(p_b[0]) / zb + K_b_best[0, 2]))
            vb_i = int(round(K_b_best[1, 1] * float(p_b[1]) / zb + K_b_best[1, 2]))
            for dv in range(-4, 5):
                for du in range(-4, 5):
                    vv, uu = vb_i + dv, ub_i + du
                    if 0 <= vv < hb_best and 0 <= uu < wb_best:
                        if (not valid_b[vv, uu]) or zb < depth_b[vv, uu]:
                            depth_b[vv, uu] = zb
                            valid_b[vv, uu] = True
        qb_xyzw = Rotation.from_matrix(pose_b_best[:3, :3]).as_quat()
        cal_obs_b = _ESCalibratedCameraObservation(
            camera_id=best_cam,
            observation_id=f"stereo_{best_cam}_{step_id}",
            rgb=rgb_b_best,
            depth_m=depth_b,
            intrinsics_matrix=K_b_best,
            camera_position_m=(float(pose_b_best[0, 3]), float(pose_b_best[1, 3]), float(pose_b_best[2, 3])),
            camera_quaternion_wxyz=(float(qb_xyzw[3]), float(qb_xyzw[0]), float(qb_xyzw[1]), float(qb_xyzw[2])),
            sensor_clock_id="robodojo_sim_tick",
            observation_ns=obs_ns,
            camera_convention="opengl",
            min_depth_m=0.04,
            max_depth_m=4.0,
            valid_mask=valid_b,
            camera_role="wrist" if "wrist" in best_cam else "static",
        )

        seed_xyz = (
            float(np.median(pts3_all[:, 0])),
            float(np.median(pts3_all[:, 1])),
            float(np.percentile(pts3_all[:, 2], 80)),
        )
        entity_key = str(label).strip() or "queried_entity"
        ev = _ESSpatialRelationEvaluator(
            "robodojo-stereo-affordance",
            workspace_bounds_xy_m=(-0.75, 0.75, -0.45, 0.45),
            patch_radius=2,
        )
        # Route-B 3D part partitioning for asymmetric shaft/head tools (e.g. hand_tool / long_handled_utensil)
        spec_pre = self._affordance_registry.resolve(str(label).strip() or entity_key) if self._affordance_registry is not None else None
        part_regions_3d: dict[str, np.ndarray] | None = None
        if len(pts3_all) >= 16:
            c2d = pts3_all[:, :2] - np.mean(pts3_all[:, :2], axis=0)
            _, ev2 = np.linalg.eigh(np.cov(c2d.T))
            maj_v = ev2[:, -1]
            min_v = np.array([-maj_v[1], maj_v[0]], dtype=float)
            pmaj = c2d @ maj_v
            pmin = c2d @ min_v
            q_lo, q_hi = np.quantile(pmaj, [0.02, 0.98])
            span_m = float(q_hi - q_lo)
            top_m = pmaj >= q_lo + 0.72 * span_m
            bot_m = pmaj <= q_lo + 0.28 * span_m
            w_pos = float(np.ptp(pmin[top_m])) if int(np.sum(top_m)) >= 3 else 0.0
            w_neg = float(np.ptp(pmin[bot_m])) if int(np.sum(bot_m)) >= 3 else 0.0
            asym = max(w_pos, w_neg) >= 1.60 * max(0.008, min(w_pos, w_neg)) and span_m >= 0.11
            has_h_prior = bool(spec_pre is not None and (spec_pre.has_handle or any(p in ("head", "tip", "blade") for p in spec_pre.avoid_parts)))
            if (asym or has_h_prior) and abs(w_pos - w_neg) >= 0.010:
                head_pos = w_pos > w_neg
                head_sel = pmaj >= (q_lo + 0.58 * span_m) if head_pos else pmaj <= (q_lo + 0.42 * span_m)
                shaft_sel = (pmaj <= (q_lo + 0.42 * span_m) if head_pos else pmaj >= (q_lo + 0.58 * span_m))
                if int(np.sum(shaft_sel)) >= 4 and int(np.sum(head_sel)) >= 3:
                    part_regions_3d = {
                        "handle": pts3_all[shaft_sel],
                        "head": pts3_all[head_sel],
                        "tip": pts3_all[head_sel],
                    }

        cur = ev.register_baseline({primary_camera: cal_obs, best_cam: cal_obs_b})
        analyzer = _ESAffordanceAnalyzer(ev, registry=self._affordance_registry)
        verdict = analyzer.query_entity_affordances(
            entity_key,
            contact_mode="auto",
            prior_label_or_spec_id=str(label).strip() or None,
            avoid_parts=tuple(str(p) for p in (avoid_parts or ())),
            part_regions_3d=part_regions_3d,
            cursor=cur,
            seed_world_xyz_m=seed_xyz,
            decision_ns=obs_ns,
            decision_clock_id="robodojo_sim_tick",
            maximum_age_ns=10_000_000,
            max_jaw_width_m=0.084,
            min_support_clearance_m=0.012,
        )
        geom = verdict.entity_geometry
        prop = verdict.best_proposal
        hollow = verdict.hollow_rim
        handle = verdict.protruding_handle
        reobs_dict = None
        if verdict.decision == "unknown" or verdict.reobservation_hint is not None:
            reobs_dict = self._build_wrist_reobservation_hint(
                obs, bbox_px, primary_camera=primary_camera, missing_evidence=verdict.missing_evidence or ("entity_3d_depth",)
            )

        # Host effector frame adaptation:
        # 1) EvidenceScene's `prop.jaw_yaw_rad` for `grasp_body`, `grasp_neck`, and `grasp_rim` is the FINGER CLOSING axis,
        #    whereas RoboDojo's `in_jaw_yaw_rad` is the PARALLEL FINGER-PAD axis (perpendicular to closing: -pi/2).
        #    For `grasp_handle`, `prop.jaw_yaw_rad` points along the handle shaft, which matches `in_jaw_yaw_rad`.
        # 2) For low-profile tabletop bodies (`height_m <= 0.10m`) with sloped collars/roofs, clamp pinch Z to the solid
        #    lower/mid body mass (`table_z + 0.32 * height_m`, >= `table_z + 0.014m`) so fingers grip solid sidewalls.
        host_in_jaw_yaw = 0.0
        adapted_grasp_xyz: list[float] = []
        adapted_table_clr = 0.0
        if prop is not None:
            raw_j_yaw = float(prop.jaw_yaw_rad)
            if prop.affordance_type in ("grasp_body", "grasp_neck", "grasp_rim"):
                host_in_jaw_yaw = wrap_angle_rad(raw_j_yaw - 0.5 * math.pi)
            else:
                host_in_jaw_yaw = wrap_angle_rad(raw_j_yaw)
            gx_p, gy_p, gz_p = (float(v) for v in prop.grasp_xyz_m)
            if geom is not None and prop.affordance_type in ("grasp_body", "grasp_handle") and float(geom.height_m) <= 0.105:
                gz_p = max(table_z + 0.014, min(gz_p, table_z + 0.34 * float(geom.height_m)))
            adapted_grasp_xyz = [round(gx_p, 4), round(gy_p, 4), round(gz_p, 4)]
            adapted_table_clr = max(0.0, gz_p - table_z)

        return {
            "status": "ok",
            "valid": verdict.decision == "ready",
            "geometry_valid": geom is not None,
            "decision": verdict.decision,
            "inlier_count": len(best_matches),
            "primary_camera": primary_camera,
            "secondary_camera": best_cam,
            "prior_consistency": verdict.prior_consistency.status,
            "spec_id": verdict.prior_consistency.spec_id or "",
            "inferred_pose_state": verdict.prior_consistency.inferred_pose_state,
            "height_m": round(float(geom.height_m), 4) if geom is not None else 0.0,
            "top_z_m": round(float(geom.top_z_m), 4) if geom is not None else 0.0,
            "minor_width_m": round(float(geom.minor_width_m), 4) if geom is not None else 0.0,
            "major_length_m": round(float(geom.major_length_m), 4) if geom is not None else 0.0,
            "principal_axis_yaw_rad": round(float(geom.principal_axis_yaw_rad), 4) if geom is not None else 0.0,
            "is_hollow": bool(hollow.is_hollow) if hollow is not None else False,
            "rim_z_m": round(float(hollow.rim_z_m), 4) if hollow is not None else (round(float(geom.top_z_m), 4) if geom is not None else 0.0),
            "has_protruding_handle": bool(handle.is_detected) if handle is not None else (part_regions_3d is not None),
            "best_affordance_type": prop.affordance_type if prop is not None else "",
            "target_part": prop.target_part if prop is not None else "",
            "grasp_xyz_m": adapted_grasp_xyz,
            "in_jaw_yaw_rad": round(host_in_jaw_yaw, 4),
            "jaw_yaw_rad": round(host_in_jaw_yaw, 4),
            "required_jaw_width_m": round(float(prop.required_jaw_width_m), 4) if prop is not None else 0.0,
            "table_clearance_m": round(adapted_table_clr, 4),
            "grasp_offset_from_center_xy_m": [round(float(v), 4) for v in prop.grasp_offset_from_center_xy_m] if prop is not None else [0.0, 0.0],
            "reason": verdict.reason,
            "reobservation_hint": reobs_dict,
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }

    def estimate_heading_axis(
        self,
        obs: Mapping[str, Any],
        bbox_px: Sequence[float],
        positive_prompts: Sequence[str],
        negative_prompts: Sequence[str],
        *,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        """Deterministic multi-cue heading resolver fusing CLIP split-crops + sub-part detections."""
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        pos_list = [str(p).strip() for p in positive_prompts if str(p).strip()]
        neg_list = [str(p).strip() for p in negative_prompts if str(p).strip()]
        if len(bbox_px) != 4 or not pos_list or not neg_list:
            return {"status": "error", "detail": "bbox_px [x0,y0,x1,y1], positive_prompts, and negative_prompts required"}

        rgb = np.asarray(obs[camera], dtype=np.uint8)
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        plane_z = float(self.kinematics.table_z_m + float(plane_z_offset_m))
        inv_h = np.linalg.inv(plane_projection(cam_pose, intrinsic, plane_z))
        robot_mask = self.robot_exclusion_mask(rgb.shape[:2], obs, cam_pose, intrinsic)
        fg_mask, _ = self._segment_foreground(rgb, bbox_px, robot_mask)
        ys, xs = np.nonzero(fg_mask)
        if len(xs) < 8:
            return {"status": "error", "detail": "Insufficient foreground pixels inside bbox_px"}
        pts_h = inv_h @ np.vstack([xs.astype(float), ys.astype(float), np.ones(len(xs))])
        xy_world = (pts_h[:2] / pts_h[2]).T
        center_xy = np.median(xy_world, axis=0)
        centered = xy_world - xy_world.mean(axis=0)
        _, eigvecs = np.linalg.eigh(np.cov(centered.T))
        major_vec = eigvecs[:, -1]
        proj_major = centered @ major_vec
        q_lo, q_hi = np.quantile(proj_major, [0.02, 0.98])
        ext_major = max(0.008, float(q_hi - q_lo))
        major_rad = float(math.atan2(float(major_vec[1]), float(major_vec[0])))

        pos_mask = proj_major >= q_lo + 0.72 * (q_hi - q_lo)
        neg_mask = proj_major <= q_lo + 0.28 * (q_hi - q_lo)
        pos_end_xy = xy_world[pos_mask].mean(axis=0) if np.any(pos_mask) else (center_xy + 0.35 * ext_major * major_vec)
        neg_end_xy = xy_world[neg_mask].mean(axis=0) if np.any(neg_mask) else (center_xy - 0.35 * ext_major * major_vec)

        parts_vote = 0.0
        clip_vote = 0.0
        matched_parts: list[dict[str, Any]] = []
        # Cue 1: Upscaled sub-part localization
        try:
            parts_res = self.detect_object_parts(
                obs,
                bbox_px,
                [*pos_list[:2], *neg_list[:2]],
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
                threshold=0.14,
            )
            pos_lc = {p.lower() for p in pos_list}
            neg_lc = {p.lower() for p in neg_list}
            for pt in parts_res.get("parts") or []:
                q_str = str(pt.get("query") or "").lower()
                c_pt = np.asarray(pt["center_xy_m"], dtype=float)
                along = float(np.dot(c_pt - center_xy, major_vec)) / ext_major
                if 0.10 < abs(along) < 0.68:
                    sc_pt = float(pt["score"])
                    if q_str in pos_lc:
                        parts_vote += 2.2 * along * sc_pt
                        matched_parts.append({"query": q_str, "polarity": "positive", "score": round(sc_pt, 3), "along": round(along, 3)})
                    elif q_str in neg_lc:
                        parts_vote -= 2.2 * along * sc_pt
                        matched_parts.append({"query": q_str, "polarity": "negative", "score": round(sc_pt, 3), "along": round(along, 3)})
        except Exception:
            pass

        # Cue 2: Rotated half-crop CLIP comparison with natural photo prompt framing
        try:
            pos_clip = [p if p.lower().startswith(("a ", "an ", "the ")) else f"close-up photo of the {p}" for p in pos_list[:2]]
            neg_clip = [p if p.lower().startswith(("a ", "an ", "the ")) else f"close-up photo of the {p}" for p in neg_list[:2]]
            split_res = self.classify_crop(
                obs,
                bbox_px,
                [*pos_clip, *neg_clip],
                split_axis_rad=major_rad,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
            )
            pos_set = set(pos_clip)
            for end_key, sign_k in (("positive_end", 1.0), ("negative_end", -1.0)):
                p_sum = sum(
                    float(s["prob"])
                    for s in (split_res.get(end_key, {}).get("scores") or [])
                    if s.get("prompt") in pos_set
                )
                clip_vote += sign_k * p_sum
        except Exception:
            pass

        vote = parts_vote + clip_vote
        sign = 1.0 if vote >= 0.0 else -1.0
        heading_rad = wrap_angle_rad(major_rad + (0.0 if sign > 0.0 else math.pi))
        front_xy = pos_end_xy if sign > 0.0 else neg_end_xy
        back_xy = neg_end_xy if sign > 0.0 else pos_end_xy
        front_px_raw = _pinhole_project(np.array([float(front_xy[0]), float(front_xy[1]), plane_z], dtype=float), cam_pose, intrinsic)
        back_px_raw = _pinhole_project(np.array([float(back_xy[0]), float(back_xy[1]), plane_z], dtype=float), cam_pose, intrinsic)
        front_px_out = [round(float(front_px_raw[0]), 1), round(float(front_px_raw[1]), 1)] if front_px_raw is not None else None
        back_px_out = [round(float(back_px_raw[0]), 1), round(float(back_px_raw[1]), 1)] if back_px_raw is not None else None
        conf = min(1.0, round(abs(vote) / 0.65, 4))
        ambig = bool(abs(vote) < 0.18 or conf < 0.30)
        return {
            "status": "ok",
            "authoritative_completion": False,
            "heading_rad": round(heading_rad, 4),
            "heading_vec": [round(math.cos(heading_rad), 4), round(math.sin(heading_rad), 4)],
            "major_axis_rad": round(major_rad, 4),
            "confidence": conf,
            "ambiguous": ambig,
            "parts_vote": round(parts_vote, 4),
            "clip_vote": round(clip_vote, 4),
            "matched_parts": matched_parts[:6],
            "front_end_xy_m": [round(float(front_xy[0]), 4), round(float(front_xy[1]), 4)],
            "back_end_xy_m": [round(float(back_xy[0]), 4), round(float(back_xy[1]), 4)],
            "front_end_px": front_px_out,
            "back_end_px": back_px_out,
            "center_xy_m": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
            "recommended_action": "inspect_with_observe_roi" if ambig else "use_heading_rad",
            "overlay_rendered": False,
        }

    def measure_pixel(
        self,
        obs: Mapping[str, Any],
        u: float,
        v: float,
        *,
        camera: str = "cam_high",
        plane_z_offset_m: float = 0.015,
    ) -> dict[str, Any]:
        """Back-project any calibrated camera pixel `(u, v)` onto horizontal plane `z = table_z_m + plane_z_offset_m`."""
        if camera not in obs:
            return {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        uf, vf = float(u), float(v)
        if not (math.isfinite(uf) and math.isfinite(vf) and 0.0 <= uf < float(w) and 0.0 <= vf < float(h)):
            return {
                "status": "error",
                "detail": f"Pixel ({uf}, {vf}) outside image bounds {w}x{h} for {camera}",
            }
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        plane_z = float(self.kinematics.table_z_m + float(plane_z_offset_m))
        origin, direction = _pixel_to_world_ray([uf, vf], cam_pose, intrinsic)
        if abs(float(direction[2])) < 1e-4:
            return {"status": "error", "detail": "Viewing ray is nearly parallel to horizontal plane"}
        t_hit = (plane_z - float(origin[2])) / float(direction[2])
        if t_hit <= 0.02:
            return {"status": "error", "detail": "Horizontal plane lies behind camera ray"}
        pt = origin + t_hit * direction
        if not np.isfinite(pt).all() or abs(float(pt[0])) > 2.5 or abs(float(pt[1])) > 2.5:
            return {"status": "error", "detail": f"Projected point out of workspace bounds: {pt.tolist()}"}
        # Height-sensitivity vector d(world_xyz)/d(plane_z) exposes oblique parallax error per meter of Z offset
        d_pt_dz = direction / float(direction[2])
        cross_cams: dict[str, dict[str, Any]] = {}
        for other_cam in CAMERAS:
            if other_cam not in obs:
                continue
            try:
                o_rgb = np.asarray(obs[other_cam], dtype=np.uint8)
                oh, ow = int(o_rgb.shape[0]), int(o_rgb.shape[1])
                op, ok = self.camera_calibration(other_cam, obs)
                ouv = _pinhole_project(pt, op, ok)
                if ouv is not None:
                    ou, ov = float(ouv[0]), float(ouv[1])
                    cross_cams[other_cam] = {
                        "uv_px": [round(ou, 1), round(ov, 1)],
                        "in_frame": bool(0.0 <= ou < ow and 0.0 <= ov < oh),
                    }
            except Exception:
                continue
        gripper_rel: dict[str, dict[str, Any]] = {}
        if "states" in obs:
            st = np.asarray(obs["states"], dtype=float)
            for side, arm_name in enumerate(ARMS):
                try:
                    root_a = self.kinematics.arm_root(arm_name, obs)
                    tel_a = self.kinematics.eef_telemetry(arm_name, st[7 * side : 7 * side + 6], root_a)
                    tip_a = np.asarray(tel_a["fingertip_xyz_m"], dtype=float)
                    diff = pt - tip_a
                    yaw_a = float(tel_a["in_jaw_yaw_rad"])
                    gripper_rel[arm_name] = {
                        "point_minus_grasp_world_m": [round(float(diff[0]), 4), round(float(diff[1]), 4), round(float(diff[2]), 4)],
                        "distance_m": round(float(np.linalg.norm(diff)), 4),
                        "jaw_midplane_normal": [round(-math.sin(yaw_a), 4), round(math.cos(yaw_a), 4), 0.0],
                    }
                except Exception:
                    continue
        return {
            "status": "ok",
            "camera": camera,
            "pixel_uv": [round(uf, 1), round(vf, 1)],
            "world_xyz_m": [round(float(pt[0]), 4), round(float(pt[1]), 4), round(plane_z, 4)],
            "projected_plane_z_m": round(plane_z, 4),
            "d_point_d_z_m": [round(float(d_pt_dz[0]), 4), round(float(d_pt_dz[1]), 4), 1.0],
            "cross_camera_projections": cross_cams,
            "gripper_relative": gripper_rel,
            "reachable_arms": list(_reachable_arms_for_xy(pt[:2])),
            "evidence_kind": "calibrated_pixel_plane_projection",
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }

    def observe_roi_overlay(
        self,
        obs: Mapping[str, Any],
        *,
        camera: str = "cam_high",
        bbox_px: Sequence[float] | None = None,
        zoom: float = 2.5,
        marks: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Render a calibrated zoomed ROI crop preserving full-frame pixel ticks + projected 3D world marks."""
        if camera not in obs:
            return None, {"status": "error", "detail": f"Camera {camera!r} not in observation"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if bbox_px is not None and len(bbox_px) == 4:
            x0 = max(0, min(w - 16, int(math.floor(float(bbox_px[0])))))
            y0 = max(0, min(h - 16, int(math.floor(float(bbox_px[1])))))
            x1 = max(x0 + 16, min(w, int(math.ceil(float(bbox_px[2])))))
            y1 = max(y0 + 16, min(h, int(math.ceil(float(bbox_px[3])))))
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        scale = max(1.0, min(4.0, float(zoom)))
        cw, ch = x1 - x0, y1 - y0
        out_w = min(960, max(128, int(round(cw * scale))))
        out_h = min(720, max(96, int(round(ch * scale))))
        eff_sx = out_w / float(cw)
        eff_sy = out_h / float(ch)
        interp = cv2.INTER_NEAREST if scale >= 3.0 else cv2.INTER_CUBIC
        crop = cv2.resize(rgb[y0:y1, x0:x1], (out_w, out_h), interpolation=interp)
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)

        # Draw full-frame pixel coordinate grid preserving original image coordinates
        step_px = 20 if max(cw, ch) <= 140 else (40 if max(cw, ch) <= 280 else 80)
        gx0 = int(math.ceil(x0 / step_px) * step_px)
        for u in range(gx0, x1, step_px):
            px = int(round((u - x0) * eff_sx))
            cv2.line(bgr, (px, 0), (px, out_h - 1), (40, 225, 255), 1, cv2.LINE_AA)
            cv2.rectangle(bgr, (px + 1, 2), (min(out_w - 1, px + 34), 16), (0, 0, 0), -1)
            cv2.putText(bgr, str(u), (px + 3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 235, 255), 1, cv2.LINE_AA)
        gy0 = int(math.ceil(y0 / step_px) * step_px)
        for v in range(gy0, y1, step_px):
            py = int(round((v - y0) * eff_sy))
            cv2.line(bgr, (0, py), (out_w - 1, py), (40, 225, 255), 1, cv2.LINE_AA)
            cv2.rectangle(bgr, (2, py + 1), (34, min(out_h - 1, py + 15)), (0, 0, 0), -1)
            cv2.putText(bgr, str(v), (4, py + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 235, 255), 1, cv2.LINE_AA)

        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        projected_marks: list[dict[str, Any]] = []
        for idx_m, mk in enumerate(marks or ()):
            label = str(mk.get("label") or f"m{idx_m + 1}")[:24]
            uv_full: list[float] | None = None
            if mk.get("world_xyz_m") is not None and len(mk["world_xyz_m"]) == 3:
                wpt = np.asarray(mk["world_xyz_m"], dtype=float)
                p_uv = _pinhole_project(wpt, cam_pose, intrinsic)
                if p_uv is not None:
                    uv_full = [float(p_uv[0]), float(p_uv[1])]
            elif mk.get("uv_px") is not None and len(mk["uv_px"]) == 2:
                uv_full = [float(mk["uv_px"][0]), float(mk["uv_px"][1])]
            in_crop = False
            if uv_full is not None:
                in_crop = x0 <= uv_full[0] <= x1 and y0 <= uv_full[1] <= y1
                if in_crop:
                    mx = int(round((uv_full[0] - x0) * eff_sx))
                    my = int(round((uv_full[1] - y0) * eff_sy))
                    cv2.circle(bgr, (mx, my), 6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.circle(bgr, (mx, my), 5, (0, 255, 80), 2, cv2.LINE_AA)
                    cv2.line(bgr, (mx - 9, my), (mx + 9, my), (0, 255, 80), 1, cv2.LINE_AA)
                    cv2.line(bgr, (mx, my - 9), (mx, my + 9), (0, 255, 80), 1, cv2.LINE_AA)
                    txt = f"{label} ({uv_full[0]:.0f},{uv_full[1]:.0f})"
                    cv2.rectangle(bgr, (mx + 8, max(0, my - 14)), (min(out_w - 1, mx + 12 + 7 * len(txt)), my + 2), (0, 0, 0), -1)
                    cv2.putText(bgr, txt, (mx + 10, max(12, my - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 100), 1, cv2.LINE_AA)
            projected_marks.append(
                {
                    "label": label,
                    "uv_px": [round(uv_full[0], 1), round(uv_full[1], 1)] if uv_full is not None else None,
                    "in_crop": in_crop,
                }
            )
        cv2.rectangle(bgr, (0, out_h - 18), (min(out_w, 340), out_h), (0, 0, 0), -1)
        cv2.putText(
            bgr,
            f"ROI {camera} [{x0},{y0},{x1},{y1}] x{scale:.1f}",
            (4, out_h - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ok_enc, buf = cv2.imencode(".png", bgr)
        if not ok_enc:
            return None, {"status": "error", "detail": "Failed to encode ROI PNG"}
        return bytes(buf.tobytes()), {
            "status": "ok",
            "camera": camera,
            "crop_bbox_px": [x0, y0, x1, y1],
            "zoom": round(scale, 2),
            "output_size_px": [out_w, out_h],
            "projected_marks": projected_marks,
            "overlay_resource_uri": "sira://overlays/latest",
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }

    def collect_stereo_points_for_bboxes(
        self,
        obs: Mapping[str, Any],
        bboxes_px: Sequence[Sequence[float]],
        *,
        primary_camera: str = "cam_high",
        max_bboxes: int = 8,
        max_skew_m: float = 0.020,
        z_min_m: float | None = None,
        z_max_m: float | None = None,
        grad_thresh: float = 9.0,
        zncc_thresh: float = 0.68,
        max_keypoints_per_bbox: int = 40,
    ) -> np.ndarray:
        """Collect verified multi-view stereo 3D inlier points for foreground bboxes overlapping secondary cameras."""
        if primary_camera not in obs or not bboxes_px:
            return np.zeros((0, 3), dtype=np.float64)
        sec_cams = [c for c in CAMERAS if c != primary_camera and c in obs]
        if not sec_cams:
            return np.zeros((0, 3), dtype=np.float64)
        rgb_a = np.asarray(obs[primary_camera], dtype=np.uint8)
        ha, wa = rgb_a.shape[:2]
        pose_a, K_a = self.camera_calibration(primary_camera, obs)
        rob_a = self.robot_exclusion_mask((ha, wa), obs, pose_a, K_a)
        gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
        grad_x = cv2.Sobel(gray_a, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_a, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(grad_x, grad_y)
        oa = pose_a[:3, 3].copy()

        # Precompute secondary camera calibrations
        sec_info = []
        for cam_b in sec_cams:
            rgb_b = np.asarray(obs[cam_b], dtype=np.uint8)
            hb, wb = rgb_b.shape[:2]
            pose_b, K_b = self.camera_calibration(cam_b, obs)
            rob_b = self.robot_exclusion_mask((hb, wb), obs, pose_b, K_b)
            sec_info.append((cam_b, rgb_b, hb, wb, pose_b, K_b, rob_b))

        table_z = float(self.kinematics.table_z_m)
        z_lo = table_z + 0.004 if z_min_m is None else max(table_z + 0.002, float(z_min_m))
        z_hi = table_z + 0.24 if z_max_m is None else max(z_lo + 0.04, float(z_max_m))
        z_grid = np.linspace(z_lo, z_hi, 34)
        nz = len(z_grid)
        patch_d = 0.011
        g_off = np.linspace(-patch_d, patch_d, 5)
        ox, oy = np.meshgrid(g_off, g_off)
        offs_xy = np.stack([ox.ravel(), oy.ravel()], axis=1)
        npatch = len(offs_xy)
        img_a_f = rgb_a.astype(np.float32)

        def _proj_batch(pts3: np.ndarray, c2w: np.ndarray, K_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            w2c = USD_TO_CV @ np.linalg.inv(c2w)
            p_cv = (pts3 @ w2c[:3, :3].T) + w2c[:3, 3]
            z_cv = p_cv[:, 2]
            z_safe = np.where(z_cv > 0.02, z_cv, 1.0)
            u_p = (K_mat[0, 0] * p_cv[:, 0] / z_safe) + K_mat[0, 2]
            v_p = (K_mat[1, 1] * p_cv[:, 1] / z_safe) + K_mat[1, 2]
            return u_p.astype(np.float32), v_p.astype(np.float32), z_cv > 0.02

        all_pts: list[np.ndarray] = []
        for bbox in list(bboxes_px)[: int(max_bboxes)]:
            if len(bbox) != 4:
                continue
            x0 = max(4, min(wa - 6, int(math.floor(float(bbox[0])))))
            y0 = max(4, min(ha - 6, int(math.floor(float(bbox[1])))))
            x1 = max(x0 + 4, min(wa - 4, int(math.ceil(float(bbox[2])))))
            y1 = max(y0 + 4, min(ha - 4, int(math.ceil(float(bbox[3])))))
            # Quick check: does bbox center at tabletop+3cm project into ANY secondary camera?
            _, d_mid = _pixel_to_world_ray([0.5 * (x0 + x1), 0.5 * (y0 + y1)], pose_a, K_a)
            if abs(float(d_mid[2])) < 1e-4:
                continue
            p_mid = oa + ((table_z + 0.03 - float(oa[2])) / float(d_mid[2])) * d_mid
            overlapping = []
            for s_rec in sec_info:
                uv_m = _pinhole_project(p_mid, s_rec[4], s_rec[5])
                if uv_m is not None and -40.0 <= uv_m[0] <= s_rec[3] + 40.0 and -40.0 <= uv_m[1] <= s_rec[2] + 40.0:
                    overlapping.append(s_rec)
            if not overlapping:
                continue

            xs = np.linspace(x0 + 2, x1 - 2, max(4, min(12, (x1 - x0) // 5)))
            ys = np.linspace(y0 + 2, y1 - 2, max(4, min(12, (y1 - y0) // 5)))
            gx, gy = np.meshgrid(xs, ys)
            cand_uv = np.stack([gx.ravel(), gy.ravel()], axis=1)
            keep = []
            for u_f, v_f in cand_uv:
                ui, vi = int(round(u_f)), int(round(v_f))
                if rob_a[vi, ui]:
                    continue
                if float(grad_mag[vi, ui]) >= float(grad_thresh):
                    keep.append((u_f, v_f))
            if len(keep) < 4:
                continue
            kp_arr = np.asarray(keep[: max(4, int(max_keypoints_per_bbox))], dtype=np.float64)
            da_arr = np.asarray([_pixel_to_world_ray(uv, pose_a, K_a)[1] for uv in kp_arr], dtype=np.float64)
            valid_r = np.abs(da_arr[:, 2]) > 1e-4
            kp_arr = kp_arr[valid_r]
            da_arr = da_arr[valid_r]
            m_cnt = len(da_arr)
            if m_cnt < 4:
                continue

            t_mat = (z_grid[None, :] - oa[2]) / da_arr[:, 2:3]
            centers_w = oa[None, None, :] + t_mat[:, :, None] * da_arr[:, None, :]
            pts_w = np.empty((m_cnt, nz, npatch, 3), dtype=np.float64)
            pts_w[..., 0] = centers_w[:, :, None, 0] + offs_xy[None, None, :, 0]
            pts_w[..., 1] = centers_w[:, :, None, 1] + offs_xy[None, None, :, 1]
            pts_w[..., 2] = centers_w[:, :, None, 2]
            flat_pts = pts_w.reshape(-1, 3)

            ua_all, va_all, zok_a = _proj_batch(flat_pts, pose_a, K_a)
            samp_a = cv2.remap(
                img_a_f,
                ua_all.reshape(m_cnt * nz, npatch),
                va_all.reshape(m_cnt * nz, npatch),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(m_cnt, nz, npatch * 3)
            zm_a = samp_a - samp_a.mean(axis=2, keepdims=True)
            std_a = np.sqrt(np.mean(zm_a * zm_a, axis=2))
            norm_a = np.linalg.norm(zm_a, axis=2, keepdims=True)

            for _, rgb_b, hb, wb, pose_b, K_b, rob_b in overlapping:
                img_b_f = rgb_b.astype(np.float32)

                def _zncc_for(flat_p: np.ndarray, cached_a_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None) -> np.ndarray:
                    if cached_a_tuple is None:
                        ua_l, va_l, zok_al = _proj_batch(flat_p, pose_a, K_a)
                        sa = cv2.remap(
                            img_a_f,
                            ua_l.reshape(m_cnt * nz, npatch),
                            va_l.reshape(m_cnt * nz, npatch),
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        ).reshape(m_cnt, nz, npatch * 3)
                        zma = sa - sa.mean(axis=2, keepdims=True)
                        stda = np.sqrt(np.mean(zma * zma, axis=2))
                        nrma = np.linalg.norm(zma, axis=2, keepdims=True)
                    else:
                        zok_al, zma, stda, nrma = cached_a_tuple
                    ub_l, vb_l, zok_bl = _proj_batch(flat_p, pose_b, K_b)
                    in_bl = (
                        zok_al
                        & zok_bl
                        & (ub_l >= 4.0)
                        & (ub_l <= wb - 5.0)
                        & (vb_l >= 4.0)
                        & (vb_l <= hb - 5.0)
                    )
                    ui_bl = np.clip(np.rint(ub_l).astype(int), 0, wb - 1)
                    vi_bl = np.clip(np.rint(vb_l).astype(int), 0, hb - 1)
                    in_bl &= ~rob_b[vi_bl, ui_bl]
                    p_val = in_bl.reshape(m_cnt, nz, npatch).all(axis=2) & (stda >= 4.2)
                    if not np.any(p_val):
                        return np.full((m_cnt, nz), -1.0, dtype=np.float32)
                    sb = cv2.remap(
                        img_b_f,
                        ub_l.reshape(m_cnt * nz, npatch),
                        vb_l.reshape(m_cnt * nz, npatch),
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    ).reshape(m_cnt, nz, npatch * 3)
                    zmb = sb - sb.mean(axis=2, keepdims=True)
                    nrmb = np.linalg.norm(zmb, axis=2, keepdims=True)
                    return np.where(p_val, np.sum(zma * zmb, axis=2) / np.maximum(1e-6, (nrma * nrmb)[..., 0]), -1.0)

                zncc_h = _zncc_for(flat_pts, (zok_a, zm_a, std_a, norm_a))
                cam_mid_xy = 0.5 * (oa[:2] + pose_b[:2, 3])
                c_mid_xy = np.median(centers_w[:, nz // 2, :2], axis=0)
                n_xy = cam_mid_xy - c_mid_xy
                n_norm = float(np.linalg.norm(n_xy))
                u_vert = np.array([-n_xy[1] / n_norm, n_xy[0] / n_norm], dtype=np.float64) if n_norm > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
                pts_v = np.empty((m_cnt, nz, npatch, 3), dtype=np.float64)
                pts_v[..., 0] = centers_w[:, :, None, 0] + offs_xy[None, None, :, 0] * u_vert[0]
                pts_v[..., 1] = centers_w[:, :, None, 1] + offs_xy[None, None, :, 0] * u_vert[1]
                pts_v[..., 2] = centers_w[:, :, None, 2] + offs_xy[None, None, :, 1]
                zncc = np.maximum(zncc_h, _zncc_for(pts_v.reshape(-1, 3), None))
                if not np.any(zncc >= float(zncc_thresh)):
                    continue
                for i_m in range(m_cnt):
                    row_z = zncc[i_m]
                    k_best = int(np.argmax(row_z))
                    peak = float(row_z[k_best])
                    if peak < float(zncc_thresh):
                        continue
                    far_m = np.abs(z_grid - z_grid[k_best]) >= 0.024
                    second_p = float(np.max(row_z[far_m])) if np.any(far_m) else -1.0
                    if second_p > -0.5 and (peak - second_p) < 0.04:
                        continue
                    c_pt = centers_w[i_m, k_best]
                    uv_b_ctr = _pinhole_project(c_pt, pose_b, K_b)
                    if uv_b_ctr is None:
                        continue
                    ob, db = _pixel_to_world_ray(uv_b_ctr, pose_b, K_b)
                    tri = triangulate_two_rays_3d(oa, da_arr[i_m], ob, db, max_skew_m=float(max_skew_m))
                    if tri.get("valid") and tri.get("xyz_m") is not None:
                        pt3 = np.asarray(tri["xyz_m"], dtype=np.float64)
                        if z_lo - 0.002 <= float(pt3[2]) <= max(table_z + 0.30, z_hi + 0.06):
                            all_pts.append(pt3)
        if not all_pts:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(all_pts, dtype=np.float64)

    def collect_cavity_stereo_points(
        self,
        obs: Mapping[str, Any],
        *,
        bounds_xy_m: Sequence[float] | None = None,
        floor_z_m: float | None = None,
        rim_z_m: float | None = None,
        bbox_px: Sequence[float] | None = None,
        focus_arm: str | None = None,
        max_skew_m: float = 0.022,
    ) -> np.ndarray:
        """Triangulate verified multi-view stereo 3D points inside a registered receptacle cavity (zero fabrication)."""
        table_z = float(self.kinematics.table_z_m)
        fz = table_z if floor_z_m is None else float(floor_z_m)
        rz = max(fz + 0.08, table_z + 0.14) if rim_z_m is None else max(fz + 0.03, float(rim_z_m))
        bxy = [float(v) for v in bounds_xy_m] if bounds_xy_m is not None and len(bounds_xy_m) == 4 else None

        corners_3d: list[np.ndarray] = []
        if bxy is not None:
            x0, x1, y0, y1 = bxy
            for cx in (x0, x1):
                for cy in (y0, y1):
                    for cz in (fz, rz):
                        corners_3d.append(np.array([cx, cy, cz], dtype=np.float64))

        def _proj_bbox_in_cam(cam_name: str) -> list[float] | None:
            if cam_name not in obs:
                return None
            rgb = np.asarray(obs[cam_name], dtype=np.uint8)
            h, w = rgb.shape[:2]
            pose_c, K_c = self.camera_calibration(cam_name, obs)
            uvs: list[tuple[float, float]] = []
            for c3 in corners_3d:
                uv = _pinhole_project(c3, pose_c, K_c)
                if uv is not None:
                    uvs.append((float(uv[0]), float(uv[1])))
            if len(uvs) < 2:
                return None
            u0 = max(4.0, min(w - 6.0, min(p[0] for p in uvs) - 6.0))
            v0 = max(4.0, min(h - 6.0, min(p[1] for p in uvs) - 6.0))
            u1 = max(u0 + 6.0, min(w - 4.0, max(p[0] for p in uvs) + 6.0))
            v1 = max(v0 + 6.0, min(h - 4.0, max(p[1] for p in uvs) + 6.0))
            if (u1 - u0) < 10.0 or (v1 - v0) < 10.0:
                return None
            return [u0, v0, u1, v1]

        chunks: list[np.ndarray] = []
        cam_order: list[str] = ["cam_high"]
        if focus_arm in ARMS:
            cam_order.append(f"cam_{focus_arm}_wrist")
        for c_w in ("cam_left_wrist", "cam_right_wrist"):
            if c_w not in cam_order:
                cam_order.append(c_w)

        for cam_name in cam_order:
            if cam_name not in obs:
                continue
            bx = list(map(float, bbox_px)) if (cam_name == "cam_high" and bbox_px is not None and len(bbox_px) == 4) else None
            proj_bx = _proj_bbox_in_cam(cam_name)
            if bx is not None and proj_bx is not None:
                bx = [
                    min(bx[0], proj_bx[0]),
                    min(bx[1], proj_bx[1]),
                    max(bx[2], proj_bx[2]),
                    max(bx[3], proj_bx[3]),
                ]
            elif bx is None:
                bx = proj_bx
            if bx is None:
                continue
            pts_c = self.collect_stereo_points_for_bboxes(
                obs,
                [bx],
                primary_camera=cam_name,
                max_bboxes=1,
                max_skew_m=float(max_skew_m),
                z_min_m=fz + 0.003,
                z_max_m=max(rz + 0.10, fz + 0.26),
                grad_thresh=6.0,
                zncc_thresh=0.64,
                max_keypoints_per_bbox=64,
            )
            if len(pts_c) > 0:
                chunks.append(pts_c)

        if not chunks:
            return np.zeros((0, 3), dtype=np.float64)
        merged = np.vstack(chunks)
        if bxy is not None:
            x0, x1, y0, y1 = bxy
            pad = 0.04
            keep = (
                (merged[:, 0] >= x0 - pad)
                & (merged[:, 0] <= x1 + pad)
                & (merged[:, 1] >= y0 - pad)
                & (merged[:, 1] <= y1 + pad)
                & (merged[:, 2] >= fz + 0.002)
                & (merged[:, 2] <= max(rz + 0.14, fz + 0.30))
            )
            merged = merged[keep]
        return merged[:320]

    def render_motion_preview_overlay(
        self,
        obs: Mapping[str, Any],
        *,
        arm: str,
        path_xyz_m: Sequence[Sequence[float]],
        target_yaw_rad: float,
        camera: str = "cam_high",
        obstacle_boxes_xyz: Sequence[Sequence[float]] = (),
        jaw_axis_world: Sequence[float] | None = None,
        open_width_m: float = 0.088,
        blocking_xyz_m: Sequence[float] | None = None,
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Project planned 3D fingertip trajectory + true 3D jaw-opening crossbar + ES4 blocking hit onto camera."""
        if camera not in obs or not path_xyz_m:
            return None, {"rendered": False}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        path_color = (255, 160, 40) if arm == "left" else (40, 150, 255)  # BGR: blue=left, orange=right

        # True 3D jaw-opening crossbar along FK jaw axis (defaults to +-44mm open span perpendicular to in_jaw_yaw_rad)
        end_xyz = np.asarray(path_xyz_m[-1], dtype=float)
        if jaw_axis_world is not None and len(jaw_axis_world) == 3:
            j_dir = np.asarray(jaw_axis_world, dtype=float)
            jn = float(np.linalg.norm(j_dir))
            j_dir = j_dir / jn if jn > 1e-6 else np.array([-math.sin(float(target_yaw_rad)), math.cos(float(target_yaw_rad)), 0.0], dtype=float)
        else:
            j_dir = np.array([-math.sin(float(target_yaw_rad)), math.cos(float(target_yaw_rad)), 0.0], dtype=float)
        half_w = max(0.005, 0.5 * float(open_width_m))
        jl_xyz = (end_xyz - half_w * j_dir).tolist()
        jr_xyz = (end_xyz + half_w * j_dir).tolist()

        # Prefer EvidenceScene 3.6.0 pure-geometric `project_active_entities` (Perception Plane authority)
        projection_owner = "calibrated_pinhole_fallback"
        es_uv_map: dict[str, tuple[float, float]] = {}
        if _ESSpatialRelationEvaluator is not None and _ESCalibratedCameraObservation is not None and hasattr(
            _ESSpatialRelationEvaluator, "project_active_entities"
        ):
            try:
                q_xyzw = Rotation.from_matrix(np.asarray(cam_pose[:3, :3], dtype=float)).as_quat()
                q_wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
                pos_m = (float(cam_pose[0, 3]), float(cam_pose[1, 3]), float(cam_pose[2, 3]))
                rmask = self.robot_exclusion_mask((h, w), obs, cam_pose, intrinsic)
                cam_obs = _ESCalibratedCameraObservation(
                    camera_id=camera,
                    observation_id=f"preview-{arm}-{len(path_xyz_m)}",
                    rgb=rgb,
                    depth_m=np.zeros((h, w), dtype=np.float32),
                    intrinsics_matrix=np.asarray(intrinsic, dtype=np.float64),
                    camera_position_m=pos_m,
                    camera_quaternion_wxyz=q_wxyz,
                    sensor_clock_id="robodojo_sim",
                    observation_ns=None,
                    camera_convention="opengl",
                    exclude_mask=np.asarray(rmask, dtype=bool),
                )
                q_pts: dict[str, list[float]] = {f"p{i}": [float(v) for v in xyz] for i, xyz in enumerate(path_xyz_m)}
                q_pts["jaw_l"] = [float(v) for v in jl_xyz]
                q_pts["jaw_r"] = [float(v) for v in jr_xyz]
                proj = _ESSpatialRelationEvaluator("robodojo_dual_arx_x5").project_active_entities(
                    cam_obs,
                    include_affordances=False,
                    query_points_xyz_m=q_pts,
                )
                for pt2d in proj.query_points:
                    if pt2d.pixel_uv is not None and len(pt2d.pixel_uv) == 2:
                        es_uv_map[str(pt2d.point_id)] = (float(pt2d.pixel_uv[0]), float(pt2d.pixel_uv[1]))
                if es_uv_map:
                    projection_owner = "evidencescene_3.6"
            except Exception:
                es_uv_map = {}

        def _proj(key: str, xyz_val: Sequence[float]) -> np.ndarray | None:
            if key in es_uv_map:
                return np.array(es_uv_map[key], dtype=float)
            return _pinhole_project(np.asarray(xyz_val, dtype=float), cam_pose, intrinsic)

        uv_pts: list[tuple[int, int]] = []
        for idx_p, xyz in enumerate(path_xyz_m):
            uv = _proj(f"p{idx_p}", xyz)
            if uv is not None and -100 <= uv[0] <= w + 100 and -100 <= uv[1] <= h + 100:
                uv_pts.append((int(round(float(uv[0]))), int(round(float(uv[1])))))
        for p0, p1 in zip(uv_pts[:-1], uv_pts[1:]):
            cv2.line(bgr, p0, p1, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.line(bgr, p0, p1, path_color, 2, cv2.LINE_AA)
        for tag, idx in (("START", 0), ("MID", len(uv_pts) // 2), ("END", len(uv_pts) - 1)):
            if 0 <= idx < len(uv_pts):
                pt = uv_pts[idx]
                cv2.circle(bgr, pt, 5, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(bgr, pt, 3, (0, 255, 255) if tag == "END" else path_color, -1, cv2.LINE_AA)
                cv2.putText(bgr, tag, (pt[0] + 6, max(12, pt[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

        uv_jl = _proj("jaw_l", jl_xyz)
        uv_jr = _proj("jaw_r", jr_xyz)
        end_uv = _proj(f"p{len(path_xyz_m) - 1}", end_xyz)
        if uv_jl is not None and uv_jr is not None:
            p_jl = (int(round(float(uv_jl[0]))), int(round(float(uv_jl[1]))))
            p_jr = (int(round(float(uv_jr[0]))), int(round(float(uv_jr[1]))))
            cv2.line(bgr, p_jl, p_jr, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.line(bgr, p_jl, p_jr, (40, 255, 60), 3, cv2.LINE_AA)
            cv2.circle(bgr, p_jl, 4, (40, 255, 60), -1, cv2.LINE_AA)
            cv2.circle(bgr, p_jr, 4, (40, 255, 60), -1, cv2.LINE_AA)

        # Project optional obstacle AABB top rectangles in red
        for box in obstacle_boxes_xyz or ():
            if len(box) != 6:
                continue
            x0, y0, _, x1, y1, z1 = [float(v) for v in box]
            corners = [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
            c_uvs = []
            for c in corners:
                cu = _pinhole_project(np.asarray(c, dtype=float), cam_pose, intrinsic)
                if cu is not None:
                    c_uvs.append((int(round(float(cu[0]))), int(round(float(cu[1])))))
            if len(c_uvs) == 4:
                for i in range(4):
                    cv2.line(bgr, c_uvs[i], c_uvs[(i + 1) % 4], (40, 40, 255), 2, cv2.LINE_AA)

        if blocking_xyz_m is not None and len(blocking_xyz_m) == 3:
            b_uv = _pinhole_project(np.asarray(blocking_xyz_m, dtype=float), cam_pose, intrinsic)
            if b_uv is not None:
                bx_i, by_i = int(round(float(b_uv[0]))), int(round(float(b_uv[1])))
                cv2.line(bgr, (bx_i - 7, by_i - 7), (bx_i + 7, by_i + 7), (30, 30, 255), 3, cv2.LINE_AA)
                cv2.line(bgr, (bx_i - 7, by_i + 7), (bx_i + 7, by_i - 7), (30, 30, 255), 3, cv2.LINE_AA)
                cv2.putText(bgr, "BLOCKED", (bx_i + 8, max(14, by_i - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 255), 1, cv2.LINE_AA)

        cv2.rectangle(bgr, (0, h - 20), (w, h), (0, 0, 0), -1)
        cv2.putText(
            bgr,
            f"PREVIEW {arm} ({len(path_xyz_m)} pts) | green bar = +-{int(round(half_w * 1000.0))}mm jaw span",
            (6, h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ok_enc, buf = cv2.imencode(".png", bgr)
        if not ok_enc:
            return None, {"rendered": False}
        return bytes(buf.tobytes()), {
            "rendered": True,
            "camera": camera,
            "projection_owner": projection_owner,
            "end_uv_px": [round(float(end_uv[0]), 1), round(float(end_uv[1]), 1)] if end_uv is not None else None,
            "overlay_resource_uri": "sira://overlays/latest",
        }

    def refine_grasp_with_wrist_cam(
        self,
        obs: Mapping[str, Any],
        *,
        arm: str,
        nominal_xy_m: Sequence[float],
        nominal_z_m: float,
        nominal_yaw_rad: float,
        head_uv_px: Sequence[float] | None = None,
        target_query: str | None = None,
    ) -> dict[str, Any]:
        """Close-range wrist-camera contour/mask visual alignment + optional head/wrist stereo Z triangulation."""
        wrist_cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
        if wrist_cam not in obs:
            return {"refined": False, "reason": "wrist_cam_unavailable"}
        rgb = np.asarray(obs[wrist_cam], dtype=np.uint8)
        h, w = rgb.shape[:2]
        cam_pose, intrinsic = self.camera_calibration(wrist_cam, obs)
        nom_pt = np.array([float(nominal_xy_m[0]), float(nominal_xy_m[1]), float(nominal_z_m)], dtype=float)
        uv0 = _pinhole_project(nom_pt, cam_pose, intrinsic)
        if uv0 is None:
            return {"refined": False, "reason": "nominal_outside_wrist_frustum"}
        u0, v0 = float(uv0[0]), float(uv0[1])
        if not (48.0 <= u0 <= w - 48.0 and 40.0 <= v0 <= h - 40.0):
            return {"refined": False, "reason": "nominal_near_wrist_border"}

        robot_mask = self.robot_exclusion_mask((h, w), obs, cam_pose, intrinsic)
        jaw_border_mask = np.zeros((h, w), dtype=bool)
        seg_roi_bounds = (0, 0, w, h)
        roi_r = 110
        bx = [max(4.0, u0 - roi_r), max(4.0, v0 - roi_r), min(w - 4.0, u0 + roi_r), min(h - 4.0, v0 + roi_r)]

        fg_mask: np.ndarray | None = None
        seg_method = ""
        if target_query and str(target_query).strip() and (self._detector is not None or self._sam3_url is not None):
            try:
                det_fn = self._ensure_detector()
                w_dets = det_fn(Image.fromarray(rgb), [str(target_query).strip()], 0.20)
                best_mask: np.ndarray | None = None
                best_mdist = 1e9
                for d_item in w_dets:
                    dm = d_item.get("mask")
                    if dm is None:
                        continue
                    dm_arr = np.asarray(dm, dtype=bool)
                    if dm_arr.shape != (h, w):
                        continue
                    clean_m = dm_arr & (~robot_mask)
                    if int(np.count_nonzero(clean_m)) < 40:
                        continue
                    mys, mxs = np.nonzero(clean_m)
                    md = float(np.min(np.hypot(mxs - u0, mys - v0)))
                    if md < best_mdist and md <= 75.0:
                        best_mdist = md
                        best_mask = clean_m
                if best_mask is not None:
                    fg_mask = best_mask
                    seg_method = "sam3_wrist_mask"
            except Exception:
                fg_mask = None

        # Table-appearance-anchored wide-ROI wrist segmentation: avoids GrabCut fg/bg inversion when a wide slab
        # fills >50% of the close-range wrist ROI (general for any table/object color via cam_high tabletop inliers).
        if fg_mask is None and "cam_high" in obs:
            try:
                hi_rgb = np.asarray(obs["cam_high"], dtype=np.uint8)
                hi_h, hi_w = hi_rgb.shape[:2]
                hi_pose, hi_K = self.camera_calibration("cam_high", obs)
                hi_rob = self.robot_exclusion_mask((hi_h, hi_w), obs, hi_pose, hi_K)
                hi_lab = cv2.cvtColor(hi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                tbl_roi = np.zeros((hi_h, hi_w), dtype=bool)
                tbl_roi[int(0.22 * hi_h) : int(0.82 * hi_h), int(0.14 * hi_w) : int(0.86 * hi_w)] = True
                tbl_roi &= ~hi_rob
                pts = hi_lab[tbl_roi]
                if len(pts) >= 200:
                    med0 = np.median(pts, axis=0)
                    d0 = np.linalg.norm(pts - med0[None, :], axis=1)
                    inliers = pts[d0 <= np.percentile(d0, 70.0)]
                    tbl_med = np.median(inliers, axis=0)
                    tbl_mad = 1.4826 * np.median(np.abs(inliers - tbl_med[None, :]), axis=0)
                    tbl_scale = np.clip(tbl_mad, [10.0, 3.8, 3.8], [18.0, 8.0, 8.0]).astype(np.float32)
                    lw_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                    z_l = np.abs(lw_lab[..., 0] - tbl_med[0]) / float(tbl_scale[0])
                    z_ab = np.hypot(
                        (lw_lab[..., 1] - tbl_med[1]) / float(tbl_scale[1]),
                        (lw_lab[..., 2] - tbl_med[2]) / float(tbl_scale[2]),
                    )
                    z_dist = np.hypot(z_ab, 0.90 * z_l)
                    # Mask dark unmodeled gripper-jaw silhouettes touching the bottom edge without rejecting dark objects
                    dark_raw = (lw_lab[..., 0] < 55.0) & (
                        np.hypot(lw_lab[..., 1] - 128.0, lw_lab[..., 2] - 128.0) < 18.0
                    )
                    jaw_border_mask = np.zeros((h, w), dtype=bool)
                    dn_c, dlbls, _, _ = cv2.connectedComponentsWithStats(dark_raw.astype(np.uint8))
                    for d_i in range(1, dn_c):
                        dm_c = dlbls == d_i
                        if bool(np.any(dm_c[h - 8 :, :])):
                            jaw_border_mask |= dm_c
                    wide_r = 185
                    wy0, wy1 = max(4, int(v0 - wide_r)), min(h - 4, int(v0 + wide_r))
                    wx0, wx1 = max(4, int(u0 - wide_r)), min(w - 4, int(u0 + wide_r))
                    wide_roi = np.zeros((h, w), dtype=bool)
                    wide_roi[wy0:wy1, wx0:wx1] = True
                    cand_tbl = wide_roi & (~robot_mask) & (~jaw_border_mask) & (z_dist >= 3.2)
                    cand_px = int(np.count_nonzero(cand_tbl))
                    wide_area = max(1.0, float((wx1 - wx0) * (wy1 - wy0)))
                    if 60 <= cand_px <= 0.86 * wide_area:
                        fg_mask = cand_tbl
                        seg_method = "table_lab_wrist"
                        seg_roi_bounds = (wx0, wy0, wx1, wy1)
            except Exception:
                fg_mask = None

        if fg_mask is None:
            fg_mask, seg_method = self._segment_foreground(rgb, bx, robot_mask)
            seg_roi_bounds = (int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3]))
            fg_px = int(np.count_nonzero(fg_mask))
            roi_area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
            if seg_method == "bbox_projection_fallback" or fg_px < 50 or fg_px > 0.84 * roi_area:
                return {"refined": False, "reason": "no_isolated_wrist_foreground"}

        # Keep the connected component containing or nearest (pixel-to-component distance) to nominal pixel (u0, v0)
        n_c, lbls, stats, _ = cv2.connectedComponentsWithStats(fg_mask.astype(np.uint8))
        best_l = None
        best_d = 1e9
        for l_i in range(1, n_c):
            if stats[l_i, cv2.CC_STAT_AREA] < 40:
                continue
            ys_c, xs_c = np.nonzero(lbls == l_i)
            d_px = float(np.min(np.hypot(xs_c - u0, ys_c - v0)))
            if d_px < best_d and d_px <= 68.0:
                best_d = d_px
                best_l = l_i
        if best_l is None:
            return {"refined": False, "reason": "no_component_near_nominal"}

        comp_mask = lbls == best_l
        ys, xs = np.nonzero(comp_mask)
        uw_med, vw_med = float(np.median(xs)), float(np.median(ys))

        refined_z = float(nominal_z_m)
        proj_z = float(nominal_z_m)
        surface_z_m: float | None = None
        stereo_ok = False
        if head_uv_px is not None and "cam_high" in obs:
            head_pose, head_K = self.camera_calibration("cam_high", obs)
            oa, da = _pixel_to_world_ray(head_uv_px, head_pose, head_K)
            ob, db = _pixel_to_world_ray([uw_med, vw_med], cam_pose, intrinsic)
            tri = triangulate_two_rays_3d(oa, da, ob, db, max_skew_m=0.032)
            if tri.get("valid"):
                z_surf = float(tri["xyz_m"][2])
                if self.kinematics.table_z_m + 0.004 <= z_surf <= self.kinematics.table_z_m + 0.24:
                    # Backproject visible top-surface wrist pixels onto triangulated surface height `z_surf`
                    # rather than pinch depth `nominal_z_m` to remove oblique wrist-camera height parallax (~9-10mm).
                    proj_z = z_surf
                    surface_z_m = z_surf
                    stereo_ok = True
                # Pinch slightly below top surface for stable pad contact while staying safely above table
                cand_z = max(self.kinematics.table_z_m + 0.006, min(self.kinematics.table_z_m + 0.050, z_surf - 0.005))
                if abs(cand_z - refined_z) <= 0.025:
                    refined_z = cand_z
                    stereo_ok = True

        inv_h = np.linalg.inv(plane_projection(cam_pose, intrinsic, proj_z))
        pts_h = inv_h @ np.vstack([xs.astype(float), ys.astype(float), np.ones(len(xs))])
        xy_w = (pts_h[:2] / pts_h[2]).T
        mean_xy = xy_w.mean(axis=0)
        centered = xy_w - mean_xy
        _, eigvecs = np.linalg.eigh(np.cov(centered.T))
        maj_vec = eigvecs[:, -1]
        min_vec = np.array([-maj_vec[1], maj_vec[0]], dtype=float)
        p_maj = centered @ maj_vec
        p_min = centered @ min_vec
        q_lo, q_hi = np.quantile(p_maj, [0.02, 0.98])
        major_span_m = float(q_hi - q_lo)
        maj_rad = float(math.atan2(float(maj_vec[1]), float(maj_vec[0])))

        # Elongated slab/board cross-section centering: when an object extends longitudinally across the wrist ROI,
        # compute the exact midpoint between its two parallel side edges across the jaw-closing axis — ONLY when
        # neither jaw-axis edge is clipped by the image boundary or occluded by the gripper/robot silhouette.
        nom_xy_arr = np.asarray(nominal_xy_m, dtype=float)
        nom_long = np.array([math.cos(float(nominal_yaw_rad)), math.sin(float(nominal_yaw_rad))], dtype=float)
        nom_jaw = np.array([-math.sin(float(nominal_yaw_rad)), math.cos(float(nominal_yaw_rad))], dtype=float)
        rel_nom = xy_w - nom_xy_arr
        s_long = rel_nom @ nom_long
        s_jaw = rel_nom @ nom_jaw
        long_span_m = float(np.quantile(s_long, 0.96) - np.quantile(s_long, 0.04)) if len(xy_w) >= 40 else 0.0
        strip_mask = np.abs(s_long) <= 0.045
        slab_centered = False
        clipped_jaw_edge = False
        if long_span_m >= 0.085 and int(np.count_nonzero(strip_mask)) >= 30:
            sj_strip = s_jaw[strip_mask]
            xs_strip = xs[strip_mask]
            ys_strip = ys[strip_mask]
            j_lo, j_hi = float(np.quantile(sj_strip, 0.02)), float(np.quantile(sj_strip, 0.98))
            perp_span_m = j_hi - j_lo
            occl_dil = cv2.dilate((robot_mask | jaw_border_mask).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            rx0_b, ry0_b, rx1_b, ry1_b = seg_roi_bounds
            for edge_sel in (sj_strip <= j_lo + 0.006, sj_strip >= j_hi - 0.006):
                if int(np.count_nonzero(edge_sel)) < 3:
                    continue
                ex = xs_strip[edge_sel]
                ey = ys_strip[edge_sel]
                border_hit = (
                    (ex <= max(8, rx0_b + 5))
                    | (ex >= min(w - 9, rx1_b - 6))
                    | (ey <= max(8, ry0_b + 5))
                    | (ey >= min(h - 9, ry1_b - 6))
                )
                occl_hit = occl_dil[ey, ex]
                if float(np.mean(border_hit | occl_hit)) >= 0.12:
                    clipped_jaw_edge = True
                    break
            if clipped_jaw_edge:
                return {
                    "refined": False,
                    "reason": "slab_jaw_edge_clipped_or_occluded",
                    "clipped_jaw_edge": True,
                    "surface_z_m": round(surface_z_m, 4) if surface_z_m is not None else None,
                    "stereo_triangulated": stereo_ok,
                    "segmentation_method": seg_method,
                }
            if 0.014 <= perp_span_m <= 0.088:
                perp_mid = 0.5 * (j_lo + j_hi)
                rx = float(nom_xy_arr[0] + perp_mid * nom_jaw[0])
                ry = float(nom_xy_arr[1] + perp_mid * nom_jaw[1])
                raw_yaw = maj_rad
                slab_centered = True

        selected_quality_score: float | None = None
        if not slab_centered:
            cands = self._compute_medial_antipodal_grasps(
                xy_world=xy_w,
                mean_xy=mean_xy,
                proj_major=p_maj,
                proj_minor=p_min,
                major_vec=maj_vec,
                minor_vec=min_vec,
                q_maj_lo=float(q_lo),
                q_maj_hi=float(q_hi),
                fallback_center_xy=np.median(xy_w, axis=0),
                fallback_width_m=float(np.ptp(p_min)),
                fallback_yaw_rad=maj_rad,
            )
            # Quality-gated selection: never snap onto low-quality tapered end/corner candidates when a
            # high-quality central candidate exists (fixes oblique cam_high parallax pulling compact objects
            # onto edge stations); elongated multi-branch objects still pick the closest viable handle station.
            max_qual = max(float(c.get("quality_score", 0.0)) for c in cands)
            viable = [c for c in cands if float(c.get("quality_score", 0.0)) >= max_qual - 0.35] or list(cands)
            top_c = viable[0]
            top_dist = math.hypot(
                float(top_c["xy_m"][0]) - float(nominal_xy_m[0]),
                float(top_c["xy_m"][1]) - float(nominal_xy_m[1]),
            )
            if major_span_m <= 0.105 and top_dist <= 0.036:
                best_c = top_c
            else:
                best_c = min(
                    viable,
                    key=lambda c: math.hypot(
                        float(c["xy_m"][0]) - float(nominal_xy_m[0]),
                        float(c["xy_m"][1]) - float(nominal_xy_m[1]),
                    ),
                )
            rx, ry = float(best_c["xy_m"][0]), float(best_c["xy_m"][1])
            raw_yaw = float(best_c["in_jaw_yaw_rad"])
            selected_quality_score = round(float(best_c.get("quality_score", 0.0)), 4)

        shift = math.hypot(rx - float(nominal_xy_m[0]), ry - float(nominal_xy_m[1]))
        if shift > 0.036:
            scale = 0.036 / shift
            rx = float(nominal_xy_m[0]) + scale * (rx - float(nominal_xy_m[0]))
            ry = float(nominal_xy_m[1]) + scale * (ry - float(nominal_xy_m[1]))
            shift = 0.036

        # Match 180-deg symmetric jaw yaw branch closest to nominal_yaw_rad
        yaw_opts = (wrap_angle_rad(raw_yaw), wrap_angle_rad(raw_yaw + math.pi))
        ryaw = min(yaw_opts, key=lambda y: abs(wrap_angle_rad(y - float(nominal_yaw_rad))))
        dyaw = wrap_angle_rad(ryaw - float(nominal_yaw_rad))
        if abs(dyaw) > 0.40:
            ryaw = wrap_angle_rad(float(nominal_yaw_rad) + math.copysign(0.40, dyaw))

        obj_ctr = np.median(xy_w, axis=0)
        return {
            "refined": True,
            "xy_m": [round(rx, 4), round(ry, 4)],
            "object_center_xy_m": [round(float(obj_ctr[0]), 4), round(float(obj_ctr[1]), 4)],
            "z_m": round(refined_z, 4),
            "surface_z_m": round(surface_z_m, 4) if surface_z_m is not None else None,
            "in_jaw_yaw_rad": round(ryaw, 4),
            "xy_shift_m": round(shift, 4),
            "slab_cross_section_centered": slab_centered,
            "clipped_jaw_edge": clipped_jaw_edge,
            "selected_quality_score": selected_quality_score,
            "stereo_triangulated": stereo_ok,
            "segmentation_method": seg_method,
        }

    def measure_planar_alignment(
        self,
        obs: Mapping[str, Any],
        *,
        source_bbox_px: Sequence[float],
        target_bbox_px: Sequence[float] | None = None,
        target_template_id: str | None = None,
        capture_target_template: bool = True,
        camera: str = "cam_high",
        plane_z_offset_m: float = 0.012,
        target_plane_z_offset_m: float = 0.001,
        source_query: str | None = None,
        target_query: str | None = None,
    ) -> dict[str, Any]:
        """Calibrated 1mm/px orthographic SE(2) planar alignment measurement (0 steps, pure RGB perception).

        Registers a segmented tabletop object footprint (`source_bbox_px` projected at `table_z + plane_z_offset_m`)
        against a target planar mark (`target_bbox_px` projected at `table_z + target_plane_z_offset_m`, or an
        episode-local unoccluded `target_template_id` captured on an earlier turn), returning exact metric
        `current_iou`, `(dx_m, dy_m)`, and `dyaw_deg` even under 90%+ overlap without 3D height parallax bias.
        """
        if camera not in obs:
            return {"status": "error", "valid": False, "detail": f"Camera {camera!r} not in observation"}
        if len(source_bbox_px) != 4:
            return {"status": "error", "valid": False, "detail": "source_bbox_px must be [x0, y0, x1, y1]"}
        rgb = np.asarray(obs[camera], dtype=np.uint8)
        h, w = rgb.shape[:2]
        cam_pose, intrinsic = self.camera_calibration(camera, obs)
        src_plane_z = float(self.kinematics.table_z_m + float(plane_z_offset_m))
        tgt_plane_z = float(self.kinematics.table_z_m + float(target_plane_z_offset_m))
        H_src_to_img = plane_projection(cam_pose, intrinsic, src_plane_z)
        H_tgt_to_img = plane_projection(cam_pose, intrinsic, tgt_plane_z)
        inv_H_src = np.linalg.inv(H_src_to_img)
        inv_H_tgt = np.linalg.inv(H_tgt_to_img)
        robot_mask = self.robot_exclusion_mask((h, w), obs, cam_pose, intrinsic)
        lab_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        def _clip_box(bx: Sequence[float]) -> tuple[int, int, int, int]:
            x0, y0, x1, y1 = [float(v) for v in bx]
            return (
                max(0, min(w - 2, int(math.floor(min(x0, x1))))),
                max(0, min(h - 2, int(math.floor(min(y0, y1))))),
                max(2, min(w, int(math.ceil(max(x0, x1))))),
                max(2, min(h, int(math.ceil(max(y0, y1))))),
            )

        def _border_lab_stats(bx: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
            x0, y0, x1, y1 = bx
            pad = 16
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
            ring = np.zeros((h, w), dtype=bool)
            ring[ry0:ry1, rx0:rx1] = True
            ring[y0:y1, x0:x1] = False
            ring &= ~robot_mask
            pts = lab_img[ring]
            if len(pts) < 30:
                pts = lab_img[~robot_mask]
            if len(pts) == 0:
                return np.array([128.0, 128.0, 128.0], dtype=np.float32), np.array([12.0, 4.0, 4.0], dtype=np.float32)
            med = np.median(pts, axis=0)
            mad = 1.4826 * np.median(np.abs(pts - med[None, :]), axis=0)
            scale = np.maximum(mad, np.array([9.0, 3.2, 3.2], dtype=np.float32))
            return med.astype(np.float32), scale.astype(np.float32)

        def _seg_box(
            bx: tuple[int, int, int, int],
            query: str | None,
            bg_lab: np.ndarray,
            bg_scale: np.ndarray,
            *,
            prefer_lab: np.ndarray | None = None,
            avoid_lab: np.ndarray | None = None,
        ) -> np.ndarray:
            x0, y0, x1, y1 = bx
            if query and str(query).strip() and (self._detector is not None or self._sam3_url is not None):
                try:
                    dets = self._ensure_detector()(Image.fromarray(rgb), [str(query).strip()], 0.20)
                    best_m: np.ndarray | None = None
                    best_ov = 0
                    box_m = np.zeros((h, w), dtype=bool)
                    box_m[y0:y1, x0:x1] = True
                    for d in dets:
                        dm = d.get("mask")
                        if dm is None:
                            continue
                        ma = np.asarray(dm, dtype=bool)
                        if ma.shape != (h, w):
                            continue
                        ov = int(np.count_nonzero(ma & box_m & (~robot_mask)))
                        if ov > best_ov:
                            best_ov = ov
                            best_m = ma & (~robot_mask)
                    if best_m is not None and best_ov >= 25:
                        return best_m
                except Exception:
                    pass
            crop_lab = lab_img[y0:y1, x0:x1]
            crop_rob = robot_mask[y0:y1, x0:x1]
            # Standardized chroma + luminance distance suppresses lighting/wood-grain shading while preserving achromatic marks
            z_l = np.abs(crop_lab[..., 0] - bg_lab[0]) / max(10.0, float(bg_scale[0]))
            z_ab = np.hypot(
                (crop_lab[..., 1] - bg_lab[1]) / max(3.2, float(bg_scale[1])),
                (crop_lab[..., 2] - bg_lab[2]) / max(3.2, float(bg_scale[2])),
            )
            z_score = np.maximum(z_ab, 0.72 * z_l)
            if prefer_lab is not None:
                d_pref = np.linalg.norm(crop_lab - prefer_lab[None, None, :], axis=2)
                d_bg_raw = np.linalg.norm(crop_lab - bg_lab[None, None, :], axis=2)
                d_other = d_bg_raw.copy()
                if avoid_lab is not None:
                    d_other = np.minimum(d_other, np.linalg.norm(crop_lab - avoid_lab[None, None, :], axis=2))
                fg_crop = (~crop_rob) & (d_pref < 0.85 * d_other) & (z_score >= 2.2)
            else:
                valid_vals = z_score[~crop_rob]
                if valid_vals.size < 20:
                    return np.zeros((h, w), dtype=bool)
                cap = max(8.0, float(np.percentile(valid_vals, 98.5)))
                u8 = np.clip(z_score * (255.0 / cap), 0, 255).astype(np.uint8)
                thr_otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thr_z = max(2.6, min(6.5, float(thr_otsu) * (cap / 255.0)))
                fg_crop = (~crop_rob) & (z_score >= thr_z)
            n_c, lbls, stats, _ = cv2.connectedComponentsWithStats(fg_crop.astype(np.uint8))
            if n_c <= 1:
                return np.zeros((h, w), dtype=bool)
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_lbl = int(np.argmax(areas)) + 1
            if int(stats[best_lbl, cv2.CC_STAT_AREA]) < 20:
                return np.zeros((h, w), dtype=bool)
            out_m = np.zeros((h, w), dtype=bool)
            out_m[y0:y1, x0:x1] = lbls == best_lbl
            return out_m

        def _box_world_bounds(bx: tuple[int, int, int, int], inv_h_mat: np.ndarray) -> tuple[float, float, float, float]:
            x0, y0, x1, y1 = bx
            corners = np.array([[x0, y0, 1.0], [x1, y0, 1.0], [x0, y1, 1.0], [x1, y1, 1.0]], dtype=float).T
            wc = inv_h_mat @ corners
            wxy = (wc[:2] / wc[2]).T
            return (
                float(np.min(wxy[:, 0])),
                float(np.max(wxy[:, 0])),
                float(np.min(wxy[:, 1])),
                float(np.max(wxy[:, 1])),
            )

        src_bx = _clip_box(source_bbox_px)
        tpl: dict[str, Any] | None = None
        if target_template_id and str(target_template_id) in self._planar_templates:
            tpl = self._planar_templates[str(target_template_id)]

        if tpl is not None:
            wx0, wx1, wy0, wy1 = tpl["world_bounds_xy_m"]
            s_wx0, s_wx1, s_wy0, s_wy1 = _box_world_bounds(src_bx, inv_H_src)
            wx0, wx1 = min(wx0, s_wx0 - 0.04), max(wx1, s_wx1 + 0.04)
            wy0, wy1 = min(wy0, s_wy0 - 0.04), max(wy1, s_wy1 + 0.04)
            bg_lab = tpl["table_lab_med"]
            bg_scale = tpl["table_lab_scale"]
            m_src_img = _seg_box(
                src_bx,
                source_query,
                bg_lab,
                bg_scale,
                prefer_lab=tpl.get("source_lab_med"),
                avoid_lab=tpl.get("target_lab_med"),
            )
        else:
            if target_bbox_px is None or len(target_bbox_px) != 4:
                return {"status": "error", "valid": False, "detail": "Provide target_bbox_px or a valid target_template_id"}
            tgt_bx = _clip_box(target_bbox_px)
            src_bg_lab, src_bg_scale = _border_lab_stats(src_bx)
            tgt_bg_lab, tgt_bg_scale = _border_lab_stats(tgt_bx)
            bg_lab, bg_scale = tgt_bg_lab, tgt_bg_scale
            m_src_img = _seg_box(src_bx, source_query, src_bg_lab, src_bg_scale)
            m_tgt_img = _seg_box(tgt_bx, target_query, tgt_bg_lab, tgt_bg_scale)
            s_wx0, s_wx1, s_wy0, s_wy1 = _box_world_bounds(src_bx, inv_H_src)
            t_wx0, t_wx1, t_wy0, t_wy1 = _box_world_bounds(tgt_bx, inv_H_tgt)
            wx0 = min(s_wx0, t_wx0) - 0.05
            wx1 = max(s_wx1, t_wx1) + 0.05
            wy0 = min(s_wy0, t_wy0) - 0.05
            wy1 = max(s_wy1, t_wy1) + 0.05

        if int(np.count_nonzero(m_src_img)) < 20:
            return {"status": "ok", "valid": False, "detail": "source_mask_too_small", "evidence_source": EVIDENCE_SOURCE, "authoritative_completion": False}

        # Build calibrated metric orthographic grid (target 1.0 mm/px, clamped to max 380px side for fast CPU registration)
        span_x = max(0.06, wx1 - wx0)
        span_y = max(0.06, wy1 - wy0)
        res_m = max(0.0010, max(span_x, span_y) / 360.0)
        gw = max(32, int(math.ceil(span_x / res_m)))
        gh = max(32, int(math.ceil(span_y / res_m)))

        # Grid pixel (gx, gy) -> world (x = wx0 + gx * res_m, y = wy0 + gy * res_m) -> image (u, v)
        T_grid_to_world = np.array(
            [[res_m, 0.0, wx0], [0.0, res_m, wy0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        M_img_to_grid_src = np.linalg.inv(H_src_to_img @ T_grid_to_world)
        M_img_to_grid_tgt = np.linalg.inv(H_tgt_to_img @ T_grid_to_world)

        m_src_ortho = cv2.warpPerspective(
            m_src_img.astype(np.uint8) * 255, M_img_to_grid_src, (gw, gh), flags=cv2.INTER_NEAREST
        ) > 127

        tpl_id_out = str(target_template_id) if tpl is not None else ""
        if tpl is not None:
            # Project saved world-XY target polygon/points onto current metric grid
            t_pts = tpl["target_world_xy"]
            gx_t = np.rint((t_pts[:, 0] - wx0) / res_m).astype(int)
            gy_t = np.rint((t_pts[:, 1] - wy0) / res_m).astype(int)
            ok_t = (gx_t >= 0) & (gx_t < gw) & (gy_t >= 0) & (gy_t < gh)
            m_tgt_ortho = np.zeros((gh, gw), dtype=bool)
            m_tgt_ortho[gy_t[ok_t], gx_t[ok_t]] = True
            if tpl["res_m"] > res_m * 1.1:
                m_tgt_ortho = cv2.dilate(m_tgt_ortho.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        else:
            if int(np.count_nonzero(m_tgt_img)) < 20:
                return {"status": "ok", "valid": False, "detail": "target_mask_too_small", "evidence_source": EVIDENCE_SOURCE, "authoritative_completion": False}
            m_tgt_ortho = cv2.warpPerspective(
                m_tgt_img.astype(np.uint8) * 255, M_img_to_grid_tgt, (gw, gh), flags=cv2.INTER_NEAREST
            ) > 127
            if capture_target_template:
                self._planar_seq += 1
                tpl_id_out = f"planar_tpl_{self._planar_seq}"
                ty_i, tx_i = np.nonzero(m_tgt_ortho)
                t_wxy = np.stack([wx0 + tx_i * res_m, wy0 + ty_i * res_m], axis=1)
                self._planar_templates[tpl_id_out] = {
                    "target_world_xy": t_wxy,
                    "world_bounds_xy_m": (
                        float(np.min(t_wxy[:, 0])) - 0.04,
                        float(np.max(t_wxy[:, 0])) + 0.04,
                        float(np.min(t_wxy[:, 1])) - 0.04,
                        float(np.max(t_wxy[:, 1])) + 0.04,
                    ),
                    "res_m": res_m,
                    "table_lab_med": bg_lab.copy(),
                    "table_lab_scale": bg_scale.copy(),
                    "source_lab_med": np.median(lab_img[m_src_img], axis=0),
                    "target_lab_med": np.median(lab_img[m_tgt_img], axis=0),
                }

        sy_i, sx_i = np.nonzero(m_src_ortho)
        ty_i, tx_i = np.nonzero(m_tgt_ortho)
        if len(sx_i) < 15 or len(tx_i) < 15:
            return {"status": "ok", "valid": False, "detail": "ortho_mask_too_small", "evidence_source": EVIDENCE_SOURCE, "authoritative_completion": False}

        src_cx, src_cy = float(np.mean(sx_i)), float(np.mean(sy_i))
        tgt_cx, tgt_cy = float(np.mean(tx_i)), float(np.mean(ty_i))
        src_world_xy = [round(wx0 + src_cx * res_m, 4), round(wy0 + src_cy * res_m, 4)]
        tgt_world_xy = [round(wx0 + tgt_cx * res_m, 4), round(wy0 + tgt_cy * res_m, 4)]

        inter0 = int(np.count_nonzero(m_src_ortho & m_tgt_ortho))
        union0 = int(np.count_nonzero(m_src_ortho | m_tgt_ortho))
        current_iou = float(inter0) / float(max(1, union0))

        # Compact centered patches around source and target centroids for fast SE(2) IoU registration
        half_p = max(
            24,
            int(
                math.ceil(
                    max(
                        float(np.max(np.abs(sx_i - src_cx))),
                        float(np.max(np.abs(sy_i - src_cy))),
                        float(np.max(np.abs(tx_i - tgt_cx))),
                        float(np.max(np.abs(ty_i - tgt_cy))),
                    )
                )
            )
            + 16,
        )
        p_sz = 2 * half_p + 1
        src_patch = np.zeros((p_sz, p_sz), dtype=np.uint8)
        tgt_patch = np.zeros((p_sz, p_sz), dtype=np.uint8)
        sp_x = np.clip(np.rint(sx_i - src_cx + half_p).astype(int), 0, p_sz - 1)
        sp_y = np.clip(np.rint(sy_i - src_cy + half_p).astype(int), 0, p_sz - 1)
        tp_x = np.clip(np.rint(tx_i - tgt_cx + half_p).astype(int), 0, p_sz - 1)
        tp_y = np.clip(np.rint(ty_i - tgt_cy + half_p).astype(int), 0, p_sz - 1)
        src_patch[sp_y, sp_x] = 255
        tgt_patch[tp_y, tp_x] = 255
        tgt_bool = tgt_patch > 127

        def _eval_se2(ang_deg: float, dx_px: float, dy_px: float) -> float:
            # Note: y-axis increases upward in world (+Y -> +gy), so CCW rotation in world XY is -ang_deg in cv2 image coords
            M = cv2.getRotationMatrix2D((float(half_p), float(half_p)), -float(ang_deg), 1.0)
            M[0, 2] += float(dx_px)
            M[1, 2] += float(dy_px)
            rot = cv2.warpAffine(src_patch, M, (p_sz, p_sz), flags=cv2.INTER_NEAREST) > 127
            un = int(np.count_nonzero(rot | tgt_bool))
            return float(np.count_nonzero(rot & tgt_bool)) / float(max(1, un))

        # 1. Coarse 10-deg full 360 sweep
        coarse = [(_eval_se2(a, 0.0, 0.0), float(a)) for a in range(-180, 180, 10)]
        coarse.sort(key=lambda item: item[0], reverse=True)
        top_angles = [coarse[0][1]]
        for _, cand_a in coarse[1:]:
            if all(abs(((cand_a - a0 + 180.0) % 360.0) - 180.0) >= 25.0 for a0 in top_angles):
                top_angles.append(cand_a)
                if len(top_angles) >= 2:
                    break

        best_iou = -1.0
        best_ang = 0.0
        best_dx_px = 0.0
        best_dy_px = 0.0
        for a_seed in top_angles:
            # 2. Medium angle sweep (2 deg)
            for da in range(-12, 13, 2):
                a = a_seed + da
                sc = _eval_se2(a, 0.0, 0.0)
                if sc > best_iou:
                    best_iou, best_ang = sc, a
        # 3. Joint translation (+/- 12px in 3px -> 1px) + fine angle (+/- 3 deg in 0.5 deg)
        for step_px, step_a, rad_px, rad_a in ((3, 1.5, 9, 3.0), (1, 0.5, 3, 1.5)):
            a0, dx0, dy0 = best_ang, best_dx_px, best_dy_px
            a_vals = [a0 + k * step_a for k in range(-int(round(rad_a / step_a)), int(round(rad_a / step_a)) + 1)]
            d_vals = list(range(-rad_px, rad_px + 1, step_px))
            for a in a_vals:
                for ddx in d_vals:
                    for ddy in d_vals:
                        sc = _eval_se2(a, dx0 + ddx, dy0 + ddy)
                        if sc > best_iou:
                            best_iou, best_ang, best_dx_px, best_dy_px = sc, a, dx0 + ddx, dy0 + ddy

        best_ang_wrapped = ((best_ang + 180.0) % 360.0) - 180.0
        dx_m = (tgt_cx - src_cx + best_dx_px) * res_m
        dy_m = (tgt_cy - src_cy + best_dy_px) * res_m
        trans_err = math.hypot(dx_m, dy_m)
        rot_sense = "none" if abs(best_ang_wrapped) < 2.5 else ("ccw" if best_ang_wrapped > 0 else "cw")
        iou_ratio = float(current_iou) / max(0.01, float(best_iou))
        is_aligned = bool(
            trans_err <= 0.005
            and abs(best_ang_wrapped) <= 3.5
            and current_iou >= max(0.70, 0.88 * float(best_iou))
        )
        return {
            "status": "ok",
            "valid": True,
            "target_template_id": tpl_id_out,
            "current_iou": round(current_iou, 4),
            "registered_best_iou": round(best_iou, 4),
            "iou_to_registered_ratio": round(iou_ratio, 4),
            "aligned": is_aligned,
            "dx_m": round(dx_m, 4),
            "dy_m": round(dy_m, 4),
            "translation_err_m": round(trans_err, 4),
            "dyaw_deg": round(best_ang_wrapped, 2),
            "rotation_sense": rot_sense,
            "source_center_xy_m": src_world_xy,
            "target_center_xy_m": tgt_world_xy,
            "source_area_cm2": round(float(len(sx_i)) * (res_m * res_m) * 1e4, 2),
            "target_area_cm2": round(float(len(tx_i)) * (res_m * res_m) * 1e4, 2),
            "ortho_resolution_mm": round(res_m * 1000.0, 2),
            "evidence_source": EVIDENCE_SOURCE,
            "authoritative_completion": False,
        }


class RoboDojoEpisodeHandle:
    """Protocol wrapper around an active RoboDojo RPC episode (`reset`, `teacher_observation`, `chunk_step`, `finish_pilot`)."""

    def __init__(
        self,
        rpc_client: Any,
        *,
        sim_dir: Path,
        controller_dir: Path | None = None,
        task_id: str,
        layout_seed: int,
        evaluation_case: Mapping[str, Any] | None = None,
        policy_version: str = "trax-mcp-embodiment/v1",
        cleanup_fn: Callable[[], None] | None = None,
    ) -> None:
        self.client = rpc_client
        self.sim_dir = Path(sim_dir)
        self.controller_dir = Path(controller_dir) if controller_dir is not None else None
        if self.controller_dir is not None:
            self.controller_dir.mkdir(parents=True, exist_ok=True)
        self.task_id = str(task_id)
        self.layout_seed = int(layout_seed)
        self.evaluation_case = dict(evaluation_case) if evaluation_case is not None else None
        self.policy_version = str(policy_version)
        self._cleanup_fn = cleanup_fn

        self.meta = dict(self.client.request("metadata"))
        reset = self.client.request(
            "reset",
            seed=self.layout_seed,
            source="student",
            policy_version=self.policy_version,
        )
        self.episode_id: str = str(reset["episode_id"])
        self.tick: int = int(reset["step_id"])
        if self.tick != 0 or not self.episode_id:
            raise RuntimeError("Native RoboDojo reset did not start at step_id=0")
        if self.evaluation_case is not None and reset.get("metadata", {}).get("evaluation_case") != self.evaluation_case:
            raise RuntimeError("Native reset evaluation_case mismatch")

        self.obs: dict[str, Any] = dict(self._rpc("teacher_observation"))
        self.home_state = np.asarray(self.obs["states"], dtype=np.float32).copy()
        self.commanded_gripper: dict[str, float] = {
            "left": float(self.home_state[6]),
            "right": float(self.home_state[13]),
        }
        self.commanded_arm_q: dict[str, np.ndarray] = {
            "left": self.home_state[0:6].astype(float).copy(),
            "right": self.home_state[7:13].astype(float).copy(),
        }
        self.last_grasp_carry_speed_scale: dict[str, float] = {"left": 1.0, "right": 1.0}
        self.terminated = False
        self.truncated = False
        self.finished = False
        self.started_monotonic = time.monotonic()
        self.dispatch_index = 0
        self.last_skill_tick = 0
        self.stationary_ticks = 0

        # Optional ESI-v2 free-motion downsampler when running inside RoboDojo environment
        self._selector: Any | None = None
        self._selection_cfg_dict: dict[str, Any] | None = None
        try:
            from hybrid_rollout.robodojo.downsampling import HybridDownsampling, configuration
            from hybrid_rollout.robodojo.flywheel.action_downsampling import algorithm_version, configuration_dict

            cfg = configuration(
                {
                    "ROLLOUT_ACTION_DOWNSAMPLING": "error",
                    "ROLLOUT_DOWNSAMPLING_CONFIG": '{"gripper_epsilon":0.005}',
                }
            )
            if algorithm_version(cfg) == "joint_fk_rdp_significant_gripper_v2":
                self._selector = HybridDownsampling(cfg, self._rpc)
                self._selection_cfg_dict = configuration_dict(cfg)
        except Exception:
            self._selector = None

        if self.controller_dir is not None:
            save_new(
                self.controller_dir / "run.json",
                {
                    "episode_id": self.episode_id,
                    "task": self.task_id,
                    "layout": self.layout_seed,
                    "preset": "esi-v2-free-motion" if self._selector is not None else "dense",
                    "finish_at_rest": True,
                    "bank_selection": {"mode": "trax_mcp_compiled_skill", "bank_sha256": None},
                    "source_episode": self.policy_version,
                    "source_frames": 0,
                    "prefix_sha256": hashlib.sha256(self.policy_version.encode("utf-8")).hexdigest(),
                    "selection_config": self._selection_cfg_dict,
                    "model_calls": 0,
                    "evaluation_case": self.evaluation_case,
                    "evidence_source": (
                        "native simulator published panel"
                        if self.evaluation_case is not None
                        else "native simulator development"
                    ),
                },
            )

    def _rpc(self, op: str, **fields: Any) -> Any:
        return self.client.request(op, episode_id=self.episode_id, step_id=self.tick, **fields)

    def dispatch_actions(
        self,
        actions: np.ndarray,
        *,
        request_prefix: str,
        chunk_size: int = 15,
        on_chunk: Callable[[np.ndarray, list[dict[str, Any]], int], tuple[bool, str]] | None = None,
    ) -> dict[str, Any]:
        if self.finished or self.terminated or self.truncated:
            raise RuntimeError("Episode has already ended; further actuation is forbidden")
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 14 or len(arr) == 0:
            raise ValueError("Expected non-empty (N, 14) float32 action array")

        step_stride = max(1, min(15, int(chunk_size)))
        total_chunks = int(math.ceil(len(arr) / float(step_stride)))
        executed_chunks = 0
        halted_early = False
        halt_reason = ""
        halted_chunk_index: int | None = None
        total_sent = 0
        state = np.asarray(self.obs["states"], dtype=np.float32)
        for chunk_idx, offset in enumerate(range(0, len(arr), step_stride)):
            if self.terminated or self.truncated:
                break
            remaining_budget = int(self.meta["max_episode_steps"]) - self.tick
            if remaining_budget <= 0:
                self.truncated = True
                break
            window = arr[offset : offset + 50]
            count = min(step_stride, len(arr) - offset, remaining_budget)
            indices = np.arange(count)
            if self._selector is not None and len(window) >= count and on_chunk is None:
                sel_path = (
                    self.controller_dir / f"selection-{self.dispatch_index:04d}.json"
                    if self.controller_dir is not None
                    else self.sim_dir / f"selection-{self.dispatch_index:04d}.json"
                )
                # Pad window to 50 if shorter so fk_preview (which expects 50x14) succeeds cleanly
                padded = (
                    window
                    if len(window) == 50
                    else np.vstack([window, np.repeat(window[-1:, :], 50 - len(window), axis=0)])
                )
                indices, _ = self._selector.select(padded, count, state, self.tick, sel_path)
                prev_open = arr[offset - 1, [6, 13]] if offset > 0 else state[[6, 13]]
                indices = retain_gripper_timing(indices, window[:count], prev_open)
                # Preserve final 4 endpoint settling ticks of the trajectory
                if offset + count >= len(arr):
                    tail_idx = np.arange(max(0, count - 4), count)
                    indices = np.union1d(indices, tail_idx)
            sent = window[indices]
            if len(sent) > remaining_budget:
                sent = sent[:remaining_budget]
            slot = self.dispatch_index
            self.dispatch_index += 1
            req_id = f"{self.episode_id}-{request_prefix}-{self.tick}-{slot}"
            if self.controller_dir is not None:
                save_new(
                    self.controller_dir / f"intent-{slot:04d}.json",
                    {
                        "episode_id": self.episode_id,
                        "start_tick": self.tick,
                        "source_frames": [int(slot * step_stride + int(ix)) for ix in indices[: len(sent)]],
                        "request_id": req_id,
                    },
                )
            res = self._rpc("chunk_step", actions=sent, student_prediction_id=req_id)
            try:
                rows = check_ack(res, self.episode_id, self.tick, sent)
            except Exception:
                if isinstance(res, Mapping) and res.get("episode_id") == self.episode_id and isinstance(res.get("step_id"), int):
                    if int(res["step_id"]) >= self.tick:
                        self.tick = int(res["step_id"])
                raise
            self.tick = int(res["step_id"])
            if self._selector is not None and on_chunk is None:
                self._selector.acknowledge(rows, state, self.tick)
            state = np.asarray(rows[-1]["obs"]["states"], dtype=np.float32)
            self.terminated = bool(rows[-1]["terminated"])
            self.truncated = bool(rows[-1]["truncated"])
            total_sent += len(rows)
            executed_chunks += 1
            if self.controller_dir is not None:
                save_new(
                    self.controller_dir / f"receipt-{slot:04d}.json",
                    {
                        "episode_id": self.episode_id,
                        "step_id": self.tick,
                        "ack_count": len(rows),
                        "request_id": req_id,
                        "terminated": self.terminated,
                        "truncated": self.truncated,
                    },
                )
            if on_chunk is not None:
                should_halt, reason_txt = on_chunk(sent, rows, chunk_idx)
                if should_halt:
                    halted_early = True
                    halt_reason = str(reason_txt or "chunk_monitor_halted")
                    halted_chunk_index = chunk_idx
                    break

        self.last_skill_tick = self.tick
        self.obs = dict(self._rpc("teacher_observation"))
        return {
            "executed_steps": total_sent,
            "step_id": self.tick,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "halted_early": halted_early,
            "halt_reason": halt_reason,
            "executed_chunks": executed_chunks,
            "total_chunks": total_chunks,
            "halted_chunk_index": halted_chunk_index,
        }

    def finish(self, *, park_at_home: bool = True, reason: str = "policy_completed") -> dict[str, Any]:
        if self.finished:
            return {"episode_id": self.episode_id, "step_id": self.tick, "already_finished": True}
        self.last_skill_tick = self.tick
        final_reason = reason
        state = np.asarray(self.obs["states"], dtype=np.float32)
        home_cmd = self.home_state.copy()
        home_cmd[[6, 13]] = 1.0
        total_skill_frames = max(1, self.dispatch_index * 15)
        if self.controller_dir is not None:
            run_path = self.controller_dir / "run.json"
            if run_path.is_file():
                run_obj = json.loads(run_path.read_bytes())
                run_obj["source_frames"] = total_skill_frames
                run_path.write_text(json.dumps(run_obj, indent=2) + "\n", encoding="utf-8")

        if park_at_home and not (self.terminated or self.truncated):
            while self.tick < int(self.meta["max_episode_steps"]) and parked_at_rest(state, home_cmd, self.home_state):
                count = min(15, int(self.meta["max_episode_steps"]) - self.tick)
                sent = np.repeat(home_cmd[None, :], count, axis=0)
                req_id = f"{self.episode_id}-park-{self.tick}"
                start_tick = self.tick
                if self.controller_dir is not None:
                    park_intent_path = self.controller_dir / f"park-intent-{start_tick:04d}.json"
                    park_payload = {
                        "episode_id": self.episode_id,
                        "start_tick": start_tick,
                        "request_id": req_id,
                        "source_frame": total_skill_frames - 1,
                        "count": count,
                    }
                    if park_intent_path.exists():
                        park_intent_path.write_text(json.dumps(park_payload, indent=2) + "\n", encoding="utf-8")
                    else:
                        save_new(park_intent_path, park_payload)
                res = self._rpc("chunk_step", actions=sent, student_prediction_id=req_id)
                rows = check_ack(res, self.episode_id, start_tick, sent)
                self.tick = int(rows[-1]["step_id"])
                self.stationary_ticks += len(rows)
                if self.controller_dir is not None:
                    save_new(
                        self.controller_dir / f"park-receipt-{self.tick:04d}.json",
                        {
                            "episode_id": self.episode_id,
                            "end_tick": self.tick,
                            "request_id": req_id,
                            "ack_count": len(rows),
                        },
                    )
                state = np.asarray(rows[-1]["obs"]["states"], dtype=np.float32)
                self.terminated = bool(rows[-1]["terminated"])
                self.truncated = bool(rows[-1]["truncated"])
                if self.terminated or self.truncated:
                    final_reason = "terminal"
                    break

        final = self._rpc("finish_pilot", reason=final_reason)
        self.finished = True
        wall_s = time.monotonic() - self.started_monotonic
        if self.controller_dir is not None:
            save_new(
                self.controller_dir / "result.json",
                {
                    "episode_id": self.episode_id,
                    "native_ticks": self.tick,
                    "wall_seconds": wall_s,
                    "reason": final_reason,
                    "last_skill_tick": self.last_skill_tick,
                    "stationary_ticks": self.stationary_ticks,
                    "result": final,
                },
            )
        return dict(final)

    def close(self) -> None:
        if self._cleanup_fn is not None:
            fn, self._cleanup_fn = self._cleanup_fn, None
            fn()


class RoboDojoBimanualMcpHost:
    """Task-agnostic Dual ARX X5 + RGB MCP host driver for `SiraAgentEngine`."""

    def __init__(
        self,
        *,
        robodojo_root: Path,
        episode_factory: Callable[[str, int], RoboDojoEpisodeHandle],
        vision: CalibratedVisionOwner | None = None,
        kinematics: BimanualKinematicsPlanner | None = None,
        default_task_id: str = "pack_objects_into_box",
        default_seed: int = 11,
        published_panel_mode: bool = False,
    ) -> None:
        self.robodojo_root = Path(robodojo_root)
        self._episode_factory = episode_factory
        self.kinematics = kinematics or BimanualKinematicsPlanner(self.robodojo_root)
        self.vision = vision or CalibratedVisionOwner(self.robodojo_root, self.kinematics)
        self._lock = threading.RLock()
        self._published_panel_mode = bool(published_panel_mode)

        self._active_task_id = str(default_task_id)
        self._active_seed = int(default_seed)
        self._episode: RoboDojoEpisodeHandle | None = None
        self._command_ledger: dict[str, dict[str, Any]] = {}
        self._unreconciled_command_id: str | None = None
        self._cmd_seq = 0
        self._obs_seq = 0
        self._scene_store = _ESSceneStore("robodojo_dual_arx_x5") if _ESSceneStore is not None else None
        self.es_bridge = SiraEvidenceSceneBridge(
            scene_id="robodojo_dual_arx_x5",
            frame_id="sim_world",
            workspace_bounds_xy_m=(-0.58, 0.58, -0.40, 0.26),
            max_retained_rgbd_revisions=24,
            clock_id="robodojo_sim",
        )
        self._es_last_ingested_tick: int = -1
        self._es_prev_ingest_cursor: dict[str, Any] | None = None
        self._es_latest_ingest_cursor: dict[str, Any] | None = None
        self._es_latest_fg_2d: list[dict[str, Any]] = []
        self._es_latest_mono_contacts: list[dict[str, Any]] = []
        self._es_latest_tracking_events: list[dict[str, Any]] = []
        self._es_receptacle_baseline_cursors: dict[str, dict[str, Any]] = {}
        self._es_receptacle_meta: dict[str, dict[str, Any]] = {}
        self._static_scene_epoch: int = 0
        self._episode_infra_error: str | None = None
        self._fallback_epoch = 0
        self._fallback_revision = 0
        self._latest_overlay_png: bytes | None = None
        self._latest_overlay_meta: dict[str, Any] = {}

    def _sync_evidencescene(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        stereo_points_xyz: Sequence[Sequence[float]] | np.ndarray | None = None,
        extra_mask_hints: Sequence[Mapping[str, Any]] | None = None,
        run_track: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Synchronize unified `SiraEvidenceSceneBridge` (EvidenceScene 4.2 Pillars 1-5) with live RGB + verified stereo + detector masks."""
        if not self.es_bridge.available:
            return {"status": "unavailable"}
        if (
            (not force)
            and (not run_track)
            and stereo_points_xyz is None
            and not extra_mask_hints
            and self._es_last_ingested_tick == int(ep.tick)
            and self.es_bridge.has_ingested
        ):
            return {"status": "cached", "cursor": self.es_bridge.latest_cursor}

        merged_hints: list[Mapping[str, Any]] = []
        seen_hids: set[str] = set()
        for src_list in (
            self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"),
            extra_mask_hints or (),
        ):
            for mh in src_list:
                hid = str(mh.get("hint_id") or "")
                if hid and hid in seen_hids:
                    continue
                if hid:
                    seen_hids.add(hid)
                merged_hints.append(mh)

        pts = stereo_points_xyz
        # Record static-scene wrist snapshot and passively harvest FastFoundationStereo if rectifiable pair exists
        self.vision.record_wrist_observation(
            ep.obs,
            episode_id=ep.episode_id,
            tick=int(ep.tick),
            scene_epoch=int(self._static_scene_epoch),
        )
        if self.vision.has_fast_stereo:
            self.vision.estimate_dense_wrist_stereo(
                ep.obs,
                episode_id=ep.episode_id,
                tick=int(ep.tick),
                scene_epoch=int(self._static_scene_epoch),
            )
        dense_cached = self.vision.cached_dense_stereo_points(self._static_scene_epoch, max_points=3000)

        if pts is None and "cam_high" in ep.obs:
            _, _, fg_2d_probe = build_robodojo_rgbd_frames(
                ep.obs,
                table_z_m=self.kinematics.table_z_m,
                camera_calibration_fn=self.vision.camera_calibration,
                robot_mask_fn=self.vision.robot_exclusion_mask,
                stereo_points_xyz=None,
                extra_mask_hints=merged_hints or None,
                include_auto_foreground_masks=True,
            )
            bboxes: list[list[float]] = []
            for mh in merged_hints:
                bx = mh.get("bbox_xyxy") or mh.get("bbox_px")
                if bx is not None and len(bx) == 4:
                    bboxes.append([float(v) for v in bx])
            for c in fg_2d_probe:
                if c.get("bbox_px"):
                    bboxes.append([float(v) for v in c["bbox_px"]])
            pts_chunks: list[np.ndarray] = []
            if len(dense_cached) > 0:
                pts_chunks.append(dense_cached)
            if bboxes:
                pts_obj = self.vision.collect_stereo_points_for_bboxes(ep.obs, bboxes, max_bboxes=10)
                if len(pts_obj) > 0:
                    pts_chunks.append(pts_obj)
            for _rid, rmeta in self._es_receptacle_meta.items():
                pts_cav = self.vision.collect_cavity_stereo_points(
                    ep.obs,
                    bounds_xy_m=rmeta.get("bounds_xy_m"),
                    floor_z_m=rmeta.get("floor_z_m"),
                    rim_z_m=rmeta.get("rim_z_m"),
                    bbox_px=rmeta.get("bbox_px"),
                )
                if len(pts_cav) > 0:
                    pts_chunks.append(pts_cav)
            if pts_chunks:
                pts = np.vstack(pts_chunks)
        elif pts is not None and len(dense_cached) > 0:
            pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            pts = np.vstack([pts_arr, dense_cached]) if len(pts_arr) > 0 else dense_cached

        frames, mask_hints, fg_2d = build_robodojo_rgbd_frames(
            ep.obs,
            table_z_m=self.kinematics.table_z_m,
            camera_calibration_fn=self.vision.camera_calibration,
            robot_mask_fn=self.vision.robot_exclusion_mask,
            stereo_points_xyz=pts,
            extra_mask_hints=merged_hints or None,
            include_auto_foreground_masks=True,
        )
        self._es_latest_fg_2d = fg_2d
        if not frames:
            return {"status": "unavailable"}

        eff_poses: dict[str, np.ndarray] | None = None
        if "states" in ep.obs:
            st = np.asarray(ep.obs["states"], dtype=float)
            eff_poses = {}
            for idx_a, a_name in enumerate(ARMS):
                tel_a = self.kinematics.eef_telemetry(
                    a_name, st[7 * idx_a : 7 * idx_a + 6], self.kinematics.arm_root(a_name, ep.obs)
                )
                eff_poses[a_name] = eef_yaw_pose_se3(tel_a["fingertip_xyz_m"], float(tel_a["in_jaw_yaw_rad"]))

        robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
        obs_ns = max(1_000_000_000, int(ep.tick) * 40_000_000 + 1_000_000)
        res = self.es_bridge.ingest_bundle(
            frames,
            observation_ns=obs_ns,
            evidence_source=EVIDENCE_SOURCE,
            stride=2,
            roi_bounds_m=((-0.58, 0.58), (-0.40, 0.26), (self.kinematics.table_z_m - 0.025, self.kinematics.table_z_m + 0.42)),
            plane_hint={
                "owner_id": "tabletop",
                "height_z_m": float(self.kinematics.table_z_m),
                "rmse_m": 0.003,
            },
            mask_hints=mask_hints,
            enable_entity_graph=True,
            enable_clearance_field=True,
            entity_graph_voxel_size_m=0.008,
            entity_graph_min_points=10,
            entity_graph_max_entities=24,
            entity_graph_mode="hybrid",
            run_tracking=bool(run_track),
            effector_poses_world=eff_poses,
            robot_link_capsules_world=robot_caps or None,
            detect_intruders=False,
        )
        ing_cur = res.get("ingest_cursor") or res.get("cursor")
        if ing_cur is not None:
            if self._es_latest_ingest_cursor is not None:
                self._es_prev_ingest_cursor = dict(self._es_latest_ingest_cursor)
            self._es_latest_ingest_cursor = dict(ing_cur)
        self._es_last_ingested_tick = int(ep.tick)
        self._es_latest_mono_contacts = list(res.get("monocular_2d_table_contacts") or [])
        tr_events = list(res.get("tracking_events") or [])
        if tr_events:
            self._es_latest_tracking_events = tr_events[-8:]
        return res

    def _track_step_fast_on_obs(
        self,
        ep: RoboDojoEpisodeHandle,
        obs_in: Mapping[str, Any],
        *,
        entity_ids: Sequence[str] | None = None,
        detect_intruders: bool = False,
        roi_radius_m: float = 0.18,
        stride: int = 4,
    ) -> dict[str, Any] | None:
        """Sub-step `<2 ms` ES v4.1.1 fast 4D tracking tick preserving ClearanceField & ReceptacleModel3D intact."""
        if not (self.es_bridge.available and self.es_bridge.has_ingested):
            return None
        try:
            frames, _, _ = build_robodojo_rgbd_frames(
                obs_in,
                table_z_m=self.kinematics.table_z_m,
                camera_calibration_fn=self.vision.camera_calibration,
                robot_mask_fn=self.vision.robot_exclusion_mask,
                stereo_points_xyz=None,
                include_auto_foreground_masks=False,
            )
            if not frames:
                return None
            eff_poses: dict[str, np.ndarray] | None = None
            if "states" in obs_in:
                st = np.asarray(obs_in["states"], dtype=float)
                eff_poses = {}
                for idx_a, a_name in enumerate(ARMS):
                    tel_a = self.kinematics.eef_telemetry(
                        a_name, st[7 * idx_a : 7 * idx_a + 6], self.kinematics.arm_root(a_name, obs_in)
                    )
                    eff_poses[a_name] = eef_yaw_pose_se3(tel_a["fingertip_xyz_m"], float(tel_a["in_jaw_yaw_rad"]))
            robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, obs_in)
            res = self.es_bridge.track_step_fast(
                frames,
                entity_ids=entity_ids,
                effector_poses_world=eff_poses,
                robot_link_capsules_world=robot_caps or None,
                roi_radius_m=float(roi_radius_m),
                stride=max(1, int(stride)),
                retain_frames=False,
                detect_intruders=bool(detect_intruders),
            )
            ev_list = list(res.get("events") or [])
            if ev_list:
                self._es_latest_tracking_events = (self._es_latest_tracking_events + ev_list)[-8:]
            return res
        except Exception:
            return None

    @property
    def active_episode(self) -> RoboDojoEpisodeHandle:
        with self._lock:
            if self._episode is None:
                self._episode = self._episode_factory(self._active_task_id, self._active_seed)
            return self._episode

    def close(self) -> None:
        with self._lock:
            if self._episode is not None:
                self._episode.close()
                self._episode = None

    def _next_command_id(self, prefix: str, supplied: str | None) -> str:
        if supplied and str(supplied).strip():
            return str(supplied).strip()
        self._cmd_seq += 1
        return f"{prefix}-{self._cmd_seq}"

    @staticmethod
    def _is_fatal_infra_exc(exc: Exception) -> bool:
        txt = f"{type(exc).__name__}: {exc}"
        return any(
            tok in txt
            for tok in (
                "ColabInfraDisconnectError",
                "robodojo_no_active_server",
                "robodojo_loopback_closed",
                "WebSocketConnectionClosedException",
                "Connection was lost",
                "Persistent ColabRuntime worker",
                "NameError: name '_SIRA_MGR'",
                "No such kernel",
                "Kernel died",
            )
        )

    def _check_reconciliation_gate(self) -> dict[str, Any] | None:
        if self._unreconciled_command_id is not None:
            return {
                "status": "limit_refusal",
                "violated_limit": (
                    f"unreconciled_unknown_outcome: command `{self._unreconciled_command_id}` had an unknown/partial "
                    "receipt; call `query_command_status` before dispatching further actuations"
                ),
            }
        return None

    def get_robot_state(self) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            obs = ep.obs
            state = np.asarray(obs["states"], dtype=float)
            fpos_avail = bool(obs.get("finger_positions_available", False))
            fpos = np.asarray(obs.get("finger_positions_m", np.zeros((2, 2))), dtype=float)

            arms_out: dict[str, Any] = {}
            for idx, arm in enumerate(ARMS):
                q = state[7 * idx : 7 * idx + 6]
                root = self.kinematics.arm_root(arm, obs)
                tel = self.kinematics.eef_telemetry(arm, q, root)
                fw = float(np.sum(np.abs(fpos[idx]))) if fpos_avail and fpos.shape == (2, 2) else round(0.088 * float(state[7 * idx + 6]), 4)
                arms_out[arm] = {
                    "base_xyz_m": [round(float(v), 4) for v in root[:3, 3]],
                    "joints_rad": [round(float(v), 4) for v in q],
                    "fingertip_xyz_m": tel["fingertip_xyz_m"],
                    "in_jaw_yaw_rad": tel["in_jaw_yaw_rad"],
                    "tilt_from_topdown_rad": tel["tilt_from_topdown_rad"],
                    "effective_horizontal_jaw_width_m": tel["effective_horizontal_jaw_width_m"],
                    "fingertip_z_skew_m": tel["fingertip_z_skew_m"],
                    "gripper_cmd": round(float(ep.commanded_gripper[arm]), 4),
                    "measured_gripper_ratio": round(float(state[7 * idx + 6]), 4),
                    "finger_width_m": round(fw, 4),
                    "finger_encoder_available": fpos_avail,
                }

            return {
                "status": "ok",
                "embodiment": "robodojo_dual_arx_x5",
                "evidence_source": EVIDENCE_SOURCE,
                "episode_id": ep.episode_id,
                "instruction": str(obs.get("instruction", "")),
                "step_id": int(ep.tick),
                "remaining_steps": max(0, int(ep.meta["max_episode_steps"]) - int(ep.tick)),
                "max_episode_steps": int(ep.meta["max_episode_steps"]),
                "control_dt_s": float(ep.meta["control_dt"]),
                "episode_finished": bool(ep.finished or ep.terminated or ep.truncated),
                "infra_error": self._episode_infra_error,
                "table_z_m": round(self.kinematics.table_z_m, 4),
                "coordinate_frame": {
                    "origin": "environment_origin",
                    "axes": "+X right, +Y forward (away from robot bases at y=-0.45), +Z up",
                    "in_jaw_yaw_rad_convention": (
                        "World XY angle (rad) of the parallel finger pads (0=+X right, pi/2=+Y forward, pi=-X left, -pi/2=-Y back). "
                        "Fingers pinch perpendicular to in_jaw_yaw_rad. Rotating in_jaw_yaw_rad from yaw_grasp to yaw_place rotates a "
                        "rigidly held object in world XY by (yaw_place - yaw_grasp)."
                    ),
                    "workspace_reach_guide_m": {
                        "left_arm": {"x": [-0.56, 0.12], "y": [-0.36, 0.25], "z": [0.76, 1.025]},
                        "right_arm": {"x": [-0.12, 0.56], "y": [-0.36, 0.25], "z": [0.76, 1.025]},
                        "shared_handoff_x": [-0.12, 0.12],
                    },
                },
                "arms": arms_out,
            }

    def _publish_scene_observation(
        self,
        ep: RoboDojoEpisodeHandle,
        camera: str,
        objects: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], str]:
        self._obs_seq += 1
        obs_ns = int(round(float(ep.tick) * float(ep.meta.get("control_dt", 0.02)) * 1e9))
        rgb = np.asarray(ep.obs[camera], dtype=np.uint8) if camera in ep.obs else np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if self._scene_store is not None and _ESSemanticObservation is not None and _ESImageCandidate is not None:
            cands = []
            for obj in objects:
                bx = obj.get("bbox_px") or [0.0, 0.0, 1.0, 1.0]
                x0 = max(0.0, min(float(w - 2), float(bx[0])))
                y0 = max(0.0, min(float(h - 2), float(bx[1])))
                x1 = max(x0 + 1.0, min(float(w), float(bx[2])))
                y1 = max(y0 + 1.0, min(float(h), float(bx[3])))
                lbl = str(obj.get("query") or "object").strip() or "object"
                cands.append(_ESImageCandidate(lbl, (x0, y0, x1, y1)))
            sem = _ESSemanticObservation(
                source_id=camera,
                observation_id=f"{ep.episode_id}_{camera}_s{ep.tick}_{self._obs_seq}",
                model_id="robodojo-calibrated-vision-owner",
                model_revision="3.2",
                image_width=w,
                image_height=h,
                candidates=tuple(cands),
                sensor_clock_id="robodojo_step_clock",
                observation_ns=obs_ns,
            )
            snap = self._scene_store.publish_semantics(self._scene_store.snapshot().cursor, sem)
            cur = snap.cursor
            fresh = (
                _es_observation_freshness(
                    snap.semantic_views[camera],
                    reference_ns=obs_ns,
                    reference_clock_id="robodojo_step_clock",
                    maximum_age_ns=2_000_000_000,
                ).status
                if _es_observation_freshness is not None
                else "fresh"
            )
            return {"scene_id": cur.scene_id, "epoch": cur.epoch, "revision": cur.revision}, fresh
        self._fallback_revision += 1
        return {
            "scene_id": "robodojo_dual_arx_x5",
            "epoch": self._fallback_epoch,
            "revision": self._fallback_revision,
        }, "fresh"

    def detect_objects(
        self,
        queries: Sequence[str],
        *,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
        threshold: float = 0.26,
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            res = self.vision.detect_objects(
                ep.obs,
                queries,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
                threshold=threshold,
            )
            if res.get("status") == "ok":
                cursor_dict, fresh_st = self._publish_scene_observation(ep, camera, res.get("objects") or ())
                if camera == "cam_high" and self.es_bridge.available and (res.get("objects") or ()):
                    try:
                        self._sync_evidencescene(ep, force=True)
                    except Exception:
                        pass
                res = {**res, "cursor": cursor_dict, "freshness_status": fresh_st}
            return res

    def detect_object_parts(
        self,
        bbox_px: Sequence[float],
        part_queries: Sequence[str],
        *,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
        threshold: float = 0.18,
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            return self.vision.detect_object_parts(
                ep.obs,
                bbox_px,
                part_queries,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
                threshold=threshold,
            )

    def classify_crop(
        self,
        bbox_px: Sequence[float],
        prompts: Sequence[str],
        *,
        split_axis_rad: float | None = None,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            return self.vision.classify_crop(
                ep.obs,
                bbox_px,
                prompts,
                split_axis_rad=split_axis_rad,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
            )

    def wm_capture_pick_context(
        self,
        object_bbox_px: Sequence[float],
        box_bbox_px: Sequence[float],
        *,
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            return self.vision.wm_capture_pick_context(
                ep.obs,
                episode_id=ep.episode_id,
                step_id=ep.tick,
                object_bbox_px=object_bbox_px,
                box_bbox_px=box_bbox_px,
                camera=camera,
            )

    def wm_verify_box_deposit(
        self,
        context_id: str,
        box_bbox_px: Sequence[float],
        drop_xy_m: Sequence[float],
        *,
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            return self.vision.wm_verify_box_deposit(
                ep.obs,
                episode_id=ep.episode_id,
                step_id=ep.tick,
                context_id=context_id,
                box_bbox_px=box_bbox_px,
                drop_xy_m=drop_xy_m,
                camera=camera,
            )

    def measure_pixel(
        self,
        u: float,
        v: float,
        *,
        camera: str = "cam_high",
        plane_z_offset_m: float = 0.015,
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            return self.vision.measure_pixel(
                ep.obs,
                u,
                v,
                camera=camera,
                plane_z_offset_m=plane_z_offset_m,
            )

    def _build_chunk_monitor(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        arm: str,
        guard_mode: str | None = None,
        expect_held: bool = False,
        stop_on_hard_abort: bool = True,
    ) -> tuple[
        Callable[[np.ndarray, list[dict[str, Any]], int], tuple[bool, str]],
        Callable[[dict[str, Any]], dict[str, Any]],
    ]:
        side = ARMS.index(arm)
        root_a = self.kinematics.arm_root(arm, ep.obs)
        st0 = np.asarray(ep.obs["states"], dtype=float)
        init_tel = self.kinematics.eef_telemetry(arm, st0[7 * side : 7 * side + 6], root_a)
        init_tip = np.asarray(init_tel["fingertip_xyz_m"], dtype=float)
        monitor = (
            ProprioceptiveContactMonitor(init_tip, spec=resolve_guard_spec(guard_mode), evidence_source=EVIDENCE_SOURCE)
            if guard_mode is not None
            else None
        )
        # Adaptive thin-wall slip threshold: never false-abort 1.5-3.5mm bowl rims/cloth while catching true empty collapse
        init_fw = 0.0
        if bool(ep.obs.get("finger_positions_available", False)) and "finger_positions_m" in ep.obs:
            fp0 = np.asarray(ep.obs["finger_positions_m"], dtype=float)
            if fp0.shape == (2, 2) and np.isfinite(fp0).all():
                init_fw = float(np.sum(np.abs(fp0[side])))
        slip_min_width_m = 0.0 if init_fw <= 0.0020 else min(0.0012, 0.35 * init_fw)
        tracker: dict[str, Any] = {
            "prev_cmd_tip": init_tip.copy(),
            "held_lost": False,
            "slip_width_m": None,
            "last_meas_tip": init_tip.copy(),
            "fast_track_calls": 0,
            "fast_track_max_ms": 0.0,
            "fast_track_events": [],
            "fast_tracked_entities": {},
            "preserved_clearance_field": None,
        }
        enable_fast_track = bool(
            (expect_held or guard_mode == "sliding_align")
            and self.es_bridge.available
            and self.es_bridge.has_ingested
        )

        def _on_chunk(sent: np.ndarray, rows: list[dict[str, Any]], chunk_idx: int) -> tuple[bool, str]:
            row_obs = rows[-1].get("obs") or {}
            q_cmd_end = np.asarray(sent[-1, 7 * side : 7 * side + 6], dtype=float)
            q_meas_end = np.asarray(row_obs["states"], dtype=float)[7 * side : 7 * side + 6]
            cmd_tip = np.asarray(self.kinematics.eef_telemetry(arm, q_cmd_end, root_a)["fingertip_xyz_m"], dtype=float)
            meas_tip = np.asarray(self.kinematics.eef_telemetry(arm, q_meas_end, root_a)["fingertip_xyz_m"], dtype=float)
            delta = cmd_tip - tracker["prev_cmd_tip"]
            tracker["prev_cmd_tip"] = cmd_tip
            tracker["last_meas_tip"] = meas_tip

            if monitor is not None:
                eff = row_obs.get("joint_efforts") or row_obs.get("efforts")
                step_out = monitor.step(delta, meas_tip, joint_effort=eff)
                if step_out.get("halt") and stop_on_hard_abort:
                    return True, str(step_out.get("reason") or "hard_guard_aborted")

            if expect_held and slip_min_width_m > 0.0 and bool(row_obs.get("finger_positions_available", False)) and "finger_positions_m" in row_obs:
                fpos = np.asarray(row_obs["finger_positions_m"], dtype=float)
                if fpos.shape == (2, 2) and np.isfinite(fpos).all():
                    fw = float(np.sum(np.abs(fpos[side])))
                    if fw <= slip_min_width_m:
                        tracker["held_lost"] = True
                        tracker["slip_width_m"] = round(fw, 4)
                        return True, f"held_object_slipped_mid_carry:finger_width_m={fw:.4f}"

            if enable_fast_track and ("cam_high" in row_obs or "cam_left_wrist" in row_obs or "cam_right_wrist" in row_obs):
                ft = self._track_step_fast_on_obs(ep, row_obs)
                if isinstance(ft, dict) and ft.get("status") == "ok":
                    tracker["fast_track_calls"] += 1
                    lat_ms = float(ft.get("latency_ms") or 0.0)
                    if lat_ms > tracker["fast_track_max_ms"]:
                        tracker["fast_track_max_ms"] = lat_ms
                    if isinstance(ft.get("tracked_entities"), dict):
                        tracker["fast_tracked_entities"] = dict(ft["tracked_entities"])
                    ft_metrics = ft.get("metrics") or {}
                    if "preserved_clearance_field" in ft_metrics:
                        tracker["preserved_clearance_field"] = bool(ft_metrics["preserved_clearance_field"])
                    evs = list(ft.get("events") or [])
                    if evs:
                        tracker["fast_track_events"].extend(evs)
                        held_eid = self.es_bridge.held_entities.get(arm)
                        if expect_held and held_eid:
                            for ev in evs:
                                ev_kind = str(ev.get("event_type") or ev.get("kind") or "")
                                if ev_kind == "mid_flight_drop" and str(ev.get("entity_id") or "") == str(held_eid):
                                    tracker["held_lost"] = True
                                    return True, f"held_object_dropped_4d_track:entity_id={held_eid}"
            return False, ""

        def _finalize(dispatch_rec: dict[str, Any]) -> dict[str, Any]:
            if enable_fast_track and ("cam_high" in ep.obs or "cam_left_wrist" in ep.obs or "cam_right_wrist" in ep.obs):
                ft_end = self._track_step_fast_on_obs(ep, ep.obs)
                if isinstance(ft_end, dict) and ft_end.get("status") == "ok":
                    tracker["fast_track_calls"] += 1
                    lat_ms = float(ft_end.get("latency_ms") or 0.0)
                    if lat_ms > tracker["fast_track_max_ms"]:
                        tracker["fast_track_max_ms"] = lat_ms
                    if isinstance(ft_end.get("tracked_entities"), dict):
                        tracker["fast_tracked_entities"] = dict(ft_end["tracked_entities"])
                    ft_metrics = ft_end.get("metrics") or {}
                    if "preserved_clearance_field" in ft_metrics:
                        tracker["preserved_clearance_field"] = bool(ft_metrics["preserved_clearance_field"])
                    evs_end = list(ft_end.get("events") or [])
                    if evs_end:
                        tracker["fast_track_events"].extend(evs_end)
            st_end = np.asarray(ep.obs["states"], dtype=float)
            end_tip = np.asarray(
                self.kinematics.eef_telemetry(arm, st_end[7 * side : 7 * side + 6], root_a)["fingertip_xyz_m"],
                dtype=float,
            )
            contact_receipt = (
                monitor.finalize(
                    end_tip,
                    executed_segments=int(dispatch_rec.get("executed_chunks", 1)),
                    total_segments=int(dispatch_rec.get("total_chunks", 1)),
                    halted_segment_index=dispatch_rec.get("halted_chunk_index"),
                ).to_dict()
                if monitor is not None
                else None
            )
            fast_track_out: dict[str, Any] | None = None
            if tracker["fast_track_calls"] > 0:
                planar_evs = [
                    ev
                    for ev in tracker["fast_track_events"]
                    if str(ev.get("event_type") or ev.get("kind") or "") == "planar_displacement"
                ]
                fast_track_out = {
                    "calls": int(tracker["fast_track_calls"]),
                    "max_latency_ms": round(float(tracker["fast_track_max_ms"]), 3),
                    "preserved_clearance_field": tracker["preserved_clearance_field"],
                    "events": list(tracker["fast_track_events"])[-8:],
                    "planar_displacement_events": planar_evs[-6:],
                    "tracked_entities": dict(tracker["fast_tracked_entities"]),
                }
            return {
                "contact_receipt": contact_receipt,
                "held_lost_mid_carry": bool(tracker["held_lost"]),
                "slip_width_m": tracker["slip_width_m"],
                "halted_early": bool(dispatch_rec.get("halted_early", False)),
                "halt_reason": str(dispatch_rec.get("halt_reason") or ""),
                "fast_tracking": fast_track_out,
            }

        return _on_chunk, _finalize

    def _dispatch_guarded(
        self,
        actions: np.ndarray,
        *,
        cmd_id: str,
        tool_name: str,
        meta: Mapping[str, Any],
        post_commanded_grippers: Mapping[str, float] | None = None,
        post_commanded_arm_q: Mapping[str, np.ndarray] | None = None,
        trim_fn: Callable[[RoboDojoEpisodeHandle], np.ndarray | None] | None = None,
        monitor_arm: str | None = None,
        guard_mode: str | None = None,
        expect_held: bool = False,
        stop_on_hard_abort: bool = True,
    ) -> dict[str, Any]:
        ep = self.active_episode
        start_tick = ep.tick
        self._command_ledger[cmd_id] = {
            "command_id": cmd_id,
            "tool": tool_name,
            "episode_id": ep.episode_id,
            "start_tick": start_tick,
            "planned_frames": int(len(actions)),
            "status": "in_flight",
            **dict(meta),
        }
        final_arm_cmd = dict(post_commanded_arm_q) if post_commanded_arm_q else {}
        on_chunk = None
        finalize_mon = None
        chunk_sz = 15
        if monitor_arm is not None and (guard_mode is not None or expect_held):
            on_chunk, finalize_mon = self._build_chunk_monitor(
                ep,
                arm=monitor_arm,
                guard_mode=guard_mode,
                expect_held=expect_held,
                stop_on_hard_abort=stop_on_hard_abort,
            )
            chunk_sz = 5
        try:
            receipt = ep.dispatch_actions(actions, request_prefix=cmd_id, chunk_size=chunk_sz, on_chunk=on_chunk)
            if (
                trim_fn is not None
                and not receipt.get("halted_early")
                and not (ep.terminated or ep.truncated)
                and ep.tick + 8 < int(ep.meta["max_episode_steps"])
            ):
                trim_actions = trim_fn(ep)
                if trim_actions is not None and len(trim_actions) > 0:
                    trim_rec = ep.dispatch_actions(trim_actions, request_prefix=f"{cmd_id}-trim")
                    for idx_a, a_name in enumerate(ARMS):
                        if a_name in final_arm_cmd:
                            final_arm_cmd[a_name] = trim_actions[-1, 7 * idx_a : 7 * idx_a + 6].astype(float).copy()
                    receipt = {
                        **receipt,
                        "executed_steps": int(receipt["executed_steps"]) + int(trim_rec["executed_steps"]),
                        "step_id": int(trim_rec["step_id"]),
                        "terminated": bool(trim_rec["terminated"]),
                        "truncated": bool(trim_rec["truncated"]),
                    }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            is_infra = self._is_fatal_infra_exc(exc)
            if is_infra:
                self._episode_infra_error = err_msg[:600]
            self._command_ledger[cmd_id].update(
                status="infra_error" if is_infra else "unknown",
                error=err_msg,
                observed_tick=ep.tick,
            )
            self._unreconciled_command_id = cmd_id
            out_err: dict[str, Any] = {
                "status": "unknown",
                "receipt": "unknown",
                "command_id": cmd_id,
                "detail": f"Execution receipt could not be reconciled ({err_msg}). Call query_command_status.",
            }
            if is_infra:
                out_err["infra_error"] = True
            return out_err

        mon_summary = finalize_mon(receipt) if finalize_mon is not None else None
        contact_rec = mon_summary["contact_receipt"] if mon_summary is not None else None
        halted_early = bool(receipt.get("halted_early", False))
        hard_aborted = bool(contact_rec is not None and contact_rec.get("status") == "hard_guard_aborted")

        if post_commanded_grippers:
            for k, v in post_commanded_grippers.items():
                ep.commanded_gripper[k] = float(v)
        if final_arm_cmd:
            st_post = np.asarray(ep.obs["states"], dtype=float)
            for k, q_val in final_arm_cmd.items():
                idx_a = ARMS.index(k)
                q_m = st_post[7 * idx_a : 7 * idx_a + 6]
                if halted_early or hard_aborted:
                    ep.commanded_arm_q[k] = q_m.copy()
                elif float(np.max(np.abs(np.asarray(q_val, dtype=float) - q_m))) <= 0.25:
                    ep.commanded_arm_q[k] = np.asarray(q_val, dtype=float).copy()
                else:
                    ep.commanded_arm_q[k] = q_m.copy()

        ledger_status = "partial_halt" if (halted_early or hard_aborted) else "committed"
        self._command_ledger[cmd_id].update(
            status=ledger_status,
            end_tick=receipt["step_id"],
            executed_steps=receipt["executed_steps"],
            terminated=receipt["terminated"],
            truncated=receipt["truncated"],
            halted_early=halted_early,
            halt_reason=str(receipt.get("halt_reason") or ""),
        )
        rob = self.get_robot_state()
        out: dict[str, Any] = {
            "status": "hard_guard_aborted" if hard_aborted else "ok",
            "receipt": "partial_halt" if (halted_early or hard_aborted) else "committed",
            "command_id": cmd_id,
            "executed_steps": receipt["executed_steps"],
            "step_id": receipt["step_id"],
            "remaining_steps": rob["remaining_steps"],
            "episode_finished": rob["episode_finished"],
            "arms": rob["arms"],
            "halted_early": bool(halted_early),
            "halt_reason": str(receipt.get("halt_reason") or ""),
        }
        if contact_rec is not None:
            out["contact_receipt"] = contact_rec
        if mon_summary is not None and mon_summary.get("held_lost_mid_carry"):
            out["held_lost_mid_carry"] = True
        if mon_summary is not None and mon_summary.get("fast_tracking") is not None:
            out["fast_tracking"] = mon_summary["fast_tracking"]
        return out

    def move_eef(
        self,
        *,
        arm: str,
        x: float,
        y: float,
        z: float,
        in_jaw_yaw_rad: float | None = None,
        max_tilt_rad: float = 0.95,
        gripper: float | None = None,
        gripper_phase: str = "after_move",
        transit_z: float | None = None,
        guard_mode: str | None = None,
        stop_on_hard_abort: bool = True,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished"}
            if guard_mode is not None:
                try:
                    resolve_guard_spec(guard_mode)
                except ValueError as exc:
                    return {"status": "limit_refusal", "violated_limit": str(exc), "physical_steps": 0}
            actions, diag = self.kinematics.plan_arm_trajectory(
                arm=arm,
                obs=ep.obs,
                target_xyz=[x, y, z],
                in_jaw_yaw_rad=in_jaw_yaw_rad,
                max_tilt_rad=max_tilt_rad,
                gripper=gripper,
                commanded_grippers=ep.commanded_gripper,
                commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                transit_z=transit_z,
                gripper_phase=gripper_phase,
            )
            if actions is None:
                return {
                    "status": "limit_refusal",
                    "violated_limit": str(diag["violated_limit"]),
                    "detail": str(diag["violated_limit"]),
                    "physical_steps": 0,
                }
            side = ARMS.index(arm)
            peer_side = 1 - side
            q_cmd_last = actions[-1, 7 * side : 7 * side + 6].astype(float)
            target_yaw = (
                float(in_jaw_yaw_rad)
                if in_jaw_yaw_rad is not None
                else float(diag["target_telemetry"]["in_jaw_yaw_rad"])
            )

            def _integral_trim(cur_ep: RoboDojoEpisodeHandle) -> np.ndarray | None:
                st = np.asarray(cur_ep.obs["states"], dtype=float)
                q_meas = st[7 * side : 7 * side + 6]
                q_peer_meas = st[7 * peer_side : 7 * peer_side + 6]
                root_a = self.kinematics.arm_root(arm, cur_ep.obs)
                root_p = self.kinematics.arm_root(ARMS[peer_side], cur_ep.obs)
                tel = self.kinematics.eef_telemetry(arm, q_meas, root_a)
                err = np.array([x, y, z], dtype=float) - np.asarray(tel["fingertip_xyz_m"], dtype=float)
                err_norm = float(np.linalg.norm(err))
                min_err = 0.011 if float(z) >= self.kinematics.table_z_m + 0.10 else 0.005
                if not (min_err < err_norm <= 0.050):
                    return None
                # Add integral trim onto the commanded Cartesian target implied by q_cmd_last
                cmd_tel = self.kinematics.eef_telemetry(arm, q_cmd_last, root_a)
                comp_xyz = np.asarray(cmd_tel["fingertip_xyz_m"], dtype=float) + np.clip(0.85 * err, -0.025, 0.025)
                comp_xyz[2] = max(self.kinematics.table_z_m + 0.002, float(comp_xyz[2]))
                q_trim, _ = self.kinematics.solve_ik(
                    root_a,
                    comp_xyz,
                    target_yaw,
                    q_seed=q_cmd_last,
                    max_tilt_rad=max_tilt_rad,
                    arm=arm,
                    peer_root_mat=root_p,
                    q_peer=q_peer_meas,
                )
                if q_trim is None or float(np.max(np.abs(q_trim - q_cmd_last))) > 0.14:
                    return None
                ok_trim, _ = self.kinematics.check_config_collision(
                    root_a,
                    q_trim,
                    arm=arm,
                    peer_root_mat=root_p,
                    q_peer=q_peer_meas,
                    self_margin_m=0.001,
                    inter_margin_m=0.020,
                )
                if not ok_trim:
                    return None
                blk = np.repeat(actions[-1:, :], 6, axis=0).astype(np.float32)
                for s_idx in range(4):
                    u = (s_idx + 1) / 4.0
                    w = u * u * (3.0 - 2.0 * u)
                    blk[s_idx, 7 * side : 7 * side + 6] = (q_cmd_last + w * (q_trim - q_cmd_last)).astype(np.float32)
                blk[4:, 7 * side : 7 * side + 6] = q_trim.astype(np.float32)
                return blk

            cid = self._next_command_id(f"move-{arm}", command_id)
            return self._dispatch_guarded(
                actions,
                cmd_id=cid,
                tool_name="move_eef",
                meta={
                    "arm": arm,
                    "target_xyz": [x, y, z],
                    "in_jaw_yaw_rad": in_jaw_yaw_rad,
                    "transit_z": transit_z,
                    "gripper_phase": gripper_phase,
                    "guard_mode": guard_mode,
                },
                post_commanded_grippers={arm: float(gripper)} if gripper is not None else None,
                post_commanded_arm_q={arm: q_cmd_last.copy()},
                trim_fn=_integral_trim,
                monitor_arm=arm if guard_mode is not None else None,
                guard_mode=guard_mode,
                stop_on_hard_abort=bool(stop_on_hard_abort),
            )

    def _choose_adaptive_transit_z(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        arm: str,
        start_xyz: Sequence[float],
        goal_xyz: Sequence[float],
        start_yaw: float,
        goal_yaw: float,
        base_min_z: float,
        explicit_transit_z: float | None = None,
    ) -> tuple[float, dict[str, Any] | None]:
        """Choose an ES-clearance-verified adaptive transit height (avoiding unnecessary 1.01m climbs over clear tabletops)."""
        floor_z = max(float(base_min_z), float(start_xyz[2]), float(goal_xyz[2]) + 0.065)
        if explicit_transit_z is not None:
            cand_z = min(1.015, max(float(explicit_transit_z), floor_z))
        else:
            cand_z = min(1.015, max(floor_z, self.kinematics.table_z_m + 0.165))
        swept_verdict: dict[str, Any] | None = None
        if not self.es_bridge.available:
            if explicit_transit_z is None:
                cand_z = min(1.015, max(cand_z, self.kinematics.table_z_m + 0.215))
            return cand_z, None
        try:
            self._sync_evidencescene(ep)
            if not self.es_bridge.has_ingested:
                if explicit_transit_z is None:
                    cand_z = min(1.015, max(cand_z, self.kinematics.table_z_m + 0.215))
                return cand_z, None
            caps_tr = build_arx_x5_swept_capsules(
                jaw_axis_world=None,
                open_width_m=max(0.020, float(ep.commanded_gripper[arm]) * 0.088),
            )
            robot_caps_tr = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
            for _ in range(4):
                tr_wps = [
                    eef_yaw_pose_se3([float(start_xyz[0]), float(start_xyz[1]), cand_z], float(start_yaw)),
                    eef_yaw_pose_se3([float(goal_xyz[0]), float(goal_xyz[1]), cand_z], float(goal_yaw)),
                ]
                swept_verdict = self.es_bridge.check_swept_clearance(
                    tr_wps,
                    capsules=caps_tr,
                    effector_id=arm,
                    exclude_support_plane_m=0.012,
                    support_plane_z_m=float(self.kinematics.table_z_m),
                    robot_link_capsules_world=robot_caps_tr or None,
                    unknown_policy="conservative",
                    step_m=0.012,
                )
                if swept_verdict.get("decision") == "blocked" and cand_z < 1.005:
                    cand_z = min(1.015, cand_z + 0.035)
                else:
                    break
        except Exception:
            swept_verdict = None
        return cand_z, swept_verdict

    def sweep_eef(
        self,
        *,
        arm: str,
        waypoints_xyz: Sequence[Sequence[float]],
        in_jaw_yaw_rad: float | None = None,
        max_tilt_rad: float = 0.95,
        gripper: float | None = None,
        guard_mode: str = "sliding_align",
        stop_on_hard_abort: bool = True,
        approach_z: float | None = None,
        retract_z: float | None = None,
        retract_backoff_m: float = 0.09,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """Task-neutral smooth multi-waypoint Cartesian sweep/slide with optional single-call `approach_z` and fast `retract_z`."""
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            if arm not in ARMS:
                return {"status": "limit_refusal", "violated_limit": f"invalid_arm: {arm!r}", "physical_steps": 0}
            user_pts = [list(map(float, wp)) for wp in (waypoints_xyz or ())]
            if not (1 <= len(user_pts) <= 16) or any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in user_pts):
                return {
                    "status": "limit_refusal",
                    "violated_limit": "waypoints_xyz must contain 1..16 finite [x, y, z] waypoints",
                    "physical_steps": 0,
                }
            approach_target_z: float | None = None
            if approach_z is not None:
                az = float(approach_z)
                if not math.isfinite(az):
                    return {"status": "limit_refusal", "violated_limit": "approach_z must be finite", "physical_steps": 0}
                approach_target_z = min(1.015, max(az, user_pts[0][2] + 0.04))
            retract_target_z: float | None = None
            backoff_m = float(retract_backoff_m)
            if not math.isfinite(backoff_m) or backoff_m < 0.0 or backoff_m > 0.25:
                return {
                    "status": "limit_refusal",
                    "violated_limit": "retract_backoff_m must be finite in [0.0, 0.25]",
                    "physical_steps": 0,
                }
            if retract_z is not None:
                rz = float(retract_z)
                if not math.isfinite(rz):
                    return {"status": "limit_refusal", "violated_limit": "retract_z must be finite", "physical_steps": 0}
                if rz > user_pts[-1][2] + 0.005:
                    retract_target_z = min(1.015, rz)
            try:
                resolve_guard_spec(guard_mode)
            except ValueError as exc:
                return {"status": "limit_refusal", "violated_limit": str(exc), "physical_steps": 0}
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished", "physical_steps": 0}

            side = ARMS.index(arm)
            peer_side = 1 - side
            peer_arm = ARMS[peer_side]
            state = np.asarray(ep.obs["states"], dtype=float)
            q_cur = state[7 * side : 7 * side + 6].copy()
            q_peer = state[7 * peer_side : 7 * peer_side + 6].copy()
            cmd_q_map = getattr(ep, "commanded_arm_q", None) or {}
            if peer_arm in cmd_q_map:
                q_pc = np.asarray(cmd_q_map[peer_arm], dtype=float)
                if q_pc.shape == (6,) and float(np.max(np.abs(q_pc - q_peer))) <= 0.22:
                    q_peer = q_pc.copy()
            root_a = self.kinematics.arm_root(arm, ep.obs)
            root_p = self.kinematics.arm_root(peer_arm, ep.obs)
            cur_tel = self.kinematics.eef_telemetry(arm, q_cur, root_a)
            p_prev = np.asarray(cur_tel["fingertip_xyz_m"], dtype=float)
            yaw_goal = float(cur_tel["in_jaw_yaw_rad"]) if in_jaw_yaw_rad is None else wrap_angle_rad(float(in_jaw_yaw_rad))
            grip_now = float(ep.commanded_gripper[arm])
            grip_peer = float(ep.commanded_gripper[peer_arm])
            grip_target = grip_now if gripper is None else float(gripper)
            if not (0.0 <= grip_target <= 1.0):
                return {"status": "limit_refusal", "violated_limit": f"gripper_range: {grip_target}", "physical_steps": 0}

            # Build tagged waypoint plan: optional free-space approach -> controlled contact sweep -> fast free-space retract
            tagged_pts: list[tuple[list[float], str]] = []
            if approach_target_z is not None:
                ap_z = min(1.015, max(approach_target_z, float(p_prev[2])))
                if float(p_prev[2]) < ap_z - 0.008:
                    tagged_pts.append(([float(p_prev[0]), float(p_prev[1]), ap_z], "free"))
                if math.hypot(user_pts[0][0] - float(p_prev[0]), user_pts[0][1] - float(p_prev[1])) > 0.010:
                    tagged_pts.append(([user_pts[0][0], user_pts[0][1], ap_z], "free"))
                tagged_pts.append((user_pts[0], "touchdown"))
                for wp in user_pts[1:]:
                    tagged_pts.append((wp, "contact"))
            else:
                for wp in user_pts:
                    tagged_pts.append((wp, "contact"))

            if retract_target_z is not None:
                tagged_pts.append(([user_pts[-1][0], user_pts[-1][1], retract_target_z], "free"))

            # Optional base-ward XY backoff after vertical retract_z so wrist clears overhead cam_high view
            retract_backoff_xyz: list[float] | None = None
            if retract_target_z is not None and backoff_m > 0.005:
                end_xy = np.asarray(user_pts[-1][:2], dtype=float)
                base_xy = np.asarray(root_a[:2, 3], dtype=float)
                to_base = base_xy - end_xy
                dist_base = float(np.linalg.norm(to_base))
                if dist_base > 0.04:
                    u_base = to_base / dist_base
                    for scale in (1.0, 0.6):
                        step_b = min(backoff_m * scale, max(0.0, dist_base - 0.10))
                        if step_b < 0.02:
                            continue
                        cand_xy = end_xy + step_b * u_base
                        cand_xy[0] = float(max(-0.50, min(0.50, cand_xy[0])))
                        cand_xy[1] = float(max(-0.35, min(0.24, cand_xy[1])))
                        cand_xyz = [float(cand_xy[0]), float(cand_xy[1]), float(retract_target_z)]
                        q_bk, _ = self.kinematics.solve_ik(
                            root_a,
                            cand_xyz,
                            yaw_goal,
                            q_seed=q_cur,
                            max_tilt_rad=float(max_tilt_rad),
                            pos_tol_m=0.005,
                            arm=arm,
                            peer_root_mat=root_p,
                            q_peer=q_peer,
                        )
                        if q_bk is not None:
                            tagged_pts.append((cand_xyz, "free"))
                            retract_backoff_xyz = [round(v, 4) for v in cand_xyz]
                            break

            all_q: list[np.ndarray] = []
            q_prev = q_cur.copy()
            for wp_idx, (wp, seg_kind) in enumerate(tagged_pts):
                p_next = np.asarray(wp, dtype=float)
                dist_m = float(np.linalg.norm(p_next - p_prev))
                via_step = 0.035 if seg_kind == "free" else 0.025
                n_via = max(1, int(math.ceil(dist_m / via_step)))
                q_knots = [q_prev.copy()]
                for k in range(1, n_via + 1):
                    pk = p_prev + (k / n_via) * (p_next - p_prev)
                    qk, diag = self.kinematics.solve_ik(
                        root_a,
                        pk,
                        yaw_goal,
                        q_seed=q_knots[-1],
                        max_tilt_rad=max_tilt_rad,
                        pos_tol_m=0.005 if k == n_via else 0.010,
                        arm=arm,
                        peer_root_mat=root_p,
                        q_peer=q_peer,
                    )
                    if qk is None:
                        return {
                            "status": "limit_refusal",
                            "violated_limit": f"waypoint_{wp_idx}:{diag.get('reason', 'unreachable_ik')}",
                            "detail": str(diag.get("reason", "unreachable_ik")),
                            "physical_steps": 0,
                        }
                    q_knots.append(qk)
                seg_dqs = [max(1e-5, float(np.max(np.abs(qb - qa)))) for qa, qb in zip(q_knots[:-1], q_knots[1:])]
                total_linf = float(sum(seg_dqs))
                if seg_kind == "free":
                    steps_seg = max(3, int(math.ceil(max(total_linf / 0.165, dist_m / 0.028))))
                elif seg_kind == "touchdown":
                    steps_seg = max(3, int(math.ceil(max(total_linf / 0.115, dist_m / 0.017))))
                else:
                    steps_seg = max(3, int(math.ceil(max(total_linf / 0.075, dist_m / 0.0105))))
                cum = np.r_[0.0, np.cumsum(seg_dqs)]
                u_knots = cum / max(1e-8, cum[-1])
                arr_k = np.asarray(q_knots, dtype=float)
                for s_i in range(1, steps_seg + 1):
                    tau = s_i / steps_seg
                    idx_k = min(len(seg_dqs) - 1, max(0, int(np.searchsorted(u_knots, tau, side="right")) - 1))
                    denom = max(1e-8, float(u_knots[idx_k + 1] - u_knots[idx_k]))
                    loc_u = max(0.0, min(1.0, (tau - float(u_knots[idx_k])) / denom))
                    q_s = arr_k[idx_k] + loc_u * (arr_k[idx_k + 1] - arr_k[idx_k])
                    all_q.append(q_s)
                p_prev = p_next
                q_prev = q_knots[-1]

            arm_path = np.asarray(all_q, dtype=float)
            stride = max(1, len(arm_path) // 24)
            for idx_c in sorted(set([0, len(arm_path) - 1, *range(0, len(arm_path), stride)])):
                ok_c, reason_c = self.kinematics.check_config_collision(
                    root_a,
                    arm_path[idx_c],
                    arm=arm,
                    peer_root_mat=root_p,
                    q_peer=q_peer,
                    self_margin_m=0.001,
                    inter_margin_m=0.020,
                )
                if not ok_c:
                    return {
                        "status": "limit_refusal",
                        "violated_limit": f"{reason_c} at sample {idx_c}",
                        "physical_steps": 0,
                    }

            full_actions = np.repeat(state[None, :], len(arm_path), axis=0).astype(np.float32)
            full_actions[:, 7 * side : 7 * side + 6] = arm_path.astype(np.float32)
            full_actions[:, 7 * peer_side : 7 * peer_side + 6] = q_peer.astype(np.float32)
            full_actions[:, 7 * side + 6] = grip_target
            full_actions[:, 7 * peer_side + 6] = grip_peer
            # When using single-call `approach_z`, pre-ramp gripper BEFORE descending near objects
            if approach_target_z is not None and gripper is not None and abs(grip_target - grip_now) > 0.05:
                g_pre = np.repeat(state[None, :], 6, axis=0).astype(np.float32)
                g_pre[:, 7 * side : 7 * side + 6] = q_cur.astype(np.float32)
                g_pre[:, 7 * peer_side : 7 * peer_side + 6] = q_peer.astype(np.float32)
                g_pre[:, 7 * peer_side + 6] = grip_peer
                for gi in range(6):
                    g_pre[gi, 7 * side + 6] = grip_now + ((gi + 1) / 6.0) * (grip_target - grip_now)
                full_actions = np.vstack([g_pre, full_actions])
            settle_n = 2 if retract_target_z is not None else 4
            settle = np.repeat(full_actions[-1:, :], settle_n, axis=0)
            full_actions = np.vstack([full_actions, settle])

            cid = self._next_command_id(f"sweep-{arm}", command_id)
            return self._dispatch_guarded(
                full_actions,
                cmd_id=cid,
                tool_name="sweep_eef",
                meta={
                    "arm": arm,
                    "waypoint_count": len(tagged_pts),
                    "guard_mode": guard_mode,
                    "approach_z": approach_target_z,
                    "retract_backoff_xyz_m": retract_backoff_xyz,
                },
                post_commanded_grippers={arm: grip_target} if gripper is not None else None,
                post_commanded_arm_q={arm: arm_path[-1].copy()},
                monitor_arm=arm,
                guard_mode=guard_mode,
                stop_on_hard_abort=bool(stop_on_hard_abort),
            )

    def set_gripper(
        self,
        *,
        arm: str,
        open_ratio: float,
        hold_steps: int = 10,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            if arm not in ARMS:
                return {"status": "limit_refusal", "violated_limit": f"invalid_arm: {arm!r}"}
            ratio = float(open_ratio)
            if not (0.0 <= ratio <= 1.0):
                return {"status": "limit_refusal", "violated_limit": f"gripper_range: {ratio} not in [0.0, 1.0]"}
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished"}

            side = ARMS.index(arm)
            peer_side = 1 - side
            peer_arm = ARMS[peer_side]
            state = np.asarray(ep.obs["states"], dtype=np.float32)
            hold_row = state.copy()
            cmd_q_map = getattr(ep, "commanded_arm_q", None) or {}
            for idx_a, a_name in enumerate(ARMS):
                if a_name in cmd_q_map:
                    q_c = np.asarray(cmd_q_map[a_name], dtype=np.float32)
                    q_m = state[7 * idx_a : 7 * idx_a + 6]
                    if q_c.shape == (6,) and float(np.max(np.abs(q_c - q_m))) <= 0.22:
                        hold_row[7 * idx_a : 7 * idx_a + 6] = q_c
            cur_g = float(ep.commanded_gripper[arm])
            ramp_n = 10
            hold_n = max(4, min(25, int(hold_steps)))
            block = np.repeat(hold_row[None, :], ramp_n + hold_n, axis=0)
            block[:, 7 * peer_side + 6] = float(ep.commanded_gripper[peer_arm])
            for i in range(ramp_n):
                block[i, 7 * side + 6] = cur_g + ((i + 1) / ramp_n) * (ratio - cur_g)
            block[ramp_n:, 7 * side + 6] = ratio

            cid = self._next_command_id(f"grip-{arm}", command_id)
            return self._dispatch_guarded(
                block,
                cmd_id=cid,
                tool_name="set_gripper",
                meta={"arm": arm, "open_ratio": ratio, "hold_steps": hold_n},
                post_commanded_grippers={arm: ratio},
            )

    def go_home(self, *, transit_z: float = 0.92, command_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished"}

            # Open grippers and lift if near the table before smoothly returning both arms to home_state
            state = np.asarray(ep.obs["states"], dtype=np.float32)
            home = ep.home_state.copy()
            home[[6, 13]] = 1.0
            blocks: list[np.ndarray] = []

            if float(np.min(state[[6, 13]])) < 0.95:
                open_blk = np.repeat(state[None, :], 6, axis=0)
                for i in range(6):
                    a = (i + 1) / 6.0
                    open_blk[i, 6] = state[6] + a * (1.0 - state[6])
                    open_blk[i, 13] = state[13] + a * (1.0 - state[13])
                blocks.append(open_blk)
                cur = open_blk[-1].copy()
            else:
                cur = state.copy()

            safe_z = min(1.00, max(0.92, float(transit_z)))
            lift_target = cur.copy()
            lift_target[[6, 13]] = 1.0
            need_lift = False
            above_home_target = home.copy()
            need_above_home = False
            for side, arm_name in enumerate(ARMS):
                q_cur = cur[7 * side : 7 * side + 6]
                q_home_arm = home[7 * side : 7 * side + 6]
                root = self.kinematics.arm_root(arm_name, ep.obs)
                tel = self.kinematics.eef_telemetry(arm_name, q_cur, root)
                home_tel = self.kinematics.eef_telemetry(arm_name, q_home_arm, root)
                fxyz = tel["fingertip_xyz_m"]
                hxyz = home_tel["fingertip_xyz_m"]
                xy_disp = math.hypot(float(fxyz[0]) - float(hxyz[0]), float(fxyz[1]) - float(hxyz[1]))
                if float(fxyz[2]) < safe_z - 0.015 and xy_disp > 0.025:
                    q_up, _ = self.kinematics.solve_ik(
                        root,
                        [float(fxyz[0]), float(fxyz[1]), safe_z],
                        float(tel["in_jaw_yaw_rad"]),
                        q_seed=q_cur,
                    )
                    if q_up is not None:
                        lift_target[7 * side : 7 * side + 6] = q_up.astype(np.float32)
                        need_lift = True
                if xy_disp > 0.035 and safe_z > float(hxyz[2]) + 0.015:
                    q_ah, _ = self.kinematics.solve_ik(
                        root,
                        [float(hxyz[0]), float(hxyz[1]), safe_z],
                        float(home_tel["in_jaw_yaw_rad"]),
                        q_seed=q_home_arm,
                    )
                    if q_ah is not None:
                        above_home_target[7 * side : 7 * side + 6] = q_ah.astype(np.float32)
                        need_above_home = True

            def _append_interp(src_vec: np.ndarray, dst_vec: np.ndarray) -> np.ndarray:
                dq_step = float(
                    np.max(
                        np.abs(
                            dst_vec[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
                            - src_vec[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
                        )
                    )
                )
                n_s = max(4, int(math.ceil(1.30 * dq_step / 0.175)))
                blk = np.repeat(src_vec[None, :], n_s, axis=0)
                for s_i in range(n_s):
                    u = (s_i + 1) / n_s
                    w = u * u * (3.0 - 2.0 * u)
                    blk[s_i] = src_vec + w * (dst_vec - src_vec)
                    blk[s_i, [6, 13]] = 1.0
                return blk

            if need_lift:
                lift_blk = _append_interp(cur, lift_target)
                blocks.append(lift_blk)
                cur = lift_blk[-1].copy()
            if need_above_home:
                ah_blk = _append_interp(cur, above_home_target)
                blocks.append(ah_blk)
                cur = ah_blk[-1].copy()

            ret_blk = _append_interp(cur, home)

            # Screen both arms on return path using sampled clearance details (avoids recursive FCL hang)
            if self.kinematics._native_guard is not None:
                check_path = np.vstack([*blocks, ret_blk]) if blocks else ret_blk
                stride = max(1, len(check_path) // 16)
                for idx in sorted(set([0, len(check_path) - 1, *range(0, len(check_path), stride)])):
                    for sl in (slice(0, 6), slice(7, 13)):
                        det = self.kinematics._native_guard.clearance_details(check_path[idx, sl])
                        if float(det.get("gap_m", 1.0)) <= 0.001:
                            return {"status": "limit_refusal", "violated_limit": f"self_collision_home: gap={det.get('gap_m'):.4f}m"}

            blocks.append(ret_blk)
            blocks.append(np.repeat(home[None, :], 8, axis=0))
            full = np.vstack(blocks).astype(np.float32)
            cid = self._next_command_id("go-home", command_id)
            return self._dispatch_guarded(
                full,
                cmd_id=cid,
                tool_name="go_home",
                meta={"transit_z": transit_z},
                post_commanded_grippers={"left": 1.0, "right": 1.0},
                post_commanded_arm_q={
                    "left": home[0:6].astype(float).copy(),
                    "right": home[7:13].astype(float).copy(),
                },
            )

    def finish_episode(self, *, command_id: str, park_at_home: bool = True) -> dict[str, Any]:
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            cid = self._next_command_id("finish", command_id)
            if cid in self._command_ledger and self._command_ledger[cid].get("status") == "committed":
                return {
                    "status": "ok",
                    "receipt": "already_committed",
                    "command_id": cid,
                    "detail": "Episode was already finalized under this command_id.",
                }
            ep = self.active_episode
            self._command_ledger[cid] = {
                "command_id": cid,
                "tool": "finish_episode",
                "episode_id": ep.episode_id,
                "start_tick": ep.tick,
                "status": "in_flight",
            }
            try:
                final = ep.finish(park_at_home=bool(park_at_home), reason="trax_policy_finish")
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                is_infra = self._is_fatal_infra_exc(exc)
                if is_infra:
                    self._episode_infra_error = err_msg[:600]
                self._command_ledger[cid].update(
                    status="infra_error" if is_infra else "unknown",
                    error=err_msg,
                    observed_tick=ep.tick,
                )
                self._unreconciled_command_id = cid
                out_fin_err: dict[str, Any] = {
                    "status": "unknown",
                    "receipt": "unknown",
                    "command_id": cid,
                    "detail": f"finish_episode outcome unknown ({err_msg}). Call query_command_status.",
                }
                if is_infra:
                    out_fin_err["infra_error"] = True
                return out_fin_err
            self._command_ledger[cid].update(status="committed", end_tick=ep.tick)
            return {
                "status": "ok",
                "receipt": "committed",
                "command_id": cid,
                "episode_id": ep.episode_id,
                "step_id": ep.tick,
                "stationary_ticks": ep.stationary_ticks,
                "terminated": bool(final.get("terminated", ep.terminated)),
                "truncated": bool(final.get("truncated", ep.truncated)),
            }

    def query_command_status(self, command_id: str) -> dict[str, Any]:
        with self._lock:
            cid = str(command_id or "").strip()
            rec = self._command_ledger.get(cid)
            ep = self._episode
            probe_err: str | None = None
            if ep is not None and not ep.finished:
                try:
                    ep.obs = dict(ep._rpc("teacher_observation"))
                except Exception as exc:
                    probe_err = f"{type(exc).__name__}: {exc}"[:600]
                    if self._is_fatal_infra_exc(exc) or self._episode_infra_error is not None:
                        self._episode_infra_error = probe_err
            if probe_err is not None and (self._episode_infra_error is not None or self._is_fatal_infra_exc(RuntimeError(probe_err))):
                self._episode_infra_error = probe_err
                live_tick = ep.tick if ep is not None else None
                base_out = dict(rec) if isinstance(rec, Mapping) else {"command_id": cid, "ledger_state": "not_found"}
                return {
                    **base_out,
                    "status": "infra_error",
                    "receipt": "infra_error",
                    "infra_error": True,
                    "server_reachable": False,
                    "detail": f"Simulator server unreachable during reconciliation ({probe_err}). Abort episode and reconnect.",
                    "live_step_id": live_tick,
                }
            if self._unreconciled_command_id == cid or (rec is None and self._unreconciled_command_id is not None):
                self._unreconciled_command_id = None
            live_tick = ep.tick if ep is not None else None
            if rec is None:
                return {
                    "status": "ok",
                    "receipt": "reconciled",
                    "command_id": cid,
                    "ledger_state": "not_found",
                    "live_step_id": live_tick,
                }
            return {
                "status": "ok",
                "receipt": "reconciled",
                **rec,
                "live_step_id": live_tick,
            }

    def reset_task(self, task_id: str | None = None, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._published_panel_mode:
                return {
                    "status": "limit_refusal",
                    "violated_limit": "no_rollback: published panel evaluation allows one fresh episode only",
                }
            req_task = str(task_id or self._active_task_id)
            # Map generic engine default task names to active RoboDojo task unless an explicit RoboDojo task name is passed
            if req_task in ("pick_and_place_zone", "lift_red_object", "place_and_activate_station"):
                req_task = self._active_task_id
            req_seed = self._active_seed if seed is None else int(seed)

            # Reuse already-fresh untouched episode at step_id == 0 to avoid redundant simulator restarts
            if (
                self._episode is not None
                and self._episode.task_id == req_task
                and self._episode.layout_seed == req_seed
                and self._episode.tick == 0
                and not self._episode.finished
                and self._episode_infra_error is None
            ):
                self._unreconciled_command_id = None
                return {
                    "status": "ok",
                    "episode_id": self._episode.episode_id,
                    "task_id": req_task,
                    "seed": req_seed,
                    "step_id": 0,
                    "reused_fresh_reset": True,
                }

            if self._episode is not None:
                if not self._episode.finished:
                    try:
                        self._episode.finish(park_at_home=False, reason="development_reset")
                    except Exception:
                        pass
                prev_ep_frames = self._episode.sim_dir / self._episode.episode_id
                self._episode.close()
                if not self._published_panel_mode and prev_ep_frames.is_dir():
                    import shutil

                    shutil.rmtree(prev_ep_frames, ignore_errors=True)
                self._episode = None

            self._active_task_id = req_task
            self._active_seed = req_seed
            self._command_ledger.clear()
            self._unreconciled_command_id = None
            if self._scene_store is not None:
                self._scene_store.reset(self._scene_store.snapshot().cursor)
            else:
                self._fallback_epoch += 1
                self._fallback_revision = 0
            if self.es_bridge.available:
                self.es_bridge.reset(reason="reset_task")
            self._es_last_ingested_tick = -1
            self._es_prev_ingest_cursor = None
            self._es_latest_ingest_cursor = None
            self._es_latest_fg_2d = []
            self._es_latest_mono_contacts = []
            self._es_latest_tracking_events = []
            self._es_receptacle_baseline_cursors.clear()
            self._es_receptacle_meta.clear()
            self._static_scene_epoch = 0
            self._episode_infra_error = None
            self.vision._planar_templates.clear()
            self.vision._planar_seq = 0
            self.vision._last_detection_masks.clear()
            self.vision.clear_wrist_stereo_history()
            ep = self.active_episode
            return {
                "status": "ok",
                "episode_id": ep.episode_id,
                "task_id": req_task,
                "seed": req_seed,
                "step_id": ep.tick,
                "instruction": str(ep.obs.get("instruction", "")),
            }

    def verify_task(self, task_id: str | None = None) -> dict[str, Any]:
        """Finalize active development episode first, then read upstream RoboDojo native verdict."""
        with self._lock:
            if self._published_panel_mode:
                return {
                    "passed": False,
                    "status": "unverified",
                    "detail": "verify_task is disabled during single-episode published panel runs",
                    "metrics": {},
                }
            ep = self.active_episode
            if not ep.finished:
                # Only hold stationary to horizon if the policy actually dispatched at least one control step
                final = ep.finish(park_at_home=(ep.tick > 0), reason="trax_development_verify")
            else:
                res_file = ep.controller_dir / "result.json" if ep.controller_dir else None
                final = json.loads(res_file.read_bytes())["result"] if (res_file and res_file.is_file()) else {
                    "episode_id": ep.episode_id,
                    "step_id": ep.tick,
                    "success": False,
                    "terminated": ep.terminated,
                    "truncated": ep.truncated,
                }
            verdict_path = ep.sim_dir / "evaluation_outcome.json"
            summary_path = ep.sim_dir / "summary.json"
            if verdict_path.is_file() and summary_path.is_file():
                verdict = json.loads(verdict_path.read_bytes())
                summary = json.loads(summary_path.read_bytes())
                metrics = validated_outcome({"episode_id": ep.episode_id, "result": final}, summary, verdict)
                passed = bool(metrics["native_success"] is True)
                score_val = metrics.get("native_score_100")
                score_txt = f"{float(score_val):.2f}/100" if score_val is not None else "ineligible (not parked at open home to horizon)"
                return {
                    "passed": passed,
                    "status": "verified",
                    "detail": (
                        f"Native RoboDojo verdict: passed={passed}, score={score_txt}, "
                        f"active_ticks={ep.last_skill_tick}, stationary_ticks={ep.stationary_ticks}, "
                        f"status={verdict.get('status')}"
                    ),
                    "metrics": {
                        **metrics,
                        "active_skill_ticks": ep.last_skill_tick,
                        "stationary_ticks": ep.stationary_ticks,
                        "native_status": verdict.get("status"),
                    },
                }
            passed = bool(final.get("success", False))
            return {
                "passed": passed,
                "status": "verified",
                "detail": f"Episode finalized at tick={ep.tick}, success={passed}",
                "metrics": {"native_success": passed, "step_id": ep.tick},
            }

    def plan_receptacle_slots(
        self,
        *,
        receptacle_center_xy_m: Sequence[float],
        receptacle_bbox_xy_m: Sequence[float],
        object_extent_major_m: float,
        object_extent_minor_m: float,
        target_yaw_rad: float,
        receptacle_yaw_rad: float | None = None,
        receptacle_extent_major_m: float | None = None,
        receptacle_extent_minor_m: float | None = None,
        occupied_footprints: Sequence[Mapping[str, Any]] = (),
        wall_margin_ratio: float = 0.19,
        min_clearance_m: float = 0.008,
        top_k: int = 4,
    ) -> dict[str, Any]:
        """Category-agnostic 2D oriented-footprint receptacle packing solver (`world_model_contract`)."""
        from sira.world_model_contract import plan_oriented_receptacle_slots

        return plan_oriented_receptacle_slots(
            receptacle_center_xy_m=receptacle_center_xy_m,
            receptacle_bbox_xy_m=receptacle_bbox_xy_m,
            object_extent_major_m=object_extent_major_m,
            object_extent_minor_m=object_extent_minor_m,
            target_yaw_rad=target_yaw_rad,
            receptacle_yaw_rad=receptacle_yaw_rad,
            receptacle_extent_major_m=receptacle_extent_major_m,
            receptacle_extent_minor_m=receptacle_extent_minor_m,
            occupied_footprints=occupied_footprints,
            wall_margin_ratio=wall_margin_ratio,
            min_clearance_m=min_clearance_m,
            top_k=top_k,
        )

    def triangulate_stereo_point(
        self,
        uv_a_px: Sequence[float],
        camera_a: str,
        uv_b_px: Sequence[float],
        camera_b: str,
        *,
        max_skew_m: float = 0.035,
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            return self.vision.triangulate_stereo_point(
                ep.obs, uv_a_px, camera_a, uv_b_px, camera_b, max_skew_m=max_skew_m
            )

    def measure_region_3d(
        self,
        bbox_px: Sequence[float],
        *,
        primary_camera: str = "cam_high",
        secondary_camera: str = "auto",
        max_skew_m: float = 0.020,
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            res = self.vision.measure_region_3d(
                ep.obs,
                bbox_px,
                primary_camera=primary_camera,
                secondary_camera=secondary_camera,
                max_skew_m=max_skew_m,
            )
            if self._scene_store is not None:
                cur = self._scene_store.snapshot().cursor
                res = {**res, "cursor": {"scene_id": cur.scene_id, "epoch": cur.epoch, "revision": cur.revision}}
            return res

    def query_object_affordances(
        self,
        bbox_px: Sequence[float],
        *,
        label: str = "",
        intent: str = "grasp",
        avoid_parts: Sequence[str] = (),
        primary_camera: str = "cam_high",
        secondary_camera: str = "auto",
        max_skew_m: float = 0.022,
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            res = self.vision.query_object_affordances(
                ep.obs,
                bbox_px,
                label=label,
                intent=intent,
                avoid_parts=avoid_parts,
                primary_camera=primary_camera,
                secondary_camera=secondary_camera,
                max_skew_m=max_skew_m,
                step_id=int(ep.tick),
            )
            if self._scene_store is not None:
                cur = self._scene_store.snapshot().cursor
                res = {**res, "cursor": {"scene_id": cur.scene_id, "epoch": cur.epoch, "revision": cur.revision}}
            return res

    def estimate_heading_axis(
        self,
        bbox_px: Sequence[float],
        positive_prompts: Sequence[str],
        negative_prompts: Sequence[str],
        *,
        plane_z_offset_m: float = 0.015,
        camera: str = "cam_high",
    ) -> dict[str, Any]:
        with self._lock:
            ep = self.active_episode
            res = self.vision.estimate_heading_axis(
                ep.obs,
                bbox_px,
                positive_prompts,
                negative_prompts,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
            )
            if res.get("status") == "ok" and camera in ep.obs:
                h_im, w_im = np.asarray(ep.obs[camera]).shape[:2]
                roi_spec = build_ambiguous_visual_roi_attachment(
                    {**res, "bbox_xyxy": list(bbox_px)},
                    image_width_px=int(w_im),
                    image_height_px=int(h_im),
                    camera_id=camera,
                    min_confidence=0.30,
                    min_vote_margin=0.18,
                )
                if roi_spec.get("required") and roi_spec.get("crop_bbox_xyxy"):
                    pz = float(self.kinematics.table_z_m + float(plane_z_offset_m))
                    f_xy = res.get("front_end_xy_m")
                    b_xy = res.get("back_end_xy_m")
                    marks: list[dict[str, Any]] = []
                    if isinstance(f_xy, list) and len(f_xy) == 2:
                        marks.append({"world_xyz_m": [float(f_xy[0]), float(f_xy[1]), pz], "label": "F(front)"})
                    if isinstance(b_xy, list) and len(b_xy) == 2:
                        marks.append({"world_xyz_m": [float(b_xy[0]), float(b_xy[1]), pz], "label": "B(back)"})
                    try:
                        ov = self.observe_roi(
                            camera=camera,
                            bbox_px=roi_spec["crop_bbox_xyxy"],
                            zoom=2.5,
                            marks=marks,
                        )
                        res["overlay_rendered"] = bool(ov.get("status") == "ok")
                    except Exception:
                        res["overlay_rendered"] = False
            return res

    def _registered_receptacle_dicts(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rid, rmeta in self._es_receptacle_meta.items():
            bxy = rmeta.get("bounds_xy_m")
            if isinstance(bxy, (list, tuple)) and len(bxy) == 4:
                out.append(
                    {
                        "region_id": str(rid),
                        "bounds_xy_m": [float(v) for v in bxy],
                        "rim_z_m": float(rmeta["rim_z_m"]) if rmeta.get("rim_z_m") is not None else None,
                    }
                )
        return out

    def plan_push_strokes(
        self,
        *,
        points_xy_m: Sequence[Sequence[float]],
        target_xy_m: Sequence[float],
        tool_width_m: float = 0.080,
        approach_backoff_m: float = 0.060,
        follow_through_m: float = 0.020,
        max_strokes: int = 6,
    ) -> dict[str, Any]:
        return plan_linear_push_strokes(
            points_xy_m,
            target_xy_m,
            tool_width_m=tool_width_m,
            approach_backoff_m=approach_backoff_m,
            follow_through_m=follow_through_m,
            max_strokes=max_strokes,
        )

    def _exec_arm_segment_in_composite(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        arm: str,
        target_xyz: Sequence[float],
        in_jaw_yaw_rad: float | None,
        gripper: float | None = None,
        transit_z: float | None = None,
        req_prefix: str,
        apply_trim: bool = False,
        guard_mode: str | None = None,
        expect_held: bool = False,
        stop_on_hard_abort: bool = True,
        max_joint_step_rad: float | None = None,
        is_breakaway: bool = False,
        endpoint_settle_steps: int | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        actions, diag = self.kinematics.plan_arm_trajectory(
            arm=arm,
            obs=ep.obs,
            target_xyz=target_xyz,
            in_jaw_yaw_rad=in_jaw_yaw_rad,
            max_tilt_rad=0.95,
            gripper=gripper,
            commanded_grippers=ep.commanded_gripper,
            commanded_arm_q=getattr(ep, "commanded_arm_q", None),
            transit_z=transit_z,
            max_joint_step_rad=max_joint_step_rad,
            is_breakaway=is_breakaway,
            endpoint_settle_steps=endpoint_settle_steps,
        )
        if actions is None:
            return 0, diag
        side = ARMS.index(arm)
        peer_side = 1 - side
        q_cmd_last = actions[-1, 7 * side : 7 * side + 6].astype(float)
        on_chunk = None
        finalize_mon = None
        chunk_sz = 15
        if guard_mode is not None or expect_held:
            on_chunk, finalize_mon = self._build_chunk_monitor(
                ep,
                arm=arm,
                guard_mode=guard_mode,
                expect_held=expect_held,
                stop_on_hard_abort=stop_on_hard_abort,
            )
            chunk_sz = 5
        rec = ep.dispatch_actions(actions, request_prefix=req_prefix, chunk_size=chunk_sz, on_chunk=on_chunk)
        steps = int(rec["executed_steps"])
        halted_early = bool(rec.get("halted_early", False))
        mon_summary = finalize_mon(rec) if finalize_mon is not None else None

        if (
            apply_trim
            and not halted_early
            and not (ep.terminated or ep.truncated)
            and ep.tick + 8 < int(ep.meta["max_episode_steps"])
        ):
            st = np.asarray(ep.obs["states"], dtype=float)
            q_meas = st[7 * side : 7 * side + 6]
            q_peer_meas = st[7 * peer_side : 7 * peer_side + 6]
            root_a = self.kinematics.arm_root(arm, ep.obs)
            root_p = self.kinematics.arm_root(ARMS[peer_side], ep.obs)
            tel = self.kinematics.eef_telemetry(arm, q_meas, root_a)
            err = np.asarray(target_xyz, dtype=float) - np.asarray(tel["fingertip_xyz_m"], dtype=float)
            err_norm = float(np.linalg.norm(err))
            if 0.005 < err_norm <= 0.045:
                cmd_tel = self.kinematics.eef_telemetry(arm, q_cmd_last, root_a)
                comp_xyz = np.asarray(cmd_tel["fingertip_xyz_m"], dtype=float) + np.clip(0.85 * err, -0.024, 0.024)
                comp_xyz[2] = max(self.kinematics.table_z_m + 0.002, float(comp_xyz[2]))
                tyaw = float(in_jaw_yaw_rad) if in_jaw_yaw_rad is not None else float(diag["target_telemetry"]["in_jaw_yaw_rad"])
                q_trim, _ = self.kinematics.solve_ik(
                    root_a,
                    comp_xyz,
                    tyaw,
                    q_seed=q_cmd_last,
                    max_tilt_rad=0.95,
                    arm=arm,
                    peer_root_mat=root_p,
                    q_peer=q_peer_meas,
                )
                if q_trim is not None and float(np.max(np.abs(q_trim - q_cmd_last))) <= 0.14:
                    ok_t, _ = self.kinematics.check_config_collision(
                        root_a, q_trim, arm=arm, peer_root_mat=root_p, q_peer=q_peer_meas
                    )
                    if ok_t:
                        blk = np.repeat(actions[-1:, :], 6, axis=0).astype(np.float32)
                        for s_idx in range(4):
                            u = (s_idx + 1) / 4.0
                            w = u * u * (3.0 - 2.0 * u)
                            blk[s_idx, 7 * side : 7 * side + 6] = (q_cmd_last + w * (q_trim - q_cmd_last)).astype(np.float32)
                        blk[4:, 7 * side : 7 * side + 6] = q_trim.astype(np.float32)
                        t_rec = ep.dispatch_actions(blk, request_prefix=f"{req_prefix}-trim")
                        steps += int(t_rec["executed_steps"])
                        q_cmd_last = q_trim.copy()

        if gripper is not None:
            ep.commanded_gripper[arm] = float(gripper)
        st_post = np.asarray(ep.obs["states"], dtype=float)
        q_m = st_post[7 * side : 7 * side + 6]
        if halted_early:
            ep.commanded_arm_q[arm] = q_m.copy()
        else:
            ep.commanded_arm_q[arm] = q_cmd_last.copy() if float(np.max(np.abs(q_cmd_last - q_m))) <= 0.25 else q_m.copy()
        return steps, mon_summary

    def _exec_blended_waypoints_in_composite(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        arm: str,
        waypoints: Sequence[Mapping[str, Any]],
        req_prefix: str,
        gripper: float | None = None,
        endpoint_settle_steps: int = 2,
        apply_trim_target: tuple[Sequence[float], float | None] | None = None,
        guard_mode: str | None = None,
        expect_held: bool = False,
        stop_on_hard_abort: bool = True,
        carry_speed_scale: float = 1.0,
    ) -> tuple[int, dict[str, Any] | None]:
        """Execute ONE continuous blended multi-segment trajectory (zero mid-air dead settles)."""
        actions, diag = self.kinematics.plan_blended_waypoint_trajectory(
            arm=arm,
            obs=ep.obs,
            waypoints=waypoints,
            commanded_grippers=ep.commanded_gripper,
            commanded_arm_q=getattr(ep, "commanded_arm_q", None),
            gripper=gripper,
            endpoint_settle_steps=endpoint_settle_steps,
            carry_speed_scale=carry_speed_scale,
        )
        if actions is None:
            return 0, diag
        side = ARMS.index(arm)
        peer_side = 1 - side
        q_cmd_last = actions[-1, 7 * side : 7 * side + 6].astype(float)
        on_chunk = None
        finalize_mon = None
        chunk_sz = 15
        if guard_mode is not None or expect_held:
            on_chunk, finalize_mon = self._build_chunk_monitor(
                ep,
                arm=arm,
                guard_mode=guard_mode,
                expect_held=expect_held,
                stop_on_hard_abort=stop_on_hard_abort,
            )
            chunk_sz = 5
        rec = ep.dispatch_actions(actions, request_prefix=req_prefix, chunk_size=chunk_sz, on_chunk=on_chunk)
        steps = int(rec["executed_steps"])
        halted_early = bool(rec.get("halted_early", False))
        mon_summary = finalize_mon(rec) if finalize_mon is not None else None
        if isinstance(mon_summary, dict):
            mon_summary["blended_diag"] = diag
        elif diag:
            mon_summary = {"blended_diag": diag}

        if (
            apply_trim_target is not None
            and not halted_early
            and not (ep.terminated or ep.truncated)
            and ep.tick + 8 < int(ep.meta["max_episode_steps"])
        ):
            t_xyz, t_yaw = apply_trim_target
            st = np.asarray(ep.obs["states"], dtype=float)
            q_meas = st[7 * side : 7 * side + 6]
            q_peer_meas = st[7 * peer_side : 7 * peer_side + 6]
            root_a = self.kinematics.arm_root(arm, ep.obs)
            root_p = self.kinematics.arm_root(ARMS[peer_side], ep.obs)
            tel = self.kinematics.eef_telemetry(arm, q_meas, root_a)
            err = np.asarray(t_xyz, dtype=float) - np.asarray(tel["fingertip_xyz_m"], dtype=float)
            err_norm = float(np.linalg.norm(err))
            if 0.005 < err_norm <= 0.045:
                cmd_tel = self.kinematics.eef_telemetry(arm, q_cmd_last, root_a)
                comp_xyz = np.asarray(cmd_tel["fingertip_xyz_m"], dtype=float) + np.clip(0.85 * err, -0.024, 0.024)
                comp_xyz[2] = max(self.kinematics.table_z_m + 0.002, float(comp_xyz[2]))
                tyaw = float(t_yaw) if t_yaw is not None else float(diag["target_telemetry"]["in_jaw_yaw_rad"])
                q_trim, _ = self.kinematics.solve_ik(
                    root_a,
                    comp_xyz,
                    tyaw,
                    q_seed=q_cmd_last,
                    max_tilt_rad=0.95,
                    arm=arm,
                    peer_root_mat=root_p,
                    q_peer=q_peer_meas,
                )
                if q_trim is not None and float(np.max(np.abs(q_trim - q_cmd_last))) <= 0.14:
                    ok_t, _ = self.kinematics.check_config_collision(
                        root_a, q_trim, arm=arm, peer_root_mat=root_p, q_peer=q_peer_meas
                    )
                    if ok_t:
                        blk = np.repeat(actions[-1:, :], 5, axis=0).astype(np.float32)
                        for s_idx in range(3):
                            u = (s_idx + 1) / 3.0
                            w = u * u * (3.0 - 2.0 * u)
                            blk[s_idx, 7 * side : 7 * side + 6] = (q_cmd_last + w * (q_trim - q_cmd_last)).astype(np.float32)
                        blk[3:, 7 * side : 7 * side + 6] = q_trim.astype(np.float32)
                        t_rec = ep.dispatch_actions(blk, request_prefix=f"{req_prefix}-trim")
                        steps += int(t_rec["executed_steps"])
                        q_cmd_last = q_trim.copy()

        if gripper is not None:
            ep.commanded_gripper[arm] = float(gripper)
        st_post = np.asarray(ep.obs["states"], dtype=float)
        q_m = st_post[7 * side : 7 * side + 6]
        if halted_early:
            ep.commanded_arm_q[arm] = q_m.copy()
        else:
            ep.commanded_arm_q[arm] = q_cmd_last.copy() if float(np.max(np.abs(q_cmd_last - q_m))) <= 0.25 else q_m.copy()
        return steps, mon_summary

    def _exec_gripper_in_composite(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        arm: str,
        open_ratio: float,
        hold_steps: int | None = None,
        req_prefix: str,
    ) -> int:
        side = ARMS.index(arm)
        peer_side = 1 - side
        peer_arm = ARMS[peer_side]
        state = np.asarray(ep.obs["states"], dtype=np.float32)
        hold_row = state.copy()
        cmd_q_map = getattr(ep, "commanded_arm_q", None) or {}
        for idx_a, a_name in enumerate(ARMS):
            if a_name in cmd_q_map:
                q_c = np.asarray(cmd_q_map[a_name], dtype=np.float32)
                q_m = state[7 * idx_a : 7 * idx_a + 6]
                if q_c.shape == (6,) and float(np.max(np.abs(q_c - q_m))) <= 0.22:
                    hold_row[7 * idx_a : 7 * idx_a + 6] = q_c
        cur_g = float(ep.commanded_gripper[arm])
        g_sched = _gripper_ramp_schedule(cur_g, float(open_ratio), hold_steps=hold_steps)
        block = np.repeat(hold_row[None, :], len(g_sched), axis=0)
        block[:, 7 * peer_side + 6] = float(ep.commanded_gripper[peer_arm])
        block[:, 7 * side + 6] = np.asarray(g_sched, dtype=np.float32)
        rec = ep.dispatch_actions(block, request_prefix=req_prefix)
        ep.commanded_gripper[arm] = float(open_ratio)
        return int(rec["executed_steps"])

    def grasp_object(
        self,
        *,
        arm: str,
        x: float,
        y: float,
        z: float,
        in_jaw_yaw_rad: float,
        lift_z: float | None = None,
        transit_z: float | None = None,
        use_wrist_cam_servo: bool = True,
        head_bbox_px: Sequence[float] | None = None,
        target_query: str | None = None,
        guard_mode: str | None = None,
        grip_guard: str = "non_empty",
        min_aperture_m: float | None = None,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """Closed-loop contact-verified grasp with wrist-camera servo, object-adaptive `grip_guard`, and thin-wall support."""
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            if arm not in ARMS:
                return {"status": "limit_refusal", "violated_limit": f"invalid_arm: {arm!r}", "physical_steps": 0}
            if guard_mode is not None:
                try:
                    resolve_guard_spec(guard_mode)
                except ValueError as exc:
                    return {"status": "limit_refusal", "violated_limit": str(exc), "physical_steps": 0}
            gg_key = str(grip_guard or "non_empty").strip().lower()
            if gg_key not in GRIP_GUARD_MIN_WIDTH_M:
                return {
                    "status": "limit_refusal",
                    "violated_limit": f"invalid_grip_guard: {grip_guard!r} (valid: {sorted(GRIP_GUARD_MIN_WIDTH_M)})",
                    "physical_steps": 0,
                }
            eff_min_ap = (
                max(0.0, float(min_aperture_m))
                if min_aperture_m is not None
                else float(GRIP_GUARD_MIN_WIDTH_M[gg_key])
            )
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished", "physical_steps": 0}

            gx, gy, gz = float(x), float(y), float(z)
            gyaw = wrap_angle_rad(float(in_jaw_yaw_rad))
            side = ARMS.index(arm)
            peer_side = 1 - side
            st_now = np.asarray(ep.obs["states"], dtype=float)
            root_a = self.kinematics.arm_root(arm, ep.obs)
            root_p = self.kinematics.arm_root(ARMS[peer_side], ep.obs)
            cur_g_tel = self.kinematics.eef_telemetry(arm, st_now[7 * side : 7 * side + 6], root_a)
            safe_tr_z, _ = self._choose_adaptive_transit_z(
                ep,
                arm=arm,
                start_xyz=cur_g_tel["fingertip_xyz_m"],
                goal_xyz=[gx, gy, gz],
                start_yaw=float(cur_g_tel["in_jaw_yaw_rad"]),
                goal_yaw=gyaw,
                base_min_z=gz + 0.10,
                explicit_transit_z=transit_z,
            )
            safe_lift_z = min(
                1.015,
                max(
                    float(lift_z) if lift_z is not None else min(safe_tr_z, max(gz + 0.085, self.kinematics.table_z_m + 0.155)),
                    gz + 0.08,
                ),
            )
            hover_z = min(safe_tr_z, max(gz + 0.085, self.kinematics.table_z_m + 0.112))

            # Pre-motion IK & collision verification (0 physical steps on refusal)
            act_hover, diag_hover = self.kinematics.plan_arm_trajectory(
                arm=arm,
                obs=ep.obs,
                target_xyz=[gx, gy, hover_z],
                in_jaw_yaw_rad=gyaw,
                max_tilt_rad=0.95,
                gripper=1.0,
                commanded_grippers=ep.commanded_gripper,
                commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                transit_z=safe_tr_z,
            )
            if act_hover is None:
                return {
                    "status": "limit_refusal",
                    "violated_limit": str(diag_hover["violated_limit"]),
                    "detail": str(diag_hover["violated_limit"]),
                    "physical_steps": 0,
                }
            q_hover_end = act_hover[-1, 7 * side : 7 * side + 6].astype(float)
            q_peer_now = st_now[7 * peer_side : 7 * peer_side + 6]
            q_grasp_chk, diag_g = self.kinematics.solve_ik(
                root_a,
                [gx, gy, gz],
                gyaw,
                q_seed=q_hover_end,
                max_tilt_rad=0.95,
                pos_tol_m=0.0055,
                arm=arm,
                peer_root_mat=root_p,
                q_peer=q_peer_now,
            )
            if q_grasp_chk is None:
                return {
                    "status": "limit_refusal",
                    "violated_limit": str(diag_g.get("reason") or "grasp_ik_unreachable"),
                    "detail": str(diag_g.get("reason") or "grasp_ik_unreachable"),
                    "physical_steps": 0,
                }

            head_uv: list[float] | None = None
            if head_bbox_px is not None and len(head_bbox_px) == 4:
                head_uv = [0.5 * (float(head_bbox_px[0]) + float(head_bbox_px[2])), 0.5 * (float(head_bbox_px[1]) + float(head_bbox_px[3]))]
            elif "cam_high" in ep.obs:
                h_pose, h_K = self.vision.camera_calibration("cam_high", ep.obs)
                uv_proj = _pinhole_project(np.array([gx, gy, gz], dtype=float), h_pose, h_K)
                if uv_proj is not None:
                    head_uv = [float(uv_proj[0]), float(uv_proj[1])]

            cid = self._next_command_id(f"grasp-{arm}", command_id)
            start_tick = ep.tick
            self._command_ledger[cid] = {
                "command_id": cid,
                "tool": "grasp_object",
                "episode_id": ep.episode_id,
                "start_tick": start_tick,
                "status": "in_flight",
                "arm": arm,
                "nominal_xyz": [gx, gy, gz],
            }
            total_steps = 0
            servo_meta: dict[str, Any] = {"refined": False}
            descent_contact: dict[str, Any] | None = None
            try:
                top_face_recovery_attempted = False
                top_face_recovery_shift_xy_m: list[float] | None = None
                blended_approach_done = False
                if (not use_wrist_cam_servo) and not (ep.terminated or ep.truncated):
                    # Continuous blended empty_free approach -> empty_descent in ONE call (zero mid-air settle!)
                    ap_wps: list[dict[str, Any]] = []
                    cur_z0 = float(cur_g_tel["fingertip_xyz_m"][2])
                    if cur_z0 < safe_tr_z - 0.012:
                        ap_wps.append({"xyz": [float(cur_g_tel["fingertip_xyz_m"][0]), float(cur_g_tel["fingertip_xyz_m"][1]), safe_tr_z], "yaw": float(cur_g_tel["in_jaw_yaw_rad"]), "regime": "empty_free"})
                    ap_wps.append({"xyz": [gx, gy, hover_z], "yaw": gyaw, "regime": "empty_free"})
                    ap_wps.append({"xyz": [gx, gy, gz], "yaw": gyaw, "regime": "empty_descent", "pos_tol_m": 0.0055})
                    s_ap, mon_ap = self._exec_blended_waypoints_in_composite(
                        ep,
                        arm=arm,
                        waypoints=ap_wps,
                        gripper=1.0,
                        endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                        apply_trim_target=([gx, gy, gz], gyaw),
                        req_prefix=f"{cid}-approach-descend",
                        guard_mode=guard_mode,
                    )
                    if s_ap > 0:
                        total_steps += s_ap
                        blended_approach_done = True
                        if isinstance(mon_ap, dict) and mon_ap.get("contact_receipt") is not None:
                            descent_contact = mon_ap["contact_receipt"]

                if not blended_approach_done:
                    s1, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[gx, gy, hover_z],
                        in_jaw_yaw_rad=gyaw,
                        gripper=1.0,
                        transit_z=safe_tr_z,
                        endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                        req_prefix=f"{cid}-hover",
                    )
                    total_steps += s1

                    if use_wrist_cam_servo and not (ep.terminated or ep.truncated):
                        servo_meta = self.vision.refine_grasp_with_wrist_cam(
                            ep.obs,
                            arm=arm,
                            nominal_xy_m=[gx, gy],
                            nominal_z_m=gz,
                            nominal_yaw_rad=gyaw,
                            head_uv_px=head_uv,
                            target_query=target_query,
                        )
                        if servo_meta.get("refined"):
                            cand_xy = servo_meta["xy_m"]
                            cand_z = float(servo_meta["z_m"])
                            cand_yaw = float(servo_meta["in_jaw_yaw_rad"])
                            chk_desc, _ = self.kinematics.plan_arm_trajectory(
                                arm=arm,
                                obs=ep.obs,
                                target_xyz=[cand_xy[0], cand_xy[1], cand_z],
                                in_jaw_yaw_rad=cand_yaw,
                                max_tilt_rad=0.95,
                                commanded_grippers=ep.commanded_gripper,
                                commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                                transit_z=None,
                            )
                            if chk_desc is not None:
                                gx, gy, gz, gyaw = float(cand_xy[0]), float(cand_xy[1]), cand_z, cand_yaw

                    if not (ep.terminated or ep.truncated):
                        s2, mon_desc = self._exec_arm_segment_in_composite(
                            ep,
                            arm=arm,
                            target_xyz=[gx, gy, gz],
                            in_jaw_yaw_rad=gyaw,
                            transit_z=None,
                            endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                            req_prefix=f"{cid}-descend",
                            apply_trim=True,
                            guard_mode=guard_mode,
                        )
                        total_steps += s2
                        if isinstance(mon_desc, dict) and mon_desc.get("contact_receipt") is not None:
                            descent_contact = mon_desc["contact_receipt"]

                if not (ep.terminated or ep.truncated):
                    # General tactile + straight-down wrist-cam recovery when an open finger stalls >= 8mm high on a top face
                    st_pre_close = np.asarray(ep.obs["states"], dtype=float)
                    desc_tel = self.kinematics.eef_telemetry(
                        arm, st_pre_close[7 * side : 7 * side + 6], self.kinematics.arm_root(arm, ep.obs)
                    )
                    dz_desc = float(desc_tel["fingertip_xyz_m"][2]) - gz
                    rem_rec = max(0, int(ep.meta["max_episode_steps"]) - ep.tick)
                    allow_top_rec = bool(use_wrist_cam_servo or gg_key in ("rigid_object", "wide_object"))
                    if allow_top_rec and dz_desc >= 0.008 and rem_rec >= 95 and not (ep.terminated or ep.truncated):
                        hover_rec_z = min(safe_tr_z, max(hover_z, float(desc_tel["fingertip_xyz_m"][2]) + 0.105))
                        s_rec_up, _ = self._exec_arm_segment_in_composite(
                            ep,
                            arm=arm,
                            target_xyz=[gx, gy, hover_rec_z],
                            in_jaw_yaw_rad=gyaw,
                            gripper=1.0,
                            transit_z=None,
                            endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                            req_prefix=f"{cid}-rec-hover",
                        )
                        total_steps += s_rec_up
                        rec_meta = self.vision.refine_grasp_with_wrist_cam(
                            ep.obs,
                            arm=arm,
                            nominal_xy_m=[gx, gy],
                            nominal_z_m=gz,
                            nominal_yaw_rad=gyaw,
                            head_uv_px=head_uv,
                            target_query=target_query,
                        )
                        re_descended = False
                        if rec_meta.get("refined") and float(rec_meta.get("xy_shift_m", 0.0)) >= 0.003:
                            cand_r_xy = rec_meta["xy_m"]
                            cand_r_yaw = float(rec_meta["in_jaw_yaw_rad"])
                            # Official SIRA core guard: forbid recovery shifts drifting onto registered receptacle walls!
                            rec_dicts = self._registered_receptacle_dicts()
                            orig_inside_rid: str | None = None
                            for rd in rec_dicts:
                                bx0, bx1, by0, by1 = rd["bounds_xy_m"]
                                if (bx0 + 0.028) < gx < (bx1 - 0.028) and (by0 + 0.028) < gy < (by1 - 0.028):
                                    orig_inside_rid = rd["region_id"]
                                    break
                            rec_filt = filter_recovery_candidates_excluding_receptacles(
                                [[float(cand_r_xy[0]), float(cand_r_xy[1]), gz]],
                                rec_dicts,
                                wall_margin_m=0.028,
                                target_inside_region_id=orig_inside_rid,
                            )
                            rec_safe = bool(rec_filt.get("accepted_count", 0) > 0)
                            chk_rec = None
                            if rec_safe:
                                chk_rec, _ = self.kinematics.plan_arm_trajectory(
                                    arm=arm,
                                    obs=ep.obs,
                                    target_xyz=[cand_r_xy[0], cand_r_xy[1], gz],
                                    in_jaw_yaw_rad=cand_r_yaw,
                                    max_tilt_rad=0.95,
                                    commanded_grippers=ep.commanded_gripper,
                                    commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                                    transit_z=None,
                                )
                            if chk_rec is not None:
                                top_face_recovery_attempted = True
                                top_face_recovery_shift_xy_m = [
                                    round(float(cand_r_xy[0]) - gx, 4),
                                    round(float(cand_r_xy[1]) - gy, 4),
                                ]
                                gx, gy, gyaw = float(cand_r_xy[0]), float(cand_r_xy[1]), cand_r_yaw
                                s_rec_desc, mon_rec = self._exec_arm_segment_in_composite(
                                    ep,
                                    arm=arm,
                                    target_xyz=[gx, gy, gz],
                                    in_jaw_yaw_rad=gyaw,
                                    gripper=1.0,
                                    transit_z=None,
                                    endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                    req_prefix=f"{cid}-rec-descend",
                                    apply_trim=True,
                                    guard_mode=guard_mode,
                                )
                                total_steps += s_rec_desc
                                re_descended = True
                                if isinstance(mon_rec, dict) and mon_rec.get("contact_receipt") is not None:
                                    descent_contact = mon_rec["contact_receipt"]
                        if not re_descended and not (ep.terminated or ep.truncated):
                            s_back, _ = self._exec_arm_segment_in_composite(
                                ep,
                                arm=arm,
                                target_xyz=[gx, gy, gz],
                                in_jaw_yaw_rad=gyaw,
                                gripper=1.0,
                                transit_z=None,
                                endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                req_prefix=f"{cid}-rec-return",
                                apply_trim=True,
                                guard_mode=guard_mode,
                            )
                            total_steps += s_back

                if not (ep.terminated or ep.truncated):
                    total_steps += self._exec_gripper_in_composite(
                        ep,
                        arm=arm,
                        open_ratio=0.0,
                        hold_steps=ROBODOJO_SPEED_POLICY.min_close_hold_ticks,
                        req_prefix=f"{cid}-close",
                    )

                st_pick = np.asarray(ep.obs["states"], dtype=float)
                pick_tel = self.kinematics.eef_telemetry(
                    arm, st_pick[7 * side : 7 * side + 6], self.kinematics.arm_root(arm, ep.obs)
                )
                picked_xyz = [float(v) for v in pick_tel["fingertip_xyz_m"]]
                picked_xy = [picked_xyz[0], picked_xyz[1]]
                picked_yaw = float(pick_tel["in_jaw_yaw_rad"])
                endpoint_residual_m = {
                    "dx_m": round(picked_xyz[0] - gx, 4),
                    "dy_m": round(picked_xyz[1] - gy, 4),
                    "dz_m": round(picked_xyz[2] - gz, 4),
                }
                top_face_blocked = bool(endpoint_residual_m["dz_m"] >= 0.010)
                rob_closed = self.get_robot_state()
                fw_closed = float(rob_closed["arms"][arm]["finger_width_m"])

                if not (ep.terminated or ep.truncated):
                    # Continuous blended breakaway (strict <= 0.060 rad/tick) -> lift (zero mid-lift dead settle!)
                    breakaway_z = min(safe_lift_z, picked_xyz[2] + 0.035)
                    lift_wps: list[dict[str, Any]] = []
                    if breakaway_z > picked_xyz[2] + 0.008:
                        lift_wps.append(
                            {
                                "xyz": [picked_xy[0], picked_xy[1], breakaway_z],
                                "yaw": picked_yaw,
                                "regime": "held_breakaway",
                                "max_joint_step_rad": ROBODOJO_SPEED_POLICY.breakaway_joint_rad_per_tick,
                            }
                        )
                    if safe_lift_z > breakaway_z + 0.008:
                        lift_wps.append(
                            {
                                "xyz": [picked_xy[0], picked_xy[1], safe_lift_z],
                                "yaw": picked_yaw,
                                "regime": "held_carry",
                            }
                        )
                    if lift_wps:
                        s_lift, _ = self._exec_blended_waypoints_in_composite(
                            ep,
                            arm=arm,
                            waypoints=lift_wps,
                            endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                            req_prefix=f"{cid}-breakaway-lift",
                        )
                        if s_lift > 0:
                            total_steps += s_lift
                        else:
                            # Fallback if blended chain failed IK
                            for lw_idx, lw in enumerate(lift_wps):
                                s_fb, _ = self._exec_arm_segment_in_composite(
                                    ep,
                                    arm=arm,
                                    target_xyz=lw["xyz"],
                                    in_jaw_yaw_rad=picked_yaw,
                                    transit_z=None,
                                    max_joint_step_rad=lw.get("max_joint_step_rad"),
                                    is_breakaway=(lw["regime"] == "held_breakaway"),
                                    endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                    req_prefix=f"{cid}-lift-fb{lw_idx}",
                                )
                                total_steps += s_fb

                rob_mid = self.get_robot_state()
                fw_lift = float(rob_mid["arms"][arm]["finger_width_m"])
                # Official SIRA Core lift-slip aperture collapse guard (`sira-owa`): detects tapered/conical
                # object slip (e.g. 55.8mm -> 42.3mm) even while `fw_lift` remains above empty-jaw floor.
                slip_eval = evaluate_lift_slip_stability(
                    fw_closed,
                    fw_lift,
                    min_holding_width_m=0.0 if gg_key == "none" else eff_min_ap,
                    max_holding_width_m=0.085,
                )
                grasp_ok = bool(slip_eval["grasp_verified"])
                carry_scale_map = getattr(ep, "last_grasp_carry_speed_scale", None)
                if isinstance(carry_scale_map, dict):
                    carry_scale_map[arm] = float(slip_eval.get("carry_speed_scale", 1.0))
                # Only auto-reopen on true empty jaws (<= 0.0012 m); never drop a thin grasped rim/wall or half-held object mid-air!
                if (not grasp_ok) and fw_lift <= 0.0012 and not (ep.terminated or ep.truncated):
                    total_steps += self._exec_gripper_in_composite(
                        ep,
                        arm=arm,
                        open_ratio=1.0,
                        hold_steps=ROBODOJO_SPEED_POLICY.min_release_hold_ticks,
                        req_prefix=f"{cid}-reopen",
                    )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                is_infra = self._is_fatal_infra_exc(exc)
                if is_infra:
                    self._episode_infra_error = err_msg[:600]
                self._command_ledger[cid].update(
                    status="infra_error" if is_infra else "unknown",
                    error=err_msg,
                    observed_tick=ep.tick,
                )
                self._unreconciled_command_id = cid
                out_g_err: dict[str, Any] = {
                    "status": "unknown",
                    "receipt": "unknown",
                    "command_id": cid,
                    "detail": f"Execution receipt could not be reconciled ({err_msg}). Call query_command_status.",
                }
                if is_infra:
                    out_g_err["infra_error"] = True
                return out_g_err

            held_entity_id: str | None = None
            tracking_events: list[dict[str, Any]] = []
            if self.es_bridge.available:
                try:
                    if grasp_ok:
                        if not self.es_bridge.has_ingested:
                            self._sync_evidencescene(ep, run_track=False, force=True)
                        held_entity_id = self.es_bridge.mark_effector_held(
                            arm,
                            near_xyz_m=picked_xyz,
                            effector_pose_se3=eef_yaw_pose_se3(picked_xyz, picked_yaw),
                        )
                    sync_g = self._sync_evidencescene(ep, run_track=True, force=True)
                    tracking_events = list(sync_g.get("tracking_events") or [])
                except Exception:
                    pass

            fail_reason = ""
            if not grasp_ok:
                slip_reason = str(slip_eval.get("reason") or "")
                if top_face_blocked:
                    fail_reason = "top_face_blocked_on_descent"
                elif slip_reason.startswith("post_lift_aperture_collapse"):
                    fail_reason = slip_reason
                elif fw_lift > 0.0012:
                    fail_reason = "below_grip_guard_threshold"
                else:
                    fail_reason = "empty_or_slipped_on_lift"

            self._command_ledger[cid].update(
                status="committed",
                end_tick=ep.tick,
                executed_steps=total_steps,
                grasp_verified=grasp_ok,
                grasp_stability=str(slip_eval.get("grasp_stability") or "stable"),
                lift_slip_delta_m=slip_eval.get("lift_slip_delta_m"),
                closed_finger_width_m=round(fw_closed, 4),
                lifted_finger_width_m=round(fw_lift, 4),
                top_face_blocked_during_descent=top_face_blocked,
                terminated=ep.terminated,
                truncated=ep.truncated,
            )
            rob = self.get_robot_state()
            servo_obj_ctr = servo_meta.get("object_center_xy_m") if bool(servo_meta.get("refined")) else None
            out_grasp: dict[str, Any] = {
                "status": "ok",
                "receipt": "committed",
                "command_id": cid,
                "executed_steps": total_steps,
                "grasp_verified": grasp_ok,
                "grasp_stability": str(slip_eval.get("grasp_stability") or "stable"),
                "lift_slip_delta_m": slip_eval.get("lift_slip_delta_m"),
                "lift_slip_ratio": slip_eval.get("lift_slip_ratio"),
                "recommend_regrasp": bool(slip_eval.get("recommend_regrasp", False)),
                "carry_speed_scale": float(slip_eval.get("carry_speed_scale", 1.0)),
                "slip_warning": str(slip_eval.get("warning") or ""),
                "failure_reason": fail_reason,
                "top_face_blocked_during_descent": top_face_blocked,
                "top_face_recovery_attempted": top_face_recovery_attempted,
                "top_face_recovery_shift_xy_m": top_face_recovery_shift_xy_m,
                "grip_guard": gg_key,
                "effective_min_aperture_m": round(eff_min_ap, 4),
                "closed_finger_width_m": round(fw_closed, 4),
                "lifted_finger_width_m": round(fw_lift, 4),
                "endpoint_residual_m": endpoint_residual_m,
                "eef_tilt_rad": float(pick_tel["tilt_from_topdown_rad"]),
                "effective_horizontal_jaw_width_m": float(pick_tel["effective_horizontal_jaw_width_m"]),
                "picked_point_xy_m": [round(picked_xy[0], 4), round(picked_xy[1], 4)],
                "picked_object_center_xy_m": (
                    [round(float(servo_obj_ctr[0]), 4), round(float(servo_obj_ctr[1]), 4)]
                    if isinstance(servo_obj_ctr, (list, tuple)) and len(servo_obj_ctr) == 2
                    else ([round(picked_xy[0], 4), round(picked_xy[1], 4)] if bool(servo_meta.get("refined")) else None)
                ),
                "picked_jaw_yaw_rad": round(picked_yaw, 4),
                "servo_refined": bool(servo_meta.get("refined")),
                "stereo_triangulated": bool(servo_meta.get("stereo_triangulated")),
                "held_entity_id": held_entity_id,
                "tracking_events": tracking_events,
                "step_id": rob["step_id"],
                "remaining_steps": rob["remaining_steps"],
                "episode_finished": rob["episode_finished"],
                "arms": rob["arms"],
            }
            if descent_contact is not None:
                out_grasp["contact_receipt"] = descent_contact
            return out_grasp

    def place_held_object(
        self,
        *,
        arm: str,
        target_center_xy_m: Sequence[float],
        release_z: float,
        target_heading_rad: float | None = None,
        pick_point_xy_m: Sequence[float] | None = None,
        pick_center_xy_m: Sequence[float] | None = None,
        pick_heading_rad: float | None = None,
        pick_jaw_yaw_rad: float | None = None,
        in_jaw_yaw_rad: float | None = None,
        min_rim_z_m: float | None = None,
        transit_z: float | None = None,
        carried_height_m: float = 0.0,
        destination_query: str | None = None,
        destination_region_id: str | None = None,
        verify_destination_before_release: bool = False,
        guard_mode: str = "gentle_touchdown",
        monitor_held_slip: bool = True,
        retreat_to_home_xy: bool = False,
        retreat_mode: str = "auto",
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """SE(2) rigid-body lever-arm compensated transport via `sira.trajectory_blending` & `sira.execution_guards`."""
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            if arm not in ARMS:
                return {"status": "limit_refusal", "violated_limit": f"invalid_arm: {arm!r}", "physical_steps": 0}
            if len(target_center_xy_m) != 2:
                return {"status": "limit_refusal", "violated_limit": "target_center_xy_m_must_be_len_2", "physical_steps": 0}
            rm_key = str(retreat_mode or "auto").strip().lower()
            if rm_key not in ("auto", "home", "local_backoff", "none"):
                return {
                    "status": "limit_refusal",
                    "violated_limit": f"invalid_retreat_mode: {retreat_mode!r} (valid: auto|home|local_backoff|none)",
                    "physical_steps": 0,
                }
            eff_retreat_mode = ("home" if retreat_to_home_xy else "none") if rm_key == "auto" else rm_key
            try:
                resolve_guard_spec(guard_mode)
            except ValueError as exc:
                return {"status": "limit_refusal", "violated_limit": str(exc), "physical_steps": 0}
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished", "physical_steps": 0}

            side = ARMS.index(arm)
            peer_side = 1 - side
            st_now = np.asarray(ep.obs["states"], dtype=float)
            root_a = self.kinematics.arm_root(arm, ep.obs)
            root_p = self.kinematics.arm_root(ARMS[peer_side], ep.obs)
            cur_tel = self.kinematics.eef_telemetry(arm, st_now[7 * side : 7 * side + 6], root_a)
            cur_xyz = [float(v) for v in cur_tel["fingertip_xyz_m"]]
            cur_yaw = float(cur_tel["in_jaw_yaw_rad"])

            # Official SIRA Core SE(2) placement target resolution (`sira-cbh`): supports centered-grasp
            # heading rotation even when `pick_point_xy_m` / `pick_center_xy_m` are omitted, preserves
            # unheaded off-center lever-arm rotation, and fails closed on partial/inconsistent arguments.
            p_jaw_yaw = float(pick_jaw_yaw_rad) if pick_jaw_yaw_rad is not None else cur_yaw
            try:
                if target_heading_rad is not None:
                    se2 = resolve_se2_placement_target(
                        target_center_xy_m=target_center_xy_m,
                        target_heading_rad=float(target_heading_rad),
                        pick_heading_rad=float(pick_heading_rad) if pick_heading_rad is not None else None,
                        pick_jaw_yaw_rad=p_jaw_yaw,
                        pick_point_xy_m=pick_point_xy_m,
                        pick_center_xy_m=pick_center_xy_m,
                    )
                    se2_mode = str(se2["mode"])
                elif pick_point_xy_m is not None and pick_center_xy_m is not None:
                    # Symmetric / unheaded off-center grasp (e.g. rim or handle): preserve exact SE(2) lever arm
                    # under jaw rotation `delta_yaw = drop_yaw - pick_jaw_yaw`.
                    des_yaw = wrap_angle_rad(float(in_jaw_yaw_rad)) if in_jaw_yaw_rad is not None else p_jaw_yaw
                    se2 = compute_se2_rigid_placement(
                        target_center_xy_m=target_center_xy_m,
                        target_heading_rad=des_yaw,
                        pick_point_xy_m=pick_point_xy_m,
                        pick_center_xy_m=pick_center_xy_m,
                        pick_heading_rad=p_jaw_yaw,
                        pick_jaw_yaw_rad=p_jaw_yaw,
                    )
                    se2_mode = "unheaded_off_center"
                else:
                    des_yaw = wrap_angle_rad(float(in_jaw_yaw_rad)) if in_jaw_yaw_rad is not None else cur_yaw
                    se2 = resolve_se2_placement_target(
                        target_center_xy_m=target_center_xy_m,
                        pick_jaw_yaw_rad=des_yaw,
                        pick_point_xy_m=pick_point_xy_m,
                        pick_center_xy_m=pick_center_xy_m,
                    )
                    se2_mode = str(se2["mode"])
            except ValueError as exc:
                return {
                    "status": "limit_refusal",
                    "violated_limit": f"invalid_se2_placement_args: {exc}",
                    "detail": str(exc),
                    "physical_steps": 0,
                }
            drop_x, drop_y = float(se2["drop_fingertip_xy_m"][0]), float(se2["drop_fingertip_xy_m"][1])
            drop_yaw = float(se2["drop_jaw_yaw_rad"]) if se2.get("drop_jaw_yaw_rad") is not None else cur_yaw

            carried_h = max(0.0, min(0.16, float(carried_height_m)))
            eff_rel_z = max(self.kinematics.table_z_m + 0.015, float(release_z))
            # Tall upright container-flap protection: prevent bulky wrist housing (>11 cm above fingertips) colliding with flaps
            if min_rim_z_m is not None and (float(min_rim_z_m) - eff_rel_z) > 0.110:
                eff_rel_z = max(eff_rel_z, float(min_rim_z_m) - 0.105)
            rim_clear_z = (float(min_rim_z_m) if min_rim_z_m is not None else eff_rel_z) + carried_h + 0.020
            safe_tr_z, es_swept_verdict = self._choose_adaptive_transit_z(
                ep,
                arm=arm,
                start_xyz=cur_xyz,
                goal_xyz=[drop_x, drop_y, eff_rel_z],
                start_yaw=cur_yaw,
                goal_yaw=drop_yaw,
                base_min_z=max(eff_rel_z + 0.055, rim_clear_z, cur_xyz[2]),
                explicit_transit_z=transit_z,
            )
            applied_lever_arm_xy_m = [
                round(drop_x - float(target_center_xy_m[0]), 4),
                round(drop_y - float(target_center_xy_m[1]), 4),
            ]

            # Preflight IK + collision verification for high transit & vertical release pose (0 steps on refusal)
            q_peer_now = st_now[7 * peer_side : 7 * peer_side + 6]
            q_hi_chk, diag_hi = self.kinematics.solve_ik(
                root_a,
                [drop_x, drop_y, safe_tr_z],
                drop_yaw,
                q_seed=st_now[7 * side : 7 * side + 6],
                max_tilt_rad=1.35,
                pos_tol_m=0.012,
                arm=arm,
                peer_root_mat=root_p,
                q_peer=q_peer_now,
            )
            if q_hi_chk is None:
                return {
                    "status": "limit_refusal",
                    "violated_limit": str(diag_hi.get("reason") or "drop_transit_ik_unreachable"),
                    "detail": str(diag_hi.get("reason") or "drop_transit_ik_unreachable"),
                    "physical_steps": 0,
                }
            q_rel_chk, diag_rel = self.kinematics.solve_ik(
                root_a,
                [drop_x, drop_y, eff_rel_z],
                drop_yaw,
                q_seed=q_hi_chk,
                max_tilt_rad=0.98,
                pos_tol_m=0.0055,
                arm=arm,
                peer_root_mat=root_p,
                q_peer=q_peer_now,
            )
            if q_rel_chk is None:
                return {
                    "status": "limit_refusal",
                    "violated_limit": str(diag_rel.get("reason") or "drop_release_ik_unreachable"),
                    "detail": str(diag_rel.get("reason") or "drop_release_ik_unreachable"),
                    "physical_steps": 0,
                }

            # Optional baseline destination registration for ES v4.4 `verify_receptacle_stability` (`es-y0l`)
            dest_plane_off = max(0.015, (float(min_rim_z_m) - self.kinematics.table_z_m) if min_rim_z_m is not None else 0.015)
            dest_xy_before: list[float] | None = None
            dest_bbox_before: list[float] | None = None
            dest_q = str(destination_query).strip() if destination_query and str(destination_query).strip() else None
            dest_watch_rid: str | None = None
            if verify_destination_before_release and self.es_bridge.available and "cam_high" in ep.obs:
                if destination_region_id is not None and str(destination_region_id).strip():
                    dest_watch_rid = str(destination_region_id).strip()
                if dest_q:
                    try:
                        d0 = self.vision.detect_objects(ep.obs, [dest_q], plane_z_offset_m=dest_plane_off, camera="cam_high")
                        match_rad = 0.30 if dest_watch_rid is not None else 0.18
                        cands0 = [
                            o
                            for o in (d0.get("objects") or [])
                            if math.hypot(
                                float(o["center_xy_m"][0]) - float(target_center_xy_m[0]),
                                float(o["center_xy_m"][1]) - float(target_center_xy_m[1]),
                            )
                            <= match_rad
                        ]
                        if cands0:
                            best0 = min(
                                cands0,
                                key=lambda o: math.hypot(
                                    float(o["center_xy_m"][0]) - float(target_center_xy_m[0]),
                                    float(o["center_xy_m"][1]) - float(target_center_xy_m[1]),
                                ),
                            )
                            dest_xy_before = [float(best0["center_xy_m"][0]), float(best0["center_xy_m"][1])]
                            dest_bbox_before = [float(v) for v in best0["bbox_px"]]
                            if dest_watch_rid is None:
                                pts_d0 = self.vision.collect_stereo_points_for_bboxes(
                                    ep.obs,
                                    [dest_bbox_before],
                                    primary_camera="cam_high",
                                    max_bboxes=1,
                                    grad_thresh=6.0,
                                    zncc_thresh=0.62,
                                    max_keypoints_per_bbox=96,
                                )
                                if len(pts_d0) >= 12:
                                    self._sync_evidencescene(ep, stereo_points_xyz=pts_d0, force=True)
                                else:
                                    self._sync_evidencescene(ep)
                                m0_bool: np.ndarray | None = None
                                bx0_cx = 0.5 * (dest_bbox_before[0] + dest_bbox_before[2])
                                bx0_cy = 0.5 * (dest_bbox_before[1] + dest_bbox_before[3])
                                for h0 in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                                    h0_bb = h0.get("bbox_xyxy")
                                    h0_m = h0.get("mask_bool_hw")
                                    if h0_bb is not None and len(h0_bb) == 4 and h0_m is not None:
                                        if float(h0_bb[0]) - 14.0 <= bx0_cx <= float(h0_bb[2]) + 14.0 and float(h0_bb[1]) - 14.0 <= bx0_cy <= float(h0_bb[3]) + 14.0:
                                            m0_bool = np.asarray(h0_m, dtype=bool)
                                            break
                                try:
                                    self.es_bridge.register_receptacle(
                                        "__dest_watch",
                                        mode="container" if min_rim_z_m is not None else "surface",
                                        mask_bool_hw=m0_bool,
                                        camera_id="cam_high",
                                        mask_hints=(
                                            ()
                                            if m0_bool is not None
                                            else [{"camera_id": "cam_high", "bbox_xyxy": dest_bbox_before}]
                                        ),
                                        floor_z_m=float(self.kinematics.table_z_m),
                                        rim_z_m=(
                                            float(min_rim_z_m)
                                            if min_rim_z_m is not None
                                            else float(self.kinematics.table_z_m + 0.02)
                                        ),
                                        support_plane_z_m=float(self.kinematics.table_z_m),
                                    )
                                    dest_watch_rid = "__dest_watch"
                                except ValueError:
                                    x0_d, y0_d, x1_d, y1_d = dest_bbox_before
                                    w_pts_d: list[list[float]] = []
                                    for u_c, v_c in ((x0_d, y0_d), (x1_d, y0_d), (x0_d, y1_d), (x1_d, y1_d)):
                                        mp_d = self.vision.measure_pixel(ep.obs, u_c, v_c, camera="cam_high", plane_z_offset_m=0.002)
                                        if mp_d.get("status") == "ok" and len(mp_d.get("world_xyz_m") or ()) == 3:
                                            w_pts_d.append([float(mp_d["world_xyz_m"][0]), float(mp_d["world_xyz_m"][1])])
                                    if len(w_pts_d) == 4:
                                        xs_d = [p[0] for p in w_pts_d]
                                        ys_d = [p[1] for p in w_pts_d]
                                        self.es_bridge.register_receptacle(
                                            "__dest_watch",
                                            mode="surface",
                                            bounds_xy_m=[min(xs_d), max(xs_d), min(ys_d), max(ys_d)],
                                            floor_z_m=float(self.kinematics.table_z_m),
                                            rim_z_m=float(self.kinematics.table_z_m + 0.02),
                                            support_plane_z_m=float(self.kinematics.table_z_m),
                                        )
                                        dest_watch_rid = "__dest_watch"
                    except Exception:
                        dest_xy_before = None
                        dest_bbox_before = None

            cid = self._next_command_id(f"place-{arm}", command_id)
            start_tick = ep.tick
            self._command_ledger[cid] = {
                "command_id": cid,
                "tool": "place_held_object",
                "episode_id": ep.episode_id,
                "start_tick": start_tick,
                "status": "in_flight",
                "arm": arm,
                "drop_fingertip_xy_m": [drop_x, drop_y],
                "effective_release_z_m": eff_rel_z,
                "transit_z_m": safe_tr_z,
            }
            total_steps = 0
            held_until_release = False
            held_lost_mid_carry = False
            released = False
            destination_shift_m = 0.0
            destination_adjusted = False
            destination_unreachable = False
            destination_check_occluded = False
            destination_stability_verdict: dict[str, Any] | None = None
            pre_carry_verified_displaced = False
            contact_receipt: dict[str, Any] | None = None
            region_merge_receipt: dict[str, Any] | None = None
            try:
                # Pre-carry ES v4.4 `verify_receptacle_stability` when `destination_region_id` is already registered:
                # arm is still at the pick site (unobstructed overhead view!) -> catches prior nudges before flying!
                if (
                    verify_destination_before_release
                    and destination_region_id is not None
                    and str(destination_region_id).strip()
                    and dest_watch_rid == str(destination_region_id).strip()
                    and self.es_bridge.available
                    and "cam_high" in ep.obs
                    and not (ep.terminated or ep.truncated)
                ):
                    try:
                        pre_mask_bool: np.ndarray | None = None
                        pre_mask_hints: list[dict[str, Any]] = []
                        pre_stereo_bbox: list[float] | None = None
                        if dest_bbox_before is not None:
                            pre_stereo_bbox = dest_bbox_before
                            b0_cx = 0.5 * (dest_bbox_before[0] + dest_bbox_before[2])
                            b0_cy = 0.5 * (dest_bbox_before[1] + dest_bbox_before[3])
                            for h0 in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                                h0_bb = h0.get("bbox_xyxy")
                                h0_m = h0.get("mask_bool_hw")
                                if h0_bb is not None and len(h0_bb) == 4 and h0_m is not None:
                                    if float(h0_bb[0]) - 14.0 <= b0_cx <= float(h0_bb[2]) + 14.0 and float(h0_bb[1]) - 14.0 <= b0_cy <= float(h0_bb[3]) + 14.0:
                                        pre_mask_bool = np.asarray(h0_m, dtype=bool)
                                        break
                            if pre_mask_bool is None:
                                pre_mask_hints = [{"camera_id": "cam_high", "bbox_xyxy": dest_bbox_before}]
                        else:
                            rmeta_pre = self._es_receptacle_meta.get(dest_watch_rid) or {}
                            if isinstance(rmeta_pre.get("bbox_px"), (list, tuple)) and len(rmeta_pre["bbox_px"]) == 4:
                                pre_stereo_bbox = [float(v) for v in rmeta_pre["bbox_px"]]
                        pts_pre = (
                            self.vision.collect_stereo_points_for_bboxes(
                                ep.obs,
                                [pre_stereo_bbox],
                                primary_camera="cam_high",
                                max_bboxes=1,
                                grad_thresh=6.0,
                                zncc_thresh=0.62,
                                max_keypoints_per_bbox=96,
                            )
                            if pre_stereo_bbox is not None
                            else np.empty((0, 3), dtype=np.float64)
                        )
                        if len(pts_pre) >= 12:
                            self._sync_evidencescene(ep, stereo_points_xyz=pts_pre, force=True)
                        else:
                            self._sync_evidencescene(ep)
                        caps_pre = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
                        pre_stab = self.es_bridge.verify_receptacle_stability(
                            region_id=dest_watch_rid,
                            robot_link_capsules_world=caps_pre or None,
                            mask_bool_hw=pre_mask_bool,
                            camera_id="cam_high",
                            mask_hints=pre_mask_hints,
                            displacement_threshold_m=0.012,
                        )
                        if isinstance(pre_stab, dict):
                            destination_stability_verdict = pre_stab
                            pre_dec = str(pre_stab.get("decision") or "unavailable")
                            if pre_dec == "displaced":
                                disp_pre = pre_stab.get("displacement_xyz_m")
                                if isinstance(disp_pre, (list, tuple)) and len(disp_pre) >= 2:
                                    dx_p, dy_p = float(disp_pre[0]), float(disp_pre[1])
                                    sh_p = math.hypot(dx_p, dy_p)
                                    destination_shift_m = round(sh_p, 4)
                                    pre_carry_verified_displaced = True
                                    if 0.012 < sh_p <= 0.08:
                                        adj_x, adj_y = drop_x + dx_p, drop_y + dy_p
                                        st_pre = np.asarray(ep.obs["states"], dtype=float)
                                        q_peer_pre = st_pre[7 * peer_side : 7 * peer_side + 6]
                                        q_hi_p, _ = self.kinematics.solve_ik(
                                            root_a,
                                            [adj_x, adj_y, safe_tr_z],
                                            drop_yaw,
                                            q_seed=st_pre[7 * side : 7 * side + 6],
                                            max_tilt_rad=0.95,
                                            pos_tol_m=0.012,
                                            arm=arm,
                                            peer_root_mat=root_p,
                                            q_peer=q_peer_pre,
                                        )
                                        q_rel_p = None
                                        if q_hi_p is not None:
                                            q_rel_p, _ = self.kinematics.solve_ik(
                                                root_a,
                                                [adj_x, adj_y, eff_rel_z],
                                                drop_yaw,
                                                q_seed=q_hi_p,
                                                max_tilt_rad=0.98,
                                                pos_tol_m=0.0055,
                                                arm=arm,
                                                peer_root_mat=root_p,
                                                q_peer=q_peer_pre,
                                            )
                                        if q_hi_p is not None and q_rel_p is not None:
                                            drop_x, drop_y = adj_x, adj_y
                                            destination_adjusted = True
                                        else:
                                            destination_unreachable = True
                                    elif sh_p > 0.12:
                                        destination_unreachable = True
                            elif pre_dec == "stable":
                                dn_p = pre_stab.get("displacement_norm_m")
                                if dn_p is not None:
                                    destination_shift_m = round(float(dn_p), 4)
                            elif pre_dec == "occluded":
                                destination_check_occluded = True
                    except Exception:
                        pass

                need_dest_recheck = bool(
                    verify_destination_before_release
                    and dest_watch_rid is not None
                    and not pre_carry_verified_displaced
                    and not destination_unreachable
                    and self.es_bridge.available
                    and "cam_high" in ep.obs
                )
                dyaw = wrap_angle_rad(drop_yaw - cur_yaw)
                # Build ONE continuous blended carry chain (zero mid-air 6-tick dead settles; held_carry yaw cap prevents 180-deg slip!)
                carry_wps: list[dict[str, Any]] = []
                if cur_xyz[2] < safe_tr_z - 0.012:
                    carry_wps.append({"xyz": [cur_xyz[0], cur_xyz[1], safe_tr_z], "yaw": cur_yaw, "regime": "held_carry"})
                if abs(dyaw) > 1.48:
                    mid_yaw = wrap_angle_rad(cur_yaw + 0.5 * dyaw)
                    mid_xy = [0.5 * (cur_xyz[0] + drop_x), 0.5 * (cur_xyz[1] + drop_y)]
                    carry_wps.append({"xyz": [mid_xy[0], mid_xy[1], safe_tr_z], "yaw": mid_yaw, "regime": "held_carry"})
                carry_wps.append({"xyz": [drop_x, drop_y, safe_tr_z], "yaw": drop_yaw, "regime": "held_carry"})

                carry_speed_scale = float(getattr(ep, "last_grasp_carry_speed_scale", {}).get(arm, 1.0))
                descended_in_blend = False
                if not need_dest_recheck and not destination_unreachable and not (ep.terminated or ep.truncated):
                    full_wps = [
                        *carry_wps,
                        {"xyz": [drop_x, drop_y, eff_rel_z], "yaw": drop_yaw, "regime": "held_touchdown", "pos_tol_m": 0.0055},
                    ]
                    s_all, mon_all = self._exec_blended_waypoints_in_composite(
                        ep,
                        arm=arm,
                        waypoints=full_wps,
                        endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                        apply_trim_target=([drop_x, drop_y, eff_rel_z], drop_yaw),
                        req_prefix=f"{cid}-carry-insert",
                        guard_mode=guard_mode,
                        expect_held=bool(monitor_held_slip),
                        carry_speed_scale=carry_speed_scale,
                    )
                    if s_all > 0:
                        total_steps += s_all
                        descended_in_blend = True
                        if isinstance(mon_all, dict):
                            if mon_all.get("contact_receipt") is not None:
                                contact_receipt = mon_all["contact_receipt"]
                            if mon_all.get("held_lost_mid_carry"):
                                held_lost_mid_carry = True

                if not descended_in_blend and not held_lost_mid_carry and not destination_unreachable and not (ep.terminated or ep.truncated):
                    s_tr, mon_tr = self._exec_blended_waypoints_in_composite(
                        ep,
                        arm=arm,
                        waypoints=carry_wps,
                        endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks if need_dest_recheck else 0,
                        req_prefix=f"{cid}-carry",
                        guard_mode="free_transit",
                        expect_held=bool(monitor_held_slip),
                        carry_speed_scale=carry_speed_scale,
                    )
                    if s_tr > 0:
                        total_steps += s_tr
                        if isinstance(mon_tr, dict):
                            if mon_tr.get("contact_receipt") is not None:
                                contact_receipt = mon_tr["contact_receipt"]
                            if mon_tr.get("held_lost_mid_carry"):
                                held_lost_mid_carry = True
                    else:
                        # Sequential fallback if blended carry chain hit IK discontinuity
                        if cur_xyz[2] < safe_tr_z - 0.012:
                            s_up, mon_up = self._exec_arm_segment_in_composite(
                                ep,
                                arm=arm,
                                target_xyz=[cur_xyz[0], cur_xyz[1], safe_tr_z],
                                in_jaw_yaw_rad=cur_yaw,
                                transit_z=None,
                                endpoint_settle_steps=0,
                                req_prefix=f"{cid}-lift",
                                guard_mode="free_transit",
                                expect_held=bool(monitor_held_slip),
                            )
                            total_steps += s_up
                            if isinstance(mon_up, dict) and mon_up.get("held_lost_mid_carry"):
                                held_lost_mid_carry = True
                        if not held_lost_mid_carry:
                            s_tr2, mon_tr2 = self._exec_arm_segment_in_composite(
                                ep,
                                arm=arm,
                                target_xyz=[drop_x, drop_y, safe_tr_z],
                                in_jaw_yaw_rad=drop_yaw,
                                transit_z=None,
                                endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks if need_dest_recheck else 0,
                                req_prefix=f"{cid}-carry-fb",
                                guard_mode="free_transit",
                                expect_held=bool(monitor_held_slip),
                            )
                            total_steps += s_tr2
                            if isinstance(mon_tr2, dict):
                                if mon_tr2.get("contact_receipt") is not None:
                                    contact_receipt = mon_tr2["contact_receipt"]
                                if mon_tr2.get("held_lost_mid_carry"):
                                    held_lost_mid_carry = True

                # Pre-release destination stability check delegated natively to ES v4.4 `verify_receptacle_stability` (`es-y0l`)
                if (
                    need_dest_recheck
                    and dest_watch_rid is not None
                    and not held_lost_mid_carry
                    and not (ep.terminated or ep.truncated)
                ):
                    try:
                        stab_mask_bool: np.ndarray | None = None
                        stab_mask_hints: list[dict[str, Any]] = []
                        stab_bbox_for_stereo: list[float] | None = None
                        if dest_q:
                            d1 = self.vision.detect_objects(ep.obs, [dest_q], plane_z_offset_m=dest_plane_off, camera="cam_high")
                            cands1 = list(d1.get("objects") or [])
                            if cands1:
                                ref_xy1 = dest_xy_before if dest_xy_before is not None else [drop_x, drop_y]
                                best1 = min(
                                    cands1,
                                    key=lambda o: math.hypot(
                                        float(o["center_xy_m"][0]) - ref_xy1[0],
                                        float(o["center_xy_m"][1]) - ref_xy1[1],
                                    ),
                                )
                                bbox1 = best1.get("bbox_px")
                                if isinstance(bbox1, (list, tuple)) and len(bbox1) == 4:
                                    b1_f = [float(v) for v in bbox1]
                                    stab_bbox_for_stereo = b1_f
                                    b1_cx, b1_cy = 0.5 * (b1_f[0] + b1_f[2]), 0.5 * (b1_f[1] + b1_f[3])
                                    for h1 in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                                        h1_bb = h1.get("bbox_xyxy")
                                        h1_m = h1.get("mask_bool_hw")
                                        if h1_bb is not None and len(h1_bb) == 4 and h1_m is not None:
                                            if float(h1_bb[0]) - 14.0 <= b1_cx <= float(h1_bb[2]) + 14.0 and float(h1_bb[1]) - 14.0 <= b1_cy <= float(h1_bb[3]) + 14.0:
                                                stab_mask_bool = np.asarray(h1_m, dtype=bool)
                                                break
                                    if stab_mask_bool is None:
                                        stab_mask_hints = [{"camera_id": "cam_high", "bbox_xyxy": b1_f}]
                        if stab_bbox_for_stereo is None:
                            rmeta_w = self._es_receptacle_meta.get(dest_watch_rid) or {}
                            if isinstance(rmeta_w.get("bbox_px"), (list, tuple)) and len(rmeta_w["bbox_px"]) == 4:
                                stab_bbox_for_stereo = [float(v) for v in rmeta_w["bbox_px"]]
                        pts_d1 = (
                            self.vision.collect_stereo_points_for_bboxes(
                                ep.obs,
                                [stab_bbox_for_stereo],
                                primary_camera="cam_high",
                                max_bboxes=1,
                                grad_thresh=6.0,
                                zncc_thresh=0.62,
                                max_keypoints_per_bbox=96,
                            )
                            if stab_bbox_for_stereo is not None
                            else np.empty((0, 3), dtype=np.float64)
                        )
                        self._sync_evidencescene(
                            ep,
                            stereo_points_xyz=pts_d1 if len(pts_d1) > 0 else None,
                            force=True,
                        )
                        robot_caps_now = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
                        stab_verdict = self.es_bridge.verify_receptacle_stability(
                            region_id=dest_watch_rid,
                            robot_link_capsules_world=robot_caps_now or None,
                            mask_bool_hw=stab_mask_bool,
                            camera_id="cam_high",
                            mask_hints=stab_mask_hints,
                            displacement_threshold_m=0.012,
                        )
                        destination_stability_verdict = stab_verdict if isinstance(stab_verdict, dict) else None
                        stab_dec = str((stab_verdict or {}).get("decision") or "unavailable")
                        if stab_dec == "occluded":
                            destination_check_occluded = True
                        elif stab_dec == "displaced":
                            disp_xyz = (stab_verdict or {}).get("displacement_xyz_m")
                            if isinstance(disp_xyz, (list, tuple)) and len(disp_xyz) >= 2:
                                dx_s, dy_s = float(disp_xyz[0]), float(disp_xyz[1])
                                shift_m = math.hypot(dx_s, dy_s)
                                destination_shift_m = round(shift_m, 4)
                                if 0.012 < shift_m <= 0.08:
                                    adj_x, adj_y = drop_x + dx_s, drop_y + dy_s
                                    st_cur = np.asarray(ep.obs["states"], dtype=float)
                                    q_peer_cur = st_cur[7 * peer_side : 7 * peer_side + 6]
                                    q_adj_hi, _ = self.kinematics.solve_ik(
                                        root_a,
                                        [adj_x, adj_y, safe_tr_z],
                                        drop_yaw,
                                        q_seed=st_cur[7 * side : 7 * side + 6],
                                        max_tilt_rad=0.95,
                                        pos_tol_m=0.012,
                                        arm=arm,
                                        peer_root_mat=root_p,
                                        q_peer=q_peer_cur,
                                    )
                                    q_adj_rel = None
                                    if q_adj_hi is not None:
                                        q_adj_rel, _ = self.kinematics.solve_ik(
                                            root_a,
                                            [adj_x, adj_y, eff_rel_z],
                                            drop_yaw,
                                            q_seed=q_adj_hi,
                                            max_tilt_rad=0.98,
                                            pos_tol_m=0.0055,
                                            arm=arm,
                                            peer_root_mat=root_p,
                                            q_peer=q_peer_cur,
                                        )
                                    if q_adj_hi is not None and q_adj_rel is not None:
                                        s_adj, mon_adj = self._exec_arm_segment_in_composite(
                                            ep,
                                            arm=arm,
                                            target_xyz=[adj_x, adj_y, safe_tr_z],
                                            in_jaw_yaw_rad=drop_yaw,
                                            transit_z=None,
                                            endpoint_settle_steps=0,
                                            req_prefix=f"{cid}-realign",
                                            guard_mode="free_transit",
                                            expect_held=bool(monitor_held_slip),
                                        )
                                        total_steps += s_adj
                                        drop_x, drop_y = adj_x, adj_y
                                        destination_adjusted = True
                                        if isinstance(mon_adj, dict) and mon_adj.get("held_lost_mid_carry"):
                                            held_lost_mid_carry = True
                                    else:
                                        destination_unreachable = True
                                elif shift_m > 0.12:
                                    destination_unreachable = True
                        elif stab_dec == "stable":
                            dn = (stab_verdict or {}).get("displacement_norm_m")
                            if dn is not None:
                                destination_shift_m = round(float(dn), 4)
                    except Exception:
                        pass

                if (not descended_in_blend) and (not held_lost_mid_carry) and (not destination_unreachable) and not (ep.terminated or ep.truncated):
                    s_dn, mon_dn = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[drop_x, drop_y, eff_rel_z],
                        in_jaw_yaw_rad=drop_yaw,
                        transit_z=None,
                        endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                        req_prefix=f"{cid}-insert",
                        apply_trim=True,
                        guard_mode=guard_mode,
                        expect_held=bool(monitor_held_slip),
                    )
                    total_steps += s_dn
                    if isinstance(mon_dn, dict):
                        if mon_dn.get("contact_receipt") is not None:
                            contact_receipt = mon_dn["contact_receipt"]
                        if mon_dn.get("held_lost_mid_carry"):
                            held_lost_mid_carry = True

                rob_pre = self.get_robot_state()
                fw_pre = float(rob_pre["arms"][arm]["finger_width_m"])
                held_until_release = (not held_lost_mid_carry) and (0.0008 < fw_pre < 0.085)

                if not held_lost_mid_carry and not destination_unreachable and not (ep.terminated or ep.truncated):
                    total_steps += self._exec_gripper_in_composite(
                        ep,
                        arm=arm,
                        open_ratio=1.0,
                        hold_steps=ROBODOJO_SPEED_POLICY.min_release_hold_ticks,
                        req_prefix=f"{cid}-release",
                    )
                    released = True

                # Post-release vertical clearout + optional cavity wrist merge + fast empty_free retreat
                need_region_merge = bool(
                    released
                    and destination_region_id
                    and str(destination_region_id).strip()
                    and self.es_bridge.available
                )
                if not destination_unreachable and not (ep.terminated or ep.truncated):
                    st_after = np.asarray(ep.obs["states"], dtype=float)
                    tel_after = self.kinematics.eef_telemetry(arm, st_after[7 * side : 7 * side + 6], root_a)
                    cl_x, cl_y, cl_z = (
                        float(tel_after["fingertip_xyz_m"][0]),
                        float(tel_after["fingertip_xyz_m"][1]),
                        float(tel_after["fingertip_xyz_m"][2]),
                    )
                    ret_wps: list[dict[str, Any]] = []
                    if cl_z < safe_tr_z - 0.012:
                        ret_wps.append({"xyz": [cl_x, cl_y, safe_tr_z], "yaw": drop_yaw, "regime": "empty_free"})

                    # Compute fast local_backoff target (pull 10cm toward arm base at safe_tr_z) or full home pose
                    retreat_goal_wp: dict[str, Any] | None = None
                    if eff_retreat_mode == "home":
                        retreat_goal_wp = {
                            "q": ep.home_state[7 * side : 7 * side + 6].astype(float),
                            "regime": "empty_free",
                        }
                    elif eff_retreat_mode == "local_backoff":
                        base_xy = np.asarray(root_a[:2, 3], dtype=float)
                        to_b = base_xy - np.array([cl_x, cl_y], dtype=float)
                        dist_b = float(np.linalg.norm(to_b))
                        if dist_b > 0.05:
                            step_b = min(0.11, max(0.04, dist_b - 0.12))
                            bk_xy = np.array([cl_x, cl_y], dtype=float) + step_b * (to_b / dist_b)
                            bk_xy[0] = float(max(-0.50, min(0.50, bk_xy[0])))
                            bk_xy[1] = float(max(-0.35, min(0.24, bk_xy[1])))
                            retreat_goal_wp = {
                                "xyz": [float(bk_xy[0]), float(bk_xy[1]), safe_tr_z],
                                "yaw": drop_yaw,
                                "regime": "empty_free",
                            }

                    if not need_region_merge:
                        # Fuse vertical clearout + retreat into ONE continuous empty_free call (zero mid-air pause!)
                        fused_ret = [*ret_wps, *([retreat_goal_wp] if retreat_goal_wp is not None else [])]
                        if fused_ret:
                            s_fr, _ = self._exec_blended_waypoints_in_composite(
                                ep,
                                arm=arm,
                                waypoints=fused_ret,
                                gripper=1.0,
                                endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                req_prefix=f"{cid}-clear-retreat",
                            )
                            if s_fr > 0:
                                total_steps += s_fr
                            else:
                                # Fallback: clearout only, then retreat
                                if ret_wps:
                                    s_out, _ = self._exec_arm_segment_in_composite(
                                        ep,
                                        arm=arm,
                                        target_xyz=[cl_x, cl_y, safe_tr_z],
                                        in_jaw_yaw_rad=drop_yaw,
                                        gripper=1.0,
                                        transit_z=None,
                                        endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                        req_prefix=f"{cid}-clearout",
                                    )
                                    total_steps += s_out
                    else:
                        # Pause briefly above cavity for ES v4.2 close-up stereo merge, then execute fast retreat
                        if ret_wps:
                            s_out, _ = self._exec_arm_segment_in_composite(
                                ep,
                                arm=arm,
                                target_xyz=[cl_x, cl_y, safe_tr_z],
                                in_jaw_yaw_rad=drop_yaw,
                                gripper=1.0,
                                transit_z=None,
                                endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                req_prefix=f"{cid}-clearout",
                            )
                            total_steps += s_out
                        try:
                            region_merge_receipt = self._merge_region_observation_on_ep(
                                ep,
                                region_id=str(destination_region_id).strip(),
                                focus_arm=arm,
                                replace=False,
                            )
                        except Exception:
                            region_merge_receipt = None
                        if retreat_goal_wp is not None and not (ep.terminated or ep.truncated):
                            s_ret, _ = self._exec_blended_waypoints_in_composite(
                                ep,
                                arm=arm,
                                waypoints=[retreat_goal_wp],
                                gripper=1.0,
                                endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                                req_prefix=f"{cid}-retreat",
                            )
                            total_steps += s_ret
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                is_infra = self._is_fatal_infra_exc(exc)
                if is_infra:
                    self._episode_infra_error = err_msg[:600]
                self._command_ledger[cid].update(
                    status="infra_error" if is_infra else "unknown",
                    error=err_msg,
                    observed_tick=ep.tick,
                )
                self._unreconciled_command_id = cid
                out_g_err: dict[str, Any] = {
                    "status": "unknown",
                    "receipt": "unknown",
                    "command_id": cid,
                    "detail": f"Execution receipt could not be reconciled ({err_msg}). Call query_command_status.",
                }
                if is_infra:
                    out_g_err["infra_error"] = True
                return out_g_err

            place_status = "ok"
            if destination_unreachable:
                place_status = "destination_shifted_unreachable"
            elif held_lost_mid_carry:
                place_status = "held_lost_mid_carry"
            carry_scale_map_p = getattr(ep, "last_grasp_carry_speed_scale", None)
            if isinstance(carry_scale_map_p, dict) and (released or held_lost_mid_carry):
                carry_scale_map_p[arm] = 1.0

            place_tracking_events: list[dict[str, Any]] = []
            relocation_verdict: dict[str, Any] | None = None
            held_eid_before_release = self.es_bridge.held_entities.get(arm) if self.es_bridge.available else None
            if self.es_bridge.available:
                try:
                    if released or held_lost_mid_carry:
                        self.es_bridge.mark_effector_released(arm, release_xyz_m=[drop_x, drop_y, eff_rel_z])
                    sync_p = self._sync_evidencescene(ep, run_track=True, force=True)
                    place_tracking_events = list(sync_p.get("tracking_events") or [])
                    if released and destination_region_id and str(destination_region_id).strip():
                        rid_dest = str(destination_region_id).strip()
                        b_cur = (
                            self._es_receptacle_baseline_cursors.get(rid_dest)
                            or self._es_prev_ingest_cursor
                        )
                        robot_caps_r = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
                        relocation_verdict = self.es_bridge.verify_relocation(
                            str(held_eid_before_release or f"dropped_{arm}"),
                            region_id=rid_dest,
                            target_xyz_m=[drop_x, drop_y, eff_rel_z],
                            before_cursor=b_cur,
                            min_added_volume_cm3=3.0,
                            allow_cross_id_association=True,
                            use_merged_region_memory=True,
                            robot_link_capsules_world=robot_caps_r or None,
                        )
                        if (
                            isinstance(relocation_verdict, dict)
                            and relocation_verdict.get("decision") == "verified"
                            and self.es_bridge.latest_cursor is not None
                        ):
                            self.es_bridge.pin_cursor(self.es_bridge.latest_cursor)
                            self._es_receptacle_baseline_cursors[rid_dest] = dict(self.es_bridge.latest_cursor)
                except Exception:
                    pass

            self._command_ledger[cid].update(
                status="committed" if place_status == "ok" else "partial_halt",
                end_tick=ep.tick,
                executed_steps=total_steps,
                held_until_release=held_until_release,
                held_lost_mid_carry=held_lost_mid_carry,
                released=released,
                destination_shift_m=destination_shift_m,
                destination_adjusted=destination_adjusted,
                terminated=ep.terminated,
                truncated=ep.truncated,
            )
            rob = self.get_robot_state()
            halted_early_place = bool(place_status != "ok")
            halt_reason_place = "" if place_status == "ok" else place_status
            out_place: dict[str, Any] = {
                "status": place_status,
                "receipt": "committed" if place_status == "ok" else "partial_halt",
                "command_id": cid,
                "executed_steps": total_steps,
                "halted_early": halted_early_place,
                "halt_reason": halt_reason_place,
                "held_until_release": held_until_release,
                "held_lost_mid_carry": held_lost_mid_carry,
                "released": released,
                "se2_placement_mode": se2_mode,
                "destination_shift_m": destination_shift_m,
                "destination_adjusted": destination_adjusted,
                "destination_check_occluded": destination_check_occluded,
                "destination_stability_verdict": destination_stability_verdict,
                "transit_z_m": round(safe_tr_z, 4),
                "target_center_xy_m": [round(float(target_center_xy_m[0]), 4), round(float(target_center_xy_m[1]), 4)],
                "drop_fingertip_xy_m": [round(drop_x, 4), round(drop_y, 4)],
                "applied_lever_arm_xy_m": applied_lever_arm_xy_m,
                "drop_jaw_yaw_rad": round(drop_yaw, 4),
                "effective_release_z_m": round(eff_rel_z, 4),
                "swept_clearance": es_swept_verdict,
                "region_merge_receipt": region_merge_receipt,
                "relocation_verdict": relocation_verdict,
                "tracking_events": place_tracking_events,
                "step_id": rob["step_id"],
                "remaining_steps": rob["remaining_steps"],
                "episode_finished": rob["episode_finished"],
                "arms": rob["arms"],
            }
            if contact_receipt is not None:
                out_place["contact_receipt"] = contact_receipt
            return out_place

    def observe_roi(
        self,
        *,
        camera: str = "cam_high",
        bbox_px: Sequence[float] | None = None,
        zoom: float = 2.5,
        marks: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        """Read-only zoomed ROI crop preserving full-frame pixel ticks + projected 3D world marks (0 physics steps)."""
        with self._lock:
            ep = self.active_episode
            png_bytes, meta = self.vision.observe_roi_overlay(
                ep.obs,
                camera=camera,
                bbox_px=bbox_px,
                zoom=zoom,
                marks=marks,
            )
            if png_bytes is not None:
                self._latest_overlay_png = png_bytes
                self._latest_overlay_meta = dict(meta)
            return meta

    def preview_motion(
        self,
        *,
        arm: str,
        x: float,
        y: float,
        z: float,
        in_jaw_yaw_rad: float | None = None,
        transit_z: float | None = None,
        gripper: float | None = None,
        gripper_phase: str = "after_move",
        carried_height_m: float = 0.0,
        obstacle_boxes_xyz: Sequence[Sequence[float]] = (),
        exclude_entity_ids: Sequence[str] = (),
        exclude_goal_radius_m: float | None = None,
        render_overlay: bool = True,
    ) -> dict[str, Any]:
        """Paused-world pre-execution trajectory preview: IK/collision/ES4-swept-clearance/table-edge check + 2D overlay + alternatives (0 steps)."""
        with self._lock:
            ep = self.active_episode
            if arm not in ARMS:
                return {"status": "error", "feasible": False, "detail": f"invalid_arm: {arm!r}"}
            side = ARMS.index(arm)
            root_a = self.kinematics.arm_root(arm, ep.obs)
            st_now = np.asarray(ep.obs["states"], dtype=float)
            cur_tel = self.kinematics.eef_telemetry(arm, st_now[7 * side : 7 * side + 6], root_a)
            tyaw = float(cur_tel["in_jaw_yaw_rad"]) if in_jaw_yaw_rad is None else wrap_angle_rad(float(in_jaw_yaw_rad))
            actions, diag = self.kinematics.plan_arm_trajectory(
                arm=arm,
                obs=ep.obs,
                target_xyz=[float(x), float(y), float(z)],
                in_jaw_yaw_rad=tyaw,
                max_tilt_rad=0.95,
                gripper=gripper,
                commanded_grippers=ep.commanded_gripper,
                commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                transit_z=transit_z,
                gripper_phase=gripper_phase,
            )
            rem = max(0, int(ep.meta["max_episode_steps"]) - ep.tick)
            warnings: list[str] = []
            if abs(float(x)) > 0.50 or float(y) < -0.34 or float(y) > 0.23:
                warnings.append(
                    f"near_workspace_or_table_edge: xy=({float(x):.3f}, {float(y):.3f}) close to safe tabletop bounds"
                )
            grip_now = float(ep.commanded_gripper[arm])
            g_phase = str(gripper_phase or "after_move").strip().lower()
            if (
                gripper is not None
                and float(gripper) < grip_now - 0.20
                and g_phase == "after_move"
                and float(z) < self.kinematics.table_z_m + 0.08
            ):
                warnings.append(
                    "open_jaw_descent_before_close: jaws remain wide open (+-44mm) during descent; pass gripper_phase='before_descent' to descend with closed fingers"
                )

            if actions is None:
                # Bisection / candidate search for concrete reachable alternatives (HexaShell-style)
                alts: list[dict[str, Any]] = []
                other_arm = ARMS[1 - side]
                inward_x = float(x) + (-0.04 if arm == "left" else 0.04)
                for label_a, cand_arm, cand_xyz, cand_yaw in (
                    ("yaw_plus_180deg", arm, [float(x), float(y), float(z)], wrap_angle_rad(tyaw + math.pi)),
                    ("shift_toward_shoulder_4cm", arm, [inward_x, float(y), float(z)], tyaw),
                    ("raise_z_3cm", arm, [float(x), float(y), float(z) + 0.03], tyaw),
                    ("raise_z_7cm", arm, [float(x), float(y), float(z) + 0.07], tyaw),
                    ("yaw_plus_90deg", arm, [float(x), float(y), float(z)], wrap_angle_rad(tyaw + math.pi * 0.5)),
                    ("yaw_minus_90deg", arm, [float(x), float(y), float(z)], wrap_angle_rad(tyaw - math.pi * 0.5)),
                    ("other_arm", other_arm, [float(x), float(y), float(z)], tyaw),
                    ("pull_inward_5cm", arm, [float(x) * 0.85, max(-0.28, min(0.18, float(y) * 0.85)), float(z)], tyaw),
                ):
                    a_alt, _ = self.kinematics.plan_arm_trajectory(
                        arm=cand_arm,
                        obs=ep.obs,
                        target_xyz=cand_xyz,
                        in_jaw_yaw_rad=cand_yaw,
                        max_tilt_rad=0.95,
                        gripper=gripper,
                        commanded_grippers=ep.commanded_gripper,
                        commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                        transit_z=transit_z,
                        gripper_phase=gripper_phase,
                    )
                    if a_alt is not None:
                        alts.append(
                            {
                                "kind": label_a,
                                "arm": cand_arm,
                                "xyz_m": [round(v, 4) for v in cand_xyz],
                                "in_jaw_yaw_rad": round(cand_yaw, 4),
                                "planned_steps": int(len(a_alt)),
                            }
                        )
                return {
                    "status": "ok",
                    "feasible": False,
                    "clean": False,
                    "violated_limit": str(diag.get("violated_limit") or "ik_or_collision_unreachable"),
                    "planned_steps": 0,
                    "remaining_steps": rem,
                    "remaining_steps_after": rem,
                    "eef_tilt_rad": None,
                    "effective_horizontal_jaw_width_m": None,
                    "fingertip_z_skew_m": None,
                    "warnings": warnings,
                    "obstacle_hits": [],
                    "swept_clearance": None,
                    "alternatives": alts[:4],
                    "overlay_rendered": False,
                    "overlay_resource_uri": "",
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }

            # Sample planned fingertip trajectory for obstacle clearance & 2D projection
            stride = max(1, len(actions) // 24)
            idxs = sorted(set([0, len(actions) - 1, *range(0, len(actions), stride)]))
            path_xyz: list[list[float]] = []
            end_tel = self.kinematics.eef_telemetry(arm, actions[-1, 7 * side : 7 * side + 6], root_a)
            for idx in idxs:
                tel_i = self.kinematics.eef_telemetry(arm, actions[idx, 7 * side : 7 * side + 6], root_a)
                path_xyz.append([float(v) for v in tel_i["fingertip_xyz_m"]])

            end_tilt = float(end_tel["tilt_from_topdown_rad"])
            eff_horiz_jaw = float(end_tel["effective_horizontal_jaw_width_m"])
            end_z_skew = float(end_tel["fingertip_z_skew_m"])
            if end_tilt > 0.35 and float(z) < self.kinematics.table_z_m + 0.06:
                warnings.append(
                    f"tilted_wrist_shrinks_jaw_opening: tilt={end_tilt:.2f}rad leaves horiz_open={eff_horiz_jaw*1000:.0f}mm, z_skew={end_z_skew*1000:.0f}mm"
                )

            # Check swept hand + carried object volume against caller-supplied 3D obstacle AABBs
            carried_h = max(0.0, min(0.16, float(carried_height_m)))
            obstacle_hits: list[dict[str, Any]] = []
            for b_idx, box in enumerate(obstacle_boxes_xyz or ()):
                if len(box) != 6:
                    continue
                bx0, by0, bz0, bx1, by1, bz1 = [float(v) for v in box]
                for p_i, p in enumerate(path_xyz):
                    # Skip final endpoint proximity (intentional insertion/placement inside destination)
                    if p_i >= len(path_xyz) - 2 and math.hypot(p[0] - float(x), p[1] - float(y)) < 0.04:
                        continue
                    pad_xy = 0.032
                    hand_z_lo = p[2] - carried_h
                    hand_z_hi = p[2] + 0.085
                    if (
                        bx0 - pad_xy <= p[0] <= bx1 + pad_xy
                        and by0 - pad_xy <= p[1] <= by1 + pad_xy
                        and hand_z_lo <= bz1
                        and hand_z_hi >= bz0
                    ):
                        obstacle_hits.append(
                            {
                                "obstacle_index": b_idx,
                                "path_point_xyz_m": [round(v, 4) for v in p],
                                "recommended_transit_z_m": round(min(1.015, bz1 + carried_h + 0.035), 4),
                            }
                        )
                        warnings.append(
                            f"swept_path_intersects_obstacle_{b_idx}: raise transit_z >= {min(1.015, bz1 + carried_h + 0.035):.3f}m"
                        )
                        break

            # EvidenceScene v4.0.0 Pillar 2 swept clearance via unified SiraEvidenceSceneBridge
            eff_descent_grip = (
                float(gripper) if (gripper is not None and g_phase == "before_descent") else grip_now
            )
            eff_open_w = max(0.012, 0.088 * max(0.0, min(1.0, eff_descent_grip)))
            swept_verdict: dict[str, Any] | None = None
            tip_clearance_verdict: dict[str, Any] | None = None
            blocking_xyz: list[float] | None = None
            if self.es_bridge.available and len(path_xyz) >= 2:
                try:
                    self._sync_evidencescene(ep)
                    if self.es_bridge.has_ingested:
                        caps_p = build_arx_x5_swept_capsules(
                            jaw_axis_world=None,
                            open_width_m=eff_open_w,
                        )
                        robot_caps_p = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
                        path_se3 = [eef_yaw_pose_se3(wp, tyaw) for wp in path_xyz]
                        # Version-safe `es-7x6` hook: forward terminal grasp-target exclusion & entity exclusions
                        # automatically when supported by `SiraEvidenceSceneBridge.check_swept_clearance` (ES v4.10+).
                        swept_kwargs: dict[str, Any] = {
                            "capsules": caps_p,
                            "effector_id": arm,
                            "exclude_support_plane_m": 0.012,
                            "support_plane_z_m": float(self.kinematics.table_z_m),
                            "robot_link_capsules_world": robot_caps_p or None,
                            "unknown_policy": "conservative",
                            "step_m": 0.012,
                        }
                        try:
                            swept_params = inspect.signature(self.es_bridge.check_swept_clearance).parameters
                        except (TypeError, ValueError):
                            swept_params = {}
                        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in swept_params.values())
                        excl_eids = [str(e).strip() for e in (exclude_entity_ids or ()) if str(e).strip()]
                        if excl_eids and (has_var_kw or "exclude_entity_ids" in swept_params):
                            swept_kwargs["exclude_entity_ids"] = excl_eids
                        # Default 4.5cm terminal goal neighborhood exclusion when approaching for grasp with open jaws
                        eff_goal_r = (
                            float(exclude_goal_radius_m)
                            if exclude_goal_radius_m is not None
                            else (0.045 if eff_descent_grip >= 0.5 else None)
                        )
                        if eff_goal_r is not None and eff_goal_r > 0.0:
                            if has_var_kw or "exclude_goal_radius_m" in swept_params:
                                swept_kwargs["exclude_goal_radius_m"] = eff_goal_r
                            if has_var_kw or "exclude_target_xyz_m" in swept_params:
                                swept_kwargs["exclude_target_xyz_m"] = [float(x), float(y), float(z)]
                        swept_verdict = self.es_bridge.check_swept_clearance(
                            path_se3,
                            **swept_kwargs,
                        )
                        if (
                            swept_verdict.get("decision") == "blocked"
                            and str(swept_verdict.get("collision_phase") or "") != "terminal_target"
                        ):
                            blocking_xyz = swept_verdict.get("first_blocking_xyz_m")
                            obstacle_hits.append(
                                {
                                    "source": "evidencescene_4.0_swept_clearance",
                                    "blocking_entity_id": swept_verdict.get("blocking_entity_id"),
                                    "collision_phase": str(swept_verdict.get("collision_phase") or "transit"),
                                    "path_point_xyz_m": blocking_xyz,
                                    "min_clearance_m": swept_verdict.get("min_clearance_m"),
                                }
                            )
                            warnings.append(
                                f"evidencescene_swept_blocked: entity={swept_verdict.get('blocking_entity_id')} at {blocking_xyz}"
                            )
                        try:
                            raw_ttc = self.es_bridge.verify_tool_tip_clearance(
                                [float(x), float(y), float(z)],
                                foreground_occupancy_mode="any_span",
                                jaw_span_m=float(eff_open_w),
                                jaw_axis_world=end_tel.get("jaw_axis_world"),
                            )
                            if isinstance(raw_ttc, dict):
                                tip_clearance_verdict = {
                                    "decision": str(raw_ttc.get("decision") or raw_ttc.get("state") or "unknown"),
                                    "state": str(raw_ttc.get("state") or raw_ttc.get("decision") or "unknown"),
                                    "foreground_occupancy_mode": str(raw_ttc.get("foreground_occupancy_mode") or "any_span"),
                                    "jaw_span_m": round(float(eff_open_w), 4),
                                    "ray_gap_m": raw_ttc.get("ray_gap_m"),
                                    "reason": str(raw_ttc.get("reason") or ""),
                                }
                        except Exception:
                            tip_clearance_verdict = None
                except Exception:
                    swept_verdict = None

            planned_steps = int(len(actions))
            if planned_steps + 50 > rem:
                warnings.append(f"tight_step_budget: planned_steps={planned_steps} vs remaining_steps={rem}")

            overlay_rendered = False
            overlay_uri = ""
            if render_overlay and "cam_high" in ep.obs:
                png_bytes, ov_meta = self.vision.render_motion_preview_overlay(
                    ep.obs,
                    arm=arm,
                    path_xyz_m=path_xyz,
                    target_yaw_rad=tyaw,
                    camera="cam_high",
                    obstacle_boxes_xyz=obstacle_boxes_xyz,
                    jaw_axis_world=end_tel.get("jaw_axis_world"),
                    open_width_m=eff_open_w,
                    blocking_xyz_m=blocking_xyz,
                )
                if png_bytes is not None and ov_meta.get("rendered"):
                    self._latest_overlay_png = png_bytes
                    self._latest_overlay_meta = dict(ov_meta)
                    overlay_rendered = True
                    overlay_uri = str(ov_meta.get("overlay_resource_uri") or "sira://overlays/latest")

            return {
                "status": "ok",
                "feasible": True,
                "clean": len(warnings) == 0 and len(obstacle_hits) == 0,
                "violated_limit": "",
                "planned_steps": planned_steps,
                "remaining_steps": rem,
                "remaining_steps_after": max(0, rem - planned_steps),
                "eef_tilt_rad": end_tilt,
                "effective_horizontal_jaw_width_m": eff_horiz_jaw,
                "fingertip_z_skew_m": end_z_skew,
                "warnings": warnings,
                "obstacle_hits": obstacle_hits,
                "swept_clearance": swept_verdict,
                "tool_tip_clearance": tip_clearance_verdict,
                "alternatives": [],
                "overlay_rendered": overlay_rendered,
                "overlay_resource_uri": overlay_uri,
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def measure_planar_alignment(
        self,
        *,
        source_bbox_px: Sequence[float],
        target_bbox_px: Sequence[float] | None = None,
        target_template_id: str | None = None,
        capture_target_template: bool = True,
        camera: str = "cam_high",
        plane_z_offset_m: float = 0.012,
        target_plane_z_offset_m: float = 0.001,
        source_query: str | None = None,
        target_query: str | None = None,
    ) -> dict[str, Any]:
        """Read-only calibrated 1mm/px orthographic SE(2) planar alignment measurement (0 physics steps)."""
        with self._lock:
            ep = self.active_episode
            return self.vision.measure_planar_alignment(
                ep.obs,
                source_bbox_px=source_bbox_px,
                target_bbox_px=target_bbox_px,
                target_template_id=target_template_id,
                capture_target_template=bool(capture_target_template),
                camera=camera,
                plane_z_offset_m=float(plane_z_offset_m),
                target_plane_z_offset_m=float(target_plane_z_offset_m),
                source_query=source_query,
                target_query=target_query,
            )

    def get_scene_summary(self, *, include_delta: bool = True, force_refresh: bool = False) -> dict[str, Any]:
        """Read-only EvidenceScene v4.1.1 Pillar 1+4 scene state, projected bboxes, residual IDs & delta."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "cursor": None,
                    "step_id": int(ep.tick),
                    "stereo_verified_entities_3d": [],
                    "residual_entities_count": 0,
                    "residual_entities_3d": [],
                    "monocular_2d_table_contacts_count": 0,
                    "monocular_2d_table_contacts": [],
                    "monocular_foreground_2d_count": 0,
                    "monocular_foreground_2d": [],
                    "scene_delta": None,
                    "held_entities_by_arm": {},
                    "recent_tracking_events": [],
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep, force=bool(force_refresh))
            entities_3d = [
                {**e, "depth_observability": "stereo_verified"}
                for e in self.es_bridge.get_entity_summary(max_entities=16, include_projected_bboxes=True)
            ]
            residual_3d = [
                e for e in entities_3d if bool(e.get("is_residual")) or str(e.get("entity_id", "")).startswith("res_")
            ]
            delta_payload: dict[str, Any] | None = None
            if (
                include_delta
                and self._es_prev_ingest_cursor is not None
                and self._es_latest_ingest_cursor is not None
            ):
                try:
                    delta_payload = self.es_bridge.compute_scene_delta(
                        before_cursor=self._es_prev_ingest_cursor,
                        after_cursor=self._es_latest_ingest_cursor,
                    )
                except Exception:
                    delta_payload = None
            return {
                "status": "ok",
                "evidencescene_version": self.es_bridge.version,
                "cursor": self.es_bridge.latest_cursor,
                "step_id": int(ep.tick),
                "stereo_verified_entities_3d": entities_3d,
                "residual_entities_count": len(residual_3d),
                "residual_entities_3d": residual_3d,
                "monocular_2d_table_contacts_count": len(self._es_latest_mono_contacts),
                "monocular_2d_table_contacts": list(self._es_latest_mono_contacts)[:12],
                "monocular_foreground_2d_count": len(self._es_latest_fg_2d),
                "monocular_foreground_2d": self._es_latest_fg_2d[:10],
                "scene_delta": delta_payload,
                "held_entities_by_arm": self.es_bridge.held_entities,
                "recent_tracking_events": list(self._es_latest_tracking_events),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def query_entity_affordances(
        self,
        *,
        entity_id: str | None = None,
        seed_world_xyz_m: Sequence[float] | None = None,
        bbox_px: Sequence[float] | None = None,
        intent: str = "grasp",
        prior_label_or_spec_id: str | None = None,
        avoid_parts: Sequence[str] = (),
        max_jaw_width_m: float = 0.0846,
        finger_thickness_m: float = 0.003,
        min_grasp_depth_m: float = 0.012,
        check_neighbor_clearance: bool = True,
        parallax_correction: bool = True,
        arm: str | None = None,
        max_approach_tilt_rad: float = 0.55,
    ) -> dict[str, Any]:
        """Read-only ES v4.4 reach-aware 6-DoF grasp synthesis with tall-object parallax correction & ARX X5 conversion."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "entity_id": str(entity_id or ""),
                    "proposals": [],
                    "best_proposal": None,
                    "ungraspable_exceeds_jaw_width": False,
                    "grasp_frame_convention": "plus_z_approach_plus_x_jaw",
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep)
            seed_xyz: tuple[float, float, float] | None = None
            if seed_world_xyz_m is not None and len(seed_world_xyz_m) == 3:
                seed_xyz = (float(seed_world_xyz_m[0]), float(seed_world_xyz_m[1]), float(seed_world_xyz_m[2]))
            elif bbox_px is not None and len(bbox_px) == 4 and "cam_high" in ep.obs:
                cx_px = 0.5 * (float(bbox_px[0]) + float(bbox_px[2]))
                cy_px = 0.5 * (float(bbox_px[1]) + float(bbox_px[3]))
                mp = self.vision.measure_pixel(ep.obs, cx_px, cy_px, camera="cam_high", plane_z_offset_m=0.015)
                if mp.get("status") == "ok" and len(mp.get("world_xyz_m") or ()) == 3:
                    w3 = mp["world_xyz_m"]
                    seed_xyz = (float(w3[0]), float(w3[1]), float(w3[2]))

            entity_mask_by_cam: dict[str, np.ndarray] | None = None
            if bbox_px is not None and len(bbox_px) == 4 and "cam_high" in ep.obs:
                bx_f = [float(v) for v in bbox_px]
                bx_cx = 0.5 * (bx_f[0] + bx_f[2])
                bx_cy = 0.5 * (bx_f[1] + bx_f[3])
                # Prefer cached SAM3 mask matching bbox_px; fallback to local foreground mask for ES v4.3 parallax_correction
                best_m: np.ndarray | None = None
                for h_rec in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                    h_bb = h_rec.get("bbox_xyxy")
                    h_m = h_rec.get("mask_bool_hw")
                    if h_bb is not None and len(h_bb) == 4 and h_m is not None:
                        if float(h_bb[0]) - 12.0 <= bx_cx <= float(h_bb[2]) + 12.0 and float(h_bb[1]) - 12.0 <= bx_cy <= float(h_bb[3]) + 12.0:
                            best_m = np.asarray(h_m, dtype=bool)
                            break
                if best_m is None:
                    rgb_h = np.asarray(ep.obs["cam_high"], dtype=np.uint8)
                    hp, hk = self.vision.camera_calibration("cam_high", ep.obs)
                    rm_h = self.vision.robot_exclusion_mask(rgb_h.shape[:2], ep.obs, hp, hk)
                    fg_m, _ = self.vision._segment_foreground(rgb_h, bx_f, rm_h)
                    if int(np.count_nonzero(fg_m)) >= 12:
                        best_m = fg_m
                if best_m is not None:
                    entity_mask_by_cam = {"cam_high": best_m}

            eff_eid = str(entity_id or "").strip()
            if (not eff_eid or eff_eid == "auto") and seed_xyz is not None:
                found_id = self.es_bridge._find_nearest_entity_id(seed_xyz, max_radius_m=0.14)
                if found_id is None and bbox_px is not None and len(bbox_px) == 4 and "cam_high" in ep.obs:
                    bx_f = [float(v) for v in bbox_px]
                    fg_use = entity_mask_by_cam["cam_high"] if entity_mask_by_cam else None
                    if fg_use is None:
                        rgb_h = np.asarray(ep.obs["cam_high"], dtype=np.uint8)
                        hp, hk = self.vision.camera_calibration("cam_high", ep.obs)
                        rm_h = self.vision.robot_exclusion_mask(rgb_h.shape[:2], ep.obs, hp, hk)
                        fg_use, _ = self.vision._segment_foreground(rgb_h, bx_f, rm_h)
                    pts_b = self.vision.collect_stereo_points_for_bboxes(
                        ep.obs,
                        [bx_f],
                        primary_camera="cam_high",
                        max_bboxes=1,
                        grad_thresh=6.5,
                        zncc_thresh=0.64,
                        max_keypoints_per_bbox=56,
                    )
                    hint_b = {
                        "camera_id": "cam_high",
                        "mask_bool_hw": fg_use,
                        "bbox_xyxy": bx_f,
                        "hint_id": f"aff_bbox_{int(bx_f[0])}_{int(bx_f[1])}",
                        "source_id": "affordance_bbox_hint",
                        "confidence": 0.85,
                    }
                    self._sync_evidencescene(
                        ep,
                        stereo_points_xyz=pts_b if len(pts_b) > 0 else None,
                        extra_mask_hints=[hint_b],
                        force=True,
                    )
                    found_id = self.es_bridge._find_nearest_entity_id(seed_xyz, max_radius_m=0.14)
                eff_eid = str(found_id or "seed_target")
            if not eff_eid:
                eff_eid = "seed_target"

            robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
            ref_arm_reach: str | None = arm if arm in ARMS else None
            if ref_arm_reach is None and seed_xyz is not None:
                ref_arm_reach = select_effector_and_handoff(
                    ROBODOJO_EFFECTOR_SPECS,
                    pick_xyz_m=[float(seed_xyz[0]), float(seed_xyz[1]), float(seed_xyz[2])],
                ).preferred_effector
            base_xy_reach: list[float] | None = None
            if ref_arm_reach in ARMS:
                root_ref = self.kinematics.arm_root(ref_arm_reach, ep.obs)
                base_xy_reach = [round(float(root_ref[0, 3]), 4), round(float(root_ref[1, 3]), 4)]
            raw = self.es_bridge.query_entity_affordances(
                eff_eid,
                intent=str(intent or "grasp"),
                prior_label_or_spec_id=prior_label_or_spec_id,
                avoid_parts=avoid_parts,
                seed_world_xyz_m=seed_xyz,
                max_jaw_width_m=float(max_jaw_width_m),
                finger_thickness_m=float(finger_thickness_m),
                min_grasp_depth_m=float(min_grasp_depth_m),
                check_neighbor_clearance=bool(check_neighbor_clearance),
                parallax_correction=bool(parallax_correction),
                robot_link_capsules_world=robot_caps or None,
                base_xy_m=base_xy_reach,
                r_vertical_max_m=0.58 if base_xy_reach is not None else None,
                max_approach_tilt_rad=max(0.0, min(1.0, float(max_approach_tilt_rad))),
                open_jaw_span_m=0.088,
                finger_pad_length_m=0.045,
                wrist_to_tcp_m=0.145,
                entity_mask_by_camera=entity_mask_by_cam,
                support_plane_z_m=float(self.kinematics.table_z_m),
            )
            st_now = np.asarray(ep.obs["states"], dtype=float)
            enriched_props: list[dict[str, Any]] = []
            for pr in list(raw.get("proposals") or ()):
                if not isinstance(pr, Mapping):
                    continue
                arx_yaw, jaw_close_xy = es_grasp_proposal_to_arx_in_jaw_yaw_rad(pr)
                g_xyz = list(pr.get("grasp_xyz_m") or [0.0, 0.0, self.kinematics.table_z_m + 0.015])
                pinch_z = pr.get("pinch_z_m")
                top_z = pr.get("top_surface_z_m")
                rec_z = (
                    max(self.kinematics.table_z_m + 0.012, float(pinch_z))
                    if pinch_z is not None
                    else max(self.kinematics.table_z_m + 0.012, float(g_xyz[2]))
                )
                ik_xyz = np.array([float(g_xyz[0]), float(g_xyz[1]), rec_z], dtype=float)
                reach_arms: list[str] = []
                for idx_a, a_name in enumerate(ARMS):
                    root_a = self.kinematics.arm_root(a_name, ep.obs)
                    q_seed = st_now[7 * idx_a : 7 * idx_a + 6]
                    for y_try in (arx_yaw, wrap_angle_rad(arx_yaw + math.pi)):
                        q_sol, _ = self.kinematics.solve_ik(
                            root_a,
                            ik_xyz,
                            y_try,
                            q_seed=q_seed,
                            max_tilt_rad=0.95,
                            pos_tol_m=0.0055,
                            arm=a_name,
                        )
                        if q_sol is not None:
                            reach_arms.append(a_name)
                            break
                base_c_xy = pr.get("base_contact_xy_m")
                stand_ax = pr.get("standing_axis_xyz")
                gp4 = pr.get("grasp_pose_4x4")
                wrist_se3 = (
                    compute_wrist_pose_from_tip_se3(tip_pose_4x4=gp4, tool_offset_m=(0.0, 0.0, 0.145))
                    if isinstance(gp4, (list, tuple)) and len(gp4) == 4
                    else None
                )
                g_mode_str = str(pr.get("grasp_mode") or "")
                wall_t_val = pr.get("wall_thickness_m")
                is_rim_pinch = bool(
                    g_mode_str == "rim_pinch"
                    or str(pr.get("affordance_type") or "") == "grasp_rim"
                    or (wall_t_val is not None and float(wall_t_val) <= 0.012)
                )
                enriched_props.append(
                    {
                        **dict(pr),
                        "es_jaw_yaw_rad": round(float(pr.get("jaw_yaw_rad", 0.0)), 4),
                        "arx_in_jaw_yaw_rad": round(arx_yaw, 4),
                        "arx_jaw_closing_axis_xy": jaw_close_xy,
                        "recommended_grasp_z_m": round(rec_z, 4),
                        "pinch_z_m": None if pinch_z is None else round(float(pinch_z), 4),
                        "top_surface_z_m": None if top_z is None else round(float(top_z), 4),
                        "base_contact_xy_m": None if base_c_xy is None else [round(float(v), 4) for v in base_c_xy],
                        "standing_axis_xyz": None if stand_ax is None else [round(float(v), 4) for v in stand_ax],
                        "parallax_corrected": bool(pr.get("parallax_corrected", False)),
                        "grasp_mode": g_mode_str or "solid_body",
                        "approach_mode": str(pr.get("approach_mode") or "top_down"),
                        "approach_tilt_rad": round(float(pr.get("approach_tilt_rad") or 0.0), 4),
                        "wrist_pose_se3": wrist_se3,
                        "recommended_grip_guard": "thin_object" if is_rim_pinch else "non_empty",
                        "recommended_use_wrist_cam_servo": not is_rim_pinch,
                        "reachable_arms": reach_arms,
                        "preferred_arm": select_effector_and_handoff(
                            ROBODOJO_EFFECTOR_SPECS,
                            pick_xyz_m=[float(g_xyz[0]), float(g_xyz[1]), float(rec_z)],
                            ik_checker=(lambda eid, _pt, _ra=reach_arms: eid in _ra) if reach_arms else None,
                        ).preferred_effector,
                    }
                )
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(raw.get("decision") or "unknown"),
                "entity_id": str(raw.get("entity_id") or eff_eid),
                "grasp_frame_convention": "plus_z_approach_plus_x_jaw",
                "proposals": enriched_props[:8],
                "best_proposal": enriched_props[0] if enriched_props else None,
                "ungraspable_exceeds_jaw_width": bool(raw.get("ungraspable_exceeds_jaw_width", False)),
                "entity_geometry": raw.get("entity_geometry"),
                "hollow_rim": raw.get("hollow_rim"),
                "protruding_handle": raw.get("protruding_handle"),
                "tapered_neck": raw.get("tapered_neck"),
                "metrics": dict(raw.get("metrics") or {}),
                "reobservation_hint": raw.get("reobservation_hint"),
                "reason": str(raw.get("reason") or ""),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def _merge_region_observation_on_ep(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        region_id: str,
        focus_arm: str | None = None,
        replace: bool = False,
        stereo_points_xyz: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Triangulate verified cavity stereo points and persist close-up frames via ES v4.2 `merge_region_observation`."""
        rid = str(region_id)
        if not self.es_bridge.available:
            return {
                "ok": False,
                "status": "unavailable",
                "decision": "unavailable",
                "region_id": rid,
                "cavity_stereo_points_count": 0,
                "reason": "evidencescene_unavailable",
            }
        if not self.es_bridge.has_ingested:
            self._sync_evidencescene(ep, force=True)
        rmeta = self._es_receptacle_meta.get(rid) or {}
        if stereo_points_xyz is not None:
            pts_cav = np.asarray(stereo_points_xyz, dtype=np.float64).reshape(-1, 3)
        else:
            pts_cav = self.vision.collect_cavity_stereo_points(
                ep.obs,
                bounds_xy_m=rmeta.get("bounds_xy_m"),
                floor_z_m=rmeta.get("floor_z_m"),
                rim_z_m=rmeta.get("rim_z_m"),
                bbox_px=rmeta.get("bbox_px"),
                focus_arm=focus_arm,
            )
        det_hints = self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high")
        frames, mask_hints, _ = build_robodojo_rgbd_frames(
            ep.obs,
            table_z_m=self.kinematics.table_z_m,
            camera_calibration_fn=self.vision.camera_calibration,
            robot_mask_fn=self.vision.robot_exclusion_mask,
            stereo_points_xyz=pts_cav if len(pts_cav) > 0 else None,
            extra_mask_hints=det_hints or None,
            include_auto_foreground_masks=True,
        )
        if not frames:
            return {
                "ok": False,
                "status": "unavailable",
                "decision": "unavailable",
                "region_id": rid,
                "cavity_stereo_points_count": int(len(pts_cav)),
                "reason": "empty_frame_bundle",
            }
        robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
        obs_ns = max(1_000_000_000, int(ep.tick) * 40_000_000 + 2_000_000)
        raw = self.es_bridge.merge_region_observation(
            rid,
            frames,
            robot_link_capsules_world=robot_caps or None,
            replace=bool(replace),
            mask_hints=mask_hints,
            update_entity_graph=True,
            update_clearance_field=True,
            observation_ns=obs_ns,
        )
        out = dict(raw) if isinstance(raw, Mapping) else {"ok": True, "status": "ok"}
        out["cavity_stereo_points_count"] = int(len(pts_cav))
        out["evidencescene_version"] = self.es_bridge.version
        out["evidence_source"] = EVIDENCE_SOURCE
        out["authoritative_completion"] = False
        return out

    def merge_region_observation(
        self,
        *,
        region_id: str,
        replace: bool = False,
        focus_arm: str | None = None,
    ) -> dict[str, Any]:
        """Fuse live close-up wrist + overhead observations persistently into a registered receptacle cavity (0 steps)."""
        with self._lock:
            ep = self.active_episode
            return self._merge_region_observation_on_ep(
                ep,
                region_id=str(region_id),
                focus_arm=focus_arm if focus_arm in ARMS else None,
                replace=bool(replace),
            )

    def register_receptacle(
        self,
        *,
        receptacle_id: str,
        mode: str = "container",
        query: str | None = None,
        bounds_xy_m: Sequence[float] | None = None,
        polygon_xy_m: Sequence[Sequence[float]] | None = None,
        bbox_px: Sequence[float] | None = None,
        center_world_xyz_m: Sequence[float] | None = None,
        half_extents_xy_m: Sequence[float] | None = None,
        floor_z_m: float | None = None,
        rim_z_m: float | None = None,
        entity_id: str | None = None,
        seed_world_xyz_m: Sequence[float] | None = None,
        wall_peel_m: float | None = None,
    ) -> dict[str, Any]:
        """Register a first-class 3D receptacle cavity in ES v4.3 (supports exact mask/query & rotated polygon, 0 steps)."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "receptacle_id": str(receptacle_id),
                    "receptacle": None,
                    "baseline_cursor": None,
                    "reason": "evidencescene_unavailable",
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep)
            eff_bbox = [float(v) for v in bbox_px] if bbox_px is not None and len(bbox_px) == 4 else None
            eff_bounds = list(map(float, bounds_xy_m)) if bounds_xy_m is not None and len(bounds_xy_m) == 4 else None
            eff_poly = (
                [[float(p[0]), float(p[1])] for p in polygon_xy_m]
                if polygon_xy_m is not None and len(polygon_xy_m) >= 3
                else None
            )
            mask_bool: np.ndarray | None = None

            # ES v4.3 (es-n91): resolve tight segmentation mask from `query` or `bbox_px` so ES fits exact 3D opening natively!
            q_str = str(query or "").strip()
            if q_str and eff_bounds is None and eff_poly is None and "cam_high" in ep.obs:
                det_r = self.vision.detect_objects(ep.obs, [q_str], plane_z_offset_m=0.015, camera="cam_high")
                objs_r = list(det_r.get("objects") or [])
                if objs_r:
                    best_r = objs_r[0]
                    if eff_bbox is None and isinstance(best_r.get("bbox_px"), (list, tuple)) and len(best_r["bbox_px"]) == 4:
                        eff_bbox = [float(v) for v in best_r["bbox_px"]]
                    for h_rec in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                        h_m = h_rec.get("mask_bool_hw")
                        if h_m is not None:
                            mask_bool = np.asarray(h_m, dtype=bool)
                            break
                elif (
                    eff_bbox is None
                    and center_world_xyz_m is None
                    and entity_id is None
                    and seed_world_xyz_m is None
                ):
                    return {
                        "status": "error",
                        "evidencescene_version": self.es_bridge.version,
                        "decision": "not_found",
                        "receptacle_id": str(receptacle_id),
                        "receptacle": None,
                        "baseline_cursor": None,
                        "reason": f"no_detection_for_query:{q_str}",
                        "evidence_source": EVIDENCE_SOURCE,
                        "authoritative_completion": False,
                    }
            if mask_bool is None and eff_bounds is None and eff_poly is None and eff_bbox is not None and "cam_high" in ep.obs:
                bx_cx = 0.5 * (eff_bbox[0] + eff_bbox[2])
                bx_cy = 0.5 * (eff_bbox[1] + eff_bbox[3])
                for h_rec in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                    h_bb = h_rec.get("bbox_xyxy")
                    h_m = h_rec.get("mask_bool_hw")
                    if h_bb is not None and len(h_bb) == 4 and h_m is not None:
                        if float(h_bb[0]) - 14.0 <= bx_cx <= float(h_bb[2]) + 14.0 and float(h_bb[1]) - 14.0 <= bx_cy <= float(h_bb[3]) + 14.0:
                            mask_bool = np.asarray(h_m, dtype=bool)
                            break
                if mask_bool is None:
                    rgb_h = np.asarray(ep.obs["cam_high"], dtype=np.uint8)
                    hp, hk = self.vision.camera_calibration("cam_high", ep.obs)
                    rm_h = self.vision.robot_exclusion_mask(rgb_h.shape[:2], ep.obs, hp, hk)
                    fg_r, _ = self.vision._segment_foreground(rgb_h, eff_bbox, rm_h)
                    if int(np.count_nonzero(fg_r)) >= 24:
                        mask_bool = fg_r

            if mask_bool is not None and eff_bbox is not None and eff_bounds is None and eff_poly is None and "cam_high" in ep.obs:
                pts_rec = self.vision.collect_stereo_points_for_bboxes(
                    ep.obs,
                    [eff_bbox],
                    primary_camera="cam_high",
                    max_bboxes=1,
                    grad_thresh=6.0,
                    zncc_thresh=0.62,
                    max_keypoints_per_bbox=96,
                )
                if len(pts_rec) >= 12:
                    self._sync_evidencescene(ep, stereo_points_xyz=pts_rec, force=True)

            if eff_bounds is None and eff_poly is None and mask_bool is None and eff_bbox is not None and "cam_high" in ep.obs:
                x0, y0, x1, y1 = eff_bbox
                w_pts: list[list[float]] = []
                for u_c, v_c in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                    mp = self.vision.measure_pixel(ep.obs, u_c, v_c, camera="cam_high", plane_z_offset_m=0.004)
                    if mp.get("status") == "ok" and len(mp.get("world_xyz_m") or ()) == 3:
                        w_pts.append([float(mp["world_xyz_m"][0]), float(mp["world_xyz_m"][1])])
                if len(w_pts) == 4:
                    xs_b = [p[0] for p in w_pts]
                    ys_b = [p[1] for p in w_pts]
                    eff_bounds = [min(xs_b), max(xs_b), min(ys_b), max(ys_b)]

            eff_floor_z = float(self.kinematics.table_z_m) if floor_z_m is None else float(floor_z_m)
            # Preserve `floor_z_m=None` when caller omits it so ES v4.10 (`es-4b8`) can infer recessed
            # container depth (`floor_z_m < support_plane_z_m`) natively from calibrated 3D depth.
            floor_z_arg = None if floor_z_m is None else float(floor_z_m)
            try:
                res = self.es_bridge.register_receptacle(
                    str(receptacle_id),
                    mode=str(mode or "container"),
                    bounds_xy_m=eff_bounds,
                    polygon_xy_m=eff_poly,
                    mask_bool_hw=mask_bool,
                    camera_id="cam_high" if mask_bool is not None else None,
                    center_world_xyz_m=center_world_xyz_m,
                    half_extents_xy_m=half_extents_xy_m,
                    floor_z_m=floor_z_arg,
                    rim_z_m=rim_z_m,
                    support_plane_z_m=float(self.kinematics.table_z_m),
                    entity_id=entity_id,
                    seed_world_xyz_m=seed_world_xyz_m,
                    wall_peel_m=wall_peel_m,
                )
            except ValueError:
                # Monocular / textureless RGB-only receptacle (<12 calibrated 3D depth points inside mask):
                # project the exact tight 2D mask hull onto `eff_floor_z` and hand `polygon_xy_m` to ES v4.3!
                if mask_bool is None or "cam_high" not in ep.obs:
                    raise
                fallback_poly: list[list[float]] | None = None
                cnts_r, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts_r:
                    hull_px = cv2.convexHull(max(cnts_r, key=cv2.contourArea)).reshape(-1, 2)
                    if len(hull_px) >= 3:
                        hp_f, hk_f = self.vision.camera_calibration("cam_high", ep.obs)
                        inv_h_f = np.linalg.inv(plane_projection(hp_f, hk_f, eff_floor_z))
                        fallback_poly = []
                        for u_h, v_h in hull_px:
                            w_xy = project(inv_h_f, [float(u_h), float(v_h)])
                            fallback_poly.append([float(w_xy[0]), float(w_xy[1])])
                if fallback_poly is None and eff_bbox is not None:
                    x0, y0, x1, y1 = eff_bbox
                    w_pts_f: list[list[float]] = []
                    for u_c, v_c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                        mp = self.vision.measure_pixel(ep.obs, u_c, v_c, camera="cam_high", plane_z_offset_m=0.004)
                        if mp.get("status") == "ok" and len(mp.get("world_xyz_m") or ()) == 3:
                            w_pts_f.append([float(mp["world_xyz_m"][0]), float(mp["world_xyz_m"][1])])
                    if len(w_pts_f) == 4:
                        fallback_poly = w_pts_f
                if fallback_poly is None:
                    raise
                eff_poly = fallback_poly
                res = self.es_bridge.register_receptacle(
                    str(receptacle_id),
                    mode=str(mode or "container"),
                    polygon_xy_m=eff_poly,
                    floor_z_m=eff_floor_z,
                    rim_z_m=rim_z_m,
                    support_plane_z_m=float(self.kinematics.table_z_m),
                    entity_id=entity_id,
                    seed_world_xyz_m=seed_world_xyz_m,
                    wall_peel_m=wall_peel_m,
                )
            rec_obj = res.get("receptacle") if isinstance(res.get("receptacle"), Mapping) else {}
            # Prefer ES v4.3's fitted opening bounds when available (exact mask/polygon fit!)
            meta_bounds: list[float] | None = None
            for b_key in ("outer_bounds_xy_m", "bounds_xy_m", "inner_bounds_xy_m"):
                bv = rec_obj.get(b_key)
                if isinstance(bv, (list, tuple)) and len(bv) == 4:
                    meta_bounds = [float(v) for v in bv]
                    break
            if meta_bounds is None:
                meta_bounds = eff_bounds
            if meta_bounds is None and eff_poly is not None:
                xs_p = [p[0] for p in eff_poly]
                ys_p = [p[1] for p in eff_poly]
                meta_bounds = [min(xs_p), max(xs_p), min(ys_p), max(ys_p)]
            elif meta_bounds is None and center_world_xyz_m is not None and half_extents_xy_m is not None:
                cx, cy = float(center_world_xyz_m[0]), float(center_world_xyz_m[1])
                hx, hy = abs(float(half_extents_xy_m[0])), abs(float(half_extents_xy_m[1]))
                meta_bounds = [cx - hx, cx + hx, cy - hy, cy + hy]
            meta_floor_z = (
                float(floor_z_m)
                if floor_z_m is not None
                else (float(rec_obj["floor_z_m"]) if rec_obj.get("floor_z_m") is not None else eff_floor_z)
            )
            meta_rim_z = (
                float(rim_z_m)
                if rim_z_m is not None
                else (float(rec_obj["rim_z_m"]) if rec_obj.get("rim_z_m") is not None else meta_floor_z + 0.14)
            )
            self._es_receptacle_meta[str(receptacle_id)] = {
                "bounds_xy_m": meta_bounds,
                "floor_z_m": meta_floor_z,
                "rim_z_m": meta_rim_z,
                "bbox_px": eff_bbox,
            }
            b_cur = res.get("cursor") or self.es_bridge.latest_cursor
            try:
                m_init = self._merge_region_observation_on_ep(ep, region_id=str(receptacle_id), replace=True)
                if isinstance(m_init, Mapping) and m_init.get("ok") and m_init.get("cursor") is not None:
                    b_cur = dict(m_init["cursor"])
            except Exception:
                pass
            if b_cur is not None:
                try:
                    self.es_bridge.pin_cursor(b_cur)
                except Exception:
                    pass
                self._es_receptacle_baseline_cursors[str(receptacle_id)] = dict(b_cur)
            return {
                "status": str(res.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(res.get("decision") or "registered"),
                "receptacle_id": str(receptacle_id),
                "receptacle": res.get("receptacle"),
                "baseline_cursor": b_cur,
                "reason": str(res.get("reason") or ""),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def propose_drop_slots(
        self,
        *,
        region_id: str,
        item_footprint_xy_m: Sequence[float] | None = None,
        item_entity_id: str | None = None,
        max_slots: int = 4,
        min_wall_margin_m: float = 0.015,
        min_clearance_m: float = 0.020,
        packing_mode: str = "tight",
        allow_stable_stacking: bool = False,
        max_stack_height_m: float | None = None,
    ) -> dict[str, Any]:
        """Read-only ES v4.3 workspace-reach-constrained interior drop slots with tight packing & ARX X5 two-pose IK."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "region_id": str(region_id),
                    "slots": [],
                    "best_slot": None,
                    "visible_cavity_fraction": 0.0,
                    "reobservation_hint": None,
                    "metrics": {},
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            pack_mode = str(packing_mode or "tight").strip().lower()
            if pack_mode not in ("balanced", "tight"):
                pack_mode = "tight"
            self._sync_evidencescene(ep)
            robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
            reach_circles = [
                {
                    "center_xy_m": [
                        round(float(self.kinematics.arm_root(sp.effector_id, ep.obs)[0, 3]), 4),
                        round(float(self.kinematics.arm_root(sp.effector_id, ep.obs)[1, 3]), 4),
                    ],
                    "min_radius_m": float(sp.min_reach_m),
                    "max_radius_m": float(sp.max_reach_m),
                }
                for sp in ROBODOJO_EFFECTOR_SPECS
            ]
            # ES v4.3 (es-n91) natively enforces workspace reach bounds & arm reach annuli inside its 3D cavity grid
            raw = self.es_bridge.propose_drop_slots(
                str(region_id),
                item_footprint_xy_m=item_footprint_xy_m,
                item_entity_id=item_entity_id,
                max_slots=max(1, min(12, int(max_slots))),
                min_wall_margin_m=float(min_wall_margin_m),
                min_clearance_m=float(min_clearance_m),
                packing_mode=pack_mode,
                allow_stable_stacking=bool(allow_stable_stacking),
                max_stack_height_m=None if max_stack_height_m is None else float(max_stack_height_m),
                use_merged_region_memory=True,
                robot_link_capsules_world=robot_caps or None,
                reachable_xy_bounds_m=(-0.58, 0.58, -0.36, 0.25),
                reachable_circles_xy_m=reach_circles,
            )
            rmeta_sl = self._es_receptacle_meta.get(str(region_id)) or {}
            rim_z_sl = float(rmeta_sl.get("rim_z_m") or (self.kinematics.table_z_m + 0.12))
            st_now = np.asarray(ep.obs["states"], dtype=float)

            def _check_two_pose_reach(cx: float, cy: float, rz_val: float) -> list[str]:
                hi_z = min(1.015, max(rim_z_sl + 0.04, rz_val + 0.06))
                out_arms: list[str] = []
                for idx_a, a_name in enumerate(ARMS):
                    root_a = self.kinematics.arm_root(a_name, ep.obs)
                    q_seed = st_now[7 * idx_a : 7 * idx_a + 6]
                    for y_try in (0.0, math.pi * 0.5):
                        q_hi, _ = self.kinematics.solve_ik(
                            root_a,
                            np.array([cx, cy, hi_z], dtype=float),
                            y_try,
                            q_seed=q_seed,
                            max_tilt_rad=1.25,
                            pos_tol_m=0.012,
                            arm=a_name,
                        )
                        if q_hi is None:
                            continue
                        q_sol, _ = self.kinematics.solve_ik(
                            root_a,
                            np.array([cx, cy, rz_val], dtype=float),
                            y_try,
                            q_seed=q_hi,
                            max_tilt_rad=0.96,
                            pos_tol_m=0.0055,
                            arm=a_name,
                        )
                        if q_sol is not None:
                            out_arms.append(a_name)
                            break
                return out_arms

            slots_out: list[dict[str, Any]] = []
            for sl in list(raw.get("slots") or ()):
                if not isinstance(sl, Mapping):
                    continue
                d_xyz = sl.get("drop_xyz_m")
                if isinstance(d_xyz, (list, tuple)) and len(d_xyz) >= 2:
                    c_xy = [float(d_xyz[0]), float(d_xyz[1])]
                elif isinstance(sl.get("center_xy_m"), (list, tuple)) and len(sl["center_xy_m"]) >= 2:
                    c_xy = [float(sl["center_xy_m"][0]), float(sl["center_xy_m"][1])]
                else:
                    continue
                rel_z_raw = sl.get("release_z_m")
                if rel_z_raw is None and isinstance(d_xyz, (list, tuple)) and len(d_xyz) >= 3:
                    rel_z_raw = d_xyz[2]
                rel_z = float(rel_z_raw) if rel_z_raw is not None else float(self.kinematics.table_z_m + 0.05)
                reach_arms = _check_two_pose_reach(c_xy[0], c_xy[1], rel_z)
                sl_dict = dict(sl)
                sl_dict.setdefault("drop_xyz_m", [round(c_xy[0], 4), round(c_xy[1], 4), round(rel_z, 4)])
                sl_dict["center_xy_m"] = [round(c_xy[0], 4), round(c_xy[1], 4)]
                sl_dict["release_z_m"] = round(rel_z, 4)
                sl_dict["reachable_arms"] = reach_arms
                sl_dict["slot_tier"] = str(
                    sl_dict.get("slot_tier")
                    or ("stacked_fallback" if sl_dict.get("is_stacked") else "bare_surface")
                )
                sl_dict["preferred_arm"] = select_effector_and_handoff(
                    ROBODOJO_EFFECTOR_SPECS,
                    pick_xyz_m=[c_xy[0], c_xy[1], rel_z],
                    ik_checker=(lambda eid, _pt, _ra=reach_arms: eid in _ra) if reach_arms else None,
                ).preferred_effector
                slots_out.append(sl_dict)

            # Stably rank IK-reachable interior slots first and preserve ES v4.4 bare_surface-first `slot_tier` ordering
            slots_out.sort(
                key=lambda s: (
                    0 if s.get("reachable_arms") else 1,
                    0 if str(s.get("slot_tier") or "bare_surface") == "bare_surface" else 1,
                )
            )
            reason_out = str(raw.get("reason") or "")
            decision_out = str(raw.get("decision") or "unknown")
            if slots_out and not any(s.get("reachable_arms") for s in slots_out):
                reason_out = (reason_out + "; " if reason_out else "") + "all_slots_unreachable_by_ik"
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": decision_out,
                "region_id": str(raw.get("region_id") or region_id),
                "slots": slots_out,
                "best_slot": slots_out[0] if slots_out else None,
                "visible_cavity_fraction": float(raw.get("visible_cavity_fraction") or 0.0),
                "reobservation_hint": raw.get("reobservation_hint"),
                "metrics": dict(raw.get("metrics") or {}),
                "reason": reason_out,
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def verify_relocation(
        self,
        *,
        entity_id: str,
        region_id: str | None = None,
        target_xyz_m: Sequence[float] | None = None,
        before_cursor: Mapping[str, Any] | None = None,
        min_added_volume_cm3: float = 3.0,
        allow_cross_id_association: bool = True,
    ) -> dict[str, Any]:
        """Read-only ES v4.1.1 whole-cavity volumetric relocation verification (`added_volume_cm3`, fail-closed, 0 steps)."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "entity_id": str(entity_id),
                    "region_id": region_id,
                    "added_volume_cm3": 0.0,
                    "visible_cavity_fraction": 0.0,
                    "matched_entity_id": None,
                    "matched_centroid_xyz_m": None,
                    "cross_id_associated": False,
                    "reobservation_hint": None,
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep, force=True)
            b_cur = (
                dict(before_cursor)
                if before_cursor is not None
                else (
                    self._es_receptacle_baseline_cursors.get(str(region_id))
                    if region_id is not None
                    else self._es_prev_ingest_cursor
                )
            )
            robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
            raw = self.es_bridge.verify_relocation(
                str(entity_id),
                region_id=str(region_id) if region_id is not None else None,
                target_xyz_m=target_xyz_m,
                before_cursor=b_cur,
                min_added_volume_cm3=float(min_added_volume_cm3),
                allow_cross_id_association=bool(allow_cross_id_association),
                use_merged_region_memory=True,
                robot_link_capsules_world=robot_caps or None,
            )
            if (
                region_id is not None
                and isinstance(raw, dict)
                and raw.get("decision") == "verified"
                and self.es_bridge.latest_cursor is not None
            ):
                try:
                    self.es_bridge.pin_cursor(self.es_bridge.latest_cursor)
                except Exception:
                    pass
                self._es_receptacle_baseline_cursors[str(region_id)] = dict(self.es_bridge.latest_cursor)
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(raw.get("decision") or "unavailable"),
                "entity_id": str(raw.get("entity_id") or entity_id),
                "region_id": raw.get("region_id", region_id),
                "added_volume_cm3": float(raw.get("added_volume_cm3") or 0.0),
                "visible_cavity_fraction": float(raw.get("visible_cavity_fraction") or 0.0),
                "matched_entity_id": raw.get("matched_entity_id"),
                "matched_centroid_xyz_m": raw.get("matched_centroid_xyz_m"),
                "cross_id_associated": bool(raw.get("cross_id_associated", False)),
                "reobservation_hint": raw.get("reobservation_hint"),
                "reason": str(raw.get("reason") or ""),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def verify_receptacle_stability(
        self,
        *,
        region_id: str | None = None,
        entity_id: str | None = None,
        query: str | None = None,
        bbox_px: Sequence[float] | None = None,
        displacement_threshold_m: float = 0.020,
        min_visible_envelope_fraction: float = 0.65,
        min_extent_consistency_ratio: float = 0.72,
    ) -> dict[str, Any]:
        """Read-only ES v4.4 3D receptacle/entity stability vs robot-link occlusion check (`es-y0l`, 0 steps)."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "region_id": region_id,
                    "entity_id": entity_id,
                    "displacement_xyz_m": None,
                    "displacement_norm_m": None,
                    "visible_envelope_fraction": 0.0,
                    "robot_occluded_fraction": 0.0,
                    "extent_consistency_xy": None,
                    "reobservation_hint": None,
                    "metrics": {},
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            mask_bool: np.ndarray | None = None
            mask_hints: list[dict[str, Any]] = []
            eff_bbox = [float(v) for v in bbox_px] if bbox_px is not None and len(bbox_px) == 4 else None
            q_str = str(query or "").strip()
            if q_str and "cam_high" in ep.obs:
                det_s = self.vision.detect_objects(ep.obs, [q_str], plane_z_offset_m=0.015, camera="cam_high")
                objs_s = list(det_s.get("objects") or [])
                if objs_s:
                    if eff_bbox is None and isinstance(objs_s[0].get("bbox_px"), (list, tuple)) and len(objs_s[0]["bbox_px"]) == 4:
                        eff_bbox = [float(v) for v in objs_s[0]["bbox_px"]]
                    for hs in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                        hm = hs.get("mask_bool_hw")
                        if hm is not None:
                            mask_bool = np.asarray(hm, dtype=bool)
                            break
            if mask_bool is None and eff_bbox is not None and "cam_high" in ep.obs:
                bx_cx = 0.5 * (eff_bbox[0] + eff_bbox[2])
                bx_cy = 0.5 * (eff_bbox[1] + eff_bbox[3])
                for hs in self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"):
                    h_bb = hs.get("bbox_xyxy")
                    h_m = hs.get("mask_bool_hw")
                    if h_bb is not None and len(h_bb) == 4 and h_m is not None:
                        if float(h_bb[0]) - 14.0 <= bx_cx <= float(h_bb[2]) + 14.0 and float(h_bb[1]) - 14.0 <= bx_cy <= float(h_bb[3]) + 14.0:
                            mask_bool = np.asarray(h_m, dtype=bool)
                            break
                if mask_bool is None:
                    mask_hints = [{"camera_id": "cam_high", "bbox_xyxy": eff_bbox}]
            stereo_bbox = eff_bbox
            if stereo_bbox is None and region_id is not None:
                rmeta_s = self._es_receptacle_meta.get(str(region_id)) or {}
                if isinstance(rmeta_s.get("bbox_px"), (list, tuple)) and len(rmeta_s["bbox_px"]) == 4:
                    stereo_bbox = [float(v) for v in rmeta_s["bbox_px"]]
            pts_s = (
                self.vision.collect_stereo_points_for_bboxes(
                    ep.obs,
                    [stereo_bbox],
                    primary_camera="cam_high",
                    max_bboxes=1,
                    grad_thresh=6.0,
                    zncc_thresh=0.62,
                    max_keypoints_per_bbox=96,
                )
                if stereo_bbox is not None and "cam_high" in ep.obs
                else np.empty((0, 3), dtype=np.float64)
            )
            if len(pts_s) >= 12:
                self._sync_evidencescene(ep, stereo_points_xyz=pts_s, force=True)
            else:
                self._sync_evidencescene(ep)
            robot_caps = build_arx_x5_robot_link_capsules_world(self.kinematics, ep.obs)
            raw = self.es_bridge.verify_receptacle_stability(
                region_id=region_id,
                entity_id=entity_id,
                robot_link_capsules_world=robot_caps or None,
                mask_bool_hw=mask_bool,
                camera_id="cam_high",
                mask_hints=mask_hints,
                displacement_threshold_m=float(displacement_threshold_m),
                min_visible_envelope_fraction=float(min_visible_envelope_fraction),
                min_extent_consistency_ratio=float(min_extent_consistency_ratio),
            )
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(raw.get("decision") or "unavailable"),
                "region_id": raw.get("region_id", region_id),
                "entity_id": raw.get("entity_id", entity_id),
                "displacement_xyz_m": raw.get("displacement_xyz_m"),
                "displacement_norm_m": raw.get("displacement_norm_m"),
                "visible_envelope_fraction": float(raw.get("visible_envelope_fraction") or 0.0),
                "robot_occluded_fraction": float(raw.get("robot_occluded_fraction") or 0.0),
                "extent_consistency_xy": raw.get("extent_consistency_xy"),
                "reobservation_hint": raw.get("reobservation_hint"),
                "metrics": dict(raw.get("metrics") or {}),
                "reason": str(raw.get("reason") or ""),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def refine_entity_xy_from_overhead_rgb(
        self,
        *,
        queries: Sequence[str] | None = None,
        bbox_px: Sequence[float] | None = None,
        plane_z_offset_m: float | None = None,
        region_id: str | None = None,
        entity_id: str | None = None,
        dedup_radius_m: float = 0.045,
    ) -> dict[str, Any]:
        """Read-only ES v4.4 RGB-only overhead ray-plane XY refinement with 3D cavity dedup (`es-d2w`, 0 steps)."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "entity_id": entity_id,
                    "region_id": region_id,
                    "assumed_plane_z_m": None,
                    "depth_source": "calibrated_rgb_ray_plane",
                    "fabricated_depth": False,
                    "refined_xy_m": None,
                    "refined_xyz_m": None,
                    "detections": [],
                    "deduplicated_count": 0,
                    "rejected_count": 0,
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep)
            extra_hints: list[dict[str, Any]] = []
            if queries and "cam_high" in ep.obs:
                self.vision.detect_objects(
                    ep.obs,
                    list(queries),
                    plane_z_offset_m=0.015 if plane_z_offset_m is None else float(plane_z_offset_m),
                    camera="cam_high",
                )
                extra_hints.extend(self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"))
            elif bbox_px is not None and len(bbox_px) == 4 and "cam_high" in ep.obs:
                bx_f = [float(v) for v in bbox_px]
                rgb_h = np.asarray(ep.obs["cam_high"], dtype=np.uint8)
                hp, hk = self.vision.camera_calibration("cam_high", ep.obs)
                rm_h = self.vision.robot_exclusion_mask(rgb_h.shape[:2], ep.obs, hp, hk)
                fg_r, _ = self.vision._segment_foreground(rgb_h, bx_f, rm_h)
                extra_hints.append(
                    {
                        "camera_id": "cam_high",
                        "mask_bool_hw": fg_r if int(np.count_nonzero(fg_r)) >= 12 else None,
                        "bbox_xyxy": bx_f,
                        "hint_id": f"rgb_ref_{int(bx_f[0])}_{int(bx_f[1])}",
                        "source_id": "overhead_rgb_bbox",
                        "confidence": 0.85,
                    }
                )
            else:
                extra_hints.extend(self.vision.latest_detection_mask_hints(ep.obs, camera="cam_high"))

            frames, mask_hints, _ = build_robodojo_rgbd_frames(
                ep.obs,
                table_z_m=self.kinematics.table_z_m,
                camera_calibration_fn=self.vision.camera_calibration,
                robot_mask_fn=self.vision.robot_exclusion_mask,
                extra_mask_hints=extra_hints or None,
                include_auto_foreground_masks=not bool(extra_hints),
            )
            eff_plane_z = (
                float(self.kinematics.table_z_m + float(plane_z_offset_m))
                if plane_z_offset_m is not None
                else None
            )
            raw = self.es_bridge.refine_entity_xy_from_overhead_rgb(
                frames,
                mask_hints=mask_hints,
                plane_z_m=eff_plane_z,
                region_id=region_id,
                entity_id=entity_id,
                dedup_radius_m=float(dedup_radius_m),
            )
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(raw.get("decision") or "unavailable"),
                "entity_id": raw.get("entity_id", entity_id),
                "region_id": raw.get("region_id", region_id),
                "assumed_plane_z_m": raw.get("assumed_plane_z_m"),
                "depth_source": str(raw.get("depth_source") or "calibrated_rgb_ray_plane"),
                "fabricated_depth": bool(raw.get("fabricated_depth", False)),
                "refined_xy_m": raw.get("refined_xy_m"),
                "refined_xyz_m": raw.get("refined_xyz_m"),
                "detections": list(raw.get("detections") or []),
                "deduplicated_count": int(raw.get("deduplicated_count") or 0),
                "rejected_count": int(raw.get("rejected_count") or 0),
                "reason": str(raw.get("reason") or ""),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def verify_tool_tip_clearance(
        self,
        *,
        tool_center_xyz_m: Sequence[float],
        foreground_occupancy_mode: str = "any_span",
        jaw_span_m: float | None = 0.0846,
        in_jaw_yaw_rad: float | None = None,
        surface_tol_m: float = 0.030,
        free_gap_threshold_m: float = 0.035,
    ) -> dict[str, Any]:
        """Read-only ES v4.1.1 jaw-span local depth occupancy check (`any_span` catches rims/handles cleanly, 0 steps)."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unavailable",
                    "state": "unavailable",
                    "foreground_occupancy_mode": str(foreground_occupancy_mode),
                    "jaw_span_m": jaw_span_m,
                    "ray_gap_m": None,
                    "surface_xyz_m": None,
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep)
            j_ax: list[float] | None = None
            if in_jaw_yaw_rad is not None:
                y_r = float(in_jaw_yaw_rad)
                j_ax = [-math.sin(y_r), math.cos(y_r), 0.0]
            raw = self.es_bridge.verify_tool_tip_clearance(
                tool_center_xyz_m,
                foreground_occupancy_mode=str(foreground_occupancy_mode or "any_span"),
                jaw_span_m=jaw_span_m,
                jaw_axis_world=j_ax,
                surface_tol_m=float(surface_tol_m),
                free_gap_threshold_m=float(free_gap_threshold_m),
            )
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(raw.get("decision") or raw.get("state") or "unknown"),
                "state": str(raw.get("state") or raw.get("decision") or "unknown"),
                "foreground_occupancy_mode": str(raw.get("foreground_occupancy_mode") or foreground_occupancy_mode),
                "jaw_span_m": jaw_span_m,
                "ray_gap_m": raw.get("ray_gap_m"),
                "surface_xyz_m": raw.get("surface_xyz_m"),
                "reason": str(raw.get("reason") or ""),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def measure_precision_feature(
        self,
        *,
        roi_center_xyz_m: Sequence[float],
        radius_m: float = 0.08,
        expected_kind: str | None = None,
        min_separation_m: float = 0.004,
    ) -> dict[str, Any]:
        """Read-only EvidenceScene v4.0.0 Pillar 3 bimodal foreground & precision feature via `SiraEvidenceSceneBridge`."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "is_bimodal": False,
                    "observability": "insufficient",
                    "fg_bg_separation_m": None,
                    "foreground_pixel_count": 0,
                    "observing_camera_ids": [],
                    "feature": None,
                    "reason": "evidencescene_unavailable",
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep)
            raw = self.es_bridge.query_precision_feature(
                roi_center_xyz_m=roi_center_xyz_m,
                radius_m=float(radius_m),
                expected_kind=expected_kind,
                min_separation_m=float(min_separation_m),
            )
            bim = raw.get("bimodal") or {}
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "is_bimodal": bool(bim.get("is_bimodal", False)),
                "observability": str(bim.get("observability") or "insufficient"),
                "fg_bg_separation_m": bim.get("fg_bg_separation_m"),
                "foreground_pixel_count": int(bim.get("foreground_pixel_count", 0)),
                "observing_camera_ids": list(bim.get("observing_camera_ids") or ()),
                "feature": raw.get("precision_feature"),
                "reason": str(bim.get("reason") or raw.get("reason") or ""),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def assess_mating_alignment(
        self,
        *,
        male_pose_or_feature: Mapping[str, Any],
        female_roi_center_xyz_m: Sequence[float],
        female_radius_m: float = 0.06,
        max_radial_error_m: float = 0.004,
        max_tilt_deg: float = 5.0,
        target_insertion_depth_m: float | None = None,
        female_expected_kind: str = "bore_hole",
    ) -> dict[str, Any]:
        """Read-only EvidenceScene v4.0.0 Pillar 3 mating alignment via `SiraEvidenceSceneBridge`."""
        with self._lock:
            ep = self.active_episode
            if not self.es_bridge.available:
                return {
                    "status": "unavailable",
                    "evidencescene_version": "unavailable",
                    "decision": "unknown",
                    "radial_offset_m": None,
                    "lateral_error_xy_m": None,
                    "axial_tilt_deg": None,
                    "insertion_depth_m": None,
                    "estimated_clearance_m": None,
                    "contact_corroboration": None,
                    "reobservation_hint": None,
                    "reason": "evidencescene_unavailable",
                    "latency_ms": 0.0,
                    "cursor": None,
                    "evidence_source": EVIDENCE_SOURCE,
                    "authoritative_completion": False,
                }
            self._sync_evidencescene(ep)
            raw = self.es_bridge.query_precision_feature(
                roi_center_xyz_m=female_roi_center_xyz_m,
                radius_m=float(female_radius_m),
                expected_kind=str(female_expected_kind),
                male_pose=dict(male_pose_or_feature),
                target_insertion_depth_m=target_insertion_depth_m,
                max_radial_error_m=float(max_radial_error_m),
                max_tilt_deg=float(max_tilt_deg),
            )
            mv = raw.get("mating_alignment") or {}
            return {
                "status": str(raw.get("status") or "ok"),
                "evidencescene_version": self.es_bridge.version,
                "decision": str(mv.get("decision") or "unknown"),
                "radial_offset_m": mv.get("radial_offset_m"),
                "lateral_error_xy_m": mv.get("lateral_error_xy_m"),
                "axial_tilt_deg": mv.get("axial_tilt_deg"),
                "insertion_depth_m": mv.get("insertion_depth_m"),
                "estimated_clearance_m": mv.get("estimated_clearance_m"),
                "contact_corroboration": mv.get("contact_corroboration"),
                "reobservation_hint": mv.get("reobservation_hint"),
                "reason": str(mv.get("reason") or raw.get("reason") or ""),
                "latency_ms": float(mv.get("latency_ms") or 0.0),
                "cursor": raw.get("cursor"),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

    def move_dual_arms(
        self,
        *,
        left_target_xyz: Sequence[float] | None = None,
        left_yaw_rad: float | None = None,
        left_gripper: float | None = None,
        right_target_xyz: Sequence[float] | None = None,
        right_yaw_rad: float | None = None,
        right_gripper: float | None = None,
        transit_z: float | None = None,
        allow_stagger_on_collision: bool = True,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """Synchronized shared-timeline 14-DoF dual-arm motion via `sira.dual_arm_scheduler` with stagger fallback."""
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished", "physical_steps": 0}
            if left_target_xyz is None and right_target_xyz is None:
                return {"status": "limit_refusal", "violated_limit": "at_least_one_arm_target_required", "physical_steps": 0}

            state = np.asarray(ep.obs["states"], dtype=np.float32)
            act_l: np.ndarray | None = None
            act_r: np.ndarray | None = None
            if left_target_xyz is not None:
                act_l, diag_l = self.kinematics.plan_arm_trajectory(
                    arm="left",
                    obs=ep.obs,
                    target_xyz=left_target_xyz,
                    in_jaw_yaw_rad=left_yaw_rad,
                    gripper=left_gripper,
                    commanded_grippers=ep.commanded_gripper,
                    commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                    transit_z=transit_z,
                    endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                )
                if act_l is None:
                    return {"status": "limit_refusal", "violated_limit": f"left:{diag_l.get('violated_limit')}", "physical_steps": 0}
            if right_target_xyz is not None:
                act_r, diag_r = self.kinematics.plan_arm_trajectory(
                    arm="right",
                    obs=ep.obs,
                    target_xyz=right_target_xyz,
                    in_jaw_yaw_rad=right_yaw_rad,
                    gripper=right_gripper,
                    commanded_grippers=ep.commanded_gripper,
                    commanded_arm_q=getattr(ep, "commanded_arm_q", None),
                    transit_z=transit_z,
                    endpoint_settle_steps=ROBODOJO_SPEED_POLICY.endpoint_settle_ticks,
                )
                if act_r is None:
                    return {"status": "limit_refusal", "violated_limit": f"right:{diag_r.get('violated_limit')}", "physical_steps": 0}

            l_hold = tuple(float(v) for v in state[0:6]) + (float(ep.commanded_gripper["left"]),)
            r_hold = tuple(float(v) for v in state[7:13]) + (float(ep.commanded_gripper["right"]),)
            l_seq = tuple(tuple(float(v) for v in row) for row in act_l[:, 0:7]) if act_l is not None else (l_hold,)
            r_seq = tuple(tuple(float(v) for v in row) for row in act_r[:, 7:14]) if act_r is not None else (r_hold,)
            root_l = self.kinematics.arm_root("left", ep.obs)
            root_r = self.kinematics.arm_root("right", ep.obs)

            def _check_pair(tick_idx: int, joints_by_arm: Mapping[str, tuple[float, ...]]) -> tuple[bool, str]:
                if (tick_idx % 2) != 0 and tick_idx > 0:
                    return True, ""
                lf = joints_by_arm.get("left", l_hold)
                rf = joints_by_arm.get("right", r_hold)
                return self.kinematics.check_config_collision(
                    root_l,
                    np.asarray(lf[:6], dtype=float),
                    arm="left",
                    peer_root_mat=root_r,
                    q_peer=np.asarray(rf[:6], dtype=float),
                    self_margin_m=0.001,
                    inter_margin_m=0.025,
                )

            sched = schedule_parallel_effectors(
                [
                    ScheduledEffectorTrack(effector_id="left", ticks=l_seq),
                    ScheduledEffectorTrack(effector_id="right", ticks=r_seq),
                ],
                min_separation_m=0.0,
                collision_checker=_check_pair,
                allow_auto_stagger=bool(allow_stagger_on_collision),
                stagger_step_ticks=6,
                max_stagger_ticks=60,
            )
            if not sched.ok:
                c0 = sched.collision_events[0] if sched.collision_events else {}
                return {
                    "status": "limit_refusal",
                    "violated_limit": f"dual_arm_inter_collision at step {c0.get('tick')}: {c0.get('reason', sched.reason)}",
                    "physical_steps": 0,
                }
            merged = np.asarray(
                [row["left"] + row["right"] for row in sched.merged_timeline],
                dtype=np.float32,
            )

            post_g: dict[str, float] = {}
            post_q: dict[str, np.ndarray] = {}
            if act_l is not None:
                post_q["left"] = merged[-1, 0:6].astype(float)
                if left_gripper is not None:
                    post_g["left"] = float(left_gripper)
            if act_r is not None:
                post_q["right"] = merged[-1, 7:13].astype(float)
                if right_gripper is not None:
                    post_g["right"] = float(right_gripper)

            cid = self._next_command_id("dual-move", command_id)
            return self._dispatch_guarded(
                merged,
                cmd_id=cid,
                tool_name="move_dual_arms",
                meta={
                    "left_target_xyz": list(left_target_xyz) if left_target_xyz is not None else None,
                    "right_target_xyz": list(right_target_xyz) if right_target_xyz is not None else None,
                },
                post_commanded_grippers=post_g,
                post_commanded_arm_q=post_q,
            )

    def register_mcp(self, server: McpServer) -> None:
        _arm_state_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "base_xyz_m": {"type": "array", "items": {"type": "number"}},
                "joints_rad": {"type": "array", "items": {"type": "number"}},
                "fingertip_xyz_m": {"type": "array", "items": {"type": "number"}},
                "in_jaw_yaw_rad": {"type": "number"},
                "tilt_from_topdown_rad": {"type": "number"},
                "effective_horizontal_jaw_width_m": {"type": "number"},
                "fingertip_z_skew_m": {"type": "number"},
                "gripper_cmd": {"type": "number"},
                "measured_gripper_ratio": {"type": "number"},
                "finger_width_m": {"type": "number"},
                "finger_encoder_available": {"type": "boolean"},
            },
        }
        _arms_map_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"left": _arm_state_schema, "right": _arm_state_schema},
        }
        _motion_receipt_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "status": {"type": "string"},
                "receipt": {"type": "string"},
                "command_id": {"type": "string"},
                "executed_steps": {"type": "integer"},
                "step_id": {"type": "integer"},
                "remaining_steps": {"type": "integer"},
                "episode_finished": {"type": "boolean"},
                "arms": _arms_map_schema,
                "contact_receipt": {"type": "object"},
                "halted_early": {"type": "boolean"},
                "halt_reason": {"type": "string"},
                "held_lost_mid_carry": {"type": "boolean"},
                "fast_tracking": {"type": ["object", "null"]},
                "infra_error": {"type": "boolean"},
            },
        }
        server.register_tool(
            McpToolSpec(
                name="get_robot_state",
                description=(
                    "Read calibrated Dual ARX X5 proprioceptive state (`left` and `right` arms), task `instruction`, "
                    "support surface `table_z_m`, fingertip pinch centers `fingertip_xyz_m`, `in_jaw_yaw_rad`, "
                    "measured encoder `finger_width_m` (~0.088m open, ~0.000m closed empty, >0.006m stalled on a grasped object), "
                    "and `remaining_steps`."
                ),
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "embodiment": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "episode_id": {"type": "string"},
                        "instruction": {"type": "string"},
                        "step_id": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "max_episode_steps": {"type": "integer"},
                        "control_dt_s": {"type": "number"},
                        "episode_finished": {"type": "boolean"},
                        "infra_error": {"type": ["string", "null"]},
                        "table_z_m": {"type": "number"},
                        "coordinate_frame": {"type": "object"},
                        "arms": _arms_map_schema,
                    },
                },
                read_only=True,
                idempotent=True,
                initial_observation=True,
            ),
            lambda args: self.get_robot_state(),
        )
        server.register_tool(
            McpToolSpec(
                name="detect_objects",
                description=(
                    "Open-vocabulary 2D object detection + GrabCut foreground contour projection onto horizontal plane "
                    "`z = table_z_m + plane_z_offset_m` (robot links & camera post analytically masked out) + medial-axis "
                    "antipodal grasp synthesis. Prefer short single-noun `queries` (e.g. `['box', 'object', 'item']` or specific nouns). "
                    "Returns `center_xy_m`, `bbox_xy_m`, `extent_major_m`, `extent_minor_m`, `major_axis_rad`, `major_axis_vec`, "
                    "`pos_end_xy_m`, `neg_end_xy_m`, `end_width_pos_m`, `end_width_neg_m`, AND medial-axis pinch poses "
                    "`best_grasp_xy_m`, `best_grasp_width_m`, `best_grasp_yaw_rad`, `reachable_arms`, and `grasp_candidates` "
                    "(automatically centering on narrow parallel-sided handles/shafts rather than wide heads/pans)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["queries"],
                    "properties": {
                        "queries": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Open-vocabulary text queries to detect in the camera view.",
                        },
                        "plane_z_offset_m": {
                            "type": "number",
                            "default": 0.015,
                            "description": (
                                "Height offset (meters) above `table_z_m` for planar projection (default 0.015m for low-profile "
                                "tabletop items; for tall objects/containers whose rims sit ~0.12-0.18m above the table, higher "
                                "`plane_z_offset_m` reduces oblique perspective shift from `cam_high`)."
                            ),
                        },
                        "camera": {
                            "type": "string",
                            "enum": list(CAMERAS),
                            "default": "cam_high",
                        },
                        "threshold": {
                            "type": "number",
                            "default": 0.26,
                            "minimum": 0.05,
                            "maximum": 0.95,
                        },
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "camera": {"type": "string"},
                        "evidence_kind": {"type": "string"},
                        "projected_plane_z_m": {"type": "number"},
                        "freshness_status": {"type": "string"},
                        "cursor": {"type": "object"},
                        "count": {"type": "integer"},
                        "objects": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "query": {"type": "string"},
                                    "score": {"type": "number"},
                                    "bbox_px": {"type": "array", "items": {"type": "number"}},
                                    "center_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "bbox_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "extent_major_m": {"type": "number"},
                                    "extent_minor_m": {"type": "number"},
                                    "major_axis_rad": {"type": "number"},
                                    "across_yaw_rad": {"type": "number"},
                                    "opening_check": {"type": "string"},
                                    "major_axis_vec": {"type": "array", "items": {"type": "number"}},
                                    "end_width_pos_m": {"type": "number"},
                                    "end_width_neg_m": {"type": "number"},
                                    "pos_end_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "neg_end_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "best_grasp_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "best_grasp_width_m": {"type": "number"},
                                    "best_grasp_yaw_rad": {"type": "number"},
                                    "grasp_offset_from_center_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "affordance_spec_id": {"type": "string"},
                                    "preferred_affordance": {"type": "string"},
                                    "avoid_parts": {"type": "array", "items": {"type": "string"}},
                                    "prior_consistency": {"type": "string"},
                                    "reachable_arms": {"type": "array", "items": {"type": "string"}},
                                    "preferred_arm": {"type": ["string", "null"]},
                                    "grasp_candidates": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": False,
                                            "properties": {
                                                "xy_m": {"type": "array", "items": {"type": "number"}},
                                                "width_m": {"type": "number"},
                                                "in_jaw_yaw_rad": {"type": "number"},
                                                "along_fraction": {"type": "number"},
                                                "taper_slope": {"type": "number"},
                                                "quality_score": {"type": "number"},
                                                "reachable_arms": {"type": "array", "items": {"type": "string"}},
                                            },
                                        },
                                    },
                                    "rim_grasp_candidates": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": False,
                                            "properties": {
                                                "rim_side": {"type": "string"},
                                                "xy_m": {"type": "array", "items": {"type": "number"}},
                                                "in_jaw_yaw_rad": {"type": "number"},
                                                "reachable_arms": {"type": "array", "items": {"type": "string"}},
                                                "recommended_grip_guard": {"type": "string"},
                                            },
                                        },
                                    },
                                    "segmentation_method": {"type": "string"},
                                },
                            },
                        },
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.detect_objects(
                list(args.get("queries") or []),
                plane_z_offset_m=float(args.get("plane_z_offset_m", 0.015)),
                camera=str(args.get("camera") or "cam_high"),
                threshold=float(args.get("threshold", 0.26)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="detect_object_parts",
                description=(
                    "Upscale an object's `bbox_px` crop `[x0, y0, x1, y1]` and run open-vocabulary detection for directional "
                    "or functional sub-parts (`part_queries`), projecting matched part centers (`center_xy_m`) onto the support plane."
                ),
                input_schema={
                    "type": "object",
                    "required": ["bbox_px", "part_queries"],
                    "properties": {
                        "bbox_px": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "part_queries": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "plane_z_offset_m": {"type": "number", "default": 0.015},
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                        "threshold": {"type": "number", "default": 0.18},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "camera": {"type": "string"},
                        "projected_plane_z_m": {"type": "number"},
                        "count": {"type": "integer"},
                        "parts": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "query": {"type": "string"},
                                    "score": {"type": "number"},
                                    "bbox_px": {"type": "array", "items": {"type": "number"}},
                                    "center_xy_m": {"type": "array", "items": {"type": "number"}},
                                },
                            },
                        },
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.detect_object_parts(
                list(args.get("bbox_px") or [0, 0, 64, 64]),
                list(args.get("part_queries") or []),
                plane_z_offset_m=float(args.get("plane_z_offset_m", 0.015)),
                camera=str(args.get("camera") or "cam_high"),
                threshold=float(args.get("threshold", 0.18)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="classify_crop",
                description=(
                    "Zero-shot local CLIP visual scoring on an image crop `bbox_px` `[x0, y0, x1, y1]` (0 online LLM calls). "
                    "Pass candidate text `prompts` to identify an unknown object crop, OR pass `split_axis_rad` (e.g. `major_axis_rad`) "
                    "to compare `positive_end` (+axis) vs `negative_end` (-axis) half-crops against directional part descriptions."
                ),
                input_schema={
                    "type": "object",
                    "required": ["bbox_px", "prompts"],
                    "properties": {
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "prompts": {"type": "array", "items": {"type": "string"}},
                        "split_axis_rad": {
                            "type": "number",
                            "description": "Optional world XY axis angle (rad) to split crop into positive_end vs negative_end halves.",
                        },
                        "plane_z_offset_m": {"type": "number", "default": 0.015},
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "camera": {"type": "string"},
                        "detail": {"type": "string"},
                        "top_prompt": {"type": "string"},
                        "scores": {"type": "array", "items": {"type": "object"}},
                        "split_axis_rad": {"type": "number"},
                        "positive_end": {"type": "object"},
                        "negative_end": {"type": "object"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.classify_crop(
                list(args.get("bbox_px") or [0, 0, 64, 64]),
                list(args.get("prompts") or []),
                split_axis_rad=float(args["split_axis_rad"]) if args.get("split_axis_rad") is not None else None,
                plane_z_offset_m=float(args.get("plane_z_offset_m", 0.015)),
                camera=str(args.get("camera") or "cam_high"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="move_eef",
                description=(
                    "Move `arm` ('left' or 'right') fingertip pinch center to `[x, y, z]` (meters, environment_origin) "
                    "while holding the peer arm and peer gripper setpoint steady. Pass `transit_z` (e.g. `table_z_m + 0.24`) for safe obstacle-clearing "
                    "up-over-down transfers, or omit `transit_z` for straight-line Cartesian motion (e.g. descent, lift, or horizontal sweep). "
                    "Returns updated `step_id`, `remaining_steps`, `episode_finished`, and `arms` telemetry directly (no extra `get_robot_state` call needed). "
                    "Refuses unreachable, self-colliding, or inter-arm-colliding motions BEFORE actuation with `status='limit_refusal'`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["arm", "x", "y", "z"],
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "z": {"type": "number"},
                        "in_jaw_yaw_rad": {
                            "type": "number",
                            "description": (
                                "World XY yaw (rad) of the parallel finger pads (pinches perpendicular to this angle). "
                                "Align with `major_axis_rad` to pinch across an elongated object's narrow width."
                            ),
                        },
                        "max_tilt_rad": {"type": "number", "default": 0.95},
                        "gripper": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                            "description": "Optional endpoint gripper opening (0.0=closed, 1.0=open). Omit to keep current.",
                        },
                        "gripper_phase": {
                            "type": "string",
                            "enum": ["after_move", "before_descent"],
                            "default": "after_move",
                            "description": "When to actuate `gripper`: 'after_move' (default, closes/opens after reaching target) or 'before_descent' (closes/opens at safe start height BEFORE moving/descending — USE FOR PUSHING/PROBING!).",
                        },
                        "transit_z": {
                            "type": "number",
                            "description": "Optional safe clearance Z (meters) for up -> horizontal -> down transfer.",
                        },
                        "guard_mode": {
                            "type": "string",
                            "enum": ["free_transit", "gentle_touchdown", "firm_seat", "sliding_align"],
                            "description": "Optional proprioceptive contact guard mode (`sira.contact_guard.v1`).",
                        },
                        "stop_on_hard_abort": {"type": "boolean", "default": True},
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema=_motion_receipt_schema,
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.move_eef(
                arm=str(args["arm"]),
                x=float(args["x"]),
                y=float(args["y"]),
                z=float(args["z"]),
                in_jaw_yaw_rad=float(args["in_jaw_yaw_rad"]) if args.get("in_jaw_yaw_rad") is not None else None,
                max_tilt_rad=float(args.get("max_tilt_rad", 0.95)),
                gripper=float(args["gripper"]) if args.get("gripper") is not None else None,
                gripper_phase=str(args.get("gripper_phase") or "after_move"),
                transit_z=float(args["transit_z"]) if args.get("transit_z") is not None else None,
                guard_mode=str(args["guard_mode"]) if args.get("guard_mode") is not None else None,
                stop_on_hard_abort=bool(args.get("stop_on_hard_abort", True)),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="sweep_eef",
                description=(
                    "Smooth multi-waypoint Cartesian sweep/push/slide capability for `arm` ('left' or 'right') along "
                    "`waypoints_xyz` (`[[x, y, z], ...]`) under proprioceptive contact guarding (`guard_mode`). "
                    "Preflights all waypoints for IK and self/inter-arm collision before moving (`limit_refusal`, 0 steps)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["arm", "waypoints_xyz"],
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "waypoints_xyz": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                            "minItems": 1,
                            "maxItems": 16,
                        },
                        "in_jaw_yaw_rad": {"type": "number"},
                        "max_tilt_rad": {"type": "number", "default": 0.95},
                        "gripper": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "guard_mode": {
                            "type": "string",
                            "enum": ["free_transit", "gentle_touchdown", "firm_seat", "sliding_align"],
                            "default": "sliding_align",
                        },
                        "stop_on_hard_abort": {"type": "boolean", "default": True},
                        "approach_z": {"type": "number"},
                        "retract_z": {"type": "number"},
                        "retract_backoff_m": {"type": "number", "minimum": 0.0, "maximum": 0.25, "default": 0.09},
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema=_motion_receipt_schema,
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.sweep_eef(
                arm=str(args["arm"]),
                waypoints_xyz=list(args.get("waypoints_xyz") or []),
                in_jaw_yaw_rad=float(args["in_jaw_yaw_rad"]) if args.get("in_jaw_yaw_rad") is not None else None,
                max_tilt_rad=float(args.get("max_tilt_rad", 0.95)),
                gripper=float(args["gripper"]) if args.get("gripper") is not None else None,
                guard_mode=str(args.get("guard_mode") or "sliding_align"),
                stop_on_hard_abort=bool(args.get("stop_on_hard_abort", True)),
                approach_z=float(args["approach_z"]) if args.get("approach_z") is not None else None,
                retract_z=float(args["retract_z"]) if args.get("retract_z") is not None else None,
                retract_backoff_m=float(args.get("retract_backoff_m", 0.09)),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="measure_pixel",
                description=(
                    "Read-only calibrated pixel-to-plane projection: back-projects any visually identified image pixel "
                    "`(u, v)` in `camera` onto horizontal plane `z = table_z_m + plane_z_offset_m`, returning world "
                    "`world_xyz_m` and `reachable_arms`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["u", "v"],
                    "properties": {
                        "u": {"type": "number"},
                        "v": {"type": "number"},
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                        "plane_z_offset_m": {"type": "number", "default": 0.015},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "camera": {"type": "string"},
                        "pixel_uv": {"type": "array", "items": {"type": "number"}},
                        "world_xyz_m": {"type": "array", "items": {"type": "number"}},
                        "projected_plane_z_m": {"type": "number"},
                        "d_point_d_z_m": {"type": "array", "items": {"type": "number"}},
                        "cross_camera_projections": {"type": "object"},
                        "gripper_relative": {"type": "object"},
                        "reachable_arms": {"type": "array", "items": {"type": "string"}},
                        "evidence_kind": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.measure_pixel(
                u=float(args["u"]),
                v=float(args["v"]),
                camera=str(args.get("camera") or "cam_high"),
                plane_z_offset_m=float(args.get("plane_z_offset_m", 0.015)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="set_gripper",
                description=(
                    "Smoothly ramp `arm` ('left' or 'right') gripper to `open_ratio` (0.0=closed, 1.0=open) and hold "
                    "for `hold_steps`. Returns updated `step_id`, `remaining_steps`, and `arms` directly; check `arms[arm]['finger_width_m']` "
                    "(>0.005m when `open_ratio=0.0` confirms fingers stalled on a grasped object rather than closing empty)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["arm", "open_ratio"],
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "open_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "hold_steps": {"type": "integer", "default": 10, "minimum": 2, "maximum": 25},
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema=_motion_receipt_schema,
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.set_gripper(
                arm=str(args["arm"]),
                open_ratio=float(args["open_ratio"]),
                hold_steps=int(args.get("hold_steps", 10)),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="go_home",
                description=(
                    "Open grippers, lift vertically clear to `transit_z`, and return both left and right ARX X5 arms smoothly "
                    "to their neutral home rest pose. Returns updated `step_id`, `remaining_steps`, and `arms` directly."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "transit_z": {"type": "number", "default": 0.92},
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema=_motion_receipt_schema,
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.go_home(
                transit_z=float(args.get("transit_z", 0.92)),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="finish_episode",
                description=(
                    "NON-IDEMPOTENT: Commit and finalize the active episode once task actions and `go_home()` are complete. "
                    "Keep `park_at_home=True` (default) so the robot holds its verified open home pose until native termination/horizon "
                    "(required for terminal task scoring; `park_at_home=False` aborts early without scoring). "
                    "Pass a stable `command_id` and call AT MOST ONCE; if receipt is `unknown`, call `query_command_status(command_id)`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {
                        "command_id": {"type": "string", "default": "finish-ep-1"},
                        "park_at_home": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "receipt": {"type": "string"},
                        "command_id": {"type": "string"},
                        "episode_id": {"type": "string"},
                        "step_id": {"type": "integer"},
                        "stationary_ticks": {"type": "integer"},
                        "terminated": {"type": "boolean"},
                        "truncated": {"type": "boolean"},
                    },
                },
                read_only=False,
                idempotent=False,
                destructive=True,
                requires_reconciliation=True,
            ),
            lambda args: self.finish_episode(
                command_id=str(args.get("command_id") or "finish-ep-1"),
                park_at_home=bool(args.get("park_at_home", True)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="query_command_status",
                description="Reconcile host command ledger and live step_id for a prior `command_id` when a receipt was `unknown`.",
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {"command_id": {"type": "string"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.query_command_status(str(args.get("command_id") or "")),
        )
        server.register_tool(
            McpToolSpec(
                name="wm_capture_pick_context",
                description=(
                    "Read-only DINOv2 world-model keyframe hook: capture masked tabletop object prototype (`object_bbox_px`) "
                    "and pre-deposit box interior 3x3 patch grid (`box_bbox_px`) before pickup (`authoritative_completion=False`)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["object_bbox_px", "box_bbox_px"],
                    "properties": {
                        "object_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "box_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "context_id": {"type": "string"},
                        "episode_id": {"type": "string"},
                        "captured_step_id": {"type": "integer"},
                        "camera": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.wm_capture_pick_context(
                list(args.get("object_bbox_px") or [0, 0, 64, 64]),
                list(args.get("box_bbox_px") or [0, 0, 64, 64]),
                camera=str(args.get("camera") or "cam_high"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="wm_verify_box_deposit",
                description=(
                    "Read-only occlusion-aware DINOv2 world-model transition check (`EvidenceScene v3.2` tri-state contract): "
                    "compares post-release box interior patches around `drop_xy_m` against pre-pick keyframe `context_id` and "
                    "object prototype (`authoritative_completion=False`). Returns tri-state `decision` (`'yes' | 'no' | 'unknown'`, "
                    "abstaining as `'unknown'` with `reobservation_hint` if a robot arm occludes the view) plus `deposit_corroborated`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["context_id", "box_bbox_px", "drop_xy_m"],
                    "properties": {
                        "context_id": {"type": "string"},
                        "box_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "drop_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "context_id": {"type": "string"},
                        "episode_id": {"type": "string"},
                        "step_id": {"type": "integer"},
                        "decision": {"type": "string"},
                        "occluded_by_robot": {"type": "boolean"},
                        "robot_occlusion_ratio": {"type": "number"},
                        "reobservation_hint": {"type": "object"},
                        "drop_px": {"type": "array", "items": {"type": "number"}},
                        "drop_inside_box_roi": {"type": "boolean"},
                        "drop_patch_surprise": {"type": "number"},
                        "object_proto_cosine": {"type": "number"},
                        "deposit_corroborated": {"type": "boolean"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.wm_verify_box_deposit(
                str(args.get("context_id") or ""),
                list(args.get("box_bbox_px") or [0, 0, 64, 64]),
                list(args.get("drop_xy_m") or [0.0, 0.0]),
                camera=str(args.get("camera") or "cam_high"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="plan_receptacle_slots",
                description=(
                    "Read-only category-agnostic 2D oriented-footprint receptacle packing solver: given live receptacle "
                    "`receptacle_center_xy_m` & `receptacle_bbox_xy_m`, incoming object `object_extent_major_m` & "
                    "`object_extent_minor_m`, `target_yaw_rad`, and `occupied_footprints`, returns collision-minimal "
                    "candidate placement centers `slots[i]['xy_m']` (`authoritative_completion=False`)."
                ),
                input_schema={
                    "type": "object",
                    "required": [
                        "receptacle_center_xy_m",
                        "receptacle_bbox_xy_m",
                        "object_extent_major_m",
                        "object_extent_minor_m",
                        "target_yaw_rad",
                    ],
                    "properties": {
                        "receptacle_center_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "receptacle_bbox_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "object_extent_major_m": {"type": "number", "minimum": 0.005},
                        "object_extent_minor_m": {"type": "number", "minimum": 0.005},
                        "target_yaw_rad": {"type": "number"},
                        "receptacle_yaw_rad": {
                            "type": "number",
                            "description": "Optional measured receptacle `major_axis_rad` so rotated containers pack strictly within their oriented walls.",
                        },
                        "receptacle_extent_major_m": {"type": "number", "minimum": 0.020},
                        "receptacle_extent_minor_m": {"type": "number", "minimum": 0.020},
                        "occupied_footprints": {"type": "array", "items": {"type": "object"}},
                        "wall_margin_ratio": {"type": "number", "default": 0.19},
                        "min_clearance_m": {"type": "number", "default": 0.008},
                        "top_k": {"type": "integer", "default": 4, "minimum": 1, "maximum": 12},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                        "unit_heading_vec": {"type": "array", "items": {"type": "number"}},
                        "recommended_yaw_rad": {"type": "number"},
                        "projected_object_half_xy_m": {"type": "array", "items": {"type": "number"}},
                        "usable_interior_half_xy_m": {"type": "array", "items": {"type": "number"}},
                        "slack_xy_m": {"type": "array", "items": {"type": "number"}},
                        "slots": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "xy_m": {"type": "array", "items": {"type": "number"}},
                                    "cost": {"type": "number"},
                                    "collision_free": {"type": "boolean"},
                                },
                            },
                        },
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.plan_receptacle_slots(
                receptacle_center_xy_m=list(args.get("receptacle_center_xy_m") or [0.0, 0.0]),
                receptacle_bbox_xy_m=list(args.get("receptacle_bbox_xy_m") or [0.0, 0.0, 0.1, 0.1]),
                object_extent_major_m=float(args.get("object_extent_major_m", 0.10)),
                object_extent_minor_m=float(args.get("object_extent_minor_m", 0.04)),
                target_yaw_rad=float(args.get("target_yaw_rad", 0.0)),
                receptacle_yaw_rad=float(args["receptacle_yaw_rad"]) if args.get("receptacle_yaw_rad") is not None else None,
                receptacle_extent_major_m=float(args["receptacle_extent_major_m"])
                if args.get("receptacle_extent_major_m") is not None
                else None,
                receptacle_extent_minor_m=float(args["receptacle_extent_minor_m"])
                if args.get("receptacle_extent_minor_m") is not None
                else None,
                occupied_footprints=list(args.get("occupied_footprints") or []),
                wall_margin_ratio=float(args.get("wall_margin_ratio", 0.19)),
                min_clearance_m=float(args.get("min_clearance_m", 0.008)),
                top_k=int(args.get("top_k", 4)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="measure_region_3d",
                description=(
                    "Read-only multi-view plane-sweep stereo 3D region & container-rim elevation measurement: "
                    "matches edge patches inside `bbox_px` from `primary_camera` against `secondary_camera` (`'auto'` scans wrist cameras) "
                    "using calibrated world-plane homography + `triangulate_two_rays_3d` (`authoritative_completion=False`). "
                    "When stereo overlap suffices (`valid=True`), returns true 3D `rim_z_m`, `safe_release_z_m`, and parallax-free "
                    "`calibrated_center_xy_m` / `calibrated_bbox_xy_m` / `calibrated_major_axis_rad`; otherwise abstains honestly (`valid=False`, `decision='unknown'`) "
                    "with a kinematically reachable `reobservation_hint` (`recommended_arm`, `recommended_viewpoint_xyz_m`)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["bbox_px"],
                    "properties": {
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "primary_camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                        "secondary_camera": {"type": "string", "enum": ["auto", *CAMERAS], "default": "auto"},
                        "max_skew_m": {"type": "number", "default": 0.020},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "valid": {"type": "boolean"},
                        "decision": {"type": "string"},
                        "inlier_count": {"type": "integer"},
                        "primary_camera": {"type": "string"},
                        "secondary_camera": {"type": "string"},
                        "rim_z_m": {"type": "number"},
                        "surface_median_z_m": {"type": "number"},
                        "height_above_table_m": {"type": "number"},
                        "safe_release_z_m": {"type": "number"},
                        "calibrated_center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "calibrated_bbox_xy_m": {"type": "array", "items": {"type": "number"}},
                        "calibrated_major_axis_rad": {"type": "number"},
                        "calibrated_extent_major_m": {"type": "number"},
                        "calibrated_extent_minor_m": {"type": "number"},
                        "reason": {"type": "string"},
                        "reobservation_hint": {"type": "object"},
                        "cursor": {"type": "object"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.measure_region_3d(
                list(args.get("bbox_px") or [0, 0, 64, 64]),
                primary_camera=str(args.get("primary_camera") or "cam_high"),
                secondary_camera=str(args.get("secondary_camera") or "auto"),
                max_skew_m=float(args.get("max_skew_m", 0.020)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="query_object_affordances",
                description=(
                    "Read-only EvidenceScene v3.3 3D structural affordance & physical prior-consistency analyzer: "
                    "fuses calibrated multi-view stereo 3D surfaces inside `bbox_px` with dataset-derived physical priors "
                    "(`ObjectKnowledgeRegistry` + `AffordanceAnalyzer`) to certify hollow rims, protruding handles, tapered necks, "
                    "and table-cleared body grasps (`grasp_xyz_m`, `in_jaw_yaw_rad` directly in the host parallel-pad convention, "
                    "`grasp_offset_from_center_xy_m`, `prior_consistency`). Abstains (`valid=False`, `decision='unknown'`) with a "
                    "reachable `reobservation_hint` when wrist stereo overlap is missing."
                ),
                input_schema={
                    "type": "object",
                    "required": ["bbox_px"],
                    "properties": {
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "label": {"type": "string", "default": ""},
                        "intent": {"type": "string", "default": "grasp"},
                        "avoid_parts": {"type": "array", "items": {"type": "string"}},
                        "primary_camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                        "secondary_camera": {"type": "string", "enum": ["auto", *CAMERAS], "default": "auto"},
                        "max_skew_m": {"type": "number", "default": 0.022},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "valid": {"type": "boolean"},
                        "geometry_valid": {"type": "boolean"},
                        "decision": {"type": "string"},
                        "inlier_count": {"type": "integer"},
                        "primary_camera": {"type": "string"},
                        "secondary_camera": {"type": "string"},
                        "prior_consistency": {"type": "string"},
                        "spec_id": {"type": "string"},
                        "inferred_pose_state": {"type": "string"},
                        "height_m": {"type": "number"},
                        "top_z_m": {"type": "number"},
                        "minor_width_m": {"type": "number"},
                        "major_length_m": {"type": "number"},
                        "principal_axis_yaw_rad": {"type": "number"},
                        "is_hollow": {"type": "boolean"},
                        "rim_z_m": {"type": "number"},
                        "has_protruding_handle": {"type": "boolean"},
                        "best_affordance_type": {"type": "string"},
                        "target_part": {"type": "string"},
                        "grasp_xyz_m": {"type": "array", "items": {"type": "number"}},
                        "in_jaw_yaw_rad": {"type": "number"},
                        "jaw_yaw_rad": {"type": "number"},
                        "required_jaw_width_m": {"type": "number"},
                        "table_clearance_m": {"type": "number"},
                        "grasp_offset_from_center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "reason": {"type": "string"},
                        "reobservation_hint": {"type": "object"},
                        "cursor": {"type": "object"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.query_object_affordances(
                list(args.get("bbox_px") or [0, 0, 64, 64]),
                label=str(args.get("label") or ""),
                intent=str(args.get("intent") or "grasp"),
                avoid_parts=list(args.get("avoid_parts") or ()),
                primary_camera=str(args.get("primary_camera") or "cam_high"),
                secondary_camera=str(args.get("secondary_camera") or "auto"),
                max_skew_m=float(args.get("max_skew_m", 0.022)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="triangulate_stereo_point",
                description=(
                    "Read-only two-camera calibrated ray triangulation (`triangulate_two_rays_3d`): given corresponding pixel "
                    "coordinates `uv_a_px` in `camera_a` and `uv_b_px` in `camera_b`, returns exact 3D `xyz_m` when epipolar "
                    "skew <= `max_skew_m` (`valid=False` otherwise; zero assumed Z heights)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["uv_a_px", "camera_a", "uv_b_px", "camera_b"],
                    "properties": {
                        "uv_a_px": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "camera_a": {"type": "string", "enum": list(CAMERAS)},
                        "uv_b_px": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "camera_b": {"type": "string", "enum": list(CAMERAS)},
                        "max_skew_m": {"type": "number", "default": 0.035},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                        "valid": {"type": "boolean"},
                        "xyz_m": {"type": "array", "items": {"type": "number"}},
                        "skew_distance_m": {"type": "number"},
                        "parallax_rad": {"type": "number"},
                        "depth_a_m": {"type": "number"},
                        "depth_b_m": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.triangulate_stereo_point(
                list(args.get("uv_a_px") or [0.0, 0.0]),
                str(args.get("camera_a") or "cam_high"),
                list(args.get("uv_b_px") or [0.0, 0.0]),
                str(args.get("camera_b") or "cam_left_wrist"),
                max_skew_m=float(args.get("max_skew_m", 0.035)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="estimate_heading_axis",
                description=(
                    "Read-only multi-cue object heading resolver: fuses rotated CLIP half-crops + upscaled sub-part detections "
                    "inside `bbox_px` to determine which end of the object matches `positive_prompts` (front/working end) vs "
                    "`negative_prompts` (back/handle end), returning calibrated world XY `heading_rad`, `confidence`, "
                    "`front_end_xy_m`, and `back_end_xy_m`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["bbox_px", "positive_prompts", "negative_prompts"],
                    "properties": {
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "positive_prompts": {"type": "array", "items": {"type": "string"}},
                        "negative_prompts": {"type": "array", "items": {"type": "string"}},
                        "plane_z_offset_m": {"type": "number", "default": 0.015},
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                        "heading_rad": {"type": "number"},
                        "heading_vec": {"type": "array", "items": {"type": "number"}},
                        "major_axis_rad": {"type": "number"},
                        "confidence": {"type": "number"},
                        "ambiguous": {"type": "boolean"},
                        "parts_vote": {"type": "number"},
                        "clip_vote": {"type": "number"},
                        "matched_parts": {"type": "array", "items": {"type": "object"}},
                        "front_end_xy_m": {"type": "array", "items": {"type": "number"}},
                        "back_end_xy_m": {"type": "array", "items": {"type": "number"}},
                        "front_end_px": {"type": ["array", "null"], "items": {"type": "number"}},
                        "back_end_px": {"type": ["array", "null"], "items": {"type": "number"}},
                        "center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "recommended_action": {"type": "string"},
                        "overlay_rendered": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.estimate_heading_axis(
                list(args.get("bbox_px") or [0, 0, 64, 64]),
                list(args.get("positive_prompts") or []),
                list(args.get("negative_prompts") or []),
                plane_z_offset_m=float(args.get("plane_z_offset_m", 0.015)),
                camera=str(args.get("camera") or "cam_high"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="plan_push_strokes",
                description=(
                    "Read-only 2D surface-gathering corridor planner: given dispersed surface item coordinates `points_xy_m` "
                    "and an intake `target_xy_m`, computes minimal width-bounded linear push strokes (`start_xy_m`, `end_xy_m`, "
                    "`push_heading_rad`, `perpendicular_jaw_yaw_rad`)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["points_xy_m", "target_xy_m"],
                    "properties": {
                        "points_xy_m": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        },
                        "target_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "tool_width_m": {"type": "number", "default": 0.080},
                        "approach_backoff_m": {"type": "number", "default": 0.060},
                        "follow_through_m": {"type": "number", "default": 0.020},
                        "max_strokes": {"type": "integer", "default": 6, "minimum": 1, "maximum": 12},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "contract_version": {"type": "string"},
                        "status": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                        "input_points_count": {"type": "integer"},
                        "strokes_count": {"type": "integer"},
                        "strokes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "start_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "end_xy_m": {"type": "array", "items": {"type": "number"}},
                                    "push_dir_unit": {"type": "array", "items": {"type": "number"}},
                                    "push_heading_rad": {"type": "number"},
                                    "perpendicular_jaw_yaw_rad": {"type": "number"},
                                    "stroke_length_m": {"type": "number"},
                                    "captured_count": {"type": "integer"},
                                },
                            },
                        },
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.plan_push_strokes(
                points_xy_m=list(args.get("points_xy_m") or []),
                target_xy_m=list(args.get("target_xy_m") or [0.0, 0.0]),
                tool_width_m=float(args.get("tool_width_m", 0.080)),
                approach_backoff_m=float(args.get("approach_backoff_m", 0.060)),
                follow_through_m=float(args.get("follow_through_m", 0.020)),
                max_strokes=int(args.get("max_strokes", 6)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="grasp_object",
                description=(
                    "Closed-loop contact-verified grasp capability: moves `arm` open gripper over `[x, y]` at `transit_z`, "
                    "performs close-range `cam_<arm>_wrist` medial-axis visual alignment + `cam_high`/`cam_wrist` stereo Z "
                    "triangulation (`use_wrist_cam_servo=True`), descends vertically to `z` at `in_jaw_yaw_rad`, closes jaws, "
                    "lifts vertically to `lift_z`, and verifies encoder stall (`grasp_verified`). Automatically re-opens jaws if "
                    "empty (`grasp_verified=False`). Returns `picked_point_xy_m`, `picked_jaw_yaw_rad`, and updated `arms`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["arm", "x", "y", "z", "in_jaw_yaw_rad"],
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "z": {"type": "number"},
                        "in_jaw_yaw_rad": {"type": "number"},
                        "lift_z": {"type": "number"},
                        "transit_z": {"type": "number"},
                        "use_wrist_cam_servo": {"type": "boolean", "default": True},
                        "head_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "target_query": {"type": "string"},
                        "guard_mode": {
                            "type": "string",
                            "enum": ["free_transit", "gentle_touchdown", "firm_seat", "sliding_align"],
                        },
                        "grip_guard": {
                            "type": "string",
                            "enum": ["none", "thin_object", "non_empty", "rigid_object", "wide_object"],
                            "default": "non_empty",
                        },
                        "min_aperture_m": {"type": "number", "minimum": 0.0, "maximum": 0.085},
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "receipt": {"type": "string"},
                        "command_id": {"type": "string"},
                        "executed_steps": {"type": "integer"},
                        "grasp_verified": {"type": "boolean"},
                        "grasp_stability": {"type": "string"},
                        "lift_slip_delta_m": {"type": ["number", "null"]},
                        "lift_slip_ratio": {"type": ["number", "null"]},
                        "recommend_regrasp": {"type": "boolean"},
                        "carry_speed_scale": {"type": "number"},
                        "slip_warning": {"type": "string"},
                        "failure_reason": {"type": "string"},
                        "top_face_blocked_during_descent": {"type": "boolean"},
                        "top_face_recovery_attempted": {"type": "boolean"},
                        "top_face_recovery_shift_xy_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "grip_guard": {"type": "string"},
                        "effective_min_aperture_m": {"type": "number"},
                        "closed_finger_width_m": {"type": "number"},
                        "lifted_finger_width_m": {"type": "number"},
                        "endpoint_residual_m": {"type": "object"},
                        "eef_tilt_rad": {"type": "number"},
                        "effective_horizontal_jaw_width_m": {"type": "number"},
                        "picked_point_xy_m": {"type": "array", "items": {"type": "number"}},
                        "picked_object_center_xy_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "picked_jaw_yaw_rad": {"type": "number"},
                        "servo_refined": {"type": "boolean"},
                        "stereo_triangulated": {"type": "boolean"},
                        "held_entity_id": {"type": ["string", "null"]},
                        "tracking_events": {"type": "array", "items": {"type": "object"}},
                        "contact_receipt": {"type": "object"},
                        "step_id": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "episode_finished": {"type": "boolean"},
                        "infra_error": {"type": "boolean"},
                        "arms": _arms_map_schema,
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.grasp_object(
                arm=str(args["arm"]),
                x=float(args["x"]),
                y=float(args["y"]),
                z=float(args["z"]),
                in_jaw_yaw_rad=float(args["in_jaw_yaw_rad"]),
                lift_z=float(args["lift_z"]) if args.get("lift_z") is not None else None,
                transit_z=float(args["transit_z"]) if args.get("transit_z") is not None else None,
                use_wrist_cam_servo=bool(args.get("use_wrist_cam_servo", True)),
                head_bbox_px=list(args["head_bbox_px"]) if args.get("head_bbox_px") is not None else None,
                target_query=str(args["target_query"]) if args.get("target_query") is not None else None,
                guard_mode=str(args["guard_mode"]) if args.get("guard_mode") is not None else None,
                grip_guard=str(args.get("grip_guard") or "non_empty"),
                min_aperture_m=float(args["min_aperture_m"]) if args.get("min_aperture_m") is not None else None,
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="place_held_object",
                description=(
                    "Closed-loop SE(2) rigid-body placement capability: transports the object held by `arm` at high clearance "
                    "`transit_z` (elevated for `min_rim_z_m + carried_height_m`), monitors encoder slip mid-carry, optionally "
                    "re-verifies `destination_query` before descent to compensate container displacement, descends under "
                    "proprioceptive `guard_mode`, opens jaws smoothly, and retreats vertically before lateral travel."
                ),
                input_schema={
                    "type": "object",
                    "required": ["arm", "target_center_xy_m", "release_z"],
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "target_center_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "release_z": {"type": "number"},
                        "target_heading_rad": {"type": "number"},
                        "pick_point_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "pick_center_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "pick_heading_rad": {"type": "number"},
                        "pick_jaw_yaw_rad": {"type": "number"},
                        "in_jaw_yaw_rad": {"type": "number"},
                        "min_rim_z_m": {"type": "number"},
                        "transit_z": {"type": "number"},
                        "carried_height_m": {"type": "number", "default": 0.0, "minimum": 0.0, "maximum": 0.16},
                        "destination_query": {"type": "string"},
                        "destination_region_id": {"type": "string"},
                        "verify_destination_before_release": {"type": "boolean", "default": False},
                        "guard_mode": {
                            "type": "string",
                            "enum": ["free_transit", "gentle_touchdown", "firm_seat", "sliding_align"],
                            "default": "gentle_touchdown",
                        },
                        "monitor_held_slip": {"type": "boolean", "default": True},
                        "retreat_to_home_xy": {"type": "boolean", "default": False},
                        "retreat_mode": {
                            "type": "string",
                            "enum": ["auto", "home", "local_backoff", "none"],
                            "default": "auto",
                        },
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "receipt": {"type": "string"},
                        "command_id": {"type": "string"},
                        "executed_steps": {"type": "integer"},
                        "halted_early": {"type": "boolean"},
                        "halt_reason": {"type": "string"},
                        "held_until_release": {"type": "boolean"},
                        "held_lost_mid_carry": {"type": "boolean"},
                        "released": {"type": "boolean"},
                        "se2_placement_mode": {"type": "string"},
                        "destination_shift_m": {"type": "number"},
                        "destination_adjusted": {"type": "boolean"},
                        "destination_check_occluded": {"type": "boolean"},
                        "destination_stability_verdict": {"type": ["object", "null"]},
                        "transit_z_m": {"type": "number"},
                        "target_center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "drop_fingertip_xy_m": {"type": "array", "items": {"type": "number"}},
                        "applied_lever_arm_xy_m": {"type": "array", "items": {"type": "number"}},
                        "drop_jaw_yaw_rad": {"type": "number"},
                        "effective_release_z_m": {"type": "number"},
                        "swept_clearance": {"type": ["object", "null"]},
                        "region_merge_receipt": {"type": ["object", "null"]},
                        "relocation_verdict": {"type": ["object", "null"]},
                        "tracking_events": {"type": "array", "items": {"type": "object"}},
                        "contact_receipt": {"type": "object"},
                        "step_id": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "episode_finished": {"type": "boolean"},
                        "infra_error": {"type": "boolean"},
                        "arms": _arms_map_schema,
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.place_held_object(
                arm=str(args["arm"]),
                target_center_xy_m=list(args.get("target_center_xy_m") or [0.0, 0.0]),
                release_z=float(args["release_z"]),
                target_heading_rad=float(args["target_heading_rad"]) if args.get("target_heading_rad") is not None else None,
                pick_point_xy_m=list(args["pick_point_xy_m"]) if args.get("pick_point_xy_m") is not None else None,
                pick_center_xy_m=list(args["pick_center_xy_m"]) if args.get("pick_center_xy_m") is not None else None,
                pick_heading_rad=float(args["pick_heading_rad"]) if args.get("pick_heading_rad") is not None else None,
                pick_jaw_yaw_rad=float(args["pick_jaw_yaw_rad"]) if args.get("pick_jaw_yaw_rad") is not None else None,
                in_jaw_yaw_rad=float(args["in_jaw_yaw_rad"]) if args.get("in_jaw_yaw_rad") is not None else None,
                min_rim_z_m=float(args["min_rim_z_m"]) if args.get("min_rim_z_m") is not None else None,
                transit_z=float(args["transit_z"]) if args.get("transit_z") is not None else None,
                carried_height_m=float(args.get("carried_height_m", 0.0)),
                destination_query=str(args["destination_query"]) if args.get("destination_query") is not None else None,
                destination_region_id=(
                    str(args["destination_region_id"]) if args.get("destination_region_id") is not None else None
                ),
                verify_destination_before_release=bool(args.get("verify_destination_before_release", False)),
                guard_mode=str(args.get("guard_mode") or "gentle_touchdown"),
                monitor_held_slip=bool(args.get("monitor_held_slip", True)),
                retreat_to_home_xy=bool(args.get("retreat_to_home_xy", False)),
                retreat_mode=str(args.get("retreat_mode") or "auto"),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="observe_roi",
                description=(
                    "Read-only zero-step zoomed ROI inspection: crops `bbox_px=[x0,y0,x1,y1]` from `camera` at `zoom` (1..4x) "
                    "preserving full-frame yellow pixel coordinate ticks and projecting optional 3D `marks` "
                    "(`[{world_xyz_m:[x,y,z], label:'...'}]`). Rendered image attaches automatically on next turn."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "camera": {"type": "string", "enum": list(CAMERAS), "default": "cam_high"},
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "zoom": {"type": "number", "minimum": 1.0, "maximum": 4.0, "default": 2.5},
                        "marks": {"type": "array", "items": {"type": "object"}},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "camera": {"type": "string"},
                        "crop_bbox_px": {"type": "array", "items": {"type": "integer"}},
                        "zoom": {"type": "number"},
                        "output_size_px": {"type": "array", "items": {"type": "integer"}},
                        "projected_marks": {"type": "array", "items": {"type": "object"}},
                        "overlay_resource_uri": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.observe_roi(
                camera=str(args.get("camera") or "cam_high"),
                bbox_px=list(args["bbox_px"]) if args.get("bbox_px") is not None else None,
                zoom=float(args.get("zoom", 2.5)),
                marks=list(args.get("marks") or ()),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="preview_motion",
                description=(
                    "Read-only paused-world pre-execution trajectory preview (0 physics steps): verifies IK, self/inter-arm "
                    "collision, table-edge bounds, swept hand+load clearance against `obstacle_boxes_xyz`, and step cost. "
                    "Projects the planned path + green +-36mm jaw-opening crossbar onto `cam_high` (`sira://overlays/latest`) "
                    "and returns bisection reachable `alternatives` whenever a target is unreachable."
                ),
                input_schema={
                    "type": "object",
                    "required": ["arm", "x", "y", "z"],
                    "properties": {
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "z": {"type": "number"},
                        "in_jaw_yaw_rad": {"type": "number"},
                        "transit_z": {"type": "number"},
                        "gripper": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "gripper_phase": {"type": "string", "enum": ["after_move", "before_descent"], "default": "after_move"},
                        "carried_height_m": {"type": "number", "minimum": 0.0, "maximum": 0.16, "default": 0.0},
                        "obstacle_boxes_xyz": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6},
                        },
                        "exclude_entity_ids": {"type": "array", "items": {"type": "string"}},
                        "exclude_goal_radius_m": {"type": "number", "minimum": 0.0, "maximum": 0.25},
                        "render_overlay": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "feasible": {"type": "boolean"},
                        "clean": {"type": "boolean"},
                        "violated_limit": {"type": "string"},
                        "planned_steps": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "remaining_steps_after": {"type": "integer"},
                        "eef_tilt_rad": {"type": ["number", "null"]},
                        "effective_horizontal_jaw_width_m": {"type": ["number", "null"]},
                        "fingertip_z_skew_m": {"type": ["number", "null"]},
                        "warnings": {"type": "array", "items": {"type": "string"}},
                        "obstacle_hits": {"type": "array", "items": {"type": "object"}},
                        "swept_clearance": {"type": ["object", "null"]},
                        "tool_tip_clearance": {"type": ["object", "null"]},
                        "alternatives": {"type": "array", "items": {"type": "object"}},
                        "overlay_rendered": {"type": "boolean"},
                        "overlay_resource_uri": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.preview_motion(
                arm=str(args["arm"]),
                x=float(args["x"]),
                y=float(args["y"]),
                z=float(args["z"]),
                in_jaw_yaw_rad=float(args["in_jaw_yaw_rad"]) if args.get("in_jaw_yaw_rad") is not None else None,
                transit_z=float(args["transit_z"]) if args.get("transit_z") is not None else None,
                gripper=float(args["gripper"]) if args.get("gripper") is not None else None,
                gripper_phase=str(args.get("gripper_phase") or "after_move"),
                carried_height_m=float(args.get("carried_height_m", 0.0)),
                obstacle_boxes_xyz=list(args.get("obstacle_boxes_xyz") or ()),
                exclude_entity_ids=list(args.get("exclude_entity_ids") or ()),
                exclude_goal_radius_m=(
                    float(args["exclude_goal_radius_m"]) if args.get("exclude_goal_radius_m") is not None else None
                ),
                render_overlay=bool(args.get("render_overlay", True)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="move_dual_arms",
                description=(
                    "Synchronized shared-timeline 14-DoF dual-arm motion: moves `left` and `right` arms simultaneously "
                    "in `max(steps_L, steps_R)` ticks after preflight self- and inter-arm collision checks."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "left_target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "left_yaw_rad": {"type": "number"},
                        "left_gripper": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "right_target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "right_yaw_rad": {"type": "number"},
                        "right_gripper": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "transit_z": {"type": "number"},
                        "allow_stagger_on_collision": {"type": "boolean", "default": True},
                        "command_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema=_motion_receipt_schema,
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.move_dual_arms(
                left_target_xyz=list(args["left_target_xyz"]) if args.get("left_target_xyz") is not None else None,
                left_yaw_rad=float(args["left_yaw_rad"]) if args.get("left_yaw_rad") is not None else None,
                left_gripper=float(args["left_gripper"]) if args.get("left_gripper") is not None else None,
                right_target_xyz=list(args["right_target_xyz"]) if args.get("right_target_xyz") is not None else None,
                right_yaw_rad=float(args["right_yaw_rad"]) if args.get("right_yaw_rad") is not None else None,
                right_gripper=float(args["right_gripper"]) if args.get("right_gripper") is not None else None,
                transit_z=float(args["transit_z"]) if args.get("transit_z") is not None else None,
                allow_stagger_on_collision=bool(args.get("allow_stagger_on_collision", True)),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="get_scene_summary",
                description=(
                    "Read-only EvidenceScene v4.0.0 Pillar 1+4 scene state & delta summary (0 steps): returns stereo-verified "
                    "3D volumetric entities (`stereo_verified_entities_3d`), honest monocular 2D foreground components, "
                    "structured `scene_delta` since prior revision, held lifecycles, and 4D tracking events."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "include_delta": {"type": "boolean", "default": True},
                        "force_refresh": {"type": "boolean", "default": False},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "step_id": {"type": "integer"},
                        "stereo_verified_entities_3d": {"type": "array", "items": {"type": "object"}},
                        "residual_entities_count": {"type": "integer"},
                        "residual_entities_3d": {"type": "array", "items": {"type": "object"}},
                        "monocular_2d_table_contacts_count": {"type": "integer"},
                        "monocular_2d_table_contacts": {"type": "array", "items": {"type": "object"}},
                        "monocular_foreground_2d_count": {"type": "integer"},
                        "monocular_foreground_2d": {"type": "array", "items": {"type": "object"}},
                        "scene_delta": {"type": ["object", "null"]},
                        "held_entities_by_arm": {"type": "object"},
                        "recent_tracking_events": {"type": "array", "items": {"type": "object"}},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.get_scene_summary(
                include_delta=bool(args.get("include_delta", True)),
                force_refresh=bool(args.get("force_refresh", False)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="measure_planar_alignment",
                description=(
                    "Read-only calibrated 1mm/px orthographic SE(2) planar alignment measurement (0 steps): segments a tabletop "
                    "source object (`source_bbox_px`) and registers it against a target planar mark (`target_bbox_px` or an "
                    "episode-local unoccluded `target_template_id` captured on Turn 1). Returns exact `current_iou`, `dx_m`, "
                    "`dy_m`, `dyaw_deg`, `rotation_sense`, and `aligned` even when the object heavily overlaps the target."
                ),
                input_schema={
                    "type": "object",
                    "required": ["source_bbox_px"],
                    "properties": {
                        "source_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "target_bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "target_template_id": {"type": "string"},
                        "capture_target_template": {"type": "boolean", "default": True},
                        "camera": {"type": "string", "enum": ["cam_high"], "default": "cam_high"},
                        "plane_z_offset_m": {"type": "number", "default": 0.012},
                        "target_plane_z_offset_m": {"type": "number", "default": 0.001},
                        "source_query": {"type": "string"},
                        "target_query": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "valid": {"type": "boolean"},
                        "detail": {"type": "string"},
                        "target_template_id": {"type": "string"},
                        "current_iou": {"type": "number"},
                        "registered_best_iou": {"type": "number"},
                        "iou_to_registered_ratio": {"type": "number"},
                        "aligned": {"type": "boolean"},
                        "dx_m": {"type": "number"},
                        "dy_m": {"type": "number"},
                        "translation_err_m": {"type": "number"},
                        "dyaw_deg": {"type": "number"},
                        "rotation_sense": {"type": "string"},
                        "source_center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "target_center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "source_area_cm2": {"type": "number"},
                        "target_area_cm2": {"type": "number"},
                        "ortho_resolution_mm": {"type": "number"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.measure_planar_alignment(
                source_bbox_px=list(args["source_bbox_px"]),
                target_bbox_px=list(args["target_bbox_px"]) if args.get("target_bbox_px") is not None else None,
                target_template_id=args.get("target_template_id"),
                capture_target_template=bool(args.get("capture_target_template", True)),
                camera=str(args.get("camera") or "cam_high"),
                plane_z_offset_m=float(args.get("plane_z_offset_m", 0.012)),
                target_plane_z_offset_m=float(args.get("target_plane_z_offset_m", 0.001)),
                source_query=args.get("source_query"),
                target_query=args.get("target_query"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="measure_precision_feature",
                description=(
                    "Read-only EvidenceScene v4.0.0 Pillar 3 bimodal foreground & sub-cm precision feature extractor (0 steps): "
                    "separates foreground from tabletop background inside `roi_center_xyz_m` (`radius_m`) and fits thin-wall, "
                    "cylinder, planar edge, or bore-hole geometry when stereo-verified points are present."
                ),
                input_schema={
                    "type": "object",
                    "required": ["roi_center_xyz_m"],
                    "properties": {
                        "roi_center_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "radius_m": {"type": "number", "minimum": 0.015, "maximum": 0.25, "default": 0.08},
                        "expected_kind": {"type": "string"},
                        "min_separation_m": {"type": "number", "minimum": 0.001, "maximum": 0.05, "default": 0.004},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "is_bimodal": {"type": "boolean"},
                        "observability": {"type": "string"},
                        "fg_bg_separation_m": {"type": ["number", "null"]},
                        "foreground_pixel_count": {"type": "integer"},
                        "observing_camera_ids": {"type": "array", "items": {"type": "string"}},
                        "feature": {"type": ["object", "null"]},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.measure_precision_feature(
                roi_center_xyz_m=list(args.get("roi_center_xyz_m") or [0.0, 0.0, 0.78]),
                radius_m=float(args.get("radius_m", 0.08)),
                expected_kind=str(args["expected_kind"]) if args.get("expected_kind") is not None else None,
                min_separation_m=float(args.get("min_separation_m", 0.004)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="assess_mating_alignment",
                description=(
                    "Read-only EvidenceScene v4.0.0 Pillar 3 geometric mating alignment assessment (0 steps): evaluates radial "
                    "offset, lateral XY error, axial tilt, and clearance between a male feature/pose and a female ROI."
                ),
                input_schema={
                    "type": "object",
                    "required": ["male_pose_or_feature", "female_roi_center_xyz_m"],
                    "properties": {
                        "male_pose_or_feature": {"type": "object"},
                        "female_roi_center_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "female_radius_m": {"type": "number", "minimum": 0.015, "maximum": 0.20, "default": 0.06},
                        "max_radial_error_m": {"type": "number", "minimum": 0.0005, "maximum": 0.05, "default": 0.004},
                        "max_tilt_deg": {"type": "number", "minimum": 0.5, "maximum": 45.0, "default": 5.0},
                        "target_insertion_depth_m": {"type": "number"},
                        "female_expected_kind": {"type": "string", "default": "bore_hole"},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "radial_offset_m": {"type": ["number", "null"]},
                        "lateral_error_xy_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "axial_tilt_deg": {"type": ["number", "null"]},
                        "insertion_depth_m": {"type": ["number", "null"]},
                        "estimated_clearance_m": {"type": ["number", "null"]},
                        "contact_corroboration": {"type": ["string", "null"]},
                        "reobservation_hint": {"type": ["object", "null"]},
                        "reason": {"type": "string"},
                        "latency_ms": {"type": "number"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.assess_mating_alignment(
                male_pose_or_feature=dict(args.get("male_pose_or_feature") or {}),
                female_roi_center_xyz_m=list(args.get("female_roi_center_xyz_m") or [0.0, 0.0, 0.78]),
                female_radius_m=float(args.get("female_radius_m", 0.06)),
                max_radial_error_m=float(args.get("max_radial_error_m", 0.004)),
                max_tilt_deg=float(args.get("max_tilt_deg", 5.0)),
                target_insertion_depth_m=(
                    float(args["target_insertion_depth_m"]) if args.get("target_insertion_depth_m") is not None else None
                ),
                female_expected_kind=str(args.get("female_expected_kind") or "bore_hole"),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="query_entity_affordances",
                description=(
                    "Read-only EvidenceScene v4.1.1 3D grasp synthesis with neighbor-clearance checking and robot link "
                    "exclusion (0 steps). Pass `entity_id` (from `get_scene_summary`), `seed_world_xyz_m`, or `bbox_px`. "
                    "Converts ES's `plus_z_approach_plus_x_jaw` proposals directly to RoboDojo ARX X5 `arx_in_jaw_yaw_rad` "
                    "(zero 90-deg offset) with IK-verified `reachable_arms`."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "entity_id": {"type": "string"},
                        "seed_world_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "intent": {"type": "string", "default": "grasp"},
                        "prior_label_or_spec_id": {"type": "string"},
                        "avoid_parts": {"type": "array", "items": {"type": "string"}},
                        "max_jaw_width_m": {"type": "number", "minimum": 0.01, "maximum": 0.12, "default": 0.0846},
                        "finger_thickness_m": {"type": "number", "minimum": 0.001, "maximum": 0.03, "default": 0.003},
                        "min_grasp_depth_m": {"type": "number", "minimum": 0.004, "maximum": 0.06, "default": 0.012},
                        "check_neighbor_clearance": {"type": "boolean", "default": True},
                        "parallax_correction": {"type": "boolean", "default": True},
                        "arm": {"type": "string", "enum": ["left", "right"]},
                        "max_approach_tilt_rad": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.55},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "entity_id": {"type": "string"},
                        "grasp_frame_convention": {"type": "string"},
                        "proposals": {"type": "array", "items": {"type": "object"}},
                        "best_proposal": {"type": ["object", "null"]},
                        "ungraspable_exceeds_jaw_width": {"type": "boolean"},
                        "entity_geometry": {"type": ["object", "null"]},
                        "hollow_rim": {"type": ["object", "null"]},
                        "protruding_handle": {"type": ["object", "null"]},
                        "tapered_neck": {"type": ["object", "null"]},
                        "metrics": {"type": "object"},
                        "reobservation_hint": {"type": ["object", "null"]},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.query_entity_affordances(
                entity_id=str(args["entity_id"]) if args.get("entity_id") is not None else None,
                seed_world_xyz_m=list(args["seed_world_xyz_m"]) if args.get("seed_world_xyz_m") is not None else None,
                bbox_px=list(args["bbox_px"]) if args.get("bbox_px") is not None else None,
                intent=str(args.get("intent") or "grasp"),
                prior_label_or_spec_id=(
                    str(args["prior_label_or_spec_id"]) if args.get("prior_label_or_spec_id") is not None else None
                ),
                avoid_parts=list(args.get("avoid_parts") or ()),
                max_jaw_width_m=float(args.get("max_jaw_width_m", 0.0846)),
                finger_thickness_m=float(args.get("finger_thickness_m", 0.003)),
                min_grasp_depth_m=float(args.get("min_grasp_depth_m", 0.012)),
                check_neighbor_clearance=bool(args.get("check_neighbor_clearance", True)),
                parallax_correction=bool(args.get("parallax_correction", True)),
                arm=str(args["arm"]) if args.get("arm") is not None else None,
                max_approach_tilt_rad=float(args.get("max_approach_tilt_rad", 0.55)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="register_receptacle",
                description=(
                    "Register a first-class 3D receptacle cavity (`container`, `tray`, or `surface`) in EvidenceScene v4.1.1 "
                    "(0 physics steps) from `bounds_xy_m`, `bbox_px`, or `center_world_xyz_m`+`half_extents_xy_m`, and pin "
                    "a pre-deposit baseline cursor for `propose_drop_slots` and whole-cavity `verify_relocation`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["receptacle_id"],
                    "properties": {
                        "receptacle_id": {"type": "string"},
                        "mode": {"type": "string", "enum": ["container", "tray", "surface"], "default": "container"},
                        "query": {"type": "string"},
                        "bounds_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "polygon_xy_m": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                            "minItems": 3,
                        },
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "center_world_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "half_extents_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "floor_z_m": {"type": "number"},
                        "rim_z_m": {"type": "number"},
                        "entity_id": {"type": "string"},
                        "seed_world_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "wall_peel_m": {"type": "number", "minimum": 0.0, "maximum": 0.08},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "receptacle_id": {"type": "string"},
                        "receptacle": {"type": ["object", "null"]},
                        "baseline_cursor": {"type": ["object", "null"]},
                        "reason": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.register_receptacle(
                receptacle_id=str(args["receptacle_id"]),
                mode=str(args.get("mode") or "container"),
                query=str(args["query"]) if args.get("query") is not None else None,
                bounds_xy_m=list(args["bounds_xy_m"]) if args.get("bounds_xy_m") is not None else None,
                polygon_xy_m=list(args["polygon_xy_m"]) if args.get("polygon_xy_m") is not None else None,
                bbox_px=list(args["bbox_px"]) if args.get("bbox_px") is not None else None,
                center_world_xyz_m=(
                    list(args["center_world_xyz_m"]) if args.get("center_world_xyz_m") is not None else None
                ),
                half_extents_xy_m=(
                    list(args["half_extents_xy_m"]) if args.get("half_extents_xy_m") is not None else None
                ),
                floor_z_m=float(args["floor_z_m"]) if args.get("floor_z_m") is not None else None,
                rim_z_m=float(args["rim_z_m"]) if args.get("rim_z_m") is not None else None,
                entity_id=str(args["entity_id"]) if args.get("entity_id") is not None else None,
                seed_world_xyz_m=list(args["seed_world_xyz_m"]) if args.get("seed_world_xyz_m") is not None else None,
                wall_peel_m=float(args["wall_peel_m"]) if args.get("wall_peel_m") is not None else None,
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="merge_region_observation",
                description=(
                    "Fuse live close-up wrist + overhead calibrated observations persistently into a registered "
                    "receptacle cavity (`region_id`) via EvidenceScene v4.2 (0 physics steps), triangulating cavity "
                    "stereo points and preserving interior occupancy across subsequent rim-occluded retracted views."
                ),
                input_schema={
                    "type": "object",
                    "required": ["region_id"],
                    "properties": {
                        "region_id": {"type": "string"},
                        "replace": {"type": "boolean", "default": False},
                        "focus_arm": {"type": "string", "enum": ["left", "right"]},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "ok": {"type": "boolean"},
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "region_id": {"type": "string"},
                        "cavity_stereo_points_count": {"type": "integer"},
                        "visible_cavity_fraction": {"type": "number"},
                        "merged_voxel_count": {"type": "integer"},
                        "interior_entity_ids": {"type": "array", "items": {"type": "string"}},
                        "cursor": {"type": ["object", "null"]},
                        "reason": {"type": "string"},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.merge_region_observation(
                region_id=str(args["region_id"]),
                replace=bool(args.get("replace", False)),
                focus_arm=str(args["focus_arm"]) if args.get("focus_arm") is not None else None,
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="propose_drop_slots",
                description=(
                    "Read-only EvidenceScene v4.1.1 ranked collision-free interior drop slots inside a registered "
                    "`region_id` (0 steps), enriched with ARX X5 `reachable_arms` so multi-item container packing "
                    "avoids stacking collisions and unreachable walls."
                ),
                input_schema={
                    "type": "object",
                    "required": ["region_id"],
                    "properties": {
                        "region_id": {"type": "string"},
                        "item_footprint_xy_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "item_entity_id": {"type": "string"},
                        "max_slots": {"type": "integer", "minimum": 1, "maximum": 12, "default": 4},
                        "min_wall_margin_m": {"type": "number", "minimum": 0.0, "maximum": 0.08, "default": 0.015},
                        "min_clearance_m": {"type": "number", "minimum": 0.0, "maximum": 0.10, "default": 0.020},
                        "packing_mode": {"type": "string", "enum": ["balanced", "tight"], "default": "tight"},
                        "allow_stable_stacking": {"type": "boolean", "default": False},
                        "max_stack_height_m": {"type": "number", "minimum": 0.02, "maximum": 0.40},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "region_id": {"type": "string"},
                        "slots": {"type": "array", "items": {"type": "object"}},
                        "best_slot": {"type": ["object", "null"]},
                        "visible_cavity_fraction": {"type": "number"},
                        "reobservation_hint": {"type": ["object", "null"]},
                        "metrics": {"type": "object"},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.propose_drop_slots(
                region_id=str(args["region_id"]),
                item_footprint_xy_m=(
                    list(args["item_footprint_xy_m"]) if args.get("item_footprint_xy_m") is not None else None
                ),
                item_entity_id=str(args["item_entity_id"]) if args.get("item_entity_id") is not None else None,
                max_slots=int(args.get("max_slots", 4)),
                min_wall_margin_m=float(args.get("min_wall_margin_m", 0.015)),
                min_clearance_m=float(args.get("min_clearance_m", 0.020)),
                packing_mode=str(args.get("packing_mode") or "tight"),
                allow_stable_stacking=bool(args.get("allow_stable_stacking", False)),
                max_stack_height_m=(
                    float(args["max_stack_height_m"]) if args.get("max_stack_height_m") is not None else None
                ),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="verify_relocation",
                description=(
                    "Read-only EvidenceScene v4.1.1 whole-cavity volumetric relocation verification (0 steps): compares "
                    "live cavity depth volume against pinned `before_cursor` (or registered receptacle baseline), returning "
                    "`decision` ('verified'|'not_present'|'occluded_unknown'|'unavailable'), `added_volume_cm3`, "
                    "`matched_entity_id`, and `cross_id_associated`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["entity_id"],
                    "properties": {
                        "entity_id": {"type": "string"},
                        "region_id": {"type": "string"},
                        "target_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "before_cursor": {"type": "object"},
                        "min_added_volume_cm3": {"type": "number", "minimum": 0.5, "maximum": 200.0, "default": 3.0},
                        "allow_cross_id_association": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "entity_id": {"type": "string"},
                        "region_id": {"type": ["string", "null"]},
                        "added_volume_cm3": {"type": "number"},
                        "visible_cavity_fraction": {"type": "number"},
                        "matched_entity_id": {"type": ["string", "null"]},
                        "matched_centroid_xyz_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "cross_id_associated": {"type": "boolean"},
                        "reobservation_hint": {"type": ["object", "null"]},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.verify_relocation(
                entity_id=str(args["entity_id"]),
                region_id=str(args["region_id"]) if args.get("region_id") is not None else None,
                target_xyz_m=list(args["target_xyz_m"]) if args.get("target_xyz_m") is not None else None,
                before_cursor=dict(args["before_cursor"]) if args.get("before_cursor") is not None else None,
                min_added_volume_cm3=float(args.get("min_added_volume_cm3", 3.0)),
                allow_cross_id_association=bool(args.get("allow_cross_id_association", True)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="verify_receptacle_stability",
                description=(
                    "Read-only EvidenceScene v4.4 3D receptacle/entity stability check (0 steps): distinguishes genuine "
                    "rigid displacement (`decision='stable'|'displaced'` with `displacement_xyz_m`) from robot-link "
                    "occlusion or one-sided 2D mask clipping (`decision='occluded'`, `displacement_xyz_m=None` + "
                    "`reobservation_hint`)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "region_id": {"type": "string"},
                        "entity_id": {"type": "string"},
                        "query": {"type": "string"},
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "displacement_threshold_m": {"type": "number", "minimum": 0.004, "maximum": 0.15, "default": 0.020},
                        "min_visible_envelope_fraction": {"type": "number", "minimum": 0.1, "maximum": 1.0, "default": 0.65},
                        "min_extent_consistency_ratio": {"type": "number", "minimum": 0.2, "maximum": 1.0, "default": 0.72},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "region_id": {"type": ["string", "null"]},
                        "entity_id": {"type": ["string", "null"]},
                        "displacement_xyz_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "displacement_norm_m": {"type": ["number", "null"]},
                        "visible_envelope_fraction": {"type": "number"},
                        "robot_occluded_fraction": {"type": "number"},
                        "extent_consistency_xy": {"type": ["array", "null"], "items": {"type": "number"}},
                        "reobservation_hint": {"type": ["object", "null"]},
                        "metrics": {"type": "object"},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.verify_receptacle_stability(
                region_id=str(args["region_id"]) if args.get("region_id") is not None else None,
                entity_id=str(args["entity_id"]) if args.get("entity_id") is not None else None,
                query=str(args["query"]) if args.get("query") is not None else None,
                bbox_px=list(args["bbox_px"]) if args.get("bbox_px") is not None else None,
                displacement_threshold_m=float(args.get("displacement_threshold_m", 0.020)),
                min_visible_envelope_fraction=float(args.get("min_visible_envelope_fraction", 0.65)),
                min_extent_consistency_ratio=float(args.get("min_extent_consistency_ratio", 0.72)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="refine_entity_xy_from_overhead_rgb",
                description=(
                    "Read-only EvidenceScene v4.4 calibrated RGB-only overhead ray-plane XY refinement with "
                    "label-agnostic 3D cavity deduplication (0 steps, zero fabricated depth)."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "queries": {"type": "array", "items": {"type": "string"}},
                        "bbox_px": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "plane_z_offset_m": {"type": "number", "minimum": -0.05, "maximum": 0.40},
                        "region_id": {"type": "string"},
                        "entity_id": {"type": "string"},
                        "dedup_radius_m": {"type": "number", "minimum": 0.005, "maximum": 0.20, "default": 0.045},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "entity_id": {"type": ["string", "null"]},
                        "region_id": {"type": ["string", "null"]},
                        "assumed_plane_z_m": {"type": ["number", "null"]},
                        "depth_source": {"type": "string"},
                        "fabricated_depth": {"type": "boolean"},
                        "refined_xy_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "refined_xyz_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "detections": {"type": "array", "items": {"type": "object"}},
                        "deduplicated_count": {"type": "integer"},
                        "rejected_count": {"type": "integer"},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.refine_entity_xy_from_overhead_rgb(
                queries=list(args["queries"]) if args.get("queries") is not None else None,
                bbox_px=list(args["bbox_px"]) if args.get("bbox_px") is not None else None,
                plane_z_offset_m=(
                    float(args["plane_z_offset_m"]) if args.get("plane_z_offset_m") is not None else None
                ),
                region_id=str(args["region_id"]) if args.get("region_id") is not None else None,
                entity_id=str(args["entity_id"]) if args.get("entity_id") is not None else None,
                dedup_radius_m=float(args.get("dedup_radius_m", 0.045)),
            ),
        )
        server.register_tool(
            McpToolSpec(
                name="verify_tool_tip_clearance",
                description=(
                    "Read-only EvidenceScene v4.1.1 jaw-span local depth occupancy check (0 steps): scans across "
                    "`jaw_span_m` (`foreground_occupancy_mode='any_span'`) so thin handles and hollow rims report "
                    "`occupied` honestly while real empty-air misses report `observed_free`."
                ),
                input_schema={
                    "type": "object",
                    "required": ["tool_center_xyz_m"],
                    "properties": {
                        "tool_center_xyz_m": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "foreground_occupancy_mode": {
                            "type": "string",
                            "enum": ["any_span", "center_median"],
                            "default": "any_span",
                        },
                        "jaw_span_m": {"type": "number", "minimum": 0.005, "maximum": 0.12, "default": 0.0846},
                        "in_jaw_yaw_rad": {"type": "number"},
                        "surface_tol_m": {"type": "number", "minimum": 0.005, "maximum": 0.08, "default": 0.030},
                        "free_gap_threshold_m": {"type": "number", "minimum": 0.005, "maximum": 0.10, "default": 0.035},
                    },
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "evidencescene_version": {"type": "string"},
                        "decision": {"type": "string"},
                        "state": {"type": "string"},
                        "foreground_occupancy_mode": {"type": "string"},
                        "jaw_span_m": {"type": ["number", "null"]},
                        "ray_gap_m": {"type": ["number", "null"]},
                        "surface_xyz_m": {"type": ["array", "null"], "items": {"type": "number"}},
                        "reason": {"type": "string"},
                        "cursor": {"type": ["object", "null"]},
                        "evidence_source": {"type": "string"},
                        "authoritative_completion": {"type": "boolean"},
                    },
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.verify_tool_tip_clearance(
                tool_center_xyz_m=list(args["tool_center_xyz_m"]),
                foreground_occupancy_mode=str(args.get("foreground_occupancy_mode") or "any_span"),
                jaw_span_m=float(args["jaw_span_m"]) if args.get("jaw_span_m") is not None else 0.0846,
                in_jaw_yaw_rad=float(args["in_jaw_yaw_rad"]) if args.get("in_jaw_yaw_rad") is not None else None,
                surface_tol_m=float(args.get("surface_tol_m", 0.030)),
                free_gap_threshold_m=float(args.get("free_gap_threshold_m", 0.035)),
            ),
        )

        if not self._published_panel_mode:
            server.register_tool(
                McpToolSpec(
                    name="reset_task",
                    description="Development-only: start a fresh RoboDojo simulator episode for `(task_id, seed)`.",
                    input_schema={
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string"},
                            "seed": {"type": "integer", "default": self._active_seed},
                        },
                    },
                    read_only=False,
                    idempotent=True,
                ),
                lambda args: self.reset_task(args.get("task_id"), args.get("seed")),
            )
            server.register_tool(
                McpToolSpec(
                    name="verify_task",
                    description="Development-only: finalize the active episode and return the upstream native RoboDojo evaluator verdict.",
                    input_schema={
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                    },
                    read_only=True,
                    idempotent=True,
                ),
                lambda args: self.verify_task(args.get("task_id")),
            )

        for cam_name in CAMERAS:
            def _make_cam_reader(c: str) -> Callable[[], tuple[str, bytes | str]]:
                def _read() -> tuple[str, bytes | str]:
                    with self._lock:
                        ep = self.active_episode
                        if c not in ep.obs:
                            return ("text/plain", f"Camera {c} unavailable")
                        bgr = cv2.cvtColor(np.asarray(ep.obs[c], dtype=np.uint8), cv2.COLOR_RGB2BGR)
                        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                        if not ok:
                            return ("text/plain", f"Failed to encode {c}")
                        return ("image/jpeg", buf.tobytes())

                return _read

            server.register_resource(
                McpResourceSpec(
                    uri=f"sira://cameras/{cam_name}",
                    name=f"Camera: {cam_name}",
                    description=f"Live RGB camera frame from robodojo_dual_arx_x5 ({cam_name}).",
                    mime_type="image/jpeg",
                ),
                _make_cam_reader(cam_name),
            )

        server.register_resource(
            McpResourceSpec(
                uri="sira://overlays/latest",
                name="Latest Calibrated ROI / Motion Preview Overlay",
                description="Most recent PNG rendered by `observe_roi` or `preview_motion` (read-only).",
                mime_type="image/png",
            ),
            lambda: (
                ("image/png", self._latest_overlay_png)
                if self._latest_overlay_png is not None
                else ("text/plain", "No overlay rendered yet")
            ),
        )
        server.register_resource(
            McpResourceSpec(
                uri="sira://robodojo/calibration",
                name="Calibrated Dual ARX X5 & Camera Specification",
                description="URDF SHA-256, fingertip anchor, table height, and camera intrinsics/extrinsics.",
                mime_type="application/json",
            ),
            lambda: (
                "application/json",
                json.dumps(
                    {
                        "embodiment": "robodojo_dual_arx_x5",
                        "evidence_source": EVIDENCE_SOURCE,
                        "urdf_sha256": self.kinematics.urdf_sha256,
                        "anchor_link6_m": self.kinematics.anchor_link6.tolist(),
                        "table_z_m": self.kinematics.table_z_m,
                        "head_intrinsic": self.vision.head_intrinsic.tolist(),
                        "wrist_intrinsic": self.vision.wrist_intrinsic.tolist(),
                    },
                    indent=2,
                ),
            ),
        )

    def create_mcp_server(self) -> McpServer:
        server = McpServer(
            name="trax-robodojo-dual-x5-mcp",
            version="0.3.0",
            embodiment_meta={
                "execution_authority": "robodojo_dual_arx_x5",
                "evidence_source": EVIDENCE_SOURCE,
                "urdf_sha256": self.kinematics.urdf_sha256,
                "published_panel_mode": self._published_panel_mode,
            },
        )
        self.register_mcp(server)
        return server


def make_subprocess_episode_factory(
    *,
    runtime_env_json: Path,
    output_root: Path,
    base_port: int = 19100,
    eval_manifest: Path | None = None,
    case_file: Path | None = None,
    eval_seed: int = 0,
    policy_version: str = "trax-mcp-embodiment/v1",
) -> Callable[[str, int], RoboDojoEpisodeHandle]:
    """Spawn an isolated upstream `hybrid_rollout.robodojo.robodojo_server.server` process per episode."""
    import os
    import socket
    import subprocess

    rt = json.loads(Path(runtime_env_json).read_text(encoding="utf-8"))
    py_bin = str(rt["python"])
    dojo_root = str(rt["dojo"])
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (rt.get("env_overrides") or {}).items()})
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    eval_case_dict: dict[str, Any] | None = None
    if eval_manifest is not None and case_file is not None:
        panel_obj = json.loads(Path(eval_manifest).read_text(encoding="utf-8"))
        env["ROLLOUT_SKIP_NATIVE_SOURCE_VERIFY"] = "1"
        env["ROLLOUT_EVAL_MANIFEST_SHA256"] = str(panel_obj["panel_sha256"])
        selected = json.loads(Path(case_file).read_text(encoding="utf-8"))
        eval_case_dict = dict(selected["identity"])

    def _find_free_port(start: int) -> int:
        for cand in range(start, start + 200):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", cand)) != 0:
                    return cand
        raise RuntimeError("No free localhost TCP port found for RoboDojo server")

    def _spawn(task_id: str, seed: int) -> RoboDojoEpisodeHandle:
        from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient

        counter["n"] += 1
        ep_tag = f"ep_{counter['n']:03d}_{task_id}_s{seed}"
        ep_root = out_root / ep_tag
        sim_dir = ep_root / "sim"
        ctrl_dir = ep_root / "controller"
        sim_dir.mkdir(parents=True, exist_ok=True)
        port_seed = 20000 + (((os.getpid() * 97) + (counter["n"] * 13) + int(time.time_ns() // 1000000)) % 12000)
        port = _find_free_port(port_seed)
        log_path = ep_root / "server.log"
        log_file = log_path.open("w", encoding="utf-8")
        cmd_prefix = list(rt.get("server_cmd_prefix") or [])
        if cmd_prefix:
            cmd = [
                *[str(tok) for tok in cmd_prefix],
                "--task",
                task_id,
                "--eval-seed",
                str(eval_seed),
                "--output",
                str(sim_dir),
                "--port",
                str(port),
                "--no-gripper-contact",
                "--no-pi-force-hold",
            ]
        else:
            cmd = [
                py_bin,
                "-u",
                "-m",
                "hybrid_rollout.robodojo.robodojo_server.server",
                "--task",
                task_id,
                "--eval-seed",
                str(eval_seed),
                "--output",
                str(sim_dir),
                "--port",
                str(port),
                "--no-gripper-contact",
                "--no-pi-force-hold",
                "--experience",
                "isaaclab.python.headless.rendering.kit",
                (
                    "--kit_args= --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera "
                    "--/physics/updateToUsd=true --/app/useFabricSceneDelegate=false "
                    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"
                ),
            ]
        if eval_manifest is not None and case_file is not None:
            idx_ins = cmd.index("--task") + 2
            cmd[idx_ins:idx_ins] = ["--eval-manifest", str(eval_manifest), "--case-file", str(case_file)]
        proc = subprocess.Popen(
            cmd,
            cwd=dojo_root,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 1800.0
        rpc_client: Any | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(f"RoboDojo server exited early (code={proc.returncode}):\n{tail}")
            if '"event": "ready"' not in log_path.read_text(encoding="utf-8", errors="replace"):
                time.sleep(0.8)
                continue
            try:
                cand = RPCClient("127.0.0.1", port, timeout=300)
                cand.request("metadata")
                rpc_client = cand
                break
            except Exception:
                time.sleep(0.5)
        if rpc_client is None:
            proc.kill()
            raise TimeoutError("Timed out waiting for RoboDojo server startup")

        def _cleanup() -> None:
            try:
                rpc_client.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
            finally:
                log_file.close()

        return RoboDojoEpisodeHandle(
            rpc_client,
            sim_dir=sim_dir,
            controller_dir=ctrl_dir,
            task_id=task_id,
            layout_seed=seed,
            evaluation_case=eval_case_dict,
            policy_version=policy_version,
            cleanup_fn=_cleanup,
        )

    return _spawn


def serve_http_mcp(host_driver: RoboDojoBimanualMcpHost, *, bind_host: str = "127.0.0.1", port: int = 18890) -> None:
    """Serve `RoboDojoBimanualMcpHost` over Streamable HTTP POST `/mcp` and GET `/healthz`."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    mcp_server = host_driver.create_mcp_server()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                body = json.dumps({"ok": True, "embodiment": "robodojo_dual_arx_x5"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/mcp":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(n)
            payload = json.loads(raw.decode("utf-8"))
            if "id" not in payload:
                mcp_server.handle_rpc(payload)
                self.send_response(202)
                self.end_headers()
                return
            resp = mcp_server.handle_rpc(payload)
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer((bind_host, int(port)), _Handler)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        host_driver.close()


def make_remote_episode_factory(
    *,
    rpc_host: str,
    rpc_port: int,
    sim_dir: Path,
    output_root: Path,
    policy_version: str = "trax-mcp-embodiment/v2",
) -> Callable[[str, int], RoboDojoEpisodeHandle]:
    """Connect `RoboDojoBimanualMcpHost` directly to an already-running RoboDojo RPC endpoint."""
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    def _connect(task_id: str, seed: int) -> RoboDojoEpisodeHandle:
        from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient

        counter["n"] += 1
        ctrl_dir = out_root / f"ep_{counter['n']:03d}_{task_id}_s{seed}" / "controller"
        rpc_client = RPCClient(str(rpc_host), int(rpc_port), timeout=300)
        rpc_client.request("metadata")

        def _cleanup() -> None:
            try:
                rpc_client.close()
            except Exception:
                pass

        return RoboDojoEpisodeHandle(
            rpc_client,
            sim_dir=Path(sim_dir),
            controller_dir=ctrl_dir,
            task_id=task_id,
            layout_seed=seed,
            policy_version=policy_version,
            cleanup_fn=_cleanup,
        )

    return _connect


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-env", type=Path, required=True, help="Path to runtime_env.json")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory for episode traces & receipts")
    parser.add_argument("--task", default="pack_objects_into_box")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18890)
    parser.add_argument("--sam3-url", default="", help="Optional read-only SAM3 HTTP server base URL (or SIRA_SAM3_URL env)")
    parser.add_argument("--published-panel-mode", action="store_true", help="Disable reset_task/verify_task for strict single-episode eval")
    parser.add_argument("--rpc-host", default="", help="Optional already-running RoboDojo RPC host (skips subprocess spawn)")
    parser.add_argument("--rpc-port", type=int, default=0, help="Optional already-running RoboDojo RPC port")
    parser.add_argument("--rpc-sim-dir", type=Path, default=None, help="Simulator output dir when using --rpc-host/--rpc-port")
    args = parser.parse_args(argv)

    rt = json.loads(args.runtime_env.read_text(encoding="utf-8"))
    dojo_root = Path(rt["dojo"])
    sam3_url = str(args.sam3_url or os.environ.get("SIRA_SAM3_URL") or rt.get("sam3_url") or "").strip() or None
    dino_dir = Path(rt["dino_dir"]) if rt.get("dino_dir") else None
    clip_dir = Path(rt.get("clip_dir") or (Path(rt.get("root", dojo_root)) / "models" / "clip-vit-base-patch32"))
    dinov2_dir = Path(rt.get("dinov2_dir") or (Path(rt.get("root", dojo_root)) / "models" / "dinov2-small"))
    kin = BimanualKinematicsPlanner(dojo_root)
    vis = CalibratedVisionOwner(
        dojo_root,
        kin,
        detector_path=dino_dir if (dino_dir is not None and dino_dir.exists()) else None,
        sam3_url=sam3_url,
        clip_path=clip_dir if clip_dir.exists() else None,
        dinov2_path=dinov2_dir if dinov2_dir.exists() else None,
    )
    if args.rpc_host and args.rpc_port:
        factory = make_remote_episode_factory(
            rpc_host=args.rpc_host,
            rpc_port=args.rpc_port,
            sim_dir=args.rpc_sim_dir or (args.output_root / "sim"),
            output_root=args.output_root,
        )
    else:
        factory = make_subprocess_episode_factory(runtime_env_json=args.runtime_env, output_root=args.output_root)
    driver = RoboDojoBimanualMcpHost(
        robodojo_root=dojo_root,
        episode_factory=factory,
        vision=vis,
        kinematics=kin,
        default_task_id=args.task,
        default_seed=args.seed,
        published_panel_mode=bool(args.published_panel_mode),
    )
    print(f"Serving TRAX RoboDojo Dual ARX X5 MCP on http://{args.host}:{args.port}/mcp", flush=True)
    serve_http_mcp(driver, bind_host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
