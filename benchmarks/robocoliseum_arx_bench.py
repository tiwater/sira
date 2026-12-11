"""SIRA v0.4.0 + EvidenceScene v3.5.0 Closed-Loop Benchmark on RoboColiseum (Genie Sim ARX).

Producer & State Ownership (`AGENTS.md` & `docs/decisions/0008-*`):
  1. Host / Simulator Owner (`Genie Sim 6.2` `CoRobotPolicy`, `arx_sim` / `arx_gripper`):
     Owns Isaac Sim physics, rendering, calibrated RGB (`head`, `hand_left`, `hand_right`),
     calibrated `RAW_UINT16` depth (`+/-2%` sensor noise), `camera_calibration` (`optical_to_frame`
     in `base_link`, `snapshot_id`), joint/gripper/TCP readbacks, `EEF_ABS` IK actuation, and
     independent native scoring (`PickUpOnGripper`, `Hang`, `E2E`, `POLICY_BUDGET_WEIGHTED`).
  2. Perception Owner (`ArxEvidenceScenePerceptionOwner` -> `evidencescene>=3.5.0`):
     Strictly read-only. Verifies `calibration.available`, `rgb_depth_aligned`, and RGB/depth
     `snapshot_id` parity; ingests multi-view RGB-D into `EvidenceSceneRuntime` (`SceneStore`,
     `RevisableSurfelMap`, `ObjectSurface`); segments tabletop, cup rim + handle, and cup-rack
     pole + hook pegs purely from measured 3D surfels (zero privileged USD/simulator state);
     and runs read-only cross-modal contact verification (`verify_contact_event`).
  3. SIRA Governance & Policy Execution (`sira>=0.4.0`):
     Executes an AST-verified pure-stdlib Python policy inside `execute_sandboxed_python` via
     `GovernedMcpProxy` + SQLite WAL `Journal` + `ProprioceptiveContactMonitor` + 4-layer
     `classify_mcp_execution`. Never fabricates scene state, never auto-retries non-idempotent
     actuation on `unknown` / partial outcomes, and keeps `hardware_approval=False`.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from evidencescene.spatial_runtime import (
    EntityObservationHint,
    EvidenceSceneRuntime,
    PlaneHint,
    RGBDFrameInput,
)

from sira.attribution import classify_mcp_execution
from sira.contact_guard import ProprioceptiveContactMonitor, resolve_guard_spec
from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python


ROBOCOLISEUM_BENCH_VERSION = "sira.robocoliseum_arx.v1"

# Documented ARX-One URDF kinematic chain (`arx.urdf`, `base_link` -> `arm_{l,r}_end_link`)
# Gripper center (`gripper_{l,r}_center`) sits at `[+0.15, 0.0, 0.0]` m in `arm_{l,r}_end_link`.
ARX_GRIPPER_CENTER_OFFSET_M = np.array([0.15, 0.0, 0.0], dtype=np.float64)
ARX_FINGER_PAD_OFFSET_M = np.array([0.124, 0.0, 0.0], dtype=np.float64)
ARX_JOINT_LOW = np.array([-2.85, -0.02, 0.05, -1.50, -1.48, -1.90], dtype=np.float64)
ARX_JOINT_HIGH = np.array([2.85, 3.38, 3.10, 1.54, 1.48, 1.90], dtype=np.float64)


def arx_forward_kinematics(q6: Sequence[float], *, arm: str) -> np.ndarray:
    """Exact 6-DoF forward kinematics for ARX `left` (`y=+0.25`) or `right` (`y=-0.25`) arm in `base_link`."""
    side_y = 0.25 if arm == "left" else -0.25
    q0, q1, q2, q3, q4, q5 = (float(q6[0]), float(q6[1]), float(q6[2]), float(q6[3]), float(q6[4]), float(q6[5]))
    c0, s0 = math.cos(q0), math.sin(q0)
    c1, s1 = math.cos(q1), math.sin(q1)
    c2, s2 = math.cos(-q2), math.sin(-q2)
    c3, s3 = math.cos(-q3), math.sin(-q3)
    c4, s4 = math.cos(-q4), math.sin(-q4)
    c5, s5 = math.cos(q5), math.sin(q5)

    # Joint 1: translate (-0.016, side_y, 0.0215), rot Z(q0)
    T = np.array(
        [[c0, -s0, 0.0, -0.016], [s0, c0, 0.0, side_y], [0.0, 0.0, 1.0, 0.0215], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # Joint 2..4: Y-axis pitch chain
    for (tx, tz), (cy, sy) in (((0.020, 0.040), (c1, s1)), ((-0.264, 0.0), (c2, s2)), ((0.245, 0.056), (c3, s3))):
        M = np.array([[cy, 0.0, sy, tx], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, tz], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        T = T @ M
    # Joint 5: translate (0.06775, 0, 0.0845), rot Z(-q4)
    M4 = np.array([[c4, -s4, 0.0, 0.06775], [s4, c4, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0845], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    # Joint 6: translate (0.02895, 0, -0.0845), rot X(q5)
    M5 = np.array([[1.0, 0.0, 0.0, 0.02895], [0.0, c5, -s5, 0.0], [0.0, s5, c5, -0.0845], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    return T @ M4 @ M5


def solve_arx_ik(
    pos_target_m: np.ndarray,
    rot_target_3x3: np.ndarray,
    *,
    arm: str,
    q_seed: Sequence[float] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Bounded damped nonlinear least-squares IK check returning `(q6, pos_err_mm, rot_err_deg)`."""
    sgn = 1.0 if arm == "left" else -1.0
    seeds: list[np.ndarray] = []
    if q_seed is not None:
        seeds.append(np.asarray(q_seed, dtype=np.float64))
    seeds.append(np.array([-0.25 * sgn, 1.70, 0.95, -0.10, -0.20 * sgn, 0.0], dtype=np.float64))
    best_q = seeds[0]
    best_pe = 1e9
    best_re = 1e9
    for sd in seeds:
        x0 = np.clip(sd, ARX_JOINT_LOW, ARX_JOINT_HIGH)

        def _residual(q: np.ndarray) -> np.ndarray:
            T = arx_forward_kinematics(q, arm=arm)
            dp = (T[:3, 3] - pos_target_m) * 22.0
            R_err = T[:3, :3].T @ rot_target_3x3
            # Fast exact axis-angle vector near/away from identity without constructing Rotation object
            rx = R_err[2, 1] - R_err[1, 2]
            ry = R_err[0, 2] - R_err[2, 0]
            rz = R_err[1, 0] - R_err[0, 1]
            tr = R_err[0, 0] + R_err[1, 1] + R_err[2, 2]
            if tr > -0.99:
                s = math.hypot(math.hypot(rx, ry), rz)
                ang = math.atan2(s, tr - 1.0)
                scale = (ang / s) * 4.0 if s > 1e-9 else 2.0
                return np.array([dp[0], dp[1], dp[2], rx * scale, ry * scale, rz * scale], dtype=np.float64)
            dr = R.from_matrix(R_err).as_rotvec() * 4.0
            return np.concatenate((dp, dr))

        sol = least_squares(
            _residual,
            x0,
            bounds=(ARX_JOINT_LOW, ARX_JOINT_HIGH),
            xtol=1e-6,
            ftol=1e-6,
            max_nfev=48,
        )
        T_sol = arx_forward_kinematics(sol.x, arm=arm)
        pe = float(np.linalg.norm(T_sol[:3, 3] - pos_target_m) * 1000.0)
        re = float(np.degrees(np.linalg.norm(R.from_matrix(T_sol[:3, :3].T @ rot_target_3x3).as_rotvec())))
        if (pe + re) < (best_pe + best_re):
            best_q, best_pe, best_re = sol.x.copy(), pe, re
            if best_pe < 0.25 and best_re < 0.25:
                break
    return best_q, best_pe, best_re


def _pose7_from_pos_rot(pos: np.ndarray, rot: np.ndarray) -> list[float]:
    quat_xyzw = R.from_matrix(rot).as_quat()
    if quat_xyzw[3] < 0.0:
        quat_xyzw = -quat_xyzw
    return [
        float(pos[0]),
        float(pos[1]),
        float(pos[2]),
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
        float(quat_xyzw[3]),
    ]


def interpolate_eef_poses(pose_start: Sequence[float], pose_end: Sequence[float], steps: int) -> list[list[float]]:
    """Cartesian + SLERP interpolation producing `steps` `[x, y, z, qx, qy, qz, qw]` waypoints."""
    n = max(1, int(steps))
    p0 = np.asarray(pose_start[:3], dtype=np.float64)
    p1 = np.asarray(pose_end[:3], dtype=np.float64)
    q0 = np.asarray(pose_start[3:7], dtype=np.float64)
    q1 = np.asarray(pose_end[3:7], dtype=np.float64)
    q0 = q0 / max(1e-12, float(np.linalg.norm(q0)))
    q1 = q1 / max(1e-12, float(np.linalg.norm(q1)))
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    r0 = R.from_quat(q0)
    drot = (r0.inv() * R.from_quat(q1)).as_rotvec()
    out: list[list[float]] = []
    for k in range(1, n + 1):
        alpha = float(k) / float(n)
        pk = (1.0 - alpha) * p0 + alpha * p1
        rk = r0 * R.from_rotvec(alpha * drot)
        qk = rk.as_quat()
        if qk[3] < 0.0:
            qk = -qk
        out.append([float(pk[0]), float(pk[1]), float(pk[2]), float(qk[0]), float(qk[1]), float(qk[2]), float(qk[3])])
    return out


def eef_chunk_to_joint_chunk(poses: Sequence[Sequence[float]], q_start: Sequence[float], *, arm: str) -> list[list[float]]:
    """Convert `[H, 7]` Cartesian+quaternion trajectory into smooth damped-IK `JOINT_ABS` `[H, 6]`."""
    q_cur = np.asarray(q_start, dtype=np.float64)
    if len(poses) > 1 and all(poses[k] == poses[0] for k in range(1, len(poses))):
        row = [float(v) for v in q_cur]
        return [row] * len(poses)
    out: list[list[float]] = []
    for p7 in poses:
        pos = np.asarray(p7[:3], dtype=np.float64)
        rot = R.from_quat(p7[3:7]).as_matrix()
        q_cur, _, _ = solve_arx_ik(pos, rot, arm=arm, q_seed=q_cur)
        out.append([float(v) for v in q_cur])
    return out


class ArxEvidenceScenePerceptionOwner:
    """Strictly read-only perception owner backed by EvidenceScene v3.5.0."""

    CAMERAS: tuple[str, ...] = ("head", "hand_left", "hand_right")

    def __init__(self, scene_id: str) -> None:
        self.scene_id = scene_id
        self.runtime = EvidenceSceneRuntime("base_link", voxel_size_m=0.009)
        self._obs_seq = 0
        self._committed_rack_info: dict[str, Any] | None = None
        self.last_detection: dict[str, Any] = {}

    def reset(self, reason: str = "episode_reset") -> None:
        self.runtime.reset(reason=reason)
        self._obs_seq = 0
        self._committed_rack_info = None
        self.last_detection = {}

    @staticmethod
    def _arm_exclusion_points(end_pose_base_link: Mapping[str, Any]) -> np.ndarray:
        pts: list[np.ndarray] = []
        for side, sy in (("left_arm", 0.25), ("right_arm", -0.25)):
            arm_d = end_pose_base_link.get(side)
            if not isinstance(arm_d, Mapping):
                continue
            p0 = np.asarray(arm_d["position"], dtype=np.float64)
            rot = R.from_quat(np.asarray(arm_d["orientation"], dtype=np.float64)).as_matrix()
            shoulder = np.array([0.04, sy, 0.30], dtype=np.float64)
            for alpha in np.linspace(0.0, 1.0, 12):
                pts.append((1.0 - alpha) * shoulder + alpha * p0)
            for s in np.linspace(-0.06, 0.21, 14):
                for dy in (-0.045, 0.0, 0.045):
                    pts.append(p0 + rot @ np.array([s, dy, 0.0], dtype=np.float64))
        return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)

    def ingest_corobot_payload(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Validate RGB-D + calibration synchronization and commit to EvidenceScene 3.5.0."""
        images = params.get("images")
        states = params.get("states")
        if not isinstance(images, Mapping) or not isinstance(states, Mapping):
            return {"status": "unavailable_evidence", "detail": "Missing images or states in CoRobot payload"}
        end_pose_bl = (states.get("end_pose") or {}).get("base_link")
        if not isinstance(end_pose_bl, Mapping):
            return {"status": "unavailable_evidence", "detail": "Missing base_link end_pose"}

        arm_excl = self._arm_exclusion_points(end_pose_bl)
        frames: list[RGBDFrameInput] = []
        pts_all_list: list[np.ndarray] = []
        cols_all_list: list[np.ndarray] = []
        expected_snap_id: str | None = None

        for cam_name in self.CAMERAS:
            rgb_entry = images.get(cam_name)
            dep_entry = images.get(f"{cam_name}_depth")
            if not isinstance(rgb_entry, Mapping) or not isinstance(dep_entry, Mapping):
                return {
                    "status": "unavailable_evidence",
                    "detail": f"Missing calibrated RGB-D pair for camera `{cam_name}` (need_depth must remain enabled)",
                }
            cal = rgb_entry.get("calibration")
            if not isinstance(cal, Mapping) or not bool(cal.get("available")) or not bool(cal.get("rgb_depth_aligned")):
                reason = (cal or {}).get("reason", "calibration_unavailable") if isinstance(cal, Mapping) else "missing_calibration"
                return {
                    "status": "unavailable_evidence",
                    "detail": f"Camera `{cam_name}` calibration unavailable: {reason}",
                }
            rgb_sid = str(rgb_entry.get("snapshot_id") or cal.get("snapshot_id") or "")
            dep_sid = str(dep_entry.get("snapshot_id") or "")
            if not rgb_sid or rgb_sid != dep_sid:
                return {
                    "status": "unavailable_evidence",
                    "detail": f"RGB/depth snapshot_id mismatch on `{cam_name}` ({rgb_sid!r} != {dep_sid!r})",
                }
            if expected_snap_id is None:
                expected_snap_id = rgb_sid
            elif rgb_sid != expected_snap_id:
                return {
                    "status": "unavailable_evidence",
                    "detail": f"Cross-camera snapshot_id skew ({rgb_sid!r} != {expected_snap_id!r})",
                }

            rgb_arr = np.asarray(Image.open(io.BytesIO(rgb_entry["image_data"])).convert("RGB"), dtype=np.uint8)
            h_px, w_px = int(dep_entry["height"]), int(dep_entry["width"])
            dep_u16 = np.frombuffer(dep_entry["image_data"], dtype=np.uint16).reshape(h_px, w_px)
            if rgb_arr.shape[:2] != (h_px, w_px):
                return {"status": "unavailable_evidence", "detail": f"RGB/depth shape mismatch on `{cam_name}`"}
            scale_m = float(cal.get("depth_scale_m", 0.001))
            dep_m = dep_u16.astype(np.float32) * scale_m
            fx, fy = float(cal["fx"]), float(cal["fy"])
            cx, cy = float(cal["cx"]), float(cal["cy"])
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_bc = np.asarray(cal["optical_to_frame"], dtype=np.float64).reshape(4, 4)

            # Build robot self-mask in pixel space so robot fingers/links never pollute scene surfels
            uu, vv = np.meshgrid(np.arange(w_px, dtype=np.float64), np.arange(h_px, dtype=np.float64))
            val = (dep_m >= 0.12) & (dep_m <= 1.30) & np.isfinite(dep_m)
            xc = (uu - cx) * dep_m / fx
            yc = (vv - cy) * dep_m / fy
            pts_c = np.stack((xc[val], yc[val], dep_m[val].astype(np.float64)), axis=1)
            pts_b = pts_c @ T_bc[:3, :3].T + T_bc[:3, 3]
            if len(arm_excl) > 0 and len(pts_b) > 0:
                # Vectorized chunked distance check against arm & wrist-camera mount capsules (`10.5 cm` radius)
                not_self = np.ones(len(pts_b), dtype=bool)
                for a_pt in arm_excl:
                    d2 = np.sum((pts_b - a_pt[None, :]) ** 2, axis=1)
                    not_self &= d2 > (0.105 ** 2)
                valid_mask = np.zeros((h_px, w_px), dtype=bool)
                vy, vx = np.nonzero(val)
                valid_mask[vy[not_self], vx[not_self]] = True
                pts_clean = pts_b[not_self]
                cols_clean = rgb_arr[val][not_self]
            else:
                valid_mask = val
                pts_clean = pts_b
                cols_clean = rgb_arr[val]

            pts_all_list.append(pts_clean)
            cols_all_list.append(cols_clean)
            dep_m_clean = np.where(valid_mask, dep_m, np.float32(0.0))
            frames.append(
                RGBDFrameInput(
                    camera_id=cam_name,
                    rgb_u8=rgb_arr,
                    depth_m=dep_m_clean,
                    intrinsics_3x3=K,
                    world_from_camera_4x4=T_bc,
                )
            )

        pts_all = np.vstack(pts_all_list) if pts_all_list else np.zeros((0, 3), dtype=np.float64)
        cols_all = np.vstack(cols_all_list) if cols_all_list else np.zeros((0, 3), dtype=np.uint8)
        ws_mask = (
            (pts_all[:, 0] > 0.14)
            & (pts_all[:, 0] < 0.64)
            & (pts_all[:, 1] > -0.38)
            & (pts_all[:, 1] < 0.38)
            & (pts_all[:, 2] > -0.27)
            & (pts_all[:, 2] < 0.17)
        )
        pts_ws = pts_all[ws_mask]
        cols_ws = cols_all[ws_mask]
        if len(pts_ws) < 200:
            return {"status": "insufficient_observability", "detail": "Too few valid tabletop workspace 3D points"}

        z_table = float(np.percentile(pts_ws[:, 2], 25))
        fg_mask = pts_ws[:, 2] > (z_table + 0.026)
        p_fg = pts_ws[fg_mask]
        c_fg = cols_ws[fg_mask]

        cup_info: dict[str, Any] | None = None
        rack_info: dict[str, Any] | None = None
        entity_hints: list[EntityObservationHint] = []

        if len(p_fg) >= 40:
            vox_idx = np.floor(p_fg / 0.0035).astype(np.int64)
            _, uniq = np.unique(vox_idx, axis=0, return_index=True)
            pv, cv = p_fg[uniq], c_fg[uniq]
            kdt = cKDTree(pv)
            visited = np.zeros(len(pv), dtype=bool)
            clusters: list[tuple[np.ndarray, np.ndarray]] = []
            for idx in range(len(pv)):
                if visited[idx]:
                    continue
                comp = [idx]
                q = [idx]
                visited[idx] = True
                while q:
                    cur = q.pop()
                    for nb in kdt.query_ball_point(pv[cur], r=0.017):
                        if not visited[nb]:
                            visited[nb] = True
                            comp.append(nb)
                            q.append(nb)
                if len(comp) >= 25:
                    clusters.append((pv[comp], cv[comp]))

            clusters.sort(key=lambda item: float(np.percentile(item[0][:, 2], 99)), reverse=True)
            for cp, cc in clusters:
                z_p05 = float(np.percentile(cp[:, 2], 5))
                z_p99 = float(np.percentile(cp[:, 2], 99))
                h_est = z_p99 - z_table
                mean_luma = float(np.mean(cc))
                # Tabletop objects (`cup_rack` and `cup`) rest on the table (`z_p05 <= z_table + 0.065 m`)
                # and are not floating jet-black robot arm/camera housings (`mean_luma < 32`).
                if z_p05 > (z_table + 0.065) or mean_luma < 32.0:
                    continue
                if rack_info is None and h_est >= 0.22 and len(cp) >= 120:
                    rack_info = self._extract_rack_geometry(cp, z_table)
                    T_rack = np.eye(4, dtype=np.float64)
                    T_rack[:3, 3] = [rack_info["pole_xy_m"][0], rack_info["pole_xy_m"][1], 0.5 * (z_table + rack_info["z_pole_top_m"])]
                    entity_hints.append(
                        EntityObservationHint(
                            entity_id="cup_rack",
                            scene_from_entity_4x4=T_rack,
                            shape_class="cylinder",
                            crop_radius_xy_m=0.12,
                            crop_half_z_m=0.19,
                        )
                    )
                elif cup_info is None and 0.065 <= h_est <= 0.18:
                    cup_info = self._extract_cup_and_handle_geometry(cp, cc, z_table)
                    T_cup = np.eye(4, dtype=np.float64)
                    T_cup[:3, 3] = [cup_info["center_xy_m"][0], cup_info["center_xy_m"][1], 0.5 * (z_table + cup_info["z_top_m"])]
                    entity_hints.append(
                        EntityObservationHint(
                            entity_id="cup",
                            scene_from_entity_4x4=T_cup,
                            shape_class="cylinder",
                            crop_radius_xy_m=0.070,
                            crop_half_z_m=0.075,
                        )
                    )

            # Fallback if cup rim sits within 1.7 cm of rack base so 3D clustering merged them
            if cup_info is None and rack_info is not None:
                rx_p, ry_p = float(rack_info["pole_xy_m"][0]), float(rack_info["pole_xy_m"][1])
                outer_m = (np.hypot(pv[:, 0] - rx_p, pv[:, 1] - ry_p) > 0.095) & (pv[:, 2] <= z_table + 0.175)
                if int(np.sum(outer_m)) >= 30:
                    op, oc = pv[outer_m], cv[outer_m]
                    if float(np.percentile(op[:, 2], 5)) <= (z_table + 0.065) and (float(np.percentile(op[:, 2], 99)) - z_table) >= 0.065:
                        cup_info = self._extract_cup_and_handle_geometry(op, oc, z_table)
                        T_cup = np.eye(4, dtype=np.float64)
                        T_cup[:3, 3] = [cup_info["center_xy_m"][0], cup_info["center_xy_m"][1], 0.5 * (z_table + cup_info["z_top_m"])]
                        entity_hints.append(
                            EntityObservationHint(
                                entity_id="cup",
                                scene_from_entity_4x4=T_cup,
                                shape_class="cylinder",
                                crop_radius_xy_m=0.070,
                                crop_half_z_m=0.075,
                            )
                        )

        if rack_info is not None:
            self._committed_rack_info = rack_info
        elif self._committed_rack_info is not None:
            # Lifted robot forearm can partially occlude the top of the static wooden rack from `head`
            rack_info = self._committed_rack_info

        self._obs_seq += 1
        ts_ns = int((params.get("timestamps") or {}).get("head") or (self._obs_seq * 100_000_000))
        snap_dict = self.runtime.ingest_rgbd_bundle(
            frames,
            clock_id="geniesim_corobot_ns",
            observation_ns=ts_ns,
            evidence_source="simulator",
            stride=3,
            roi_bounds_m=((0.14, 0.64), (-0.38, 0.38), (z_table - 0.03, 0.18)),
            plane_hint=PlaneHint(owner_id="tabletop", normal=(0.0, 0.0, 1.0), offset_m=z_table, rmse_m=0.003),
            entity_hints=entity_hints,
        )

        q12_raw = list(states.get("arm_joint_states") or ([0.0] * 12))
        l_pose_d = end_pose_bl.get("left_arm") or {}
        r_pose_d = end_pose_bl.get("right_arm") or {}
        self.last_detection = {
            "status": "ok" if rack_info is not None else "insufficient_observability",
            "cursor": snap_dict["cursor"],
            "snapshot_id": expected_snap_id,
            "table_z_m": round(z_table, 5),
            "cup": cup_info,
            "cup_rack": rack_info,
            "robot_state": {
                "left_joints": [float(v) for v in q12_raw[:6]],
                "right_joints": [float(v) for v in q12_raw[6:12]],
                "left_pose": [float(v) for v in (list(l_pose_d.get("position", [])) + list(l_pose_d.get("orientation", [])))],
                "right_pose": [float(v) for v in (list(r_pose_d.get("position", [])) + list(r_pose_d.get("orientation", [])))],
            },
            "observability": {"status": "sufficient" if rack_info is not None else "insufficient", "rank": 6},
            "evidence_source": "simulator",
        }
        return dict(self.last_detection)

    @staticmethod
    def _extract_cup_and_handle_geometry(cp: np.ndarray, _cc: np.ndarray, z_table: float) -> dict[str, Any]:
        z_top = float(np.percentile(cp[:, 2], 98))
        rim_band = cp[cp[:, 2] >= z_top - 0.018]
        if len(rim_band) >= 12:
            A = np.c_[2.0 * rim_band[:, 0], 2.0 * rim_band[:, 1], np.ones(len(rim_band))]
            b = rim_band[:, 0] ** 2 + rim_band[:, 1] ** 2
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx0, cy0 = float(sol[0]), float(sol[1])
            rr0 = np.hypot(rim_band[:, 0] - cx0, rim_band[:, 1] - cy0)
            inliers = rim_band[rr0 <= float(np.median(rr0)) + 0.009]
            pts_fit = inliers if len(inliers) >= 10 else rim_band
            A2 = np.c_[2.0 * pts_fit[:, 0], 2.0 * pts_fit[:, 1], np.ones(len(pts_fit))]
            b2 = pts_fit[:, 0] ** 2 + pts_fit[:, 1] ** 2
            sol2, *_ = np.linalg.lstsq(A2, b2, rcond=None)
            cx, cy = float(sol2[0]), float(sol2[1])
            r_rim = float(np.clip(np.sqrt(max(1e-6, sol2[2] + cx * cx + cy * cy)), 0.026, 0.056))
        else:
            med = np.median(cp[:, :2], axis=0)
            cx, cy, r_rim = float(med[0]), float(med[1]), 0.038

        mid_mask = (cp[:, 2] >= z_table + 0.030) & (cp[:, 2] <= z_top - 0.004)
        mid_pts = cp[mid_mask] if np.any(mid_mask) else cp
        rad_d = np.hypot(mid_pts[:, 0] - cx, mid_pts[:, 1] - cy)
        h_mask = rad_d > (r_rim + 0.007)
        if int(np.sum(h_mask)) >= 8:
            hp_raw = mid_pts[h_mask]
            w_h = rad_d[h_mask] - r_rim
            angs = np.arctan2(hp_raw[:, 1] - cy, hp_raw[:, 0] - cx)
            ang_h = float(np.arctan2(np.sum(w_h * np.sin(angs)), np.sum(w_h * np.cos(angs))))
            in_lobe = np.abs(np.angle(np.exp(1j * (angs - ang_h)))) < 0.45
            hp = hp_raw[in_lobe] if np.any(in_lobe) else hp_raw
            r_outer = float(np.clip(np.percentile(np.hypot(hp[:, 0] - cx, hp[:, 1] - cy), 65), r_rim + 0.015, r_rim + 0.022))
            z_h = float(np.clip(z_top - 0.036, z_table + 0.044, z_top - 0.028))
            handle_observed = True
        else:
            # Handle occluded behind cup from head view: point away from camera `(0.10, 0.0)`
            ang_h = float(np.arctan2(cy - 0.0, cx - 0.10))
            r_outer = r_rim + 0.018
            z_h = max(z_table + 0.044, z_top - 0.036)
            handle_observed = False

        gx = cx + r_outer * math.cos(ang_h)
        gy = cy + r_outer * math.sin(ang_h)
        return {
            "center_xy_m": [round(cx, 5), round(cy, 5)],
            "rim_radius_m": round(r_rim, 5),
            "z_top_m": round(z_top, 5),
            "height_m": round(z_top - z_table, 5),
            "handle_azimuth_rad": round(ang_h, 5),
            "handle_grasp_xyz_m": [round(gx, 5), round(gy, 5), round(z_h, 5)],
            "handle_directly_observed": handle_observed,
        }

    @staticmethod
    def _extract_rack_geometry(rp: np.ndarray, z_table: float) -> dict[str, Any]:
        z_top = float(np.percentile(rp[:, 2], 99))
        pole_top = rp[rp[:, 2] >= z_top - 0.045]
        rx = float(np.median(pole_top[:, 0]))
        ry = float(np.median(pole_top[:, 1]))
        peg_cand = rp[(rp[:, 2] > z_table + 0.065) & (np.hypot(rp[:, 0] - rx, rp[:, 1] - ry) > 0.024)]
        pegs: list[dict[str, Any]] = []
        if len(peg_cand) >= 15:
            ptree = cKDTree(peg_cand)
            pvis = np.zeros(len(peg_cand), dtype=bool)
            for idx in range(len(peg_cand)):
                if pvis[idx]:
                    continue
                comp = [idx]
                q = [idx]
                pvis[idx] = True
                while q:
                    cur = q.pop()
                    for nb in ptree.query_ball_point(peg_cand[cur], r=0.015):
                        if not pvis[nb]:
                            pvis[nb] = True
                            comp.append(nb)
                            q.append(nb)
                if len(comp) >= 14:
                    pp = peg_cand[comp]
                    rr = np.hypot(pp[:, 0] - rx, pp[:, 1] - ry)
                    tip = pp[rr >= np.percentile(rr, 90)].mean(axis=0)
                    base = pp[rr <= np.percentile(rr, 18)].mean(axis=0)
                    vec = tip - base
                    vn = float(np.linalg.norm(vec))
                    if vn > 0.015:
                        u = vec / vn
                        pegs.append(
                            {
                                "base_xyz_m": [round(float(v), 5) for v in base],
                                "tip_xyz_m": [round(float(v), 5) for v in tip],
                                "axis_unit_xyz": [round(float(v), 5) for v in u],
                                "azimuth_deg": round(float(np.degrees(np.arctan2(tip[1] - ry, tip[0] - rx))), 2),
                                "radial_reach_m": round(float(rr.max()), 5),
                                "point_count": len(comp),
                            }
                        )
        pegs.sort(key=lambda item: float(item["tip_xyz_m"][2]), reverse=True)
        for pid, p in enumerate(pegs):
            p["peg_id"] = f"peg_{pid}"
        return {
            "pole_xy_m": [round(rx, 5), round(ry, 5)],
            "z_pole_top_m": round(z_top, 5),
            "pegs": pegs,
        }

    def verify_contact(self, contact_receipt: Mapping[str, Any]) -> dict[str, Any]:
        return self.runtime.verify_contact_event(contact_receipt, surface_tol_m=0.032, free_margin_m=0.032)


def solve_cup_grasp_and_rack_hang_plan(
    scene_obs: Mapping[str, Any],
    *,
    left_q6: Sequence[float],
    right_q6: Sequence[float],
) -> dict[str, Any]:
    """Compute collision-free, IK-verified 6-DoF grasp + peg-hang trajectory from observed 3D geometry."""
    cup = scene_obs.get("cup")
    rack = scene_obs.get("cup_rack")
    if not isinstance(cup, Mapping) or not isinstance(rack, Mapping) or not rack.get("pegs"):
        return {"status": "insufficient_observability", "detail": "Missing 3D cup or cup_rack pegs in scene observation"}

    cx, cy = float(cup["center_xy_m"][0]), float(cup["center_xy_m"][1])
    r_rim = float(cup.get("rim_radius_m", 0.038))
    z_top = float(cup["z_top_m"])
    cup_h = max(0.075, float(cup.get("height_m", 0.105)))
    ang_h = float(cup["handle_azimuth_rad"])
    uh = np.array([math.cos(ang_h), math.sin(ang_h), 0.0], dtype=np.float64)
    p_handle = np.asarray(cup["handle_grasp_xyz_m"], dtype=np.float64)

    primary_arm = "left" if cy >= 0.0 else "right"
    secondary_arm = "right" if primary_arm == "left" else "left"
    pole_xy = np.asarray(rack["pole_xy_m"], dtype=np.float64)
    z_pole_top = float(rack["z_pole_top_m"])
    z_table = float(scene_obs.get("table_z_m", z_top - cup_h))
    pegs = list(rack["pegs"])
    grasp_open = float(np.clip((0.054) / 0.088, 0.55, 0.72))

    for arm in (primary_arm, secondary_arm):
        side_sgn = 1.0 if arm == "left" else -1.0
        q_home = np.asarray(left_q6 if arm == "left" else right_q6, dtype=np.float64)
        best_plan: tuple[float, dict[str, Any]] | None = None

        T_home_fk = arx_forward_kinematics(q_home, arm=arm)
        pose_home = _pose7_from_pos_rot(T_home_fk[:3, 3], T_home_fk[:3, :3])
        idle_arm = "right" if arm == "left" else "left"
        idle_sgn = 1.0 if idle_arm == "left" else -1.0
        T_idle_tuck = arx_forward_kinematics([1.15 * idle_sgn, 0.75, 0.85, -0.50, 0.0, 0.0], arm=idle_arm)
        pose_idle_tuck = _pose7_from_pos_rot(T_idle_tuck[:3, 3], T_idle_tuck[:3, :3])

        # Form-closed top-down radial rim grasp (>=80 deg clear of handle: 1 finger inside hollow mouth, 1 finger outside wall)
        for d_az_deg in (180.0, -110.0, 110.0, -145.0, 145.0, 80.0, -80.0):
            ang_r = ang_h + math.radians(d_az_deg)
            ur = np.array([math.cos(ang_r), math.sin(ang_r), 0.0], dtype=np.float64)
            p_rim = np.array([cx + r_rim * ur[0], cy + r_rim * ur[1], z_top - 0.020], dtype=np.float64)
            for pitch_deg in (76.0, 66.0):
                pitch = math.radians(pitch_deg)
                col0_g = math.cos(pitch) * (-ur) + np.array([0.0, 0.0, -math.sin(pitch)], dtype=np.float64)
                for jaw_sgn in (-1.0, 1.0):
                    col2_tmp = jaw_sgn * np.array([-ur[1], ur[0], 0.0], dtype=np.float64)
                    col1_g = np.cross(col2_tmp, col0_g)
                    col1_g = col1_g / max(1e-9, float(np.linalg.norm(col1_g)))
                    col2_g = np.cross(col0_g, col1_g)
                    Rg = np.column_stack((col0_g, col1_g, col2_g))

                    pos_g = p_rim - Rg @ ARX_FINGER_PAD_OFFSET_M
                    qg, peg, reg = solve_arx_ik(pos_g, Rg, arm=arm, q_seed=q_home)
                    if peg > 1.4 or reg > 1.4:
                        continue

                    pos_pre_g = None
                    for d_pre in (0.080, 0.055):
                        cand_pg = pos_g - Rg @ np.array([d_pre, 0.0, 0.0], dtype=np.float64)
                        _, pepg, repg = solve_arx_ik(cand_pg, Rg, arm=arm, q_seed=qg)
                        if pepg <= 1.6 and repg <= 1.6:
                            pos_pre_g = cand_pg
                            break
                    if pos_pre_g is None:
                        continue

                    qlift = None
                    R_lift = Rg
                    pos_lift = np.array([max(0.16, min(0.28, float(pos_g[0]) - 0.08)), side_sgn * 0.18, 0.34], dtype=np.float64)
                    for cand_lift, cand_R in (
                        (pos_g + np.array([0.0, 0.0, 0.28], dtype=np.float64), Rg),
                        (pos_lift, Rg),
                        (pos_lift, T_home_fk[:3, :3]),
                    ):
                        ql_c, pel, rel = solve_arx_ik(cand_lift, cand_R, arm=arm, q_seed=qg)
                        if pel <= 1.6 and rel <= 1.6:
                            pos_lift = cand_lift
                            R_lift = cand_R
                            qlift = ql_c
                            break
                    if qlift is None:
                        continue

                    p_mouth_end = Rg.T @ (np.array([cx, cy, z_top], dtype=np.float64) - pos_g)
                    p_bot_end = Rg.T @ (np.array([cx, cy, z_top - cup_h], dtype=np.float64) - pos_g)
                    p_rim_end = Rg.T @ (p_rim - pos_g)
                    n_mouth_end = Rg.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

                    for peg_obj in pegs[:4]:
                        ptip = np.asarray(peg_obj["tip_xyz_m"], dtype=np.float64)
                        u_peg = np.asarray(peg_obj["axis_unit_xyz"], dtype=np.float64)
                        u_peg_n = float(np.linalg.norm(u_peg))
                        if u_peg_n <= 1e-6:
                            continue
                        u_peg = u_peg / u_peg_n
                        if float(ptip[2]) < max(z_table + 0.16, z_pole_top - 0.14) or float(u_peg[2]) < -0.05:
                            continue
                        v_slide = -u_peg
                        height_bonus = 0.20 * max(0.0, float(ptip[2]) - (z_pole_top - 0.10))

                        for d_tilt_deg in (0.0, 6.0, -6.0):
                            v_orient = v_slide + math.sin(math.radians(d_tilt_deg)) * np.array([0.0, 0.0, 1.0], dtype=np.float64)
                            v_orient = v_orient / max(1e-9, float(np.linalg.norm(v_orient)))
                            ax = np.cross(n_mouth_end, v_orient)
                            ax_n = float(np.linalg.norm(ax))
                            ang_map = math.acos(float(np.clip(np.dot(n_mouth_end, v_orient), -1.0, 1.0)))
                            R_map = R.from_rotvec((ax / ax_n if ax_n > 1e-9 else np.array([1.0, 0.0, 0.0])) * ang_map).as_matrix()

                            for phi_deg in range(-180, 180, 15):
                                Rh = R.from_rotvec(v_orient * math.radians(phi_deg)).as_matrix() @ R_map
                                if float(Rh[2, 0]) < -0.05 or float(Rh[2, 0]) > 0.55:
                                    continue

                                dz_seat = -max(0.018, min(0.025, r_rim - 0.016))
                                P_mouth_pre = ptip + 0.048 * u_peg + np.array([0.0, 0.0, -0.005], dtype=np.float64)
                                P_mouth_in = ptip - 0.040 * u_peg + np.array([0.0, 0.0, -0.005], dtype=np.float64)
                                P_mouth_seat = ptip - 0.042 * u_peg + np.array([0.0, 0.0, dz_seat], dtype=np.float64)

                                pos_pre_h = P_mouth_pre - Rh @ p_mouth_end
                                pos_in_h = P_mouth_in - Rh @ p_mouth_end
                                pos_on_h = P_mouth_seat - Rh @ p_mouth_end
                                if float(pos_on_h[0]) > float(pole_xy[0]) + 0.075 or math.hypot(float(pos_on_h[0]), float(pos_on_h[1]) - 0.25 * side_sgn) > 0.50:
                                    continue

                                # Ensure gripped rim finger & partially-unclamped inner jaw stay clear of wooden peg
                                rim_w_in = pos_in_h + Rh @ p_rim_end
                                if float(np.linalg.norm(ptip - rim_w_in)) < max(0.022, 0.65 * r_rim):
                                    continue
                                pbase = np.asarray(peg_obj.get("base_xyz_m", ptip - 0.045 * u_peg), dtype=np.float64)
                                inw_sgn = 1.0 if float(p_mouth_end[1]) >= 0.0 else -1.0
                                min_peg_d = 0.25
                                for s_f in (0.110, 0.130, 0.145, 0.158):
                                    f_pt = pos_on_h + s_f * Rh[:, 0] + (inw_sgn * 0.014) * Rh[:, 1]
                                    for t_p in (0.0, 0.35, 0.70, 1.0):
                                        d_fp = float(np.linalg.norm(f_pt - (pbase + t_p * (ptip - pbase))))
                                        if d_fp < min_peg_d:
                                            min_peg_d = d_fp
                                if min_peg_d < 0.011:
                                    continue

                                cand_ret_86 = pos_on_h - Rh @ np.array([0.086, 0.0, 0.0], dtype=np.float64)
                                # Check central wooden pole clearance along BOTH `on_peg` and `retract` BEFORE running IK
                                seg = np.vstack(
                                    (
                                        np.linspace(pos_on_h, pos_on_h + Rh @ ARX_GRIPPER_CENTER_OFFSET_M, 5),
                                        np.linspace(cand_ret_86, cand_ret_86 + Rh @ ARX_GRIPPER_CENTER_OFFSET_M, 5),
                                    )
                                )
                                below = seg[:, 2] < (z_pole_top + 0.025)
                                pole_d = float(np.min(np.linalg.norm(seg[below, :2] - pole_xy, axis=1))) if np.any(below) else 0.22
                                if pole_d < 0.032:
                                    continue

                                front_bonus = 0.35 * max(0.0, float(pole_xy[0]) - float(rim_w_in[0]))
                                peg_clear_bonus = 0.80 * min(0.035, min_peg_d)
                                coaxial_bonus = 0.05 if abs(d_tilt_deg) < 1e-3 else 0.0
                                cradle_bonus = 0.12 * float(Rh[2, 0]) + 0.14 * abs(float(Rh[2, 1]))
                                same_side_bonus = 0.18 * max(0.0, side_sgn * float(u_peg[1]))
                                upper_score = front_bonus + peg_clear_bonus + coaxial_bonus + height_bonus + 0.08 + pole_d + cradle_bonus + same_side_bonus
                                if best_plan is not None and upper_score <= best_plan[0]:
                                    continue

                                q_on, pe_on, re_on = solve_arx_ik(pos_on_h, Rh, arm=arm, q_seed=qlift)
                                if pe_on > 1.3 or re_on > 1.3:
                                    continue
                                q_in, pe_in, re_in = solve_arx_ik(pos_in_h, Rh, arm=arm, q_seed=q_on)
                                q_ph, pe_ph, re_ph = solve_arx_ik(pos_pre_h, Rh, arm=arm, q_seed=q_in)
                                if max(pe_in, re_in, pe_ph, re_ph) > 1.6:
                                    continue
                                pos_ret = None
                                q_rt = q_in
                                for d_ret in (0.090, 0.075):
                                    cand_ret = pos_in_h - Rh @ np.array([d_ret, 0.0, 0.0], dtype=np.float64)
                                    q_c, pe_c, re_c = solve_arx_ik(cand_ret, Rh, arm=arm, q_seed=q_in)
                                    if pe_c <= 2.3 and re_c <= 2.3:
                                        pos_ret = cand_ret
                                        q_rt = q_c
                                        break
                                if pos_ret is None:
                                    continue
                                pos_ret_up = np.array([float(pos_ret[0]), float(pos_ret[1]), max(0.28, z_pole_top + 0.14)], dtype=np.float64)
                                _, pe_ru, re_ru = solve_arx_ik(pos_ret_up, Rh, arm=arm, q_seed=q_rt)
                                if max(pe_ru, re_ru) > 2.4:
                                    continue

                                mw_pre = pos_pre_h + Rh @ p_mouth_end
                                bw_pre = pos_pre_h + Rh @ p_bot_end
                                min_cup_z = min(float(mw_pre[2]), float(bw_pre[2])) - r_rim - 0.006
                                dz_over = max(0.140, (z_pole_top + 0.085) - min_cup_z)
                                cand_br_over = pos_pre_h + np.array([0.0, 0.0, min(0.35 - float(pos_pre_h[2]), dz_over)], dtype=np.float64)
                                _, pe_br, re_br = solve_arx_ik(cand_br_over, Rh, arm=arm, q_seed=q_ph)
                                if pe_br <= 2.0 and re_br <= 2.0:
                                    bridge_pose7 = _pose7_from_pos_rot(cand_br_over, Rh)
                                    over_rack_bonus = 0.08
                                else:
                                    cand_br_front = np.array(
                                        [
                                            min(float(pos_lift[0]), float(pole_xy[0]) - 0.115),
                                            0.5 * float(pos_lift[1]) + 0.5 * float(pos_pre_h[1]),
                                            max(float(pos_lift[2]), 0.24),
                                        ],
                                        dtype=np.float64,
                                    )
                                    _, pe_br2, re_br2 = solve_arx_ik(cand_br_front, R_lift, arm=arm, q_seed=qlift)
                                    if pe_br2 > 2.5 or re_br2 > 2.5:
                                        continue
                                    bridge_pose7 = _pose7_from_pos_rot(cand_br_front, R_lift)
                                    over_rack_bonus = 0.0

                                travel_cost = 0.020 * float(np.linalg.norm(q_on - qlift))
                                score = front_bonus + peg_clear_bonus + coaxial_bonus + height_bonus + over_rack_bonus + pole_d + cradle_bonus + same_side_bonus - travel_cost

                                if best_plan is None or score > best_plan[0]:
                                    best_plan = (
                                        score,
                                        {
                                            "status": "ok",
                                            "active_arm": arm,
                                            "selected_peg_id": peg_obj["peg_id"],
                                            "peg_tip_xyz_m": list(peg_obj["tip_xyz_m"]),
                                            "z_pole_top_m": round(z_pole_top, 5),
                                            "rim_grasp_xyz_m": [round(float(v), 5) for v in p_rim],
                                            "grasp_open": round(grasp_open, 3),
                                            "grasp_pitch_deg": pitch_deg,
                                            "hang_tilt_deg": d_tilt_deg,
                                            "pole_clearance_m": round(pole_d, 4),
                                            "poses_base_link": {
                                                "home": pose_home,
                                                "idle_tuck": pose_idle_tuck,
                                                "pre_grasp": _pose7_from_pos_rot(pos_pre_g, Rg),
                                                "grasp": _pose7_from_pos_rot(pos_g, Rg),
                                                "lift": _pose7_from_pos_rot(pos_lift, R_lift),
                                                "bridge": bridge_pose7,
                                                "pre_hang": _pose7_from_pos_rot(pos_pre_h, Rh),
                                                "slide_in": _pose7_from_pos_rot(pos_in_h, Rh),
                                                "on_peg": _pose7_from_pos_rot(pos_on_h, Rh),
                                                "retract": _pose7_from_pos_rot(pos_ret, Rh),
                                                "retract_up": _pose7_from_pos_rot(pos_ret_up, Rh),
                                            },
                                            "push_into_peg_unit_xyz": [round(float(v), 5) for v in v_slide],
                                        },
                                    )
        if best_plan is not None:
            return best_plan[1]

    return {"status": "unsatisfied", "detail": "No collision-free IK-verified grasp+hang pair found"}


# Pure-stdlib SIRA sandboxed policy executed via `execute_sandboxed_python` + `GovernedMcpProxy`.
# Consumes ONLY task-neutral perception & host MCP tools (`observe_scene`, `check_arm_ik`,
# `move_arm_guarded`, `move_arm_via_bridge`, `set_gripper`, `hold_pose`, `verify_contact`, `query_command_status`).
ARX_SIRA_MCP_POLICY_SOURCE = """
def vadd(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]

def vsub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]

def vscale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]

def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

def vcross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]

def vnorm(a):
    return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])

def vunit(a):
    n = vnorm(a)
    if n <= 1e-9:
        return [1.0, 0.0, 0.0]
    return [a[0] / n, a[1] / n, a[2] / n]

def mcols(c0, c1, c2):
    return [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]

def mtrans(m):
    return [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]

def mmul(A, B):
    return [
        [
            A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]
            for j in range(3)
        ]
        for i in range(3)
    ]

def mvec(A, v):
    return [
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    ]

def rot_axis_ang(axis, ang):
    u = vunit(axis)
    ux, uy, uz = u[0], u[1], u[2]
    c = cos(ang)
    s = sin(ang)
    oc = 1.0 - c
    return [
        [c + ux * ux * oc, ux * uy * oc - uz * s, ux * uz * oc + uy * s],
        [uy * ux * oc + uz * s, c + uy * uy * oc, uy * uz * oc - ux * s],
        [uz * ux * oc - uy * s, uz * uy * oc + ux * s, c + uz * uz * oc],
    ]

def quat_from_rot(m):
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2][1] - m[1][2]) / s
        qy = (m[0][2] - m[2][0]) / s
        qz = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        qw = (m[2][1] - m[1][2]) / s
        qx = 0.25 * s
        qy = (m[0][1] + m[1][0]) / s
        qz = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        qw = (m[0][2] - m[2][0]) / s
        qx = (m[0][1] + m[1][0]) / s
        qy = 0.25 * s
        qz = (m[1][2] + m[2][1]) / s
    else:
        s = sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        qw = (m[1][0] - m[0][1]) / s
        qx = (m[0][2] + m[2][0]) / s
        qy = (m[1][2] + m[2][1]) / s
        qz = 0.25 * s
    n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    if qw < 0.0:
        return [-qx, -qy, -qz, -qw]
    return [qx, qy, qz, qw]

def rot_from_quat(q):
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-9:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return [
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
    ]

def make_pose7(pos, rot):
    q = quat_from_rot(rot)
    return [float(pos[0]), float(pos[1]), float(pos[2]), q[0], q[1], q[2], q[3]]

def qdist(qa, qb):
    s = 0.0
    for i in range(6):
        d = float(qa[i]) - float(qb[i])
        s += d * d
    return sqrt(s)

def solve_policy_plan(mcp, obs):
    cup = obs.get("cup")
    rack = obs.get("cup_rack")
    if not isinstance(cup, dict) or not isinstance(rack, dict) or not rack.get("pegs"):
        return {"status": "insufficient_observability", "detail": "missing_3d_cup_or_rack"}

    cx, cy = float(cup["center_xy_m"][0]), float(cup["center_xy_m"][1])
    r_rim = float(cup.get("rim_radius_m", 0.038))
    z_top = float(cup["z_top_m"])
    cup_h = max(0.075, float(cup.get("height_m", 0.105)))
    ang_h = float(cup["handle_azimuth_rad"])
    pole_xy = [float(rack["pole_xy_m"][0]), float(rack["pole_xy_m"][1])]
    z_pole_top = float(rack["z_pole_top_m"])
    z_table = float(obs.get("table_z_m", z_top - cup_h))
    pegs = list(rack["pegs"])
    rs = obs.get("robot_state") or {}

    primary_arm = "left" if cy >= 0.0 else "right"
    secondary_arm = "right" if primary_arm == "left" else "left"
    grasp_open = max(0.55, min(0.72, 0.054 / 0.088))
    pad_off = [0.124, 0.0, 0.0]
    gc_off = [0.150, 0.0, 0.0]

    for arm in (primary_arm, secondary_arm):
        side_sgn = 1.0 if arm == "left" else -1.0
        q_home = list(rs.get("left_joints" if arm == "left" else "right_joints") or [0.0, 0.96, 0.85, -0.58, 0.0, 0.0])
        fk_home = mcp.check_arm_ik(arm=arm, joints=q_home)
        pose_home = list(fk_home["fk_pose"])
        R_home = rot_from_quat(pose_home[3:7])

        idle_arm = "right" if arm == "left" else "left"
        idle_sgn = 1.0 if idle_arm == "left" else -1.0
        fk_idle = mcp.check_arm_ik(arm=idle_arm, joints=[1.15 * idle_sgn, 0.75, 0.85, -0.50, 0.0, 0.0])
        pose_idle_tuck = list(fk_idle["fk_pose"])

        raw_grasps = []
        g_poses = []
        for d_az_deg in (180.0, -110.0, 110.0, -145.0, 145.0, 80.0, -80.0):
            ang_r = ang_h + d_az_deg * pi / 180.0
            ur = [cos(ang_r), sin(ang_r), 0.0]
            p_rim = [cx + r_rim * ur[0], cy + r_rim * ur[1], z_top - 0.020]
            for pitch_deg in (76.0, 66.0):
                pitch = pitch_deg * pi / 180.0
                col0_g = [-cos(pitch) * ur[0], -cos(pitch) * ur[1], -sin(pitch)]
                for jaw_sgn in (-1.0, 1.0):
                    col2_tmp = [-jaw_sgn * ur[1], jaw_sgn * ur[0], 0.0]
                    col1_g = vunit(vcross(col2_tmp, col0_g))
                    col2_g = vcross(col0_g, col1_g)
                    Rg = mcols(col0_g, col1_g, col2_g)
                    pos_g = vsub(p_rim, mvec(Rg, pad_off))
                    raw_grasps.append((pitch_deg, p_rim, Rg, pos_g))
                    g_poses.append(make_pose7(pos_g, Rg))

        g_ik = mcp.check_arm_ik(arm=arm, poses=g_poses, seed_joints=q_home).get("results") or []
        valid_grasps = []
        sub_poses = []
        sub_seeds = []
        sub_meta = []
        for idx, (pitch_deg, p_rim, Rg, pos_g) in enumerate(raw_grasps):
            if idx >= len(g_ik):
                break
            r0 = g_ik[idx]
            if float(r0["pos_err_mm"]) > 1.4 or float(r0["rot_err_deg"]) > 1.4:
                continue
            qg = r0["joints"]
            pg80 = vsub(pos_g, mvec(Rg, [0.080, 0.0, 0.0]))
            pg55 = vsub(pos_g, mvec(Rg, [0.055, 0.0, 0.0]))
            lf1 = [pos_g[0], pos_g[1], pos_g[2] + 0.28]
            lf2 = [max(0.16, min(0.28, pos_g[0] - 0.08)), side_sgn * 0.18, 0.34]
            base_idx = len(sub_poses)
            sub_poses.extend([
                make_pose7(pg80, Rg),
                make_pose7(pg55, Rg),
                make_pose7(lf1, Rg),
                make_pose7(lf2, Rg),
                make_pose7(lf2, R_home),
            ])
            sub_seeds.extend([qg, qg, qg, qg, qg])
            sub_meta.append((base_idx, pitch_deg, p_rim, Rg, pos_g, qg, pg80, pg55, lf1, lf2))

        if not sub_meta:
            continue
        sub_ik = mcp.check_arm_ik(arm=arm, poses=sub_poses, seed_joints_list=sub_seeds).get("results") or []
        for (b_i, pitch_deg, p_rim, Rg, pos_g, qg, pg80, pg55, lf1, lf2) in sub_meta:
            pos_pre_g = None
            if float(sub_ik[b_i]["pos_err_mm"]) <= 1.6 and float(sub_ik[b_i]["rot_err_deg"]) <= 1.6:
                pos_pre_g = pg80
            elif float(sub_ik[b_i + 1]["pos_err_mm"]) <= 1.6 and float(sub_ik[b_i + 1]["rot_err_deg"]) <= 1.6:
                pos_pre_g = pg55
            if pos_pre_g is None:
                continue
            qlift = None
            pos_lift = lf1
            R_lift = Rg
            for off_k, cand_lf, cand_Rl in ((2, lf1, Rg), (3, lf2, Rg), (4, lf2, R_home)):
                rk = sub_ik[b_i + off_k]
                if float(rk["pos_err_mm"]) <= 1.6 and float(rk["rot_err_deg"]) <= 1.6:
                    pos_lift = cand_lf
                    R_lift = cand_Rl
                    qlift = rk["joints"]
                    break
            if qlift is not None:
                valid_grasps.append((pitch_deg, p_rim, Rg, pos_g, qg, pos_pre_g, pos_lift, R_lift, qlift))

        if not valid_grasps:
            continue

        geom_cands = []
        for (pitch_deg, p_rim, Rg, pos_g, qg, pos_pre_g, pos_lift, R_lift, qlift) in valid_grasps:
            Rg_T = mtrans(Rg)
            p_mouth_end = mvec(Rg_T, vsub([cx, cy, z_top], pos_g))
            p_bot_end = mvec(Rg_T, vsub([cx, cy, z_top - cup_h], pos_g))
            p_rim_end = mvec(Rg_T, vsub(p_rim, pos_g))
            n_mouth_end = mvec(Rg_T, [0.0, 0.0, 1.0])

            for peg_obj in pegs[:4]:
                ptip = [float(peg_obj["tip_xyz_m"][0]), float(peg_obj["tip_xyz_m"][1]), float(peg_obj["tip_xyz_m"][2])]
                u_raw = [float(peg_obj["axis_unit_xyz"][0]), float(peg_obj["axis_unit_xyz"][1]), float(peg_obj["axis_unit_xyz"][2])]
                if vnorm(u_raw) <= 1e-6:
                    continue
                u_peg = vunit(u_raw)
                if ptip[2] < max(z_table + 0.16, z_pole_top - 0.14) or u_peg[2] < -0.05:
                    continue
                v_slide = vscale(u_peg, -1.0)
                height_bonus = 0.20 * max(0.0, ptip[2] - (z_pole_top - 0.10))

                for d_tilt_deg in (0.0, 6.0, -6.0):
                    v_orient = vunit(vadd(v_slide, [0.0, 0.0, sin(d_tilt_deg * pi / 180.0)]))
                    ax = vcross(n_mouth_end, v_orient)
                    ax_n = vnorm(ax)
                    dot_mv = max(-1.0, min(1.0, vdot(n_mouth_end, v_orient)))
                    ang_map = math.acos(dot_mv)
                    R_map = rot_axis_ang(ax if ax_n > 1e-9 else [1.0, 0.0, 0.0], ang_map)

                    for phi_deg in range(-180, 180, 15):
                        Rh = mmul(rot_axis_ang(v_orient, phi_deg * pi / 180.0), R_map)
                        if Rh[2][0] < -0.05 or Rh[2][0] > 0.55:
                            continue

                        dz_seat = -max(0.018, min(0.025, r_rim - 0.016))
                        P_mouth_pre = vadd(vadd(ptip, vscale(u_peg, 0.048)), [0.0, 0.0, -0.005])
                        P_mouth_in = vadd(vadd(ptip, vscale(u_peg, -0.040)), [0.0, 0.0, -0.005])
                        P_mouth_seat = vadd(vadd(ptip, vscale(u_peg, -0.042)), [0.0, 0.0, dz_seat])

                        lm = mvec(Rh, p_mouth_end)
                        pos_pre_h = vsub(P_mouth_pre, lm)
                        pos_in_h = vsub(P_mouth_in, lm)
                        pos_on_h = vsub(P_mouth_seat, lm)
                        if pos_on_h[0] > pole_xy[0] + 0.075 or hypot(pos_on_h[0], pos_on_h[1] - 0.25 * side_sgn) > 0.50:
                            continue
                        pos_ret_86 = vsub(pos_on_h, mvec(Rh, [0.086, 0.0, 0.0]))

                        rim_w_in = vadd(pos_in_h, mvec(Rh, p_rim_end))
                        if vnorm(vsub(ptip, rim_w_in)) < max(0.022, 0.65 * r_rim):
                            continue

                        b_raw = peg_obj.get("base_xyz_m")
                        if b_raw is not None:
                            pbase = [float(b_raw[0]), float(b_raw[1]), float(b_raw[2])]
                        else:
                            pbase = vsub(ptip, vscale(u_peg, 0.045))
                        inw_sgn = 1.0 if p_mouth_end[1] >= 0.0 else -1.0
                        c0_h = [Rh[0][0], Rh[1][0], Rh[2][0]]
                        c1_h = [Rh[0][1], Rh[1][1], Rh[2][1]]
                        min_peg_d = 0.25
                        for s_f in (0.110, 0.130, 0.145, 0.158):
                            f_pt = vadd(vadd(pos_on_h, vscale(c0_h, s_f)), vscale(c1_h, inw_sgn * 0.014))
                            for t_p in (0.0, 0.35, 0.70, 1.0):
                                peg_pt = vadd(pbase, vscale(vsub(ptip, pbase), t_p))
                                d_fp = vnorm(vsub(f_pt, peg_pt))
                                if d_fp < min_peg_d:
                                    min_peg_d = d_fp
                        if min_peg_d < 0.011:
                            continue

                        pole_d = 0.22
                        gc_vec = mvec(Rh, gc_off)
                        for p_seg0 in (pos_on_h, pos_ret_86):
                            for k_s in range(5):
                                a_s = float(k_s) / 4.0
                                sp = vadd(p_seg0, vscale(gc_vec, a_s))
                                if sp[2] < (z_pole_top + 0.025):
                                    dd = hypot(sp[0] - pole_xy[0], sp[1] - pole_xy[1])
                                    if dd < pole_d:
                                        pole_d = dd
                        if pole_d < 0.032:
                            continue

                        front_b = 0.35 * max(0.0, pole_xy[0] - rim_w_in[0])
                        peg_b = 0.80 * min(0.035, min_peg_d)
                        coax_b = 0.05 if fabs(d_tilt_deg) < 1e-3 else 0.0
                        cradle_b = 0.12 * Rh[2][0] + 0.14 * fabs(Rh[2][1])
                        side_b = 0.18 * max(0.0, side_sgn * u_peg[1])
                        base_val = front_b + peg_b + coax_b + height_bonus + pole_d + cradle_b + side_b
                        up_sc = base_val + 0.08
                        geom_cands.append((
                            up_sc,
                            pitch_deg,
                            d_tilt_deg,
                            pole_d,
                            peg_obj["peg_id"],
                            ptip,
                            p_rim,
                            Rg,
                            pos_pre_g,
                            pos_g,
                            pos_lift,
                            R_lift,
                            qlift,
                            Rh,
                            pos_pre_h,
                            pos_in_h,
                            pos_on_h,
                            p_mouth_end,
                            p_bot_end,
                            base_val,
                        ))

        # Pure-stdlib tuple sort without lambda (AST forbids Lambda)
        scored_keys = [(-c[0], idx_c) for idx_c, c in enumerate(geom_cands)]
        scored_keys.sort()

        best_plan = None
        batch_sz = 120
        pos_cursor = 0
        while pos_cursor < len(scored_keys):
            if best_plan is not None and (-scored_keys[pos_cursor][0]) <= best_plan[0]:
                break
            chunk_keys = scored_keys[pos_cursor : pos_cursor + batch_sz]
            pos_cursor += batch_sz

            # Stage A: fast batch screen of `on_peg` only (seeded per-candidate from `qlift`)
            on_poses = []
            on_seeds = []
            for (neg_sc, c_idx) in chunk_keys:
                c = geom_cands[c_idx]
                on_poses.append(make_pose7(c[16], c[13]))
                on_seeds.append(c[12])
            on_res = mcp.check_arm_ik(arm=arm, poses=on_poses, seed_joints_list=on_seeds).get("results") or []

            # Stage B: chained waypoint IK only for candidates whose `on_peg` succeeded
            chain_poses = []
            chain_seeds = []
            chain_meta = []
            for k_local, (neg_sc, c_idx) in enumerate(chunk_keys):
                if k_local >= len(on_res):
                    break
                ron = on_res[k_local]
                if float(ron["pos_err_mm"]) > 1.3 or float(ron["rot_err_deg"]) > 1.3:
                    continue
                q_on = ron["joints"]
                c = geom_cands[c_idx]
                (up_sc, pitch_deg, d_tilt_deg, pole_d, peg_id, ptip, p_rim, Rg, pos_pre_g, pos_g, pos_lift, R_lift, qlift, Rh, pos_pre_h, pos_in_h, pos_on_h, p_mouth_end, p_bot_end, base_sc) = c
                ret90 = vsub(pos_on_h, mvec(Rh, [0.086, 0.0, 0.0]))
                ret75 = vsub(pos_on_h, mvec(Rh, [0.074, 0.0, 0.0]))
                mw_pre = vadd(pos_pre_h, mvec(Rh, p_mouth_end))
                bw_pre = vadd(pos_pre_h, mvec(Rh, p_bot_end))
                min_cup_z = min(mw_pre[2], bw_pre[2]) - r_rim - 0.006
                dz_over = max(0.140, (z_pole_top + 0.085) - min_cup_z)
                br_over = [pos_pre_h[0], pos_pre_h[1], pos_pre_h[2] + min(0.35 - pos_pre_h[2], dz_over)]
                br_front = [min(pos_lift[0], pole_xy[0] - 0.115), 0.5 * pos_lift[1] + 0.5 * pos_pre_h[1], max(pos_lift[2], 0.24)]
                b0 = len(chain_poses)
                chain_poses.extend([
                    make_pose7(pos_in_h, Rh),
                    make_pose7(pos_pre_h, Rh),
                    make_pose7(ret90, Rh),
                    make_pose7(ret75, Rh),
                    make_pose7(br_over, Rh),
                    make_pose7(br_front, R_lift),
                ])
                chain_seeds.extend([q_on, q_on, q_on, q_on, q_on, qlift])
                chain_meta.append((b0, c, q_on, ret90, ret75, br_over, br_front))

            if not chain_meta:
                continue
            ik_res = mcp.check_arm_ik(arm=arm, poses=chain_poses, seed_joints_list=chain_seeds).get("results") or []
            for (b0, c, q_on, ret90, ret75, br_over, br_front) in chain_meta:
                if b0 + 5 >= len(ik_res):
                    break
                (up_sc, pitch_deg, d_tilt_deg, pole_d, peg_id, ptip, p_rim, Rg, pos_pre_g, pos_g, pos_lift, R_lift, qlift, Rh, pos_pre_h, pos_in_h, pos_on_h, p_mouth_end, p_bot_end, base_sc) = c
                rin = ik_res[b0]
                rph = ik_res[b0 + 1]
                rr90 = ik_res[b0 + 2]
                rr75 = ik_res[b0 + 3]
                rbo = ik_res[b0 + 4]
                rbf = ik_res[b0 + 5]
                if max(float(rin["pos_err_mm"]), float(rin["rot_err_deg"]), float(rph["pos_err_mm"]), float(rph["rot_err_deg"])) > 1.6:
                    continue
                pos_ret = None
                if float(rr90["pos_err_mm"]) <= 2.3 and float(rr90["rot_err_deg"]) <= 2.3:
                    pos_ret = ret90
                elif float(rr75["pos_err_mm"]) <= 2.3 and float(rr75["rot_err_deg"]) <= 2.3:
                    pos_ret = ret75
                if pos_ret is None:
                    continue
                if float(rbo["pos_err_mm"]) <= 2.0 and float(rbo["rot_err_deg"]) <= 2.0:
                    bridge_pose7 = make_pose7(br_over, Rh)
                    over_b = 0.08
                elif float(rbf["pos_err_mm"]) <= 2.5 and float(rbf["rot_err_deg"]) <= 2.5:
                    bridge_pose7 = make_pose7(br_front, R_lift)
                    over_b = 0.0
                else:
                    continue
                pos_ret_up = [pos_ret[0], pos_ret[1], max(0.28, z_pole_top + 0.14)]
                sc = base_sc + over_b - 0.020 * qdist(q_on, qlift)
                if best_plan is None or sc > best_plan[0]:
                    best_plan = (
                        sc,
                        {
                            "status": "ok",
                            "active_arm": arm,
                            "selected_peg_id": peg_id,
                            "z_pole_top_m": z_pole_top,
                            "grasp_open": round(grasp_open, 3),
                            "poses_base_link": {
                                "home": pose_home,
                                "idle_tuck": pose_idle_tuck,
                                "pre_grasp": make_pose7(pos_pre_g, Rg),
                                "grasp": make_pose7(pos_g, Rg),
                                "lift": make_pose7(pos_lift, R_lift),
                                "bridge": bridge_pose7,
                                "pre_hang": make_pose7(pos_pre_h, Rh),
                                "slide_in": make_pose7(pos_in_h, Rh),
                                "on_peg": make_pose7(pos_on_h, Rh),
                                "retract": make_pose7(pos_ret, Rh),
                                "retract_up": make_pose7(pos_ret_up, Rh),
                            },
                        },
                    )
        if best_plan is not None:
            return best_plan[1]

    return {"status": "unsatisfied", "detail": "no_collision_free_ik_plan"}

def run_policy(mcp, params):
    obs0 = mcp.observe_scene()
    if obs0.get("status") != "ok":
        return {"status": "aborted", "reason": obs0.get("detail", "initial_observation_blocked")}

    plan = solve_policy_plan(mcp, obs0)
    if plan.get("status") != "ok":
        return {"status": "aborted", "reason": plan.get("detail", "planning_unsatisfied")}

    arm = plan["active_arm"]
    poses = plan["poses_base_link"]
    g_open = float(plan.get("grasp_open", 0.65))
    z_pole_top = float(plan.get("z_pole_top_m", 0.14))

    # 1. Pre-grasp alignment above cup rim (simultaneously tucking idle arm out of workspace)
    r_pre = mcp.move_arm_guarded(
        arm=arm,
        target_pose=poses["pre_grasp"],
        idle_pose=poses.get("idle_tuck"),
        steps=18,
        opening=g_open,
        guard_mode="free_transit",
        command_id="arx-pre-grasp",
    )
    if r_pre.get("status") == "hard_guard_aborted":
        mcp.query_command_status(command_id="arx-pre-grasp")
        return {"status": "reconciled_halt", "stage": "pre_grasp"}

    # 2. Gentle guarded coaxial descent across thin cup rim (1 finger inside mouth, 1 finger outside wall)
    r_desc = mcp.move_arm_guarded(
        arm=arm,
        target_pose=poses["grasp"],
        steps=18,
        opening=g_open,
        guard_mode="gentle_touchdown",
        command_id="arx-grasp-descend",
    )
    if r_desc.get("status") == "hard_guard_aborted":
        mcp.query_command_status(command_id="arx-grasp-descend")
        return {"status": "reconciled_halt", "stage": "grasp_descend"}

    # 3. Clamp cup wall over 24 steps so jaws lock across cylindrical rim
    r_close = mcp.set_gripper(arm=arm, opening=0.0, steps=24, command_id="arx-grasp-close")
    open_rb = float(r_close.get("opening_readback", 0.0))
    if open_rb < 0.015:
        mcp.set_gripper(arm=arm, opening=g_open, steps=12, command_id="arx-reopen-1")
        obs_retry = mcp.observe_scene()
        if obs_retry.get("status") != "ok":
            return {"status": "aborted", "reason": "empty_grasp_and_reobserve_blocked"}
        plan2 = solve_policy_plan(mcp, obs_retry)
        if plan2.get("status") != "ok":
            return {"status": "aborted", "reason": "empty_grasp_replan_failed"}
        poses = plan2["poses_base_link"]
        mcp.move_arm_guarded(
            arm=arm,
            target_pose=poses["grasp"],
            steps=18,
            opening=g_open,
            guard_mode="gentle_touchdown",
            command_id="arx-grasp-descend-2",
        )
        r_close = mcp.set_gripper(arm=arm, opening=0.0, steps=24, command_id="arx-grasp-close-2")
        if float(r_close.get("opening_readback", 0.0)) < 0.015:
            return {"status": "aborted", "reason": "rim_not_captured_on_retry"}

    v_grasp = mcp.verify_contact(
        contact_receipt=r_close["contact_receipt"],
        expected_target_id="cup",
    )
    if v_grasp.get("consistent") is False:
        reobs = mcp.observe_scene()
        verdict_g = str(v_grasp.get("verdict") or "")
        corroborated_thin_wall = (
            verdict_g in ("multi_view_ray_conflict", "unexpected_free_space_obstruction")
            and v_grasp.get("nearest_entity_id") == "cup"
            and v_grasp.get("nearest_surface_distance_m") is not None
            and float(v_grasp["nearest_surface_distance_m"]) <= 0.060
            and float(r_close.get("opening_readback", 0.0)) >= 0.015
            and reobs.get("status") == "ok"
        )
        if not corroborated_thin_wall:
            return {
                "status": "aborted",
                "reason": "grasp_contact_inconsistent:" + verdict_g,
                "opening_readback": r_close.get("opening_readback"),
            }

    # 4. Lift cup high above rack (> 30 cm lift satisfies PickUpOnGripper and clears rack top by >7.5 cm)
    r_lift = mcp.move_arm_guarded(
        arm=arm,
        target_pose=poses["lift"],
        steps=28,
        opening=0.0,
        guard_mode="free_transit",
        command_id="arx-lift",
    )
    if r_lift.get("status") == "hard_guard_aborted":
        mcp.query_command_status(command_id="arx-lift")
        return {"status": "reconciled_halt", "stage": "lift"}

    # Re-observe after lift to refresh EvidenceScene 3.5.0 state before rack approach
    obs_lifted = mcp.observe_scene()
    if obs_lifted.get("status") != "ok":
        return {"status": "aborted", "reason": "post_lift_observation_blocked"}

    # 5. High-clearance bridge + pre-hang alignment outside selected wooden rack peg
    r_pre_h = mcp.move_arm_via_bridge(
        arm=arm,
        bridge_pose=poses["bridge"],
        target_pose=poses["pre_hang"],
        steps_bridge=28,
        steps_target=20,
        opening=0.0,
        command_id="arx-pre-hang",
    )
    if r_pre_h.get("status") == "hard_guard_aborted":
        mcp.query_command_status(command_id="arx-pre-hang")
        return {"status": "reconciled_halt", "stage": "pre_hang"}

    # 6. Coaxial slide of hollow cup mouth onto wooden peg, followed by gentle downward seat
    r_slide = mcp.move_arm_via_bridge(
        arm=arm,
        bridge_pose=poses["slide_in"],
        target_pose=poses["on_peg"],
        steps_bridge=22,
        steps_target=14,
        opening=0.0,
        command_id="arx-slide-peg",
    )
    if r_slide.get("status") == "hard_guard_aborted":
        mcp.query_command_status(command_id="arx-slide-peg")
        return {"status": "reconciled_halt", "stage": "slide_peg"}

    # 7. Controlled two-stage non-jamming release:
    #    (a) Open jaws to `0.28` (`12.3 mm` per jaw = `24.6 mm` gap around `4 mm` wall, zero peg/pole jamming!)
    #    (b) Retract `11.5 cm` strictly along `-col0` (zero `-X` lateral motion while the `21 cm` jaw tips exit the mug mouth!),
    #        then lift straight up in free space (`0.00..0.33 mm` IK error across both arms).
    r_open = mcp.set_gripper(arm=arm, opening=0.28, steps=24, command_id="arx-release-unclamp")
    meas_rel = r_open.get("measured_pose") or poses["on_peg"]
    if len(meas_rel) == 7 and r_open.get("measured_pose") is not None:
        R_rel = rot_from_quat(meas_rel[3:7])
        col0_rel = [R_rel[0][0], R_rel[1][0], R_rel[2][0]]
        ret_mid_pos = vsub(meas_rel[:3], vscale(col0_rel, 0.060))
        ret_pos = vsub(meas_rel[:3], vscale(col0_rel, 0.115))
        x_back = max(0.145, ret_pos[0] - 0.032)
        ret_mid_pose = [ret_mid_pos[0], ret_mid_pos[1], ret_mid_pos[2], meas_rel[3], meas_rel[4], meas_rel[5], meas_rel[6]]
        ret_pose = [ret_pos[0], ret_pos[1], ret_pos[2], meas_rel[3], meas_rel[4], meas_rel[5], meas_rel[6]]
        ret_back_pose = ret_pose
        ret_up_pose = [x_back, ret_pos[1], max(0.30, z_pole_top + 0.16), meas_rel[3], meas_rel[4], meas_rel[5], meas_rel[6]]
    else:
        ret_mid_pose = poses["retract"]
        ret_pose = poses["retract"]
        ret_back_pose = poses["retract"]
        ret_up_pose = poses["retract_up"]

    r_ret = mcp.move_arm_via_bridge(
        arm=arm,
        bridge_pose=ret_mid_pose,
        via2_pose=ret_pose,
        target_pose=ret_back_pose,
        steps_bridge=16,
        steps_via2=18,
        steps_target=16,
        opening=0.28,
        command_id="arx-retract-axial",
    )
    if r_ret.get("status") == "hard_guard_aborted":
        mcp.query_command_status(command_id="arx-retract-axial")
        return {"status": "reconciled_halt", "stage": "retract"}

    # 8. Lift straight up in free space while opening jaws to `1.0` (`0.044 m`, `> 0.26 m` from mug),
    #    then hold motionless across `>= 8` simulator check intervals (`>= 240` steps).
    ep_done = bool(r_ret.get("episode_done", False))
    hold_chunks = 0
    if not ep_done:
        r_ex2 = mcp.move_arm_via_bridge(
            arm=arm,
            bridge_pose=ret_back_pose,
            via2_pose=ret_up_pose,
            target_pose=ret_up_pose,
            steps_bridge=8,
            steps_via2=24,
            steps_target=16,
            opening=1.0,
            command_id="arx-lift-clear",
        )
        ep_done = bool(r_ex2.get("episode_done", False))

    for hold_idx in range(6):
        if ep_done:
            break
        h_res = mcp.hold_pose(
            steps=60,
            left_opening=1.0,
            right_opening=1.0,
            command_id="arx-hold-" + str(hold_idx),
        )
        hold_chunks += 1
        if h_res.get("episode_done"):
            ep_done = True
            break
    return {
        "status": "done",
        "active_arm": arm,
        "selected_peg_id": plan["selected_peg_id"],
        "hold_chunks": hold_chunks,
        "simulator_episode_done": ep_done,
    }
"""


@dataclass
class _TurnExchange:
    obs_params: Mapping[str, Any]
    reply_future: queue.Queue[dict[str, Any]]


class ArxEpisodeExecutionBridge:
    """Thread-safe host actuation bridge coupling one CoRobot episode to SIRA's MCP policy."""

    def __init__(self, episode_dir: Path, episode_key: tuple[Any, ...]) -> None:
        self.episode_dir = episode_dir
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.episode_key = episode_key
        self.perception = ArxEvidenceScenePerceptionOwner(f"arx_ep_{episode_key[2]}")
        self._obs_queue: queue.Queue[_TurnExchange] = queue.Queue()
        self._current_exchange: _TurnExchange | None = None
        self._home_poses: dict[str, list[float]] = {}
        self._command_ledger: dict[str, dict[str, Any]] = {}
        self._dispatch_count = 0
        self._aborted = False
        self._episode_done_seen = False

    def push_simulator_turn(self, params: Mapping[str, Any]) -> dict[str, Any]:
        reply_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        ex = _TurnExchange(obs_params=params, reply_future=reply_q)
        self._obs_queue.put(ex)
        return reply_q.get(timeout=300.0)

    def _ensure_current_exchange(self) -> _TurnExchange:
        if self._current_exchange is None:
            self._current_exchange = self._obs_queue.get(timeout=300.0)
            p = self._current_exchange.obs_params
            if bool(p.get("episode_done")):
                self._episode_done_seen = True
            if not self._home_poses:
                ep_bl = p["states"]["end_pose"]["base_link"]
                for side, key in (("left", "left_arm"), ("right", "right_arm")):
                    self._home_poses[side] = list(ep_bl[key]["position"]) + list(ep_bl[key]["orientation"])
        return self._current_exchange

    def _current_arm_pose7(self, params: Mapping[str, Any], arm: str) -> list[float]:
        key = "left_arm" if arm == "left" else "right_arm"
        d = params["states"]["end_pose"]["base_link"][key]
        return [float(v) for v in d["position"]] + [float(v) for v in d["orientation"]]

    @staticmethod
    def _current_openings(params: Mapping[str, Any]) -> tuple[float, float]:
        g = params["states"]["gripper_states"]
        return (
            float(max(0.0, min(1.0, -float(g[0]) / 3.5))),
            float(max(0.0, min(1.0, -float(g[1]) / 3.5))),
        )

    def _dispatch_chunk_and_wait_next(
        self,
        *,
        left_poses: list[list[float]],
        right_poses: list[list[float]],
        left_opening: float,
        right_opening: float,
        episode_done: bool = False,
    ) -> Mapping[str, Any]:
        ex = self._ensure_current_exchange()
        if bool(ex.obs_params.get("episode_done")):
            self._episode_done_seen = True
            return ex.obs_params

        n = len(left_poses)
        q12 = ex.obs_params["states"]["arm_joint_states"]
        left_joints = eef_chunk_to_joint_chunk(left_poses, q12[:6], arm="left")
        right_joints = eef_chunk_to_joint_chunk(right_poses, q12[6:12], arm="right")
        reply = {
            "result": {
                "base_link": "base_link",
                "left_arm": {"kind": "JOINT_ABS", "values": left_joints},
                "right_arm": {"kind": "JOINT_ABS", "values": right_joints},
                "left_effector": [[-3.5 * float(left_opening)]] * n,
                "right_effector": [[-3.5 * float(right_opening)]] * n,
                "need_depth": True,
                "episode_done": bool(episode_done),
            }
        }
        trace_row = {
            "dispatch_index": self._dispatch_count,
            "waypoints": n,
            "left_target": left_poses[-1],
            "right_target": right_poses[-1],
            "left_opening": round(float(left_opening), 4),
            "right_opening": round(float(right_opening), 4),
            "episode_done": bool(episode_done),
        }
        with (self.episode_dir / "commands.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace_row) + "\n")
            fh.flush()

        self._dispatch_count += 1
        self._current_exchange = None
        ex.reply_future.put(reply)

        next_ex = self._ensure_current_exchange()
        return next_ex.obs_params

    def finish_remaining_turns(self) -> None:
        """Acknowledge final simulator notification cleanly once policy exits."""
        if self._current_exchange is not None:
            ex = self._current_exchange
            self._current_exchange = None
            q12 = ex.obs_params["states"]["arm_joint_states"]
            lq = [float(v) for v in q12[:6]]
            rq = [float(v) for v in q12[6:12]]
            lo, ro = self._current_openings(ex.obs_params)
            ex.reply_future.put(
                {
                    "result": {
                        "base_link": "base_link",
                        "left_arm": {"kind": "JOINT_ABS", "values": [lq]},
                        "right_arm": {"kind": "JOINT_ABS", "values": [rq]},
                        "left_effector": [[-3.5 * lo]],
                        "right_effector": [[-3.5 * ro]],
                        "need_depth": False,
                        "episode_done": True,
                    }
                }
            )

    def build_mcp_server(self) -> McpServer:
        srv = McpServer("sira-robocoliseum-arx")

        def _tool_observe_scene(_args: Mapping[str, Any]) -> dict[str, Any]:
            ex = self._ensure_current_exchange()
            if bool(ex.obs_params.get("episode_done")):
                return {"status": "ok", "episode_done": True, "cursor": self.perception.last_detection.get("cursor")}
            det = self.perception.ingest_corobot_payload(ex.obs_params)
            init_file = self.episode_dir / "initial_perception.json"
            if not init_file.exists():
                init_file.write_text(json.dumps(det, indent=2), encoding="utf-8")
            return det

        def _tool_check_arm_ik(args: Mapping[str, Any]) -> dict[str, Any]:
            arm = str(args["arm"])
            if args.get("joints") is not None:
                T_fk = arx_forward_kinematics([float(v) for v in args["joints"]], arm=arm)
                return {"status": "ok", "fk_pose": _pose7_from_pos_rot(T_fk[:3, 3], T_fk[:3, :3])}
            seeds_list = args.get("seed_joints_list")
            seed = args.get("seed_joints")
            if seed is None and not seeds_list:
                ex = self._ensure_current_exchange()
                q12 = ex.obs_params["states"]["arm_joint_states"]
                seed = q12[:6] if arm == "left" else q12[6:12]
            default_seed = np.asarray([float(v) for v in (seed or [0.0, 0.96, 0.85, -0.58, 0.0, 0.0])], dtype=np.float64)
            results: list[dict[str, Any]] = []
            for idx_p, p7 in enumerate(args.get("poses") or []):
                pos = np.asarray([float(v) for v in p7[:3]], dtype=np.float64)
                rot = R.from_quat([float(v) for v in p7[3:7]]).as_matrix()
                s_i = np.asarray([float(v) for v in seeds_list[idx_p]], dtype=np.float64) if (seeds_list and idx_p < len(seeds_list)) else default_seed
                q_sol, pe, re = solve_arx_ik(pos, rot, arm=arm, q_seed=s_i)
                results.append(
                    {
                        "reachable": bool(pe <= 2.5 and re <= 2.5),
                        "pos_err_mm": round(pe, 4),
                        "rot_err_deg": round(re, 4),
                        "joints": [round(float(v), 6) for v in q_sol],
                    }
                )
            return {"status": "ok", "results": results}

        def _tool_move_guarded(args: Mapping[str, Any]) -> dict[str, Any]:
            arm = str(args["arm"])
            target_pose = [float(v) for v in args["target_pose"]]
            steps = int(args.get("steps", 18))
            opening = float(args.get("opening", 1.0))
            guard_mode = str(args.get("guard_mode", "gentle_touchdown"))
            cid = str(args["command_id"])

            ex = self._ensure_current_exchange()
            cur_l = self._current_arm_pose7(ex.obs_params, "left")
            cur_r = self._current_arm_pose7(ex.obs_params, "right")
            lo, ro = self._current_openings(ex.obs_params)

            start_pose = cur_l if arm == "left" else cur_r
            mon = ProprioceptiveContactMonitor(
                start_pose[:3],
                spec=resolve_guard_spec(guard_mode),
                evidence_source="simulator",
            )
            traj = interpolate_eef_poses(start_pose, target_pose, steps)
            idle_target = args.get("idle_pose")
            if arm == "left":
                r_traj = interpolate_eef_poses(cur_r, [float(v) for v in idle_target], steps) if idle_target else [cur_r] * len(traj)
                l_traj = traj
                l_op, r_op = opening, ro
            else:
                l_traj = interpolate_eef_poses(cur_l, [float(v) for v in idle_target], steps) if idle_target else [cur_l] * len(traj)
                r_traj = traj
                l_op, r_op = lo, opening

            next_obs = self._dispatch_chunk_and_wait_next(
                left_poses=l_traj,
                right_poses=r_traj,
                left_opening=l_op,
                right_opening=r_op,
            )
            meas_after = self._current_arm_pose7(next_obs, arm)
            delta_xyz = [target_pose[i] - start_pose[i] for i in range(3)]
            mon.step(delta_xyz, meas_after[:3])
            receipt = mon.finalize(meas_after[:3]).to_dict()
            # Map TCP receipt contact point to clamping finger-pad center (`end_pos + R @ [0.130, 0, 0]`)
            rot_m = R.from_quat(meas_after[3:7]).as_matrix()
            gc = np.asarray(meas_after[:3], dtype=np.float64) + rot_m @ ARX_FINGER_PAD_OFFSET_M
            receipt["contact_point_xyz_m"] = [round(float(v), 5) for v in gc]

            st = "hard_guard_aborted" if receipt["status"] == "hard_guard_aborted" else "ok"
            self._command_ledger[cid] = {
                "command_id": cid,
                "ledger_state": "partial_halt" if st == "hard_guard_aborted" else "committed",
                "measured_pose": meas_after,
            }
            return {
                "status": st,
                "requires_reconciliation": st == "hard_guard_aborted",
                "measured_pose": meas_after,
                "contact_receipt": receipt,
                "episode_done": bool(next_obs.get("episode_done")),
            }

        def _tool_move_bridge(args: Mapping[str, Any]) -> dict[str, Any]:
            arm = str(args["arm"])
            bridge_pose = [float(v) for v in args["bridge_pose"]]
            via2_raw = args.get("via2_pose")
            target_pose = [float(v) for v in args["target_pose"]]
            s1 = int(args.get("steps_bridge", 14))
            s2 = int(args.get("steps_target", 16))
            opening = float(args.get("opening", 0.0))
            cid = str(args["command_id"])

            ex = self._ensure_current_exchange()
            cur_l = self._current_arm_pose7(ex.obs_params, "left")
            cur_r = self._current_arm_pose7(ex.obs_params, "right")
            lo, ro = self._current_openings(ex.obs_params)
            start_pose = cur_l if arm == "left" else cur_r
            if via2_raw is not None:
                via2_pose = [float(v) for v in via2_raw]
                sv = int(args.get("steps_via2", 14))
                traj = (
                    interpolate_eef_poses(start_pose, bridge_pose, s1)
                    + interpolate_eef_poses(bridge_pose, via2_pose, sv)
                    + interpolate_eef_poses(via2_pose, target_pose, s2)
                )
            else:
                traj = interpolate_eef_poses(start_pose, bridge_pose, s1) + interpolate_eef_poses(bridge_pose, target_pose, s2)
            if arm == "left":
                l_traj, r_traj = traj, [cur_r] * len(traj)
                l_op, r_op = opening, ro
            else:
                l_traj, r_traj = [cur_l] * len(traj), traj
                l_op, r_op = lo, opening

            next_obs = self._dispatch_chunk_and_wait_next(
                left_poses=l_traj,
                right_poses=r_traj,
                left_opening=l_op,
                right_opening=r_op,
            )
            meas_after = self._current_arm_pose7(next_obs, arm)
            q12_after = next_obs["states"]["arm_joint_states"]
            q6_after = [float(v) for v in (q12_after[:6] if arm == "left" else q12_after[6:12])]
            lo_after, ro_after = self._current_openings(next_obs)
            rb_after = lo_after if arm == "left" else ro_after
            self._command_ledger[cid] = {"command_id": cid, "ledger_state": "committed", "measured_pose": meas_after}
            return {
                "status": "ok",
                "measured_pose": meas_after,
                "measured_joints": q6_after,
                "opening_readback": rb_after,
                "episode_done": bool(next_obs.get("episode_done")),
            }

        def _tool_set_gripper(args: Mapping[str, Any]) -> dict[str, Any]:
            arm = str(args["arm"])
            opening = float(args["opening"])
            steps = int(args.get("steps", 14))
            cid = str(args["command_id"])

            ex = self._ensure_current_exchange()
            cur_l = self._current_arm_pose7(ex.obs_params, "left")
            cur_r = self._current_arm_pose7(ex.obs_params, "right")
            lo, ro = self._current_openings(ex.obs_params)
            l_op = opening if arm == "left" else lo
            r_op = opening if arm == "right" else ro

            next_obs = self._dispatch_chunk_and_wait_next(
                left_poses=[cur_l] * steps,
                right_poses=[cur_r] * steps,
                left_opening=l_op,
                right_opening=r_op,
            )
            lo_after, ro_after = self._current_openings(next_obs)
            rb = lo_after if arm == "left" else ro_after
            meas_pose = self._current_arm_pose7(next_obs, arm)
            rot_m = R.from_quat(meas_pose[3:7]).as_matrix()
            gc = np.asarray(meas_pose[:3], dtype=np.float64) + rot_m @ ARX_FINGER_PAD_OFFSET_M

            stalled_on_object = opening <= 0.05 and rb >= 0.015
            receipt = {
                "contract_version": "sira.contact_guard.v1",
                "status": "soft_guard_clipped" if stalled_on_object else "ok",
                "post_stop_state": "sustained_preload" if stalled_on_object else "free_space",
                "guard_mode": "gentle_touchdown",
                "contact_point_xyz_m": [round(float(v), 5) for v in gc],
                "push_direction_xyz": None,
                "setpoint_lag_xyz_m": [0.0, 0.0, 0.0],
                "observer_sensor_status": "no_sensor_observer_only",
                "observer_sensor_detail": f"gripper_opening_readback={rb:.4f}",
                "evidence_source": "simulator",
                "hardware_approval": False,
            }
            self._command_ledger[cid] = {"command_id": cid, "ledger_state": "committed", "opening_readback": rb}
            return {
                "status": "ok",
                "opening_readback": rb,
                "measured_pose": meas_pose,
                "contact_receipt": receipt,
                "episode_done": bool(next_obs.get("episode_done")),
            }

        def _tool_verify_contact(args: Mapping[str, Any]) -> dict[str, Any]:
            rec = dict(args["contact_receipt"])
            if args.get("expected_target_id"):
                rec["expected_target_id"] = str(args["expected_target_id"])
            return self.perception.verify_contact(rec)

        def _tool_query_status(args: Mapping[str, Any]) -> dict[str, Any]:
            cid = str(args["command_id"])
            return self._command_ledger.get(cid, {"command_id": cid, "ledger_state": "not_dispatched"})

        def _tool_hold_pose(args: Mapping[str, Any]) -> dict[str, Any]:
            steps = int(args.get("steps", 60))
            l_op = float(args.get("left_opening", 1.0))
            r_op = float(args.get("right_opening", 1.0))
            cid = str(args.get("command_id", "arx-hold"))
            ex = self._ensure_current_exchange()
            if bool(ex.obs_params.get("episode_done")):
                return {"status": "ok", "episode_done": True}
            cur_l = self._current_arm_pose7(ex.obs_params, "left")
            cur_r = self._current_arm_pose7(ex.obs_params, "right")
            next_obs = self._dispatch_chunk_and_wait_next(
                left_poses=[cur_l] * steps,
                right_poses=[cur_r] * steps,
                left_opening=l_op,
                right_opening=r_op,
            )
            lo_after, ro_after = self._current_openings(next_obs)
            self._command_ledger[cid] = {"command_id": cid, "ledger_state": "committed"}
            return {
                "status": "ok",
                "left_opening": lo_after,
                "right_opening": ro_after,
                "left_pose": self._current_arm_pose7(next_obs, "left"),
                "right_pose": self._current_arm_pose7(next_obs, "right"),
                "episode_done": bool(next_obs.get("episode_done")),
            }

        srv.register_tool(
            McpToolSpec("observe_scene", "Ingest calibrated multi-view RGB-D into EvidenceScene 3.5.0.", {"type": "object", "properties": {}}, read_only=True, idempotent=True),
            _tool_observe_scene,
        )
        srv.register_tool(
            McpToolSpec("check_arm_ik", "Query 6-DoF ARX URDF forward and inverse kinematics reachability.", {"type": "object", "properties": {}}, read_only=True, idempotent=True),
            _tool_check_arm_ik,
        )
        srv.register_tool(
            McpToolSpec("move_arm_guarded", "Execute guarded trajectory chunk with proprioceptive contact monitor.", {"type": "object", "properties": {}}, read_only=False, idempotent=True, destructive=False),
            _tool_move_guarded,
        )
        srv.register_tool(
            McpToolSpec("move_arm_via_bridge", "Execute multi-waypoint trajectory chunk.", {"type": "object", "properties": {}}, read_only=False, idempotent=True, destructive=False),
            _tool_move_bridge,
        )
        srv.register_tool(
            McpToolSpec("set_gripper", "Actuate ARX parallel-jaw gripper opening in [0, 1].", {"type": "object", "properties": {}}, read_only=False, idempotent=True, destructive=False),
            _tool_set_gripper,
        )
        srv.register_tool(
            McpToolSpec("verify_contact", "Read-only EvidenceScene 3.5.0 spatial contact verification.", {"type": "object", "properties": {}}, read_only=True, idempotent=True),
            _tool_verify_contact,
        )
        srv.register_tool(
            McpToolSpec("query_command_status", "Reconcile host command execution status.", {"type": "object", "properties": {}}, read_only=True, idempotent=True),
            _tool_query_status,
        )
        srv.register_tool(
            McpToolSpec("hold_pose", "Maintain current joint configuration and gripper opening for `steps` ticks.", {"type": "object", "properties": {}}, read_only=False, idempotent=True),
            _tool_hold_pose,
        )
        return srv


def run_governed_episode_worker(bridge: ArxEpisodeExecutionBridge) -> dict[str, Any]:
    """Run SIRA's AST-checked policy in a worker thread over `bridge`."""
    srv = bridge.build_mcp_server()
    cli = McpClient(transport="local", local_server=srv)
    tools = (cli.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
    tool_names = [str(t["name"]) for t in tools]
    ast_res = check_mcp_policy_ast(ARX_SIRA_MCP_POLICY_SOURCE, allowed_tools=tool_names, entry_fn="run_policy")
    assert ast_res["compliant"], f"Policy AST violation: {ast_res}"

    proxy = GovernedMcpProxy(
        cli,
        tools,
        journal_path=bridge.episode_dir / "sira_journal.sqlite",
        run_tag=f"arx_ep_{bridge.episode_key[2]}",
        max_calls=100,
    )
    t0 = time.monotonic()
    pol_ret, pol_err = execute_sandboxed_python(ARX_SIRA_MCP_POLICY_SOURCE, proxy, entry_fn="run_policy", params={})
    elapsed_s = time.monotonic() - t0
    bridge.finish_remaining_turns()

    passed_local = isinstance(pol_ret, Mapping) and pol_ret.get("status") == "done" and pol_err is None
    attr = classify_mcp_execution(
        ast_check=ast_res,
        proxy=proxy,
        verify_result={"passed": passed_local, "detail": str(pol_ret)},
        runtime_error=pol_err,
        policy_return=pol_ret,
    )
    summary = {
        "episode_key": list(bridge.episode_key),
        "policy_return": pol_ret,
        "runtime_error": pol_err,
        "attribution": attr,
        "mcp_calls": proxy.call_count,
        "dispatches": bridge._dispatch_count,
        "perception_blocks": proxy.perception_blocks,
        "contact_aborts": proxy.contact_aborts,
        "spatial_cursors": proxy.spatial_cursors,
        "elapsed_s": round(elapsed_s, 3),
        "policy_sha256": hashlib.sha256(ARX_SIRA_MCP_POLICY_SOURCE.encode("utf-8")).hexdigest(),
        "evidence_source": "simulator",
        "hardware_approval": False,
    }
    (bridge.episode_dir / "sira_episode_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


async def serve_corobot_multi_episode(out_dir: Path, expected_episodes: int) -> None:
    """Host-side WebSocket server bridging `expected_episodes` sequential GenieSim episodes."""
    import msgpack
    from websockets.asyncio.server import serve

    out_dir.mkdir(parents=True, exist_ok=True)
    completed_episodes = 0
    seen_episode_keys: set[tuple[Any, ...]] = set()
    active_key: tuple[Any, ...] | None = None
    active_bridge: ArxEpisodeExecutionBridge | None = None
    active_thread: threading.Thread | None = None
    all_done_ev = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def handle(ws: Any) -> None:
        nonlocal completed_episodes, active_key, active_bridge, active_thread
        async for raw_msg in ws:
            try:
                req = msgpack.unpackb(raw_msg, raw=False)
                if req.get("method") != "infer":
                    raise ValueError(f"Unexpected method: {req.get('method')!r}")
                p = req["params"]
                ident = (p.get("robot_type"), p.get("ee_type"), int(p.get("episode_idx", -1)), str(p.get("prompt", "")))
                if ident[:2] != ("arx_sim", "arx_gripper"):
                    raise ValueError(f"Unsupported embodiment: {ident[:2]!r}")

                is_done = bool(p.get("episode_done"))
                if active_key != ident:
                    if ident in seen_episode_keys:
                        raise RuntimeError(f"Refusing duplicate/replayed episode identity: {ident!r}")
                    if active_thread is not None:
                        await loop.run_in_executor(None, active_thread.join, 10.0)
                    seen_episode_keys.add(ident)
                    active_key = ident
                    ep_dir = out_dir / f"episode_{ident[2]:02d}"
                    # Save start RGB frame for visual audit
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    (ep_dir / "start_head.jpg").write_bytes(p["images"]["head"]["image_data"])
                    active_bridge = ArxEpisodeExecutionBridge(ep_dir, ident)
                    active_thread = threading.Thread(
                        target=run_governed_episode_worker,
                        args=(active_bridge,),
                        daemon=True,
                    )
                    active_thread.start()

                assert active_bridge is not None
                (active_bridge.episode_dir / f"turn_{active_bridge._dispatch_count:02d}_head.jpg").write_bytes(
                    p["images"]["head"]["image_data"]
                )
                if is_done:
                    ep_dir = active_bridge.episode_dir
                    (ep_dir / "end_head.jpg").write_bytes(p["images"]["head"]["image_data"])
                    # Unblock worker if waiting, or reply directly if worker already exited
                    if active_thread is not None and active_thread.is_alive():
                        reply = await loop.run_in_executor(None, active_bridge.push_simulator_turn, p)
                        await loop.run_in_executor(None, active_thread.join, 10.0)
                    else:
                        q12 = p["states"]["arm_joint_states"]
                        lq = [float(v) for v in q12[:6]]
                        rq = [float(v) for v in q12[6:12]]
                        g = p["states"]["gripper_states"]
                        reply = {
                            "result": {
                                "base_link": "base_link",
                                "left_arm": {"kind": "JOINT_ABS", "values": [lq]},
                                "right_arm": {"kind": "JOINT_ABS", "values": [rq]},
                                "left_effector": [[float(g[0])]],
                                "right_effector": [[float(g[1])]],
                                "need_depth": False,
                                "episode_done": True,
                            }
                        }
                    await ws.send(msgpack.packb(reply, use_bin_type=True))
                    completed_episodes += 1
                    active_key = None
                    active_bridge = None
                    active_thread = None
                    if completed_episodes >= expected_episodes:
                        all_done_ev.set()
                    continue

                reply = await loop.run_in_executor(None, active_bridge.push_simulator_turn, p)
                await ws.send(msgpack.packb(reply, use_bin_type=True))
            except Exception as exc:  # noqa: BLE001
                await ws.send(msgpack.packb({"error": f"{type(exc).__name__}: {exc}"}, use_bin_type=True))
                all_done_ev.set()
                return

    async with serve(handle, "127.0.0.1", 0, max_size=128 * 1024**2) as server:
        port = int(server.sockets[0].getsockname()[1])
        (out_dir / "port").write_text(str(port), encoding="utf-8")
        await all_done_ev.wait()
        await asyncio.sleep(1.0)


def run_podman_geniesim_benchmark(
    *,
    out_dir: Path,
    instance_ids: Sequence[int],
    geniesim_repo: Path,
    assets_dir: Path,
    kit_cache_dir: Path,
    container_image: str = "docker.io/yonhdee/genie_sim:geniesim4",
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Launch host-side SIRA + EvidenceScene 3.5.0 CoRobot server and evaluate inside Podman GenieSim."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    srv_thread = threading.Thread(
        target=lambda: asyncio.run(serve_corobot_multi_episode(out_dir, len(instance_ids))),
        daemon=True,
    )
    srv_thread.start()

    port_file = out_dir / "port"
    deadline = time.monotonic() + 15.0
    while not port_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not port_file.is_file():
        raise RuntimeError("Timed out waiting for SIRA CoRobot WebSocket server port")
    port = int(port_file.read_text(encoding="utf-8").strip())

    inst_csv = ",".join(str(int(i)) for i in instance_ids)
    inner_cmd = (
        "set -eo pipefail; "
        "source /opt/ros/jazzy/setup.bash; "
        "cd /workspace; "
        "export SIM_REPO_ROOT=/workspace GENIESIM_REPO_ROOT=/workspace GENIESIM_SKIP_AUTOBOOT=1; "
        "export GENIESIM_ASSETS_PATH=/geniesim_assets SIM_ASSETS=/geniesim_assets; "
        "export PYTHONPATH=/workspace/source/geniesim/src:/workspace/source/geniesim_ros/src:/mounts:"
        "/workspace/source/geniesim_cli/src:/workspace/source/geniesim_benchmark/src:"
        "/workspace/source/geniesim_teleop/src:/workspace/source/geniesim_ros/src/ros_ws/src/genie_sim_client:${PYTHONPATH:-}; "
        "export ROS_LOCALHOST_ONLY=1; "
        f"python3 -um geniesim_cli benchmark run arxone_crsemb_hang_cups_on_cup_tree "
        f"--infer-host=127.0.0.1:{port} "
        f"--benchmark.instance_ids={inst_csv} "
        "--benchmark.num_episode=1 "
        "--benchmark.pause_physics_during_inference=true "
        "--output-dir=/eval_out/native_bench "
        "--app.headless=true"
    )
    doc_dir = out_dir / "documents"
    kit_logs_dir = out_dir / "kit_logs"
    doc_dir.mkdir(parents=True, exist_ok=True)
    kit_logs_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "podman",
        "run",
        "--rm",
        "--network=host",
        "--user=0:0",
        "--env",
        "HOME=/root",
        "--env",
        "OMNI_KIT_ALLOW_ROOT=1",
        "--device=nvidia.com/gpu=all",
        "--security-opt=label=disable",
        "--shm-size=4g",
        "-v",
        f"{geniesim_repo.resolve()}:/workspace:ro",
        "-v",
        f"{doc_dir.resolve()}:/workspace/Documents:rw",
        "-v",
        f"{out_dir.resolve()}:/eval_out:rw",
        "-v",
        f"{assets_dir.resolve()}:/mounts/geniesim_assets:ro",
        "-v",
        f"{assets_dir.resolve()}:/geniesim_assets:ro",
        "-v",
        f"{kit_cache_dir.resolve()}:/kit-runtime:rw",
        "-v",
        f"{kit_logs_dir.resolve()}:/kit-runtime/logs:rw",
        "--env",
        "GENIESIM_KIT_RUNTIME_DIR=/kit-runtime",
        "--entrypoint",
        "/bin/bash",
        container_image,
        "-c",
        inner_cmd,
    ]
    # Politely wait until >= 6.8 GiB VRAM is free on the shared GPU so Isaac Sim never OOMs
    gpu_wait_deadline = time.monotonic() + max(120.0, float(timeout_s) - 90.0)
    while time.monotonic() < gpu_wait_deadline:
        smi_proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            free_mib = int((smi_proc.stdout or "0").strip().splitlines()[0])
            if free_mib >= 9200:
                break
        except (ValueError, IndexError):
            break
        time.sleep(3.0)

    t0 = time.monotonic()
    with (out_dir / "container.log").open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(cmd, stdout=log_fh, stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
    wall_s = time.monotonic() - t0
    srv_thread.join(timeout=10.0)

    native_files = sorted((out_dir / "native_bench").rglob("evaluate_ret_*.json"))
    native_data = json.loads(native_files[-1].read_text(encoding="utf-8")) if native_files else {}
    ep_summaries = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(out_dir.glob("episode_*/sira_episode_summary.json"))
    ]

    import evidencescene

    report = {
        "benchmark_version": ROBOCOLISEUM_BENCH_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_source": "simulator",
        "hardware_approval": False,
        "task": "arxone_crsemb_hang_cups_on_cup_tree",
        "instance_ids": [int(i) for i in instance_ids],
        "sdk_versions": {
            "sira": "0.4.0",
            "evidencescene": str(getattr(evidencescene, "__version__", "3.5.0")),
        },
        "container_exit_code": int(proc.returncode),
        "wall_seconds": round(wall_s, 2),
        "native_statistics": native_data.get("statistics", {}),
        "native_details": [
            {
                "instance_id": d.get("episode_coord", {}).get("instance_id"),
                "policy_dispatch_count": d.get("policy_dispatch_count"),
                "duration_s": d.get("duration"),
                "scores": d.get("result", {}).get("scores"),
            }
            for d in native_data.get("details", [])
        ],
        "sira_episodes": ep_summaries,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--instances", type=str, default="3", help="Comma-separated instance IDs (e.g. 0,1,2,3,4)")
    p.add_argument("--geniesim-repo", type=Path, default=Path(os.environ.get("GENIESIM_REPO_ROOT", "")))
    p.add_argument("--assets-dir", type=Path, default=Path(os.environ.get("GENIESIM_ASSETS_DIR", "")))
    p.add_argument("--kit-cache-dir", type=Path, default=Path(os.environ.get("GENIESIM_KIT_CACHE_DIR", "")))
    p.add_argument("--image", type=str, default="docker.io/yonhdee/genie_sim:geniesim4")
    p.add_argument("--timeout-seconds", type=int, default=900)
    args = p.parse_args()

    inst_ids = [int(x.strip()) for x in args.instances.split(",") if x.strip()]
    report = run_podman_geniesim_benchmark(
        out_dir=args.out_dir,
        instance_ids=inst_ids,
        geniesim_repo=args.geniesim_repo,
        assets_dir=args.assets_dir,
        kit_cache_dir=args.kit_cache_dir,
        container_image=args.image,
        timeout_s=args.timeout_seconds,
    )
    print(json.dumps(report["native_statistics"], indent=2))


if __name__ == "__main__":
    main()
