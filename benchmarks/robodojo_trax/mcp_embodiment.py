"""Task-agnostic calibrated bimanual + RGB MCP embodiment for Dual ARX X5 (RoboDojo).

Exposes the RoboDojo Dual ARX X5 tabletop cell as a standard TRAX MCP JSON-RPC 2.0
server (`MCPServer`) so unmodified `TraxAgentEngine` (`src/trax/agent_engine.py`) can
discover tools, run active exploration probes, compile deterministic AST-sandboxed
policies (`def run_policy(mcp, params):`), journal intents in SQLite, and execute frozen
skills with zero task-specific scripts or simulator ground-truth leakage.

Producer & State Ownership (`docs/architecture.md` §4):
  1. Perception Owner (`CalibratedVisionOwner`): Owns camera intrinsics/extrinsics from
     `RoboDojo/env_cfg/camera/` + `X5A.urdf`, open-vocabulary 2D detections (`LocalDetector`),
     GrabCut foreground contours (with analytical 3D robot-link projection masked out),
     and planar homography projection onto `z = table_z_m + plane_z_offset_m`.
     Never reads `scene_layout.json`, `scene_query`, PhysX contact truth, meshes, or rewards.
  2. Policy & Governance (`TraxAgentEngine` + `GovernedMCPProxy`): Unmodified core engine.
  3. Host Actuation (`RoboDojoBimanualMCPHost`): Owns URDF `ArmFK`, Gram-Schmidt jaw IK,
     continuous `RobotSelfCollision` + inter-arm sphere clearance preflight (`limit_refusal`
     before dispatch), `chunk_step` execution, `check_ack` reconciliation, and episode commit.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

from trax.mcp_protocol import MCPResourceSpec, MCPServer, MCPToolSpec

from .eef_development import save_new
from .joint_prefix import check_ack, parked_at_rest, retain_gripper_timing
from .native_outcome import validated_outcome
from .object_registration import plane_projection, project

ARMS: tuple[str, str] = ("left", "right")
CAMERAS: tuple[str, str, str] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
USD_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
EVIDENCE_SOURCE = "simulator"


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
        return {
            "fingertip_xyz_m": [round(float(v), 4) for v in tip],
            "link6_xyz_m": [round(float(v), 4) for v in mat[:3, 3]],
            "in_jaw_yaw_rad": round(in_jaw_yaw, 4),
            "tilt_from_topdown_rad": round(tilt, 4),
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
        min_down = math.cos(max(0.05, min(1.35, float(max_tilt_rad))))

        best_diag: dict[str, Any] = {"reason": "ik_did_not_converge"}
        best_pos_err = float("inf")
        first_collision_reason = ""

        def _solve_from_seed(
            seed_vec: np.ndarray, ref_vec: np.ndarray, topdown_weight: float
        ) -> tuple[np.ndarray, bool, dict[str, Any]]:
            nonlocal best_pos_err, best_diag

            def residual(v: np.ndarray) -> np.ndarray:
                m = root_mat @ self.fk.matrix(v)
                R = m[:3, :3]
                p = m[:3, 3] + R @ self.anchor_link6
                d = R[:, 0]
                y_xy = R[:2, 1]
                y_xy_unit = y_xy / max(float(np.linalg.norm(y_xy)), 1e-6)
                down_pen = max(0.0, float(d[2]) + min_down)
                return np.r_[
                    (p - target) * 25.0,
                    (y_xy_unit - jaw_xy) * 3.0,
                    down_pen * 12.0,
                    (float(d[2]) + 1.0) * topdown_weight,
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
            ik_ok = pos_err <= 0.0035 and jaw_err <= 0.10 and tilt <= max_tilt_rad + 0.04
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
                cost = float(np.linalg.norm(sol - q_seed_clipped)) if q_seed_clipped is not None else float(diag["tilt_rad"])
                valid_candidates.append((cost, sol, diag))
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
        transit_z: float | None = None,
        max_joint_step_rad: float = 0.090,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        if arm not in ARMS:
            return None, {"violated_limit": f"invalid_arm: expected 'left' or 'right', got {arm!r}"}
        side = ARMS.index(arm)
        peer_side = 1 - side
        peer_arm = ARMS[peer_side]

        state = np.asarray(obs["states"], dtype=float)
        q_start = state[7 * side : 7 * side + 6].copy()
        q_peer = state[7 * peer_side : 7 * peer_side + 6].copy()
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

        def _knots_to_samples(
            knots: list[np.ndarray], seg_dist_m: float = 0.0, seg_dz_m: float = 0.0
        ) -> list[np.ndarray]:
            if len(knots) < 2:
                return [knots[0].copy()] if knots else []
            seg_dqs = [max(1e-5, float(np.max(np.abs(qb - qa)))) for qa, qb in zip(knots[:-1], knots[1:])]
            total_linf = float(sum(seg_dqs))
            if total_linf < 1e-4:
                return [knots[-1].copy(), knots[-1].copy()]
            # Single C2 minimum-jerk profile across the entire segment (eliminates intermediate knot stop-start jerk)
            if grip_now < 0.85:
                max_cart_step = 0.0070 if seg_dz_m > 0.04 else 0.0095
            else:
                max_cart_step = 0.0150
            total_steps = max(
                4,
                int(math.ceil(max(1.875 * total_linf / max_joint_step_rad, seg_dist_m / max_cart_step))),
            )
            cum = np.r_[0.0, np.cumsum(seg_dqs)]
            u_knots = cum / cum[-1]
            knots_arr = np.asarray(knots, dtype=float)
            out: list[np.ndarray] = []
            for s in range(1, total_steps + 1):
                tau = s / total_steps
                w = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
                idx = min(len(seg_dqs) - 1, max(0, int(np.searchsorted(u_knots, w, side="right")) - 1))
                denom = max(1e-8, float(u_knots[idx + 1] - u_knots[idx]))
                local_u = max(0.0, min(1.0, (w - float(u_knots[idx])) / denom))
                out.append(knots_arr[idx] + local_u * (knots_arr[idx + 1] - knots_arr[idx]))
            return out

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
                    qk, diag = self.solve_ik(
                        root_active,
                        pk,
                        yk,
                        q_seed=q_knots[-1],
                        max_tilt_rad=max_tilt_rad,
                        arm=arm,
                        peer_root_mat=root_peer,
                        q_peer=q_peer,
                    )
                    if qk is None:
                        return None, {"violated_limit": diag["reason"], "diagnostics": diag}
                    q_knots.append(qk)

                seg_dz = float(p_next[2] - p_prev[2])
                seg_samples = _knots_to_samples(q_knots, dist_m, seg_dz)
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
                        cand_seg = _knots_to_samples(cand_knots, dist_m, seg_dz)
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
                            cand_seg2 = _knots_to_samples(cand_knots2, dist_m, seg_dz)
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
            min_tz = max(float(tip_start[2]), float(tip_goal[2]), self.table_z_m + 0.16)
            tz_cands = [req_tz]
            cur_c = req_tz - 0.025
            while cur_c >= min_tz - 1e-6:
                tz_cands.append(cur_c)
                cur_c -= 0.025
            arm_path = None
            err_diag = {"violated_limit": "unreachable_ik"}
            for cand_tz in tz_cands:
                arm_path, err_diag = _try_build_arm_path(cand_tz)
                if arm_path is not None:
                    break
            if arm_path is None:
                return None, err_diag

        # Compose full 14-DoF action block preserving commanded gripper setpoints on BOTH arms
        full_actions = np.repeat(state[None, :], len(arm_path), axis=0).astype(np.float32)
        full_actions[:, 7 * side : 7 * side + 6] = arm_path.astype(np.float32)
        full_actions[:, 7 * side + 6] = grip_now
        full_actions[:, 7 * peer_side + 6] = grip_peer
        if abs(grip_target - grip_now) > 1e-3:
            ramp_steps = 10
            ramp = np.repeat(full_actions[-1:, :], ramp_steps, axis=0)
            for r in range(ramp_steps):
                ramp[r, 7 * side + 6] = grip_now + ((r + 1) / ramp_steps) * (grip_target - grip_now)
            hold = np.repeat(ramp[-1:, :], 8, axis=0)
            full_actions = np.vstack([full_actions, ramp, hold])
        else:
            # Append 6 endpoint settling frames so PD servos reach steady state (< 2-3 mm lag)
            settle = np.repeat(full_actions[-1:, :], 6, axis=0)
            full_actions = np.vstack([full_actions, settle])

        return full_actions, {
            "planned_frames": int(len(full_actions)),
            "target_telemetry": self.eef_telemetry(arm, arm_path[-1], root_active),
        }


class CalibratedVisionOwner:
    """Perception owner: calibrated RGB cameras + open-vocabulary detector + GrabCut planar contours."""

    def __init__(
        self,
        robodojo_root: Path,
        kinematics: BimanualKinematicsPlanner,
        *,
        detector: Callable[[Image.Image, Sequence[str], float], list[dict[str, Any]]] | None = None,
        detector_path: Path | None = None,
        clip_scorer: Callable[[Sequence[Image.Image], Sequence[str]], list[list[float]]] | None = None,
        clip_path: Path | None = None,
    ) -> None:
        self.robodojo_root = Path(robodojo_root)
        self.kinematics = kinematics
        self._detector = detector
        self._detector_path = Path(detector_path) if detector_path is not None else None
        self._clip_scorer = clip_scorer
        self._clip_path = Path(clip_path) if clip_path is not None else None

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

    @staticmethod
    def _build_intrinsic(spec: Mapping[str, Any]) -> np.ndarray:
        w, h = spec["resolution"]
        fx = float(w) * float(spec["focal_length"]) / float(spec["horizontal_aperture"])
        fy = float(h) * float(spec["focal_length"]) / float(spec["vertical_aperture"])
        return np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)

    def _ensure_detector(self) -> Callable[[Image.Image, Sequence[str], float], list[dict[str, Any]]]:
        if self._detector is not None:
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
            inputs = processor(
                images=[rgb] * len(clean),
                text=[f"{q}." for q in clean],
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
                target_sizes=[rgb.size[::-1]] * len(clean),
                threshold=float(threshold),
                text_threshold=min(0.25, float(threshold)),
            )
            out: list[dict[str, Any]] = []
            for q, r in zip(clean, res):
                for bx, sc in zip(r["boxes"], r["scores"]):
                    out.append({"label": q, "score": float(sc), "box": [float(v) for v in bx.tolist()]})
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

        objects: list[dict[str, Any]] = []
        kept_masks: list[np.ndarray] = []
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

            fg_mask, seg_method = self._segment_foreground(rgb, bx, robot_mask)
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
                    "major_axis_vec": [round(float(major_vec[0]), 4), round(float(major_vec[1]), 4)],
                    "end_width_pos_m": round(end_w_pos, 4),
                    "end_width_neg_m": round(end_w_neg, 4),
                    "pos_end_xy_m": [round(float(pos_end_xy[0]), 4), round(float(pos_end_xy[1]), 4)],
                    "neg_end_xy_m": [round(float(neg_end_xy[0]), 4), round(float(neg_end_xy[1]), 4)],
                    "segmentation_method": seg_method,
                }
            )

        objects.sort(key=lambda o: (-o["score"], o["center_xy_m"][0]))
        return {
            "status": "ok",
            "camera": camera,
            "evidence_kind": "planar_rgb_projection",
            "projected_plane_z_m": round(plane_z, 4),
            "count": len(objects),
            "objects": objects,
        }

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

    def dispatch_actions(self, actions: np.ndarray, *, request_prefix: str) -> dict[str, Any]:
        if self.finished or self.terminated or self.truncated:
            raise RuntimeError("Episode has already ended; further actuation is forbidden")
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 14 or len(arr) == 0:
            raise ValueError("Expected non-empty (N, 14) float32 action array")

        total_sent = 0
        state = np.asarray(self.obs["states"], dtype=np.float32)
        for offset in range(0, len(arr), 15):
            if self.terminated or self.truncated:
                break
            remaining_budget = int(self.meta["max_episode_steps"]) - self.tick
            if remaining_budget <= 0:
                self.truncated = True
                break
            window = arr[offset : offset + 50]
            count = min(15, len(arr) - offset, remaining_budget)
            indices = np.arange(count)
            if self._selector is not None and len(window) >= count:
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
                        "source_frames": [int(slot * 15 + int(ix)) for ix in indices[: len(sent)]],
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
            if self._selector is not None:
                self._selector.acknowledge(rows, state, self.tick)
            state = np.asarray(rows[-1]["obs"]["states"], dtype=np.float32)
            self.terminated = bool(rows[-1]["terminated"])
            self.truncated = bool(rows[-1]["truncated"])
            total_sent += len(rows)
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

        self.last_skill_tick = self.tick
        self.obs = dict(self._rpc("teacher_observation"))
        return {
            "executed_steps": total_sent,
            "step_id": self.tick,
            "terminated": self.terminated,
            "truncated": self.truncated,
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


class RoboDojoBimanualMCPHost:
    """Task-agnostic Dual ARX X5 + RGB MCP host driver for `TraxAgentEngine`."""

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
                        "left_arm": {"x": [-0.45, 0.11], "y": [-0.36, 0.22], "z": [0.76, 1.025]},
                        "right_arm": {"x": [-0.11, 0.45], "y": [-0.36, 0.22], "z": [0.76, 1.025]},
                        "shared_handoff_x": [-0.11, 0.11],
                    },
                },
                "arms": arms_out,
            }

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
            return self.vision.detect_objects(
                ep.obs,
                queries,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
                threshold=threshold,
            )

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

    def _dispatch_guarded(
        self,
        actions: np.ndarray,
        *,
        cmd_id: str,
        tool_name: str,
        meta: Mapping[str, Any],
        post_commanded_grippers: Mapping[str, float] | None = None,
        trim_fn: Callable[[RoboDojoEpisodeHandle], np.ndarray | None] | None = None,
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
        try:
            receipt = ep.dispatch_actions(actions, request_prefix=cmd_id)
            if (
                trim_fn is not None
                and not (ep.terminated or ep.truncated)
                and ep.tick + 8 < int(ep.meta["max_episode_steps"])
            ):
                trim_actions = trim_fn(ep)
                if trim_actions is not None and len(trim_actions) > 0:
                    trim_rec = ep.dispatch_actions(trim_actions, request_prefix=f"{cmd_id}-trim")
                    receipt = {
                        "executed_steps": int(receipt["executed_steps"]) + int(trim_rec["executed_steps"]),
                        "step_id": int(trim_rec["step_id"]),
                        "terminated": bool(trim_rec["terminated"]),
                        "truncated": bool(trim_rec["truncated"]),
                    }
        except Exception as exc:
            self._command_ledger[cmd_id].update(
                status="unknown",
                error=f"{type(exc).__name__}: {exc}",
                observed_tick=ep.tick,
            )
            self._unreconciled_command_id = cmd_id
            return {
                "status": "unknown",
                "receipt": "unknown",
                "command_id": cmd_id,
                "detail": f"Execution receipt could not be reconciled ({type(exc).__name__}: {exc}). Call query_command_status.",
            }

        if post_commanded_grippers:
            for k, v in post_commanded_grippers.items():
                ep.commanded_gripper[k] = float(v)

        self._command_ledger[cmd_id].update(
            status="committed",
            end_tick=receipt["step_id"],
            executed_steps=receipt["executed_steps"],
            terminated=receipt["terminated"],
            truncated=receipt["truncated"],
        )
        rob = self.get_robot_state()
        return {
            "status": "ok",
            "receipt": "committed",
            "command_id": cmd_id,
            "executed_steps": receipt["executed_steps"],
            "step_id": receipt["step_id"],
            "remaining_steps": rob["remaining_steps"],
            "episode_finished": rob["episode_finished"],
            "arms": rob["arms"],
        }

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
        transit_z: float | None = None,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished"}
            actions, diag = self.kinematics.plan_arm_trajectory(
                arm=arm,
                obs=ep.obs,
                target_xyz=[x, y, z],
                in_jaw_yaw_rad=in_jaw_yaw_rad,
                max_tilt_rad=max_tilt_rad,
                gripper=gripper,
                commanded_grippers=ep.commanded_gripper,
                transit_z=transit_z,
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
                meta={"arm": arm, "target_xyz": [x, y, z], "in_jaw_yaw_rad": in_jaw_yaw_rad, "transit_z": transit_z},
                post_commanded_grippers={arm: float(gripper)} if gripper is not None else None,
                trim_fn=_integral_trim,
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
            cur_g = float(ep.commanded_gripper[arm])
            ramp_n = 10
            hold_n = max(2, min(25, int(hold_steps)))
            block = np.repeat(state[None, :], ramp_n + hold_n, axis=0)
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
                open_blk = np.repeat(state[None, :], 8, axis=0)
                for i in range(8):
                    a = (i + 1) / 8.0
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
                n_s = max(4, int(math.ceil(1.875 * dq_step / 0.090)))
                blk = np.repeat(src_vec[None, :], n_s, axis=0)
                for s_i in range(n_s):
                    u = (s_i + 1) / n_s
                    w = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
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
                self._command_ledger[cid].update(status="unknown", error=f"{type(exc).__name__}: {exc}")
                self._unreconciled_command_id = cid
                return {
                    "status": "unknown",
                    "receipt": "unknown",
                    "command_id": cid,
                    "detail": f"finish_episode outcome unknown ({type(exc).__name__}: {exc}). Call query_command_status.",
                }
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
            if self._unreconciled_command_id == cid or (rec is None and self._unreconciled_command_id is not None):
                self._unreconciled_command_id = None
            ep = self._episode
            if ep is not None and not ep.finished:
                try:
                    ep.obs = dict(ep._rpc("teacher_observation"))
                except Exception:
                    pass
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

    def register_mcp(self, server: MCPServer) -> None:
        server.register_tool(
            MCPToolSpec(
                name="get_robot_state",
                description=(
                    "Read calibrated Dual ARX X5 proprioceptive state (`left` and `right` arms), task `instruction`, "
                    "support surface `table_z_m`, fingertip pinch centers `fingertip_xyz_m`, `in_jaw_yaw_rad`, "
                    "measured encoder `finger_width_m` (~0.088m open, ~0.000m closed empty, >0.006m stalled on a grasped object), "
                    "and `remaining_steps`."
                ),
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
                initial_observation=True,
            ),
            lambda args: self.get_robot_state(),
        )
        server.register_tool(
            MCPToolSpec(
                name="detect_objects",
                description=(
                    "Open-vocabulary 2D object detection + GrabCut foreground contour projection onto horizontal plane "
                    "`z = table_z_m + plane_z_offset_m` (robot links & camera post analytically masked out). Prefer short "
                    "single-noun `queries` (e.g. `['box', 'object', 'item']` or specific nouns) rather than multi-word phrases. "
                    "Returns `center_xy_m`, `bbox_xy_m`, `extent_major_m`, `extent_minor_m`, `major_axis_rad`, `major_axis_vec`, "
                    "`pos_end_xy_m`, `neg_end_xy_m`, and `end_width_pos_m` / `end_width_neg_m`."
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
            MCPToolSpec(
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
            MCPToolSpec(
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
            MCPToolSpec(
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
                        "transit_z": {
                            "type": "number",
                            "description": "Optional safe clearance Z (meters) for up -> horizontal -> down transfer.",
                        },
                        "command_id": {"type": "string"},
                    },
                },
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
                transit_z=float(args["transit_z"]) if args.get("transit_z") is not None else None,
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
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
                },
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
            MCPToolSpec(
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
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.go_home(
                transit_z=float(args.get("transit_z", 0.92)),
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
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
            MCPToolSpec(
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

        if not self._published_panel_mode:
            server.register_tool(
                MCPToolSpec(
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
                MCPToolSpec(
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
                MCPResourceSpec(
                    uri=f"trax://cameras/{cam_name}",
                    name=f"Camera: {cam_name}",
                    description=f"Live RGB camera frame from robodojo_dual_arx_x5 ({cam_name}).",
                    mime_type="image/jpeg",
                ),
                _make_cam_reader(cam_name),
            )

        server.register_resource(
            MCPResourceSpec(
                uri="trax://robodojo/calibration",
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

    def create_mcp_server(self) -> MCPServer:
        server = MCPServer(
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
            cmd[6:6] = ["--eval-manifest", str(eval_manifest), "--case-file", str(case_file)]
        proc = subprocess.Popen(
            cmd,
            cwd=dojo_root,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 240.0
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


def serve_http_mcp(host_driver: RoboDojoBimanualMCPHost, *, bind_host: str = "127.0.0.1", port: int = 18890) -> None:
    """Serve `RoboDojoBimanualMCPHost` over Streamable HTTP POST `/mcp` and GET `/healthz`."""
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-env", type=Path, required=True, help="Path to runtime_env.json")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory for episode traces & receipts")
    parser.add_argument("--task", default="pack_objects_into_box")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18890)
    args = parser.parse_args(argv)

    rt = json.loads(args.runtime_env.read_text(encoding="utf-8"))
    dojo_root = Path(rt["dojo"])
    dino_dir = Path(rt["dino_dir"])
    clip_dir = Path(rt.get("clip_dir") or (Path(rt["root"]) / "models" / "clip-vit-base-patch32"))
    kin = BimanualKinematicsPlanner(dojo_root)
    vis = CalibratedVisionOwner(dojo_root, kin, detector_path=dino_dir, clip_path=clip_dir if clip_dir.exists() else None)
    factory = make_subprocess_episode_factory(runtime_env_json=args.runtime_env, output_root=args.output_root)
    driver = RoboDojoBimanualMCPHost(
        robodojo_root=dojo_root,
        episode_factory=factory,
        vision=vis,
        kinematics=kin,
        default_task_id=args.task,
        default_seed=args.seed,
    )
    print(f"Serving TRAX RoboDojo Dual ARX X5 MCP on http://{args.host}:{args.port}/mcp", flush=True)
    serve_http_mcp(driver, bind_host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
