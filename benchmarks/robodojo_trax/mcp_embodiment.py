"""Task-agnostic calibrated bimanual + RGB MCP embodiment for Dual ARX X5 (RoboDojo).

Exposes the RoboDojo Dual ARX X5 tabletop cell as a standard TRAX MCP JSON-RPC 2.0
server (`MCPServer`) so unmodified `SiraAgentEngine` (`src/sira/agent_engine.py`) can
discover tools, run active exploration probes, compile deterministic AST-sandboxed
policies (`def run_policy(mcp, params):`), journal intents in SQLite, and execute frozen
skills with zero task-specific scripts or simulator ground-truth leakage.

Producer & State Ownership (`docs/architecture.md` §4 & `EvidenceScene v3.2`):
  1. Perception Owner (`CalibratedVisionOwner` + `evidencescene.spatial_state.SceneStore`):
     Owns camera intrinsics/extrinsics from `RoboDojo/env_cfg/camera/` + `X5A.urdf`,
     `SceneStore` cursor/epoch publication (`SceneCursor` + `observation_freshness`),
     open-vocabulary 2D detections (`LocalDetector`), GrabCut foreground contours (with
     analytical 3D robot-link projection masked out), calibrated plane-sweep multi-view
     stereo 3D region elevation (`measure_region_3d`), and tri-state occlusion-aware
     post-release assessment (`decision: "yes" | "no" | "unknown"` + `reobservation_hint`).
     Never reads `scene_layout.json`, `scene_query`, PhysX contact truth, meshes, or rewards.
  2. Policy & Governance (`SiraAgentEngine` + `GovernedMCPProxy`): Unmodified core engine.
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

from sira.manipulation_contract import (
    AntipodalGraspCandidate,
    Receptacle3DCalibration,
    compute_se2_rigid_placement,
    plan_linear_push_strokes,
    triangulate_two_rays_3d,
    wrap_angle_rad,
)
from sira.mcp_protocol import MCPResourceSpec, MCPServer, MCPToolSpec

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
        eff_max_tilt = max(float(max_tilt_rad), 1.35) if is_high_transit else float(max_tilt_rad)
        min_down = math.cos(max(0.05, min(1.42, eff_max_tilt)))

        best_diag: dict[str, Any] = {"reason": "ik_did_not_converge"}
        best_pos_err = float("inf")
        first_collision_reason = ""

        def _solve_from_seed(
            seed_vec: np.ndarray, ref_vec: np.ndarray, topdown_weight: float
        ) -> tuple[np.ndarray, bool, dict[str, Any]]:
            nonlocal best_pos_err, best_diag
            td_xy_weight = 0.22 if is_high_transit else max(1.25, float(topdown_weight) * 5.0)

            def residual(v: np.ndarray) -> np.ndarray:
                m = root_mat @ self.fk.matrix(v)
                R = m[:3, :3]
                p = m[:3, 3] + R @ self.anchor_link6
                d = R[:, 0]
                y_xy = R[:2, 1]
                y_xy_unit = y_xy / max(float(np.linalg.norm(y_xy)), 1e-6)
                down_pen = max(0.0, float(d[2]) + min_down)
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
            ik_ok = pos_err <= float(pos_tol_m) and jaw_err <= 0.10 and tilt <= eff_max_tilt + 0.04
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
        commanded_arm_q: Mapping[str, np.ndarray] | None = None,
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
                eff_joint_step = float(max_joint_step_rad)
            else:
                max_cart_step = 0.0220
                eff_joint_step = max(float(max_joint_step_rad), 0.145)
            total_steps = max(
                4,
                int(math.ceil(max(1.875 * total_linf / eff_joint_step, seg_dist_m / max_cart_step))),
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
                    is_goal_knot = is_final and (k == n_via)
                    qk, diag = self.solve_ik(
                        root_active,
                        pk,
                        yk,
                        q_seed=q_knots[-1],
                        max_tilt_rad=max_tilt_rad if is_goal_knot else max(float(max_tilt_rad), 1.38),
                        pos_tol_m=0.0035 if is_goal_knot else 0.012,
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
        dinov2_encoder: Callable[[Sequence[np.ndarray]], np.ndarray] | None = None,
        dinov2_path: Path | None = None,
    ) -> None:
        self.robodojo_root = Path(robodojo_root)
        self.kinematics = kinematics
        self._detector = detector
        self._detector_path = Path(detector_path) if detector_path is not None else None
        self._clip_scorer = clip_scorer
        self._clip_path = Path(clip_path) if clip_path is not None else None
        self._dinov2_encoder = dinov2_encoder
        self._dinov2_path = Path(dinov2_path) if dinov2_path is not None else None
        self._wm_contexts: dict[str, dict[str, Any]] = {}
        self._wm_seq = 0
        self._det_frame_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}
        self._seg_frame_cache: dict[tuple[str, int, int, int, int], tuple[np.ndarray, str]] = {}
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
                    "best_grasp_xy_m": best_g["xy_m"],
                    "best_grasp_width_m": best_g["width_m"],
                    "best_grasp_yaw_rad": best_g["in_jaw_yaw_rad"],
                    "grasp_offset_from_center_xy_m": grasp_offset_xy,
                    "affordance_spec_id": spec.spec_id if spec is not None else "",
                    "preferred_affordance": preferred_affordance,
                    "avoid_parts": avoid_parts,
                    "prior_consistency": prior_consistency,
                    "reachable_arms": best_g["reachable_arms"],
                    "grasp_candidates": grasp_cands[:3],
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

    def _ensure_dinov2_encoder(self) -> Callable[[Sequence[np.ndarray]], np.ndarray]:
        if self._dinov2_encoder is not None:
            return self._dinov2_encoder
        if self._dinov2_path is not None and self._dinov2_path.exists():
            import torch
            import torch.nn.functional as F
            from transformers import AutoModel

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

        # World patch coordinates: (M, Nz, 49, 3)
        t_mat = (z_grid[None, :] - oa[2]) / da_arr[:, 2:3]  # (M, Nz)
        centers_w = oa[None, None, :] + t_mat[:, :, None] * da_arr[:, None, :]  # (M, Nz, 3)
        pts_w = np.empty((m_cnt, nz, npatch, 3), dtype=np.float64)
        pts_w[..., 0] = centers_w[:, :, None, 0] + offs_xy[None, None, :, 0]
        pts_w[..., 1] = centers_w[:, :, None, 1] + offs_xy[None, None, :, 1]
        pts_w[..., 2] = centers_w[:, :, None, 2]
        flat_pts = pts_w.reshape(-1, 3)

        def _project_batch(pts3: np.ndarray, c2w: np.ndarray, K_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            w2c = USD_TO_CV @ np.linalg.inv(c2w)
            p_cv = (pts3 @ w2c[:3, :3].T) + w2c[:3, 3]
            z_cv = p_cv[:, 2]
            z_safe = np.where(z_cv > 0.02, z_cv, 1.0)
            u_p = (K_mat[0, 0] * p_cv[:, 0] / z_safe) + K_mat[0, 2]
            v_p = (K_mat[1, 1] * p_cv[:, 1] / z_safe) + K_mat[1, 2]
            return u_p.astype(np.float32), v_p.astype(np.float32), z_cv > 0.02

        ua_all, va_all, zok_a = _project_batch(flat_pts, pose_a, K_a)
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

        best_cam: str | None = None
        best_inliers: list[np.ndarray] = []

        for cam_b in sec_cams:
            rgb_b = np.asarray(obs[cam_b], dtype=np.uint8)
            hb, wb = rgb_b.shape[:2]
            pose_b, K_b = self.camera_calibration(cam_b, obs)
            rob_b = self.robot_exclusion_mask((hb, wb), obs, pose_b, K_b)

            ub_all, vb_all, zok_b = _project_batch(flat_pts, pose_b, K_b)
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
            patch_valid = in_b.reshape(m_cnt, nz, npatch).all(axis=2) & (std_a >= 4.2)

            samp_b = cv2.remap(
                rgb_b.astype(np.float32),
                ub_all.reshape(m_cnt * nz, npatch),
                vb_all.reshape(m_cnt * nz, npatch),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(m_cnt, nz, npatch * 3)
            zm_b = samp_b - samp_b.mean(axis=2, keepdims=True)
            norm_b = np.linalg.norm(zm_b, axis=2, keepdims=True)
            denom = np.maximum(1e-6, (norm_a * norm_b)[..., 0])
            zncc = np.sum(zm_a * zm_b, axis=2) / denom
            zncc = np.where(patch_valid, zncc, -1.0)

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

        if len(best_inliers) < 5 or best_cam is None:
            return {
                "status": "ok",
                "valid": False,
                "decision": "unknown",
                "inlier_count": len(best_inliers),
                "secondary_camera": best_cam,
                "reason": "insufficient_stereo_epipolar_inliers",
                "reobservation_hint": self._build_wrist_reobservation_hint(
                    obs, bbox_px, primary_camera=primary_camera, missing_evidence=["stereo_multiview_overlap"]
                ),
                "evidence_source": EVIDENCE_SOURCE,
                "authoritative_completion": False,
            }

        pts3d = np.asarray(best_inliers, dtype=float)
        rim_z = float(np.percentile(pts3d[:, 2], 85))
        med_z = float(np.median(pts3d[:, 2]))
        fg_mask, _ = self._segment_foreground(rgb_a, bbox_px, rob_a)
        ys_fg, xs_fg = np.nonzero(fg_mask)
        inv_h = np.linalg.inv(plane_projection(pose_a, K_a, rim_z))
        if len(xs_fg) >= 12:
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
            c_xy = np.median(pts3d[:, :2], axis=0)
            q_min = np.min(pts3d[:, :2], axis=0)
            q_max = np.max(pts3d[:, :2], axis=0)
            cal_yaw = 0.0
            cal_ext_maj = float(max(0.020, q_max[0] - q_min[0]))
            cal_ext_min = float(max(0.020, q_max[1] - q_min[1]))

        safe_rel_z = max(table_z + 0.035, rim_z + 0.025)
        return {
            "status": "ok",
            "valid": True,
            "decision": "yes",
            "inlier_count": len(best_inliers),
            "primary_camera": primary_camera,
            "secondary_camera": best_cam,
            "rim_z_m": round(rim_z, 4),
            "surface_median_z_m": round(med_z, 4),
            "height_above_table_m": round(max(0.0, rim_z - table_z), 4),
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
            intent=str(intent or "grasp"),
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

        vote = 0.0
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
                    if q_str in pos_lc:
                        vote += 2.2 * along * float(pt["score"])
                    elif q_str in neg_lc:
                        vote -= 2.2 * along * float(pt["score"])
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
                vote += sign_k * p_sum
        except Exception:
            pass

        sign = 1.0 if vote >= 0.0 else -1.0
        heading_rad = wrap_angle_rad(major_rad + (0.0 if sign > 0.0 else math.pi))
        front_xy = pos_end_xy if sign > 0.0 else neg_end_xy
        back_xy = neg_end_xy if sign > 0.0 else pos_end_xy
        conf = min(1.0, round(abs(vote) / 0.65, 4))
        return {
            "status": "ok",
            "authoritative_completion": False,
            "heading_rad": round(heading_rad, 4),
            "heading_vec": [round(math.cos(heading_rad), 4), round(math.sin(heading_rad), 4)],
            "major_axis_rad": round(major_rad, 4),
            "confidence": conf,
            "front_end_xy_m": [round(float(front_xy[0]), 4), round(float(front_xy[1]), 4)],
            "back_end_xy_m": [round(float(back_xy[0]), 4), round(float(back_xy[1]), 4)],
            "center_xy_m": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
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
    ) -> dict[str, Any]:
        """Close-range wrist-camera contour visual alignment + optional head/wrist stereo Z triangulation."""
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
        roi_r = 95
        bx = [max(4.0, u0 - roi_r), max(4.0, v0 - roi_r), min(w - 4.0, u0 + roi_r), min(h - 4.0, v0 + roi_r)]
        fg_mask, seg_method = self._segment_foreground(rgb, bx, robot_mask)
        fg_px = int(np.count_nonzero(fg_mask))
        roi_area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
        if seg_method == "bbox_projection_fallback" or fg_px < 50 or fg_px > 0.62 * roi_area:
            return {"refined": False, "reason": "no_isolated_wrist_foreground"}

        # Keep the connected component closest to projected nominal grasp pixel (u0, v0)
        n_c, lbls, stats, ctrs = cv2.connectedComponentsWithStats(fg_mask.astype(np.uint8))
        best_l = None
        best_d = 1e9
        for l_i in range(1, n_c):
            if stats[l_i, cv2.CC_STAT_AREA] < 40:
                continue
            d_px = math.hypot(float(ctrs[l_i][0]) - u0, float(ctrs[l_i][1]) - v0)
            if d_px < best_d and d_px <= 72.0:
                best_d = d_px
                best_l = l_i
        if best_l is None:
            return {"refined": False, "reason": "no_component_near_nominal"}

        comp_mask = lbls == best_l
        ys, xs = np.nonzero(comp_mask)
        uw_med, vw_med = float(np.median(xs)), float(np.median(ys))

        refined_z = float(nominal_z_m)
        stereo_ok = False
        if head_uv_px is not None and "cam_high" in obs:
            head_pose, head_K = self.camera_calibration("cam_high", obs)
            oa, da = _pixel_to_world_ray(head_uv_px, head_pose, head_K)
            ob, db = _pixel_to_world_ray([uw_med, vw_med], cam_pose, intrinsic)
            tri = triangulate_two_rays_3d(oa, da, ob, db, max_skew_m=0.032)
            if tri.get("valid"):
                z_surf = float(tri["xyz_m"][2])
                # Pinch slightly below top surface for stable pad contact while staying safely above table
                cand_z = max(self.kinematics.table_z_m + 0.006, min(self.kinematics.table_z_m + 0.050, z_surf - 0.005))
                if abs(cand_z - refined_z) <= 0.025:
                    refined_z = cand_z
                    stereo_ok = True

        inv_h = np.linalg.inv(plane_projection(cam_pose, intrinsic, refined_z))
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
        maj_rad = float(math.atan2(float(maj_vec[1]), float(maj_vec[0])))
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
        # Pick candidate closest to nominal_xy_m so multi-branch objects stay on intended handle
        best_c = min(
            cands,
            key=lambda c: math.hypot(c["xy_m"][0] - float(nominal_xy_m[0]), c["xy_m"][1] - float(nominal_xy_m[1])),
        )
        rx, ry = float(best_c["xy_m"][0]), float(best_c["xy_m"][1])
        shift = math.hypot(rx - float(nominal_xy_m[0]), ry - float(nominal_xy_m[1]))
        if shift > 0.026:
            scale = 0.026 / shift
            rx = float(nominal_xy_m[0]) + scale * (rx - float(nominal_xy_m[0]))
            ry = float(nominal_xy_m[1]) + scale * (ry - float(nominal_xy_m[1]))
            shift = 0.026

        raw_yaw = float(best_c["in_jaw_yaw_rad"])
        # Match 180-deg symmetric jaw yaw branch closest to nominal_yaw_rad
        yaw_opts = (wrap_angle_rad(raw_yaw), wrap_angle_rad(raw_yaw + math.pi))
        ryaw = min(yaw_opts, key=lambda y: abs(wrap_angle_rad(y - float(nominal_yaw_rad))))
        dyaw = wrap_angle_rad(ryaw - float(nominal_yaw_rad))
        if abs(dyaw) > 0.40:
            ryaw = wrap_angle_rad(float(nominal_yaw_rad) + math.copysign(0.40, dyaw))

        return {
            "refined": True,
            "xy_m": [round(rx, 4), round(ry, 4)],
            "z_m": round(refined_z, 4),
            "in_jaw_yaw_rad": round(ryaw, 4),
            "xy_shift_m": round(shift, 4),
            "stereo_triangulated": stereo_ok,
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
        self._fallback_epoch = 0
        self._fallback_revision = 0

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
                    for idx_a, a_name in enumerate(ARMS):
                        if a_name in final_arm_cmd:
                            final_arm_cmd[a_name] = trim_actions[-1, 7 * idx_a : 7 * idx_a + 6].astype(float).copy()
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
        if final_arm_cmd:
            st_post = np.asarray(ep.obs["states"], dtype=float)
            for k, q_val in final_arm_cmd.items():
                idx_a = ARMS.index(k)
                q_m = st_post[7 * idx_a : 7 * idx_a + 6]
                if float(np.max(np.abs(np.asarray(q_val, dtype=float) - q_m))) <= 0.25:
                    ep.commanded_arm_q[k] = np.asarray(q_val, dtype=float).copy()
                else:
                    ep.commanded_arm_q[k] = q_m.copy()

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
                commanded_arm_q=getattr(ep, "commanded_arm_q", None),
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
                post_commanded_arm_q={arm: q_cmd_last.copy()},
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
            if self._scene_store is not None:
                self._scene_store.reset(self._scene_store.snapshot().cursor)
            else:
                self._fallback_epoch += 1
                self._fallback_revision = 0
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
            return self.vision.estimate_heading_axis(
                ep.obs,
                bbox_px,
                positive_prompts,
                negative_prompts,
                plane_z_offset_m=plane_z_offset_m,
                camera=camera,
            )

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
        )
        if actions is None:
            return 0, diag
        side = ARMS.index(arm)
        peer_side = 1 - side
        q_cmd_last = actions[-1, 7 * side : 7 * side + 6].astype(float)
        rec = ep.dispatch_actions(actions, request_prefix=req_prefix)
        steps = int(rec["executed_steps"])

        if (
            apply_trim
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
        ep.commanded_arm_q[arm] = q_cmd_last.copy() if float(np.max(np.abs(q_cmd_last - q_m))) <= 0.25 else q_m.copy()
        return steps, None

    def _exec_gripper_in_composite(
        self,
        ep: RoboDojoEpisodeHandle,
        *,
        arm: str,
        open_ratio: float,
        hold_steps: int,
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
        ramp_n = 10
        hold_n = max(4, min(20, int(hold_steps)))
        block = np.repeat(hold_row[None, :], ramp_n + hold_n, axis=0)
        block[:, 7 * peer_side + 6] = float(ep.commanded_gripper[peer_arm])
        for i in range(ramp_n):
            block[i, 7 * side + 6] = cur_g + ((i + 1) / ramp_n) * (open_ratio - cur_g)
        block[ramp_n:, 7 * side + 6] = float(open_ratio)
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
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """Closed-loop contact-verified grasp with wrist-camera visual servo & stereo Z triangulation."""
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            if arm not in ARMS:
                return {"status": "limit_refusal", "violated_limit": f"invalid_arm: {arm!r}", "physical_steps": 0}
            ep = self.active_episode
            if ep.finished or ep.terminated or ep.truncated:
                return {"status": "limit_refusal", "violated_limit": "episode_already_finished", "physical_steps": 0}

            gx, gy, gz = float(x), float(y), float(z)
            gyaw = wrap_angle_rad(float(in_jaw_yaw_rad))
            safe_tr_z = min(1.015, max(float(transit_z) if transit_z is not None else self.kinematics.table_z_m + 0.242, gz + 0.10))
            safe_lift_z = min(1.015, max(float(lift_z) if lift_z is not None else safe_tr_z, gz + 0.08))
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
            side = ARMS.index(arm)
            peer_side = 1 - side
            st_now = np.asarray(ep.obs["states"], dtype=float)
            q_hover_end = act_hover[-1, 7 * side : 7 * side + 6].astype(float)
            q_peer_now = st_now[7 * peer_side : 7 * peer_side + 6]
            root_a = self.kinematics.arm_root(arm, ep.obs)
            root_p = self.kinematics.arm_root(ARMS[peer_side], ep.obs)
            q_grasp_chk, diag_g = self.kinematics.solve_ik(
                root_a,
                [gx, gy, gz],
                gyaw,
                q_seed=q_hover_end,
                max_tilt_rad=0.95,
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
            try:
                s1, _ = self._exec_arm_segment_in_composite(
                    ep,
                    arm=arm,
                    target_xyz=[gx, gy, hover_z],
                    in_jaw_yaw_rad=gyaw,
                    gripper=1.0,
                    transit_z=safe_tr_z,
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
                    s2, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[gx, gy, gz],
                        in_jaw_yaw_rad=gyaw,
                        transit_z=None,
                        req_prefix=f"{cid}-descend",
                        apply_trim=True,
                    )
                    total_steps += s2

                if not (ep.terminated or ep.truncated):
                    total_steps += self._exec_gripper_in_composite(
                        ep, arm=arm, open_ratio=0.0, hold_steps=10, req_prefix=f"{cid}-close"
                    )

                st_pick = np.asarray(ep.obs["states"], dtype=float)
                pick_tel = self.kinematics.eef_telemetry(
                    arm, st_pick[7 * side : 7 * side + 6], self.kinematics.arm_root(arm, ep.obs)
                )
                picked_xy = [float(pick_tel["fingertip_xyz_m"][0]), float(pick_tel["fingertip_xyz_m"][1])]
                picked_yaw = float(pick_tel["in_jaw_yaw_rad"])

                if not (ep.terminated or ep.truncated):
                    s3, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[picked_xy[0], picked_xy[1], safe_lift_z],
                        in_jaw_yaw_rad=picked_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-lift",
                    )
                    total_steps += s3

                rob_mid = self.get_robot_state()
                fw = float(rob_mid["arms"][arm]["finger_width_m"])
                grasp_ok = 0.004 < fw < 0.085
                if (not grasp_ok) and not (ep.terminated or ep.truncated):
                    total_steps += self._exec_gripper_in_composite(
                        ep, arm=arm, open_ratio=1.0, hold_steps=5, req_prefix=f"{cid}-reopen"
                    )
            except Exception as exc:
                self._command_ledger[cid].update(
                    status="unknown",
                    error=f"{type(exc).__name__}: {exc}",
                    observed_tick=ep.tick,
                )
                self._unreconciled_command_id = cid
                return {
                    "status": "unknown",
                    "receipt": "unknown",
                    "command_id": cid,
                    "detail": f"Execution receipt could not be reconciled ({type(exc).__name__}: {exc}). Call query_command_status.",
                }

            self._command_ledger[cid].update(
                status="committed",
                end_tick=ep.tick,
                executed_steps=total_steps,
                grasp_verified=grasp_ok,
                terminated=ep.terminated,
                truncated=ep.truncated,
            )
            rob = self.get_robot_state()
            return {
                "status": "ok",
                "receipt": "committed",
                "command_id": cid,
                "executed_steps": total_steps,
                "grasp_verified": grasp_ok,
                "failure_reason": "" if grasp_ok else "empty_or_slipped_on_lift",
                "picked_point_xy_m": [round(picked_xy[0], 4), round(picked_xy[1], 4)],
                "picked_jaw_yaw_rad": round(picked_yaw, 4),
                "servo_refined": bool(servo_meta.get("refined")),
                "stereo_triangulated": bool(servo_meta.get("stereo_triangulated")),
                "step_id": rob["step_id"],
                "remaining_steps": rob["remaining_steps"],
                "episode_finished": rob["episode_finished"],
                "arms": rob["arms"],
            }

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
        retreat_to_home_xy: bool = False,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """SE(2) rigid-body lever-arm compensated transport, rim-safe vertical insertion, and vertical retreat."""
        with self._lock:
            blocked = self._check_reconciliation_gate()
            if blocked is not None:
                return blocked
            if arm not in ARMS:
                return {"status": "limit_refusal", "violated_limit": f"invalid_arm: {arm!r}", "physical_steps": 0}
            if len(target_center_xy_m) != 2:
                return {"status": "limit_refusal", "violated_limit": "target_center_xy_m_must_be_len_2", "physical_steps": 0}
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

            if (
                target_heading_rad is not None
                and pick_point_xy_m is not None
                and pick_center_xy_m is not None
                and pick_heading_rad is not None
            ):
                se2 = compute_se2_rigid_placement(
                    target_center_xy_m=target_center_xy_m,
                    target_heading_rad=float(target_heading_rad),
                    pick_point_xy_m=pick_point_xy_m,
                    pick_center_xy_m=pick_center_xy_m,
                    pick_heading_rad=float(pick_heading_rad),
                    pick_jaw_yaw_rad=float(pick_jaw_yaw_rad) if pick_jaw_yaw_rad is not None else cur_yaw,
                )
                drop_x, drop_y = float(se2["drop_fingertip_xy_m"][0]), float(se2["drop_fingertip_xy_m"][1])
                drop_yaw = float(se2["drop_jaw_yaw_rad"])
            else:
                drop_x, drop_y = float(target_center_xy_m[0]), float(target_center_xy_m[1])
                drop_yaw = wrap_angle_rad(float(in_jaw_yaw_rad)) if in_jaw_yaw_rad is not None else cur_yaw

            eff_rel_z = float(release_z)
            if min_rim_z_m is not None:
                eff_rel_z = max(eff_rel_z, float(min_rim_z_m))
            safe_tr_z = min(
                1.015,
                max(
                    float(transit_z) if transit_z is not None else self.kinematics.table_z_m + 0.242,
                    eff_rel_z + 0.055,
                    cur_xyz[2],
                ),
            )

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
                pos_tol_m=0.005,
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
            }
            total_steps = 0
            held_until_release = False
            try:
                if cur_xyz[2] < safe_tr_z - 0.012 and not (ep.terminated or ep.truncated):
                    s_up, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[cur_xyz[0], cur_xyz[1], safe_tr_z],
                        in_jaw_yaw_rad=cur_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-lift",
                    )
                    total_steps += s_up

                dyaw = wrap_angle_rad(drop_yaw - cur_yaw)
                if abs(dyaw) > 1.48 and not (ep.terminated or ep.truncated):
                    mid_yaw = wrap_angle_rad(cur_yaw + 0.5 * dyaw)
                    s_rot, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[cur_xyz[0], cur_xyz[1], safe_tr_z],
                        in_jaw_yaw_rad=mid_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-halfturn",
                    )
                    total_steps += s_rot

                if not (ep.terminated or ep.truncated):
                    s_tr, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[drop_x, drop_y, safe_tr_z],
                        in_jaw_yaw_rad=drop_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-carry",
                    )
                    total_steps += s_tr

                if not (ep.terminated or ep.truncated):
                    s_dn, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[drop_x, drop_y, eff_rel_z],
                        in_jaw_yaw_rad=drop_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-insert",
                        apply_trim=True,
                    )
                    total_steps += s_dn

                rob_pre = self.get_robot_state()
                fw_pre = float(rob_pre["arms"][arm]["finger_width_m"])
                held_until_release = 0.004 < fw_pre < 0.085

                if not (ep.terminated or ep.truncated):
                    total_steps += self._exec_gripper_in_composite(
                        ep, arm=arm, open_ratio=1.0, hold_steps=6, req_prefix=f"{cid}-release"
                    )

                # Vertical clear-out above sidewalls/flaps BEFORE any lateral arm motion
                if not (ep.terminated or ep.truncated):
                    s_out, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[drop_x, drop_y, safe_tr_z],
                        in_jaw_yaw_rad=drop_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-clearout",
                    )
                    total_steps += s_out

                if retreat_to_home_xy and not (ep.terminated or ep.truncated):
                    home_q = ep.home_state[7 * side : 7 * side + 6]
                    home_tel = self.kinematics.eef_telemetry(arm, home_q, root_a)
                    s_ret, _ = self._exec_arm_segment_in_composite(
                        ep,
                        arm=arm,
                        target_xyz=[float(home_tel["fingertip_xyz_m"][0]), float(home_tel["fingertip_xyz_m"][1]), safe_tr_z],
                        in_jaw_yaw_rad=drop_yaw,
                        transit_z=None,
                        req_prefix=f"{cid}-retreat",
                    )
                    total_steps += s_ret
            except Exception as exc:
                self._command_ledger[cid].update(
                    status="unknown",
                    error=f"{type(exc).__name__}: {exc}",
                    observed_tick=ep.tick,
                )
                self._unreconciled_command_id = cid
                return {
                    "status": "unknown",
                    "receipt": "unknown",
                    "command_id": cid,
                    "detail": f"Execution receipt could not be reconciled ({type(exc).__name__}: {exc}). Call query_command_status.",
                }

            self._command_ledger[cid].update(
                status="committed",
                end_tick=ep.tick,
                executed_steps=total_steps,
                held_until_release=held_until_release,
                terminated=ep.terminated,
                truncated=ep.truncated,
            )
            rob = self.get_robot_state()
            return {
                "status": "ok",
                "receipt": "committed",
                "command_id": cid,
                "executed_steps": total_steps,
                "held_until_release": held_until_release,
                "target_center_xy_m": [round(float(target_center_xy_m[0]), 4), round(float(target_center_xy_m[1]), 4)],
                "drop_fingertip_xy_m": [round(drop_x, 4), round(drop_y, 4)],
                "drop_jaw_yaw_rad": round(drop_yaw, 4),
                "effective_release_z_m": round(eff_rel_z, 4),
                "step_id": rob["step_id"],
                "remaining_steps": rob["remaining_steps"],
                "episode_finished": rob["episode_finished"],
                "arms": rob["arms"],
            }

    def register_mcp(self, server: MCPServer) -> None:
        _arm_state_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "base_xyz_m": {"type": "array", "items": {"type": "number"}},
                "joints_rad": {"type": "array", "items": {"type": "number"}},
                "fingertip_xyz_m": {"type": "array", "items": {"type": "number"}},
                "in_jaw_yaw_rad": {"type": "number"},
                "tilt_from_topdown_rad": {"type": "number"},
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
            },
        }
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
            MCPToolSpec(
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
                    "additionalProperties": False,
                },
                output_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "status": {"type": "string"},
                        "camera": {"type": "string"},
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
        server.register_tool(
            MCPToolSpec(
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
            MCPToolSpec(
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
            MCPToolSpec(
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
            MCPToolSpec(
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
            MCPToolSpec(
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
            MCPToolSpec(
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
            MCPToolSpec(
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
                        "front_end_xy_m": {"type": "array", "items": {"type": "number"}},
                        "back_end_xy_m": {"type": "array", "items": {"type": "number"}},
                        "center_xy_m": {"type": "array", "items": {"type": "number"}},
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
            MCPToolSpec(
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
            MCPToolSpec(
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
                        "failure_reason": {"type": "string"},
                        "picked_point_xy_m": {"type": "array", "items": {"type": "number"}},
                        "picked_jaw_yaw_rad": {"type": "number"},
                        "servo_refined": {"type": "boolean"},
                        "stereo_triangulated": {"type": "boolean"},
                        "step_id": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "episode_finished": {"type": "boolean"},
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
                command_id=args.get("command_id"),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="place_held_object",
                description=(
                    "Closed-loop SE(2) rigid-body placement capability: transports the object held by `arm` at high clearance "
                    "`transit_z`, compensating off-center handle lever arms via exact 2D SE(2) rotation (`pick_point_xy_m`, "
                    "`pick_center_xy_m`, `pick_heading_rad`, `pick_jaw_yaw_rad` -> `target_center_xy_m`, `target_heading_rad`), "
                    "clamps vertical release above `min_rim_z_m` (preventing container flap collisions), opens jaws smoothly, "
                    "and retreats vertically to `transit_z` before any lateral travel (`retreat_to_home_xy=True` clears `cam_high`)."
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
                        "retreat_to_home_xy": {"type": "boolean", "default": False},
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
                        "held_until_release": {"type": "boolean"},
                        "target_center_xy_m": {"type": "array", "items": {"type": "number"}},
                        "drop_fingertip_xy_m": {"type": "array", "items": {"type": "number"}},
                        "drop_jaw_yaw_rad": {"type": "number"},
                        "effective_release_z_m": {"type": "number"},
                        "step_id": {"type": "integer"},
                        "remaining_steps": {"type": "integer"},
                        "episode_finished": {"type": "boolean"},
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
                retreat_to_home_xy=bool(args.get("retreat_to_home_xy", False)),
                command_id=args.get("command_id"),
            ),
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
    dinov2_dir = Path(rt.get("dinov2_dir") or (Path(rt["root"]) / "models" / "dinov2-small"))
    kin = BimanualKinematicsPlanner(dojo_root)
    vis = CalibratedVisionOwner(
        dojo_root,
        kin,
        detector_path=dino_dir,
        clip_path=clip_dir if clip_dir.exists() else None,
        dinov2_path=dinov2_dir if dinov2_dir.exists() else None,
    )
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
