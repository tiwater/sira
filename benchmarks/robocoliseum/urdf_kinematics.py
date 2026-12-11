"""Generic URDF arm & body kinematic chains, multi-seed IK, motion risk, and torso posture solver.

Reads joint axes, transforms, limits, fixed flange->tool_center joints, and optional
base_link->arm_base_link torso chains directly from the running simulator's robot URDF.
Used strictly for read-only pre-dispatch feasibility verification, local JOINT_ABS solving,
pre-execution risk diagnostics, and local FK fallback on native runtimes without end_pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from sira.kinematics_helpers import joint_space_nullspace_fallback, suggest_base_standoff_from_ik


@dataclass(frozen=True)
class _ChainLink:
    joint_idx: int | None  # None for fixed joints
    origin_tf: np.ndarray  # 4x4 SE(3)
    axis: np.ndarray | None  # 3-vector unit axis for revolute joints
    joint_type: str = "fixed"  # "fixed", "revolute", "continuous", "prismatic"


@dataclass(frozen=True)
class ArmChainSpec:
    arm: str
    base_link: str
    flange_link: str
    tool_center_link: str
    joint_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    chain: tuple[_ChainLink, ...]
    flange_to_center_pos: np.ndarray  # 3-vector in flange frame
    flange_to_center_rot: np.ndarray  # 3x3 rotation matrix


@dataclass(frozen=True)
class BodyChainSpec:
    root_link: str
    tip_link: str
    joint_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    chain: tuple[_ChainLink, ...]


def _parse_vec3(raw: str | None) -> np.ndarray:
    vals = [float(x) for x in (raw or "0 0 0").split()]
    if len(vals) != 3 or not all(np.isfinite(vals)):
        raise ValueError(f"Expected 3 finite coordinates, got {raw!r}")
    return np.asarray(vals, dtype=np.float64)


def _se3_from_xyz_rpy(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def _parse_chain(
    by_child: dict[str, ET.Element],
    root_link: str,
    tip_link: str,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, tuple[_ChainLink, ...]]:
    raw_joints: list[ET.Element] = []
    cur = tip_link
    seen: set[str] = set()
    while cur != root_link:
        if cur in seen or cur not in by_child:
            raise ValueError(f"Cannot trace chain {root_link} -> {tip_link}")
        seen.add(cur)
        j = by_child[cur]
        raw_joints.append(j)
        cur = str(j.find("parent").get("link"))
    raw_joints.reverse()

    joint_names: list[str] = []
    lowers: list[float] = []
    uppers: list[float] = []
    links: list[_ChainLink] = []
    for j in raw_joints:
        jtype = str(j.get("type") or "fixed")
        origin = j.find("origin")
        xyz = _parse_vec3(origin.get("xyz") if origin is not None else None)
        rpy = _parse_vec3(origin.get("rpy") if origin is not None else None)
        T_o = _se3_from_xyz_rpy(xyz, rpy)
        if jtype == "fixed":
            links.append(_ChainLink(None, T_o, None, "fixed"))
        elif jtype in ("revolute", "continuous", "prismatic"):
            axis_el = j.find("axis")
            ax = _parse_vec3(axis_el.get("xyz") if axis_el is not None else "1 0 0")
            ax_n = float(np.linalg.norm(ax))
            if ax_n <= 1e-12:
                raise ValueError(f"Zero joint axis on {j.get('name')}")
            ax = ax / ax_n
            lim = j.find("limit")
            lo = float(lim.get("lower")) if (lim is not None and lim.get("lower") is not None) else -math.pi
            hi = float(lim.get("upper")) if (lim is not None and lim.get("upper") is not None) else math.pi
            idx = len(joint_names)
            joint_names.append(str(j.get("name")))
            lowers.append(lo)
            uppers.append(hi)
            links.append(_ChainLink(idx, T_o, ax, jtype))
        else:
            raise ValueError(f"Unsupported joint type {jtype!r} in chain {root_link}->{tip_link}")
    return (
        tuple(joint_names),
        np.asarray(lowers, dtype=np.float64),
        np.asarray(uppers, dtype=np.float64),
        tuple(links),
    )


def _eval_chain_fk(chain: Sequence[_ChainLink], q_arr: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    T = np.eye(4, dtype=np.float64)
    positions: list[np.ndarray] = []
    for seg in chain:
        T = T @ seg.origin_tf
        if seg.joint_idx is not None and seg.axis is not None:
            Tr = np.eye(4, dtype=np.float64)
            if seg.joint_type == "prismatic":
                Tr[:3, 3] = seg.axis * q_arr[seg.joint_idx]
            else:
                Tr[:3, :3] = R.from_rotvec(seg.axis * q_arr[seg.joint_idx]).as_matrix()
            T = T @ Tr
            positions.append(T[:3, 3].copy())
    positions.append(T[:3, 3].copy())
    return T, positions


class GenericUrdfKinematics:
    """Embodiment-agnostic URDF forward kinematics, multi-seed IK, and torso posture solver."""

    def __init__(
        self,
        urdf_path: Path,
        urdf_sha256: str,
        arms: dict[str, ArmChainSpec],
        body: BodyChainSpec | None = None,
        finger_chains: dict[str, list[tuple[tuple[str, ...], tuple[_ChainLink, ...]]]] | None = None,
    ) -> None:
        self.urdf_path = urdf_path
        self.urdf_sha256 = urdf_sha256
        self.arms = arms
        self.body = body
        self.finger_chains: dict[str, list[tuple[tuple[str, ...], tuple[_ChainLink, ...]]]] = dict(finger_chains or {})

    @classmethod
    def from_urdf(
        cls,
        urdf_path: Path,
        *,
        base_link: str = "base_link",
        arm_endpoints: dict[str, tuple[str, str]] | None = None,
    ) -> GenericUrdfKinematics:
        data = urdf_path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        root = ET.fromstring(data)
        if root.tag != "robot":
            raise ValueError("Expected <robot> URDF root")
        by_child: dict[str, ET.Element] = {}
        for j in root.findall("joint"):
            ch = j.find("child")
            if ch is not None and ch.get("link"):
                by_child[str(ch.get("link"))] = j

        endpoints = arm_endpoints or {
            "left": ("arm_l_end_link", "gripper_l_center"),
            "right": ("arm_r_end_link", "gripper_r_center"),
        }

        arms: dict[str, ArmChainSpec] = {}
        for arm_key, (flange_link, center_link) in endpoints.items():
            # 1. Fixed chain flange -> tool_center
            fc_chain = []
            cur = center_link
            seen: set[str] = set()
            while cur != flange_link:
                if cur in seen or cur not in by_child:
                    raise ValueError(f"Cannot trace fixed tool chain {flange_link} -> {center_link}")
                seen.add(cur)
                j = by_child[cur]
                if j.get("type") != "fixed":
                    raise ValueError(f"Expected fixed tool joint on {cur}, got {j.get('type')!r}")
                origin = j.find("origin")
                xyz = _parse_vec3(origin.get("xyz") if origin is not None else None)
                rpy = _parse_vec3(origin.get("rpy") if origin is not None else None)
                fc_chain.append(_se3_from_xyz_rpy(xyz, rpy))
                cur = str(j.find("parent").get("link"))
            T_fc = np.eye(4, dtype=np.float64)
            for mat in reversed(fc_chain):
                T_fc = T_fc @ mat

            # 2. Articulated chain base_link -> flange_link
            joint_names, lower, upper, links = _parse_chain(by_child, base_link, flange_link)
            arms[arm_key] = ArmChainSpec(
                arm=arm_key,
                base_link=base_link,
                flange_link=flange_link,
                tool_center_link=center_link,
                joint_names=joint_names,
                lower=lower,
                upper=upper,
                chain=links,
                flange_to_center_pos=T_fc[:3, 3].copy(),
                flange_to_center_rot=T_fc[:3, :3].copy(),
            )

        # 3. Optional articulated torso/body chain base_link -> arm_base_link (e.g., G2 5-DoF waist/legs)
        body_spec: BodyChainSpec | None = None
        if base_link != "base_link" and base_link in by_child:
            try:
                b_names, b_lo, b_hi, b_links = _parse_chain(by_child, "base_link", base_link)
                if len(b_names) >= 1:
                    body_spec = BodyChainSpec(
                        root_link="base_link",
                        tip_link=base_link,
                        joint_names=b_names,
                        lower=b_lo,
                        upper=b_hi,
                        chain=b_links,
                    )
            except ValueError:
                body_spec = None

        # 4. Generic articulated multi-finger chains descending from each arm's flange_link (ES v4.5 es-aau)
        children_by_parent: dict[str, list[str]] = {}
        for j in root.findall("joint"):
            par = j.find("parent")
            ch = j.find("child")
            if par is not None and ch is not None and par.get("link") and ch.get("link"):
                children_by_parent.setdefault(str(par.get("link")), []).append(str(ch.get("link")))
        finger_chains: dict[str, list[tuple[tuple[str, ...], tuple[_ChainLink, ...]]]] = {}
        for arm_key, arm_spec in arms.items():
            leaves: list[str] = []
            stack = [arm_spec.flange_link]
            visited: set[str] = set()
            while stack:
                cur_l = stack.pop(0)
                if cur_l in visited:
                    continue
                visited.add(cur_l)
                kids = children_by_parent.get(cur_l, [])
                if not kids:
                    if cur_l != arm_spec.flange_link:
                        leaves.append(cur_l)
                else:
                    stack.extend(kids)
            chains_arm: list[tuple[tuple[str, ...], tuple[_ChainLink, ...]]] = []
            for leaf in leaves:
                try:
                    f_jnames, _, _, f_links = _parse_chain(by_child, arm_spec.flange_link, leaf)
                    if len(f_jnames) >= 2:
                        chains_arm.append((f_jnames, f_links))
                except ValueError:
                    continue
            if chains_arm:
                finger_chains[arm_key] = chains_arm

        return cls(urdf_path, sha, arms, body=body_spec, finger_chains=finger_chains)

    def finger_polylines_base(
        self,
        arm: str,
        flange_pose7_base: Sequence[float],
        gripper_joints_arm: Sequence[float],
    ) -> list[list[list[float]]]:
        """Compute true URDF 3D articulated finger phalange polylines in `base_link` (for ES v4.5 es-aau)."""
        chains = self.finger_chains.get(arm)
        if not chains or len(flange_pose7_base) < 7:
            return []
        T_bf = np.eye(4, dtype=np.float64)
        T_bf[:3, :3] = R.from_quat(np.asarray(flange_pose7_base[3:7], dtype=np.float64)).as_matrix()
        T_bf[:3, 3] = np.asarray(flange_pose7_base[:3], dtype=np.float64)
        q_all = [float(v) for v in gripper_joints_arm]
        polylines: list[list[list[float]]] = []
        offset = 0
        for f_jnames, f_links in chains:
            n_j = len(f_jnames)
            if offset + n_j > len(q_all):
                break
            q_seg = np.asarray(q_all[offset : offset + n_j], dtype=np.float64)
            offset += n_j
            _, pts = _eval_chain_fk(f_links, q_seg)
            poly_b: list[list[float]] = []
            for p in pts:
                pb = T_bf[:3, :3] @ p + T_bf[:3, 3]
                poly_b.append([round(float(pb[0]), 5), round(float(pb[1]), 5), round(float(pb[2]), 5)])
            if len(poly_b) >= 2:
                polylines.append(poly_b)
        return polylines

    def flange_fk(self, arm: str, q: Sequence[float]) -> np.ndarray:
        spec = self.arms[arm]
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.shape != (len(spec.joint_names),):
            raise ValueError(f"Expected {len(spec.joint_names)} joints for {arm}, got {q_arr.shape}")
        T, _ = _eval_chain_fk(spec.chain, q_arr)
        return T

    def arm_link_positions_base(
        self,
        arm: str,
        q: Sequence[float],
        T_base_armbase: np.ndarray | None = None,
    ) -> list[list[float]]:
        """Return 3D positions of all articulated joints plus flange along `arm` in `base_link`."""
        spec = self.arms[arm]
        q_arr = np.asarray(q, dtype=np.float64)
        _, pts = _eval_chain_fk(spec.chain, q_arr)
        T_ba = T_base_armbase if T_base_armbase is not None else np.eye(4, dtype=np.float64)
        R_ba = T_ba[:3, :3]
        t_ba = T_ba[:3, 3]
        return [(R_ba @ p + t_ba).tolist() for p in pts]

    # ------------------------------------------------------------------
    # Optional torso/body FK, local end_pose fallback, and crouch solver
    # ------------------------------------------------------------------
    def body_fk(self, waist_q: Sequence[float]) -> np.ndarray:
        """Compute 4x4 `T_base_armbase` from body/waist joint states using the URDF chain."""
        if self.body is None:
            return np.eye(4, dtype=np.float64)
        q_arr = np.asarray(waist_q[: len(self.body.joint_names)], dtype=np.float64)
        if q_arr.shape != (len(self.body.joint_names),):
            raise ValueError(f"Expected {len(self.body.joint_names)} body joints, got {q_arr.shape}")
        T, _ = _eval_chain_fk(self.body.chain, q_arr)
        return T

    def body_posture(self, waist_q: Sequence[float]) -> dict[str, Any] | None:
        """Summarize G2-style 5-DoF pitch-pitch-pitch-roll-yaw torso posture in base_link."""
        if self.body is None or len(self.body.joint_names) < 5 or len(waist_q) < 5:
            return None
        q = np.asarray(waist_q[:5], dtype=np.float64)
        T, pts = _eval_chain_fk(self.body.chain, q)
        # Joint 2 (knee) -> Joint 3 (hip) origin is pts[2] in base_link
        hip = pts[2] if len(pts) > 2 else T[:3, 3]
        return {
            "lean_deg": round(float(math.degrees(q[0] + q[1] + q[2])), 2),
            "shoulder_z_m": round(float(T[2, 3]), 4),
            "shoulder_x_m": round(float(T[0, 3]), 4),
            "torso_yaw_deg": round(float(math.degrees(q[4])), 2),
            "hip_xz_m": [round(float(hip[0]), 4), round(float(hip[2]), 4)],
        }

    def local_base_flange_poses(
        self,
        waist_q: Sequence[float] | None,
        q_left: Sequence[float],
        q_right: Sequence[float],
    ) -> dict[str, dict[str, dict[str, list[float]]]]:
        """Compute `base_link` and `arm_base_link` flange poses purely from URDF FK (for end_pose=None runtimes)."""
        T_ba = self.body_fk(waist_q) if (self.body is not None and waist_q) else np.eye(4, dtype=np.float64)
        out: dict[str, dict[str, dict[str, list[float]]]] = {"base_link": {}, "arm_base_link": {}}
        for side, q_arm in (("left", q_left), ("right", q_right)):
            T_abl = self.flange_fk(side, q_arm)
            T_bl = T_ba @ T_abl
            for frame_name, mat in (("base_link", T_bl), ("arm_base_link", T_abl)):
                quat = R.from_matrix(mat[:3, :3]).as_quat()
                if quat[3] < 0.0:
                    quat = -quat
                out[frame_name][f"{side}_arm"] = {
                    "position": [float(v) for v in mat[:3, 3]],
                    "orientation": [float(v) for v in quat],
                }
        return out

    def solve_body_posture(
        self,
        *,
        lean_deg: float,
        shoulder_z_m: float,
        q_waist_now: Sequence[float],
        torso_yaw_deg: float | None = None,
        arm_q_left: Sequence[float] | None = None,
        arm_q_right: Sequence[float] | None = None,
        tool_offsets: dict[str, Sequence[float]] | None = None,
        floor_z_m: float = -0.04,
        min_floor_clearance_m: float = 0.03,
    ) -> dict[str, Any]:
        """Solve 5-DoF G2 torso posture `(q1..q5)` for target forward lean and shoulder height.

        Checks URDF joint limits (with 0.02 rad safety margin), hip stability bounds,
        and floor clearance along both held arms throughout the torso interpolation.
        """
        if self.body is None or len(self.body.joint_names) != 5 or len(q_waist_now) < 5:
            return {"valid": False, "reason": "body_posture_chain_unavailable"}
        if not (0.0 <= float(lean_deg) <= 75.0):
            return {"valid": False, "reason": "lean_deg_out_of_range_[0,75]"}
        q_now = np.asarray(q_waist_now[:5], dtype=np.float64)
        lean_rad = math.radians(float(lean_deg))
        q4_target = float(q_now[3])
        q5_target = math.radians(float(torso_yaw_deg)) if torso_yaw_deg is not None else float(q_now[4])
        margin = 0.02
        lo = self.body.lower + margin
        hi = self.body.upper - margin
        if not (lo[4] <= q5_target <= hi[4]):
            return {"valid": False, "reason": "torso_yaw_outside_urdf_limits"}

        # Optimize (q1, q2) with q3 = lean_rad - q1 - q2 to hit shoulder_z_m near q_now cleanly via URDF FK.
        best_q: np.ndarray | None = None
        best_cost = float("inf")
        best_z_err = float("inf")
        q1_grid = np.linspace(float(lo[0]), float(hi[0]), 48)
        for q1_init in q1_grid:
            def _res(xy: np.ndarray) -> np.ndarray:
                q_cand = np.array([xy[0], xy[1], lean_rad - xy[0] - xy[1], q4_target, q5_target], dtype=np.float64)
                T, pts = _eval_chain_fk(self.body.chain, q_cand)
                hip = pts[2]
                z_err = (T[2, 3] - float(shoulder_z_m)) * 60.0
                q3_pen = (max(0.0, lo[2] - q_cand[2]) + max(0.0, q_cand[2] - hi[2])) * 80.0
                hip_z_pen = max(0.0, 0.40 - hip[2]) * 80.0
                hip_x_pen = (max(0.0, -0.05 - hip[0]) + max(0.0, hip[0] - 0.25)) * 40.0
                reg = (q_cand[:3] - q_now[:3]) * 0.25
                return np.array([z_err, q3_pen, hip_z_pen, hip_x_pen, reg[0], reg[1], reg[2]], dtype=np.float64)

            q2_init = float(np.clip(q_now[1], lo[1], hi[1]))
            sol = least_squares(
                _res,
                np.array([q1_init, q2_init], dtype=np.float64),
                bounds=(np.array([lo[0], lo[1]]), np.array([hi[0], hi[1]])),
                xtol=1e-6,
                ftol=1e-6,
                max_nfev=60,
            )
            q_cand = np.array([sol.x[0], sol.x[1], lean_rad - sol.x[0] - sol.x[1], q4_target, q5_target], dtype=np.float64)
            if not (lo[2] <= q_cand[2] <= hi[2]):
                continue
            T_c, pts_c = _eval_chain_fk(self.body.chain, q_cand)
            hip_c = pts_c[2]
            z_err = abs(float(T_c[2, 3]) - float(shoulder_z_m))
            if z_err > 0.008 or hip_c[2] < 0.395 or not (-0.06 <= hip_c[0] <= 0.26):
                continue
            cost = float(np.sum((q_cand[:3] - q_now[:3]) ** 2)) + 20.0 * z_err
            if cost < best_cost:
                best_cost = cost
                best_z_err = z_err
                best_q = q_cand.copy()

        if best_q is None:
            return {
                "valid": False,
                "reason": "body_posture_unreachable_within_urdf_and_hip_bounds",
                "lean_deg": round(float(lean_deg), 2),
                "shoulder_z_m": round(float(shoulder_z_m), 4),
            }

        # Floor clearance check along interpolated torso sweep for held arms
        min_z_allowed = float(floor_z_m) + float(min_floor_clearance_m)
        if arm_q_left is not None and arm_q_right is not None:
            T_start = self.body_fk(q_now)
            start_min_z = min(
                min(p[2] for p in self.arm_link_positions_base("left", arm_q_left, T_start)),
                min(p[2] for p in self.arm_link_positions_base("right", arm_q_right, T_start)),
            )
            eff_floor = min(min_z_allowed, start_min_z - 0.005)
            for alpha in np.linspace(0.2, 1.0, 5):
                q_mid = q_now + alpha * (best_q - q_now)
                T_mid = self.body_fk(q_mid)
                for side, q_arm in (("left", arm_q_left), ("right", arm_q_right)):
                    pts_arm = self.arm_link_positions_base(side, q_arm, T_mid)
                    if tool_offsets and side in tool_offsets:
                        T_fl = T_mid @ self.flange_fk(side, q_arm)
                        tc = (T_fl[:3, 3] + T_fl[:3, :3] @ np.asarray(tool_offsets[side], dtype=np.float64)).tolist()
                        pts_arm.append(tc)
                    low_z = min(p[2] for p in pts_arm)
                    if low_z < eff_floor:
                        return {
                            "valid": False,
                            "reason": f"body_posture_floor_clearance_violation_{side}",
                            "min_arm_z_m": round(float(low_z), 4),
                            "floor_limit_z_m": round(float(eff_floor), 4),
                        }

        posture_after = self.body_posture(best_q)
        return {
            "valid": True,
            "waist_target": [round(float(v), 5) for v in best_q],
            "shoulder_z_err_m": round(float(best_z_err), 5),
            "posture": posture_after,
            "max_joint_change_rad": round(float(np.max(np.abs(best_q - q_now))), 4),
        }

    # ------------------------------------------------------------------
    # Multi-seed arm IK, 180-deg jaw symmetry, reachable alternatives, risk
    # ------------------------------------------------------------------
    def solve_flange_ik(
        self,
        arm: str,
        target_pos_m: Sequence[float],
        target_quat_xyzw: Sequence[float],
        *,
        q_seed: Sequence[float],
        joint_margin_rad: float = 0.002,
        allow_fallback_seed: bool = True,
        extra_seeds: Sequence[tuple[str, Sequence[float]]] = (),
        max_rescue_jump_rad: float | None = None,
    ) -> dict[str, Any]:
        spec = self.arms[arm]
        pos_t = np.asarray(target_pos_m, dtype=np.float64)
        rot_t = R.from_quat(np.asarray(target_quat_xyzw, dtype=np.float64)).as_matrix()
        q_seed_arr = np.asarray(q_seed, dtype=np.float64)
        # Never clip the live joint state out of bounds (prevents step-0 deadlock near valid joint limits).
        lo = np.minimum(spec.lower + float(joint_margin_rad), np.maximum(spec.lower, q_seed_arr - 1e-4))
        hi = np.maximum(spec.upper - float(joint_margin_rad), np.minimum(spec.upper, q_seed_arr + 1e-4))
        mid = 0.5 * (lo + hi)

        q0 = np.clip(q_seed_arr, lo, hi)
        seed_candidates: list[tuple[str, np.ndarray]] = [("chain", q0)]
        for s_name, s_vec in extra_seeds:
            if len(s_vec) == len(spec.joint_names):
                s_arr = np.clip(np.asarray(s_vec, dtype=np.float64), lo, hi)
                if float(np.max(np.abs(s_arr - q0))) > 1e-3:
                    seed_candidates.append((str(s_name), s_arr))
        if allow_fallback_seed and not any(name == "joint_limit_center" for name, _ in seed_candidates):
            seed_candidates.append(("joint_limit_center", mid))

        best_q = q0
        best_pos_err_m = 1e9
        best_rot_err_deg = 1e9
        best_seed_name = "chain"
        best_converged = False
        best_jump = float("inf")
        seeds_tried: list[str] = []

        redundant = len(spec.joint_names) >= 7
        if allow_fallback_seed and redundant:
            # 7-DoF elbow-swivel / nullspace-roll restarts explore alternate self-motion branches
            # around joint 2 (upper-arm roll) without leaving URDF limits.
            for idx_ns, delta_roll in enumerate((-0.65, 0.65, -1.25, 1.25)):
                q_ns = q0.copy()
                q_ns[2] = float(np.clip(q_ns[2] + delta_roll, lo[2], hi[2]))
                if float(np.max(np.abs(q_ns - q0))) > 0.05:
                    seed_candidates.append((f"nullspace_roll_{idx_ns}", q_ns))
        for s_name, x0 in seed_candidates:
            seeds_tried.append(s_name)

            def _res(q_vec: np.ndarray) -> np.ndarray:
                T = self.flange_fk(arm, q_vec)
                dp = (T[:3, 3] - pos_t) * 25.0
                dr = R.from_matrix(T[:3, :3].T @ rot_t).as_rotvec() * 4.0
                if redundant:
                    lim_push = (
                        np.maximum(0.0, (spec.lower + 0.18) - q_vec)
                        - np.maximum(0.0, q_vec - (spec.upper - 0.18))
                    ) * 0.04
                    step_reg = (q_vec - x0) * 0.008
                    return np.concatenate((dp, dr, lim_push, step_reg))
                return np.concatenate((dp, dr))

            sol = least_squares(_res, x0, bounds=(lo, hi), xtol=1e-8, ftol=1e-8, max_nfev=180)
            T_sol = self.flange_fk(arm, sol.x)
            pe = float(np.linalg.norm(T_sol[:3, 3] - pos_t))
            re = float(np.degrees(np.linalg.norm(R.from_matrix(T_sol[:3, :3].T @ rot_t).as_rotvec())))
            conv = pe < 2.0e-3 and re < 1.5
            jump = float(np.max(np.abs(sol.x - q0)))
            if s_name != "chain" and max_rescue_jump_rad is not None and jump > float(max_rescue_jump_rad):
                continue

            # Keep chain solution immediately whenever it converges smoothly!
            if s_name == "chain" and conv:
                best_q = sol.x.copy()
                best_pos_err_m = pe
                best_rot_err_deg = re
                best_seed_name = s_name
                best_converged = True
                best_jump = jump
                break

            better = False
            if conv and not best_converged:
                better = True
            elif conv and best_converged:
                better = jump < best_jump
            elif not best_converged and (pe * 1000.0 + re) < (best_pos_err_m * 1000.0 + best_rot_err_deg):
                better = True

            if better:
                best_q = sol.x.copy()
                best_pos_err_m = pe
                best_rot_err_deg = re
                best_seed_name = s_name
                best_converged = conv
                best_jump = jump

            if best_converged and best_pos_err_m < 3e-4 and best_rot_err_deg < 0.2 and s_name == "chain":
                break

        saturated = []
        for j_idx in range(len(spec.joint_names)):
            if best_q[j_idx] - spec.lower[j_idx] < 0.03:
                saturated.append({"joint": j_idx, "limit": "lower", "q_rad": round(float(best_q[j_idx]), 4)})
            elif spec.upper[j_idx] - best_q[j_idx] < 0.03:
                saturated.append({"joint": j_idx, "limit": "upper", "q_rad": round(float(best_q[j_idx]), 4)})

        return {
            "converged": best_converged,
            "q": best_q.tolist(),
            "pos_err_mm": round(best_pos_err_m * 1000.0, 4),
            "rot_err_deg": round(best_rot_err_deg, 4),
            "seed_used": best_seed_name,
            "seeds_tried": seeds_tried,
            "max_joint_change_rad": round(float(best_jump if math.isfinite(best_jump) else 0.0), 4),
            "saturated_joints": saturated,
        }

    def check_jaw_symmetry_180(
        self,
        arm: str,
        target_pos_m: Sequence[float],
        target_quat_xyzw: Sequence[float],
        *,
        q_seed: Sequence[float],
        approach_axis_local: Sequence[float] = (0.0, 0.0, 1.0),
    ) -> dict[str, Any]:
        """Compare requested EEF orientation against its 180-deg parallel-jaw symmetric flip."""
        ax = np.asarray(approach_axis_local, dtype=np.float64)
        ax = ax / max(1e-9, float(np.linalg.norm(ax)))
        r_req = R.from_quat(np.asarray(target_quat_xyzw, dtype=np.float64))
        r_flip = r_req * R.from_rotvec(ax * math.pi)
        q_flip = r_flip.as_quat()
        if q_flip[3] < 0.0:
            q_flip = -q_flip

        res_req = self.solve_flange_ik(arm, target_pos_m, target_quat_xyzw, q_seed=q_seed, allow_fallback_seed=False)
        res_flip = self.solve_flange_ik(arm, target_pos_m, q_flip.tolist(), q_seed=q_seed, allow_fallback_seed=False)
        q_seed_arr = np.asarray(q_seed, dtype=np.float64)
        req_travel = float(np.sum(np.abs(np.asarray(res_req["q"]) - q_seed_arr)))
        flip_travel = float(np.sum(np.abs(np.asarray(res_flip["q"]) - q_seed_arr)))
        prefer_flip = bool(res_flip["converged"]) and (
            (not res_req["converged"]) or (flip_travel + 0.35 < req_travel)
        )
        return {
            "arm": arm,
            "requested": {
                "admissible": bool(res_req["converged"]),
                "joint_travel_rad": round(req_travel, 4),
                "max_joint_change_rad": res_req["max_joint_change_rad"],
            },
            "flipped_180": {
                "quaternion_xyzw": [round(float(v), 6) for v in q_flip.tolist()],
                "admissible": bool(res_flip["converged"]),
                "joint_travel_rad": round(flip_travel, 4),
                "max_joint_change_rad": res_flip["max_joint_change_rad"],
            },
            "prefer_flipped": prefer_flip,
        }

    def search_reachable_alternatives(
        self,
        arm: str,
        target_flange_pos_m: Sequence[float],
        target_quat_xyzw: Sequence[float],
        *,
        q_seed: Sequence[float],
        tool_offset_m: Sequence[float],
        T_base_armbase: np.ndarray | None = None,
        extra_seeds: Sequence[tuple[str, Sequence[float]]] = (),
        max_alternatives: int = 4,
    ) -> list[dict[str, Any]]:
        """Search bounded nearby poses (z, tilt_x, tilt_y, yaw) when an EEF pose fails IK.

        Inputs `target_flange_pos_m` and `target_quat_xyzw` are in `base_link`;
        returns reachable candidate working-point poses in `base_link`. Moves nothing.
        """
        T_ba = T_base_armbase if T_base_armbase is not None else np.eye(4, dtype=np.float64)
        R_ba = T_ba[:3, :3]
        t_ba = T_ba[:3, 3]
        off = np.asarray(tool_offset_m, dtype=np.float64)
        r0 = R.from_quat(np.asarray(target_quat_xyzw, dtype=np.float64))
        tc0 = np.asarray(target_flange_pos_m, dtype=np.float64) + r0.apply(off)

        families: tuple[tuple[str, tuple[float, ...]], ...] = (
            ("base_z_offset_m", (0.02, -0.02, 0.05, -0.05)),
            ("tilt_flange_x_deg", (15.0, -15.0, 30.0, -30.0)),
            ("tilt_flange_y_deg", (15.0, -15.0, 30.0, -30.0)),
            ("yaw_base_z_deg", (30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0)),
        )
        found: list[dict[str, Any]] = []
        for fam, vals in families:
            if len(found) >= max(0, int(max_alternatives)):
                break
            for val in vals:
                tc_cand = tc0.copy()
                r_cand = r0
                if fam == "base_z_offset_m":
                    tc_cand[2] += val
                elif fam == "tilt_flange_x_deg":
                    r_cand = r0 * R.from_euler("x", val, degrees=True)
                elif fam == "tilt_flange_y_deg":
                    r_cand = r0 * R.from_euler("y", val, degrees=True)
                else:
                    r_cand = R.from_euler("z", val, degrees=True) * r0

                fl_base = tc_cand - r_cand.apply(off)
                fl_ik_pos = R_ba.T @ (fl_base - t_ba)
                fl_ik_q = R.from_matrix(R_ba.T @ r_cand.as_matrix()).as_quat()
                if fl_ik_q[3] < 0.0:
                    fl_ik_q = -fl_ik_q
                res = self.solve_flange_ik(
                    arm,
                    fl_ik_pos,
                    fl_ik_q,
                    q_seed=q_seed,
                    allow_fallback_seed=bool(extra_seeds),
                    extra_seeds=extra_seeds,
                    max_rescue_jump_rad=1.4,
                )
                if res["converged"]:
                    q_out = r_cand.as_quat()
                    if q_out[3] < 0.0:
                        q_out = -q_out
                    found.append(
                        {
                            "family": fam,
                            "delta": val,
                            "target_xyz_m": [round(float(v), 5) for v in tc_cand.tolist()],
                            "quaternion_xyzw": [round(float(v), 6) for v in q_out.tolist()],
                            "pos_err_mm": res["pos_err_mm"],
                            "rot_err_deg": res["rot_err_deg"],
                            "seed_used": res["seed_used"],
                        }
                    )
                    break
        return found

    def evaluate_motion_risk(
        self,
        arm: str,
        q_start: Sequence[float],
        q_traj: Sequence[Sequence[float]],
        *,
        T_base_armbase: np.ndarray | None = None,
        tool_offset_m: Sequence[float] = (0.0, 0.0, 0.0),
        closed_gripper: bool = False,
        lowest_z_m: float | None = None,
        travel_warn_rad: float = 2.2,
        rot_warn_deg: float = 55.0,
        near_m: float = 0.10,
    ) -> dict[str, Any]:
        """Advisory pre-execution kinematics risk check (joint travel & wrist rotation near contact/closed)."""
        if not q_traj:
            return {"joint_travel_rad": 0.0, "flange_rotation_deg": 0.0, "warnings": []}
        T_ba = T_base_armbase if T_base_armbase is not None else np.eye(4, dtype=np.float64)
        off = np.asarray(tool_offset_m, dtype=np.float64)
        qs = [np.asarray(q_start, dtype=np.float64)] + [np.asarray(q, dtype=np.float64) for q in q_traj]
        step_travels = [float(np.sum(np.abs(qs[i + 1] - qs[i]))) for i in range(len(q_traj))]
        flanges = [T_ba @ self.flange_fk(arm, q) for q in qs]
        step_rots = [
            float(math.degrees(np.linalg.norm(R.from_matrix(flanges[i][:3, :3].T @ flanges[i + 1][:3, :3]).as_rotvec())))
            for i in range(len(q_traj))
        ]
        zs = [float((T[:3, 3] + T[:3, :3] @ off)[2]) for T in flanges]
        refs: list[float] = []
        if zs[0] - zs[-1] >= near_m:
            refs.append(zs[-1])
        if lowest_z_m is not None:
            refs.append(float(lowest_z_m))
        near_flags = [any(abs(z - r) <= near_m for r in refs) for z in zs]
        near_travel = sum(step_travels[i] for i in range(len(q_traj)) if near_flags[i] or near_flags[i + 1])
        near_rot = sum(step_rots[i] for i in range(len(q_traj)) if near_flags[i] or near_flags[i + 1])
        total_travel = sum(step_travels)
        total_rot = sum(step_rots)
        warnings: list[dict[str, Any]] = []
        if near_travel > travel_warn_rad or near_rot > rot_warn_deg:
            warnings.append(
                {
                    "kind": "large_motion_near_contact",
                    "near_joint_travel_rad": round(near_travel, 3),
                    "near_flange_rotation_deg": round(near_rot, 1),
                    "advice": "Large joint/wrist motion within 10 cm of descent/table height; inspect preview or split move.",
                }
            )
        if closed_gripper and (total_travel > travel_warn_rad or total_rot > rot_warn_deg):
            warnings.append(
                {
                    "kind": "large_motion_with_closed_gripper",
                    "joint_travel_rad": round(total_travel, 3),
                    "flange_rotation_deg": round(total_rot, 1),
                    "advice": "Large wrist/joint swing while holding an object risks slip or fixture sweep.",
                }
            )
        return {
            "arm": arm,
            "joint_travel_rad": round(total_travel, 3),
            "flange_rotation_deg": round(total_rot, 1),
            "tool_z_m": {"start": round(zs[0], 4), "end": round(zs[-1], 4), "min": round(min(zs), 4)},
            "warnings": warnings,
        }

    def validate_flange_trajectory(
        self,
        arm: str,
        poses_xyz_xyzw: Sequence[Sequence[float]],
        *,
        q_start: Sequence[float],
        sample_stride: int = 2,
    ) -> dict[str, Any]:
        """Check continuous IK feasibility along a proposed Cartesian EEF chunk."""
        if not poses_xyz_xyzw:
            return {"valid": False, "reason": "empty_trajectory"}
        indices = sorted(set(list(range(0, len(poses_xyz_xyzw), max(1, sample_stride))) + [len(poses_xyz_xyzw) - 1]))
        q_cur = list(q_start)
        max_pe = 0.0
        max_re = 0.0
        max_jump = 0.0
        for idx in indices:
            pose = poses_xyz_xyzw[idx]
            res = self.solve_flange_ik(arm, pose[:3], pose[3:7], q_seed=q_cur, allow_fallback_seed=False)
            max_pe = max(max_pe, float(res["pos_err_mm"]))
            max_re = max(max_re, float(res["rot_err_deg"]))
            if not res["converged"]:
                return {
                    "valid": False,
                    "reason": f"ik_unreachable_at_step_{idx}",
                    "failed_step": idx,
                    "total_steps": len(poses_xyz_xyzw),
                    "target_flange_xyz_m": [round(float(v), 4) for v in pose[:3]],
                    "pos_err_mm": res["pos_err_mm"],
                    "rot_err_deg": res["rot_err_deg"],
                    "saturated_joints": res.get("saturated_joints", []),
                }
            q_next = list(res["q"])
            step_jump = float(np.max(np.abs(np.asarray(q_next) - np.asarray(q_cur))))
            if step_jump > 0.75:
                return {
                    "valid": False,
                    "reason": f"ik_branch_discontinuity_at_step_{idx}",
                    "failed_step": idx,
                    "total_steps": len(poses_xyz_xyzw),
                    "joint_jump_rad": round(step_jump, 4),
                }
            max_jump = max(max_jump, step_jump)
            q_cur = q_next
        return {
            "valid": True,
            "checked_points": len(indices),
            "max_pos_err_mm": round(max_pe, 4),
            "max_rot_err_deg": round(max_re, 4),
            "max_sampled_joint_jump_rad": round(max_jump, 4),
            "final_q": [round(float(v), 5) for v in q_cur],
        }

    def solve_flange_trajectory(
        self,
        arm: str,
        poses_xyz_xyzw: Sequence[Sequence[float]],
        *,
        q_start: Sequence[float],
        max_step_jump_rad: float = 0.50,
        extra_seeds: Sequence[tuple[str, Sequence[float]]] = (),
    ) -> dict[str, Any]:
        """Solve a full step-by-step continuous joint trajectory for `JOINT_ABS` emission.

        Uses chain seeding first; if a step fails chain IK and `extra_seeds` are supplied,
        attempts multi-seed rescue bounded by `max_step_jump_rad` to preserve smooth motion.
        """
        if not poses_xyz_xyzw:
            return {"valid": False, "reason": "empty_trajectory"}
        q_cur = list(q_start)
        joint_traj: list[list[float]] = []
        max_pe = 0.0
        max_re = 0.0
        max_jump = 0.0
        rescued_steps: list[dict[str, Any]] = []
        for idx, pose in enumerate(poses_xyz_xyzw):
            res = self.solve_flange_ik(arm, pose[:3], pose[3:7], q_seed=q_cur, allow_fallback_seed=False)
            if not res["converged"] and extra_seeds:
                res = self.solve_flange_ik(
                    arm,
                    pose[:3],
                    pose[3:7],
                    q_seed=q_cur,
                    allow_fallback_seed=True,
                    extra_seeds=extra_seeds,
                    max_rescue_jump_rad=max_step_jump_rad,
                )
                if res["converged"] and res.get("seed_used") != "chain":
                    rescued_steps.append(
                        {"step": idx, "seed_used": res["seed_used"], "max_joint_change_rad": res["max_joint_change_rad"]}
                    )
            max_pe = max(max_pe, float(res["pos_err_mm"]))
            max_re = max(max_re, float(res["rot_err_deg"]))
            if not res["converged"]:
                return {
                    "valid": False,
                    "reason": f"ik_unreachable_at_step_{idx}",
                    "failed_step": idx,
                    "total_steps": len(poses_xyz_xyzw),
                    "target_flange_xyz_m": [round(float(v), 4) for v in pose[:3]],
                    "target_flange_quat_xyzw": [round(float(v), 6) for v in pose[3:7]],
                    "pos_err_mm": res["pos_err_mm"],
                    "rot_err_deg": res["rot_err_deg"],
                    "saturated_joints": res.get("saturated_joints", []),
                }
            q_next = list(res["q"])
            step_jump = float(np.max(np.abs(np.asarray(q_next) - np.asarray(q_cur))))
            if step_jump > max_step_jump_rad:
                return {
                    "valid": False,
                    "reason": f"ik_branch_discontinuity_at_step_{idx}",
                    "failed_step": idx,
                    "total_steps": len(poses_xyz_xyzw),
                    "joint_jump_rad": round(step_jump, 4),
                }
            max_jump = max(max_jump, step_jump)
            joint_traj.append([float(v) for v in q_next])
            q_cur = q_next
        out: dict[str, Any] = {
            "valid": True,
            "checked_points": len(joint_traj),
            "max_pos_err_mm": round(max_pe, 4),
            "max_rot_err_deg": round(max_re, 4),
            "max_step_joint_jump_rad": round(max_jump, 4),
            "final_q": [round(float(v), 5) for v in q_cur],
            "joint_trajectory": joint_traj,
        }
        if rescued_steps:
            out["rescued_steps"] = rescued_steps
        return out

    def solve_joint_space_fallback(
        self,
        arm: str,
        target_flange_pose7_ik: Sequence[float],
        *,
        q_start: Sequence[float],
        steps: int = 16,
        T_base_armbase: np.ndarray | None = None,
        max_step_jump_rad: float = 0.50,
        max_total_steps: int = 48,
        extra_seeds: Sequence[tuple[str, Sequence[float]]] = (),
    ) -> dict[str, Any]:
        """Solve a smooth joint-space fallback trajectory delegating multi-seed search to `sira.kinematics_helpers`."""
        q0 = np.asarray(q_start, dtype=np.float64)
        spec = self.arms[arm]
        limits = [(float(lo), float(hi)) for lo, hi in zip(spec.lower, spec.upper)]
        perts: list[list[float]] = [
            [float(s[i] - q0[i]) for i in range(len(q0))] for _, s in extra_seeds if len(s) == len(q0)
        ]
        if len(q0) >= 7:
            for d_roll in (-0.65, 0.65, -1.2, 1.2):
                p = [0.0] * len(q0)
                p[2] = d_roll
                perts.append(p)

        def _ik_adapter(pose: Any, seed: Sequence[float]) -> dict[str, Any]:
            r = self.solve_flange_ik(
                arm, pose[:3], pose[3:7], q_seed=seed, allow_fallback_seed=False, max_rescue_jump_rad=None
            )
            return {
                "ok": bool(r["converged"]),
                "joints": r["q"],
                "pos_error_m": float(r["pos_err_mm"]) / 1000.0,
                "rot_err_deg": float(r["rot_err_deg"]),
                "saturated_joints": r.get("saturated_joints", []),
            }

        fb = joint_space_nullspace_fallback(
            q0.tolist(),
            target_flange_pose7_ik,
            _ik_adapter,
            seed_perturbations=perts,
            nominal_joints=(0.5 * (spec.lower + spec.upper)).tolist(),
            joint_limits=limits,
        )
        if not fb.get("ok") or not fb.get("joints"):
            return {"valid": False, "reason": "joint_space_goal_ik_unreachable"}
        q_goal = np.asarray(fb["joints"], dtype=np.float64)
        max_delta = float(np.max(np.abs(q_goal - q0)))
        n_steps = max(max(4, int(steps)), max(1, int(math.ceil(max_delta / max(0.08, float(max_step_jump_rad))))))
        if n_steps > int(max_total_steps):
            return {
                "valid": False,
                "reason": "joint_space_travel_exceeds_step_budget",
                "required_steps": n_steps,
                "max_joint_change_rad": round(max_delta, 4),
            }
        T_ba = T_base_armbase if T_base_armbase is not None else np.eye(4, dtype=np.float64)
        q_traj: list[list[float]] = []
        flange_poses_base: list[list[float]] = []
        for k in range(1, n_steps + 1):
            qk = q0 + (float(k) / float(n_steps)) * (q_goal - q0)
            q_traj.append([float(v) for v in qk.tolist()])
            T_b = T_ba @ self.flange_fk(arm, qk)
            quat = R.from_matrix(T_b[:3, :3]).as_quat()
            if quat[3] < 0.0:
                quat = -quat
            flange_poses_base.append([float(T_b[0, 3]), float(T_b[1, 3]), float(T_b[2, 3])] + [float(v) for v in quat])
        return {
            "valid": True,
            "planner_mode": "joint_space_fallback",
            "seed_used": fb.get("seed_used"),
            "checked_points": n_steps,
            "max_pos_err_mm": round(float(fb.get("pos_error_m") or 0.0) * 1000.0, 4),
            "max_rot_err_deg": 0.0,
            "max_step_joint_jump_rad": round(max_delta / float(n_steps), 4),
            "final_q": [round(float(v), 5) for v in q_goal.tolist()],
            "joint_trajectory": q_traj,
            "flange_poses_base": flange_poses_base,
        }

    def suggest_base_standoff_for_target(
        self,
        arm: str,
        target_flange_pos_base_m: Sequence[float],
        target_quat_base_xyzw: Sequence[float],
        *,
        tool_offset_m: Sequence[float],
        q_seed: Sequence[float],
        T_base_armbase: np.ndarray | None = None,
        extra_seeds: Sequence[tuple[str, Sequence[float]]] = (),
        max_shift_m: float = 1.15,
    ) -> dict[str, Any] | None:
        """Compute an IK-verified mobile-base standoff delegating ranking to `sira.kinematics_helpers.suggest_base_standoff_from_ik`."""
        T_ba = T_base_armbase if T_base_armbase is not None else np.eye(4, dtype=np.float64)
        R_ba, t_ba = T_ba[:3, :3], T_ba[:3, 3]
        off = np.asarray(tool_offset_m, dtype=np.float64)
        r0 = R.from_quat(np.asarray(target_quat_base_xyzw, dtype=np.float64))
        p_fl0 = np.asarray(target_flange_pos_base_m, dtype=np.float64)
        tc0 = p_fl0 + r0.apply(off)
        y_nom = 0.22 if str(arm).lower() == "left" else -0.22

        cand_list: list[tuple[float, float, float]] = []
        for x_nom in (0.52, 0.44, 0.60):
            dx, dy = float(tc0[0]) - x_nom, float(tc0[1]) - y_nom
            if math.hypot(dx, dy) <= max_shift_m:
                cand_list.append((dx, dy, 0.0))
        ang_deg = math.degrees(math.atan2(float(tc0[1]), max(0.05, float(tc0[0])) if abs(float(tc0[0])) < 0.05 else float(tc0[0])))
        for yaw_deg in (ang_deg, max(-90.0, min(90.0, ang_deg)), -45.0, 45.0, -90.0, 90.0):
            if 5.0 <= abs(yaw_deg) <= 135.0:
                rad = math.radians(yaw_deg)
                c, s = math.cos(rad), math.sin(rad)
                for x_nom in (0.52, 0.44):
                    dx, dy = float(tc0[0]) - (c * x_nom - s * y_nom), float(tc0[1]) - (s * x_nom + c * y_nom)
                    if math.hypot(dx, dy) <= max_shift_m:
                        cand_list.append((dx, dy, rad))

        cand_by_local: dict[tuple[float, float], tuple[float, float, float]] = {}
        for dx, dy, byaw in cand_list:
            c, s = math.cos(byaw), math.sin(byaw)
            tbx = c * (float(tc0[0]) - dx) + s * (float(tc0[1]) - dy)
            tby = -s * (float(tc0[0]) - dx) + c * (float(tc0[1]) - dy)
            cand_by_local[(round(tbx, 4), round(tby, 4))] = (dx, dy, byaw)

        ik_meta: dict[tuple[float, float], dict[str, Any]] = {}

        def _ik_check(tc_local: Sequence[float]) -> dict[str, Any]:
            key = (round(float(tc_local[0]), 4), round(float(tc_local[1]), 4))
            dx, dy, byaw = cand_by_local.get(key, (0.0, 0.0, 0.0))
            r_inv = R.from_euler("z", -byaw, degrees=False)
            p_fl_b = r_inv.as_matrix() @ (p_fl0 - np.array([dx, dy, 0.0], dtype=np.float64))
            r_fl_b = r_inv * r0
            fl_ik_q = R.from_matrix(R_ba.T @ r_fl_b.as_matrix()).as_quat()
            if fl_ik_q[3] < 0.0:
                fl_ik_q = -fl_ik_q
            res = self.solve_flange_ik(
                arm, R_ba.T @ (p_fl_b - t_ba), fl_ik_q, q_seed=q_seed, allow_fallback_seed=True, extra_seeds=extra_seeds, max_rescue_jump_rad=None
            )
            ik_meta[key] = res
            return {"ok": bool(res["converged"]), "cost": float(res["pos_err_mm"]) * 1e-3}

        ranked = suggest_base_standoff_from_ik(
            tc0.tolist(), _ik_check, cand_list[:12], current_base_xy_yaw=(0.0, 0.0, 0.0), max_candidates=1
        )
        best = ranked.get("best_standoff")
        if ranked.get("reachable") and isinstance(best, dict):
            bx, by, byaw = best["base_xy_yaw"]
            tc_new = best["target_in_base_xyz_m"]
            meta = ik_meta.get((round(float(tc_new[0]), 4), round(float(tc_new[1]), 4)), {})
            return {
                "dx_m": round(float(bx), 3),
                "dy_m": round(float(by), 3),
                "dyaw_deg": round(float(math.degrees(byaw)), 1),
                "shift_distance_m": round(float(math.hypot(bx, by)), 3),
                "target_in_shifted_base_xyz_m": [round(float(v), 4) for v in tc_new],
                "ik_verified": True,
                "pos_err_mm": meta.get("pos_err_mm", 0.0),
                "rot_err_deg": meta.get("rot_err_deg", 0.0),
                "seed_used": meta.get("seed_used"),
            }
        if self.body is not None and (float(tc0[2]) < 0.55 or float(tc0[2]) > 1.45):
            return {
                "ik_verified": False,
                "vertical_reach_hint": (
                    "Target Z is low; adjust articulated torso crouch via set_body(lean_deg=..., shoulder_z_m=...) combined with base standoff."
                    if float(tc0[2]) < 0.55
                    else "Target Z is high; raise torso via set_body before retrying."
                ),
                "target_z_m": round(float(tc0[2]), 4),
            }
        return None


def interpolate_pose7(pose_start: Sequence[float], pose_end: Sequence[float], steps: int) -> list[list[float]]:
    """Linear position + SLERP orientation interpolation in `[x, y, z, qx, qy, qz, qw]`."""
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
