"""LADDER single-arm pose buses. Preview and actuation resolve the same TCP targets.
Home restores the measured reset pose. Guarded motion detects encoder stalls.
Receipts count acknowledged ticks. Unknown dispatches require a new reset.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from threading import RLock

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sira.evidencescene_bridge import CalibratedRGBDFrame
from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle, camera_poses_from_frames


@dataclass(frozen=True)
class ArmSample:
    flange: np.ndarray; openness: float; joints: np.ndarray | None; instruction: str; step: int; limit: int; truncated: bool
    def __post_init__(self):
        validate_transform(self.flange)
        if not math.isfinite(self.openness) or not 0 <= self.step <= self.limit: raise ValueError("invalid encoder or episode clock")
        if self.joints is not None and not np.isfinite(self.joints).all(): raise ValueError("non-finite joint encoder")


def validate_transform(pose):
    if pose.shape != (4, 4) or not np.isfinite(pose).all(): raise ValueError("invalid pose")
    rot = pose[:3, :3]
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-4) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rot), 1, atol=1e-4):
        raise ValueError("invalid rigid transform")


def joint_frames(joints, chain):
    """Base-from-link transforms for serial URDF joints with fixed origin roll."""
    frames = [np.eye(4)]
    for angle, (xyz, roll, axis) in zip(joints, chain, strict=True):
        local = np.eye(4); local[:3, 3] = xyz
        local[:3, :3] = (Rotation.from_euler("x", roll) * Rotation.from_euler(axis, angle)).as_matrix()
        frames.append(frames[-1] @ local)
    return frames


_AXIS_COL = {"x": 0, "y": 1, "z": 2}


def solve_urdf_chain_ik(
    target_flange, chain, joint_limits, flange_in_last=None, *,
    q_seed=None, pos_tol_m=0.0035, ang_tol_rad=0.035, min_sigma=0.005,
):
    """Pure-URDF 6-DoF trust-region IK and singularity check over a serial revolute chain."""
    lo, hi = np.array([a for a, _ in joint_limits], float), np.array([b for _, b in joint_limits], float)
    n, fl_local = len(chain), (np.eye(4) if flange_in_last is None else np.asarray(flange_in_last, float))
    az = math.atan2(float(target_flange[1, 3]), float(target_flange[0, 3]))
    seeds = [np.clip(np.asarray(q_seed, float), lo, hi)] if (q_seed is not None and len(q_seed) == n) else []
    for quants in ((0.50, 0.50), (0.30, 0.65), (0.70, 0.35), (0.20, 0.80)):
        s = lo + np.array([quants[i % 2] for i in range(n)], float) * (hi - lo)
        if chain and chain[0][2] == "z":
            s[0] = np.clip(az, lo[0], hi[0])
        seeds.append(np.clip(s, lo, hi))

    def _fk_and_jac(q):
        frames = joint_frames(q, chain)
        cur = frames[-1] @ fl_local
        jac_m = np.zeros((6, n))
        for i, (frame, (_, _, axis)) in enumerate(zip(frames[1:], chain, strict=True)):
            axis_world = frame[:3, _AXIS_COL[axis]]
            jac_m[:3, i] = np.cross(axis_world, cur[:3, 3] - frame[:3, 3])
            jac_m[3:, i] = axis_world
        return cur, jac_m

    def _residual(q):
        cur, _ = _fk_and_jac(q)
        return np.concatenate([cur[:3, 3] - target_flange[:3, 3], 0.25 * Rotation.from_matrix(cur[:3, :3] @ target_flange[:3, :3].T).as_rotvec()])

    def _jacobian(q):
        _, jac_m = _fk_and_jac(q)
        jac_m[3:] *= 0.25
        return jac_m

    best_pe, best_ae, best_q, best_smin, singular_hit = math.inf, math.inf, None, 0.0, None
    for q0 in seeds:
        res = least_squares(_residual, q0, jac=_jacobian, bounds=(lo, hi), ftol=1e-6, xtol=1e-6, gtol=1e-6, max_nfev=35)
        cur, jac_m = _fk_and_jac(res.x)
        pe = float(np.linalg.norm(cur[:3, 3] - target_flange[:3, 3]))
        ae = float(Rotation.from_matrix(cur[:3, :3] @ target_flange[:3, :3].T).magnitude())
        smin = float(np.linalg.svd(jac_m, compute_uv=False)[-1])
        if (pe, ae) < (best_pe, best_ae):
            best_pe, best_ae, best_q, best_smin = pe, ae, res.x, smin
        if pe <= pos_tol_m and ae <= ang_tol_rad:
            if smin >= min_sigma:
                return True, res.x, None, {"pos_err_mm": round(pe * 1e3, 3), "sigma_min": round(smin, 4)}
            singular_hit = smin
    if singular_hit is not None:
        return False, best_q, f"urdf_kinematic_singularity(sigma_min={singular_hit:.4f}<{min_sigma})", {"pos_err_mm": round(best_pe * 1e3, 3), "sigma_min": round(singular_hit, 4)}
    return False, best_q, f"urdf_ik_unreachable(pos_err_mm={best_pe * 1e3:.2f},ang_err_deg={math.degrees(best_ae):.2f})", {"pos_err_mm": round(best_pe * 1e3, 3), "sigma_min": round(best_smin, 4)}


def pose_distance(a, b):
    return np.linalg.norm(a[:3, 3] - b[:3, 3]), Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude()


def link_capsule(frame, start, end, radius):
    """Transform a pair of link-local metric endpoints to the sensor base frame."""
    points = np.asarray((start, end)) @ frame[:3, :3].T + frame[:3, 3]
    return {"p0_xyz_m": points[0].tolist(), "p1_xyz_m": points[1].tolist(), "radius_m": radius}


def calibrated_frame(name, rgb, depth, intrinsics, transform, *, mount, far_plane_is_free_space=False):
    rgb, depth, k, pose = map(np.asarray, (rgb, depth, intrinsics, transform))
    if depth.ndim != 2 or not depth.size or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8 or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError(f"invalid RGB-D pair: {name}")
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"invalid intrinsics: {name}")
    validate_transform(pose)
    h, w = depth.shape
    return CalibratedRGBDFrame(
        camera_id=name, rgb_u8=rgb, depth_m=depth, intrinsics_3x3=k, world_from_camera_4x4=pose,
        mount=mount, fovy_deg=math.degrees(2 * math.atan(h / (2 * k[1, 1]))), aspect=w / h,
        far_plane_is_free_space=bool(far_plane_is_free_space),
    )


class _Limit(ValueError): pass
class _Stopped(RuntimeError): pass


def _ratio(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise _Limit("ratio outside [0, 1]")
    return float(value)


def _count(value):
    if type(value) is not int or not 1 <= value <= 100:
        raise _Limit("step count outside [1, 100]")
    return value


class SingleArmDriver:
    def __init__(self, spec: EmbodimentSpec, *, offset_m, max_step_m, jaw_axis_in_flange, binary_gripper=False, urdf_chain=None, joint_limits=None, flange_in_last=None):
        self._spec, self._offset, self._max_step = spec, offset_m, max_step_m
        self._jaw_axis_in_flange, self._binary_gripper = np.asarray(jaw_axis_in_flange, dtype=float), binary_gripper
        self._urdf_chain, self._joint_limits, self._flange_in_last = urdf_chain, joint_limits, flange_in_last
        self._lock = RLock()
        self._state = None
        self._ledger = {}
        self._episode = 0
        self._uncertain = False

    def get_embodiment_spec(self):
        return self._spec

    def get_episode_identity(self):
        return getattr(self, "_confirmed_episode", None)

    def reset(self, task_id, seed=0):
        with self._lock:
            self._state, self._confirmed_episode, self._backend_episode = None, None, None
            self._uncertain = True
            state = self._reset_bus(task_id, seed)
            if state.step != 0:
                raise ValueError("bus did not reset its clock")
            self._confirmed_episode = self._backend_episode
            self._home = self._tcp(state)
            self._neutral_jaw_axis_yaw_rad = self._jaw_yaw(self._home[:3, :3])
            self._grip = float(np.clip(state.openness, 0, 1))
            if self._binary_gripper:
                self._grip = float(self._grip >= 0.5)
            self._state = state
            self._uncertain = False
            self._episode += 1
            return state.instruction

    def _jaw_yaw(self, flange_rotation):
        x, y, _ = flange_rotation @ self._jaw_axis_in_flange
        return math.atan2(y, x) if math.hypot(x, y) > 1e-8 else None

    def _tcp(self, state):
        tcp = state.flange.copy()
        tcp[:3, 3] += tcp[:3, 2] * self._offset
        return tcp

    def _require_state(self):
        if self._state is None or self._uncertain:
            raise RuntimeError("fresh simulator reset required")
        return self._state

    def _robot_link_capsules(self, state): return ()

    def read_raw_sensors(self):
        with self._lock:
            if self._uncertain and self._state is not None:
                return RawSensorBundle(self._state.instruction, self._state.step, 0, hardware_alarms=("unconfirmed_bus_state",))
            state = self._require_state()
            ts_ns, clk = round(state.step * 1_000_000_000 / self._spec.control_hz), f"sim_clock:{self._episode}"
            frames = tuple(replace(f, sensor_clock_id=clk, observation_ns=ts_ns) for f in self._frames(state))
            tcp = self._tcp(state)
            parents = {f.camera_id: self._spec.arms[0] for f in frames if getattr(f, "mount", None) == "wrist"} if len(self._spec.arms) == 1 else {}
            return RawSensorBundle(
                instruction=state.instruction, step_id=state.step, sensor_timestamp_ns=ts_ns, sensor_clock_id=clk,
                remaining_steps=0 if state.truncated else state.limit - state.step,
                joints_by_arm={} if state.joints is None else {"arm": state.joints.tolist()},
                eef_poses_by_arm={"arm": {"xyz_m": tcp[:3, 3].tolist(), "rot_3x3": tcp[:3, :3].tolist(), "yaw_rad": self._jaw_yaw(tcp[:3, :3]), "neutral_jaw_axis_yaw_rad": self._neutral_jaw_axis_yaw_rad, "jaw_symmetry_period_rad": self._spec.jaw_symmetry_period_rad}},
                gripper_widths_by_arm={"arm": state.openness * self._spec.max_jaw_width_m},
                frames=frames, camera_poses=camera_poses_from_frames(frames, self._spec.frame_id, parents),
                robot_link_capsules_world=self._robot_link_capsules(state),
                extra_proprioception={"gripper_openness_ratio": round(state.openness, 4), "episode_truncated": state.truncated},
            )

    def verify_episode(self):
        with self._lock:
            state = self._require_state()
            return {**self._verification(), "evidence_source": self._spec.evidence_source, "episode_steps_used": state.step, "max_episode_steps": state.limit}

    def _bounds(self, xyz):
        for axis, v in zip("xyz", xyz, strict=True):
            low, high = self._spec.workspace_bounds_m[axis]
            if not low <= v <= high:
                raise _Limit(f"{axis} outside [{low}, {high}]")

    def _gripper_is_empty_open(self) -> bool:
        return bool(self._state is not None and float(self._grip) >= 0.5 and float(self._state.openness) >= 0.75)

    def _waypoints(self, raw, *, exact_orientation=False, allow_jaw_symmetry=None):
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError("expected nonempty waypoints")
        rotation = self._tcp(self._state)[:3, :3]
        has_ik = self._urdf_chain is not None and self._joint_limits is not None
        q_seed = (self._state.joints if self._state is not None else None) if has_ik else None
        sym_pi = math.isclose(self._spec.jaw_symmetry_period_rad or 0.0, math.pi, rel_tol=0, abs_tol=1e-6)
        poses, twin_used = [], False
        for waypoint in raw:
            flags = waypoint if isinstance(waypoint, dict) else {}
            can_fold = not (exact_orientation or flags.get("exact_orientation")) and False not in (allow_jaw_symmetry, flags.get("allow_jaw_symmetry"))
            xyz, yaw, explicit_rot, fold_elig = self._waypoint_fields(waypoint)
            self._bounds(xyz)
            if yaw is not None and explicit_rot is None:
                if self._neutral_jaw_axis_yaw_rad is None:
                    raise _Limit("reset jaw axis has no base XY projection")
                use_pi = sym_pi and can_fold
                period = math.pi if use_pi else 2.0 * math.pi
                delta = (yaw - self._neutral_jaw_axis_yaw_rad + 0.5 * period) % period - 0.5 * period
                rotation = Rotation.from_euler("z", delta).as_matrix() @ self._home[:3, :3]
            orientations = [explicit_rot if explicit_rot is not None else rotation]
            if explicit_rot is not None and sym_pi and can_fold and (fold_elig or allow_jaw_symmetry is True):
                orientations.append(explicit_rot @ np.diag([-1., -1., 1.]))
                orientations.sort(key=lambda r: Rotation.from_matrix(r @ rotation.T).magnitude())
            for candidate in orientations:
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = candidate, xyz
                if has_ik:
                    flange = pose.copy()
                    flange[:3, 3] -= candidate[:, 2] * self._offset
                    ok, solution, reason, _ = solve_urdf_chain_ik(flange, self._urdf_chain, self._joint_limits, self._flange_in_last, q_seed=q_seed)
                    if not ok:
                        continue
                    q_seed = solution
                twin_used |= explicit_rot is not None and candidate is not explicit_rot
                rotation = candidate
                break
            else:
                raise _Limit(reason)
            poses.append(pose)
        self._last_twin_used = twin_used
        return poses

    def _canonical_axes_to_flange_rot(self, can_rot):
        # Map canonical tool frame (+Z=approach, +X=jaw_open) onto driver flange frame (+Z=approach, jaw_axis_in_flange=jaw_open).
        jf = np.asarray(self._jaw_axis_in_flange, dtype=np.float64)
        z_f = np.array([0.0, 0.0, 1.0])
        x_f = jf / max(1e-9, float(np.linalg.norm(jf)))
        y_f = np.cross(z_f, x_f)
        return can_rot @ np.column_stack([x_f, y_f, z_f]).T

    def _waypoint_fields(self, waypoint):
        explicit_rot, fold_elig = None, False
        if isinstance(waypoint, dict):
            exact_o = bool(waypoint.get("exact_orientation", False))
            allow_s = waypoint.get("allow_jaw_symmetry")
            p4 = waypoint.get("pose_4x4") if waypoint.get("pose_4x4") is not None else waypoint.get("se3_4x4")
            if p4 is not None:
                xyz, yaw, rot, base_f = self._waypoint_fields(p4)
                eff_f = False if (exact_o or allow_s is False) else (True if allow_s is True else base_f)
                return xyz, yaw, rot, eff_f
            xyz = waypoint.get("xyz_m", waypoint.get("xyz", waypoint.get("position")))
            yaw = waypoint.get("yaw_rad")
            r3, orient = waypoint.get("rot_3x3"), waypoint.get("orientation")
            if r3 is not None:
                mat = np.eye(4)
                mat[:3, :3] = np.asarray(r3, dtype=np.float64)
                validate_transform(mat)
                explicit_rot = mat[:3, :3]
                fold_elig = bool(allow_s is True and not exact_o)
            elif isinstance(orient, dict) and isinstance(xyz, (list, tuple)) and len(xyz) == 3:
                app = orient.get("approach_axis_xyz")
                if not (isinstance(app, (list, tuple)) and len(app) == 3):
                    raise _Limit("invalid waypoint orientation axes")
                z_ax = np.asarray(app, dtype=np.float64)
                if not np.isfinite(z_ax).all() or float(np.linalg.norm(z_ax)) <= 1e-9:
                    raise _Limit("invalid waypoint orientation axes")
                z_ax = z_ax / float(np.linalg.norm(z_ax))
                raw_j = orient.get("jaw_open_axis_xyz") or orient.get("jaw_axis_xyz")
                r_ax = np.asarray(raw_j[:3], dtype=np.float64) if (isinstance(raw_j, (list, tuple)) and len(raw_j) >= 3) else np.array([1.0, 0.0, 0.0] if abs(z_ax[0]) < 0.9 else [0.0, 1.0, 0.0])
                x_ax = r_ax - float(np.dot(r_ax, z_ax)) * z_ax
                if float(np.linalg.norm(x_ax)) <= 1e-9:
                    r_ax = np.array([0.0, 1.0, 0.0] if abs(z_ax[1]) < 0.9 else [1.0, 0.0, 0.0])
                    x_ax = r_ax - float(np.dot(r_ax, z_ax)) * z_ax
                x_ax = x_ax / max(1e-9, float(np.linalg.norm(x_ax)))
                can_r = np.column_stack([x_ax, np.cross(z_ax, x_ax), z_ax])
                if orient.get("roll_rad") is not None:
                    can_r = can_r @ Rotation.from_euler("z", float(orient["roll_rad"])).as_matrix()
                explicit_rot = self._canonical_axes_to_flange_rot(can_r)
                fold_elig = False if (exact_o or allow_s is False) else (True if allow_s is True else self._gripper_is_empty_open())
        elif isinstance(waypoint, (list, tuple)) and len(waypoint) in (3, 4):
            if len(waypoint) == 4 and isinstance(waypoint[0], (list, tuple)):
                matrix = np.asarray(waypoint)
                if matrix.dtype.kind not in "iuf":
                    raise _Limit("non-numeric waypoint transform")
                validate_transform(matrix)
                if float(matrix[2, 2]) >= 1.0 - 1e-4:
                    x, y = matrix[:2, 0]
                    if math.hypot(x, y) <= 1e-8:
                        raise _Limit("waypoint jaw axis has no base XY projection")
                    return matrix[:3, 3], math.atan2(y, x), None, False
                return matrix[:3, 3].tolist(), None, self._canonical_axes_to_flange_rot(matrix[:3, :3]), self._gripper_is_empty_open()
            xyz = waypoint[:3]
            yaw = waypoint[3] if len(waypoint) == 4 else None
        else:
            raise ValueError("expected a TCP waypoint")
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            raise ValueError("expected three TCP coordinates")
        values = xyz if yaw is None else (*xyz, yaw)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise _Limit("non-finite or invalid waypoint")
        return xyz, yaw, explicit_rot, fold_elig

    def _tick(self, tcp, grip):
        state = self._state
        if state.truncated or state.step >= state.limit:
            raise _Stopped("episode ended")
        flange = tcp.copy()
        flange[:3, 3] -= flange[:3, 2] * self._offset
        try:
            next_state = self._send(flange, grip)
            if (
                next_state.step != state.step + 1
                or next_state.instruction != state.instruction
                or next_state.limit != state.limit
            ):
                raise RuntimeError("bus episode or clock changed")
        except Exception as exc:
            self._uncertain = True
            raise RuntimeError("simulator acknowledgement unavailable") from exc
        self._state, self._grip = next_state, grip

    def _move(self, target, speed, guard):
        start = self._tcp(self._state)
        delta = target[:3, 3] - start[:3, 3]
        rotvec = Rotation.from_matrix(target[:3, :3] @ start[:3, :3].T).as_rotvec()
        distance, angle = float(np.linalg.norm(delta)), float(np.linalg.norm(rotvec))
        pos_tol = max(1e-4, float(self._spec.steady_state_pos_tol_m))
        ang_tol = max(1e-3, float(self._spec.steady_state_ang_tol_rad))
        settle_budget = max(1, int(self._spec.arm_settle_ticks))
        ticks = max(1, math.ceil(1.5 * max(distance / self._max_step, angle / 0.25) / speed))
        prev_actual, prev_cmd, last_settle_err, stalled = start.copy(), start.copy(), math.inf, 0
        for tick in range(1, ticks + settle_budget + 1):
            u = min(1.0, tick / ticks)
            t = u * u * (3 - 2 * u)
            pose = np.eye(4)
            pose[:3, 3] = start[:3, 3] + t * delta
            pose[:3, :3] = Rotation.from_rotvec(t * rotvec).as_matrix() @ start[:3, :3]
            self._tick(pose, self._grip)
            actual = self._tcp(self._state)
            linear, angular = pose_distance(target, actual)
            if tick >= ticks and linear <= pos_tol and angular <= ang_tol:
                return
            lag_pos, lag_ang = pose_distance(pose, actual)
            step_pos, step_ang = pose_distance(actual, prev_actual)
            cmd_pos, cmd_ang = pose_distance(pose, prev_cmd)
            if tick < ticks:
                lagging = lag_pos > pos_tol or lag_ang > ang_tol
                arrested = step_pos <= max(1e-4, 0.15 * cmd_pos) and step_ang <= max(1e-3, 0.15 * cmd_ang)
                stalled = stalled + 1 if (lagging and arrested) else 0
            else:
                settle_err = max(linear / pos_tol, angular / ang_tol)
                stalled = stalled + 1 if settle_err >= last_settle_err - 0.01 else 0
                last_settle_err = settle_err
            if guard == "stop_on_stall" and stalled >= 4 and (linear > pos_tol or angular > ang_tol):
                raise _Stopped("encoder_stall")
            prev_actual, prev_cmd = actual.copy(), pose.copy()
        raise _Stopped("target_not_reached")

    def _execute(self, cmd, telemetry):
        p = cmd.payload
        if p.get("arm", "arm") != "arm":
            raise ValueError("unknown arm")
        def resolved_waypoints(raw):
            poses = self._waypoints(raw, exact_orientation=bool(p.get("exact_orientation", False)), allow_jaw_symmetry=p.get("allow_jaw_symmetry"))
            rot = poses[-1][:3, :3]
            yaw = self._jaw_yaw(rot)
            telemetry.update(jaw_symmetry_period_rad=self._spec.jaw_symmetry_period_rad,
                             resolved_yaw_rad=None if yaw is None else round(yaw, 5),
                             resolved_rot_3x3=rot.round(6).tolist(), jaw_symmetry_twin_used=self._last_twin_used)
            return poses

        if cmd.kind == "preview_motion":
            resolved_waypoints(p.get("waypoints_xyz_m"))
            telemetry["checks"] = ["workspace_bounds", "urdf_ik"] if self._urdf_chain is not None and self._joint_limits is not None else ["workspace_bounds"]
            return
        if cmd.kind in ("move_arms", "go_home"):
            guard = p.get("guard_mode", "none")
            if guard == "gentle_contact":
                guard = "stop_on_stall"
                telemetry["guard_fallback"] = guard
            if guard not in ("none", "stop_on_stall"):
                raise ValueError("unsupported guard; no force sensor on bus")
            speed = _ratio(p.get("max_speed_scale", 1.0))
            if speed == 0:
                raise _Limit("zero motion speed")
            if cmd.kind == "move_arms":
                by_arm = p.get("waypoints_by_arm")
                if not isinstance(by_arm, dict) or set(by_arm) != {"arm"}:
                    raise ValueError("expected only arm waypoints")
                poses = resolved_waypoints(by_arm["arm"])
            else:
                self._bounds(self._home[:3, 3])
                poses = [self._home]
            for pose in poses:
                self._move(pose, speed, guard)
        elif cmd.kind in ("hold", "set_gripper"):
            grip, pose = self._grip, self._tcp(self._state)
            if cmd.kind == "hold":
                for _ in range(_count(p.get("steps", 1))):
                    self._tick(pose, grip)
                return
            if ("open_ratio" in p) == ("preset" in p):
                raise ValueError("supply one gripper target")
            if "open_ratio" in p:
                grip = _ratio(p["open_ratio"])
                if self._binary_gripper:
                    grip = float(grip >= 0.5)
                    telemetry.update(quantized_binary_gripper=True, applied_open_ratio=grip)
            elif p["preset"] in ("open", "close", "pinch", "wrap"):
                grip = float(p["preset"] == "open")
            else:
                raise ValueError("unsupported gripper preset")
            min_ticks = _count(p["hold_steps"]) if "hold_steps" in p else 1
            max_ticks = max(min_ticks, int(self._spec.gripper_settle_ticks))
            g_tol = max(0.005, float(self._spec.gripper_tol_ratio))
            hist, completion = [], "tick_budget_reached"
            for tick_i in range(1, max_ticks + 1):
                self._tick(pose, grip)
                cur_o = float(self._state.openness)
                hist.append(cur_o)
                if tick_i >= min_ticks:
                    if abs(cur_o - grip) <= g_tol:
                        completion = "target_reached"
                        break
                    if len(hist) >= 3 and max(abs(hist[-1] - hist[-2]), abs(hist[-2] - hist[-3])) < 0.004:
                        completion = "contact_arrested"
                        break
            telemetry.update(gripper_completion=completion, measured_openness_ratio=round(float(self._state.openness), 4))
        else:
            raise ValueError("unsupported primitive")

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        with self._lock:
            cid = cmd.command_id
            start = self._state.step if self._state else 0
            key = json.dumps([cmd.kind, dict(cmd.payload)], sort_keys=True)
            if cid in self._ledger:
                episode, previous, receipt = self._ledger[cid]
                if episode != self._episode:
                    return ActuatorReceipt(False, "error", cid, telemetry={"reason": "stale_episode_command"})
                if previous == key:
                    return receipt
                return ActuatorReceipt(False, "error", cid, telemetry={"reason": "command_id_conflict"})
            if self._state is None or self._uncertain:
                return ActuatorReceipt(False, "unknown", cid, telemetry={"reason": "reset_required"})
            limit, details = None, {}
            try:
                self._execute(cmd, details)
                status = "done"
            except (ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
                details["reason"] = str(exc)
                if self._uncertain:
                    status = "unknown"
                elif isinstance(exc, _Limit):
                    status, limit = "limit_refusal", str(exc)
                elif isinstance(exc, _Stopped) and str(exc) == "encoder_stall":
                    status = "halted_contact"
                else:
                    status = "error"
            receipt = ActuatorReceipt(
                status == "done", status, cid, self._state.step - start, limit, details
            )
            if cid:
                self._ledger[cid] = (self._episode, key, receipt)
            return receipt

    def query_command_status(self, command_id: str) -> dict:
        cid = str(command_id or "").strip()
        with self._lock:
            rec = self._ledger.get(cid)
            if rec is None: return {"command_id": cid, "found": False, "ok": False, "status": "not_found", "physical_steps": 0, "violated_limit": None, "telemetry": {}}
            ep, _k, receipt = rec
            if ep != self._episode:
                return {"command_id": cid, "found": True, "ok": False, "status": "stale_episode_command", "physical_steps": receipt.physical_steps, "violated_limit": receipt.violated_limit, "telemetry": {**dict(receipt.telemetry or {}), "reason": "stale_episode_command", "recorded_episode": ep, "current_episode": self._episode}}
            out = receipt.to_dict(); out.setdefault("violated_limit", None); out.setdefault("telemetry", {})
            return {**out, "command_id": cid, "found": True}
