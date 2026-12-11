"""Plane-1 thin RobotDriver for LADDER SimplerEnv-Long (WidowX 250S in ManiSkill 3 / SAPIEN 3).

Strictly implements ONLY the 5-method `RobotDriver` interface (AGENTS.md §2):
  - `get_embodiment_spec()` -> pure WidowX 250S physical manifest
  - `reset(task_id, seed)` -> resets SimplerEnv with `expose_privileged=False`
  - `read_raw_sensors()` -> calibrated RGB-D frame + proprioception + arm link capsules
  - `step_actuators(cmd)` -> atomic C1 waypoint / gripper / home / hold primitives + bounds interlock
  - `verify_episode()` -> harness-isolated post-episode `evaluate()` check

ZERO custom MCP servers, ZERO manipulation macros, ZERO vision models, ZERO strategy prompts.
"""
from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

from sira.robot_driver import (
    ActuatorCommand,
    ActuatorReceipt,
    EmbodimentSpec,
    RawSensorBundle,
    camera_poses_from_frames,
)
from ._ladder_arm import solve_urdf_chain_ik
from .ladder_robotarena_driver import _ARM_CHAIN, _WIDOWX_FLANGE_IN_GRIPPER, _WIDOWX_LIMITS

WORKSPACE_BOUNDS_M: dict[str, list[float]] = {
    "x": [-0.35, 0.55],
    "y": [-0.35, 0.35],
    "z": [0.006, 0.40],
}
# Physical WidowX 250S URDF TCP calibration: bottom finger tip contacts table at ee_gripper_link z=0.0158m;
# finger-pad grasp center (canonical TCP) sits 0.010m below ee_gripper_link (6mm above bottom tip edge).
TOOL_OFFSET_Z_M = 0.010
MAX_JAW_WIDTH_M = 0.075
HOME_TIP_XYZ_M = (0.14, 0.00, 0.28)
# Physical WidowX 250S URDF calibration: at neutral `base_rot` (wrist_delta=0), left/right fingers
# separate along +Y (+pi/2 rad in base_link XY). Commanded `yaw_rad` uses canonical jaw-opening axis yaw.
NEUTRAL_JAW_AXIS_YAW_RAD = math.pi / 2.0


def _jaw_yaw_to_wrist_delta(jaw_yaw_rad: float) -> float:
    """Map canonical jaw-opening axis yaw into symmetric parallel-jaw wrist delta within [-pi/2, pi/2]."""
    delta = float(jaw_yaw_rad) - NEUTRAL_JAW_AXIS_YAW_RAD
    while delta > math.pi / 2.0:
        delta -= math.pi
    while delta < -math.pi / 2.0:
        delta += math.pi
    return max(-1.65, min(1.65, delta))


def _resolve_parallel_jaw_yaw(jaw_yaw_rad: float) -> float:
    ang = _jaw_yaw_to_wrist_delta(jaw_yaw_rad) + NEUTRAL_JAW_AXIS_YAW_RAD
    return float(math.atan2(math.sin(ang), math.cos(ang)))


def _check_approach_tilt(ax: float, ay: float, az: float, base_rot: Any = None) -> str | None:
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if not math.isfinite(norm) or norm <= 1e-8 or az >= 0.0:
        return "non_planar_tilt_unsupported"
    theta_app = math.atan2(math.hypot(ax, ay), -az)
    if theta_app <= 0.015:
        return None
    if base_rot is not None:
        bx, by, bz = float(base_rot[0][2]), float(base_rot[1][2]), float(base_rot[2][2])
        if bz < -1e-6 and abs(theta_app - math.atan2(math.hypot(bx, by), -bz)) <= 0.065:
            return None
    return "non_planar_tilt_unsupported"


def _check_waypoint_tilt(wp: Any, base_rot: Any = None) -> str | None:
    if isinstance(wp, Mapping):
        p4 = wp.get("pose_4x4") if wp.get("pose_4x4") is not None else wp.get("se3_4x4")
        if p4 is not None:
            return _check_waypoint_tilt(p4, base_rot)
        r3, orient = wp.get("rot_3x3"), wp.get("orientation")
        if isinstance(orient, Mapping):
            app = orient.get("approach_axis_xyz")
            if isinstance(app, Sequence) and len(app) >= 3:
                return _check_approach_tilt(float(app[0]), float(app[1]), float(app[2]), base_rot)
        elif isinstance(r3, Sequence) and len(r3) == 3 and all(isinstance(r, Sequence) and len(r) == 3 for r in r3):
            return _check_approach_tilt(float(r3[0][2]), float(r3[1][2]), float(r3[2][2]), base_rot)
    elif isinstance(wp, Sequence) and not isinstance(wp, (str, bytes)):
        if len(wp) == 4 and all(isinstance(r, Sequence) and not isinstance(r, (str, bytes)) and len(r) == 4 for r in wp):
            return _check_approach_tilt(float(wp[0][2]), float(wp[1][2]), float(wp[2][2]), base_rot)
    return None


def _extract_waypoint(wp: Any, default_yaw: float) -> tuple[list[float], float]:
    if isinstance(wp, Mapping):
        p4 = wp.get("pose_4x4") if wp.get("pose_4x4") is not None else wp.get("se3_4x4")
        if p4 is not None:
            return _extract_waypoint(p4, default_yaw)
        xyz = wp.get("xyz_m") or wp.get("xyz") or wp.get("position")
        if not isinstance(xyz, Sequence) or len(xyz) < 3:
            raise ValueError(f"Invalid waypoint dict: {wp!r}")
        r3, orient = wp.get("rot_3x3"), wp.get("orientation")
        if isinstance(orient, Mapping):
            jaw = orient.get("jaw_open_axis_xyz") or orient.get("jaw_axis_xyz")
            yaw = math.atan2(float(jaw[1]), float(jaw[0])) if (isinstance(jaw, Sequence) and len(jaw) >= 2 and math.hypot(float(jaw[0]), float(jaw[1])) > 1e-6) else float(default_yaw)
            return [float(xyz[0]), float(xyz[1]), float(xyz[2])], yaw
        if isinstance(r3, Sequence) and len(r3) == 3 and all(isinstance(r, Sequence) and len(r) == 3 for r in r3):
            return [float(xyz[0]), float(xyz[1]), float(xyz[2])], math.atan2(float(r3[1][0]), float(r3[0][0]))
        yaw = float(wp["yaw_rad"]) if wp.get("yaw_rad") is not None else float(default_yaw)
        return [float(xyz[0]), float(xyz[1]), float(xyz[2])], yaw
    if isinstance(wp, Sequence) and not isinstance(wp, (str, bytes)):
        if len(wp) == 4 and all(isinstance(r, Sequence) and not isinstance(r, (str, bytes)) and len(r) == 4 for r in wp):
            xyz = [float(wp[0][3]), float(wp[1][3]), float(wp[2][3])]
            yaw = math.atan2(float(wp[1][0]), float(wp[0][0]))
            return xyz, yaw
        if len(wp) >= 3:
            yaw = float(wp[3]) if len(wp) >= 4 else float(default_yaw)
            return [float(wp[0]), float(wp[1]), float(wp[2])], yaw
    raise ValueError(f"Invalid waypoint format: {wp!r}")


def _check_bounds(xyz: Sequence[float]) -> str | None:
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return "non_finite_waypoint"
    if not (WORKSPACE_BOUNDS_M["x"][0] <= x <= WORKSPACE_BOUNDS_M["x"][1]):
        return f"x={x:.4f} outside {WORKSPACE_BOUNDS_M['x']}"
    if not (WORKSPACE_BOUNDS_M["y"][0] <= y <= WORKSPACE_BOUNDS_M["y"][1]):
        return f"y={y:.4f} outside {WORKSPACE_BOUNDS_M['y']}"
    if not (WORKSPACE_BOUNDS_M["z"][0] <= z <= WORKSPACE_BOUNDS_M["z"][1]):
        return f"z={z:.4f} outside {WORKSPACE_BOUNDS_M['z']}"
    return None


class LadderSimplerDriver:
    """Pure Plane-1 5-method RobotDriver for SimplerEnv-Long (WidowX 250S)."""

    _SINGLE_ENV_CLS: Any = None

    def __init__(
        self,
        *,
        ladder_repo_root: str | Path | None = None,
        default_task: str = "all1_plate",
        default_seed: int = 0,
    ) -> None:
        env_root = os.environ.get("LADDER_REPO_ROOT")
        repo = Path(ladder_repo_root) if ladder_repo_root else (
            Path(env_root) if env_root else (Path(tempfile.gettempdir()) / "ladder-repo")
        )
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        build_py = repo / "build_support" / "python"
        if build_py.exists() and str(build_py) not in sys.path:
            sys.path.insert(0, str(build_py))

        import gymnasium as gym
        import numpy as np
        import scipy.spatial.transform as st
        from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame
        from ladder.components.inference.api.client.plugin.system import observation_dict
        from ladder.components.inference.api.core.action import EndEffectorPoseAction, ManipulatorAction
        from ladder.components.inference.robots.simpler import env_builder as _eb  # noqa: F401
        from ladder.components.inference.robots.simpler.simpler_env import SimplerEnv, SimplerEnvConfig
        from mani_skill.utils.structs.types import SimConfig

        if LadderSimplerDriver._SINGLE_ENV_CLS is None:
            class _CpuPhysxSimplerEnv(SimplerEnv):
                def _create_env(self_inner) -> Any:
                    c = self_inner.config
                    return gym.make(
                        c.env_name.replace("-v0", "-v1"),
                        num_envs=c.n_envs,
                        obs_mode=("rgb+depth+segmentation" if c.publish_depth else "rgb+segmentation")
                        if c.render_images
                        else "none",
                        sim_backend="cpu" if c.n_envs == 1 else "gpu",
                        control_mode=c.control_mode,
                        max_episode_steps=c.max_episode_steps if c.max_episode_steps > 0 else None,
                        sim_config=SimConfig(sim_freq=c.sim_freq, control_freq=c.control_freq),
                        n_layouts=c.episode_layouts if c.episode_layouts is not None else 24,
                    )

            LadderSimplerDriver._SINGLE_ENV_CLS = _CpuPhysxSimplerEnv

        self._np = np
        self._st = st
        self._CalibratedRGBDFrame = CalibratedRGBDFrame
        self._observation_dict = observation_dict
        self._EndEffectorPoseAction = EndEffectorPoseAction
        self._ManipulatorAction = ManipulatorAction
        self._SimplerEnv = LadderSimplerDriver._SINGLE_ENV_CLS
        self._SimplerEnvConfig = SimplerEnvConfig

        self._spec = EmbodimentSpec(
            embodiment_id="widowx_250s",
            frame_id="base_link",
            arms=("arm",),
            arm_dof=6,
            effector_dof_per_arm=1,
            has_mobile_base=False,
            has_torso=False,
            has_head=False,
            cameras=("main",),
            workspace_bounds_m={k: list(v) for k, v in WORKSPACE_BOUNDS_M.items()},
            preferred_reach_range_m=(0.22, 0.44),
            max_jaw_width_m=MAX_JAW_WIDTH_M,
            jaw_symmetry_period_rad=math.pi,
            evidence_source="simulator",
            control_hz=5.0,
            steady_state_pos_tol_m=0.008,
            steady_state_ang_tol_rad=0.08,
            arm_settle_ticks=12,
            gripper_settle_ticks=12,
        )
        self._envs_cache: dict[str, Any] = {}
        self._env: Any = None
        self._obs: Any = None
        self._current_task: str = ""
        self._instruction: str = ""
        self._base_rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        self._target_tip = np.array(HOME_TIP_XYZ_M, dtype=np.float64)
        self._target_yaw: float = NEUTRAL_JAW_AXIS_YAW_RAD
        self._wrist_delta_rad: float = 0.0
        self._gripper_cmd: float = 1.0
        self._episode_steps: int = 0
        self._max_episode_steps: int = 200
        self.reset(default_task, seed=default_seed)

    def _get_or_create_env(self, task_stem: str) -> Any:
        stem = task_stem.replace("-v0", "").replace("-v1", "")
        if stem not in self._envs_cache:
            if len(self._envs_cache) >= 1:
                old_k, old_env = next(iter(self._envs_cache.items()))
                try:
                    old_env._env.close()
                except Exception:
                    pass
                del self._envs_cache[old_k]
                gc.collect()
            cfg = self._SimplerEnvConfig(
                env_name=f"{stem}-v0",
                robot_name="widowx",
                scene_name="bridge_table_1_v1",
                rgb_overlay_path="",
                raytracing=False,
                max_episode_steps=0,
                sim_freq=500,
                control_freq=int(self._spec.control_hz),
                n_envs=1,
                episode_layouts=24,
                expose_privileged=False,
                publish_depth=True,
                render_images=True,
                control_mode="arm_pd_ee_target_base_pose_gripper_pd_joint_pos",
            )
            assert not cfg.expose_privileged, "Privileged simulator state MUST remain disabled"
            self._envs_cache[stem] = self._SimplerEnv(cfg)
        return self._envs_cache[stem]

    def close(self) -> None:
        for env in self._envs_cache.values():
            try:
                env._env.close()
            except Exception:
                pass
        self._envs_cache.clear()

    def _tip_position(self) -> Any:
        pose = self._np.asarray(self._obs.state.eef_pose, dtype=self._np.float64)
        return pose[:3, 3] + self._np.array([0.0, 0.0, -TOOL_OFFSET_Z_M], dtype=self._np.float64)

    def _canonical_tool_rot(self) -> Any:
        pose = self._np.asarray(self._obs.state.eef_pose, dtype=self._np.float64)[:3, :3]
        base_r = getattr(self, "_base_rot", None)
        if base_r is None:
            return pose
        j_loc = self._np.asarray(base_r, dtype=self._np.float64).T @ self._np.array([0.0, 1.0, 0.0], dtype=self._np.float64)
        jx, jy = float(j_loc[0]), float(j_loc[1])
        jn = math.hypot(jx, jy)
        if jn <= 1e-8:
            return pose
        x_f = self._np.array([jx / jn, jy / jn, 0.0], dtype=self._np.float64)
        z_f = self._np.array([0.0, 0.0, 1.0], dtype=self._np.float64)
        return pose @ self._np.column_stack([x_f, self._np.cross(z_f, x_f), z_f])

    def _measured_jaw_yaw(self) -> float:
        pose = self._np.asarray(self._obs.state.eef_pose, dtype=self._np.float64)
        jaw_xy = pose[:3, :3] @ (self._base_rot.T @ self._np.array([0.0, 1.0, 0.0], dtype=self._np.float64))
        if math.hypot(float(jaw_xy[0]), float(jaw_xy[1])) <= 1e-8:
            return float(self._target_yaw)
        return float(math.atan2(float(jaw_xy[1]), float(jaw_xy[0])))

    def _openness(self) -> float:
        return float(self._np.asarray(self._obs.state.gripper_state).reshape(-1)[0])

    def _truncated(self) -> bool:
        return bool((self._obs.metadata or {}).get("truncated", False))

    def _step_once(self, tip_xyz: Any, wrist_delta_rad: float, gripper: float) -> int:
        if self._truncated():
            return 0
        np = self._np
        self._target_tip = np.asarray(tip_xyz, dtype=np.float64)
        self._wrist_delta_rad = max(-1.65, min(1.65, float(wrist_delta_rad)))
        self._target_yaw = math.atan2(
            math.sin(self._wrist_delta_rad + NEUTRAL_JAW_AXIS_YAW_RAD),
            math.cos(self._wrist_delta_rad + NEUTRAL_JAW_AXIS_YAW_RAD),
        )
        self._gripper_cmd = max(0.0, min(1.0, float(gripper)))
        rz = self._st.Rotation.from_euler("z", self._wrist_delta_rad).as_matrix()
        rot = (rz @ self._base_rot).astype(np.float32)
        trans = (self._target_tip + np.array([0.0, 0.0, TOOL_OFFSET_Z_M], dtype=np.float64)).astype(np.float32)
        act = self._ManipulatorAction(
            arm_action=self._EndEffectorPoseAction(translation=trans, rotation=rot),
            gripper_action=self._gripper_cmd,
        )
        self._obs = self._env.step([act])[0]
        self._episode_steps += 1
        return 1

    def _move_tip(self, target_xyz: Sequence[float], yaw_rad: float, *, speed_scale: float = 1.0) -> int:
        np = self._np
        target = np.asarray(target_xyz[:3], dtype=np.float64)
        start = self._target_tip.copy()
        w0 = float(self._wrist_delta_rad)
        w1 = _jaw_yaw_to_wrist_delta(float(yaw_rad))
        scale = max(0.25, min(1.5, float(speed_scale)))
        max_step_m = 0.045 * scale
        max_ang = 0.40 * scale
        dist = float(np.linalg.norm(target - start))
        ang = abs(w1 - w0)
        count = max(1, int(math.ceil(max(dist / max_step_m, ang / max_ang))))
        steps = 0
        for i in range(1, count + 1):
            if self._truncated():
                break
            alpha = i / float(count)
            steps += self._step_once(start + (target - start) * alpha, w0 + (w1 - w0) * alpha, self._gripper_cmd)
        hist: list[float] = []
        for _ in range(7):
            if self._truncated():
                break
            steps += self._step_once(target, w1, self._gripper_cmd)
            err = float(np.linalg.norm(self._tip_position() - target))
            hist.append(err)
            if len(hist) >= 2 and err < 0.0045:
                break
            if len(hist) > 3 and abs(hist[-1] - hist[-4]) < 0.0025:
                break
        return steps

    # ------------------------------------------------------------------
    # 5-Method Plane-1 RobotDriver Contract
    # ------------------------------------------------------------------
    def get_embodiment_spec(self) -> EmbodimentSpec:
        return self._spec

    def get_episode_identity(self) -> tuple[str, int] | None:
        return getattr(self, "_confirmed_episode", None)

    def reset(self, task_id: str, seed: int = 0) -> str:
        stem = str(task_id or "all1_plate").strip().removesuffix("-v0").removesuffix("-v1")
        layout_id = int(seed) % 24
        self._confirmed_episode = None
        self._current_task = stem
        self._env = self._get_or_create_env(stem)
        raw_env = self._env._env
        unwrapped = getattr(raw_env, "unwrapped", None)
        if unwrapped is not None and hasattr(unwrapped, "_main_seed"):
            unwrapped._main_seed = None
        self._obs = self._env.reset([layout_id])[0]
        if self._obs is not None and type(task_id) is str and type(seed) is int:
            meta = self._obs.metadata or {}
            raw_en = meta.get("env_name")
            loaded_tid = (
                raw_en.strip().removesuffix("-v0").removesuffix("-v1")
                if type(raw_en) is str and raw_en.strip()
                else None
            )
            raw_ly = meta.get("episode_id", meta.get("layout_id"))
            if raw_ly is None and unwrapped is not None:
                ms = getattr(unwrapped, "_main_seed", None)
                if isinstance(ms, (list, tuple)) and ms:
                    raw_ly = ms[0]
                elif isinstance(ms, (int, self._np.integer)) and not isinstance(ms, bool):
                    raw_ly = ms
            loaded_ly = int(raw_ly) if isinstance(raw_ly, (int, self._np.integer)) and not isinstance(raw_ly, bool) else None
            step_ok = getattr(self._env, "_step", 0) == 0 and not bool(meta.get("truncated", False))
            if step_ok and loaded_tid == stem and loaded_ly == layout_id:
                self._confirmed_episode = (loaded_tid, seed)
        self._max_episode_steps = int(
            getattr(raw_env, "_max_episode_steps", None) or getattr(raw_env.unwrapped, "SPEC").max_steps
        )
        self._episode_steps = 0
        d0 = self._observation_dict(self._obs, self._obs.metadata["instruction"], 0)
        self._base_rot = self._np.asarray(d0["eef_pose"], dtype=self._np.float64)[:3, :3].copy()
        self._target_tip = self._tip_position()
        self._wrist_delta_rad = 0.0
        self._target_yaw = NEUTRAL_JAW_AXIS_YAW_RAD
        self._gripper_cmd = 1.0
        self._instruction = str(self._obs.metadata["instruction"])
        return self._instruction

    def _robot_link_capsules_base(self) -> tuple[dict[str, Any], ...]:
        """Pure URDF FK link capsules in base_link frame for self-robot depth masking."""
        np = self._np
        try:
            robot = self._env._env.unwrapped.agent.robot
            base_p = np.asarray(robot.pose.p[0].cpu().numpy(), dtype=np.float64)
            w, x, y, z = [float(v) for v in robot.pose.q[0].cpu().numpy()]
            R_wb = self._st.Rotation.from_quat([x, y, z, w]).as_matrix()
            links: dict[str, list[float]] = {}
            for lnk in robot.get_links():
                p_w = np.asarray(lnk.pose.p[0].cpu().numpy(), dtype=np.float64)
                links[str(lnk.name)] = [round(float(v), 5) for v in (R_wb.T @ (p_w - base_p))]
            chain = (
                ("base_link", "shoulder_link", 0.055),
                ("shoulder_link", "upper_arm_link", 0.045),
                ("upper_arm_link", "upper_forearm_link", 0.040),
                ("upper_forearm_link", "lower_forearm_link", 0.038),
                ("lower_forearm_link", "wrist_link", 0.035),
                ("wrist_link", "gripper_link", 0.042),
                ("gripper_link", "fingers_link", 0.048),
                ("left_finger_link", "right_finger_link", 0.030),
            )
            caps: list[dict[str, Any]] = []
            for a, b, rad in chain:
                if a in links and b in links:
                    caps.append({"p0_xyz_m": links[a], "p1_xyz_m": links[b], "radius_m": rad})
            for fn in ("left_finger_link", "right_finger_link"):
                if fn in links:
                    p0 = list(links[fn])
                    p1 = [p0[0], p0[1], round(p0[2] - 0.055, 5)]
                    caps.append({"p0_xyz_m": p0, "p1_xyz_m": p1, "radius_m": 0.025})
            if caps:
                return tuple(caps)
        except Exception:
            pass
        tip = self._tip_position()
        return (
            {
                "p0_xyz_m": [float(tip[0]), float(tip[1]), float(tip[2]) + 0.045],
                "p1_xyz_m": [float(tip[0]), float(tip[1]), float(tip[2]) + 0.22],
                "radius_m": 0.042,
            },
        )

    def read_raw_sensors(self) -> RawSensorBundle:
        np = self._np
        d = self._observation_dict(self._obs, self._instruction, self._episode_steps)
        tip = self._tip_position()
        openness = self._openness()
        frames: list[Any] = []
        cam = (d.get("depth") or {}).get("main")
        rgb = (d.get("images") or {}).get("main")
        ts_ns = round(self._episode_steps * 1_000_000_000 / self._spec.control_hz)
        if cam is not None and rgb is not None:
            K = np.asarray(cam["intrinsics"], dtype=np.float64).reshape(3, 3)
            T_bc = np.asarray(cam["base_from_camera"], dtype=np.float64).reshape(4, 4)
            dep = np.asarray(cam["depth_m"], dtype=np.float32)
            img = np.asarray(rgb, dtype=np.uint8)
            h_px, w_px = dep.shape[:2]
            fovy = math.degrees(2.0 * math.atan(0.5 * h_px / max(1.0, float(K[1, 1]))))
            frames.append(
                self._CalibratedRGBDFrame(
                    camera_id="main",
                    rgb_u8=img,
                    depth_m=dep,
                    intrinsics_3x3=K,
                    world_from_camera_4x4=T_bc,
                    mount="fixed_world",
                    sensor_clock_id="sim_clock",
                    observation_ns=ts_ns,
                    fovy_deg=fovy,
                    aspect=round(w_px / max(1.0, float(h_px)), 4),
                    far_plane_is_free_space=bool(np.any(~np.isfinite(dep) | (dep <= 0.0))),
                )
            )
        return RawSensorBundle(
            instruction=self._instruction,
            step_id=self._episode_steps,
            sensor_timestamp_ns=ts_ns,
            sensor_clock_id="sim_clock",
            remaining_steps=max(0, self._max_episode_steps - self._episode_steps),
            eef_poses_by_arm={
                "arm": {
                    "xyz_m": [round(float(v), 4) for v in tip],
                    "rot_3x3": [[round(float(v), 5) for v in r] for r in self._canonical_tool_rot()],
                    "yaw_rad": round(self._measured_jaw_yaw(), 4),
                    "neutral_jaw_axis_yaw_rad": round(NEUTRAL_JAW_AXIS_YAW_RAD, 4),
                    "jaw_symmetry_period_rad": round(math.pi, 5),
                }
            },
            gripper_widths_by_arm={"arm": round(openness * MAX_JAW_WIDTH_M, 5)},
            frames=tuple(frames),
            camera_poses=camera_poses_from_frames(frames, getattr(self._spec, "frame_id", "base_link")),
            robot_link_capsules_world=self._robot_link_capsules_base(),
            extra_proprioception={
                "gripper_openness_ratio": round(openness, 4),
                "episode_truncated": self._truncated(),
            },
        )

    def _check_urdf_ik(self, xyz: Sequence[float], yaw: float, q_seed: Any = None) -> tuple[str | None, Any]:
        delta = _jaw_yaw_to_wrist_delta(yaw)
        rot = self._st.Rotation.from_euler("z", delta).as_matrix() @ self._base_rot
        flange = self._np.eye(4, dtype=self._np.float64)
        flange[:3, :3] = rot
        flange[:3, 3] = self._np.asarray(xyz[:3], dtype=self._np.float64) - rot[:, 2] * TOOL_OFFSET_Z_M
        ok, q_sol, reason, _ = solve_urdf_chain_ik(
            flange, _ARM_CHAIN, _WIDOWX_LIMITS, _WIDOWX_FLANGE_IN_GRIPPER, q_seed=q_seed
        )
        return (None if ok else reason), q_sol

    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
        base_r = getattr(self, "_base_rot", None)
        if cmd.kind == "preview_motion":
            wps = cmd.payload.get("waypoints_xyz_m") or ()
            cur_yaw, q_seed = self._target_yaw, None
            for wp in wps:
                tilt_err = _check_waypoint_tilt(wp, base_r)
                if tilt_err is not None:
                    return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit=tilt_err, physical_steps=0)
                xyz, yaw = _extract_waypoint(wp, cur_yaw)
                bad = _check_bounds(xyz)
                if bad is not None:
                    return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit=bad, physical_steps=0)
                ik_err, q_seed = self._check_urdf_ik(xyz, yaw, q_seed=q_seed)
                if ik_err is not None:
                    return ActuatorReceipt(ok=False, status="limit_refusal", violated_limit=ik_err, physical_steps=0)
                cur_yaw = yaw
            telem: dict[str, Any] = {"checks": ["workspace_bounds", "urdf_ik"], "jaw_symmetry_period_rad": round(math.pi, 5)}
            if wps:
                telem["commanded_yaw_rad"] = round(float(cur_yaw), 5)
                telem["resolved_yaw_rad"] = round(_resolve_parallel_jaw_yaw(cur_yaw), 5)
            return ActuatorReceipt(ok=True, status="done", physical_steps=0, telemetry=telem)

        if cmd.kind == "move_arms":
            by_arm = cmd.payload.get("waypoints_by_arm") or {}
            raw_wps = by_arm.get("arm") or ()
            if not raw_wps:
                return ActuatorReceipt(ok=False, status="error", command_id=cmd.command_id, telemetry={"reason": "empty_waypoints"})
            parsed: list[tuple[list[float], float]] = []
            cur_yaw, q_seed = self._target_yaw, None
            for wp in raw_wps:
                tilt_err = _check_waypoint_tilt(wp, base_r)
                if tilt_err is not None:
                    return ActuatorReceipt(
                        ok=False, status="limit_refusal", command_id=cmd.command_id, violated_limit=tilt_err, physical_steps=0
                    )
                xyz, yaw = _extract_waypoint(wp, cur_yaw)
                bad = _check_bounds(xyz)
                if bad is not None:
                    return ActuatorReceipt(
                        ok=False,
                        status="limit_refusal",
                        command_id=cmd.command_id,
                        violated_limit=bad,
                        physical_steps=0,
                    )
                ik_err, q_seed = self._check_urdf_ik(xyz, yaw, q_seed=q_seed)
                if ik_err is not None:
                    return ActuatorReceipt(
                        ok=False,
                        status="limit_refusal",
                        command_id=cmd.command_id,
                        violated_limit=ik_err,
                        physical_steps=0,
                    )
                parsed.append((xyz, yaw))
                cur_yaw = yaw
            speed_scale = float(cmd.payload.get("max_speed_scale") or 1.0)
            steps = 0
            for xyz, yaw in parsed:
                steps += self._move_tip(xyz, yaw, speed_scale=speed_scale)
            return ActuatorReceipt(
                ok=True,
                status="done",
                command_id=cmd.command_id,
                physical_steps=steps,
                telemetry={
                    "jaw_symmetry_period_rad": round(math.pi, 5),
                    "commanded_yaw_rad": round(float(cur_yaw), 5),
                    "resolved_yaw_rad": round(_resolve_parallel_jaw_yaw(cur_yaw), 5),
                },
            )

        if cmd.kind == "set_gripper":
            preset = str(cmd.payload.get("preset") or "").strip().lower()
            ratio = cmd.payload.get("open_ratio")
            if ratio is not None:
                target_g = max(0.0, min(1.0, float(ratio)))
            elif preset in ("close", "pinch", "wrap"):
                target_g = 0.0
            else:
                target_g = 1.0
            hold_steps = max(2, min(16, int(cmd.payload.get("hold_steps") or 8)))
            steps = 0
            hist: list[float] = []
            for _ in range(hold_steps):
                if self._truncated():
                    break
                steps += self._step_once(self._target_tip, self._wrist_delta_rad, target_g)
                cur_o = self._openness()
                hist.append(cur_o)
                if target_g >= 0.8 and cur_o >= 0.88 and len(hist) >= 2:
                    break
                if len(hist) > 3 and abs(hist[-1] - hist[-4]) < 0.005:
                    break
            return ActuatorReceipt(
                ok=True,
                status="done",
                command_id=cmd.command_id,
                physical_steps=steps,
                telemetry={"gripper_openness_ratio": round(self._openness(), 4)},
            )

        if cmd.kind == "go_home":
            steps = self._move_tip(HOME_TIP_XYZ_M, NEUTRAL_JAW_AXIS_YAW_RAD, speed_scale=1.2)
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=steps)

        if cmd.kind == "hold":
            n = max(1, min(20, int(cmd.payload.get("steps") or 2)))
            steps = 0
            for _ in range(n):
                steps += self._step_once(self._target_tip, self._wrist_delta_rad, self._gripper_cmd)
            return ActuatorReceipt(ok=True, status="done", command_id=cmd.command_id, physical_steps=steps)

        return ActuatorReceipt(ok=False, status="error", command_id=cmd.command_id, telemetry={"reason": f"unsupported:{cmd.kind}"})

    def verify_episode(self) -> dict[str, Any]:
        meta = dict(self._obs.metadata or {})
        passed = bool(meta.get("done", False))
        n_done = int(meta.get("num_subgoals_complete", 0))
        spec = getattr(self._env._env.unwrapped, "SPEC", None)
        n_total = len(spec.goals) if spec is not None else max(1, n_done)
        subgoal_rate = round(min(1.0, n_done / max(1, n_total)), 4)
        return {
            "passed": passed,
            "evidence_source": "simulator",
            "metrics": {
                "task_name": self._current_task,
                "num_subgoals_complete": n_done,
                "num_subgoals_total": n_total,
                "subgoal_completion_rate": subgoal_rate,
                "episode_steps_used": self._episode_steps,
                "max_episode_steps": self._max_episode_steps,
                "truncated_step_budget": bool(meta.get("truncated", False)),
            },
            "summary": (
                f"task={self._current_task}: passed={passed}, subgoals={n_done}/{n_total} "
                f"({subgoal_rate * 100.0:.1f}%), steps={self._episode_steps}/{self._max_episode_steps}"
            ),
        }
