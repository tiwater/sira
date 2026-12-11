"""LADDER RobotArena (Genesis / WidowX) Plane-1 simulator driver.

Genesis owns measured flange pose, joint/gripper encoders and the calibrated main
camera. Its uncalibrated wrist image is a placeholder and is never published.
Self-mask geometry uses the base-frame URDF chain and the observed left slide.
The harness alone configures K8 reset layouts and consumes native checker results.
Use as a context manager to release the resident Genesis scene.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import sys
from pathlib import Path

import numpy as np

from sira.robot_driver import EmbodimentSpec

from ._ladder_arm import (
    ArmSample,
    SingleArmDriver,
    calibrated_frame,
    joint_frames,
    link_capsule,
)


def _genesis_api(repo):
    if repo:
        for directory in (Path(repo), Path(repo) / "build_support" / "python"):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
    import genesis
    from ladder.components.inference.api.core.action import (
        EndEffectorPoseAction,
        ManipulatorAction,
    )
    from ladder.components.inference.robots.robot_arena.composition.registry import (
        COMPOSITION_TASKS,
    )
    from ladder.components.inference.robots.robot_arena.robot_arena_env import (
        RobotArenaEnv,
        RobotArenaEnvConfig,
    )
    from ladder.components.inference.robots.robot_arena.transforms import RobotName

    if not getattr(genesis, "_initialized", False):
        genesis.init(backend=genesis.gpu, logging_level="warning")
    return (
        COMPOSITION_TASKS,
        RobotArenaEnvConfig,
        RobotArenaEnv,
        RobotName.WIDOWX,
        EndEffectorPoseAction,
        ManipulatorAction,
    )


# wx250s.urdf: ee_gripper is 27.575 mm along native finger X. With the
# collision origin/scale applied, WXSA-250-M-10-Finger.stl ends 15.575 mm
# beyond ee_gripper. Its mesh matches Simpler's; 10 mm selects the same
# distal pad working point. The STL does not label a separate rubber center.
_PAD_TCP_M = 0.010
# On the registered sceneN rigs the Genesis plane is at base z=0. At the
# nominal reset tilt the lowest vertex is 6.48 mm below this TCP over the
# prismatic stroke. Round up for a nominal yaw-only waypoint floor.
_MIN_TCP_Z_M = 0.007

# wx250s.urdf waist through wrist_rotate, in native base_link coordinates.
_ARM_CHAIN = (
    ((0, 0, 0.072), 0, "z"),
    ((0, 0, 0.03865), 0, "y"),
    ((0.04975, 0, 0.25), 0, "y"),
    ((0.175, 0, 0), 0, "x"),
    ((0.075, 0, 0), 0, "y"),
    ((0.065, 0, 0), 0, "x"),
)
_WIDOWX_LIMITS = ((-math.pi, math.pi), (-1.8849556, 1.9896753), (-2.1467550, 1.6057029), (-3.1415827, 3.1415827), (-1.7453293, 2.1467550), (-3.1415827, 3.1415827))
_WIDOWX_FLANGE_IN_GRIPPER = np.array([[0.0, 0.0, 1.0, 0.093575], [0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

# Capsule fits to the URDF collision STLs in their respective link frames.
# The two transverse parts on gripper_link model the gripper bar behind the jaws.
_ARM_CAPSULES = (
    (0, (-0.081, 0, 0.020), (0, 0, 0.020), 0.077),
    (1, (0, 0, 0), (0, 0, 0.025), 0.051),
    (2, (0, -0.036, 0), (0, 0.036, 0), 0.020),
    (2, (0, 0, 0), (0.04975, 0, 0.25), 0.035),
    (3, (0, 0, 0), (0.161, 0, 0), 0.023),
    (4, (0, 0, 0), (0.075, 0, 0), 0.030),
    (5, (0, 0, 0), (0.065, 0, 0), 0.028),
    (6, (0, 0, 0), (0.043, 0, 0), 0.023),
    (6, (0.057, -0.040, 0), (0.057, 0.040, 0), 0.015),
    (6, (0.057, -0.036, 0.019), (0.057, 0.036, 0.019), 0.017),
)


class LadderRobotArenaDriver(SingleArmDriver):
    def __init__(self, *, ladder_repo_root=None, data_root=None):
        super().__init__(
            EmbodimentSpec(
                embodiment_id="ladder-robotarena-widowx250s", arm_dof=6, cameras=("main",),
                workspace_bounds_m={"x": [-0.35, 0.55], "y": [-0.35, 0.35], "z": [_MIN_TCP_Z_M, 0.40]},
                max_jaw_width_m=0.074, jaw_symmetry_period_rad=math.pi, control_hz=5,
                steady_state_pos_tol_m=0.012, steady_state_ang_tol_rad=0.08, arm_settle_ticks=12, gripper_settle_ticks=16,
            ),
            offset_m=_PAD_TCP_M, max_step_m=0.03,
            # WidowX wx250s.urdf: left_finger moves along native +Y; canonical maps to -Y.
            jaw_axis_in_flange=(0.0, -1.0, 0.0), binary_gripper=True,
            urdf_chain=_ARM_CHAIN, joint_limits=_WIDOWX_LIMITS, flange_in_last=_WIDOWX_FLANGE_IN_GRIPPER,
        )
        self._repo = ladder_repo_root or os.getenv("LADDER_REPO_ROOT")
        self._data = data_root or os.getenv("LADDER_ROBOTARENA_DATA_ROOT")
        self._api, self._env, self._task, self._sim_exec = None, None, None, None

    def _on_sim_thread(self, fn):
        if self._sim_exec is None:
            self._sim_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ra-genesis")
        return self._sim_exec.submit(fn).result()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        with self._lock:
            self._state = None
            if self._env is not None:
                env = self._env
                self._env = None
                self._on_sim_thread(env.close)
            if self._sim_exec is not None:
                if "genesis" in sys.modules:
                    gs = sys.modules["genesis"]
                    if getattr(gs, "_initialized", False) and hasattr(gs, "destroy"):
                        self._on_sim_thread(gs.destroy)
                self._sim_exec.shutdown(wait=True)
                self._sim_exec = None

    def _reset_bus(self, task_id, seed):
        if self._data is None:
            raise ValueError("configure data_root or LADDER_ROBOTARENA_DATA_ROOT")

        def _do_reset():
            if self._api is None:
                self._api = _genesis_api(self._repo)
            tasks, config_type, env_type, robot, _, _ = self._api
            spec = tasks[task_id]
            self._limit = int(spec.max_episode_steps)
            options = {
                "data_root": str(self._data),
                "scene_name": spec.scene,
                "composition_task": task_id,
                "robot_name": robot,
                "max_episode_steps": self._limit,
                "control_freq": 5,
                "sim_freq": 200,
                "sim_substeps": 1,
                "rigid_constraint_timeconst": 0.02,
                "expose_privileged": False,
                "publish_depth": True,
                "render_images": True,
                "camera_width": 640,
                "camera_height": 480,
            }
            if self._env is None or self._task != task_id:
                if self._env is not None:
                    self._env.close()
                    self._env = None
                self._env = env_type(config_type(**options))
                self._task = task_id
            # The official single-env reset needs absolute spawn positions from static
            # scene configuration. No runtime object poses cross the driver boundary.
            layout = int(seed) % 8
            dx = (-0.03, -0.01, 0.01, 0.03)[layout // 2]
            dy = (-0.02, 0.02)[layout % 2]
            positions = []
            for obj in self._env._scene_data.objects:
                x, y, z = obj.position
                positions.append((x, y, z) if obj.fixed else (x + dx, y + dy, z))
            for attr_clk in ("_step_count", "ticks"):
                if hasattr(self._env, attr_clk):
                    setattr(self._env, attr_clk, -1)
            self._env.reconfigure(config_type(**options, object_positions=positions))
            obs0 = self._env.reset()[0]
            acfg = getattr(self._env, "config", None) or getattr(self._env, "_config", None) or getattr(self._env, "cfg", None)
            cfg_t = getattr(acfg, "composition_task", None)
            meta0 = getattr(obs0, "metadata", None) or {}
            raw_en = meta0.get("env_name")
            obs_t = raw_en.removeprefix("robot_arena_") if type(raw_en) is str and raw_en.strip() else meta0.get("task_id")
            l_pos = getattr(acfg, "object_positions", None)
            clk = getattr(self._env, "_step_count", getattr(self._env, "ticks", 0))
            m_sd, m_ly = meta0.get("seed"), meta0.get("layout_id", meta0.get("episode_id"))
            pos_ok = isinstance(l_pos, (list, tuple)) and len(l_pos) == len(positions) and np.allclose(l_pos, positions, atol=1e-6)
            sd_ok = (m_sd is None or (type(m_sd) is int and m_sd == seed)) and (m_ly is None or (type(m_ly) is int and m_ly == layout))
            if type(task_id) is str and type(seed) is int and clk == 0 and type(cfg_t) is str and cfg_t == task_id and (obs_t is None or (type(obs_t) is str and obs_t == task_id)) and pos_ok and sd_ok:
                self._backend_episode = (cfg_t, seed)
            return obs0

        obs = self._on_sim_thread(_do_reset)
        self._any_done = False
        self._max_complete = 0
        return self._observe(obs, 0)

    def _observe(self, obs, step):
        self._obs = obs
        meta = obs.metadata
        self._any_done |= bool(meta["done"])
        achieved = (meta.get("oracle") or {}).get("achieved")
        if achieved is not None:
            self._max_complete = max(self._max_complete, sum(bool(v) for v in achieved))
        state = obs.state
        # The upstream state includes the finger joint after the six arm joints.
        # Use the measured jaw encoder. Genesis' normalized gripper_state
        # overrides the encoder while a simulator weld is active.
        joints = np.asarray(state.joints, dtype=float).reshape(7)
        openness = float(np.clip(joints[6] / 0.037, 0, 1))
        return ArmSample(
            np.asarray(state.eef_pose, dtype=float),
            openness,
            joints[:6],
            str(meta["instruction"]),
            step,
            self._limit,
            bool(meta.get("truncated")),
        )

    def _send(self, flange, grip):
        pose_type, action_type = self._api[-2:]
        pose = pose_type(
            translation=flange[:3, 3].astype("float32"),
            rotation=flange[:3, :3].astype("float32"),
        )
        obs = self._on_sim_thread(
            lambda: self._env.step([action_type(arm_action=pose, gripper_action=grip)])[0]
        )
        return self._observe(obs, self._state.step + 1)

    def _frames(self, state):
        cam = self._obs.cameras["main"]
        return (
            calibrated_frame(
                "main",
                self._obs.images["main"],
                cam.depth_m,
                cam.intrinsics,
                cam.base_from_camera,
                mount="fixed_world",
                far_plane_is_free_space=True,
            ),
        )

    def _robot_link_capsules(self, state):
        frames = joint_frames(state.joints, _ARM_CHAIN)
        caps = [link_capsule(frames[i], a, b, r) for i, a, b, r in _ARM_CAPSULES]
        # The bus exports the left encoder only. Mirror its displacement for
        # the opposed slide. Native finger X,Y,Z map to canonical Z,-Y,X.
        # At the distal pad the inner STL face is 8.95 mm inward from the
        # slide. Narrow parallel capsules cover its width without bridging it.
        slide = 0.037 * state.openness
        for side in (-1, 1):
            y = side * (slide - 0.00495)
            for x in (-0.009, 0, 0.009):
                pad = link_capsule(state.flange, (x, y, -0.027575), (x, y, 0.011575), 0.004)
                caps.append(pad)
        return tuple(caps)

    def _verification(self):
        meta = self._obs.metadata
        achieved = (meta.get("oracle") or {}).get("achieved")
        metrics = {}
        if achieved is not None:
            metrics.update(
                num_subgoals_complete=sum(bool(v) for v in achieved),
                num_subgoals_total=len(achieved),
                max_subgoals_complete=self._max_complete,
            )
        return {"passed": bool(meta["done"]), "any_step_done": self._any_done, "metrics": metrics}
