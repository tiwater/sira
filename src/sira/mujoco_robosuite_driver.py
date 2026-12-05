"""Native Robosuite v4 MuJoCo 6-DoF Panda host driver (`driver="mujoco_robosuite"`).

Exposes the official 4-task Robosuite v4 Leaderboard suite (`Lift`, `PickPlaceCan`,
`NutAssemblySquare`, `Door`) as a first-class SIRA `SceneHostDriver` + MCP server
with live 60 FPS 3D WebGL scene streaming (`sira.sim_scene.v1` + `TXSM` meshes/textures)
and multi-camera EGL rendering (`agentview`, `robot0_eye_in_hand`).

Strictly preserves SIRA ownership boundaries:
- Perception owner: simulator-derived read-only state (`get_state` / `observe_scene`, `evidence_source="simulator"`)
- Policy execution: AST-sandboxed `run_policy(sdk)` / `run_policy(mcp, params)` via governed MCP
- Host actuation: 20 Hz Franka Emika Panda operational-space (`OSC_POSE`) MuJoCo physics
"""
from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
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
from typing import Any, Mapping, Sequence

if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from .config import SceneConfig
from .contact_guard import (
    AXIS_NAMES,
    ContactBaselineTare,
    ProprioceptiveContactMonitor,
    capture_contact_tare,
    compute_tared_effort_residual,
    evaluate_micro_unloading_probe,
    resolve_guard_spec,
)
from .contracts import digest
from .edge_adapter import (
    CapabilityCheckResult,
    DiscoveredCapabilities,
    ReconciliationResult,
    SceneObservationResult,
)
from .journal import Journal

ROBOSUITE_TASKS: tuple[str, ...] = ("Lift", "PickPlaceCan", "NutAssemblySquare", "Door")

ROBOSUITE_TASK_SPECS: dict[str, dict[str, Any]] = {
    "Lift": {
        "task_id": "Lift",
        "title": "Robosuite · Lift (Cube Grasp & Elevation)",
        "rounds": 2,
        "default_seed": 11,
        "instruction": (
            "Task: Official Robosuite `Lift` (7-DoF Franka Panda, 20 Hz OSC_POSE, horizon 400). "
            "Read live cube pose from `get_state()['objects']['cube']`, approach with open gripper, "
            "grasp cleanly, and lift the cube clearly above the table (`verify_task` checks native `env._check_success()`)."
        ),
    },
    "PickPlaceCan": {
        "task_id": "PickPlaceCan",
        "title": "Robosuite · PickPlaceCan (Bin Transport & Release)",
        "rounds": 2,
        "default_seed": 11,
        "instruction": (
            "Task: Official Robosuite `PickPlaceCan` (7-DoF Franka Panda, 20 Hz OSC_POSE, horizon 400). "
            "Read live soda-can pose (`get_state()['objects']['can']`) and target bin (`get_state()['goal_pos']`), "
            "grasp and lift clear of bin walls, transport into the target bin compartment, and release."
        ),
    },
    "NutAssemblySquare": {
        "task_id": "NutAssemblySquare",
        "title": "Robosuite · NutAssemblySquare (Sub-cm Peg Insertion)",
        "rounds": 3,
        "default_seed": 11,
        "instruction": (
            "Task: Official Robosuite `NutAssemblySquare` (7-DoF Franka Panda, 20 Hz OSC_POSE, horizon 400). "
            "Acquire the square nut by its handle (`get_state()['objects']['nut']`), verify lifted grasp via "
            "gripper width & nut elevation, align yaw with the square peg (`get_state()['goal_pos']`), and seat it onto the peg."
        ),
    },
    "Door": {
        "task_id": "Door",
        "title": "Robosuite · Door (Latch Release & Hinge Pull Arc)",
        "rounds": 3,
        "default_seed": 11,
        "instruction": (
            "Task: Official Robosuite `Door` (7-DoF Franka Panda, 20 Hz OSC_POSE, horizon 400). "
            "Engage the door handle (`get_state()['objects']['handle']`), depress/rotate the latch (`handle_qpos`), "
            "and pull the hinged panel open until `hinge_qpos > 0.30`."
        ),
    },
}


def _quat_to_yaw(quat_xyzw: Sequence[float]) -> float:
    x, y, z, w = float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap_angle(rad: float) -> float:
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


class MuJoCoRobosuiteHostDriver:
    """Official Robosuite v4 Panda host driver with live 3D WebGL & governed MCP tools."""

    driver_name = "mujoco_robosuite"
    evidence_source = "simulator"

    ALLOWED_METHODS: tuple[str, ...] = (
        "get_state",
        "move_to",
        "move_delta",
        "tare_contact",
        "move_guarded_segments",
        "probe_contact_state",
        "query_command_status",
        "set_gripper",
        "step_raw",
        "reset_task",
        "verify_task",
    )

    def __init__(
        self,
        config: SceneConfig,
        *,
        default_task: str = "Lift",
        default_seed: int = 11,
        max_steps: int = 400,
        realtime_pacing: bool = True,
    ) -> None:
        if not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
            os.environ["MUJOCO_GL"] = "egl"
        try:
            import mujoco
            import numpy as np
            import robosuite as suite
        except ImportError as exc:
            raise RuntimeError(
                "Robosuite MuJoCo driver requires `mujoco` and `robosuite` installed in the active environment."
            ) from exc

        self._mj = mujoco
        self._np = np
        self._suite = suite
        self.config = config
        self._lock = threading.RLock()
        self._max_steps = int(max_steps)
        self._realtime_pacing = bool(realtime_pacing)
        self._step_sleep_s = 0.006 if realtime_pacing else 0.0
        self._contract_sha = digest(list(self.ALLOWED_METHODS))

        self._task_name = default_task if default_task in ROBOSUITE_TASKS else "Lift"
        self._seed = int(default_seed)
        self._env: Any = None
        self._obs: dict[str, Any] = {}
        self._steps_used = 0
        self._step_seq = 0
        self._grip_cmd = -1.0
        self._sim_scene_cache: dict[str, Any] | None = None
        self._renderer: Any = None
        self._renderer_model_id: int | None = None
        self._render_width = 640
        self._render_height = 360
        self._render_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robosuite-egl")
        self._last_command: dict[str, Any] = {"command_id": None, "status": "idle", "steps": []}
        self._contact_tare: ContactBaselineTare | None = None
        self._last_contact_receipt: dict[str, Any] | None = None
        self._command_ledger: dict[str, dict[str, Any]] = {}

        # Episode telemetry for factual verification & diagnostics
        self._init_obj_pos: list[float] | None = None
        self._max_obj_z_seen: float = 0.0
        self._min_eef_to_obj_m: float = 9.99
        self._min_obj_to_goal_m: float = 9.99
        self._max_handle_qpos: float = 0.0
        self._max_hinge_qpos: float = 0.0

        atexit.register(self.close)
        self.reset_task(self._task_name, seed=self._seed)

    def new_verification_driver(self) -> MuJoCoRobosuiteHostDriver:
        return MuJoCoRobosuiteHostDriver(
            self.config,
            default_task=self._task_name,
            default_seed=self._seed,
            max_steps=self._max_steps,
            realtime_pacing=False,
        )

    def close(self) -> None:
        def _close_gl() -> None:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:  # noqa: BLE001
                    pass
                self._renderer = None
                self._renderer_model_id = None

        try:
            self._render_executor.submit(_close_gl).result(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        self._render_executor.shutdown(wait=False)
        with self._lock:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:  # noqa: BLE001
                    pass
                self._env = None

    # ------------------------------------------------------------------
    # Environment Lifecycle & State Extraction
    # ------------------------------------------------------------------

    def _normalize_task_name(self, raw_task: str | None) -> str:
        t = str(raw_task or "").strip()
        if t in ROBOSUITE_TASKS:
            return t
        low = t.lower()
        for cand in ROBOSUITE_TASKS:
            if cand.lower() == low or cand.lower() in low:
                return cand
        return self._task_name

    def _rebuild_or_reset_env_locked(self, task_name: str, seed: int) -> None:
        from robosuite.environments.base import MujocoEnv

        need_new_env = (self._env is None) or (task_name != self._task_name)
        self._task_name = task_name
        self._seed = int(seed)
        self._np.random.seed(self._seed)

        if need_new_env:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:  # noqa: BLE001
                    pass
            seed_kwargs = {"seed": self._seed} if "seed" in inspect.signature(MujocoEnv.__init__).parameters else {}
            self._env = self._suite.make(
                env_name=self._task_name,
                robots="Panda",
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                control_freq=20,
                horizon=self._max_steps,
                ignore_done=True,
                **seed_kwargs,
            )
            self._sim_scene_cache = None
        else:
            if hasattr(self._env, "seed") and callable(getattr(self._env, "seed", None)):
                try:
                    self._env.seed(self._seed)
                except Exception:  # noqa: BLE001
                    pass
            elif hasattr(self._env, "rng"):
                self._env.rng = self._np.random.default_rng(self._seed)

        self._obs = self._env.reset()
        self._steps_used = 0
        self._step_seq += 1
        self._grip_cmd = -1.0
        self._contact_tare = None
        self._last_contact_receipt = None
        self._command_ledger = {}
        self._min_eef_to_obj_m = 9.99
        self._min_obj_to_goal_m = 9.99
        self._max_handle_qpos = 0.0
        self._max_hinge_qpos = 0.0
        st = self._build_state_locked()
        pobj = self._primary_obj_pos(st)
        self._init_obj_pos = list(pobj) if pobj is not None else None
        self._max_obj_z_seen = float(pobj[2]) if pobj is not None else 0.0
        self._update_telemetry_locked(st)

    @property
    def _model(self) -> Any:
        return self._env.sim.model._model

    @property
    def _data(self) -> Any:
        return self._env.sim.data._data

    @staticmethod
    def _primary_obj_pos(state: Mapping[str, Any]) -> list[float] | None:
        objs = state.get("objects") or {}
        for key in ("cube", "can", "nut", "handle"):
            if key in objs:
                return list(objs[key]["pos"])
        return None

    def _update_telemetry_locked(self, st: Mapping[str, Any]) -> None:
        eef = st["eef_pos"]
        pobj = self._primary_obj_pos(st)
        if pobj is not None:
            self._max_obj_z_seen = max(self._max_obj_z_seen, float(pobj[2]))
            d_eef = math.sqrt(sum((eef[i] - pobj[i]) ** 2 for i in range(3)))
            self._min_eef_to_obj_m = min(self._min_eef_to_obj_m, d_eef)
            goal = st.get("goal_pos")
            if goal is not None:
                d_goal = math.hypot(pobj[0] - goal[0], pobj[1] - goal[1])
                self._min_obj_to_goal_m = min(self._min_obj_to_goal_m, d_goal)
        if st.get("handle_qpos") is not None:
            self._max_handle_qpos = max(self._max_handle_qpos, abs(float(st["handle_qpos"])))
        if st.get("hinge_qpos") is not None:
            self._max_hinge_qpos = max(self._max_hinge_qpos, abs(float(st["hinge_qpos"])))

    def _build_state_locked(self) -> dict[str, Any]:
        obs = self._obs
        eef_pos = [round(float(x), 5) for x in obs["robot0_eef_pos"]]
        eef_quat = [round(float(x), 5) for x in obs["robot0_eef_quat"]]
        gq = obs.get("robot0_gripper_qpos")
        g_width = round(float(abs(gq[0] - gq[1])), 5) if gq is not None and len(gq) >= 2 else 0.08
        objects: dict[str, dict[str, Any]] = {}
        goal_pos: list[float] | None = None
        handle_qpos: float | None = None
        hinge_qpos: float | None = None

        if self._task_name == "Lift":
            cpos = [round(float(x), 5) for x in obs["cube_pos"]]
            cquat = [round(float(x), 5) for x in obs["cube_quat"]]
            objects["cube"] = {"pos": cpos, "quat": cquat, "yaw": round(_quat_to_yaw(cquat), 5)}
            goal_pos = [cpos[0], cpos[1], round(cpos[2] + 0.12, 5)]
        elif self._task_name == "PickPlaceCan":
            cpos = [round(float(x), 5) for x in obs["Can_pos"]]
            cquat = [round(float(x), 5) for x in obs["Can_quat"]]
            objects["can"] = {"pos": cpos, "quat": cquat, "yaw": round(_quat_to_yaw(cquat), 5)}
            idx = int(getattr(self._env, "object_id", 3))
            bp = self._env.target_bin_placements[idx]
            goal_pos = [round(float(bp[0]), 5), round(float(bp[1]), 5), round(float(bp[2]) + 0.08, 5)]
        elif self._task_name == "NutAssemblySquare":
            npos = [round(float(x), 5) for x in obs["SquareNut_pos"]]
            nquat = [round(float(x), 5) for x in obs["SquareNut_quat"]]
            objects["nut"] = {"pos": npos, "quat": nquat, "yaw": round(_quat_to_yaw(nquat), 5)}
            p1 = self._env.sim.data.body_xpos[self._env.peg1_body_id]
            goal_pos = [round(float(p1[0]), 5), round(float(p1[1]), 5), round(float(p1[2]), 5)]
        elif self._task_name == "Door":
            dpos = [round(float(x), 5) for x in obs["door_pos"]]
            hpos = [round(float(x), 5) for x in obs["handle_pos"]]
            objects["door"] = {"pos": dpos, "quat": [0.0, 0.0, 0.0, 1.0], "yaw": 0.0}
            objects["handle"] = {"pos": hpos, "quat": [0.0, 0.0, 0.0, 1.0], "yaw": 0.0}
            handle_qpos = round(float(obs["handle_qpos"]), 5) if "handle_qpos" in obs else None
            hinge_qpos = round(float(obs["hinge_qpos"]), 5) if "hinge_qpos" in obs else None
            goal_pos = [round(dpos[0] - 0.15, 5), round(dpos[1] - 0.25, 5), round(hpos[2], 5)]

        return {
            "status": "ok",
            "task": self._task_name,
            "seed": self._seed,
            "eef_pos": eef_pos,
            "eef_quat": eef_quat,
            "eef_yaw": round(_quat_to_yaw(eef_quat), 5),
            "gripper_width": g_width,
            "objects": objects,
            "goal_pos": goal_pos,
            "handle_qpos": handle_qpos,
            "hinge_qpos": hinge_qpos,
            "steps_used": self._steps_used,
            "max_steps": self._max_steps,
            "remaining_steps": max(0, self._max_steps - self._steps_used),
        }

    def _step_once(self, action_7d: Sequence[float]) -> bool:
        with self._lock:
            if self._steps_used >= self._max_steps:
                return False
            act = self._np.clip(self._np.asarray(action_7d, dtype=self._np.float64), -1.0, 1.0)
            obs, _rew, _done, _info = self._env.step(act)
            self._obs = obs
            self._steps_used += 1
            self._step_seq += 1
            st = self._build_state_locked()
            self._update_telemetry_locked(st)
        if self._step_sleep_s > 0.0:
            time.sleep(self._step_sleep_s)
        return True

    # ------------------------------------------------------------------
    # Governed Primitive Operations (Exact RobosuitePolicySDK Contract)
    # ------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._build_state_locked()

    def reset_task(self, task_id: str | None = None, seed: int = 11) -> dict[str, Any]:
        with self._lock:
            target = self._normalize_task_name(task_id)
            self._rebuild_or_reset_env_locked(target, int(seed))
            st = self._build_state_locked()
            self._last_command = {"command_id": f"reset-{target}-s{seed}", "status": "idle", "steps": []}
            return {
                "status": "ok",
                "task_id": target,
                "seed": int(seed),
                "state": st,
                "policy_params": {"task_id": target, "seed": int(seed)},
            }

    def set_gripper(self, action: str, steps: int = 15) -> dict[str, Any]:
        grip_val = 1.0 if str(action).lower() == "close" else -1.0
        with self._lock:
            self._grip_cmd = grip_val
        n = max(1, min(40, int(steps)))
        executed = 0
        for _ in range(n):
            if not self._step_once([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip_val]):
                break
            executed += 1
        with self._lock:
            st = self._build_state_locked()
            w = st["gripper_width"]
            grasped = (self._grip_cmd > 0) and (w > 0.008)
            return {
                "status": "ok",
                "gripper_width": w,
                "grasped_hint": grasped,
                "executed_steps": executed,
                "steps_used": self._steps_used,
                "remaining_steps": max(0, self._max_steps - self._steps_used),
            }

    def move_to(
        self,
        pos: Sequence[float],
        yaw: float | None = None,
        gripper: str | None = None,
        max_steps: int = 60,
        tol: float = 0.012,
    ) -> dict[str, Any]:
        if gripper is not None:
            with self._lock:
                self._grip_cmd = 1.0 if str(gripper).lower() == "close" else -1.0
        tx, ty, tz = float(pos[0]), float(pos[1]), float(pos[2])
        n = max(1, min(120, int(max_steps)))
        steps_done = 0
        reached = False
        err = 9.99
        for _ in range(n):
            with self._lock:
                if self._steps_used >= self._max_steps:
                    break
                st = self._build_state_locked()
                grip_cmd = self._grip_cmd
            ex, ey, ez = st["eef_pos"]
            dx, dy, dz = tx - ex, ty - ey, tz - ez
            err = math.sqrt(dx * dx + dy * dy + dz * dz)
            yaw_err = _wrap_angle(float(yaw) - st["eef_yaw"]) if yaw is not None else 0.0
            if err <= float(tol) and (yaw is None or abs(yaw_err) <= 0.08):
                reached = True
                break
            kp = 5.5
            act = [
                max(-1.0, min(1.0, dx * kp)),
                max(-1.0, min(1.0, dy * kp)),
                max(-1.0, min(1.0, dz * kp)),
                0.0,
                0.0,
                max(-1.0, min(1.0, yaw_err * 2.5)) if yaw is not None else 0.0,
                grip_cmd,
            ]
            if not self._step_once(act):
                break
            steps_done += 1
        with self._lock:
            final_st = self._build_state_locked()
        return {
            "status": "ok",
            "reached": reached,
            "pos_err_m": round(err, 4),
            "eef_pos": final_st["eef_pos"],
            "steps": steps_done,
            "executed_steps": steps_done,
            "steps_used": final_st["steps_used"],
            "remaining_steps": final_st["remaining_steps"],
        }

    def move_delta(
        self,
        dpos: Sequence[float],
        dyaw: float = 0.0,
        gripper: str | None = None,
        steps: int = 20,
    ) -> dict[str, Any]:
        with self._lock:
            st = self._build_state_locked()
        target = [
            st["eef_pos"][0] + float(dpos[0]),
            st["eef_pos"][1] + float(dpos[1]),
            st["eef_pos"][2] + float(dpos[2]),
        ]
        target_yaw = (st["eef_yaw"] + float(dyaw)) if abs(float(dyaw)) > 1e-6 else None
        return self.move_to(target, yaw=target_yaw, gripper=gripper, max_steps=max(5, int(steps)), tol=0.008)

    def _read_arm_effort_and_speed_locked(self) -> tuple[list[float], list[float]]:
        """Read gravity/Coriolis-compensated 7-DoF Panda joint actuator torque residual and speed."""
        d = self._data
        n_arm = min(7, len(d.qfrc_actuator), len(d.qfrc_bias), len(d.qvel))
        effort = [float(d.qfrc_actuator[i] - d.qfrc_bias[i]) for i in range(n_arm)]
        speed = [float(d.qvel[i]) for i in range(n_arm)]
        return effort, speed

    def tare_contact(self) -> dict[str, Any]:
        """Capture zero-motion baseline joint effort residual before contact-rich phases."""
        with self._lock:
            eff, spd = self._read_arm_effort_and_speed_locked()
            tare = capture_contact_tare(eff, joint_velocities=spd, max_static_speed=0.25)
            if tare.valid:
                self._contact_tare = tare
            return {
                "status": "ok" if tare.valid else "non_static_tare_rejected",
                "valid": tare.valid,
                "reason": tare.reason,
                "joint_speed_norm": tare.joint_speed_norm,
                "evidence_source": self.evidence_source,
            }

    def move_guarded_segments(
        self,
        segments: Sequence[Mapping[str, Any]],
        *,
        guard_mode: str = "gentle_touchdown",
        preload_hold_policy: str | None = None,
        tare_before_motion: bool = False,
        command_id: str | None = None,
        non_idempotent: bool = False,
    ) -> dict[str, Any]:
        """Execute up to 16 guarded Cartesian micro-segments (`--next` style) under `ProprioceptiveContactMonitor`."""
        if not segments or len(segments) > 16:
            raise ValueError("move_guarded_segments requires 1..16 segment dicts")
        spec = resolve_guard_spec(guard_mode, preload_hold_policy=preload_hold_policy)
        cid = str(command_id or f"guarded-{self._task_name}-{self._step_seq + 1}")
        if tare_before_motion:
            self.tare_contact()
        with self._lock:
            st0 = self._build_state_locked()
            monitor = ProprioceptiveContactMonitor(
                st0["eef_pos"],
                spec=spec,
                tare=self._contact_tare,
                evidence_source=self.evidence_source,
            )

        exec_segs = 0
        halted_seg: int | None = None
        for seg_idx, seg in enumerate(segments):
            if seg.get("gripper") is not None:
                with self._lock:
                    self._grip_cmd = 1.0 if str(seg["gripper"]).lower() == "close" else -1.0
            seg_steps = max(1, min(80, int(seg.get("steps", 20))))
            with self._lock:
                cur_st = self._build_state_locked()
            cur_ref = monitor.accepted_ref_xyz_m
            if "pos" in seg and seg["pos"] is not None:
                p_tgt = seg["pos"]
                total_d = [float(p_tgt[i]) - cur_ref[i] for i in range(3)]
            else:
                dp = seg.get("dpos") or [0.0, 0.0, 0.0]
                total_d = [float(dp[0]), float(dp[1]), float(dp[2])]
            tgt_yaw = (
                float(seg["yaw"])
                if seg.get("yaw") is not None
                else (
                    cur_st["eef_yaw"] + float(seg["dyaw"])
                    if seg.get("dyaw") is not None and abs(float(seg["dyaw"])) > 1e-6
                    else None
                )
            )
            step_delta = [total_d[i] / float(seg_steps) for i in range(3)]
            seg_halted = False
            for _ in range(seg_steps):
                with self._lock:
                    if self._steps_used >= self._max_steps:
                        seg_halted = True
                        break
                    st = self._build_state_locked()
                    eff, _ = self._read_arm_effort_and_speed_locked()
                    grip_cmd = self._grip_cmd
                upd = monitor.step(step_delta, st["eef_pos"], joint_effort=eff)
                if upd["halt"]:
                    halted_seg = seg_idx
                    seg_halted = True
                    break
                ref_xyz = upd["accepted_ref_xyz_m"]
                clipped_set = set(upd["clipped_axes"])
                dx, dy, dz = ref_xyz[0] - st["eef_pos"][0], ref_xyz[1] - st["eef_pos"][1], ref_xyz[2] - st["eef_pos"][2]
                yaw_err = _wrap_angle(float(tgt_yaw) - st["eef_yaw"]) if tgt_yaw is not None else 0.0
                kp_osc = 20.0
                ff_x = 0.0 if "x" in clipped_set else step_delta[0] * kp_osc
                ff_y = 0.0 if "y" in clipped_set else step_delta[1] * kp_osc
                ff_z = 0.0 if "z" in clipped_set else step_delta[2] * kp_osc
                act = [
                    max(-1.0, min(1.0, dx * kp_osc + ff_x)),
                    max(-1.0, min(1.0, dy * kp_osc + ff_y)),
                    max(-1.0, min(1.0, dz * kp_osc + ff_z)),
                    0.0,
                    0.0,
                    max(-1.0, min(1.0, yaw_err * 2.5)) if tgt_yaw is not None else 0.0,
                    grip_cmd,
                ]
                if not self._step_once(act):
                    seg_halted = True
                    break
            if seg_halted and halted_seg is not None:
                break
            exec_segs += 1
            if seg_halted:
                break

        with self._lock:
            final_st = self._build_state_locked()
            final_eff, _ = self._read_arm_effort_and_speed_locked()
            receipt = monitor.finalize(
                final_st["eef_pos"],
                joint_effort=final_eff,
                executed_segments=exec_segs,
                total_segments=len(segments),
                halted_segment_index=halted_seg,
            ).to_dict()
            self._last_contact_receipt = receipt
            req_reconcile = bool(non_idempotent and receipt["status"] == "hard_guard_aborted")
            ledger_rec = {
                "command_id": cid,
                "status": "partial_halt" if receipt["status"] == "hard_guard_aborted" else "committed",
                "executed_segments": exec_segs,
                "total_segments": len(segments),
                "halted_segment_index": halted_seg,
                "post_stop_state": receipt["post_stop_state"],
                "eef_pos": final_st["eef_pos"],
                "step_seq": self._step_seq,
                "evidence_source": self.evidence_source,
            }
            self._command_ledger[cid] = ledger_rec
            self._last_command = {
                "command_id": cid,
                "status": ledger_rec["status"],
                "steps": [{"action": "move_guarded_segments", "executed_segments": exec_segs}],
            }
        return {
            "status": receipt["status"],
            "command_id": cid,
            "eef_pos": final_st["eef_pos"],
            "executed_segments": exec_segs,
            "total_segments": len(segments),
            "requires_reconciliation": req_reconcile,
            "contact_receipt": receipt,
            "steps_used": final_st["steps_used"],
            "remaining_steps": final_st["remaining_steps"],
        }

    def probe_contact_state(
        self,
        axis: str = "z",
        direction_sign: float = -1.0,
        probe_retract_m: float = 0.0010,
    ) -> dict[str, Any]:
        """Execute a sub-mm micro-unloading pulse to distinguish `sustained_preload`, `unloaded_kissing`, and `contact_lost`."""
        ax = str(axis or "z").strip().lower()
        if ax not in AXIS_NAMES:
            raise ValueError(f"axis must be one of {AXIS_NAMES}")
        ax_i = AXIS_NAMES.index(ax)
        sign = 1.0 if float(direction_sign) >= 0.0 else -1.0
        cmd_r = max(0.0004, min(0.0030, abs(float(probe_retract_m))))

        with self._lock:
            st_before = self._build_state_locked()
            eff_b, _ = self._read_arm_effort_and_speed_locked()
            e_before = compute_tared_effort_residual(eff_b, self._contact_tare)
            grip_cmd = self._grip_cmd
        p0 = list(st_before["eef_pos"])

        # 1. Micro-retract opposite to contact direction `sign`
        act_ret = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip_cmd]
        act_ret[ax_i] = max(-0.25, min(0.25, -sign * cmd_r * 65.0))
        self._step_once(act_ret)
        with self._lock:
            st_ret = self._build_state_locked()
            eff_r, _ = self._read_arm_effort_and_speed_locked()
            e_ret = compute_tared_effort_residual(eff_r, self._contact_tare)
        actual_retract = max(0.0, (st_ret["eef_pos"][ax_i] - p0[ax_i]) * (-sign))

        # 2. Micro-readvance slightly past prior stop (+0.6 mm) to detect yielded/separated surface
        act_adv = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip_cmd]
        act_adv[ax_i] = max(-0.30, min(0.30, sign * (cmd_r + 0.0006) * 65.0))
        self._step_once(act_adv)
        with self._lock:
            st_after = self._build_state_locked()
            eff_a, _ = self._read_arm_effort_and_speed_locked()
            e_after = compute_tared_effort_residual(eff_a, self._contact_tare)
        actual_readv = max(0.0, (st_after["eef_pos"][ax_i] - st_ret["eef_pos"][ax_i]) * sign)

        probe_res = evaluate_micro_unloading_probe(
            probe_retract_m=cmd_r,
            actual_retract_m=actual_retract,
            effort_before=e_before,
            effort_at_retract=e_ret,
            actual_readvance_m=actual_readv,
            effort_after_readvance=e_after,
        )
        return {
            "status": "ok",
            "axis": ax,
            "eef_pos": st_after["eef_pos"],
            "evidence_source": self.evidence_source,
            "hardware_approval": False,
            **probe_res,
        }

    def query_command_status(self, command_id: str) -> dict[str, Any]:
        """Reconcile outcome of a dispatched host command from the authoritative host ledger."""
        cid = str(command_id or "").strip()
        with self._lock:
            st = self._build_state_locked()
            rec = self._command_ledger.get(cid)
            if rec is None:
                return {
                    "status": "ok",
                    "command_id": cid,
                    "ledger_state": "not_dispatched",
                    "eef_pos": st["eef_pos"],
                    "step_seq": self._step_seq,
                    "evidence_source": self.evidence_source,
                }
            return {
                "status": "ok",
                "ledger_state": rec["status"],
                **rec,
                "live_eef_pos": st["eef_pos"],
            }

    def step_raw(self, action_7d: Sequence[float], steps: int = 1) -> dict[str, Any]:
        vals = [float(x) for x in action_7d]
        if len(vals) != 7:
            raise ValueError("step_raw requires a 7-element action vector")
        n = max(1, min(60, int(steps)))
        executed = 0
        for _ in range(n):
            if not self._step_once(vals):
                break
            executed += 1
        with self._lock:
            st = self._build_state_locked()
        return {
            "status": "ok",
            "eef_pos": st["eef_pos"],
            "steps_used": st["steps_used"],
            "executed_steps": executed,
            "remaining_steps": st["remaining_steps"],
        }

    def verify_task(self, task_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            passed = bool(self._env._check_success())
            st = self._build_state_locked()
            init_z = float(self._init_obj_pos[2]) if self._init_obj_pos is not None else 0.0
            lift_delta = round(max(0.0, self._max_obj_z_seen - init_z), 4)
            metrics: dict[str, Any] = {
                "task": self._task_name,
                "seed": self._seed,
                "steps_used": self._steps_used,
                "max_steps": self._max_steps,
                "min_eef_to_obj_m": round(self._min_eef_to_obj_m, 4),
                "obj_lift_delta_m": lift_delta,
            }
            if self._min_obj_to_goal_m < 9.0:
                metrics["min_obj_to_goal_m"] = round(self._min_obj_to_goal_m, 4)
            if self._task_name == "Door":
                metrics["max_handle_qpos"] = round(self._max_handle_qpos, 4)
                metrics["max_hinge_qpos"] = round(self._max_hinge_qpos, 4)
                metrics["hinge_qpos"] = st.get("hinge_qpos")
            if passed:
                detail = f"Robosuite `{self._task_name}` oracle passed in {self._steps_used}/{self._max_steps} steps."
            elif self._task_name == "Door":
                detail = (
                    f"Door not open past threshold (hinge_qpos={st.get('hinge_qpos')}, "
                    f"max_handle={metrics['max_handle_qpos']} rad, min_eef_dist={metrics['min_eef_to_obj_m']}m)."
                )
            else:
                detail = (
                    f"Robosuite `{self._task_name}` oracle not satisfied "
                    f"(lift_delta={lift_delta}m, min_eef_dist={metrics['min_eef_to_obj_m']}m, "
                    f"min_goal_xy={metrics.get('min_obj_to_goal_m', 'n/a')}m)."
                )
            return {
                "passed": passed,
                "status": "passed" if passed else "unsatisfied",
                "detail": detail,
                "metrics": metrics,
            }

    # ------------------------------------------------------------------
    # Leaderboard Task Catalog & Archived Verified Skills
    # ------------------------------------------------------------------

    def low_level_task_catalog(self) -> list[dict[str, Any]]:
        return [dict(ROBOSUITE_TASK_SPECS[k]) for k in ROBOSUITE_TASKS]

    def archived_leaderboard_skills(self, workspace_dir: Path) -> list[dict[str, Any]]:
        repo_root = workspace_dir.parent if (workspace_dir.parent / "experiments").is_dir() else workspace_dir
        pol_dir = repo_root / "experiments" / "trax-2.0-m1" / "robosuite-v4" / "policies"
        if not pol_dir.is_dir():
            return []
        method_labels = {
            "craft_full": ("SIRA Self-Evolved Skill", "verified"),
            "strong_zeroshot": ("Strong Zero-Shot Baseline", "verified"),
            "aspire_protocol": ("ASPIRE Baseline", "verified"),
        }
        items: list[dict[str, Any]] = []
        for task_name in ROBOSUITE_TASKS:
            for mkey, (mlabel, st_badge) in method_labels.items():
                py_file = pol_dir / f"{task_name}_{mkey}.py"
                if not py_file.is_file():
                    continue
                src = py_file.read_text(encoding="utf-8")
                rel_key = f"archive:robosuite/{task_name}_{mkey}.py"
                md_key = f"archive:robosuite/{task_name}_{mkey}.md"
                items.append(
                    {
                        "task_id": task_name,
                        "skill_label": f"{task_name} · {mlabel}",
                        "method_id": mkey,
                        "embodiment_id": "robosuite-panda-v4",
                        "evidence_source": self.evidence_source,
                        "source_sha256": digest(src),
                        "mcp_tools_sha256": "",
                        "urdf_sha256": "",
                        "verified_utc": "archived · robosuite-v4",
                        "skill_md_path": md_key,
                        "skill_py_path": rel_key,
                        "status": st_badge,
                        "archive_py_abspath": str(py_file),
                        "archive_md_content": (
                            f"# {task_name} — {mlabel}\n\n"
                            f"- **Leaderboard Suite**: Robosuite v4 (7-DoF Franka Panda · `OSC_POSE` 20 Hz)\n"
                            f"- **Task**: `{task_name}`\n"
                            f"- **Method**: `{mkey}`\n"
                            f"- **Evidence Source**: `simulator` (hardware_approval=`False`)\n"
                            f"- **Source Path**: `{py_file.relative_to(repo_root)}`\n\n"
                            f"{ROBOSUITE_TASK_SPECS[task_name]['instruction']}\n"
                        ),
                    }
                )
        return items

    # ------------------------------------------------------------------
    # SceneHostDriver Protocol & Multi-Camera EGL Rendering
    # ------------------------------------------------------------------

    def embodiment_manifest(self) -> Any:
        from .plugin import EmbodimentManifest

        return EmbodimentManifest(
            embodiment_id="robosuite-panda-v4",
            display_name="Robosuite v4 · Franka Panda (4-Task Leaderboard)",
            evidence_source=self.evidence_source,
            execution_authority="robosuite-mujoco-osc",
            perception_owner="robosuite-mujoco-sim",
            kinematics_notes="7-DoF Franka Emika Panda with 20 Hz OSC_POSE controller across Lift, PickPlaceCan, NutAssemblySquare, and Door.",
        )

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        discovered = DiscoveredCapabilities(
            execution_authority="robosuite-mujoco-osc",
            perception_owner="robosuite-mujoco-sim",
            sdk_version="robosuite-v4-osc-1.0",
            allowed_methods=self.ALLOWED_METHODS,
            sdk_contract_sha256=self._contract_sha,
            device_bundle_id=f"robosuite-panda-{self._task_name.lower()}",
            device_bundle_sha256=self._contract_sha,
            runtime_status=str(self._last_command.get("status", "idle")),
        )
        return CapabilityCheckResult(
            status="ready",
            discovered=discovered,
            detail=f"Robosuite v4 Panda host ready (active_task={self._task_name}, seed={self._seed})",
        )

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        allowed = set(self.ALLOWED_METHODS)
        missing = [m for m in required_methods if m not in allowed]
        return {
            "status": "missing_capabilities" if missing else "ready",
            "missing_methods": missing,
            "detail": f"Missing methods: {', '.join(missing)}" if missing else "All capabilities present",
        }

    def _build_scene_objects_list_locked(self, st: Mapping[str, Any]) -> list[dict[str, Any]]:
        objs_list: list[dict[str, Any]] = []
        for name, info in (st.get("objects") or {}).items():
            pos = list(info["pos"])
            objs_list.append(
                {
                    "id": name,
                    "object_id": name,
                    "label": name,
                    "semantic_class": name,
                    "confidence": 1.0,
                    "world_m": pos,
                    "center_world_m": pos,
                    "yaw_rad": info["yaw"],
                    "reachable_in_workspace": True,
                }
            )
        return objs_list

    def _build_mcp_scene_resource(self) -> dict[str, Any]:
        with self._lock:
            st = self._build_state_locked()
            objs_list = self._build_scene_objects_list_locked(st)
            zones = {"goal": list(st["goal_pos"])} if st.get("goal_pos") else {}
            return {
                "scene": {
                    "status": "ok",
                    "step_seq": self._step_seq,
                    "objects": objs_list,
                    "zones": zones,
                },
                "robot": {
                    "ee_pos_m": list(st["eef_pos"]),
                    "eef_yaw_rad": st["eef_yaw"],
                    "gripper_width_m": st["gripper_width"],
                },
                "robosuite_state": st,
            }

    def observe_scene(self) -> SceneObservationResult:
        with self._lock:
            now_ns = time.time_ns()
            st = self._build_state_locked()
            objs_list = self._build_scene_objects_list_locked(st)
            snapshot = {
                "source": "Robosuite-MuJoCo-Sim",
                "simulator_engine": "mujoco",
                "timestamp_ns": now_ns,
                "step_seq": self._step_seq,
                **st,
                "objects": objs_list,
                "objects_by_name": dict(st.get("objects") or {}),
                "cameras_available": list(self.list_cameras()),
            }
            return SceneObservationResult(
                status="ok",
                evidence_source=self.evidence_source,
                snapshot_sha256=digest(snapshot),
                timestamp_ns=now_ns,
                age_ms=0.0,
                bound_objects={},
                raw_snapshot=snapshot,
                detail=f"Robosuite `{self._task_name}` simulator observation (step={self._steps_used}/{self._max_steps})",
            )

    def get_live_runtime(self) -> dict[str, Any]:
        return {
            "status": str(self._last_command.get("status", "idle")),
            "command_id": self._last_command.get("command_id"),
            "steps": list(self._last_command.get("steps") or []),
            "simulator_engine": "mujoco",
            "active_task": self._task_name,
            "seed": self._seed,
        }

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        task_id = str(scenario.get("task_id") or scenario.get("preset") or self._task_name)
        seed = int(scenario.get("seed", self._seed))
        return self.reset_task(task_id=task_id, seed=seed)

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        return ReconciliationResult.from_local_execution(command_id, self._last_command)

    def list_cameras(self) -> tuple[str, ...]:
        return ("agentview", "robot0_eye_in_hand")

    def _ensure_renderer_on_egl_thread(self) -> Any:
        m = self._model
        mid = id(m)
        if self._renderer is None or self._renderer_model_id != mid:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:  # noqa: BLE001
                    pass
            self._renderer = self._mj.Renderer(m, height=self._render_height, width=self._render_width)
            self._renderer_model_id = mid
        return self._renderer

    def _render_camera_on_egl_thread(self, camera_name: str) -> bytes:
        from PIL import Image

        with self._lock:
            renderer = self._ensure_renderer_on_egl_thread()
            self._mj.mj_forward(self._model, self._data)
            renderer.update_scene(self._data, camera=camera_name)
            rgb = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        if camera_name not in self.list_cameras():
            return None
        jpg = self._render_executor.submit(self._render_camera_on_egl_thread, camera_name).result(timeout=10.0)
        return jpg, "image/jpeg"

    def render_sim_view(self, azimuth: float, elevation: float, distance: float) -> bytes:
        return self._render_executor.submit(self._render_sim_view_on_egl_thread, azimuth, elevation, distance).result(timeout=10.0)

    def _render_sim_view_on_egl_thread(self, azimuth: float, elevation: float, distance: float) -> bytes:
        from PIL import Image

        camera = self._mj.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        with self._lock:
            renderer = self._ensure_renderer_on_egl_thread()
            camera.lookat[:] = [0.0, 0.0, 0.88]
            renderer.disable_depth_rendering()
            renderer.update_scene(self._data, camera=camera)
            pixels = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Live 60 FPS Three.js WebGL Scene Manifest & Pose Stream (`TXSM`)
    # ------------------------------------------------------------------

    def _ensure_sim_scene_cache(self) -> dict[str, Any]:
        with self._lock:
            cached = self._sim_scene_cache
            if cached is not None and cached.get("model_id") == id(self._model):
                return cached

            from PIL import Image

            mj = self._mj
            np = self._np
            m = self._model
            geom_type_map = {
                int(mj.mjtGeom.mjGEOM_PLANE): "plane",
                int(mj.mjtGeom.mjGEOM_BOX): "box",
                int(mj.mjtGeom.mjGEOM_SPHERE): "sphere",
                int(mj.mjtGeom.mjGEOM_CAPSULE): "capsule",
                int(mj.mjtGeom.mjGEOM_CYLINDER): "cylinder",
                int(mj.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
                int(mj.mjtGeom.mjGEOM_MESH): "mesh",
            }
            rgb_role = int(mj.mjtTextureRole.mjTEXROLE_RGB) if hasattr(mj, "mjtTextureRole") else 1

            geoms: list[dict[str, Any]] = []
            geom_ids: list[int] = []
            used_meshes: set[int] = set()
            used_mats: set[int] = set()
            used_textures: set[int] = set()

            for gid in range(int(m.ngeom)):
                # In Robosuite, geom_group == 1 holds all textured visual geoms (Panda links, table, cube/can/nut/door).
                # geom_group == 0 holds untextured collision hulls and geom_group >= 2 holds EEF debug spheres.
                if int(m.geom_group[gid]) != 1:
                    continue
                gtype = geom_type_map.get(int(m.geom_type[gid]))
                if gtype is None:
                    continue
                name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                mat_id = int(m.geom_matid[gid])
                mesh_id = int(m.geom_dataid[gid]) if gtype == "mesh" else -1
                if gtype == "mesh" and mesh_id < 0:
                    continue
                if mat_id >= 0:
                    used_mats.add(mat_id)
                if mesh_id >= 0:
                    used_meshes.add(mesh_id)
                rgba = [round(float(x), 4) for x in m.geom_rgba[gid]]
                size = [round(float(x), 5) for x in m.geom_size[gid]]
                geoms.append(
                    {
                        "id": gid,
                        "name": name,
                        "type": gtype,
                        "size": size,
                        "mat_id": mat_id if mat_id >= 0 else None,
                        "rgba": rgba,
                        "mesh_id": mesh_id if mesh_id >= 0 else None,
                    }
                )
                geom_ids.append(gid)

            materials: dict[str, dict[str, Any]] = {}
            for mid in sorted(used_mats):
                tid = int(m.mat_texid[mid, rgb_role]) if m.mat_texid.ndim == 2 else int(m.mat_texid[mid])
                if tid >= 0 and int(m.tex_type[tid]) == 0:
                    used_textures.add(tid)
                else:
                    tid = -1
                materials[str(mid)] = {
                    "id": mid,
                    "rgba": [round(float(x), 4) for x in m.mat_rgba[mid]],
                    "specular": round(float(m.mat_specular[mid]), 3),
                    "shininess": round(float(m.mat_shininess[mid]), 3),
                    "reflectance": round(float(m.mat_reflectance[mid]), 3),
                    "tex_id": tid if tid >= 0 else None,
                    "tex_repeat": [round(float(x), 3) for x in m.mat_texrepeat[mid]],
                }

            mesh_blobs: dict[int, tuple[bytes, str, str]] = {}
            meshes_meta: dict[str, dict[str, Any]] = {}
            hasher = hashlib.sha256()
            hasher.update(self._task_name.encode("utf-8"))
            for mesh_id in sorted(used_meshes):
                v_adr = int(m.mesh_vertadr[mesh_id])
                v_num = int(m.mesh_vertnum[mesh_id])
                f_adr = int(m.mesh_faceadr[mesh_id])
                f_num = int(m.mesh_facenum[mesh_id])
                verts = np.ascontiguousarray(m.mesh_vert[v_adr : v_adr + v_num], dtype="<f4")
                faces_raw = m.mesh_face[f_adr : f_adr + f_num]
                if v_num <= 65535:
                    idx_bytes = 2
                    indices = np.ascontiguousarray(faces_raw, dtype="<u2")
                else:
                    idx_bytes = 4
                    indices = np.ascontiguousarray(faces_raw, dtype="<u4")
                payload = struct.pack("<4sIII", b"TXSM", v_num, f_num, idx_bytes) + verts.tobytes() + indices.tobytes()
                etag = hashlib.sha256(payload).hexdigest()[:16]
                hasher.update(etag.encode("ascii"))
                mesh_blobs[mesh_id] = (payload, "application/octet-stream", etag)
                mname = mj.mj_id2name(m, mj.mjtObj.mjOBJ_MESH, mesh_id) or f"mesh_{mesh_id}"
                meshes_meta[str(mesh_id)] = {
                    "id": mesh_id,
                    "name": mname,
                    "vert_count": v_num,
                    "face_count": f_num,
                    "etag": etag,
                }

            tex_blobs: dict[int, tuple[bytes, str, str]] = {}
            tex_meta: dict[str, dict[str, Any]] = {}
            for tid in sorted(used_textures):
                w = int(m.tex_width[tid])
                h = int(m.tex_height[tid])
                nch = int(m.tex_nchannel[tid])
                adr = int(m.tex_adr[tid])
                raw = np.asarray(m.tex_data[adr : adr + w * h * nch], dtype=np.uint8).reshape((h, w, nch))
                raw = np.flipud(raw)
                img = Image.fromarray(raw[:, :, :3] if nch >= 3 else raw[:, :, 0])
                if img.mode != "RGB":
                    img = img.convert("RGB")
                if max(img.width, img.height) > 512:
                    img.thumbnail((512, 512), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=86)
                data = buf.getvalue()
                etag = hashlib.sha256(data).hexdigest()[:16]
                hasher.update(etag.encode("ascii"))
                tex_blobs[tid] = (data, "image/jpeg", etag)
                tex_meta[str(tid)] = {"id": tid, "width": img.width, "height": img.height, "etag": etag}

            lookat = [0.08, 0.25, 0.88] if self._task_name == "PickPlaceCan" else [0.0, 0.0, 0.88]
            hasher.update(json.dumps(geoms, sort_keys=True).encode("utf-8"))
            scene_hash = hasher.hexdigest()[:16]
            manifest = {
                "schema": "sira.sim_scene.v1",
                "scene_hash": scene_hash,
                "default_camera": {
                    "lookat": lookat,
                    "azimuth": 135,
                    "elevation": -24,
                    "distance": 1.35,
                },
                "geoms": geoms,
                "materials": materials,
                "meshes": meshes_meta,
                "textures": tex_meta,
            }
            cache = {
                "model_id": id(m),
                "manifest": manifest,
                "geom_ids": geom_ids,
                "mesh_blobs": mesh_blobs,
                "tex_blobs": tex_blobs,
                "scene_hash": scene_hash,
            }
            self._sim_scene_cache = cache
            return cache

    def get_sim_scene_manifest(self) -> dict[str, Any]:
        return self._ensure_sim_scene_cache()["manifest"]

    def get_sim_scene_mesh(self, mesh_id: int) -> tuple[bytes, str, str] | None:
        return self._ensure_sim_scene_cache()["mesh_blobs"].get(int(mesh_id))

    def get_sim_scene_texture(self, tex_id: int) -> tuple[bytes, str, str] | None:
        return self._ensure_sim_scene_cache()["tex_blobs"].get(int(tex_id))

    def get_sim_scene_poses(self) -> dict[str, Any]:
        cache = self._ensure_sim_scene_cache()
        geom_ids: list[int] = cache["geom_ids"]
        mj = self._mj
        q = self._np.zeros(4, dtype=self._np.float64)
        pos_flat: list[float] = []
        quat_flat: list[float] = []
        alpha_flat: list[float] = []
        with self._lock:
            xpos = self._data.geom_xpos
            xmat = self._data.geom_xmat
            geom_rgba = self._model.geom_rgba
            mat_rgba = self._model.mat_rgba
            geom_matid = self._model.geom_matid
            for gid in geom_ids:
                p = xpos[gid]
                pos_flat.extend((round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5)))
                mj.mju_mat2Quat(q, xmat[gid])
                quat_flat.extend((round(float(q[1]), 5), round(float(q[2]), 5), round(float(q[3]), 5), round(float(q[0]), 5)))
                mid = int(geom_matid[gid])
                a = float(mat_rgba[mid, 3]) if mid >= 0 else float(geom_rgba[gid, 3])
                alpha_flat.append(round(a, 3))
            step_seq = int(self._step_seq)
            st = self._build_state_locked()
            objs_list = self._build_scene_objects_list_locked(st)
        return {
            "scene_hash": cache["scene_hash"],
            "step_seq": step_seq,
            "geom_ids": geom_ids,
            "pos": pos_flat,
            "quat": quat_flat,
            "alpha": alpha_flat,
            "object_observation": {
                "step_seq": step_seq,
                "status": "ok",
                "frame_id": "sim_world",
                "evidence_source": self.evidence_source,
                "objects": objs_list,
            },
        }

    # ------------------------------------------------------------------
    # Governed MCP Server Registration
    # ------------------------------------------------------------------

    def register_mcp(self, server: Any, lock: threading.RLock) -> None:
        from .mcp_protocol import MCPResourceSpec, MCPToolSpec

        server.register_tool(
            MCPToolSpec(
                name="get_state",
                description=(
                    "Read live Robosuite Panda EEF pose (`eef_pos`, `eef_quat`, `eef_yaw`, `gripper_width`), "
                    "object poses (`objects`), `goal_pos`, articulated joint states (`handle_qpos`, `hinge_qpos`), "
                    "and step budget (`steps_used`, `max_steps`)."
                ),
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
                idempotent=True,
                initial_observation=True,
            ),
            lambda _args: self.get_state(),
        )
        server.register_tool(
            MCPToolSpec(
                name="move_to",
                description=(
                    "Closed-loop operational-space move to world `[x, y, z]` with optional wrist `yaw` (rad), "
                    "`gripper` ('open'|'close'|null), `max_steps`, and position tolerance `tol` (m)."
                ),
                input_schema={
                    "type": "object",
                    "required": ["pos"],
                    "properties": {
                        "pos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "yaw": {"type": ["number", "null"], "default": None},
                        "gripper": {"type": ["string", "null"], "default": None},
                        "max_steps": {"type": "integer", "default": 60},
                        "tol": {"type": "number", "default": 0.012},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.move_to(
                args["pos"],
                yaw=args.get("yaw"),
                gripper=args.get("gripper"),
                max_steps=int(args.get("max_steps", 60)),
                tol=float(args.get("tol", 0.012)),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="move_delta",
                description="Relative operational-space motion `[dx, dy, dz]` + optional `dyaw` over `steps` ticks.",
                input_schema={
                    "type": "object",
                    "required": ["dpos"],
                    "properties": {
                        "dpos": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "dyaw": {"type": "number", "default": 0.0},
                        "gripper": {"type": ["string", "null"], "default": None},
                        "steps": {"type": "integer", "default": 20},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.move_delta(
                args["dpos"],
                dyaw=float(args.get("dyaw", 0.0)),
                gripper=args.get("gripper"),
                steps=int(args.get("steps", 20)),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="set_gripper",
                description="Actuate parallel-jaw gripper ('open' or 'close') for `steps` physics ticks.",
                input_schema={
                    "type": "object",
                    "required": ["action"],
                    "properties": {
                        "action": {"type": "string", "enum": ["open", "close"]},
                        "steps": {"type": "integer", "default": 15},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.set_gripper(str(args["action"]), steps=int(args.get("steps", 15))),
        )
        server.register_tool(
            MCPToolSpec(
                name="step_raw",
                description="Apply raw 7-DoF OSC action `[dx, dy, dz, drx, dry, drz, grip]` for `steps` ticks.",
                input_schema={
                    "type": "object",
                    "required": ["action_7d"],
                    "properties": {
                        "action_7d": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                        "steps": {"type": "integer", "default": 1},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.step_raw(args["action_7d"], steps=int(args.get("steps", 1))),
        )
        server.register_tool(
            MCPToolSpec(
                name="reset_task",
                description="Reset Robosuite task (`Lift`, `PickPlaceCan`, `NutAssemblySquare`, `Door`) with deterministic `seed`.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string", "default": "Lift"},
                        "seed": {"type": "integer", "default": 11},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.reset_task(task_id=args.get("task_id"), seed=int(args.get("seed", 11))),
        )
        server.register_tool(
            MCPToolSpec(
                name="verify_task",
                description="Evaluate official Robosuite `env._check_success()` oracle and factual kinematic progress.",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string", "default": "Lift"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.verify_task(task_id=args.get("task_id")),
        )
        server.register_tool(
            MCPToolSpec(
                name="tare_contact",
                description="Capture static baseline joint effort residual before contact-rich motion phases.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=False,
                idempotent=True,
            ),
            lambda _args: self.tare_contact(),
        )
        server.register_tool(
            MCPToolSpec(
                name="move_guarded_segments",
                description=(
                    "Execute 1..16 Cartesian micro-segments under axis-wise soft/hard proprioceptive contact guard "
                    "(`guard_mode` in {'free_transit','gentle_touchdown','firm_seat','sliding_align'}), returning "
                    "`contact_receipt` with `post_stop_state` in {'free_space','sustained_preload','unloaded_kissing','contact_lost','hard_guard_aborted'}."
                ),
                input_schema={
                    "type": "object",
                    "required": ["segments"],
                    "properties": {
                        "segments": {"type": "array", "minItems": 1, "maxItems": 16, "items": {"type": "object"}},
                        "guard_mode": {"type": "string", "default": "gentle_touchdown"},
                        "preload_hold_policy": {"type": ["string", "null"], "default": None},
                        "tare_before_motion": {"type": "boolean", "default": False},
                        "command_id": {"type": ["string", "null"], "default": None},
                        "non_idempotent": {"type": "boolean", "default": False},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.move_guarded_segments(
                args["segments"],
                guard_mode=str(args.get("guard_mode", "gentle_touchdown")),
                preload_hold_policy=args.get("preload_hold_policy"),
                tare_before_motion=bool(args.get("tare_before_motion", False)),
                command_id=args.get("command_id"),
                non_idempotent=bool(args.get("non_idempotent", False)),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="probe_contact_state",
                description="Run sub-mm micro-unloading pulse along `axis` ('x'|'y'|'z') to disambiguate sustained preload vs unloaded kissing vs contact lost.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "axis": {"type": "string", "enum": ["x", "y", "z"], "default": "z"},
                        "direction_sign": {"type": "number", "default": -1.0},
                        "probe_retract_m": {"type": "number", "default": 0.0010},
                    },
                },
                read_only=False,
                idempotent=True,
            ),
            lambda args: self.probe_contact_state(
                axis=str(args.get("axis", "z")),
                direction_sign=float(args.get("direction_sign", -1.0)),
                probe_retract_m=float(args.get("probe_retract_m", 0.0010)),
            ),
        )
        server.register_tool(
            MCPToolSpec(
                name="query_command_status",
                description="Reconcile execution status (`committed`, `partial_halt`, `not_dispatched`) of a host command.",
                input_schema={
                    "type": "object",
                    "required": ["command_id"],
                    "properties": {"command_id": {"type": "string"}},
                },
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.query_command_status(str(args["command_id"])),
        )

        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/state",
                name="Live Robosuite Panda State",
                description="Authoritative simulator state JSON (`evidence_source=simulator`).",
                mime_type="application/json",
            ),
            lambda: ("application/json", json.dumps(self._build_mcp_scene_resource(), indent=2)),
        )
        for cam in self.list_cameras():
            def _make_cam_reader(c: str):
                def _read() -> tuple[str, str]:
                    fetched = self.fetch_camera_image(c)
                    if fetched is None:
                        return ("image/jpeg", "")
                    return (fetched[1], base64.b64encode(fetched[0]).decode("ascii"))
                return _read

            server.register_resource(
                MCPResourceSpec(
                    uri=f"trax://cameras/{cam}",
                    name=f"Robosuite Camera ({cam})",
                    description=f"Offscreen EGL camera `{cam}`.",
                    mime_type="image/jpeg",
                ),
                _make_cam_reader(cam),
            )
