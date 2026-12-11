"""Five-method Plane-1 hardware and simulator protocol with no external dependencies."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class EmbodimentSpec:
    """Pure physical hardware manifest declared by a Plane-1 RobotDriver (zero task strategy)."""

    embodiment_id: str
    frame_id: str = "base_link"
    arms: tuple[str, ...] = ("arm",)
    arm_dof: int = 6
    effector_dof_per_arm: int = 1
    has_mobile_base: bool = False
    has_torso: bool = False
    has_head: bool = False
    cameras: tuple[str, ...] = ()
    workspace_bounds_m: dict[str, list[float]] = field(default_factory=dict)
    preferred_reach_range_m: tuple[float, float] | None = None
    max_jaw_width_m: float = 0.085
    jaw_symmetry_period_rad: float | None = None
    jaw_pad_calibration: dict[str, Any] | None = None
    tool_length_m: float | None = None
    tool_radius_m: float | None = None
    urdf_uri: str = "sira://robot/urdf"
    urdf_xml: str = ""
    evidence_source: str = "simulator"
    control_hz: float = 20.0
    # Pose settling and gripper completion tolerances used by Plane-1 command receipts.
    steady_state_pos_tol_m: float = 0.005
    steady_state_ang_tol_rad: float = 0.05
    arm_settle_ticks: int = 20
    gripper_settle_ticks: int = 12
    gripper_tol_ratio: float = 0.03
    # Optional measured channels shared by per-arm state and gripper receipts.
    gripper_measurement_fields: tuple[str, ...] = ()
    gripper_completion_states: tuple[str, ...] = ()
    arm_guard_modes: tuple[str, ...] | None = None

    def effective_tool_capsule_dims(self) -> tuple[float, float]:
        """Physical TCP finger-envelope (length_m, radius_m) scaled from hardware jaw geometry unless overridden."""
        jw = max(0.03, float(self.max_jaw_width_m))
        t_len = float(self.tool_length_m) if self.tool_length_m is not None else min(0.055, max(0.028, round(0.48 * jw, 4)))
        t_rad = float(self.tool_radius_m) if self.tool_radius_m is not None else min(0.024, max(0.014, round(0.24 * jw, 4)))
        return (t_len, t_rad)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["arms"] = list(self.arms)
        out["cameras"] = list(self.cameras)
        if self.preferred_reach_range_m is not None:
            out["preferred_reach_range_m"] = list(map(float, self.preferred_reach_range_m))
        return out


def camera_poses_from_frames(
    frames: Sequence[Any], frame_id: str, parent_by_camera: Mapping[str, str | None] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Build synchronized capture-bound camera poses from calibrated frames (never guessing unverified timestamps)."""
    out: list[dict[str, Any]] = []
    for f in frames:
        obs_ns, clk, mat = getattr(f, "observation_ns", None), getattr(f, "sensor_clock_id", None), getattr(f, "world_from_camera_4x4", None)
        if type(obs_ns) is not int or obs_ns < 0 or not isinstance(clk, str) or not clk.strip() or mat is None:
            continue
        cid = str(getattr(f, "camera_id", "") or "")
        rows = mat.tolist() if hasattr(mat, "tolist") else [[float(v) for v in r] for r in mat]
        out.append({
            "camera_id": cid, "frame_id": str(frame_id),
            "parent_effector_id": None if parent_by_camera is None else parent_by_camera.get(cid),
            "camera_convention": str(getattr(f, "camera_convention", None) or "opencv"),
            "frame_from_camera_4x4": rows, "observation_id": str(getattr(f, "observation_id", None) or f"frame_{cid}_{obs_ns}"),
            "observation_ns": obs_ns, "sensor_clock_id": clk,
        })
    return tuple(out)


# Keys that identify the scored harness case rather than the robot's own state. They stay on the private bundle and
# are removed from the policy-facing get_robot_state payload so a skill cannot read task or seed identity.
_PRIVATE_PROPRIOCEPTION_KEYS: frozenset[str] = frozenset({"task_id", "task", "seed", "episode_id", "split_kind"})


@dataclass(frozen=True)
class RawSensorBundle:
    """Calibrated raw sensor and proprioception snapshot returned by Plane-1 read_raw_sensors()."""

    instruction: str
    step_id: int
    remaining_steps: int
    joints_by_arm: dict[str, list[float]] = field(default_factory=dict)
    eef_poses_by_arm: dict[str, dict[str, Any]] = field(default_factory=dict)
    gripper_widths_by_arm: dict[str, float] = field(default_factory=dict)
    base_pose_xyyaw: tuple[float, float, float] | None = None
    torso_z_m: float | None = None
    head_pan_tilt_rad: tuple[float, float] | None = None
    frames: tuple[Any, ...] = ()
    robot_link_capsules_world: tuple[dict[str, Any], ...] = ()
    hardware_alarms: tuple[str, ...] = ()
    extra_proprioception: dict[str, Any] = field(default_factory=dict)
    # Capture time and clock domain of this synchronized snapshot, when supplied by the producer.
    sensor_timestamp_ns: int | None = None
    sensor_clock_id: str | None = None
    # Current articulated tool bounds in the same TCP axes as eef_poses_by_arm.
    tool_capsules_local_by_arm: dict[str, tuple[dict[str, Any], ...]] = field(default_factory=dict)
    # Calibrated, capture-bound CAD depths by moving effector, visible only at the perception boundary.
    robot_depth_references_by_effector: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    camera_poses: tuple[dict[str, Any], ...] = ()
    # Appended so the historical seventh positional argument stays base_pose_xyyaw.
    pad_contact_loads_by_arm: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sensor_timestamp_ns is None and self.sensor_clock_id is None:
            return
        if type(self.sensor_timestamp_ns) is not int or self.sensor_timestamp_ns < 0:
            raise ValueError("sensor_timestamp_ns must be a nonnegative integer paired with sensor_clock_id")
        if not isinstance(self.sensor_clock_id, str) or not self.sensor_clock_id.strip():
            raise ValueError("sensor_clock_id must identify the capture clock for sensor_timestamp_ns")

    def to_robot_state_dict(self, spec: EmbodimentSpec) -> dict[str, Any]:
        """Serialize strictly policy-safe proprioceptive state (never raw pixels or oracle scores)."""
        return {
            "camera_poses": [
                p for p in self.camera_poses
                if self.sensor_timestamp_ns is not None and p.get("sensor_clock_id") == self.sensor_clock_id
                and p.get("observation_ns") == self.sensor_timestamp_ns
            ],
            "instruction": self.instruction, "step_id": int(self.step_id), "remaining_steps": int(self.remaining_steps),
            "embodiment": {
                "embodiment_id": spec.embodiment_id, "frame_id": spec.frame_id, "arms": list(spec.arms),
                "arm_dof": int(spec.arm_dof), "effector_dof_per_arm": int(spec.effector_dof_per_arm),
                "has_mobile_base": bool(spec.has_mobile_base), "has_torso": bool(spec.has_torso), "has_head": bool(spec.has_head),
                "cameras": list(spec.cameras), "workspace_bounds_m": dict(spec.workspace_bounds_m),
                "preferred_reach_range_m": list(spec.preferred_reach_range_m) if spec.preferred_reach_range_m is not None else None,
                "max_jaw_width_m": float(spec.max_jaw_width_m),
                "jaw_symmetry_period_rad": None if spec.jaw_symmetry_period_rad is None else round(float(spec.jaw_symmetry_period_rad), 6),
                "steady_state_pos_tol_m": round(float(spec.steady_state_pos_tol_m), 5),
                "steady_state_ang_tol_rad": round(float(spec.steady_state_ang_tol_rad), 5),
                "gripper_settle_ticks": int(spec.gripper_settle_ticks),
            },
            "joints_by_arm": {k: [float(x) for x in v] for k, v in self.joints_by_arm.items()},
            "eef_poses_by_arm": dict(self.eef_poses_by_arm),
            "gripper_widths_by_arm": {k: float(v) for k, v in self.gripper_widths_by_arm.items()},
            "base_pose_xyyaw": None if self.base_pose_xyyaw is None else [float(v) for v in self.base_pose_xyyaw],
            "torso_z_m": None if self.torso_z_m is None else float(self.torso_z_m),
            "head_pan_tilt_rad": None if self.head_pan_tilt_rad is None else [float(v) for v in self.head_pan_tilt_rad],
            "hardware_alarms": list(self.hardware_alarms),
            # Harness identity must never cross the policy-facing boundary (sira-5jjy): a skill may receive only the
            # natural instruction plus real robot/spatial observations. The bundle keeps the private fields for
            # reset confirmation, scoring and quarantined evidence; only this public projection drops them.
            "extra_proprioception": {k: v for k, v in self.extra_proprioception.items()
                                     if k not in _PRIVATE_PROPRIOCEPTION_KEYS},
        }


@dataclass(frozen=True)
class ActuatorCommand:
    """Atomic hardware command passed from SiraCanonicalMcpHost to Plane-1 step_actuators()."""

    kind: str  # "move_arms" | "set_gripper" | "move_base" | "set_body" | "go_home" | "hold" | "preview_motion"
    payload: Mapping[str, Any] = field(default_factory=dict)
    command_id: str | None = None


@dataclass(frozen=True)
class ActuatorReceipt:
    """Structured hardware execution receipt returned by Plane-1 step_actuators()."""

    ok: bool
    status: str  # "done" | "limit_refusal" | "halted_contact" | "unknown" | "error"
    command_id: str | None = None
    physical_steps: int = 0
    violated_limit: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": bool(self.ok), "status": str(self.status), "physical_steps": int(self.physical_steps)}
        if self.command_id is not None: out["command_id"] = str(self.command_id)
        if self.violated_limit is not None: out["violated_limit"] = str(self.violated_limit)
        if self.telemetry: out["telemetry"] = dict(self.telemetry)
        return out


@runtime_checkable
class RobotDriver(Protocol):
    """Strict 5-method Plane-1 hardware/simulator driver interface (AGENTS.md §2)."""

    def get_embodiment_spec(self) -> EmbodimentSpec: ...
    def reset(self, task_id: str, seed: int = 0) -> str: ...
    def read_raw_sensors(self) -> RawSensorBundle: ...
    def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt: ...
    def verify_episode(self) -> dict[str, Any]: ...
