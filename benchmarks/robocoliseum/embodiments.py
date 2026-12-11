"""Embodiment specification registry for task-neutral SIRA CoRobot control.

Maps Genie Sim `(robot_type, ee_type)` host declarations to URDF chains,
flange-to-canonical-tool-frame rotations (`[+X=approach, +Y=jaw_open, +Z=normal]`),
effector scaling, CTEK 90d pinch-point geometry, 4 task-neutral URDF-verified
Wuji dexterous hand shapes, and workspace bounds so the exact same frozen SIRA
policy runs unmodified across ARX, AgileX, G1, and G2 embodiments.

Producer & State Ownership (`AGENTS.md`):
  - Pure geometric & protocol descriptor derived directly from the robot host's
    URDF and Genie Sim `ROBOT_CONFIGS`; zero task-specific state or parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# Wuji 5-finger x 4-joint URDF limits (thumb->pinky, joints 1..4 per finger, verified against G2_crsB_wuji.urdf).
WUJI_FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
_WUJI_SPREAD_INDICES: tuple[int, ...] = (5, 9, 13, 17)
_WUJI_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    # thumb: j1, j2, j3, j4
    (0.05, 1.58), (-0.13, 0.92), (-0.45, 1.54), (-0.45, 1.54),
    # index
    (-0.15, 1.54), (-0.35, 0.35), (-0.45, 1.52), (-0.45, 1.55),
    # middle
    (-0.15, 1.54), (-0.35, 0.35), (-0.45, 1.52), (-0.45, 1.55),
    # ring
    (-0.15, 1.54), (-0.35, 0.35), (-0.45, 1.52), (-0.45, 1.55),
    # pinky
    (-0.15, 1.54), (-0.35, 0.35), (-0.45, 1.52), (-0.45, 1.55),
)


@dataclass(frozen=True)
class WujiHandShape:
    """Task-neutral kinematic hand shape solved against G2_crsB_wuji.urdf (left-hand convention)."""

    name: str
    open_q_left: tuple[float, ...]
    closed_q_left: tuple[float, ...]
    working_point_left_m: tuple[float, float, float]
    closing_axis_left: tuple[float, float, float]
    holder_fingers: tuple[str, ...]
    open_gap_m: float | None = None
    description: str = ""

    @property
    def is_fixed_shape(self) -> bool:
        return self.open_q_left == self.closed_q_left

    def working_point_m(self, arm: str) -> tuple[float, float, float]:
        x, y, z = self.working_point_left_m
        return (x, -y, z) if str(arm).lower() == "right" else (x, y, z)

    def joints(self, opening: float, arm: str = "left") -> list[float]:
        op = max(0.0, min(1.0, float(opening)))
        raw = [
            self.closed_q_left[i] + op * (self.open_q_left[i] - self.closed_q_left[i])
            for i in range(20)
        ]
        if str(arm).lower() == "right":
            raw = mirror_wuji_joints(raw)
        out: list[float] = []
        for i in range(20):
            lo, hi = _WUJI_JOINT_LIMITS[i]
            out.append(round(float(max(lo, min(hi, raw[i]))), 5))
        return out


def mirror_wuji_joints(q20: Sequence[float]) -> list[float]:
    """Mirror a 20-DoF Wuji joint vector between left and right hands (negates finger abduction j2)."""
    out = [float(v) for v in q20[:20]]
    for idx in _WUJI_SPREAD_INDICES:
        out[idx] = -out[idx]
    return out


# Four task-neutral Wuji shapes verified via G2_crsB_wuji.urdf forward kinematics:
# - flat: straight palm/fingers for sliding, scooping, or flat-palm pressing/stabilizing.
# - pinch: smooth monotonic thumb-index opposition (gap 4.21 cm open -> 0.21 cm closed,
#   midpoint [0.010, +-0.081, 0.150] m), middle/ring/pinky tucked clear.
# - wrap (alias 'power'): pre-curved C-shape enveloping grip (open fingers pre-curled so
#   open fingertips stay centered near grasp working point [0.008, +-0.045, 0.125] m).
# - point: extended index fingertip ([0.043, -+0.014, 0.228] m) with other fingers curled.
_WUJI_CURL_TUCK = (0.95, 0.0, 1.05, 0.85)
WUJI_HAND_SHAPES: dict[str, WujiHandShape] = {
    "flat": WujiHandShape(
        name="flat",
        open_q_left=(0.06, 0.00, 0.00, 0.00) + (0.00, 0.00, 0.00, 0.00) * 4,
        closed_q_left=(0.06, 0.00, 0.00, 0.00) + (0.00, 0.00, 0.00, 0.00) * 4,
        working_point_left_m=(0.000, 0.024, 0.080),
        closing_axis_left=(0.0, 1.0, 0.0),
        holder_fingers=(),
        open_gap_m=None,
        description="Flat open palm for pushing, sliding under thin objects, or palm clamping.",
    ),
    "pinch": WujiHandShape(
        name="pinch",
        open_q_left=(1.2781, -0.05, 0.3046, 0.3155)
        + (0.6522, 0.02, 0.5185, 0.5034)
        + _WUJI_CURL_TUCK * 3,
        closed_q_left=(1.2781, -0.05, 0.3046, 0.3155)
        + (1.1059, 0.02, 0.5185, 0.5034)
        + _WUJI_CURL_TUCK * 3,
        working_point_left_m=(0.010, 0.081, 0.150),
        closing_axis_left=(0.0, 0.38, 0.92),
        holder_fingers=("thumb", "index"),
        open_gap_m=0.042,
        description="Precision thumb-index pinch (4.2 cm open -> 0.2 cm closed) with other fingers tucked.",
    ),
    "wrap": WujiHandShape(
        name="wrap",
        open_q_left=(0.24, 0.68, 0.42, 0.10) + (0.28, 0.00, 0.30, 0.20) * 4,
        closed_q_left=(1.15, 0.45, 0.65, 0.52) + (1.26, 0.00, 1.08, 0.88) * 4,
        working_point_left_m=(0.008, 0.045, 0.125),
        closing_axis_left=(0.0, 1.0, 0.0),
        holder_fingers=("index", "middle", "ring", "pinky"),
        open_gap_m=0.095,
        description="Pre-curved C-shape enveloping power wrap for bowls, cups, lids, handles, and packages.",
    ),
    "point": WujiHandShape(
        name="point",
        open_q_left=(1.38, 0.24, 1.15, 1.08) + (0.00, 0.00, 0.00, 0.00) + (1.32, 0.00, 1.28, 0.92) * 3,
        closed_q_left=(1.38, 0.24, 1.15, 1.08) + (0.00, 0.00, 0.00, 0.00) + (1.32, 0.00, 1.28, 0.92) * 3,
        working_point_left_m=(0.043, -0.014, 0.228),
        closing_axis_left=(0.0, 1.0, 0.0),
        holder_fingers=(),
        open_gap_m=None,
        description="Extended index fingertip for pressing buttons, flipping tabs, or probing.",
    ),
}
WUJI_SHAPE_ALIASES: dict[str, str] = {"power": "wrap"}
VALID_WUJI_PRESETS: tuple[str, ...] = ("wrap", "power", "pinch", "flat", "point")

# Runtimes whose 20-DoF finger joint readbacks do not reflect physical object contact (honesty per AGENTS.md).
WUJI_UNTOLD_CONTACT_RUNTIMES: frozenset[str] = frozenset({"libuipc", "newton"})


def normalize_wuji_shape(preset: str | None) -> WujiHandShape:
    key = str(preset or "wrap").strip().lower()
    key = WUJI_SHAPE_ALIASES.get(key, key)
    if key not in WUJI_HAND_SHAPES:
        raise ValueError(f"Unsupported Wuji hand shape {preset!r}; expected one of {VALID_WUJI_PRESETS}")
    return WUJI_HAND_SHAPES[key]


def wuji_working_point_offset(arm: str, preset: str = "wrap") -> tuple[float, float, float]:
    """Return the URDF-verified flange-to-working-point offset for a Wuji hand shape."""
    return normalize_wuji_shape(preset).working_point_m(arm)


def wuji_synergy_joints(opening: float, preset: str = "wrap", arm: str = "left") -> list[float]:
    """Compute URDF-clamped 20-DoF Wuji finger joint angles from `opening in [0, 1]` and shape."""
    return normalize_wuji_shape(preset).joints(opening, arm=arm)


def wuji_opening_from_joints(raw_vec: Sequence[float], preset: str = "wrap", arm: str = "left") -> float:
    """Estimate scalar remaining openness [0=closed, 1=open] by least-squares projection onto shape synergy."""
    if len(raw_vec) < 20:
        return 0.0
    shape = normalize_wuji_shape(preset)
    if shape.is_fixed_shape:
        # Project onto wrap synergy as a generic openness readout when in a fixed non-closing shape.
        shape = WUJI_HAND_SHAPES["wrap"]
    open_q = shape.joints(1.0, arm=arm)
    closed_q = shape.joints(0.0, arm=arm)
    meas = [float(v) for v in raw_vec[:20]]
    diff = [o - c for o, c in zip(open_q, closed_q)]
    denom = sum(d * d for d in diff)
    if denom <= 1e-8:
        return 0.0
    proj = sum((m - c) * d for m, c, d in zip(meas, closed_q, diff)) / denom
    return round(float(max(0.0, min(1.0, proj))), 5)


def assess_wuji_finger_contact(
    arm: str,
    preset: str,
    opening_cmd: float,
    commanded_q20: Sequence[float],
    measured_q20: Sequence[float],
    *,
    held_q20: Sequence[float] | None = None,
    runtime: str = "isaac",
    touch_rad: float = 0.06,
    slip_rad: float = 0.10,
) -> dict[str, Any]:
    """Proprioceptive per-finger contact & slip receipt for 20-DoF Wuji hands.

    Strictly derives from commanded vs measured joint positions (never fabricates
    contact truth); explicitly returns `status='untold'` on runtimes where finger
    joint readbacks do not reflect object contact (`libuipc`, `newton`).
    """
    shape = normalize_wuji_shape(preset)
    rt = str(runtime or "isaac").strip().lower()
    if rt in WUJI_UNTOLD_CONTACT_RUNTIMES:
        return {
            "arm": arm,
            "shape": shape.name,
            "status": "untold",
            "holding": None,
            "touching_fingers": [],
            "holder_fingers_stopped": [],
            "slipped_fingers": [],
            "dropped": False,
            "source_kind": "proprioception_unavailable_for_contact_on_runtime",
            "runtime": rt,
            "note": "Finger joint readbacks on this native runtime do not reflect contact; judge grasp visually.",
        }
    if len(commanded_q20) < 20 or len(measured_q20) < 20:
        return {
            "arm": arm,
            "shape": shape.name,
            "status": "unavailable",
            "holding": None,
            "touching_fingers": [],
            "holder_fingers_stopped": [],
            "slipped_fingers": [],
            "dropped": False,
            "source_kind": "proprioception_missing",
        }

    cmd = np.asarray(commanded_q20[:20], dtype=np.float64)
    meas = np.asarray(measured_q20[:20], dtype=np.float64)
    per_finger_err: dict[str, float] = {}
    touching: list[str] = []
    for i, fname in enumerate(WUJI_FINGERS):
        err = float(np.max(np.abs(cmd[4 * i : 4 * i + 4] - meas[4 * i : 4 * i + 4])))
        per_finger_err[fname] = round(err, 4)
        if err > touch_rad:
            touching.append(fname)

    holders_stopped = [f for f in shape.holder_fingers if f in touching]
    closing = (not shape.is_fixed_shape) and float(opening_cmd) <= 0.45
    holding: bool | None
    if not shape.holder_fingers or not closing:
        holding = None
        status = "open_or_non_grasping_shape"
    elif shape.name == "pinch":
        holding = len(holders_stopped) == 2
        status = "stalled_holding" if holding else "closed_to_limit_empty"
    else:
        holding = len(holders_stopped) >= 2
        status = "stalled_holding" if holding else "closed_to_limit_empty"

    slipped: list[str] = []
    dropped = False
    if held_q20 is not None and len(held_q20) >= 20 and shape.holder_fingers and closing:
        held = np.asarray(held_q20[:20], dtype=np.float64)
        still_count = 0
        for fname in shape.holder_fingers:
            i = WUJI_FINGERS.index(fname)
            sl = slice(4 * i, 4 * i + 4)
            # Positive nearer means finger moved closer to its closed target since catching the object.
            nearer = float(np.max(np.abs(cmd[sl] - held[sl]) - np.abs(cmd[sl] - meas[sl])))
            still_err = float(np.max(np.abs(cmd[sl] - meas[sl])))
            if nearer >= slip_rad or still_err <= touch_rad:
                slipped.append(fname)
            else:
                still_count += 1
        req = 2 if shape.name == "pinch" else 2
        if still_count < req:
            dropped = True
            status = "dropped_object_suspected"
            holding = False

    return {
        "arm": arm,
        "shape": shape.name,
        "status": status,
        "holding": holding,
        "touching_fingers": touching,
        "holder_fingers_stopped": holders_stopped,
        "slipped_fingers": slipped,
        "dropped": dropped,
        "max_err_rad_by_finger": per_finger_err,
        "source_kind": "proprioceptive_joint_lag_only_not_contact_truth",
    }


@dataclass(frozen=True)
class EmbodimentSpec:
    name: str
    robot_type: str
    ee_type: str
    urdf_relpath: str
    arm_dof: int
    ik_base_link: str  # "base_link" (ARX) or "arm_base_link" (G2/G1/AgileX)
    arm_endpoints: Mapping[str, tuple[str, str]]  # {"left": (flange, center), "right": ...}
    # Columns are [approach_in_flange, jaw_open_in_flange, normal_in_flange] (det = +1).
    tool_axes_in_flange: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    gripper_open_cmd: float
    gripper_closed_cmd: float
    finger_cavity_depth_m: float  # Clear distance along -approach from tool_center to solid gripper palm/base
    workspace_bounds: Mapping[str, tuple[float, float]]
    prompt_arm_summary: str
    effector_dof_per_arm: int = 1
    supports_mobile_base: bool = False
    # Optional per-arm overrides (e.g. mirrored left/right dexterous palms on G2_crsB_wuji).
    per_arm_tool_axes_in_flange: Mapping[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] | None = None
    tool_offset_override_m: Mapping[str, tuple[float, float, float]] | None = None
    # v3.4 physical kinematics & settle metadata (derived from host URDF/actuator dynamics).
    pinch_point_offset_m: tuple[float, float, float] | None = None
    grasp_settle_rows: int = 20
    empty_close_gap_norm: float = 0.015
    thin_ambiguous_gap_norm: float = 0.030
    has_slow_waist: bool = False
    # v3.8 URDF collision-envelope & jaw geometry descriptors for native 3D capsules and ES v4.1 affordances.
    max_jaw_width_m: float = 0.088
    finger_thickness_m: float = 0.018
    arm_proximal_radius_m: float = 0.080
    arm_distal_radius_m: float = 0.085
    jaw_rail_radius_m: float = 0.020

    def tool_axes_tuple(self, arm: str = "left") -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        if self.per_arm_tool_axes_in_flange and arm in self.per_arm_tool_axes_in_flange:
            return self.per_arm_tool_axes_in_flange[arm]
        return self.tool_axes_in_flange

    def r_flange_tool(self, arm: str = "left") -> np.ndarray:
        """3x3 proper rotation mapping canonical tool frame [approach, jaw, normal] -> flange frame."""
        mat = np.asarray(self.tool_axes_tuple(arm), dtype=np.float64)
        if mat.shape != (3, 3) or abs(float(np.linalg.det(mat)) - 1.0) > 1e-6:
            raise ValueError(f"Invalid R_flange_tool for {self.name} ({arm})")
        return mat

    def approach_axis_local(self, arm: str = "left") -> tuple[float, float, float]:
        col = self.r_flange_tool(arm)[:, 0]
        return (float(col[0]), float(col[1]), float(col[2]))

    def jaw_axis_local(self, arm: str = "left") -> tuple[float, float, float]:
        col = self.r_flange_tool(arm)[:, 1]
        return (float(col[0]), float(col[1]), float(col[2]))

    def tool_offset_for(
        self,
        arm: str,
        *,
        urdf_offset: Sequence[float],
        eef_reference: str = "tool_center",
        grasp_preset: str = "wrap",
    ) -> list[float]:
        """Resolve flange-to-working-point offset for a given arm, reference point, and hand shape."""
        if self.ee_type == "wuji" and self.effector_dof_per_arm == 20:
            return list(wuji_working_point_offset(arm, grasp_preset))
        if str(eef_reference or "tool_center").strip().lower() == "pinch_point" and self.pinch_point_offset_m is not None:
            return [float(v) for v in self.pinch_point_offset_m]
        if self.tool_offset_override_m and arm in self.tool_offset_override_m:
            return [float(v) for v in self.tool_offset_override_m[arm]]
        return [float(v) for v in urdf_offset]

    def opening_from_raw(self, raw_value: float) -> float:
        denom = self.gripper_open_cmd - self.gripper_closed_cmd
        if abs(denom) <= 1e-9:
            return 0.0
        val = (float(raw_value) - self.gripper_closed_cmd) / denom
        return round(float(max(0.0, min(1.0, val))), 5)

    def raw_from_opening(self, opening: float) -> float:
        clamped = max(0.0, min(1.0, float(opening)))
        return float(self.gripper_closed_cmd + clamped * (self.gripper_open_cmd - self.gripper_closed_cmd))

    def raw_effector_vector(self, arm: str, opening: float, preset: str = "wrap") -> list[float]:
        """Map task-neutral `opening in [0, 1]` (+ optional grasp shape) to host effector vector."""
        if self.effector_dof_per_arm == 1:
            return [self.raw_from_opening(opening)]
        if self.ee_type == "wuji" and self.effector_dof_per_arm == 20:
            return wuji_synergy_joints(opening, preset=preset, arm=arm)
        raise ValueError(f"Unsupported effector_dof_per_arm={self.effector_dof_per_arm} for {self.name}")

    def opening_from_effector_vector(
        self,
        raw_vec: Sequence[float],
        *,
        preset: str = "wrap",
        arm: str = "left",
    ) -> float:
        """Summarize measured host effector vector as scalar `opening in [0, 1]`."""
        if not raw_vec:
            return 0.0
        if self.effector_dof_per_arm == 1:
            return self.opening_from_raw(float(raw_vec[0]))
        if self.ee_type == "wuji" and len(raw_vec) >= 20:
            return wuji_opening_from_joints(raw_vec[:20], preset=preset, arm=arm)
        return self.opening_from_raw(float(raw_vec[0]))


# Columns = [approach_local, jaw_open_local, normal_local] in flange link frame.
# Verify det = +1 for each proper rotation!
_R_TOOL_ARX = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
# G2_crsB_90D & Wuji left hand: approach=+Z, jaw=+Y, normal=-X -> columns ([0,0,1], [0,1,0], [-1,0,0]), det=+1
_R_TOOL_G2_90D = (
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
)
# Wuji right hand (mirrored palm facing -Y): approach=+Z, jaw=-Y, normal=+X -> columns ([0,0,1], [0,-1,0], [1,0,0]), det=+1
_R_TOOL_WUJI_RIGHT = (
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
    (1.0, 0.0, 0.0),
)
# G2_omnipicker / G1_omnipicker / AgileX: approach=+Z, jaw=+X, normal=+Y -> columns ([0,0,1], [1,0,0], [0,1,0])
_R_TOOL_Z_APP_X_JAW = (
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
)


EMBODIMENTS: dict[tuple[str, str], EmbodimentSpec] = {
    ("arx_sim", "arx_gripper"): EmbodimentSpec(
        name="arx",
        robot_type="arx_sim",
        ee_type="arx_gripper",
        urdf_relpath="arx/arx.urdf",
        arm_dof=6,
        ik_base_link="base_link",
        arm_endpoints={
            "left": ("arm_l_end_link", "gripper_l_center"),
            "right": ("arm_r_end_link", "gripper_r_center"),
        },
        tool_axes_in_flange=_R_TOOL_ARX,
        gripper_open_cmd=-3.5,
        gripper_closed_cmd=0.0,
        finger_cavity_depth_m=0.045,
        workspace_bounds={"x": (-0.15, 0.78), "y": (-0.60, 0.60), "z": (-0.32, 0.60)},
        prompt_arm_summary="Two 6-DoF tabletop arms (left shoulder near y=+0.25, right shoulder near y=-0.25) with parallel-jaw grippers (0.15 m flange-to-center, max jaw width 0.088 m).",
        grasp_settle_rows=16,
        empty_close_gap_norm=0.015,
        thin_ambiguous_gap_norm=0.035,
        max_jaw_width_m=0.088,
        finger_thickness_m=0.016,
        arm_proximal_radius_m=0.072,
        arm_distal_radius_m=0.085,
        jaw_rail_radius_m=0.019,
    ),
    ("agilex_sim", "agilex_gripper"): EmbodimentSpec(
        name="agilex",
        robot_type="agilex_sim",
        ee_type="agilex_gripper",
        urdf_relpath="agilex/agilex.urdf",
        arm_dof=6,
        ik_base_link="arm_base_link",
        arm_endpoints={
            "left": ("arm_fl_end_link", "gripper_l_center_link"),
            "right": ("arm_fr_end_link", "gripper_r_center_link"),
        },
        tool_axes_in_flange=_R_TOOL_Z_APP_X_JAW,
        gripper_open_cmd=-3.5,
        gripper_closed_cmd=0.0,
        finger_cavity_depth_m=0.045,
        workspace_bounds={"x": (0.0, 1.05), "y": (-0.65, 0.65), "z": (0.40, 1.50)},
        prompt_arm_summary="Two 6-DoF arms (left y>0, right y<0) with parallel-jaw grippers (0.14 m flange-to-center, max jaw width 0.08 m).",
        grasp_settle_rows=16,
        empty_close_gap_norm=0.015,
        thin_ambiguous_gap_norm=0.035,
        max_jaw_width_m=0.080,
        finger_thickness_m=0.016,
        arm_proximal_radius_m=0.072,
        arm_distal_radius_m=0.082,
        jaw_rail_radius_m=0.019,
    ),
    ("g2a_sim", "zhiyuan_gripper_ctek90d"): EmbodimentSpec(
        name="G2_crsB_90d",
        robot_type="g2a_sim",
        ee_type="zhiyuan_gripper_ctek90d",
        urdf_relpath="G2_crsB_90D/G2_crsB_90D.urdf",
        arm_dof=7,
        ik_base_link="arm_base_link",
        arm_endpoints={
            "left": ("arm_l_end_link", "gripper_l_center_link"),
            "right": ("arm_r_end_link", "gripper_r_center_link"),
        },
        tool_axes_in_flange=_R_TOOL_G2_90D,
        # G2_crsB_90D URDF limits for idx32/idx72 outer_joint1 are [-0.91 closed, 0.0 open].
        gripper_open_cmd=0.0,
        gripper_closed_cmd=-0.91,
        finger_cavity_depth_m=0.060,
        workspace_bounds={"x": (-0.15, 1.15), "y": (-0.85, 0.85), "z": (0.05, 1.75)},
        prompt_arm_summary=(
            "Two redundant 7-DoF humanoid arms (left y>0, right y<0) with CTEK 90d swinging-pad jaws "
            "(gripper_center at flange+0.185 m; closed pinch_point at flange+0.2095 m because pads swing "
            "+1.8 cm forward while closing — use eef_reference='pinch_point' for thin/flat objects; "
            "base_link origin is near floor, tabletop typically z ~ 0.70-1.05 m)."
        ),
        supports_mobile_base=True,
        pinch_point_offset_m=(0.0, 0.0, 0.2095),
        grasp_settle_rows=36,
        empty_close_gap_norm=0.004,
        thin_ambiguous_gap_norm=0.025,
        has_slow_waist=True,
        max_jaw_width_m=0.092,
        finger_thickness_m=0.018,
        arm_proximal_radius_m=0.082,
        arm_distal_radius_m=0.088,
        jaw_rail_radius_m=0.021,
    ),
    ("g2a_sim", "zhiyuan_gripper_omnipicker"): EmbodimentSpec(
        name="G2_omnipicker",
        robot_type="g2a_sim",
        ee_type="zhiyuan_gripper_omnipicker",
        urdf_relpath="G2_omnipicker/G2_omnipicker.urdf",
        arm_dof=7,
        ik_base_link="arm_base_link",
        arm_endpoints={
            "left": ("arm_l_end_link", "gripper_l_center_link"),
            "right": ("arm_r_end_link", "gripper_r_center_link"),
        },
        tool_axes_in_flange=_R_TOOL_Z_APP_X_JAW,
        gripper_open_cmd=-0.785,
        gripper_closed_cmd=0.0,
        finger_cavity_depth_m=0.075,
        workspace_bounds={"x": (-0.15, 1.15), "y": (-0.85, 0.85), "z": (0.45, 1.75)},
        prompt_arm_summary="Two redundant 7-DoF humanoid arms (left y>0, right y<0) with OmniPicker parallel grippers (0.148 m flange-to-center).",
        grasp_settle_rows=36,
        empty_close_gap_norm=0.005,
        thin_ambiguous_gap_norm=0.030,
        max_jaw_width_m=0.110,
        finger_thickness_m=0.018,
        arm_proximal_radius_m=0.082,
        arm_distal_radius_m=0.085,
        jaw_rail_radius_m=0.021,
    ),
    ("a2d_sim", "zhiyuan_gripper_omnipicker"): EmbodimentSpec(
        name="G1_omnipicker",
        robot_type="a2d_sim",
        ee_type="zhiyuan_gripper_omnipicker",
        urdf_relpath="G1_omnipicker/G1_omnipicker.urdf",
        arm_dof=7,
        ik_base_link="arm_base_link",
        arm_endpoints={
            "left": ("arm_l_end_link", "gripper_l_center_link"),
            "right": ("arm_r_end_link", "gripper_r_center_link"),
        },
        tool_axes_in_flange=_R_TOOL_Z_APP_X_JAW,
        gripper_open_cmd=-0.785,
        gripper_closed_cmd=0.0,
        finger_cavity_depth_m=0.075,
        workspace_bounds={"x": (-0.15, 1.15), "y": (-0.85, 0.85), "z": (0.45, 1.75)},
        prompt_arm_summary="Two redundant 7-DoF humanoid arms (left y>0, right y<0) with OmniPicker parallel grippers (0.143 m flange-to-center).",
        grasp_settle_rows=36,
        empty_close_gap_norm=0.005,
        thin_ambiguous_gap_norm=0.030,
        max_jaw_width_m=0.110,
        finger_thickness_m=0.018,
        arm_proximal_radius_m=0.082,
        arm_distal_radius_m=0.085,
        jaw_rail_radius_m=0.021,
    ),
    ("g2a_sim", "wuji"): EmbodimentSpec(
        name="G2_crsB_wuji",
        robot_type="g2a_sim",
        ee_type="wuji",
        urdf_relpath="G2_crsB_wuji/G2_crsB_wuji.urdf",
        arm_dof=7,
        ik_base_link="arm_base_link",
        arm_endpoints={
            "left": ("arm_l_end_link", "hand_l_base_link"),
            "right": ("arm_r_end_link", "hand_r_base_link"),
        },
        tool_axes_in_flange=_R_TOOL_G2_90D,
        per_arm_tool_axes_in_flange={"left": _R_TOOL_G2_90D, "right": _R_TOOL_WUJI_RIGHT},
        tool_offset_override_m={
            "left": WUJI_HAND_SHAPES["wrap"].working_point_m("left"),
            "right": WUJI_HAND_SHAPES["wrap"].working_point_m("right"),
        },
        gripper_open_cmd=1.0,
        gripper_closed_cmd=0.0,
        finger_cavity_depth_m=0.070,
        workspace_bounds={"x": (-0.15, 1.15), "y": (-0.85, 0.85), "z": (0.45, 1.75)},
        prompt_arm_summary=(
            "Two redundant 7-DoF humanoid arms with 5-finger 20-DoF dexterous Wuji hands "
            "(supports 4 URDF-calibrated shapes via grasp_preset='wrap'|'pinch'|'flat'|'point', "
            "each moving the working point automatically: wrap=[0.008,+-0.045,0.125]m, "
            "pinch=[0.010,+-0.081,0.150]m, flat=[0,+-0.024,0.080]m, point=[0.043,-+0.014,0.228]m)."
        ),
        effector_dof_per_arm=20,
        grasp_settle_rows=18,
        empty_close_gap_norm=0.03,
        thin_ambiguous_gap_norm=0.06,
        has_slow_waist=True,
        max_jaw_width_m=0.095,
        finger_thickness_m=0.020,
        arm_proximal_radius_m=0.082,
        arm_distal_radius_m=0.088,
        jaw_rail_radius_m=0.022,
    ),
}


def resolve_embodiment(robot_type: str, ee_type: str) -> EmbodimentSpec:
    key = (str(robot_type or "").strip(), str(ee_type or "").strip())
    if key not in EMBODIMENTS:
        raise ValueError(f"Unsupported embodiment {key!r}; supported={sorted(EMBODIMENTS.keys())}")
    return EMBODIMENTS[key]


def urdf_path_for_embodiment(geniesim_repo: Path, spec: EmbodimentSpec) -> Path:
    path = geniesim_repo / "source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg" / spec.urdf_relpath
    if not path.is_file():
        raise FileNotFoundError(f"URDF for {spec.name} not found at {path}")
    return path


def infer_base_from_arm_base_tf(
    end_pose: Mapping[str, Mapping[str, Mapping[str, Sequence[float]]]],
) -> np.ndarray:
    """Compute live 4x4 transform `T_base_armbase` (`arm_base_link -> base_link`) from host FK readbacks.

    Uses zero hardcoded torso offsets: whenever the host supplies both `base_link` and
    `arm_base_link` flange poses, `T_base_armbase = T_base_flange @ inv(T_armbase_flange)`.
    """
    from scipy.spatial.transform import Rotation as R

    bl = end_pose.get("base_link")
    abl = end_pose.get("arm_base_link")
    if not bl or not abl:
        return np.eye(4, dtype=np.float64)
    side = "left_arm" if ("left_arm" in bl and "left_arm" in abl) else "right_arm"
    p_bl = np.asarray(bl[side]["position"], dtype=np.float64)
    R_bl = R.from_quat(np.asarray(bl[side]["orientation"], dtype=np.float64)).as_matrix()
    p_abl = np.asarray(abl[side]["position"], dtype=np.float64)
    R_abl = R.from_quat(np.asarray(abl[side]["orientation"], dtype=np.float64)).as_matrix()
    R_b_a = R_bl @ R_abl.T
    t_b_a = p_bl - R_b_a @ p_abl
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_b_a
    T[:3, 3] = t_b_a
    return T
