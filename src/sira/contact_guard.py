"""Proprioceptive setpoint-lag contact guard, post-stop interaction disambiguation,
and observer-vs-sensor cross-validation (`ADR 0008`, `sira.contact_guard.v1`).

Pure Python 3.10 stdlib (zero third-party imports; verified by `make check-stdlib`
and `make check-arch`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from .world_model_contract import VALID_EVIDENCE_SOURCES

CONTACT_GUARD_CONTRACT_VERSION = "sira.contact_guard.v1"

AXIS_NAMES: tuple[str, str, str] = ("x", "y", "z")

VALID_PRELOAD_POLICIES = frozenset({"sustained_preload", "unloaded_kissing"})

VALID_POST_STOP_STATES = frozenset(
    {
        "free_space",
        "sustained_preload",
        "unloaded_kissing",
        "contact_lost",
        "hard_guard_aborted",
    }
)

VALID_OBSERVER_SENSOR_STATUSES = frozenset(
    {
        "no_sensor_observer_only",
        "consistent",
        "sensor_drift_or_untared",
        "sensor_blind_or_upstream_link_collision",
    }
)


def _vec3(values: Sequence[float], name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} must have 3 elements, got {len(values)}")
    out = (float(values[0]), float(values[1]), float(values[2]))
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must contain finite numbers, got {values!r}")
    return out


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in values))


@dataclass(frozen=True)
class ContactGuardSpec:
    """Declarative phase-scoped compliance and safety thresholds for host primitives."""

    mode: str = "gentle_touchdown"
    soft_lag_limit_m: tuple[float, float, float] = (0.012, 0.012, 0.010)
    hard_lag_limit_m: tuple[float, float, float] = (0.035, 0.035, 0.032)
    virtual_preload_m: float = 0.0025
    soft_effort_limit: float = 8.0
    hard_effort_limit: float = 42.0
    soft_wrench_limit_n: float = 10.0
    hard_wrench_limit_n: float = 26.0
    preload_hold_policy: str = "sustained_preload"

    def __post_init__(self) -> None:
        s_lag = _vec3(self.soft_lag_limit_m, "soft_lag_limit_m")
        h_lag = _vec3(self.hard_lag_limit_m, "hard_lag_limit_m")
        if any(s <= 0.0 for s in s_lag) or any(h <= s for s, h in zip(s_lag, h_lag)):
            raise ValueError("Require 0 < soft_lag_limit_m < hard_lag_limit_m on every axis")
        if not (0.0 <= float(self.virtual_preload_m) <= min(s_lag)):
            raise ValueError("virtual_preload_m must lie in [0, min(soft_lag_limit_m)]")
        if float(self.soft_effort_limit) <= 0.0 or float(self.hard_effort_limit) <= float(self.soft_effort_limit):
            raise ValueError("Require 0 < soft_effort_limit < hard_effort_limit")
        if self.preload_hold_policy not in VALID_PRELOAD_POLICIES:
            raise ValueError(f"Unsupported preload_hold_policy: {self.preload_hold_policy!r}")


GUARD_PROFILES: dict[str, ContactGuardSpec] = {
    "free_transit": ContactGuardSpec(
        mode="free_transit",
        soft_lag_limit_m=(0.018, 0.018, 0.018),
        hard_lag_limit_m=(0.045, 0.045, 0.045),
        virtual_preload_m=0.0020,
        soft_effort_limit=14.0,
        hard_effort_limit=48.0,
        soft_wrench_limit_n=14.0,
        hard_wrench_limit_n=30.0,
        preload_hold_policy="unloaded_kissing",
    ),
    "gentle_touchdown": ContactGuardSpec(
        mode="gentle_touchdown",
        soft_lag_limit_m=(0.010, 0.010, 0.008),
        hard_lag_limit_m=(0.035, 0.035, 0.032),
        virtual_preload_m=0.0020,
        soft_effort_limit=10.0,
        hard_effort_limit=42.0,
        soft_wrench_limit_n=9.0,
        hard_wrench_limit_n=24.0,
        preload_hold_policy="sustained_preload",
    ),
    "firm_seat": ContactGuardSpec(
        mode="firm_seat",
        soft_lag_limit_m=(0.016, 0.016, 0.014),
        hard_lag_limit_m=(0.042, 0.042, 0.040),
        virtual_preload_m=0.0030,
        soft_effort_limit=16.0,
        hard_effort_limit=52.0,
        soft_wrench_limit_n=15.0,
        hard_wrench_limit_n=32.0,
        preload_hold_policy="sustained_preload",
    ),
    "sliding_align": ContactGuardSpec(
        mode="sliding_align",
        soft_lag_limit_m=(0.014, 0.014, 0.008),
        hard_lag_limit_m=(0.040, 0.040, 0.035),
        virtual_preload_m=0.0020,
        soft_effort_limit=12.0,
        hard_effort_limit=46.0,
        soft_wrench_limit_n=11.0,
        hard_wrench_limit_n=28.0,
        preload_hold_policy="sustained_preload",
    ),
}


def resolve_guard_spec(
    guard_mode: str | ContactGuardSpec | None = None,
    *,
    preload_hold_policy: str | None = None,
    soft_wrench_limit_n: float | None = None,
) -> ContactGuardSpec:
    """Resolve a named guard profile with optional phase overrides."""
    if isinstance(guard_mode, ContactGuardSpec):
        base = guard_mode
    else:
        key = str(guard_mode or "gentle_touchdown").strip().lower()
        if key not in GUARD_PROFILES:
            raise ValueError(f"Unknown guard_mode {key!r}; expected one of {sorted(GUARD_PROFILES)}")
        base = GUARD_PROFILES[key]
    if preload_hold_policy is None and soft_wrench_limit_n is None:
        return base
    use_sw = float(soft_wrench_limit_n) if soft_wrench_limit_n is not None else base.soft_wrench_limit_n
    use_hw = max(base.hard_wrench_limit_n, use_sw + 6.0)
    return ContactGuardSpec(
        mode=base.mode,
        soft_lag_limit_m=base.soft_lag_limit_m,
        hard_lag_limit_m=base.hard_lag_limit_m,
        virtual_preload_m=base.virtual_preload_m,
        soft_effort_limit=base.soft_effort_limit,
        hard_effort_limit=base.hard_effort_limit,
        soft_wrench_limit_n=use_sw,
        hard_wrench_limit_n=use_hw,
        preload_hold_policy=preload_hold_policy or base.preload_hold_policy,
    )


@dataclass(frozen=True)
class ContactBaselineTare:
    """Static pre-contact baseline for effort/current and optional F/T wrench zeroing."""

    valid: bool
    baseline_effort: tuple[float, ...]
    baseline_wrench_n: tuple[float, float, float] | None = None
    joint_speed_norm: float = 0.0
    reason: str = "ok"


def capture_contact_tare(
    joint_effort: Sequence[float],
    *,
    joint_velocities: Sequence[float] | None = None,
    measured_wrench_n: Sequence[float] | None = None,
    max_static_speed: float = 0.08,
) -> ContactBaselineTare:
    """Capture a zero-motion static tare before initiating contact-rich actuation."""
    eff = tuple(float(x) for x in joint_effort)
    if not all(math.isfinite(x) for x in eff):
        raise ValueError("Non-finite joint_effort supplied to capture_contact_tare")
    spd = _norm(joint_velocities) if joint_velocities is not None else 0.0
    if not math.isfinite(spd):
        raise ValueError("Non-finite joint_velocities supplied to capture_contact_tare")
    wrench_t = _vec3(measured_wrench_n, "measured_wrench_n") if measured_wrench_n is not None else None
    if spd > float(max_static_speed):
        return ContactBaselineTare(
            valid=False,
            baseline_effort=eff,
            baseline_wrench_n=wrench_t,
            joint_speed_norm=round(spd, 5),
            reason="non_static_tare_rejected",
        )
    return ContactBaselineTare(
        valid=True,
        baseline_effort=eff,
        baseline_wrench_n=wrench_t,
        joint_speed_norm=round(spd, 5),
        reason="ok",
    )


def compute_tared_effort_residual(
    joint_effort: Sequence[float] | None,
    tare: ContactBaselineTare | None = None,
) -> float:
    """Compute L2 effort/current residual relative to a valid static tare (or raw residual)."""
    if joint_effort is None or len(joint_effort) == 0:
        return 0.0
    cur = [float(x) for x in joint_effort]
    if tare is not None and tare.valid and len(tare.baseline_effort) == len(cur):
        return math.sqrt(sum((a - b) * (a - b) for a, b in zip(cur, tare.baseline_effort)))
    return _norm(cur)


def compute_tared_wrench(
    measured_wrench_n: Sequence[float] | None,
    tare: ContactBaselineTare | None = None,
) -> tuple[float, float, float] | None:
    if measured_wrench_n is None:
        return None
    w = _vec3(measured_wrench_n, "measured_wrench_n")
    if tare is not None and tare.valid and tare.baseline_wrench_n is not None:
        bw = tare.baseline_wrench_n
        return (w[0] - bw[0], w[1] - bw[1], w[2] - bw[2])
    return w


def evaluate_observer_sensor_consistency(
    *,
    setpoint_lag_xyz_m: Sequence[float],
    effort_residual: float,
    tared_wrench_n: Sequence[float] | None,
    drift_wrench_threshold_n: float = 6.5,
    free_lag_noise_m: float = 0.0025,
    free_effort_noise: float = 1.8,
    jam_lag_threshold_m: float = 0.014,
    jam_effort_threshold: float = 9.0,
    dead_sensor_wrench_ceiling_n: float = 1.2,
) -> tuple[str, str]:
    """Cross-check proprioceptive observer (`lag` + `effort`) against optional F/T sensor."""
    if tared_wrench_n is None:
        return ("no_sensor_observer_only", "Hardware F/T sensor absent; governed by proprioceptive observer.")
    lag_v = _vec3(setpoint_lag_xyz_m, "setpoint_lag_xyz_m")
    w_v = _vec3(tared_wrench_n, "tared_wrench_n")
    lag_norm = _norm(lag_v)
    w_norm = _norm(w_v)
    eff = float(effort_residual)

    if w_norm >= float(drift_wrench_threshold_n) and lag_norm <= float(free_lag_noise_m) and eff <= float(free_effort_noise):
        return (
            "sensor_drift_or_untared",
            f"F/T sensor reports {w_norm:.2f} N in free space while lag={lag_norm*1000:.2f} mm and effort_residual={eff:.2f}.",
        )
    if (lag_norm >= float(jam_lag_threshold_m) or eff >= float(jam_effort_threshold)) and w_norm <= float(dead_sensor_wrench_ceiling_n):
        return (
            "sensor_blind_or_upstream_link_collision",
            f"Proprioceptive jam (lag={lag_norm*1000:.2f} mm, effort_residual={eff:.2f}) while wrist F/T reads {w_norm:.2f} N.",
        )
    return (
        "consistent",
        f"Observer and F/T sensor consistent (lag={lag_norm*1000:.2f} mm, effort={eff:.2f}, wrench={w_norm:.2f} N).",
    )


def evaluate_micro_unloading_probe(
    *,
    probe_retract_m: float,
    actual_retract_m: float,
    effort_before: float,
    effort_at_retract: float,
    actual_readvance_m: float,
    effort_after_readvance: float,
    baseline_effort_noise: float = 1.2,
    min_preload_effort_drop: float = 2.0,
) -> dict[str, Any]:
    """Disambiguate post-stop contact persistence on geared servos via sub-mm micro-unloading.

    Distinguishes:
      - `sustained_preload`: Retracting `0.5-1.0 mm` releases locked elastic effort (`effort_drop >= min_preload_effort_drop`)
        and re-advancing restores preload against the immovable surface.
      - `contact_lost`: Arm retracts freely AND re-advances cleanly past the prior stop position with near-baseline effort.
      - `unloaded_kissing`: Arm retracts freely with negligible effort drop and re-touches without residual preload.
    """
    cmd_r = max(1e-4, abs(float(probe_retract_m)))
    act_r = max(0.0, float(actual_retract_m))
    act_adv = max(0.0, float(actual_readvance_m))
    eff_drop = float(effort_before) - float(effort_at_retract)
    eff_rebound = float(effort_after_readvance) - float(effort_at_retract)
    stiffness_slope = eff_drop / cmd_r

    if eff_drop >= float(min_preload_effort_drop) or eff_rebound >= float(min_preload_effort_drop):
        state = "sustained_preload"
        detail = f"Micro-unloading released {eff_drop:.2f} effort units over {cmd_r*1000:.2f} mm (slope={stiffness_slope:.1f}/m)."
    elif act_adv >= cmd_r + 0.00035 and float(effort_after_readvance) <= float(baseline_effort_noise):
        state = "contact_lost"
        detail = (
            f"Surface yielded/separated: probe re-advanced {act_adv*1000:.2f} mm past prior stop "
            f"with effort={float(effort_after_readvance):.2f}."
        )
    else:
        state = "unloaded_kissing"
        detail = (
            f"Zero-preload touching contact (`actual_retract={act_r*1000:.2f} mm`, "
            f"`effort_drop={eff_drop:.2f}`)."
        )
    return {
        "post_stop_state": state,
        "effort_drop": round(eff_drop, 4),
        "effort_rebound": round(eff_rebound, 4),
        "stiffness_slope_per_m": round(stiffness_slope, 2),
        "detail": detail,
    }


@dataclass(frozen=True)
class ContactActionReceipt:
    """Structured host receipt for a contact-guarded primitive or micro-segment batch."""

    status: str
    post_stop_state: str
    guard_mode: str
    accepted_ref_xyz_m: tuple[float, float, float]
    measured_xyz_m: tuple[float, float, float]
    setpoint_lag_xyz_m: tuple[float, float, float]
    clipped_axes: tuple[str, ...]
    yielded_axes: tuple[str, ...]
    effort_residual: float
    tared_wrench_n: tuple[float, float, float] | None
    tangential_friction_observed: bool
    observer_sensor_status: str
    observer_sensor_detail: str
    executed_steps: int
    executed_segments: int
    total_segments: int
    halted_segment_index: int | None
    halt_reason: str
    evidence_source: str
    push_direction_xyz: tuple[float, float, float] | None = None
    contract_version: str = CONTACT_GUARD_CONTRACT_VERSION
    hardware_approval: bool = False

    def __post_init__(self) -> None:
        if self.evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(
                f"Invalid evidence_source {self.evidence_source!r}; expected one of {sorted(VALID_EVIDENCE_SOURCES)}"
            )
        if self.post_stop_state not in VALID_POST_STOP_STATES:
            raise ValueError(f"Invalid post_stop_state: {self.post_stop_state!r}")
        if self.observer_sensor_status not in VALID_OBSERVER_SENSOR_STATUSES:
            raise ValueError(f"Invalid observer_sensor_status: {self.observer_sensor_status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "status": self.status,
            "post_stop_state": self.post_stop_state,
            "guard_mode": self.guard_mode,
            "accepted_ref_xyz_m": [round(v, 5) for v in self.accepted_ref_xyz_m],
            "measured_xyz_m": [round(v, 5) for v in self.measured_xyz_m],
            "contact_point_xyz_m": [round(v, 5) for v in self.measured_xyz_m],
            "push_direction_xyz": (
                [round(v, 5) for v in self.push_direction_xyz] if self.push_direction_xyz is not None else None
            ),
            "setpoint_lag_xyz_m": [round(v, 5) for v in self.setpoint_lag_xyz_m],
            "clipped_axes": list(self.clipped_axes),
            "yielded_axes": list(self.yielded_axes),
            "effort_residual": round(float(self.effort_residual), 4),
            "tared_wrench_n": [round(v, 4) for v in self.tared_wrench_n] if self.tared_wrench_n is not None else None,
            "tangential_friction_observed": bool(self.tangential_friction_observed),
            "observer_sensor_status": self.observer_sensor_status,
            "observer_sensor_detail": self.observer_sensor_detail,
            "executed_steps": int(self.executed_steps),
            "executed_segments": int(self.executed_segments),
            "total_segments": int(self.total_segments),
            "halted_segment_index": self.halted_segment_index,
            "halt_reason": self.halt_reason,
            "evidence_source": self.evidence_source,
            "hardware_approval": False,
        }


class ProprioceptiveContactMonitor:
    """High-rate host-side monitor maintaining `x_ref` and axis-wise soft/hard contact guards."""

    def __init__(
        self,
        initial_xyz_m: Sequence[float],
        *,
        spec: ContactGuardSpec | str = "gentle_touchdown",
        tare: ContactBaselineTare | None = None,
        evidence_source: str = "simulator",
    ) -> None:
        if evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source {evidence_source!r}")
        self.spec = resolve_guard_spec(spec)
        self.tare = tare
        self.evidence_source = evidence_source
        init = _vec3(initial_xyz_m, "initial_xyz_m")
        self._x_ref: list[float] = [init[0], init[1], init[2]]
        self._last_meas: tuple[float, float, float] = init
        self._active_clipped: dict[int, float] = {}  # axis_idx -> signed preload direction (+1 or -1)
        self._ever_clipped: set[int] = set()
        self._yielded_axes: set[int] = set()
        self._tangential_friction: bool = False
        self._aborted: bool = False
        self._abort_reason: str = ""
        self._steps: int = 0
        self._last_effort_res: float = 0.0
        self._last_tared_wrench: tuple[float, float, float] | None = None
        self._last_contact_lag: tuple[float, float, float] | None = None

    @property
    def accepted_ref_xyz_m(self) -> tuple[float, float, float]:
        return (self._x_ref[0], self._x_ref[1], self._x_ref[2])

    def step(
        self,
        desired_delta_xyz_m: Sequence[float],
        measured_xyz_m: Sequence[float],
        *,
        joint_effort: Sequence[float] | None = None,
        measured_wrench_n: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Advance accepted `x_ref` by `desired_delta_xyz_m`, applying axis-wise soft/hard guards."""
        delta = _vec3(desired_delta_xyz_m, "desired_delta_xyz_m")
        meas = _vec3(measured_xyz_m, "measured_xyz_m")
        eff_res = compute_tared_effort_residual(joint_effort, self.tare)
        w_tared = compute_tared_wrench(measured_wrench_n, self.tare)
        self._steps += 1
        self._last_effort_res = eff_res
        self._last_tared_wrench = w_tared

        cand_ref = [self._x_ref[i] + delta[i] for i in range(3)]
        raw_lag = [cand_ref[i] - meas[i] for i in range(3)]
        w_norm = _norm(w_tared) if w_tared is not None else 0.0

        # 1. Hard guard check: immediate halt & latch reference to measured pose (preserving pre-latch lag)
        for idx in range(3):
            if abs(raw_lag[idx]) >= self.spec.hard_lag_limit_m[idx]:
                self._last_contact_lag = (raw_lag[0], raw_lag[1], raw_lag[2])
                self._ever_clipped.add(idx)
                self._x_ref = [meas[0], meas[1], meas[2]]
                self._last_meas = meas
                self._aborted = True
                self._abort_reason = (
                    f"hard_lag_limit_exceeded:{AXIS_NAMES[idx]}={raw_lag[idx]*1000:.2f}mm"
                )
                return {
                    "halt": True,
                    "reason": self._abort_reason,
                    "accepted_ref_xyz_m": self.accepted_ref_xyz_m,
                    "clipped_axes": [AXIS_NAMES[i] for i in sorted(self._ever_clipped)],
                }
        if eff_res >= self.spec.hard_effort_limit or w_norm >= self.spec.hard_wrench_limit_n:
            self._last_contact_lag = (raw_lag[0], raw_lag[1], raw_lag[2])
            self._x_ref = [meas[0], meas[1], meas[2]]
            self._last_meas = meas
            self._aborted = True
            self._abort_reason = (
                f"hard_effort_or_wrench_exceeded:effort={eff_res:.2f},wrench={w_norm:.2f}N"
            )
            return {
                "halt": True,
                "reason": self._abort_reason,
                "accepted_ref_xyz_m": self.accepted_ref_xyz_m,
                "clipped_axes": [AXIS_NAMES[i] for i in sorted(self._ever_clipped)],
            }

        # 2. Axis-wise soft clipping with controlled virtual penetration `virtual_preload_m`
        step_clipped: list[str] = []
        dom_effort_axis: int | None = None
        if eff_res >= self.spec.soft_effort_limit:
            dom_effort_axis = max(
                range(3),
                key=lambda i: abs(raw_lag[i]) if abs(raw_lag[i]) > 5e-4 else abs(delta[i]),
            )
        for idx in range(3):
            axis_w = abs(w_tared[idx]) if w_tared is not None else 0.0
            over_soft_lag = abs(raw_lag[idx]) >= self.spec.soft_lag_limit_m[idx]
            over_soft_wrench = w_tared is not None and axis_w >= self.spec.soft_wrench_limit_n
            over_soft_effort = dom_effort_axis == idx and (abs(raw_lag[idx]) >= 0.0015 or abs(delta[idx]) >= 0.0005)
            if over_soft_lag or over_soft_wrench or over_soft_effort:
                sign = 1.0 if raw_lag[idx] >= 0.0 else -1.0
                if raw_lag[idx] == 0.0 and w_tared is not None:
                    sign = -1.0 if w_tared[idx] >= 0.0 else 1.0
                cand_ref[idx] = meas[idx] + sign * self.spec.virtual_preload_m
                self._active_clipped[idx] = sign
                self._ever_clipped.add(idx)
                step_clipped.append(AXIS_NAMES[idx])
            elif idx in self._active_clipped:
                prev_sign = self._active_clipped[idx]
                retracting = (delta[idx] * prev_sign) < -1e-4
                rem_lag = (cand_ref[idx] - meas[idx]) * prev_sign
                if (not retracting) and rem_lag >= self.spec.virtual_preload_m:
                    # Maintain steady virtual preload without sawtooth creep while blocked
                    cand_ref[idx] = meas[idx] + prev_sign * self.spec.virtual_preload_m
                    step_clipped.append(AXIS_NAMES[idx])
                elif (
                    (not retracting)
                    and rem_lag < 0.35 * max(0.001, self.spec.virtual_preload_m)
                    and eff_res < 0.35 * self.spec.soft_effort_limit
                ):
                    self._yielded_axes.add(idx)
                    del self._active_clipped[idx]
                elif retracting and rem_lag <= 0.0:
                    del self._active_clipped[idx]

        # 3. Tangential friction coupling check while normal axis holds preload
        if self._active_clipped:
            tan_axes = [i for i in range(3) if i not in self._active_clipped]
            tan_disp = math.sqrt(sum((meas[i] - self._last_meas[i]) ** 2 for i in tan_axes))
            tan_lag = math.sqrt(sum((cand_ref[i] - meas[i]) ** 2 for i in tan_axes))
            if tan_disp >= 0.0008 and (tan_lag >= 0.0012 or eff_res >= 0.25 * self.spec.soft_effort_limit):
                self._tangential_friction = True

        if step_clipped:
            self._last_contact_lag = (
                cand_ref[0] - meas[0],
                cand_ref[1] - meas[1],
                cand_ref[2] - meas[2],
            )
        self._x_ref = cand_ref
        self._last_meas = meas
        return {
            "halt": False,
            "reason": "ok",
            "accepted_ref_xyz_m": self.accepted_ref_xyz_m,
            "clipped_axes": step_clipped,
        }

    def finalize(
        self,
        measured_xyz_m: Sequence[float],
        *,
        joint_effort: Sequence[float] | None = None,
        measured_wrench_n: Sequence[float] | None = None,
        executed_segments: int = 1,
        total_segments: int = 1,
        halted_segment_index: int | None = None,
    ) -> ContactActionReceipt:
        """Compute final `ContactActionReceipt` and post-stop interaction state."""
        meas = _vec3(measured_xyz_m, "measured_xyz_m")
        eff_res = (
            compute_tared_effort_residual(joint_effort, self.tare)
            if joint_effort is not None
            else self._last_effort_res
        )
        w_tared = (
            compute_tared_wrench(measured_wrench_n, self.tare)
            if measured_wrench_n is not None
            else self._last_tared_wrench
        )

        # Evaluate active/pre-latch lag BEFORE optional `unloaded_kissing` or `hard_guard_aborted` zeroing
        live_lag = (
            self._x_ref[0] - meas[0],
            self._x_ref[1] - meas[1],
            self._x_ref[2] - meas[2],
        )
        if (self._aborted or (self._ever_clipped and _norm(live_lag) <= 1e-6)) and self._last_contact_lag is not None:
            pre_unload_lag = self._last_contact_lag
        else:
            pre_unload_lag = live_lag
        obs_sens_status, obs_sens_detail = evaluate_observer_sensor_consistency(
            setpoint_lag_xyz_m=pre_unload_lag,
            effort_residual=eff_res,
            tared_wrench_n=w_tared,
        )

        if self._aborted:
            post_state = "hard_guard_aborted"
            status = "hard_guard_aborted"
            halt_reason = self._abort_reason
            halt_idx = halted_segment_index if halted_segment_index is not None else max(0, executed_segments - 1)
        elif not self._ever_clipped:
            post_state = "free_space"
            status = "ok"
            halt_reason = ""
            halt_idx = None
        elif self._yielded_axes and not self._active_clipped:
            post_state = "contact_lost"
            status = "soft_guard_contact_lost"
            halt_reason = "contact_surface_yielded_or_separated"
            halt_idx = None
        elif self.spec.preload_hold_policy == "unloaded_kissing":
            self._x_ref = [meas[0], meas[1], meas[2]]
            post_state = "unloaded_kissing"
            status = "soft_guard_clipped"
            halt_reason = ""
            halt_idx = None
        else:
            w_norm = _norm(w_tared) if w_tared is not None else 0.0
            preload_floor = 0.45 * max(0.001, self.spec.virtual_preload_m)
            has_preload = (
                any(abs(self._x_ref[i] - meas[i]) >= preload_floor for i in self._active_clipped)
                or eff_res >= 0.30 * self.spec.soft_effort_limit
                or w_norm >= 1.5
            )
            if has_preload:
                post_state = "sustained_preload"
                status = "soft_guard_clipped"
                halt_reason = ""
            else:
                post_state = "contact_lost"
                status = "soft_guard_contact_lost"
                halt_reason = "preload_dissipated_surface_separated"
            halt_idx = None

        final_lag = (
            self._x_ref[0] - meas[0],
            self._x_ref[1] - meas[1],
            self._x_ref[2] - meas[2],
        )
        push_dir: tuple[float, float, float] | None = None
        if post_state in ("sustained_preload", "unloaded_kissing", "hard_guard_aborted"):
            lag_n = _norm(pre_unload_lag)
            if lag_n > 1e-6:
                push_dir = (pre_unload_lag[0] / lag_n, pre_unload_lag[1] / lag_n, pre_unload_lag[2] / lag_n)
            elif w_tared is not None and _norm(w_tared) > 1e-6:
                wn = _norm(w_tared)
                push_dir = (-w_tared[0] / wn, -w_tared[1] / wn, -w_tared[2] / wn)
        return ContactActionReceipt(
            status=status,
            post_stop_state=post_state,
            guard_mode=self.spec.mode,
            accepted_ref_xyz_m=self.accepted_ref_xyz_m,
            measured_xyz_m=meas,
            setpoint_lag_xyz_m=final_lag,
            clipped_axes=tuple(AXIS_NAMES[i] for i in sorted(self._ever_clipped)),
            yielded_axes=tuple(AXIS_NAMES[i] for i in sorted(self._yielded_axes)),
            effort_residual=eff_res,
            tared_wrench_n=w_tared,
            tangential_friction_observed=self._tangential_friction,
            observer_sensor_status=obs_sens_status,
            observer_sensor_detail=obs_sens_detail,
            executed_steps=self._steps,
            executed_segments=executed_segments,
            total_segments=total_segments,
            halted_segment_index=halt_idx,
            halt_reason=halt_reason,
            evidence_source=self.evidence_source,
            push_direction_xyz=push_dir,
        )
