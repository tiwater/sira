"""Pure-stdlib continuous trajectory blending and empty-vs-held speed dynamics guard.

Reusable across every SIRA robot host (simulators and physical manipulators).
Addresses two failure modes observed across multi-step manipulation benchmarks:
  1. Stop-and-go dead settle stalls between consecutive motion segments burning
     50-70% of episode step budgets on multi-object long-horizon tasks.
  2. Default free-space accelerations overriding an explicit caller breakaway or
     held-object angular velocity cap, causing grasp slip or mid-carry drops.

Design invariants (AGENTS.md):
  - Pure Python stdlib only (`make check-stdlib` / `make check-arch` compliant).
  - Zero hardcoded robot models, joint counts, or benchmark/task semantics.
  - Explicit caller speed caps and held-object caps are NEVER overridden upward.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

VALID_MOTION_PHASES: frozenset[str] = frozenset(
    {
        "free_transit",
        "approach",
        "touchdown",
        "breakaway",
        "held_lift",
        "held_carry",
        "held_rotate",
        "release",
        "retract",
    }
)

CONTACT_CRITICAL_NEXT_PHASES: frozenset[str] = frozenset({"touchdown", "approach", "release", "breakaway"})


def _build_ramped_fractions(
    dist: float,
    v_max: float,
    a_max: float,
    *,
    ramp_start: bool,
    ramp_end: bool,
) -> list[float]:
    """Build exact discrete path fractions in `(0, 1]` obeying `dv_k <= v_max` and `|dv_k - dv_{k-1}| <= a_max`.

    Eliminates tick-1 impulse jumps (`0 -> v_max`) on held-object starts and abrupt stops at
    contact touchdowns while preserving exact endpoint arrival (`fractions[-1] == 1.0`).
    """
    d = float(dist)
    vm = max(1e-6, float(v_max))
    if d <= 1e-12:
        return []
    am = float(a_max)
    if (not ramp_start and not ramp_end) or am <= 0.0 or am >= vm:
        n_steps = max(1, int(math.ceil(d / vm - 1e-12)))
        return [k / float(n_steps) for k in range(1, n_steps + 1)]

    n_up_full = max(1, int(math.ceil(vm / am - 1e-12))) if ramp_start else 0
    n_dn_full = max(1, int(math.ceil(vm / am - 1e-12))) if ramp_end else 0
    up_full = [min(vm, k * am) for k in range(1, n_up_full + 1)]
    dn_full = [min(vm, k * am) for k in range(n_dn_full, 0, -1)]
    ramp_sum_full = sum(up_full) + sum(dn_full)

    if d >= ramp_sum_full - 1e-12:
        rem = max(0.0, d - ramp_sum_full)
        n_cruise = int(math.ceil(rem / vm - 1e-12)) if rem > 1e-12 else 0
        raw_steps = up_full + [vm] * n_cruise + dn_full
    else:
        # Short segment: grow triangular/half-triangular ramp just until cumulative reach >= dist.
        raw_steps = []
        m = 1
        while True:
            up_m = [min(vm, k * am) for k in range(1, m + 1)] if ramp_start else []
            if ramp_start and ramp_end:
                # Try odd peak [1..m, m-1..1] first, then even peak [1..m, m..1]
                cand_odd = up_m + [min(vm, k * am) for k in range(m - 1, 0, -1)]
                if sum(cand_odd) >= d - 1e-12:
                    raw_steps = cand_odd
                    break
                cand_even = up_m + [min(vm, k * am) for k in range(m, 0, -1)]
                if sum(cand_even) >= d - 1e-12:
                    raw_steps = cand_even
                    break
            elif ramp_start:
                if sum(up_m) >= d - 1e-12:
                    raw_steps = up_m
                    break
            else:
                dn_m = [min(vm, k * am) for k in range(m, 0, -1)]
                if sum(dn_m) >= d - 1e-12:
                    raw_steps = dn_m
                    break
            m += 1
            if m > 256:
                raw_steps = up_full + dn_full
                break

    total_raw = sum(raw_steps)
    if total_raw <= 1e-12:
        return [1.0]
    # Because total_raw >= d, scaling by (d / total_raw) <= 1.0 strictly preserves both v_max and a_max!
    fracs: list[float] = []
    acc = 0.0
    for w in raw_steps:
        acc += w
        fracs.append(min(1.0, acc / total_raw))
    fracs[-1] = 1.0
    return fracs


def _norm_inf(a: Sequence[float], b: Sequence[float]) -> float:
    return max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)


def _lerp_vec(a: Sequence[float], b: Sequence[float], t: float) -> tuple[float, ...]:
    u = max(0.0, min(1.0, float(t)))
    return tuple(float(x) + u * (float(y) - float(x)) for x, y in zip(a, b))


@dataclass(frozen=True)
class SpeedDynamicsPolicy:
    """Explicit phase-aware joint/linear velocity caps separating empty vs held motion."""

    free_transit_joint_rad_per_tick: float = 0.22
    free_transit_linear_m_per_tick: float = 0.040
    approach_joint_rad_per_tick: float = 0.16
    touchdown_joint_rad_per_tick: float = 0.09
    breakaway_joint_rad_per_tick: float = 0.06
    held_lift_joint_rad_per_tick: float = 0.10
    held_carry_joint_rad_per_tick: float = 0.14
    held_rotate_joint_rad_per_tick: float = 0.08
    release_joint_rad_per_tick: float = 0.10
    retract_joint_rad_per_tick: float = 0.20
    large_rotation_threshold_rad: float = 0.45
    min_close_hold_ticks: int = 8
    min_release_hold_ticks: int = 3
    endpoint_settle_ticks: int = 2
    touchdown_settle_ticks: int = 4
    max_joint_accel_rad_per_tick2: float = 0.045
    held_max_joint_accel_rad_per_tick2: float = 0.035
    min_step_rad_floor: float = 1e-4
    compact_free_transit_joint_rad_per_tick: float = 0.34
    low_step_budget_threshold: int = 120

    def phase_cap_rad(self, phase: str) -> float:
        p = str(phase or "free_transit").strip().lower()
        mapping = {
            "free_transit": self.free_transit_joint_rad_per_tick,
            "approach": self.approach_joint_rad_per_tick,
            "touchdown": self.touchdown_joint_rad_per_tick,
            "breakaway": self.breakaway_joint_rad_per_tick,
            "held_lift": self.held_lift_joint_rad_per_tick,
            "held_carry": self.held_carry_joint_rad_per_tick,
            "held_rotate": self.held_rotate_joint_rad_per_tick,
            "release": self.release_joint_rad_per_tick,
            "retract": self.retract_joint_rad_per_tick,
        }
        if p not in mapping:
            raise ValueError(f"Unknown motion phase {phase!r}; expected one of {sorted(VALID_MOTION_PHASES)}")
        return max(self.min_step_rad_floor, float(mapping[p]))

    def resolve_joint_step_cap(
        self,
        phase: str,
        *,
        is_holding: bool = False,
        caller_cap_rad: float | None = None,
        rotation_delta_rad: float = 0.0,
        step_budget_remaining: int | None = None,
    ) -> float:
        """Compute effective max joint step (rad/tick).

        Invariants:
          - An explicit positive ``caller_cap_rad`` is NEVER overridden upward.
          - ``is_holding=True`` and contact-critical phases (``breakaway``, ``held_lift``,
            ``held_carry``, ``held_rotate``, ``touchdown``, ``release``) are NEVER relaxed
            by low ``step_budget_remaining``.
          - When ``step_budget_remaining <= low_step_budget_threshold`` and the effector is
            empty in ``free_transit`` or ``retract``, compact pacing up to
            ``compact_free_transit_joint_rad_per_tick`` prevents host stage step-out.
        """
        cap = self.phase_cap_rad(phase)
        p = str(phase or "free_transit").strip().lower()
        if (
            not is_holding
            and p in ("free_transit", "retract")
            and step_budget_remaining is not None
            and int(step_budget_remaining) <= int(self.low_step_budget_threshold)
        ):
            cap = max(cap, float(self.compact_free_transit_joint_rad_per_tick))
        if is_holding:
            cap = min(cap, max(self.min_step_rad_floor, float(self.held_carry_joint_rad_per_tick)))
            if p == "breakaway":
                cap = min(cap, max(self.min_step_rad_floor, float(self.breakaway_joint_rad_per_tick)))
            elif p == "held_lift":
                cap = min(cap, max(self.min_step_rad_floor, float(self.held_lift_joint_rad_per_tick)))
            if abs(float(rotation_delta_rad)) >= float(self.large_rotation_threshold_rad):
                cap = min(cap, max(self.min_step_rad_floor, float(self.held_rotate_joint_rad_per_tick)))
        if caller_cap_rad is not None:
            c = float(caller_cap_rad)
            if not math.isfinite(c) or c <= 0.0:
                raise ValueError(f"caller_cap_rad must be finite and > 0, got {caller_cap_rad!r}")
            cap = min(cap, c)
        return max(self.min_step_rad_floor, cap)

    def resolve_joint_accel_cap(self, phase: str, *, is_holding: bool = False) -> float:
        """Return bounded per-tick joint acceleration cap (rad/tick^2) for C1 smooth ramping (sira-1ic)."""
        p = str(phase or "free_transit").strip().lower()
        if is_holding or p in ("breakaway", "held_lift", "held_carry", "held_rotate"):
            return max(self.min_step_rad_floor, float(self.held_max_joint_accel_rad_per_tick2))
        return max(self.min_step_rad_floor, float(self.max_joint_accel_rad_per_tick2))

    def resolve_endpoint_settle_ticks(
        self,
        phase: str,
        *,
        caller_settle_ticks: int = 0,
        is_holding: bool = False,
    ) -> int:
        """Resolve phase-specific endpoint settle ticks (separating precision touchdown from free transit)."""
        req = max(0, int(caller_settle_ticks))
        p = str(phase or "free_transit").strip().lower()
        if p == "touchdown" and (is_holding or req == 0):
            return max(req, max(0, int(self.touchdown_settle_ticks)))
        return req

    def recommend_step_budget_pacing(
        self,
        *,
        step_budget_remaining: int,
        planned_ticks: int,
        phase: str = "free_transit",
        is_holding: bool = False,
    ) -> dict[str, Any]:
        """Advise whether free-transit compaction is safe & helpful under tight per-stage step budgets (sira-xi1)."""
        rem = max(0, int(step_budget_remaining))
        plan = max(0, int(planned_ticks))
        p = str(phase or "free_transit").strip().lower()
        compact_eligible = (not is_holding) and p in ("free_transit", "retract")
        tight = rem <= int(self.low_step_budget_threshold) or (plan > 0 and plan > int(0.35 * max(1, rem)))
        use_compact = bool(compact_eligible and tight)
        return {
            "use_compact_free_transit": use_compact,
            "compact_eligible": compact_eligible,
            "step_budget_remaining": rem,
            "planned_ticks": plan,
            "effective_cap_rad": round(
                self.resolve_joint_step_cap(
                    p,
                    is_holding=is_holding,
                    step_budget_remaining=rem if use_compact else None,
                ),
                5,
            ),
            "reason": (
                "compact_free_transit_enabled_for_tight_step_budget"
                if use_compact
                else ("safety_capped_phase_not_relaxed" if tight and not compact_eligible else "nominal_pacing")
            ),
        }


@dataclass(frozen=True)
class TrajectorySegment:
    """Single waypoint segment inside a blended multi-segment joint trajectory."""

    label: str
    phase: str
    target_joints: tuple[float, ...]
    is_holding: bool = False
    caller_joint_cap_rad: float | None = None
    rotation_delta_rad: float = 0.0
    blend_zone_rad: float = 0.0
    settle_ticks: int = 0
    gripper_target: float | None = None
    gripper_hold_ticks: int = 0
    gripper_action: str | None = None  # optional: "close" | "open"
    require_contact_stop: bool = False

    def __post_init__(self) -> None:
        if self.phase not in VALID_MOTION_PHASES:
            raise ValueError(f"Invalid phase {self.phase!r}; expected one of {sorted(VALID_MOTION_PHASES)}")
        if len(self.target_joints) == 0:
            raise ValueError("target_joints must be non-empty")
        if self.blend_zone_rad < 0.0 or not math.isfinite(self.blend_zone_rad):
            raise ValueError(f"blend_zone_rad must be >= 0, got {self.blend_zone_rad!r}")
        if self.settle_ticks < 0 or self.gripper_hold_ticks < 0:
            raise ValueError("settle_ticks and gripper_hold_ticks must be >= 0")


@dataclass(frozen=True)
class BlendedTrajectoryPlan:
    """Tick-level continuous joint trajectory plan with per-phase audit metadata."""

    ticks: tuple[tuple[float, ...], ...]
    phases: tuple[str, ...]
    segment_labels: tuple[str, ...]
    gripper_targets: tuple[float | None, ...]
    segment_summaries: tuple[dict[str, Any], ...]
    total_ticks: int
    saved_settle_ticks: int
    max_observed_step_by_phase: dict[str, float] = field(default_factory=dict)
    max_observed_accel_by_phase: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ticks": int(self.total_ticks),
            "saved_settle_ticks": int(self.saved_settle_ticks),
            "max_observed_step_by_phase": {k: round(float(v), 6) for k, v in self.max_observed_step_by_phase.items()},
            "max_observed_accel_by_phase": {k: round(float(v), 6) for k, v in self.max_observed_accel_by_phase.items()},
            "segment_summaries": [dict(s) for s in self.segment_summaries],
        }


def _resolve_gripper_hold(seg: TrajectorySegment, policy: SpeedDynamicsPolicy, enforce_min_holds: bool) -> int:
    req = int(seg.gripper_hold_ticks)
    if not enforce_min_holds:
        return req
    act = (seg.gripper_action or "").strip().lower()
    if act == "close":
        return max(req, int(policy.min_close_hold_ticks))
    if act == "open":
        return max(req, int(policy.min_release_hold_ticks))
    return req


def blend_joint_segments(
    start_joints: Sequence[float],
    segments: Sequence[TrajectorySegment],
    *,
    policy: SpeedDynamicsPolicy | None = None,
    enforce_min_holds: bool = True,
    legacy_settle_ticks_per_segment: int = 6,
    step_budget_remaining: int | None = None,
) -> BlendedTrajectoryPlan:
    """Compile multi-segment waypoints into one continuous blended tick trajectory.

    - Removes dead intermediate settles wherever consecutive segments are blendable
      (``blend_zone_rad > 0``, ``settle_ticks == 0``, ``gripper_hold_ticks == 0``,
      ``not require_contact_stop``).
    - Smoothly corners interior junctions using quadratic Bezier corner blending
      bounded inside ``min(blend_zone_rad, 0.45 * leg_len)`` while strictly obeying
      the tighter of the incoming and outgoing speed caps!
    - Preserves every explicit caller cap and held-object speed ceiling.
    """
    pol = policy or SpeedDynamicsPolicy()
    start = tuple(float(v) for v in start_joints)
    dof = len(start)
    if dof == 0:
        raise ValueError("start_joints must be non-empty")
    if not segments:
        return BlendedTrajectoryPlan(
            ticks=(),
            phases=(),
            segment_labels=(),
            gripper_targets=(),
            segment_summaries=(),
            total_ticks=0,
            saved_settle_ticks=0,
            max_observed_step_by_phase={},
        )

    for seg in segments:
        if len(seg.target_joints) != dof:
            raise ValueError(f"Segment {seg.label!r} DoF {len(seg.target_joints)} != start DoF {dof}")

    # Precompute effective caps & corner trim distances at each interior junction.
    n = len(segments)
    waypoints: list[tuple[float, ...]] = [start] + [tuple(float(v) for v in s.target_joints) for s in segments]
    eff_caps: list[float] = [
        pol.resolve_joint_step_cap(
            s.phase,
            is_holding=s.is_holding,
            caller_cap_rad=s.caller_joint_cap_rad,
            rotation_delta_rad=s.rotation_delta_rad,
            step_budget_remaining=step_budget_remaining,
        )
        for s in segments
    ]
    eff_holds: list[int] = [_resolve_gripper_hold(s, pol, enforce_min_holds) for s in segments]

    corner_blends: list[tuple[tuple[float, ...], tuple[float, ...], float] | None] = [None] * n
    for i in range(n - 1):
        seg_cur = segments[i]
        seg_nxt = segments[i + 1]
        entering_contact_phase = (
            seg_nxt.phase in CONTACT_CRITICAL_NEXT_PHASES and seg_cur.phase != seg_nxt.phase
        )
        can_blend = (
            seg_cur.blend_zone_rad > 0.0
            and seg_cur.settle_ticks == 0
            and eff_holds[i] == 0
            and not seg_cur.require_contact_stop
            and not seg_nxt.require_contact_stop
            and not entering_contact_phase
            and seg_cur.gripper_target == seg_nxt.gripper_target
        )
        if not can_blend:
            continue
        p_prev = waypoints[i]
        p_mid = waypoints[i + 1]
        p_next = waypoints[i + 2]
        d_in = _norm_inf(p_prev, p_mid)
        d_out = _norm_inf(p_mid, p_next)
        if d_in <= 1e-6 or d_out <= 1e-6:
            continue
        trim = min(float(seg_cur.blend_zone_rad), 0.40 * d_in, 0.40 * d_out)
        if trim <= 1e-5:
            continue
        entry = _lerp_vec(p_mid, p_prev, trim / d_in)
        exit_pt = _lerp_vec(p_mid, p_next, trim / d_out)
        corner_cap = min(eff_caps[i], eff_caps[i + 1])
        corner_blends[i] = (entry, exit_pt, corner_cap)

    ticks: list[tuple[float, ...]] = []
    phases: list[str] = []
    labels: list[str] = []
    g_targets: list[float | None] = []
    summaries: list[dict[str, Any]] = []
    max_step_by_phase: dict[str, float] = {}
    max_accel_by_phase: dict[str, float] = {}

    cur = start
    prev_vel = tuple(0.0 for _ in range(dof))
    actual_settle_total = 0

    def _emit_step(nxt: tuple[float, ...], phase: str, label: str, grip: float | None) -> None:
        nonlocal cur, prev_vel
        vel = tuple(float(nxt[j]) - float(cur[j]) for j in range(dof))
        step_d = max((abs(v) for v in vel), default=0.0)
        accel_d = max((abs(vel[j] - prev_vel[j]) for j in range(dof)), default=0.0)
        if step_d > max_step_by_phase.get(phase, 0.0):
            max_step_by_phase[phase] = step_d
        if accel_d > max_accel_by_phase.get(phase, 0.0):
            max_accel_by_phase[phase] = accel_d
        ticks.append(nxt)
        phases.append(phase)
        labels.append(label)
        g_targets.append(grip)
        cur = nxt
        prev_vel = vel

    for i, seg in enumerate(segments):
        tick_start_idx = len(ticks)
        cap = eff_caps[i]
        blend_out = corner_blends[i]
        prev_blended_in = i > 0 and corner_blends[i - 1] is not None
        seg_end = blend_out[0] if blend_out is not None else waypoints[i + 1]

        # 1. Bounded-acceleration smooth ramping for held & contact-precision legs; linear cruise when mid-air blended.
        dist = _norm_inf(cur, seg_end)
        if dist > 1e-9:
            p0 = cur
            needs_smooth = bool(
                seg.is_holding
                or seg.phase in ("touchdown", "breakaway", "held_lift", "held_carry", "held_rotate", "release")
            )
            ramp_start = needs_smooth and (not prev_blended_in)
            ramp_end = needs_smooth and (blend_out is None)
            a_cap = pol.resolve_joint_accel_cap(seg.phase, is_holding=seg.is_holding)
            fracs = _build_ramped_fractions(dist, cap, a_cap, ramp_start=ramp_start, ramp_end=ramp_end)
            for frac in fracs:
                _emit_step(_lerp_vec(p0, seg_end, frac), seg.phase, seg.label, seg.gripper_target)

        # 2. Optional smooth quadratic Bezier corner arc into next segment (respects tighter cap!).
        blended_ticks = 0
        if blend_out is not None:
            entry, exit_pt, corner_cap = blend_out
            p_mid = waypoints[i + 1]
            # Arc upper bound on L-inf derivative of B(u) = (1-u)^2*entry + 2u(1-u)*p_mid + u^2*exit_pt
            # is bounded by 2 * max(|p_mid - entry|, |exit_pt - p_mid|).
            max_deriv = 2.0 * max(_norm_inf(p_mid, entry), _norm_inf(exit_pt, p_mid))
            n_arc = max(1, int(math.ceil(max_deriv / corner_cap - 1e-12)))
            # Ensure actual discrete chord steps never exceed corner_cap.
            while True:
                arc_pts: list[tuple[float, ...]] = []
                prev_pt = cur
                max_chord = 0.0
                for k in range(1, n_arc + 1):
                    u = k / n_arc
                    omu = 1.0 - u
                    pt = tuple(
                        omu * omu * entry[j] + 2.0 * omu * u * p_mid[j] + u * u * exit_pt[j]
                        for j in range(dof)
                    )
                    max_chord = max(max_chord, _norm_inf(prev_pt, pt))
                    arc_pts.append(pt)
                    prev_pt = pt
                if max_chord <= corner_cap + 1e-9 or n_arc >= 512:
                    break
                n_arc += 1
            for pt in arc_pts:
                _emit_step(pt, seg.phase, f"{seg.label}->blend", seg.gripper_target)
            blended_ticks = len(arc_pts)

        # 3. Endpoint gripper hold / phase-specific settle ticks (zero for blended interior corners).
        hold_ticks = eff_holds[i]
        is_phase_terminal = (i == n - 1) or (segments[i + 1].phase != seg.phase)
        settle_ticks = (
            0
            if blend_out is not None
            else (
                pol.resolve_endpoint_settle_ticks(
                    seg.phase,
                    caller_settle_ticks=int(seg.settle_ticks),
                    is_holding=bool(seg.is_holding),
                )
                if is_phase_terminal
                else int(seg.settle_ticks)
            )
        )
        actual_settle_total += settle_ticks
        for _ in range(hold_ticks):
            _emit_step(cur, seg.phase, f"{seg.label}:hold", seg.gripper_target)
        for _ in range(settle_ticks):
            _emit_step(cur, seg.phase, f"{seg.label}:settle", seg.gripper_target)

        summaries.append(
            {
                "label": seg.label,
                "phase": seg.phase,
                "is_holding": bool(seg.is_holding),
                "effective_cap_rad": round(cap, 6),
                "caller_cap_rad": None if seg.caller_joint_cap_rad is None else round(float(seg.caller_joint_cap_rad), 6),
                "ticks": len(ticks) - tick_start_idx,
                "blended_corner_ticks": blended_ticks,
                "hold_ticks": hold_ticks,
                "settle_ticks": settle_ticks,
            }
        )

    baseline_settle = max(0, int(legacy_settle_ticks_per_segment)) * n
    saved_settle = max(0, baseline_settle - actual_settle_total)
    return BlendedTrajectoryPlan(
        ticks=tuple(ticks),
        phases=tuple(phases),
        segment_labels=tuple(labels),
        gripper_targets=tuple(g_targets),
        segment_summaries=tuple(summaries),
        total_ticks=len(ticks),
        saved_settle_ticks=saved_settle,
        max_observed_step_by_phase=max_step_by_phase,
        max_observed_accel_by_phase=max_accel_by_phase,
    )


def audit_trajectory_dynamics(
    start_joints: Sequence[float],
    plan: BlendedTrajectoryPlan,
    segments: Sequence[TrajectorySegment],
    *,
    policy: SpeedDynamicsPolicy | None = None,
    tolerance_rad: float = 1e-6,
) -> dict[str, Any]:
    """Fail-closed audit verifying every tick respects phase, holding, and explicit caller caps."""
    pol = policy or SpeedDynamicsPolicy()
    cap_by_label: dict[str, float] = {}
    for seg in segments:
        cap = pol.resolve_joint_step_cap(
            seg.phase,
            is_holding=seg.is_holding,
            caller_cap_rad=seg.caller_joint_cap_rad,
            rotation_delta_rad=seg.rotation_delta_rad,
        )
        cap_by_label[seg.label] = cap
        cap_by_label[f"{seg.label}:hold"] = cap
        cap_by_label[f"{seg.label}:settle"] = cap
    for i in range(len(segments) - 1):
        c_in = cap_by_label[segments[i].label]
        c_out = cap_by_label[segments[i + 1].label]
        cap_by_label[f"{segments[i].label}->blend"] = min(c_in, c_out)

    violations: list[dict[str, Any]] = []
    prev = tuple(float(v) for v in start_joints)
    max_step_by_phase: dict[str, float] = {}
    for idx, (pt, phase, lbl) in enumerate(zip(plan.ticks, plan.phases, plan.segment_labels)):
        step_d = _norm_inf(prev, pt)
        max_step_by_phase[phase] = max(max_step_by_phase.get(phase, 0.0), step_d)
        allowed = cap_by_label.get(lbl, pol.phase_cap_rad(phase))
        if step_d > allowed + float(tolerance_rad):
            violations.append(
                {
                    "tick_index": idx,
                    "label": lbl,
                    "phase": phase,
                    "observed_step_rad": round(step_d, 6),
                    "allowed_cap_rad": round(allowed, 6),
                }
            )
        prev = pt

    return {
        "ok": len(violations) == 0,
        "total_ticks": int(plan.total_ticks),
        "violation_count": len(violations),
        "violations": violations[:16],
        "max_step_rad_by_phase": {k: round(float(v), 6) for k, v in max_step_by_phase.items()},
    }
