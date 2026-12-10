"""Pure-stdlib multi-effector parallel timeline scheduler and arm/handoff contract.

Provides embodiment- and task-agnostic primitives for dual-arm and multi-effector
robot hosts:
  1. Deterministic effector selection & cross-workspace handoff recommendation
     driven purely by geometric reach annuli and optional host IK verification.
  2. Synchronized multi-effector timeline scheduling with pairwise minimum-separation
     and optional host collision-checker hooks (plus deterministic auto-stagger or
     fail-closed collision rejection).

Design invariants (AGENTS.md):
  - Pure Python stdlib only (`make check-stdlib` / `make check-arch` compliant).
  - Zero hardcoded robot names, effector counts, or benchmark/task tokens.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence


def _dist2d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _dist3d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(
        (float(a[0]) - float(b[0])) ** 2
        + (float(a[1]) - float(b[1])) ** 2
        + (float(a[2]) - float(b[2])) ** 2
    )


@dataclass(frozen=True)
class EffectorWorkspaceSpec:
    """Geometric reach envelope for one robot effector (in common world/base frame)."""

    effector_id: str
    base_xy_m: tuple[float, float]
    min_reach_m: float
    max_reach_m: float
    preferred_x_range_m: tuple[float, float] | None = None
    preferred_y_range_m: tuple[float, float] | None = None
    nominal_z_range_m: tuple[float, float] = (-1.0, 3.0)

    def assess_point(
        self,
        point_xyz_m: Sequence[float],
        *,
        ik_checker: Callable[[str, tuple[float, float, float]], bool] | None = None,
    ) -> dict[str, Any]:
        pt = (float(point_xyz_m[0]), float(point_xyz_m[1]), float(point_xyz_m[2]))
        r = _dist2d(self.base_xy_m, pt[:2])
        margin_outer = float(self.max_reach_m) - r
        margin_inner = r - float(self.min_reach_m)
        z_ok = float(self.nominal_z_range_m[0]) <= pt[2] <= float(self.nominal_z_range_m[1])
        geom_margin = min(margin_outer, margin_inner)
        geom_ok = geom_margin >= 0.0 and z_ok

        ik_ok: bool | None = None
        if geom_ok and ik_checker is not None:
            ik_ok = bool(ik_checker(self.effector_id, pt))
        reachable = bool(geom_ok and (ik_ok is not False))

        # Prefer points inside the effector's nominal side/sector and well away from reach limits.
        sector_bonus = 0.0
        if self.preferred_x_range_m is not None:
            x0, x1 = float(self.preferred_x_range_m[0]), float(self.preferred_x_range_m[1])
            if x0 <= pt[0] <= x1:
                sector_bonus += 0.05
            else:
                sector_bonus -= min(abs(pt[0] - x0), abs(pt[0] - x1))
        if self.preferred_y_range_m is not None:
            y0, y1 = float(self.preferred_y_range_m[0]), float(self.preferred_y_range_m[1])
            if y0 <= pt[1] <= y1:
                sector_bonus += 0.05
            else:
                sector_bonus -= min(abs(pt[1] - y0), abs(pt[1] - y1))

        score = (geom_margin + sector_bonus) if reachable else (-1.0 + geom_margin)
        if not z_ok:
            reason = "z_out_of_range"
        elif margin_outer < 0.0:
            reason = "beyond_max_reach"
        elif margin_inner < 0.0:
            reason = "inside_min_reach"
        elif ik_ok is False:
            reason = "ik_unreachable"
        else:
            reason = "reachable"

        return {
            "effector_id": self.effector_id,
            "reachable": reachable,
            "radial_distance_m": round(r, 4),
            "margin_m": round(geom_margin, 4),
            "ik_verified": ik_ok,
            "score": round(score, 4),
            "reason": reason,
        }


@dataclass(frozen=True)
class EffectorAssignmentVerdict:
    """Deterministic single-effector or cross-effector handoff assignment."""

    decision: str  # "direct" | "handoff" | "unreachable"
    preferred_effector: str | None
    pick_effector: str | None
    place_effector: str | None
    handoff_recommended: bool
    handoff_zone_xyz_m: tuple[float, float, float] | None
    pick_assessments: dict[str, dict[str, Any]]
    place_assessments: dict[str, dict[str, Any]]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "preferred_effector": self.preferred_effector,
            "preferred_arm": self.preferred_effector,
            "pick_effector": self.pick_effector,
            "place_effector": self.place_effector,
            "handoff_recommended": bool(self.handoff_recommended),
            "handoff_zone_xyz_m": None if self.handoff_zone_xyz_m is None else [round(v, 4) for v in self.handoff_zone_xyz_m],
            "pick_assessments": self.pick_assessments,
            "place_assessments": self.place_assessments,
            "reason": self.reason,
        }


def _find_shared_handoff_zone(
    eff_a: EffectorWorkspaceSpec,
    eff_b: EffectorWorkspaceSpec,
    *,
    pick_xyz_m: tuple[float, float, float],
    place_xyz_m: tuple[float, float, float],
    handoff_z_m: float,
    ik_checker: Callable[[str, tuple[float, float, float]], bool] | None = None,
) -> tuple[float, float, float] | None:
    """Find the highest-margin point reachable by both effectors in their shared overlap."""
    mid_base_x = 0.5 * (eff_a.base_xy_m[0] + eff_b.base_xy_m[0])
    mid_base_y = 0.5 * (eff_a.base_xy_m[1] + eff_b.base_xy_m[1])
    mid_task_x = 0.5 * (pick_xyz_m[0] + place_xyz_m[0])
    mid_task_y = 0.5 * (pick_xyz_m[1] + place_xyz_m[1])

    # Search a compact deterministic grid spanning the chord between task midpoint and base midpoint.
    candidates: list[tuple[float, float]] = [
        (mid_task_x, mid_task_y),
        (mid_base_x, mid_task_y),
        (mid_task_x, mid_base_y),
    ]
    for fx in (-0.16, -0.08, 0.0, 0.08, 0.16):
        for fy in (-0.16, -0.08, 0.0, 0.08, 0.16):
            candidates.append((mid_base_x + fx, mid_task_y + fy))
            candidates.append((mid_task_x + fx, mid_base_y + fy))

    best_pt: tuple[float, float, float] | None = None
    best_score = -1e9
    for cx, cy in candidates:
        cand = (float(cx), float(cy), float(handoff_z_m))
        aa = eff_a.assess_point(cand, ik_checker=ik_checker)
        ab = eff_b.assess_point(cand, ik_checker=ik_checker)
        if not (aa["reachable"] and ab["reachable"]):
            continue
        joint_margin = min(float(aa["margin_m"]), float(ab["margin_m"]))
        travel = _dist2d(pick_xyz_m[:2], cand[:2]) + _dist2d(place_xyz_m[:2], cand[:2])
        sc = joint_margin - 0.10 * travel
        if sc > best_score:
            best_score = sc
            best_pt = (round(cand[0], 4), round(cand[1], 4), round(cand[2], 4))
    return best_pt


def select_effector_and_handoff(
    effectors: Sequence[EffectorWorkspaceSpec],
    *,
    pick_xyz_m: Sequence[float],
    place_xyz_m: Sequence[float] | None = None,
    ik_checker: Callable[[str, tuple[float, float, float]], bool] | None = None,
    handoff_z_offset_m: float = 0.10,
) -> EffectorAssignmentVerdict:
    """Choose the best effector for pick (and optional place), or recommend a two-effector handoff."""
    if not effectors:
        return EffectorAssignmentVerdict(
            decision="unreachable",
            preferred_effector=None,
            pick_effector=None,
            place_effector=None,
            handoff_recommended=False,
            handoff_zone_xyz_m=None,
            pick_assessments={},
            place_assessments={},
            reason="no_effectors_configured",
        )

    pick_pt = (float(pick_xyz_m[0]), float(pick_xyz_m[1]), float(pick_xyz_m[2]))
    pick_assess = {e.effector_id: e.assess_point(pick_pt, ik_checker=ik_checker) for e in effectors}
    eff_by_id = {e.effector_id: e for e in effectors}

    if place_xyz_m is None:
        reachable_pick = [a for a in pick_assess.values() if a["reachable"]]
        if not reachable_pick:
            return EffectorAssignmentVerdict(
                decision="unreachable",
                preferred_effector=None,
                pick_effector=None,
                place_effector=None,
                handoff_recommended=False,
                handoff_zone_xyz_m=None,
                pick_assessments=pick_assess,
                place_assessments={},
                reason="pick_target_unreachable_by_all_effectors",
            )
        best = max(reachable_pick, key=lambda a: (float(a["score"]), float(a["margin_m"]), a["effector_id"]))
        eid = str(best["effector_id"])
        return EffectorAssignmentVerdict(
            decision="direct",
            preferred_effector=eid,
            pick_effector=eid,
            place_effector=None,
            handoff_recommended=False,
            handoff_zone_xyz_m=None,
            pick_assessments=pick_assess,
            place_assessments={},
            reason=f"direct_single_effector_pick:{eid}",
        )

    place_pt = (float(place_xyz_m[0]), float(place_xyz_m[1]), float(place_xyz_m[2]))
    place_assess = {e.effector_id: e.assess_point(place_pt, ik_checker=ik_checker) for e in effectors}

    # 1. Check if any single effector cleanly reaches BOTH pick and place.
    direct_candidates: list[tuple[float, str]] = []
    for eid in eff_by_id:
        pa = pick_assess[eid]
        da = place_assess[eid]
        if pa["reachable"] and da["reachable"]:
            combined = min(float(pa["score"]), float(da["score"])) + 0.25 * (float(pa["margin_m"]) + float(da["margin_m"]))
            direct_candidates.append((combined, eid))
    if direct_candidates:
        direct_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        eid = direct_candidates[0][1]
        return EffectorAssignmentVerdict(
            decision="direct",
            preferred_effector=eid,
            pick_effector=eid,
            place_effector=eid,
            handoff_recommended=False,
            handoff_zone_xyz_m=None,
            pick_assessments=pick_assess,
            place_assessments=place_assess,
            reason=f"direct_single_effector_pick_and_place:{eid}",
        )

    # 2. Check cross-effector handoff: pick with A, transfer in shared overlap, place with B.
    pick_ok = [a for a in pick_assess.values() if a["reachable"]]
    place_ok = [a for a in place_assess.values() if a["reachable"]]
    if not pick_ok or not place_ok:
        return EffectorAssignmentVerdict(
            decision="unreachable",
            preferred_effector=None,
            pick_effector=None if not pick_ok else str(pick_ok[0]["effector_id"]),
            place_effector=None if not place_ok else str(place_ok[0]["effector_id"]),
            handoff_recommended=False,
            handoff_zone_xyz_m=None,
            pick_assessments=pick_assess,
            place_assessments=place_assess,
            reason="pick_or_place_unreachable_by_all_effectors",
        )

    handoff_z = max(pick_pt[2], place_pt[2]) + float(handoff_z_offset_m)
    best_pair: tuple[float, str, str, tuple[float, float, float]] | None = None
    for pa in pick_ok:
        for da in place_ok:
            e_pick = str(pa["effector_id"])
            e_place = str(da["effector_id"])
            if e_pick == e_place:
                continue
            hz = _find_shared_handoff_zone(
                eff_by_id[e_pick],
                eff_by_id[e_place],
                pick_xyz_m=pick_pt,
                place_xyz_m=place_pt,
                handoff_z_m=handoff_z,
                ik_checker=ik_checker,
            )
            if hz is None:
                continue
            sc = float(pa["score"]) + float(da["score"])
            if best_pair is None or sc > best_pair[0]:
                best_pair = (sc, e_pick, e_place, hz)

    if best_pair is None:
        return EffectorAssignmentVerdict(
            decision="unreachable",
            preferred_effector=None,
            pick_effector=str(pick_ok[0]["effector_id"]),
            place_effector=str(place_ok[0]["effector_id"]),
            handoff_recommended=False,
            handoff_zone_xyz_m=None,
            pick_assessments=pick_assess,
            place_assessments=place_assess,
            reason="no_shared_handoff_zone_between_reachable_effectors",
        )

    _, e_pick, e_place, hz = best_pair
    return EffectorAssignmentVerdict(
        decision="handoff",
        preferred_effector=e_pick,
        pick_effector=e_pick,
        place_effector=e_place,
        handoff_recommended=True,
        handoff_zone_xyz_m=hz,
        pick_assessments=pick_assess,
        place_assessments=place_assess,
        reason=f"cross_workspace_handoff:{e_pick}->{e_place}",
    )


@dataclass(frozen=True)
class ScheduledEffectorTrack:
    """Single effector trajectory track to be synchronized on a shared timeline."""

    effector_id: str
    ticks: tuple[tuple[float, ...], ...]
    start_tick: int = 0
    phases: tuple[str, ...] = ()
    eef_poses_xyz: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.effector_id:
            raise ValueError("effector_id must be non-empty")
        if self.start_tick < 0:
            raise ValueError("start_tick must be >= 0")
        if self.eef_poses_xyz and len(self.eef_poses_xyz) != len(self.ticks):
            raise ValueError("eef_poses_xyz length must match ticks length when provided")


@dataclass(frozen=True)
class DualArmScheduleResult:
    """Unified synchronized multi-effector timeline with collision verification receipt."""

    ok: bool
    decision: str  # "scheduled" | "collision_rejected" | "invalid"
    total_ticks: int
    serial_ticks: int
    ticks_saved: int
    stagger_applied: dict[str, int]
    merged_timeline: tuple[dict[str, tuple[float, ...]], ...]
    collision_events: tuple[dict[str, Any], ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "decision": self.decision,
            "total_ticks": int(self.total_ticks),
            "serial_ticks": int(self.serial_ticks),
            "ticks_saved": int(self.ticks_saved),
            "stagger_applied": dict(self.stagger_applied),
            "collision_count": len(self.collision_events),
            "collision_events": [dict(c) for c in self.collision_events[:12]],
            "reason": self.reason,
        }


def _evaluate_timeline(
    tracks: Sequence[ScheduledEffectorTrack],
    offsets: Mapping[str, int],
    *,
    min_separation_m: float,
    collision_checker: Callable[[int, Mapping[str, tuple[float, ...]]], tuple[bool, str]] | None,
) -> tuple[list[dict[str, tuple[float, ...]]], list[dict[str, Any]]]:
    end_tick = max((int(offsets[t.effector_id]) + len(t.ticks) for t in tracks), default=0)
    merged: list[dict[str, tuple[float, ...]]] = []
    collisions: list[dict[str, Any]] = []
    for tick_idx in range(end_tick):
        joints_at_t: dict[str, tuple[float, ...]] = {}
        poses_at_t: dict[str, tuple[float, float, float]] = {}
        for tr in tracks:
            if not tr.ticks:
                continue
            local_i = tick_idx - int(offsets[tr.effector_id])
            clamped = max(0, min(len(tr.ticks) - 1, local_i))
            joints_at_t[tr.effector_id] = tr.ticks[clamped]
            if tr.eef_poses_xyz:
                poses_at_t[tr.effector_id] = tr.eef_poses_xyz[clamped]
        merged.append(joints_at_t)

        # Pairwise Cartesian separation check when poses are supplied.
        eids = sorted(poses_at_t.keys())
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                d = _dist3d(poses_at_t[eids[i]], poses_at_t[eids[j]])
                if d < float(min_separation_m):
                    collisions.append(
                        {
                            "tick": tick_idx,
                            "effectors": [eids[i], eids[j]],
                            "separation_m": round(d, 4),
                            "min_separation_m": round(float(min_separation_m), 4),
                            "reason": "inter_effector_proximity_violation",
                        }
                    )

        # Optional host-supplied exact FK/capsule/swept collision hook.
        if collision_checker is not None:
            safe, msg = collision_checker(tick_idx, joints_at_t)
            if not safe:
                collisions.append(
                    {
                        "tick": tick_idx,
                        "effectors": sorted(joints_at_t.keys()),
                        "reason": str(msg or "host_collision_checker_rejected"),
                    }
                )
    return merged, collisions


def schedule_parallel_effectors(
    tracks: Sequence[ScheduledEffectorTrack],
    *,
    min_separation_m: float = 0.12,
    collision_checker: Callable[[int, Mapping[str, tuple[float, ...]]], tuple[bool, str]] | None = None,
    allow_auto_stagger: bool = False,
    stagger_step_ticks: int = 5,
    max_stagger_ticks: int = 120,
) -> DualArmScheduleResult:
    """Merge multi-effector tracks onto one synchronized timeline with fail-closed collision checks."""
    if not tracks:
        return DualArmScheduleResult(
            ok=False,
            decision="invalid",
            total_ticks=0,
            serial_ticks=0,
            ticks_saved=0,
            stagger_applied={},
            merged_timeline=(),
            collision_events=(),
            reason="empty_track_list",
        )
    seen: set[str] = set()
    for tr in tracks:
        if tr.effector_id in seen:
            return DualArmScheduleResult(
                ok=False,
                decision="invalid",
                total_ticks=0,
                serial_ticks=0,
                ticks_saved=0,
                stagger_applied={},
                merged_timeline=(),
                collision_events=(),
                reason=f"duplicate_effector_id:{tr.effector_id}",
            )
        seen.add(tr.effector_id)

    serial_ticks = sum(len(tr.ticks) for tr in tracks)
    base_offsets = {tr.effector_id: int(tr.start_tick) for tr in tracks}
    merged, collisions = _evaluate_timeline(
        tracks,
        base_offsets,
        min_separation_m=float(min_separation_m),
        collision_checker=collision_checker,
    )
    if not collisions:
        total = len(merged)
        return DualArmScheduleResult(
            ok=True,
            decision="scheduled",
            total_ticks=total,
            serial_ticks=serial_ticks,
            ticks_saved=max(0, serial_ticks - total),
            stagger_applied={eid: 0 for eid in base_offsets},
            merged_timeline=tuple(merged),
            collision_events=(),
            reason="parallel_timeline_verified_clear",
        )

    if allow_auto_stagger and len(tracks) >= 2:
        # Deterministically try delaying the secondary track in increments of stagger_step_ticks.
        secondary_id = tracks[-1].effector_id
        step = max(1, int(stagger_step_ticks))
        for delay in range(step, max(step, int(max_stagger_ticks)) + 1, step):
            trial_offsets = dict(base_offsets)
            trial_offsets[secondary_id] = base_offsets[secondary_id] + delay
            t_merged, t_coll = _evaluate_timeline(
                tracks,
                trial_offsets,
                min_separation_m=float(min_separation_m),
                collision_checker=collision_checker,
            )
            if not t_coll:
                total = len(t_merged)
                stagger_map = {eid: (delay if eid == secondary_id else 0) for eid in base_offsets}
                return DualArmScheduleResult(
                    ok=True,
                    decision="scheduled",
                    total_ticks=total,
                    serial_ticks=serial_ticks,
                    ticks_saved=max(0, serial_ticks - total),
                    stagger_applied=stagger_map,
                    merged_timeline=tuple(t_merged),
                    collision_events=(),
                    reason=f"parallel_timeline_staggered:{secondary_id}+{delay}",
                )

    return DualArmScheduleResult(
        ok=False,
        decision="collision_rejected",
        total_ticks=len(merged),
        serial_ticks=serial_ticks,
        ticks_saved=0,
        stagger_applied={eid: 0 for eid in base_offsets},
        merged_timeline=(),
        collision_events=tuple(collisions),
        reason=f"inter_effector_collision_detected:{len(collisions)}_ticks",
    )
