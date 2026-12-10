"""Pure-stdlib manipulator kinematics helpers: SE(3) tip-to-wrist transform, retract & empty-grasp guard.

Reusable across every SIRA manipulator host (simulators and physical arms) with
zero third-party math dependencies and strict 3-plane separation (AGENTS.md):
  - EvidenceScene (Plane 1) owns all 3D object geometry, support-plane clearance,
    and reach-aware 6-DoF grasp pose synthesis (`query_entity_affordances`).
  - This module (Plane 2/3 kinematics) owns ONLY pure SE(3) tool-frame conversion
    and host execution helpers:
      1. `rodrigues_rotation_matrix` & `compute_wrist_pose_from_tip_se3`:
         exact pure-stdlib SE(3) conversion from an authoritative 6-DoF fingertip
         pose `(tip_xyz_m, tip_rot_3x3)` (or `grasp_pose_4x4` from EvidenceScene)
         to wrist world pose via rigid `tool_offset_m`, guaranteeing exact
         round-trip `wrist_xyz + R @ tool_offset == tip_xyz` (`< 1e-12 m`).
      2. `plan_clear_view_retract_waypoints`: Cartesian-to-joint-space clear-view
         retract helper so arms reliably exit camera frustums without IK lockups.
      3. `should_abort_empty_grasp_before_lift`: unified jaw-width + tip-clearance
         early-abort guard preventing wasted lifts on empty closures or false-positive
         near-open closes.

Design invariants (AGENTS.md):
  - Pure Python stdlib only (`make check-stdlib` / `make check-arch` compliant).
  - Zero object-geometry / grasp-synthesis heuristics.
  - Zero hardcoded robot models, joint names, or benchmark/task tokens.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence


def _mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    out = []
    for i in range(3):
        row = []
        for j in range(3):
            row.append(
                float(a[i][0]) * float(b[0][j])
                + float(a[i][1]) * float(b[1][j])
                + float(a[i][2]) * float(b[2][j])
            )
        out.append((row[0], row[1], row[2]))
    return tuple(out)


def _mat3_vec(a: Sequence[Sequence[float]], v: Sequence[float]) -> tuple[float, float, float]:
    return (
        float(a[0][0]) * float(v[0]) + float(a[0][1]) * float(v[1]) + float(a[0][2]) * float(v[2]),
        float(a[1][0]) * float(v[0]) + float(a[1][1]) * float(v[1]) + float(a[1][2]) * float(v[2]),
        float(a[2][0]) * float(v[0]) + float(a[2][1]) * float(v[1]) + float(a[2][2]) * float(v[2]),
    )


def rodrigues_rotation_matrix(axis_xyz: Sequence[float], angle_rad: float) -> tuple[tuple[float, float, float], ...]:
    """Pure-stdlib 3x3 Rodrigues rotation matrix about `axis_xyz` by `angle_rad`."""
    ax, ay, az = float(axis_xyz[0]), float(axis_xyz[1]), float(axis_xyz[2])
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 1e-12 or abs(float(angle_rad)) <= 1e-15:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    kx, ky, kz = ax / norm, ay / norm, az / norm
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    v = 1.0 - c
    return (
        (c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s),
        (ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s),
        (kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v),
    )


def compute_wrist_pose_from_tip_se3(
    tip_xyz_m: Sequence[float] | None = None,
    tip_rot_3x3: Sequence[Sequence[float]] | None = None,
    *,
    tip_pose_4x4: Sequence[Sequence[float]] | None = None,
    tool_offset_m: Sequence[float] = (0.0, 0.0, 0.145),
    wrist_from_tip_rot_3x3: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Convert an authoritative 6-DoF fingertip pose (e.g. EvidenceScene `grasp_pose_4x4`) to wrist pose.

    Pure rigid SE(3) kinematics only (zero object-geometry or grasp-tilt synthesis):
      `R_wrist = R_tip @ wrist_from_tip_rot_3x3` (identity if omitted)
      `wrist_xyz_m = tip_xyz_m - R_wrist @ tool_offset_m`
    Guarantees exact fingertip round-trip (`wrist_xyz_m + R_wrist @ tool_offset_m == tip_xyz_m`, `< 1e-12 m`).
    """
    if tip_pose_4x4 is not None:
        r_tip: tuple[tuple[float, float, float], ...] = tuple(
            (float(tip_pose_4x4[i][0]), float(tip_pose_4x4[i][1]), float(tip_pose_4x4[i][2])) for i in range(3)
        )
        tx, ty, tz = float(tip_pose_4x4[0][3]), float(tip_pose_4x4[1][3]), float(tip_pose_4x4[2][3])
    else:
        if tip_xyz_m is None or len(tip_xyz_m) < 3:
            raise ValueError("Either tip_pose_4x4 or tip_xyz_m (len>=3) is required")
        tx, ty, tz = float(tip_xyz_m[0]), float(tip_xyz_m[1]), float(tip_xyz_m[2])
        if tip_rot_3x3 is not None:
            r_tip = tuple(
                (float(tip_rot_3x3[i][0]), float(tip_rot_3x3[i][1]), float(tip_rot_3x3[i][2])) for i in range(3)
            )
        else:
            r_tip = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))

    if wrist_from_tip_rot_3x3 is not None:
        r_conv = tuple(
            (
                float(wrist_from_tip_rot_3x3[i][0]),
                float(wrist_from_tip_rot_3x3[i][1]),
                float(wrist_from_tip_rot_3x3[i][2]),
            )
            for i in range(3)
        )
        r_wrist = _mat3_mul(r_tip, r_conv)
    else:
        r_wrist = r_tip

    off = (float(tool_offset_m[0]), float(tool_offset_m[1]), float(tool_offset_m[2]))
    v_off = _mat3_vec(r_wrist, off)
    wrist = (tx - v_off[0], ty - v_off[1], tz - v_off[2])

    v_check = _mat3_vec(r_wrist, off)
    tip_check = (wrist[0] + v_check[0], wrist[1] + v_check[1], wrist[2] + v_check[2])
    roundtrip_err = math.sqrt(
        (tip_check[0] - tx) ** 2 + (tip_check[1] - ty) ** 2 + (tip_check[2] - tz) ** 2
    )
    return {
        "wrist_xyz_m": [wrist[0], wrist[1], wrist[2]],
        "rot_3x3": [list(row) for row in r_wrist],
        "tip_xyz_m": [tx, ty, tz],
        "tip_roundtrip_error_m": float(roundtrip_err),
    }


def plan_clear_view_retract_waypoints(
    current_xyz_m: Sequence[float],
    *,
    is_clear_fn: Callable[[Sequence[float]], bool],
    safe_park_xyz_m: Sequence[float],
    z_lift_m: float = 0.12,
    min_transit_z_m: float | None = None,
    joint_home: Sequence[float] | None = None,
    cartesian_ik_ok_fn: Callable[[Sequence[float]], bool] | None = None,
    min_waypoint_delta_m: float = 0.008,
    consecutive_failures: int = 0,
    max_cartesian_failures: int = 1,
    previous_shortfall_m: float = 0.0,
    shortfall_escalate_m: float = 0.03,
    unfold_waypoint_xyz_m: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Plan a deduplicated Cartesian clear-view retract path with joint-space escalation (sira-ox0).

    Enhancements:
      - Deduplicates consecutive near-identical waypoints (`<= min_waypoint_delta_m`),
        eliminating redundant settle cycles when `z_mid == park[2]`.
      - Escalates directly to `joint_home` when repeated Cartesian retracts fail
        (`consecutive_failures >= max_cartesian_failures`) or when the prior retract
        fell short (`previous_shortfall_m >= shortfall_escalate_m`).
      - Optionally inserts a mid-workspace `unfold_waypoint_xyz_m` between lift and park
        so folded shoulders clear safely without adapter-side waypoint patching.
    """
    cur = [float(current_xyz_m[0]), float(current_xyz_m[1]), float(current_xyz_m[2])]
    if bool(is_clear_fn(cur)):
        return {
            "already_clear": True,
            "waypoints_xyz_m": [],
            "fallback_to_joint_space": False,
            "joint_target": None,
            "deduplicated_count": 0,
            "reason": "already_clear_of_view",
        }

    # Escalate immediately to joint_home on repeated failures or prior shortfall.
    if int(consecutive_failures) >= max(1, int(max_cartesian_failures)):
        if joint_home is not None:
            return {
                "already_clear": False,
                "waypoints_xyz_m": [],
                "fallback_to_joint_space": True,
                "joint_target": [float(v) for v in joint_home],
                "deduplicated_count": 0,
                "reason": "consecutive_retract_failures_escalate_joint_home",
            }
    if float(previous_shortfall_m) >= max(1e-4, float(shortfall_escalate_m)):
        if joint_home is not None:
            return {
                "already_clear": False,
                "waypoints_xyz_m": [],
                "fallback_to_joint_space": True,
                "joint_target": [float(v) for v in joint_home],
                "deduplicated_count": 0,
                "reason": "cartesian_retract_shortfall_escalate_joint_home",
            }

    park = [float(safe_park_xyz_m[0]), float(safe_park_xyz_m[1]), float(safe_park_xyz_m[2])]
    z_mid = max(cur[2] + float(z_lift_m), park[2])
    if min_transit_z_m is not None:
        z_mid = max(z_mid, float(min_transit_z_m))
    lift_wp = [cur[0], cur[1], z_mid]
    park_high_wp = [park[0], park[1], z_mid]

    raw_waypoints: list[list[float]] = [lift_wp]
    if unfold_waypoint_xyz_m is not None and len(unfold_waypoint_xyz_m) >= 3:
        raw_waypoints.append(
            [
                float(unfold_waypoint_xyz_m[0]),
                float(unfold_waypoint_xyz_m[1]),
                max(float(unfold_waypoint_xyz_m[2]), z_mid),
            ]
        )
    raw_waypoints.extend([park_high_wp, park])

    # Deduplicate consecutive near-identical waypoints (and skip initial waypoint if already at cur).
    min_d = max(0.0, float(min_waypoint_delta_m))
    waypoints: list[list[float]] = []
    dedup_count = 0
    prev_pt = cur
    for wp in raw_waypoints:
        dist = math.sqrt((wp[0] - prev_pt[0]) ** 2 + (wp[1] - prev_pt[1]) ** 2 + (wp[2] - prev_pt[2]) ** 2)
        if dist <= min_d:
            dedup_count += 1
            continue
        waypoints.append(wp)
        prev_pt = wp
    if not waypoints:
        waypoints = [park]

    if cartesian_ik_ok_fn is not None:
        all_ok = all(bool(cartesian_ik_ok_fn(wp)) for wp in waypoints)
        if not all_ok:
            if joint_home is not None:
                return {
                    "already_clear": False,
                    "waypoints_xyz_m": [],
                    "fallback_to_joint_space": True,
                    "joint_target": [float(v) for v in joint_home],
                    "deduplicated_count": dedup_count,
                    "reason": "cartesian_retract_ik_blocked_fallback_joint_home",
                }
            return {
                "already_clear": False,
                "waypoints_xyz_m": [],
                "fallback_to_joint_space": False,
                "joint_target": None,
                "deduplicated_count": dedup_count,
                "reason": "cartesian_retract_ik_blocked_no_joint_home",
            }

    return {
        "already_clear": False,
        "waypoints_xyz_m": waypoints,
        "fallback_to_joint_space": False,
        "joint_target": None,
        "deduplicated_count": dedup_count,
        "reason": "cartesian_clear_view_retract_planned",
    }


def should_abort_empty_grasp_before_lift(
    *,
    closed_width_m: float,
    open_width_m: float | None = None,
    min_holding_width_m: float = 0.004,
    max_holding_width_m: float = 0.072,
    min_width_drop_m: float = 0.004,
    tip_clearance_state: str | None = None,
) -> dict[str, Any]:
    """Fail-closed pre-lift empty-grasp detector combining jaw-width bounds and optional tip-clearance state.

    Catches both:
      - Fully shut empty-air closures (`closed_width_m < min_holding_width_m`).
      - Near-open false positives where fingers never actually closed onto an object
        (`closed_width_m >= max_holding_width_m` or `open_width - closed_width < min_width_drop_m`).
      - Optional EvidenceScene `tool_tip_clearance` confirming `observed_free` at tool center.
    """
    cw = float(closed_width_m)
    if cw < float(min_holding_width_m):
        return {
            "abort_before_lift": True,
            "holding_confirmed": False,
            "reason": f"jaws_fully_closed_empty:{cw:.5f}<{float(min_holding_width_m):.5f}",
        }
    if cw >= float(max_holding_width_m):
        return {
            "abort_before_lift": True,
            "holding_confirmed": False,
            "reason": f"jaws_near_open_false_positive:{cw:.5f}>={float(max_holding_width_m):.5f}",
        }
    if open_width_m is not None:
        drop = float(open_width_m) - cw
        if drop < float(min_width_drop_m):
            return {
                "abort_before_lift": True,
                "holding_confirmed": False,
                "reason": f"insufficient_jaw_closure_drop:{drop:.5f}<{float(min_width_drop_m):.5f}",
            }
    if tip_clearance_state is not None and str(tip_clearance_state).strip().lower() == "observed_free":
        return {
            "abort_before_lift": True,
            "holding_confirmed": False,
            "reason": "tip_clearance_observed_free",
        }
    return {
        "abort_before_lift": False,
        "holding_confirmed": True,
        "reason": "jaw_stalled_in_holding_band",
    }


def plan_over_rim_entry_waypoints(
    slot_xyz_m: Sequence[float],
    rim_z_m: float,
    held_height_m: float = 0.0,
    *,
    clearance_m: float = 0.04,
    approach_from_xyz_m: Sequence[float] | None = None,
    pre_release_hover_m: float = 0.025,
) -> dict[str, Any]:
    """Plan collision-safe high-arch over-rim entry waypoints clearing receptacle walls (sira-p7q).

    Guarantees horizontal transit occurs strictly at `arch_z_m >= rim_z_m + held_height_m + clearance_m`
    before descending vertically into `slot_xyz_m`.
    """
    sx, sy, sz = float(slot_xyz_m[0]), float(slot_xyz_m[1]), float(slot_xyz_m[2])
    held_h = max(0.0, float(held_height_m))
    clr = max(0.01, float(clearance_m))
    hover = max(0.01, float(pre_release_hover_m))
    arch_z = max(float(rim_z_m) + held_h + clr, sz + hover)

    waypoints: list[list[float]] = []
    if approach_from_xyz_m is not None and len(approach_from_xyz_m) >= 3:
        ax, ay, az = float(approach_from_xyz_m[0]), float(approach_from_xyz_m[1]), float(approach_from_xyz_m[2])
        if az < arch_z - 1e-5:
            waypoints.append([round(ax, 5), round(ay, 5), round(arch_z, 5)])
    waypoints.append([round(sx, 5), round(sy, 5), round(arch_z, 5)])
    pre_z = sz + hover
    if pre_z < arch_z - 1e-4:
        waypoints.append([round(sx, 5), round(sy, 5), round(pre_z, 5)])
    waypoints.append([round(sx, 5), round(sy, 5), round(sz, 5)])

    return {
        "arch_z_m": round(float(arch_z), 5),
        "rim_clearance_m": round(float(arch_z - float(rim_z_m) - held_h), 5),
        "waypoints_xyz_m": waypoints,
        "waypoint_count": len(waypoints),
    }


def suggest_base_standoff_from_ik(
    target_xyz_m: Sequence[float],
    ik_checker: Callable[[Sequence[float]], Any],
    base_candidates_xy_yaw: Sequence[Sequence[float]],
    *,
    current_base_xy_yaw: Sequence[float] = (0.0, 0.0, 0.0),
    max_candidates: int = 3,
) -> dict[str, Any]:
    """Rank embodiment-neutral mobile-base standoff candidates verified directly against a host IK checker (sira-p7q).

    Transforms world `target_xyz_m` into each candidate base frame `(bx, by, byaw_rad)` and invokes
    `ik_checker(target_in_base_xyz_m)`. Accepts either `bool` or mapping `{ok/reachable, margin/manipulability, cost}`.
    """
    tx, ty, tz = float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2])
    cx = float(current_base_xy_yaw[0]) if len(current_base_xy_yaw) >= 1 else 0.0
    cy = float(current_base_xy_yaw[1]) if len(current_base_xy_yaw) >= 2 else 0.0
    cyaw = float(current_base_xy_yaw[2]) if len(current_base_xy_yaw) >= 3 else 0.0

    feasible: list[dict[str, Any]] = []
    evaluated = 0
    for cand in base_candidates_xy_yaw:
        if len(cand) < 2:
            continue
        evaluated += 1
        bx, by = float(cand[0]), float(cand[1])
        byaw = float(cand[2]) if len(cand) >= 3 else math.atan2(ty - by, tx - bx)
        c, s = math.cos(byaw), math.sin(byaw)
        dx_w, dy_w = tx - bx, ty - by
        # Target expressed in candidate base frame (+X forward, +Y left, +Z up)
        tbx = c * dx_w + s * dy_w
        tby = -s * dx_w + c * dy_w
        tbz = tz
        res = ik_checker([tbx, tby, tbz])
        if isinstance(res, Mapping):
            ok = bool(res.get("ok", res.get("reachable", False)))
            margin = float(res.get("margin", res.get("manipulability", 0.0)))
            extra_cost = float(res.get("cost", 0.0))
        else:
            ok = bool(res)
            margin = 0.0
            extra_cost = 0.0
        if not ok:
            continue
        yaw_diff = abs((byaw - cyaw + math.pi) % (2.0 * math.pi) - math.pi)
        travel_cost = math.hypot(bx - cx, by - cy) + 0.35 * yaw_diff + extra_cost
        feasible.append(
            {
                "base_xy_yaw": [round(bx, 5), round(by, 5), round(byaw, 5)],
                "delta_xy_yaw_world": [round(bx - cx, 5), round(by - cy, 5), round(byaw - cyaw, 5)],
                "target_in_base_xyz_m": [round(tbx, 5), round(tby, 5), round(tbz, 5)],
                "ik_margin": round(margin, 5),
                "travel_cost": round(travel_cost, 5),
            }
        )

    feasible.sort(key=lambda r: (float(r["travel_cost"]) - 0.5 * float(r["ik_margin"]), float(r["travel_cost"])))
    top = feasible[: max(1, int(max_candidates))]
    return {
        "reachable": len(top) > 0,
        "evaluated_count": evaluated,
        "feasible_count": len(feasible),
        "best_standoff": top[0] if top else None,
        "candidates": top,
        "reason": "ik_verified_standoff_found" if top else "no_ik_feasible_base_standoff",
    }


def joint_space_nullspace_fallback(
    current_joints: Sequence[float],
    target_pose: Any,
    ik_solver: Callable[[Any, Sequence[float]], Any],
    *,
    seed_perturbations: Sequence[Sequence[float]] = (),
    nominal_joints: Sequence[float] | None = None,
    joint_limits: Sequence[tuple[float, float]] | None = None,
    max_joint_step_norm: float | None = None,
) -> dict[str, Any]:
    """Deterministic multi-seed / nullspace-bias IK fallback wrapper minimizing joint jump (sira-p7q).

    Calls `ik_solver(target_pose, seed_joints)` across `current_joints`, smooth blends toward
    `nominal_joints`, and caller-provided `seed_perturbations`, clamping seeds cleanly to
    `joint_limits` and selecting the closest valid joint solution within `max_joint_step_norm`.
    """
    cur = [float(v) for v in current_joints]
    n_dof = len(cur)

    def _clamp(q: Sequence[float]) -> list[float]:
        out = [float(v) for v in q[:n_dof]]
        if joint_limits is not None:
            for i in range(min(n_dof, len(joint_limits))):
                lo, hi = float(joint_limits[i][0]), float(joint_limits[i][1])
                out[i] = max(lo, min(hi, out[i]))
        return out

    seeds: list[tuple[str, list[float]]] = [("current", _clamp(cur))]
    if nominal_joints is not None and len(nominal_joints) >= n_dof:
        nom = [float(v) for v in nominal_joints[:n_dof]]
        for alpha in (0.3, 0.6, 1.0):
            blend = [(1.0 - alpha) * cur[i] + alpha * nom[i] for i in range(n_dof)]
            seeds.append((f"nominal_blend_{alpha:.1f}", _clamp(blend)))
    for idx, pert in enumerate(seed_perturbations):
        if len(pert) >= n_dof:
            cand = [cur[i] + float(pert[i]) for i in range(n_dof)]
            seeds.append((f"perturbation_{idx}", _clamp(cand)))

    best: dict[str, Any] | None = None
    attempts = 0
    rejected_jump = 0

    for label, seed in seeds:
        attempts += 1
        raw = ik_solver(target_pose, seed)
        ok = False
        sol: list[float] | None = None
        pos_err = 0.0
        if isinstance(raw, Mapping):
            ok = bool(raw.get("ok", raw.get("success", False)))
            raw_q = raw.get("joints") or raw.get("q") or raw.get("solution")
            if ok and isinstance(raw_q, Sequence) and len(raw_q) >= n_dof:
                sol = [float(v) for v in raw_q[:n_dof]]
            pos_err = float(raw.get("pos_error_m", 0.0))
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) >= n_dof:
            ok = True
            sol = [float(v) for v in raw[:n_dof]]

        if not ok or sol is None:
            continue
        if joint_limits is not None:
            in_lim = all(
                float(joint_limits[i][0]) - 1e-6 <= sol[i] <= float(joint_limits[i][1]) + 1e-6
                for i in range(min(n_dof, len(joint_limits)))
            )
            if not in_lim:
                continue
        step_norm = math.sqrt(sum((sol[i] - cur[i]) ** 2 for i in range(n_dof)))
        if max_joint_step_norm is not None and step_norm > float(max_joint_step_norm):
            rejected_jump += 1
            continue
        cand_rec = {
            "ok": True,
            "joints": sol,
            "seed_used": label,
            "joint_step_norm_rad": round(step_norm, 6),
            "pos_error_m": round(pos_err, 6),
            "attempts": attempts,
            "rejected_for_large_jump": rejected_jump,
            "reason": f"ik_solved_via_{label}",
        }
        if best is None or (cand_rec["joint_step_norm_rad"], cand_rec["pos_error_m"]) < (
            best["joint_step_norm_rad"],
            best["pos_error_m"],
        ):
            best = cand_rec

    if best is not None:
        best["attempts"] = attempts
        best["rejected_for_large_jump"] = rejected_jump
        return best

    return {
        "ok": False,
        "joints": None,
        "seed_used": None,
        "joint_step_norm_rad": None,
        "pos_error_m": None,
        "attempts": attempts,
        "rejected_for_large_jump": rejected_jump,
        "reason": "ik_fallback_exhausted_jump_limit" if rejected_jump > 0 else "ik_fallback_exhausted_no_solution",
    }

