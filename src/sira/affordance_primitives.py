"""Reusable SIRA manipulation primitives consuming EvidenceScene v3.3 affordances.

Architectural ownership:
- EvidenceScene owns calibrated 3D geometry, affordance synthesis, articulation
  measurement, collision/corridor clearance, and read-only ``ReobservationHint``.
- SIRA (this module) owns kinematic jaw compatibility selection, off-center
  placement compensation, retry loops, and motion dispatch against a host
  implementing ``move(xyz, grip)``, ``grip(value)``, and ``state()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from evidencescene.affordance import (
    AffordanceProposal,
    AffordanceQueryVerdict,
    PrismaticArticulationVerdict,
)
from evidencescene.spatial_relations import CalibratedCameraObservation
from evidencescene.spatial_state import SceneCursor
from sira.transport_perception import (
    TransportEvidenceAdapter,
    compensate_placement_target,
)

ViewsCallback = Callable[[str], Mapping[str, CalibratedCameraObservation]]


@dataclass(frozen=True)
class AffordanceActionOutcome:
    """Structured receipt returned by SIRA affordance execution primitives."""

    ok: bool
    action_type: str
    reason: str
    affordance_type: str | None = None
    proposal: AffordanceProposal | None = None
    post_verdict: Any = None
    details: dict[str, Any] = field(default_factory=dict)


def select_compatible_proposal(
    proposals: Sequence[AffordanceProposal],
    *,
    preferred_jaw_axis: str = "y",
) -> AffordanceProposal | None:
    """Select the highest-scoring certified proposal compatible with a fixed-yaw gripper axis."""
    if not proposals:
        return None
    if preferred_jaw_axis == "any":
        return proposals[0]
    # For radial rim grasps, strictly prefer perpendicular alignment with jaw opening axis
    # (e.g., ±90 deg where |sin| ≈ 1.0 for Y-opening jaws) to prevent oblique-angle slip!
    rim_props = [p for p in proposals if p.affordance_type == "grasp_rim"]
    if rim_props and proposals[0].affordance_type == "grasp_rim":
        if preferred_jaw_axis == "y":
            aligned = [p for p in rim_props if abs(float(np.sin(p.jaw_yaw_rad))) > 0.7]
            if aligned:
                aligned.sort(key=lambda p: (round(abs(float(np.sin(p.jaw_yaw_rad))), 3), p.score), reverse=True)
                return aligned[0]
        else:
            aligned = [p for p in rim_props if abs(float(np.cos(p.jaw_yaw_rad))) > 0.7]
            if aligned:
                aligned.sort(key=lambda p: (round(abs(float(np.cos(p.jaw_yaw_rad))), 3), p.score), reverse=True)
                return aligned[0]
    return proposals[0]


def execute_affordance_pick_and_place(
    host: Any,
    adapter: TransportEvidenceAdapter,
    observe_views: ViewsCallback,
    *,
    entity_id: str,
    target_xyz_m: Sequence[float] | None = None,
    target_region_id: str | None = None,
    subregion_direction: str | None = None,
    observer_camera_id: str | None = None,
    intent: str = "grasp",
    prior_label_or_spec_id: str | None = None,
    avoid_parts: Sequence[str] = (),
    part_hints_2d: Mapping[str, Any] | None = None,
    preferred_jaw_axis: str = "y",
    allow_unique_physical_fallback: bool = True,
    pregrasp_clearance_m: float = 0.14,
    grasp_z_offset_m: float = 0.0,
    drop_height_above_target_m: float = 0.055,
    retreat_xyz_m: Sequence[float] | None = None,
    min_support_clearance_m: float = 0.015,
    retry_lateral_clearance_m: float = 0.018,
    cursor: SceneCursor | None = None,
) -> AffordanceActionOutcome:
    """Pick ``entity_id`` using EvidenceScene v3.3 affordances and place it with offset compensation."""
    aff: AffordanceQueryVerdict = adapter.query_affordances_with_conflict_recovery(
        entity_id,
        intent=intent,
        prior_label_or_spec_id=prior_label_or_spec_id,
        avoid_parts=avoid_parts,
        part_hints_2d=part_hints_2d,
        allow_unique_physical_fallback=allow_unique_physical_fallback,
        min_support_clearance_m=min_support_clearance_m,
        cursor=cursor,
    )
    prop = select_compatible_proposal(aff.proposals, preferred_jaw_axis=preferred_jaw_axis)
    if aff.decision != "ready" or prop is None:
        return AffordanceActionOutcome(
            ok=False,
            action_type="pick_and_place",
            reason=f"affordance_not_ready:{aff.decision}:{aff.reason}",
            post_verdict=aff,
            details={"reobservation_hint": aff.reobservation_hint is not None},
        )

    # Resolve placement destination via EvidenceScene region/sub-region clearance if not directly provided
    dest_xyz: tuple[float, float, float] | None = None
    if target_xyz_m is not None:
        dest_xyz = (float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2]))
    elif subregion_direction is not None:
        clr = adapter.find_free_space_in_subregion(
            subregion_direction,
            observer_camera_id=observer_camera_id,
            cursor=cursor,
            min_clearance_m=0.010,
        )
        if not clr.ok or clr.point_xyz_m is None:
            return AffordanceActionOutcome(
                ok=False,
                action_type="pick_and_place",
                reason=f"subregion_clearance_unavailable:{clr.reason}",
                affordance_type=prop.affordance_type,
                proposal=prop,
                post_verdict=clr,
            )
        dest_xyz = clr.point_xyz_m
    else:
        reg_id = target_region_id or adapter.destination_region_id
        clr = adapter.evaluator.find_free_space_in_region(
            reg_id,
            cursor=cursor,
            min_clearance_m=0.010,
            require_post_baseline=False,
        )
        if not clr.ok or clr.point_xyz_m is None:
            return AffordanceActionOutcome(
                ok=False,
                action_type="pick_and_place",
                reason=f"region_clearance_unavailable:{clr.reason}",
                affordance_type=prop.affordance_type,
                proposal=prop,
                post_verdict=clr,
            )
        dest_xyz = clr.point_xyz_m

    gx, gy, gz_raw = prop.grasp_xyz_m
    gz = float(gz_raw + grasp_z_offset_m)
    drop_x, drop_y, drop_z_ref = compensate_placement_target(dest_xyz, prop)
    pre_z = max(gz, drop_z_ref) + pregrasp_clearance_m
    min_width = 0.0015 if prop.affordance_type == "grasp_rim" else 0.0035

    # Build candidate XY offsets: when avoiding a detected protruding handle, lead with a small
    # clearance shift away from the handle + perpendicular to the jaw opening axis so fixed-yaw jaws
    # clear handle/spout centerlines on the first attempt without burning stall retries.
    lat_axis = (1.0, 0.0) if preferred_jaw_axis == "y" else (0.0, 1.0)
    jaw_axis = (0.0, 1.0) if preferred_jaw_axis == "y" else (1.0, 0.0)
    candidate_offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    if prop.affordance_type != "grasp_rim" and retry_lateral_clearance_m > 0.0:
        d = float(retry_lateral_clearance_m)
        j = 0.012
        extras = [
            (lat_axis[0] * d, lat_axis[1] * d),
            (lat_axis[0] * d + jaw_axis[0] * j, lat_axis[1] * d + jaw_axis[1] * j),
            (lat_axis[0] * d - jaw_axis[0] * j, lat_axis[1] * d - jaw_axis[1] * j),
            (-lat_axis[0] * d, -lat_axis[1] * d),
        ]
        if (
            "handle" in {str(p).lower() for p in avoid_parts}
            and aff.protruding_handle is not None
            and aff.protruding_handle.is_detected
        ):
            hx, hy = aff.protruding_handle.handle_center_xyz_m[:2]
            away_j = float((gx - hx) * jaw_axis[0] + (gy - hy) * jaw_axis[1])
            s_j = 1.0 if away_j >= 0.0 else -1.0
            lead = (lat_axis[0] * d + jaw_axis[0] * s_j * j, lat_axis[1] * d + jaw_axis[1] * s_j * j)
            candidate_offsets = [lead, (0.0, 0.0)] + [e for e in extras if e != lead]
        else:
            candidate_offsets.extend(extras)

    picked = False
    used_offset = (0.0, 0.0)
    last_fail_reason = "grasp_descent_unconfirmed"
    for ox, oy in candidate_offsets:
        cx, cy = float(gx + ox), float(gy + oy)
        host.grip(-1)
        pre_res = host.move([cx, cy, pre_z], -1)
        if not pre_res.get("ok", True):
            # Allow one continuation move for long cross-workspace transits
            pre_res = host.move([cx, cy, pre_z], -1)
        if not pre_res.get("ok", True):
            last_fail_reason = "pregrasp_unconfirmed"
            continue
        desc_res = host.move([cx, cy, gz], -1)
        if not desc_res.get("ok", True):
            cur_xyz = np.asarray(host.state()["xyz"], dtype=np.float64)
            # Distinguish harmless lateral self-centering (~1-2cm) from genuine vertical obstruction
            # above the target grasp plane (e.g. jaws catching a spout/handle wider than open span).
            z_shortfall = float(cur_xyz[2] - gz)
            xy_err = float(np.hypot(cur_xyz[0] - cx, cur_xyz[1] - cy))
            if z_shortfall > 0.028 or xy_err > 0.040:
                last_fail_reason = "grasp_descent_unconfirmed"
                host.move([cx, cy, pre_z], -1)
                continue
        closed = host.grip(1)
        if float(closed.get("width", host.state()["width"])) < min_width:
            last_fail_reason = "empty_closure"
            host.grip(-1)
            host.move([cx, cy, pre_z], -1)
            continue
        host.move([cx, cy, pre_z], 1)
        if float(host.state()["width"]) < min_width:
            last_fail_reason = "slipped_on_lift"
            host.grip(-1)
            continue
        picked = True
        used_offset = (ox, oy)
        break

    if not picked:
        return AffordanceActionOutcome(
            ok=False,
            action_type="pick_and_place",
            reason=last_fail_reason,
            affordance_type=prop.affordance_type,
            proposal=prop,
        )

    # Compensate placement for any lateral clearance offset applied during pick
    drop_x = float(drop_x + used_offset[0])
    drop_y = float(drop_y + used_offset[1])
    host.move([drop_x, drop_y, pre_z], 1)
    host.move([drop_x, drop_y, drop_z_ref + drop_height_above_target_m], 1)
    host.grip(-1)
    host.move([drop_x, drop_y, pre_z + 0.06], -1)
    if retreat_xyz_m is not None:
        host.move(list(retreat_xyz_m), -1)

    r_post = adapter.ingest_observations(
        observe_views(f"post_place_{entity_id}"),
        reference_pose_xyz_m=tuple(float(v) for v in host.state()["xyz"]),
    )
    return AffordanceActionOutcome(
        ok=True,
        action_type="pick_and_place",
        reason="affordance_pick_and_place_executed",
        affordance_type=prop.affordance_type,
        proposal=prop,
        post_verdict=r_post,
        details={
            "grasp_xyz_m": list(prop.grasp_xyz_m),
            "compensated_drop_xyz_m": [drop_x, drop_y, drop_z_ref + drop_height_above_target_m],
            "grasp_offset_from_center_xy_m": list(prop.grasp_offset_from_center_xy_m),
            "post_cursor_revision": r_post.revision,
        },
    )


def execute_prismatic_push_or_pull(
    host: Any,
    adapter: TransportEvidenceAdapter,
    observe_views: ViewsCallback,
    *,
    fixture_id: str,
    target_state: str = "closed",
    push_distance_m: float = 0.16,
    approach_offset_m: float = 0.060,
    contact_z_offset_m: float = 0.005,
    tangent_offset_m: float = 0.0,
    push_with_open_gripper: bool = True,
    push_steps: int = 55,
    retreat_xyz_m: Sequence[float] | None = None,
    max_attempts: int = 2,
    cursor: SceneCursor | None = None,
) -> AffordanceActionOutcome:
    """Push closed or pull open a registered prismatic fixture using EvidenceScene's 3D pull normal."""
    if target_state not in ("closed", "open"):
        raise ValueError("target_state must be 'closed' or 'open'")

    cur = cursor
    last_verdict: PrismaticArticulationVerdict | None = None
    for attempt in range(max_attempts):
        st = adapter.assess_prismatic_articulation(fixture_id, cursor=cur)
        last_verdict = st
        if st.decision == target_state:
            return AffordanceActionOutcome(
                ok=True,
                action_type=f"prismatic_{target_state}",
                reason=f"prismatic_fixture_verified_{target_state}",
                affordance_type="push_close" if target_state == "closed" else "pull_open",
                post_verdict=st,
                details={"attempts": attempt, "extension_m": st.extension_m, "pull_normal_xy": list(st.pull_normal_xy or ())},
            )
        if st.front_face_xyz_m is None or st.pull_normal_xy is None:
            return AffordanceActionOutcome(
                ok=False,
                action_type=f"prismatic_{target_state}",
                reason=f"prismatic_state_unobservable:{st.reason}",
                post_verdict=st,
            )

        fx, fy, fz = st.front_face_xyz_m
        nx, ny = st.pull_normal_xy
        # Optional horizontal tangent shift (e.g., push flat drawer face beside stacked upper-drawer handles)
        tx, ty = -ny, nx
        fx = float(fx + tangent_offset_m * tx)
        fy = float(fy + tangent_offset_m * ty)
        cz = fz + contact_z_offset_m
        pre_z = cz + 0.15

        if target_state == "closed":
            # Push inward strictly along -pull_normal_xy. Keeping the parallel-jaw gripper open (-1)
            # extends the leading finger +4 cm ahead of the wrist center so the wide palm clears upper
            # cabinet walls/handles; add +4.5 cm approach clearance so the leading finger descends in
            # front of the protruding drawer handle rather than on top of it.
            push_grip = -1 if push_with_open_gripper else 1
            eff_approach = approach_offset_m + (0.045 if push_with_open_gripper else 0.0)
            start_xy = (fx + eff_approach * nx, fy + eff_approach * ny)
            end_xy = (fx - push_distance_m * nx, fy - push_distance_m * ny)
            host.grip(push_grip)
            host.move([start_xy[0], start_xy[1], pre_z], push_grip)
            host.move([start_xy[0], start_xy[1], cz], push_grip)
            if hasattr(host, "step"):
                # Sustained full-authority push overcomes high prismatic damping (e.g. damping=50)
                # cleanly in chunked steps, stopping immediately if the host signals completion.
                rem = max(1, int(push_steps))
                while rem > 0 and not getattr(host, "ended", False):
                    chunk = min(20, rem)
                    host.step([float(-nx), float(-ny), 0.0], push_grip, chunk)
                    rem -= chunk
            else:
                host.move([end_xy[0], end_xy[1], cz], push_grip)
            cur_after = host.state()["xyz"]
            host.move([float(cur_after[0]), float(cur_after[1]), pre_z + 0.08], push_grip)
        else:
            # Open gripper over handle/front-face -> grasp -> pull outward along +pull_normal_xy
            end_xy = (fx + push_distance_m * nx, fy + push_distance_m * ny)
            host.grip(-1)
            host.move([fx, fy, pre_z], -1)
            host.move([fx, fy, cz], -1)
            host.grip(1)
            host.move([end_xy[0], end_xy[1], cz], 1)
            host.grip(-1)
            host.move([end_xy[0], end_xy[1], pre_z], -1)

        if retreat_xyz_m is not None:
            host.move(list(retreat_xyz_m), -1)

        cur = adapter.ingest_observations(
            observe_views(f"post_prismatic_{fixture_id}_{attempt}"),
            reference_pose_xyz_m=tuple(float(v) for v in host.state()["xyz"]),
        )
        st_after = adapter.assess_prismatic_articulation(fixture_id, cursor=cur)
        last_verdict = st_after
        if st_after.decision == target_state:
            return AffordanceActionOutcome(
                ok=True,
                action_type=f"prismatic_{target_state}",
                reason=f"prismatic_fixture_verified_{target_state}",
                affordance_type="push_close" if target_state == "closed" else "pull_open",
                post_verdict=st_after,
                details={
                    "attempts": attempt + 1,
                    "extension_m": st_after.extension_m,
                    "pull_normal_xy": list(st_after.pull_normal_xy or ()),
                },
            )

    return AffordanceActionOutcome(
        ok=False,
        action_type=f"prismatic_{target_state}",
        reason=f"prismatic_target_state_not_verified:{last_verdict.decision if last_verdict else 'unknown'}",
        affordance_type="push_close" if target_state == "closed" else "pull_open",
        post_verdict=last_verdict,
        details={"attempts": max_attempts, "extension_m": last_verdict.extension_m if last_verdict else None},
    )


def _measure_knob_ridge_axis_xy(
    adapter: TransportEvidenceAdapter,
    knob_xyz_m: tuple[float, float, float],
    *,
    cursor: SceneCursor | None = None,
    radius_m: float = 0.052,
    z_band_below_m: float = 0.008,
) -> np.ndarray | None:
    """Measure the 2D XY principal axis unit vector of an elevated rotary knob ridge from RGB-D."""
    rec = adapter.evaluator._resolve_record(cursor)
    if rec is None:
        return None
    kx, ky, kz = knob_xyz_m
    pts_list: list[np.ndarray] = []
    for view in rec.views.values():
        pw = view.depth_to_world()
        val = view.effective_valid_mask()
        if not val.any():
            continue
        pts = pw[val]
        r_xy = np.hypot(pts[:, 0] - kx, pts[:, 1] - ky)
        sel = (r_xy <= radius_m) & (pts[:, 2] >= kz - z_band_below_m) & (pts[:, 2] <= kz + 0.030)
        if sel.any():
            pts_list.append(pts[sel, :2])
    if not pts_list:
        return None
    xy = np.vstack(pts_list)
    if len(xy) < 12:
        return None
    # Use top-elevation ridge points if available (clearly anisotropic elongated bar)
    centered = xy - np.median(xy, axis=0)
    cov = np.cov(centered.T)
    evals, evecs = np.linalg.eigh(cov)
    if float(evals[1]) <= 1e-7 or float(evals[1]) < 1.35 * max(float(evals[0]), 1e-8):
        return None
    axis = evecs[:, 1]
    n = float(np.linalg.norm(axis))
    return axis / n if n > 1e-6 else None


def execute_rotary_knob_turn(
    host: Any,
    adapter: TransportEvidenceAdapter,
    observe_views: ViewsCallback,
    *,
    entity_id: str,
    part_hints_2d: Mapping[str, Any],
    sweep_direction_xy: tuple[float, float] = (0.0, -1.0),
    sweep_distance_m: float = 0.11,
    lever_offset_xy_m: tuple[float, float] = (-0.042, 0.0),
    z_offset_m: float = -0.005,
    arc_turn_rad: float = 1.35,
    target_turn_rad: float = 0.48,
    max_attempts: int = 2,
    retreat_xyz_m: Sequence[float] | None = None,
    cursor: SceneCursor | None = None,
) -> AffordanceActionOutcome:
    """Turn a rotary knob using Lightweight Route-B 2D->3D projection + closed-loop 3D ridge-angle verification."""
    aff = adapter.query_affordances_with_conflict_recovery(
        entity_id,
        intent="turn",
        part_hints_2d=part_hints_2d,
        cursor=cursor,
    )
    prop = next((p for p in aff.proposals if p.affordance_type == "rotate_control"), aff.best_proposal)
    if aff.decision != "ready" or prop is None:
        return AffordanceActionOutcome(
            ok=False,
            action_type="rotate_control",
            reason=f"knob_affordance_not_ready:{aff.decision}:{aff.reason}",
            post_verdict=aff,
        )

    kx, ky, kz = prop.grasp_xyz_m
    cz = kz + float(z_offset_m)
    pre_z = cz + 0.14

    base_lv = np.asarray(lever_offset_xy_m, dtype=np.float64).reshape(2)
    sd = np.asarray(sweep_direction_xy, dtype=np.float64).reshape(2)
    sd_norm = float(np.linalg.norm(sd))
    base_sd_u = sd / sd_norm if sd_norm > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)
    # Signed rotation direction from lever x sweep_dir (+1 CCW, -1 CW)
    rot_sign = 1.0 if float(base_lv[0] * base_sd_u[1] - base_lv[1] * base_sd_u[0]) >= 0.0 else -1.0

    # Measure baseline 3D ridge principal axis before actuation for closed-loop angular verification
    axis0 = _measure_knob_ridge_axis_xy(adapter, (kx, ky, kz), cursor=cursor)
    measured_turn_rad = 0.0
    cur_cursor = cursor
    arc_pts: list[tuple[float, float]] = []
    attempts_done = 0

    for attempt in range(max(1, int(max_attempts))):
        attempts_done = attempt + 1
        # Rotate lever & sweep vectors by measured rotation so follow-up pushes engage the rotated ridge tangentially
        theta = rot_sign * measured_turn_rad
        c_t, s_t = float(np.cos(theta)), float(np.sin(theta))
        rot_m = np.array([[c_t, -s_t], [s_t, c_t]], dtype=np.float64)
        lv = rot_m @ base_lv
        sd_u = rot_m @ base_sd_u

        start_pt = (
            float(kx + lv[0] - 0.045 * sd_u[0]),
            float(ky + lv[1] - 0.045 * sd_u[1]),
        )
        end_pt = (
            float(kx + lv[0] + sweep_distance_m * sd_u[0]),
            float(ky + lv[1] + sweep_distance_m * sd_u[1]),
        )
        arc_pts = [start_pt, end_pt]

        host.grip(1)
        host.move([start_pt[0], start_pt[1], pre_z], 1)
        host.move([start_pt[0], start_pt[1], cz], 1)
        if hasattr(host, "step"):
            # Sustained full-torque tangential sweep overcomes high rotary-knob damping
            sweep_steps = 30 if attempt == 0 else 20
            host.step([float(sd_u[0]), float(sd_u[1]), 0.0], 1, sweep_steps)
            cur_after = host.state()["xyz"]
            host.move([float(cur_after[0]), float(cur_after[1]), pre_z], 1)
        else:
            host.move([end_pt[0], end_pt[1], cz], 1)
            host.move([end_pt[0], end_pt[1], pre_z], 1)
        if retreat_xyz_m is not None:
            host.move(list(retreat_xyz_m), -1)

        cur_cursor = adapter.ingest_observations(
            observe_views(f"post_turn_{entity_id}_{attempt}"),
            reference_pose_xyz_m=tuple(float(v) for v in host.state()["xyz"]),
        )
        if axis0 is None or target_turn_rad <= 0.0:
            break
        axis_now = _measure_knob_ridge_axis_xy(adapter, (kx, ky, kz), cursor=cur_cursor)
        if axis_now is None:
            break
        measured_turn_rad = float(np.arccos(np.clip(abs(float(np.dot(axis0, axis_now))), 0.0, 1.0)))
        if measured_turn_rad >= target_turn_rad:
            break

    verified = axis0 is not None and measured_turn_rad >= target_turn_rad
    return AffordanceActionOutcome(
        ok=True,
        action_type="rotate_control",
        reason="rotary_knob_turn_verified" if verified else "rotary_knob_turn_executed",
        affordance_type=prop.affordance_type,
        proposal=prop,
        post_verdict=cur_cursor,
        details={
            "knob_xyz_m": [kx, ky, kz],
            "arc_waypoints_xy_m": [list(p) for p in arc_pts],
            "attempts": attempts_done,
            "measured_turn_rad": float(measured_turn_rad) if axis0 is not None else None,
            "target_turn_rad": float(target_turn_rad),
            "post_cursor_revision": cur_cursor.revision if cur_cursor is not None else None,
        },
    )


def _streaming_servo_to(
    host: Any,
    adapter: TransportEvidenceAdapter,
    observe_views: ViewsCallback,
    *,
    target_xyz: list[float],
    grip_cmd: int,
    held_entity_id: str | None = None,
    destination_entity_id: str | None = None,
    destination_offset_xy: tuple[float, float] = (0.0, 0.0),
    min_grasp_width_m: float = 0.0025,
    chunk_steps: int = 8,
    max_chunks: int = 14,
    tol_m: float = 0.014,
    max_intruder_waits: int = 5,
    tag_prefix: str = "servo",
) -> dict[str, Any]:
    """Stream motion in short closed-loop chunks with in-flight gripper watchdog & EvidenceScene tracking."""
    cur_target = np.asarray(target_xyz, dtype=np.float64).copy()
    dest_updates = 0
    intruder_pauses = 0
    step_idx = 0

    for chunk_i in range(max_chunks):
        st = host.state()
        cur_xyz = np.asarray(st["xyz"], dtype=np.float64)
        cur_w = float(st["width"])

        # 1. Proprioceptive in-flight snatch/slip watchdog (instant abort!)
        if held_entity_id is not None and grip_cmd == 1 and cur_w < min_grasp_width_m:
            return {
                "status": "snatched_or_slipped",
                "target_xyz": cur_target.tolist(),
                "dest_updates": dest_updates,
                "intruder_pauses": intruder_pauses,
                "chunks": chunk_i,
            }

        delta = cur_target - cur_xyz
        if float(np.linalg.norm(delta)) <= tol_m:
            return {
                "status": "arrived",
                "target_xyz": cur_target.tolist(),
                "dest_updates": dest_updates,
                "intruder_pauses": intruder_pauses,
                "chunks": chunk_i,
            }
        if getattr(host, "ended", False):
            return {
                "status": "ended",
                "target_xyz": cur_target.tolist(),
                "dest_updates": dest_updates,
                "intruder_pauses": intruder_pauses,
                "chunks": chunk_i,
            }

        # 2. Take one short streaming step (host.step for real/sim OSC, or interpolated move for mock hosts)
        if hasattr(host, "step"):
            host.step(delta / 0.05, grip_cmd, chunk_steps)
        else:
            dist = float(np.linalg.norm(delta))
            step_len = min(dist, 0.055)
            nxt = cur_xyz + (delta / max(dist, 1e-9)) * step_len
            host.move(nxt.tolist(), grip_cmd)
        step_idx += 1

        # 3. Fast (< 2 ms) EvidenceScene v3.4 perception check after chunk
        st_post = host.state()
        ee_post = tuple(float(v) for v in st_post["xyz"])
        w_post = float(st_post["width"])
        if held_entity_id is not None and grip_cmd == 1 and w_post < min_grasp_width_m:
            return {
                "status": "snatched_or_slipped",
                "target_xyz": cur_target.tolist(),
                "dest_updates": dest_updates,
                "intruder_pauses": intruder_pauses,
                "chunks": chunk_i + 1,
            }

        views = observe_views(f"{tag_prefix}_c{step_idx}")
        intr = adapter.detect_dynamic_intruders(views, robot_ee_xyz_m=ee_post)

        # Pause safely while a human hand/intruder is inside the active target corridor
        waits = 0
        while intr.detected and waits < max_intruder_waits:
            intruder_pauses += 1
            waits += 1
            # Hold position (or slight upward clearance) while waiting for intruder to leave
            if hasattr(host, "step"):
                host.step([0.0, 0.0, 0.0], grip_cmd, chunk_steps)
            else:
                host.move(list(ee_post), grip_cmd)
            st_w = host.state()
            if held_entity_id is not None and grip_cmd == 1 and float(st_w["width"]) < min_grasp_width_m:
                return {
                    "status": "snatched_or_slipped",
                    "target_xyz": cur_target.tolist(),
                    "dest_updates": dest_updates,
                    "intruder_pauses": intruder_pauses,
                    "chunks": chunk_i + 1,
                }
            views = observe_views(f"{tag_prefix}_wait{step_idx}_{waits}")
            intr = adapter.detect_dynamic_intruders(views, robot_ee_xyz_m=tuple(float(v) for v in st_w["xyz"]))
        if intr.detected:
            return {
                "status": "intruder_blocked",
                "target_xyz": cur_target.tolist(),
                "dest_updates": dest_updates,
                "intruder_pauses": intruder_pauses,
                "chunks": chunk_i + 1,
            }

        # 4. Live destination visual servoing: re-aim XY on the fly if destination moved mid-flight!
        # Guard against robot self-occlusion once the gripper is directly overhead (< 8cm XY).
        if (
            destination_entity_id is not None
            and adapter.tracker.get_template(destination_entity_id) is not None
            and float(np.hypot(ee_post[0] - cur_target[0], ee_post[1] - cur_target[1])) > 0.08
        ):
            d_track = adapter.track_entity_fast(
                destination_entity_id,
                views,
                robot_ee_xyz_m=ee_post,
                intruder_verdict=intr,
            )
            if (
                d_track.state == "moved"
                and d_track.position_xyz_m is not None
                and d_track.color_similarity >= 0.65
                and d_track.geometry_similarity >= 0.65
            ):
                new_tx = float(d_track.position_xyz_m[0] + destination_offset_xy[0])
                new_ty = float(d_track.position_xyz_m[1] + destination_offset_xy[1])
                if float(np.hypot(new_tx - cur_target[0], new_ty - cur_target[1])) >= 0.015:
                    cur_target[0] = new_tx
                    cur_target[1] = new_ty
                    dest_updates += 1

    return {
        "status": "timeout",
        "target_xyz": cur_target.tolist(),
        "dest_updates": dest_updates,
        "intruder_pauses": intruder_pauses,
        "chunks": max_chunks,
    }


def execute_reactive_pick_and_place(
    host: Any,
    adapter: TransportEvidenceAdapter,
    observe_views: ViewsCallback,
    *,
    entity_id: str,
    target_xyz_m: Sequence[float] | None = None,
    destination_entity_id: str | None = None,
    intent: str = "grasp",
    prior_label_or_spec_id: str | None = None,
    avoid_parts: Sequence[str] = (),
    preferred_jaw_axis: str = "y",
    pregrasp_clearance_m: float = 0.14,
    grasp_z_offset_m: float = 0.0,
    drop_height_above_target_m: float = 0.055,
    retreat_xyz_m: Sequence[float] | None = None,
    max_recoveries: int = 2,
    chunk_steps: int = 8,
    cursor: SceneCursor | None = None,
) -> AffordanceActionOutcome:
    """Disturbance-resilient pick-and-place consuming EvidenceScene v3.4 fast dynamic tracking.

    Handles:
      - In-flight object snatch/slip from moving gripper -> instant abort + wide workspace
        re-acquisition + automatic re-grasp;
      - Dynamic human hand intrusion -> safe pause until workspace clears;
      - Mid-flight destination container shift -> live XY visual servoing re-aim.
    """
    cur = cursor
    # Ensure tracker templates exist for source (and optional destination) entities
    to_reg = [eid for eid in (entity_id, destination_entity_id) if eid is not None and adapter.tracker.get_template(eid) is None]
    if to_reg:
        adapter.register_dynamic_entities(
            to_reg,
            cursor=cur,
            robot_ee_xyz_m=tuple(float(v) for v in host.state()["xyz"]),
        )

    snatch_recoveries = 0
    total_dest_updates = 0
    total_intruder_pauses = 0
    last_prop: AffordanceProposal | None = None

    for recovery_idx in range(max_recoveries + 1):
        # 1. Resolve current grasp pose (affordance proposal on attempt 0, or re-acquired 3D pose on recovery)
        if recovery_idx == 0:
            aff = adapter.query_affordances_with_conflict_recovery(
                entity_id,
                intent=intent,
                prior_label_or_spec_id=prior_label_or_spec_id,
                avoid_parts=avoid_parts,
                cursor=cur,
            )
            prop = select_compatible_proposal(aff.proposals, preferred_jaw_axis=preferred_jaw_axis)
            if aff.decision != "ready" or prop is None:
                return AffordanceActionOutcome(
                    ok=False,
                    action_type="reactive_pick_and_place",
                    reason=f"affordance_not_ready:{aff.decision}:{aff.reason}",
                    post_verdict=aff,
                )
            last_prop = prop
            gx, gy, gz_raw = prop.grasp_xyz_m
            gz = float(gz_raw + grasp_z_offset_m)
            grasp_offset_xy = prop.grasp_offset_from_center_xy_m
            min_width = 0.0015 if prop.affordance_type == "grasp_rim" else 0.0035
        else:
            # Re-acquire snatched/relocated object using EvidenceScene v3.4 fast dynamic tracker
            views_rec = observe_views(f"reacquire_{entity_id}_{recovery_idx}")
            ee_now = tuple(float(v) for v in host.state()["xyz"])
            w_now = float(host.state()["width"])
            trk = adapter.track_entity_fast(
                entity_id,
                views_rec,
                robot_ee_xyz_m=ee_now,
                gripper_width_m=w_now,
                min_grasp_width_m=min_width,
            )
            # If intruder is still blocking while dropping object back down, wait briefly
            wait_i = 0
            while trk.state == "occluded_or_interfered" and wait_i < 5:
                total_intruder_pauses += 1
                wait_i += 1
                if hasattr(host, "step"):
                    host.step([0.0, 0.0, 0.0], -1, chunk_steps)
                views_rec = observe_views(f"reacquire_wait_{entity_id}_{recovery_idx}_{wait_i}")
                trk = adapter.track_entity_fast(
                    entity_id,
                    views_rec,
                    robot_ee_xyz_m=tuple(float(v) for v in host.state()["xyz"]),
                    gripper_width_m=float(host.state()["width"]),
                    min_grasp_width_m=min_width,
                )
            if trk.position_xyz_m is None or trk.state not in ("stationary", "moved"):
                return AffordanceActionOutcome(
                    ok=False,
                    action_type="reactive_pick_and_place",
                    reason=f"reactive_reacquire_failed:{trk.state}:{trk.reason}",
                    affordance_type=last_prop.affordance_type if last_prop else None,
                    proposal=last_prop,
                    post_verdict=trk,
                    details={
                        "snatch_recoveries": snatch_recoveries,
                        "dest_updates": total_dest_updates,
                        "intruder_pauses": total_intruder_pauses,
                    },
                )
            nx_obj, ny_obj, nz_obj = trk.position_xyz_m
            gx = float(nx_obj + grasp_offset_xy[0])
            gy = float(ny_obj + grasp_offset_xy[1])
            gz = float(nz_obj - 0.015 + grasp_z_offset_m)

        # Resolve destination XY
        if target_xyz_m is not None:
            dest_xyz = (float(target_xyz_m[0]), float(target_xyz_m[1]), float(target_xyz_m[2]))
        elif destination_entity_id is not None and adapter.tracker.get_last_position(destination_entity_id) is not None:
            dest_xyz = adapter.tracker.get_last_position(destination_entity_id)  # type: ignore[assignment]
        else:
            clr = adapter.evaluator.find_free_space_in_region(
                adapter.destination_region_id,
                cursor=cur,
                min_clearance_m=0.010,
                require_post_baseline=False,
            )
            if not clr.ok or clr.point_xyz_m is None:
                return AffordanceActionOutcome(
                    ok=False,
                    action_type="reactive_pick_and_place",
                    reason=f"destination_unavailable:{clr.reason}",
                    proposal=last_prop,
                    post_verdict=clr,
                )
            dest_xyz = clr.point_xyz_m

        drop_x = float(dest_xyz[0] + grasp_offset_xy[0])
        drop_y = float(dest_xyz[1] + grasp_offset_xy[1])
        drop_z_ref = float(dest_xyz[2])
        pre_z = max(gz, drop_z_ref) + pregrasp_clearance_m

        # 2. Approach & Grasp
        host.grip(-1)
        host.move([gx, gy, pre_z], -1)
        host.move([gx, gy, gz], -1)
        closed = host.grip(1)
        if float(closed.get("width", host.state()["width"])) < min_width:
            snatch_recoveries += 1
            host.grip(-1)
            host.move([gx, gy, pre_z], -1)
            continue

        # Mark entity held in gripper for EvidenceScene v3.4 anti-snatch tracking!
        adapter.tracker.mark_in_gripper(entity_id, tuple(float(v) for v in host.state()["xyz"]))

        # 3. Streaming lift with in-flight watchdog
        lift_res = _streaming_servo_to(
            host,
            adapter,
            observe_views,
            target_xyz=[gx, gy, pre_z],
            grip_cmd=1,
            held_entity_id=entity_id,
            min_grasp_width_m=min_width,
            chunk_steps=chunk_steps,
            tag_prefix=f"lift_{recovery_idx}",
        )
        total_intruder_pauses += int(lift_res["intruder_pauses"])
        if lift_res["status"] == "snatched_or_slipped":
            snatch_recoveries += 1
            adapter.tracker.mark_released(entity_id)
            host.grip(-1)
            continue

        # 4. Streaming transport with in-flight watchdog + live destination visual servoing!
        trans_res = _streaming_servo_to(
            host,
            adapter,
            observe_views,
            target_xyz=[drop_x, drop_y, pre_z],
            grip_cmd=1,
            held_entity_id=entity_id,
            destination_entity_id=destination_entity_id,
            destination_offset_xy=grasp_offset_xy,
            min_grasp_width_m=min_width,
            chunk_steps=chunk_steps,
            tag_prefix=f"trans_{recovery_idx}",
        )
        total_dest_updates += int(trans_res["dest_updates"])
        total_intruder_pauses += int(trans_res["intruder_pauses"])
        if trans_res["status"] == "snatched_or_slipped":
            snatch_recoveries += 1
            adapter.tracker.mark_released(entity_id)
            host.grip(-1)
            continue
        if trans_res["status"] == "intruder_blocked":
            return AffordanceActionOutcome(
                ok=False,
                action_type="reactive_pick_and_place",
                reason="transport_blocked_by_persistent_intruder",
                affordance_type=last_prop.affordance_type if last_prop else None,
                proposal=last_prop,
                details={
                    "snatch_recoveries": snatch_recoveries,
                    "dest_updates": total_dest_updates,
                    "intruder_pauses": total_intruder_pauses,
                },
            )

        # Update drop XY with latest live-tracked destination position!
        drop_x, drop_y = float(trans_res["target_xyz"][0]), float(trans_res["target_xyz"][1])

        # 5. Streaming descent & release
        desc_res = _streaming_servo_to(
            host,
            adapter,
            observe_views,
            target_xyz=[drop_x, drop_y, drop_z_ref + drop_height_above_target_m],
            grip_cmd=1,
            held_entity_id=entity_id,
            destination_entity_id=destination_entity_id,
            destination_offset_xy=grasp_offset_xy,
            min_grasp_width_m=min_width,
            chunk_steps=chunk_steps,
            tag_prefix=f"desc_{recovery_idx}",
        )
        total_dest_updates += int(desc_res["dest_updates"])
        total_intruder_pauses += int(desc_res["intruder_pauses"])
        if desc_res["status"] == "snatched_or_slipped":
            snatch_recoveries += 1
            adapter.tracker.mark_released(entity_id)
            host.grip(-1)
            continue

        drop_x, drop_y = float(desc_res["target_xyz"][0]), float(desc_res["target_xyz"][1])
        adapter.tracker.mark_released(entity_id)
        host.grip(-1)
        host.move([drop_x, drop_y, pre_z + 0.06], -1)
        if retreat_xyz_m is not None:
            host.move(list(retreat_xyz_m), -1)

        r_post = adapter.ingest_observations(
            observe_views(f"post_reactive_place_{entity_id}"),
            reference_pose_xyz_m=tuple(float(v) for v in host.state()["xyz"]),
        )
        return AffordanceActionOutcome(
            ok=True,
            action_type="reactive_pick_and_place",
            reason="reactive_pick_and_place_completed",
            affordance_type=last_prop.affordance_type if last_prop else None,
            proposal=last_prop,
            post_verdict=r_post,
            details={
                "final_drop_xyz_m": [drop_x, drop_y, drop_z_ref + drop_height_above_target_m],
                "snatch_recoveries": snatch_recoveries,
                "dest_updates": total_dest_updates,
                "intruder_pauses": total_intruder_pauses,
                "post_cursor_revision": r_post.revision,
            },
        )

    return AffordanceActionOutcome(
        ok=False,
        action_type="reactive_pick_and_place",
        reason="reactive_max_recoveries_exceeded",
        affordance_type=last_prop.affordance_type if last_prop else None,
        proposal=last_prop,
        details={
            "snatch_recoveries": snatch_recoveries,
            "dest_updates": total_dest_updates,
            "intruder_pauses": total_intruder_pauses,
        },
    )


__all__ = [
    "AffordanceActionOutcome",
    "execute_affordance_pick_and_place",
    "execute_prismatic_push_or_pull",
    "execute_reactive_pick_and_place",
    "execute_rotary_knob_turn",
    "select_compatible_proposal",
]
