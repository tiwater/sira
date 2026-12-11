"""Embodiment- and category-agnostic 3D stereo triangulation, SE(2) rigid-body grasp/place
kinematics, and 2D corridor gathering geometry (`ADR 0007`).

Pure Python 3.10 stdlib (zero third-party imports; verified by `make check-stdlib`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from .world_model_contract import VALID_EVIDENCE_SOURCES


MANIPULATION_CONTRACT_VERSION = "sira.manipulation_geometry.v1"


def wrap_angle_rad(angle_rad: float) -> float:
    """Wrap an angle in radians into `[-pi, pi)`."""
    val = float(angle_rad)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite angle_rad: {angle_rad!r}")
    return (val + math.pi) % (2.0 * math.pi) - math.pi


def triangulate_two_rays_3d(
    origin_a: Sequence[float],
    dir_a: Sequence[float],
    origin_b: Sequence[float],
    dir_b: Sequence[float],
    *,
    max_skew_m: float = 0.035,
    min_parallax_rad: float = 0.06,
    min_depth_m: float = 0.04,
    max_depth_m: float = 3.00,
) -> dict[str, Any]:
    """Midpoint of closest approach between two calibrated 3D camera rays.

    Never fabricates 3D coordinates: returns `valid=False` when rays are nearly
    parallel (`angle < min_parallax_rad`), behind either camera (`depth < min_depth_m`),
    or fail epipolar consistency (`skew_distance_m > max_skew_m`).
    """
    if len(origin_a) != 3 or len(dir_a) != 3 or len(origin_b) != 3 or len(dir_b) != 3:
        raise ValueError("Ray origins and directions must be 3-vectors")
    oa = [float(v) for v in origin_a]
    da = [float(v) for v in dir_a]
    ob = [float(v) for v in origin_b]
    db = [float(v) for v in dir_b]
    if not all(math.isfinite(v) for v in (*oa, *da, *ob, *db)):
        return {"valid": False, "reason": "non_finite_ray"}

    na = math.sqrt(da[0] * da[0] + da[1] * da[1] + da[2] * da[2])
    nb = math.sqrt(db[0] * db[0] + db[1] * db[1] + db[2] * db[2])
    if na <= 1e-9 or nb <= 1e-9:
        return {"valid": False, "reason": "zero_direction_ray"}
    ua = [da[0] / na, da[1] / na, da[2] / na]
    ub = [db[0] / nb, db[1] / nb, db[2] / nb]

    dot_ab = max(-1.0, min(1.0, ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2]))
    parallax_rad = math.acos(abs(dot_ab))
    denom = 1.0 - dot_ab * dot_ab
    if parallax_rad < float(min_parallax_rad) or denom <= 1e-7:
        return {
            "valid": False,
            "reason": "insufficient_parallax",
            "parallax_rad": round(parallax_rad, 5),
        }

    w0 = [oa[0] - ob[0], oa[1] - ob[1], oa[2] - ob[2]]
    b_val = ua[0] * w0[0] + ua[1] * w0[1] + ua[2] * w0[2]
    c_val = ub[0] * w0[0] + ub[1] * w0[1] + ub[2] * w0[2]

    lam_a = (dot_ab * c_val - b_val) / denom
    lam_b = (c_val - dot_ab * b_val) / denom
    if not (float(min_depth_m) <= lam_a <= float(max_depth_m) and float(min_depth_m) <= lam_b <= float(max_depth_m)):
        return {
            "valid": False,
            "reason": "ray_depth_out_of_range",
            "depth_a_m": round(lam_a, 4),
            "depth_b_m": round(lam_b, 4),
        }

    pa = [oa[i] + lam_a * ua[i] for i in range(3)]
    pb = [ob[i] + lam_b * ub[i] for i in range(3)]
    skew = math.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3)))
    if skew > float(max_skew_m):
        return {
            "valid": False,
            "reason": "epipolar_skew_exceeded",
            "skew_distance_m": round(skew, 5),
            "parallax_rad": round(parallax_rad, 5),
        }

    mid = [0.5 * (pa[i] + pb[i]) for i in range(3)]
    return {
        "valid": True,
        "xyz_m": [round(v, 5) for v in mid],
        "skew_distance_m": round(skew, 5),
        "parallax_rad": round(parallax_rad, 5),
        "depth_a_m": round(lam_a, 4),
        "depth_b_m": round(lam_b, 4),
    }


def compute_se2_rigid_placement(
    *,
    target_center_xy_m: Sequence[float],
    target_heading_rad: float,
    pick_point_xy_m: Sequence[float] | None = None,
    pick_center_xy_m: Sequence[float] | None = None,
    pick_heading_rad: float,
    pick_jaw_yaw_rad: float,
) -> dict[str, Any]:
    """Exact 2D SE(2) rigid-body fingertip goal for placing a centered or off-center grasped object (sira-cbh).

    - Centered grasp (`pick_point_xy_m=None` and `pick_center_xy_m=None`):
      lever arm is `[0.0, 0.0]` (`lever_arm_applied=False`), `drop_fingertip_xy_m = target_center_xy_m`,
      and `drop_jaw_yaw_rad = wrap(pick_jaw_yaw_rad + wrap(target_heading_rad - pick_heading_rad))`.
    - Off-center grasp (both `pick_point_xy_m` and `pick_center_xy_m` supplied):
      rotates `v = pick_point - pick_center` by `R(delta)` so the object's center lands on `target_center_xy_m`.
    - Partial lever-arm specification (only one of `pick_point_xy_m` / `pick_center_xy_m` supplied) fails closed.
    """
    if len(target_center_xy_m) != 2:
        raise ValueError("target_center_xy_m must be a 2-vector")
    if (pick_point_xy_m is None) != (pick_center_xy_m is None):
        raise ValueError("Provide both pick_point_xy_m and pick_center_xy_m for off-center grasp, or omit both for centered grasp")

    tcx, tcy = float(target_center_xy_m[0]), float(target_center_xy_m[1])
    th_goal = float(target_heading_rad)
    th_pick = float(pick_heading_rad)
    jaw_pick = float(pick_jaw_yaw_rad)

    if pick_point_xy_m is not None and pick_center_xy_m is not None:
        if len(pick_point_xy_m) != 2 or len(pick_center_xy_m) != 2:
            raise ValueError("pick_point_xy_m and pick_center_xy_m must be 2-vectors")
        px, py = float(pick_point_xy_m[0]), float(pick_point_xy_m[1])
        pcx, pcy = float(pick_center_xy_m[0]), float(pick_center_xy_m[1])
        lever_applied = True
    else:
        px, py, pcx, pcy = 0.0, 0.0, 0.0, 0.0
        lever_applied = False

    if not all(math.isfinite(v) for v in (tcx, tcy, px, py, pcx, pcy, th_goal, th_pick, jaw_pick)):
        raise ValueError("All SE(2) rigid placement inputs must be finite")

    delta = wrap_angle_rad(th_goal - th_pick)
    vx, vy = px - pcx, py - pcy
    c, s = math.cos(delta), math.sin(delta)
    rx = c * vx - s * vy
    ry = s * vx + c * vy
    drop_x = tcx + rx
    drop_y = tcy + ry
    drop_jaw = wrap_angle_rad(jaw_pick + delta)
    return {
        "drop_fingertip_xy_m": [round(drop_x, 5), round(drop_y, 5)],
        "drop_jaw_yaw_rad": round(drop_jaw, 5),
        "heading_delta_rad": round(delta, 5),
        "rotated_lever_arm_xy_m": [round(rx, 5), round(ry, 5)],
        "lever_arm_applied": lever_applied,
    }


def resolve_se2_placement_target(
    *,
    target_center_xy_m: Sequence[float],
    pick_jaw_yaw_rad: float | None = None,
    target_heading_rad: float | None = None,
    pick_heading_rad: float | None = None,
    pick_point_xy_m: Sequence[float] | None = None,
    pick_center_xy_m: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Unified SE(2) placement target resolver for headed centered, headed off-center, and unheaded grasps (sira-cbh).

    Ensures robot hosts NEVER silently drop `target_heading_rad` when lever-arm points are omitted,
    while rejecting partial/inconsistent argument combinations fail-closed.
    """
    if len(target_center_xy_m) != 2:
        raise ValueError("target_center_xy_m must be a 2-vector")
    if (pick_point_xy_m is None) != (pick_center_xy_m is None):
        raise ValueError("Provide both pick_point_xy_m and pick_center_xy_m, or omit both")

    if target_heading_rad is not None:
        if pick_heading_rad is None or pick_jaw_yaw_rad is None:
            raise ValueError("target_heading_rad requires both pick_heading_rad and pick_jaw_yaw_rad")
        out = compute_se2_rigid_placement(
            target_center_xy_m=target_center_xy_m,
            target_heading_rad=float(target_heading_rad),
            pick_point_xy_m=pick_point_xy_m,
            pick_center_xy_m=pick_center_xy_m,
            pick_heading_rad=float(pick_heading_rad),
            pick_jaw_yaw_rad=float(pick_jaw_yaw_rad),
        )
        out["mode"] = "headed_off_center" if out["lever_arm_applied"] else "headed_centered"
        return out

    tcx, tcy = float(target_center_xy_m[0]), float(target_center_xy_m[1])
    if not (math.isfinite(tcx) and math.isfinite(tcy)):
        raise ValueError("target_center_xy_m must be finite")
    jaw_out: float | None = None
    if pick_jaw_yaw_rad is not None:
        jv = float(pick_jaw_yaw_rad)
        if not math.isfinite(jv):
            raise ValueError("pick_jaw_yaw_rad must be finite")
        jaw_out = round(wrap_angle_rad(jv), 5)

    if pick_point_xy_m is not None and pick_center_xy_m is not None:
        if len(pick_point_xy_m) != 2 or len(pick_center_xy_m) != 2:
            raise ValueError("pick_point_xy_m and pick_center_xy_m must be 2-vectors")
        px, py = float(pick_point_xy_m[0]), float(pick_point_xy_m[1])
        pcx, pcy = float(pick_center_xy_m[0]), float(pick_center_xy_m[1])
        if not all(math.isfinite(v) for v in (px, py, pcx, pcy)):
            raise ValueError("pick_point_xy_m and pick_center_xy_m must be finite")
        vx, vy = px - pcx, py - pcy
        return {
            "drop_fingertip_xy_m": [round(tcx + vx, 5), round(tcy + vy, 5)],
            "drop_jaw_yaw_rad": jaw_out,
            "heading_delta_rad": 0.0,
            "rotated_lever_arm_xy_m": [round(vx, 5), round(vy, 5)],
            "lever_arm_applied": True,
            "mode": "unheaded_off_center",
        }

    return {
        "drop_fingertip_xy_m": [round(tcx, 5), round(tcy, 5)],
        "drop_jaw_yaw_rad": jaw_out,
        "heading_delta_rad": 0.0,
        "rotated_lever_arm_xy_m": [0.0, 0.0],
        "lever_arm_applied": False,
        "mode": "unheaded_centered",
    }


def plan_linear_push_strokes(
    points_xy_m: Sequence[Sequence[float]],
    target_xy_m: Sequence[float],
    *,
    tool_width_m: float = 0.080,
    approach_backoff_m: float = 0.060,
    follow_through_m: float = 0.020,
    max_strokes: int = 6,
) -> dict[str, Any]:
    """Category-agnostic 2D corridor cover for linear surface-gathering strokes toward `target_xy_m`.

    Orders remaining points farthest-first along rays into `target_xy_m` so a single pass
    sweeps collinear/nearby items within `0.38 * tool_width_m` lateral corridor together.
    """
    if len(target_xy_m) != 2:
        raise ValueError("target_xy_m must be [x, y]")
    tx, ty = float(target_xy_m[0]), float(target_xy_m[1])
    if not (math.isfinite(tx) and math.isfinite(ty)):
        raise ValueError("target_xy_m must be finite")

    pts: list[tuple[float, float]] = []
    for raw in points_xy_m:
        if len(raw) >= 2 and math.isfinite(float(raw[0])) and math.isfinite(float(raw[1])):
            pts.append((float(raw[0]), float(raw[1])))

    corridor_half_w = max(0.012, 0.38 * float(tool_width_m))
    backoff = max(0.020, float(approach_backoff_m))
    follow = float(follow_through_m)
    uncovered = list(range(len(pts)))
    strokes: list[dict[str, Any]] = []

    while uncovered and len(strokes) < max(1, int(max_strokes)):
        # Pick farthest uncovered point from target
        lead_idx = max(uncovered, key=lambda idx: math.hypot(pts[idx][0] - tx, pts[idx][1] - ty))
        lx, ly = pts[lead_idx]
        dx, dy = tx - lx, ty - ly
        dist_lead = math.hypot(dx, dy)
        if dist_lead <= 1e-4:
            uncovered.remove(lead_idx)
            continue
        ux, uy = dx / dist_lead, dy / dist_lead
        nx, ny = -uy, ux

        captured: list[int] = []
        lat_offsets: list[float] = []
        for idx in uncovered:
            px, py = pts[idx]
            rel_x, rel_y = px - lx, py - ly
            along = rel_x * ux + rel_y * uy
            lat = rel_x * nx + rel_y * ny
            if -0.025 <= along <= dist_lead + 0.030 and abs(lat) <= corridor_half_w:
                captured.append(idx)
                lat_offsets.append(lat)
        if not captured:
            captured = [lead_idx]
            lat_offsets = [0.0]

        # Shift corridor centerline slightly toward mean lateral offset while keeping lead_idx inside
        mean_lat = sum(lat_offsets) / len(lat_offsets)
        shift_lat = max(-0.4 * corridor_half_w, min(0.4 * corridor_half_w, mean_lat))
        start_x = lx + shift_lat * nx - backoff * ux
        start_y = ly + shift_lat * ny - backoff * uy
        end_x = tx + follow * ux
        end_y = ty + follow * uy
        push_yaw = math.atan2(uy, ux)
        # Perpendicular jaw yaw so a wide tool face pushed along (ux, uy) has its width across (-uy, ux)
        perp_jaw_yaw = wrap_angle_rad(push_yaw + 0.5 * math.pi)

        strokes.append(
            {
                "start_xy_m": [round(start_x, 4), round(start_y, 4)],
                "end_xy_m": [round(end_x, 4), round(end_y, 4)],
                "push_dir_unit": [round(ux, 4), round(uy, 4)],
                "push_heading_rad": round(push_yaw, 4),
                "perpendicular_jaw_yaw_rad": round(perp_jaw_yaw, 4),
                "stroke_length_m": round(math.hypot(end_x - start_x, end_y - start_y), 4),
                "captured_count": len(captured),
            }
        )
        uncovered = [i for i in uncovered if i not in set(captured)]

    return {
        "contract_version": MANIPULATION_CONTRACT_VERSION,
        "status": "ok",
        "authoritative_completion": False,
        "input_points_count": len(pts),
        "strokes_count": len(strokes),
        "strokes": strokes,
    }


@dataclass(frozen=True)
class AntipodalGraspCandidate:
    """Validated medial-axis antipodal pinch pose attached to a segmented contour."""

    xy_m: tuple[float, float]
    width_m: float
    in_jaw_yaw_rad: float
    along_fraction: float
    taper_slope: float
    quality_score: float
    reachable_arms: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.xy_m) != 2 or not all(math.isfinite(v) for v in self.xy_m):
            raise ValueError(f"Invalid grasp xy_m: {self.xy_m!r}")
        if not math.isfinite(self.width_m) or self.width_m <= 0.0:
            raise ValueError(f"Invalid grasp width_m: {self.width_m!r}")
        if not math.isfinite(self.in_jaw_yaw_rad):
            raise ValueError(f"Invalid in_jaw_yaw_rad: {self.in_jaw_yaw_rad!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "xy_m": [round(float(self.xy_m[0]), 4), round(float(self.xy_m[1]), 4)],
            "width_m": round(float(self.width_m), 4),
            "in_jaw_yaw_rad": round(wrap_angle_rad(self.in_jaw_yaw_rad), 4),
            "along_fraction": round(float(self.along_fraction), 3),
            "taper_slope": round(float(self.taper_slope), 4),
            "quality_score": round(float(self.quality_score), 4),
            "reachable_arms": list(self.reachable_arms),
        }


@dataclass(frozen=True)
class Receptacle3DCalibration:
    """Parallax-corrected interior floor & rim clearance geometry for an open-top receptacle."""

    interior_center_xy_m: tuple[float, float]
    interior_bbox_xy_m: tuple[float, float, float, float]
    floor_z_m: float
    estimated_rim_z_m: float
    safe_release_z_m: float
    safe_transit_z_m: float
    reachable_arms: tuple[str, ...]
    evidence_source: str = "simulator"
    calibration_method: str = "interior_cavity_and_wall_ray"

    def __post_init__(self) -> None:
        if self.evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source: {self.evidence_source!r}")
        x0, y0, x1, y1 = self.interior_bbox_xy_m
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"Invalid interior_bbox_xy_m: {self.interior_bbox_xy_m!r}")
        if not (self.floor_z_m <= self.estimated_rim_z_m <= self.safe_release_z_m):
            raise ValueError("Expected floor_z_m <= estimated_rim_z_m <= safe_release_z_m")

    def to_dict(self) -> dict[str, Any]:
        x0, y0, x1, y1 = self.interior_bbox_xy_m
        return {
            "contract_version": MANIPULATION_CONTRACT_VERSION,
            "status": "ok",
            "authoritative_completion": False,
            "evidence_source": self.evidence_source,
            "calibration_method": self.calibration_method,
            "interior_center_xy_m": [round(float(self.interior_center_xy_m[0]), 4), round(float(self.interior_center_xy_m[1]), 4)],
            "interior_bbox_xy_m": [round(float(x0), 4), round(float(y0), 4), round(float(x1), 4), round(float(y1), 4)],
            "interior_extents_m": [round(float(x1 - x0), 4), round(float(y1 - y0), 4)],
            "floor_z_m": round(float(self.floor_z_m), 4),
            "estimated_rim_z_m": round(float(self.estimated_rim_z_m), 4),
            "wall_height_m": round(float(self.estimated_rim_z_m - self.floor_z_m), 4),
            "safe_release_z_m": round(float(self.safe_release_z_m), 4),
            "safe_transit_z_m": round(float(self.safe_transit_z_m), 4),
            "reachable_arms": list(self.reachable_arms),
        }
