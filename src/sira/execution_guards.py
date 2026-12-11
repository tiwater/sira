"""Pure-stdlib execution governance guards for SIRA robot hosts and online controllers.

Consolidates reusable, task-neutral governance guards so benchmark adapters and
robot hosts stay thin and share identical fail-closed safety semantics:
  1. Receptacle-wall exclusion for recovery offsets (`filter_recovery_candidates_excluding_receptacles`).
  2. Ambiguous orientation/semantic visual ROI auto-attachment (`build_ambiguous_visual_roi_attachment`).
  3. Host-workspace-bounded completeness done-gate (`WorkspaceBounds2D`, `assess_workspace_completeness_gate`).
  4. Flat-receptacle interior vs rim-perched classifier (`classify_flat_receptacle_interior`).

Design invariants (AGENTS.md):
  - Pure Python stdlib only (`make check-stdlib` / `make check-arch` compliant).
  - Zero hardcoded robot models, camera names, or benchmark/task IDs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence


def _extract_rect_xy(rec: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    """Extract `(x_min, x_max, y_min, y_max)` from standard EvidenceScene/SIRA receptacle dicts."""
    b = rec.get("bounds_xy_m")
    if isinstance(b, Sequence) and not isinstance(b, (str, bytes)) and len(b) >= 4:
        x0, x1, y0, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        return (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
    center = rec.get("center_world_xyz_m") or rec.get("center_xy_m")
    half = rec.get("half_extents_xy_m")
    if (
        isinstance(center, Sequence)
        and isinstance(half, Sequence)
        and len(center) >= 2
        and len(half) >= 2
    ):
        cx, cy = float(center[0]), float(center[1])
        hx, hy = abs(float(half[0])), abs(float(half[1]))
        return (cx - hx, cx + hx, cy - hy, cy + hy)
    return None


def _point_in_receptacle_wall_or_footprint(
    pt_xyz: Sequence[float],
    rec: Mapping[str, Any],
    *,
    wall_margin_m: float,
    allow_interior: bool,
) -> tuple[bool, str]:
    rect = _extract_rect_xy(rec)
    if rect is None:
        return False, ""
    x, y = float(pt_xyz[0]), float(pt_xyz[1])
    x0, x1, y0, y1 = rect
    m = max(0.0, float(wall_margin_m))
    in_outer = (x0 - m) <= x <= (x1 + m) and (y0 - m) <= y <= (y1 + m)
    if not in_outer:
        return False, ""

    # Optional vertical check: ignore points far above receptacle rim if rim_z_m is declared.
    if len(pt_xyz) >= 3 and rec.get("rim_z_m") is not None:
        rim_z = float(rec["rim_z_m"])
        if float(pt_xyz[2]) > rim_z + max(0.06, m):
            return False, ""

    rid = str(rec.get("region_id") or rec.get("receptacle_id") or "receptacle")
    if not allow_interior:
        return True, f"receptacle_footprint_exclusion:{rid}"

    wall_t = max(float(rec.get("wall_thickness_m") or rec.get("wall_peel_m") or 0.015), 0.005)
    pad_in = wall_t + m
    in_safe_interior = (x0 + pad_in) < x < (x1 - pad_in) and (y0 + pad_in) < y < (y1 - pad_in)
    if in_safe_interior:
        return False, ""
    return True, f"receptacle_wall_exclusion:{rid}"


def filter_recovery_candidates_excluding_receptacles(
    candidates_xyz_m: Sequence[Sequence[float]],
    receptacles: Sequence[Mapping[str, Any]],
    *,
    wall_margin_m: float = 0.025,
    target_inside_region_id: str | None = None,
) -> dict[str, Any]:
    """Filter recovery grasp/probe candidate points against registered receptacle walls/footprints.

    - For any non-target registered receptacle (`region_id != target_inside_region_id`),
      excludes the entire padded footprint (`x0-m..x1+m, y0-m..y1+m`) so recovery retries
      never drift onto a neighboring container wall or rim.
    - For `target_inside_region_id`, allows points strictly inside the peeled interior
      cavity while still rejecting the wall/rim band (`wall_thickness_m + wall_margin_m`).
    """
    accepted: list[list[float]] = []
    rejected: list[dict[str, Any]] = []
    target_rid = None if target_inside_region_id is None else str(target_inside_region_id)

    for raw_pt in candidates_xyz_m:
        if len(raw_pt) < 2:
            continue
        pt = [float(v) for v in raw_pt]
        hit_reason = ""
        for rec in receptacles:
            rid = str(rec.get("region_id") or rec.get("receptacle_id") or "")
            allow_int = (target_rid is not None and rid == target_rid) or bool(rec.get("allow_interior_recovery", False))
            hit, reason = _point_in_receptacle_wall_or_footprint(
                pt,
                rec,
                wall_margin_m=float(wall_margin_m),
                allow_interior=allow_int,
            )
            if hit:
                hit_reason = reason
                break
        if hit_reason:
            rejected.append({"point_xyz_m": [round(v, 4) for v in pt], "reason": hit_reason})
        else:
            accepted.append(pt)

    return {
        "accepted": accepted,
        "rejected": rejected,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "best_candidate_xyz_m": accepted[0] if accepted else None,
        "all_rejected": len(accepted) == 0 and len(rejected) > 0,
    }


def build_ambiguous_visual_roi_attachment(
    query_result: Mapping[str, Any],
    *,
    image_width_px: int,
    image_height_px: int,
    camera_id: str | None = None,
    min_confidence: float = 0.25,
    min_vote_margin: float = 0.18,
    crop_pad_px: int = 36,
    min_crop_size_px: int = 96,
    marker_keys: Sequence[tuple[str, str]] = (
        ("endpoint_a_px", "A"),
        ("endpoint_b_px", "B"),
        ("front_end_px", "F"),
        ("back_end_px", "B"),
        ("center_px", "C"),
    ),
) -> dict[str, Any]:
    """Build deterministic annotated ROI crop metadata whenever orientation/semantic estimation is ambiguous.

    Enables hosts and `OnlineEpisodeController` to automatically attach a zoomed,
    annotated visual comparison crop on the exact same turn rather than letting the
    policy gamble on an ambiguous orientation or entity hypothesis.
    """
    amb_flag = bool(query_result.get("ambiguous", False))
    conf_raw = query_result.get("confidence")
    conf = None if conf_raw is None else float(conf_raw)
    vote_raw = query_result.get("vote_margin")
    if vote_raw is None:
        vote_raw = query_result.get("vote")
    vote = None if vote_raw is None else float(vote_raw)

    reasons: list[str] = []
    if amb_flag:
        reasons.append("explicit_ambiguous_flag")
    if conf is not None and conf < float(min_confidence):
        reasons.append(f"low_confidence:{conf:.3f}<{float(min_confidence):.3f}")
    if vote is not None and abs(vote) < float(min_vote_margin):
        reasons.append(f"narrow_vote_margin:{abs(vote):.3f}<{float(min_vote_margin):.3f}")

    if not reasons:
        return {
            "required": False,
            "attach_visual_roi": False,
            "reason": "unambiguous",
            "camera_id": str(camera_id or query_result.get("camera_id") or ""),
            "crop_bbox_xyxy": None,
            "annotations": [],
            "prompt_directive": "",
        }

    w = max(1, int(image_width_px))
    h = max(1, int(image_height_px))
    pts: list[tuple[float, float]] = []
    annotations: list[dict[str, Any]] = []
    for key, label in marker_keys:
        val = query_result.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) >= 2:
            px, py = float(val[0]), float(val[1])
            if math.isfinite(px) and math.isfinite(py):
                pts.append((px, py))
                annotations.append({"label": label, "px": [round(px, 1), round(py, 1)], "source_key": key})

    raw_bb = query_result.get("bbox_xyxy") or query_result.get("roi_bbox_xyxy")
    if isinstance(raw_bb, Sequence) and not isinstance(raw_bb, (str, bytes)) and len(raw_bb) >= 4:
        x0, y0, x1, y1 = float(raw_bb[0]), float(raw_bb[1]), float(raw_bb[2]), float(raw_bb[3])
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
    elif pts:
        x0 = min(p[0] for p in pts)
        x1 = max(p[0] for p in pts)
        y0 = min(p[1] for p in pts)
        y1 = max(p[1] for p in pts)
    else:
        x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)

    pad = max(0, int(crop_pad_px))
    x0 -= pad
    y0 -= pad
    x1 += pad
    y1 += pad

    min_sz = max(16, int(min_crop_size_px))
    if (x1 - x0) < min_sz:
        cx = 0.5 * (x0 + x1)
        x0, x1 = cx - 0.5 * min_sz, cx + 0.5 * min_sz
    if (y1 - y0) < min_sz:
        cy = 0.5 * (y0 + y1)
        y0, y1 = cy - 0.5 * min_sz, cy + 0.5 * min_sz

    ix0 = max(0, min(w - 1, int(math.floor(x0))))
    iy0 = max(0, min(h - 1, int(math.floor(y0))))
    ix1 = max(ix0 + 1, min(w, int(math.ceil(x1))))
    iy1 = max(iy0 + 1, min(h, int(math.ceil(y1))))

    cam = str(camera_id or query_result.get("camera_id") or "")
    unique_labels = list(dict.fromkeys(str(a["label"]) for a in annotations if a.get("label")))
    marker_phrase = f"comparing {' vs '.join(unique_labels)} markers " if len(unique_labels) >= 2 else "markers "
    directive = (
        "Visual/orientation estimate is ambiguous; inspect the attached zoomed ROI "
        f"{marker_phrase}before committing to an execution pose."
    )
    return {
        "required": True,
        "attach_visual_roi": True,
        "reason": "; ".join(reasons),
        "camera_id": cam,
        "crop_bbox_xyxy": [ix0, iy0, ix1, iy1],
        "annotations": annotations,
        "prompt_directive": directive,
    }


@dataclass(frozen=True)
class WorkspaceBounds2D:
    """Host-declared reachable workspace envelope for completeness filtering."""

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    z_min_m: float | None = None
    z_max_m: float | None = None
    excluded_zones_xy_m: tuple[tuple[float, float, float, float], ...] = ()
    excluded_pixel_bands_norm: tuple[tuple[float, float, float, float], ...] = ()  # (u0, v0, u1, v1) in [0,1]

    def contains_world(self, xyz_m: Sequence[float]) -> bool:
        if len(xyz_m) < 2:
            return False
        x, y = float(xyz_m[0]), float(xyz_m[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        if not (float(self.x_min_m) <= x <= float(self.x_max_m) and float(self.y_min_m) <= y <= float(self.y_max_m)):
            return False
        if len(xyz_m) >= 3:
            z = float(xyz_m[2])
            if not math.isfinite(z):
                return False
            if self.z_min_m is not None and z < float(self.z_min_m):
                return False
            if self.z_max_m is not None and z > float(self.z_max_m):
                return False
        for zx0, zx1, zy0, zy1 in self.excluded_zones_xy_m:
            if min(zx0, zx1) <= x <= max(zx0, zx1) and min(zy0, zy1) <= y <= max(zy0, zy1):
                return False
        return True

    def is_pixel_excluded(self, pixel_uv: Sequence[float] | None, image_size_wh: tuple[int, int] | None) -> bool:
        if pixel_uv is None or image_size_wh is None or len(pixel_uv) < 2:
            return False
        w, h = max(1, int(image_size_wh[0])), max(1, int(image_size_wh[1]))
        un = float(pixel_uv[0]) / float(w)
        vn = float(pixel_uv[1]) / float(h)
        for u0, v0, u1, v1 in self.excluded_pixel_bands_norm:
            if min(u0, u1) <= un <= max(u0, u1) and min(v0, v1) <= vn <= max(v0, v1):
                return True
        return False


def assess_workspace_completeness_gate(
    observed_items: Sequence[Mapping[str, Any]],
    workspace: WorkspaceBounds2D,
    *,
    completed_zones: Sequence[Mapping[str, Any]] = (),
    ignored_entity_ids: Sequence[str] = (),
    image_size_wh: tuple[int, int] | None = None,
    zone_margin_m: float = 0.02,
) -> dict[str, Any]:
    """Evaluate host-workspace-bounded completeness before permitting `done=True`.

    Filters out:
      - Out-of-workspace background fixtures (camera mounts, robot base, back walls)
        outside `WorkspaceBounds2D` or inside `excluded_pixel_bands_norm`.
      - Entities already residing inside `completed_zones` (e.g. target receptacles)
        or explicitly listed in `ignored_entity_ids`.

    Returns `{allow_done, remaining_items, ignored_out_of_workspace_count,
    in_completed_zone_count, gate_note}` — directly usable inside
    `OnlineEpisodeController`'s `custom_gate`.
    """
    ignored_ids = {str(e) for e in ignored_entity_ids}
    remaining: list[dict[str, Any]] = []
    out_of_workspace = 0
    in_completed = 0

    for item in observed_items:
        eid = str(item.get("entity_id") or item.get("contact_id") or item.get("id") or "")
        if eid and eid in ignored_ids:
            continue
        pix = item.get("pixel_uv") or item.get("centroid_px")
        if workspace.is_pixel_excluded(pix, image_size_wh):
            out_of_workspace += 1
            continue
        pos = (
            item.get("world_xyz_m")
            or item.get("center_xyz_m")
            or item.get("contact_xyz_m")
            or item.get("table_xy_m")
        )
        if not isinstance(pos, Sequence) or isinstance(pos, (str, bytes)) or len(pos) < 2:
            continue
        if not workspace.contains_world(pos):
            out_of_workspace += 1
            continue

        # Check if already inside any declared completed/destination zone.
        settled_in_zone = False
        for zone in completed_zones:
            rect = _extract_rect_xy(zone)
            if rect is None:
                continue
            x0, x1, y0, y1 = rect
            m = max(0.0, float(zone_margin_m))
            if (x0 - m) <= float(pos[0]) <= (x1 + m) and (y0 - m) <= float(pos[1]) <= (y1 + m):
                settled_in_zone = True
                break
        if settled_in_zone:
            in_completed += 1
            continue

        remaining.append(
            {
                "entity_id": eid or f"item_{len(remaining)}",
                "pos_m": [round(float(v), 4) for v in pos],
            }
        )

    allow_done = len(remaining) == 0
    gate_note = (
        None
        if allow_done
        else f"workspace_incomplete: {len(remaining)} unhandled item(s) remain inside reachable workspace"
    )
    return {
        "allow_done": allow_done,
        "remaining_count": len(remaining),
        "remaining_items": remaining,
        "ignored_out_of_workspace_count": out_of_workspace,
        "in_completed_zone_count": in_completed,
        "gate_note": gate_note,
    }


def classify_flat_receptacle_interior(
    point_xy_m: Sequence[float],
    bounds_xy_m: Sequence[float],
    *,
    interior_margin_m: float = 0.010,
) -> dict[str, Any]:
    """Classify whether a point rests strictly inside a flat receptacle's interior margin."""
    x, y = float(point_xy_m[0]), float(point_xy_m[1])
    x0, x1 = min(float(bounds_xy_m[0]), float(bounds_xy_m[1])), max(float(bounds_xy_m[0]), float(bounds_xy_m[1]))
    y0, y1 = min(float(bounds_xy_m[2]), float(bounds_xy_m[3])), max(float(bounds_xy_m[2]), float(bounds_xy_m[3]))
    dx = min(x - x0, x1 - x)
    dy = min(y - y0, y1 - y)
    edge_margin = min(dx, dy)
    inside_outer = edge_margin >= 0.0
    inside_interior = edge_margin >= float(interior_margin_m)
    if inside_interior:
        cls = "interior"
    elif inside_outer:
        cls = "rim_perched"
    else:
        cls = "outside"
    return {
        "inside_outer": inside_outer,
        "inside_interior": inside_interior,
        "edge_margin_m": round(float(edge_margin), 5),
        "interior_margin_m": round(float(interior_margin_m), 5),
        "classification": cls,
    }


def _point_to_segment_distance_3d(
    pt: Sequence[float],
    p0: Sequence[float],
    p1: Sequence[float],
) -> float:
    px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
    ax, ay, az = float(p0[0]), float(p0[1]), float(p0[2])
    bx, by, bz = float(p1[0]), float(p1[1]), float(p1[2])
    abx, aby, abz = bx - ax, by - ay, bz - az
    apx, apy, apz = px - ax, py - ay, pz - az
    ab2 = abx * abx + aby * aby + abz * abz
    t = 0.0 if ab2 <= 1e-12 else max(0.0, min(1.0, (apx * abx + apy * aby + apz * abz) / ab2))
    cx, cy, cz = ax + t * abx, ay + t * aby, az + t * abz
    return math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)


def _point_to_aabb_distance_3d(
    pt: Sequence[float],
    center: Sequence[float],
    half_extents: Sequence[float],
) -> float:
    dx = max(0.0, abs(float(pt[0]) - float(center[0])) - abs(float(half_extents[0])))
    dy = max(0.0, abs(float(pt[1]) - float(center[1])) - abs(float(half_extents[1])))
    dz = max(0.0, abs(float(pt[2]) - float(center[2])) - abs(float(half_extents[2])))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _point_to_segment_distance_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    t = 0.0 if ab2 <= 1e-12 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    cx, cy = ax + t * abx, ay + t * aby
    return math.hypot(px - cx, py - cy)


def _oriented_rect_corners_2d(cx: float, cy: float, hx: float, hy: float, yaw: float) -> tuple[tuple[float, float], ...]:
    c, s = math.cos(yaw), math.sin(yaw)
    return (
        (cx + c * hx - s * hy, cy + s * hx + c * hy),
        (cx - c * hx - s * hy, cy - s * hx + c * hy),
        (cx - c * hx + s * hy, cy - s * hx - c * hy),
        (cx + c * hx + s * hy, cy + s * hx - c * hy),
    )


def _oriented_rect_2d_distance(
    c1: tuple[float, float],
    h1: tuple[float, float],
    yaw1: float,
    c2: tuple[float, float],
    h2: tuple[float, float],
    yaw2: float,
) -> float:
    """Exact pure-stdlib 2D Euclidean distance (signed penetration <= 0 when overlapping) between two oriented boxes."""
    pts1 = _oriented_rect_corners_2d(c1[0], c1[1], h1[0], h1[1], yaw1)
    pts2 = _oriented_rect_corners_2d(c2[0], c2[1], h2[0], h2[1], yaw2)

    # Separating Axis Theorem check for overlap + minimum penetration depth.
    axes = (
        (math.cos(yaw1), math.sin(yaw1)),
        (-math.sin(yaw1), math.cos(yaw1)),
        (math.cos(yaw2), math.sin(yaw2)),
        (-math.sin(yaw2), math.cos(yaw2)),
    )
    min_overlap = float("inf")
    separated = False
    for ax, ay in axes:
        p1 = [px * ax + py * ay for px, py in pts1]
        p2 = [px * ax + py * ay for px, py in pts2]
        overlap = min(max(p1), max(p2)) - max(min(p1), min(p2))
        if overlap < 0.0:
            separated = True
            break
        if overlap < min_overlap:
            min_overlap = overlap
    if not separated:
        return -float(min_overlap)

    # Strictly separated: exact distance is min corner-to-edge distance across both rectangles.
    best = float("inf")
    for px, py in pts1:
        for i in range(4):
            a, b = pts2[i], pts2[(i + 1) % 4]
            d = _point_to_segment_distance_2d(px, py, a[0], a[1], b[0], b[1])
            if d < best:
                best = d
    for px, py in pts2:
        for i in range(4):
            a, b = pts1[i], pts1[(i + 1) % 4]
            d = _point_to_segment_distance_2d(px, py, a[0], a[1], b[0], b[1])
            if d < best:
                best = d
    return float(best)


def _extract_obstacle_geometry(obs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize sphere or oriented OBB/AABB obstacle into a common analytical descriptor."""
    oxyz = obs.get("xyz_m") or obs.get("center_xyz_m")
    if not isinstance(oxyz, Sequence) or isinstance(oxyz, (str, bytes)) or len(oxyz) < 3:
        return None
    ox, oy, oz = float(oxyz[0]), float(oxyz[1]), float(oxyz[2])
    orad = max(0.0, float(obs.get("radius_m", 0.0)))
    oid = str(obs.get("obstacle_id") or obs.get("entity_id") or obs.get("id") or "obstacle")

    he = obs.get("half_extents_xyz_m")
    if he is None and isinstance(obs.get("extents_xyz_m"), Sequence) and len(obs["extents_xyz_m"]) >= 3:
        he = [0.5 * abs(float(v)) for v in obs["extents_xyz_m"][:3]]
    has_box = isinstance(he, Sequence) and not isinstance(he, (str, bytes)) and len(he) >= 3
    if has_box:
        hx, hy, hz = abs(float(he[0])), abs(float(he[1])), abs(float(he[2]))
        yaw = float(obs.get("yaw_rad", 0.0))
        rot = obs.get("rotation_3x3")
        if isinstance(rot, Sequence) and len(rot) >= 2 and isinstance(rot[0], Sequence) and len(rot[0]) >= 2:
            yaw = math.atan2(float(rot[1][0]), float(rot[0][0]))
            rot_3x3 = tuple(tuple(float(rot[i][j]) for j in range(3)) for i in range(3))
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            rot_3x3 = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
        z_lo = float(obs["z_min_m"]) if obs.get("z_min_m") is not None else (oz - hz)
        z_hi = float(obs["z_max_m"]) if obs.get("z_max_m") is not None else (oz + hz)
        return {
            "id": oid,
            "kind": "obb",
            "xyz": (ox, oy, oz),
            "half_extents": (hx, hy, hz),
            "yaw": yaw,
            "rot_3x3": rot_3x3,
            "radius": 0.0,
            "z_lo": min(z_lo, z_hi),
            "z_hi": max(z_lo, z_hi),
        }

    z_lo = float(obs["z_min_m"]) if obs.get("z_min_m") is not None else (oz - orad)
    z_hi = float(obs["z_max_m"]) if obs.get("z_max_m") is not None else (oz + orad)
    return {
        "id": oid,
        "kind": "sphere",
        "xyz": (ox, oy, oz),
        "half_extents": None,
        "yaw": 0.0,
        "rot_3x3": None,
        "radius": orad,
        "z_lo": min(z_lo, z_hi),
        "z_hi": max(z_lo, z_hi),
    }


def _segment_to_obb_distance_3d(
    p0: Sequence[float],
    p1: Sequence[float],
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    rot_3x3: tuple[tuple[float, float, float], ...],
) -> float:
    """Conservative sampled distance from 3D segment `(p0, p1)` to oriented 3D box."""
    def _to_local(pt: Sequence[float]) -> tuple[float, float, float]:
        dx = float(pt[0]) - center[0]
        dy = float(pt[1]) - center[1]
        dz = float(pt[2]) - center[2]
        return (
            rot_3x3[0][0] * dx + rot_3x3[1][0] * dy + rot_3x3[2][0] * dz,
            rot_3x3[0][1] * dx + rot_3x3[1][1] * dy + rot_3x3[2][1] * dz,
            rot_3x3[0][2] * dx + rot_3x3[1][2] * dy + rot_3x3[2][2] * dz,
        )

    l0 = _to_local(p0)
    l1 = _to_local(p1)
    best = float("inf")
    for k in range(9):
        t = k / 8.0
        pt = (l0[0] + t * (l1[0] - l0[0]), l0[1] + t * (l1[1] - l0[1]), l0[2] + t * (l1[2] - l0[2]))
        d = _point_to_aabb_distance_3d(pt, (0.0, 0.0, 0.0), half_extents)
        if d < best:
            best = d
    return best


def _chassis_obstacle_distance_2d(
    bpose: Sequence[float],
    chassis_hx: float,
    chassis_hy: float,
    obs_geom: Mapping[str, Any],
) -> float:
    bx, by = float(bpose[0]), float(bpose[1])
    byaw = float(bpose[2]) if len(bpose) >= 3 else 0.0
    ox, oy, _ = obs_geom["xyz"]
    if obs_geom["kind"] == "obb":
        ohx, ohy, _ = obs_geom["half_extents"]
        return _oriented_rect_2d_distance((bx, by), (chassis_hx, chassis_hy), byaw, (ox, oy), (ohx, ohy), float(obs_geom["yaw"]))
    c_y, s_y = math.cos(byaw), math.sin(byaw)
    rx = ox - bx
    ry = oy - by
    lx = c_y * rx + s_y * ry
    ly = -s_y * rx + c_y * ry
    dx_f = max(0.0, abs(lx) - chassis_hx)
    dy_f = max(0.0, abs(ly) - chassis_hy)
    return math.hypot(dx_f, dy_f) - float(obs_geom["radius"])


def _interpolate_base_waypoints(
    base_waypoints_xy_yaw: Sequence[Sequence[float]],
    *,
    base_start_xy_yaw: Sequence[float] | None,
    step_m: float,
    step_yaw_rad: float = 0.15,
    assume_origin_start_if_single: bool = True,
) -> list[list[float]]:
    raw = [
        [float(wp[0]), float(wp[1]), float(wp[2]) if len(wp) >= 3 else 0.0]
        for wp in base_waypoints_xy_yaw
        if len(wp) >= 2
    ]
    if not raw:
        return []
    anchors: list[list[float]] = []
    if base_start_xy_yaw is not None and len(base_start_xy_yaw) >= 2:
        st = [
            float(base_start_xy_yaw[0]),
            float(base_start_xy_yaw[1]),
            float(base_start_xy_yaw[2]) if len(base_start_xy_yaw) >= 3 else 0.0,
        ]
        anchors.append(st)
        anchors.extend(raw)
    elif len(raw) == 1 and assume_origin_start_if_single:
        wp0 = raw[0]
        if math.hypot(wp0[0], wp0[1]) > 1e-4 or abs(wp0[2]) > 1e-4:
            anchors = [[0.0, 0.0, 0.0], wp0]
        else:
            return [wp0]
    else:
        anchors = raw

    if len(anchors) == 1 or step_m <= 0.0:
        return anchors

    out: list[list[float]] = [anchors[0]]
    ds_lin = max(0.01, float(step_m))
    ds_yaw = max(0.02, float(step_yaw_rad))
    for i in range(len(anchors) - 1):
        a = anchors[i]
        b = anchors[i + 1]
        d_lin = math.hypot(b[0] - a[0], b[1] - a[1])
        d_yaw = abs((b[2] - a[2] + math.pi) % (2.0 * math.pi) - math.pi)
        n_seg = max(1, int(math.ceil(max(d_lin / ds_lin, d_yaw / ds_yaw))))
        dyaw_signed = (b[2] - a[2] + math.pi) % (2.0 * math.pi) - math.pi
        for k in range(1, n_seg + 1):
            t = k / float(n_seg)
            out.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * dyaw_signed])
    return out


def check_posture_and_base_swept_clearance(
    robot_capsules_along_path: Sequence[Sequence[Mapping[str, Any]]],
    carried_obbs: Sequence[Mapping[str, Any]] | Sequence[Sequence[Mapping[str, Any]]] = (),
    clearance_checker: Callable[..., Mapping[str, Any]] | None = None,
    *,
    chassis_footprint_xy_m: Sequence[float] | None = None,
    chassis_height_z_range_m: tuple[float, float] | None = (0.04, 0.50),
    base_waypoints_xy_yaw: Sequence[Sequence[float]] = (),
    base_start_xy_yaw: Sequence[float] | None = None,
    interpolate_base_step_m: float = 0.05,
    allow_retreating_from_contact: bool = True,
    obstacles_xyz_r: Sequence[Mapping[str, Any]] = (),
    min_clearance_m: float = 0.015,
) -> dict[str, Any]:
    """Fail-closed whole-body posture & mobile-base swept-clearance guard (sira-ax6, sira-cac).

    Prevents torso pitch/crouch/height changes or chassis approaches from sweeping
    upper-body capsules, carried object OBBs, or base footprint into fixtures/obstacles.
    Supports BOTH:
      - An authoritative external `clearance_checker(step_idx, capsules, obbs, base_pose)`
        (e.g., querying EvidenceScene's 3D ClearanceField), and
      - Analytical pure-stdlib 3D capsule / carried-OBB / Z-band-filtered oriented-2D chassis checks
        against sphere OR oriented 2D/3D OBB obstacles in `obstacles_xyz_r`, with smooth waypoint
        interpolation and retreating-move escape when starting adjacent to a wall/jamb.
    """
    eff_base_wps: list[list[float]] = []
    if base_waypoints_xy_yaw:
        if not robot_capsules_along_path and interpolate_base_step_m > 0.0:
            eff_base_wps = _interpolate_base_waypoints(
                base_waypoints_xy_yaw,
                base_start_xy_yaw=base_start_xy_yaw,
                step_m=float(interpolate_base_step_m),
            )
        else:
            eff_base_wps = [
                [float(wp[0]), float(wp[1]), float(wp[2]) if len(wp) >= 3 else 0.0]
                for wp in base_waypoints_xy_yaw
                if len(wp) >= 2
            ]

    n_steps = max(len(robot_capsules_along_path), len(eff_base_wps))
    if n_steps == 0:
        return {
            "allow_execute": False,
            "decision": "unknown",
            "safe_travel_fraction": 0.0,
            "first_blocked_step": 0,
            "total_steps": 0,
            "min_clearance_m": None,
            "blocking_component": "empty_path",
            "blocking_reason": "no_posture_or_base_path_samples_provided",
            "recommended_standoff_delta_xy_m": [0.0, 0.0],
            "step_verdicts": [],
        }

    # Normalize per-step carried OBBs: accept either a flat list (applied to all steps) or per-step list of lists.
    per_step_obbs: list[list[Mapping[str, Any]]] = []
    if carried_obbs and isinstance(carried_obbs[0], Sequence) and not isinstance(carried_obbs[0], (str, bytes, Mapping)):
        for i in range(n_steps):
            src = carried_obbs[min(i, len(carried_obbs) - 1)]
            per_step_obbs.append([dict(o) for o in src])  # type: ignore[union-attr]
    else:
        flat_obbs = [dict(o) for o in carried_obbs if isinstance(o, Mapping)]
        per_step_obbs = [flat_obbs for _ in range(n_steps)]

    req_clr = max(0.0, float(min_clearance_m))
    parsed_obs = [g for g in (_extract_obstacle_geometry(o) for o in obstacles_xyz_r) if g is not None]

    # Pre-identify obstacles from which a multi-step base motion is strictly retreating (monotonically increasing clearance).
    retreating_chassis_obs_indices: set[int] = set()
    if (
        allow_retreating_from_contact
        and chassis_footprint_xy_m is not None
        and len(chassis_footprint_xy_m) >= 2
        and len(eff_base_wps) >= 2
        and parsed_obs
    ):
        ch_hx = 0.5 * abs(float(chassis_footprint_xy_m[0]))
        ch_hy = 0.5 * abs(float(chassis_footprint_xy_m[1]))
        for o_idx, obs_g in enumerate(parsed_obs):
            if chassis_height_z_range_m is not None:
                z_lo_c, z_hi_c = float(chassis_height_z_range_m[0]), float(chassis_height_z_range_m[1])
                if obs_g["z_hi"] < min(z_lo_c, z_hi_c) or obs_g["z_lo"] > max(z_lo_c, z_hi_c):
                    continue
            dists = [_chassis_obstacle_distance_2d(bp, ch_hx, ch_hy, obs_g) for bp in eff_base_wps]
            if dists[0] < req_clr and dists[-1] > dists[0] + 1e-4:
                if all(dists[k] >= dists[k - 1] - 1e-4 for k in range(1, len(dists))):
                    retreating_chassis_obs_indices.add(o_idx)

    min_obs_clr: float | None = None
    first_blocked: int | None = None
    blocking_component = ""
    blocking_reason = ""
    recommended_standoff = [0.0, 0.0]
    step_verdicts: list[dict[str, Any]] = []

    for idx in range(n_steps):
        caps = list(robot_capsules_along_path[min(idx, len(robot_capsules_along_path) - 1)]) if robot_capsules_along_path else []
        obbs = per_step_obbs[idx]
        bpose = list(eff_base_wps[min(idx, len(eff_base_wps) - 1)]) if eff_base_wps else None

        step_blocked = False
        step_decision = "clear"
        step_clr: float | None = None
        step_comp = ""
        step_reason = ""
        block_vec_xy: tuple[float, float] | None = None

        if clearance_checker is not None:
            chk = clearance_checker(idx, caps, obbs, bpose)
            dec = str(chk.get("decision") or ("clear" if chk.get("ok", True) else "blocked")).strip().lower()
            cval = chk.get("min_clearance_m")
            if cval is not None:
                step_clr = float(cval)
            if dec in ("blocked", "unknown", "unavailable") or (step_clr is not None and step_clr < req_clr):
                step_blocked = True
                step_decision = "blocked" if dec == "blocked" or (step_clr is not None and step_clr < req_clr) else dec
                step_comp = str(chk.get("blocking_component") or "external_clearance_checker")
                step_reason = str(chk.get("reason") or f"clearance_checker_{step_decision}")
                rec_d = chk.get("recommended_standoff_delta_xy_m")
                if isinstance(rec_d, Sequence) and len(rec_d) >= 2:
                    block_vec_xy = (float(rec_d[0]), float(rec_d[1]))

        if not step_blocked and parsed_obs:
            for o_idx, obs_g in enumerate(parsed_obs):
                oxyz = obs_g["xyz"]
                orad = float(obs_g["radius"])
                oid = str(obs_g["id"])

                # 1. Upper-body / arm link capsules (checked across ALL obstacle heights!)
                for c_i, cap in enumerate(caps):
                    p0 = cap.get("p0_xyz_m") or cap.get("p0_world_m") or cap.get("p0")
                    p1 = cap.get("p1_xyz_m") or cap.get("p1_world_m") or cap.get("p1")
                    crad = max(0.0, float(cap.get("radius_m", 0.0)))
                    if not (isinstance(p0, Sequence) and isinstance(p1, Sequence) and len(p0) >= 3 and len(p1) >= 3):
                        continue
                    if obs_g["kind"] == "obb":
                        dist = _segment_to_obb_distance_3d(p0, p1, oxyz, obs_g["half_extents"], obs_g["rot_3x3"]) - crad
                    else:
                        dist = _point_to_segment_distance_3d(oxyz, p0, p1) - crad - orad
                    if step_clr is None or dist < step_clr:
                        step_clr = dist
                    if dist < req_clr and not step_blocked:
                        step_blocked = True
                        step_decision = "blocked"
                        step_comp = str(cap.get("name") or f"robot_capsule_{c_i}")
                        step_reason = f"capsule_obstacle_clearance:{step_comp}_vs_{oid}={dist:.4f}m<{req_clr:.4f}m"
                        mx = 0.5 * (float(p0[0]) + float(p1[0])) - float(oxyz[0])
                        my = 0.5 * (float(p0[1]) + float(p1[1])) - float(oxyz[1])
                        block_vec_xy = (mx, my)

                # 2. Carried object OBBs (checked across ALL obstacle heights!)
                for o_i, obb in enumerate(obbs):
                    octr = obb.get("center_xyz_m")
                    ohe = obb.get("half_extents_xyz_m")
                    if ohe is None and isinstance(obb.get("extents_xyz_m"), Sequence) and len(obb["extents_xyz_m"]) >= 3:
                        ohe = [0.5 * float(v) for v in obb["extents_xyz_m"][:3]]
                    if not (isinstance(octr, Sequence) and isinstance(ohe, Sequence) and len(octr) >= 3 and len(ohe) >= 3):
                        continue
                    if obs_g["kind"] == "obb":
                        obs_he = obs_g["half_extents"]
                        dist = _point_to_aabb_distance_3d(
                            octr,
                            oxyz,
                            (obs_he[0] + abs(float(ohe[0])), obs_he[1] + abs(float(ohe[1])), obs_he[2] + abs(float(ohe[2]))),
                        )
                    else:
                        dist = _point_to_aabb_distance_3d(oxyz, octr, ohe) - orad
                    if step_clr is None or dist < step_clr:
                        step_clr = dist
                    if dist < req_clr and not step_blocked:
                        step_blocked = True
                        step_decision = "blocked"
                        step_comp = str(obb.get("entity_id") or f"carried_obb_{o_i}")
                        step_reason = f"carried_obb_obstacle_clearance:{step_comp}_vs_{oid}={dist:.4f}m<{req_clr:.4f}m"
                        block_vec_xy = (float(octr[0]) - float(oxyz[0]), float(octr[1]) - float(oxyz[1]))

                # 3. Mobile chassis footprint (2D oriented box, Z-band filtered against deck height!)
                if bpose is not None and chassis_footprint_xy_m is not None and len(bpose) >= 2 and len(chassis_footprint_xy_m) >= 2:
                    if chassis_height_z_range_m is not None:
                        z_lo_c, z_hi_c = float(chassis_height_z_range_m[0]), float(chassis_height_z_range_m[1])
                        if obs_g["z_hi"] < min(z_lo_c, z_hi_c) or obs_g["z_lo"] > max(z_lo_c, z_hi_c):
                            continue
                    if o_idx in retreating_chassis_obs_indices:
                        continue
                    hx, hy = 0.5 * abs(float(chassis_footprint_xy_m[0])), 0.5 * abs(float(chassis_footprint_xy_m[1]))
                    dist = _chassis_obstacle_distance_2d(bpose, hx, hy, obs_g)
                    if step_clr is None or dist < step_clr:
                        step_clr = dist
                    if dist < req_clr and not step_blocked:
                        step_blocked = True
                        step_decision = "blocked"
                        step_comp = "chassis_footprint"
                        step_reason = f"chassis_footprint_obstacle_clearance:{oid}={dist:.4f}m<{req_clr:.4f}m"
                        block_vec_xy = (float(bpose[0]) - float(oxyz[0]), float(bpose[1]) - float(oxyz[1]))

        if step_clr is not None and (min_obs_clr is None or step_clr < min_obs_clr):
            min_obs_clr = step_clr

        step_verdicts.append(
            {
                "step": idx,
                "decision": step_decision,
                "min_clearance_m": None if step_clr is None else round(float(step_clr), 5),
                "blocking_component": step_comp or None,
                "reason": step_reason or "clear",
            }
        )
        if step_blocked and first_blocked is None:
            first_blocked = idx
            blocking_component = step_comp
            blocking_reason = step_reason
            deficit = max(0.0, req_clr - (step_clr if step_clr is not None else 0.0)) + 0.05
            if block_vec_xy is not None:
                bn = math.hypot(block_vec_xy[0], block_vec_xy[1])
                if bn > 1e-6:
                    recommended_standoff = [
                        round(deficit * block_vec_xy[0] / bn, 4),
                        round(deficit * block_vec_xy[1] / bn, 4),
                    ]
                else:
                    recommended_standoff = [round(-deficit, 4), 0.0]
            else:
                recommended_standoff = [round(-deficit, 4), 0.0]

    if first_blocked is None:
        return {
            "allow_execute": True,
            "decision": "clear",
            "safe_travel_fraction": 1.0,
            "first_blocked_step": None,
            "total_steps": n_steps,
            "min_clearance_m": None if min_obs_clr is None else round(float(min_obs_clr), 5),
            "blocking_component": None,
            "blocking_reason": "",
            "recommended_standoff_delta_xy_m": [0.0, 0.0],
            "step_verdicts": step_verdicts,
        }

    safe_frac = 0.0 if first_blocked == 0 else float(first_blocked - 1) / float(max(1, n_steps - 1))
    final_dec = str(step_verdicts[first_blocked]["decision"])
    return {
        "allow_execute": False,
        "decision": final_dec,
        "safe_travel_fraction": round(min(0.9999, max(0.0, safe_frac)), 4),
        "first_blocked_step": int(first_blocked),
        "total_steps": n_steps,
        "min_clearance_m": None if min_obs_clr is None else round(float(min_obs_clr), 5),
        "blocking_component": blocking_component,
        "blocking_reason": blocking_reason,
        "recommended_standoff_delta_xy_m": recommended_standoff,
        "step_verdicts": step_verdicts,
    }


def assess_precision_mating_gate(
    mating_alignment: Mapping[str, Any] | None,
    swept_clearance: Mapping[str, Any] | None = None,
    *,
    max_axis_error_deg: float = 15.0,
    max_radial_error_m: float = 0.012,
    min_safe_travel_fraction: float = 0.99,
    require_alignment_evidence: bool = True,
) -> dict[str, Any]:
    """Fail-closed pre-insertion / precision-mating gate combining alignment and swept clearance (sira-p7q).

    Blocks narrow seating/hanging/insertion motions whenever:
      1. `swept_clearance` is blocked/unknown/unavailable or `safe_travel_fraction < min_safe_travel_fraction`.
      2. Precision alignment evidence (`query_precision_feature(..., male_pose=...)`) is missing/unknown
         (when `require_alignment_evidence=True`).
      3. Axis misalignment exceeds `max_axis_error_deg` OR radial offset exceeds `max_radial_error_m`.

    When blocked, surfaces explicit `corrective_delta_xyz_m`, `corrective_axis_error_deg`, and
    `recommended_action` so hosts align BEFORE executing contact-critical seating.
    """
    reasons: list[str] = []
    safe_frac: float | None = None
    if swept_clearance is not None:
        sc_dec = str(swept_clearance.get("decision") or "").strip().lower()
        if swept_clearance.get("safe_travel_fraction") is not None:
            safe_frac = float(swept_clearance["safe_travel_fraction"])
        if sc_dec in ("blocked", "unknown", "unavailable"):
            reasons.append(f"swept_clearance_{sc_dec}")
        if safe_frac is not None and safe_frac < float(min_safe_travel_fraction):
            reasons.append(f"swept_safe_travel_fraction:{safe_frac:.3f}<{float(min_safe_travel_fraction):.3f}")

    axis_err_deg: float | None = None
    radial_err_m: float | None = None
    corr_xyz: list[float] | None = None
    corr_rot: list[float] | None = None

    if mating_alignment is None:
        if require_alignment_evidence:
            reasons.append("missing_precision_mating_alignment_evidence")
    else:
        ma = mating_alignment
        # Support nested `mating_alignment` sub-dict (as emitted by EvidenceScene `query_precision_feature`)
        if isinstance(ma.get("mating_alignment"), Mapping):
            ma = ma["mating_alignment"]
        ma_dec = str(ma.get("decision") or mating_alignment.get("decision") or "").strip().lower()
        if require_alignment_evidence and ma_dec in ("unknown", "unavailable", "no_feature"):
            reasons.append(f"mating_alignment_{ma_dec}")

        if ma.get("axis_error_deg") is not None:
            axis_err_deg = abs(float(ma["axis_error_deg"]))
        elif ma.get("axis_agreement") is not None:
            agr = max(-1.0, min(1.0, abs(float(ma["axis_agreement"]))))
            axis_err_deg = math.degrees(math.acos(agr))

        if ma.get("radial_error_m") is not None:
            radial_err_m = abs(float(ma["radial_error_m"]))
        elif isinstance(ma.get("radial_offset_xyz_m"), Sequence) and len(ma["radial_offset_xyz_m"]) >= 3:
            ro = [float(v) for v in ma["radial_offset_xyz_m"][:3]]
            radial_err_m = math.sqrt(ro[0] ** 2 + ro[1] ** 2 + ro[2] ** 2)

        raw_delta = ma.get("corrective_delta_xyz_m") or ma.get("translation_correction_xyz_m")
        if isinstance(raw_delta, Sequence) and len(raw_delta) >= 3:
            corr_xyz = [round(float(v), 5) for v in raw_delta[:3]]
        elif isinstance(ma.get("radial_offset_xyz_m"), Sequence) and len(ma["radial_offset_xyz_m"]) >= 3:
            corr_xyz = [round(-float(v), 5) for v in ma["radial_offset_xyz_m"][:3]]

        raw_rot = ma.get("corrective_rot_axis_angle_rad") or ma.get("rotation_correction_axis_angle_rad")
        if isinstance(raw_rot, Sequence) and len(raw_rot) >= 3:
            corr_rot = [round(float(v), 5) for v in raw_rot[:3]]

        if axis_err_deg is not None and axis_err_deg > float(max_axis_error_deg):
            reasons.append(f"axis_error_deg:{axis_err_deg:.2f}>{float(max_axis_error_deg):.2f}")
        if radial_err_m is not None and radial_err_m > float(max_radial_error_m):
            reasons.append(f"radial_error_m:{radial_err_m:.4f}>{float(max_radial_error_m):.4f}")
        if require_alignment_evidence and axis_err_deg is None and radial_err_m is None and ma_dec not in ("aligned", "ready", "ok"):
            reasons.append("incomplete_mating_alignment_metrics")

    allow = len(reasons) == 0
    if allow:
        rec_action = "proceed_to_seat"
    elif any("missing_precision_mating" in r or "mating_alignment_unknown" in r or "mating_alignment_unavailable" in r for r in reasons):
        rec_action = "query_precision_feature_with_male_pose_before_seating"
    elif any("axis_error_deg" in r or "radial_error_m" in r for r in reasons):
        rec_action = "realign_wrist_pose_before_seating"
    else:
        rec_action = "replan_collision_free_mating_approach"

    return {
        "allow_seat": allow,
        "decision": "allow" if allow else "blocked",
        "axis_error_deg": None if axis_err_deg is None else round(float(axis_err_deg), 3),
        "radial_error_m": None if radial_err_m is None else round(float(radial_err_m), 5),
        "safe_travel_fraction": None if safe_frac is None else round(float(safe_frac), 4),
        "corrective_delta_xyz_m": corr_xyz,
        "corrective_rot_axis_angle_rad": corr_rot,
        "blocking_reasons": reasons,
        "recommended_action": rec_action,
    }


def classify_terminal_pause_reason(
    *,
    steps_remaining: int | None,
    truncated: bool = False,
    clear_view_established: bool = True,
    occlusion_detected: bool = False,
    raw_reason: str = "",
) -> dict[str, Any]:
    """Disambiguate genuine camera-occlusion pauses from step-budget exhaustion / truncation (sira-ox0).

    Prevents episodes that hit `steps_remaining == 0` or simulator `truncated=True` mid-motion
    from being mislabeled as `"Unable to establish a clear view"`.
    """
    rem = None if steps_remaining is None else max(0, int(steps_remaining))
    raw = str(raw_reason or "").strip()
    if bool(truncated) or (rem is not None and rem <= 0):
        return {
            "category": "step_budget_exhausted_or_truncated",
            "is_budget_exhausted": True,
            "is_genuine_occlusion": False,
            "steps_remaining": rem,
            "reason": "episode_step_budget_exhausted_mid_motion",
            "raw_reason": raw,
        }
    if not bool(clear_view_established) or bool(occlusion_detected):
        return {
            "category": "camera_occlusion_pause",
            "is_budget_exhausted": False,
            "is_genuine_occlusion": True,
            "steps_remaining": rem,
            "reason": raw or "camera_view_occluded_with_budget_remaining",
            "raw_reason": raw,
        }
    return {
        "category": "policy_pause",
        "is_budget_exhausted": False,
        "is_genuine_occlusion": False,
        "steps_remaining": rem,
        "reason": raw or "paused_for_operator",
        "raw_reason": raw,
    }


def assess_retry_budget_guard(
    *,
    target_id: str,
    target_attempts: int,
    total_retries: int,
    max_attempts_per_target: int = 4,
    max_total_retries: int = 18,
    steps_remaining: int | None = None,
    min_steps_per_attempt: int = 60,
) -> dict[str, Any]:
    """Fail-closed retry-budget guard bounding runaway per-target and per-episode retry loops (sira-ox0)."""
    tid = str(target_id or "")
    t_att = max(0, int(target_attempts))
    tot = max(0, int(total_retries))
    cap_t = max(1, int(max_attempts_per_target))
    cap_all = max(1, int(max_total_retries))
    rem = None if steps_remaining is None else max(0, int(steps_remaining))

    if rem is not None and rem < max(1, int(min_steps_per_attempt)):
        return {
            "allow_retry": False,
            "decision": "abort_budget_low",
            "target_id": tid,
            "remaining_target_attempts": max(0, cap_t - t_att),
            "remaining_total_retries": max(0, cap_all - tot),
            "reason": f"insufficient_steps_remaining_for_retry:{rem}<{int(min_steps_per_attempt)}",
        }
    if tot >= cap_all:
        return {
            "allow_retry": False,
            "decision": "abort_retries",
            "target_id": tid,
            "remaining_target_attempts": max(0, cap_t - t_att),
            "remaining_total_retries": 0,
            "reason": f"episode_retry_budget_exhausted:{tot}>={cap_all}",
        }
    if t_att >= cap_t:
        return {
            "allow_retry": False,
            "decision": "skip_target",
            "target_id": tid,
            "remaining_target_attempts": 0,
            "remaining_total_retries": max(0, cap_all - tot),
            "reason": f"per_target_retry_budget_exhausted:{tid}:{t_att}>={cap_t}",
        }
    return {
        "allow_retry": True,
        "decision": "allow",
        "target_id": tid,
        "remaining_target_attempts": cap_t - t_att,
        "remaining_total_retries": cap_all - tot,
        "reason": "within_retry_budget",
    }


def assess_jaw_width_holding(
    width_m: float,
    *,
    open_width_m: float | None = None,
    min_width_m: float = 0.004,
    max_width_m: float = 0.072,
    min_drop_from_open_m: float = 0.004,
    min_drop_m: float | None = None,
) -> dict[str, Any]:
    """Fail-closed jaw-width holding guard rejecting both closed-empty and near-open air grasps (sira-bcu).

    Accepts a jaw closure as genuinely holding ONLY when:
      1. `width_m` is finite and strictly inside `[min_width_m, max_width_m)`
         (rejecting closed-empty `< min_width_m` AND near-open false positives `>= max_width_m`,
         such as 0.07496 m air grasps).
      2. When `open_width_m` is supplied, `open_width_m - width_m >= min_drop_from_open_m`.
    """
    eff_min_drop = float(min_drop_m) if min_drop_m is not None else float(min_drop_from_open_m)
    min_w = float(min_width_m)
    max_w = float(max_width_m)
    try:
        w = float(width_m)
    except (TypeError, ValueError):
        return {
            "holding": False,
            "width_m": None,
            "open_width_m": None if open_width_m is None else float(open_width_m),
            "drop_from_open_m": None,
            "min_width_m": round(min_w, 6),
            "max_width_m": round(max_w, 6),
            "min_drop_from_open_m": round(eff_min_drop, 6),
            "reason": "invalid_jaw_width_value",
        }
    if not math.isfinite(w):
        return {
            "holding": False,
            "width_m": None,
            "open_width_m": None if open_width_m is None else float(open_width_m),
            "drop_from_open_m": None,
            "min_width_m": round(min_w, 6),
            "max_width_m": round(max_w, 6),
            "min_drop_from_open_m": round(eff_min_drop, 6),
            "reason": "non_finite_jaw_width",
        }

    open_w = None if open_width_m is None else float(open_width_m)
    drop = None if (open_w is None or not math.isfinite(open_w)) else (open_w - w)

    if w < min_w:
        return {
            "holding": False,
            "width_m": round(w, 6),
            "open_width_m": None if open_w is None else round(open_w, 6),
            "drop_from_open_m": None if drop is None else round(drop, 6),
            "min_width_m": round(min_w, 6),
            "max_width_m": round(max_w, 6),
            "min_drop_from_open_m": round(eff_min_drop, 6),
            "reason": f"jaws_closed_empty:{w:.5f}<{min_w:.5f}",
        }
    if w >= max_w:
        return {
            "holding": False,
            "width_m": round(w, 6),
            "open_width_m": None if open_w is None else round(open_w, 6),
            "drop_from_open_m": None if drop is None else round(drop, 6),
            "min_width_m": round(min_w, 6),
            "max_width_m": round(max_w, 6),
            "min_drop_from_open_m": round(eff_min_drop, 6),
            "reason": f"jaws_near_open_air_grasp:{w:.5f}>={max_w:.5f}",
        }
    if drop is not None and drop < eff_min_drop:
        return {
            "holding": False,
            "width_m": round(w, 6),
            "open_width_m": round(open_w, 6) if open_w is not None else None,
            "drop_from_open_m": round(drop, 6),
            "min_width_m": round(min_w, 6),
            "max_width_m": round(max_w, 6),
            "min_drop_from_open_m": round(eff_min_drop, 6),
            "reason": f"insufficient_drop_from_open:{drop:.5f}<{eff_min_drop:.5f}",
        }
    return {
        "holding": True,
        "width_m": round(w, 6),
        "open_width_m": None if open_w is None else round(open_w, 6),
        "drop_from_open_m": None if drop is None else round(drop, 6),
        "min_width_m": round(min_w, 6),
        "max_width_m": round(max_w, 6),
        "min_drop_from_open_m": round(eff_min_drop, 6),
        "reason": "jaw_width_holding_confirmed",
    }


_STALL_STATUS_TOKENS = frozenset(
    {
        "reach_or_contact_stalled",
        "base_stalled",
        "contact_stalled",
        "motion_stalled",
        "hard_guard_aborted",
        "arm_jammed_during_base_move",
    }
)


def _infer_blocked_axis_from_entry(entry: Mapping[str, Any]) -> str:
    """Extract a canonical blocked/clipped axis key from a tool trace entry or receipt."""
    telemetry = entry.get("telemetry") if isinstance(entry.get("telemetry"), Mapping) else {}
    raw_clipped = entry.get("clipped_axes") or telemetry.get("clipped_axes")
    if isinstance(raw_clipped, Sequence) and not isinstance(raw_clipped, (str, bytes)):
        axes = sorted({str(a).strip().lower() for a in raw_clipped if str(a).strip()})
        if axes:
            return "+".join(axes)

    for key in ("blocked_axis", "blocked_direction", "stall_axis"):
        val = entry.get(key) or telemetry.get(key)
        if val is not None and str(val).strip():
            return str(val).strip().lower()

    args = entry.get("arguments") if isinstance(entry.get("arguments"), Mapping) else {}
    # Infer directional axis from relative base/EEF displacement arguments if explicit axis is absent.
    dx = args.get("dx_m") if args.get("dx_m") is not None else args.get("dx")
    dy = args.get("dy_m") if args.get("dy_m") is not None else args.get("dy")
    dz = args.get("dz_m") if args.get("dz_m") is not None else args.get("dz")
    dyaw = args.get("dyaw_rad") if args.get("dyaw_rad") is not None else args.get("dyaw")
    candidates: list[tuple[float, str]] = []
    for raw_v, ax in ((dx, "x"), (dy, "y"), (dz, "z")):
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and abs(float(raw_v)) > 1e-4:
            sign = "+" if float(raw_v) >= 0.0 else "-"
            candidates.append((abs(float(raw_v)), f"{sign}{ax}"))
    if isinstance(dyaw, (int, float)) and not isinstance(dyaw, bool) and abs(float(dyaw)) > 1e-3:
        sign = "+" if float(dyaw) >= 0.0 else "-"
        candidates.append((abs(float(dyaw)) * 0.25, f"{sign}yaw"))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    return "unspecified"


def extract_stall_events_from_trace(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract ordered stall and non-stall physical execution outcomes from a `GovernedMcpProxy` trace (sira-bgo)."""
    events: list[dict[str, Any]] = []
    for raw in trace or ():
        if not isinstance(raw, Mapping):
            continue
        if bool(raw.get("read_only")):
            continue
        action = str(raw.get("action") or "").strip()
        if not action:
            continue
        state = str(raw.get("state") or raw.get("status") or "").strip().lower()
        telemetry = raw.get("telemetry") if isinstance(raw.get("telemetry"), Mapping) else {}
        err = str(telemetry.get("err") or raw.get("reason") or "").strip().lower()
        is_stall = (
            state in _STALL_STATUS_TOKENS
            or "stalled" in state
            or "hard_guard_aborted" in state
            or "arm_jammed" in state
            or any(tok in err for tok in ("reach_or_contact_stalled", "base_stalled", "contact_stalled", "arm_jammed"))
        )
        events.append(
            {
                "action": action,
                "stalled": is_stall,
                "status": state or "unknown",
                "blocked_axis": _infer_blocked_axis_from_entry(raw) if is_stall else "",
                "detail": str(telemetry.get("err") or raw.get("reason") or state)[:160],
                "step": raw.get("step"),
            }
        )
    return events


def assess_consecutive_stall_escalation(
    stall_events: Sequence[Mapping[str, Any]],
    *,
    repeat_threshold: int = 2,
) -> dict[str, Any]:
    """Detect >= `repeat_threshold` consecutive contact/base stalls on the same `(action, axis)` (sira-bgo).

    Returns structured, task-neutral recovery options (orthogonal clearance shift, height/orientation
    change, base re-standoff, or re-observation) so closed-loop controllers break out of repeated
    same-axis micro-advance stall loops.
    """
    thresh = max(2, int(repeat_threshold))
    streaks: dict[tuple[str, str], dict[str, Any]] = {}
    for ev in stall_events or ():
        if not isinstance(ev, Mapping):
            continue
        action = str(ev.get("action") or "").strip()
        if not action:
            continue
        if not bool(ev.get("stalled", True)):
            # Non-stalled execution of this action resets its active stall streaks.
            for k in [k for k in streaks if k[0] == action]:
                streaks.pop(k, None)
            continue
        axis = str(ev.get("blocked_axis") or "unspecified").strip().lower() or "unspecified"
        key = (action, axis)
        rec = streaks.get(key)
        if rec is None:
            streaks[key] = {
                "action": action,
                "blocked_axis": axis,
                "consecutive_stalls": 1,
                "last_status": str(ev.get("status") or "stalled"),
                "detail": str(ev.get("detail") or "")[:160],
            }
        else:
            rec["consecutive_stalls"] = int(rec["consecutive_stalls"]) + 1
            rec["last_status"] = str(ev.get("status") or rec["last_status"])
            if ev.get("detail"):
                rec["detail"] = str(ev.get("detail"))[:160]

    escalations: list[dict[str, Any]] = []
    for rec in streaks.values():
        cnt = int(rec["consecutive_stalls"])
        if cnt < thresh:
            continue
        act = str(rec["action"])
        ax = str(rec["blocked_axis"])
        st = str(rec["last_status"])
        if "base" in act.lower() or "base" in st.lower():
            options = [
                "translate_along_orthogonal_base_axis_or_back_off_first",
                "retract_arm_into_clear_envelope_before_base_motion",
                "recheck_swept_clearance_and_replan_standoff",
            ]
        else:
            options = [
                "shift_along_orthogonal_clearance_axis",
                "adjust_approach_height_or_tool_orientation",
                "reposition_mobile_base_standoff",
                "reobserve_obstacle_geometry_before_retrying",
            ]
        escalations.append(
            {
                "action": act,
                "blocked_axis": ax,
                "consecutive_stalls": cnt,
                "stall_status": st,
                "recovery_options": options,
                "hint": (
                    f"Action `{act}` stalled {cnt} consecutive times on axis `{ax}` ({st}). "
                    "Stop repeating micro-advances along the same blocked vector; apply an orthogonal "
                    "clearance shift, height/orientation change, or base re-standoff before retrying."
                ),
            }
        )

    escalations.sort(key=lambda r: (-int(r["consecutive_stalls"]), str(r["action"]), str(r["blocked_axis"])))
    return {
        "escalate": len(escalations) > 0,
        "repeat_threshold": thresh,
        "escalations": escalations,
    }


def evaluate_lift_slip_stability(
    closed_width_m: float,
    lifted_width_m: float,
    *,
    min_holding_width_m: float = 0.004,
    max_holding_width_m: float | None = None,
    open_width_m: float | None = None,
    min_drop_from_open_m: float = 0.004,
    marginal_slip_delta_m: float = 0.004,
    unstable_slip_delta_m: float = 0.008,
    marginal_slip_ratio: float = 0.10,
    unstable_slip_ratio: float = 0.18,
    ratio_min_closed_width_m: float = 0.015,
) -> dict[str, Any]:
    """Detect post-lift jaw aperture collapse (lift-slip delta) before certifying a grasp (sira-owa).

    Compares closed-on-support jaw width (`closed_width_m`) against post-lift jaw width
    (`lifted_width_m`) to catch tapered, conical, or slippery objects sliding out of the jaws
    during breakaway even when `lifted_width_m` still exceeds the empty-jaw floor.

    Returns tri-state `grasp_stability`:
      - `"stable"`: safe to certify grasp (`carry_speed_scale=1.0`).
      - `"marginal_slip"`: holding with measurable narrowing (`carry_speed_scale=0.55`, warning emitted).
      - `"unstable_slip"`: empty jaws, near-open air grasp, or severe aperture collapse (`grasp_verified=False`,
        `recommend_regrasp=True`, `carry_speed_scale=0.35`).
    """
    try:
        cw = float(closed_width_m)
        lw = float(lifted_width_m)
    except (TypeError, ValueError):
        return {
            "grasp_verified": False,
            "grasp_stability": "unstable_slip",
            "lift_slip_delta_m": None,
            "lift_slip_ratio": None,
            "recommend_regrasp": True,
            "carry_speed_scale": 0.35,
            "reason": "invalid_jaw_width_measurement",
            "warning": "Non-numeric jaw width measurement; cannot certify grasp.",
        }
    if not (math.isfinite(cw) and math.isfinite(lw)):
        return {
            "grasp_verified": False,
            "grasp_stability": "unstable_slip",
            "lift_slip_delta_m": None,
            "lift_slip_ratio": None,
            "recommend_regrasp": True,
            "carry_speed_scale": 0.35,
            "reason": "non_finite_jaw_width_measurement",
            "warning": "Non-finite jaw width measurement; cannot certify grasp.",
        }

    slip_delta = max(0.0, cw - lw)
    slip_ratio = slip_delta / max(cw, 1e-6) if cw > 1e-6 else 0.0
    min_w = float(min_holding_width_m)

    if lw < min_w:
        return {
            "grasp_verified": False,
            "grasp_stability": "unstable_slip",
            "lift_slip_delta_m": round(slip_delta, 6),
            "lift_slip_ratio": round(slip_ratio, 4),
            "recommend_regrasp": True,
            "carry_speed_scale": 0.35,
            "reason": f"lifted_jaws_empty:{lw:.5f}<{min_w:.5f}",
            "warning": "Gripper closed empty after lift; re-grasp required.",
        }
    if max_holding_width_m is not None and lw >= float(max_holding_width_m):
        return {
            "grasp_verified": False,
            "grasp_stability": "unstable_slip",
            "lift_slip_delta_m": round(slip_delta, 6),
            "lift_slip_ratio": round(slip_ratio, 4),
            "recommend_regrasp": True,
            "carry_speed_scale": 0.35,
            "reason": f"lifted_jaws_near_open:{lw:.5f}>={float(max_holding_width_m):.5f}",
            "warning": "Post-lift jaws near full open width; re-grasp required.",
        }
    if open_width_m is not None and math.isfinite(float(open_width_m)):
        if (float(open_width_m) - lw) < float(min_drop_from_open_m):
            return {
                "grasp_verified": False,
                "grasp_stability": "unstable_slip",
                "lift_slip_delta_m": round(slip_delta, 6),
                "lift_slip_ratio": round(slip_ratio, 4),
                "recommend_regrasp": True,
                "carry_speed_scale": 0.35,
                "reason": f"insufficient_closure_drop_from_open:{float(open_width_m) - lw:.5f}",
                "warning": "Insufficient jaw closure drop from open width; re-grasp required.",
            }

    ratio_applies = cw >= float(ratio_min_closed_width_m)
    if slip_delta >= float(unstable_slip_delta_m) or (ratio_applies and slip_ratio >= float(unstable_slip_ratio)):
        return {
            "grasp_verified": False,
            "grasp_stability": "unstable_slip",
            "lift_slip_delta_m": round(slip_delta, 6),
            "lift_slip_ratio": round(slip_ratio, 4),
            "recommend_regrasp": True,
            "carry_speed_scale": 0.35,
            "reason": f"post_lift_aperture_collapse:{slip_delta * 1000.0:.1f}mm({slip_ratio * 100.0:.1f}%)",
            "warning": (
                f"Severe post-lift jaw narrowing ({cw * 1000.0:.1f}mm -> {lw * 1000.0:.1f}mm, "
                f"-{slip_delta * 1000.0:.1f}mm / -{slip_ratio * 100.0:.1f}%); object likely slipping — re-grasp before transit."
            ),
        }
    if slip_delta >= float(marginal_slip_delta_m) or (ratio_applies and slip_ratio >= float(marginal_slip_ratio)):
        return {
            "grasp_verified": True,
            "grasp_stability": "marginal_slip",
            "lift_slip_delta_m": round(slip_delta, 6),
            "lift_slip_ratio": round(slip_ratio, 4),
            "recommend_regrasp": False,
            "carry_speed_scale": 0.55,
            "reason": f"marginal_post_lift_slip:{slip_delta * 1000.0:.1f}mm({slip_ratio * 100.0:.1f}%)",
            "warning": (
                f"Marginal post-lift jaw narrowing ({cw * 1000.0:.1f}mm -> {lw * 1000.0:.1f}mm); "
                "derate carry speed/acceleration or re-grasp for precision placement."
            ),
        }
    return {
        "grasp_verified": True,
        "grasp_stability": "stable",
        "lift_slip_delta_m": round(slip_delta, 6),
        "lift_slip_ratio": round(slip_ratio, 4),
        "recommend_regrasp": False,
        "carry_speed_scale": 1.0,
        "reason": "grasp_aperture_stable_after_lift",
        "warning": None,
    }
