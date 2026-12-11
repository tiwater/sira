"""Pure-stdlib open-vocabulary recall, residual crop-zoom planning, and 3D deduplication helpers.

Reusable across every open-vocabulary manipulation host (simulated manipulators
and physical robot cells) without coupling SIRA core to any specific detector,
simulator, or task family.

Design invariants (AGENTS.md):
  - Pure Python stdlib only (`make check-stdlib` / `make check-arch` compliant).
  - Zero hardcoded robot names, object categories, or benchmark/task tokens.
  - Strictly observation-driven: never fabricates unseen detections.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def select_missing_categories_by_multiplicity(
    required_counts: Mapping[str, int],
    observed_counts: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Return categories whose observed count is strictly below requested multiplicity.

    Handles multiplicity > 1 (e.g. two instances of the same class) cleanly so
    open-vocab solo re-queries fire whenever `seen < required` rather than only
    when `seen == 0`.
    """
    missing: list[dict[str, Any]] = []
    for raw_cat, raw_req in required_counts.items():
        cat = str(raw_cat).strip()
        req = max(0, int(raw_req))
        if not cat or req <= 0:
            continue
        seen = max(0, int(observed_counts.get(cat, 0)))
        if seen < req:
            missing.append(
                {
                    "category": cat,
                    "required": req,
                    "observed": seen,
                    "deficit": req - seen,
                }
            )
    missing.sort(key=lambda r: (-int(r["deficit"]), str(r["category"])))
    return missing


def box_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute 2D Intersection-over-Union for `[x0, y0, x1, y1]` boxes."""
    if len(box_a) < 4 or len(box_b) < 4:
        return 0.0
    ax0, ay0, ax1, ay1 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx0, by0, bx1, by1 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ax0, ax1 = min(ax0, ax1), max(ax0, ax1)
    ay0, ay1 = min(ay0, ay1), max(ay0, ay1)
    bx0, bx1 = min(bx0, bx1), max(bx0, bx1)
    by0, by1 = min(by0, by1), max(by0, by1)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return 0.0 if union <= 1e-12 else float(inter / union)


def filter_solo_boxes_against_receptacles(
    detections: Sequence[Mapping[str, Any]],
    receptacle_boxes_xyxy: Sequence[Sequence[float]],
    *,
    full_overlap_iou: float = 0.65,
    box_key: str = "bbox_xyxy",
) -> dict[str, Any]:
    """Filter solo open-vocab detections against known receptacle boxes.

    Uses a high full-receptacle IoU threshold (default `0.65`) so genuine small
    objects resting ON a plate/tray (typical IoU `0.05..0.40`) are preserved,
    while detections that merely re-box the entire receptacle itself (`IoU >= 0.65`)
    are suppressed.
    """
    thr = float(full_overlap_iou)
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for det in detections:
        bb = det.get(box_key) or det.get("box_xyxy")
        max_iou = 0.0
        if isinstance(bb, Sequence) and not isinstance(bb, (str, bytes)) and len(bb) >= 4:
            for rbb in receptacle_boxes_xyxy:
                iou = box_iou_xyxy(bb, rbb)
                if iou > max_iou:
                    max_iou = iou
        if max_iou >= thr:
            rejected.append({**dict(det), "rejected_reason": f"full_receptacle_overlap_iou:{max_iou:.3f}"})
        else:
            kept.append(dict(det))
    return {
        "kept": kept,
        "rejected": rejected,
        "kept_count": len(kept),
        "rejected_count": len(rejected),
    }


def plan_residual_zoom_crops(
    residual_entities: Sequence[Mapping[str, Any]],
    *,
    camera_id: str,
    image_width_px: int,
    image_height_px: int,
    pad_scale: float = 1.85,
    min_crop_px: int = 96,
    max_crops: int = 6,
    dedup_iou: float = 0.70,
) -> list[dict[str, Any]]:
    """Plan padded, clamped 2D crop ROIs for unlabeled 3D residual entities in `camera_id`.

    Consumes EvidenceScene v4.1+ `projected_bboxes_by_cam[camera_id]` directly (or
    explicit `bbox_xyxy` fallback) so open-vocab hosts can run zero-glue crop-zoom
    re-detection without re-implementing frustum clamping and crop deduplication.
    """
    w = max(1, int(image_width_px))
    h = max(1, int(image_height_px))
    scale = max(1.0, float(pad_scale))
    min_sz = max(16, int(min_crop_px))
    cam = str(camera_id)

    raw_crops: list[dict[str, Any]] = []
    for ent in residual_entities:
        proj_map = ent.get("projected_bboxes_by_cam")
        bb = None
        if isinstance(proj_map, Mapping) and cam in proj_map:
            bb = proj_map[cam]
        elif ent.get("bbox_xyxy") is not None:
            bb = ent.get("bbox_xyxy")
        if not (isinstance(bb, Sequence) and not isinstance(bb, (str, bytes)) and len(bb) >= 4):
            continue
        x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1 - y0)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        cw = max(float(min_sz), bw * scale)
        ch = max(float(min_sz), bh * scale)
        ix0 = max(0, min(w - 1, int(math.floor(cx - 0.5 * cw))))
        iy0 = max(0, min(h - 1, int(math.floor(cy - 0.5 * ch))))
        ix1 = max(ix0 + 1, min(w, int(math.ceil(cx + 0.5 * cw))))
        iy1 = max(iy0 + 1, min(h, int(math.ceil(cy + 0.5 * ch))))
        raw_crops.append(
            {
                "entity_id": str(ent.get("entity_id") or ""),
                "camera_id": cam,
                "source_bbox_xyxy": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                "crop_bbox_xyxy": [ix0, iy0, ix1, iy1],
                "area_px": (ix1 - ix0) * (iy1 - iy0),
                "center_xyz_m": ent.get("center_xyz_m"),
            }
        )

    # Deduplicate overlapping crops deterministically, favoring tighter higher-specificity crops first.
    raw_crops.sort(key=lambda c: (int(c["area_px"]), str(c["entity_id"])))
    selected: list[dict[str, Any]] = []
    for crop in raw_crops:
        if any(box_iou_xyxy(crop["crop_bbox_xyxy"], s["crop_bbox_xyxy"]) >= float(dedup_iou) for s in selected):
            continue
        selected.append(crop)
        if len(selected) >= max(1, int(max_crops)):
            break
    return selected


def _xyz_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(
        (float(a[0]) - float(b[0])) ** 2
        + (float(a[1]) - float(b[1])) ** 2
        + (float(a[2]) - float(b[2])) ** 2
    )


def deduplicate_3d_detections(
    detections: Sequence[Mapping[str, Any]],
    *,
    same_cat_m: float = 0.025,
    cross_cat_m: float = 0.018,
    pos_key: str = "world_xyz_m",
    cat_key: str = "category",
    score_key: str = "score",
) -> list[dict[str, Any]]:
    """Deduplicate physically overlapping 3D detections (same-category and cross-category).

    Higher-scoring detections win; two detections within `same_cat_m` (same category)
    or within `cross_cat_m` (physical impossibility of two distinct solid objects
    occupying the same 1.8 cm center) are collapsed cleanly.
    """
    ordered = sorted(
        (dict(d) for d in detections),
        key=lambda d: (-float(d.get(score_key, 0.0)), str(d.get(cat_key, "")), str(d.get("entity_id", ""))),
    )
    kept: list[dict[str, Any]] = []
    for det in ordered:
        pos = det.get(pos_key) or det.get("center_xyz_m") or det.get("grasp_xyz")
        if not (isinstance(pos, Sequence) and not isinstance(pos, (str, bytes)) and len(pos) >= 3):
            kept.append(det)
            continue
        cat = str(det.get(cat_key, "")).strip().lower()
        duplicate = False
        for prev in kept:
            ppos = prev.get(pos_key) or prev.get("center_xyz_m") or prev.get("grasp_xyz")
            if not (isinstance(ppos, Sequence) and not isinstance(ppos, (str, bytes)) and len(ppos) >= 3):
                continue
            d_m = _xyz_dist(pos, ppos)
            pcat = str(prev.get(cat_key, "")).strip().lower()
            thresh = float(same_cat_m) if cat == pcat else float(cross_cat_m)
            if d_m < thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def enforce_inventory_conservation(
    detections: Sequence[Mapping[str, Any]],
    *,
    expected_max_by_category: Mapping[str, int],
    cat_key: str = "category",
    score_key: str = "score",
    zone_key: str = "zone",
    priority_zones: Sequence[str] = (),
) -> dict[str, Any]:
    """Prune excess open-vocab duplicates exceeding known physical instance counts.

    For each category with a declared upper bound in `expected_max_by_category`,
    keeps at most `max_count` highest-confidence sightings (preferring `priority_zones`
    when scores are within 0.05) and reports pruned ghost detections transparently.
    """
    prio = {str(z) for z in priority_zones}
    by_cat: dict[str, list[dict[str, Any]]] = {}
    unbounded: list[dict[str, Any]] = []
    for raw in detections:
        d = dict(raw)
        cat = str(d.get(cat_key, "")).strip()
        if cat in expected_max_by_category:
            by_cat.setdefault(cat, []).append(d)
        else:
            unbounded.append(d)

    kept: list[dict[str, Any]] = list(unbounded)
    pruned: list[dict[str, Any]] = []
    for cat, rows in sorted(by_cat.items()):
        cap = max(0, int(expected_max_by_category[cat]))
        ranked = sorted(
            rows,
            key=lambda d: (
                -(float(d.get(score_key, 0.0)) + (0.05 if str(d.get(zone_key, "")) in prio else 0.0)),
                -float(d.get(score_key, 0.0)),
                str(d.get("entity_id", "")),
            ),
        )
        kept.extend(ranked[:cap])
        for extra in ranked[cap:]:
            pruned.append({**extra, "pruned_reason": f"inventory_conservation_cap:{cat}<={cap}"})

    return {
        "kept": kept,
        "pruned": pruned,
        "kept_count": len(kept),
        "pruned_count": len(pruned),
    }


def plan_missing_category_residual_crops(
    residual_entities: Sequence[Mapping[str, Any]],
    *,
    required_counts: Mapping[str, int],
    observed_counts: Mapping[str, int],
    camera_image_sizes_wh: Mapping[str, Sequence[int]],
    pad_scale: float = 2.0,
    min_crop_px: int = 112,
    max_crops_per_camera: int = 4,
    dedup_iou: float = 0.70,
    prefer_non_table_support_zones: bool = True,
) -> dict[str, Any]:
    """Plan focused multi-camera RGB crop re-queries guided by unlabeled 3D residual entities.

    General-purpose, task-neutral bridge between calibrated 3D perception (EvidenceScene
    `projected_bboxes_by_cam` + `support_zone`) and open-vocabulary 2D detectors:
      - Fires ONLY when at least one required category has `observed < required`.
      - Prioritizes residual 3D entities resting on registered receptacles (`support_zone`
        other than `"table"`) where full-frame detectors commonly miss thin/low-contrast items.
      - Returns deterministic, clamped, deduplicated crop work items per camera so any host
        can run local detector inference on focused RGB crops without VLM calls or task logic.
    """
    missing = select_missing_categories_by_multiplicity(required_counts, observed_counts)
    if not missing or not residual_entities:
        return {
            "should_requery": False,
            "missing_categories": [m["category"] for m in missing],
            "missing_details": missing,
            "crops": [],
            "crop_count": 0,
        }

    def _priority_key(ent: Mapping[str, Any]) -> tuple[int, str]:
        zone = str(ent.get("support_zone") or "").strip().lower()
        on_receptacle = bool(zone and zone not in ("table", "tabletop", "floor", "none", "unknown"))
        return (0 if (prefer_non_table_support_zones and on_receptacle) else 1, str(ent.get("entity_id") or ""))

    ordered_residuals = sorted(residual_entities, key=_priority_key)
    missing_cats = [m["category"] for m in missing]
    all_crops: list[dict[str, Any]] = []

    for cam_id, wh in sorted(camera_image_sizes_wh.items()):
        if not isinstance(wh, Sequence) or len(wh) < 2:
            continue
        w_px, h_px = int(wh[0]), int(wh[1])
        cam_crops = plan_residual_zoom_crops(
            ordered_residuals,
            camera_id=str(cam_id),
            image_width_px=w_px,
            image_height_px=h_px,
            pad_scale=pad_scale,
            min_crop_px=min_crop_px,
            max_crops=max_crops_per_camera,
            dedup_iou=dedup_iou,
        )
        # Attach support_zone and missing_categories metadata for downstream host crop inference.
        zone_by_eid = {str(e.get("entity_id") or ""): e.get("support_zone") for e in ordered_residuals}
        for c in cam_crops:
            eid = str(c.get("entity_id") or "")
            z = zone_by_eid.get(eid)
            all_crops.append(
                {
                    **c,
                    "support_zone": z,
                    "on_receptacle_zone": bool(
                        str(z or "").strip().lower() not in ("", "table", "tabletop", "floor", "none", "unknown")
                    ),
                    "query_categories": list(missing_cats),
                }
            )

    all_crops.sort(
        key=lambda c: (
            0 if (prefer_non_table_support_zones and c.get("on_receptacle_zone")) else 1,
            int(c.get("area_px", 0)),
            str(c.get("camera_id", "")),
            str(c.get("entity_id", "")),
        )
    )
    return {
        "should_requery": len(all_crops) > 0,
        "missing_categories": missing_cats,
        "missing_details": missing,
        "crops": all_crops,
        "crop_count": len(all_crops),
    }


def map_crop_detections_to_full_frame(
    crop_detections: Sequence[Mapping[str, Any]],
    crop_bbox_xyxy: Sequence[float],
    *,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
    source_bbox_xyxy: Sequence[float] | None = None,
    min_source_overlap_iou: float = 0.05,
    box_key: str = "bbox_xyxy",
    entity_id: str | None = None,
    camera_id: str | None = None,
) -> list[dict[str, Any]]:
    """Map crop-local 2D detector boxes back to full-frame pixel coordinates with 3D-residual alignment filtering.

    Rejects background edge detections inside the padded crop that do not overlap the 3D
    residual's projected bounding box (`source_bbox_xyxy`) by at least `min_source_overlap_iou`.
    """
    if len(crop_bbox_xyxy) < 4:
        return []
    ox0, oy0, ox1, oy1 = (
        float(crop_bbox_xyxy[0]),
        float(crop_bbox_xyxy[1]),
        float(crop_bbox_xyxy[2]),
        float(crop_bbox_xyxy[3]),
    )
    ox0, ox1 = min(ox0, ox1), max(ox0, ox1)
    oy0, oy1 = min(oy0, oy1), max(oy0, oy1)

    mapped: list[dict[str, Any]] = []
    for raw in crop_detections:
        if not isinstance(raw, Mapping):
            continue
        bb = raw.get(box_key) or raw.get("box_xyxy")
        if not (isinstance(bb, Sequence) and not isinstance(bb, (str, bytes)) and len(bb) >= 4):
            continue
        fx0 = ox0 + min(float(bb[0]), float(bb[2]))
        fy0 = oy0 + min(float(bb[1]), float(bb[3]))
        fx1 = ox0 + max(float(bb[0]), float(bb[2]))
        fy1 = oy0 + max(float(bb[1]), float(bb[3]))
        if image_width_px is not None:
            w = float(max(1, int(image_width_px)))
            fx0 = max(0.0, min(w, fx0))
            fx1 = max(fx0, min(w, fx1))
        if image_height_px is not None:
            h = float(max(1, int(image_height_px)))
            fy0 = max(0.0, min(h, fy0))
            fy1 = max(fy0, min(h, fy1))
        full_box = [round(fx0, 2), round(fy0, 2), round(fx1, 2), round(fy1, 2)]

        src_iou: float | None = None
        if source_bbox_xyxy is not None and len(source_bbox_xyxy) >= 4:
            src_iou = box_iou_xyxy(full_box, source_bbox_xyxy)
            if src_iou < float(min_source_overlap_iou):
                continue

        rec = dict(raw)
        rec[box_key] = full_box
        rec["detection_source"] = "residual_3d_crop_requery"
        rec["crop_bbox_xyxy"] = [round(ox0, 1), round(oy0, 1), round(ox1, 1), round(oy1, 1)]
        if src_iou is not None:
            rec["residual_overlap_iou"] = round(float(src_iou), 4)
        if entity_id:
            rec.setdefault("residual_entity_id", str(entity_id))
        if camera_id:
            rec.setdefault("camera_id", str(camera_id))
        mapped.append(rec)
    return mapped
