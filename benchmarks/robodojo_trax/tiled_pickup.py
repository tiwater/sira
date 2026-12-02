"""Bounded search for an object absent from the full-view pickup proposals."""
import time

import numpy as np
from PIL import Image

from .crop_identity import compare
from .object_registration import locate


def same_contact(a, b):
    boxes = [np.asarray(c["box"]).reshape(2, 2) for c in (a, b)]
    lower, upper = boxes
    overlap = np.maximum(0, np.minimum(lower[1], upper[1]) - np.maximum(lower[0], upper[0]))
    intersection = np.prod(overlap)
    union = sum(np.prod(box[1] - box[0]) for box in boxes) - intersection
    first, second = a["fit"], b["fit"]
    yaw = first["world_yaw_rad"] - second["world_yaw_rad"]
    return (union > 0 and intersection >= .8 * union
            and np.linalg.norm(np.subtract(first["pixel"], second["pixel"])) <= 3
            and abs(np.arctan2(np.sin(yaw), np.cos(yaw))) <= np.deg2rad(5))


def search(rgb, skill, detector, identity_model, robot_segments, deadline, log):
    from .pickup_trial import complete_box

    if identity_model is None:
        raise ValueError("Tile search requires independent crop identity")
    image = Image.fromarray(rgb)
    w, h = image.size
    tw, th = round(.6 * w), round(.6 * h)
    candidates = []
    log["tile_checks"] = candidates
    for y in (0, h - th):
        for x in (0, w - tw):
            if time.monotonic() >= deadline:
                raise ValueError("development_planning_budget_exhausted")
            tile = image.crop((x, y, x + tw, y + th)).resize(image.size)
            log["local_detector_calls"] += 1
            for proposal in detector(tile, skill["labels"].tolist()):
                if proposal["label"] != str(skill["label"]) or not complete_box(proposal["box"], (h, w)):
                    continue
                box = np.array(proposal["box"]) * np.array([tw / w, th / h] * 2) + [x, y, x, y]
                x0, y0, x1, y1 = box
                if any(all(x0 <= u <= x1 and y0 <= v <= y1 for u, v in segment) for segment in robot_segments):
                    continue
                candidates.append(dict(box=box.tolist(), tile_origin=[x, y]))
    if len(candidates) > 4:
        raise ValueError("Too many complete tile proposals")
    for candidate in candidates:
        try:
            candidate["fit"] = locate(skill["source_bgr"], rgb[:, :, ::-1], skill,
                                      boxes=(skill["source_box"], candidate["box"]))
        except ValueError as exc:
            candidate["abstain"] = str(exc)
    hits = [c for c in candidates if "fit" in c]
    if not hits:
        return None
    try:
        identity = compare(identity_model, skill, image, [c["box"] for c in hits])
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError(f"Tile identity unavailable ({type(exc).__name__})") from exc
    log["tile_identity"] = identity
    hits = [hits[i] for i in identity["supported"]]
    if not hits or any(not same_contact(a, b) for i, a in enumerate(hits) for b in hits[i+1:]):
        return None
    return max(hits, key=lambda c: c["fit"]["mask_iou"])
