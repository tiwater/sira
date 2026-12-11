"""Match a uniform planar part using a demonstrated contact pixel in calibrated RGB."""

import cv2
import numpy as np


def _region(lab, xy, outline_epsilon=0.025):
    h, w = lab.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    n, _, _, rect = cv2.floodFill(
        lab,
        mask,
        tuple(map(int, xy)),
        (0, 0, 0),
        (7, 6, 6),
        (7, 6, 6),
        cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | 4 | (1 << 8),
    )
    if not 0.0005 * h * w < n < 0.15 * h * w:
        return
    cnts, _ = cv2.findContours(
        mask[1:-1, 1:-1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    c = max(cnts, key=cv2.contourArea)
    x, y, r, s = rect
    if min(x, y) < 1 or x + r >= w or y + s >= h:
        return
    poly = cv2.approxPolyDP(c, outline_epsilon * cv2.arcLength(c, True), True)[:, 0, :]
    return c, poly, n, np.median(lab[mask[1:-1, 1:-1] > 0], axis=0)


def _fit(poly, poly2, uv, n):
    center = poly.mean(axis=0)
    current = poly2.mean(axis=0)
    s = poly - center
    best = None
    for k in range(len(poly)):
        q = np.roll(poly2, k, axis=0) - current
        u, _, v = np.linalg.svd(s.T @ q)
        R = u @ v
        if np.linalg.det(R) < 0:
            continue
        scale = np.sum((s @ R) * q) / np.sum(s**2)
        e = np.sqrt(np.mean(np.sum((scale * s @ R - q) ** 2, axis=1))) / np.sqrt(n)
        yaw = np.arctan2(R[0, 1], R[0, 0])
        value = e + 0.04 * abs(yaw)
        if best is None or value < best[0]:
            best = (value, scale * (uv - center) @ R + current, yaw)
    return best


def locate(source, target, pixel, *, outline_epsilon=0.025, target_bounds=None):
    if not np.isfinite(outline_epsilon) or not 0 < outline_epsilon < 0.1:
        raise ValueError("Invalid polygon approximation tolerance")
    if source.shape != target.shape or source.ndim != 3:
        raise ValueError("Expected matching RGB camera geometry")
    uv = np.asarray(pixel, float)
    a, z = [cv2.cvtColor(im, cv2.COLOR_RGB2LAB) for im in (source, target)]
    source_region = _region(a, np.rint(uv), outline_epsilon)
    if source_region is None:
        raise ValueError("Training grasp has no bounded uniform surface")
    c, poly, n, color = source_region
    if not 3 <= len(poly) <= 10:
        raise ValueError("Training surface has an unstable outline")
    if target_bounds is not None:
        bounds = np.asarray(target_bounds, float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] >= bounds[2:]):
            raise ValueError("Invalid observed parent bounds")
    rows = []
    seen = set()
    for y in range(8, z.shape[0], 12):
        for x in range(8, z.shape[1], 12):
            reg = _region(z, [x, y], outline_epsilon)
            if reg is None:
                continue
            cc, pp, nn, col = reg
            if len(pp) != len(poly) or not 0.5 < nn / n < 2:
                continue
            if target_bounds is not None and (np.any(pp < bounds[:2]) or np.any(pp > bounds[2:])):
                continue
            key = tuple(np.rint(pp.mean(axis=0) / 4))
            if key in seen:
                continue
            seen.add(key)
            k = _fit(poly, pp, uv, n)
            if k is None:
                continue
            shape, pred, yaw = k
            cost = (
                shape
                + 0.12 * abs(np.log(nn / n))
                + 0.003 * np.linalg.norm((col - color)[1:])
                + 0.001 * abs(col[0] - color[0])
            )
            rows.append(
                dict(
                    pixel=pred.tolist(),
                    cost=cost,
                    shape=shape,
                    area=nn,
                    yaw=yaw,
                    polygon=pp.tolist(),
                )
            )
    rows.sort(key=lambda r: r["cost"])
    if not rows or rows[0]["cost"] > 0.27:
        raise ValueError("No matching planar surface")
    best = rows[0]
    for alternative in rows[1:]:
        if (
            np.linalg.norm(np.subtract(best["pixel"], alternative["pixel"])) >= 20
            and alternative["cost"] - best["cost"] < 0.08
        ):
            raise ValueError("Ambiguous planar surfaces")
    return best
