"""Locate a previously observed object from mutually consistent visible patches."""

import cv2
import numpy as np


def _patch_motion(source, target, mask):
    if source.shape != target.shape or mask.shape != source.shape[:2]:
        raise ValueError("Missing matching camera geometry")
    a, b = (cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in (source, target))
    corners = cv2.goodFeaturesToTrack(
        a, maxCorners=60, qualityLevel=0.005, minDistance=5, mask=mask.astype(np.uint8)
    )
    if corners is None:
        raise ValueError("No reference features on the object")
    src, dst = [], []
    radius = 9
    for x, y in np.rint(corners[:, 0]).astype(int):
        patch = source[
            max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1
        ]
        if patch.shape[:2] != (2 * radius + 1,) * 2:
            continue
        scores = cv2.matchTemplate(target, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        if peak < 0.80:
            continue
        scores[max(v - 8, 0) : v + 9, max(u - 8, 0) : u + 9] = -1
        if peak - float(scores.max()) < 0.045:
            continue
        src.append([x, y])
        dst.append([u + radius, v + radius])
    if len(src) < 4:
        raise ValueError("Fewer than four distinct patch matches")
    src, dst = np.array(src, dtype=np.float32), np.array(dst, dtype=np.float32)
    mat, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    if mat is None or inliers is None:
        raise ValueError("No common object motion")
    support = src[inliers.ravel().astype(bool)]
    if (
        len(support) < 4
        or len(support) < 0.60 * len(src)
        or not 0.85 <= np.linalg.norm(mat[:, 0]) <= 1.15
        or cv2.contourArea(cv2.convexHull(support)) < 60
    ):
        raise ValueError("Insufficient shape support")
    return mat, len(src), len(support)


def reacquire(source, target, mask, point):
    mat, matches, inliers = _patch_motion(source, target, mask)
    return dict(pixel=(mat @ np.r_[point, 1.0]).tolist(), matches=matches, inliers=inliers)


def reacquire_rotated(source, target, mask, landmarks, angles, tolerance_px=4):
    """Return camera-space landmarks only when distinct template rotations agree."""
    points = np.asarray(landmarks, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite image landmarks")
    if mask.shape != source.shape[:2] or source.shape != target.shape:
        raise ValueError("Missing matching camera geometry")
    center = tuple(points.mean(axis=0))
    size = source.shape[1::-1]
    homogeneous = np.column_stack((points, np.ones(len(points))))
    proposals = []
    angles_matched = []
    for angle in dict.fromkeys(angles):
        rotate = cv2.getRotationMatrix2D(center, angle, 1.0)
        view = cv2.warpAffine(source, rotate, size)
        region = cv2.warpAffine(mask.astype(np.uint8), rotate, size, flags=cv2.INTER_NEAREST)
        try:
            motion, _, _ = _patch_motion(view, target, region)
        except ValueError:
            continue
        pixels = homogeneous @ rotate.T
        proposals.append(pixels @ motion[:, :2].T + motion[:, 2])
        angles_matched.append(angle)
    if len(proposals) < 2:
        return dict(pixels=None, matched_angles=angles_matched)
    proposals = np.asarray(proposals)
    # Use the largest endpoint error so agreement at one end cannot hide a rotated edge.
    error = np.linalg.norm(proposals[:, None] - proposals[None, :], axis=-1).max(axis=-1)
    nearby = error <= tolerance_px
    support = nearby[nearby.sum(axis=1).argmax()]
    if support.sum() <= len(proposals) / 2:
        return dict(pixels=None, matched_angles=angles_matched)
    return dict(pixels=np.median(proposals[support], axis=0).tolist(), matched_angles=angles_matched)
