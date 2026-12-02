"""Compare observed image masks for a recorded-data skill regression."""

import cv2
import numpy as np


def support_outline(material_mask, seed_pixel):
    """Fill holes in the selected visible component while preserving open concavities."""
    mask = np.asarray(material_mask)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a two-dimensional visible material mask")
    x, y = seed_pixel
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) or not mask[y, x]:
        return None
    _, labels = cv2.connectedComponents(np.asarray(mask != 0, dtype=np.uint8))
    selected = (labels == labels[y, x]).astype(np.uint8)
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(selected)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled.astype(bool)


def projected_overlap(outline, footprint):
    """Pixel counts only. A partially visible or merged footprint retains that ambiguity."""
    if outline is None:
        return None
    footprint = np.asarray(footprint, dtype=bool)
    if footprint.shape != outline.shape:
        raise ValueError("Expected observations from the same camera geometry")
    count = int(footprint.sum())
    if not count:
        return None
    return dict(pixels=count, enclosed_pixels=int(np.count_nonzero(outline & footprint)))
