"""Find observed free image-space placements of a registered object silhouette."""
import cv2
import numpy as np


def best_placement(footprint, free_regions, image_shape, angles_deg):
    """Maximize covered silhouette fraction, allowing only in-frame translations."""
    if not free_regions or not len(angles_deg):
        raise ValueError("Missing free-space region or orientation")
    def polygon(points):
        points = np.asarray(points, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all() or abs(cv2.contourArea(points.astype(np.float32))) < 1):
            raise ValueError("Degenerate image silhouette")
        return points
    free = np.zeros(image_shape, dtype=np.uint8)
    for region in free_regions:
        points = polygon(region)
        if np.any(points < 0) or np.any(points >= np.asarray(image_shape[::-1])):
            raise ValueError("Free-space polygon outside the image")
        cv2.fillPoly(free, [np.rint(points).astype(np.int32)], 1)
    shape = polygon(footprint)
    center = shape.mean(0)
    best = None
    for angle in angles_deg:
        if not np.isfinite(angle):
            raise ValueError("Nonfinite placement angle")
        cs, sn = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        rotated = (shape-center) @ np.array([[cs,sn],[-sn,cs]])
        vertices = np.rint(rotated).astype(np.int32)
        vertices -= vertices.min(0)
        width, height = vertices.max(0)+1
        if height > image_shape[0] or width > image_shape[1]:
            continue
        template = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(template, [vertices], 1)
        counts = np.rint(cv2.matchTemplate(free, template, cv2.TM_CCORR)).astype(int)
        y, x = np.unravel_index(np.argmax(counts), counts.shape)
        covered = int(counts[y,x])
        total = int(template.sum())
        fraction = covered/total
        if best is None or fraction > best["covered_fraction"]:
            best = dict(angle_deg=float(angle), polygon_px=(vertices+[x,y]).tolist(), covered_pixels=covered,
                        footprint_pixels=total, covered_fraction=fraction, fully_inside=covered==total)
    if best is None:
        raise ValueError("Footprint exceeds the frame in every admissible orientation")
    return best
