"""Transfer a demonstrated image point using the visible material and shape of its object."""
import cv2
import numpy as np


def material_mask(rgb, colors):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    mask = np.zeros(lab.shape[:2], np.uint8)
    for color in colors:
        lower = np.clip(color - [30, 12, 12], 0, 255).astype(np.uint8)
        upper = np.clip(color + [30, 12, 12], 0, 255).astype(np.uint8)
        mask |= cv2.inRange(lab, lower, upper)
    return mask


def locate(reference, target, footprint, grasp):
    """Abstain when separated grasp candidates have comparable normalized shape scores."""
    if target.shape != reference.shape or footprint.shape != target.shape[:2]:
        raise ValueError("Camera geometry differs")
    x, y, w, h = cv2.boundingRect(footprint.astype(np.uint8))
    if min(w, h) < 6:
        raise ValueError("Missing visible tool shape")
    colors = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB)[footprint.astype(bool)]
    colors = colors[np.argsort(colors[:, 0])]
    mask = material_mask(target, colors[(np.linspace(.1, .9, 5) * len(colors)).astype(int)])
    diameter = int(np.ceil(np.hypot(w, h))) + 12
    center = (diameter // 2, diameter // 2)
    shape = np.zeros((diameter, diameter), np.uint8)
    left, top = center[0] - w//2, center[1] - h//2
    shape[top:top+h, left:left+w] = footprint[y:y+h, x:x+w]
    point = np.r_[np.asarray(grasp) - [x, y] + [left, top], 1.]
    scored = []
    for angle in range(0, 360, 6):
        transform = cv2.getRotationMatrix2D(center, angle, 1)
        rotated = cv2.warpAffine(shape, transform, (diameter, diameter), flags=cv2.INTER_NEAREST)
        scores = cv2.matchTemplate(mask, rotated, cv2.TM_CCOEFF_NORMED)
        for _ in range(2):
            _, peak, _, where = cv2.minMaxLoc(scores)
            point_px = transform @ point + where
            scored.append((peak, point_px, angle))
            cv2.circle(scores, where, max(8, min(w, h)//3), -1., -1)
    best, pixel, angle = max(scored, key=lambda row: row[0])
    runner = max((s for s, uv, _ in scored if np.linalg.norm(uv-pixel) >= min(w, h)/3), default=-1.)
    if best < .52 or best-runner < .06:
        raise ValueError(f"Unresolved tool shape (score {best:.3f}, separated alternative {runner:.3f})")
    return dict(pixel=pixel.tolist(), angle_deg=angle, score=best, alternative=runner)


def locate_instance(reference, target, footprint, grasp):
    """Fit whole connected objects; unrelated adjacent material is outside each fit."""
    colors = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB)[footprint.astype(bool)]
    if not len(colors) or reference.shape != target.shape:
        raise ValueError("Missing reference material or matching camera")
    colors = colors[np.argsort(colors[:, 0])]
    samples = colors[(np.linspace(.1, .9, 5) * len(colors)).astype(int)]
    target_mask = material_mask(target, samples)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(target_mask)
    y, x = np.nonzero(footprint)
    origin = np.array([x.mean(), y.mean()])
    area = len(x)
    results = []
    for i in range(1, len(stats)):
        left, top, width, height, size = stats[i]
        scale = np.sqrt(size / area)
        if not .7 <= scale <= 1.3 or left == 0 or top == 0 or left+width == target.shape[1] or top+height == target.shape[0]:
            continue
        observed = labels[top:top+height, left:left+width] == i
        for angle in range(0, 360, 3):
            mat = cv2.getRotationMatrix2D(tuple(origin), angle, scale)
            mat[:, 2] += centers[i] - origin - [left, top]
            projected = cv2.warpAffine(footprint.astype(np.uint8), mat, (width,height),
                                       flags=cv2.INTER_NEAREST)
            overlap = np.count_nonzero(projected & observed)
            # Both whole areas count, including projected material outside this box.
            iou = overlap / max(1, size + area*scale**2 - overlap)
            pixel = mat @ np.r_[grasp, 1.] + [left, top]
            results.append((iou, pixel, angle))
    if not results:
        raise ValueError("No complete material component of compatible area")
    best, pixel, angle = max(results, key=lambda r:r[0])
    runner = max((s for s, xy, _ in results if np.linalg.norm(xy-pixel) >= 12), default=0.)
    if best < .70 or best-runner < .08:
        raise ValueError(f"Unresolved instance shape (overlap {best:.3f}, alternative {runner:.3f})")
    return dict(pixel=pixel.tolist(), angle_deg=angle, score=float(best), alternative=float(runner))
