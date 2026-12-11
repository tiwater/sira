"""Transfer a demonstrated grasp between two labeled training-reset silhouettes."""
import cv2
import numpy as np

from .object_registration import plane_projection, project, rectified


def training_alignment(source, source_box, source_ref, target, target_box, target_ref):
    """Use each demonstration's own calibrated grasp plane; return a candidate."""
    # Choose a shared metric canvas large enough to rotate either visible object.
    radius = 0.
    for box, ref in ((source_box, source_ref), (target_box, target_ref)):
        plane = plane_projection(ref["camera"], ref["intrinsic"], ref["world"][2])
        inverse = np.linalg.inv(plane)
        x0, y0, x1, y1 = box
        corners = np.array([project(inverse, [x,y]) for x in (x0,x1) for y in (y0,y1)])
        radius = max(radius, np.linalg.norm(corners - corners.mean(axis=0), axis=1).max())
    size = 2 * int(np.ceil(1.4 * radius / .0015)) + 1
    if not 3 <= size <= 1025:
        raise ValueError("Unsupported projected training object extent")
    views = []
    for image, box, ref in ((source, source_box, source_ref), (target, target_box, target_ref)):
        world = ref["world"]
        plane = plane_projection(ref["camera"], ref["intrinsic"], world[2])
        center, mask, _ = rectified(image, ref["grasp"], plane, box, size=size)
        views.append((center, mask))
    (start, source_mask), (end, target_mask) = views
    size = source_mask.shape[0]
    scores = []
    angles = np.arange(-180, 180, 3)
    for deg in angles:
        affine = cv2.getRotationMatrix2D((size//2, size//2), -float(deg), 1.)
        moved = cv2.warpAffine(source_mask, affine, (size, size), flags=cv2.INTER_NEAREST)
        scores.append(np.count_nonzero(moved & target_mask) / np.count_nonzero(moved | target_mask))
    best = int(np.argmax(scores))
    difference = abs((angles-angles[best]+180)%360-180)
    runner = max(np.asarray(scores)[difference >= 30])
    yaw = float(np.deg2rad(angles[best]))
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = end + rot @ (source_ref["world"][:2]-start)
    return dict(pixel=project(plane, xy).tolist(), yaw_rad=yaw, mask_iou=float(scores[best]),
                separated_runner_iou=float(runner))
