"""Estimate a planar rigid transform from segmented training and current RGB.

The training grasp height sets the projection plane. Shape and color agreement
are development checks on image correspondence. They cannot establish depth,
clearance, or contact.
"""
import cv2
import numpy as np

from .appearance_registration import AppearanceReference


def component(image, pixel, radius=60):
    x, y = np.rint(pixel).astype(int)
    if not (radius <= x < image.shape[1]-radius and radius <= y < image.shape[0]-radius):
        raise ValueError("Incomplete object search window")
    rgb = image[y-radius:y+radius+1, x-radius:x+radius+1]
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.setRNGSeed(0)
    cv2.grabCut(rgb, mask, (6, 6, 2*radius-11, 2*radius-11), None, None, 5, cv2.GC_INIT_WITH_RECT)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask % 2)
    label = labels[radius, radius]
    if label == 0 or stats[label, cv2.CC_STAT_AREA] < 40:
        raise ValueError("No foreground component at proposed grasp")
    left, top, width, height, _ = stats[label]
    if min(left, top) <= 6 or max(left+width, top+height) >= 2*radius-5:
        raise ValueError("Object component touches the search boundary")
    binary = np.zeros(image.shape[:2], np.uint8)
    binary[y-radius:y+radius+1, x-radius:x+radius+1] = labels == label
    return binary, centers[label] + [x-radius, y-radius]


def plane_projection(camera, intrinsic, height):
    axes = np.eye(3)
    axes[:, 2] = np.array([0., 0., height]) - camera[:3,3]
    return intrinsic @ np.diag([1., -1., -1.]) @ camera[:3,:3].T @ axes


def project(matrix, point):
    uv = matrix @ np.r_[point, 1.]
    if abs(uv[2]) < 1e-8:
        raise ValueError("Degenerate grasp-plane projection")
    return uv[:2] / uv[2]


def boxed_component(image, box, *, constrain_to_box=False):
    x0, y0, x1, y1 = np.rint(box).astype(int)
    if constrain_to_box and not (1 <= x0 < x1 < image.shape[1]-1 and 1 <= y0 < y1 < image.shape[0]-1):
        raise ValueError("A complete visible detection is required")
    box_origin = (x0,y0)
    width, height = x1-x0, y1-y0
    if min(width, height) < 6:
        raise ValueError("Insufficient box extent")
    padding = max(5, int(.22 * max(width, height)))
    x0, y0 = max(0, x0-padding), max(0, y0-padding)
    x1, y1 = min(image.shape[1], x1+padding), min(image.shape[0], y1+padding)
    crop = image[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    if min(h, w) < 10:
        raise ValueError("Insufficient visible object extent")
    mask = np.zeros((h,w), np.uint8)
    cv2.setRNGSeed(0)
    rectangle = (box_origin[0]-x0,box_origin[1]-y0,width,height) if constrain_to_box else (2,2,w-4,h-4)
    cv2.grabCut(crop, mask, rectangle, None, None, 5, cv2.GC_INIT_WITH_RECT)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask % 2)
    if count < 2:
        raise ValueError("Empty detector-guided foreground")
    label = 1 + np.argmax(stats[1:,cv2.CC_STAT_AREA])
    left, top, dx, dy, area = stats[label]
    if area < 40 or min(left, top) <= 2 or left+dx >= w-2 or top+dy >= h-2:
        raise ValueError("Incomplete detector-guided foreground")
    binary = np.zeros(image.shape[:2], np.uint8)
    binary[y0:y1, x0:x1] = labels == label
    return binary, centers[label] + [x0, y0]


def rectified(image, point, homography, box=None, *, size=241, constrain_to_box=False):
    mask, center_uv = component(image, point) if box is None else boxed_component(image, box, constrain_to_box=constrain_to_box)
    center = project(np.linalg.inv(homography), center_uv)
    scale = .0015
    world_to_grid = np.array([[1/scale, 0, size//2-center[0]/scale],
                              [0, 1/scale, size//2-center[1]/scale], [0, 0, 1.]])
    h = world_to_grid @ np.linalg.inv(homography)
    shape = cv2.warpPerspective(mask, h, (size, size), flags=cv2.INTER_NEAREST)
    if not shape.any() or any(edge.any() for edge in (shape[0], shape[-1], shape[:,0], shape[:,-1])):
        raise ValueError("Incomplete rectified object")
    return center, shape, cv2.warpPerspective(image, h, (size, size))


def locate(source, current, reference, *, boxes=None, target_calibration=None, constrain_to_box=False, view_half_turn=None):
    if view_half_turn is not None and type(view_half_turn) is not bool:
        raise ValueError("Invalid inspection hypothesis")
    if isinstance(reference, dict):
        data = reference
    else:
        with np.load(reference, allow_pickle=False) as archive:
            data = {name:archive[name] for name in ("camera","intrinsic","grasp","patch")}
    grasp = data["grasp"]
    plane = plane_projection(data["camera"], data["intrinsic"], grasp[2])
    patch = data["patch"]
    if boxes is None:
        initial = AppearanceReference(patch, (patch.shape[1]//2, patch.shape[0]//2)).locate(current)
        if initial is None:
            raise ValueError("No initial object localization")
        boxes = (None, None)
    else:
        if len(boxes) != 2 or any(len(b) != 4 or not np.isfinite(b).all() for b in boxes):
            raise ValueError("Expected two finite object boxes")
        initial = dict(pixel=(np.array(boxes[1]).reshape(2,2).mean(axis=0)).tolist(), source="detector")
    source_center, source_mask, source_rgb = rectified(source, project(plane, grasp[:2]), plane, boxes[0], constrain_to_box=constrain_to_box)
    target_plane = plane if target_calibration is None else plane_projection(*target_calibration, grasp[2])
    target_center, target_mask, target_rgb = rectified(current, initial["pixel"], target_plane, boxes[1], constrain_to_box=constrain_to_box)
    size = source_mask.shape[0]
    def contrast_axis(mask, colors):
        xy = np.column_stack(np.nonzero(mask))[:, ::-1]
        values, vectors = np.linalg.eigh(np.cov(xy.T))
        if values[-1] < 2 * values[0]:
            raise ValueError("Object lacks a distinct longitudinal axis")
        axis = vectors[:, -1]
        coordinate = (xy - xy.mean(axis=0)) @ axis
        samples = colors[mask.astype(bool)].mean(axis=1)
        contrast = float(samples[coordinate >= 0].mean() - samples[coordinate < 0].mean())
        if view_half_turn is None and abs(contrast) < 8:
            raise ValueError("Object ends have insufficient contrast")
        return (axis if view_half_turn is not None else axis * np.sign(contrast)), abs(contrast)

    a, source_contrast = contrast_axis(source_mask, source_rgb)
    b, target_contrast = contrast_axis(target_mask, target_rgb)
    yaw = float(np.arctan2(a[0]*b[1] - a[1]*b[0], a @ b))
    if view_half_turn:
        yaw = float(np.arctan2(-np.sin(yaw), -np.cos(yaw)))
    affine = cv2.getRotationMatrix2D((size//2, size//2), -np.degrees(yaw), 1.)
    moved = cv2.warpAffine(source_mask, affine, (size, size), flags=cv2.INTER_NEAREST)
    iou = np.count_nonzero(moved & target_mask) / np.count_nonzero(moved | target_mask)
    if iou < .65:
        raise ValueError("Insufficient silhouette agreement")
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = target_center + rot @ (grasp[:2] - source_center)
    return dict(**({"inspection_only": True} if view_half_turn is not None else {}),
                pixel=project(target_plane, xy).tolist(), world_yaw_rad=yaw, score=iou, mask_iou=iou,
                end_contrast=[source_contrast, target_contrast], initial=initial)


def load_source(path, plan):
    with np.load(path, allow_pickle=False) as data:
        if str(data["source_sha256"]) != plan["source_sha256"]:
            raise ValueError("Segment reference belongs to a different training skill")
        return data["image"]


if __name__ == "__main__":
    import argparse
    import hashlib
    import json
    from pathlib import Path
    import h5py

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("demo", "plan", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256()
    with args.demo.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != json.loads(args.plan.read_bytes())["source_sha256"]:
        raise ValueError("Training demonstration differs from waypoint plan")
    with h5py.File(args.demo) as f:
        image = cv2.imdecode(np.frombuffer(bytes(f["vision/cam_head/colors"][0]), np.uint8), 1)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, image=image, source_sha256=digest.hexdigest())
