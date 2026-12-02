"""Offline development correction using observed target motion and a marked opening.

RGB observations belong to the perception producer. This policy helper returns
a candidate Cartesian wrist pose for host reach and clearance screening.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .object_registration import project


def aim_at_opening(source, displaced, ends, plane):
    source, displaced, ends = (np.asarray(v, float) for v in (source, displaced, ends))
    if (source.shape != (2,) or displaced.shape != (2,) or ends.shape != (2, 2)
            or not np.isfinite(np.r_[source, displaced, ends.ravel()]).all()):
        raise ValueError("Expected a measured displacement and two finite rim endpoints")
    motion = displaced-source
    opening = ends[1]-ends[0]
    if min(np.linalg.norm(motion), np.linalg.norm(opening)) < 1:
        raise ValueError("Insufficient image displacement or opening extent")
    try:
        distance, fraction = np.linalg.solve(np.column_stack([motion, -opening]), ends[0]-source)
    except np.linalg.LinAlgError as error:
        raise ValueError("Path and opening are parallel") from error
    if distance <= 0:
        raise ValueError("Observed path points away from the opening")
    inverse = np.linalg.inv(plane)
    pivot = project(inverse, source)
    move = project(inverse, displaced)-pivot
    aim = np.mean([project(inverse, p) for p in ends], axis=0)-pivot
    if min(np.linalg.norm(move), np.linalg.norm(aim)) < 1e-8:
        raise ValueError("Degenerate projected heading")
    angle = np.arctan2(np.linalg.det(np.stack([move, aim])), move @ aim)
    miss_px = max(-fraction, fraction-1., 0.)*np.linalg.norm(opening)
    return pivot, float(angle), float(fraction), float(miss_px)


def clear_opening(ends, target_pixels, obstacles):
    """Select a visible rim interval wide enough for the target footprint."""
    ends = np.asarray(ends, float)
    target_pixels = np.asarray(target_pixels, float)
    if ends.shape != (2, 2) or not np.isfinite(ends).all():
        raise ValueError("Expected two finite rim endpoints")
    span = np.linalg.norm(ends[1]-ends[0])
    if span < 1:
        raise ValueError("Insufficient rim extent")
    tangent = (ends[1]-ends[0])/span
    normal = np.array([-tangent[1], tangent[0]])
    if target_pixels.ndim != 2 or target_pixels.shape[1] != 2 or not len(target_pixels):
        raise ValueError("Expected a measured target footprint")
    width = np.ptp(target_pixels @ tangent)
    if not 0 < width < span:
        raise ValueError("Target exceeds the measured opening")
    free = [(width/2, span-width/2)]
    for pixels in obstacles:
        points = np.asarray(pixels, float)-ends[0]
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Invalid obstacle footprint")
        if np.min(abs(points @ normal)) > width:
            continue
        along = points @ tangent
        left, right = along.min()-width/2, along.max()+width/2
        remaining = []
        for lo, hi in free:
            if lo < min(hi, left):
                remaining.append((lo, min(hi, left)))
            if max(lo, right) < hi:
                remaining.append((max(lo, right), hi))
        free = remaining
    if not free:
        raise ValueError("No visible clear interval")
    widest = max(free, key=lambda interval: interval[1]-interval[0])
    return ends[0]+np.outer(widest, tangent), free


def rotate_working_pose(pose, pivot, angle, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Blend weight outside the motion interval")
    turn = Rotation.from_euler("z", angle*weight).as_matrix()
    result = np.asarray(pose, dtype=float).copy()
    result[:2, 3] = pivot + turn[:2, :2] @ (result[:2, 3]-pivot)
    result[:3, :3] = turn @ result[:3, :3]
    return result


def compile_heading(parent, run_dir, robot, annotations, reference, output, arm):
    import json

    from .engagement_revision import compile_working_pass
    from .object_registration import plane_projection

    inputs = json.loads(annotations.read_bytes())
    with np.load(reference) as ref:
        plane = plane_projection(ref["camera"], ref["intrinsic"], ref["grasp"][2])
    pivot, angle, _, miss = aim_at_opening(inputs["origin_px"], inputs["displaced_px"], inputs["mouth_px"], plane)

    def propose(poses, cut, digest):
        if digest != inputs["parent_sha256"]:
            raise ValueError("Observation annotations belong to a different skill")
        first, last, restore = inputs["start_motion_tick"], inputs["displaced_tick"], inputs["restore_tick"]
        if not cut < first < last < restore < cut+len(poses) or miss == 0:
            raise ValueError("Expected a complete missed pass before withdrawal")

        def ease(x):
            w = np.clip(x, 0., 1.)
            return w**3*(10+w*(-15+6*w))

        targets = []
        for tick in range(cut, restore+1):
            w = ease((tick-cut)/(first-cut))*ease((restore-tick)/(restore-last))
            targets.append(rotate_working_pose(poses[tick-cut], pivot, angle, w) if w > 0 else None)
        return 0, targets, dict(heading_parent_sha256=digest, heading_rad=angle), dict(heading_rad=angle)

    return compile_working_pass(parent, run_dir, robot, output, arm, propose)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "run_dir", "robot", "annotations", "reference", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--arm", required=True, choices=("left", "right"))
    print(json.dumps(compile_heading(**vars(parser.parse_args()))))
