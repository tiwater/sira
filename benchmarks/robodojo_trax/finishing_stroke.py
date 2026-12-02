"""Register a demonstrated finishing motion to an observed object and destination edge."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .engagement_revision import compile_working_pass
from .object_registration import plane_projection, project


def edge_rotation(source, target):
    edges = np.asarray((source, target), dtype=float)
    if edges.shape != (2, 2, 2) or not np.isfinite(edges).all():
        raise ValueError("Expected two finite ordered edge endpoints per view")
    a, b = edges[:, 1] - edges[:, 0]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-8:
        raise ValueError("Degenerate edge")
    return Rotation.from_euler("z", np.arctan2(np.linalg.det(np.stack([a, b])), a @ b))


def compile_finish(parent, run_dir, robot, demo, reference, design, output, arm):
    import h5py

    spec = json.loads(design.read_text())
    start, anchor, end = spec["source_frames"]
    if not 0 <= start <= anchor <= end:
        raise ValueError("Anchor must lie within the demonstrated stroke")
    with np.load(reference) as ref, h5py.File(demo) as f:
        height = ref["grasp"][2]
        target_plane = plane_projection(ref["camera"], ref["intrinsic"], height)
        cam = f["vision/cam_head"]
        source_plane = plane_projection(cam["extrinsic_matrix"][anchor], cam["intrinsic_matrix"][:], height)
        xyzquat = f[f"state/{arm}_ee_poses"][start:end+1]
        if len(xyzquat) != end-start+1 or not np.isfinite(xyzquat).all():
            raise ValueError("Incomplete demonstration segment")
    inverse = np.linalg.inv(target_plane)
    donor_inverse = np.linalg.inv(source_plane)
    donor_anchor = project(donor_inverse, spec["source_cube_px"])
    target_anchor = project(inverse, spec["target_cube_px"])
    rotation = edge_rotation([project(donor_inverse, p) for p in spec["source_edge_px"]],
                             [project(inverse, p) for p in spec["target_edge_px"]])
    positions = xyzquat[:, :3].copy()
    positions[:, :2] -= donor_anchor
    positions = rotation.apply(positions)
    positions[:, :2] += target_anchor
    orientations = rotation * Rotation.from_quat(np.roll(xyzquat[:, 3:], -1, axis=1))

    def propose(poses, cut, digest):
        begin, restore = spec["play_tick"], spec["restore_tick"]
        last = begin+len(positions)-1
        if not cut < begin <= last < restore < cut+len(poses) or spec["parent_sha256"] != digest:
            raise ValueError("Stroke and transition do not fit the parent interval")
        targets = []
        for tick in range(cut, restore+1):
            k = int(np.clip(tick-begin, 0, len(positions)-1))
            w = np.clip(min((tick-cut)/(begin-cut), (restore-tick)/(restore-last)), 0, 1)
            w = w**3*(10+w*(-15+6*w))
            pose = poses[tick-cut].copy()
            base = Rotation.from_matrix(pose[:3, :3])
            pose[:3, 3] += w*(positions[k]-pose[:3, 3])
            pose[:3, :3] = (Rotation.from_rotvec(w*(orientations[k]*base.inv()).as_rotvec())*base).as_matrix()
            targets.append(pose if w else None)
        return 0, targets, dict(finishing_parent_sha256=digest), dict(play_range=[begin, last])
    return compile_working_pass(parent, run_dir, robot, output, arm, propose, cut_tick=spec.get("cut_tick"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "run_dir", "robot", "demo", "reference", "design", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--arm", required=True, choices=("left", "right"))
    print(json.dumps(compile_finish(**vars(parser.parse_args()))))
