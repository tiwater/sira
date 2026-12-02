"""Restore a visibly corresponding edge of a held object on a calibrated plane."""
import numpy as np

from .engagement_revision import compile_working_pass
from .object_registration import project


def edge_transform(plane, observed, desired):
    inverse = np.linalg.inv(plane)
    edges = []
    for endpoints in (observed, desired):
        points = np.asarray(endpoints, dtype=float)
        if points.shape != (2, 2) or not np.isfinite(points).all():
            raise ValueError("Expected finite corresponding edge endpoints")
        edge = np.array([project(inverse, pixel) for pixel in points])
        if np.linalg.norm(edge[1]-edge[0]) < .01:
            raise ValueError("Insufficient visible edge span")
        edges.append(edge)
    current, goal = edges
    a, b = current[1]-current[0], goal[1]-goal[0]
    yaw = np.arctan2(a[0]*b[1]-a[1]*b[0], a @ b)
    # Endpoint zero is a shared visible corner. The far endpoint supplies direction only.
    return current[0], goal[0]-current[0], float(yaw)


def compile_edge_pose(parent, run_dir, robot, output, arm, plane, spec, fraction=1.):
    if not 0 < fraction <= 1:
        raise ValueError("Expected a fraction in (0, 1]")
    anchor, shift, yaw = edge_transform(plane, spec["observed_edge_px"], spec["desired_edge_px"])

    def propose(poses, cut, digest):
        arrive, withdraw, restore = (spec[k] for k in ("arrive", "withdraw", "restore"))
        if digest != spec["parent_sha256"] or not cut < arrive < withdraw < restore < cut+len(poses):
            raise ValueError("Invalid held-object interval or parent")
        targets = []
        for tick in range(cut, restore+1):
            u = np.clip(min((tick-cut)/(arrive-cut), (restore-tick)/(restore-withdraw)), 0., 1.)
            w = fraction*u**3*(10+u*(-15+6*u))
            if not w:
                targets.append(None)
                continue
            c, s = np.cos(w*yaw), np.sin(w*yaw)
            rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            pose = poses[tick-cut].copy()
            pose[:2, 3] = anchor + w*shift + rotation[:2, :2] @ (pose[:2, 3]-anchor)
            pose[:3, :3] = rotation @ pose[:3, :3]
            targets.append(pose)
        metrics = dict(yaw_deg=float(np.rad2deg(yaw)*fraction), corner_shift_m=(fraction*shift).tolist())
        return 0, targets, dict(edge_pose_parent_sha256=digest, edge_pose_fraction=fraction), metrics

    return compile_working_pass(parent, run_dir, robot, output, arm, propose, cut_tick=spec["cut"])
