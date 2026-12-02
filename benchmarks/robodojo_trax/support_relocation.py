"""Compile a bounded support-arm translation for a simulator recovery experiment."""
import argparse
import json
from pathlib import Path

import numpy as np

from .engagement_revision import compile_working_pass
from .object_registration import plane_projection, project


def support_shift(plane, opening, target, distance_m):
    opening, target = np.asarray(opening, dtype=float), np.asarray(target, dtype=float)
    if opening.shape != (2, 2) or target.shape != (2,) or np.linalg.norm(opening[1]-opening[0]) < 1:
        raise ValueError("Expected two distinct opening endpoints and a target")
    inverse = np.linalg.inv(plane)
    start = np.mean([project(inverse, xy) for xy in opening], axis=0)
    delta = project(inverse, target) - start
    remaining = np.linalg.norm(delta)
    if not np.isfinite(remaining) or not 0 < distance_m < remaining:
        raise ValueError("Expected a bounded shift shorter than the observed approach")
    return delta * (distance_m / remaining)


def compile_relocation(parent, run_dir, robot, design, reference, output, arm):
    spec = json.loads(design.read_text())
    with np.load(reference) as ref:
        plane = plane_projection(ref["camera"], ref["intrinsic"], ref["grasp"][2])
    shift = support_shift(plane, spec["opening_px"], spec["target_px"], spec["distance_m"])

    def propose(poses, cut, digest):
        arrive, withdraw, end = spec["arrival_tick"], spec["withdrawal_tick"], spec["restored_tick"]
        if digest != spec["parent_sha256"] or not cut < arrive <= withdraw < end < cut+len(poses):
            raise ValueError("Support correction does not match the frozen parent interval")
        targets = []
        for tick in range(cut, end+1):
            phase = np.clip(min((tick-cut)/(arrive-cut), (end-tick)/(end-withdraw)), 0., 1.)
            pose = poses[tick-cut].copy()
            pose[:2, 3] += shift * (phase**3 * (10+phase*(-15+6*phase)))
            targets.append(pose if phase else None)
        return 0, targets, dict(support_parent_sha256=digest, support_shift_m=shift), dict(shift_m=shift.tolist())

    return compile_working_pass(parent, run_dir, robot, output, arm, propose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "run_dir", "robot", "design", "reference", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--arm", choices=("left", "right"), required=True)
    print(json.dumps(compile_relocation(**vars(parser.parse_args()))))
