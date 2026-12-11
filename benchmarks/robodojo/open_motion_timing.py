"""Prepare a frozen ESI v2 timing candidate while preserving commanded grasp intervals."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def protected_intervals(actions, guard_ticks):
    if (actions.ndim != 2 or actions.shape[1] != 14 or not len(actions)
            or not np.isfinite(actions).all() or type(guard_ticks) is not int or guard_ticks < 0):
        raise ValueError("Expected finite dual-arm commands and a nonnegative guard")
    opening = actions[:, [6, 13]]
    if np.any((opening < 0) | (opening > 1)):
        raise ValueError("Invalid commanded gripper opening")
    both_open = (opening >= .99).all(axis=1)
    bounds = np.flatnonzero(np.diff(np.r_[False, both_open, False])).reshape(-1, 2)
    protected = np.ones(len(actions), dtype=bool)
    for start, end in bounds:
        first = start + (guard_ticks if start else 0)
        last = end - (guard_ticks if end < len(actions) else 0)
        if first < last:
            protected[first:last] = False
    return np.flatnonzero(np.diff(np.r_[False, protected, False])).reshape(-1, 2)


def main():
    from .joint_prefix import protected_source_mask
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--guard-ticks", required=True, type=int)
    args = cli.parse_args()
    with np.load(args.parent, allow_pickle=False) as f:
        skill = dict(f)
    actions = skill["actions"]
    new = protected_intervals(actions, args.guard_ticks)
    if "protected_source_intervals" in skill:
        mask = protected_source_mask(skill["protected_source_intervals"], len(actions))
        mask |= protected_source_mask(new, len(actions))
        new = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    skill.update(protected_source_intervals=new, open_motion_guard_ticks=args.guard_ticks,
                 timing_parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest())
    with args.candidate.open("xb") as stream:
        np.savez_compressed(stream, **skill)


if __name__ == "__main__":
    main()
