"""Compile recorded partial opening setpoints before discrete native closures."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .demonstration import ARMS


def compile_openings(plan, demo):
    import h5py
    hash_ = hashlib.sha256()
    with demo.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            hash_.update(block)
    if hash_.hexdigest() != plan["source_sha256"]:
        raise ValueError("Training opening source differs from waypoint source")
    selected = {p["frame"]: p for p in plan["waypoints"]}
    schedule = {}
    with h5py.File(demo) as f:
        for arm in ARMS:
            grip = f[f"action/{arm}_ee_joint_states"][:,0]
            if not np.isfinite(grip).all() or np.any((grip < 0) | (grip > 1)):
                raise ValueError("Invalid opening in training data")
            for t in np.flatnonzero((grip[1:] < .5) & (grip[:-1] >= .5)):
                # Walk backwards from closure only as far as the last fully open
                # sample or previous closure. Preserve the demonstrated release.
                start = t
                while start >= 0 and .5 <= grip[start] < .99:
                    start -= 1
                if start < 0 or grip[start] < .99:
                    continue
                for t in range(t, start, -1):
                    point = selected.get(int(t))
                    if point and all(not point["arms"][side]["gripper_closed"] for side in ARMS):
                        schedule.setdefault(str(t), {})[arm] = float(grip[t])
    return dict(plan, preclose_openings=schedule)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan","demo","output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = compile_openings(json.loads(args.plan.read_bytes()), args.demo)
    with args.output.open("x") as stream:
        json.dump(result, stream, separators=(",",":"), allow_nan=False)
        stream.write("\n")
