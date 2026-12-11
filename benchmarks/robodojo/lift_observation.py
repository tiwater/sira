"""Compare public gripper state at a measured lift with the training skill.

RoboDojo supplies normalized gripper state and link6 pose. A deviation can
request another observation. This statistic neither identifies the held object
nor authorizes another grasp attempt.
"""
from pathlib import Path
import json
import numpy as np


def sample_demonstration(path, arm, rise_m):
    import h5py
    with h5py.File(path) as data:
        closed = data[f"action/{arm}_ee_joint_states"][:, 0] < .5
        heights = data[f"state/{arm}_ee_poses"][:, 2]
        opening = data[f"state/{arm}_ee_joint_states"][:, 0]
    transition = np.flatnonzero(closed[1:] & ~closed[:-1])
    if not len(transition):
        return None
    first = int(transition[0]) + 1
    releases = np.flatnonzero(~closed[first:])
    end = first + int(releases[0]) if len(releases) else len(closed)
    hits = np.flatnonzero(heights[first:end] - heights[first] >= rise_m)
    if not len(hits):
        return None
    tick = first + int(hits[0])
    return dict(close_tick=first, lift_tick=tick, rise_m=float(heights[tick]-heights[first]),
                opening=float(opening[tick]))


def sample_native(root: Path, arm, rise_m):
    """Read only committed motion receipts and the subsequent public observation."""
    history = json.loads((root / "history.json").read_text())
    start = None
    for m in history:
        receipt = m.get("correction_result") or {}
        if not m["executed_steps"] or receipt.get("final_arrival_verified") is not True:
            return None
        if not m["executed_gripper_closed"][-1][arm]:
            if start is not None:
                return None
            continue
        idx = m["decision"] + 1
        obs = json.loads((root / "observations" / f"{idx:03d}" / "observation.json").read_text())
        if obs["step_id"] != m["end_tick"] or (start and obs["episode_id"] != start[0]):
            raise ValueError("Public observation does not match the motion history")
        z = obs["current_eef"][arm]["position"][2]
        if start is None:
            start = obs["episode_id"], obs["step_id"], z
        elif z - start[2] >= rise_m:
            return dict(close_tick=start[1], lift_tick=obs["step_id"], rise_m=z-start[2],
                        opening=obs["current_state"][6 if arm=="left" else 13])
    return None
