"""Offline simulator retiming of repeated bimanual commands using recorded proprioception."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def removable_holds(commands, states, joint_tolerance, grip_change_tolerance):
    """Observation t precedes command t. Retain the first two ticks of each hold."""
    if commands.ndim != 2 or commands.shape[1] != 14 or states.shape != commands.shape:
        raise ValueError("Expected aligned bimanual commands and pre-command states")
    if not np.isfinite(commands).all() or not np.isfinite(states).all():
        raise ValueError("Cannot retime missing observations")
    if not (joint_tolerance > 0 and grip_change_tolerance > 0):
        raise ValueError("Expected positive settling tolerances")
    joints = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    changed = np.flatnonzero(np.any(np.diff(commands, axis=0), axis=1))+1
    remove = []
    for start, end in zip(np.r_[0, changed], np.r_[changed, len(commands)]):
        for t in range(start+2, end):
            error = np.max(abs(states[t, joints]-commands[t, joints]))
            motion = abs(states[t]-states[t-1])
            if (error < joint_tolerance and motion[joints].max() < joint_tolerance/2
                    and motion[[6, 13]].max() < grip_change_tolerance):
                remove.append(t)
    return np.array(remove, dtype=int)


def compile_retimed(parent, run_dir, before, output, joint_tolerance, grip_change_tolerance):
    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    run = json.loads((run_dir/"replay"/"run.json").read_text())
    if run["prefix_sha256"] != digest or run["preset"] != "dense":
        raise ValueError("A matching dense simulator recording is required")
    with np.load(parent, allow_pickle=False) as f:
        artifact = dict(f)
    actions = artifact["actions"]
    if not 0 < before <= len(actions):
        raise ValueError("Invalid retiming boundary")
    episode = run_dir/"simulator"/run["episode_id"]
    states = []
    for t in range(before):
        filename = f"{t:06}.npz"
        observation = episode/"observations"/filename
        if not observation.is_file():
            observation = episode/"state-and-rgb-hashes"/filename
        with np.load(observation, allow_pickle=False) as frame:
            states.append(frame["states"])
    remove = removable_holds(actions[:before], np.asarray(states), joint_tolerance, grip_change_tolerance)
    if not len(remove):
        raise ValueError("No repeated commands met the observed settling conditions")
    retained = np.ones(len(actions), bool)
    retained[remove] = False
    # Timing metadata in earlier artifacts names command boundaries in their source stream.
    if "bridge_start" in artifact and "bridge_length" in artifact:
        start = int(artifact["bridge_start"])
        end = start+int(artifact["bridge_length"])
        artifact["bridge_length"] = int(retained[start:end].sum())
    for key in ("review_tick", "bridge_start"):
        if key in artifact:
            old = int(artifact[key])
            artifact[key] = old - np.searchsorted(remove, old)
    artifact.update(actions=actions[retained], retiming_parent_sha256=digest,
                    retained_parent_command_indices=np.flatnonzero(retained))
    with output.open("xb") as stream:
        np.savez_compressed(stream, **artifact)
    return dict(parent_sha256=digest, source_episode=run["episode_id"], before=before,
                joint_tolerance_rad=joint_tolerance, grip_change_tolerance=grip_change_tolerance,
                removed_parent_commands=remove.tolist(), active_commands=int(retained.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "run_dir", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--before", type=int, required=True)
    parser.add_argument("--joint-tolerance", type=float, required=True)
    parser.add_argument("--grip-change-tolerance", type=float, required=True)
    print(json.dumps(compile_retimed(**vars(parser.parse_args())), indent=2))
