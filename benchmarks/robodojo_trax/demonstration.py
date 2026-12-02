"""Compile RoboDojo training actions into dual-arm EEF replay waypoints.

Only action/left|right_ee_poses and gripper commands enter waypoint selection.
The simulator host supplies live robot poses and owns tracking, collision checks
and physical effects. The demo is a motion prior, not evidence of object contact.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ("left", "right")


def rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1, axis=-1))


def wxyz(rot):
    return np.roll(rot.as_quat(), 1, axis=-1)


def select_waypoints(poses, closed, *, position_tolerance=.005, angle_tolerance=.05):
    """Time-interpolated pose approximation; retain both sides of grip events."""
    count = len(poses)
    if poses.shape != (count, 2, 7) or closed.shape != (count, 2) or count < 1:
        raise ValueError("Expected synchronized dual-arm poses and grippers")
    if not np.isfinite(poses).all() or np.any(abs(np.linalg.norm(poses[:,:,3:], axis=2)-1) > 1e-4):
        raise ValueError("Invalid demonstration pose")
    boundaries = [0, count-1]
    for before in np.flatnonzero(np.any(closed[1:] != closed[:-1], axis=1)):
        boundaries.extend([int(before), int(before+1)])
    selected = set(boundaries)
    ordered = sorted(selected)
    intervals = list(zip(ordered, ordered[1:]))
    while intervals:
        lo, hi = intervals.pop()
        if hi-lo <= 1:
            continue
        alpha = np.arange(1, hi-lo, dtype=float)/(hi-lo)
        error = np.zeros(len(alpha))
        for arm in range(2):
            first, last = poses[lo,arm], poses[hi,arm]
            expected = first[:3] + alpha[:,None]*(last[:3]-first[:3])
            pos_error = np.linalg.norm(poses[lo+1:hi,arm,:3]-expected, axis=1)
            r0 = rotation(first[3:])
            delta = (rotation(last[3:]) * r0.inv()).as_rotvec()
            predicted = Rotation.from_rotvec(alpha[:,None]*delta) * r0
            rot_error = (rotation(poses[lo+1:hi,arm,3:]) * predicted.inv()).magnitude()
            error = np.maximum(error, np.maximum(pos_error/position_tolerance, rot_error/angle_tolerance))
        peak = int(np.argmax(error))
        if error[peak] > 1:
            mid = lo+1+peak
            selected.add(mid)
            intervals.extend([(lo,mid),(mid,hi)])
    return sorted(selected)


def compile_episode(path, task, expected_digest):
    import h5py

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected_digest:
        raise ValueError("Training episode hash mismatch")
    with h5py.File(path) as f:
        poses = np.stack([f[f"action/{arm}_ee_poses"][:] for arm in ARMS], axis=1)
        grip = np.stack([f[f"action/{arm}_ee_joint_states"][:,0] for arm in ARMS], axis=1)
        frequency = int(f["additional_info/frequency"][()])
        instruction = f["instruction"][()].decode()
    if not np.isfinite(grip).all() or np.any((grip < 0) | (grip > 1)):
        raise ValueError("Unexpected gripper convention")
    closed = grip < .5  # Native GPTOnlyTools' EEF interface uses binary grip targets.
    indices = select_waypoints(poses, closed)
    waypoints = [dict(frame=i, arms={arm:dict(position=poses[i,j,:3].tolist(),
                    quaternion_wxyz=poses[i,j,3:].tolist(),gripper_closed=bool(closed[i,j]))
                    for j,arm in enumerate(ARMS)}) for i in indices]
    return dict(schema=1, task=task, instruction=instruction, source_sha256=expected_digest,
                source_frames=len(poses), frequency_hz=frequency, waypoints=waypoints)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",type=Path)
    cli.add_argument("task")
    cli.add_argument("expected_sha256")
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    result=compile_episode(args.input,args.task,args.expected_sha256)
    with args.output.open("x") as stream:
        json.dump(result,stream,allow_nan=False,separators=(",",":"))
    print(result["source_frames"],"frames;",len(result["waypoints"]),"waypoints")
