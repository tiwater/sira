"""Fit a bounded simulator stroke revision from demonstrated working heights.

Training states supply the stroke-height prior. The parent skill and native
robot proprioception supply the motion. The simulator owns actuation and
evaluation. No object transforms, collision reports or score enter the fit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


def demonstrated_strokes(working, support, held):
    edges = np.flatnonzero(np.diff(np.r_[False, held, False].astype(int))).reshape(-1, 2)
    if not len(edges):
        return []
    lo, hi = max(edges, key=lambda interval: interval[1]-interval[0])
    minima, _ = find_peaks(-working[lo:hi, 2], prominence=.015, distance=8)
    selected = []
    for t in minima+lo:
        if t-5 < lo or t+5 >= hi:
            continue
        support_range = np.ptp(support[t-5:t+6], axis=0).max()
        travel = np.linalg.norm(working[t+5, :2]-working[t-5, :2])
        if support_range <= .005 and travel >= .025:
            selected.append(int(t))
    return selected


def training_prior(files, arm):
    import h5py

    rows = []
    support = "left" if arm == "right" else "right"
    for path in files:
        with h5py.File(path) as demo:
            working, passive = [demo[f"state/{side}_ee_poses"][:, :3] for side in (arm, support)]
            held = np.logical_and(*[demo[f"action/{side}_ee_joint_states"][:, 0] < .5 for side in (arm, support)])
        frames = demonstrated_strokes(working, passive, held)
        heights = working[frames, 2]
        rows.append(dict(file=path.name, frames=frames, heights_m=heights.tolist(),
                         successive_changes_m=np.diff(heights).tolist()))
    lower = [dz for row in rows for dz in row["successive_changes_m"] if dz < 0]
    if not lower:
        raise ValueError("No demonstrated lower working pass")
    return dict(rows=rows, negative_count=len(lower), median_negative_m=float(np.median(lower)),
                all_pairs=sum(len(row["successive_changes_m"]) for row in rows))


def engagement_profile(heights):
    minima, _ = find_peaks(-heights, prominence=.015)
    maxima, _ = find_peaks(heights, prominence=.015)
    if not len(minima) or not np.any(maxima > minima[0]):
        raise ValueError("No complete demonstrated dip and withdrawal")
    trough = int(minima[0])
    start, end = int(heights[:trough].argmax()), int(maxima[maxima > trough][0])
    indices = np.arange(start, end+1)
    high = np.where(indices <= trough, heights[start], heights[end])
    u = np.clip((high-heights[indices])/(high-heights[trough]), 0, 1)
    return start, trough, end, u**3*(10+u*(-15+6*u))


def compile_working_pass(parent, run_dir, robot, output, arm, propose, *, cut_tick=None):
    import xml.etree.ElementTree as ET
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK, transform
    from hybrid_rollout.robodojo.robodojo_server.joint_motion import solve_pose
    from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision

    digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    run = json.loads((run_dir/"replay"/"run.json").read_bytes())
    if run["prefix_sha256"] != digest or run["preset"] != "dense":
        raise ValueError("Require a matching dense simulator replay")
    with np.load(parent) as f:
        artifact = dict(f)
    actions = artifact["actions"]
    cut = int(artifact["bridge_start"]) if cut_tick is None else cut_tick
    if not isinstance(cut, int) or not 0 < cut < len(actions)-1:
        raise ValueError("Expected an observed cut inside the frozen skill")
    side = ("left", "right").index(arm)
    joints = slice(7*side, 7*side+6)
    opened = np.flatnonzero(actions[cut:, 7*side+6] > .5)
    if not len(opened) or opened[0] == 0:
        raise ValueError("Expected a closed working interval before release")
    obs_file = run_dir/"simulator"/run["episode_id"]/"observations"/f"{cut:06}.npz"
    cfg = yaml.safe_load((robot/"robot_config.yml").read_bytes())
    urdf = robot/cfg["urdf_path"]
    names = cfg["arm_joints_name"]
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(urdf, robot/"curobo.yml", names, cfg["base_link"], usd=robot/"ARX.usd")
    tags = {j.get("name"): j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    bounds = np.array([[float(tags[n].get(k)) for k in ("lower", "upper")] for n in names])
    with np.load(obs_file) as obs:
        if obs["states"][7*side+6] >= .5:
            raise ValueError("Open measured grip at stroke boundary")
        measured = transform(obs["eef_positions"][side], obs["eef_quaternions_wxyz"][side])
        root = measured @ np.linalg.inv(fk.matrix(obs["states"][joints]))
    poses = np.array([root @ fk.matrix(q) for q in actions[cut:cut+opened[0], joints]])
    start, targets, metadata, summary = propose(poses, cut, digest)
    end = start+len(targets)-1
    if not 0 <= start <= end < len(poses):
        raise ValueError("Correction exceeds the closed working interval")
    revised = actions.copy()
    prev = actions[cut+start-1, joints]
    for k, target in enumerate(targets, start):
        q = solve_pose(fk, root, target, prev, bounds) if target is not None else actions[cut+k, joints]
        if np.max(abs(q-prev)) > .15:
            raise ValueError("Engagement exceeds the development joint step bound")
        guard.validate_path(np.stack([prev, q]))
        revised[cut+k, joints] = q
        prev = q
    guard.validate_path(np.stack([prev, actions[cut+end+1, joints]]))
    artifact.update(actions=revised, **metadata)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **artifact)
    return dict(range_ticks=[cut+start, cut+end], **summary)


def compile_revision(parent, run_dir, robot, prior, output, arm):
    dz = float(json.loads(prior.read_bytes())["median_negative_m"])
    if not np.isfinite(dz) or dz >= 0:
        raise ValueError("Expected a finite negative training prior")

    def propose(poses, cut, digest):
        start, trough, _, weights = engagement_profile(poses[:, 2, 3])
        targets = []
        for k, weight in enumerate(weights, start):
            target = poses[k].copy()
            target[2, 3] += weight*dz
            targets.append(target if weight > 1e-8 else None)
        metadata = dict(engagement_parent_sha256=digest, working_height_change_m=dz)
        return start, targets, metadata, dict(nominal_trough=cut+trough, working_height_change_m=dz)

    return compile_working_pass(parent, run_dir, robot, output, arm, propose)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    learn = sub.add_parser("prior")
    learn.add_argument("files", type=Path, nargs="+")
    build = sub.add_parser("compile")
    for name in ("parent", "run_dir", "robot", "prior", "output"):
        build.add_argument(name, type=Path)
    for parser in (learn, build):
        parser.add_argument("--arm", choices=("left", "right"), required=True)
    args = vars(cli.parse_args())
    command = args.pop("command")
    print(json.dumps((training_prior if command == "prior" else compile_revision)(**args), indent=2))
