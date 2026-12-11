"""Screen a held-tool return between two revisions of the same simulator skill.

The experiment supplies candidate join points from a development recording.
The host robot planner owns the return path. A complete native episode is
required to assess held-object motion and task outcome.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def assemble(first, second, cut, rejoin, path, side, horizon):
    start = 7*side
    joints = slice(start, start+6)
    if (first.shape != second.shape or first.ndim != 2 or first.shape[1] != 14
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise ValueError("Incompatible bimanual command streams")
    if not (0 < rejoin < cut < len(first)) or side not in (0, 1):
        raise ValueError("Join indices outside the common skill")
    if path.ndim != 2 or path.shape[1] != 6 or not len(path) or not np.isfinite(path).all():
        raise ValueError("Invalid host return path")
    if cut+len(path)+len(second)-rejoin > horizon:
        raise ValueError("Combined skill exceeds the native horizon")
    held = [i for i in range(14) if i not in range(start, start+6)]
    if (np.any(first[rejoin:cut, start+6] >= .5) or np.any(second[rejoin:cut, start+6] >= .5)
            or any(np.max(abs(stream[rejoin:cut, held]-first[cut-1, held])) > .01
                   for stream in (first, second))):
        raise ValueError("Join requires stationary opposite arm and constant closed grip")
    if np.max(abs(path[-1]-second[rejoin-1, joints])) > .03:
        raise ValueError("Return did not reach the demonstrated joint branch")
    bridge = np.tile(first[cut-1], (len(path), 1))
    bridge[:, joints] = path
    return np.vstack([first[:cut], bridge, second[rejoin:]])


def trim_closed_dwells(actions, start, grip, excess):
    """Retain at least three copies per dwell and preserve all release commands."""
    keep = np.ones(len(actions), dtype=bool)
    boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(actions, axis=0), axis=1))+1, len(actions)]
    release = next((i for i in range(start, len(actions)) if actions[i, grip] >= .5), len(actions))
    for first, end in reversed(list(zip(boundaries[:-1], boundaries[1:]))):
        if excess <= 0:
            break
        if first >= start and end <= release and end-first >= 4:
            keep[end-1] = False
            excess -= 1
    if excess > 0:
        raise ValueError("Insufficient closed dwell time within the permitted interval")
    return actions[keep], np.flatnonzero(~keep)


def compile_pair(revision, parent, run_dir, robot, cut, rejoin, side, output, trim_dwells=False):
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK, transform
    from hybrid_rollout.robodojo.robodojo_server.joint_motion import plan_path
    from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision

    revised = dict(np.load(revision, allow_pickle=False))
    original = np.load(parent, allow_pickle=False)["actions"]
    run = json.loads((run_dir/"replay"/"run.json").read_bytes())
    digest = hashlib.sha256(revision.read_bytes()).hexdigest()
    if (run["prefix_sha256"] != digest or run["preset"] != "dense"
            or hashlib.sha256(parent.read_bytes()).hexdigest() != str(revised["parent_sha256"])):
        raise ValueError("Revision, parent and dense source run must match")
    obs = np.load(run_dir/"simulator"/run["episode_id"]/"observations"/f"{cut:06}.npz")
    review = int(revised["review_tick"])
    if not (0 < review < rejoin < cut < len(original)):
        raise ValueError("Join falls outside the reviewed continuation")
    cfg = yaml.safe_load((robot/"robot_config.yml").read_bytes())
    urdf = robot/cfg["urdf_path"]
    names = cfg["arm_joints_name"]
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(urdf, robot/"curobo.yml", names, cfg["base_link"], usd=robot/"ARX.usd")
    limits = {j.get("name"):j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    bounds = np.array([[float(limits[n].get(k)) for k in ("lower","upper")] for n in names])
    velocity = [float(limits[n].get("velocity")) for n in names]
    joints = slice(7*side, 7*side+6)
    q = obs["states"][joints]
    if obs["states"][7*side+6] >= .5:
        raise ValueError("Tool grip is open at the return boundary")
    measured = transform(obs["eef_positions"][side], obs["eef_quaternions_wxyz"][side])
    root = measured @ np.linalg.inv(fk.matrix(q))
    departure = root @ fk.matrix(q)
    arrival = root @ fk.matrix(original[rejoin-1, joints])
    lifted = departure.copy()
    approach = arrival.copy()
    training_height = max((root @ fk.matrix(v))[2,3] for v in original[review:rejoin, joints])
    lifted[2,3] = approach[2,3] = max(training_height, departure[2,3])
    targets = [dict(position=m[:3,3].tolist(), quaternion_wxyz=np.roll(
        Rotation.from_matrix(m[:3,:3]).as_quat(), 1).tolist()) for m in (lifted, approach, arrival)]
    path = plan_path(fk, root, q, bounds, velocity, targets, float(revised["control_dt"]))["joints"]
    guard.validate_path(np.vstack([q, path, original[rejoin, joints]]))
    horizon = cut+int(obs["remaining_steps"])
    planned = cut+len(path)+len(original)-rejoin
    actions = assemble(revised["actions"], original, cut, rejoin, path, side,
                       max(planned, horizon) if trim_dwells else horizon)
    if trim_dwells:
        actions, removed = trim_closed_dwells(actions, cut+len(path), 7*side+6, len(actions)-horizon)
        revised["removed_dwell_ticks"] = removed
    revised.update(actions=actions, bridge_start=cut, original_rejoin=rejoin,
                   bridge_length=len(path), revision_sha256=digest)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **revised)
    return dict(bridge_ticks=len(path), total_ticks=len(actions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("revision","parent","run_dir","robot","output"):
        p.add_argument(field, type=Path)
    p.add_argument("--cut", type=int, required=True)
    p.add_argument("--rejoin", type=int, required=True)
    p.add_argument("--arm", choices=("left","right"), required=True)
    p.add_argument("--trim-dwells", action="store_true")
    args = vars(p.parse_args())
    args["side"] = ("left","right").index(args.pop("arm"))
    print(json.dumps(compile_pair(**args)))
