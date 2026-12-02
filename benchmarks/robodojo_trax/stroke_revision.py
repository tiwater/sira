"""Compile a simulator skill revision from a confirmed mixed-progress observation.

The perception owner supplies image correspondences. The policy uses a training
reference plane to approximate the transverse shift. The simulator owns
actuation, observations and scoring. A feasible arm path is only a proposal.
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .object_registration import plane_projection, project


def transverse_shift(initial, current, widths_moved):
    displacement = np.asarray(widths_moved)
    moved, still = displacement > 1, displacement < .5
    if not moved.any() or not still.any():
        raise ValueError("Both moving and stationary observations are required")
    direction = np.median((current-initial)[moved], axis=0)
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("Ambiguous direction of travel")
    direction /= length
    normal = np.array([-direction[1], direction[0]])
    offset = normal*(np.median(current[still]@normal)-np.median(initial[moved]@normal))
    return direction, offset


def shift_weights(positions, direction):
    along = positions@direction
    span = np.ptp(along)
    if span < 1e-6 or len(along) < 3:
        raise ValueError("Remaining skill has insufficient travel")
    phase = np.linspace(0, 1, len(along))

    def ease(x):
        v = np.clip(x, 0, 1)
        return v**3 * (10+v*(-15+6*v))

    return ease((along.max()-along)/span)*ease(8*phase)*ease(8*(1-phase))


def revise(actions, tick, side, obs, robot, direction, shift):
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK, transform
    from hybrid_rollout.robodojo.robodojo_server.joint_motion import solve_pose
    from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision

    cfg = yaml.safe_load((robot/"robot_config.yml").read_bytes())
    urdf = robot/cfg["urdf_path"]
    names = cfg["arm_joints_name"]
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(urdf, robot/"curobo.yml", names, cfg["base_link"], usd=robot/"ARX.usd")
    limits = {joint.get("name"): joint.find("limit") for joint in ET.parse(urdf).getroot().findall("joint")}
    bounds = np.array([[float(limits[n].get(k)) for k in ("lower","upper")] for n in names])
    start = 7*side
    joints = slice(start, start+6)
    opening = actions[tick:, start+6]
    releases = np.flatnonzero(opening > .5)
    if not len(releases) or releases[0] < 3 or obs["states"][start+6] > .5:
        raise ValueError("Expected a closed working interval followed by a release")
    end = tick+int(releases[0])
    measured = transform(obs["eef_positions"][side], obs["eef_quaternions_wxyz"][side])
    root = measured @ np.linalg.inv(fk.matrix(obs["states"][joints]))
    poses = np.array([root @ fk.matrix(q) for q in actions[tick:end, joints]])
    weights = shift_weights(poses[:, :2, 3], direction)
    revised = actions.copy()
    previous = obs["states"][joints]
    for i, (pose, weight) in enumerate(zip(poses, weights), tick):
        target = pose.copy()
        target[:2, 3] += weight*shift
        q = solve_pose(fk, root, target, previous, bounds) if weight > 0 else actions[i, joints]
        if np.max(abs(q-previous)) > .15:
            raise ValueError(f"Joint step exceeds development bound at tick {i}")
        guard.validate_path(np.stack([previous, q]))
        revised[i, joints] = q
        previous = q
    guard.validate_path(np.stack([previous, actions[end, joints]]))
    return revised, end


def compile_revision(parent, inspection, observations, reference, robot, arm, output):
    report = json.loads(inspection.read_bytes())
    if report["episode"] != observations.parent.name or report["status"] != "mixed_progress_visible":
        raise ValueError("Inspection and simulator observation identity differ")
    run = json.loads((observations.parents[2]/"replay"/"run.json").read_bytes())
    parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    if (run["episode_id"] != report["episode"] or run["preset"] != "dense"
            or run["prefix_sha256"] != parent_hash):
        raise ValueError("Observation stream differs from the dense parent replay")
    hit, = [c for c in report["confirmations"] if c["matched"]]
    tick = hit["tick"]
    with np.load(reference) as ref:
        inverse = np.linalg.inv(plane_projection(ref["camera"], ref["intrinsic"], ref["grasp"][2]))
    initial, current = [np.array([project(inverse, point) for point in points])
                        for points in (report["reset_centers"], hit["centers"])]
    direction, shift = transverse_shift(initial, current, hit["displacement_in_object_widths"])
    with np.load(parent) as archive:
        artifact = dict(archive)
    if not 0 < tick < len(artifact["actions"]):
        raise ValueError("Review tick outside parent skill")
    with np.load(observations/f"{tick:06}.npz") as obs:
        actions, end = revise(artifact["actions"], tick, ("left","right").index(arm),
                              obs, robot, direction, shift)
    artifact.update(actions=actions, review_tick=tick, shift_xy=shift,
                    parent_sha256=parent_hash)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **artifact)
    return dict(tick=tick, release=end, shift_xy_m=shift.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent","inspection","observations","reference","robot","output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arm", required=True, choices=("left","right"))
    args = parser.parse_args()
    print(json.dumps(compile_revision(**vars(args))))
