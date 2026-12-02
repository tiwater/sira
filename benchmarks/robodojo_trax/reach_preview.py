"""Zero-actuation screening of a registered first-grasp path using X5 geometry.

Only public reset joints and link6 poses initialize the simulated robot model.
Predicted joints are used for the next preview knot. The host owns execution
checks, dynamic tracking, and all object and task outcomes.
"""
import argparse
import json
import math
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from .grasp_orientation import register_orientation
from .grasp_registration import register
from .observation_pose import observation_index


def preview(plan, reference_path, folder, robot, *, orientation, early, rotate_approach=False, object_reference=None):
    obs = json.loads((folder / "observation.json").read_bytes())
    if obs["step_id"] != 0 or obs["task"] != plan["task"] or obs["instruction"].strip() != plan["instruction"].strip():
        raise ValueError("First-grasp preview requires a matching public reset")
    image = cv2.imread(str(folder / "cam_high.png"))
    if image is None:
        raise ValueError("Missing public reset image")
    plan = deepcopy(plan)  # Each candidate starts from the same frozen demonstration.
    apex = plan["waypoints"][observation_index(plan)]["frame"] if early else None
    if rotate_approach and not orientation:
        raise ValueError("Approach rotation requires orientation registration")
    candidate = None
    if object_reference:
        from .object_registration import load_source, locate
        candidate = locate(load_source(object_reference, plan), image, reference_path)
    reg = (register_orientation(plan, reference_path, image, aligned_by=apex, rotate_approach=rotate_approach, candidate=candidate)
           if orientation else register(plan, reference_path, image, aligned_by=apex, candidate=candidate))
    report = screen_path(plan["waypoints"], obs, reg["arm"], robot, close_frame=reg["close_frame"])
    return dict(report, source_sha256=plan["source_sha256"], orientation=orientation,
                early=early, registration=reg)


def screen_path(points, obs, side, robot, *, close_frame):
    """Check public robot kinematics through a segment before actuation."""
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform
    from hybrid_rollout.robodojo.robodojo_server.joint_motion import DEFAULTS, PlanningError, pose_error, reference, solve_pose
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK
    from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision, SelfCollisionError

    pose = obs["current_eef"][side]
    if pose["frame"] != "environment_origin" or pose["link"] != "link6":
        raise ValueError("Unexpected wrist frame")
    cfg = yaml.safe_load((robot / "robot_config.yml").read_text())
    names = cfg["arm_joints_name"]
    urdf = robot / cfg["urdf_path"]
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(urdf, robot / "curobo.yml", names, cfg["base_link"], usd=robot / "ARX.usd")
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    bounds = np.array([[float(limits[n].get(k)) for k in ("lower", "upper")] for n in names])
    start = 0 if side == "left" else 7
    joints = np.array(obs["current_state"][start:start+6])
    # TRF derives its initial trust radius from the seed norm. A nominal-zero
    # reset can carry sub-picoradian simulation noise in the public packet.
    if np.linalg.norm(joints) < 1e-10:
        joints = np.zeros_like(joints)
    measured = transform(pose["position"], pose["quaternion_wxyz"])
    root = measured @ np.linalg.inv(fk.matrix(joints))
    report = dict(evidence_source="zero-actuation kinematic preview", episode_id=obs["episode_id"],
                  arm=side, checked_knots=0, collision_margin_m=.001)
    for point in points:
        if point["frame"] > close_frame:
            break
        target = point["arms"][side]
        goal = transform(target["position"], target["quaternion_wxyz"])
        begin = root @ fk.matrix(joints)
        dp, dr = pose_error(begin, goal)
        count = max(2, math.ceil(dp / DEFAULTS.knot_m), math.ceil(dr / DEFAULTS.knot_rad))
        try:
            for i in range(1, count + 1):
                next_q = solve_pose(fk, root, reference(begin, goal, i/count), joints, bounds)
                guard.validate_path(np.stack([joints, next_q]))
                joints = next_q
                report["checked_knots"] += 1
        except (PlanningError, SelfCollisionError) as exc:
            return dict(report, passed=False, frame=point["frame"], error=str(exc))
    return dict(report, passed=True, frame=close_frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "reference", "observation_dir", "robot_dir", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    rows = [preview(plan, args.reference, args.observation_dir, args.robot_dir,
                    orientation=orientation, early=early) for early in (False, True) for orientation in (False, True)]
    with args.output.open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
        stream.write("\n")
