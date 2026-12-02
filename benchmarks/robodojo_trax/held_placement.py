"""Compile a simulator placement from an acknowledged held prefix and reviewed destination."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .pickup_trial import raised_bridge


def heading_carry(q, pose_at, bounds, guard, anchor, target, yaw, height, max_tilt, *,
                  preserve_jaw_inclination=False, diagonal_descent=False):
    """Screen an elevated transport while allowing the wrist to pitch about its jaw axis."""
    start_pose = pose_at(q)
    start = start_pose[:3, 3] + start_pose[:3, :3] @ anchor
    target = np.asarray(target, dtype=float)
    if (target.shape != (3,) or not np.isfinite(target).all() or not np.isfinite([yaw, height, max_tilt]).all()
            or height < max(start[2], target[2]) or not 0 < max_tilt < np.pi/2):
        raise ValueError("Invalid demonstrated carry envelope")
    axis = start_pose[:2, 1]
    if np.linalg.norm(axis) < .1:
        raise ValueError("Held jaw has no observable planar heading")
    theta = np.arctan2(axis[1], axis[0])
    horizontal = np.linalg.norm(axis) if preserve_jaw_inclination else 1.
    vertical = start_pose[2, 1] if preserve_jaw_inclination else 0.
    up = np.r_[start[:2], height]
    across = target if diagonal_descent else np.r_[target[:2], height]
    rotations = (yaw, yaw-np.copysign(2*np.pi, yaw))
    routes = [(rotation, timing) for timing in ("during transfer", "before transfer", "after transfer",
                                                "during lift", "during descent") for rotation in rotations]
    failures = []
    if abs(yaw) < 1e-6:
        routes = [(0., "during transfer")]
    for rotation, timing in routes:
        current = q.copy()
        path = []
        try:
            points = [start, up, across, target]
            phase = {"during lift": 0, "during transfer": 1, "during descent": 2}.get(timing)
            if phase is None:
                phase = 1 if timing == "before transfer" else 2
                points.insert(phase+1, points[phase])
            for i, (origin, end) in enumerate(zip(points, points[1:])):
                begin_angle = theta + (rotation if i > phase else 0.)
                end_angle = theta + (rotation if i >= phase else 0.)
                count = max(2, int(np.ceil(max(np.linalg.norm(end-origin)/.003,
                                              abs(end_angle-begin_angle)/.018))))
                for t in np.linspace(0, 1, count+1)[1:]:
                    t = t**3*(10+t*(-15+6*t))
                    xyz = origin+t*(end-origin)
                    angle = begin_angle+t*(end_angle-begin_angle)
                    desired = np.array([horizontal*np.cos(angle), horizontal*np.sin(angle), vertical])
                    def residual(v):
                        m = pose_at(v)
                        return np.r_[m[:3, 3]+m[:3, :3]@anchor-xyz,
                                     .12*(m[:3, 1]-desired),
                                     .15*max(0., m[2, 0]+np.cos(max_tilt)),
                                     .002*(v-current)]
                    fit = least_squares(residual, current, bounds=bounds, max_nfev=90)
                    m = pose_at(fit.x)
                    if (np.linalg.norm(fit.fun[:3]) > .003 or
                            np.arccos(np.clip(m[:3, 1]@desired, -1, 1)) > np.deg2rad(3)
                            or np.arccos(np.clip(-m[2, 0], -1, 1)) > max_tilt+.001
                            or np.max(abs(fit.x-current)) > .10):
                        raise ValueError(f"Unresolved jaw heading along carry at {xyz.round(3)}")
                    guard.validate_path(np.stack([current, fit.x]))
                    current = fit.x
                    path.append(current.copy())
            return np.asarray(path)
        except ValueError as exc:
            failures.append((timing, round(rotation, 2), str(exc)))
    raise ValueError(f"No supported carrying arc: {failures}")


def robot_geometry(robot, urdf_sha256):
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.kinematics import ArmFK
    from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision

    cfg = yaml.safe_load((robot/"robot_config.yml").read_text())
    urdf = robot/cfg["urdf_path"]
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != urdf_sha256:
        raise ValueError("Robot geometry differs from the reviewed skill")
    names = cfg["arm_joints_name"]
    fk = ArmFK(urdf, names, cfg["base_link"], cfg["ee_link"])
    guard = RobotSelfCollision(urdf, robot/"curobo.yml", names, cfg["base_link"], usd=robot/"ARX.usd")
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    bounds = np.array([[float(limits[n].get(k)) for n in names] for k in ("lower", "upper")])
    return fk, guard, bounds


def compile_placement(parent, native, design, robot, output):
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform

    spec = json.loads(design.read_bytes())
    if hashlib.sha256(parent.read_bytes()).hexdigest() != spec["parent_sha256"]:
        raise ValueError("Held replay differs from the reviewed prefix")
    with np.load(parent, allow_pickle=False) as data:
        skill = dict(data)
    episode = str(skill["source_episode"])
    reset = json.loads((native / "reset.json").read_bytes())
    if (episode != spec["source_episode"] or reset["episode_id"] != episode
            or reset["step_id"] != 0 or not reset["metadata"]["no_rollback"]):
        raise ValueError("Placement observation belongs to another episode")
    side = ("left", "right").index(spec["arm"])
    arm = slice(7*side, 7*side+6)
    grip = 7*side+6
    camera = native / episode / "observations"
    with np.load(camera / f"{len(skill['actions']):06}.npz") as obs:
        state = obs["states"]
        measured = transform(obs["eef_positions"][side], obs["eef_quaternions_wxyz"][side])
    with np.load(camera / "000000.npz") as obs:
        home = obs["states"]
    command = skill["actions"][-1].copy()
    opening = np.asarray(spec["opening"], float)
    threshold = float(skill.get("closure_threshold", .5))
    if (not 0 < threshold < .95 or not 0 <= state[grip] < threshold or not 0 <= command[grip] < threshold
            or opening.ndim != 1 or not len(opening)
            or not np.isfinite(opening).all() or opening.min() < command[grip] or opening.max() > 1
            or opening[-1] < .99 or np.any(np.diff(opening) < 0)):
        raise ValueError("Expected a held start and demonstrated opening schedule")

    fk, guard, bounds = robot_geometry(robot, spec["urdf_sha256"])
    q = state[arm]
    root = measured @ np.linalg.inv(fk.matrix(q))
    def pose_at(joints):
        return root @ fk.matrix(joints)
    anchor = np.asarray(spec["anchor"])
    dest = np.asarray(spec["release_xyz"])
    height = spec["transit_height_m"]
    def leg(start, target, yaw, transit, *, diagonal_descent=False):
        # A solved waypoint may finish slightly above its requested elevation.
        origin = pose_at(start)
        origin_z = (origin[:3, 3] + origin[:3, :3] @ anchor)[2]
        if transit < origin_z <= transit + .003:
            transit = origin_z
        return heading_carry(start, pose_at, bounds, guard, anchor, target, yaw, transit,
                             spec["demonstrated_tilt_limit_rad"],
                             preserve_jaw_inclination=spec.get("preserve_jaw_inclination", False),
                             diagonal_descent=diagonal_descent)
    segments = []
    current = q
    remaining_yaw = spec["yaw_delta_rad"]
    for waypoint in spec.get("carry_waypoints", []):
        target = np.asarray(waypoint["xyz"], dtype=float)
        angle = waypoint["yaw_delta_rad"]
        segment = leg(current, target, angle, waypoint["transit_height_m"])
        segments.append(segment)
        current = segment[-1]
        remaining_yaw -= angle
    segments.append(leg(current, dest, remaining_yaw, height,
                        diagonal_descent=spec.get("diagonal_final_descent", False)))
    carry = np.concatenate(segments)
    rest = pose_at(home[arm])
    home_z = (rest[:3, 3]+rest[:3, :3]@anchor)[2]
    try:
        withdraw = raised_bridge(carry[-1], home[arm], pose_at, bounds, guard, anchor,
                                 height-max(dest[2], home_z))
    except ValueError:
        reversed_carry = carry[::-1]
        heights = [(pose_at(v)[:3, 3] + pose_at(v)[:3, :3] @ anchor)[2] for v in reversed_carry]
        high = next((i for i, z in enumerate(heights) if z >= height-.003), None)
        if high is None:
            raise ValueError("No previously screened elevated withdrawal waypoint")
        start_home = reversed_carry[high]
        count = max(2, int(np.ceil(1.875*np.max(abs(start_home-home[arm]))/.04)))
        home_path = []
        previous = start_home
        for t in np.linspace(0, 1, count+1)[1:]:
            step = start_home + (home[arm]-start_home)*t**3*(10+t*(-15+6*t))
            pose = pose_at(step)
            if (pose[:3, 3] + pose[:3, :3] @ anchor)[2] < min(height, home_z)-.003:
                raise ValueError("Withdrawal descends below the elevated return corridor")
            guard.validate_path(np.stack([previous, step]))
            previous = step
            home_path.append(step)
        withdraw = np.concatenate((reversed_carry[:high+1], home_path))
    extra = np.repeat(command[None], len(carry)+len(opening)+len(withdraw), axis=0)
    extra[:len(carry), arm] = carry
    extra[len(carry):, arm] = carry[-1]
    extra[len(carry):len(carry)+len(opening), grip] = opening
    extra[-len(withdraw):, arm] = withdraw
    extra[-len(withdraw):, grip] = opening[-1]
    timing = dict(carry_start=len(skill["actions"]), release_start=len(skill["actions"])+len(carry),
                  withdrawal_start=len(skill["actions"])+len(carry)+len(opening))
    skill.update(actions=np.concatenate((skill["actions"], extra)), **timing,
                 placement_design_sha256=hashlib.sha256(design.read_bytes()).hexdigest())
    with output.open("xb") as stream:
        np.savez_compressed(stream, **skill)
    return dict(**timing, end=len(skill["actions"]), design_sha256=str(skill["placement_design_sha256"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "native", "design", "robot", "output"):
        cli.add_argument(name, type=Path)
    print(json.dumps(compile_placement(**vars(cli.parse_args()))))
