"""Compose observed same-robot motion windows within an existing closed-grip interval."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def stitch(parent, windows, cut, restore, side):
    if (side not in (0, 1) or parent.ndim != 2 or parent.shape[1] != 14
            or not np.isfinite(parent).all() or not windows):
        raise ValueError("Expected a finite bimanual parent and at least one recorded window")
    joints = slice(7*side, 7*side+6)
    fixed = [i for i in range(14) if i not in range(joints.start, joints.stop)]
    if not 0 < cut < restore < len(parent) or np.any(parent[cut:restore+1, 7*side+6] >= .5):
        raise ValueError("Require an interior closed-grip interval")
    result = parent.copy()
    previous = cut
    for begin, segment in [*windows, (restore, parent[restore:restore+1])]:
        end = begin+len(segment)-1
        if not previous < begin <= end <= restore or not len(segment):
            raise ValueError("Overlapping or out-of-budget motion windows")
        if segment.shape != (len(segment), 14) or not np.isfinite(segment).all():
            raise ValueError("Invalid recorded bimanual window")
        if (np.max(abs(parent[begin:end+1, fixed]-segment[:, fixed])) > .01
                or np.any(segment[:, 7*side+6] >= .5)):
            raise ValueError("Opposite arm or grip differs from recorded segment")
        steps = begin-previous
        alpha = np.arange(1, steps)/steps
        weights = (alpha**3*(10+alpha*(-15+6*alpha)))[:, None]
        departure = result[previous, joints]
        result[previous+1:begin, joints] = departure+weights*(segment[0, joints]-departure)
        result[begin:end+1, joints] = segment[:, joints]
        previous = end
    return result


def compile_windows(parent, design, robot, output):
    import xml.etree.ElementTree as ET
    import yaml
    from hybrid_rollout.robodojo.robodojo_server.self_collision import RobotSelfCollision

    spec = json.loads(design.read_text())
    def checked(path, expected):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen motion source mismatch")
        with np.load(path, allow_pickle=False) as f:
            return dict(f)

    artifact = checked(parent, spec["parent_sha256"])
    windows = []
    for item in spec["windows"]:
        src = checked(design.parent/item["file"], item["sha256"])
        start, end = item["source"]
        if (not 0 <= start <= end < len(src["actions"]) or src["task"] != artifact["task"]
                or src["layout"] != artifact["layout"] or src["control_dt"] != artifact["control_dt"]):
            raise ValueError("Incompatible recorded motion")
        windows.append((item["begin"], src["actions"][start:end+1]))
    cut, restore = spec["cut_tick"], spec["restore_tick"]
    side = ("left", "right").index(spec["arm"])
    actions = stitch(artifact["actions"], windows, cut, restore, side)
    cfg = yaml.safe_load((robot/"robot_config.yml").read_text())
    urdf = robot/cfg["urdf_path"]
    names = cfg["arm_joints_name"]
    limits = {j.get("name"):j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    bounds = np.asarray([[float(limits[n].get(k)) for k in ("lower","upper")] for n in names])
    path = actions[cut-1:restore+2, 7*side:7*side+6]
    step = float(np.abs(np.diff(path, axis=0)).max())
    if not np.isfinite(path).all() or np.any(path<bounds[:, 0]) or np.any(path>bounds[:, 1]) or step > .15:
        raise ValueError(f"Motion window exceeds the development joint bounds (max step {step:.4f})")
    guard = RobotSelfCollision(urdf, robot/"curobo.yml", names, cfg["base_link"], usd=robot/"ARX.usd")
    guard.validate_path(path)
    artifact.update(actions=actions, window_parent_sha256=spec["parent_sha256"])
    with output.open("xb") as stream:
        np.savez_compressed(stream, **artifact)
    return dict(max_step_rad=step, active_ticks=len(actions), candidate_sha256=hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "design", "robot", "output"):
        cli.add_argument(field, type=Path)
    print(json.dumps(compile_windows(**vars(cli.parse_args()))))
