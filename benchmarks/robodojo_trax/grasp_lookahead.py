"""Select a simulated acquisition polarity by screening its complete carry before replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .held_placement import heading_carry, robot_geometry
from .object_registration import plane_projection, project
from .pickup_trial import approach, grasp_polarity


def compile_trial(trial, incident, placement, robot, output):
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform

    run = json.loads((incident / "replay" / "pickup-outcome.json").read_bytes())
    spec = json.loads(placement.read_bytes())
    digest = hashlib.sha256(trial.read_bytes()).hexdigest()
    if (digest != run["skill_sha256"] or spec["source_episode"] != run["episode_id"]
            or run["reason"] != "bounded_pickup_ended" or "wrist_fit" not in run):
        raise ValueError("Require the reviewed wrist update and its matching placement design")
    tick = run["start_tick"] + run["bridge_ticks"]
    with np.load(incident / "simulator" / run["episode_id"] / "observations" / f"{tick:06}.npz") as data:
        obs = dict(data)
    with np.load(trial, allow_pickle=False) as data:
        skill = dict(data)
    side = str(skill.get("execution_arm", skill["arm"]))
    if spec["arm"] != side:
        raise ValueError("Placement belongs to a different arm")
    i = ("left", "right").index(side)
    joints = slice(7*i, 7*i+6)
    plane = plane_projection(skill["camera"], skill["intrinsic"], skill["grasp"][2])
    xy = project(np.linalg.inv(plane), run["match"]["pixel"]) + run["wrist_fit"]["delta_xy_m"]
    fk, guard, bounds = robot_geometry(robot, str(skill["urdf_sha256"]))
    root = transform(obs["eef_positions"][i], obs["eef_quaternions_wxyz"][i]) @ np.linalg.inv(fk.matrix(obs["states"][joints]))
    records = []
    for swap in (False, True):
        row = dict(swap=swap)
        records.append(row)
        try:
            pickup, _, _ = approach(grasp_polarity(skill, swap), obs, project(plane, xy),
                                    run["wrist_fit"]["world_yaw_rad"], robot)
            row["pickup_ticks"] = len(pickup)
            carry = heading_carry(pickup[-1, joints], lambda q: root @ fk.matrix(q), bounds, guard,
                                  skill["anchor"], np.asarray(spec["release_xyz"]), spec["yaw_delta_rad"],
                                  spec["transit_height_m"], spec["demonstrated_tilt_limit_rad"])
            row["carry_ticks"] = len(carry)
        except ValueError as exc:
            row["reason"] = str(exc)
    feasible = [row for row in records if "carry_ticks" in row]
    report = dict(episode_id=run["episode_id"], review_tick=tick, candidates=records,
                  placement_sha256=hashlib.sha256(placement.read_bytes()).hexdigest(), source_sha256=digest)
    if feasible:
        selected = min(feasible, key=lambda row: row["pickup_ticks"]+row["carry_ticks"])
        with output.open("xb") as stream:
            np.savez_compressed(stream, **dict(skill, post_review_jaw_swap=selected["swap"]))
        report["selected_swap"] = selected["swap"]
        report["trial_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "incident", "placement", "robot", "output"):
        cli.add_argument(name, type=Path)
    print(json.dumps(compile_trial(**vars(cli.parse_args())), indent=2))
