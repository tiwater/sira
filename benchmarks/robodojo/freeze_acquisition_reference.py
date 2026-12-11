"""Build a registered grasp reference from a visually reviewed, acknowledged native stage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .full_skill_report import report
from .object_registration import component, plane_projection, project


def freeze(directory, skill, calibration, robot, output, *, radius, max_angle, isolated, align_grasp_yaw=False):
    from hybrid_rollout.robodojo.robodojo_server.video_projection import finger_visual_anchor

    native = directory / "simulator"
    source = report(directory / "replay", native)
    if source["model_calls"] or source["native_status"] != "native_completed":
        raise ValueError("Expected a completed, acknowledged simulator reference")
    with np.load(skill, allow_pickle=False) as artifact:
        actions = artifact["actions"]
        parent = str(artifact["source_episode"])
        if str(artifact["task"]) != source["task"] or int(artifact["layout"]) != source["layout"]:
            raise ValueError("Reference task or layout differs from candidate skill")
    closed = actions[:, [6, 13]] < .5
    if closed[0].any() or not closed.any():
        raise ValueError("Expected an initially open acquisition")
    close = int(np.flatnonzero(closed.any(axis=1))[0])
    sides = np.flatnonzero(closed[close])
    if len(sides) != 1:
        raise ValueError("First closure is ambiguous")
    side = sides[0]
    releases = np.flatnonzero(~closed[close:, side])
    if not len(releases):
        raise ValueError("Missing demonstrated release")
    release = close + int(releases[0])
    episode = native / source["episode_id"]
    for tick in range(release + 1):
        row = json.loads((episode / f"action_{tick:06}.json").read_bytes())
        if (row["valid"] is not True or row["source"] != "student" or row["step_id"] != tick + 1
                or not np.array_equal(row["executed_action"], actions[tick])):
            raise ValueError("Acquisition prefix differs from acknowledged reference")
    observations = episode / "observations"
    heights = []
    for tick in range(close + 1):
        with np.load(observations / f"{tick:06}.npz", allow_pickle=False) as frame:
            heights.append(frame["eef_positions"][side, 2])
    apex = int(np.argmax(heights))
    if not 0 < apex < close:
        raise ValueError("Missing open approach apex")
    urdf = robot / "X5A.urdf"
    anchor, _ = finger_visual_anchor(urdf)
    with np.load(observations / f"{close+1:06}.npz", allow_pickle=False) as frame:
        rotation = Rotation.from_quat(np.roll(frame["eef_quaternions_wxyz"][side], -1))
        world = frame["eef_positions"][side] + rotation.apply(anchor)
    with np.load(calibration, allow_pickle=False) as data:
        camera, intrinsic = data["camera"], data["intrinsic"]
    pixel = project(plane_projection(camera, intrinsic, world[2]), world[:2])
    with np.load(observations / "000000.npz", allow_pickle=False) as frame:
        image = frame["cam_high"]
    footprint, _ = component(image, pixel, radius)
    with output.open("xb") as stream:
        np.savez_compressed(stream, source_episode=parent,
                            prefix_sha256=hashlib.sha256(skill.read_bytes()).hexdigest(),
                            reference_episode=source["episode_id"], arm=("left", "right")[side],
                            close=close, release=release, apex=apex, anchor=anchor, world=world,
                            pixel=pixel, camera=camera, intrinsic=intrinsic, image=image,
                            urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
                            footprint=footprint, max_angle_deg=max_angle,
                            **({"align_grasp_yaw": True} if align_grasp_yaw else {}),
                            **({"registration_method": "isolated_component"} if isolated else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("directory", "skill", "calibration", "robot", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--radius", type=int, required=True)
    parser.add_argument("--max-angle", type=int, required=True)
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--align-grasp-yaw", action="store_true",
                        help="Align the donor jaw axis using the observed tool rotation on the grasp plane")
    freeze(**vars(parser.parse_args()))
