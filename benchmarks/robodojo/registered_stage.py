"""Compile a later simulator grasp from a verified source pose and a recorded incident."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .joint_registration import retarget
from .object_registration import plane_projection, project
from .projected_enclosure import support_outline
from .silhouette_grasp import material_mask


def phase_start(ref, actions):
    start = int(ref["stage_start"])
    apex, close, end = (int(ref[k]) for k in ("apex", "close", "release"))
    if not (start > 0 and start % 15 == 0 and 0 < apex < close < end < len(actions)-start):
        raise ValueError("Invalid registered phase interval")
    digest = hashlib.sha256(actions[start:start+end+1].tobytes()).hexdigest()
    if digest != str(ref["stage_commands_sha256"]):
        raise ValueError("Registered phase differs from verified source commands")
    return start


def plan_phase(actions, ref, current, robot):
    start = phase_start(ref, actions)
    side = ("left", "right").index(str(ref["arm"]))
    peer_grip = (1-side)*7 + 6
    low, high = ref["required_peer_gap"]
    if not (actions[start, peer_grip] < .5 and low <= current["states"][peer_grip] <= high):
        raise ValueError("Peer gripper aperture differs from the demonstrated occupied range")
    suffix, screen = retarget(actions[start:], ref, current["cam_high"], current, robot,
                              wrist_preservation_m=float(ref["wrist_preservation_m"]))
    merged = np.concatenate((actions[:start], suffix))
    return merged, dict(**screen, peer_gap=float(current["states"][peer_grip]),
                        registered_actions_sha256=hashlib.sha256(merged.tobytes()).hexdigest())


def compile_stage(parent_path, geometry, reference_views, incident_views, spec, robot, output, *, phase_output=None):
    with np.load(parent_path, allow_pickle=False) as archive:
        parent = dict(archive)
    with np.load(geometry, allow_pickle=False) as archive:
        ref = dict(archive)
    start, apex, close, end = (spec[k] for k in ("cut", "apex", "close", "restore"))
    actions = parent["actions"]
    if (reference_views.parent.name != spec["source_episode"]
            or incident_views.parent.name != str(parent["source_episode"])
            or incident_views.parent.name != spec["target_episode"]
            or not 0 <= start < apex < close < end < len(actions)):
        raise ValueError("Stage source, incident or command interval differs")
    side = ("left", "right").index(str(ref["arm"]))
    grip = side * 7 + 6
    if actions[close-1, grip] < .5 or actions[close, grip] >= .5:
        raise ValueError("Expected a demonstrated closing transition")
    for t in range(start, end + 1):
        source_action = json.loads((reference_views.parent / f"action_{t:06}.json").read_bytes())
        if (source_action["source"] != "student" or source_action["valid"] is not True
                or source_action["step_id"] != t+1
                or not np.array_equal(source_action["executed_action"], actions[t])):
            raise ValueError("Registered stage differs from the source command phase")
    with np.load(reference_views / f"{close+1:06}.npz", allow_pickle=False) as pose:
        rotation = Rotation.from_quat(np.roll(pose["eef_quaternions_wxyz"][side], -1))
        world = pose["eef_positions"][side] + rotation.apply(ref["anchor"])
    plane = plane_projection(ref["camera"], ref["intrinsic"], world[2])
    with np.load(reference_views / f"{start:06}.npz", allow_pickle=False) as source:
        image = source["cam_high"]
    colors = cv2.cvtColor(ref["image"], cv2.COLOR_RGB2LAB)[ref["footprint"].astype(bool)]
    colors = colors[np.argsort(colors[:, 0])]
    samples = colors[(np.linspace(.1, .9, 5) * len(colors)).astype(int)]
    outline = support_outline(material_mask(image, samples), spec["source_seed"])
    if outline is None:
        raise ValueError("Missing visible body at the reference material sample")
    ref.update(footprint=outline.astype(np.uint8), image=image, world=world,
               pixel=project(plane, world[:2]), close=close-start, apex=apex-start, release=end-start)
    if spec.get("align_grasp_yaw"):
        ref["align_grasp_yaw"] = True
    if phase_output is not None:
        gap = np.asarray(spec["required_peer_gap"], dtype=float)
        if gap.shape != (2,) or not 0 <= gap[0] < gap[1] <= 1:
            raise ValueError("Expected an observed normalized peer aperture range")
        ref.update(stage_start=start, wrist_preservation_m=spec["wrist_preservation_m"],
                   stage_commands_sha256=hashlib.sha256(actions[start:end+1].tobytes()).hexdigest(),
                   required_peer_gap=gap)
        phase_start(ref, actions)
    with np.load(incident_views / f"{start:06}.npz", allow_pickle=False) as observation:
        revised, screen = retarget(actions[start:], ref, observation["cam_high"], observation, robot,
                                   wrist_preservation_m=spec["wrist_preservation_m"])
    merged = np.concatenate((actions[:start], revised))
    untouched = [i for i in range(actions.shape[1]) if not side*7 <= i < side*7+6]
    if (not np.array_equal(merged[end:], actions[end:]) or
            not np.array_equal(merged[:, untouched], actions[:, untouched])):
        raise ValueError("Revision exceeded declared arm or stage")
    parent.update(actions=merged)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **parent, stage_start=start, restore=end,
                            stage_parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest())
    if phase_output is not None:
        with phase_output.open("xb") as stream:
            np.savez_compressed(stream, **ref)
    return screen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent_path", "geometry", "reference_views", "incident_views", "spec", "robot", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--phase-output", type=Path, help="Also freeze the reviewed phase for fresh-camera replanning")
    args = vars(parser.parse_args())
    args["spec"] = json.loads(args["spec"].read_bytes())
    print(json.dumps(compile_stage(**args), indent=2))
