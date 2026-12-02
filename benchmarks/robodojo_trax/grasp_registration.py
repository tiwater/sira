"""Development-only first-grasp registration for a frozen EEF demonstration.

The host owns the RGB view and robot state. Registration uses training camera
calibration and proposes a horizontal displacement at the demonstrated grasp
height. This motion prior supplies no measured object pose or contact state.
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .appearance_registration import AppearanceReference
from .demonstration import ARMS


def first_grasp(plan):
    waypoints = plan["waypoints"]
    for previous, current in zip(waypoints, waypoints[1:]):
        closing = [side for side in ARMS if not previous["arms"][side]["gripper_closed"]
                   and current["arms"][side]["gripper_closed"]]
        if len(closing) > 1:
            raise ValueError("Simultaneous first grasps need separate references")
        if closing:
            return closing[0], current["frame"]
    raise ValueError("The demonstration has no first closure")


def compile_reference(demo, plan, urdf, output):
    import h5py
    from .evaluate_registration import _closure, _image, _project
    from hybrid_rollout.robodojo.robodojo_server.video_projection import finger_visual_anchor

    h = hashlib.sha256()
    with demo.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != plan["source_sha256"]:
        raise ValueError("Training demonstration differs from the waypoint source")
    arm, closure = first_grasp(plan)
    anchor, _ = finger_visual_anchor(urdf)
    with h5py.File(demo) as f:
        tick, grasp = _closure(f, arm, anchor)
        if tick != closure:
            raise ValueError("Training and waypoint closure frames differ")
        pixel = _project(f, grasp)
        x, y = np.rint(pixel).astype(int)
        image = _image(f)
        margin = 40
        patch = image[y-margin:y+margin+1, x-margin:x+margin+1]
        if patch.shape != (81, 81, 3):
            raise ValueError("Incomplete training appearance patch")
        with output.open("xb") as stream:
            np.savez_compressed(stream, patch=patch, source_sha256=h.hexdigest(), arm=arm,
                                closure=tick, grasp=grasp, image_shape=image.shape,
                                camera=f["vision/cam_head/extrinsic_matrix"][0],
                                intrinsic=f["vision/cam_head/intrinsic_matrix"][()])


def approach_weight(frame, close, end, aligned_by):
    if not 0 < aligned_by <= close:
        raise ValueError("Alignment endpoint must fall within the open approach")
    if frame <= close:
        return min(1., frame / aligned_by)
    return (end - frame) / (end - close)


def register(plan, reference, image, *, aligned_by=None, candidate=None):
    with np.load(reference, allow_pickle=False) as data:
        arm, close = first_grasp(plan)
        if (str(data["source_sha256"]) != plan["source_sha256"] or str(data["arm"]) != arm
                or int(data["closure"]) != close or tuple(data["image_shape"]) != image.shape):
            raise ValueError("Observation or reference does not match the frozen skill")
        patch = data["patch"]
        match = candidate
        if match is None:
            matcher = AppearanceReference(patch, (patch.shape[1]//2, patch.shape[0]//2))
            match = matcher.locate(image)
        if match is None:
            raise ValueError("The initial view supplied no registration candidate")
        camera, intrinsic, grasp = data["camera"], data["intrinsic"], data["grasp"]
        cv_ray = np.linalg.solve(intrinsic, [*match["pixel"], 1.0])
        ray = camera[:3, :3] @ (cv_ray * [1, -1, -1])
        if abs(ray[2]) < 1e-6:
            raise ValueError("View ray is parallel to the demonstrated grasp plane")
        depth = (grasp[2] - camera[2, 3]) / ray[2]
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError("Invalid intersection with demonstrated grasp plane")
        delta = camera[:3, 3] + depth * ray - grasp
    # Return to the original coordinated path by the next grip event on either
    # arm. This preserves later handover and placement targets.
    points = plan["waypoints"]
    later = [b["frame"] for a, b in zip(points, points[1:]) if b["frame"] > close and any(
        a["arms"][side]["gripper_closed"] != b["arms"][side]["gripper_closed"] for side in ARMS)]
    end = later[0] if later else points[-1]["frame"]
    for point in points:
        frame = point["frame"]
        if frame > end:
            break
        weight = approach_weight(frame, close, end, close if aligned_by is None else aligned_by)
        target = point["arms"][arm]
        target["position"] = (np.asarray(target["position"]) + weight * delta).tolist()
    return dict(arm=arm, close_frame=close, restore_frame=end, candidate=match,
                proposed_shift_m=delta.tolist(), height_source="training_closure_proxy")


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("demo", "plan", "urdf", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compile_reference(args.demo, json.loads(args.plan.read_text()), args.urdf, args.output)
