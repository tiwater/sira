"""Evaluate first-frame RGB registration against recorded closure-point proxies."""
import argparse
import json
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

from .appearance_registration import AppearanceReference


def _image(episode):
    encoded = np.frombuffer(episode["vision/cam_head/colors"][0], np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def _closure(episode, arm, anchor):
    from hybrid_rollout.robodojo.robodojo_server.action_edit_kinematics import transform

    closed = episode[f"action/{arm}_ee_joint_states"][:, 0] < 0.5
    edges = np.flatnonzero(closed[1:] & ~closed[:-1])
    if len(edges) == 0:
        raise ValueError(f"No recorded closing transition for the {arm} arm")
    frame = int(edges[0]) + 1
    pose = episode[f"state/{arm}_ee_poses"][frame]
    return frame, (transform(pose[:3], pose[3:]) @ np.r_[anchor, 1])[:3]


def _project(episode, position):
    from hybrid_rollout.robodojo.robodojo_server.video_projection import pinhole_project

    return pinhole_project(position, episode["vision/cam_head/extrinsic_matrix"][0],
                           episode["vision/cam_head/intrinsic_matrix"][()])


def evaluate(reference, cases, urdf, arm):
    from hybrid_rollout.robodojo.robodojo_server.video_projection import finger_visual_anchor

    anchor, _ = finger_visual_anchor(urdf)
    with h5py.File(reference) as episode:
        _, source = _closure(episode, arm, anchor)
        matcher = AppearanceReference(_image(episode), _project(episode, source))
    rows = []
    for path in cases:
        with h5py.File(path) as episode:
            image = _image(episode)
            start = time.monotonic()
            estimate = matcher.locate(image)
            elapsed = time.monotonic() - start
            frame, measured = _closure(episode, arm, anchor)
            label = _project(episode, measured)
            rows.append(dict(file=path.name, prediction=estimate, first_close_frame=frame,
                             proxy_pixel=label.tolist(), compute_seconds=elapsed,
                             prior_error_px=float(np.linalg.norm(label-_project(episode, source))),
                             error_px=float(np.linalg.norm(label-estimate["pixel"])) if estimate else None))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("left", "right"))
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.reference, args.cases, args.urdf, args.arm), indent=2))
