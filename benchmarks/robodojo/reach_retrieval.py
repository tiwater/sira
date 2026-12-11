"""Rank frozen demonstrated grasps from a public RGB view and measured wrist poses.

The projection ranks candidates for review. The native host owns reachability,
collision checks and actuation. The ranker does not dispatch motions.
"""
import argparse
import json
from math import dist
from pathlib import Path

import cv2
import numpy as np

from .appearance_registration import AppearanceReference
from .demonstration import rotation


def rank_grasps(library, scene, fingertips):
    rows = []
    for path in sorted(library.glob("[0-9][0-9].json")):
        info = json.loads(path.read_bytes())
        source = cv2.imread(str(path.with_suffix(".jpg")))
        if source is None or source.shape != scene.shape:
            raise ValueError("Source and current camera views must share their calibration and size")
        x, y = np.rint(info["pixel"]).astype(int)
        if not (40 <= x < source.shape[1] - 40 and 40 <= y < source.shape[0] - 40):
            continue
        patch = source[y-40:y+41, x-40:x+41]
        hit = AppearanceReference(patch, (40, 40)).locate(scene)
        if hit is None:
            continue
        distances = {arm: dist(uv, hit["pixel"]) for arm, uv in fingertips.items()}
        rows.append(dict(**info, match=hit, reach_px=distances, nearest_arm=min(distances, key=distances.get),
                         shift_px=dist(info["pixel"], hit["pixel"])))
    return sorted(rows, key=lambda row: (row["nearest_arm"] != row["arm"], row["shift_px"]))


def main():
    from hybrid_rollout.robodojo.robodojo_server.video_projection import finger_visual_anchor, pinhole_project

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "observation_dir", "camera_reference", "urdf", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    obs = json.loads((args.observation_dir / "observation.json").read_bytes())
    if obs["step_id"] != 0:
        raise ValueError("Skill selection requires an episode reset")
    anchor, _ = finger_visual_anchor(args.urdf)
    with np.load(args.camera_reference, allow_pickle=False) as data:
        points = {}
        for arm, pose in obs["current_eef"].items():
            if pose["frame"] != "environment_origin" or pose["link"] != "link6":
                raise ValueError("Unsupported host pose frame")
            point = np.asarray(pose["position"]) + rotation(pose["quaternion_wxyz"]).apply(anchor)
            points[arm] = pinhole_project(point, data["camera"], data["intrinsic"]).tolist()
    scene = cv2.imread(str(args.observation_dir / "cam_high.png"))
    rows = rank_grasps(args.library, scene, points)
    with args.output.open("x") as stream:
        json.dump(dict(reset_fingertip_pixels=points, candidates=rows), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
