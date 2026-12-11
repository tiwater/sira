"""Find short visible edge crossings in annotated training videos for offline skill revision."""
import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .partial_registration import _patch_motion
from .relative_landmark import RelativeLandmarkCheck


def crossing_observation(image, rim, hsv_min, hsv_max):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_min, np.uint8), np.array(hsv_max, np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    span = rim[1]-rim[0]
    proposals = []
    for shape, center in zip(stats[1:], centers[1:]):
        width = max(shape[2:4])
        fraction = (center-rim[0]) @ span / (span @ span)
        distance = RelativeLandmarkCheck.distance(rim, center)
        if (28 <= shape[-1] <= 300 and 6 <= width <= 24 and 0 <= fraction <= 1
                and abs(distance) <= 4*width):
            proposals.append(dict(center=center.tolist(), distance_px=distance, width_px=int(width)))
    return proposals[0] if len(proposals) == 1 else None


def crossings(observations):
    outside = None
    inside = []
    hits = []
    for frame, rim, observation in observations:
        if observation is None:
            outside, inside = None, []
            continue
        row = dict(frame=frame, rim=rim.tolist(), **observation)
        d, w = row["distance_px"], row["width_px"]
        if d > w/4:
            outside, inside = row, []
            continue
        if (outside is None or frame-outside["frame"] > 18
                or np.linalg.norm(rim-outside["rim"], axis=1).max() > 3):
            outside, inside = None, []
            continue
        if d < -w/4:
            inside.append(row)
        else:
            inside = []
        if len(inside) == 2:
            hits.append(dict(before=outside, after=inside))
            outside, inside = None, []
    return hits


def screen(path, points, hsv_min, hsv_max):
    import h5py

    with h5py.File(path) as demo:
        images = demo["vision/cam_head/colors"]

        def read(t):
            with Image.open(io.BytesIO(bytes(images[t]))) as img:
                return np.array(img.convert("RGB"))

        ref = read(-1)
        edge = np.asarray(points, dtype=float)
        if edge.shape != (2, 2) or not np.isfinite(edge).all() or np.linalg.norm(edge[1]-edge[0]) < 1:
            raise ValueError("Expected two distinct visible endpoints")
        mask = np.zeros(ref.shape[:2], np.uint8)
        cv2.line(mask, tuple(edge[0].astype(int)), tuple(edge[1].astype(int)), 1, 13)
        held = np.logical_and(*[demo[f"action/{s}_ee_joint_states"][:, 0] < .5 for s in ("left", "right")])
        intervals = np.flatnonzero(np.diff(np.r_[False, held, False].astype(int))).reshape(-1, 2)
        begin, end = max(intervals, key=lambda i: i[1]-i[0], default=(0, 0))
        frames = range(begin, end, 3)
        observations = []
        for t in frames:
            image = read(t)
            try:
                mat, _, _ = _patch_motion(ref, image, mask)
            except ValueError:
                continue
            rim = edge @ mat[:, :2].T + mat[:, 2]
            observations.append((int(t), rim, crossing_observation(image, rim, hsv_min, hsv_max)))
    return dict(file=path.name, sampled_frames=len(frames), registered=len(observations),
                unique_nearby=sum(obs is not None for _, _, obs in observations),
                transitions=crossings(observations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="JSON mapping episodes to terminal edge endpoints")
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--hsv-min", nargs=3, required=True, type=int)
    parser.add_argument("--hsv-max", nargs=3, required=True, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    labels = json.loads(args.labels.read_text())["episodes"]
    rows = [screen(args.demonstrations/name, points, args.hsv_min, args.hsv_max)
            for name, points in labels.items() if name not in args.exclude]
    args.output.write_text(json.dumps(dict(rows=rows), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
