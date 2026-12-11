"""Compare single-view and rotation-consensus registration on labeled recorded images."""

import argparse
import io
import json
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
from PIL import Image

from .partial_registration import reacquire, reacquire_rotated


def evaluate(source, mask, points, target, expected, angles):
    started = perf_counter()
    try:
        baseline = [reacquire(source, target, mask, xy)["pixel"] for xy in points]
    except ValueError:
        baseline = None
    baseline_seconds = perf_counter() - started
    started = perf_counter()
    result = reacquire_rotated(source, target, mask, points, angles)
    rotation_seconds = perf_counter() - started

    def error(proposal):
        if proposal is None:
            return None
        return float(np.linalg.norm(np.asarray(proposal) - expected, axis=1).max())

    return dict(angles_deg=result["matched_angles"], consensus=result["pixels"],
                max_endpoint_error_px=error(result["pixels"]),
                unrotated_max_endpoint_error_px=error(baseline),
                baseline_seconds=baseline_seconds, rotation_seconds=rotation_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="NPZ with source RGB, patch mask and annotated landmarks")
    parser.add_argument("labels", type=Path)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.reference, allow_pickle=False) as archive:
        source, mask, points = (archive[key] for key in ("rgb", "mask", "points"))
    labels = json.loads(args.labels.read_text())
    angles = list(range(-45, 46, 5))
    rows = []
    for name, expected in labels["episodes"].items():
        with h5py.File(args.demonstrations / name) as demo:
            encoded = bytes(demo["vision/cam_head/colors"][-1])
        with Image.open(io.BytesIO(encoded)) as image:
            target = np.asarray(image.convert("RGB"))
        row = evaluate(source, mask, points, target, np.asarray(expected), angles)
        rows.append(dict(file=name, **row))
    result = dict(evidence="Recorded training terminal RGB. Labels used only to measure endpoint error. "
                  "Timings cover offline CPU image processing and exclude file I/O.",
                  angles_deg=angles, agreement_px=4, endpoint_tolerance_px=labels["endpoint_tolerance_px"],
                  rows=rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
