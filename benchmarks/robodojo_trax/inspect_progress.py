"""Read-only causal progress inspection on fixed-camera simulator RGB streams."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .scene_retrieval import LocalDetector


def components(image, color):
    delta = image - color
    mask = np.einsum("ijk,ijk->ij", delta, delta, dtype=np.int32) < 25**2
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return labels, stats, centers


def lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.int16)


def compatible_centers(image, color, shape):
    _, stats, centers = components(image, color)
    eligible = np.all((stats[1:, 2:] >= .65*shape) & (stats[1:, 2:] <= 1.5*shape), axis=1)
    return centers[1:][eligible]


class ProgressInspection:
    def __init__(self, reset, boxes):
        self.references = []
        image = lab(reset)
        height, width = image.shape[:2]
        for box in boxes:
            x, y, x1, y1 = np.rint(box["box"]).astype(int)
            if not (1 <= x < x1 < width-1 and 1 <= y < y1 < height-1):
                raise ValueError("Incomplete reset detection")
            cx, cy = (x+x1)//2, (y+y1)//2
            color = np.median(image[cy-1:cy+2, cx-1:cx+2], axis=(0, 1)).astype(np.int16)
            labels, stats, centers = components(image, color)
            idx = labels[cy, cx]
            left, top, w, h, area = stats[idx]
            if (idx == 0 or area < 4 or left < x-2 or top < y-2
                    or left+w > x1+3 or top+h > y1+3):
                raise ValueError("Reset color component lacks support within its detection")
            self.references.append((color, stats[idx, 2:], centers[idx]))
        if len(self.references) < 2:
            raise ValueError("Inspection requires multiple observed objects")
        self.centers = np.array([center for _, _, center in self.references])
        self.widths = np.array([max(shape[:2]) for _, shape, _ in self.references])
        self.background = []
        for color, shape, _ in self.references:
            centers = compatible_centers(image, color, shape)
            self.background.append([xy for xy in centers if np.all(
                np.linalg.norm(self.centers-xy, axis=1) > self.widths)])
        self.previous = None

    def locate(self, rgb):
        image = lab(rgb)
        candidates = []
        costs = []
        for (color, shape, center), background in zip(self.references, self.background):
            row = {}
            for xy in compatible_centers(image, color, shape):
                if any(np.linalg.norm(xy-other) < 3 for other in background):
                    continue
                index = next((j for j, other in enumerate(candidates)
                              if np.linalg.norm(other-xy) < 3), len(candidates))
                if index == len(candidates):
                    candidates.append(xy)
                row[index] = np.linalg.norm(center-xy)
            costs.append(row)
        if len(candidates) != len(self.references):
            return None
        matrix = np.array([[row.get(i, np.inf) for i in range(len(candidates))] for row in costs])
        try:
            _, order = linear_sum_assignment(matrix)
        except ValueError:
            return None
        return np.array(candidates)[order]

    def observe(self, rgb):
        positions = self.locate(rgb)
        previous, self.previous = self.previous, positions
        if previous is None or positions is None:
            return None
        if np.any(np.linalg.norm(positions-previous, axis=1) >= self.widths/4):
            return None
        displacement = np.linalg.norm(positions-self.centers, axis=1)/self.widths
        if np.any(displacement > 1) and np.any(displacement < .5):
            return positions, displacement
        return None

    def confirm(self, positions, detections):
        if len(detections) != len(positions):
            return False
        centers = np.array([np.asarray(d["box"]).reshape(2, 2).mean(axis=0) for d in detections])
        distances = np.linalg.norm(positions[:, None]-centers, axis=2)
        rows, cols = linear_sum_assignment(distances)
        return bool(np.all(distances[rows, cols] < self.widths/2))


def inspect(folder, detector, label, context):
    def read(tick):
        with np.load(folder/f"{tick:06}.npz", allow_pickle=False) as archive:
            return archive["cam_high"]

    def detect(rgb):
        hits = detector(Image.fromarray(rgb), [label, *context])
        return [box for box in hits if box["label"] == label]

    started = time.monotonic()
    reset = read(0)
    boxes = detect(reset)
    report = dict(episode=folder.parent.name, target=label, context=context, reset_boxes=boxes,
                  confirmations=[], status="no_confirmed_progress")
    try:
        monitor = ProgressInspection(reset, boxes)
    except ValueError as error:
        report.update(status="reset_abstention", reason=str(error))
    else:
        report["reset_centers"] = monitor.centers.tolist()
        ticks = sorted(int(path.stem) for path in folder.glob("*.npz") if path.stem.isdigit())
        for tick in range(2, ticks[-1]+1, 2):
            if not (folder/f"{tick:06}.npz").is_file():
                report.update(status="observation_gap", missing_tick=tick)
                break
            rgb = read(tick)
            change = monitor.observe(rgb)
            checks = report["confirmations"]
            if change is None or (checks and tick-checks[-1]["tick"] < 12):
                continue
            positions, displacement = change
            hits = detect(rgb)
            confirmed = monitor.confirm(positions, hits)
            checks.append(dict(tick=tick, matched=confirmed, detector_boxes=hits,
                               centers=positions.tolist(), displacement_in_object_widths=displacement.tolist()))
            if confirmed:
                report["status"] = "mixed_progress_visible"
                break
            if len(checks) >= 3:
                report["status"] = "confirmation_budget_exhausted"
                break
    report["elapsed_seconds"] = time.monotonic()-started
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--context", action="append", default=[])
    args = parser.parse_args()
    report = inspect(args.observations, LocalDetector(args.detector), args.label, args.context)
    report.update(detector_revision=args.detector.name, evidence="Recorded development simulator RGB, read chronologically. No actuation.")
    args.output.write_text(json.dumps(report, indent=2)+"\n")
