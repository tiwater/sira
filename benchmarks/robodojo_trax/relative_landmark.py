"""Read-only comparison of a visible object's center relative to an oriented image edge."""
import numpy as np

from .inspect_progress import components, lab, compatible_centers
from .partial_registration import _patch_motion


class RelativeLandmarkCheck:
    def __init__(self, reference, mask, edge, object_pixel):
        self.reference = reference
        self.mask = mask
        self.edge = np.asarray(edge, dtype=float)
        if self.edge.shape != (2, 2) or np.linalg.norm(self.edge[1]-self.edge[0]) < 1:
            raise ValueError("Expected two distinct edge landmarks")
        x, y = np.rint(object_pixel).astype(int)
        height, width = reference.shape[:2]
        if not (1 <= x < width-1 and 1 <= y < height-1):
            raise ValueError("Expected a visible reference object")
        appearance = lab(reference)
        self.color = np.median(appearance[y-1:y+2, x-1:x+2], axis=(0, 1)).astype(np.int16)
        labels, stats, centers = components(appearance, self.color)
        index = labels[y, x]
        if not index or stats[index, 4] < 4:
            raise ValueError("Reference object lacks color support")
        self.shape = stats[index, 2:]
        self.center = centers[index]
        self.width = max(self.shape[:2])
        self.reference_distance = self.distance(self.edge, self.center)
        if abs(self.reference_distance) <= self.width/4:
            raise ValueError("Reference center too close to boundary")

    @staticmethod
    def distance(edge, center):
        dx, dy = edge[1]-edge[0]
        return float(np.dot(center-edge[0], [dy, -dx])/np.hypot(dx, dy))

    def compare(self, image):
        try:
            mat, _, _ = _patch_motion(self.reference, image, self.mask)
        except ValueError as error:
            return dict(status="unknown", reason=str(error))
        edge = self.edge @ mat[:, :2].T + mat[:, 2]
        predicted = mat[:, :2] @ self.center + mat[:, 2]
        scale = np.linalg.norm(mat[:, 0])
        width = self.width * scale
        candidates = compatible_centers(lab(image), self.color,
                                        self.shape * [scale, scale, scale**2])
        nearby = [xy for xy in candidates if np.linalg.norm(xy-predicted) <= 2*width]
        if len(nearby) != 1:
            return dict(status="unknown", reason="Expected one visible object near the reference position",
                        candidates=len(nearby))
        distance = self.distance(edge, nearby[0])
        if abs(distance) <= width/4:
            status = "unknown"
        elif distance*self.reference_distance < 0:
            status = "opposite_side"
        else:
            status = "same_side"
        return dict(status=status, signed_center_distance_px=distance, center_px=nearby[0].tolist(),
                    edge_px=edge.tolist())


def main():
    import argparse
    import json
    from pathlib import Path
    from time import perf_counter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="NPZ containing rgb, mask, edge, object_pixel")
    parser.add_argument("observation", type=Path, help="Recorded simulator NPZ containing cam_high")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.reference, allow_pickle=False) as f:
        check = RelativeLandmarkCheck(f["rgb"], f["mask"], f["edge"], f["object_pixel"])
    with np.load(args.observation, allow_pickle=False) as f:
        image = f["cam_high"]
    start = perf_counter()
    result = check.compare(image)
    result.update(seconds=perf_counter()-start, reference_signed_distance_px=check.reference_distance,
                  reference_width_px=int(check.width), observation=args.observation.name,
                  episode=args.observation.parent.parent.name,
                  evidence="Recorded simulator RGB. One local object-center relation. No actuation.")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
