"""Gate a frozen simulator continuation on current local camera observations."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .collection_order import confirm_edge, select_collection_step
from .eef_development import save_new
from .joint_prefix import execute
from .partial_registration import _patch_motion
from .projected_enclosure import support_outline


def observe(rgb, reference, spec, available):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    hue, tolerance, saturation, value = spec["support_color"]
    hue_distance = np.abs((h.astype(int) - hue + 90) % 180 - 90)
    material = (hue_distance <= tolerance) & (s > saturation) & (v > value)
    outline = support_outline(material, spec["support_seed"])
    lo, hi = spec["support_area"]
    if outline is not None and not lo <= outline.sum() <= hi:
        outline = None
    mask = cv2.inRange(hsv, np.uint8(spec["object_hsv_min"]), np.uint8(spec["object_hsv_max"]))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    x0, y0, x1, y1 = spec["workspace_box"]
    lo, hi = spec["object_area"]
    footprints = [labels==i for i, (shape, (x, y)) in enumerate(zip(stats, centers))
                  if i and lo<=shape[-1]<=hi and x0<x<x1 and y0<y<y1]
    try:
        mat, _, _ = _patch_motion(reference["rgb"], rgb, reference["mask"])
        edge = reference["edge"] @ mat[:, :2].T+mat[:, 2]
        method = "patch"
    except ValueError:
        edge = confirm_edge(outline, reference["edge"])
        method = "outline" if edge is not None else "unresolved"
    decision = select_collection_step(outline, footprints, spec["expected_count"], edge,
                                      skills_available=available)
    return dict(**decision, edge_method=method, visible_regions=len(footprints))


def continuation(observation, reference, spec, gate):
    decision = observe(observation["cam_high"], reference, spec, gate["available"])
    center = decision.get("center_px")
    error = None if center is None else float(np.linalg.norm(np.subtract(center, gate["target_px"])))
    allow = (decision["step"] == gate["expected"] and decision.get("enclosed")==gate["enclosed"]
             and error is not None and error <= gate["max_target_error_px"])
    return {**decision, "continue": allow, "target_error_px": error,
            "camera_sha256": hashlib.sha256(observation["cam_high"].tobytes()).hexdigest()}


def main():
    from functools import partial
    from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prefix", "profile", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    profile_bytes = args.profile.read_bytes()
    profile_digest = hashlib.sha256(profile_bytes).hexdigest()
    spec = json.loads(profile_bytes)
    path = args.profile.parent/spec["reference"]
    for source, expected in [(path, spec["reference_sha256"]), (args.prefix, spec["prefix_sha256"])]:
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen collection review input differs from the declared version")
    with np.load(path, allow_pickle=False) as data:
        ref = dict(data)
    reviews = {int(t): partial(continuation, reference=ref, spec=spec, gate=gate)
               for t, gate in spec["reviews"].items()}
    client = RPCClient("127.0.0.1", args.port, timeout=600)
    try:
        execute(args.prefix, "dense", client, args.output, layout=spec["layout"],
                finish_at_rest=True, review_points=reviews, review_profile_sha256=profile_digest)
        save_new(args.output/"review-profile.json", dict(sha256=profile_digest, profile=spec))
    finally:
        client.close()


if __name__ == "__main__":
    main()
