"""Exercise EvidenceScene on public LIBERO depth without outcomes or object poses."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from evidencescene.spatial_state import RegisteredDepth, SceneStore, SemanticObservation


def check(recording):
    meta = json.loads(recording.with_suffix(".json").read_text())
    store = SceneStore(recording.stem)
    rows = []
    with np.load(recording, allow_pickle=False) as arrays:
        for phase in ("before", "after"):
            for camera in ("agentview", "robot0_eye_in_hand"):
                depth = arrays[f"{phase}_{camera}_depth_m"]
                # Preserve missing and out-of-uint16-range measurements as no return.
                valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
                mm = np.zeros(depth.shape, dtype=np.uint16)
                mm[valid] = np.rint(1000 * depth[valid]).astype(np.uint16)
                h, w = mm.shape
                K = np.asarray(meta[phase]["camera_intrinsics"][camera]["matrix"])
                fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
                binding = RegisteredDepth(
                    camera,
                    hashlib.sha256(K.tobytes()).hexdigest(),
                    hashlib.sha256(mm.tobytes()).hexdigest(),
                    (fx, fy, cx, cy),
                )
                view = SemanticObservation(
                    camera, phase, "depth-only", "1", w, h, (), registered_depth=binding
                )
                start = time.perf_counter_ns()
                snap = store.publish_semantics(store.snapshot().cursor, view)
                published = time.perf_counter_ns()
                points, expected = [], []
                for x, y in (
                    (0.25, 0.25),
                    (0.75, 0.25),
                    (0.5, 0.5),
                    (0.25, 0.75),
                    (0.75, 0.75),
                ):
                    u, v = int(x * w), int(y * h)
                    window = mm[v : v + 2, u : u + 2].astype(float) / 1000
                    # Distances on either side of measured surfaces are geometric controls;
                    # use four neighboring samples and a subpixel query away from boundaries.
                    zs = [window.min() - 0.05, window.max() + 0.05]
                    for i, z in enumerate(zs):
                        points.append(
                            ((u + 0.25 - cx) * z / fx, (v + 0.25 - cy) * z / fy, z)
                        )
                        enough = (
                            window.min() >= 0.1 and window.max() <= 5 and 0.1 <= z <= 5
                        )
                        expected.append(
                            "observed_free" if i == 0 and enough else "unknown"
                        )
                start_query = time.perf_counter_ns()
                result = snap.free_space_at_points(
                    camera,
                    phase,
                    points,
                    mm,
                    minimum_depth_m=0.1,
                    maximum_depth_m=5.0,
                    uncertainty_m=0.02,
                )
                elapsed = time.perf_counter_ns() - start_query
                observed = [s["status"] for s in result["samples"]]
                rows.append(
                    {
                        "phase": phase,
                        "camera": camera,
                        "expected": expected,
                        "observed": observed,
                        "bound": result["cursor"] == snap.cursor
                        and result["observation_id"] == phase
                        and result["source_id"] == camera,
                        "publish_us": (published - start) / 1000,
                        "query_us": elapsed / 1000,
                    }
                )
    return {"case": recording.stem, "samples": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("public", type=Path)
    args = p.parse_args()
    recordings = sorted(args.public.glob("*.npz"))
    if not recordings:
        p.error("No public RGB-D recordings")
    cases = [check(f) for f in recordings]
    rows = [r for c in cases for r in c["samples"]]
    pairs = [
        (a, b) for r in rows for a, b in zip(r["expected"], r["observed"], strict=True)
    ]
    counts = {f"{a}/{b}": pairs.count((a, b)) for a, b in sorted(set(pairs))}
    ok = all(r["bound"] for r in rows) and all(a == b for a, b in pairs)
    print(
        json.dumps(
            {"passed": ok, "expected/observed": counts, "cases": cases}, indent=2
        )
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
