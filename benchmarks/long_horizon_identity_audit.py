"""Post-run evaluator diagnostics. No operator snapshots are exposed to the perception owner."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def trials(root):
    episodes = {}
    for reset in root.glob("native/*/sim/reset.json"):
        meta = read(reset)
        key = meta["collection"], meta["task"], meta["layout_id"]
        if key in episodes:
            raise ValueError(f"Multiple resets for {key}")
        episodes[key] = reset.parent, meta
    for f in sorted(root.glob("*.json")):
        row = read(f)
        sim, meta = episodes[row["collection"], row["task"], row["layout"]]
        yield row, sim, meta


def public_packets(root):
    packets = {}
    for row, sim, meta in trials(root):
        for detection in row["detections"]:
            if "packet" in detection:
                group = packets.setdefault(meta["instruction"], {})
                digest = detection["image_sha256"]
                if "wrist_sha256" in detection:
                    digest += "/" + detection["wrist_sha256"]
                if digest in group and group[digest] != detection["packet"]:
                    raise ValueError("Ambiguous public perception export")
                group[digest] = detection["packet"]
        # A timed-out read produced no packet. Preserve the unavailable observation
        # at the exact final public RGB frame so both replay arms retain the failure.
        error = (row.get("error") or "").removeprefix("RuntimeError: MCP error: ")
        if error.startswith("codex exec timed out after "):
            import numpy as np

            with np.load(sim / meta["episode_id"] / "live.npz") as views:
                cameras = ["agentview"] + (
                    ["robot0_eye_in_hand"] if row.get("wrist_view") else []
                )
                digest = "/".join(
                    hashlib.sha256(views[c].tobytes()).hexdigest() for c in cameras
                )
            group = packets.setdefault(meta["instruction"], {})
            if digest in group:
                raise ValueError("Timed-out request conflicts with another packet")
            group[digest] = {"public_perception_timeout": error}
    return packets


def collect(root):
    rows = []
    for row, sim, meta in trials(root):
        goal = Path(meta["bddl"]).read_text().partition("(:goal")[2]
        pairs = re.findall(
            r"\(In\s+(\w+)\s+(\w+)_contain_region\)", goal, re.IGNORECASE
        )
        if not pairs or len({b for _, b in pairs}) != 1:
            raise ValueError("This diagnostic requires a common containment goal")
        container = pairs[0][1]
        desired = {a for a, _ in pairs}
        initial = read(sim / "private_initial_state.json")["objects"]
        final = read(sim / "private_final_state.json")["objects"]
        motion = []
        for obj in sorted(initial.keys() - {container}):
            start = math.dist(
                initial[obj]["position_m"][:2], initial[container]["position_m"][:2]
            )
            end = math.dist(
                final[obj]["position_m"][:2], final[container]["position_m"][:2]
            )
            motion.append(
                {
                    "object": obj,
                    "requested": obj in desired,
                    "initial_xy_distance_m": round(start, 4),
                    "final_xy_distance_m": round(end, 4),
                    "toward_container_10cm": start - end >= 0.1,
                }
            )
        outcome = read(sim / "evaluation_outcome.json")
        if outcome != row["outcome"]:
            raise ValueError("Receipt disagrees with the native evaluator")
        rows.append(
            {
                "task": row["task"],
                "layout": row["layout"],
                "native_score": outcome["native_score"],
                "native_steps": outcome["native_control_steps"],
                "policy_result": row["result"],
                "policy_error": row["error"],
                "objects": motion,
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--public-packets",
        action="store_true",
        help="Export only public perception packets for paired replay",
    )
    args = p.parse_args()
    print(
        json.dumps(
            public_packets(args.root) if args.public_packets else collect(args.root),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
