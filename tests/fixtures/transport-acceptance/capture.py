"""Record only public observation fields before and after the frozen Object policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks import libero_joint_grounding as pilot

CAMERAS = ("agentview", "robot0_eye_in_hand")


def case_id(task, layout):
    return hashlib.sha256(f"libero-swap/{task}/{layout}".encode()).hexdigest()[:16]


def snapshot(obs):
    arrays = {key: obs[key].copy() for c in CAMERAS for key in (c, c + "_depth_m")}
    calibration = {k: obs[k] for k in ("camera_intrinsics", "camera_poses")}
    return arrays, calibration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument(
        "--regression-packets",
        type=Path,
        help="Replay the previous eight Object 30/31 cases using frozen public first-frame proposals",
    )
    args = p.parse_args()
    public = args.out / "public"
    public.mkdir(parents=True, exist_ok=False)
    packets = (
        json.loads(args.regression_packets.read_text())
        if args.regression_packets
        else None
    )

    class Recorder(pilot.IdentityGroundedHost):
        def __init__(self, *params):
            super().__init__(*params)
            self.initial = snapshot(self.obs)

        def identify(self, image):
            if packets is None:
                return super().identify(image)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            return packets[self.obs["instruction"]][digest]

    def export(host, task, layout):
        ident = case_id(task, layout)
        arrays = {}
        meta = {"instruction": host.obs["instruction"]}
        for phase, (images, calibration) in (
            ("before", host.initial),
            ("after", snapshot(host.obs)),
        ):
            arrays.update({f"{phase}_{k}": v for k, v in images.items()})
            meta[phase] = calibration
        np.savez_compressed(public / f"{ident}.npz", **arrays)
        (public / f"{ident}.json").write_text(json.dumps(meta, indent=2) + "\n")

    tasks, layouts = (
        ((0, 1, 4, 5), ("32", "33"))
        if packets is None
        else ((2, 3, 8, 9), ("30", "31"))
    )
    pilot.main(
        [
            "--out",
            str(args.out / "run"),
            "--identity-references",
            str(args.references),
            "--tasks",
            *[f"libero_object_{i}" for i in tasks],
            "--layouts",
            *layouts,
        ],
        bound_owner=Recorder,
        observe_end=export,
    )


if __name__ == "__main__":
    main()
