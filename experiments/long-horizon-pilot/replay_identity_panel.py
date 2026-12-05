"""Matched native ablation using only the control's public, image-keyed perception packets."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks import libero_joint_grounding as pilot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-packets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--layouts",
        type=int,
        nargs="+",
        help="Override the chosen panel's swap layouts",
    )
    panel_type = p.add_mutually_exclusive_group()
    panel_type.add_argument("--release-study", action="store_true")
    panel_type.add_argument("--long-release-study", action="store_true")
    p.add_argument(
        "--destination-requery",
        choices=("available", "unavailable"),
        help="Measure dependence on a new destination lookup after the first release",
    )
    p.add_argument(
        "--command-control",
        action="store_true",
        help="Reproduce the immediate-return control with the same frozen perception",
    )
    args = p.parse_args()
    if args.destination_requery and not args.long_release_study:
        p.error("--destination-requery requires the two-view Long panel")
    packets = json.loads(args.public_packets.read_text())

    class Replay(pilot.IdentityGroundedHost):
        def perceive(self, image, prompt, reference=None, wrist=None):
            if self.independent or reference is not None:
                raise ValueError("Paired control observations only")
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if self.wrist_enabled:
                other = self.obs[self.wrist_camera]
                digest += "/" + hashlib.sha256(other.tobytes()).hexdigest()
            # With the same first command sequence the fixed camera must reproduce the exact frame.
            result = packets[self.obs["instruction"]][digest]
            if self.bindings and args.destination_requery:
                self.detections.append(
                    {
                        "step": self.obs["step_id"],
                        "requested": "fresh_destination",
                        "frame_pair_sha256": digest,
                        "availability": args.destination_requery,
                    }
                )
                if args.destination_requery == "unavailable":
                    return None
            if isinstance(result, dict) and "public_perception_timeout" in result:
                raise TimeoutError(result["public_perception_timeout"])
            if not self.bindings or result is None:
                return result
            return result["destination"]

    if args.release_study:
        panel = [
            "--tasks",
            "libero_object_2",
            "libero_object_3",
            "libero_object_8",
            "libero_object_9",
            "--release",
            "command" if args.command_control else "final",
            "--layouts",
            "26",
            "27",
        ]
    elif args.long_release_study:
        panel = [
            "--wrist-view",
            "--release",
            "command" if args.command_control else "final",
            "--layouts",
            "28",
            "29",
        ]
    else:
        panel = ["--release", "command", "--layouts", "16", "17", "18", "19"]
    if args.layouts:
        panel = panel[: panel.index("--layouts") + 1] + list(map(str, args.layouts))
    pilot.main([*panel, "--out", str(args.out)], bound_owner=Replay)


if __name__ == "__main__":
    main()
