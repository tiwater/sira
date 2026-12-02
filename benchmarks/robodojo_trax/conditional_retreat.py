"""Evaluate a frozen, observation-gated retreat in a native simulator development run."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from .destination_motion import DestinationMotion
from .joint_prefix import execute


def validate_branch(actions, prefix, trigger, previous, settle):
    if not (0 < previous < trigger <= len(prefix) and settle >= 0):
        raise ValueError("Invalid retreat interval")
    reverse = prefix[previous-1:trigger-1][::-1]
    expected = np.concatenate([prefix[:trigger], reverse, np.repeat(reverse[-1:], settle, axis=0)])
    if (not np.array_equal(actions, expected)
            or np.any(prefix[previous-1:trigger, [6, 13]] != prefix[trigger-1, [6, 13]])):
        raise ValueError("Retreat must retrace the verified commands with unchanged grippers")


def main():
    from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("skill", "profile", "prefix", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--port", type=int, required=True)
    args = cli.parse_args()
    raw = args.profile.read_bytes()
    spec = json.loads(raw)
    watch = spec["watch"]
    if (hashlib.sha256(args.skill.read_bytes()).hexdigest() != spec["skill_sha256"]
            or hashlib.sha256(args.prefix.read_bytes()).hexdigest() != watch["skill_sha256"]):
        raise ValueError("Retreat or nominal skill differs from the profile")
    trigger = spec["trigger"]
    with np.load(args.skill, allow_pickle=False) as branch, np.load(args.prefix, allow_pickle=False) as parent:
        validate_branch(branch["actions"], parent["actions"], trigger,
                        spec["retreat_to_previously_executed_tick"], spec["settle_ticks"])
    phase, = watch["phases"]
    start, end = phase["review_interval"]
    if not 0 < phase["reference_tick"] < start <= trigger <= end:
        raise ValueError("Recovery boundary outside observed carry")
    gripper = {"left": 6, "right": 13}[spec["arm"]]
    motion = DestinationMotion(phase["centers"], end, watch["motion_config"])

    def check(tick, observation):
        result = motion.review(tick, observation)
        if tick == trigger:
            opening = float(observation["states"][gripper])
            result.update(recovery_entry=True, observed_gripper_opening=opening)
            result["continue"] = bool(0 <= opening < spec["observed_opening_limit"]
                                      and result.get("consecutive_displaced", 0) >= watch["motion_config"]["persistence"])
        return result

    ticks = [phase["reference_tick"], *range(start, trigger+1)]
    client = RPCClient("127.0.0.1", args.port, timeout=600)
    try:
        execute(args.skill, "dense", client, args.output, layout=watch["layout"],
                review_points={t: partial(check, t) for t in ticks},
                review_profile_sha256=hashlib.sha256(raw).hexdigest())
    finally:
        client.close()


if __name__ == "__main__":
    main()
