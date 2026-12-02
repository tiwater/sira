"""Review current pickup and destination observations before a simulator skill handoff."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .compose_replay import admission, composition_evidence
from .joint_prefix import execute


def continuation(observation, reference, regions, limits):
    observed = {}
    try:
        for name, region in regions.items():
            row = composition_evidence(reference, observation, region)
            observed[name] = row.pop("changed_pixel_fraction_above_20")
            observed.update(row)
        admission(observed, limits)
    except (KeyError, ValueError) as exc:
        return {"continue": False, "reason": str(exc), "observed": observed}
    return {"continue": True, "observed": observed}


def main():
    from functools import partial
    from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("skill", "profile", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    raw = args.profile.read_bytes()
    spec = json.loads(raw)
    reference = args.profile.parent / spec["reference"]
    for file, digest in [(args.skill, spec["skill_sha256"]), (reference, spec["reference_sha256"])]:
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Handoff evidence or skill differs from the frozen profile")
    with np.load(reference, allow_pickle=False) as archive:
        check = partial(continuation, reference=dict(archive), regions=spec["regions"], limits=spec["limits"])
    client = RPCClient("127.0.0.1", args.port, timeout=600)
    try:
        execute(args.skill, "dense", client, args.output, layout=spec["layout"], finish_at_rest=True,
                review_points={spec["tick"]: check}, review_profile_sha256=hashlib.sha256(raw).hexdigest())
    finally:
        client.close()


if __name__ == "__main__":
    main()
