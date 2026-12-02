"""Review a registered destination during frozen simulator replay using fresh RGB."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .joint_prefix import execute


class DestinationWatch:
    def __init__(self, profile):
        self.regions = profile["regions"]
        self.channel_delta = profile["channel_delta"]
        self.fraction = profile["changed_fraction"]
        self.quorum = profile["changed_regions"]
        self.persistence = profile["consecutive"]
        if (not self.regions or not 1 <= self.quorum <= len(self.regions)
                or not 0 <= self.channel_delta < 255 or not 0 <= self.fraction < 1
                or self.persistence < 1):
            raise ValueError("Invalid destination review criteria")
        self.reference = None
        self.count = 0

    def patches(self, obs):
        image = np.asarray(obs["cam_high"])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected RGB8 overhead observation")
        result = []
        for x, y, width, height in self.regions:
            if not (0 <= x < x+width <= image.shape[1] and 0 <= y < y+height <= image.shape[0]):
                raise ValueError("Destination region outside observation")
            result.append(image[y:y+height, x:x+width].astype(np.int16))
        return result

    def __call__(self, obs):
        try:
            current = self.patches(obs)
        except (KeyError, ValueError) as exc:
            return {"continue": False, "reason": str(exc)}
        if self.reference is None:
            self.reference = current
            return {"continue": True, "reference_acquired": True}
        fractions = [float((abs(a-b).max(axis=2) > self.channel_delta).mean())
                     for a, b in zip(self.reference, current)]
        self.count = self.count+1 if sum(f > self.fraction for f in fractions) >= self.quorum else 0
        return {"continue": self.count < self.persistence, "changed_fractions": fractions,
                "consecutive_changed": self.count}


def main():
    from hybrid_rollout.robodojo.robodojo_server.protocol import RPCClient

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("skill", "profile", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--port", required=True, type=int)
    args = cli.parse_args()
    raw = args.profile.read_bytes()
    spec = json.loads(raw)
    if hashlib.sha256(args.skill.read_bytes()).hexdigest() != spec["skill_sha256"]:
        raise ValueError("Skill differs from reviewed profile")
    from functools import partial
    reviews = {}
    for phase in spec.get("phases", [spec]):
        start, end = phase["review_interval"]
        anchor = phase["reference_tick"]
        if not max(reviews, default=0) < anchor < start <= end:
            raise ValueError("Invalid destination review schedule")
        ticks = [anchor, *range(start, end+1)]
        if "motion_config" in spec:
            from .destination_motion import DestinationMotion
            motion = DestinationMotion(phase["centers"], end, spec["motion_config"])
            reviews.update({t: partial(motion.review, t) for t in ticks})
        else:
            reviews.update(dict.fromkeys(ticks, DestinationWatch(spec)))
    client = RPCClient("127.0.0.1", args.port, timeout=600)
    try:
        execute(args.skill, "dense", client, args.output, layout=spec["layout"],
                finish_at_rest=spec.get("finish_at_rest", False), review_points=reviews, review_profile_sha256=hashlib.sha256(raw).hexdigest())
    finally:
        client.close()


if __name__ == "__main__":
    main()
