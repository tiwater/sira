"""Check an extended pickup skill against the wrist observation from a recorded trial."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .object_registration import plane_projection, project
from .pickup_trial import approach


def load_skill(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def check_extension(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("The candidate must preserve the recorded skill fields")
    for key, original in reference.items():
        proposed = candidate[key]
        if key in ("poses", "opening"):
            proposed = proposed[:len(original)]
        if not np.array_equal(original, proposed):
            raise ValueError(f"Candidate changed the recorded pickup field {key}")
    if len(candidate["poses"]) != len(candidate["opening"]):
        raise ValueError("Every candidate pose needs a gripper command")


def screen(record, simulator, reference_path, candidate_path, robot):
    trial = json.loads(record.read_bytes())["trial"]
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != trial["skill_sha256"]:
        raise ValueError("Recorded pickup skill digest mismatch")
    reference, candidate = map(load_skill, (reference_path, candidate_path))
    check_extension(reference, candidate)
    episode = trial["episode_id"]
    tick = trial["start_tick"] + trial["bridge_ticks"]
    summary = json.loads((simulator / "summary.json").read_bytes())
    if summary["episode_id"] != episode or not tick <= trial["end_tick"] == summary["step_id"]:
        raise ValueError("Recorded wrist observation and native summary disagree")
    plane = plane_projection(reference["camera"], reference["intrinsic"], reference["grasp"][2])
    match = trial["wrist_fit"]
    head_xy = project(np.linalg.inv(plane), trial["match"]["pixel"])
    pixel = project(plane, head_xy + match["delta_xy_m"])
    observation = simulator / episode / "observations" / f"{tick:06}.npz"
    with np.load(observation, allow_pickle=False) as obs:
        def plan(skill):
            return approach(skill, obs, pixel, match["world_yaw_rad"], robot)[0]

        nominal = plan(reference)
        if trial["reason"] != "bounded_pickup_ended" or len(nominal) != trial["end_tick"] - tick:
            raise ValueError("Reference continuation differs from the completed pickup")
        try:
            extended = plan(candidate)
        except ValueError as error:
            low, high = len(reference["poses"]) - 1, len(candidate["poses"]) - 1
            while high - low > 1:
                middle = (low + high) // 2
                truncated = dict(candidate, poses=candidate["poses"][:middle + 1],
                                 opening=candidate["opening"][:middle + 1])
                try:
                    plan(truncated)
                except ValueError:
                    high = middle
                else:
                    low = middle
            details = getattr(error, "details", {})
            outcome = dict(accepted=False, reason=str(error), first_rejected_frame=high,
                           link_pair=details.get("link_pair"), clearance_m=details.get("gap_m"))
        else:
            outcome = dict(accepted=True, planned_commands=len(extended))
    return dict(evidence="Recorded-state planning only", episode=episode, tick=tick,
                reference_sha256=trial["skill_sha256"],
                candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
                observation_sha256=hashlib.sha256(observation.read_bytes()).hexdigest(),
                reference_commands=len(nominal), candidate=outcome, dispatched=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "simulator", "reference", "candidate", "robot"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.record, args.simulator, args.reference, args.candidate, args.robot), indent=2))
