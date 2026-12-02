"""Evaluate a completed single-grasp simulator probe from contact impulses and motion receipts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from .freeze_recovered_replay import validated_dense_probe


def report(directory, skill, arm, actor):
    frozen = validated_dense_probe(directory, skill)
    episode = str(frozen["source_episode"])
    side = ("left", "right").index(arm)
    commands = frozen["actions"]
    start = int(frozen.get("suffix_start", 0))
    if not 0 <= start < len(commands):
        raise ValueError("Acquisition source boundary lies outside the acknowledged probe")
    with np.load(skill, allow_pickle=False) as archive:
        threshold = float(archive.get("closure_threshold", .5))
    if not 0 < threshold < .95:
        raise ValueError("Invalid closure threshold")
    closed = commands[start:, 7*side+6] < threshold
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    if len(starts) != 1 or not closed[-1] or starts[0] == 0:
        raise ValueError("Expected one open approach and one closed lift")
    closure = start + int(starts[0]) + 1
    expected_links = {f"/robot{side}/{k}": k for k in ("link7", "link8")}
    approach = Counter()
    grasp = []
    invalid = []
    contacts = directory / "simulator" / episode / "gripper_contact.jsonl"
    tick = 0
    with contacts.open() as stream:
        for tick, line in enumerate(stream, 1):
            window = json.loads(line)
            if window["step_id"] != tick or window["episode_id"] != episode:
                raise ValueError("Contact archive clock or episode mismatch")
            if tick <= start:
                continue
            hand = window["arms"][arm]
            valid = window["reports_valid"] and all(hand[k]["valid"] for k in ("link7", "link8"))
            if not valid:
                invalid.append(tick)
            if tick < closure:
                if valid:
                    approach.update(set(hand["link7"]["objects"]) | set(hand["link8"]["objects"]))
                continue
            heights = defaultdict(list)
            for sample in window["samples"] if valid else ():
                for pair in sample["contacts"]:
                    a, b = pair["actor0"], pair["actor1"]
                    if f"/{actor}/" in a:
                        a, b = b, a
                    finger = expected_links.get("/" + "/".join(a.split("/")[-2:]))
                    if finger and f"/{actor}/" in b and any(pair["impulse_world_Ns"]):
                        heights[finger].append(pair["position_world_m"][2])
            grasp.append(dict(tick=tick, valid=bool(valid), heights_m={k: median(v) for k, v in heights.items()}))
    if tick != len(commands):
        raise ValueError("Incomplete native contact trace")
    first = len(grasp)
    while first and len(grasp[first-1]["heights_m"]) == 2:
        first -= 1
    change = ({k: grasp[-1]["heights_m"][k] - grasp[first]["heights_m"][k] for k in ("link7", "link8")}
              if first < len(grasp) else {})
    return dict(evidence="Native simulator bounded pickup; evaluator-only finger contacts. Contact points can move on the object.",
                episode=episode, skill_sha256=str(frozen["replay_parent_sha256"]), trace_sha256=str(frozen["trace_sha256"]),
                task=str(frozen["task"]), layout=int(frozen["layout"]), ticks=tick, acquisition_start_tick=start+1, arm=arm, actor=actor, closure_tick=closure,
                invalid_ticks=invalid, approach_contacts=approach, continuous_bilateral_endpoint_ticks=len(grasp)-first,
                contact_height_change_m=change, grasp_windows=grasp)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("skill", type=Path)
    cli.add_argument("arm", choices=["left", "right"])
    cli.add_argument("actor")
    print(json.dumps(report(**vars(cli.parse_args())), indent=2))
