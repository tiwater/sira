"""Evaluate native finger contacts by acknowledged source phase after simulator replay."""
import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path


def summarize(directory, skill, phases, arm):
    from .full_skill_report import report

    read = lambda path: json.loads(path.read_bytes())
    replay, simulator = directory / "replay", directory / "simulator"
    score = report(replay, simulator)
    run = read(replay / "run.json")
    episode = run["episode_id"]
    if hashlib.sha256(skill.read_bytes()).hexdigest() != run["prefix_sha256"]:
        raise ValueError("Skill hash differs from the replay")
    starts = list(phases.values())
    names = list(phases)
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= run["source_frames"]:
        raise ValueError("Expected ordered source phases starting at zero")
    frames = []
    for path in sorted(replay.glob("intent-*.json")):
        intent = read(path)
        receipt = read(path.with_name(path.name.replace("intent", "receipt")))
        frames.extend(intent["source_frames"][:receipt["ack_count"]])
    if (frames != sorted(set(frames)) or len(frames) != score["active_skill_ticks"]
            or not frames or frames[0] < 0 or frames[-1] >= run["source_frames"]):
        raise ValueError("Acknowledged source frames differ from skill timeline")

    rows = {name: dict(ticks=0, valid_ticks=0, any_finger=Counter(), both_fingers=Counter())
            for name in names}
    seen = 0
    with (simulator / episode / "gripper_contact.jsonl").open() as stream:
        for line in stream:
            window = json.loads(line)
            seen += 1
            if window["step_id"] != seen or window["episode_id"] != episode:
                raise ValueError("Contact clock or episode drift")
            if seen > len(frames):
                continue
            frame = frames[seen - 1]
            row = rows[names[bisect_right(starts, frame) - 1]]
            row.setdefault("first_tick", seen)
            row["last_tick"] = seen
            row["ticks"] += 1
            fingers = window["arms"].get(arm, {})
            if not window["reports_valid"] or not all(fingers.get(k, {}).get("valid") for k in ("link7", "link8")):
                continue
            row["valid_ticks"] += 1
            left, right = (set(fingers[k]["objects"]) for k in ("link7", "link8"))
            row["any_finger"].update(left | right)
            row["both_fingers"].update(left & right)
    if seen != score["native_ticks"]:
        raise ValueError("Incomplete contact archive")
    return dict(episode_id=episode, native_score_100=score["native_score_100"], selector=run["preset"],
                skill_sha256=run["prefix_sha256"], active_ticks=len(frames), last_source_frame=frames[-1],
                native_ticks=seen, arm=arm, phases=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "skill", "phases"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--arm", choices=["left", "right"], required=True)
    args = cli.parse_args()
    print(json.dumps(summarize(args.directory, args.skill, json.loads(args.phases.read_bytes()), args.arm), indent=2))
