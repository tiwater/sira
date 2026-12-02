"""Review a simulator proposal packet and issue a bounded, request-bound choice."""
import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile



CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CHANNELS = {"left_arm_joint_state": 6, "left_ee_joint_state": 1,
            "right_arm_joint_state": 6, "right_ee_joint_state": 1}
MODES = ("fresh", "aggregate")
INTERVALS = (10, 25, 50, 100)


def joint_vector(data):
    result = {}
    for key, width in CHANNELS.items():
        values = data[key]
        if len(values) != width or any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
            raise ValueError(f"Invalid numeric proposal channel {key}")
        result[key] = values
    return result


def validate_decision(decision, *, compare_views=False):
    if decision.get("mode") not in MODES:
        raise ValueError("Unknown planning mode")
    if type(decision.get("review_after")) is not int or decision["review_after"] not in INTERVALS:
        raise ValueError("Invalid review interval")
    if not all(isinstance(decision.get(k), str) and decision[k].strip() for k in ("observation", "next_check")):
        raise ValueError("Missing observation or next check")
    fields = ["mode", "review_after", "observation", "next_check"]
    if compare_views:
        for key in ("observed_change", "prerequisite"):
            if not isinstance(decision.get(key), str) or not decision[key].strip():
                raise ValueError(f"Missing {key}")
            fields.append(key)
    return {k: decision[k] for k in fields}


def _camera_images(z, directory):
    from PIL import Image
    directory.mkdir()
    images = []
    for name in CAMERAS:
        with Image.open(io.BytesIO(z.read(name + ".png"))) as image:
            clean = Image.frombytes("RGB", image.size, image.convert("RGB").tobytes())
            path = directory / (name + ".png")
            clean.save(path)
            images.append(path)
    return images


def review_packet(packet: Path, *, include_action_contract=False, compare_views=False, worker=None):
    if worker is None:
        from .backends import invoke_backend as worker

    # Only allowlisted numeric channels, native instruction and re-encoded pixels
    # enter the model request. Archive metadata and other host fields stay local.
    packet_bytes = packet.read_bytes()
    with ZipFile(io.BytesIO(packet_bytes)) as z, TemporaryDirectory() as temp:
        data = json.loads(z.read("input.json"))
        instruction = data["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing native task instruction")
        observation = {"instruction": instruction, "reported_joints": joint_vector(data["reported_joints"]),
                       "proposals": {mode: joint_vector(data["proposals"][mode]) for mode in MODES}}
        images = []
        previous = None
        if compare_views:
            previous = data["previous_packet_sha256"]
            if previous is not None:
                if not isinstance(previous, str) or not re.fullmatch("[0-9a-f]{64}", previous):
                    raise ValueError("Invalid preceding observation digest")
                prior = packet.with_name(previous + ".zip").read_bytes()
                if hashlib.sha256(prior).hexdigest() != previous:
                    raise ValueError("Preceding observation digest mismatch")
                with ZipFile(io.BytesIO(prior)) as earlier:
                    images.extend(_camera_images(earlier, Path(temp) / "earlier"))
        images.extend(_camera_images(z, Path(temp) / "current"))
        view_description = "They show the current state. " if previous is None else "Each set follows that order. "
        prompt = (
            "Review a simulated robot's next ACT motion. Attached views are head, left wrist, right wrist, in order. "
            f"{view_description}Both modes use a fresh observation on every tick. "
            "fresh executes the first target of the newest plan; aggregate executes a smoothed target from "
            "overlapping predictions. Choose the mode until the next review. Shorten the interval near an "
            "uncertain contact or stage transition. The ee channels report gripper commands, not contact. "
            "Only describe visible evidence; mark uncertain effects unknown. Respond with just JSON containing "
            "mode (fresh or aggregate), review_after (10, 25, 50 or 100 ticks), observation and next_check "
            "(brief strings). Task and native numeric observations follow.\n" + json.dumps(observation)
        )
        if include_action_contract:
            prompt += (
                "\nHost action contract: arm channels are absolute joint angles in radians. "
                "Each ee channel is a commanded opening, clipped to [0,1], with 0 closed and 1 open. "
                "Compare both proposals to the reported joints, including opening direction and size. "
                "Choose the proposal whose concrete effect best supports the next observable prerequisite. "
                "Actual contact and object motion require fresh visual evidence."
            )
        if compare_views:
            prompt += (
                "\nThere are two sets of views, earlier then current, in the same camera order. "
                "Report the change you can actually see across them, or unknown."
                if previous else "\nThis is the first review. Report observed_change as unknown."
            )
            prompt += (
                " Include observed_change and prerequisite as brief JSON strings. "
                "Identify the next observable prerequisite for the instruction, then select the proposal "
                "that best supports it. Give a visible test of the expected effect in next_check."
            )
        result = worker("codex_cli", prompt, 150, model="gpt-6-astra", reasoning_effort="medium", images=tuple(images))
        decision = validate_decision(json.loads(result["raw_output"]), compare_views=compare_views)
    return {"compare_views": compare_views, "previous_packet_sha256": previous, "include_action_contract": include_action_contract, "packet_sha256": hashlib.sha256(packet_bytes).hexdigest(), "decision": decision,
            "generator": result["generator"], "model": result["model"], "reasoning_effort": result["reasoning_effort"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("reply", type=Path)
    args = parser.parse_args()
    result = review_packet(args.packet)
    with args.reply.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
