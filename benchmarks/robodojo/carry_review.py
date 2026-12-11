"""Read-only temporal review of two simulator wrist observations.

The caller owns the episode, selects the two observations and retains dispatch
authority. This adapter returns visual evidence and elapsed time.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
import urllib.error
import urllib.request

from PIL import Image


MODEL = "gemini-decision-1"
PROMPT = ("Compare earlier (left panel) and later (right panel) views from the same wrist camera. "
          "Follow the object relative to the two opposing black fingertips. In particular, an object "
          "beside closed tips has slipped, even when it is still visible. How did the grasp change?")
OPTIONS = {
    "maintained": "Object stays between the fingers in both views.",
    "lost": "Object was held earlier and is outside the fingers later.",
    "acquired": "Object was outside the fingers earlier and is held later.",
    "stayed_empty": "Neither view shows an object held between the fingertips.",
    "unclear": "Views do not resolve the change.",
}


def camera_pair(earlier, later):
    mosaic = Image.new("RGB", (800, 300))
    for index, frame in enumerate((earlier, later)):
        mosaic.paste(frame.convert("RGB").resize((400, 300)), (400*index, 0))
    encoded = io.BytesIO()
    mosaic.save(encoded, format="JPEG", quality=90)
    return encoded.getvalue()


def review_pair(jpeg, instruction, *, credential, deadline_seconds=5., opener=urllib.request.urlopen):
    if not 0 < deadline_seconds <= 5 or not instruction.strip() or not credential:
        raise ValueError("Expected an instruction, credential and deadline in (0, 5] seconds")
    start = time.monotonic()
    data = dict(model=MODEL, input=[
        dict(type="text", text=instruction),
        dict(type="image", mime_type="image/jpeg", data=base64.b64encode(jpeg).decode()),
    ], questions=dict(change=dict(type="choice", instructions=PROMPT, criteria=OPTIONS)))
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/decisions",
        data=json.dumps(data).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": credential})
    replies = Queue(maxsize=1)

    def fetch():
        try:
            with opener(request, timeout=deadline_seconds) as response:
                candidate = json.load(response)["answers"]["change"]["choice"]
            replies.put(candidate if isinstance(candidate, str) and candidate in OPTIONS else None)
        except (OSError, KeyError, TypeError, ValueError):
            replies.put(None)

    # A socket timeout applies to each read. Bound the control loop's wait for
    # the entire read-only request even when the server sends a slow response.
    Thread(target=fetch, daemon=True).start()
    try:
        choice = replies.get(timeout=max(0., deadline_seconds - (time.monotonic() - start)))
        status = "reviewed" if choice is not None else "unavailable"
    except Empty:
        choice, status = None, "deadline_exceeded"
    elapsed = time.monotonic() - start
    if elapsed > deadline_seconds:
        choice, status = None, "deadline_exceeded"
    return dict(model=MODEL, input_sha256=hashlib.sha256(jpeg).hexdigest(), choice=choice,
                status=status, elapsed_seconds=elapsed, deadline_seconds=deadline_seconds)


def carry_transitions(prior, packet, decision):
    """Find a measured closure to zero across acknowledged, continuously closed motion."""
    receipt = packet["previous_result"]
    prior_receipt = prior.get("previous_result")
    if (packet["episode_id"] != prior["episode_id"]
            or packet["step_id"] <= prior["step_id"]
            or (receipt["start_tick"], receipt["end_tick"]) != (prior["step_id"], packet["step_id"])
            or decision["request_id"] != prior["request_id"]
            or any(decision["response"][key] != receipt["response"][key]
                   for key in ("request_id", "mode", "steps", "target"))):
        raise ValueError("Carry observations do not match the executed command")
    if not prior_receipt or not receipt["correction_result"]["final_arrival_verified"]:
        return []
    if prior_receipt["end_tick"] != prior["step_id"]:
        raise ValueError("Prior carry receipt does not match the observation")
    rows = receipt["executed_gripper_closed"]
    if (len(rows) != packet["step_id"] - prior["step_id"]
            or not prior_receipt["executed_gripper_closed"]):
        raise ValueError("Carry review needs complete gripper acknowledgements")
    return [arm for arm, index in (("left", 6), ("right", 13))
            if prior_receipt["executed_gripper_closed"][-1][arm] is True
            and all(row[arm] is True for row in rows)
            and prior["current_state"][index] > 0 and packet["current_state"][index] == 0]


class CarryGate:
    """Run a bounded read-only review before dispatching the next waypoint."""

    def __init__(self, skill, *, limit, review):
        if type(limit) is not int or limit < 1:
            raise ValueError("Carry review requires a positive review budget")
        self.skill = skill
        self.digest = skill.digest
        self.remaining = limit
        self.review = review
        self.close_height = {}
        self.lifted = set()

    def __call__(self, packet, *, previous, head_axes):
        reviews = []
        if previous:
            prior, decision = previous
            transitions = carry_transitions(prior, packet, decision)
            # Require a preceding measured lift during this same closure. A
            # normal empty closure can also go from positive aperture to zero.
            candidates = [arm for arm in transitions if arm in self.lifted]
            receipt = packet["previous_result"]
            for arm in ("left", "right"):
                rows = receipt["executed_gripper_closed"]
                if not rows or not all(row[arm] is True for row in rows):
                    self.close_height.pop(arm, None)
                    self.lifted.discard(arm)
                if rows and rows[-1][arm] and receipt["correction_result"]["final_arrival_verified"]:
                    height = packet["current_eef"][arm]["position"][2]
                    if height - self.close_height.setdefault(arm, height) >= .05:
                        self.lifted.add(arm)
            for arm in candidates:
                choice = None
                if self.remaining:
                    with Image.open(wrist_path(prior, arm)) as a, Image.open(wrist_path(packet, arm)) as b:
                        jpeg = camera_pair(a, b)
                    self.remaining -= 1
                    result = self.review(jpeg, packet["instruction"])
                    if result["input_sha256"] != hashlib.sha256(jpeg).hexdigest():
                        raise ValueError("Carry review belongs to a different image pair")
                    if result["status"] == "reviewed":
                        choice = result["choice"]
                    reviews.append(dict(arm=arm, earlier_tick=prior["step_id"], later_tick=packet["step_id"],
                                        result=result))
                if choice != "maintained":
                    return dict(request_id=packet["request_id"], response=None, origin="frozen_skill",
                                skill_sha256=self.digest, recovery_calls=self.skill.calls, carry_reviews=reviews,
                                draft=dict(abstain=True, reason=f"Reconcile {arm} grasp before continuation",
                                           carry_observation=choice, handoff_requested=True))
        result = self.skill(packet, previous=previous, head_axes=head_axes)
        if reviews:
            result["carry_reviews"] = reviews
        return result


def wrist_path(packet, arm):
    camera = f"cam_{arm}_wrist"
    description, = [item for item in packet["images"] if item["camera"] == camera]
    path = Path(description["path"]).resolve(strict=True)
    observation = Path(packet["observation_path"]).resolve(strict=True)
    if path != observation.parent / (camera + ".png"):
        raise ValueError("Wrist image does not belong to the observation")
    return path
