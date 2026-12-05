"""Simulator-only bounded translation draft for ESI's GPTOnlyTools.act interface.

The perception owner supplies RGB. The host supplies measured link6 poses and
owns IK, collision checks, actuation and receipts. TRAX binds one correction to
the current request. Never reuse a response after timeout or uncertain execution.
"""
import json
import math

from sira.backends import invoke_backend

ARMS = ("left", "right")


def review(images, instruction, *, head_axes=None, previous_check=None, worker=invoke_backend):
    if len(images) not in (3, 6):
        raise ValueError("Expected one or two synchronized camera triplets")
    sequence = ("Earlier triplet first, current triplet second. " if len(images) == 6 else "")
    prompt = (
        "Review the simulator images in head, left-wrist, right-wrist order. " + sequence +
        "Select a single short corrective motion supported by the images for this instruction: "
        + instruction +
        ". Respond only in JSON with arm (left/right), delta_m (three finite environment-origin "
        "xyz translations, positive z up, vector length at most 0.05 m), grip (open/closed), "
        "reason (visible evidence), and verify (what to check in the next observation). "
        "If a change in orientation is supported by the images, include rotation_rad, a three-component "
        "axis-angle vector in environment coordinates of length at most 0.35 radians. Otherwise omit it. "
        "When the images cannot ground a direction or identify a required target, return "
        "abstain=true and describe which missing observation prevents a grounded correction. No joint trajectory is available."
    )
    if previous_check is not None:
        prompt += (" First assess the preceding correction using the earlier and current images. "
                   "Include observed_result (met, unmet, or unknown) plus result_evidence. "
                   "A gripper command or host pose arrival does not establish object contact. "
                   "Preceding visual check: " + json.dumps(previous_check))
    if head_axes is not None:
        # Public robot/camera calibration. Each direction is expressed in the
        # environment frame; no object coordinates enter the review.
        for axis in ("image_right", "image_up", "optical_forward"):
            vector = head_axes[axis]
            if len(vector) != 3 or abs(math.hypot(*vector) - 1) > 1e-4 or not all(math.isfinite(x) for x in vector):
                raise ValueError("Invalid camera axis")
        prompt += " Nominal head camera directions in environment xyz (not a depth measurement): " + json.dumps(
            {axis: head_axes[axis] for axis in ("image_right", "image_up", "optical_forward")})
    reply = worker("codex_cli", prompt, 150, model="gpt-6-astra",
                   reasoning_effort="medium", images=tuple(images))
    return json.loads(reply["raw_output"])


def bind(request, draft):
    if not isinstance(request.get("request_id"), str) or not request["request_id"].strip():
        raise ValueError("Missing current observation identity")
    if not isinstance(draft.get("reason"), str) or not draft["reason"].strip():
        raise ValueError("Missing observation evidence")
    if draft.get("abstain") is True:
        return None
    arm, delta, grip = draft["arm"], draft["delta_m"], draft["grip"]
    if arm not in ARMS or grip not in ("open", "closed"):
        raise ValueError("Unsupported arm or gripper state")
    if (not isinstance(delta, list) or len(delta) != 3 or
        any(type(x) not in (float,int) or not math.isfinite(x) for x in delta) or math.hypot(*delta) > 0.05):
        raise ValueError("Invalid translation")
    if not isinstance(draft.get("verify"), str) or not draft["verify"].strip():
        raise ValueError("Missing observable postcondition")
    rotation = draft.get("rotation_rad", [0, 0, 0])
    if (not isinstance(rotation, list) or len(rotation) != 3 or
            any(type(x) not in (float, int) or not math.isfinite(x) for x in rotation) or
            math.hypot(*rotation) > 0.35):
        raise ValueError("Invalid environment-frame rotation")
    targets = {}
    for side in ARMS:
        pose = request["current_eef"][side]
        if pose["frame"] != "environment_origin" or pose["link"] != "link6":
            raise ValueError("Unexpected host pose frame")
        position = pose["position"]
        orientation = pose["quaternion_wxyz"]
        if (len(position) != 3 or len(orientation) != 4 or
                not all(math.isfinite(v) for v in [*position, *orientation]) or
                abs(math.hypot(*orientation) - 1) > 1e-4):
            raise ValueError("Invalid measured link6 pose")
        opening = pose["gripper_opening_command"]
        if not math.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError("Invalid normalized gripper command")
        # This correction adapter issues discrete intents. A stationary partial
        # grip cannot be preserved by its command; decline this motion.
        if side != arm and 0.05 < opening < 0.95:
            return None
        if side == arm and any(rotation):
            from scipy.spatial.transform import Rotation
            measured = Rotation.from_quat([*orientation[1:], orientation[0]])
            rotated = (Rotation.from_rotvec(rotation) * measured).as_quat()
            orientation = [float(rotated[3]), *rotated[:3].tolist()]
        targets[side] = dict(position=[p + d for p,d in zip(pose["position"],delta)] if side==arm else list(pose["position"]),
                             quaternion_wxyz=list(orientation),
                             gripper_closed=grip=="closed" if side==arm else opening<=0.05)
    return dict(request_id=request["request_id"], reason=draft["reason"], mode="eef", steps=1,target=targets)


def camera_triplet(packet):
    from pathlib import Path

    observation = Path(packet["observation_path"]).resolve(strict=True)
    cameras = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    if [im["camera"] for im in packet["images"]] != list(cameras):
        raise ValueError("Expected the native ordered camera triplet")
    images = []
    for camera, desc in zip(cameras, packet["images"]):
        path = Path(desc["path"]).resolve(strict=True)
        if path != observation.parent / (camera + ".png"):
            raise ValueError("Camera path does not belong to this observation")
        images.append(path)
    return images


def review_request(packet, *, head_axes=None, previous=None, worker=invoke_backend):
    """Return a host-validatable draft; native act checks request_id again at dispatch."""
    if (packet.get("rollout_finished") is not False or packet.get("evaluation_method") != "gpt_only"
            or packet.get("next_call", {}).get("tool") != "robodojo_act"):
        raise ValueError("Expected a live EEF-only simulator observation")
    images = camera_triplet(packet)
    check = None
    if previous is not None:
        prior, decision = previous
        if (prior["episode_id"] != packet["episode_id"] or prior["step_id"] >= packet["step_id"]
                or prior["request_id"] != decision["request_id"] or decision["response"] is None):
            raise ValueError("Prior correction does not match episode history")
        images = camera_triplet(prior) + images
        check = decision["draft"]["verify"]
    draft = review(images, packet["instruction"], head_axes=head_axes, previous_check=check, worker=worker)
    if check is not None and (draft.get("observed_result") not in ("met", "unmet", "unknown")
            or not isinstance(draft.get("result_evidence"), str) or not draft["result_evidence"].strip()):
        raise ValueError("Missing review of the preceding correction")
    return {"request_id": packet["request_id"], "draft": draft, "response": bind(packet, draft)}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--head-axes", type=Path, help="Verified nominal camera basis JSON")
    args = parser.parse_args()
    packet = json.loads(args.observation.read_bytes())
    if Path(packet["observation_path"]).resolve(strict=True) != args.observation.resolve(strict=True):
        raise ValueError("Packet observation identity does not match input")
    result = review_request(packet, head_axes=json.loads(args.head_axes.read_bytes()) if args.head_axes else None)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
