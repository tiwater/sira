"""Reconcile a native finger timeout before proposing a bounded setpoint hold.

The simulator host owns finger measurements, applied setpoints, IK and pose
verification. A subsequent EEF command gets a fresh request identity. It keeps
both last acknowledged grip setpoints and the already reached wrist targets.
"""
import numpy as np
from .demonstration import ARMS, rotation


def confirmed_hold(packet, prior, decision):
    receipt = packet["previous_result"]
    motion = receipt["correction_result"]
    if motion.get("status") != "finger_stability_timeout" or not motion.get("events"):
        return None
    event = motion["events"][-1]
    issued = decision["response"]
    if (not issued or issued.get("mode") != "eef" or prior["episode_id"] != packet["episode_id"]
            or decision["request_id"] != prior["request_id"] or packet["request_id"] == prior["request_id"]
            or (receipt["start_tick"], receipt["end_tick"]) != (prior["step_id"], packet["step_id"])
            or any(issued[k] != receipt["response"][k] for k in ("request_id", "mode", "steps", "target"))
            or event.get("status") != "finger_stability_timeout"
            or motion.get("ack_rows_missing") != 0 or event.get("ack_rows_missing") != 0):
        return None
    samples = event["samples"]
    rows = receipt["executed_gripper_closed"]
    ticks = packet["step_id"] - prior["step_id"]
    if (not samples or not rows or ticks != len(rows) or receipt["executed_steps"] != ticks
            or motion["returned_ack_rows"] != ticks or len(samples) != event["executed_steps"]
            or event["returned_ack_rows"] != len(samples) or len(samples) > len(rows)
            or [s["step_id"] for s in samples] != list(range(packet["step_id"]-len(samples)+1, packet["step_id"]+1))):
        return None
    targets = issued["target"]
    parameters = motion["parameters"]
    closing = event["closing_arms"]
    if not closing or any(a not in ARMS or targets[a]["gripper_closed"] is not True for a in closing):
        return None
    fingers = np.asarray(samples[-1]["finger_positions_m"], dtype=float)
    if fingers.shape != (2, 2) or not np.isfinite(fingers).all():
        return None
    for arm in ARMS:
        target = targets[arm]
        if any(row[arm] is not target["gripper_closed"] for row in rows[-len(samples):]):
            return None
        pose = packet["current_eef"][arm]
        if pose["frame"] != "environment_origin" or pose["link"] != "link6":
            return None
        offset = np.linalg.norm(np.asarray(pose["position"])-target["position"])
        angle = (rotation(pose["quaternion_wxyz"]) * rotation(target["quaternion_wxyz"]).inv()).magnitude()
        if not (offset <= parameters["arrival_m"] and angle <= parameters["arrival_rad"]):
            return None
    return dict(request_id=packet["request_id"], mode="eef", steps=1, target=targets,
                reason="Maintain acknowledged grip setpoints at the reached poses for a fresh settling check")
