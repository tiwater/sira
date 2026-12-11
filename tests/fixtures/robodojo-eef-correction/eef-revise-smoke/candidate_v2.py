def run_policy(sdk, params):
    for side in ("left", "right"):
        pose = params["current_eef"][side]
        if pose["frame"] != "environment_origin" or pose["link"] != "link6":
            return {"abstain": True, "reason": "Unexpected EEF reference frame or link."}
        if len(pose["position"]) != 3 or not all(math.isfinite(v) for v in pose["position"]):
            return {"abstain": True, "reason": "Invalid measured EEF position."}
        opening = pose["gripper_opening_command"]
        if not math.isfinite(opening) or opening < 0.0 or opening > 1.0:
            return {"abstain": True, "reason": "Invalid gripper opening command."}
    left = params["current_eef"]["left"]
    right = params["current_eef"]["right"]
    x, y, z = left["position"]
    home = [0.3005, -0.3523, 0.9215]
    if any(abs(right["position"][i] - home[i]) > 0.003 for i in range(3)):
        return {"abstain": True, "reason": "Configuration differs from the verified motion prefix."}
    if left["gripper_opening_command"] < 0.95:
        return {"abstain": True, "reason": "Open-gripper prefix is not applicable; preserve the current grip."}
    if abs(x + 0.2495) <= 0.002 and abs(y + 0.3523) <= 0.002 and abs(z - 0.965) <= 0.002:
        if params["step_id"] <= 0 or params["previous_motion"] is None:
            return {"abstain": True, "reason": "Correction entry requires prior motion as well as the recorded EEF corridor; pose alone does not establish continuation."}
        if right["gripper_opening_command"] < 0.95:
            return {"abstain": True, "reason": "Right gripper command differs from the recorded correction configuration."}
        return {"arm": "left", "delta_m": [0.04, 0.0, 0.0], "grip": "open", "reason": "Replay the single verified positive-x correction from the recorded prefix endpoint; its observed result was reduced lateral separation with remaining clearance.", "verify": "Confirm open fingers move closer while retaining clearance and leaving the broom undisturbed. Pose arrival does not establish straddling or grasp. Obtain measured object alignment before any further approach."}
    if abs(x + 0.2995) > 0.002 or abs(y + 0.3523) > 0.002:
        return {"abstain": True, "reason": "Outside a verified transition entry corridor; preserve recovery progress and request measured object alignment. Do not reverse, restart, descend, or close based on pose arrival."}
    if abs(z - 0.9215) <= 0.003:
        if params["step_id"] != 0 or params["previous_motion"] is not None:
            return {"abstain": True, "reason": "Low pose after prior motion is not evidence of initial home; do not restart recovery."}
        return {"arm": "left", "delta_m": [0.0, 0.0, 0.045], "grip": "open", "reason": "Replay the verified initial lift from the measured home configuration.", "verify": "Confirm clean upward clearance with open fingers before lateral motion."}
    if 0.963 <= z <= 0.969:
        distance = min(0.05, -0.2495 - x)
        return {"arm": "left", "delta_m": [distance, 0.0, 0.0], "grip": "open", "reason": "Replay only the verified positive-x free-space transition from the recorded clearance configuration.", "verify": "Confirm clearance and open fingers. Pose arrival does not verify handle alignment or grasp; obtain object evidence before further approach."}
    return {"abstain": True, "reason": "No verified transition covers this measured pose; preserve handback state and request grounded recovery."}
