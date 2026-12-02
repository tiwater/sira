def run_policy(sdk, params):
    for side in ("left", "right"):
        pose = params["current_eef"][side]
        if pose["frame"] != "environment_origin" or pose["link"] != "link6":
            return {"abstain": True, "reason": "Unexpected EEF reference frame or link."}
        if not all(math.isfinite(v) for v in pose["position"]):
            return {"abstain": True, "reason": "Non-finite measured EEF position."}
    left = params["current_eef"]["left"]
    z = left["position"][2]
    if z < 0.955:
        return {
            "arm": "left",
            "delta_m": [0.0, 0.0, 0.045],
            "grip": "open",
            "reason": "Lift left gripper out of folded home pose into free workspace before visual approach.",
            "verify": "Confirm left gripper rises cleanly above table with open fingers.",
        }
    return {
        "abstain": True,
        "reason": "Left gripper cleared home pose; request bounded visual recovery toward broom handle.",
    }
