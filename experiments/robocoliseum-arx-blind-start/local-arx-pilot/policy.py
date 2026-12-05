def run_policy(mcp, params):
    joints = params["right_arm"]
    delta = params["delta_rad"]
    opening = params["opening"]
    if len(delta) != 6 or not all(math.isfinite(x) for x in delta):
        raise ValueError("expected six finite joint increments")
    if not math.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError("opening must be finite and between zero and one")
    return {
        "right_arm": [q + max(-0.30, min(0.30, step)) for q, step in zip(joints, delta)],
        "opening": opening,
    }
