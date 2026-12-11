def run_policy(sdk, params):
    measured = params["measured"]
    proposal = params["proposal"]
    result = dict(proposal)
    for key in ("left_arm_joint_state", "right_arm_joint_state"):
        delta = [target - current for target, current in zip(proposal[key], measured[key])]
        largest = max(abs(value) for value in delta)
        if largest > 0.12:
            scale = 0.12 / largest
            result[key] = [current + scale * step for current, step in zip(measured[key], delta)]
    return result
