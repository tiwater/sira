def run_policy(mcp, params):
    progress = []

    def result(status, reason):
        return {"status": status, "reason": reason, "progress": list(progress)}

    def point(value):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        for v in value:
            if type_ok(v) is False or not (-float("inf") < v < float("inf")):
                return None
        return list(value)

    def type_ok(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def locate(label):
        observation = mcp.locate(label=label)
        if isinstance(observation, dict) and observation.get("ok") is True:
            return point(observation.get("xyz"))
        return None

    def move(target, grip):
        reply = mcp.move(xyz=target, grip=grip)
        return isinstance(reply, dict) and reply.get("ok") is True

    def width(reply):
        if isinstance(reply, dict):
            w = reply.get("width")
            if type_ok(w) and 0 <= w < float("inf"):
                return w
        return None

    def near(a, b, tolerance):
        return sum((a[i] - b[i]) ** 2 for i in range(3)) <= tolerance ** 2

    instruction = params.get("instruction")
    if not isinstance(instruction, str):
        return result("stopped", "Missing English instruction.")
    if instruction.strip().lower().rstrip(".") != "pick the onion from the plate and place it in the pan":
        return result("stopped", "The live instruction differs from the supplied compilation.")

    source = locate("onion on plate")
    if source is None:
        return result("stopped", "Could not ground the onion on the plate.")
    progress.append("Located onion on plate")

    inside = locate("center of pan interior")
    if inside is None:
        return result("stopped", "Could not ground a placement point inside the pan.")
    if near(source, inside, 0.04):
        return result("stopped", "Source and destination observations overlap.")
    progress.append("Located pan interior")

    opened = width(mcp.grip(value=-1))
    if opened is None or opened <= 0.006:
        return result("stopped", "Could not establish an open jaw separation.")

    clearance = max(source[2], inside[2]) + 0.12
    above = [source[0], source[1], clearance]
    if not move(above, -1):
        return result("stopped", "Approach above the onion did not converge.")

    grasp = [source[0], source[1], source[2] - 0.015]
    if not move(grasp, -1):
        return result("stopped", "Descent to the onion did not converge.")
    closed = width(mcp.grip(value=1))
    if closed is None or closed <= 0.003 or closed >= opened - 0.002:
        return result("stopped", "Jaw closure gave no usable evidence of contact.")
    progress.append("Measured partial jaw closure at onion")

    if not move(above, 1):
        return result("stopped", "Lift did not converge.")
    lifted = locate("onion")
    state = mcp.state()
    hand = point(state.get("xyz")) if isinstance(state, dict) else None
    gap = width(state)
    if lifted is None or hand is None or gap is None:
        return result("stopped", "Could not observe both onion and gripper after lift.")
    expected = [source[i] + hand[i] - grasp[i] for i in range(3)]
    if (lifted[2] - source[2] < 0.06 or not near(lifted, expected, 0.025)
            or abs(gap - closed) > 0.005):
        return result("stopped", "Onion displacement and jaw measurements did not corroborate pickup.")
    progress.append("Observed onion move with the lift")

    over_pan = [inside[0], inside[1], clearance]
    if not move(over_pan, 1):
        return result("stopped", "Transport above the pan did not converge.")
    carried = locate("onion")
    if carried is None or not near(carried, [lifted[i] + over_pan[i] - hand[i] for i in range(3)], 0.025):
        return result("stopped", "Could not corroborate onion transport to the pan.")

    release = [inside[0], inside[1], inside[2] + 0.06]
    if not move(release, 1):
        return result("stopped", "Descent over the pan interior did not converge.")
    released = width(mcp.grip(value=-1))
    if released is None or released < opened - 0.002:
        return result("stopped", "Could not confirm jaw reopening over the pan.")
    progress.append("Reopened jaws over pan interior")
    if not move(over_pan, -1):
        return result("stopped", "Jaws reopened but retreat did not converge.")
    return result("executed", "Release and retreat completed. Final placement awaits external scoring.")
