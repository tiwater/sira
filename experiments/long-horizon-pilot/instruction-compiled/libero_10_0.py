def run_policy(mcp, params):
    instruction = params.get("instruction")
    expected = "put both the alphabet soup and the tomato sauce in the basket"
    attempts = []

    def result(status, reason):
        return {"status": status, "reason": reason, "release_attempts": attempts}

    if not isinstance(instruction, str):
        return result("stopped", "Missing English instruction.")
    if " ".join(instruction.lower().strip().rstrip(".!").split()) != expected:
        return result("stopped", "The live instruction differs from the compiled instruction.")

    def number(value):
        return type_ok(value) and abs(value) < float("inf")

    def type_ok(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def point(reply):
        if isinstance(reply, dict):
            xyz = reply.get("xyz")
            if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
                if all(number(v) for v in xyz):
                    return list(xyz)
        return None

    def locate(label):
        reply = mcp.locate(label=label)
        if isinstance(reply, dict) and reply.get("ok") is True:
            return point(reply)
        return None

    def width(reply):
        if isinstance(reply, dict):
            w = reply.get("width")
            if number(w) and w >= 0:
                return w
        return None

    def move(target, grip):
        reply = mcp.move(xyz=target, grip=grip)
        return isinstance(reply, dict) and reply.get("ok") is True

    def above(p, z):
        return [p[0], p[1], z]

    jobs = [
        ("alphabet soup can", "left inner bottom of basket"),
        ("tomato sauce can", "right inner bottom of basket"),
    ]
    for item, destination in jobs:
        source = locate(item)
        if source is None and params.get("recovery") is True:
            source = locate(item)
        if source is None:
            return result("stopped", "No visible surface grounded for " + item + ".")

        other = jobs[1][0] if item == jobs[0][0] else jobs[0][0]
        neighbor = locate(other)
        if neighbor is not None:
            if sum((source[i] - neighbor[i]) ** 2 for i in range(3)) < 0.04 ** 2:
                return result("stopped", "The two can labels ground to overlapping locations.")

        target = locate(destination)
        if target is None:
            return result("stopped", "Cannot ground " + destination + " for " + item + ".")

        start = point(mcp.state())
        if start is None:
            return result("stopped", "Unknown gripper position before approaching " + item + ".")
        opened = width(mcp.grip(value=-1))
        if opened is None or opened <= 0.005:
            return result("stopped", "No usable open-jaw measurement before picking " + item + ".")

        travel_z = max(start[2], source[2] + 0.13, target[2] + 0.18)
        for goal, step in [
            (above(start, travel_z), "initial rise"),
            (above(source, travel_z), "approach"),
            (above(source, source[2] - 0.018), "grasp descent"),
        ]:
            if not move(goal, -1):
                return result("stopped", "Unconfirmed " + step + " for " + item + ".")

        closed = width(mcp.grip(value=1))
        if closed is None or closed <= 0.003 or closed >= opened - 0.002:
            return result("stopped", "Jaw measurement inconclusive after closing on " + item + ".")

        for goal, step in [
            (above(source, travel_z), "lift"),
            (above(target, travel_z), "transport"),
            (above(target, target[2] + 0.10), "release approach"),
        ]:
            if not move(goal, 1):
                return result("stopped", "Unconfirmed " + step + " for " + item + ".")
            measured = width(mcp.state())
            if measured is None or abs(measured - closed) > 0.006:
                return result("stopped", "Jaw separation unknown or changed during " + step + " for " + item + ".")

        released = width(mcp.grip(value=-1))
        attempts.append({"item": item, "destination": destination, "jaw_width": released})
        if released is None or released < opened - 0.003 or released <= closed + 0.002:
            return result("stopped", "Jaw reopening unconfirmed at the basket for " + item + ".")
        if not move(above(target, travel_z), -1):
            return result("stopped", "Retreat unconfirmed after release attempt for " + item + ".")

    return result("attempted", "Both release sequences executed. Actual placements are unverified.")
