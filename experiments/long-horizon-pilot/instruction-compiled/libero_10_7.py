def run_policy(mcp, params):
    progress = []

    def result(status, reason):
        return {"status": status, "reason": reason, "progress": progress}

    def point(xyz):
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            return False
        for v in xyz:
            if type_ok(v) and abs(v) < float("inf"):
                continue
            return False
        return True

    def type_ok(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def locate(label):
        observation = mcp.locate(label=label)
        if observation.get("ok") and point(observation.get("xyz")):
            return list(observation["xyz"])
        return []

    def move(p, grip):
        return mcp.move(xyz=p, grip=grip).get("ok") == True

    def above(p, height):
        return [p[0], p[1], p[2] + height]

    def width_ok(width):
        return type_ok(width) and 0 <= width < float("inf")

    instruction = params.get("instruction")
    if not isinstance(instruction, str):
        return result("stopped", "Missing English instruction.")
    if " ".join(instruction.lower().split()).rstrip(".") != (
        "put both the alphabet soup and the cream cheese box in the basket"
    ):
        return result("stopped", "The live instruction differs from the compiled instruction.")

    for label in ("alphabet soup can", "cream cheese box"):
        entry = {"object": label, "stage": "requested"}
        progress.append(entry)
        source = locate(label)
        if not source and params.get("recovery"):
            source = locate(label)
        if not source:
            return result("stopped", "Could not visually identify the " + label + ".")

        floor_label = "exposed inner bottom of basket"
        floor = locate(floor_label)
        if not floor:
            return result("stopped", "Could not ground an exposed placement surface inside the basket.")

        opened = mcp.grip(value=-1).get("width")
        if not width_ok(opened) or opened <= 0:
            return result("stopped", "Jaw opening was not observed.")
        if not move(above(source, 0.10), -1):
            return result("stopped", "Source approach did not converge for the " + label + ".")
        grasp = above(source, -0.015)
        if not move(grasp, -1):
            return result("stopped", "Grasp descent did not converge for the " + label + ".")
        closed = mcp.grip(value=1).get("width")
        entry["stage"] = "close attempted"
        if not width_ok(closed) or not 0.002 < closed < opened - 0.002:
            return result("stopped", "Jaw measurement is inconclusive after closing on the " + label + ".")

        before = mcp.state().get("xyz")
        if not point(before):
            return result("stopped", "Gripper position unavailable before test lift.")
        if not move(above(before, 0.10), 1):
            return result("stopped", "Test lift did not converge for the " + label + ".")
        after = mcp.state()
        hand = after.get("xyz")
        lifted = locate(label)
        if not point(hand) or not lifted:
            return result("stopped", "Could not observe both gripper and " + label + " after lifting.")
        width = after.get("width")
        if not width_ok(width) or abs(width - closed) > 0.004:
            return result("stopped", "Jaw separation changed or was unavailable during the lift.")
        if hand[2] - before[2] < 0.075 or any(
            abs((lifted[i] - source[i]) - (hand[i] - before[i])) > 0.025
            for i in range(3)
        ):
            return result("stopped", "The observed " + label + " did not track the gripper lift.")
        entry["stage"] = "lift motion observed"

        cruise = max(hand[2], floor[2] + 0.18)
        if not move([hand[0], hand[1], cruise], 1):
            return result("stopped", "Transport lift did not converge for the " + label + ".")
        over = [floor[0] + hand[0] - lifted[0], floor[1] + hand[1] - lifted[1], cruise]
        if not move(over, 1):
            return result("stopped", "Basket approach did not converge for the " + label + ".")
        carried = locate(label)
        arrival = mcp.state()
        current = arrival.get("xyz")
        width = arrival.get("width")
        if not carried or not point(current) or not width_ok(width) or abs(width - closed) > 0.004:
            return result("stopped", "Could not confirm transport observations for the " + label + ".")
        if any(abs((carried[i] - lifted[i]) - (current[i] - hand[i])) > 0.025 for i in range(3)):
            return result("stopped", "The observed " + label + " did not track transport to the basket.")

        if not move([over[0], over[1], floor[2] + 0.085], 1):
            return result("stopped", "Release approach did not converge for the " + label + ".")
        released = mcp.grip(value=-1).get("width")
        entry["stage"] = "release attempted"
        if not width_ok(released) or released < opened - 0.003 or released <= closed:
            return result("stopped", "Jaw reopening was not observed over the basket.")
        entry["stage"] = "jaws reopened over basket"
        if not move(over, -1):
            return result("stopped", "Retreat after release did not converge for the " + label + ".")

    return result("attempted", "Both release sequences ran. Final containment is unverified.")
