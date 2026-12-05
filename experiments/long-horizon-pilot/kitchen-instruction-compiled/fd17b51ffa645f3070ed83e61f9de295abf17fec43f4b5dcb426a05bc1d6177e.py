def run_policy(mcp, params):
    progress = []

    def result(status, reason):
        return {"status": status, "reason": reason, "progress": list(progress)}

    def number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and abs(value) < float("inf")
        )

    def point(reply):
        if not isinstance(reply, dict):
            return None
        xyz = reply.get("xyz")
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            return None
        if not all(number(v) for v in xyz):
            return None
        return list(xyz)

    def locate(label):
        reply = mcp.locate(label=label)
        if isinstance(reply, dict) and reply.get("ok") is True:
            return point(reply)
        return None

    def above(xyz, height):
        return [xyz[0], xyz[1], xyz[2] + height]

    def move(target, grip):
        reply = mcp.move(xyz=target, grip=grip)
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            return None
        state = mcp.state()
        actual = point(state)
        if actual is None or sum((a - b) ** 2 for a, b in zip(actual, target)) > 0.015 ** 2:
            return None
        return actual

    def grip_width(value):
        reply = mcp.grip(value=value)
        if isinstance(reply, dict):
            width = reply.get("width")
            if number(width) and width >= 0:
                return width
        return None

    def tracks_object(before, after, wrist_before, wrist_after):
        if after is None:
            return False
        error = [
            (after[i] - before[i]) - (wrist_after[i] - wrist_before[i])
            for i in range(3)
        ]
        return sum(e * e for e in error) <= 0.025 ** 2

    instruction = params.get("instruction")
    if not isinstance(instruction, str) or instruction.strip().lower().rstrip(".") != (
        "pick the lime from the plate and place it in the pan"
    ):
        return result("stopped", "The live instruction differs from the compiled instruction.")

    lime = locate("lime on plate")
    if lime is None:
        return result("stopped", "Could not ground the lime on the plate.")
    progress.append("Located lime on plate")

    pan = locate("center of pan interior")
    if pan is None:
        return result("stopped", "Could not ground the pan interior.")

    opened = grip_width(-1)
    if opened is None or opened <= 0.01:
        return result("stopped", "An open jaw separation could not be established.")
    if move(above(lime, 0.09), -1) is None:
        return result("stopped", "Approach above the lime did not measurably converge.")
    grasp = move(above(lime, -0.015), -1)
    if grasp is None:
        return result("stopped", "Descent beside the lime did not measurably converge.")

    closed = grip_width(1)
    if closed is None or closed < 0.008 or closed >= opened - 0.003:
        return result("stopped", "Jaw separation after closing did not support a grasp.")
    lifted = move(above(grasp, 0.09), 1)
    if lifted is None:
        return result("stopped", "Lift did not measurably converge.")
    carried = locate("lime")
    if not tracks_object(lime, carried, grasp, lifted):
        return result("stopped", "Could not establish that the lime moved with the gripper during lift.")
    progress.append("Observed lime moving with gripper during lift")

    target = [
        pan[0] - (carried[0] - lifted[0]),
        pan[1] - (carried[1] - lifted[1]),
        max(lifted[2], pan[2] + 0.11),
    ]
    over_pan = move(target, 1)
    if over_pan is None:
        return result("stopped", "Transport over the pan did not measurably converge.")
    arrived = locate("lime")
    if not tracks_object(carried, arrived, lifted, over_pan):
        return result("stopped", "Could not establish that the lime followed transport.")
    if sum((arrived[i] - pan[i]) ** 2 for i in range(2)) > 0.025 ** 2:
        return result("stopped", "Observed lime is not aligned with the grounded pan interior.")
    progress.append("Observed lime above pan interior")

    release = [over_pan[0], over_pan[1], pan[2] + 0.055]
    if move(release, 1) is None:
        return result("stopped", "Lowering over the pan did not measurably converge.")
    released = grip_width(-1)
    if released is None or released < opened - 0.003 or released <= closed + 0.003:
        return result("stopped", "Jaw reopening over the pan could not be established.")
    progress.append("Observed jaws reopen over pan")
    if move(over_pan, -1) is None:
        return result("stopped", "Jaws reopened over the pan, but retreat did not measurably converge.")

    placed = locate("lime in pan")
    if placed is None or sum((placed[i] - pan[i]) ** 2 for i in range(2)) > 0.05 ** 2:
        return result("unverified", "Release completed; final lime placement could not be grounded.")
    return result("completed", "The lime was visually grounded in the pan after retreat.")
