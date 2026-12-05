def run_policy(mcp, params):
    instruction = "pick the mug from the cabinet, place it under the coffee machine dispenser, and press the start button"
    progress = []

    def result(status, reason):
        return {"status": status, "reason": reason, "progress": list(progress)}

    def point(value):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        for n in value:
            if type_ok(n) == False:
                return None
        return list(value)

    def type_ok(n):
        return isinstance(n, (int, float)) and not isinstance(n, bool) and abs(n) < float("inf")

    def locate(label):
        reading = mcp.locate(label=label)
        if isinstance(reading, dict) and reading.get("ok") is True:
            return point(reading.get("xyz"))
        return None

    def width(reading):
        if isinstance(reading, dict):
            w = reading.get("width")
            if type_ok(w) and w >= 0:
                return w
        return None

    def shift(p, dx, dy, dz):
        return [p[0] + dx, p[1] + dy, p[2] + dz]

    def distance(a, b):
        return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5

    def move(target, grip):
        reading = mcp.move(xyz=target, grip=grip)
        if not isinstance(reading, dict) or reading.get("ok") is not True:
            return None
        state = mcp.state()
        if not isinstance(state, dict):
            return None
        actual = point(state.get("xyz"))
        if actual is None or distance(actual, target) > 0.012:
            return None
        return actual

    live = params.get("instruction")
    if not isinstance(live, str) or " ".join(live.lower().split()).rstrip(".") != instruction:
        return result("stopped", "The live request does not match the supplied instruction compiled into this policy.")

    mug = locate("mug in cabinet")
    rim = locate("rim of cabinet mug")
    handle = locate("handle of cabinet mug")
    if mug is None or rim is None or handle is None:
        return result("stopped", "The cabinet mug, its rim, and its handle could not all be grounded.")
    if distance(mug, rim) > 0.14 or distance(rim, handle) > 0.14:
        return result("stopped", "The grounded mug features do not identify a consistent grasp target.")

    opened = width(mcp.grip(value=-1))
    if opened is None or opened <= 0.008:
        return result("stopped", "Jaw opening could not be established before approach.")
    if move(shift(handle, 0, 0, 0.065), -1) is None:
        return result("stopped", "Convergence above the mug handle is unknown.")
    contact = move(handle, -1)
    if contact is None:
        return result("stopped", "Convergence at the mug handle is unknown.")
    closed = width(mcp.grip(value=1))
    if closed is None or closed < 0.002 or closed >= opened - 0.001:
        return result("stopped", "Measured jaw separation does not support a test lift.")

    lifted = move(shift(contact, 0, 0, 0.055), 1)
    if lifted is None:
        return result("stopped", "Test-lift convergence is unknown.")
    raised_rim = locate("rim of lifted mug")
    expected = shift(rim, lifted[0] - contact[0], lifted[1] - contact[1], lifted[2] - contact[2])
    if raised_rim is None or distance(raised_rim, expected) > 0.018:
        return result("stopped", "The mug rim could not be observed moving with the gripper during the test lift.")
    progress.append("Observed the cabinet mug rim rise with the gripper.")

    tray = locate("drip tray beneath coffee spout")
    spout = locate("coffee dispenser outlet")
    bottom = locate("bottom edge of lifted mug")
    if tray is None or spout is None or bottom is None:
        return result("stopped", "Placement requires visible tray, dispenser outlet, and mug bottom.")
    height = raised_rim[2] - bottom[2]
    if height <= 0.025 or distance(raised_rim, bottom) > 0.20:
        return result("stopped", "The mug rim and bottom do not establish a usable mug height.")
    if ((tray[0] - spout[0]) ** 2 + (tray[1] - spout[1]) ** 2) ** 0.5 > 0.025:
        return result("stopped", "The grounded tray surface is not aligned beneath the dispenser outlet.")

    dz = tray[2] + 0.004 - bottom[2]
    if spout[2] - (raised_rim[2] + dz) < 0.035:
        return result("stopped", "Observed vertical clearance is insufficient for the mug approach.")
    staged = move(shift(lifted, 0, 0, dz + 0.018), 1)
    if staged is None:
        return result("stopped", "Convergence at the lateral approach height is unknown.")
    staged_rim = locate("rim of lifted mug")
    if staged_rim is None or distance(staged_rim, shift(raised_rim, 0, 0, staged[2] - lifted[2])) > 0.018:
        return result("stopped", "The mug could not be tracked at the approach height.")

    target = shift(staged, spout[0] - staged_rim[0], spout[1] - staged_rim[1], 0)
    if move(target, 1) is None:
        return result("stopped", "Lateral transport beneath the dispenser did not report measured convergence.")
    carried_rim = locate("mug rim under coffee spout")
    if carried_rim is None or distance(carried_rim, [spout[0], spout[1], staged_rim[2]]) > 0.018:
        return result("stopped", "The transported mug rim could not be grounded beneath the dispenser.")
    carried_bottom = locate("bottom edge of mug under spout")
    if carried_bottom is None:
        return result("stopped", "The remaining descent to the tray could not be measured.")
    gap = carried_bottom[2] - tray[2]
    if gap < -0.004 or gap > 0.04:
        return result("stopped", "The observed mug bottom is inconsistent with the expected tray approach.")
    if move(shift(target, 0, 0, -max(0, gap - 0.002)), 1) is None:
        return result("stopped", "Final descent convergence is unknown.")
    released = width(mcp.grip(value=-1))
    if released is None or released <= closed + 0.001:
        return result("stopped", "Jaw opening at the tray could not be confirmed.")
    progress.append("Measured the jaws opening at the tray after observing the mug beneath the outlet.")

    button = locate("coffee machine start button")
    if button is None:
        return result("stopped", "The start button could not be grounded.")
    return result("stopped", "The start button is visible, but its surface point does not establish its press direction or travel.")
