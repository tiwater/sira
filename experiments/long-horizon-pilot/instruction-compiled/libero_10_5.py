def run_policy(mcp, params):
    progress = []

    def result(status, reason):
        return {"status": status, "reason": reason, "progress": list(progress)}

    def point(value):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        for coordinate in value:
            if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                return None
            if not abs(coordinate) < float("inf"):
                return None
        return list(value)

    def locate(label):
        observation = mcp.locate(label=label)
        if isinstance(observation, dict) and observation.get("ok") is True:
            return point(observation.get("xyz"))
        return None

    def width(observation):
        if isinstance(observation, dict):
            value = observation.get("width")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if 0 <= value < float("inf"):
                    return value
        return None

    def move(target, grip):
        observation = mcp.move(xyz=target, grip=grip)
        return isinstance(observation, dict) and observation.get("ok") is True

    instruction = params.get("instruction")
    if not isinstance(instruction, str):
        return result("stopped", "Missing English instruction.")
    instruction = " ".join(instruction.lower().split()).rstrip(".!?")
    if instruction != "pick up the book and place it in the back compartment of the caddy":
        return result("stopped", "The live instruction differs from the compiled instruction.")

    book = locate("book")
    if book is None:
        return result("stopped", "Could not locate the book.")
    progress.append("book located")

    initial = mcp.state()
    wrist = point(initial.get("xyz")) if isinstance(initial, dict) else None
    if wrist is None:
        return result("stopped", "Initial gripper position is unknown.")
    opened = width(mcp.grip(value=-1))
    if opened is None or opened <= 0:
        return result("stopped", "Open jaw separation could not be established.")

    clearance = 0.09
    travel_z = max(wrist[2], book[2] + clearance)
    if wrist[2] < travel_z:
        if not move([wrist[0], wrist[1], travel_z], -1):
            return result("stopped", "Initial vertical clearance move did not confirm convergence.")
    if not move([book[0], book[1], travel_z], -1):
        return result("stopped", "Approach above the book did not confirm convergence.")
    if not move(book, -1):
        return result("stopped", "Descent to the book did not confirm convergence.")

    closed = width(mcp.grip(value=1))
    if closed is None or closed <= 0.001 or closed >= opened - 0.001:
        return result("stopped", "Jaw separation did not indicate a usable grasp.")
    if not move([book[0], book[1], book[2] + clearance], 1):
        return result("stopped", "Vertical lift did not confirm convergence.")
    lifted = locate("book")
    if lifted is None:
        return result("stopped", "Book is not visible after the lift. Its motion is unknown.")
    if (abs(lifted[0] - book[0]) > 0.025 or
        abs(lifted[1] - book[1]) > 0.025 or
        abs(lifted[2] - book[2] - clearance) > 0.02):
        return result("stopped", "Observed book displacement did not match the vertical lift.")
    progress.append("book observed moving with the lift")

    floor = locate("floor of caddy back compartment")
    if floor is None:
        return result("stopped", "Could not locate the interior floor of the back compartment.")
    rim = locate("back compartment rim")
    if rim is None or rim[2] <= floor[2]:
        return result("stopped", "Could not establish rim clearance above the compartment floor.")

    travel_z = max(book[2] + clearance, rim[2] + clearance)
    if travel_z > book[2] + clearance:
        if not move([book[0], book[1], travel_z], 1):
            return result("stopped", "Lift to transport height did not confirm convergence.")
    if not move([floor[0], floor[1], travel_z], 1):
        return result("stopped", "Transport above the back compartment did not confirm convergence.")

    carried = locate("book")
    if carried is None:
        return result("stopped", "Book is not visible after transport.")
    if (abs(carried[0] - floor[0] - (lifted[0] - book[0])) > 0.025 or
        abs(carried[1] - floor[1] - (lifted[1] - book[1])) > 0.025 or
        abs(carried[2] - travel_z - (lifted[2] - book[2] - clearance)) > 0.025):
        return result("stopped", "Observed book position did not follow the transport motion.")
    progress.append("book observed above back compartment")

    if not move([floor[0], floor[1], rim[2] + 0.015], 1):
        return result("stopped", "Descent to release height did not confirm convergence.")
    released = width(mcp.grip(value=-1))
    if released is None or released <= closed + 0.001:
        return result("stopped", "Jaw opening at the release position could not be confirmed.")
    progress.append("jaws opened above back compartment")
    if not move([floor[0], floor[1], travel_z], -1):
        return result("stopped", "Post-release retreat did not confirm convergence.")
    return result("attempted", "Release and retreat completed. Final book placement is unverified.")
