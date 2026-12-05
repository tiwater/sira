def run_policy(mcp, params):
    source = "book on a living room bookcase"
    box = "box on the living room floor"
    held = "book between the gripper fingers"
    placed = "book inside the living room floor box"
    calls = 0
    count = 0
    reason = ""

    def stop(message):
        nonlocal reason
        if not reason:
            reason = message
        return False

    def available(n):
        if calls + n <= 90:
            return True
        return stop("Tool budget reached")

    def point(value):
        return (
            isinstance(value, (list, tuple))
            and len(value) == 3
            and all(isinstance(v, (int, float)) and abs(v) < float("inf") for v in value)
        )

    def opening(value):
        return isinstance(value, (int, float)) and -1 <= value <= 1

    def near(a, b, tolerance):
        return sum((a[i] - b[i]) ** 2 for i in range(3)) <= tolerance ** 2

    def state():
        nonlocal calls
        if not available(1):
            return None
        calls += 1
        s = mcp.state()
        if isinstance(s, dict) and point(s.get("xyz")) and opening(s.get("opening")):
            return s
        stop("Unknown wrist position or gripper opening")
        return None

    def locate(label, nearest):
        nonlocal calls
        if not available(1):
            return None
        calls += 1
        r = mcp.locate(label=label, nearest=nearest)
        if isinstance(r, dict):
            if r.get("ok") is False:
                return None
            if r.get("ok") is True and point(r.get("xyz")):
                return r["xyz"]
        stop("Unknown perception result")
        return None

    def motion(kind, target, before):
        nonlocal calls
        if before is None or not available(2):
            return None
        calls += 1
        if kind == "arm":
            result = mcp.move(xyz=target)
        elif kind == "turn":
            result = mcp.turn(yaw=target)
        else:
            result = mcp.forward(metres=target)
        after = state()
        if after is None:
            return None
        if not isinstance(result, dict) or result.get("ok") is not True:
            stop("Motion failed or its outcome is unknown")
            return None
        if abs(after["opening"] - before["opening"]) > 0.08:
            stop("Gripper opening changed during motion")
            return None
        if kind == "arm" and not near(after["xyz"], target, 0.045):
            stop("Wrist did not reach the requested position")
            return None
        return after

    def grip(close, before):
        nonlocal calls
        if before is None or not available(2):
            return None
        calls += 1
        r = mcp.grip(close=close)
        after = state()
        if after is None:
            return None
        if (
            not isinstance(r, dict)
            or not opening(r.get("opening"))
            or abs(r["opening"] - after["opening"]) > 0.08
            or not near(before["xyz"], after["xyz"], 0.04)
        ):
            stop("Gripper actuation could not be verified")
            return None
        if close and after["opening"] >= before["opening"] - 0.05:
            stop("No closing motion observed")
            return None
        if not close and after["opening"] < 0.9:
            stop("Open gripper could not be verified")
            return None
        return after

    def approach(label, nearest, s):
        turns = 0
        advances = 0
        while not reason:
            p = locate(label, nearest)
            if reason:
                break
            if p is None:
                if turns >= 8:
                    stop("Search exhausted for " + label)
                    break
                yaw = 0.78
            else:
                yaw = math.atan2(p[1], p[0])
                if abs(yaw) <= 0.38:
                    if p[0] <= 0.80:
                        return p, s
                    if advances >= 6:
                        stop("Approach limit reached for " + label)
                        break
                    s = motion("forward", min(0.40, p[0] - 0.66), s)
                    advances += 1
                    continue
                if turns >= 8:
                    stop("Turn limit reached for " + label)
                    break
            s = motion("turn", max(-0.8, min(0.8, yaw)), s)
            turns += 1
        return None, None

    def offset(p, dx, dz):
        return [p[0] + dx, p[1], p[2] + dz]

    def carried_at(s):
        book = locate(held, False)
        if book is None or not near(book, s["xyz"], 0.14):
            stop("Book in gripper could not be verified")
            return None
        return book

    s = state()
    while not reason and count < 6:
        if not available(26):
            break
        if s["opening"] < 0.9:
            occupied = locate("object in the gripper", False)
            if reason or occupied is not None:
                stop("Gripper may already contain an object")
                break
            s = grip(False, s)
            if s is None:
                break
        p, s = approach(source, True, s)
        if p is None:
            break
        s = motion("arm", offset(p, -0.12, 0.015), s)
        s = motion("arm", p, s)
        s = grip(True, s)
        if s is None:
            break
        start = carried_at(s)
        if start is None:
            break
        withdrawal = offset(s["xyz"], -0.16, 0.035)
        s = motion("arm", withdrawal, s)
        if s is None:
            break
        book = carried_at(s)
        if book is None or not near(book, offset(start, -0.16, 0.035), 0.065):
            stop("Book withdrawal could not be verified")
            break
        dest, s = approach(box, False, s)
        if dest is None:
            break
        book = carried_at(s)
        if book is None:
            break
        delta = [book[i] - s["xyz"][i] for i in range(3)]
        release = [dest[i] - delta[i] for i in range(3)]
        release[2] += 0.08
        s = motion("arm", offset(release, 0, 0.16), s)
        s = motion("arm", release, s)
        if s is None:
            break
        book = carried_at(s)
        if book is None or not near(book, offset(dest, 0, 0.08), 0.065):
            stop("Book position over box could not be verified")
            break
        if not available(6):
            break
        s = grip(False, s)
        if s is None:
            break
        s = motion("arm", offset(release, -0.12, 0.18), s)
        if s is None:
            break
        remaining = locate(held, False)
        if reason or remaining is not None:
            stop("Release could not be verified")
            break
        inside = locate(placed, True)
        if (
            inside is None
            or abs(inside[0] - book[0]) > 0.12
            or abs(inside[1] - book[1]) > 0.12
            or inside[2] > book[2] + 0.04
            or inside[2] < book[2] - 0.28
        ):
            stop("Book placement inside box could not be verified")
            break
        count += 1

    if count == 6:
        return {"status": "success", "reason": "Six book placements observed", "count": count}
    return {"status": "partial" if count else "stopped", "reason": reason, "count": count}
