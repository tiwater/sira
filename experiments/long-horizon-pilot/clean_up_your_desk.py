def run_policy(mcp, params):
    calls = 0
    turns = 0
    reason = ""
    progress = {}
    total = 0

    def call(tool, **args):
        nonlocal calls, reason
        if reason:
            return {}
        if calls >= 90:
            reason = "Tool budget exhausted"
            return {}
        calls += 1
        result = tool(**args)
        if not isinstance(result, dict):
            reason = "Unknown tool response"
            return {}
        return result

    def number(v):
        return isinstance(v, (int, float)) and v == v and abs(v) < float("inf")

    def point(v):
        return isinstance(v, (list, tuple)) and len(v) == 3 and all(number(n) for n in v)

    def opening(v):
        return number(v) and -1 <= v <= 1

    def near(a, b, tolerance):
        return sum((a[i] - b[i]) ** 2 for i in range(3)) <= tolerance ** 2

    def above(p, height):
        return [p[0], p[1], p[2] + height]

    def state():
        nonlocal reason
        s = call(mcp.state)
        if not point(s.get("xyz")) or not opening(s.get("opening")):
            reason = reason or "Unknown wrist or gripper state"
            return {}
        return s

    def see(label, plural=False):
        nonlocal reason
        r = call(mcp.locate, label=label, nearest=plural)
        if r.get("ok") is False:
            return None
        if r.get("ok") is True and point(r.get("xyz")):
            return r["xyz"]
        reason = reason or "Unknown perception response"
        return None

    def base(tool, **args):
        nonlocal reason
        r = call(tool, **args)
        if r.get("ok") is not True and r.get("ok") is not False:
            reason = reason or "Unknown base actuation"
        return r.get("ok") is True

    def approach(label, plural=False):
        nonlocal turns
        p = see(label, plural)
        for attempt in range(3):
            if reason:
                return None
            if p is None:
                if turns >= 6 or attempt >= 2:
                    return None
                turns += 1
                moved = base(mcp.turn, yaw=0.75)
            else:
                yaw = math.atan2(p[1], p[0])
                if abs(yaw) > 0.45:
                    if turns >= 6:
                        return None
                    turns += 1
                    moved = base(mcp.turn, yaw=max(-0.8, min(0.8, yaw)))
                elif p[0] > 0.78:
                    moved = base(mcp.forward, metres=min(0.40, p[0] - 0.62))
                else:
                    return p
            p = see(label, plural)
            if not moved:
                return None
        if p is not None and 0 < p[0] <= 0.78 and abs(math.atan2(p[1], p[0])) <= 0.45:
            return p
        return None

    def move(goal):
        nonlocal reason
        before = state()
        if not before or reason:
            return False
        r = call(mcp.move, xyz=goal)
        after = state()
        if not after or reason:
            return False
        if r.get("ok") is not True and r.get("ok") is not False:
            reason = "Unknown arm actuation"
            return False
        if abs(after["opening"] - before["opening"]) > 0.12:
            reason = "Gripper changed during arm motion"
            return False
        if r.get("ok") is True and not near(after["xyz"], goal, 0.035):
            reason = "Wrist motion unconfirmed"
            return False
        return r.get("ok") is True

    def grip(close):
        nonlocal reason
        before = state()
        if not before or reason:
            return False
        r = call(mcp.grip, close=close)
        after = state()
        if not after or reason:
            return False
        value = r.get("opening")
        if not opening(value) or abs(value - after["opening"]) > 0.10:
            reason = "Unknown gripper actuation"
            return False
        if not near(before["xyz"], after["xyz"], 0.035):
            reason = "Unexpected wrist motion"
            return False
        if close:
            return after["opening"] < before["opening"] - 0.08
        return after["opening"] >= 0.85

    def transfer(item, source, plural, destination, placed, height):
        nonlocal reason
        if calls + 34 > 90:
            reason = "Insufficient calls for another monitored transfer"
            return False
        p = approach(source, plural)
        if p is None:
            return False
        if not move(above(p, 0.09)) or not grip(False):
            return False
        p = see(source, plural)
        if p is None or not move(p):
            return False
        if not grip(True):
            reason = reason or "Grasp motion unconfirmed"
            return False
        lifted = above(p, 0.10)
        if not move(lifted):
            reason = reason or "Lift interrupted"
            return False
        held = item + " in gripper"
        q = see(held)
        if q is None or not near(q, lifted, 0.065) or q[2] < p[2] + 0.055:
            reason = reason or "Object lift unconfirmed"
            return False
        target = approach(destination)
        if target is None:
            reason = reason or "Destination unavailable while holding " + item
            return False
        if not move(above(target, height + 0.08)):
            reason = reason or "Placement approach interrupted"
            return False
        target = see(destination)
        if target is None or not move(above(target, height)):
            reason = reason or "Placement motion interrupted"
            return False
        q = see(held)
        if q is None or not near(q, above(target, height), 0.07):
            reason = reason or "Object at release point unconfirmed"
            return False
        if not grip(False) or not move(above(target, height + 0.10)):
            reason = reason or "Release or withdrawal unconfirmed"
            return False
        if see(held) is not None:
            reason = "Object still in gripper"
            return False
        q = see(placed, plural)
        if q is None or not near(q, target, 0.09):
            reason = reason or "Final object position unconfirmed"
            return False
        return True

    def record(key):
        nonlocal total
        progress[key] = progress.get(key, 0) + 1
        total += 1

    tasks = [
        ("folder", "folder on desk", 2, "clear bookcase shelf space", "folder in bookcase", 0.025),
        ("paperback", "paperback on desk", 2, "clear bookcase shelf space", "paperback in bookcase", 0.025),
        ("stapler", "stapler in bookcase", 1, "clear desk space", "stapler on desk", 0.025),
        ("pencil", "loose pencil", 1, "pencil case opening on desk", "pencil in pencil case", 0.015),
        ("pen", "loose pen", 2, "pencil case opening on desk", "pen in pencil case", 0.015),
        ("laptop", "laptop on bed", 1, "clear laptop-sized desk space", "laptop on desk", 0.025)
    ]
    case_checked = False
    case_ready = False
    for item, source, count, destination, placed, height in tasks:
        if reason:
            break
        if item in ("pencil", "pen"):
            if not case_checked:
                case_checked = True
                case_ready = see("pencil case on desk") is not None
                if not case_ready and see("pencil case off desk") is not None:
                    case_ready = transfer("pencil case", "pencil case off desk", False,
                                          "clear desk space", "pencil case on desk", 0.025)
                    if case_ready:
                        record("pencil case moved to desk")
            if not case_ready:
                continue
        for i in range(count):
            if not transfer(item, source, count > 1, destination, placed, height):
                break
            record(placed)
            if item == "laptop" and see("closed laptop on desk") is None:
                reason = reason or "Laptop placed. Controlled lid closure unavailable"
    finished = (
        not reason
        and all(progress.get(task[4], 0) == task[2] for task in tasks)
        and see("pencil case on desk") is not None
    )
    return {
        "status": "complete" if finished else ("partial" if total else "stopped"),
        "reason": reason or ("Requested placements confirmed" if finished else "Remaining placements unconfirmed"),
        "observed_progress": progress
    }
