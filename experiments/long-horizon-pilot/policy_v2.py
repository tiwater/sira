def run_policy(mcp, params):
    def stop(reason):
        return {"status": "stopped", "reason": reason}

    def number(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and -float("inf") < value < float("inf"))

    def point(value):
        return (isinstance(value, (list, tuple)) and len(value) == 3
                and all(number(n) for n in value))

    def width(result):
        if isinstance(result, dict):
            w = result.get("width")
            if number(w) and w >= 0:
                return w
        return None

    def locate(label):
        result = mcp.locate(label=label)
        if (isinstance(result, dict) and result.get("ok") is True
                and point(result.get("xyz"))):
            return list(result["xyz"])
        return None

    def move(target, grip, stage):
        result = mcp.move(xyz=target, grip=grip)
        if not isinstance(result, dict) or result.get("ok") is not True:
            return "Motion convergence unknown while " + stage + "."
        return ""

    def noun(text):
        text = text.strip()
        for article in ("the ", "an ", "a "):
            if text.startswith(article):
                return text[len(article):].strip()
        return text

    def individual(label):
        return (bool(label) and label not in
                ("it", "them", "both", "everything", "there", "one", "this", "that")
                and not label.startswith(("all ", "each ", "either ", "two ", "three ", "both "))
                and not any(mark in label for mark in (" or ", " and ", ",", ";", "|")))

    if not isinstance(params, dict) or not isinstance(params.get("instruction"), str):
        return stop("Missing English instruction.")
    text = " ".join(params["instruction"].lower().split()).strip(" .!")
    if text.startswith("please "):
        text = text[7:]
    placements = ("put", "place", "set", "drop", "move", "transfer")
    pickups = ("pick up", "grab", "take")
    drawers = ("open", "close", "shut")
    verbs = placements + pickups + drawers
    for separator in (", and then ", " and then ", ", then ", " then ", ";", ". "):
        text = text.replace(separator, "|")
    for verb in verbs:
        for separator in (", and ", " and ", ", "):
            text = text.replace(separator + verb + " ", "|" + verb + " ")

    plan = []
    pending = ""
    destination = ""
    container = ""
    for clause in text.split("|"):
        clause = clause.strip(" ,")
        verb = next((v for v in verbs if clause.startswith(v + " ")), "")
        if not verb:
            return stop("Unsupported or incomplete clause: " + clause)
        body = clause[len(verb):].strip()
        if verb in pickups:
            if pending:
                return stop("Successive pickups have no intervening placement.")
            pending = body
            continue
        if verb in drawers:
            target = container if body == "it" else noun(body)
            if pending or not individual(target) or target.split()[-1] != "drawer":
                return stop("Cannot identify one drawer for '" + clause + "'.")
            plan.append((verb, target, ""))
            destination = target
            container = target
            continue

        padded = " " + body
        matches = []
        for marker in (" inside of ", " inside ", " into ", " in ", " onto ", " on ", " to "):
            index = padded.find(marker)
            if index >= 0:
                matches.append((index, -len(marker), marker))
        if matches:
            index, unused, marker = min(matches)
            if marker == " to ":
                return stop("Placement does not specify a support or interior: " + clause)
            sources = padded[:index].strip()
            target = noun(padded[index + len(marker):])
        elif padded.endswith(" there"):
            sources = padded[:-6].strip()
            target = "there"
        else:
            return stop("Missing placement relation in '" + clause + "'.")

        if pending:
            if sources not in ("", "it", "them", "both", "them both", "both of them"):
                return stop("Placement source does not resolve to the preceding pickup.")
            sources = pending
            pending = ""
        if target in ("it", "there"):
            target = destination
        elif target.endswith(" of it"):
            if not container:
                return stop("No previously identified destination for '" + target + "'.")
            target = target[:-2] + container
        if not individual(target):
            return stop("Missing or ambiguous destination in '" + clause + "'.")
        destination = target
        container = noun(target.split(" of ")[-1])

        if sources.startswith("both ") and (" and " in sources or "," in sources):
            sources = sources[5:]
        labels = []
        for item in sources.replace(", and ", ",").replace(" and ", ",").split(","):
            label = noun(item)
            if not individual(label) or label in labels or label == target:
                return stop("Cannot distinguish the source '" + label + "' in '" + clause + "'.")
            labels.append(label)
            plan.append(("place", label, target))

    if pending or not plan:
        return stop("No complete manipulation specified.")

    # Development measurements establish the command polarity. Measure the
    # empty closed width once at rest for comparison with later grasp widths.
    empty = None
    opened = -1
    closed = 1
    retry = params.get("recovery") in (True, "retry", "retry_grasp")
    tolerance = 0.001
    for action, label, target in plan:
        if action != "place":
            if locate(label + " handle") is None:
                return stop("No visible handle grounded for " + label + ".")
            return stop("The handle point for " + label + " does not determine the slide "
                        "direction or remaining travel needed to " + action + " it.")

        source = locate(label)
        if source is None:
            return stop("No visible surface grounded for " + label + ".")
        goal = locate(target)
        if goal is None:
            return stop("No visible surface grounded for the requested destination '" + target + "'.")

        for attempt in range(2 if retry else 1):
            if attempt:
                source = locate(label)
                if source is None:
                    return stop("Source no longer visible for grasp retry: " + label + ".")
            if sum((source[i] - goal[i]) ** 2 for i in range(3)) < 0.0001:
                return stop("Grounded points for " + label + " and " + target + " are indistinguishable.")
            pose = mcp.state()
            if not isinstance(pose, dict) or not point(pose.get("xyz")) or width(pose) is None:
                return stop("Gripper pose or width unavailable before approaching " + label + ".")
            if empty is None:
                empty = width(mcp.grip(value=closed))
                if empty is None:
                    return stop("Empty closed jaw width unavailable at rest.")
            z = max(pose["xyz"][2], source[2] + 0.09, goal[2] + 0.09)
            approach = [source[0], source[1], z]
            if pose["xyz"] != approach:
                err = move(approach, opened, "approaching " + label)
                if err:
                    return stop(err)
            err = move(source, opened, "descending to " + label)
            if err:
                return stop(err)
            before = width(mcp.state())
            if before is None or before <= empty + tolerance:
                return stop("Open jaw separation unavailable at " + label + ".")
            grasp = width(mcp.grip(value=closed))
            if grasp is None or grasp >= before - tolerance:
                return stop("No measured jaw closure on " + label + ".")
            if grasp > empty + tolerance:
                break
            if not retry or attempt == 1:
                return stop("Jaws reached the empty closed width at " + label + ".")

        transport = [goal[0], goal[1], z]
        release = [goal[0], goal[1], goal[2] + 0.035]
        for waypoint, stage in ((approach, "lifting " + label),
                                (transport, "transporting " + label),
                                (release, "lowering toward " + target)):
            err = move(waypoint, closed, stage)
            if err:
                return stop(err)
            loaded = width(mcp.state())
            if loaded is None or not empty + tolerance < loaded < before - tolerance:
                return stop("Jaw separation no longer indicates an obstructed grasp after " + stage + ".")
        released = width(mcp.grip(value=opened))
        if released is None or released <= loaded + tolerance:
            return stop("No measurable jaw opening at " + target + ".")
        err = move(transport, opened, "retreating from " + target)
        if err:
            return stop(err)

    return {"status": "attempted",
            "reason": "Placement motions converged and jaw opening was measured at release. "
                      "Object deposition requires external scoring."}
