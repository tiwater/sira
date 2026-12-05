def run_policy(mcp, params):
    def stopped(reason):
        return {"status": "stopped", "reason": reason}

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and -float("inf") < v < float("inf")

    def point(v):
        return (isinstance(v, (list, tuple)) and len(v) == 3
                and all(number(n) for n in v))

    def noun(s):
        s = s.strip()
        for prefix in ("both the ", "the ", "an ", "a "):
            if s.startswith(prefix):
                return s[len(prefix):].strip()
        return s

    def locate(label):
        r = mcp.locate(label=label)
        if isinstance(r, dict) and r.get("ok") is True and point(r.get("xyz")):
            return list(r["xyz"])
        return None

    def state():
        r = mcp.state()
        if (isinstance(r, dict) and point(r.get("xyz"))
                and number(r.get("width")) and r["width"] >= 0):
            return r
        return None

    def jaw(command):
        r = mcp.grip(value=command)
        if isinstance(r, dict) and number(r.get("width")) and r["width"] >= 0:
            return r["width"]
        return None

    def move(p, command, stage):
        r = mcp.move(xyz=p, grip=command)
        if not isinstance(r, dict) or r.get("ok") is not True:
            return "Convergence unknown during " + stage + "."
        return ""

    def above(p, z):
        return [p[0], p[1], z]

    def split_at(s, markers):
        best = -1
        chosen = ""
        for marker in markers:
            i = s.find(marker)
            if i >= 0 and (best < 0 or i < best):
                best = i
                chosen = marker
        if best < 0:
            return None
        return s[:best].strip(), chosen.strip(), s[best + len(chosen):].strip()

    if not isinstance(params, dict) or not isinstance(params.get("instruction"), str):
        return stopped("Missing English instruction.")
    s = " ".join(params["instruction"].lower().split()).strip(" .!")
    if s.startswith("please "):
        s = s[7:]
    place_verbs = ("put", "place", "set", "drop", "move", "transfer")
    verbs = place_verbs + ("pick up", "grab", "take", "open", "close", "shut")
    for sep in (", and then ", " and then ", ", then ", " then ", "; ", ". "):
        s = s.replace(sep, "|")
    for verb in verbs:
        s = s.replace(", and " + verb + " ", "|" + verb + " ")
        s = s.replace(" and " + verb + " ", "|" + verb + " ")
    clauses = s.split("|")
    plan = []
    pending = ""
    last_drawer = ""
    markers = (" inside of ", " inside ", " into ", " in ", " onto ", " on ", " to ")
    for clause in clauses:
        clause = clause.strip(" ,")
        verb = ""
        for v in verbs:
            if clause.startswith(v + " "):
                verb = v
                break
        if not verb:
            return stopped("Unsupported or incomplete action: " + clause)
        body = clause[len(verb):].strip()
        if verb in ("pick up", "grab", "take"):
            if pending:
                return stopped("Two pickup requests have no intervening destination.")
            pending = body
            continue
        if verb in ("open", "close", "shut"):
            target = noun(body)
            if target == "it":
                target = last_drawer
            if pending or not target.endswith("drawer") or " and " in target:
                return stopped("Drawer action needs one identified drawer and a free gripper.")
            last_drawer = target
            plan.append(("open" if verb == "open" else "close", target, ""))
            continue
        parts = split_at(" " + body, markers)
        if parts is None:
            return stopped("Missing placement relation or destination: " + clause)
        sources, relation, dest = parts
        if pending:
            if sources not in ("", "it", "them", "both", "them both"):
                return stopped("Placement does not clearly refer to the preceding pickup.")
            sources = pending
            pending = ""
        dest = noun(dest)
        if dest == "it":
            dest = last_drawer
        if not dest or " and " in dest or "," in dest:
            return stopped("Placement destination is missing or ambiguous.")
        if relation == "to":
            return stopped("The requested destination does not specify a support or interior.")
        if dest.endswith("drawer"):
            last_drawer = dest.split(" of ")[-1]
        if not sources:
            return stopped("Missing source object.")
        labels = []
        for item in sources.replace(", and ", ",").replace(" and ", ",").split(","):
            label = noun(item)
            if (not label or label in ("it", "them", "both", "everything")
                    or label.startswith(("all ", "two ", "three ", "both ", "each "))
                    or label in labels):
                return stopped("Cannot individually identify the requested sources: " + sources)
            labels.append(label)
        support = ("interior floor of " + dest
                   if relation in ("in", "into", "inside", "inside of") else dest)
        for label in labels:
            plan.append(("place", label, support))
    if pending or not plan:
        return stopped("No complete manipulation with a destination was specified.")

    # Measure both jaw endpoints at the initial resting pose.
    if state() is None:
        return stopped("Initial gripper pose or width is unavailable.")
    w0 = jaw(-1)
    if w0 is None:
        return stopped("Initial jaw command returned no measured width.")
    w1 = jaw(1)
    if w1 is None or abs(w1 - w0) < 0.01:
        return stopped("Could not distinguish open and closed jaw endpoints at rest.")
    opened = -1 if w0 > w1 else 1
    closed = -opened
    low, high = min(w0, w1), max(w0, w1)
    retry = params.get("recovery") in (True, "retry", "retry_grasp")

    def open_jaws(stage):
        w = jaw(opened)
        if w is None or w < high - 0.003:
            return "Jaw opening unconfirmed during " + stage + "."
        return ""

    for action, label, dest in plan:
        drawer = action != "place"
        source = "handle of " + label if drawer else label
        err = open_jaws("preparation for " + source)
        if err:
            return stopped(err)
        for attempt in range(2 if retry else 1):
            p = locate(source)
            if p is None:
                return stopped("No visible grounded surface for " + source + ".")
            if drawer:
                # A visible paired rail supplies a direction and travel distance.
                # Many drawers conceal these landmarks. Do not guess their stroke.
                end = "front" if action == "open" else "rear"
                rail = " of slide rail of " + label
                fixed = locate(end + " travel stop" + rail)
                slider = locate("moving stop tab" + rail)
                if fixed is None or slider is None:
                    return stopped("Drawer travel is unknown: cannot locate the moving tab and "
                                   + end + " travel stop for " + label + ".")
                dx, dy, dz = [fixed[i] - slider[i] for i in range(3)]
                travel = (dx * dx + dy * dy) ** 0.5
                if abs(dz) > 0.015 or travel < 0.015:
                    return stopped("Rail landmarks do not resolve a horizontal stroke for "
                                   + label + ".")
                q = [p[0] + dx, p[1] + dy, p[2]]
            else:
                q = locate("clear area of " + dest)
                if q is None:
                    return stopped("No visible placement surface in the requested area: " + dest)
                if sum((p[i] - q[i]) ** 2 for i in range(3)) < 0.0001:
                    return stopped("Source and destination ground to indistinguishable points.")
            st = state()
            if st is None:
                return stopped("Gripper pose unknown before approaching " + source + ".")
            z = max(st["xyz"][2], p[2] + 0.09, q[2] + 0.09)
            for target, stage in ((above(st["xyz"], z), "raising gripper"),
                                  (above(p, z), "approaching " + source),
                                  (p, "descending to " + source)):
                err = move(target, opened, stage)
                if err:
                    return stopped(err)
            w = jaw(closed)
            if w is None:
                return stopped("No jaw measurement after closing on " + source + ".")
            if low + 0.001 < w < high - 0.001:
                break
            if w >= high - 0.001:
                return stopped("No measurable closure around " + source + ".")
            err = open_jaws("empty grasp recovery")
            if err:
                return stopped(err)
            err = move(above(p, z), opened, "retreat from empty grasp")
            if err:
                return stopped(err)
            if not retry or attempt == 1:
                return stopped("Jaws reached the empty closed width on " + source + ".")

        if drawer:
            steps = [(q, "sliding " + label)]
        else:
            steps = [(above(p, z), "lifting " + label),
                     (above(q, z), "transporting " + label),
                     (above(q, q[2] + 0.035), "lowering " + label + " for release")]
        for target, stage in steps:
            err = move(target, closed, stage)
            if err:
                return stopped(err)
            st = state()
            if st is None or not low + 0.001 < st["width"] < high - 0.001:
                return stopped("Jaw separation no longer indicates contact after " + stage + ".")
        err = open_jaws("release of " + source)
        if err:
            return stopped(err)
        err = move(above(q, z), opened, "retreat after release")
        if err:
            return stopped(err)
    return {"status": "attempted",
            "reason": "Motion and release sequence completed. Task outcome requires external scoring."}
