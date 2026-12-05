def run_policy(mcp, params):
    progress = {"observed_surfaces": {}, "verified_placements": []}

    def stop(reason):
        return {"status": "stopped", "reason": reason, "progress": progress}

    instruction = params.get("instruction")
    if not isinstance(instruction, str):
        return stop("Missing English instruction.")
    compiled = "gather all objects into one cabinet and sort the glasses and bowls to opposite sides"
    if " ".join(instruction.lower().split()).rstrip(".") != compiled:
        return stop("The live instruction differs from the supplied compilation.")

    def observe(label):
        result = mcp.locate(label=label)
        if not isinstance(result, dict) or result.get("ok") != True:
            return False
        xyz = result.get("xyz")
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            return False
        for value in xyz:
            if type_is_invalid(value):
                return False
        progress["observed_surfaces"][label] = list(xyz)
        return True

    def type_is_invalid(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return True
        return value != value or abs(value) == float("inf")

    if not observe("drinking glass"):
        return stop("Could not ground a drinking glass at a measured surface point.")
    if not observe("cabinet shelf"):
        return stop("Could not ground an exposed cabinet shelf for placement.")
    if not observe("left side of cabinet shelf"):
        return stop("Could not ground the shelf region intended for glasses.")
    if not observe("bowl"):
        return stop("Could not ground a bowl at a measured surface point.")
    if not observe("right side of cabinet shelf"):
        return stop("Could not ground the shelf region intended for bowls.")

    return stop(
        "Grounded candidate source and destination surfaces. The available "
        "measurements cannot confirm that a selected glass or bowl is held "
        "for transport. Single-point grounding also cannot enumerate all "
        "objects for the gathering clause."
    )
