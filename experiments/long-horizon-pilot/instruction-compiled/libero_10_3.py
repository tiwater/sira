def run_policy(mcp, params):
    instruction = " ".join(params.get("instruction", "").lower().split()).rstrip(".")
    compiled = "put the black bowl in the bottom drawer of the cabinet and close it"
    progress = []

    def result(status, reason):
        return {"status": status, "reason": reason, "progress": progress}

    def point(label):
        observation = mcp.locate(label=label)
        if observation.get("ok") is False and params.get("recovery") is True:
            observation = mcp.locate(label=label)
        xyz = observation.get("xyz")
        if observation.get("ok") is True and isinstance(xyz, (list, tuple)):
            if len(xyz) == 3 and all(isinstance(v, (int, float)) and abs(v) < float("inf") for v in xyz):
                return list(xyz)
        return None

    def move(xyz, grip):
        return mcp.move(xyz=xyz, grip=grip).get("ok") is True

    def width(reading):
        value = reading.get("width")
        if isinstance(value, (int, float)) and 0 <= value < float("inf"):
            return value
        return None

    if instruction != compiled:
        return result("stopped", "The live request differs from the supplied compiled instruction.")

    rim = point("near rim of black bowl")
    if rim is None:
        return result("stopped", "The black bowl's near rim could not be located.")
    floor = point("exposed interior floor of bottom cabinet drawer")
    if floor is None:
        return result("stopped", "No visible placement surface was located inside the bottom drawer.")

    opened = width(mcp.grip(value=-1))
    if opened is None or opened <= 0.004:
        return result("stopped", "An open jaw separation could not be established.")

    travel_z = max(rim[2], floor[2]) + 0.12
    if not move([rim[0], rim[1], travel_z], -1):
        return result("stopped", "The approach above the bowl did not report convergence.")
    if not move(rim, -1):
        return result("stopped", "The descent to the bowl rim did not report convergence.")
    closed = width(mcp.grip(value=1))
    if closed is None or closed <= 0.001 or closed >= opened - 0.001:
        return result("stopped", "Jaw separation after closing gave no usable evidence of a rim grasp.")

    if not move([rim[0], rim[1], travel_z], 1):
        return result("stopped", "The lift did not report convergence.")
    progress.append("Lift motion converged after closing at the bowl rim.")
    lifted = point("near rim of black bowl")
    held_width = width(mcp.state())
    if lifted is None or held_width is None or abs(held_width - closed) > 0.003:
        return result("stopped", "Bowl motion or jaw engagement after the lift could not be established.")
    if any(abs(lifted[i] - [rim[0], rim[1], travel_z][i]) > 0.025 for i in range(3)):
        return result("stopped", "The observed bowl rim did not track the gripper lift.")

    center = point("center of black bowl interior")
    if center is None:
        return result("stopped", "The lifted bowl's interior could not be located for placement.")
    target_x = floor[0] + lifted[0] - center[0]
    target_y = floor[1] + lifted[1] - center[1]
    release_z = floor[2] + lifted[2] - center[2] + 0.015
    if release_z <= floor[2] or release_z >= travel_z:
        return result("stopped", "The observed bowl geometry did not establish a usable descent height.")
    if not move([target_x, target_y, travel_z], 1):
        return result("stopped", "Transport above the drawer did not report convergence.")
    if not move([target_x, target_y, release_z], 1):
        return result("stopped", "The placement descent did not report convergence.")
    released = width(mcp.grip(value=-1))
    if released is None or released < opened - 0.003:
        return result("stopped", "Jaw reopening at the placement point could not be established.")
    progress.append("Jaws reopened at the bottom-drawer placement point. Placement is unverified.")
    if not move([target_x, target_y, travel_z], -1):
        return result("stopped", "Retraction after the placement attempt did not report convergence.")
    return result("stopped", "Drawer closure remains pending. The available observations do not establish its slide axis or closing travel.")
