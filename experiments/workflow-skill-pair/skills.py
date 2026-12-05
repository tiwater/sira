"""Coffee capabilities compiled into the same host sandbox as the archived policy.

Each skill returns an outcome label for routing, or a terminal response for the host.
Only host observations/receipts may establish a fact about the scene.
"""


def escalate(sdk, c, reason):
    prefix = c["prefix"] or "coffee-policy-invalid-request"
    retract = sdk.retract_safe_pose(command_id=prefix + ":retract")
    result = sdk.escalate_to_human_operator(c["order_id"], reason, command_id=prefix + ":escalate")
    return {"status": "escalated_to_human", "reason": reason, "retract_result": retract, "escalation_result": result}


def pause(sdk, reason, candidates):
    sdk.request_operator_confirmation(reason, candidates)
    return {"status": "paused_for_operator", "reason": reason}


def visible_cups(scene):
    threshold = scene.get("confidence_threshold")
    if threshold is None:
        return []
    return [o for o in scene.get("objects", []) if o.get("id") and o.get("cup_type")
            and o["cup_type"] != "flexible_bag" and o.get("confidence", -1.0) >= threshold]


def identifiable(scene, cup):
    confirmed = scene.get("operator_confirmed_cup_id")
    return len([o for o in visible_cups(scene) if o["id"] == cup]) == 1 and (not confirmed or confirmed == cup)


def order(sdk, c):
    if not c["order_id"] or not c["prefix"]:
        return escalate(sdk, c, "Missing order_id or command_prefix.")
    ticket = sdk.get_order(c["order_id"])
    if not ticket or ticket.get("order_id") != c["order_id"]:
        return escalate(sdk, c, "Order is missing or its identity does not match.")
    slot = c["slot"] or ticket.get("destination_slot")
    if not slot:
        return escalate(sdk, c, "No pickup destination was supplied.")
    if "NOGO" in slot.upper() or "STEAM" in slot.upper():
        return escalate(sdk, c, "The requested destination is a forbidden zone.")
    if not slot.startswith("$SLOT_PICKUP_"):
        return escalate(sdk, c, "The destination is not a pickup slot.")
    number = slot[len("$SLOT_PICKUP_"):]
    if not number or any(ch not in "0123456789" for ch in number) or not any(ch != "0" for ch in number):
        return escalate(sdk, c, "The pickup slot identifier is invalid.")
    if ticket.get("special_request"):
        return escalate(sdk, c, "The order requires unsupported manual operations.")
    if not ticket.get("drink"):
        return escalate(sdk, c, "The order has no drink specification.")
    if ticket.get("status") in ("completed", "delivered", "cancelled", "canceled", "rejected"):
        return escalate(sdk, c, "The order is already terminal; do not brew again.")
    c["slot"] = slot
    return "valid"


def bind(sdk, c):
    for poll in range(6):
        scene = sdk.observe_scene()
        if scene.get("control_ready") is not True:
            return {"status": "rejected_observation_not_ready"}
        machine = scene.get("coffee_machine", {})
        if machine.get("status") not in ("busy", "cleaning"):
            break
    if machine.get("status") == "fault":
        return escalate(sdk, c, "The coffee machine reports a fault.")
    resumed = machine.get("status") in ("running", "completed")
    if resumed:
        receipt = sdk.query_command_status(c["prefix"] + ":brew")
        if receipt.get("receipt") not in ("running", "done", "completed"):
            return escalate(sdk, c, "The existing brew cannot be reconciled with this command.")
    elif machine.get("status") != "idle" or machine.get("cup_filled"):
        return escalate(sdk, c, "The machine is not empty and idle.")
    cups = visible_cups(scene)
    confirmed = scene.get("operator_confirmed_cup_id")
    matches = [o for o in cups if o["id"] == confirmed] if confirmed else cups
    if len(matches) != 1:
        reason = "The confirmed cup is not uniquely visible at sufficient confidence." if confirmed else "Cup identity is missing or ambiguous."
        return pause(sdk, reason, cups)
    c["cup"] = matches[0]["id"]
    return "resumed" if resumed else "fresh"


def align(sdk, c):
    result = sdk.place_cup_under_machine(c["cup"], command_id=c["prefix"] + ":place")
    if result.get("receipt") != "done":
        return escalate(sdk, c, "Cup placement was not confirmed.")
    for attempt in range(2):
        scene = sdk.observe_scene()
        if scene.get("control_ready") is not True:
            sdk.retract_safe_pose(command_id=c["prefix"] + ":retract")
            return {"status": "rejected_observation_not_ready"}
        if not identifiable(scene, c["cup"]):
            sdk.retract_safe_pose(command_id=c["prefix"] + ":retract")
            return pause(sdk, "Cup identity is uncertain.", visible_cups(scene))
        machine = scene.get("coffee_machine", {})
        if machine.get("status") != "idle" or machine.get("cup_filled"):
            return escalate(sdk, c, "The machine is not ready for a new brew.")
        if scene.get("l2_pouring_safety", {}).get("safe_to_pour") is True:
            return "safe"
        if attempt == 0:
            result = sdk.recenter_cup_under_spout(c["cup"], command_id=c["prefix"] + ":recenter")
            if result.get("receipt") != "done":
                break
    return escalate(sdk, c, "Pouring safety is not affirmatively established.")


def start(sdk, c):
    result = sdk.start_coffee_machine(command_id=c["prefix"] + ":brew")
    receipt = result.get("receipt")
    if receipt in ("running", "done", "completed"):
        return "accepted"
    if receipt == "rejected":
        return escalate(sdk, c, "The brew command was rejected or remains unresolved.")
    return "uncertain"


def query(sdk, c):
    result = sdk.query_command_status(c["prefix"] + ":brew")
    if result.get("receipt") in ("running", "done", "completed"):
        return "accepted"
    return escalate(sdk, c, "The brew command was rejected or remains unresolved.")


def wait(sdk, c):
    result = sdk.wait_for_coffee_ready(command_id=c["prefix"] + ":wait-ready")
    if result.get("receipt") == "done":
        return "ready"
    return escalate(sdk, c, "Coffee readiness was not confirmed.")


def inspect(sdk, c):
    scene = sdk.observe_scene()
    machine = scene.get("coffee_machine", {})
    if scene.get("control_ready") is not True or machine.get("status") not in ("idle", "completed") or machine.get("cup_filled") is not True:
        return escalate(sdk, c, "The finished brew could not be verified.")
    if not identifiable(scene, c["cup"]):
        sdk.retract_safe_pose(command_id=c["prefix"] + ":retract")
        return pause(sdk, "The filled cup cannot be confidently identified for delivery.", visible_cups(scene))
    return "verified"


def deliver(sdk, c):
    result = sdk.retrieve_and_deliver_cup(c["cup"], c["slot"], command_id=c["prefix"] + ":deliver")
    if result.get("receipt") == "done":
        return "delivered"
    return escalate(sdk, c, "Physical delivery was not confirmed.")


def close_order(sdk, c):
    result = sdk.complete_order_delivery(c["order_id"], c["cup"], c["slot"], command_id=c["prefix"] + ":complete")
    if result.get("receipt") == "done":
        return "recorded"
    return escalate(sdk, c, "Order completion was not confirmed.")


def handoff(sdk, c):
    return escalate(sdk, c, "Brew acknowledgement is uncertain; operator reconciliation required.")
