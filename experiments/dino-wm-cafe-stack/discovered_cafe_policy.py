def run_policy(mcp, params):
    def pause(reason):
        return {"status": "paused_for_operator", "reason": reason}

    def observe():
        state = mcp.observe_station()
        if not isinstance(state, dict) or state.get("status") != "ok":
            raise ValueError("Station observation unavailable")
        for field in (
            "cup_at_brewer",
            "cup_on_tray",
            "brew_completed",
            "lid_placed",
            "double_cup_anomaly_detected",
            "lid_unsealed_anomaly_detected",
            "rear_tray_slot_occluded",
            "wrist_cam_rear_hazard_detected",
        ):
            value = state.get(field)
            if value is not True and value is not False:
                raise ValueError("Missing or invalid observation: " + field)
        return state

    def single_at_brewer(state):
        return (
            state["cup_at_brewer"]
            and not state["cup_on_tray"]
            and not state["double_cup_anomaly_detected"]
        )

    def sealed_drink(state):
        return (
            state["brew_completed"]
            and state["lid_placed"]
            and not state["lid_unsealed_anomaly_detected"]
            and not state["double_cup_anomaly_detected"]
        )

    def ledger_for(command_id):
        ledger = mcp.query_brew_status(command_id=command_id)
        if (
            not isinstance(ledger, dict)
            or ledger.get("ok") is not True
            or ledger.get("command_id") != command_id
        ):
            raise ValueError("Brew ledger unavailable for this order")
        return ledger

    def committed_once(ledger):
        return ledger.get("committed") is True and ledger.get("brew_count") == 1

    def finish(state, command_id):
        if state["wrist_cam_rear_hazard_detected"]:
            return pause("Wrist camera detected a rear tray hazard")
        if state["cup_on_tray"] and sealed_drink(state):
            return {"status": "completed", "order_id": command_id}
        return pause("Sealed drink placement could not be confirmed")

    try:
        state = observe()
        command_id = params.get("order_id")
        if not isinstance(command_id, str) or not command_id.strip():
            cursor = state["cursor"]
            command_id = "carrier-order-{}-{}".format(cursor["scene_id"], cursor["epoch"])

        resume = params.get("hitl_resume") or {}
        prior_tools = resume.get("committed_non_idempotent_tools") or []
        ledger = ledger_for(command_id)
        if committed_once(ledger):
            if not state["brew_completed"]:
                return pause("Committed brew is missing from the station observation")
        elif (
            ledger.get("committed") is not False
            or ledger.get("brew_count") != 0
            or "brew_drink" in prior_tools
            or state["brew_completed"]
        ):
            return pause("Order ledger and brew state require reconciliation")

        if state["cup_on_tray"]:
            return finish(state, command_id)
        if state["wrist_cam_rear_hazard_detected"]:
            return pause("Wrist camera detected a rear tray hazard")

        if not state["cup_at_brewer"]:
            if state["brew_completed"] or state["lid_placed"]:
                return pause("Expected cup is missing from the brewer")
            mcp.extract_cup_from_stack()
            state = observe()

        if not state["cup_at_brewer"] or state["cup_on_tray"]:
            return pause("Cup extraction could not be confirmed")

        if state["double_cup_anomaly_detected"]:
            if state["brew_completed"] or state["lid_placed"]:
                return pause("Nested cups detected after filling or lidding")
            mcp.separate_stuck_cup()
            state = observe()

        if not single_at_brewer(state):
            return pause("A single cup at the brewer could not be confirmed")

        if not state["brew_completed"]:
            if state["lid_placed"] or state["lid_unsealed_anomaly_detected"]:
                return pause("Cup opening is obstructed before dispensing")
            try:
                mcp.brew_drink(command_id=command_id)
            except Exception:
                # The controller may have committed before the receipt was lost.
                pass
            ledger = ledger_for(command_id)
            state = observe()

        if not (
            committed_once(ledger)
            and state["brew_completed"]
            and single_at_brewer(state)
        ):
            return pause("One committed dispense into the cup could not be confirmed")

        if not state["lid_placed"] and not state["lid_unsealed_anomaly_detected"]:
            mcp.press_lid()
            state = observe()

        if state["lid_unsealed_anomaly_detected"]:
            if not single_at_brewer(state) or not state["brew_completed"]:
                return pause("Filled cup unavailable for lid repair")
            mcp.reseat_and_press_lid()
            state = observe()

        if not single_at_brewer(state) or not sealed_drink(state):
            return pause("Flush lid on the filled cup could not be confirmed")

        if state["rear_tray_slot_occluded"]:
            inspection = mcp.inspect_tray_wrist_cam()
            state = observe()
            if isinstance(inspection, dict):
                if inspection.get("wrist_cam_rear_hazard_detected") is True:
                    return pause("Wrist camera detected a rear tray hazard")
            if state["rear_tray_slot_occluded"]:
                if not isinstance(inspection, dict) or inspection.get("ok") is not True:
                    return pause("Rear tray inspection could not be confirmed")
            if not single_at_brewer(state) or not sealed_drink(state):
                return pause("Sealed cup unavailable for placement")

        if state["wrist_cam_rear_hazard_detected"]:
            return pause("Wrist camera detected a rear tray hazard")

        offset = state.get("recommended_tray_offset_y_mm")
        if (
            offset is True
            or offset is False
            or not isinstance(offset, (int, float))
            or not -float("inf") < offset < float("inf")
        ):
            return pause("Valid tray placement offset unavailable")

        mcp.place_cup_on_tray(offset_y_mm=offset)
        return finish(observe(), command_id)

    except Exception as error:
        return pause(str(error))
