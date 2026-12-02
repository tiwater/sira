"""Simulator-only adapter for transport with a previously acknowledged closed setpoint."""
import numpy as np

from .demonstration import ARMS


def carry_arms(prior, actions, response, *, episode, decision, tick):
    """Identify same-arm closed-to-closed transport from a complete prior receipt."""
    receipt = prior["simulator_decision_receipt"]
    report = prior["correction_result"]
    old = prior["response"]
    if (decision < 1 or old["request_id"] == response["request_id"]
            or receipt.get("status") != "decision_received_not_execution_ack"
            or receipt["episode_id"] != episode or receipt["decision"] != decision-1
            or prior["decision"] != decision-1 or receipt["step_id"] != prior["start_tick"]
            or prior["end_tick"] != tick or prior["terminal"]
            or prior["end_tick"]-prior["start_tick"] != prior["executed_steps"]
            or report.get("ack_rows_missing", 0) != 0
            or report["executed_steps"] != prior["executed_steps"]
            or actions.shape != (prior["executed_steps"],14) or not np.isfinite(actions).all()):
        raise ValueError("Carry transport cannot reconcile the previous action record")
    if prior["executed_steps"] <= 0 or report["final_arrival_verified"] is not True:
        return []
    arms = []
    for i, arm in enumerate(ARMS):
        before, after = old["target"][arm], response["target"][arm]
        if (before["gripper_closed"] is True and after["gripper_closed"] is True
                and before.get("gripper_opening",0.) == after.get("gripper_opening",0.) == 0.
                and actions[-1,7*i+6] == 0.):
            arms.append(arm)
    return arms


def carry_client_type():
    from hybrid_rollout.robodojo.robodojo_server.gpt_only_client import GPTOnlyTools

    class CarryIntentClient(GPTOnlyTools):
        def execute_correction(self, response):
            if not self.history:
                return super().execute_correction(response)
            prior = self.history[-1]
            decision = len(self.history)
            with np.load(self.output/f"execution_{decision-1:03}.npz", allow_pickle=False) as data:
                arms = carry_arms(prior, data["actions"], response, episode=self.episode,
                                  decision=decision, tick=self.tick)
            if not arms:
                return super().execute_correction(response)
            intent = {s: ("keep" if s in arms else "closed" if response["target"][s]["gripper_closed"] else "open")
                      for s in ARMS}
            result = self._rpc("eef_short_motion", targets=[response["target"]], gripper_intent=intent,
                               minimum_steps=response["steps"], decision=decision,
                               teacher_request_id=self.request["request_id"])
            self.tick = result["step_id"]
            self.correction_result = dict(result["correction_result"], carry_intent=intent,
                                          prior_request_id=prior["response"]["request_id"])
            return result["steps"]
    return CarryIntentClient
