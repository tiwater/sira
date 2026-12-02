import pytest
pytest.importorskip("numpy")
pytest.importorskip("scipy")

from copy import deepcopy

import numpy as np
import pytest

from benchmarks.robodojo_trax.carry_intent import carry_arms


def test_keep_requires_a_verified_closed_command_in_the_current_episode():
    target = {"left":{"gripper_closed": True}, "right":{"gripper_closed": False}}
    response = dict(mode="eef", request_id="new", target=target)
    prior = dict(decision=1, start_tick=3, end_tick=5, executed_steps=2, terminal=False,
                 response=dict(mode="eef", request_id="previous", target=deepcopy(target)),
                 correction_result=dict(final_arrival_verified=True, executed_steps=2),
                 simulator_decision_receipt=dict(episode_id="ep", decision=1, step_id=3,
                                                 status="decision_received_not_execution_ack"))
    actions = np.zeros((2,14))
    def eligible(episode="ep"):
        return carry_arms(prior, actions, response, episode=episode, decision=2, tick=5)
    assert eligible() == ["left"]
    with pytest.raises(ValueError, match="reconcile"):
        eligible("stale")
    actions[-1,6] = .1
    assert eligible() == []
    actions[-1,6] = 0.
    prior["correction_result"]["final_arrival_verified"] = False
    assert eligible() == []
    prior["correction_result"]["final_arrival_verified"] = True
    response["target"]["left"]["gripper_closed"] = False
    response["target"]["right"]["gripper_closed"] = True
    assert eligible() == []
