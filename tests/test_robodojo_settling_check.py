import pytest
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import json
from copy import deepcopy
from pathlib import Path

import pytest
from benchmarks.robodojo_trax.settling_check import confirmed_hold

RECEIPT = (Path(__file__).resolve().parents[1] /
           "experiments/robodojo-eef-correction/native-pack-development/donor40/closure-receipt.json")


def test_hold_only_preserves_acknowledged_setpoints_at_verified_pose():
    receipt = json.loads(RECEIPT.read_bytes())
    action = receipt["response"]
    previous = dict(episode_id="fixture", step_id=receipt["start_tick"], request_id=action["request_id"])
    decision = dict(response=action, request_id=action["request_id"])
    current = dict(episode_id="fixture", step_id=receipt["end_tick"], request_id="fresh", previous_result=receipt,
                   current_eef={s: dict(frame="environment_origin", link="link6", **p) for s,p in action["target"].items()})
    hold = confirmed_hold(current, previous, decision)
    assert hold["target"] == action["target"] and hold["request_id"] == "fresh"
    for broken in ("ack", "pose", "identity", "grip", "samples"):
        mismatch = deepcopy(current)
        if broken == "ack":
            mismatch["previous_result"]["correction_result"]["ack_rows_missing"] = 1
        elif broken == "pose":
            mismatch["current_eef"]["right"]["position"][2] += .01
        elif broken == "identity":
            mismatch["request_id"] = previous["request_id"]
        elif broken == "grip":
            mismatch["previous_result"]["executed_gripper_closed"][-1]["left"] = False
        else:
            mismatch["previous_result"]["correction_result"]["events"][-1]["samples"][-1]["step_id"] -= 1
        assert confirmed_hold(mismatch, previous, decision) is None, broken
