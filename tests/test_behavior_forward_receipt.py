import numpy as np
import pytest

from benchmarks.behavior_rgbd_pilot import BehaviorHost


@pytest.mark.parametrize(
    ("depth", "metres", "reason"),
    [
        (np.nan, 0.4, "insufficient_depth"),
        (0.6, 0.4, "insufficient_clearance"),
        (2, 0.5, "distance_out_of_range"),
    ],
)
def test_rejected_forward_never_dispatches(depth, metres, reason):
    host = object.__new__(BehaviorHost)
    host.obs = {"cam_head_depth_m": np.full((12, 12), depth)}
    host.dispatch = lambda *args, **kwargs: pytest.fail(
        "Rejected motion was dispatched"
    )
    receipt = host.forward(metres)
    assert (
        not receipt["ok"] and not receipt["dispatched"] and receipt["reason"] == reason
    )


def test_executed_stall_is_distinct_from_rejection_and_is_not_retried():
    host = object.__new__(BehaviorHost)
    host.obs = {"cam_head_depth_m": np.full((12, 12), 2.0)}
    calls = []

    def dispatch(op, **arguments):
        calls.append((op, arguments))
        return {"reached": False, "stalled": True, "final_position_error_m": 0.22}

    host.dispatch = dispatch
    receipt = host.forward(0.4)
    assert receipt == {
        "ok": False,
        "dispatched": True,
        "commanded_m": 0.4,
        "stalled": True,
        "final_position_error_m": 0.22,
    }
    assert calls == [("base_move", {"dx": 0.4, "dy": 0, "dyaw": 0})]


def test_up_to_moves_once_with_observed_clearance_and_rejects_negligible_progress():
    host = object.__new__(BehaviorHost)
    host.obs = {"cam_head_depth_m": np.full((12, 12), 0.63)}
    calls = []

    def dispatch(op, **arguments):
        calls.append(arguments["dx"])
        return {"reached": True}

    host.dispatch = dispatch
    assert host.forward_up_to(0.4)["commanded_m"] == pytest.approx(0.18)
    host.obs["cam_head_depth_m"][:] = 0.46
    assert host.forward_up_to(0.4)["dispatched"] is False
    assert calls == pytest.approx([0.18])
