import numpy as np
import pytest

from sira.visual_binding import StationaryTargetBindings


def scene():
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[5:15, 5:15] = [150, 10, 15]
    rgb[18:28, 18:28] = [40, 56, 120]
    return rgb, np.ones((32, 32), np.float32)


def test_remaining_object_requires_live_data_but_issued_target_can_move():
    rgb, depth = scene()
    bindings = StationaryTargetBindings()
    assert bindings.bind(
        "episode/camera", 0, rgb, depth, [("a", (10, 10)), ("b", (23, 23))]
    )
    rgb[5:15, 5:15] = 0
    points, reason = bindings.observe("episode/camera", 8, rgb, depth, ["a"])
    assert points == {"b": (23, 23)} and reason is None
    depth[23, 23] = 0.8
    assert bindings.observe("episode/camera", 9, rgb, depth, ["a"])[0] is None


@pytest.mark.parametrize(
    "failure", ["replacement", "occlusion", "restart", "old_frame", "unknown_label"]
)
def test_drift_or_incomplete_execution_cannot_rebind_a_referent(failure):
    rgb, depth = scene()
    bindings = StationaryTargetBindings()
    assert bindings.bind("old", 10, rgb, depth, [("a", (10, 10))])
    view, step, issued = "old", 11, []
    if failure == "replacement":
        rgb[8:13, 8:13] = [10, 150, 10]
    if failure == "occlusion":
        depth[10, 10] = np.nan
    if failure == "restart":
        view = "new"
    if failure == "old_frame":
        step = 9
    if failure == "unknown_label":
        issued = ["other"]
    assert bindings.observe(view, step, rgb, depth, issued)[0] is None
    assert not bindings.bind(view, step, rgb, depth, [("a", (23, 23))])
    fresh_rgb, fresh_depth = scene()
    assert bindings.observe("old", 12, fresh_rgb, fresh_depth, [])[0] is None


def test_binding_is_atomic_when_labels_or_pixels_conflict():
    rgb, depth = scene()
    bindings = StationaryTargetBindings()
    assert not bindings.bind("v", 0, rgb, depth, [("a", (10, 10)), ("b", (10, 10))])
    assert not bindings.bind("v", 0, rgb, depth, [("a", (10, 10)), ("a", (23, 23))])
    assert not bindings.bind("v", 0, rgb, depth, [("a", (10, 10)), ("b", (0, 0))])
    assert not bindings.samples and bindings.last_step is None


def test_changed_progress_needs_a_new_observation_and_cannot_roll_back():
    rgb, depth = scene()
    for same_tick in (False, True):
        bindings = StationaryTargetBindings()
        assert bindings.bind("v", 0, rgb, depth, [("a", (10, 10)), ("b", (23, 23))])
        points, _ = bindings.observe("v", 0 if same_tick else 1, rgb, depth, ["a"])
        if same_tick:
            assert points is None
        else:
            assert points == {"b": (23, 23)}
            assert bindings.observe("v", 2, rgb, depth, [])[0] is None
