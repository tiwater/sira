import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.compose_replay import composition_evidence


def test_pickup_region_detects_changed_scene_without_charging_background():
    before = dict(cam_high=np.zeros((12, 20, 3), dtype=np.uint8), states=np.zeros(14),
                  eef_positions=np.zeros((2, 3)))
    after = {key: value.copy() for key, value in before.items()}
    after["cam_high"][:, 10:] = 255
    after["eef_positions"][0, 2] = .002
    delta = composition_evidence(before, after, [5, 2, 15, 6])
    assert delta["changed_pixel_fraction_above_20"] == .5
    assert delta["max_eef_position_delta_m"] == .002
    with pytest.raises(ValueError, match="outside"):
        composition_evidence(before, after, [-2, 0, 2, 3])


def test_time_matched_appearance_cannot_mask_target_motion():
    from benchmarks.robodojo_trax.compose_replay import matched_control_evidence
    rng = np.random.default_rng(41)
    image = rng.integers(0, 256, (110, 130, 3), dtype=np.uint8)
    shifted = np.roll(image, 3, axis=1)
    before = dict(cam_high=image, states=np.zeros(14), eef_positions=np.zeros((2, 3)))
    after = dict(before, cam_high=shifted)
    anchors = [[36, 45, 13], [82, 55, 13]]
    row = matched_control_evidence(before, after, after, [5, 5, 120, 100], anchors)
    assert row["changed_pixel_fraction_above_20"] == 0
    assert row["max_landmark_displacement_px"] > 2.5
    with pytest.raises(ValueError, match="overlap"):
        matched_control_evidence(before, after, after, [5, 5, 120, 100], anchors[:1] * 2)


def test_handoff_requires_both_pickup_and_destination_and_measured_robot_state():
    from benchmarks.robodojo_trax.review_handoff import continuation
    reference = dict(cam_high=np.zeros((20, 30, 3), dtype=np.uint8), states=np.zeros(14),
                     eef_positions=np.zeros((2, 3)))
    regions = dict(pickup=[1, 1, 8, 8], destination=[12, 9, 22, 15])
    limits = dict(pickup=.01, destination=.01, max_state_delta=.001, max_eef_position_delta_m=.001)
    assert continuation(reference, reference, regions, limits)["continue"]
    moved = {k: v.copy() for k, v in reference.items()}
    moved["cam_high"][9:14, 12:18] = 40
    decision = continuation(moved, reference, regions, limits)
    assert not decision["continue"] and decision["observed"]["pickup"] == 0
    assert "destination" in decision["reason"]
    for invalid in (dict(reference, states=[0]), dict(reference, cam_high=None)):
        assert not continuation(invalid, reference, regions, limits)["continue"]
