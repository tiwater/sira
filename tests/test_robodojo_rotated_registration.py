import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")

import numpy as np
import pytest

from benchmarks.robodojo_trax import partial_registration as registration


def test_one_matching_orientation_cannot_trigger_a_transfer(monkeypatch):
    image = np.zeros((60, 80, 3), np.uint8)
    mask = np.ones(image.shape[:2], np.uint8)
    calls = []

    def match(*args):
        calls.append(1)
        return np.eye(2, 3), 8, 8

    monkeypatch.setattr(registration, "_patch_motion", match)
    result = registration.reacquire_rotated(image, image, mask, [[30, 30]], [0, 0])
    assert result == {"pixels": None, "matched_angles": [0]}
    assert len(calls) == 1


def test_consensus_checks_every_landmark(monkeypatch):
    image = np.zeros((60, 80, 3), np.uint8)
    mask = np.ones(image.shape[:2], np.uint8)
    monkeypatch.setattr(registration, "_patch_motion", lambda *args: (np.eye(2, 3), 8, 8))
    points = np.array([[10, 30], [70, 30]])
    assert registration.reacquire_rotated(image, image, mask, points, [-40, 40])["pixels"] is None
    result = registration.reacquire_rotated(image, image, mask, points, [-1, 0, 1, 90])
    assert np.allclose(result["pixels"], points, atol=.02)
    with pytest.raises(ValueError, match="landmarks"):
        registration.reacquire_rotated(image, image, mask, [[np.nan, 30]], [0, 1])
