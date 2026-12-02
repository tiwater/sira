import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

from benchmarks.robodojo_trax import relative_landmark as relation


def test_compare_retains_unknown_when_object_or_edge_is_ambiguous(monkeypatch):
    def scene(xs):
        image = np.zeros((90, 100, 3), np.uint8)
        for x in xs:
            image[39:48, x-4:x+5] = [20, 220, 230]
        return image

    mask = np.ones((90, 100), np.uint8)
    check = relation.RelativeLandmarkCheck(scene([57]), mask, [[50, 15], [50, 75]], [57, 43])
    monkeypatch.setattr(relation, "_patch_motion", lambda *args: (np.eye(2, 3), 8, 8))
    assert check.compare(scene([57]))["status"] == "same_side"
    assert check.compare(scene([43]))["status"] == "opposite_side"
    for xs in ([], [50], [43, 57]):
        assert check.compare(scene(xs))["status"] == "unknown"

    def missing_edge(*args):
        raise ValueError("No common object motion")

    monkeypatch.setattr(relation, "_patch_motion", missing_edge)
    assert check.compare(scene([57]))["status"] == "unknown"
