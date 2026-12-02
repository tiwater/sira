import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.pickup_evidence import PickupEvidence


def test_occupied_cleared_and_unseen_appearance():
    cleared = np.full((80, 80, 3), 180, dtype=np.uint8)
    occupied = cleared.copy()
    occupied[30:51, 36:45] = 30
    evidence = PickupEvidence(occupied, cleared, (40, 40))
    assert evidence.compare(occupied)["state"] == "resembles_occupied"
    assert evidence.compare(cleared)["state"] == "resembles_cleared"
    occluded = cleared.copy()
    occluded[30:51, 36:45] = [0, 255, 0]
    assert evidence.compare(occluded)["state"] == "unresolved"
    with pytest.raises(ValueError, match="changed region"):
        PickupEvidence(occupied, occupied, (40, 40))
    with pytest.raises(ValueError, match="geometry"):
        evidence.compare(cleared[:50])


def test_probe_with_unclear_site_writes_handoff_without_dispatch(tmp_path):
    import json
    from benchmarks.robodojo_trax.pickup_trial import run_trial

    cleared = np.full((80, 80, 3), 180, dtype=np.uint8)
    occupied = cleared.copy()
    occupied[30:51, 36:45] = 30
    artifact = tmp_path / "phase.npz"
    np.savez(artifact, before=occupied, after=cleared, pickup_pixel=[40, 40])
    observation = dict(cam_high=occupied, states=np.ones(14))
    assert (
        run_trial(artifact, None, None, observation, None, "episode", 8, tmp_path) == 8
    )
    record = json.loads((tmp_path / "pickup-outcome.json").read_bytes())
    assert record["episode_id"] == "episode"
    assert record["dispatched"] == 0
    assert record["reason"] == "pickup_precondition_unresolved"


def test_partial_silhouette_abstains_on_every_image_edge():
    from benchmarks.robodojo_trax.pickup_trial import complete_box

    assert complete_box([1, 1, 78, 58], (60, 80))
    for box in ([0.4, 1, 20, 20], [1, 0.8, 20, 20], [1, 1, 79.2, 20], [1, 1, 20, 59]):
        assert not complete_box(box, (60, 80))


def test_slow_approach_preserves_the_single_close_and_peer_state():
    from benchmarks.robodojo_trax.pickup_trial import pace_open_approach

    start = np.zeros(14, np.float32)
    start[[6, 13]] = 1
    actions = np.tile(start, (4, 1))
    actions[:, 0] = [1, 2, 3, 4]
    actions[2:, 6] = 0
    result = pace_open_approach(actions, start, 0, 3, 2)
    np.testing.assert_array_equal(result[:, 0], [0.5, 1, 1.5, 2, 3, 4])
    np.testing.assert_array_equal(result[:, 6], [1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(result[:, 7:], np.tile(start[7:], (6, 1)))
