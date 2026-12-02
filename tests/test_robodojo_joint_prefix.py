import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.joint_prefix import check_ack


def ack(tick=7):
    return dict(step_id=tick, source="student", valid=True, executed_action=np.zeros(14),
                obs=dict(states=np.zeros(14)), terminated=False, truncated=False)


def test_partial_chunk_requires_confirmed_terminal():
    row = ack()
    packet = dict(episode_id="sim", step_id=7, steps=[row])
    with pytest.raises(ValueError, match="partial"):
        check_ack(packet, "sim", 6, np.zeros((2, 14)))
    row["truncated"] = True
    assert check_ack(packet, "sim", 6, np.zeros((2, 14))) == [row]


@pytest.mark.parametrize("field,value", [
    ("step_id", 8), ("executed_action", np.ones(14)), ("source", "gpt_eef"), ("valid", False)])
def test_ack_binds_exact_native_execution(field, value):
    row = ack()
    row[field] = value
    packet = dict(episode_id="sim", step_id=7, steps=[row])
    with pytest.raises(ValueError):
        check_ack(packet, "sim", 6, np.zeros((1, 14)))


def test_cross_episode_ack_rejected():
    with pytest.raises(ValueError):
        check_ack(dict(episode_id="old", step_id=7, steps=[ack()]), "new", 6, np.zeros((1, 14)))


def test_benchmark_park_requires_open_verified_rest():
    from benchmarks.robodojo_trax.joint_prefix import parked_at_rest
    home = np.zeros(14)
    home[[6,13]] = 1
    assert parked_at_rest(home,home,home)
    for i,v in [(0,.1),(6,.4),(2,np.nan)]:
        drift = home.copy()
        drift[i] = v
        assert not parked_at_rest(drift,home,home)
        assert not parked_at_rest(home,drift,home)


def test_reset_retrieval_selects_exact_reference_despite_shared_background():
    from benchmarks.robodojo_trax.demo_bank import rank
    images = np.full((3,48,64,3),120.,np.float32)
    for i in range(len(images)):
        images[i,10:15,10+8*i:15+8*i,0] = 220.
    assert rank(images,images[2]).argmin() == 2


def test_free_motion_selection_preserves_closed_timing_across_chunk_boundaries():
    from benchmarks.robodojo_trax.joint_prefix import retain_gripper_timing

    actions = np.ones((9, 14))
    actions[3:6, 13] = .2
    actions[7, 6] = .7
    keep = retain_gripper_timing([2, 8], actions, [1., .3])
    np.testing.assert_array_equal(keep, [0, 2, 3, 4, 5, 6, 7, 8])


def test_protected_segments_can_span_selection_chunks():
    from benchmarks.robodojo_trax.joint_prefix import protected_source_mask

    mask = protected_source_mask([[0, 2], [14, 17]], 19)
    assert np.flatnonzero(mask[:15]).tolist() == [0, 1, 14]
    assert np.flatnonzero(mask[15:]).tolist() == [0, 1]
    for intervals in ([[0, 20]], [[1, 3], [2, 4]], [[2, 2]], [[.5, 1.5]]):
        with pytest.raises(ValueError):
            protected_source_mask(intervals, 19)
