import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import cv2
import numpy as np
import pytest

from benchmarks.robodojo_trax.silhouette_grasp import locate_instance


def test_material_instance_ignores_an_adjacent_different_object_and_refuses_duplicate():
    source = np.full((130, 200, 3), 50, np.uint8)
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[30:47, 42:58] = 1
    mask[47:86, 48:53] = 1
    color = [250, 223, 115]
    source[mask > 0] = color
    target = np.full_like(source, 50)
    mat = np.array([[1., 0., 55.], [0., 1., 7.]])
    moved = cv2.warpAffine(mask, mat, source.shape[1::-1])
    target[moved > 0] = color
    target[35:70, 64:92] = color
    hit = locate_instance(source, target, mask, [50, 62])
    assert np.allclose(hit["pixel"], [105, 69], atol=1)
    target[mask > 0] = color
    with pytest.raises(ValueError, match="Unresolved"):
        locate_instance(source, target, mask, [50, 62])


def test_metric_yaw_respects_camera_handedness_and_projection_scale():
    from benchmarks.robodojo_trax.joint_registration import metric_yaw

    mask = np.zeros((50, 80), dtype=bool)
    mask[20:25, 12:65] = True
    # One metre of world y occupies twice as many pixels and image y points down.
    plane = np.diag([1., -2., 1.])
    yaw = metric_yaw(mask, [32, 22], [40, 26], 45, plane)
    assert np.isclose(yaw, np.arctan(.5))
    assert np.isclose(metric_yaw(mask, [32, 22], [40, 26], 0, plane), 0)
    with pytest.raises(ValueError, match="axis"):
        metric_yaw(np.ones((20, 20)), [10, 10], [10, 10], 15, plane)


def test_edge_transform_uses_shared_corner_with_partial_far_endpoint():
    from benchmarks.robodojo_trax.held_edge_pose import edge_transform
    anchor, shift, yaw = edge_transform(np.eye(3), [[2, 4], [7, 4]], [[3, 8], [3, 27]])
    np.testing.assert_allclose(anchor, [2, 4])
    np.testing.assert_allclose(shift, [1, 4])
    assert np.isclose(yaw, np.pi / 2)
    with pytest.raises(ValueError):
        edge_transform(np.eye(3), [[2, 4], [2, 4]], [[3, 8], [3, 27]])


def test_registered_phase_binds_its_source_and_reconciles_missing_peer_gap():
    import hashlib
    from benchmarks.robodojo_trax.registered_stage import phase_start, plan_phase
    actions = np.zeros((45, 14), np.float32)
    ref = dict(stage_start=15, apex=2, close=4, release=7, arm="left",
               stage_commands_sha256=hashlib.sha256(actions[15:23].tobytes()).hexdigest(),
               required_peer_gap=[.065, .16])
    assert phase_start(ref, actions) == 15
    with pytest.raises(ValueError, match="Peer gripper"):
        plan_phase(actions, ref, {"states": np.zeros(14)}, None)
    actions[16, 0] = .1
    with pytest.raises(ValueError, match="verified source"):
        phase_start(ref, actions)
