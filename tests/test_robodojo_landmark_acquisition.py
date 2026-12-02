import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest
from benchmarks.robodojo_trax.landmark_acquisition import map_grasp


def test_visible_direction_transfers_grasp_when_the_far_endpoint_is_occluded():
    source = [[0., 0.], [4., 0.]]
    target = [[5., 3.], [5., 5.]]
    tip = np.array([3., .5, .8])
    mapped, _, ratio = map_grasp(source, target, np.eye(3), np.eye(3), tip)
    np.testing.assert_allclose(mapped, [4.5, 6., .8])
    assert ratio == .5
    with pytest.raises(ValueError, match="direction"):
        map_grasp(source, [target[0]] * 2, np.eye(3), np.eye(3), tip)


def test_projected_obstacle_detects_tool_extent_even_when_centerline_is_clear():
    from benchmarks.robodojo_trax.landmark_acquisition import projected_obstacle_overlaps

    def pose_at(offset):
        world = np.eye(4)
        world[:3, 3] = [offset, 0., 1.]
        return world

    projection = np.array([[10., 0., 20., 0.], [0., 10., 20., 0.], [0., 0., 1., 0.]])
    envelope = [[0, 0, 0], [.4, 0, 0], [.4, .4, 0], [0, .4, 0]]
    obstacle = [[22,22], [24,22], [24,24], [22,24]]
    blocked = projected_obstacle_overlaps([-1.,0.,1.], pose_at, projection, envelope, obstacle, (50,50))
    assert blocked == [1]


def test_staging_preview_cannot_export_predicted_scene_as_replay(tmp_path):
    import pytest
    from benchmarks.robodojo_trax.landmark_acquisition import compile_acquisition

    paths = [tmp_path / "unused"] * 5
    destination = tmp_path / "unobserved.npz"
    with pytest.raises(ValueError, match="no executable output"):
        compile_acquisition(*paths, destination, preview_offset_px=[2, 8])
    with pytest.raises(ValueError, match="finite pixel offset"):
        compile_acquisition(*paths, None, preview_offset_px=[float("nan"), 0])
    with pytest.raises(ValueError, match="output path"):
        compile_acquisition(*paths, None)
    assert not destination.exists()


def test_native_donor_pairs_post_ack_poses_with_their_executed_gripper_command(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from benchmarks.robodojo_trax import freeze_recovered_replay
    from benchmarks.robodojo_trax.landmark_acquisition import native_grasp_interval

    obs = tmp_path / "simulator" / "episode" / "observations"
    obs.mkdir(parents=True)
    for tick in range(4):
        np.savez(obs / f"{tick:06}.npz", states=np.full(14, tick),
                 eef_positions=[[0, 0, 0], [tick, 0, 0]],
                 eef_quaternions_wxyz=[[1, 0, 0, 0]] * 2)
    spec = dict(donor_frames=[1, 2, 3], donor_view_tick=0, donor_episode="episode",
                donor_trace_sha256="trace", task="pack", control_dt=.04, donor_arm="right",
                donor_view_sha256=hashlib.sha256((obs / "000000.npz").read_bytes()).hexdigest())
    actions = np.zeros((3, 14))
    actions[:, 13] = [1., .62, .58]
    monkeypatch.setattr(freeze_recovered_replay, "validated_dense_probe",
                        lambda *_: dict(source_episode="episode", trace_sha256="trace",
                                        task="pack", control_dt=.04, actions=actions))
    poses, opening, taught = native_grasp_interval(tmp_path, None, spec, lambda xyz, quat: xyz)
    np.testing.assert_array_equal(poses[:, 0], [1, 2, 3])
    np.testing.assert_array_equal(opening, [1., .62, .58])
    np.testing.assert_array_equal(taught, np.full(6, 2))
    with pytest.raises(ValueError, match="identity"):
        native_grasp_interval(tmp_path, None, dict(spec, donor_episode="wrong"), None)
