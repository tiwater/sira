import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.robodojo_trax.held_placement import heading_carry


def test_carry_can_preserve_a_tilted_grasp():
    rotation = Rotation.from_euler("x", .3).as_matrix() @ Rotation.from_euler("y", np.pi / 2).as_matrix()

    def pose_at(xyz):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = xyz
        return pose

    class Guard:
        def validate_path(self, path):
            assert np.max(np.abs(np.diff(path, axis=0))) < .1

    target = np.array([.012, 0., .005])
    args = (np.zeros(3), pose_at, (-1., 1.), Guard(), np.zeros(3), target, 0., .015, .6)
    with pytest.raises(ValueError, match="No supported carrying arc"):
        heading_carry(*args)
    path = heading_carry(*args, preserve_jaw_inclination=True)
    np.testing.assert_allclose(path[-1], target, atol=.003)
    assert path[:, 2].max() >= .014


def test_diagonal_descent_can_enter_a_restricted_endpoint():
    rotation = Rotation.from_euler("y", np.pi / 2).as_matrix()

    def pose_at(xyz):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = xyz
        return pose

    class Guard:
        def validate_path(self, path):
            if np.any((path[:, 0] > .02) & (path[:, 2] > .014)):
                raise ValueError("Elevated path blocked")

    target = np.array([.03, 0., 0.])
    args = (np.array([0., 0., .02]), pose_at, (-1., 1.), Guard(), np.zeros(3),
            target, 0., .02, .6)
    with pytest.raises(ValueError, match="No supported carrying arc"):
        heading_carry(*args)
    path = heading_carry(*args, diagonal_descent=True)
    np.testing.assert_allclose(path[-1], target, atol=.003)
