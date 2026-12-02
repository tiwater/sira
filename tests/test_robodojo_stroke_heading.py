import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmarks.robodojo_trax.stroke_heading import aim_at_opening, rotate_working_pose


def test_heading_aligns_observed_travel_with_opening_and_preserves_height():
    src = np.array([20., 20.])
    final = np.array([8., 30.])
    ends = np.array([[10., 15.], [10., 25.]])
    pivot, turn, fraction, miss = aim_at_opening(src, final, ends, np.eye(3))
    assert fraction > 1 and miss == pytest.approx(10*10/12-5)
    moved = Rotation.from_euler("z", turn).apply(np.r_[final-src, 0])
    assert moved[0] < 0 and abs(moved[1]) < 1e-10
    pose = np.eye(4)
    pose[:3, 3] = [22., 24., 2.]
    np.testing.assert_allclose(rotate_working_pose(pose, pivot, turn, 0), pose)
    revised = rotate_working_pose(pose, pivot, turn, 1)
    assert revised[2, 3] == pose[2, 3]
    with pytest.raises(ValueError, match="parallel"):
        aim_at_opening(src, src+[0, 5], ends, np.eye(3))


def test_visible_footprints_exclude_occupied_rim_and_undersized_gaps():
    from benchmarks.robodojo_trax.stroke_heading import clear_opening

    ends = [[0., 0.], [0., 30.]]
    target = [[7., 12.], [7., 16.]]
    obstacle = [[1., 10.], [1., 14.]]
    clear, free = clear_opening(ends, target, [obstacle])
    assert free == [(2., 8.), (16., 28.)]
    np.testing.assert_allclose(clear, [[0., 16.], [0., 28.]])
    with pytest.raises(ValueError, match="No visible"):
        clear_opening(ends, target, [ends])
