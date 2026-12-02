import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.support_relocation import support_shift


def test_support_motion_uses_world_distance_and_direction():
    plane = np.diag([20., 10., 1.])
    edge = [[-2, 0], [2, 0]]
    assert np.allclose(support_shift(plane, edge, [60, 40], 1.), [.6, .8])
    with pytest.raises(ValueError, match="shorter"):
        support_shift(plane, edge, [60, 40], 6.)
    with pytest.raises(ValueError, match="distinct"):
        support_shift(plane, [[0, 0], [0, 0]], [60, 40], 1.)
