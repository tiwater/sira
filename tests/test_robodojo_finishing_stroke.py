import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.finishing_stroke import edge_rotation


def test_finishing_stroke_aligns_ordered_edges_without_reflecting_the_work_surface():
    source = [[3., 2.], [4., 2.]]
    target = [[1., -1.], [1., -4.]]
    rotation = edge_rotation(source, target)
    assert np.allclose(rotation.apply([1, 0, 0]), [0, -1, 0])
    assert np.allclose(rotation.apply([0, 0, 1]), [0, 0, 1])
    with pytest.raises(ValueError, match="Degenerate"):
        edge_rotation(source, [target[0], target[0]])
