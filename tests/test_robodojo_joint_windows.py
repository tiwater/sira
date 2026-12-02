import pytest
pytest.importorskip("numpy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.joint_windows import stitch


def test_stitched_windows_preserve_transferred_samples_and_grips():
    parent = np.zeros((30, 14))
    win = parent[5:10].copy()
    win[:, 7] = np.arange(5)+1
    result = stitch(parent, [(10, win)], 4, 25, 1)
    assert np.array_equal(result[10:15], win)
    assert np.array_equal(result[:5], parent[:5])
    assert np.array_equal(result[25:], parent[25:])
    assert np.array_equal(result[:, [*range(7), 13]], parent[:, [*range(7), 13]])
    with pytest.raises(ValueError, match="Overlapping"):
        stitch(parent, [(10, win), (13, win)], 4, 25, 1)
    win[:, 6] = 1
    with pytest.raises(ValueError, match="grip"):
        stitch(parent, [(10, win)], 4, 25, 1)
