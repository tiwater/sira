import pytest
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.engagement_revision import demonstrated_strokes, engagement_profile


def test_engagement_adjustment_ends_at_first_complete_withdrawal():
    z = np.array([0., .04, .02, 0., .01, .03, .01, -.01, .03])
    start, trough, end, weights = engagement_profile(z)
    assert (start, trough, end) == (1, 3, 5)
    np.testing.assert_array_equal(weights[[0, trough-start, -1]], [0., 1., 0.])
    with pytest.raises(ValueError):
        engagement_profile(z[:4])


def test_moving_support_arm_excludes_a_demonstration_pass():
    t = np.arange(60)
    working = np.column_stack((t*.004, t*0., .02*np.cos(t*np.pi/10)))
    static = np.zeros_like(working)
    held = np.ones(60, dtype=bool)
    assert demonstrated_strokes(working, static, held) == [10, 30, 50]
    assert demonstrated_strokes(working, working, held) == []
