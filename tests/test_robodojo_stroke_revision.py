import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.stroke_revision import shift_weights, transverse_shift


def test_observed_shift_is_transverse_and_restores_demonstrated_endpoint():
    start = np.array([[2., 1.], [5., 2.], [4., 4.]])
    observed = start.copy()
    observed[0, 0] -= 1.5
    direction, offset = transverse_shift(start, observed, [2., 0., .1])
    np.testing.assert_allclose(direction, [-1., 0.])
    np.testing.assert_allclose(offset, [0., 2.])
    path = np.column_stack(([0., 1., 3., 2., 1., 0.], np.zeros(6)))
    weights = shift_weights(path, direction)
    assert weights[0] == weights[-1] == 0 and weights[2] == 1
    with pytest.raises(ValueError, match="moving and stationary"):
        transverse_shift(start, observed, [0., 0., .1])


def test_return_preserves_grip_and_respects_release_budget():
    from benchmarks.robodojo_trax.compose_strokes import assemble

    a = np.zeros((12, 14))
    b = a.copy()
    path = np.zeros((3, 6))
    joined = assemble(a, b, 8, 5, path, 1, 18)
    np.testing.assert_array_equal(joined[:8], a[:8])
    np.testing.assert_array_equal(joined[11:], b[5:])
    with pytest.raises(ValueError, match="horizon"):
        assemble(a, b, 8, 5, path, 1, 17)
    b[6, 13] = 1
    with pytest.raises(ValueError, match="grip"):
        assemble(a, b, 8, 5, path, 1, 18)


def test_trim_closed_dwells_preserves_grip_transitions_and_motion():
    from benchmarks.robodojo_trax.compose_strokes import trim_closed_dwells

    commands = np.zeros((18, 14))
    commands[4:9, 7] = 1.
    commands[9:, 7] = 2.
    commands[14:, 13] = 1.
    result, removed = trim_closed_dwells(commands, 4, 13, 2)
    assert removed.tolist() == [8, 13]
    np.testing.assert_array_equal(result[-4:], commands[-4:])
    np.testing.assert_array_equal(result[:4], commands[:4])
    with pytest.raises(ValueError, match="Insufficient"):
        trim_closed_dwells(commands, 4, 13, 3)
