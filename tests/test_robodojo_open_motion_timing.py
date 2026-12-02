import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.open_motion_timing import protected_intervals


def test_either_gripper_protects_contacts_and_overlapping_transition_guards():
    actions = np.ones((16, 14))
    actions[4:6, 6] = .3
    actions[9, 13] = .98
    np.testing.assert_array_equal(protected_intervals(actions, 2), [[2, 12]])
    np.testing.assert_array_equal(protected_intervals(actions, 0), [[4, 6], [9, 10]])
    assert protected_intervals(np.ones((2, 14)), 5).shape == (0, 2)
    actions[0, 13] = -1
    with pytest.raises(ValueError, match="opening"):
        protected_intervals(actions, 1)
