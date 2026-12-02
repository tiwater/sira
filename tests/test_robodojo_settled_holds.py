import pytest
pytest.importorskip("numpy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.settled_holds import removable_holds


def test_only_settled_repeated_setpoints_are_removed():
    commands = np.zeros((10, 14))
    commands[5:, 6] = 1.
    states = commands.copy()
    states[2, 0] = .05
    states[7, 6] = .8
    assert removable_holds(commands, states, .001, .005).tolist() == [4, 9]
    states[6, 5] = np.nan
    with pytest.raises(ValueError, match="missing"):
        removable_holds(commands, states, .001, .005)
