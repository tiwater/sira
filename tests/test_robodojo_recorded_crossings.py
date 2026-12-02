import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from benchmarks.robodojo_trax.recorded_crossings import crossings


def test_crossing_requires_consistent_views_on_each_side():
    edge = np.array([[20, 0], [20, 40]])
    def seen(t, distance, rim=edge):
        return t, rim, dict(distance_px=distance, width_px=12, center=[20+distance, 20])

    first = seen(0, 6)
    assert len(crossings([first, seen(3, -5), seen(6, -9)])) == 1
    assert not crossings([first, seen(3, -5), (6, edge, None), seen(9, -9)])
    assert not crossings([first, seen(3, -5), seen(21, -9)])
    assert not crossings([first, seen(3, -5), seen(6, -9, edge+5)])
