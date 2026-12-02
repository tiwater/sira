import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

from benchmarks.robodojo_trax.inspect_progress import ProgressInspection


def test_detects_partial_progress_only_after_visibility_returns():
    def scene(x, visible=True):
        rgb = np.zeros((80, 100, 3), dtype=np.uint8)
        if visible:
            rgb[24:32, x:x+8] = [255, 165, 0]
        rgb[40:48, 60:68] = [50, 200, 200]
        rgb[65:73, 20:28] = [255, 165, 0]  # Unrelated, stationary reset component.
        return rgb

    boxes = [{"box": [30, 24, 38, 32]}, {"box": [60, 40, 68, 48]}]
    monitor = ProgressInspection(scene(30), boxes)
    assert monitor.observe(scene(30)) is None
    assert monitor.observe(scene(30)) is None
    assert monitor.observe(scene(12)) is None
    assert monitor.observe(scene(12, False)) is None
    assert monitor.observe(scene(12)) is None
    positions, displacement = monitor.observe(scene(12))
    assert displacement[0] > 1 and displacement[1] == 0
    assert not monitor.confirm(positions, boxes)
    assert not monitor.confirm(positions, boxes[1:])
    assert monitor.confirm(positions, [{"box": [12, 24, 20, 32]}, boxes[1]])
