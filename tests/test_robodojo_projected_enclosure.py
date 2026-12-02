import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")

import numpy as np
from benchmarks.robodojo_trax.projected_enclosure import projected_overlap, support_outline


def test_enclosure_preserves_an_open_obstruction_and_abstains_on_missing_evidence():
    material = np.zeros((12, 12), bool)
    material[1:11, 1:11] = True
    material[4:6, 4:6] = False
    material[7:9, 7:] = False
    outline = support_outline(material, (3, 3))
    obj = np.zeros_like(material)
    obj[4:6, 4:6] = True
    assert projected_overlap(outline, obj) == dict(pixels=4, enclosed_pixels=4)
    obj[:] = False
    obj[7:9, 8:10] = True
    assert projected_overlap(outline, obj) == dict(pixels=4, enclosed_pixels=0)
    assert projected_overlap(support_outline(material, (0, 0)), obj) is None
    assert projected_overlap(outline, np.zeros_like(obj)) is None
