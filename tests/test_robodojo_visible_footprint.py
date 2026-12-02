import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")

import pytest
from benchmarks.robodojo_trax.visible_footprint import best_placement


def test_visible_opening_requires_feasible_angle_and_full_containment():
    shape = [[0,0],[8,0],[8,2],[0,2]]
    regions = [[[5,3],[7,3],[7,11],[5,11]]]
    direct = best_placement(shape, regions, (16,16), [0])
    assert not direct["fully_inside"]
    result = best_placement(shape, regions, (16,16), [0,90])
    assert result["fully_inside"] and result["angle_deg"] == 90
    with pytest.raises(ValueError, match="silhouette"):
        best_placement(shape, [[[1,1],[2,2],[3,3]]], (16,16), [0])
