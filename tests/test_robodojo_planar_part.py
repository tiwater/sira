import pytest
pytest.importorskip("cv2")
pytest.importorskip("numpy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.planar_part import locate


def test_point_follows_unique_surface_and_ambiguous_instances_abstain():
    src = np.zeros((160, 200, 3), np.uint8)
    target = np.zeros_like(src)
    src[40:65, 30:64] = [170, 115, 60]
    target[80:105, 107:141] = src[40:65, 30:64]
    assert locate(src, target, [44, 50])["pixel"] == pytest.approx([121, 90], abs=0.1)
    target[30:55, 10:44] = src[40:65, 30:64]
    with pytest.raises(ValueError, match="Ambiguous"):
        locate(src, target, [44, 50])


def test_observed_parent_disambiguates_parts_and_excludes_partial_matches():
    src = np.zeros((160, 200, 3), np.uint8)
    target = np.zeros_like(src)
    src[40:65, 30:64] = [170, 115, 60]
    target[80:105, 107:141] = target[30:55, 10:44] = [170, 115, 60]
    hit = locate(src, target, [44, 50], target_bounds=[95, 70, 155, 120])
    assert hit["pixel"] == pytest.approx([121, 90], abs=0.1)
    with pytest.raises(ValueError, match="No matching"):
        locate(src, target, [44, 50], target_bounds=[115, 75, 155, 120])
