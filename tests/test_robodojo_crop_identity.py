import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
import pytest

from benchmarks.robodojo_trax.crop_identity import supported_crops


def test_crop_identity_requires_source_support_and_keeps_ambiguity():
    source = [-10, -1]
    matching = [-12, -2]
    misleading = [-11, -10]
    assert supported_crops([source, misleading, matching], 1) == [1]
    assert supported_crops([source, matching, matching], 1) == [0, 1]
    assert supported_crops([source, misleading], 1) == []
    assert supported_crops([misleading, matching], 1) == []
    assert supported_crops([source, [-12, -6]], 1) == []
    with pytest.raises(ValueError):
        supported_crops([source, [0, np.nan]], 1)


def test_repeated_views_must_agree_on_shape_contact_and_direction():
    from benchmarks.robodojo_trax.tiled_pickup import same_contact

    def hit(box, xy, yaw):
        return dict(box=box, fit=dict(pixel=xy, world_yaw_rad=yaw))

    a = hit([10, 10, 80, 60], [40, 30], np.pi - .01)
    assert same_contact(a, hit([11, 10, 80, 60], [40, 31], -np.pi + .01))
    assert not same_contact(a, hit([10, 10, 80, 60], [44, 30], np.pi))
    assert not same_contact(a, hit([10, 10, 80, 60], [40, 30], 0))
    assert not same_contact(a, hit([30, 10, 100, 60], [40, 30], np.pi))
