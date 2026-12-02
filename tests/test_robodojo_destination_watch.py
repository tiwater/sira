import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

from benchmarks.robodojo_trax.destination_watch import DestinationWatch


def test_destination_watch_requires_persistent_multi_region_change():
    watch = DestinationWatch(dict(regions=[[0, 0, 2, 2], [2, 0, 2, 2]], channel_delta=20,
                                  changed_fraction=.01, changed_regions=2, consecutive=2))
    image = np.zeros((2, 4, 3), np.uint8)
    assert watch({"cam_high": image})["reference_acquired"]
    image[:, :2] = 255
    assert watch({"cam_high": image})["consecutive_changed"] == 0
    image[:] = 255
    assert watch({"cam_high": image})["continue"]
    image[:] = 0
    assert watch({"cam_high": image})["consecutive_changed"] == 0
    image[:] = 255
    assert watch({"cam_high": image})["continue"]
    assert not watch({"cam_high": image})["continue"]
    assert not watch({})["continue"]
    assert not watch({"cam_high": image[:, :2]})["continue"]


def test_motion_requires_corroboration_and_resolves_occlusion_before_release():
    from benchmarks.robodojo_trax.destination_motion import DestinationMotion
    import cv2
    image = np.random.default_rng(3).integers(0, 256, (96, 144, 3), dtype=np.uint8)
    centers = [[22, 22], [100, 22], [22, 74], [100, 74]]
    config = dict(template_radius=7, radius=24, minimum_separation_px=25,
                  stationary_correlation=.94, minimum_match=.82, minimum_peak_margin=.035,
                  agreement_px=6, motion_threshold_px=8, persistence=3)
    watch = DestinationMotion(centers, 10, config)
    def review(t, frame):
        return watch.review(t, {"cam_high": frame})
    assert review(1, image)["reference_acquired"]
    blank = image.copy()
    blank[:] = 0
    assert review(2, blank)["evidence"] == "unresolved"
    assert review(3, image)["continue"]
    assert review(10, blank)["continue"] is False
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 12], [0, 1, 0]]), (144, 96))
    assert review(4, shifted)["evidence"] == "moved"
    assert review(5, shifted)["continue"]
    assert not review(6, shifted)["continue"]


def test_retreat_rejects_changed_opening_or_unverified_joint_target():
    import pytest
    from benchmarks.robodojo_trax.conditional_retreat import validate_branch
    prefix = np.zeros((6, 14))
    prefix[:, 0] = np.arange(6)
    actions = np.concatenate([prefix[:5], prefix[1:4][::-1], prefix[1:2]])
    validate_branch(actions, prefix, 5, 2, 1)
    actions[-1, 0] += .1
    with pytest.raises(ValueError, match="retrace"):
        validate_branch(actions, prefix, 5, 2, 1)
    prefix[2, 13] = 1
    changed = np.concatenate([prefix[:5], prefix[1:4][::-1], prefix[1:2]])
    with pytest.raises(ValueError, match="unchanged grippers"):
        validate_branch(changed, prefix, 5, 2, 1)
