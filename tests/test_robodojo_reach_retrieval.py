import json

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from benchmarks.robodojo_trax.reach_retrieval import rank_grasps


def test_rank_prefers_demonstrated_arm_near_the_matched_object(tmp_path):
    image = np.random.default_rng(2).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    for i, arm in enumerate(("right", "left")):
        (tmp_path/f"{i:02d}.json").write_text(json.dumps(dict(episode=i, arm=arm, pixel=[48, 64])))
        assert cv2.imwrite(str(tmp_path/f"{i:02d}.jpg"), image)
    rows = rank_grasps(tmp_path, image, {"left": [40, 60], "right": [140, 60]})
    assert [row["episode"] for row in rows] == [1, 0]
    assert all(row["nearest_arm"] == "left" for row in rows)
