import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from benchmarks.robodojo.collection_order import confirm_edge, select_collection_step


def test_visible_order_requires_current_evidence_and_available_skill():
    outline = np.zeros((60, 80), bool)
    outline[3:56, 5:36] = True
    rim = np.array([[35, 5], [35, 54]])
    def item(x):
        mask = np.zeros_like(outline)
        mask[25:32, x:x+7] = True
        return mask
    def decide(xs, available=("stage", "finish")):
        return select_collection_step(outline, [item(x) for x in xs], 2, rim, skills_available=available)["step"]
    assert decide([37, 65]) == "finish"
    assert decide([10, 65]) == "stage"
    assert decide([10, 20], ()) == "verify"
    assert decide([37, 65], ()) == "inspect"
    assert decide([33, 65]) == "inspect"
    assert decide([10, 10]) == "inspect"
    assert decide([65]) == "inspect"
    assert np.allclose(confirm_edge(outline, rim), rim, atol=1)
    outline[6:51, 32:40] = False
    assert confirm_edge(outline, rim) is None

def test_continuation_requires_the_selected_object_at_the_reviewed_location(monkeypatch):
    from benchmarks.robodojo import review_collection

    decision = dict(step="stage", enclosed=1, center_px=[30, 40])
    monkeypatch.setattr(review_collection, "observe", lambda *args: decision)
    gate = dict(available=["stage"], expected="stage", enclosed=1,
                target_px=[33, 44], max_target_error_px=5)
    def accepted(**changes):
        return review_collection.continuation({"cam_high": np.zeros((1, 1, 3), dtype=np.uint8)}, {}, {}, {**gate, **changes})["continue"]
    assert accepted()
    assert not accepted(expected="finish")
    assert not accepted(enclosed=2)
    assert not accepted(max_target_error_px=4)
    decision.clear()
    decision.update(step="inspect")
    assert not accepted()


@pytest.mark.skip(reason="RoboDojo testbed is paused by operator decision and its .npz trials were removed from tests/fixtures/robodojo-eef-correction (commit f0218d3); this case cannot run without them.")
def test_replay_camera_decisions_from_archived_native_runs():
    import json
    from pathlib import Path
    from PIL import Image
    from benchmarks.robodojo.review_collection import continuation

    base = Path(__file__).resolve().parents[1] / "tests/fixtures/robodojo-eef-correction/nominal"
    cases = [("clear", 855, "stage", True), ("clear", 885, "finish", True),
             ("cluster", 870, "inspect", False)]
    for case, tick, step, allowed in cases:
        profile = "sweep-order-gates.json" if case == "clear" else "sweep-order-handoff-gates.json"
        spec = json.loads((base / profile).read_text())
        with Image.open(base / f"sweep-order-{case}-{tick}.png") as image:
            observation = {"cam_high": np.asarray(image)}
        with np.load(base / spec["reference"], allow_pickle=False) as reference:
            decision = continuation(observation, reference, spec, spec["reviews"][str(tick)])
        assert decision["step"] == step
        assert decision["continue"] is allowed
