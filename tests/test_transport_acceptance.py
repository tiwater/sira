import pytest

from benchmarks.transport_acceptance import score


def rows(*pairs):
    return [{"case": k, "decision": v} for k, v in pairs]


def test_relation_gate_requires_both_classes_and_exposes_coverage_loss():
    oracle = {"a": True, "b": False, "c": True}
    precise = score(oracle, rows(("a", "yes"), ("b", "no"), ("c", "unknown")))
    assert precise["demonstrated_both_classes_without_error"]
    assert precise["positive_without_decision"] == 1 and precise["coverage"] == 2 / 3
    wrong = score(oracle, rows(("a", "no"), ("b", "yes")))
    assert wrong["missing"] == wrong["false_positive"] == wrong["false_negative"] == 1
    assert not wrong["demonstrated_both_classes_without_error"]
    assert not score(
        oracle, rows(("a", "unknown"), ("b", "unknown"), ("c", "unknown"))
    )["demonstrated_both_classes_without_error"]
    with pytest.raises(ValueError):
        score(oracle, rows(("a", "yes"), ("a", "no")))
    with pytest.raises(ValueError):
        score(oracle, rows(("not-a-case", "no")))


def test_withheld_frames_need_explicit_unknown_and_missing_observations_stay_in_denominator():
    oracle = {"x": True, "y": False}
    assert score(oracle, rows(("x", "unknown"), ("y", "unknown")))[
        "withheld_views_gate"
    ]
    for second in ("no", "yes", "unavailable"):
        assert not score(oracle, rows(("x", "unknown"), ("y", second)))[
            "withheld_views_gate"
        ]
    assert not score(oracle, rows(("x", "unknown")))["withheld_views_gate"]
    assert (
        score({"x": True}, rows(("x", "yes")))["negative_recall_over_all_negatives"]
        is None
    )


@pytest.mark.parametrize("panel", ["", "regression"])
def test_published_sensor_inputs_and_native_blind_scores_are_reproducible(panel):
    import hashlib
    import json
    from pathlib import Path

    root = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "transport-acceptance"
        / panel
    )
    results = root / "results"
    oracle = json.loads((results / "oracle.json").read_text())
    native = json.loads((results / "native.json").read_text())
    assert set(oracle) == {f.stem for f in (root / "public").glob("*.npz")}
    assert set(oracle) == {r["case"] for r in native}
    for row in native:
        case = root / "public" / row["case"]
        assert (
            hashlib.sha256(case.with_suffix(".npz").read_bytes()).hexdigest()
            == row["observation_sha256"]
        )
        assert set(json.loads(case.with_suffix(".json").read_text())) == {
            "before",
            "after",
            "instruction",
        }
        assert row["score"] == float(oracle[row["case"]])
    predictions = [
        json.loads(line) for line in (results / "vision.jsonl").read_text().splitlines()
    ]
    assert score(oracle, predictions) == json.loads(
        (results / "vision-score.json").read_text()
    )
