import pytest
pytest.importorskip("PIL")
pytest.importorskip("numpy")

import json
from pathlib import Path

import pytest

from benchmarks.robodojo_trax.transport_effect import evaluate


def test_pack_transport_regression():
    archive = (Path(__file__).resolve().parents[1] / "experiments/robodojo-eef-correction"
               / "nominal/pack-flap-transport-controls.json")
    rows = json.loads(archive.read_text())["rows"]
    controls, incident = rows[:-1], rows[-1]
    assert len(controls) == 10
    for row in rows:
        destinations = [other["boxes"][-1] for other in controls if other is not row]
        result = evaluate(row["boxes"], destinations)
        assert result["decision"] == ("inspect" if row is incident else "continue")
        assert result["destination_error_widths"] == pytest.approx(row["review"]["destination_error_widths"])
    assert incident["review"]["destination_error_widths"] < 0.5


def test_unobserved_release_requires_inspection():
    box = [0, 0, 10, 10]
    assert evaluate([box, box, None, box], [box, box])["decision"] == "inspect"


def test_invalid_detector_geometry():
    with pytest.raises(ValueError, match="Invalid detector geometry"):
        evaluate([1] * 4, [1, 1])


def test_archive_review_retains_missing_detection(tmp_path):
    import numpy as np
    from benchmarks.robodojo_trax.transport_effect import review_episode

    ticks = [0, 10, 20, 30]
    hits = iter([[], [{"box": [1, 2, 3, 4], "score": 0.8}]] * 2)
    for tick in ticks:
        np.savez(tmp_path / f"{tick:06}.npz", cam_high=np.zeros((4, 4, 3), dtype="uint8"))
    result = review_episode(tmp_path, ticks, [[0, 0, 2, 2]] * 2, lambda *_: next(hits))
    assert result["boxes"] == [None, [1, 2, 3, 4]] * 2
    assert result["review"]["decision"] == "inspect"
    with pytest.raises(ValueError, match="strictly increasing"):
        review_episode(tmp_path, ticks[::-1], [], None)


def test_repaired_transport_survives_phase_timestamp_convention():
    folder = Path(__file__).resolve().parents[1] / "experiments/robodojo-eef-correction/nominal"
    controls = json.loads((folder / "pack-flap-transport-controls.json").read_bytes())["rows"][:-1]
    destinations = [row["boxes"][-1] for row in controls]
    pair = json.loads((folder / "pack-layout11-donor8-transport.json").read_bytes())["rows"]
    assert [row["mode"] for row in pair] == ["baseline", "parent"]
    for row, expected in zip(pair, ["inspect", "continue"]):
        for sample in (row, row["after_acknowledging_phase_commands"]):
            assert evaluate(sample["boxes"], destinations)["decision"] == expected
