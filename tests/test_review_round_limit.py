import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
from benchmarks import review_round_limit as experiment

PILOT = Path(__file__).resolve().parents[1] / "tests/fixtures/rax-comparison/reviewer-transfer-v2"


def archived_dialogue():
    records = json.loads((PILOT / "frozen.json").read_text())
    review = next(r for r in records if r.get("selection") == "incumbent_unresolved")
    direct = next(r for r in records if r["arm"] == "direct" and r["replicate"] == review["replicate"])
    return review, direct, json.loads((PILOT / "protocol.json").read_text())


def test_continuation_preserves_prefix_and_does_not_retry_timeouts(monkeypatch, tmp_path):
    record, direct, protocol = archived_dialogue()
    calls = []

    class Deadline:
        def __init__(self, arm, remaining, per_call, effort):
            self.attempts = []
            assert remaining == pytest.approx(protocol["total_seconds_per_arm"] - sum(
                a["wall_s"] for a in direct["attempts"] + record["attempts"]))
            assert per_call == protocol["seconds_per_call"]
            assert arm == record["arm"] and effort == protocol["carbon_effort"]

        def __call__(self, role, prompt):
            calls.append(role)
            self.attempts.append({"role": role, "status": "timeout", "wall_s": 200})
            raise TimeoutError("test deadline")

    monkeypatch.setattr(experiment, "BudgetedCalls", Deadline)
    output = tmp_path / "five"
    experiment.run(PILOT, output, 5, 1)
    assert calls == ["astra"]
    updated, = json.loads((output / "extensions.json").read_text())
    assert updated["rounds"][:-1] == record["rounds"]
    assert updated["rounds"][-1] == {"round": 3}
    assert updated["attempts"][:-1] == record["attempts"]
    assert updated["policy"] == direct["policy"]
    spec = json.loads((output / "protocol.json").read_text())
    seeds = json.loads((output / "panel.json").read_text())["seeds"]
    assert spec["seed_commitment"] == hashlib.sha256(json.dumps(seeds).encode()).hexdigest()
    assert set(seeds).isdisjoint(json.loads((PILOT / "panel.json").read_text())["seeds"])
    systems = json.loads((output / "summary.json").read_text())["systems"]
    assert all(r["wins"] == r["losses"] == 0 and r["assigned"] == 3 for rows in systems.values() for r in rows)


def test_resume_rejects_changed_prompt_before_any_new_call(monkeypatch):
    review, direct, protocol = archived_dialogue()
    protocol["packet"] += " drift"
    monkeypatch.setattr(experiment, "BudgetedCalls", lambda *args: None)
    with pytest.raises(AssertionError, match="reconstructed role and prompt"):
        experiment.extend(review, direct, protocol, 5)
