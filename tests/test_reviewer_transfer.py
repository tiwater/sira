import hashlib
import json

import pytest

pytest.importorskip("mujoco")
from benchmarks.reviewer_transfer import DRAFT, indexed_checks, review_draft

EDIT = dict(DRAFT, kp=42)
CHECKS = [{"case": "static/0", "passed": True}, {"case": "change/4", "passed": False}]
PROBE = {"decision": "goal_change", "reason": "Test lag at a reversal and preserve static settling"}


def author(policy):
    return {"decision": "keep" if policy is None else "revise", "reason": "Assessed the probe", "policy": policy}


def reviewer(policy, decision):
    return {"decision": decision, "reason": "Check the reversal",
            "policy_sha256": hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()}


def exercise(replies, passed=(True, True)):
    log = []

    def invoke(role, prompt):
        log.append((role, prompt))
        reply = replies[len(log)-1]
        if isinstance(reply, Exception):
            raise reply
        return {"text": json.dumps(reply)}

    rec = review_draft("carbon", "development only", DRAFT, CHECKS, invoke=invoke, max_rounds=2,
                       screen=lambda _: [dict(row, passed=p) for row, p in zip(CHECKS, passed)],
                       probe=lambda _, name: [{"case": "change/17", "passed": True}])
    assert len(log) == len(replies)
    return rec, log


def test_author_can_resolve_objection_in_second_round():
    rec, log = exercise([PROBE, author(None), reviewer(DRAFT, "challenge"),
                          author(EDIT), reviewer(EDIT, "agree"), reviewer(EDIT, "agree")])
    assert [role for role, _ in log] == ["carbon","astra","carbon","astra","carbon","astra"]
    assert "Check the reversal" in log[3][1]
    assert rec["consensus"] and rec["policy"] == EDIT


def test_can_agree_to_keep_immediately():
    rec, _ = exercise([PROBE, author(None), reviewer(DRAFT, "agree")])
    assert rec["consensus"] and rec["selection"] == "agreed_to_keep"


@pytest.mark.parametrize(("vote","passed"), [("challenge",(True, True)), ("agree",(True, False)), ("agree",(False, True))])
def test_budget_or_screen_preserves_incumbent(vote, passed):
    rec, _ = exercise([PROBE] + [author(EDIT), reviewer(EDIT, vote)] * 2, passed)
    assert not rec["consensus"] and rec["selection"] == "incumbent_unresolved" and rec["policy"] == DRAFT


@pytest.mark.parametrize("failure", [TimeoutError("deadline"), reviewer(DRAFT, "agree"), {"decision":"agree"}])
def test_invalid_or_interrupted_signoff_preserves_incumbent(failure):
    rec, _ = exercise([PROBE, author(EDIT), failure])
    assert not rec["consensus"] and rec["selection"] == "incumbent_after_error" and rec["policy"] == DRAFT

def test_author_withholds_signoff_after_successful_screen():
    rec, _ = exercise([PROBE, author(EDIT), reviewer(EDIT, "agree"), reviewer(EDIT, "challenge"),
                       author(None), reviewer(DRAFT, "agree")])
    assert rec["selection"] == "agreed_to_keep"
    assert rec["policy"] == DRAFT


@pytest.mark.parametrize("rows", [
    [{"case": "dev/2", "passed": "false"}],
    [{"case": "dev/2", "passed": True}] * 2,
    [],
])
def test_malformed_or_duplicate_development_evidence_rejected(rows):
    with pytest.raises(ValueError):
        indexed_checks(rows)


def test_screen_rejects_different_cases_even_when_counts_match():
    replies = iter([PROBE, author(EDIT)])
    rec = review_draft("carbon", "dev", DRAFT, CHECKS, max_rounds=2,
                       invoke=lambda *args: {"text": json.dumps(next(replies))},
                       probe=lambda *args: [{"case": "extra/10", "passed": True}],
                       screen=lambda _: [dict(row, case=row["case"] + "wrong") for row in CHECKS])
    assert rec["selection"] == "incumbent_after_error"
    assert rec["policy"] == DRAFT


def test_run_shares_author_draft_and_withholds_new_panel(tmp_path, monkeypatch):
    from benchmarks import reviewer_transfer as experiment

    prompts = []
    out = tmp_path / "pilot"

    class StubCalls:
        def __init__(self, arm, *args):
            self.arm = arm
            self.attempts = []

        def __call__(self, role, prompt):
            assert not (out / "panel.json").exists()
            prompts.append(prompt)
            self.attempts.append({"dispatched": True, "wall_s": 1})
            if self.arm == "direct":
                reply = DRAFT
            elif "Pick one diagnostic" in prompt:
                reply = PROBE
            elif "As author" in prompt:
                reply = author(None)
            else:
                reply = reviewer(DRAFT, "agree")
            return {"text": json.dumps(reply)}

    monkeypatch.setattr(experiment, "BudgetedCalls", StubCalls)
    experiment.run(out, replicates=1)
    plan = json.loads((out / "protocol.json").read_text())
    panel = json.loads((out / "panel.json").read_text())
    assert plan["seed_commitment"] == hashlib.sha256(json.dumps(panel["seeds"]).encode()).hexdigest()
    assert not any(str(seed) in p for seed in panel["seeds"] for p in prompts)
    drafts = json.loads((out / "frozen.json").read_text())
    assert len(drafts) == 3 and all(r["policy"] == DRAFT for r in drafts)
    assert all(r["consensus"] for r in drafts[1:])
    summary = json.loads((out / "summary.json").read_text())["systems"]
    assert summary["direct"]["assigned"] == 36
    assert summary["carbon"]["attempted_model_calls"] == 4
