import pytest

from benchmarks.review_calls import BudgetedCalls


def test_deadline_is_shared_across_roles_and_elapsed_between_turns_counts():
    now = [0.0]
    dispatched = []

    def backend(provider, prompt, timeout, *, model, reasoning_effort):
        dispatched.append((provider, timeout, model, reasoning_effort))
        now[0] += 1
        return {"raw_output": "ok"}

    calls = BudgetedCalls("carbon", total_s=10, per_call_s=4, carbon_effort="low",
                          clock=lambda: now[0], backend=backend)
    assert calls("carbon", "critique")["text"] == "ok"
    now[0] = 8
    calls("astra", "respond")
    now[0] = 10
    with pytest.raises(TimeoutError):
        calls("carbon", "sign off")
    assert dispatched == [("agy_cli", 4, "gemini-4-carbon-low", "low"),
                          ("codex_cli", 2, "gpt-6.2-astra", "medium")]
    assert [(r["status"], r["dispatched"]) for r in calls.attempts] == [
        ("completed", True), ("completed", True), ("budget_exhausted", False)]
    assert calls.remaining_s == 0


@pytest.mark.parametrize(("failure", "status"), [(TimeoutError, "timeout"), (RuntimeError, "error")])
def test_failed_call_remains_in_receipt(failure, status):
    now = [0]

    def fail(*args, **kwargs):
        now[0] += 2
        raise failure("test exception")

    calls = BudgetedCalls("carbon", 8, 4, clock=lambda: now[0], backend=fail)
    with pytest.raises(failure):
        calls("carbon", "test prompt")
    assert calls.remaining_s == 6
    assert calls.attempts[0]["wall_s"] == 2
    assert calls.attempts[0]["model"] == "gemini-4-carbon-medium"
    assert calls.attempts[0]["status"] == status


def test_late_success_excluded_and_no_silent_model_swap():
    now = [0]

    def late(*args, **kwargs):
        now[0] += 6
        return {"raw_output": "late"}

    calls = BudgetedCalls("astra", 5, 4, clock=lambda: now[0], backend=late)
    with pytest.raises(ValueError):
        calls("carbon", "other arm")
    with pytest.raises(TimeoutError):
        calls("astra", "misses deadline")
    assert [a["status"] for a in calls.attempts] == ["timeout"]


@pytest.mark.parametrize("seconds", [0, float("nan"), float("inf")])
def test_deadline_must_be_finite_and_positive(seconds):
    with pytest.raises(ValueError):
        BudgetedCalls("direct", seconds, 5)
    with pytest.raises(ValueError):
        BudgetedCalls("direct", 5, seconds)
