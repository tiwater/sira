"""Account for every requested model turn against a fixed development deadline."""
import hashlib
import math
import time

from sira.backends import invoke_backend


class BudgetedCalls:
    """One instance per arm. Time spent on failed calls and between turns counts."""

    def __init__(self, arm, total_s, per_call_s, carbon_effort="medium", *,
                 clock=time.monotonic, backend=invoke_backend):
        if arm not in ("direct", "astra", "carbon"):
            raise ValueError("Unknown review arm")
        if carbon_effort not in ("low", "medium"):
            raise ValueError("Expected low or medium Carbon effort")
        if not all(math.isfinite(s) and s > 0 for s in (total_s, per_call_s)):
            raise ValueError("Call and arm deadlines must be positive and finite")
        self.arm = arm
        self.total_s = total_s
        self.per_call_s = per_call_s
        self.carbon_effort = carbon_effort
        self.attempts = []
        self._clock = clock
        self._backend = backend
        self._deadline = clock() + total_s

    @property
    def remaining_s(self):
        return max(0.0, self._deadline - self._clock())

    def __call__(self, role, prompt):
        if role == "astra":
            provider, model, effort = "codex_cli", "gpt-6.2-astra", "medium"
        elif role == "carbon" and self.arm == "carbon":
            effort = self.carbon_effort
            provider, model = "agy_cli", f"gemini-4-carbon-{effort}"
        else:
            raise ValueError(f"Role {role} is unavailable in the {self.arm} arm")

        start = self._clock()
        timeout = min(self.per_call_s, max(0.0, self._deadline - start))
        attempt = {"role": role, "provider": provider, "model": model, "reasoning_effort": effort,
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                   "timeout_s": timeout, "dispatched": False, "wall_s": 0.0}
        self.attempts.append(attempt)
        if timeout == 0:
            attempt["status"] = "budget_exhausted"
            raise TimeoutError("Review arm exceeded its total deadline")

        try:
            attempt["dispatched"] = True
            response = self._backend(provider, prompt, timeout, model=model, reasoning_effort=effort)
            elapsed = self._clock() - start
            if elapsed > timeout:
                raise TimeoutError("Model result arrived after its deadline")
            text = response["raw_output"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty model result")
            attempt["status"] = "completed"
            return {"provider": provider, "model": model, "reasoning_effort": effort,
                    "text": text, "wall_s": round(elapsed, 3)}
        except TimeoutError:
            attempt["status"] = "timeout"
            raise
        except Exception as exc:
            attempt.update(status="error", error_type=type(exc).__name__)
            raise
        finally:
            attempt["wall_s"] = round(self._clock() - start, 3)
