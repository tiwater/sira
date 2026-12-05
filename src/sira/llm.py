"""Pure-stdlib LLM provider helper for SIRA policy exploration, compilation, and repair."""
from __future__ import annotations

import re
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

from .backends import invoke_backend
from .sandbox import CancellationToken

LLMGenerateFn = Callable[[str], Mapping[str, Any]]


_Result = TypeVar("_Result")
_model_cancel: ContextVar[CancellationToken | None] = ContextVar("model_cancel", default=None)


def cancellable_call(fn: Callable[[str], _Result], prompt: str, token: CancellationToken | None) -> _Result:
    context = _model_cancel.set(token)
    try:
        if token:
            token.raise_if_cancelled()
        result = fn(prompt)
        if token:
            token.raise_if_cancelled()
        return result
    finally:
        _model_cancel.reset(context)


def strip_code_fence(text: str) -> str:
    """Extract Python source code from a markdown-fenced or raw LLM response."""
    s = (text or "").strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def make_live_llm_fn(
    *,
    provider: str = "codex_cli",
    model: str = "gpt-6-astra",
    reasoning_effort: str = "medium",
    timeout_s: float = 180.0,
    max_retries: int = 3,
    retry_backoff_s: float = 8.0,
    images: Sequence[Path] = (),
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> LLMGenerateFn:
    """Create a retry-capable LLM invocation callable backed by SIRA's stdlib provider adapter."""
    img_tuple = tuple(Path(p) for p in images) if provider == "codex_cli" else ()

    def _call(prompt: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(max(1, int(max_retries) + 1)):
            t0 = time.monotonic()
            try:
                res = invoke_backend(
                    provider,
                    prompt,
                    timeout_s,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    cancel_token=_model_cancel.get(),
                    images=img_tuple,
                    on_progress=on_progress,
                )
                return {
                    "raw_output": res["raw_output"],
                    "source": strip_code_fence(res["raw_output"]),
                    "model": res["model"],
                    "reasoning_effort": res["reasoning_effort"],
                    "wall_s": round(time.monotonic() - t0, 3),
                }
            except (RuntimeError, TimeoutError) as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise
                delay = retry_backoff_s * (attempt + 1)
                if on_progress is not None:
                    try:
                        on_progress(
                            {
                                "stream_status": "retrying",
                                "retry_attempt": attempt + 1,
                                "retry_delay_s": delay,
                            }
                        )
                    except Exception:  # noqa: BLE001
                        pass
                token = _model_cancel.get()
                if token:
                    token.wait(delay)
                    token.raise_if_cancelled()
                else:
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    return _call
