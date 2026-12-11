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


def _opt_nonneg_int(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val >= 0 else None


def normalize_llm_usage(raw_usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize provider token usage without fabricating 0s, char proxies, or double-counting cache (`sira-2n9`)."""
    empty = {
        "usage_status": "unknown", "input_tokens": None, "output_tokens": None,
        "cached_input_tokens": None, "uncached_input_tokens": None,
        "reasoning_tokens": None, "total_tokens": None, "cache_accounting": "unreported",
    }
    if not isinstance(raw_usage, Mapping):
        return dict(empty)
    if raw_usage.get("usage_status") in ("complete", "partial", "unknown") and "cache_accounting" in raw_usage:
        return {k: raw_usage.get(k, empty[k]) for k in empty}

    has_split_cache = ("cache_read_input_tokens" in raw_usage) or ("cache_creation_input_tokens" in raw_usage)
    if has_split_cache:
        base_in = _opt_nonneg_int(raw_usage.get("input_tokens"))
        c_read = _opt_nonneg_int(raw_usage.get("cache_read_input_tokens"))
        c_create = _opt_nonneg_int(raw_usage.get("cache_creation_input_tokens"))
        cached_in = (c_read or 0) + (c_create or 0) if (c_read is not None or c_create is not None) else None
        uncached_in = base_in
        inp = (base_in + (cached_in or 0)) if base_in is not None else None
        cache_mode = "additive_cache_fields"
    elif "uncached_input_tokens" in raw_usage and _opt_nonneg_int(raw_usage.get("uncached_input_tokens")) is not None:
        uncached_in = _opt_nonneg_int(raw_usage.get("uncached_input_tokens"))
        cached_in = _opt_nonneg_int(raw_usage.get("cached_input_tokens"))
        raw_in = _opt_nonneg_int(raw_usage.get("input_tokens"))
        if raw_in is not None:
            inp = raw_in
            if cached_in is None and uncached_in is not None and raw_in >= uncached_in:
                cached_in = raw_in - uncached_in
        elif uncached_in is not None and cached_in is not None:
            inp = uncached_in + cached_in
        else:
            inp = None
        cache_mode = "explicit_split"
    else:
        inp = _opt_nonneg_int(raw_usage.get("input_tokens"))
        if inp is None:
            inp = _opt_nonneg_int(raw_usage.get("prompt_tokens"))
        if inp is None:
            inp = _opt_nonneg_int(raw_usage.get("promptTokenCount"))
        in_det = raw_usage.get("input_tokens_details") or raw_usage.get("prompt_tokens_details")
        cached_in = _opt_nonneg_int(raw_usage.get("cached_input_tokens"))
        if cached_in is None and isinstance(in_det, Mapping):
            cached_in = _opt_nonneg_int(in_det.get("cached_tokens"))
        if cached_in is None:
            cached_in = _opt_nonneg_int(raw_usage.get("cachedContentTokenCount"))
        if inp is not None and cached_in is not None:
            if cached_in <= inp:
                uncached_in = inp - cached_in
                cache_mode = "included_in_input_tokens"
            else:
                uncached_in = inp
                inp = inp + cached_in
                cache_mode = "additive_inferred"
        else:
            uncached_in = None
            cache_mode = "included_in_input_tokens" if cached_in is not None else "unreported"

    out = _opt_nonneg_int(raw_usage.get("output_tokens"))
    if out is None:
        out = _opt_nonneg_int(raw_usage.get("completion_tokens"))
    if out is None:
        out = _opt_nonneg_int(raw_usage.get("candidatesTokenCount"))
    out_det = raw_usage.get("output_tokens_details") or raw_usage.get("completion_tokens_details")
    reas = _opt_nonneg_int(raw_usage.get("reasoning_tokens"))
    if reas is None and isinstance(out_det, Mapping):
        reas = _opt_nonneg_int(out_det.get("reasoning_tokens"))
    if reas is None:
        reas = _opt_nonneg_int(raw_usage.get("thoughtsTokenCount"))

    if inp is not None and out is not None:
        tot: int | None = inp + out
        status = "complete"
    else:
        tot = _opt_nonneg_int(raw_usage.get("total_tokens"))
        if tot is None:
            tot = _opt_nonneg_int(raw_usage.get("totalTokenCount"))
        status = "partial" if any(x is not None for x in (inp, out, cached_in, uncached_in, reas, tot)) else "unknown"
    return {
        "usage_status": status, "input_tokens": inp, "output_tokens": out,
        "cached_input_tokens": cached_in, "uncached_input_tokens": uncached_in,
        "reasoning_tokens": reas, "total_tokens": tot, "cache_accounting": cache_mode,
    }


def aggregate_attempt_usages(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum normalized token usage across initial + retry attempts without hiding unmetered failures (`sira-2n9`)."""
    if not attempts:
        return normalize_llm_usage(None)
    norm_list = [normalize_llm_usage(a.get("usage")) for a in attempts]
    statuses = [u["usage_status"] for u in norm_list]
    if all(s == "unknown" for s in statuses):
        return normalize_llm_usage(None)

    def _sum_opt(key: str, *, require_all: bool = False) -> int | None:
        vals = [u.get(key) for u in norm_list]
        known = [int(v) for v in vals if isinstance(v, int)]
        if not known or (require_all and len(known) != len(vals)):
            return None
        return sum(known)

    all_complete = all(s == "complete" for s in statuses)
    inp = _sum_opt("input_tokens")
    out = _sum_opt("output_tokens")
    cached = _sum_opt("cached_input_tokens")
    uncached = _sum_opt("uncached_input_tokens", require_all=True)
    reas = _sum_opt("reasoning_tokens")
    tot = (inp + out) if (inp is not None and out is not None) else _sum_opt("total_tokens")
    modes = {str(u.get("cache_accounting") or "unreported") for u in norm_list if u.get("cache_accounting") != "unreported"}
    return {
        "usage_status": "complete" if all_complete else "partial",
        "input_tokens": inp, "output_tokens": out,
        "cached_input_tokens": cached, "uncached_input_tokens": uncached,
        "reasoning_tokens": reas, "total_tokens": tot,
        "cache_accounting": next(iter(modes)) if len(modes) == 1 else ("mixed" if modes else "unreported"),
    }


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
        attempts: list[dict[str, Any]] = []
        t_start = time.monotonic()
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
                att_wall = round(time.monotonic() - t0, 3)
                att_usage = normalize_llm_usage(res.get("usage"))
                attempts.append({"attempt": attempt + 1, "status": "completed", "wall_s": att_wall, "usage": att_usage})
                return {
                    "raw_output": res["raw_output"],
                    "source": strip_code_fence(res["raw_output"]),
                    "model": res["model"],
                    "reasoning_effort": res["reasoning_effort"],
                    "wall_s": round(time.monotonic() - t_start, 3),
                    "usage": aggregate_attempt_usages(attempts),
                    "attempts": attempts,
                }
            except (RuntimeError, TimeoutError) as exc:
                last_exc = exc
                err_usage = normalize_llm_usage(getattr(exc, "llm_usage", None))
                attempts.append({
                    "attempt": attempt + 1,
                    "status": "failed",
                    "wall_s": round(time.monotonic() - t0, 3),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:200],
                    "usage": err_usage,
                })
                if attempt >= max_retries:
                    setattr(exc, "llm_attempts", list(attempts))
                    raise
                delay = retry_backoff_s * (attempt + 1)
                if on_progress is not None:
                    try:
                        on_progress({"stream_status": "retrying", "retry_attempt": attempt + 1, "retry_delay_s": delay})
                    except Exception:  # noqa: BLE001
                        pass
                token = _model_cancel.get()
                if token:
                    token.wait(delay)
                    token.raise_if_cancelled()
                else:
                    time.sleep(delay)
        assert last_exc is not None
        setattr(last_exc, "llm_attempts", list(attempts))
        raise last_exc

    return _call
