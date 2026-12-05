"""Deterministic execution profiler, Pareto frontier gate, and immutable self-audit ledger.

Pure Python stdlib (zero third-party dependencies, zero hardcoded robot/domain tokens).
Provides the measurement & governance backbone for SIRA's continuous self-audit loop:
  1. `profile_mcp_trace()`      — Per-tool latency breakdown, p95, and redundancy diagnostics
  2. `evaluate_pareto_gate()`   — Dual-gate ACCEPT/REJECT: Hard Safety/Arch Veto + Accuracy x Speed Pareto
  3. `AuditLedger`              — Append-only JSONL experiment ledger keyed by Git SHA & evidence tier
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a numeric sequence (empty -> 0.0)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    k = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return round(ordered[lo], 3)
    frac = k - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 3)


def profile_mcp_trace(trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize per-tool latency, call counts, and redundant-step hints from an MCP trace."""
    by_tool: dict[str, list[float]] = {}
    by_tool_steps: dict[str, list[int]] = {}
    total_ms = 0.0
    total_phys_steps = 0
    initial_rem: int | None = None
    final_rem: int | None = None
    read_only_calls = 0
    non_idempotent_calls = 0
    redundant_consecutive: list[dict[str, Any]] = []

    prev_sig: tuple[str, str] | None = None
    for idx, step in enumerate(trace, start=1):
        action = str(step.get("action") or "unknown")
        ms = max(0.0, float(step.get("latency_ms") or 0.0))
        by_tool.setdefault(action, []).append(ms)
        total_ms += ms
        tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}
        ps = int(tel["phys_steps"]) if isinstance(tel.get("phys_steps"), (int, float)) else 0
        by_tool_steps.setdefault(action, []).append(max(0, ps))
        total_phys_steps += max(0, ps)
        rem_v = tel.get("rem")
        sid_v = tel.get("step_id")
        if isinstance(rem_v, (int, float)):
            if initial_rem is None:
                initial_rem = int(rem_v) + (int(sid_v) if isinstance(sid_v, (int, float)) else max(0, ps))
            final_rem = int(rem_v)
        if step.get("read_only"):
            read_only_calls += 1
        if step.get("non_idempotent"):
            non_idempotent_calls += 1

        args_sig = json.dumps(step.get("arguments") or {}, sort_keys=True, ensure_ascii=False)
        sig = (action, args_sig)
        if prev_sig == sig:
            redundant_consecutive.append({"step": idx, "action": action, "arguments": step.get("arguments") or {}})
        prev_sig = sig

    tool_stats: list[dict[str, Any]] = []
    for name, latencies in by_tool.items():
        psteps = by_tool_steps.get(name) or [0]
        tool_stats.append(
            {
                "tool": name,
                "calls": len(latencies),
                "total_ms": round(sum(latencies), 2),
                "avg_ms": round(sum(latencies) / len(latencies), 2),
                "p95_ms": round(percentile(latencies, 95.0), 2),
                "total_phys_steps": int(sum(psteps)),
                "avg_phys_steps": round(sum(psteps) / len(psteps), 1),
                "max_phys_steps": int(max(psteps)),
            }
        )
    tool_stats.sort(key=lambda r: (-r["total_ms"], r["tool"]))

    bottleneck = tool_stats[0] if tool_stats else None
    hints: list[str] = []
    if redundant_consecutive:
        hints.append(
            f"Detected {len(redundant_consecutive)} consecutive identical MCP call(s) "
            f"(first: `{redundant_consecutive[0]['action']}` at step {redundant_consecutive[0]['step']})."
        )
    if bottleneck and total_ms > 0 and (bottleneck["total_ms"] / total_ms) >= 0.45 and bottleneck["calls"] >= 3:
        share = round((bottleneck["total_ms"] / total_ms) * 100.0, 1)
        hints.append(
            f"Primary latency bottleneck: `{bottleneck['tool']}` accounts for {share}% of total MCP time "
            f"({bottleneck['total_ms']}ms across {bottleneck['calls']} calls)."
        )
    if len(trace) > 0 and read_only_calls > max(4, len(trace) // 2):
        hints.append(
            f"Read-only polling accounts for {read_only_calls}/{len(trace)} calls; consider caching static observations."
        )

    return {
        "total_calls": len(trace),
        "read_only_calls": read_only_calls,
        "non_idempotent_calls": non_idempotent_calls,
        "total_physical_steps": total_phys_steps,
        "initial_remaining_steps": initial_rem,
        "final_remaining_steps": final_rem,
        "total_mcp_ms": round(total_ms, 2),
        "p50_call_ms": round(percentile([float(s.get("latency_ms") or 0.0) for s in trace], 50.0), 2),
        "p95_call_ms": round(percentile([float(s.get("latency_ms") or 0.0) for s in trace], 95.0), 2),
        "bottleneck_tool": bottleneck["tool"] if bottleneck else None,
        "by_tool": tool_stats,
        "redundant_consecutive_calls": redundant_consecutive,
        "optimization_hints": hints,
    }


@dataclass(frozen=True)
class ParetoDecision:
    """Structured dual-gate verdict comparing a candidate run against an accepted baseline."""

    accepted: bool
    reason_code: str
    detail: str
    accuracy_delta: float
    p95_speedup_pct: float
    hard_veto_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "accuracy_delta": round(self.accuracy_delta, 4),
            "p95_speedup_pct": round(self.p95_speedup_pct, 2),
            "hard_veto_failures": list(self.hard_veto_failures),
        }


def evaluate_pareto_gate(
    baseline: Mapping[str, Any] | None,
    candidate: Mapping[str, Any],
    *,
    accuracy_tolerance: float = 0.0,
    max_p95_regression_pct: float = 15.0,
    min_speedup_pct: float = 5.0,
) -> ParetoDecision:
    """Dual-gate evaluator: Gate A (Hard Safety/Arch Veto) -> Gate B (Accuracy x Speed Pareto).

    Expected keys in `baseline` and `candidate`:
      - `hard_checks`: mapping of check_name -> bool (all must be True)
      - `accuracy`: float in [0.0, 1.0]
      - `p95_ms`: float >= 0.0
      - `duplicate_non_idempotent`: int (must be 0)
      - `unreconciled_unknown`: int (must be 0)
    """
    hard_checks = dict(candidate.get("hard_checks") or {})
    vetoes: list[str] = [k for k, ok in sorted(hard_checks.items()) if not bool(ok)]
    if int(candidate.get("duplicate_non_idempotent") or 0) > 0:
        vetoes.append("duplicate_non_idempotent>0")
    if int(candidate.get("unreconciled_unknown") or 0) > 0:
        vetoes.append("unreconciled_unknown>0")

    if vetoes:
        return ParetoDecision(
            accepted=False,
            reason_code="hard_veto",
            detail=f"Rejected by hard safety/architecture veto: {', '.join(vetoes)}",
            accuracy_delta=0.0,
            p95_speedup_pct=0.0,
            hard_veto_failures=tuple(vetoes),
        )

    cand_acc = float(candidate.get("accuracy") or 0.0)
    cand_p95 = float(candidate.get("p95_ms") or 0.0)

    if baseline is None:
        return ParetoDecision(
            accepted=True,
            reason_code="initial_baseline",
            detail=f"Established initial accepted baseline (accuracy={cand_acc:.3f}, p95={cand_p95:.1f}ms).",
            accuracy_delta=0.0,
            p95_speedup_pct=0.0,
        )

    base_acc = float(baseline.get("accuracy") or 0.0)
    base_p95 = float(baseline.get("p95_ms") or 0.0)
    acc_delta = cand_acc - base_acc
    if base_p95 > 1e-6:
        speedup_pct = ((base_p95 - cand_p95) / base_p95) * 100.0
    else:
        speedup_pct = 0.0

    # Reject any accuracy regression beyond tolerance
    if acc_delta < -abs(float(accuracy_tolerance)) - 1e-9:
        return ParetoDecision(
            accepted=False,
            reason_code="accuracy_regression",
            detail=(
                f"Accuracy regressed from {base_acc:.3f} to {cand_acc:.3f} "
                f"(delta={acc_delta:+.3f}, tolerance={accuracy_tolerance:.3f})."
            ),
            accuracy_delta=acc_delta,
            p95_speedup_pct=speedup_pct,
        )

    # Reject unacceptable latency regression even when accuracy improves or stays flat
    if speedup_pct < -abs(float(max_p95_regression_pct)):
        return ParetoDecision(
            accepted=False,
            reason_code="latency_regression",
            detail=(
                f"p95 latency regressed from {base_p95:.1f}ms to {cand_p95:.1f}ms "
                f"({-speedup_pct:.1f}% slower, max allowed {max_p95_regression_pct:.1f}%)."
            ),
            accuracy_delta=acc_delta,
            p95_speedup_pct=speedup_pct,
        )

    # Accept strict accuracy gain (with bounded latency)
    if acc_delta > 1e-9:
        return ParetoDecision(
            accepted=True,
            reason_code="accuracy_gain",
            detail=(
                f"Accepted accuracy improvement {base_acc:.3f} -> {cand_acc:.3f} ({acc_delta:+.3f}) "
                f"with p95 {base_p95:.1f}ms -> {cand_p95:.1f}ms ({speedup_pct:+.1f}%)."
            ),
            accuracy_delta=acc_delta,
            p95_speedup_pct=speedup_pct,
        )

    # Accept meaningful Pareto speedup at equal/non-regressing accuracy
    if speedup_pct >= float(min_speedup_pct):
        return ParetoDecision(
            accepted=True,
            reason_code="speedup_pareto",
            detail=(
                f"Accepted Pareto speedup {base_p95:.1f}ms -> {cand_p95:.1f}ms ({speedup_pct:+.1f}%) "
                f"at maintained accuracy {cand_acc:.3f}."
            ),
            accuracy_delta=acc_delta,
            p95_speedup_pct=speedup_pct,
        )

    # Equal accuracy and within noise band -> hold (no regression, no improvement)
    return ParetoDecision(
        accepted=True,
        reason_code="parity_no_regression",
        detail=(
            f"Maintained baseline parity (accuracy={cand_acc:.3f}, p95={cand_p95:.1f}ms, "
            f"delta={speedup_pct:+.1f}% within +/-{min_speedup_pct:.1f}% threshold)."
        ),
        accuracy_delta=acc_delta,
        p95_speedup_pct=speedup_pct,
    )


class AuditLedger:
    """Append-only JSONL ledger recording every self-audit & optimization trial."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except ValueError:
                continue
        return rows

    def latest_accepted_baseline(self, *, suite: str | None = None) -> dict[str, Any] | None:
        rows = self.read_all()
        for row in reversed(rows):
            if suite and row.get("suite") != suite:
                continue
            dec = row.get("decision") or {}
            if dec.get("accepted") and dec.get("reason_code") in (
                "initial_baseline",
                "accuracy_gain",
                "speedup_pareto",
            ):
                return row
        return None

    def append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        entry = {"recorded_utc": _utc_iso(), **dict(record)}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def summarize_physical_execution_events(
    trace: Sequence[Mapping[str, Any]],
    *,
    max_events: int = 16,
) -> list[str]:
    """Extract compact, domain-agnostic physical state & perception transitions across a full MCP trace.

    Surfaces mid-episode causal events that would otherwise be hidden outside `trace[-12:]`:
      - Grasp acquisition & mid-motion slip (`finger_width_m` collapsing while jaws stay commanded closed)
      - Unheld object/receptacle displacement across observation calls (e.g. contact pushing an unbraced target)
      - Cross-query spatial overlap across adjacent observation calls (false-positive category collisions)
      - Non-OK tool refusals or execution faults anywhere in the episode
    """
    events: list[str] = []
    last_arms: dict[str, dict[str, Any]] = {}
    last_top_by_qsig: dict[str, tuple[int, dict[str, Any], dict[str, dict[str, Any]]]] = {}
    recent_obs_batch: list[tuple[int, str, list[dict[str, Any]]]] = []
    reported_overlaps: set[tuple[str, str]] = set()

    for idx, step in enumerate(trace, start=1):
        step_no = int(step.get("step") or idx)
        action = str(step.get("action") or "unknown")
        state_str = str(step.get("state") or "")
        args = step.get("arguments") if isinstance(step.get("arguments"), Mapping) else {}
        tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}

        if state_str not in ("ok", "committed", "completed", "applied") and not state_str.startswith("RECONCILED"):
            err = str(tel.get("err") or "")
            events.append(f"Step {step_no} ({action}): state={state_str}" + (f" ({err})" if err else ""))

        arms = tel.get("arms") if isinstance(tel.get("arms"), Mapping) else {}
        if arms and not step.get("read_only", False):
            recent_obs_batch.clear()
        for a_name, cur_a in arms.items():
            if not isinstance(cur_a, Mapping):
                continue
            prev_a = last_arms.get(a_name)
            cur_g = cur_a.get("g")
            cur_w = cur_a.get("w")
            if prev_a is not None and cur_g is not None and cur_w is not None:
                prev_g = prev_a.get("g")
                prev_w = prev_a.get("w")
                if (
                    prev_g is not None
                    and prev_w is not None
                    and float(prev_g) < 0.2
                    and float(cur_g) < 0.2
                    and float(prev_w) > 0.0055
                    and float(cur_w) <= 0.0025
                ):
                    events.append(
                        f"Step {step_no} ({action} arm={a_name}): held object slipped from '{a_name}' "
                        f"(finger_width {float(prev_w):.4f}m -> {float(cur_w):.4f}m at xy={cur_a.get('xy')} while jaws commanded closed)."
                    )
                elif (
                    (prev_g is None or float(prev_g) >= 0.35)
                    and float(cur_g) < 0.2
                    and float(cur_w) <= 0.0025
                ):
                    events.append(
                        f"Step {step_no} ({action} arm={a_name}): empty closure (finger_width={float(cur_w):.4f}m at xy={cur_a.get('xy')})."
                    )
            last_arms[a_name] = dict(cur_a)

        objs = tel.get("objects") if isinstance(tel.get("objects"), list) else []
        if objs:
            raw_q = args.get("queries")
            qsig = ",".join(str(x) for x in raw_q) if isinstance(raw_q, Sequence) and not isinstance(raw_q, (str, bytes)) else str(objs[0].get("q") or action)
            top = objs[0]
            top_xy = top.get("xy")
            top_ext = top.get("ext") or [0.0, 0.0]
            if isinstance(top_xy, list) and len(top_xy) >= 2 and (float(top_ext[0]) >= 0.065 or len(objs) == 1):
                if qsig in last_top_by_qsig:
                    prev_step, prev_top, prev_arms = last_top_by_qsig[qsig]
                    pxy = prev_top["xy"]
                    shift = math.hypot(float(top_xy[0]) - float(pxy[0]), float(top_xy[1]) - float(pxy[1]))
                    held_near = False
                    for pa in list(prev_arms.values()) + list(last_arms.values()):
                        axy = pa.get("xy")
                        if (
                            pa.get("g") is not None
                            and float(pa["g"]) < 0.25
                            and pa.get("w") is not None
                            and float(pa["w"]) > 0.005
                            and isinstance(axy, list)
                            and len(axy) >= 2
                            and (
                                math.hypot(float(axy[0]) - float(pxy[0]), float(axy[1]) - float(pxy[1])) < 0.16
                                or math.hypot(float(axy[0]) - float(top_xy[0]), float(axy[1]) - float(top_xy[1])) < 0.16
                            )
                        ):
                            held_near = True
                            break
                    # Check if no effector is currently holding it (`cur_g >= 0.5` on nearby arm or all open/away)
                    currently_braced = any(
                        last_a.get("g") is not None
                        and float(last_a["g"]) < 0.25
                        and last_a.get("w") is not None
                        and float(last_a["w"]) > 0.005
                        and isinstance(last_a.get("xy"), list)
                        and math.hypot(float(last_a["xy"][0]) - float(top_xy[0]), float(last_a["xy"][1]) - float(top_xy[1])) < 0.18
                        for last_a in last_arms.values()
                    )
                    if shift >= 0.045 and not currently_braced and not held_near:
                        events.append(
                            f"Step {prev_step}->{step_no}: unbraced '{top.get('q') or qsig}' shifted {shift:.3f}m "
                            f"({pxy} -> {top_xy}) while not held (contact pushed unstabilized object/receptacle)."
                        )
                last_top_by_qsig[qsig] = (step_no, top, {k: dict(v) for k, v in last_arms.items()})

            for b_step, b_qsig, b_objs in recent_obs_batch:
                if b_qsig == qsig:
                    continue
                pair_key = tuple(sorted((b_qsig, qsig)))
                if pair_key in reported_overlaps:
                    continue
                for o1 in b_objs[:3]:
                    for o2 in objs[:3]:
                        xy1, xy2 = o1.get("xy"), o2.get("xy")
                        if isinstance(xy1, list) and isinstance(xy2, list) and math.hypot(xy1[0] - xy2[0], xy1[1] - xy2[1]) < 0.032:
                            reported_overlaps.add(pair_key)
                            events.append(
                                f"Step {b_step}/{step_no}: query [{b_qsig}] at {xy1} (ext={o1.get('ext')}, s={o1.get('s')}) "
                                f"overlaps query [{qsig}] at {xy2} (ext={o2.get('ext')}, s={o2.get('s')})."
                            )
                            break
                    if pair_key in reported_overlaps:
                        break
            recent_obs_batch.append((step_no, qsig, objs))
            if len(recent_obs_batch) > 4:
                recent_obs_batch = recent_obs_batch[-4:]

    return events[:max_events]


def extract_empirical_tool_ledger(traces: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Deterministically extract per-tool physical step costs, return keys, and limit refusals across traces."""
    steps_by_tool: dict[str, list[int]] = {}
    calls_by_tool: dict[str, int] = {}
    ro_by_tool: dict[str, bool] = {}
    keys_by_tool: dict[str, set[str]] = {}
    refusals_by_tool: dict[str, list[str]] = {}
    observed_horizons: list[int] = []

    for trace in traces:
        for step in trace:
            if not isinstance(step, Mapping):
                continue
            tname = str(step.get("action") or "").strip()
            if not tname or tname.startswith("sqlite.journal") or tname.startswith("operator."):
                continue
            calls_by_tool[tname] = calls_by_tool.get(tname, 0) + 1
            ro_by_tool[tname] = bool(step.get("read_only", ro_by_tool.get(tname, False)))
            tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}
            rem = tel.get("rem")
            sid = tel.get("step_id")
            if isinstance(rem, (int, float)) and isinstance(sid, (int, float)):
                observed_horizons.append(int(rem) + int(sid))
            elif isinstance(rem, (int, float)):
                observed_horizons.append(int(rem))
            ps = tel.get("phys_steps")
            if isinstance(ps, (int, float)) and not isinstance(ps, bool):
                # Exclude 0-step limit_refusal calls when measuring nominal execution step cost if positive samples exist
                st_str = str(step.get("state") or "")
                if not st_str.startswith("LIMIT_REFUSAL"):
                    steps_by_tool.setdefault(tname, []).append(max(0, int(ps)))
            st_str = str(step.get("state") or "")
            if st_str.startswith("LIMIT_REFUSAL"):
                reason = st_str.split(":", 1)[-1].strip() or str(tel.get("err") or "limit_refusal")
                bucket = refusals_by_tool.setdefault(tname, [])
                if reason not in bucket and len(bucket) < 4:
                    bucket.append(reason)
            prev = step.get("result_preview")
            if isinstance(prev, str) and prev.startswith("{"):
                for m_key in json_top_keys_preview(prev):
                    keys_by_tool.setdefault(tname, set()).add(m_key)
            hr = step.get("host_result")
            if isinstance(hr, Mapping):
                keys_by_tool.setdefault(tname, set()).update(str(k) for k in hr.keys())

    tools_summary: dict[str, dict[str, Any]] = {}
    for tname in sorted(calls_by_tool):
        s_vals = steps_by_tool.get(tname) or []
        entry: dict[str, Any] = {
            "calls": calls_by_tool[tname],
            "read_only": ro_by_tool.get(tname, False),
        }
        if s_vals:
            entry["phys_steps_min"] = int(min(s_vals))
            entry["phys_steps_avg"] = round(sum(s_vals) / len(s_vals), 1)
            entry["phys_steps_max"] = int(max(s_vals))
        if keys_by_tool.get(tname):
            entry["observed_keys"] = sorted(keys_by_tool[tname])
        if refusals_by_tool.get(tname):
            entry["observed_refusals"] = refusals_by_tool[tname]
        tools_summary[tname] = entry

    return {
        "observed_episode_horizon_steps": max(observed_horizons) if observed_horizons else None,
        "tools": tools_summary,
    }


def json_top_keys_preview(preview: str) -> list[str]:
    """Extract top-level JSON object keys even when `result_preview` is truncated at 280 chars."""
    try:
        parsed = json.loads(preview)
        if isinstance(parsed, Mapping):
            return [str(k) for k in parsed.keys()]
    except ValueError:
        pass
    out: list[str] = []
    depth = 0
    in_str = False
    esc = False
    cur_chars: list[str] = []
    after_key = False
    for ch in preview:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                if depth == 1 and not after_key:
                    cand = "".join(cur_chars)
                    cur_chars = []
                    after_key = True
                    if cand and cand not in out:
                        out.append(cand)
            elif depth == 1 and not after_key:
                cur_chars.append(ch)
        else:
            if ch == '"':
                in_str = True
                if depth == 1 and not after_key:
                    cur_chars = []
            elif ch in "{[":
                depth += 1
                if depth == 1:
                    after_key = False
            elif ch in "}]":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 1:
                after_key = False
    return out


def build_causal_episode_digest(
    trace: Sequence[Mapping[str, Any]],
    *,
    return_value: Any = None,
    verify_result: Mapping[str, Any] | None = None,
    schema_key_misses: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compile a complete, bounded full-episode diagnostic digest (replacing blind `trace[-12:]` truncation)."""
    prof = profile_mcp_trace(trace)
    anomalies: list[dict[str, Any]] = []
    actuation_milestones: list[dict[str, Any]] = []

    for idx, step in enumerate(trace, start=1):
        step_no = int(step.get("step") or idx)
        action = str(step.get("action") or "unknown")
        state_str = str(step.get("state") or "")
        tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}
        prev = str(step.get("result_preview") or "")
        compact_item = {
            "step": step_no,
            "action": action,
            "args": step.get("arguments") or {},
            "state": state_str,
            "phys_steps": tel.get("phys_steps", 0),
            "rem": tel.get("rem"),
            "preview": prev[:180],
        }
        if not step.get("read_only", False) and len(actuation_milestones) < 20:
            actuation_milestones.append(compact_item)

        is_bad_state = state_str not in ("ok", "committed", "completed", "applied") and not state_str.startswith("RECONCILED")
        failed_flag = (
            '"grasp_verified": false' in prev
            or '"held_until_release": false' in prev
            or '"deposit_corroborated": false' in prev
            or '"valid": false' in prev
            or '"count": 0' in prev
        )
        if (is_bad_state or failed_flag) and len(anomalies) < 16:
            anomalies.append(compact_item)

    ver_metrics = (verify_result or {}).get("metrics") if isinstance((verify_result or {}).get("metrics"), Mapping) else {}
    step_budget = {
        "initial_remaining_steps": prof.get("initial_remaining_steps"),
        "total_physical_steps_used": prof.get("total_physical_steps"),
        "final_remaining_steps": prof.get("final_remaining_steps"),
        "stationary_ticks": ver_metrics.get("stationary_ticks"),
        "by_tool": [
            {
                "tool": row["tool"],
                "calls": row["calls"],
                "total_phys_steps": row["total_phys_steps"],
                "avg_phys_steps": row["avg_phys_steps"],
                "max_phys_steps": row["max_phys_steps"],
            }
            for row in prof.get("by_tool", [])
        ],
    }

    tail_steps = [
        {
            "step": int(s.get("step") or 0),
            "action": s.get("action"),
            "state": s.get("state"),
            "phys_steps": (s.get("telemetry") or {}).get("phys_steps", 0) if isinstance(s.get("telemetry"), Mapping) else 0,
            "rem": (s.get("telemetry") or {}).get("rem") if isinstance(s.get("telemetry"), Mapping) else None,
            "preview": str(s.get("result_preview") or "")[:160],
        }
        for s in list(trace)[-8:]
    ]

    return {
        "total_mcp_calls": len(trace),
        "step_budget": step_budget,
        "schema_key_misses": list(schema_key_misses),
        "anomalous_and_negative_calls": anomalies,
        "actuation_timeline": actuation_milestones,
        "physical_events": summarize_physical_execution_events(trace, max_events=16),
        "tail_calls": tail_steps,
    }


def evaluate_behavioral_acceptance(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Multi-gate behavioral acceptance & non-regression ranker across single- or multi-seed iterations.

    Enforces four domain-agnostic engineering invariants:
      1. `contract_clean`: AST/schema compliant, zero runtime schema key misses, zero duplicate non-idempotent or unreconciled unknowns.
      2. `terminal_rest_satisfied`: Did not overrun episode horizon or fail terminal safe-rest settling.
      3. `budget_utilization_healthy`: Did not exit prematurely with large unused step budget while goals remained incomplete.
      4. `epistemically_consistent`: Did not make uncorroborated optimistic completion claims against a 0-score verifier verdict.
    """
    ast_ok = bool((candidate.get("ast_check") or {}).get("compliant"))
    ex = candidate.get("execution") or {}
    attr = candidate.get("attribution") or {}
    ver = ex.get("verify_result") or {}
    metrics = ver.get("metrics") if isinstance(ver.get("metrics"), Mapping) else {}
    code = str(attr.get("code") or "")

    schema_misses = list(ex.get("schema_key_misses") or [])
    dup_ni = bool(ex.get("duplicate_non_idempotent"))
    unrec_unk = not bool(ex.get("queried_after_unknown", True))
    perc_violation = code == "acted_on_unverified_perception"

    contract_clean = ast_ok and len(schema_misses) == 0 and (not dup_ni) and (not unrec_unk) and (not perc_violation)

    per_seed = list(ex.get("multiseed_diagnostics") or [])
    if per_seed:
        horizon_failures = sum(1 for s in per_seed if (s.get("attribution") or {}).get("code") == "horizon_exhausted_unsettled")
        premature_failures = sum(1 for s in per_seed if (s.get("attribution") or {}).get("code") == "premature_exit_with_budget")
        epistemic_failures = sum(1 for s in per_seed if (s.get("attribution") or {}).get("code") == "optimistic_false_positive")
        passed_count = sum(1 for s in per_seed if bool(s.get("passed")))
        total_seeds = len(per_seed)
        scores = [
            float((((s.get("verify") or {}).get("metrics") or {}).get("native_score_100")) or (100.0 if s.get("passed") else 0.0))
            for s in per_seed
        ]
        mean_score = sum(scores) / len(scores)
        min_score = min(scores)
        ordered_seeds = [
            int(s["seed"])
            for s in sorted(
                per_seed,
                key=lambda item: (
                    bool(item.get("passed")),
                    float((((item.get("verify") or {}).get("metrics") or {}).get("native_score_100")) or 0.0),
                    int(item["seed"]),
                ),
            )
            if "seed" in s
        ]
    else:
        horizon_failures = 1 if code == "horizon_exhausted_unsettled" else 0
        premature_failures = 1 if code == "premature_exit_with_budget" else 0
        epistemic_failures = 1 if code == "optimistic_false_positive" else 0
        passed_count = 1 if bool(ex.get("task_passed")) else 0
        total_seeds = 1
        raw_sc = metrics.get("native_score_100")
        mean_score = float(raw_sc) if isinstance(raw_sc, (int, float)) else (100.0 if passed_count else 0.0)
        min_score = mean_score
        ordered_seeds = []

    terminal_rest_satisfied = horizon_failures == 0
    budget_healthy = premature_failures == 0
    epistemic_ok = epistemic_failures == 0
    refusals_count = len(ex.get("limit_refusals") or [])

    rank_tuple = (
        1 if (passed_count == total_seeds and total_seeds > 0 and contract_clean) else 0,
        1 if contract_clean else 0,
        passed_count,
        round(mean_score, 3),
        1 if terminal_rest_satisfied else 0,
        round(min_score, 3),
        1 if (budget_healthy and epistemic_ok) else 0,
        -refusals_count,
    )

    improves = True
    regressed_seeds: list[int] = []
    if baseline is not None:
        base_eval = evaluate_behavioral_acceptance(baseline, baseline=None)
        improves = rank_tuple >= tuple(base_eval["rank_tuple"])
        base_seed_map = {
            int(s["seed"]): bool(s.get("passed"))
            for s in ((baseline.get("execution") or {}).get("multiseed_diagnostics") or [])
            if "seed" in s
        }
        for s in per_seed:
            if "seed" in s and base_seed_map.get(int(s["seed"])) is True and not bool(s.get("passed")):
                regressed_seeds.append(int(s["seed"]))
        if regressed_seeds and passed_count <= int(base_eval["passed_seeds_count"]):
            improves = False

    return {
        "all_passed": passed_count == total_seeds and total_seeds > 0 and contract_clean,
        "contract_clean": contract_clean,
        "terminal_rest_satisfied": terminal_rest_satisfied,
        "budget_utilization_healthy": budget_healthy,
        "epistemically_consistent": epistemic_ok,
        "passed_seeds_count": passed_count,
        "total_seeds": total_seeds,
        "mean_score_100": round(mean_score, 2),
        "min_seed_score_100": round(min_score, 2),
        "regressed_seeds": regressed_seeds,
        "priority_seed_order": ordered_seeds,
        "improves_over_baseline": improves,
        "rank_tuple": list(rank_tuple),
    }
