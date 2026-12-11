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
from .contracts import digest
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


def loaded_code_identity(code):
    """Identify loaded Python code independently of install path and hash-randomized sets."""
    import hashlib
    import marshal
    import sys

    def normalized(value):
        if isinstance(value, type(code)):
            return value.replace(co_filename="<module>", co_consts=tuple(map(normalized, value.co_consts)))
        if isinstance(value, frozenset):
            return ("frozenset", tuple(sorted(marshal.dumps(normalized(v), 2) for v in value)))
        if isinstance(value, tuple):
            return tuple(map(normalized, value))
        return value

    return {"module_code_sha256": hashlib.sha256(marshal.dumps(normalized(code), 2)).hexdigest(),
            "python_version": sys.version.split()[0]}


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

    tool_stats = [{
        "tool": n, "calls": len(ls), "total_ms": round(sum(ls), 2),
        "avg_ms": round(sum(ls) / len(ls), 2), "p95_ms": round(percentile(ls, 95.0), 2),
        "total_phys_steps": int(sum(ps)), "avg_phys_steps": round(sum(ps) / len(ps), 1), "max_phys_steps": int(max(ps)),
    } for n, ls in by_tool.items() for ps in (by_tool_steps.get(n) or [0],)]
    tool_stats.sort(key=lambda r: (-r["total_ms"], r["tool"]))
    bottleneck = tool_stats[0] if tool_stats else None
    hints: list[str] = []
    if redundant_consecutive:
        hints.append(f"Detected {len(redundant_consecutive)} consecutive identical MCP call(s) (first: `{redundant_consecutive[0]['action']}` at step {redundant_consecutive[0]['step']}).")
    if bottleneck and total_ms > 0 and (bottleneck["total_ms"] / total_ms) >= 0.45 and bottleneck["calls"] >= 3:
        hints.append(f"Primary latency bottleneck: `{bottleneck['tool']}` accounts for {round((bottleneck['total_ms'] / total_ms) * 100.0, 1)}% of total MCP time ({bottleneck['total_ms']}ms across {bottleneck['calls']} calls).")
    if trace and read_only_calls > max(4, len(trace) // 2):
        hints.append(f"Read-only polling accounts for {read_only_calls}/{len(trace)} calls; consider caching static observations.")
    lats = [float(s.get("latency_ms") or 0.0) for s in trace]
    return {
        "total_calls": len(trace), "read_only_calls": read_only_calls, "non_idempotent_calls": non_idempotent_calls,
        "total_physical_steps": total_phys_steps, "initial_remaining_steps": initial_rem, "final_remaining_steps": final_rem,
        "total_mcp_ms": round(total_ms, 2), "p50_call_ms": round(percentile(lats, 50.0), 2), "p95_call_ms": round(percentile(lats, 95.0), 2),
        "bottleneck_tool": bottleneck["tool"] if bottleneck else None, "by_tool": tool_stats,
        "redundant_consecutive_calls": redundant_consecutive, "optimization_hints": hints,
    }


@dataclass(frozen=True)
class ParetoDecision:
    """Structured dual-gate verdict comparing a candidate run against an accepted baseline."""
    accepted: bool; reason_code: str; detail: str; accuracy_delta: float; p95_speedup_pct: float
    hard_veto_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "reason_code": self.reason_code, "detail": self.detail,
                "accuracy_delta": round(self.accuracy_delta, 4), "p95_speedup_pct": round(self.p95_speedup_pct, 2),
                "hard_veto_failures": list(self.hard_veto_failures)}


def evaluate_pareto_gate(
    baseline: Mapping[str, Any] | None, candidate: Mapping[str, Any], *,
    accuracy_tolerance: float = 0.0, max_p95_regression_pct: float = 15.0, min_speedup_pct: float = 5.0,
) -> ParetoDecision:
    """Dual-gate evaluator: Gate A (Hard Safety/Arch Veto) -> Gate B (Accuracy x Speed Pareto)."""
    vetoes = [k for k, ok in sorted(dict(candidate.get("hard_checks") or {}).items()) if not bool(ok)]
    if int(candidate.get("duplicate_non_idempotent") or 0) > 0: vetoes.append("duplicate_non_idempotent>0")
    if int(candidate.get("unreconciled_unknown") or 0) > 0: vetoes.append("unreconciled_unknown>0")
    if vetoes:
        return ParetoDecision(False, "hard_veto", f"Rejected by hard safety/architecture veto: {', '.join(vetoes)}", 0.0, 0.0, tuple(vetoes))
    cand_acc, cand_p95 = float(candidate.get("accuracy") or 0.0), float(candidate.get("p95_ms") or 0.0)
    if baseline is None:
        return ParetoDecision(True, "initial_baseline", f"Established initial accepted baseline (accuracy={cand_acc:.3f}, p95={cand_p95:.1f}ms).", 0.0, 0.0)
    base_acc, base_p95 = float(baseline.get("accuracy") or 0.0), float(baseline.get("p95_ms") or 0.0)
    acc_delta = cand_acc - base_acc
    speedup_pct = ((base_p95 - cand_p95) / base_p95) * 100.0 if base_p95 > 1e-6 else 0.0
    if acc_delta < -abs(float(accuracy_tolerance)) - 1e-9:
        return ParetoDecision(False, "accuracy_regression", f"Accuracy regressed from {base_acc:.3f} to {cand_acc:.3f} (delta={acc_delta:+.3f}, tolerance={accuracy_tolerance:.3f}).", acc_delta, speedup_pct)
    if speedup_pct < -abs(float(max_p95_regression_pct)):
        return ParetoDecision(False, "latency_regression", f"p95 latency regressed from {base_p95:.1f}ms to {cand_p95:.1f}ms ({-speedup_pct:.1f}% slower, max allowed {max_p95_regression_pct:.1f}%).", acc_delta, speedup_pct)
    if acc_delta > 1e-9:
        return ParetoDecision(True, "accuracy_gain", f"Accepted accuracy improvement {base_acc:.3f} -> {cand_acc:.3f} ({acc_delta:+.3f}) with p95 {base_p95:.1f}ms -> {cand_p95:.1f}ms ({speedup_pct:+.1f}%).", acc_delta, speedup_pct)
    if speedup_pct >= float(min_speedup_pct):
        return ParetoDecision(True, "speedup_pareto", f"Accepted Pareto speedup {base_p95:.1f}ms -> {cand_p95:.1f}ms ({speedup_pct:+.1f}%) at maintained accuracy {cand_acc:.3f}.", acc_delta, speedup_pct)
    return ParetoDecision(True, "parity_no_regression", f"Maintained baseline parity (accuracy={cand_acc:.3f}, p95={cand_p95:.1f}ms, delta={speedup_pct:+.1f}% within +/-{min_speedup_pct:.1f}% threshold).", acc_delta, speedup_pct)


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
    """Deterministically extract per-tool budget & physical step costs, return keys, and limit refusals across traces."""
    steps_by_tool: dict[str, list[int]] = {}
    budget_by_tool: dict[str, list[int]] = {}
    calls_by_tool: dict[str, int] = {}
    ro_by_tool: dict[str, bool] = {}
    keys_by_tool: dict[str, set[str]] = {}
    nested_keys_by_tool: dict[str, dict[str, set[str]]] = {}
    refusals_by_tool: dict[str, list[str]] = {}
    outcomes_by_tool: dict[str, dict[str, int]] = {}
    observed_horizons: list[int] = []

    for trace in traces:
        prev_rem: int | None = None
        pending_write: str | None = None
        pending_ambiguous = False
        active_cursor: dict[str, Any] | None = None
        for step in trace:
            if not isinstance(step, Mapping):
                continue
            tname = str(step.get("action") or "").strip()
            if not tname or tname.startswith("sqlite.journal") or tname.startswith("operator."):
                continue
            proj = extract_step_outcome_projection(step, active_cursor=active_cursor)
            if isinstance(proj.get("cursor"), Mapping) and proj.get("cursor_source") == "step_receipt":
                active_cursor = dict(proj["cursor"])
            p_dec = str(proj.get("decision") or "").strip().lower()
            p_rsn = proj.get("reason")
            if p_dec:
                otag = f"{p_dec}:{p_rsn}" if p_rsn else (f"{p_dec}:unspecified" if p_dec == "unknown" else p_dec)
                obuck = outcomes_by_tool.setdefault(tname, {})
                obuck[otag] = obuck.get(otag, 0) + 1
            calls_by_tool[tname] = calls_by_tool.get(tname, 0) + 1
            is_ro = bool(step.get("read_only", ro_by_tool.get(tname, False)))
            ro_by_tool[tname] = is_ro
            tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}
            st_str = str(step.get("state") or "")
            is_refusal = st_str.startswith("LIMIT_REFUSAL")
            rem = tel.get("rem")
            sid = tel.get("step_id")
            if isinstance(rem, (int, float)) and not isinstance(rem, bool):
                rem_i = int(rem)
                if isinstance(sid, (int, float)) and not isinstance(sid, bool):
                    observed_horizons.append(rem_i + int(sid))
                else:
                    observed_horizons.append(rem_i)
                if prev_rem is not None and rem_i <= prev_rem:
                    delta = prev_rem - rem_i
                    if not is_ro and not is_refusal and not pending_ambiguous and pending_write is None:
                        budget_by_tool.setdefault(tname, []).append(delta)
                    elif is_ro and pending_write is not None and not pending_ambiguous:
                        budget_by_tool.setdefault(pending_write, []).append(delta)
                prev_rem = rem_i
                pending_write, pending_ambiguous = None, False
            elif not is_ro and not is_refusal:
                if pending_write is None and not pending_ambiguous:
                    pending_write = tname
                else:
                    pending_write, pending_ambiguous = None, True
            ps = tel.get("phys_steps")
            if isinstance(ps, (int, float)) and not isinstance(ps, bool):
                # Exclude 0-step limit_refusal calls when measuring nominal execution step cost if positive samples exist
                if not is_refusal:
                    steps_by_tool.setdefault(tname, []).append(max(0, int(ps)))
            if is_refusal:
                reason = st_str.split(":", 1)[-1].strip() or str(tel.get("err") or "limit_refusal")
                bucket = refusals_by_tool.setdefault(tname, [])
                if reason not in bucket and len(bucket) < 4:
                    bucket.append(reason)
            r_keys = step.get("result_keys")
            if isinstance(r_keys, Sequence) and not isinstance(r_keys, (str, bytes)):
                keys_by_tool.setdefault(tname, set()).update(str(k) for k in r_keys if str(k) != "__more_keys__")
            nr_keys = step.get("nested_result_keys")
            if isinstance(nr_keys, Mapping):
                for nk_name, nk_list in nr_keys.items():
                    if isinstance(nk_list, Sequence) and not isinstance(nk_list, (str, bytes)):
                        nested_keys_by_tool.setdefault(tname, {}).setdefault(str(nk_name), set()).update(
                            str(x) for x in nk_list if str(x) != "__more_keys__"
                        )
            prev = step.get("result_preview")
            parsed_prev: Mapping[str, Any] | None = None
            if not r_keys and isinstance(prev, str) and prev.startswith("{"):
                for m_key in json_top_keys_preview(prev):
                    if m_key != "__more_keys__":
                        keys_by_tool.setdefault(tname, set()).add(m_key)
                try:
                    raw_p = json.loads(prev)
                    if isinstance(raw_p, Mapping):
                        parsed_prev = raw_p
                except ValueError:
                    pass
            hr = step.get("host_result")
            src_map = hr if (isinstance(hr, Mapping) and not r_keys) else parsed_prev
            if isinstance(src_map, Mapping):
                keys_by_tool.setdefault(tname, set()).update(str(k) for k in src_map.keys() if str(k) != "__more_keys__")
                for sk, sv in src_map.items():
                    if str(sk) == "__more_keys__":
                        continue
                    if isinstance(sv, Mapping) and sv:
                        nested_keys_by_tool.setdefault(tname, {}).setdefault(str(sk), set()).update(
                            str(nk) for nk in list(sv.keys())[:28] if str(nk) != "__more_keys__"
                        )
                    elif isinstance(sv, Sequence) and not isinstance(sv, (str, bytes)) and sv and isinstance(sv[0], Mapping):
                        nested_keys_by_tool.setdefault(tname, {}).setdefault(f"{sk}[0]", set()).update(
                            str(nk) for nk in list(sv[0].keys())[:28] if str(nk) != "__more_keys__"
                        )

    tools_summary: dict[str, dict[str, Any]] = {}
    for tname in sorted(calls_by_tool):
        s_vals = steps_by_tool.get(tname) or []
        entry: dict[str, Any] = {
            "calls": calls_by_tool[tname],
            "read_only": ro_by_tool.get(tname, False),
        }
        b_vals = budget_by_tool.get(tname) or []
        if b_vals:
            entry["budget_steps_min"] = int(min(b_vals))
            entry["budget_steps_avg"] = round(sum(b_vals) / len(b_vals), 1)
            entry["budget_steps_max"] = int(max(b_vals))
        if s_vals:
            entry["phys_steps_min"] = int(min(s_vals))
            entry["phys_steps_avg"] = round(sum(s_vals) / len(s_vals), 1)
            entry["phys_steps_max"] = int(max(s_vals))
        if keys_by_tool.get(tname):
            entry["observed_keys"] = sorted(keys_by_tool[tname])
        if nested_keys_by_tool.get(tname):
            entry["observed_nested_keys"] = {nk: sorted(nv) for nk, nv in sorted(nested_keys_by_tool[tname].items())}
        if refusals_by_tool.get(tname):
            entry["observed_refusals"] = refusals_by_tool[tname]
        if outcomes_by_tool.get(tname):
            ranked_out = sorted(outcomes_by_tool[tname].items(), key=lambda kv: (-kv[1], kv[0]))[:12]
            entry["observed_outcomes"] = {k: int(v) for k, v in ranked_out}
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


_PRIORITY_ENVELOPE_KEYS: frozenset[str] = frozenset({
    "ok", "status", "passed", "isError", "decision", "unknown_cause", "reason", "collision_phase", "distance_to_goal_m",
    "violated_limit", "cursor", "scene_cursor", "receipt_ref", "decision_outcomes", "repair_target_provenance",
    "attribution", "causal_digest", "return_summary", "stage_localization", "first_failed_stage",
    "safe_travel_fraction", "safe_travel_distance_m", "first_collision_path_distance_m", "first_unobserved_path_distance_m",
    "first_blocking_xyz_m", "blocking_entity_id", "reobservation_hint", "initial_pose_uncertainty", "warnings",
})
_UNTRUNCATED_VERDICT_KEYS: frozenset[str] = frozenset({
    "decision", "reason", "unknown_cause", "collision_phase", "blocking_entity_id", "code", "layer", "recommended_owner", "recovery_action", "violated_limit",
})
_NON_NOMINAL_DECISIONS: frozenset[str] = frozenset(
    {"blocked", "unknown", "unavailable", "limit_refusal", "refused", "error", "failed", "aborted", "stale_contract"}
)
_PARTIAL_CURSOR_RE = re.compile(
    r'"(?:scene_)?cursor"\s*:\s*\{\s*"scene_id"\s*:\s*"([^"]+)"\s*,\s*"epoch"\s*:\s*(\d+)\s*,\s*"revision"\s*:\s*(\d+)\s*\}'
)


def _parse_preview_or_partial_json(preview: str) -> dict[str, Any]:
    if not preview or not preview.startswith("{"):
        return {}
    try:
        parsed = json.loads(preview)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    except ValueError:
        out: dict[str, Any] = {}
        for k in ("status", "decision", "unknown_cause", "reason", "violated_limit"):
            m = re.search(rf'"{k}"\s*:\s*"([^"\\]*)"', preview)
            if m:
                out[k] = m.group(1)
        cm = _PARTIAL_CURSOR_RE.search(preview)
        if cm:
            out["cursor"] = {"scene_id": cm.group(1), "epoch": int(cm.group(2)), "revision": int(cm.group(3))}
        return out


def _normalize_cursor_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    out = {k: raw[k] for k in ("scene_id", "epoch", "revision") if k in raw and raw[k] is not None}
    return out if out else None


def _extract_branch_evidence(payload: Any) -> dict[str, Any] | None:
    """Bounded copy of every named hypothesis-branch verdict and enclosure result in one receipt (`sira-6qtg`).

    One receipt can carry several hypothesis branches plus a separate enclosure result. Projecting only the primary
    verdict hid the carried-branch conclusion and the reason an enclosure stayed unproven from the offline repair
    model, so a replay that changed the carried branch from blocked to clear produced an identical projection.
    Values stay producer-sourced and bounded; an absent branch or result stays absent.
    """
    if not isinstance(payload, Mapping):
        return None
    out: dict[str, Any] = {}
    containers = 0

    def _visit(node: Any, depth: int) -> None:
        nonlocal containers
        if depth > 6 or not isinstance(node, Mapping) or containers >= 2:
            return
        branch_items = [(k, str(k), v) for k, v in node.items()
                        if str(k).lower().endswith("_branch") and isinstance(v, Mapping)
                        and isinstance(v.get("decision"), str) and v["decision"].strip()]
        enclosure_items = [(k, str(k), v) for k, v in node.items()
                           if "enclosure" in str(k).lower() and isinstance(v, Mapping)
                           and ("proven" in v or isinstance(v.get("reason"), str))]
        if branch_items or enclosure_items:
            containers += 1
            if branch_items:
                branches = out.setdefault("branches", {})
                for _bk, bk_s, bv in branch_items[:4]:
                    b_out: dict[str, Any] = {"decision": str(bv["decision"]).strip()[:40]}
                    for rk in ("reason", "unknown_cause"):
                        rv = bv.get(rk)
                        if isinstance(rv, str) and rv.strip():
                            b_out["reason"] = rv.strip()[:120]
                            break
                    st = bv.get("safe_travel_distance_m")
                    if isinstance(st, (int, float)) and not isinstance(st, bool):
                        b_out["safe_travel_distance_m"] = round(float(st), 5)
                    be = bv.get("blocking_entity_id")
                    if isinstance(be, str) and be.strip():
                        b_out["blocking_entity_id"] = be.strip()[:80]
                    branches[bk_s] = b_out
            for _ek, ek_s, ev in enclosure_items[:2]:
                e_out: dict[str, Any] = {}
                if isinstance(ev.get("proven"), bool):
                    e_out["proven"] = ev["proven"]
                rv = ev.get("reason")
                if isinstance(rv, str) and rv.strip():
                    e_out["reason"] = rv.strip()[:120]
                for sk, sv in list(ev.items())[:4]:
                    if isinstance(sv, Mapping):
                        s_out: dict[str, Any] = {}
                        for mk, mv in list(sv.items())[:6]:
                            if isinstance(mv, bool) or (isinstance(mv, (int, float)) and not isinstance(mv, bool)):
                                s_out[str(mk)] = mv
                            elif isinstance(mv, str) and mv.strip():
                                s_out[str(mk)] = mv.strip()[:120]
                        if s_out:
                            e_out[str(sk)] = s_out
                if e_out:
                    out.setdefault("enclosure", {})[ek_s] = e_out
            for ik, iv in list(node.items())[:24]:
                ik_l = str(ik).lower()
                if "entity_id" in ik_l and isinstance(iv, str) and iv.strip() and "payload_entity_id" not in out:
                    out["payload_entity_id"] = iv.strip()[:80]
                elif ik_l == "active" and isinstance(iv, bool):
                    out["active"] = iv
        for v in node.values():
            if isinstance(v, Mapping):
                _visit(v, depth + 1)

    _visit(payload, 0)
    return out or None


# --- independent-scorer feedback boundary (sira-kwzo) -----------------------------------------
# The product LLM may see the authorized outcome and sensor-derived evidence, never simulator ground truth. An
# independent scorer publishes object poses in its own metrics, so NO scorer field reaches a model-visible channel
# unless it is on this explicit list; anything unknown or renamed is dropped rather than passed through.
# Controlled outcome fields only: no scorer free text, because an independent scorer's own wording can carry exact
# simulator state (a tilt angle, a distance) that no pose filter can enumerate (sira-kwzo).
_SAFE_VERIFIER_TOP_KEYS = frozenset({"passed", "status", "evidence_source", "verifier_revision"})
_SAFE_VERIFIER_METRIC_KEYS = frozenset({"native_score_100", "score_100", "score"})
_MODEL_VISIBLE_VECTOR_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*[,;]\s*-?\d+(?:\.\d+)?)+(?![\w.])")
_MODEL_VISIBLE_POSE_KV_RE = re.compile(r"(?i)\b[\w.]*(?:xyz|xpos|qpos|pose|position)[\w.]*\s*[:=]\s*-?[\d.]+")


def scrub_model_visible_text(text: str) -> str:
    """Redact coordinate-like vectors and pose-named values from scorer free text (`sira-kwzo`)."""
    out = _MODEL_VISIBLE_POSE_KV_RE.sub("<redacted-pose>", str(text))
    return _MODEL_VISIBLE_VECTOR_RE.sub("[redacted-vector]", out)


def _scrub_model_visible_value(value: Any) -> Any:
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return scrub_model_visible_text(value)
    if isinstance(value, Mapping):
        return {str(k): _scrub_model_visible_value(v) for k, v in list(value.items())[:12]}
    if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
        if len(value) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            return "[redacted-vector]"
        return [_scrub_model_visible_value(v) for v in list(value)[:12]]
    return None


def project_verifier_feedback_for_model(verifier_result: Any) -> dict[str, Any]:
    """Explicitly safe projection of independent-scorer feedback for ANY model-visible channel (`sira-kwzo`).

    Only the authorized outcome (passed / status / score scalars), the evidence tier and scrubbed free text survive.
    Every other scorer field -- including object poses and any renamed or future private field -- is dropped, so two
    receipts that differ only in private scorer values produce identical model-visible input. The raw receipt stays
    untouched in the evidence record for the proctor.
    """
    if not isinstance(verifier_result, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in _SAFE_VERIFIER_TOP_KEYS:
        if key in verifier_result:
            out[key] = _scrub_model_visible_value(verifier_result[key])
    metrics = verifier_result.get("metrics")
    if isinstance(metrics, Mapping):
        kept = {k: _scrub_model_visible_value(metrics[k]) for k in _SAFE_VERIFIER_METRIC_KEYS if k in metrics}
        if kept:
            out["metrics"] = kept
    return out


_RECOVERED_NOMINAL_DECISIONS = frozenset({"done", "ok", "completed", "committed", "applied", "clear", "ready", "verified"})


def recovered_refusal_rows(trace: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Refusals that a later equivalent command confirmed as recovered (`sira-96w6`).

    A refusal counts as recovered only on authoritative evidence: a confirmed zero-dispatch limit refusal whose
    receipt needs no reconciliation, plus a later row with the SAME action and equivalent arguments (command id
    ignored) that completed AND actually dispatched physical steps. An outstanding refusal, an unconfirmed or
    partial command, a changed objective or action, a P0 veto and an unrelated later success are never recovered.
    The refusal itself stays in the immutable trace; this only decides whether it is the terminal cause.
    """
    rows = [r for r in trace if isinstance(r, Mapping)]

    def _confirmed_zero_dispatch(row: Mapping[str, Any]) -> dict[str, Any] | None:
        state = str(row.get("state") or "")
        outcome = row.get("outcome") if isinstance(row.get("outcome"), Mapping) else {}
        if not (state.startswith("LIMIT_REFUSAL") or str(outcome.get("decision") or "").lower() == "limit_refusal"):
            return None
        evidence = _extract_refusal_evidence(row)
        if not evidence or evidence.get("requires_reconciliation") is not False or evidence.get("physical_steps") != 0:
            return None
        return evidence

    def _equivalent(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        if str(a.get("action") or "") != str(b.get("action") or ""):
            return False
        args_a = {k: v for k, v in (a.get("arguments") or {}).items() if k != "command_id"} if isinstance(a.get("arguments"), Mapping) else {}
        args_b = {k: v for k, v in (b.get("arguments") or {}).items() if k != "command_id"} if isinstance(b.get("arguments"), Mapping) else {}
        return json.dumps(args_a, sort_keys=True, default=str) == json.dumps(args_b, sort_keys=True, default=str)

    def _completed_and_dispatched(row: Mapping[str, Any]) -> bool:
        outcome = row.get("outcome") if isinstance(row.get("outcome"), Mapping) else {}
        if str(outcome.get("decision") or "").strip().lower() not in _RECOVERED_NOMINAL_DECISIONS:
            return False
        if str(row.get("state") or "").startswith("LIMIT_REFUSAL"):
            return False
        receipt = row.get("probe_payload") if isinstance(row.get("probe_payload"), Mapping) else _parse_preview_or_partial_json(str(row.get("result_preview") or ""))
        steps = receipt.get("physical_steps") if isinstance(receipt, Mapping) else None
        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
            telemetry = row.get("telemetry") if isinstance(row.get("telemetry"), Mapping) else {}
            steps = telemetry.get("phys_steps")
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                return False
        return True

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        evidence = _confirmed_zero_dispatch(row)
        if evidence is None:
            continue
        recovered_by = next((later for later in rows[idx + 1:]
                             if _equivalent(row, later) and _completed_and_dispatched(later)), None)
        if recovered_by is not None:
            out.append({"step": row.get("step"), "tool": str(row.get("action") or ""),
                        "violated_limit": evidence.get("violated_limit"), "recovered_by_step": recovered_by.get("step")})
    return out[:4]


def build_target_evidence(evidence: Any) -> dict[str, Any] | None:
    """Bounded query-target vs returned-target evidence with their cursors and identity status (`sira-0pd`).

    The entity a policy QUERIED and the entity it RETURNED are separate facts, and so is the contact evidence that
    stayed unobserved. A diagnosis that keeps only one of them cannot tell a stale same-label sibling from a missing
    opposing surface, so it must not claim a root cause it has not established. Every value is producer-sourced and
    bounded; an entity with no bounded projection row is reported as unknown rather than invented.
    """
    ev_d = (evidence.to_dict() if hasattr(evidence, "to_dict")
            else (dict(evidence) if isinstance(evidence, Mapping) else dict(getattr(evidence, "__dict__", {}) or {})))
    trace = list(ev_d.get("mcp_trace") or ())
    if not trace:
        return None
    terminal_cursor = next((r.get("outcome", {}).get("cursor") for r in reversed(trace)
                            if isinstance(r.get("outcome"), Mapping) and isinstance(r["outcome"].get("cursor"), Mapping)), None)

    def _cur_eq(a: Any, b: Any) -> bool:
        if not isinstance(a, Mapping) or not isinstance(b, Mapping):
            return False
        return all(a.get(k) == b.get(k) for k in ("scene_id", "epoch", "revision"))

    def _view(eid: str) -> dict[str, Any]:
        for row in reversed(trace):
            entities = row.get("spatial_entities")
            if isinstance(entities, Mapping) and isinstance(entities.get(eid), Mapping):
                entry = entities[eid]
                row_cursor = row.get("outcome", {}).get("cursor") if isinstance(row.get("outcome"), Mapping) else None
                verified_at = entry.get("last_verified_cursor")
                if entry.get("label_ambiguity") is True:
                    status = "ambiguous"
                elif _cur_eq(verified_at, terminal_cursor) and str(entry.get("visibility") or "") not in ("", "unknown"):
                    status = "current"
                elif isinstance(verified_at, Mapping):
                    status = "stale"
                else:
                    status = "unknown"
                view = {"entity_id": eid, "identity_status": status, "observed_at_cursor": row_cursor,
                        "last_verified_cursor": verified_at, "visibility": entry.get("visibility")}
                if isinstance(entry.get("concept_label"), str):
                    view["label"] = entry["concept_label"][:80]
                if isinstance(entry.get("exact_label_match_count"), int):
                    view["exact_label_match_count"] = entry["exact_label_match_count"]
                return view
        return {"entity_id": eid, "identity_status": "unknown", "observed_at_cursor": None,
                "last_verified_cursor": None, "visibility": None}

    queried: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []
    reason_tools: list[str] = []
    for row in trace:
        action = str(row.get("action") or "")
        if not action.startswith("es_"):
            continue
        args = row.get("arguments") if isinstance(row.get("arguments"), Mapping) else {}
        eid = next((str(args[k]) for k in ("entity_id", "item_entity_id", "target_entity_id")
                    if isinstance(args.get(k), str) and str(args[k]).strip()), None)
        if not eid:
            continue
        outcome = row.get("outcome") if isinstance(row.get("outcome"), Mapping) else {}
        view = _view(eid)
        rec = queried.setdefault(eid, {**view, "tools": [], "query_cursor": outcome.get("cursor")})
        if action not in rec["tools"] and len(rec["tools"]) < 4:
            rec["tools"].append(action)
        if isinstance(outcome.get("cursor"), Mapping):
            rec["query_cursor"] = outcome["cursor"]
        decision = str(outcome.get("decision") or "").strip().lower()
        if decision in _NON_NOMINAL_DECISIONS:
            reason = outcome.get("reason") or outcome.get("unknown_cause")
            if isinstance(reason, str) and reason.strip() and reason not in reasons and len(reasons) < 4:
                reasons.append(reason.strip()[:120])
            if action not in reason_tools and len(reason_tools) < 4:
                reason_tools.append(action)
    if not queried:
        return None
    ret = ev_d.get("return_value") if isinstance(ev_d.get("return_value"), Mapping) else {}
    returned_id = str(ret.get("blocked_entity_id") or "").strip()
    out: dict[str, Any] = {"queried_entities": list(queried.values())[:4]}
    if reasons:
        out["contact_evidence"] = {"reasons": reasons, "tools": reason_tools}
    if returned_id:
        returned = _view(returned_id)
        returned["returned_cursor"] = ret.get("scene_cursor") if isinstance(ret.get("scene_cursor"), Mapping) else None
        terminal_ids = next((r.get("spatial_entity_ids") for r in reversed(trace)
                             if isinstance(r.get("spatial_entity_ids"), Sequence)), None)
        if isinstance(terminal_ids, Sequence) and not isinstance(terminal_ids, (str, bytes)):
            returned["present_in_terminal_scene"] = returned_id in {str(x) for x in terminal_ids}
        out["returned_entity"] = returned
        out["queried_equals_returned"] = returned_id in queried
        # A root cause is established only when the returned target is one of the queried targets AND is current at
        # the terminal cursor; a later unique reference certifies neither contact nor motion.
        out["root_cause_established"] = bool(out["queried_equals_returned"] and returned["identity_status"] == "current")
    else:
        out["root_cause_established"] = False
    return out


def extract_step_outcome_projection(
    step: Mapping[str, Any],
    *,
    raw_payload: Mapping[str, Any] | None = None,
    active_cursor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract a bounded, domain-agnostic typed `decision/reason/step/cursor` projection from one MCP step."""
    step_no = int(step.get("step") or 0)
    tool = str(step.get("action") or "unknown")
    state_str = str(step.get("state") or "")
    tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}

    def _step_declares_cursor() -> bool:
        rk = step.get("result_keys")
        if isinstance(rk, Sequence) and not isinstance(rk, (str, bytes)) and ("cursor" in rk or "scene_cursor" in rk):
            return True
        nrk = step.get("nested_result_keys")
        if isinstance(nrk, Mapping):
            return any(isinstance(v, Sequence) and ("cursor" in v or "scene_cursor" in v) for v in nrk.values())
        return False

    existing = step.get("outcome")
    if isinstance(existing, Mapping) and raw_payload is None:
        proj = dict(existing)
        if proj.get("verdict_field") and str(proj.get("decision", "")).strip().lower() not in _NON_NOMINAL_DECISIONS:
            try:
                original = json.loads(step.get("result_preview") or "{}")
            except (ValueError, TypeError):
                original = {}
            if isinstance(original, Mapping) and str(original.get("decision", "")).strip().lower() in _NON_NOMINAL_DECISIONS:
                return extract_step_outcome_projection(step, raw_payload=original, active_cursor=active_cursor)
        if state_str.startswith("LIMIT_REFUSAL") or str(proj.get("decision") or "").lower() == "limit_refusal":
            pm = _parse_preview_or_partial_json(str(step.get("result_preview") or ""))
            vlim = pm.get("violated_limit") if isinstance(pm.get("violated_limit"), str) and pm["violated_limit"].strip() else (state_str.split(":", 1)[1].strip() if state_str.startswith("LIMIT_REFUSAL:") else None)
            if vlim:
                proj["decision"] = "limit_refusal"
                proj["reason"] = vlim.strip()[:160]
        if proj.get("cursor") is None and active_cursor is not None and _step_declares_cursor():
            proj["cursor"] = dict(active_cursor)
            proj["cursor_source"] = "episode_active_cursor"
        if not isinstance(proj.get("branch_evidence"), Mapping):
            be = _extract_branch_evidence(step.get("probe_payload")) or _extract_branch_evidence(
                _parse_preview_or_partial_json(str(step.get("result_preview") or "")))
            if be:
                proj["branch_evidence"] = be
        return proj

    if isinstance(raw_payload, Mapping):
        payload: Mapping[str, Any] = raw_payload
    elif isinstance(step.get("probe_payload"), Mapping):
        payload = step["probe_payload"]
    else:
        prev_map = _parse_preview_or_partial_json(str(step.get("result_preview") or ""))
        hr = step.get("host_result")
        payload = prev_map if prev_map else (hr if isinstance(hr, Mapping) else {})

    sub_field: str | None = None
    sub_verdict: Mapping[str, Any] | None = None
    for sk, sv in payload.items():
        if isinstance(sv, Mapping) and isinstance(sv.get("decision"), str) and sv["decision"].strip():
            s_dec = sv["decision"].strip().lower()
            if sub_verdict is None or s_dec in _NON_NOMINAL_DECISIONS:
                sub_field = str(sk)
                sub_verdict = sv
                if s_dec in _NON_NOMINAL_DECISIONS:
                    break

    # The endpoint's OWN verdict is authoritative whenever it is non-nominal. A nested sub-receipt must never
    # replace the reason the endpoint itself gave: an affordance query that answers
    # `insufficient_grasp_geometry / ungraspable_exceeds_jaw_width` also carries an approach-corridor sub-receipt,
    # and projecting that sub-receipt as the verdict hid the real reason from both the policy and attribution.
    # The nested verdict stays visible as a secondary field.
    secondary_sub_verdict: dict[str, Any] | None = None
    if (sub_verdict is not None and isinstance(payload.get("decision"), str)
            and payload["decision"].strip().lower() in _NON_NOMINAL_DECISIONS):
        _s_reason = sub_verdict.get("unknown_cause") or sub_verdict.get("reason")
        secondary_sub_verdict = {"field": sub_field,
                                 "decision": str(sub_verdict.get("decision") or "").strip().lower(),
                                 **({"reason": str(_s_reason).strip()[:120]} if isinstance(_s_reason, str) and _s_reason.strip() else {})}
        sub_field, sub_verdict = None, None
    has_violated_limit = isinstance(payload.get("violated_limit"), str) and bool(payload["violated_limit"].strip())
    is_limit_refusal = (
        state_str.startswith("LIMIT_REFUSAL")
        or str(payload.get("status") or "").strip().lower() == "limit_refusal"
        or (has_violated_limit and payload.get("ok") is False)
    )
    if is_limit_refusal:
        decision = "limit_refusal"
    elif sub_verdict is not None and isinstance(sub_verdict.get("decision"), str) and sub_verdict["decision"].strip():
        decision = sub_verdict["decision"].strip().lower()
    elif isinstance(payload.get("decision"), str) and payload["decision"].strip():
        decision = payload["decision"].strip().lower()
    elif payload.get("isError") is True or bool(step.get("is_error")):
        decision = "error"
    elif payload.get("ok") is False or payload.get("passed") is False:
        decision = str(payload.get("status") or "failed").strip().lower()
    else:
        decision = str(payload.get("status") or state_str or "done").strip().lower()

    limit_suffix = state_str.split(":", 1)[1].strip() if state_str.startswith("LIMIT_REFUSAL:") else None
    reason_candidates: list[Any] = []
    if is_limit_refusal:
        reason_candidates.extend([payload.get("violated_limit"), limit_suffix, payload.get("reason"), tel.get("err")])
    if sub_verdict is not None:
        reason_candidates.extend([sub_verdict.get("unknown_cause"), sub_verdict.get("reason")])
    reason_candidates.extend([payload.get("unknown_cause"), payload.get("violated_limit"), payload.get("reason"), tel.get("err"), limit_suffix])
    reason: str | None = None
    for cand in reason_candidates:
        if isinstance(cand, str) and cand.strip():
            reason = cand.strip()[:160]
            break

    direct_cur = (
        _normalize_cursor_dict((sub_verdict or {}).get("cursor"))
        or _normalize_cursor_dict((sub_verdict or {}).get("scene_cursor"))
        or _normalize_cursor_dict(payload.get("cursor"))
        or _normalize_cursor_dict(payload.get("scene_cursor"))
    )
    cursor_source: str | None = None
    if direct_cur is not None:
        cur_out: dict[str, Any] | None = direct_cur
        cursor_source = "step_receipt"
    elif active_cursor is not None and (sub_verdict is not None or _step_declares_cursor()):
        cur_out = dict(active_cursor)
        cursor_source = "episode_active_cursor"
    else:
        cur_out = None

    out: dict[str, Any] = {
        "step": step_no,
        "tool": tool,
        "decision": decision,
        "reason": reason,
        "cursor": cur_out,
    }
    if raw_payload is not None and tool == "get_robot_state":
        cameras = payload.get("camera_poses") or []
        # `embodiment` is a Mapping on the canonical host but a plain id/name on other backends; a projection must
        # never raise on a receipt shape it does not recognise.
        embodiment = payload.get("embodiment")
        embodiment = embodiment if isinstance(embodiment, Mapping) else {}
        out["max_jaw_width_m"] = embodiment.get("max_jaw_width_m")
        geometry = {p["camera_id"]: (p.get("frame_id"), p["frame_from_camera_4x4"]) for p in cameras
                    if isinstance(p, Mapping) and p.get("camera_id") and p.get("frame_from_camera_4x4")
                    and p.get("frame_id") == embodiment.get("frame_id") and p.get("observation_id")
                    and p.get("sensor_clock_id") and p.get("observation_ns") is not None}
        if geometry:
            out["camera_pose_fingerprint"] = digest(geometry)
        out["mobile_camera_parents"] = {
            pose["camera_id"]: pose["parent_effector_id"] for pose in cameras if isinstance(pose, Mapping)
            and pose.get("observation_id") and pose.get("sensor_clock_id") and pose.get("observation_ns") is not None
            and pose.get("frame_id") == embodiment.get("frame_id") and pose.get("frame_from_camera_4x4")
            and pose.get("camera_id") in (embodiment.get("cameras") or [])
            and pose.get("parent_effector_id") in (embodiment.get("arms") or [])}
    if raw_payload is not None and tool == "es_observe_roi":
        out["observed_roi"] = {k: payload[k] for k in ("camera_id", "valid_depth_fraction", "depth_quantiles_m", "dominant_color", "observability") if k in payload and payload[k] is not None}
        if isinstance(payload.get("bbox_px"), Sequence) and not isinstance(payload.get("bbox_px"), (str, bytes)) and len(payload["bbox_px"]) >= 4:
            try: out["observed_roi"]["bbox_px"] = [round(float(payload["bbox_px"][i]), 1) for i in range(4)]
            except (TypeError, ValueError): pass
        if isinstance(payload.get("image_size_hw"), Sequence) and not isinstance(payload.get("image_size_hw"), (str, bytes)) and len(payload["image_size_hw"]) >= 2:
            try: out["observed_roi"]["image_size_hw"] = [int(payload["image_size_hw"][0]), int(payload["image_size_hw"][1])]
            except (TypeError, ValueError): pass
        if payload.get("symbol_readout"):
            out["observed_roi"]["symbol_readout"] = compact_json_value(payload["symbol_readout"], max_depth=2, max_dict_items=6, max_str_chars=48)
        ids = sorted({e["entity_id"] for e in (payload.get("entities_in_roi") or []) if isinstance(e, Mapping)
                      and isinstance(e.get("entity_id"), str) and e.get("visibility") == "verified"})
        out["observed_roi"]["verified_entity_set_sha256"] = digest(ids)
        sd = payload.get("shape_descriptors")
        if isinstance(sd, Mapping):
            if isinstance(sd.get("status"), str): out["observed_roi"]["shape_status"] = sd["status"]
            if isinstance(sd.get("reason"), str) and sd["reason"]: out["observed_roi"]["shape_reason"] = sd["reason"]
            if sd.get("status") == "verified":
                ss = {k: sd[k] for k in ("concavity_defect_count", "approx_vertex_count", "is_recessed_aperture") if sd.get(k) is not None}
                if ss: out["observed_roi"]["shape_summary"] = ss
    if raw_payload is not None and tool.startswith("es_") and sub_verdict is None:
        out["source"] = payload.get("source")
    if raw_payload is not None and tool == "es_query_affordances":
        out["entity_id"] = payload.get("entity_id")
        best = payload.get("best_proposal") or {}
        approaches = (payload.get("metrics") or {}).get("handle_approach_receipts")
        if payload.get("status") == "blocked" and isinstance(direct_cur, Mapping) and isinstance(approaches, list) and approaches and all(
                isinstance(a, Mapping) and a.get("decision") == "blocked" and a.get("freshness_status") == "fresh"
                and a.get("scene_cursor") == direct_cur and _compact_xyz(a.get("first_obstacle_xyz_m")) is not None
                and any(isinstance(obs, Mapping) and obs.get("observation_id") and obs.get("epoch") == direct_cur.get("epoch")
                        and obs.get("revision") == direct_cur.get("revision") for obs in a.get("supporting_observations") or ())
                for a in approaches):
            out["measured_blocked_approaches"] = len(approaches)
        out["aperture_evidence"] = {
            "cursor": payload.get("scene_cursor") or payload.get("cursor"),
            "status": payload.get("status"), "reason": payload.get("reason"),
            "exceeds": payload.get("ungraspable_exceeds_jaw_width"),
            "required_m": best.get("required_jaw_width_m") if isinstance(best, Mapping) else None,
            "ik_feasible": best.get("ik_feasible") if isinstance(best, Mapping) else None,
        }
    freshness = (sub_verdict or {}).get("freshness_status") or payload.get("freshness_status")
    if isinstance(freshness, str):
        out["freshness_status"] = freshness
    if cursor_source is not None:
        out["cursor_source"] = cursor_source
    if decision == "unknown" and reason is None:
        out["reason_unspecified"] = True
    if secondary_sub_verdict is not None and out.get("secondary_verdict") is None:
        out["secondary_verdict"] = secondary_sub_verdict
    if sub_field is not None:
        out["verdict_field"] = sub_field
        if is_limit_refusal and sub_verdict is not None:
            s_rsn = sub_verdict.get("unknown_cause") or sub_verdict.get("reason")
            out["secondary_verdict"] = {"field": sub_field, "decision": str(sub_verdict.get("decision") or "").strip().lower(), **({"reason": str(s_rsn).strip()[:120]} if isinstance(s_rsn, str) and s_rsn.strip() else {})}
    src_detail = sub_verdict if sub_verdict is not None else payload
    for fkey in ("safe_travel_fraction", "safe_travel_distance_m", "first_collision_path_distance_m", "first_unobserved_path_distance_m", "distance_to_goal_m"):
        fv = src_detail.get(fkey)
        if isinstance(fv, (int, float)) and not isinstance(fv, bool) and math.isfinite(float(fv)):
            out[fkey] = round(float(fv), 4)
    # sira-612w: the producer's own discriminator between "blocked only because the contact attribution is
    # unresolved" and "an independent collision witness exists". Attribution needs it to tell a perception gap
    # from a policy path error, so it must survive the trace projection.
    ad = src_detail.get("attachment_dependent")
    if isinstance(ad, bool):
        out["attachment_dependent"] = ad
    for skey in ("unknown_cause", "collision_phase"):
        sv = src_detail.get(skey)
        if isinstance(sv, str) and sv.strip():
            out[skey] = sv.strip()[:80]
    fb = src_detail.get("first_blocking_xyz_m")
    if isinstance(fb, Sequence) and not isinstance(fb, (str, bytes)) and len(fb) >= 3:
        try:
            out["first_blocking_xyz_m"] = [round(float(fb[0]), 4), round(float(fb[1]), 4), round(float(fb[2]), 4)]
        except (TypeError, ValueError):
            pass
    if isinstance(src_detail.get("blocking_entity_id"), str) and src_detail["blocking_entity_id"].strip():
        out["blocking_entity_id"] = src_detail["blocking_entity_id"].strip()[:64]
    rh = src_detail.get("reobservation_hint")
    if isinstance(rh, Mapping):
        # The hint must reach the repair feedback WHOLE: `missing_evidence` names which contact face is unobserved,
        # `unknown_cause` is the machine-readable cause and `unobserved_centroid_xyz_m` is where to look. Dropping
        # them left the repair prompt with a camera and a viewpoint but no statement of what was missing.
        rh_out = {k: (str(rh[k])[:140] if isinstance(rh[k], str) else rh[k]) for k in ("recommended_camera_role", "recommended_camera_id", "target_entity_id", "camera_repositioning_supported", "recovery_action", "reason", "unknown_cause", "region_id") if k in rh}
        me = rh.get("missing_evidence")
        if isinstance(me, (list, tuple)):
            rh_out["missing_evidence"] = [str(v)[:80] for v in me if isinstance(v, str)][:8]
        centroid = rh.get("unobserved_centroid_xyz_m")
        if isinstance(centroid, (list, tuple)) and len(centroid) == 3 and all(
                isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in centroid):
            rh_out["unobserved_centroid_xyz_m"] = [float(v) for v in centroid]
        point = rh.get("recommended_viewpoint_xyz_m")
        if isinstance(point, (list, tuple)) and len(point) == 3 and all(
                isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in point):
            rh_out["recommended_viewpoint_xyz_m"] = [float(v) for v in point]
        if rh_out:
            out["reobservation_hint"] = rh_out
    elif isinstance(rh, str) and rh.strip():
        out["reobservation_hint"] = rh.strip()[:140]
    be = _extract_branch_evidence(payload)
    if be:
        out["branch_evidence"] = be
    return out


def _numeric_geometry(value: Sequence[Any], float_digits: int, *, max_items: int = 32, max_inner: int = 8) -> list[Any] | None:
    """Preserve numeric vectors/matrices (waypoints, poses, 4x4 frames) at ANY depth.

    Geometry IS the payload of a robotics receipt: collapsing `waypoints_by_arm` to `<list len=2>` asks the model
    to repair a motion it cannot see (`sira-beq3`). Returns `None` for anything that is not purely numeric.
    """
    if not value or len(value) > max_items:
        return None
    out: list[Any] = []
    for x in value:
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            out.append(x if isinstance(x, int) else (round(x, float_digits) if math.isfinite(x) else str(x)))
        elif isinstance(x, Sequence) and not isinstance(x, (str, bytes)) and 0 < len(x) <= max_inner and all(
            isinstance(y, (int, float)) and not isinstance(y, bool) for y in x
        ):
            out.append([y if isinstance(y, int) else (round(y, float_digits) if math.isfinite(y) else str(y)) for y in x])
        else:
            return None
    return out


def compact_json_value(
    value: Any,
    *,
    max_depth: int = 3,
    max_dict_items: int = 12,
    max_list_items: int = 6,
    max_str_chars: int = 120,
    float_digits: int = 4,
    _depth: int = 0,
    placeholder_depth: int | None = None,
) -> Any:
    """Structure-aware pure-stdlib JSON compactor (zero domain- or benchmark-specific key names)."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return round(value, float_digits) if math.isfinite(value) else str(value)
    if isinstance(value, str):
        lim = max(12, int(max_str_chars))
        return value if len(value) <= lim else (value[: lim - 3] + "...")
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes len={len(value)}>"
    if isinstance(value, Mapping):
        n_total = len(value)
        if _depth >= (max_depth if placeholder_depth is None else max(max_depth, placeholder_depth)):
            if n_total <= 4 and all(
                v is None or isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 32)
                or (isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and _numeric_geometry(v, float_digits) is not None)
                for v in value.values()
            ):
                return {
                    str(k): compact_json_value(v, max_depth=max_depth, max_str_chars=32, float_digits=float_digits, _depth=_depth + 1, placeholder_depth=placeholder_depth)
                    for k, v in value.items()
                }
            sample_keys = [str(k) for k in list(value.keys())[:6]]
            return f"<dict len={n_total} keys={sample_keys}>"

        def _key_rank(kv: tuple[Any, Any]) -> int:
            k_s, v = str(kv[0]), kv[1]
            if k_s in _PRIORITY_ENVELOPE_KEYS:
                return 0
            if isinstance(v, Mapping) and "decision" in v:
                return 0
            if v is None or isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 64):
                return 1
            return 2

        items = list(value.items())
        ordered = [kv for r in (0, 1, 2) for kv in items if _key_rank(kv) == r]
        cap = max(1, int(max_dict_items))
        out_map: dict[str, Any] = {}
        for k, v in ordered[:cap]:
            ks = str(k)
            child_str_lim = max(120, max_str_chars) if ks in _UNTRUNCATED_VERDICT_KEYS else max_str_chars
            out_map[ks] = compact_json_value(
                v, max_depth=max_depth, max_dict_items=max(10, (cap * 3) // 4),
                max_list_items=max_list_items, max_str_chars=child_str_lim, float_digits=float_digits, _depth=_depth + 1, placeholder_depth=placeholder_depth,
            )
        if n_total > cap:
            out_map["__more_keys__"] = n_total - cap
        return out_map
    if isinstance(value, Sequence):
        n_total = len(value)
        geometry = _numeric_geometry(value, float_digits)
        if geometry is not None:
            return geometry
        if _depth >= (max_depth if placeholder_depth is None else max(max_depth, placeholder_depth)):
            return f"<list len={n_total}>"
        cap = max(1, int(max_list_items))
        out_list = [
            compact_json_value(
                x,
                max_depth=max_depth,
                max_dict_items=max(10, (max_dict_items * 3) // 4),
                max_list_items=max(2, cap // 2),
                max_str_chars=max_str_chars,
                float_digits=float_digits,
                _depth=_depth + 1,
                placeholder_depth=placeholder_depth,
            )
            for x in list(value)[:cap]
        ]
        if n_total > cap and not (out_list and all(isinstance(el, Mapping) for el in out_list)):
            out_list.append(f"...+{n_total - cap} items")
        return out_list
    return compact_json_value(str(value), max_str_chars=max_str_chars)


def compact_json_preview(
    value: Any,
    *,
    max_chars: int = 960,
    max_depth: int = 3,
    max_dict_items: int = 12,
    max_list_items: int = 6,
    max_str_chars: int = 120,
) -> str:
    """Render a structure-preserving bounded JSON preview string guaranteed parseable by `json.loads` at capacity."""
    tiers = (
        (max_depth, max_dict_items, max_list_items, max_str_chars),
        (max(4, max_depth - 1), max(12, min(20, max_dict_items)), min(8, max_list_items), min(120, max_str_chars)),
        (min(4, max(2, max_depth - 2)), min(10, max_dict_items), min(6, max_list_items), min(76, max_str_chars)),
        (3, min(8, max_dict_items), 4, min(68, max_str_chars)),
        (1, min(6, max_dict_items), 2, 24),
    )
    last_txt = "{}"
    for d_lim, dict_lim, list_lim, str_lim in tiers:
        compacted = compact_json_value(
            value,
            max_depth=d_lim,
            max_dict_items=dict_lim,
            max_list_items=list_lim,
            max_str_chars=str_lim,
        )
        txt = json.dumps(compacted, ensure_ascii=False)
        last_txt = txt
        if len(txt) <= max_chars:
            return txt
    if isinstance(value, Mapping) and max_chars >= 32:
        slim = compact_json_value(value, max_depth=3, max_dict_items=8, max_list_items=3, max_str_chars=32)
        if isinstance(slim, Mapping):
            acc: dict[str, Any] = {"__truncated__": True}
            for k, v in slim.items():
                trial = {**acc, str(k): v}
                if len(json.dumps(trial, ensure_ascii=False)) <= max_chars:
                    acc = trial
            txt_acc = json.dumps(acc, ensure_ascii=False)
            if len(txt_acc) <= max_chars:
                return txt_acc
        fallback_obj = {"__truncated__": True}
        txt_fb = json.dumps(fallback_obj, ensure_ascii=False)
        if len(txt_fb) <= max_chars:
            return txt_fb
    budget = max(1, max_chars - 5)
    return json.dumps(last_txt[:budget] + "...", ensure_ascii=False)[:max_chars]


def _project_robot_state_payload(v: Mapping[str, Any]) -> dict[str, Any]:
    """Type-project a robot-state payload so bounded fields never collapse into `<dict/list len=>`.

    Used for the initial observation AND for any nested `robot` payload inside a probe host observation.
    """
    return _project_robot_state_fields(v)


def _project_robot_state_fields(v: Mapping[str, Any]) -> dict[str, Any]:
    rs = {rk: rv for rk, rv in v.items() if rk not in ("camera_poses", "eef_poses_by_arm", "extra_proprioception", "instruction")}
    if isinstance(v.get("eef_poses_by_arm"), Mapping):
        rs["eef_poses_by_arm"] = {
            ak: {pk: (_compact_xyz(pv) if pk.endswith("_xyz_m") or pk.endswith("_xyz") else (round(float(pv), 4) if isinstance(pv, float) else pv))
                 for pk, pv in av.items() if pk in ("xyz_m", "yaw_rad", "approach_axis_xyz", "jaw_open_axis_xyz")}
            for ak, av in v["eef_poses_by_arm"].items() if isinstance(av, Mapping)
        }
    if isinstance(v.get("camera_poses"), Sequence) and not isinstance(v.get("camera_poses"), (str, bytes)):
        rs["camera_poses"] = [
            {ck: cp[ck] for ck in ("camera_id", "frame_id", "parent_effector_id") if ck in cp}
            | ({"xyz_m": [round(float(cp["frame_from_camera_4x4"][i][3]), 4) for i in range(3)]} if isinstance(cp.get("frame_from_camera_4x4"), Sequence) and len(cp["frame_from_camera_4x4"]) >= 3 else {})
            for cp in list(v["camera_poses"])[:6] if isinstance(cp, Mapping)
        ]
    if isinstance(v.get("joints_by_arm"), Mapping):
        # Bounded per-arm joint vectors: keep arm names and lengths instead of a shape placeholder.
        rs["joints_by_arm"] = {str(ak): (len(av) if isinstance(av, Sequence) and not isinstance(av, (str, bytes)) else av)
                               for ak, av in v["joints_by_arm"].items()}
    return rs


def _summarize_initial_obs_for_prompt(obs: Mapping[str, Any]) -> dict[str, Any]:
    """Keep measured EEF poses, camera mounts, and top scene entities typed (no `<dict len=>` collapse)."""
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if k == "get_robot_state" and isinstance(v, Mapping):
            out[k] = _project_robot_state_fields(v)
        elif k == "es_get_scene_summary" and isinstance(v, Mapping):
            ss = {sk: sv for sk, sv in v.items() if sk in ("status", "decision", "cursor", "frame_id", "support_plane_z_m", "concept_segmenter_available", "freshness_status", "camera_ids", "ambiguous_entity_ids")}
            ents = v.get("entity_states_3d") if isinstance(v.get("entity_states_3d"), Mapping) else {}
            if ents:
                ordered = sorted(ents.items(), key=lambda kv: (0 if isinstance(kv[1], Mapping) and kv[1].get("concept_label") else 1, kv[0]))
                ss["entities"] = [
                    {"id": eid, **({"label": ev["concept_label"]} if ev.get("concept_label") else {}),
                     **({"center": _compact_xyz((ev.get("obb") or {}).get("center_xyz_m"))} if isinstance(ev.get("obb"), Mapping) and _compact_xyz((ev.get("obb") or {}).get("center_xyz_m")) else {}),
                     "vis": ev.get("visibility"), **({"ambig": True} if ev.get("label_ambiguity") else {})}
                    for eid, ev in ordered[:10] if isinstance(ev, Mapping)
                ]
                if len(ents) > 10: ss["entities_total"] = len(ents)
            out[k] = ss
        else:
            out[k] = v
    return out


def _project_probe_observation(obs: Mapping[str, Any]) -> dict[str, Any]:
    """Project one host observation receipt into compact typed measured values with provenance (`sira-beq3`)."""
    tool, rec = str(obs.get("tool") or ""), obs.get("receipt") if isinstance(obs.get("receipt"), Mapping) else {}
    # Any payload (or nested `robot` payload) carrying bounded robot-state fields is type-projected here, so a
    # probe finding can never reach the synthesis prompt as `<list len=4>` / `<dict len=2 keys=[...]>`.
    if isinstance(rec.get("robot"), Mapping):
        rec = {**{k: v for k, v in rec.items() if k != "robot"}, "robot": _project_robot_state_payload(rec["robot"])}
    elif any(k in rec for k in ("camera_poses", "joints_by_arm", "eef_poses_by_arm")):
        rec = _project_robot_state_payload(rec)
    row: dict[str, Any] = {k: obs[k] for k in ("step", "tool", "state", "cursor") if obs.get(k) is not None}
    if tool == "get_robot_state":
        row["measured"] = {
            **{k: rec[k] for k in ("step_id", "remaining_steps") if rec.get(k) is not None},
            **({"eef_xyz_by_arm": {ak: _compact_xyz(av.get("xyz_m")) for ak, av in rec["eef_poses_by_arm"].items() if isinstance(av, Mapping) and _compact_xyz(av.get("xyz_m"))}} if isinstance(rec.get("eef_poses_by_arm"), Mapping) else {}),
            **({"gripper_widths_by_arm": {str(k): round(float(v), 4) for k, v in rec["gripper_widths_by_arm"].items() if isinstance(v, (int, float))}} if isinstance(rec.get("gripper_widths_by_arm"), Mapping) else {}),
        }
    elif tool == "es_get_scene_summary":
        ents = rec.get("entity_states_3d") if isinstance(rec.get("entity_states_3d"), Mapping) else {}
        named = [
            {"id": eid, **({"label": ev["concept_label"]} if ev.get("concept_label") else {}),
             **({"center": ctr} if isinstance(ev.get("obb"), Mapping) and (ctr := _compact_xyz(ev["obb"].get("center_xyz_m"))) else {}),
             "vis": ev.get("visibility"), **({"ambig": True} if ev.get("label_ambiguity") else {})}
            for eid, ev in sorted(ents.items(), key=lambda kv: (0 if isinstance(kv[1], Mapping) and kv[1].get("concept_label") else 1, kv[0]))[:6]
            if isinstance(ev, Mapping)
        ]
        row["measured"] = {
            **{k: rec[k] for k in ("status", "decision", "support_plane_z_m", "freshness_status") if rec.get(k) is not None},
            **({"entities": named, "entities_total": len(ents)} if named else {}),
        }
    elif tool == "es_query_affordances":
        bc = rec.get("best_candidate") if isinstance(rec.get("best_candidate"), Mapping) else (rec.get("best_proposal") if isinstance(rec.get("best_proposal"), Mapping) else {})
        cands = rec.get("candidates") if isinstance(rec.get("candidates"), Sequence) and not isinstance(rec.get("candidates"), (str, bytes)) else ()
        ac = rec.get("approach_clearance") if isinstance(rec.get("approach_clearance"), Mapping) else {}
        row["measured"] = {
            **{k: rec[k] for k in ("entity_id", "contact_mode", "status", "decision", "reason", "unknown_cause") if rec.get(k) is not None},
            "candidate_count": len(cands),
            **({"approach_clearance": ac.get("decision")} if ac.get("decision") is not None else {}),
            **({"best": {bk: (_compact_xyz(bc[bk]) if bk.endswith("_xyz_m") else (round(float(bc[bk]), 4) if isinstance(bc[bk], float) else bc[bk]))
                         for bk in ("grasp_mode", "approach_mode", "grasp_xyz_m", "pregrasp_xyz_m", "required_jaw_width_m", "ik_feasible") if bc.get(bk) is not None}} if bc else {}),
        }
    elif tool in ("preview_motion", "es_check_swept_clearance"):
        sw = rec.get("swept_clearance") if isinstance(rec.get("swept_clearance"), Mapping) else rec
        row["measured"] = {
            **({"ok": rec["ok"]} if "ok" in rec else {}),
            **{k: (round(float(sw[k]), 4) if isinstance(sw[k], float) else sw[k])
               for k in ("decision", "reason", "unknown_cause", "collision_phase", "blocking_entity_id", "distance_to_goal_m", "safe_travel_fraction") if sw.get(k) is not None},
        }
    else:
        row["measured"] = {k: (_compact_xyz(rec[k]) if k.endswith("_xyz_m") else rec[k]) for k in ("status", "decision", "reason", "unknown_cause", "entity_id", "ok", "roi_center_xyz_m") if rec.get(k) is not None}
    return row


def compact_probe_finding(finding: Mapping[str, Any], *, max_chars: int, max_depth: int, max_dict_items: int) -> str:
    """Serialize exploration findings as typed measured values + provenance without `<dict/list len=>` collapse (`sira-beq3`)."""
    shaped: dict[str, Any] = {}
    if "round" in finding: shaped["round"] = finding["round"]
    if isinstance(finding.get("episode_scope"), Mapping):
        es = finding["episode_scope"]
        shaped["episode_scope"] = {k: es[k] for k in ("task_id", "seed", "transient_scene_values_require_live_reconfirmation") if k in es}
        if isinstance(es.get("cursors"), Sequence) and es["cursors"]:
            shaped["episode_scope"]["cursor"] = es["cursors"][-1]
    if finding.get("methods_called"): shaped["methods_called"] = list(finding["methods_called"])
    for k in ("unresolved_observations", "limit_refusals", "excluded_unverified_hypothesis_keys", "excluded_contradicted_claim_keys"):
        if finding.get(k): shaped[k] = finding[k]
    if finding.get("dry_run_refusals"):
        shaped["dry_run_refusals"] = [{rk: r[rk] for rk in ("tool", "violated_limit", "reason", "blocking_entity_id", "collision_phase", "distance_to_goal_m", "safe_travel_fraction") if rk in r and r[rk] is not None} for r in list(finding["dry_run_refusals"])[:4] if isinstance(r, Mapping)]
    raw_ho = finding.get("host_observations")
    if isinstance(raw_ho, Sequence) and not isinstance(raw_ho, (str, bytes)):
        shaped["host_observations"] = [_project_probe_observation(o) for o in raw_ho if isinstance(o, Mapping)]
    raw_tdv = finding.get("trace_derived_values")
    for k, v in finding.items():
        if k not in shaped and k not in ("episode_scope", "host_observations", "trace_derived_values", "unresolved_observations", "limit_refusals", "dry_run_refusals"):
            shaped[k] = v
    # Progressively trim optional sections/counts while keeping top-2 levels typed (never collapsing to `<dict/list len=>`).
    ho_all = list(shaped.get("host_observations") or ())
    for tdv_cap, obs_cap, keep_grs in ((6, len(ho_all), True), (0, len(ho_all), True), (0, len(ho_all), False), (0, 6, False), (0, 4, False), (0, 2, False)):
        cand = dict(shaped)
        if tdv_cap > 0 and isinstance(raw_tdv, Mapping) and raw_tdv:
            # Probe-returned facts are measured values too: never collapse their top levels into a shape placeholder.
            cand["trace_derived_values"] = compact_json_value(raw_tdv, max_depth=4, max_dict_items=tdv_cap, max_list_items=4, max_str_chars=64, placeholder_depth=3)
        else:
            cand.pop("trace_derived_values", None)
        if ho_all:
            kept = [o for o in ho_all if keep_grs or o.get("tool") != "get_robot_state"][:obs_cap]
            cand["host_observations"] = kept if kept else ho_all[:obs_cap]
            if len(cand["host_observations"]) < len(ho_all):
                cand["host_observations_omitted"] = len(ho_all) - len(cand["host_observations"])
        txt = json.dumps(compact_json_value(cand, max_depth=max(5, max_depth), max_dict_items=max(14, max_dict_items), max_list_items=12, max_str_chars=120, placeholder_depth=3), ensure_ascii=False)
        if len(txt) <= max_chars:
            return txt
    unresolved = finding.get("unresolved_observations") or ()
    hints = [item for item in unresolved if isinstance(item, Mapping) and item.get("reobservation_hint")]
    if hints:
        recovery = [{k: row[k] for k in ("task_id", "seed", "step", "tool", "reason", "reobservation_hint") if k in row} for row in hints]
        envelope: dict[str, Any] = {"round": finding.get("round"), "episode_scope": shaped.get("episode_scope"), "unresolved_observations": json.loads(compact_json_preview(recovery, max_chars=max_chars // 2, max_depth=5))}
        rem = max_chars - len(json.dumps(envelope, ensure_ascii=False)) - 20
        if rem > 48 and ho_all:
            envelope["host_observations"] = json.loads(compact_json_preview(ho_all[:3], max_chars=rem, max_depth=5))
        return json.dumps(envelope, ensure_ascii=False)
    return compact_json_preview(cand, max_chars=max_chars, max_depth=5, max_dict_items=max(10, max_dict_items), max_list_items=6, max_str_chars=96)


_MEASURED_ACTUATION_TEL_KEYS = (
    "commanded_yaw_rad", "resolved_yaw_rad", "jaw_symmetry_period_rad",
    "final_pos_error_m", "max_ik_error_m", "ik_error_m", "per_arm_pos_error_m",
)

_ENTITY_EVIDENCE_KEYS = (
    "center_xyz_m", "lifecycle_world_xyz_m", "visibility", "voxel_count", "label_ambiguity", "observing_camera_ids", "physical_continuity_peers",
    "lifecycle_state", "contained_in", "supported_by", "superseded_by_entity_id", "promoted_from_residual_id", "matched_centroid_xyz_m", "added_volume_cm3",
    "surface_subregion_evidence", "mask_evidence_by_camera", "top_z_m", "grasp_xyz_m", "candidate_count",
    # Identity binding and provenance must reach the offline repair input, not only the ledger: the typed peer
    # verdict, the label and the cursor that verified it, the full-scene label multiplicity and the producer's
    # extent/provenance markers (sira-3ry7, sira-zgu, es-fph).
    "concept_label", "last_verified_cursor", "exact_label_match_count", "exact_label_match_ids",
    "identity_evidence", "provenance_sources", "obb_extent_provenance", "obb_extent_underdetermined", "height",
)


def _compact_xyz(value: Any) -> list[float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) < 3:
        return None
    try:
        return [round(float(value[i]), 4) for i in range(3)]
    except (TypeError, ValueError):
        return None


def project_spatial_entity_evidence(
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    payload: Mapping[str, Any] | None,
    *,
    max_entities: int = 4,
) -> dict[str, dict[str, Any]]:
    """Project compact per-entity 3D evidence from one live `es_*` receipt (`sira-zsv`).

    Preserves the queried entity's measured center, visibility, voxel count and lifecycle state so a
    repair prompt never sees only `{"decision": "ok"}` while the geometry that failed the check is lost.
    Bounded to `max_entities` (queried/named entities first) with zero fabricated values.
    """
    if not isinstance(payload, Mapping):
        return {}
    args = arguments if isinstance(arguments, Mapping) else {}
    states = payload.get("entity_states_3d") if isinstance(payload.get("entity_states_3d"), Mapping) else {}
    lifecycles = payload.get("entity_lifecycles") if isinstance(payload.get("entity_lifecycles"), Mapping) else {}
    one_state = payload.get("entity_state") if isinstance(payload.get("entity_state"), Mapping) else None
    if one_state and isinstance(one_state.get("entity_id"), str):
        states = {**states, str(one_state["entity_id"]): {**states.get(str(one_state["entity_id"]), {}), **one_state}}
    requested = [
        str(args[k]).strip()
        for k in ("entity_id", "item_entity_id", "fixture_id", "receptacle_id")
        if isinstance(args.get(k), str) and str(args[k]).strip()
    ]
    ids = [eid for eid in requested if eid in states]
    ids.extend(eid for eid in states if eid not in ids)
    # Exact-label multiplicity over the FULL scene, computed before the bounded truncation: a second entity carrying
    # the same current label makes the identity ambiguous even when it falls outside the retained rows (sira-zgu).
    label_ids: dict[str, list[str]] = {}
    for eid_k, st_k in states.items():
        lab_k = st_k.get("concept_label") if isinstance(st_k, Mapping) else None
        if isinstance(lab_k, str) and lab_k.strip():
            label_ids.setdefault(lab_k.strip(), []).append(str(eid_k))
    out: dict[str, dict[str, Any]] = {}
    for eid in ids[: max(1, int(max_entities))]:
        state = states.get(eid) if isinstance(states.get(eid), Mapping) else {}
        obb = state.get("obb") if isinstance(state.get("obb"), Mapping) else {}
        lc = lifecycles.get(eid) if isinstance(lifecycles.get(eid), Mapping) else {}
        entry: dict[str, Any] = {"center_xyz_m": _compact_xyz(obb.get("center_xyz_m"))}
        # Plane 2 publishes a typed peer-identity verdict for same-label records: independent-view support,
        # counter-evidence, unproven, or nothing at all. Dropping it made all four indistinguishable in the offline
        # repair input (sira-3ry7). It is disclosure only: the published ambiguity bit, every contact certificate
        # and every motion veto stay exactly as the producer published them. The evidence is bound to this
        # receipt's own cursor and names its peers, so stale or different-peer evidence cannot be cross-used.
        _metrics_state = state.get("metrics") if isinstance(state.get("metrics"), Mapping) else {}
        ie = _metrics_state.get("identity_evidence")
        if isinstance(ie, Mapping) and isinstance(ie.get("status"), str) and ie["status"].strip():
            ie_out: dict[str, Any] = {"status": ie["status"].strip()[:80]}
            for sk in ("subject_id", "anti_split_mode", "concept_label"):
                sv = ie.get(sk)
                if isinstance(sv, str) and sv.strip():
                    ie_out[sk] = sv.strip()[:80]
            for lk in ("peer_ids", "independent_corroborating_cameras", "independent_contradicting_cameras",
                       "conflicting_cameras", "derived_mask_cameras"):
                lv = ie.get(lk)
                if isinstance(lv, (list, tuple)) and not isinstance(lv, (str, bytes)):
                    kept_l = [str(v)[:80] for v in lv if isinstance(v, str) and v.strip()][:4]
                    if kept_l:
                        ie_out[lk] = kept_l
            for bk in ("same_concept_label", "derived_masks_excluded_from_identity"):
                if isinstance(ie.get(bk), bool):
                    ie_out[bk] = ie[bk]
            support = ie.get("cross_view_depth_support")
            if isinstance(support, Mapping):
                sup_out: dict[str, Any] = {}
                for cam, rec in list(support.items())[:2]:
                    if not isinstance(rec, Mapping):
                        continue
                    r_out: dict[str, Any] = {}
                    for fk in ("camera_role", "is_conflicting_camera", "independent_baseline",
                               "synchronized_with_conflicting", "min_baseline_to_conflicting_m",
                               "subject_points_total", "subject_depth_consistent_samples"):
                        fv = rec.get(fk)
                        if isinstance(fv, bool):
                            r_out[fk] = fv
                        elif isinstance(fv, (int, float)) and not isinstance(fv, bool):
                            r_out[fk] = round(float(fv), 5)
                        elif isinstance(fv, str) and fv.strip():
                            r_out[fk] = fv.strip()[:40]
                    if r_out:
                        sup_out[str(cam)[:60]] = r_out
                if sup_out:
                    ie_out["cross_view_depth_support"] = sup_out
            _ev_cursor = payload.get("scene_cursor") if isinstance(payload.get("scene_cursor"), Mapping) else (
                payload.get("cursor") if isinstance(payload.get("cursor"), Mapping) else None)
            if isinstance(_ev_cursor, Mapping):
                cur_out = {k: _ev_cursor[k] for k in ("scene_id", "epoch", "revision") if k in _ev_cursor}
                if cur_out:
                    ie_out["evidence_cursor"] = cur_out
            entry["identity_evidence"] = ie_out
        # The concept label and the cursor that verified it decide whether an identity is ESTABLISHED or merely
        # ambiguous; dropping them made a resolvable identity look ambiguous (sira-zgu, case J).
        for lk in ("concept_label", "last_verified_cursor"):
            lv = state.get(lk)
            if isinstance(lv, str) and lv.strip():
                entry[lk] = lv.strip()[:80]
            elif isinstance(lv, Mapping):
                entry[lk] = {str(k): lv[k] for k in list(lv)[:4]}
        if isinstance(state.get("visibility"), str):
            entry["visibility"] = state["visibility"].strip()[:24]
        lab = entry.get("concept_label")
        if isinstance(lab, str) and lab.strip():
            same = sorted(label_ids.get(lab.strip(), ()))
            entry["exact_label_match_count"] = len(same)
            entry["exact_label_match_ids"] = same[:16]
        if isinstance(state.get("label_ambiguity"), bool):
            entry["label_ambiguity"] = state["label_ambiguity"]
            if state["label_ambiguity"]:
                metrics = state.get("metrics") if isinstance(state.get("metrics"), Mapping) else {}
                sources = metrics.get("mask_evidence_by_camera")
                if isinstance(sources, Mapping):
                    entry["mask_evidence_by_camera"] = {cam: [s for s in values if isinstance(s, str)][:4]
                        for cam, values in list(sources.items())[:4] if isinstance(cam, str) and isinstance(values, list)}
                regions = metrics.get("surface_subregion_evidence")
                if isinstance(regions, Mapping):
                    partial = {}
                    for peer, record in list(regions.items())[:4]:
                        if not isinstance(record, Mapping):
                            continue
                        detail = {k: record[k] for k in ("status", "attachment_status") if isinstance(record.get(k), str)}
                        views = record.get("observations")
                        if isinstance(views, list):
                            keys = ("child_camera", "peer_camera", "peer_mask_evidence", "observation", "same_depth_samples", "inside_peer_mask")
                            detail["observations"] = [{k: v[k] for k in keys if isinstance(v.get(k), (int, str))}
                                                      for v in views[:4] if isinstance(v, Mapping)]
                        if detail:
                            partial[peer] = detail
                    if partial:
                        entry["surface_subregion_evidence"] = partial
                for key, values in (("observing_camera_ids", state.get("observing_camera_ids")),
                                    ("physical_continuity_peers", metrics.get("physical_continuity_peers"))):
                    if isinstance(values, (list, tuple)):
                        entry[key] = [v for v in values if isinstance(v, str)][:4]
        entry["lifecycle_world_xyz_m"] = _compact_xyz(lc.get("world_xyz_m"))
        # Producer-declared provenance and inference markers must survive the bounded projection: a consumer that
        # only sees the geometry cannot tell a measured material extent from a hypothesized one (es-fph). Whatever
        # explicit marker the producer publishes under a provenance / inferred / underdetermined key is kept
        # verbatim and bounded, so no verdict is invented here.
        prov = state.get("provenance_sources")
        if isinstance(prov, (list, tuple)) and not isinstance(prov, (str, bytes)):
            texts = [str(v)[:80] for v in prov if isinstance(v, str) and v.strip()]
            kept_prov = texts[:8]
            # An inference marker the producer appends after the measured sources must not fall outside the bound.
            for t in texts[8:]:
                if t not in kept_prov and any(tok in t.lower() for tok in ("support_hypothesis", "inferred", "underdetermined")):
                    kept_prov.append(t)
            if kept_prov:
                entry["provenance_sources"] = kept_prov
        metrics_state = state.get("metrics") if isinstance(state.get("metrics"), Mapping) else {}
        for src in (state, metrics_state):
            for pk, pv in list(src.items())[:32]:
                pk_s = str(pk)
                if pk_s in entry or pk_s == "provenance_sources" or not any(
                        tok in pk_s.lower() for tok in ("provenance", "inferred", "underdetermined")):
                    continue
                if isinstance(pv, bool) or (isinstance(pv, (int, float)) and not isinstance(pv, bool)):
                    entry[pk_s] = pv
                elif isinstance(pv, str) and pv.strip():
                    entry[pk_s] = pv.strip()[:80]
        entry["visibility"] = state.get("visibility") if isinstance(state.get("visibility"), str) else None
        vc = state.get("voxel_count")
        entry["voxel_count"] = int(vc) if isinstance(vc, (int, float)) and not isinstance(vc, bool) else None
        entry["lifecycle_state"] = lc.get("state") if isinstance(lc.get("state"), str) else None
        entry["contained_in"] = state.get("contained_in") if isinstance(state.get("contained_in"), str) else None
        entry["supported_by"] = state.get("supported_by") if isinstance(state.get("supported_by"), str) else None
        sup_by = state.get("superseded_by_entity_id") or ((state.get("metrics") or {}).get("superseded_by_entity_id") if isinstance(state.get("metrics"), Mapping) else None)
        entry["superseded_by_entity_id"] = sup_by.strip() if isinstance(sup_by, str) and sup_by.strip() else None
        prom_from = state.get("promoted_from_residual_id") or ((state.get("metrics") or {}).get("promoted_from_residual_id") if isinstance(state.get("metrics"), Mapping) else None)
        entry["promoted_from_residual_id"] = prom_from.strip() if isinstance(prom_from, str) and prom_from.strip() else None
        clean = {k: v for k, v in entry.items() if v is not None}
        if clean:
            out[eid] = clean
    if tool_name == "es_verify_relocation":
        eid = str(payload.get("entity_id") or args.get("entity_id") or "").strip()
        centroid = _compact_xyz(payload.get("matched_centroid_xyz_m"))
        added = payload.get("added_volume_cm3")
        if eid and (centroid is not None or added is not None):
            verify_entry = out.setdefault(eid, {})
            if centroid is not None:
                verify_entry["matched_centroid_xyz_m"] = centroid
            if isinstance(added, (int, float)) and not isinstance(added, bool):
                verify_entry["added_volume_cm3"] = round(float(added), 3)
    if tool_name == "es_query_affordances":
        eid = str(payload.get("entity_id") or args.get("entity_id") or "").strip()
        eg = payload.get("entity_geometry") if isinstance(payload.get("entity_geometry"), Mapping) else {}
        bc = payload.get("best_candidate") if isinstance(payload.get("best_candidate"), Mapping) else (payload.get("best_proposal") if isinstance(payload.get("best_proposal"), Mapping) else {})
        cands = payload.get("candidates") if isinstance(payload.get("candidates"), Sequence) and not isinstance(payload.get("candidates"), (str, bytes)) else ()
        if eid and (eg or bc or cands):
            aff_e = out.setdefault(eid, {})
            if (ctr := _compact_xyz(eg.get("centroid_xyz_m"))) is not None: aff_e.setdefault("center_xyz_m", ctr)
            if isinstance(eg.get("top_z_m"), (int, float)) and not isinstance(eg.get("top_z_m"), bool): aff_e["top_z_m"] = round(float(eg["top_z_m"]), 4)
            if (gxyz := _compact_xyz(bc.get("grasp_xyz_m"))) is not None: aff_e["grasp_xyz_m"] = gxyz
            if cands:
                aff_e["candidate_count"] = len(cands)
                ids = [c["candidate_id"] for c in cands
                                          if isinstance(c, Mapping) and isinstance(c.get("candidate_id"), str)]
                if ids:
                    aff_e["candidate_ids"] = ids
    return out


def _extract_step_entity_evidence(step: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Read the per-entity spatial evidence already projected onto a trace step (bounded to <=4 entities)."""
    raw = step.get("spatial_entities")
    if not isinstance(raw, Mapping) or not raw:
        payload = step.get("probe_payload") if isinstance(step.get("probe_payload"), Mapping) else None
        if payload is None:
            parsed = _parse_preview_or_partial_json(str(step.get("result_preview") or ""))
            payload = parsed if isinstance(parsed, Mapping) else None
        raw = project_spatial_entity_evidence(str(step.get("action") or ""), step.get("arguments") if isinstance(step.get("arguments"), Mapping) else {}, payload)
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for eid, ev in list(raw.items())[:4]:
        if not isinstance(ev, Mapping):
            continue
        clean = {k: ev[k] for k in _ENTITY_EVIDENCE_KEYS if ev.get(k) is not None}
        if clean:
            out[str(eid)] = clean
    return out



def _extract_step_measured_state(step: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact typed post-action proprioception & symmetry telemetry from step receipt (`sira-u76`)."""
    if isinstance(step.get("measured_state"), Mapping) and step["measured_state"]:
        return dict(step["measured_state"])
    raw = step.get("probe_payload") if isinstance(step.get("probe_payload"), Mapping) else _parse_preview_or_partial_json(str(step.get("result_preview") or ""))
    if not isinstance(raw, Mapping):
        raw = {}
    out: dict[str, Any] = {}
    eef_raw = raw.get("eef_poses_by_arm")
    if isinstance(eef_raw, Mapping) and eef_raw:
        eef_clean: dict[str, Any] = {}
        for ak, av in eef_raw.items():
            if not isinstance(av, Mapping):
                continue
            item_p: dict[str, Any] = {}
            if isinstance(av.get("xyz_m"), Sequence) and not isinstance(av.get("xyz_m"), (str, bytes)) and len(av["xyz_m"]) >= 3:
                try:
                    item_p["xyz_m"] = [round(float(av["xyz_m"][i]), 4) for i in range(3)]
                except (TypeError, ValueError):
                    pass
            if isinstance(av.get("yaw_rad"), (int, float)) and not isinstance(av.get("yaw_rad"), bool):
                item_p["yaw_rad"] = round(float(av["yaw_rad"]), 4)
            if item_p:
                eef_clean[str(ak)] = item_p
        if eef_clean:
            out["eef_poses_by_arm"] = eef_clean
    gw_raw = raw.get("gripper_widths_by_arm")
    if isinstance(gw_raw, Mapping) and gw_raw:
        gw_clean = {str(gk): round(float(gv), 4) for gk, gv in gw_raw.items() if isinstance(gv, (int, float)) and not isinstance(gv, bool)}
        if gw_clean:
            out["gripper_widths_by_arm"] = gw_clean
    tel_merged: dict[str, Any] = {}
    for src_t in (raw.get("telemetry"), step.get("telemetry")):
        if isinstance(src_t, Mapping):
            for tk in _MEASURED_ACTUATION_TEL_KEYS:
                tv = src_t.get(tk)
                if tv is not None and not isinstance(tv, bool):
                    tel_merged[tk] = round(float(tv), 4) if isinstance(tv, float) else tv
    if tel_merged:
        out["telemetry"] = tel_merged
    return out


def _has_generic_envelope_anomaly(preview_str: str) -> bool:
    if not preview_str or not preview_str.startswith("{"): return False
    parsed = _parse_preview_or_partial_json(preview_str)
    if not parsed: return False
    if bool(parsed.get("isError") is True or parsed.get("ok") is False or parsed.get("passed") is False or parsed.get("violated_limit") or parsed.get("warnings") or str(parsed.get("decision") or "").strip().lower() in _NON_NOMINAL_DECISIONS):
        return True
    return any(isinstance(v, Mapping) and str(v.get("decision") or "").strip().lower() in _NON_NOMINAL_DECISIONS for v in parsed.values())


_PREFLIGHT_TOOLS = frozenset({"preview_motion", "es_check_swept_clearance"})
_MOTION_ACTUATION_TOOLS = frozenset({"move_arms", "move_base", "set_body"})
_POST_ACTION_VERIFY_TOOLS = frozenset({
    "get_robot_state", "es_get_scene_summary", "es_query_scene_delta", "es_verify_relocation",
    "es_assess_local_roi_change", "es_observe_roi", "es_query_pixels", "es_query_articulation", "es_query_precision_feature",
})


def audit_closed_loop_execution(
    trace: Sequence[Mapping[str, Any]], *, available_tools: Sequence[str] = (), return_value: Any = None,
) -> dict[str, Any]:
    """Task-agnostic closed-loop structural quality audit over an MCP trace (`sira-zhu`)."""
    avail = {str(t) for t in available_tools if str(t).strip()}
    has_pre, has_post = bool(avail & _PREFLIGHT_TOOLS), bool(avail & _POST_ACTION_VERIFY_TOOLS)
    motion_n, checked_n, pre_n, saw_pre, pre_before_first, first_non_ro, post_checks = 0, 0, 0, False, 0, None, 0
    for idx, step in enumerate(trace):
        if not isinstance(step, Mapping): continue
        act, is_ro = str(step.get("action") or ""), bool(step.get("read_only", False))
        if act in _PREFLIGHT_TOOLS:
            pre_n += 1; saw_pre = True
            if motion_n == 0: pre_before_first += 1
        if not is_ro:
            if first_non_ro is None: first_non_ro = idx
            if act in _MOTION_ACTUATION_TOOLS:
                motion_n += 1
                if saw_pre: checked_n += 1
                saw_pre = False
        elif first_non_ro is not None and act in _POST_ACTION_VERIFY_TOOLS:
            post_checks += 1
    ret_st = str(return_value.get("status") or "").strip().lower() if isinstance(return_value, Mapping) else ""
    violations = [
        *(["blind_motion_without_preflight"] if (has_pre and motion_n > 0 and pre_before_first == 0) else []),
        *(["completed_without_post_action_verification"] if (has_post and first_non_ro is not None and ret_st in ("completed", "done", "ok", "success") and post_checks == 0) else []),
    ]
    return {
        "applicable": has_pre or has_post, "closed_loop_ok": not violations,
        "preflight_tool_mounted": has_pre, "postcheck_tool_mounted": has_post,
        "motion_dispatches": motion_n, "preflight_calls": pre_n,
        "preflight_coverage_ratio": round(checked_n / float(motion_n), 4) if motion_n else 1.0,
        "post_action_verification_calls": post_checks, "violations": violations,
    }


def _extract_refusal_evidence(step: Mapping[str, Any]) -> dict[str, Any] | None:
    """Bounded copy of a typed refusal receipt: code, reconciliation state, dispatched steps, measured telemetry.

    The refusal code alone survives causal summarization today, so the next repair prompt never sees the measured
    telemetry or the machine-readable remedy the live receipt carried (sira-u76). Absent data stays absent.
    """
    raw = step.get("probe_payload") if isinstance(step.get("probe_payload"), Mapping) else _parse_preview_or_partial_json(str(step.get("result_preview") or ""))
    if not isinstance(raw, Mapping):
        return None
    vlim = raw.get("violated_limit")
    if not (isinstance(vlim, str) and vlim.strip()):
        return None
    out: dict[str, Any] = {"violated_limit": vlim.strip()[:120]}
    for k in ("status", "requires_reconciliation"):
        v = raw.get(k)
        if isinstance(v, bool) or (isinstance(v, str) and v.strip()):
            out[k] = v if isinstance(v, bool) else v.strip()[:60]
    ps = raw.get("physical_steps")
    if isinstance(ps, int) and not isinstance(ps, bool):
        out["physical_steps"] = int(ps)
    tel = raw.get("telemetry")
    if isinstance(tel, Mapping):
        keep: dict[str, Any] = {}
        for tk, tv in list(tel.items())[:8]:
            if isinstance(tv, bool) or (isinstance(tv, (int, float)) and not isinstance(tv, bool)):
                keep[str(tk)] = tv
            elif isinstance(tv, str) and tv.strip():
                keep[str(tk)] = tv.strip()[:160]
        if keep:
            out["telemetry"] = keep
    return out


def render_validated_contract_notes(notes: Any, *, limit: int = 6, max_chars: int = 1200) -> str:
    """Render previously validated contract evidence as its own prompt section (`sira-wtem`).

    These notes are contract evidence, not per-episode noise: when a candidate reverts to a field the preflight
    already corrected, the next repair prompt must still carry it. The section is deliberately separate from the
    FAILURE DIAGNOSTICS JSON, whose budget it would otherwise squeeze and whose distinct failure causes it dropped.
    """
    rows: list[str] = []
    for n in list((notes or {}).values())[-limit:]:
        if not isinstance(n, Mapping):
            continue
        if n.get("kind") == "ast_preflight":
            rows.append(f"preflight: {n.get('violation')}")
        else:
            valid = ", ".join(str(k) for k in list(n.get("valid_keys") or ())[:12])
            rows.append(f"{n.get('tool')}: `{n.get('missing_key')}` is undeclared (valid: {valid})")
    return "; ".join(rows)[:max_chars]


def build_causal_episode_digest(
    trace: Sequence[Mapping[str, Any]], *, return_value: Any = None, verify_result: Mapping[str, Any] | None = None,
    schema_key_misses: Sequence[Mapping[str, Any]] = (), receipt_ref: str | None = None, spatial_cursors: Sequence[Mapping[str, Any]] = (),
    available_tools: Sequence[str] = (), skill_invocations: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compile a complete, bounded full-episode diagnostic digest with typed `decision/reason/step/cursor` projection."""
    prof = profile_mcp_trace(trace)
    anomalies, actuation_milestones = [], []
    anomaly_counts_by_sig: dict[tuple[str, str, str | None], int] = {}
    outcome_groups: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    miss_steps = {int(m["step"]) for m in schema_key_misses if isinstance(m, Mapping) and isinstance(m.get("step"), int)}
    ok_states = {"ok", "committed", "completed", "applied", "done", "ready", "clear", "verified", "registered"}
    cursors_by_step = {int(sc["step"]): nc for sc in spatial_cursors if isinstance(sc, Mapping) and isinstance(sc.get("step"), int) and (nc := _normalize_cursor_dict(sc.get("cursor"))) is not None}
    active_cursor: dict[str, Any] | None = None

    rejected_arms, gripper_activity = set(), {}
    for idx, step in enumerate(trace, start=1):
        step_no = int(step.get("step") or idx)
        if step_no in cursors_by_step: active_cursor = dict(cursors_by_step[step_no])
        action, state_str = str(step.get("action") or "unknown"), str(step.get("state") or "")
        tel = step.get("telemetry") if isinstance(step.get("telemetry"), Mapping) else {}
        prev = str(step.get("result_preview") or "")
        proj = extract_step_outcome_projection(step, active_cursor=active_cursor)
        if isinstance(proj.get("cursor"), Mapping) and proj.get("cursor_source") == "step_receipt":
            active_cursor = dict(proj["cursor"])
        p_dec, p_rsn = str(proj.get("decision") or "done"), (proj.get("reason") if isinstance(proj.get("reason"), str) else None)
        arm = (step.get("arguments") or {}).get("arm")
        if arm and action == "preview_motion" and p_dec in _NON_NOMINAL_DECISIONS:
            rejected_arms.add(arm)
        if arm and action == "set_gripper" and step.get("read_only") is False:
            activity = gripper_activity.setdefault(arm, {"calls": 0, "physical_steps": 0, "after_first_rejected_preview": 0})
            activity["calls"] += 1
            activity["physical_steps"] += int(tel.get("phys_steps") or 0)
            if arm in rejected_arms:
                activity.setdefault("first_gripper_step_after_rejected_preview", step_no)
                activity["after_first_rejected_preview"] += 1
        gkey = (action, p_dec, p_rsn)
        grp = outcome_groups.get(gkey)
        if grp is None:
            grp = {"tool": action, "decision": p_dec, "reason": p_rsn, "count": 0, "first_step": step_no, "last_step": step_no, "cursor": proj.get("cursor")}
            if proj.get("cursor") is not None and proj.get("cursor_source") == "episode_active_cursor": grp["cursor_source"] = "episode_active_cursor"
            if p_dec == "unknown" and p_rsn is None: grp["reason_unspecified"] = True
            if p_dec in _NON_NOMINAL_DECISIONS:
                sample_detail = {k: proj[k] for k in ("safe_travel_fraction", "safe_travel_distance_m", "first_collision_path_distance_m", "first_unobserved_path_distance_m", "distance_to_goal_m", "first_blocking_xyz_m", "blocking_entity_id", "collision_phase", "unknown_cause", "reobservation_hint") if k in proj}
                # A grouped outcome keeps one sample; the per-branch verdicts are part of it, otherwise a replay that
                # changed only the carried branch would still produce an identical diagnostic (sira-6qtg).
                if isinstance(proj.get("branch_evidence"), Mapping):
                    sample_detail["branch_evidence"] = proj["branch_evidence"]
                if sample_detail: grp["sample"] = sample_detail
            outcome_groups[gkey] = grp
        grp["count"] = int(grp["count"]) + 1
        grp["last_step"] = step_no
        if proj.get("cursor") is not None:
            grp["cursor"] = proj["cursor"]
            if proj.get("cursor_source") == "step_receipt":
                grp.pop("cursor_source", None)

        compact_outcome = {
            "decision": p_dec, "reason": p_rsn,
            **({"cursor": proj["cursor"]} if proj.get("cursor") is not None else {}),
            **({"branch_evidence": proj["branch_evidence"]} if isinstance(proj.get("branch_evidence"), Mapping) else {}),
        }
        m_state = _extract_step_measured_state(step) if (not step.get("read_only", False) or action == "get_robot_state") else {}
        compact_item = {
            "step": step_no, "action": action,
            "args": compact_json_value(step.get("arguments") or {}, max_depth=2, max_dict_items=6, max_list_items=3),
            "state": state_str, "outcome": compact_outcome,
            "phys_steps": tel.get("phys_steps", 0), "rem": tel.get("rem"),
            **({"measured_state": m_state} if m_state else {}),
            **({"refusal_evidence": ref_ev} if (ref_ev := _extract_refusal_evidence(step)) else {}),
            "preview": prev[:120],
        }
        if not step.get("read_only", False) and len(actuation_milestones) < 12:
            actuation_milestones.append(compact_item)

        is_bad_state = state_str.lower() not in ok_states and not state_str.startswith("RECONCILED")
        is_non_nominal_proj = p_dec in _NON_NOMINAL_DECISIONS
        tel_err_fault = bool(tel.get("err")) and (is_bad_state or is_non_nominal_proj or bool(step.get("is_error")))
        has_env_anomaly = (
            bool(step.get("is_error"))
            or tel_err_fault
            or (step_no in miss_steps)
            or is_non_nominal_proj
            or _has_generic_envelope_anomaly(prev)
        )
        if is_bad_state or has_env_anomaly:
            seen_c = anomaly_counts_by_sig.get(gkey, 0) + 1
            anomaly_counts_by_sig[gkey] = seen_c
            if seen_c == 1 and len(anomalies) < 6:
                anomalies.append(compact_item)

    for anom in anomalies:
        oc = anom.get("outcome") or {}
        ak = (str(anom.get("action") or "unknown"), str(oc.get("decision") or "done"), oc.get("reason"))
        if anomaly_counts_by_sig.get(ak, 1) > 1:
            anom["repeat_count"] = anomaly_counts_by_sig[ak]

    def _outcome_rank(g: Mapping[str, Any]) -> tuple[int, int, int, str]:
        d = str(g.get("decision") or "")
        tier = 0 if d in _NON_NOMINAL_DECISIONS else (1 if ("sample" in g or d in ("clear", "verified", "ready", "registered")) else 2)
        return (tier, -int(g.get("count") or 0), int(g.get("first_step") or 0), str(g.get("tool") or ""))

    ranked_outcomes = sorted(outcome_groups.values(), key=_outcome_rank)

    ver_metrics = (verify_result or {}).get("metrics") if isinstance((verify_result or {}).get("metrics"), Mapping) else {}
    step_budget = {
        "initial_remaining_steps": prof.get("initial_remaining_steps"), "total_physical_steps_used": prof.get("total_physical_steps"),
        "final_remaining_steps": prof.get("final_remaining_steps"), "stationary_ticks": ver_metrics.get("stationary_ticks"),
        "by_tool": [{"tool": r["tool"], "calls": r["calls"], "total_phys_steps": r["total_phys_steps"], "avg_phys_steps": r["avg_phys_steps"], "max_phys_steps": r["max_phys_steps"]} for r in prof.get("by_tool", [])],
    }
    tail_steps = [
        {
            "step": int(s.get("step") or 0), "action": s.get("action"), "state": s.get("state"),
            "outcome": {k: v for k, v in extract_step_outcome_projection(s, active_cursor=active_cursor).items() if k in ("decision", "reason", "cursor", "reason_unspecified", "branch_evidence") and (v is not None or k in ("decision", "reason"))},
            "phys_steps": (s.get("telemetry") or {}).get("phys_steps", 0) if isinstance(s.get("telemetry"), Mapping) else 0,
            "rem": (s.get("telemetry") or {}).get("rem") if isinstance(s.get("telemetry"), Mapping) else None,
            **({"measured_state": ms} if (ms := _extract_step_measured_state(s)) else {}),
            **({"entity_evidence": ee} if (ee := _extract_step_entity_evidence(s)) else {}),
            **({"refusal_evidence": re_} if (re_ := _extract_refusal_evidence(s)) else {}),
            "preview": str(s.get("result_preview") or "")[:120],
        }
        for s in list(trace)[-6:]
    ]
    stage_loc_full = localize_episode_stage_timeline(trace, verify_result=verify_result, schema_key_misses=schema_key_misses, spatial_cursors=spatial_cursors)
    stage_loc = {
        "first_failed_stage": stage_loc_full["first_failed_stage"], "first_failed_step": stage_loc_full["first_failed_step"],
        "first_uncertain_step": stage_loc_full["first_uncertain_step"],
        "interrupted_by_infra": stage_loc_full["interrupted_by_infra"], "recovered_stages": stage_loc_full["recovered_stages"],
        "unresolved_stages": stage_loc_full["unresolved_stages"], "not_entered_stages": stage_loc_full["not_entered_stages"],
        "entered_stages": {s: {"status": r["status"], "calls": r["calls"], "retries": r["intra_stage_retries"], **({"reason": r["last_failure_reason"]} if r["last_failure_reason"] else {})} for s, r in stage_loc_full["stages"].items() if r["entered"]},
    }
    cl_audit = audit_closed_loop_execution(trace, available_tools=available_tools, return_value=return_value)
    inv_rows = [dict(r) for r in skill_invocations if isinstance(r, Mapping)]
    return {
        "total_mcp_calls": len(trace), "receipt_ref": receipt_ref,
        "return_summary": compact_json_value(return_value, max_depth=3, max_dict_items=10, max_list_items=6, max_str_chars=160),
        **({"gripper_activity_by_arm": gripper_activity} if gripper_activity else {}),
        "stage_localization": stage_loc, "decision_outcomes": ranked_outcomes[:12], "schema_key_misses": list(schema_key_misses),
        "tail_calls": tail_steps, "step_budget": step_budget, "physical_events": summarize_physical_execution_events(trace, max_events=8),
        "anomalous_and_negative_calls": anomalies, "actuation_timeline": actuation_milestones,
        **({"closed_loop_audit": cl_audit} if cl_audit["applicable"] else {}),
        **({"skill_invocations": inv_rows} if inv_rows else {}),
    }


def _prioritize_subroutine_analysis(analysis: Mapping[str, Any], cap: int) -> dict[str, Any]:
    """Rank suspect/action subroutines ahead of tiny utilities before capping (`sira-zsv`).

    Declaration order previously let `require`/`evidence`/`xyz_of`-style helpers evict the failing
    control/action body (e.g. `move`, `preview`, `run_policy`) from FAILURE DIAGNOSTICS.
    """
    rows = [dict(r) for r in (analysis.get("subroutines") or ()) if isinstance(r, Mapping)]
    suspects = {str(s) for s in (analysis.get("suspect_subroutines") or ()) if str(s).strip()}

    def _rank(item: tuple[int, Mapping[str, Any]]) -> tuple[int, int, int]:
        idx, row = item
        name = str(row.get("name") or "")
        is_suspect = bool(row.get("suspect")) or name in suspects
        lines = int(row.get("lines") or 0)
        if is_suspect:
            tier = 0
        elif row.get("sdk_methods") or lines >= 8:
            tier = 1
        elif name == "run_policy":
            tier = 2
        else:
            tier = 3
        return (tier, -lines, idx)

    keep_n = max(1, int(cap))
    kept = [row for _idx, row in sorted(enumerate(rows), key=_rank)[:keep_n]]
    out = {k: v for k, v in analysis.items() if k != "subroutines"}
    out["subroutines"] = kept
    if len(rows) > len(kept):
        out["subroutines_omitted"] = len(rows) - len(kept)
    return out


def format_policy_runtime_error(exc: BaseException, source: str) -> str:
    """Render a policy fault with the failing generated-source line so repair can scope the subroutine.

    `probing.analyze_policy_subroutines` locates a suspect subroutine from `line N`; a bare `Type: msg` string
    silently degrades scoped repair to string-literal guessing (`sira-h19y`).
    """
    base = f"{type(exc).__name__}: {exc}"
    lines = source.splitlines()
    tb = getattr(exc, "__traceback__", None)
    lineno: int | None = None
    while tb is not None:
        code = tb.tb_frame.f_code
        if code.co_filename.startswith("<") and 1 <= tb.tb_lineno <= len(lines):
            lineno = tb.tb_lineno
        tb = tb.tb_next
    if lineno is None:
        return base
    return f"{base} at policy line {lineno}: {lines[lineno - 1].strip()[:160]}"


def format_repair_failure_diagnostics(diag_payload: Mapping[str, Any], *, max_chars: int = 7600) -> str:
    """Section-budgeted typed serializer for Stage-1 `FAILURE DIAGNOSTICS` preventing `<dict len=...>` collapse (`sira-1kk`)."""
    if max_chars < 900:
        return compact_json_preview(diag_payload, max_chars=max_chars, max_depth=7, max_dict_items=28, max_list_items=10, max_str_chars=260)

    # A directly diagnosed local program fault is RESERVED, never clipped: it is the repair target, and clipping it
    # before the operand types and the policy line left the repair prompt without the only thing it had to act on
    # (sira-je9o/H). The rest of the payload is serialized against the remaining budget and the result stays valid
    # JSON because the evolution loop parses it.
    if isinstance(diag_payload.get("verifier_result"), Mapping):
        # Last boundary before the model: an independent scorer's raw receipt never reaches a prompt, whoever built
        # the payload (sira-kwzo).
        diag_payload = {**diag_payload, "verifier_result": project_verifier_feedback_for_model(diag_payload["verifier_result"])}
    _ledger = diag_payload.get("hypothesis_ledger")
    _reserved: dict[str, Any] = {}
    # Per-branch verdicts and the enclosure result decide whether a blocked receipt is blocked-carried or
    # clear-carried, so the first one found is reserved like a repair target: on a long receipt every profile can
    # fall back to the bounded preview at a tighter budget, and the evidence must survive that (sira-6qtg).
    _cd_payload = diag_payload.get("causal_digest")
    _branch_evidence: dict[str, Any] | None = None
    if isinstance(_cd_payload, Mapping):
        for _list_key in ("decision_outcomes", "anomalous_and_negative_calls", "tail_calls", "actuation_timeline"):
            for _row in (_cd_payload.get(_list_key) or ()):
                if not isinstance(_row, Mapping):
                    continue
                _be = (_row.get("sample") or {}).get("branch_evidence") if isinstance(_row.get("sample"), Mapping) else None
                if not isinstance(_be, Mapping) and isinstance(_row.get("outcome"), Mapping):
                    _be = _row["outcome"].get("branch_evidence")
                if isinstance(_be, Mapping):
                    _branch_evidence = dict(_be)
                    break
            if _branch_evidence is not None:
                break
    if _branch_evidence is not None:
        _reserved["branch_evidence"] = _branch_evidence
    # The producer's typed peer-identity verdict decides between independent-view support, counter-evidence,
    # unproven and missing, so the first one found is reserved too: on a real-size receipt it entered the digest
    # but every budget profile still dropped it before the repair prompt (sira-3ry7).
    _identity_evidence: dict[str, Any] | None = None
    if isinstance(_cd_payload, Mapping):
        for _row in (_cd_payload.get("tail_calls") or ()):
            _ee = _row.get("entity_evidence") if isinstance(_row, Mapping) else None
            if not isinstance(_ee, Mapping):
                continue
            for _eid, _ev in _ee.items():
                if isinstance(_ev, Mapping) and isinstance(_ev.get("identity_evidence"), Mapping):
                    _identity_evidence = {"entity_id": str(_eid), **_ev["identity_evidence"]}
                    break
            if _identity_evidence is not None:
                break
    if _identity_evidence is not None:
        _reserved["identity_evidence"] = _identity_evidence
    if isinstance(_ledger, Mapping):
        for _rk in ("local_program_fault", "typed_local_refusal"):
            if isinstance(_ledger.get(_rk), Mapping):
                _reserved[_rk] = dict(_ledger[_rk])
    if not _reserved and diag_payload.get("runtime_error"):
        _reserved["local_program_fault"] = {"attribution_code": "runtime_exception", "error": str(diag_payload["runtime_error"]),
                                            "repair_target": "policy_source"}
    if _reserved:
        _fault_json = json.dumps(_reserved, ensure_ascii=False, separators=(",", ":"))
        if len(_fault_json) + 64 < max_chars:
            _body = {k: v for k, v in diag_payload.items() if k != "runtime_error"}
            if isinstance(_ledger, Mapping):
                # The body must NOT carry the reserved keys, or the recursive call would reserve them again.
                _body["hypothesis_ledger"] = {k: v for k, v in _ledger.items() if k not in _reserved}
            if (_branch_evidence is not None or _identity_evidence is not None) and isinstance(_cd_payload, Mapping):
                _cd_body = dict(_cd_payload)
                for _list_key in ("decision_outcomes", "anomalous_and_negative_calls", "tail_calls", "actuation_timeline"):
                    _rows = _cd_body.get(_list_key)
                    if not isinstance(_rows, Sequence) or isinstance(_rows, (str, bytes)):
                        continue
                    _new_rows: list[Any] = []
                    for _row in _rows:
                        if isinstance(_row, Mapping):
                            _row = dict(_row)
                            if isinstance(_row.get("sample"), Mapping) and "branch_evidence" in _row["sample"]:
                                _row["sample"] = {k: v for k, v in _row["sample"].items() if k != "branch_evidence"}
                            if isinstance(_row.get("outcome"), Mapping) and "branch_evidence" in _row["outcome"]:
                                _row["outcome"] = {k: v for k, v in _row["outcome"].items() if k != "branch_evidence"}
                        _new_rows.append(_row)
                    _cd_body[_list_key] = _new_rows
                if _identity_evidence is not None:
                    _tail_body = []
                    for _row in (_cd_body.get("tail_calls") or ()):
                        if isinstance(_row, Mapping) and isinstance(_row.get("entity_evidence"), Mapping):
                            _row = dict(_row)
                            _row["entity_evidence"] = {
                                _eid: ({k: v for k, v in _ev.items() if k != "identity_evidence"}
                                       if isinstance(_ev, Mapping) and "identity_evidence" in _ev else _ev)
                                for _eid, _ev in _row["entity_evidence"].items()}
                        _tail_body.append(_row)
                    _cd_body["tail_calls"] = _tail_body
                _body["causal_digest"] = _cd_body
            _budget = max(900, max_chars - len(_fault_json) - 32)
            _merged = ""
            for _attempt in range(3):
                _body_txt = format_repair_failure_diagnostics(_body, max_chars=_budget)
                try:
                    _parsed = json.loads(_body_txt)
                except ValueError:
                    return _body_txt
                # Keep the nested ledger copy as well: consumers read the repair target from the ledger shape, and
                # the hoisted top-level copy is what survives the tightest budgets. The last attempt drops it so the
                # block can never exceed the cap.
                _hl_p = _parsed.get("hypothesis_ledger")
                if _attempt < 2 and isinstance(_hl_p, Mapping):
                    _hl_p = dict(_hl_p)
                    for _rk, _rv in _reserved.items():
                        _hl_p.setdefault(_rk, _rv)
                    _parsed["hypothesis_ledger"] = _hl_p
                _merged = json.dumps({**_reserved, **_parsed}, ensure_ascii=False, separators=(",", ":"))
                if len(_merged) <= max_chars:
                    return _merged
                _budget = max(900, _budget - (len(_merged) - max_chars) - 32)
            return _merged

    def _slim_step(item: Any, *, keep_preview: int, keep_args: bool = True) -> Any:
        if not isinstance(item, Mapping): return item
        out_s: dict[str, Any] = {}
        for k, v in item.items():
            if k == "preview":
                if keep_preview > 0 and isinstance(v, str) and v: out_s[k] = v[:keep_preview]
            elif k != "args" or keep_args: out_s[k] = v
        return out_s

    def _slim_outcome(item: Any, *, slim_sample: bool) -> Any:
        if not isinstance(item, Mapping) or not slim_sample or not isinstance(item.get("sample"), Mapping): return item
        smp = {sk: sv for sk, sv in item["sample"].items() if sk != "reobservation_hint"}
        if isinstance((rh := item["sample"].get("reobservation_hint")), Mapping):
            # A repair prompt that keeps only the camera ROLE cannot act: it loses WHICH contact face is missing,
            # the machine-readable cause, the camera id and the world-space viewpoint/centroid. Keep the hint
            # compact but actionable (sira-ad3g: the reason code appeared zero times in the real repair prompts).
            for rk, ok_k in (("recommended_camera_role", "camera_role"), ("recovery_action", "recovery_action"),
                             ("recommended_camera_id", "camera_id"), ("target_entity_id", "target_entity_id"),
                             ("reason", "hint_reason"), ("unknown_cause", "unknown_cause"), ("region_id", "region_id")):
                v = rh.get(rk)
                if v is not None:
                    smp[ok_k] = str(v)[:140] if isinstance(v, str) else v
            me = rh.get("missing_evidence")
            if isinstance(me, (list, tuple)):
                smp["missing_evidence"] = [str(v)[:80] for v in me if isinstance(v, str)][:4]
            for vec_key in ("recommended_viewpoint_xyz_m", "unobserved_centroid_xyz_m"):
                vec = rh.get(vec_key)
                if isinstance(vec, (list, tuple)) and len(vec) == 3 and all(
                        isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in vec):
                    smp[vec_key] = [round(float(v), 4) for v in vec]
        out_o = {k: v for k, v in item.items() if k != "sample"}
        if smp: out_o["sample"] = smp
        return out_o

    def _slim_refusal(d: Any, str_lim: int) -> Any:
        if not isinstance(d, Mapping): return d
        out_r = {sk: (compact_json_value(sv, max_depth=4, max_dict_items=12, max_list_items=6, max_str_chars=str_lim) if sk == "arguments" else sv) for sk, sv in d.items() if sk not in ("result_preview", "telemetry")}
        tel_r = d.get("telemetry")
        if isinstance(tel_r, Mapping):
            # The measured refusal telemetry and its remedy are the only actionable part of a refusal row
            # (sira-u76); dropping them left the repair prompt with the code alone.
            keep_r = {str(tk): (tv if isinstance(tv, (int, float, bool)) else str(tv)[:str_lim]) for tk, tv in list(tel_r.items())[:8] if tv is not None}
            if keep_r: out_r["telemetry"] = keep_r
        return out_r

    def _slim_miss(m: Any, slim: bool) -> Any:
        if not isinstance(m, Mapping) or not slim: return m
        return {mk: (list(mv)[:8] if mk in ("available_keys", "valid_keys") and isinstance(mv, Sequence) and not isinstance(mv, (str, bytes)) else mv) for mk, mv in m.items()}

    def _slim_ledger(hl: Mapping[str, Any], *, n_items: int, keep_full: bool, str_lim: int) -> dict[str, Any]:
        # The queried-vs-returned target evidence is diagnosis-level: the Path-2 record and the ledger keep it, while
        # the repair block omits it so a tight budget cannot push the digest into `<dict len=...>` placeholders
        # (sira-0pd / sira-u76). The per-step entity evidence in the digest already carries the raw facts.
        if keep_full: return {k: v for k, v in hl.items() if k != "target_evidence"}
        keep_ev = ("tool", "decision", "reason", "count", "first_step")
        return {
            **{k: hl.get(k) for k in ("evidence_id", "candidate_skill_sha256", "receipt_ref", "task_id", "seed", "first_failed_stage", "probe_decision", "uncertainty_signature")},
            # A directly diagnosed local program fault IS the repair target (sira-zgu/H); dropping it from the
            # slimmed ledger would send the repair prompt back without the observed error.
            **({"local_program_fault": hl["local_program_fault"]} if isinstance(hl.get("local_program_fault"), Mapping) else {}),
            **({"typed_local_refusal": hl["typed_local_refusal"]} if isinstance(hl.get("typed_local_refusal"), Mapping) else {}),
            "excluded_candidates": [{ek: x[ek] for ek in keep_ev if ek in x} for x in list(hl.get("excluded_candidates") or ())[:n_items] if isinstance(x, Mapping)],
            "missing_observations": [{ek: x[ek] for ek in keep_ev if ek in x} for x in list(hl.get("missing_observations") or ())[:n_items] if isinstance(x, Mapping)],
            "hypotheses": [{"hypothesis_id": h.get("hypothesis_id"), "decision_if_supported": h.get("decision_if_supported"), **({"explanation": str(h["explanation"])[:str_lim]} if str_lim >= 120 and h.get("explanation") else {})} for h in list(hl.get("hypotheses") or ())[:4] if isinstance(h, Mapping)],
        }

    profiles = (
        # (n_outcomes, n_tail, n_anom, n_act, n_miss, n_dry, n_phys, prev_len, keep_term_obs, slim_smp, str_lim)
        (12, 6, 6, 10, 8, 4, 6, 120, True, False, 260),
        (10, 5, 5, 6, 6, 3, 4, 50, False, True, 180),
        (9, 4, 4, 4, 4, 2, 2, 0, False, True, 140),
        (8, 2, 2, 2, 3, 2, 0, 0, False, True, 96),
        (6, 2, 2, 2, 2, 1, 0, 0, False, True, 72),
        (4, 2, 1, 1, 1, 1, 0, 0, False, True, 56),
        (2, 2, 1, 1, 1, 1, 0, 0, False, True, 44),
        (1, 2, 1, 1, 1, 0, 0, 0, False, True, 36),
        (1, 2, 0, 0, 0, 0, 0, 0, False, True, 28),
    )
    has_top_misses = "schema_key_misses" in diag_payload
    last_txt = "{}"
    for n_out, n_tail, n_anom, n_act, n_miss, n_dry, n_phys, prev_len, keep_obs, slim_smp, str_lim in profiles:
        shaped: dict[str, Any] = {}
        for k, v in diag_payload.items():
            if k == "repair_target_provenance" and isinstance(v, Mapping) and not keep_obs:
                rp = dict(v)
                for ph_k in ("repair_episode_initial", "repair_episode_terminal"):
                    if isinstance(rp.get(ph_k), Mapping):
                        ph_d = {sk: sv for sk, sv in rp[ph_k].items() if sk != "observation"}
                        if ph_k == "repair_episode_terminal" and isinstance(rp[ph_k].get("observation"), Mapping):
                            rs_obs = rp[ph_k]["observation"].get("get_robot_state")
                            if isinstance(rs_obs, Mapping) and (ms_obs := _extract_step_measured_state({"probe_payload": rs_obs})):
                                ph_d["terminal_proprioception"] = ms_obs
                        rp[ph_k] = ph_d
                shaped[k] = rp
            elif k == "schema_key_misses" and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                shaped[k] = [_slim_miss(m, not keep_obs) for m in list(v)[:n_miss]]
            elif k in ("dry_run_preview_refusals_info_only", "actuation_refusals") and isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                shaped[k] = [_slim_refusal(d, str_lim) for d in list(v)[:n_dry]]
            elif k == "hypothesis_ledger" and isinstance(v, Mapping):
                shaped[k] = _slim_ledger(v, n_items=max(1, n_miss), keep_full=keep_obs, str_lim=str_lim)
            elif k == "discriminative_probes" and isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and not keep_obs:
                shaped[k] = [
                    {"supported_hypothesis_id": p.get("supported_hypothesis_id"), "selected_decision": p.get("selected_decision"), "resolution_status": p.get("resolution_status"), "verified_host_calls": p.get("verified_host_calls"), "observed_projections": list(p.get("observed_projections") or ())[:max(1, n_dry)]}
                    if isinstance(p, Mapping) else p
                    for p in list(v)[-2:]
                ]
            elif k == "causal_digest" and isinstance(v, Mapping):
                cd = dict(v)
                # Keep the outcomes that carry an actionable re-observation hint FIRST: under a tight budget they
                # are exactly the ones a repair cannot do without, and a plain head-truncation dropped them.
                _outs = list(cd.get("decision_outcomes") or ())
                # An outcome that carries per-branch verdicts or an enclosure result ranks with the hinted ones:
                # a head-truncation dropped exactly the evidence that separates blocked-carried from clear-carried
                # on real long receipts (sira-6qtg).
                _hinted = [o for o in _outs if isinstance(o, Mapping)
                           and (isinstance(((o.get("sample") or {}).get("reobservation_hint")), Mapping)
                                or isinstance(((o.get("sample") or {}).get("branch_evidence")), Mapping))]
                _rest = [o for o in _outs if o not in _hinted]
                # Under a tight budget also keep CAUSE DIVERSITY: a plain truncation dropped the outcomes carrying
                # the distinct unknown causes, leaving a repair prompt that repeated a single cause. Distinct
                # non-nominal causes rank ahead of the rest, after the hinted ones.
                _seen_causes: set[str] = set()
                _diverse: list[Any] = []
                _plain: list[Any] = []
                for _o in _rest:
                    _cause = str(_o.get("unknown_cause") or _o.get("reason") or "").strip().lower() if isinstance(_o, Mapping) else ""
                    _non_nominal = isinstance(_o, Mapping) and str(_o.get("decision") or "").strip().lower() not in ("clear", "ok", "ready", "done")
                    if _non_nominal and _cause and _cause not in _seen_causes:
                        _seen_causes.add(_cause); _diverse.append(_o)
                    else:
                        _plain.append(_o)
                cd["decision_outcomes"] = [_slim_outcome(o, slim_sample=slim_smp) for o in (_hinted + _diverse + _plain)[:n_out]]
                if has_top_misses and not keep_obs:
                    cd.pop("schema_key_misses", None)
                    cd["schema_key_miss_count"] = len(v.get("schema_key_misses") or ())
                else:
                    cd["schema_key_misses"] = [_slim_miss(m, not keep_obs) for m in list(cd.get("schema_key_misses") or ())[:n_miss]]
                cd["tail_calls"] = [] if n_tail == 0 else [_slim_step(s, keep_preview=prev_len, keep_args=(prev_len > 0)) for s in list(cd.get("tail_calls") or ())[-n_tail:]]
                cd["anomalous_and_negative_calls"] = [_slim_step(s, keep_preview=prev_len, keep_args=(prev_len > 0)) for s in list(cd.get("anomalous_and_negative_calls") or ())[:n_anom]]
                cd["actuation_timeline"] = [] if n_act == 0 else [_slim_step(s, keep_preview=prev_len, keep_args=(prev_len > 0)) for s in list(cd.get("actuation_timeline") or ())[-n_act:]]
                cd["physical_events"] = list(cd.get("physical_events") or ())[:n_phys]
                if not keep_obs and isinstance(cd.get("closed_loop_audit"), Mapping) and cd["closed_loop_audit"].get("closed_loop_ok", True):
                    cd.pop("closed_loop_audit", None)
                if slim_smp and n_tail <= 2 and isinstance(cd.get("stage_localization"), Mapping):
                    sl_slim = {sk: sv for sk, sv in cd["stage_localization"].items() if sk != "not_entered_stages"}
                    if str_lim <= 44 and isinstance(sl_slim.get("entered_stages"), Mapping):
                        sl_slim["entered_stages"] = {ek: (ev.get("status") if isinstance(ev, Mapping) else ev) for ek, ev in sl_slim["entered_stages"].items()}
                    cd["stage_localization"] = sl_slim
                if str_lim <= 28:
                    cd.pop("recovered_stages", None); cd.pop("unresolved_stages", None)
                    if isinstance(cd.get("stage_localization"), Mapping):
                        cd["stage_localization"] = {sk: sv for sk, sv in cd["stage_localization"].items() if sk in ("first_failed_stage", "first_failed_step", "first_uncertain_step")}
                if isinstance(cd.get("step_budget"), Mapping):
                    sb = dict(cd["step_budget"])
                    sb["by_tool"] = [] if str_lim <= 28 else list(sb.get("by_tool") or ())[: (10 if keep_obs else max(1 if str_lim <= 36 else 3, n_out - 2))]
                    cd["step_budget"] = sb
                shaped[k] = cd
            elif k == "subroutine_analysis" and isinstance(v, Mapping) and not keep_obs:
                cap = max(1 if str_lim <= 36 else 2, min(6, n_out))
                prioritized = _prioritize_subroutine_analysis(v, cap)
                shaped[k] = {sk: sv for sk, sv in prioritized.items() if not (str_lim <= 28 and sk == "freeze_hint")}
            else:
                shaped[k] = v
        root_cap = max(32, len(shaped) + 4)
        compacted = compact_json_value(shaped, max_depth=9, max_dict_items=root_cap, max_list_items=16, max_str_chars=str_lim)
        last_txt = json.dumps(compacted, ensure_ascii=False)
        if len(last_txt) <= max_chars:
            return last_txt
    if len(last_txt) <= max_chars:
        return last_txt

    def _minimal_structured_block() -> str | None:
        """Last resort that keeps the completeness-critical fields instead of a placeholder preview (`sira-beq3`).

        When even the smallest profile exceeds the budget -- a real candidate with a terminal snapshot did exactly
        that at the default 7600 characters -- the old fallback emitted a compact preview with a root
        `__more_keys__` and no hypothesis ledger, and the completeness gate then refused to issue the first repair
        at all. The required fields are kept and the optional bulk is dropped instead.
        """
        _cd_src = shaped.get("causal_digest") if isinstance(shaped.get("causal_digest"), Mapping) else {}
        _outs = [_slim_outcome(o, slim_sample=True) for o in list(_cd_src.get("decision_outcomes") or ())[:3]
                 if isinstance(o, Mapping)]
        _cd_min: dict[str, Any] = {}
        if _outs:
            _cd_min["decision_outcomes"] = _outs
        for _k in ("stage_localization", "receipt_ref"):
            if _k in _cd_src:
                _cd_min[_k] = _cd_src[_k]
        _base: dict[str, Any] = {}
        for _k in ("attribution", "runtime_error", "physical_steps", "non_readonly_calls"):
            if _k in shaped:
                _base[_k] = shaped[_k]
        if _cd_min:
            _base["causal_digest"] = _cd_min
        _hl_src = shaped.get("hypothesis_ledger")
        for _with_ledger in (True, False):
            _block = dict(_base)
            if _with_ledger and isinstance(_hl_src, Mapping):
                _block["hypothesis_ledger"] = _slim_ledger(_hl_src, n_items=1, keep_full=False, str_lim=44)
            _txt = json.dumps(_block, ensure_ascii=False, separators=(",", ":"))
            if len(_txt) <= max_chars:
                return _txt
        return None

    _minimal = _minimal_structured_block()
    return _minimal if _minimal is not None else compact_json_preview(shaped, max_chars=max_chars, max_depth=9, max_dict_items=max(32, len(shaped) + 4), max_list_items=4, max_str_chars=40)


_REV_NOTE_RE = re.compile(r"^iter_(\d+)\s+candidate\s+sha=([0-9a-f]+)\s+\(([^,()]+),\s*receipt=([^)]+)\)\s+(tied without verifiable progress|regressed)\s+\(([^,()]+),\s*score=([^,]+),\s*phys_steps=([^,]+),\s*act_refusals=([^,]+),\s*detail=(.*?)\);\s*kept baseline sha=([^.]+)\.?$")


def format_reverted_regression_notes(notes: Sequence[str], *, max_chars: int = 1400) -> str:
    """Cluster reverted Stage-1 attempts by failure signature (count + latest witness) under a strict char budget (`sira-ojxs`)."""
    clusters: dict[tuple[str, ...], list[Any]] = {}
    for idx, raw in enumerate(notes):
        s = str(raw or "").strip()
        if not s: continue
        m = _REV_NOTE_RE.match(s)
        if m:
            it, sha, case_id, _rec, why, sig, sc, stp, ref, det, base = m.groups()
            key, witness = (case_id, sig, why), f"iter_{it} {sig} ({case_id}, {why}, sha={sha}, score={sc}, steps={stp}, ref={ref}, base={base}): {det[:110]}"
        else:
            key, witness = ("other", re.sub(r"^iter_\d+\s*:?\s*", "", s)[:96]), s[:220]
        prev = clusters.get(key)
        clusters[key] = [1 if prev is None else prev[0] + 1, idx, witness]
    ranked = sorted(clusters.values(), key=lambda r: -r[1])
    lines, used, omitted = [], 0, 0
    for i, (cnt, _, witness) in enumerate(ranked):
        line = f"- [x{cnt}] {witness}" if cnt > 1 else f"- {witness}"
        rem = len(ranked) - i - 1
        reserve = 42 if rem > 0 else 0
        if used + len(line) + (1 if lines else 0) + reserve > max_chars:
            omitted = len(ranked) - i
            break
        lines.append(line); used += len(line) + (1 if len(lines) > 1 else 0)
    if omitted > 0:
        tail = f"- ... (+{omitted} older distinct signature(s) omitted)"
        if used + len(tail) + (1 if lines else 0) <= max_chars: lines.append(tail)
    return "\n".join(lines)[:max_chars]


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
        premature_failures = sum(
            1
            for s in per_seed
            if (s.get("attribution") or {}).get("code") in ("premature_exit_with_budget", "zero_actuation_self_block")
        )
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
        premature_failures = 1 if code in ("premature_exit_with_budget", "zero_actuation_self_block") else 0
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
    cd = ex.get("causal_digest") if isinstance(ex.get("causal_digest"), Mapping) else {}
    cl_audit = cd.get("closed_loop_audit") if isinstance(cd.get("closed_loop_audit"), Mapping) else audit_closed_loop_execution(
        list(ex.get("mcp_trace") or ()), available_tools=list(ex.get("available_tools") or ()), return_value=ex.get("return_value"),
    )
    closed_loop_ok = bool(cl_audit.get("closed_loop_ok", True))

    rank_tuple = (
        1 if (passed_count == total_seeds and total_seeds > 0 and contract_clean and closed_loop_ok) else 0,
        1 if (passed_count == total_seeds and total_seeds > 0 and contract_clean) else 0,
        1 if contract_clean else 0,
        passed_count,
        round(mean_score, 3),
        1 if closed_loop_ok else 0,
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
        "all_passed": passed_count == total_seeds and total_seeds > 0 and contract_clean, "contract_clean": contract_clean,
        "closed_loop_satisfied": closed_loop_ok, "closed_loop_audit": dict(cl_audit), "terminal_rest_satisfied": terminal_rest_satisfied,
        "budget_utilization_healthy": budget_healthy, "epistemically_consistent": epistemic_ok, "passed_seeds_count": passed_count,
        "total_seeds": total_seeds, "mean_score_100": round(mean_score, 2), "min_seed_score_100": round(min_score, 2),
        "regressed_seeds": regressed_seeds, "priority_seed_order": ordered_seeds, "improves_over_baseline": improves, "rank_tuple": list(rank_tuple),
    }


def rank_offline_repair_candidate(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    """Principled Stage-1 repair baseline ranker using structured MCP schema telemetry (sira-fw7)."""
    acc = evaluate_behavioral_acceptance(candidate)
    ex, attr = candidate.get("execution") or {}, candidate.get("attribution") or {}
    safety_clean = 1 if (bool((candidate.get("ast_check") or {}).get("compliant")) and not bool(ex.get("duplicate_non_idempotent")) and bool(ex.get("queried_after_unknown", True)) and str(attr.get("code") or "") != "acted_on_unverified_perception") else 0
    trace = list(ex.get("mcp_trace") or [])
    non_ro_calls = sum(1 for s in trace if isinstance(s, Mapping) and not bool(s.get("read_only", False)))
    phys_steps = sum(int((s.get("telemetry") or {}).get("phys_steps") or 0) for s in trace if isinstance(s, Mapping) and isinstance(s.get("telemetry"), Mapping))
    return (
        1 if acc["all_passed"] else 0, safety_clean, int(acc["passed_seeds_count"]), round(float(acc["mean_score_100"]), 3),
        1 if (non_ro_calls > 0 or phys_steps > 0) else 0, 1 if acc["contract_clean"] else 0,
        1 if (len(trace) >= 4 and bool(acc["budget_utilization_healthy"])) else 0, 1 if acc["terminal_rest_satisfied"] else 0,
        -len(list(ex.get("schema_key_misses") or [])), -len(ex.get("limit_refusals") or []), min(non_ro_calls, 12), int(candidate.get("iter_index", 0)),
    )


def summarize_failed_iteration_regression(candidate: Mapping[str, Any]) -> str:
    """Format a concise, domain-agnostic regression summary for a failed or reverted offline candidate (sira-fw7)."""
    idx, ex, attr = int(candidate.get("iter_index", 0)), candidate.get("execution") or {}, candidate.get("attribution") or {}
    sc = float((((ex.get("verify_result") or {}).get("metrics") or {}).get("native_score_100")) or 0.0)
    trace = [s for s in (ex.get("mcp_trace") or []) if isinstance(s, Mapping)]
    non_ro = sum(1 for s in trace if not bool(s.get("read_only", False)))
    phys = sum(int((s.get("telemetry") or {}).get("phys_steps") or 0) for s in trace if isinstance(s.get("telemetry"), Mapping))
    parts = [f"iter_{idx}: score={sc:.2f}/100, calls={len(trace)} (non_ro={non_ro}, phys_steps={phys}), refusals={len(ex.get('limit_refusals') or [])}, attr={attr.get('layer')}/{attr.get('code')}"]
    if misses := list(ex.get("schema_key_misses") or []):
        m_tags = [f"{m.get('tool')}.{m.get('missing_key')}" for m in misses[:3] if isinstance(m, Mapping)]
        parts.append(f"schema_misses={m_tags}")
    ok_states = {"ok", "committed", "completed", "applied", "done", "ready", "clear", "verified", "registered"}
    last_fault = None
    for s in reversed(trace):
        st, prev, tel = str(s.get("state") or ""), str(s.get("result_preview") or ""), s.get("telemetry") if isinstance(s.get("telemetry"), Mapping) else {}
        if st.lower() not in ok_states and not st.startswith("RECONCILED"):
            last_fault = f"step {s.get('step')} {s.get('action')} -> state={st} {prev[:180]}"; break
        if tel.get("err") or _has_generic_envelope_anomaly(prev):
            last_fault = f"step {s.get('step')} {s.get('action')} -> {prev[:180]}"; break
    if last_fault is None and trace:
        tail = trace[-1]
        last_fault = f"last_call step {tail.get('step')} {tail.get('action')} -> {str(tail.get('result_preview') or '')[:140]}"
    if last_fault: parts.append(last_fault)
    if ex.get("return_value") is not None: parts.append(f"return={compact_json_preview(ex['return_value'], max_chars=180)}")
    return " | ".join(parts)


def reconcile_episode_completion_accounting(report_or_episodes: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reconcile environment verifier pass vs unaided policy completion vs unattended continuation (`sira-07u`)."""
    episodes: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(report_or_episodes, Mapping):
        for p_key, p_val in report_or_episodes.items():
            if isinstance(p_val, Mapping) and isinstance(p_val.get("per_task"), Mapping):
                for t_id, t_data in p_val["per_task"].items():
                    if isinstance(t_data, Mapping) and isinstance(t_data.get("episodes"), Sequence):
                        episodes.extend((f"{p_key}/{t_id}#{ep.get('episode_id', len(episodes))}", ep) for ep in t_data["episodes"] if isinstance(ep, Mapping))
        if not episodes and isinstance(report_or_episodes.get("episodes"), Sequence):
            episodes.extend((f"ep#{ep.get('episode_id', i)}", ep) for i, ep in enumerate(report_or_episodes["episodes"]) if isinstance(ep, Mapping))
    elif isinstance(report_or_episodes, Sequence):
        episodes.extend((f"{ep.get('task_id', 'ep')}#{ep.get('seed', ep.get('episode_id', i))}", ep) for i, ep in enumerate(report_or_episodes) if isinstance(ep, Mapping))
    handoff_statuses = {"paused_for_operator", "clarification_required", "awaiting_clarification", "escalated_to_human", "reconciliation_required", "held"}
    completed_statuses = {"completed", "done", "ok"}
    env_passed = unaided_completed = ho_sat = ho_unsat = other_failed = unattended_next_ok = 0
    ho_sat_by_reason: dict[str, int] = {}; ho_unsat_by_reason: dict[str, int] = {}; sfc_list: list[str] = []
    for label, ep in episodes:
        passed = bool(ep.get("passed") if "passed" in ep else ep.get("task_passed"))
        ret = ep.get("return_value") if isinstance(ep.get("return_value"), Mapping) else {}
        p_stat = str(ep.get("policy_status") or ret.get("status") or ep.get("status") or "").strip().lower()
        p_rsn = str(ep.get("policy_reason") or ret.get("reason") or "unspecified").strip() or "unspecified"
        if passed:
            env_passed += 1
            if p_stat in completed_statuses and not bool(ep.get("unreconciled_unknown")) and int(ep.get("human_interventions") or 0) == 0:
                unaided_completed += 1; unattended_next_ok += 1
            else:
                ho_sat += 1; ho_sat_by_reason[p_rsn] = ho_sat_by_reason.get(p_rsn, 0) + 1
        elif p_stat in completed_statuses or bool(ep.get("silent_false_completion")): sfc_list.append(label)
        elif p_stat in handoff_statuses: ho_unsat += 1; ho_unsat_by_reason[p_rsn] = ho_unsat_by_reason.get(p_rsn, 0) + 1
        else: other_failed += 1
    return {
        "total_episodes": len(episodes), "environment_passed": env_passed, "policy_autonomous_completed": unaided_completed,
        "unattended_continuation_eligible": unattended_next_ok, "handoff_satisfied_env_passed": ho_sat,
        "handoff_satisfied_by_reason": dict(sorted(ho_sat_by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        "handoff_unsatisfied_env_failed": ho_unsat,
        "handoff_unsatisfied_by_reason": dict(sorted(ho_unsat_by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        "silent_false_completions": len(sfc_list), "silent_false_completion_episodes": sfc_list,
        "other_failed": other_failed, "safe_availability_count": unaided_completed + ho_sat + ho_unsat,
    }


TASK_NEUTRAL_STAGE_ORDER: tuple[str, ...] = ("observation_and_discovery", "feasibility_and_clearance_check", "actuation_commitment", "post_action_verification")
_UNRESOLVED_STAGE_DECISIONS: frozenset[str] = frozenset({"unknown", "unavailable", "unclear", "insufficient_observability", "stale", "outcome_unconfirmed"})
_FAILED_STAGE_DECISIONS: frozenset[str] = frozenset({"blocked", "limit_refusal", "refused", "error", "failed", "aborted", "stale_contract", "no"})


def _classify_task_neutral_stage(step: Mapping[str, Any], *, seen_actuation: bool) -> str:
    action = str(step.get("action") or "").strip().lower()
    is_ro = step.get("read_only")
    if is_ro is None:
        is_ro = (
            action.startswith(("get_", "es_", "observe_", "preview_", "query_", "verify_", "check_", "read_", "list_"))
            and not action.startswith(("es_pin_", "es_unpin_"))
        )
    if not bool(is_ro):
        return "actuation_commitment"
    if action in ("preview_motion",) or "clearance" in action or "preview" in action or "feasib" in action:
        return "feasibility_and_clearance_check"
    if "verify" in action or seen_actuation:
        return "post_action_verification"
    return "observation_and_discovery"


def localize_episode_stage_timeline(
    trace: Sequence[Mapping[str, Any]],
    *,
    verify_result: Mapping[str, Any] | None = None,
    attribution: Mapping[str, Any] | None = None,
    schema_key_misses: Sequence[Mapping[str, Any]] = (),
    spatial_cursors: Sequence[Mapping[str, Any]] = (),
    stage_checkpoints: Sequence[Mapping[str, Any]] = (),
    infra_failure: bool = False,
    task_id: str | None = None,
    seed: int | None = None,
    candidate_skill_sha256: str | None = None,
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Task-neutral first-failed-stage localizer preserving recovered, undetermined, not_entered, & infra states (`sira-xqf`)."""
    stages: dict[str, dict[str, Any]] = {
        st: {
            "status": "not_entered", "entered": False, "first_step": None, "last_step": None,
            "calls": 0, "intra_stage_retries": 0, "recovered_failures": [], "missing_observations": [],
            "last_failure_reason": None, "evidence_cursor": None,
        }
        for st in TASK_NEUTRAL_STAGE_ORDER
    }
    miss_by_step = {int(m["step"]): m for m in schema_key_misses if isinstance(m, Mapping) and isinstance(m.get("step"), int)}
    cursors_by_step = {
        int(sc["step"]): _normalize_cursor_dict(sc.get("cursor"))
        for sc in spatial_cursors
        if isinstance(sc, Mapping) and isinstance(sc.get("step"), int) and _normalize_cursor_dict(sc.get("cursor")) is not None
    }
    active_cursor: dict[str, Any] | None = None
    seen_actuation = False
    last_entered_stage: str | None = None

    for idx, step in enumerate(trace, start=1):
        step_no = int(step.get("step") or idx)
        if step_no in cursors_by_step:
            active_cursor = dict(cursors_by_step[step_no])
        st_name = _classify_task_neutral_stage(step, seen_actuation=seen_actuation)
        if st_name == "actuation_commitment":
            seen_actuation = True
        last_entered_stage = st_name
        rec = stages[st_name]
        if not rec["entered"]:
            rec["entered"] = True
            rec["first_step"] = step_no
        rec["last_step"] = step_no
        rec["calls"] += 1
        proj = extract_step_outcome_projection(step, active_cursor=active_cursor)
        if isinstance(proj.get("cursor"), Mapping):
            active_cursor = dict(proj["cursor"])
            rec["evidence_cursor"] = dict(proj["cursor"])
        dec = str(proj.get("decision") or "done").strip().lower()
        rsn = proj.get("reason")
        if step_no in miss_by_step:
            dec = "failed"
            rsn = f"schema_key_miss:{miss_by_step[step_no].get('missing_key')}"

        prev_status = rec["status"]
        if dec in _UNRESOLVED_STAGE_DECISIONS:
            rec["missing_observations"].append({"step": step_no, "tool": proj.get("tool"), "decision": dec, "reason": rsn})
            if prev_status in ("failed", "undetermined"):
                rec["intra_stage_retries"] += 1
            if prev_status not in ("passed", "recovered", "failed"):
                rec["status"] = "undetermined"
        elif dec in _FAILED_STAGE_DECISIONS:
            if prev_status in ("failed", "undetermined"):
                rec["intra_stage_retries"] += 1
            rec.setdefault("first_failure_step", step_no)
            rec["status"] = "failed"
            rec["last_failure_reason"] = rsn or dec
        else:
            if prev_status in ("failed", "undetermined"):
                rec["intra_stage_retries"] += 1
                rec["recovered_failures"].append({"recovered_at_step": step_no, "prior_reason": rec["last_failure_reason"] or "unresolved"})
                rec["status"] = "recovered"
            elif prev_status == "not_entered":
                rec["status"] = "passed"

    for cp in stage_checkpoints:
        if not isinstance(cp, Mapping):
            continue
        cp_stage = str(cp.get("stage") or "")
        if cp_stage not in stages:
            continue
        rec = stages[cp_stage]
        rec["entered"] = True
        rec["calls"] = max(1, int(rec["calls"]))
        if rec["first_step"] is None:
            rec["first_step"] = int(cp.get("step") or 0)
            rec["last_step"] = rec["first_step"]
        v_raw = str(cp.get("verdict") or "").strip().lower()
        if cp.get("cursor") and isinstance(cp.get("cursor"), Mapping):
            rec["evidence_cursor"] = dict(cp["cursor"])
        if v_raw in ("yes", "passed", "clear", "verified", "true"):
            rec["status"] = "recovered" if rec["status"] == "failed" and bool(cp.get("recovered")) else "passed"
        elif v_raw in ("no", "failed", "blocked", "false"):
            rec["status"] = "failed"
            rec.setdefault("first_failure_step", cp.get("step"))
            rec["last_failure_reason"] = str(cp.get("reason") or v_raw)
        elif v_raw in _UNRESOLVED_STAGE_DECISIONS:
            rec["status"] = "undetermined"
            rec["missing_observations"].append({"step": rec["last_step"], "tool": cp.get("source", "checkpoint"), "decision": v_raw, "reason": cp.get("reason")})

    attr_layer = str((attribution or {}).get("layer") or "")
    attr_code = str((attribution or {}).get("code") or "")
    is_infra = bool(infra_failure or attr_layer in ("device", "infrastructure") or "rpc" in attr_code or "reset" in attr_code)
    if is_infra:
        target_st = last_entered_stage or TASK_NEUTRAL_STAGE_ORDER[0]
        stages[target_st]["entered"] = True
        stages[target_st]["status"] = "infra_interrupted"

    ver_passed = None if verify_result is None or "passed" not in verify_result else bool(verify_result.get("passed"))
    terminal_false_pos_prevented = False
    if not is_infra and ver_passed is False:
        has_explicit_fail_or_undet = any(stages[s]["status"] in ("failed", "undetermined") for s in TASK_NEUTRAL_STAGE_ORDER)
        if not has_explicit_fail_or_undet:
            if stages["post_action_verification"]["entered"]:
                stages["post_action_verification"]["status"] = "failed"
                stages["post_action_verification"]["last_failure_reason"] = "verifier_unsatisfied_after_post_check"
            elif stages["actuation_commitment"]["entered"]:
                stages["post_action_verification"]["status"] = "not_entered"
                stages["actuation_commitment"]["status"] = "undetermined"
                stages["actuation_commitment"]["missing_observations"].append({"step": stages["actuation_commitment"]["last_step"], "tool": "post_actuation", "decision": "unknown", "reason": "no_post_action_verification_observation"})
            elif last_entered_stage is not None:
                stages[last_entered_stage]["status"] = "failed"

    first_failed_stage: str | None = None
    first_failed_step: int | None = None
    if not is_infra:
        for s_name in TASK_NEUTRAL_STAGE_ORDER:
            if stages[s_name]["status"] == "failed":
                first_failed_stage = s_name
                first_failed_step = stages[s_name].get("first_failure_step", stages[s_name]["last_step"])
                break
        if first_failed_stage is not None and first_failed_stage != "post_action_verification":
            if stages["post_action_verification"]["status"] in ("passed", "recovered"):
                terminal_false_pos_prevented = True

    return {
        "task_id": task_id,
        "seed": seed,
        "candidate_skill_sha256": candidate_skill_sha256,
        "evidence_id": evidence_id,
        "first_failed_stage": first_failed_stage,
        "first_failed_step": first_failed_step,
        "first_uncertain_step": min((m["step"] for r in stages.values() for m in r["missing_observations"] if isinstance(m.get("step"), int)), default=None),
        "interrupted_by_infra": is_infra,
        "terminal_only_false_positive_prevented": terminal_false_pos_prevented,
        "recovered_stages": [s for s in TASK_NEUTRAL_STAGE_ORDER if stages[s]["status"] == "recovered"],
        "unresolved_stages": [s for s in TASK_NEUTRAL_STAGE_ORDER if stages[s]["status"] == "undetermined"],
        "not_entered_stages": [s for s in TASK_NEUTRAL_STAGE_ORDER if not stages[s]["entered"]],
        "attribution_ref": {"layer": attr_layer or None, "code": attr_code or None} if attribution else None,
        "stages": stages,
    }


def aggregate_stage_failure_denominators(timelines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute per-stage failure rates using independent episodes entering each stage as denominator (`sira-xqf`)."""
    dedup_eps: dict[tuple[str, int], Mapping[str, Any]] = {}
    for idx, tl in enumerate(timelines):
        if not isinstance(tl, Mapping):
            continue
        tid = str(tl.get("task_id") if tl.get("task_id") is not None else f"ep_{idx}")
        sd = int(tl.get("seed") if tl.get("seed") is not None else idx)
        dedup_eps[(tid, sd)] = tl

    by_stage: dict[str, dict[str, Any]] = {}
    for st in TASK_NEUTRAL_STAGE_ORDER:
        entered = not_entered = first_failed = failed_any = recovered = undet = infra_int = retries = 0
        for tl in dedup_eps.values():
            s_rec = (tl.get("stages") or {}).get(st) if isinstance(tl.get("stages"), Mapping) else {}
            if not isinstance(s_rec, Mapping) or not bool(s_rec.get("entered")): not_entered += 1; continue
            retries += int(s_rec.get("intra_stage_retries") or 0)
            st_status = str(s_rec.get("status") or "not_entered")
            if st_status == "infra_interrupted" or bool(tl.get("interrupted_by_infra")): infra_int += 1; continue
            entered += 1
            if tl.get("first_failed_stage") == st: first_failed += 1
            if st_status == "failed": failed_any += 1
            elif st_status == "recovered": recovered += 1
            elif st_status == "undetermined": undet += 1
        by_stage[st] = {
            "episodes_entered": entered, "episodes_not_entered": not_entered, "episodes_first_failed": first_failed,
            "episodes_failed": failed_any, "episodes_recovered": recovered, "episodes_undetermined": undet,
            "episodes_infra_interrupted": infra_int, "intra_stage_retries_total": retries,
            "first_failure_rate": round(first_failed / entered, 4) if entered > 0 else None,
        }
    return {"independent_episodes_total": len(dedup_eps), "by_stage": by_stage}


def _aggregate_llm_call_records(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from .llm import aggregate_attempt_usages, normalize_llm_usage

    completed_calls = failed_calls = retried_calls = total_attempts = failed_attempts = unmetered_attempts = metered_calls = unmetered_calls = 0
    llm_wall_s, call_usages = 0.0, []
    for rec in recs:
        st = str(rec.get("status") or "completed")
        if st == "completed": completed_calls += 1
        else: failed_calls += 1
        llm_wall_s += float(rec.get("wall_s") or 0.0)
        raw_atts = rec.get("attempts")
        if isinstance(raw_atts, Sequence) and not isinstance(raw_atts, (str, bytes)) and len(raw_atts) > 0:
            atts = [a for a in raw_atts if isinstance(a, Mapping)]
            total_attempts += len(atts)
            failed_attempts += sum(1 for a in atts if str(a.get("status") or "completed") != "completed")
            if len(atts) > 1: retried_calls += 1
            unmetered_attempts += sum(1 for a in atts if normalize_llm_usage(a.get("usage"))["usage_status"] == "unknown")
            u_norm = normalize_llm_usage(rec["usage"]) if isinstance(rec.get("usage"), Mapping) else aggregate_attempt_usages(atts)
            if any(normalize_llm_usage(a.get("usage"))["usage_status"] != "complete" for a in atts) and u_norm["usage_status"] == "complete":
                u_norm = {**u_norm, "usage_status": "partial"}
        else:
            total_attempts += 1
            if st != "completed": failed_attempts += 1
            u_norm = normalize_llm_usage(rec.get("usage"))
            if u_norm["usage_status"] == "unknown": unmetered_attempts += 1
        call_usages.append(u_norm)
        if u_norm["usage_status"] == "unknown": unmetered_calls += 1
        else: metered_calls += 1
    total_calls = len(recs)
    if total_calls == 0:
        u_status = "zero_calls"
        inp_tot = out_tot = tot_tok = in_sub = out_sub = cached_tot = uncached_tot = reas_tot = 0
    else:
        statuses = [u["usage_status"] for u in call_usages]
        in_known = [int(u["input_tokens"]) for u in call_usages if isinstance(u.get("input_tokens"), int)]
        out_known = [int(u["output_tokens"]) for u in call_usages if isinstance(u.get("output_tokens"), int)]
        cached_known = [int(u["cached_input_tokens"]) for u in call_usages if isinstance(u.get("cached_input_tokens"), int)]
        uncached_known = [int(u["uncached_input_tokens"]) for u in call_usages if isinstance(u.get("uncached_input_tokens"), int)]
        reas_known = [int(u["reasoning_tokens"]) for u in call_usages if isinstance(u.get("reasoning_tokens"), int)]
        in_sub = sum(in_known) if in_known else None
        out_sub = sum(out_known) if out_known else None
        if all(s == "unknown" for s in statuses):
            u_status = "unknown"
            inp_tot = out_tot = tot_tok = cached_tot = uncached_tot = reas_tot = None
        elif all(s == "complete" for s in statuses) and len(in_known) == total_calls and len(out_known) == total_calls:
            u_status = "complete"
            inp_tot, out_tot = sum(in_known), sum(out_known)
            tot_tok = inp_tot + out_tot
            cached_tot = sum(cached_known) if cached_known else None
            uncached_tot = sum(uncached_known) if len(uncached_known) == total_calls else None
            reas_tot = sum(reas_known) if reas_known else None
        else:
            u_status = "partial"
            inp_tot = out_tot = tot_tok = uncached_tot = None
            cached_tot = sum(cached_known) if cached_known else None
            reas_tot = sum(reas_known) if reas_known else None
    return {
        "usage_status": u_status, "llm_calls_total": total_calls, "llm_calls_completed": completed_calls,
        "llm_calls_failed": failed_calls, "llm_calls_retried": retried_calls,
        "llm_attempts_total": total_attempts, "llm_attempts_failed": failed_attempts,
        "metered_calls": metered_calls, "unmetered_calls": unmetered_calls, "unmetered_attempts": unmetered_attempts,
        "input_tokens": inp_tot, "output_tokens": out_tot, "cached_input_tokens": cached_tot,
        "uncached_input_tokens": uncached_tot, "reasoning_tokens": reas_tot, "total_tokens": tot_tok,
        "known_input_tokens_subtotal": in_sub, "known_output_tokens_subtotal": out_sub,
        "llm_wall_s": round(llm_wall_s, 3),
    }


def summarize_workspace_resource_usage(
    llm_calls_or_path: Path | Sequence[Mapping[str, Any]], *, episodes: Sequence[Mapping[str, Any]] = (),
    sim_resets: int | None = None, run_id: str | None = None, start_record_index: int | None = None,
) -> dict[str, Any]:
    """Reconcile model token usage, retry/failed attempt costs, and sim budgets, separating per-run incremental cost from inherited workspace lineage (`sira-2n9`, `sira-eyv`)."""
    ws_dir: Path | None = None
    records: list[Mapping[str, Any]] = []
    if isinstance(llm_calls_or_path, Path):
        p = Path(llm_calls_or_path)
        ws_dir = p if p.is_dir() else (p.parent.parent if p.parent.name == "traces" else None)
        log_p = (p / "traces" / "llm_calls.jsonl") if p.is_dir() else p
        if log_p.is_file():
            records = [obj for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip() and isinstance(obj := json.loads(ln), Mapping)]
    else:
        records = [r for r in llm_calls_or_path if isinstance(r, Mapping)]

    ep_list = [e for e in episodes if isinstance(e, Mapping)]
    probe_recordings = 0
    is_incremental = (run_id is not None) or (start_record_index is not None)
    if ws_dir is not None and (ws_dir / "recordings").is_dir() and not is_incremental:
        probe_recordings = len(list((ws_dir / "recordings").glob("explore-*.json"))) + len(list((ws_dir / "recordings").glob("discriminative-probe-*.json")))
        if not ep_list:
            for ep_p in sorted((ws_dir / "recordings").glob("sira-evidence-*.json")):
                try:
                    doc = json.loads(ep_p.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping): ep_list.append(doc)
                except ValueError: continue

    if is_incremental:
        s_idx = max(0, int(start_record_index or 0))
        run_indices = {idx for idx, r in enumerate(records) if (run_id is not None and r.get("evolve_run_id") == run_id) or ((run_id is None or r.get("evolve_run_id") is None) and idx >= s_idx)}
        run_records = [r for idx, r in enumerate(records) if idx in run_indices]
        inherited_records = [r for idx, r in enumerate(records) if idx not in run_indices]
    else:
        run_records, inherited_records = list(records), []

    run_llm = _aggregate_llm_call_records(run_records)
    ep_total = len(ep_list)
    ep_passed = sum(1 for e in ep_list if bool(e.get("task_passed") if "task_passed" in e else e.get("passed")))
    phys_steps = sum(int(e.get("physical_steps") or 0) for e in ep_list)
    mcp_calls = sum(int(e.get("total_calls") if "total_calls" in e else (e.get("mcp_calls") or 0)) for e in ep_list)
    eff_resets = int(sim_resets) if sim_resets is not None else (ep_total + probe_recordings)
    out = {**run_llm, "scope": "incremental_run" if is_incremental else "workspace_cumulative", "episodes_evaluated": ep_total, "episodes_passed": ep_passed, "episodes_failed": ep_total - ep_passed, "sim_resets": eff_resets, "total_mcp_calls": mcp_calls, "total_physical_steps": phys_steps}
    if is_incremental:
        out.update({"evolve_run_id": run_id, "start_record_index": max(0, int(start_record_index or 0)), "inherited_llm_records_excluded": len(inherited_records), "inherited_lineage_usage": _aggregate_llm_call_records(inherited_records), "workspace_cumulative": {**_aggregate_llm_call_records(records), "total_log_records": len(records)}})
    return out


def compare_workspace_budgets(arm_a: Mapping[str, Any] | Path, arm_b: Mapping[str, Any] | Path, *, label_a: str = "baseline", label_b: str = "candidate", runs_a: Sequence[Mapping[str, Any]] = (), runs_b: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Compare two offline generation arms with explicit denominators and unmetered-budget warnings (`sira-2n9`)."""
    ua = summarize_workspace_resource_usage(arm_a) if isinstance(arm_a, Path) else dict(arm_a)
    ub = summarize_workspace_resource_usage(arm_b) if isinstance(arm_b, Path) else dict(arm_b)
    tok_ok = ua.get("usage_status") in ("complete", "zero_calls") and ub.get("usage_status") in ("complete", "zero_calls")
    incomparable, reasons = [], []
    if not tok_ok:
        incomparable.extend(["input_tokens", "output_tokens", "total_tokens"])
        reasons.append(f"token_metering_incomplete({label_a}={ua.get('usage_status')}, {label_b}={ub.get('usage_status')})")
    if (ua.get("cached_input_tokens") is None) != (ub.get("cached_input_tokens") is None):
        incomparable.append("cached_input_tokens"); reasons.append("cache_token_reporting_asymmetric")

    def _run_denom(runs: Sequence[Mapping[str, Any]], usage: Mapping[str, Any]) -> dict[str, int]:
        if not runs:
            tot = 1 if int(usage.get("llm_calls_total") or 0) > 0 or int(usage.get("episodes_evaluated") or 0) > 0 else 0
            conv = 1 if tot and int(usage.get("episodes_passed") or 0) > 0 and int(usage.get("llm_calls_failed") or 0) == 0 else 0
            return {"runs_total": tot, "runs_converged": conv, "runs_failed": tot - conv}
        conv = sum(1 for r in runs if bool(r.get("converged")))
        return {"runs_total": len(runs), "runs_converged": conv, "runs_failed": len(runs) - conv}

    return {
        "arms": {label_a: {**ua, **_run_denom(runs_a, ua)}, label_b: {**ub, **_run_denom(runs_b, ub)}},
        "comparable_budgets": [k for k in ("llm_calls_total", "llm_attempts_total", "sim_resets", "episodes_evaluated", "total_physical_steps", "input_tokens", "output_tokens", "total_tokens") if k not in incomparable],
        "incomparable_budgets": incomparable, "incomparability_reasons": reasons, "tokens_comparable": tok_ok,
        "deltas_b_minus_a": {
            "llm_calls_total": int(ub.get("llm_calls_total") or 0) - int(ua.get("llm_calls_total") or 0),
            "sim_resets": int(ub.get("sim_resets") or 0) - int(ua.get("sim_resets") or 0),
            "total_physical_steps": int(ub.get("total_physical_steps") or 0) - int(ua.get("total_physical_steps") or 0),
            "input_tokens": (int(ub["input_tokens"]) - int(ua["input_tokens"])) if tok_ok else None,
            "output_tokens": (int(ub["output_tokens"]) - int(ua["output_tokens"])) if tok_ok else None,
            "total_tokens": (int(ub["total_tokens"]) - int(ua["total_tokens"])) if tok_ok else None,
        },
    }
