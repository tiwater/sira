"""First-Class Domain Primitive 6: `ExecutionEvidence` & Deterministic `TriPathRouter`.

Pure Python stdlib, strictly embodiment- and domain-agnostic (`AGENTS.md` §1.3, `docs/architecture.md` §0.2).
Captures immutable empirical execution records from `GovernedRuntime` and routes every outcome deterministically
into ONE of three non-overlapping feedback paths (plus split-quarantine & objective-completion terminal states):
  - `path_0_runtime_resolution`: Online transient resolution (HITL clarification / takeover, `0` code edits)
  - `path_1_policy_evolution`:   Inner-loop CaP policy synthesis/repair inside `EvolutionEngine` (`seen_dev` only)
  - `path_2_system_diagnosis`:   Outer-loop Plane 1-4 capability/infra fault -> halts blind LLM repair & emits diagnosis
  - `quarantined_eval`:          Held-out / official evaluation split (`unseen_blind`, `full_official_frozen`) — zero Path-1 feedback
  - `objective_satisfied`:       All P0 hard invariants, P1 SLOs, and non-regression checks satisfied -> ready to freeze on EKB `main`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .objective import Objective, ObjectiveVerdict

PATH_0_RUNTIME_RESOLUTION = "path_0_runtime_resolution"
PATH_1_POLICY_EVOLUTION = "path_1_policy_evolution"
PATH_2_SYSTEM_DIAGNOSIS = "path_2_system_diagnosis"
PATH_QUARANTINED_EVAL = "quarantined_eval"
PATH_OBJECTIVE_SATISFIED = "objective_satisfied"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class ExecutionEvidence:
    """Immutable empirical record of executing one CaP skill revision inside `EmbodiedWorld`."""
    evidence_id: str; task_id: str; seed: int; split_kind: str; skill_sha256: str
    author_origin: str = "frozen_Compiled"
    world_contract: dict[str, Any] = field(default_factory=dict)
    ast_compliant: bool = True; ast_violations: tuple[str, ...] = ()
    task_passed: bool = False; score_100: float = 0.0
    verifier_result: dict[str, Any] = field(default_factory=dict)
    attribution: dict[str, Any] = field(default_factory=dict)
    total_calls: int = 0; non_readonly_calls: int = 0; physical_steps: int = 0; p95_call_ms: float = 0.0
    human_interventions: int = 0; duplicate_non_idempotent_count: int = 0
    unreconciled_unknown: bool = False; acted_after_perception_block: bool = False; infra_failure: bool = False
    actuation_refusals: tuple[dict[str, Any], ...] = (); dry_run_refusals: tuple[dict[str, Any], ...] = ()
    schema_key_misses: tuple[dict[str, Any], ...] = (); spatial_cursors: tuple[dict[str, Any], ...] = ()
    last_rpc_error: dict[str, Any] | None = None; runtime_error: str | None = None; return_value: Any = None
    causal_digest: dict[str, Any] = field(default_factory=dict)
    mcp_trace: tuple[dict[str, Any], ...] = (); journal_entries: tuple[dict[str, Any], ...] = ()
    recorded_utc: str = field(default_factory=_utc_iso)
    ast_checker_build: dict[str, str] = field(default_factory=dict)

    @property
    def duplicate_non_idempotent(self) -> bool:
        return self.duplicate_non_idempotent_count > 0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["duplicate_non_idempotent"] = self.duplicate_non_idempotent
        for k in ("ast_violations", "actuation_refusals", "dry_run_refusals", "schema_key_misses", "spatial_cursors", "mcp_trace", "journal_entries"):
            out[k] = list(getattr(self, k))
        return out

    def write_json(self, recordings_dir: Path) -> Path:
        recordings_dir.mkdir(parents=True, exist_ok=True)
        out_path = recordings_dir / f"sira-evidence-{self.evidence_id}.json"
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return out_path


@dataclass(frozen=True)
class SystemDiagnosisReport:
    """Structured Path-2 outer-loop defect payload when perception/driver/core hits a capability fault."""
    diagnosis_id: str; layer: str; code: str; recommended_owner: str; summary: str
    failing_tool: str | None = None; rpc_error: dict[str, Any] | None = None
    target_evidence: dict[str, Any] | None = None
    world_contract: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""; seed: int = 0; evidence_id: str = ""
    recorded_utc: str = field(default_factory=_utc_iso)
    skill_sha256: str = ""
    last_observed_call: dict[str, Any] | None = None
    def to_dict(self) -> dict[str, Any]: return asdict(self)


@dataclass(frozen=True)
class FeedbackRoute:
    """Deterministic routing verdict produced by `TriPathRouter`."""
    path: str; reason: str; allow_code_evolution: bool; halt_evolution_loop: bool
    attribution_layer: str = "none"; attribution_code: str = "none"
    system_diagnosis: SystemDiagnosisReport | None = None
    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "reason": self.reason, "allow_code_evolution": self.allow_code_evolution, "halt_evolution_loop": self.halt_evolution_loop, "attribution_layer": self.attribution_layer, "attribution_code": self.attribution_code, "system_diagnosis": None if self.system_diagnosis is None else self.system_diagnosis.to_dict()}


class TriPathRouter:
    """Routes `ExecutionEvidence` deterministically across Path 0, Path 1, Path 2, and Split Quarantine."""

    NON_REPAIRABLE_INFRA_LAYERS = frozenset({"perception", "device", "infrastructure"})

    @staticmethod
    def _build_diagnosis(ev: ExecutionEvidence | None, *, iter_index: int, layer: str, code: str, summary: str) -> SystemDiagnosisReport:
        ev_attr = (ev.attribution or {}) if ev is not None else {}
        rpc_err = ev.last_rpc_error if ev is not None else None
        fail_tool = str(rpc_err.get("tool")) if isinstance(rpc_err, Mapping) and rpc_err.get("tool") else None
        target_ev: dict[str, Any] | None = None
        if ev is not None:
            from .self_audit import _NON_NOMINAL_DECISIONS, build_target_evidence
            target_ev = build_target_evidence(ev)
            if fail_tool is None:
                # No RPC error does not mean no failing tool: name the tool whose non-nominal decisions drove the
                # attribution instead of leaving the diagnosis with an empty failing_tool (sira-0pd).
                # Prefer the tool whose decisions MATCH the attribution code (decision_unknown -> unknown), so the
                # diagnosis names the query that actually drove it rather than any blocked step.
                preferred = next((d for d in _NON_NOMINAL_DECISIONS if str(code or "").endswith(d)), None)
                reason_pref = str(summary or "").strip()
                counts: dict[str, int] = {}
                matched: dict[str, int] = {}
                by_reason: dict[str, int] = {}
                for row in ev.mcp_trace:
                    outcome = row.get("outcome") if isinstance(row.get("outcome"), Mapping) else {}
                    decision = str(outcome.get("decision") or "").strip().lower()
                    tool_name = str(row.get("action") or "")
                    if not tool_name or decision not in _NON_NOMINAL_DECISIONS:
                        continue
                    counts[tool_name] = counts.get(tool_name, 0) + 1
                    if preferred and decision == preferred:
                        matched[tool_name] = matched.get(tool_name, 0) + 1
                        row_reason = str(outcome.get("reason") or outcome.get("unknown_cause") or "").strip()
                        if reason_pref and row_reason == reason_pref:
                            by_reason[tool_name] = by_reason.get(tool_name, 0) + 1
                chosen = by_reason or matched or counts
                if chosen:
                    fail_tool = max(chosen.items(), key=lambda kv: (kv[1], kv[0]))[0]
        last = ev.mcp_trace[-1] if ev is not None and ev.mcp_trace else None
        return SystemDiagnosisReport(
            diagnosis_id=f"diag-it{iter_index}-{ev.evidence_id if ev is not None else 'batch'}",
            layer=layer or "infrastructure", code=code or "system_fault",
            recommended_owner=str(ev_attr.get("recommended_owner") or layer or "infrastructure"),
            summary=summary, failing_tool=fail_tool, target_evidence=target_ev,
            rpc_error=dict(rpc_err) if isinstance(rpc_err, Mapping) else None,
            world_contract=dict(ev.world_contract) if ev is not None else {},
            task_id=ev.task_id if ev is not None else "", seed=ev.seed if ev is not None else 0,
            evidence_id=ev.evidence_id if ev is not None else "",
            skill_sha256=ev.skill_sha256 if ev is not None else "",
            last_observed_call={k: last[k] for k in ("step", "action", "arguments", "outcome") if k in last} if last else None,
        )

    def route(self, evidence_batch: Sequence[ExecutionEvidence], verdict: ObjectiveVerdict, objective: Objective, *, iter_index: int = 0, prior_fault_signatures: Sequence[tuple[str, str]] = ()) -> FeedbackRoute:
        primary = evidence_batch[0] if evidence_batch else None
        attr = dict(primary.attribution) if primary is not None else {}
        layer, code = str(attr.get("layer") or "none"), str(attr.get("code") or "none")

        non_dev_splits = sorted({ev.split_kind for ev in evidence_batch if ev.split_kind != "seen_dev"})
        if not objective.envelope.allows_inner_loop_evolution or non_dev_splits:
            q_label = non_dev_splits[0] if non_dev_splits else objective.envelope.split_kind
            return FeedbackRoute(path=PATH_QUARANTINED_EVAL, reason=f"Split `{q_label}` is strictly quarantined from Path-1 evolution.", allow_code_evolution=False, halt_evolution_loop=True, attribution_layer=layer, attribution_code=code)

        if verdict.satisfied:
            return FeedbackRoute(path=PATH_OBJECTIVE_SATISFIED, reason="All P0 hard invariants, P1 operational SLOs, and non-regression checks satisfied.", allow_code_evolution=False, halt_evolution_loop=True, attribution_layer="none", attribution_code="passed")

        # 3. Path 2 — Outer-Loop System Diagnosis (Plane 1-4 infrastructure fault or non-repairable ceiling)
        for ev in evidence_batch:
            ev_attr = ev.attribution or {}
            ev_layer, ev_code, auto_elig = str(ev_attr.get("layer") or ""), str(ev_attr.get("code") or ""), bool(ev_attr.get("auto_repair_eligible", True))
            negative_obs = bool(ev_attr.get("negative_observation"))
            if ev.infra_failure or (ev_layer in self.NON_REPAIRABLE_INFRA_LAYERS and not auto_elig and not negative_obs):
                diag = self._build_diagnosis(ev, iter_index=iter_index, layer=ev_layer or "infrastructure", code=ev_code or "system_fault", summary=str(ev_attr.get("summary") or ev.runtime_error or "Non-policy system fault"))
                return FeedbackRoute(path=PATH_2_SYSTEM_DIAGNOSIS, reason=f"Outer-loop system fault ({diag.layer}/{diag.code}) requires Plane 1-4 diagnosis; halting blind LLM repair.", allow_code_evolution=False, halt_evolution_loop=True, attribution_layer=diag.layer, attribution_code=diag.code, system_diagnosis=diag)

        # 4. Path 0 — Runtime Transient Resolution (genuine HITL operator takeover / clarification, 0 code edits).
        ret_status = str(primary.return_value.get("status") or "").strip().lower() if (primary is not None and isinstance(primary.return_value, Mapping)) else ""
        is_repairable_dev_fault = (layer in ("policy", "control") or bool(attr.get("reobservation_available"))) and bool(attr.get("auto_repair_eligible", True))
        # Path 0 is for a GENUINE operator involvement. A policy that merely returns a pause status on a legitimate
        # negative observation has not involved anyone: it stays a bounded Path-1 attempt and escalates on
        # stagnation (docs/self-improvement.md §3.4).
        policy_pause_on_negative = bool(attr.get("negative_observation")) and layer != "operator"
        if layer == "operator" or (not is_repairable_dev_fault and not policy_pause_on_negative
                                   and ret_status in ("clarification_required", "paused_for_operator", "awaiting_clarification")):
            return FeedbackRoute(path=PATH_0_RUNTIME_RESOLUTION, reason=f"Online runtime resolution required (layer={layer}, return_status={ret_status or 'n/a'}).", allow_code_evolution=False, halt_evolution_loop=True, attribution_layer=layer, attribution_code=code)

        # Check non-policy stagnation ceiling & iteration budget (reobservation-eligible perception unknowns halt after repeating once).
        max_iters, patience, sig = max(1, int(objective.slos.max_evolution_iters)), max(2, int(objective.slos.stagnation_patience)), (layer, code)
        trailing_same = 0
        for prev_sig in reversed(prior_fault_signatures):
            if prev_sig != sig: break
            trailing_same += 1
        stagnated_count = trailing_same + 1
        eff_patience = 2 if attr.get("reobservation_available") else patience
        if layer in self.NON_REPAIRABLE_INFRA_LAYERS and stagnated_count >= eff_patience:
            diag = self._build_diagnosis(primary, iter_index=iter_index, layer=layer, code=code, summary=str(attr.get("summary") or f"Repeated non-policy fault ({layer}/{code}) across {stagnated_count} consecutive iterations."))
            return FeedbackRoute(path=PATH_2_SYSTEM_DIAGNOSIS, reason=f"Non-policy fault ({layer}/{code}) repeated {stagnated_count} consecutive iterations (patience={patience}); halting blind repair for Plane 1-4 diagnosis.", allow_code_evolution=False, halt_evolution_loop=True, attribution_layer=layer, attribution_code=code, system_diagnosis=diag)
        if (iter_index + 1) >= max_iters:
            escalate = layer != "policy" and stagnated_count >= patience
            diag = self._build_diagnosis(primary, iter_index=iter_index, layer=layer, code=code, summary=str(attr.get("summary") or f"Repeated {layer}/{code} fault exhausted budget ({iter_index + 1}/{max_iters}).")) if escalate else None
            return FeedbackRoute(path=PATH_2_SYSTEM_DIAGNOSIS if escalate else PATH_1_POLICY_EVOLUTION, reason=f"Reached evolution iteration budget ({iter_index + 1}/{max_iters}).", allow_code_evolution=False, halt_evolution_loop=True, attribution_layer=layer, attribution_code=code, system_diagnosis=diag)

        return FeedbackRoute(path=PATH_1_POLICY_EVOLUTION, reason=f"Repairable {layer}/{code} gap within Objective budget (iter {iter_index + 1}/{max_iters}).", allow_code_evolution=True, halt_evolution_loop=False, attribution_layer=layer, attribution_code=code)
