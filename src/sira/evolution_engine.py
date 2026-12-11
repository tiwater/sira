"""First-Class Domain Primitive 3: `EvolutionEngine` (Offline CaP Synthesizer & Subroutine Repair Compiler).

Pure Python stdlib, strictly embodiment- and domain-agnostic (`AGENTS.md` §1.2-1.3, `docs/architecture.md` §0.1).
Consumes `(Objective, EmbodiedWorld, ExecutableKnowledge, GovernedRuntime, TriPathRouter)` and drives Stage-1
offline program evolution over `UNIVERSAL_CAP_SYSTEM_PROMPT` (`src/sira/universal_prompt.py`):
  1. Bounded active spatial/interface exploration (`run_probe(mcp)`)
  2. CaP policy synthesis (`run_policy(mcp, params)`)
  3. Governed AST + WAL execution (`GovernedRuntime`) -> `ExecutionEvidence`
  4. Gate-2 variation-envelope & non-regression replay -> `ObjectiveVerdict`
  5. Deterministic `TriPathRouter` dispatch (immediate circuit-break on Path-2 system faults; EKB `main` freeze on satisfaction)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from functools import partial
from uuid import uuid4
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from .contracts import digest
from .embodied_world import EmbodiedWorld, WorldContractDigest
from .execution_evidence import (
    ExecutionEvidence, FeedbackRoute, PATH_1_POLICY_EVOLUTION, PATH_2_SYSTEM_DIAGNOSIS, PATH_OBJECTIVE_SATISFIED, TriPathRouter,
)
from .governed_runtime import GovernedRuntime
from .knowledge_base import AuditTraceStore, ExecutableKnowledge
from .llm import LLMGenerateFn, aggregate_attempt_usages, cancellable_call, make_live_llm_fn, normalize_llm_usage, strip_code_fence
from .mcp_protocol import _utc_hms, format_mcp_tools_for_prompt
from .model_profiles import DEFAULT as DEFAULT_MODEL_PROFILE, ModelProfile, load_profile
from .objective import Objective, ObjectiveVerdict
from .probing import (
    analyze_policy_subroutines, build_discriminative_probe_prompt, build_explore_coverage_guidance, build_failure_hypothesis_ledger, build_reverted_attempt_witness,
    ChallengeLedger, ScopedRepairHistory, classify_probe_finding_provenance, probe_contact_request_scope, project_explore_coverage, evaluate_discriminative_probe_outcome, repeated_stationary_clearance, splice_repaired_subroutines, track_repeated_revert_stagnation,
)
from .robo_std import ROBO_STD_API_SUMMARY
from .sandbox import CancellationToken
from .self_audit import _summarize_initial_obs_for_prompt, build_causal_episode_digest, compact_probe_finding, compact_json_preview, compact_json_value, extract_empirical_tool_ledger, format_repair_failure_diagnostics, format_reverted_regression_notes, project_verifier_feedback_for_model, render_validated_contract_notes, summarize_workspace_resource_usage
from .universal_prompt import UNIVERSAL_CAP_SYSTEM_PROMPT
from .workspace_registry import read_stage1_checkpoint, record_stage1_exposure, stage1_exposure_domain


def resolve_model_profile(raw: str | ModelProfile | None, workspace_dir: Path | None = None) -> ModelProfile:
    if isinstance(raw, ModelProfile): return raw
    if isinstance(raw, str) and raw.strip():
        parts = [p.strip() for p in raw.strip().split("/") if p.strip()]
        if len(parts) >= 2: return ModelProfile(parts[0], parts[1], parts[2] if len(parts) > 2 else "medium")
    return load_profile(Path(workspace_dir)) if workspace_dir is not None else DEFAULT_MODEL_PROFILE


@dataclass(frozen=True)
class EvolutionOutcome:
    """Structured Stage-1 offline evolution result."""
    converged: bool
    phase: str
    route: FeedbackRoute
    final_verdict: ObjectiveVerdict
    iterations_count: int
    llm_calls_count: int
    explore_rounds_completed: int
    world_contract: dict[str, Any]
    promoted_skill: dict[str, Any] | None = None
    best_policy_source: str | None = None
    best_policy_sha256: str | None = None
    system_diagnosis_path: str | None = None
    iteration_summaries: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    resource_usage: dict[str, Any] = field(default_factory=dict)
    discriminative_probes: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "route": self.route.to_dict(), "final_verdict": self.final_verdict.to_dict(), "iteration_summaries": list(self.iteration_summaries), "discriminative_probes": list(self.discriminative_probes)}


class _RepairScopeMismatch(ValueError):
    """The returned edit cannot be applied under the authorized lexical scope."""


class EvolutionEngine:
    """First-class Stage-1 offline CaP program synthesizer and verifier-guided repair compiler."""

    def __init__(
        self, *, objective: Objective, world: EmbodiedWorld, knowledge: ExecutableKnowledge, runtime: GovernedRuntime,
        router: TriPathRouter | None = None, traces: AuditTraceStore | None = None, workspace_dir: Path | None = None,
        model_profile: str | ModelProfile | None = None, llm_fn: LLMGenerateFn | None = None,
        on_log: Callable[[str, str], None] | None = None, cancel_token: CancellationToken | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.objective, self.world, self.knowledge, self.runtime = objective, world, knowledge, runtime
        self.router = router or TriPathRouter()
        ws = Path(workspace_dir) if workspace_dir is not None else knowledge.workspace_dir
        self.workspace_dir, self.traces, self.model_profile = ws, (traces or AuditTraceStore(ws)), resolve_model_profile(model_profile, ws)
        self._custom_llm_fn, self._on_log, self._cancel_token = llm_fn, on_log, cancel_token
        self._on_wire = on_wire
        self._llm_call_count, self._active_run_id, self._last_prompt_evidence_incomplete = 0, None, False

    def _log(self, tag: str, msg: str) -> None:
        if self._on_log is not None: self._on_log(tag, msg)

    def _invoke_llm(
        self, *, origin: str, prompt: str, iter_index: int | None = None,
        images: Sequence[Path] = (), baseline_source: str | None = None, target_path: str | None = None,
    ) -> str:
        started = _utc_hms() + "Z"
        prov_name = self.model_profile.provider if self._custom_llm_fn is None else "custom_llm"
        fn = self._custom_llm_fn or make_live_llm_fn(provider=self.model_profile.provider, model=self.model_profile.model,
                                                    reasoning_effort=self.model_profile.reasoning_effort, images=images)
        self._log("LLM", f"Dispatching {origin} ({len(prompt)} chars, model={self.model_profile.id})...")
        metadata = {"iter_index": iter_index, "provider": prov_name, "reasoning_effort": self.model_profile.reasoning_effort,
                    "started_utc": started, "prompt": prompt, "prompt_chars": len(prompt), "images": [Path(p).name for p in images]}
        if self._active_run_id:
            metadata.update(evolve_run_id=self._active_run_id, image_directory=f"recordings/camera_views/{self._active_run_id}")
        if getattr(self.knowledge, "last_retrieval_receipt", None):
            metadata["knowledge_retrieval"] = self.knowledge.last_retrieval_receipt
        t0 = time.monotonic()
        try:
            res = cancellable_call(fn, prompt, self._cancel_token)
        except Exception as exc:
            raw_atts = getattr(exc, "llm_attempts", None)
            atts = [dict(a) for a in raw_atts if isinstance(a, Mapping)] if isinstance(raw_atts, Sequence) and raw_atts else [{
                "attempt": 1, "status": "failed", "wall_s": round(time.monotonic() - t0, 3),
                "error_type": type(exc).__name__, "error": str(exc)[:200], "usage": normalize_llm_usage(getattr(exc, "llm_usage", None)),
            }]
            self._llm_call_count += 1
            self.traces.append_llm_call({
                **metadata, "call_id": self._llm_call_count, "origin": origin, "model": self.model_profile.model,
                "status": "failed", "completed_utc": _utc_hms() + "Z",
                "wall_s": round(time.monotonic() - t0, 3),
                "error_type": type(exc).__name__, "error": str(exc)[:240],
                "usage": aggregate_attempt_usages(atts), "attempts": atts, "attempt_count": len(atts),
                "failed_attempt_count": sum(1 for a in atts if a.get("status") != "completed"),
            })
            raise
        raw_src = str(res.get("source") or "")
        raw_out = str(res.get("raw_output") if res.get("raw_output") is not None else raw_src)
        extracted = strip_code_fence(raw_src or raw_out)
        spliced_src: str | None = None
        eff_origin = origin
        if baseline_source is not None:
            cand_spliced, was_spliced = splice_repaired_subroutines(baseline_source, extracted, entry_fn="run_policy", target_path=target_path)
            if was_spliced:
                spliced_src = cand_spliced
                if eff_origin == "llm_repair": eff_origin = "llm_subroutine_repair"
        raw_atts = res.get("attempts")
        if isinstance(raw_atts, Sequence) and not isinstance(raw_atts, (str, bytes)) and len(raw_atts) > 0:
            atts = [{**dict(a), "usage": normalize_llm_usage(a.get("usage"))} for a in raw_atts if isinstance(a, Mapping)]
            u_norm = aggregate_attempt_usages(atts)
        else:
            u_norm = normalize_llm_usage(res.get("usage"))
            atts = [{"attempt": 1, "status": "completed", "wall_s": res.get("wall_s", round(time.monotonic() - t0, 3)), "usage": u_norm}]
        self._llm_call_count += 1
        rec: dict[str, Any] = {
            **metadata, "call_id": self._llm_call_count, "origin": eff_origin,
            "model": str(res.get("model", self.model_profile.model)),
            "reasoning_effort": str(res.get("reasoning_effort", self.model_profile.reasoning_effort)),
            "status": "completed", "completed_utc": _utc_hms() + "Z",
            "wall_s": res.get("wall_s", round(time.monotonic() - t0, 3)),
            "raw_response": raw_out, "response_chars": len(raw_out), "extracted_source": extracted,
            "extracted_sha256": digest(extracted), "usage": u_norm, "attempts": atts, "attempt_count": len(atts),
            "failed_attempt_count": sum(1 for a in atts if a.get("status") != "completed"),
        }
        if spliced_src is not None or target_path:
            rec["splice_parent_sha256"] = digest(baseline_source)
            rec.update({"spliced_source_sha256": digest(spliced_src)} if spliced_src is not None else {"scope_rejected": True})
        if target_path:
            rec["splice_target_path"] = target_path
        self.traces.append_llm_call(rec)
        self._last_llm_origin = eff_origin
        if target_path and spliced_src is None:
            raise _RepairScopeMismatch(target_path)
        out_src = spliced_src or extracted
        self._log("LLM", f"Completed {eff_origin} (#{self._llm_call_count}, {len(out_src.splitlines())} lines).")
        return out_src

    def _ensure_ast_valid(
        self, source: str, *, entry_fn: str, origin: str, iter_index: int | None, baseline_source: str | None = None, target_path: str | None = None,
    ) -> str:
        gate = self.runtime.preflight(source, entry_fn=entry_fn)
        if gate.get("compliant"):
            return source
        # The preflight is where a corrected field is LEARNED, and the next main repair prompt must still carry it:
        # the retained parent may have zero runtime schema misses, so baseline_evidence.schema_key_misses cannot
        # observe this event (sira-wtem). Record the violations as validated contract evidence.
        notes = getattr(self, "_validated_contract_notes", None)
        if notes is None:
            notes = self._validated_contract_notes = {}
        for violation in (gate.get("violations") or gate.get("issues") or [])[:8]:
            text = str(violation)[:240]
            if text and f"preflight|{text}" not in notes:
                notes[f"preflight|{text}"] = {"kind": "ast_preflight", "violation": text}
        fix_prompt = "\n".join([
            UNIVERSAL_CAP_SYSTEM_PROMPT, "", f"Your Python draft failed AST / MCP JSON-Schema preflight for `{entry_fn}`.",
            f"VIOLATIONS:\n{json.dumps(gate.get('violations') or gate.get('issues') or [], indent=2)}", "",
            format_mcp_tools_for_prompt(self.world.policy_tools()), "", ROBO_STD_API_SUMMARY,
            f"Fix ONLY the violations above. Return ONE fenced Python block defining `def {entry_fn}(...):`.",
            "```python", source, "```",
        ])
        if target_path:
            fix_prompt += f"\nReturn only the corrected definition for {target_path}, preserving its signature."
        return self._invoke_llm(origin=f"{origin}_ast_fix", prompt=fix_prompt, iter_index=iter_index, baseline_source=baseline_source, target_path=target_path)

    @staticmethod
    def _format_empirical_budget_note(
        traces: Sequence[Sequence[Mapping[str, Any]]],
        policy_tools: Sequence[Mapping[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Render honest write-tool step telemetry without blocking actuation after read-only probes (`sira-1vv`)."""
        ro_map = {
            str(t.get("name") or ""): bool((t.get("annotations") or {}).get("readOnlyHint"))
            for t in policy_tools
        }
        ledger = extract_empirical_tool_ledger(traces) if traces else {}
        raw_stats = ledger.get("tools") or ledger.get("tool_stats")
        stats_by_tool = raw_stats if isinstance(raw_stats, Mapping) else {}
        measured_write_costs: dict[str, Any] = {}
        for tname, st in stats_by_tool.items():
            if ro_map.get(str(tname), False) or not isinstance(st, Mapping):
                continue
            row = {
                **({"budget_steps_avg": st["budget_steps_avg"], "budget_steps_max": st.get("budget_steps_max", st["budget_steps_avg"])} if isinstance(st.get("budget_steps_avg"), (int, float)) else {}),
                **({"phys_steps_avg": st["phys_steps_avg"], "phys_steps_max": st.get("phys_steps_max", st["phys_steps_avg"])} if isinstance(st.get("phys_steps_avg"), (int, float)) and float(st["phys_steps_avg"]) > 0 else {}),
            }
            if row:
                measured_write_costs[str(tname)] = row
        has_state, has_preview = ("get_robot_state" in ro_map), ("preview_motion" in ro_map)
        state_hint = "read live `remaining_steps` from `mcp.get_robot_state()`" if has_state else "pace calls within available episode budget"
        prev_hint = ", use `mcp.preview_motion(...)` dry-runs (0 physical steps) to validate IK/clearance," if has_preview else ""
        if measured_write_costs:
            note = f"MEASURED WRITE-TOOL STEP COSTS: {json.dumps(measured_write_costs, sort_keys=True)} — {state_hint} and compare ONLY against `budget_steps_*` (`remaining_steps` delta), NOT `phys_steps_*` (internal substeps)."
        else:
            note = (
                f"STEP BUDGET GUIDANCE: No physical write-tool step costs have been measured yet (prior traces were read-only). "
                f"{state_hint.capitalize()}{prev_hint} and execute physical actuation — NEVER abort with 0 actuation steps on unmeasured budget estimates."
            )
        return note, ledger

    def _build_explore_prompt(
        self, *, contract: WorldContractDigest, task_instruction: str, round_idx: int, total_rounds: int,
        obs: Mapping[str, Any], prior_findings: Sequence[Mapping[str, Any]], prior_coverage: Sequence[Mapping[str, Any]] = (), task_id: str = "default", seed: int = 0,
    ) -> str:
        ptools = self.world.policy_tools()
        kb_block = self.knowledge.render_prompt_knowledge_block(embodiment_id=contract.execution_authority, mcp_tools_sha256=contract.mcp_tools_sha256, evidence_source=contract.evidence_source, urdf_sha256=contract.urdf_sha256, current_task_id=task_id, current_task_instruction=task_instruction, current_seed=seed, current_tools=ptools)
        focus = build_explore_coverage_guidance(round_idx, total_rounds, ptools, obs, prior_coverage)
        return "\n\n".join([
            UNIVERSAL_CAP_SYSTEM_PROMPT,
            f"## Stage 1 Active Exploration (Round {round_idx}/{total_rounds}, task=`{task_id}`, seed={seed})\nWrite `def run_probe(mcp):` (max 15 MCP calls) returning a concise JSON dict of measured spatial/kinematic facts.\n{focus}",
            f"TASK INSTRUCTION: {task_instruction}", format_mcp_tools_for_prompt(ptools), ROBO_STD_API_SUMMARY,
            f"INITIAL OBSERVATION (task=`{task_id}`, seed={seed}, phase=`initial_after_reset`, step_id=0):\n{compact_json_preview(_summarize_initial_obs_for_prompt(obs), max_chars=3600, max_depth=5, max_dict_items=20, max_list_items=10)}",
            f"PRIOR PROBE FINDINGS:\n" + ("\n".join(compact_probe_finding(f, max_chars=max(900, 3600 // len(prior_findings)), max_depth=6, max_dict_items=24) for f in prior_findings) if prior_findings else "(none)"),
            kb_block,
        ])

    def _build_policy_prompt(
        self, *, contract: WorldContractDigest, task_instruction: str, obs: Mapping[str, Any],
        findings: Sequence[Mapping[str, Any]], empirical_traces: Sequence[Sequence[Mapping[str, Any]]],
        baseline_source: str | None, baseline_evidence: ExecutionEvidence | None, regression_notes: Sequence[str],
        dev_init_group: Mapping[str, Any] | None = None, repair_snapshot: Mapping[str, Any] | None = None,
        image_manifest: Sequence[Mapping[str, Any]] = (), unbound_image_reason: str | None = None,
        hypothesis_ledger: Mapping[str, Any] | None = None, discriminative_probes: Sequence[Mapping[str, Any]] = (), challenge_map: str = "", latest_reverted: str = "",
    ) -> str:
        self._last_prompt_evidence_incomplete = False
        self._repair_target_path = None
        policy_tools = self.world.policy_tools()
        budget_note, ledger = self._format_empirical_budget_note(empirical_traces, policy_tools)
        d_tid = str((dev_init_group or {}).get("task_id") or "default")
        d_seed = int((dev_init_group or {}).get("seed") or 0)
        d_step = int((dev_init_group or {}).get("step_id") or 0)
        kb_block = self.knowledge.render_prompt_knowledge_block(embodiment_id=contract.execution_authority, mcp_tools_sha256=contract.mcp_tools_sha256, evidence_source=contract.evidence_source, urdf_sha256=contract.urdf_sha256, current_task_instruction=task_instruction, current_task_id=d_tid if dev_init_group else str(self.objective.envelope.dev_task_id or ""), current_seed=d_seed if dev_init_group else None, current_tools=policy_tools)
        miss_tools = {str(m.get("tool") or "") for m in (baseline_evidence.schema_key_misses if baseline_evidence else ()) if isinstance(m, Mapping) and m.get("tool")}
        sections = [
            UNIVERSAL_CAP_SYSTEM_PROMPT,
            "## Stage 1 CaP Policy Synthesis\nWrite `def run_policy(mcp, params):` consuming `params['instruction']` and discovered MCP primitives.",
            f"PRIMARY DEV EPISODE (`params['instruction']`, task=`{d_tid}`, seed={d_seed}, phase=`initial_after_reset`, step_id={d_step}): {task_instruction}",
            budget_note,
            format_mcp_tools_for_prompt(policy_tools, compact=(baseline_source is not None), full_tools=miss_tools),
            ROBO_STD_API_SUMMARY,
            f"PRIMARY DEV INITIAL OBSERVATION (task=`{d_tid}`, seed={d_seed}, phase=`initial_after_reset`, step_id={d_step}):\n{compact_json_preview(_summarize_initial_obs_for_prompt(obs), max_chars=3600, max_depth=5, max_dict_items=20, max_list_items=10)}",
        ]
        if image_manifest or unbound_image_reason:
            sections.append("CAMERA VIEW PROVENANCE:\n" + json.dumps({"attached_images": list(image_manifest), "omitted_camera_views_reason": unbound_image_reason}, ensure_ascii=False))
        if isinstance(ledger.get("tools"), Mapping) and ledger["tools"]:
            keep_n = (baseline_source is None) or bool(baseline_evidence and baseline_evidence.schema_key_misses)
            sections.append("EMPIRICAL TOOL OUTPUT-KEY & NESTED-FIELD LEDGER (measured live on host):\n" + json.dumps({k: (v if keep_n else {sk: sv for sk, sv in v.items() if sk != "observed_nested_keys"}) for k, v in ledger["tools"].items() if isinstance(v, Mapping)}, ensure_ascii=False))
        if findings:
            sections.append(
                "EXPLORATION PROVENANCE NOTE: Verified host receipts & traceable derived values only; `episode_transient` values apply ONLY to their recorded task/seed/cursor and MUST be re-queried live.\n"
                "EXPLORATION FINDINGS:\n"
                + "\n".join(compact_probe_finding(f, max_chars=max(1000, 4200 // len(findings)), max_depth=6, max_dict_items=28) for f in findings)
            )
        if kb_block:
            sections.append(kb_block)
        if baseline_source and baseline_evidence is not None:
            sub = analyze_policy_subroutines(baseline_source, failure_codes=(str(baseline_evidence.attribution.get("code") or ""),), return_value=baseline_evidence.return_value, runtime_error=baseline_evidence.runtime_error)
            suspects = sub.get("suspect_subroutines") or []
            if len(suspects) == 1 and suspects[0].startswith("run_policy."):
                self._repair_target_path = suspects[0]
            is_cross = (baseline_evidence.task_id, baseline_evidence.seed) != (d_tid, d_seed)
            rep_prov: dict[str, Any] = {
                "evidence_id": baseline_evidence.evidence_id,
                "candidate_skill_sha256": baseline_evidence.skill_sha256,
                "repair_episode_task_id": baseline_evidence.task_id,
                "repair_episode_seed": baseline_evidence.seed,
                "cross_episode_comparison": is_cross,
                "primary_dev_episode": {"task_id": d_tid, "seed": d_seed, "instruction": task_instruction},
            }
            if repair_snapshot is not None:
                rep_prov["repair_episode_instruction"] = repair_snapshot.get("instruction")
                for phase in (("initial", "terminal") if is_cross else ("terminal",)):
                    snapshot = repair_snapshot[phase]
                    timing = ({"phase": "initial_after_reset", "step_id": 0} if phase == "initial" else
                              {"phase": "terminal_after_execution", "physical_steps": baseline_evidence.physical_steps, "total_calls": baseline_evidence.total_calls})
                    rep_prov[f"repair_episode_{phase}"] = {**timing, "camera_views": [p.name for p in snapshot.get("camera_views") or ()],
                        "omitted_camera_views_reason": snapshot.get("omitted_camera_views_reason"),
                        "observation": compact_json_value(snapshot.get("observation"), max_depth=3, max_dict_items=8, max_list_items=4, max_str_chars=80)}
            else:
                rep_prov["omitted_camera_views_reason"] = unbound_image_reason or "no_bound_episode_snapshot_available"
            rec_ref = f"sira-evidence-{baseline_evidence.evidence_id}.json" if baseline_evidence.evidence_id else None
            cd_out = dict(baseline_evidence.causal_digest or {})
            if baseline_evidence.mcp_trace and (not cd_out.get("decision_outcomes") or not any(isinstance(t, Mapping) and "measured_state" in t for t in (cd_out.get("tail_calls") or ()))):
                cd_out = build_causal_episode_digest(baseline_evidence.mcp_trace, return_value=baseline_evidence.return_value, verify_result=baseline_evidence.verifier_result, schema_key_misses=baseline_evidence.schema_key_misses, receipt_ref=rec_ref, spatial_cursors=baseline_evidence.spatial_cursors)
            elif rec_ref and not cd_out.get("receipt_ref"):
                cd_out["receipt_ref"] = rec_ref
            bound_probes = [
                dp for dp in discriminative_probes
                if dp.get("target_evidence_id") in (None, baseline_evidence.evidence_id)
                and dp.get("target_candidate_skill_sha256") in (None, baseline_evidence.skill_sha256)
            ]
            bound_ledger = None if not hypothesis_ledger else (
                dict(hypothesis_ledger) if (hypothesis_ledger.get("evidence_id") in (None, baseline_evidence.evidence_id) and hypothesis_ledger.get("candidate_skill_sha256") in (None, baseline_evidence.skill_sha256)) else build_failure_hypothesis_ledger(baseline_evidence, policy_tools)
            )
            # Previously observed preflight diagnostics are CONTRACT EVIDENCE, not per-episode noise: when a candidate
            # reverts to a key the preflight already corrected, the next repair prompt must still carry the validated
            # key set (sira-wtem: six consecutive repairs re-learned the same nested field, ~762 s of extra calls).
            notes = getattr(self, "_validated_contract_notes", None)
            if notes is None:
                notes = self._validated_contract_notes = {}
            for miss in (baseline_evidence.schema_key_misses or ()):
                if not isinstance(miss, Mapping):
                    continue
                key = f"{miss.get('tool')}|{miss.get('missing_key')}"
                if key not in notes:
                    notes[key] = {"tool": miss.get("tool"), "missing_key": miss.get("missing_key"),
                                  "valid_keys": list(miss.get("valid_keys") or ())[:24],
                                  "first_seen_evidence_id": baseline_evidence.evidence_id}
            diag_payload = {
                "repair_target_provenance": rep_prov, "attribution": baseline_evidence.attribution,
                "verifier_result": project_verifier_feedback_for_model(baseline_evidence.verifier_result),
                "physical_steps": baseline_evidence.physical_steps,
                "non_readonly_calls": baseline_evidence.non_readonly_calls, "actuation_refusals": list(baseline_evidence.actuation_refusals),
                "dry_run_preview_refusals_info_only": list(baseline_evidence.dry_run_refusals)[:4],
                "schema_key_misses": list(baseline_evidence.schema_key_misses), "runtime_error": baseline_evidence.runtime_error,
                "causal_digest": cd_out, "subroutine_analysis": sub,
                **({"hypothesis_ledger": bound_ledger} if bound_ledger else {}),
                **({"discriminative_probes": bound_probes[-2:]} if bound_probes else {}),
            }
            diag_cap = int(getattr(getattr(getattr(self, "objective", None), "slos", None), "max_diagnostics_chars", 7600))
            diag_txt = format_repair_failure_diagnostics(diag_payload, max_chars=diag_cap)
            try:
                parsed_d = json.loads(diag_txt)
            except ValueError:
                parsed_d = {}
            has_req = isinstance(parsed_d, Mapping) and isinstance(parsed_d.get("attribution"), Mapping) and isinstance(parsed_d.get("causal_digest"), Mapping) and "__more_keys__" not in parsed_d
            cd_p = (parsed_d.get("causal_digest") if isinstance(parsed_d, Mapping) else None) or {}
            if not has_req or (cd_out.get("decision_outcomes") and (not cd_p.get("decision_outcomes") or any(isinstance(x, str) and x.startswith("<dict ") for x in cd_p.get("decision_outcomes", ())))):
                self._last_prompt_evidence_incomplete = True
            sections.append(
                f"## Verifier-Guided Repair Target (candidate_sha256=`{baseline_evidence.skill_sha256[:16]}`, "
                f"failure_episode=`{baseline_evidence.task_id}:s{baseline_evidence.seed}`, cross_episode={is_cross})\n"
                "Repair the root failure in the baseline `run_policy(mcp, params)` below while preserving working subroutines "
                "and generalizing across initial object placements (never hardcode seed-specific coordinates).\n"
                f"FAILURE DIAGNOSTICS:\n{diag_txt}"
            )
            if notes:
                # Previously observed preflight diagnostics are CONTRACT EVIDENCE, not per-episode noise: when a
                # candidate reverts to a key the preflight already corrected, the next repair prompt must still carry
                # the validated key set (sira-wtem). It is a separate section on purpose -- putting it inside the
                # FAILURE DIAGNOSTICS JSON would squeeze that block's budget and drop distinct failure causes.
                sections.append("PREVIOUSLY VALIDATED CONTRACT EVIDENCE (do NOT regress these keys):\n"
                                + render_validated_contract_notes(notes))
            if challenge_map: sections.append("CHALLENGE LEDGER (preserve FIXED invariants; resolve OPEN/REGRESSED):\n" + challenge_map[:1950])
            if regression_notes: sections.append("REVERTED REGRESSION ATTEMPTS (do NOT repeat):\n" + format_reverted_regression_notes(regression_notes, max_chars=1400))
            if latest_reverted: sections.append("LATEST REVERTED ATTEMPT WITNESS (do NOT confuse with baseline):\n" + latest_reverted)
            sections.append(f"BASELINE POLICY TO REPAIR:\n```python\n{baseline_source}\n```")
        return "\n\n".join(sections)

    @staticmethod
    def _is_non_repairable_system_fault(ev: ExecutionEvidence) -> bool:
        attr = ev.attribution or {}
        return ev.infra_failure or (attr.get("layer") in TriPathRouter.NON_REPAIRABLE_INFRA_LAYERS and not attr.get("auto_repair_eligible", True))

    def evolve(self, *, task_instruction: str | None = None, resume_git_rev: str | None = None) -> EvolutionOutcome:
        """Execute Stage-1 offline CaP evolution under `Objective` and `TriPathRouter` governance."""
        if not self.objective.envelope.allows_inner_loop_evolution:
            raise PermissionError(f"Stage-1 evolution forbidden on quarantined split `{self.objective.envelope.split_kind}`.")
        self._llm_call_count = 0
        self._active_run_id = f"evolve-{uuid4().hex}"
        save_recording = partial(self.traces.save_recording, evolve_run_id=self._active_run_id, split_kind=self.objective.envelope.split_kind)
        def wire_for(episode_tag):
            return (lambda row: self._on_wire({**row, "evolve_run_id": self._active_run_id, "episode_tag": episode_tag})) if self._on_wire else None
        run_start_idx = len(self.traces.llm_log_path.read_bytes().splitlines()) if self.traces.llm_log_path.is_file() else 0
        dev_tid, dev_seed = str(self.objective.envelope.dev_task_id or "default"), int(self.objective.envelope.dev_seed)
        verify_seeds = tuple(dict.fromkeys([dev_seed, *[int(s) for s in self.objective.envelope.verify_seeds]]))
        reg_cases = tuple(dict.fromkeys((str(t), int(s)) for t, s in self.objective.envelope.regression_cases))
        checkpoint_contract = self.world.discover_contract() if resume_git_rev else None
        resume_policy_source = read_stage1_checkpoint(self.workspace_dir, resume_git_rev, dev_tid, checkpoint_contract) if resume_git_rev else None
        rst0 = self.world.reset_episode(dev_tid, seed=dev_seed, require_episode_identity=self.objective.envelope.requires_multiseed_identity)
        instr = str(task_instruction if task_instruction is not None else rst0.get("instruction") or "").strip()
        contract = self.world.discover_contract(force=True)
        if resume_git_rev and contract != checkpoint_contract:
            resume_policy_source = read_stage1_checkpoint(self.workspace_dir, resume_git_rev, dev_tid, contract)
        # Stage-1 development exposure must be recorded for EVERY entry path (docs/self-improvement.md §5):
        # a direct engine call that skips the canonical runner must not leave a held-out receipt unverifiable.
        try:
            record_stage1_exposure(
                self.workspace_dir,
                exposure_domain=stage1_exposure_domain(self.world.driver, contract),
                task_seeds=[(dev_tid, dev_seed), *[(dev_tid, int(s)) for s in verify_seeds], *[(str(t), int(sd)) for t, sd in reg_cases]],
            )
        except Exception as exc:
            # Fail closed: an unrecorded development exposure would make every later held-out receipt unverifiable.
            raise RuntimeError(f"Stage-1 exposure manifest could not be recorded for {dev_tid}:s{dev_seed}: {exc}") from exc

        obs0 = self.world.read_initial_observation()
        cam_dir = self.workspace_dir / "recordings" / "camera_views" / self._active_run_id
        dev_init_views = self.world.capture_camera_views(cam_dir, f"init_{dev_tid}_s{dev_seed}_step0")
        dev_init_step = int((obs0.get("get_robot_state") or {}).get("step_id", 0)) if isinstance(obs0.get("get_robot_state"), Mapping) else 0
        dev_init_group: dict[str, Any] = {
            "task_id": dev_tid, "seed": dev_seed, "phase": "initial_after_reset", "step_id": dev_init_step,
            "instruction": instr, "observation": obs0, "camera_views": dev_init_views,
            "omitted_camera_views_reason": None if dev_init_views else "no_calibrated_image_resource_exposed",
        }
        session_base_main_sha = self.knowledge.get_main_head_sha() if hasattr(self.knowledge, "get_main_head_sha") else ""
        if self.knowledge.current_branch() == "main":
            br = self.knowledge.begin_session_branch(contract.execution_authority, dev_tid)
            self._log("GIT", f"Opened isolated EKB session branch `{br}`.")

        # Phase A: Bounded Active Exploration
        findings, empirical_traces, explore_coverage = [], [], []
        explore_rounds = max(0, int(self.objective.slos.max_explore_rounds))
        sim_resets_used = 1
        for r in range(1, explore_rounds + 1):
            probe_seed = verify_seeds[(r - 1) % len(verify_seeds)]
            r_rst = self.world.reset_episode(dev_tid, seed=probe_seed)
            sim_resets_used += 1
            r_instr = str(r_rst.get("instruction") or instr).strip()
            r_obs = self.world.read_initial_observation()
            views = self.world.capture_camera_views(cam_dir, f"explore_{dev_tid}_r{r}_s{probe_seed}_step0")
            e_prompt = self._build_explore_prompt(
                contract=contract, task_instruction=r_instr, round_idx=r, total_rounds=explore_rounds,
                obs=r_obs, prior_findings=findings, prior_coverage=explore_coverage, task_id=dev_tid, seed=probe_seed,
            )
            probe_src = self._invoke_llm(origin=f"explore_probe_r{r}", prompt=e_prompt, images=views)
            probe_src = self._ensure_ast_valid(probe_src, entry_fn="run_probe", origin=f"explore_probe_r{r}", iter_index=None)
            finding = self.runtime.execute_probe(probe_src, task_id=dev_tid, seed=probe_seed, round_idx=r, on_wire=wire_for(f"explore-{dev_tid}-r{r}-s{probe_seed}"))
            raw_trace = list(finding.get("mcp_trace") or ())
            if raw_trace:
                empirical_traces.append(raw_trace)
                explore_coverage.append(project_explore_coverage(raw_trace))
            prov = classify_probe_finding_provenance(probe_source=probe_src, finding=finding, mcp_trace=raw_trace, task_id=dev_tid, seed=probe_seed)
            compact_finding = {k: v for k, v in finding.items() if k != "mcp_trace"}
            prompt_finding: dict[str, Any] = {
                "round": r, "episode_scope": prov["episode_scope"], "methods_called": finding.get("methods_called") or [],
                "host_observations": prov["host_observations"], "trace_derived_values": prov["trace_derived_values"],
                "unresolved_observations": prov["unresolved_observations"],
                "limit_refusals": finding.get("limit_refusals") or [], "dry_run_refusals": finding.get("dry_run_refusals") or [],
            }
            if prov["unverified_probe_hypotheses"]:
                prompt_finding["excluded_unverified_hypothesis_keys"] = sorted(prov["unverified_probe_hypotheses"].keys())
            if prov["contradicted_probe_claims"]:
                prompt_finding["excluded_contradicted_claim_keys"] = sorted(prov["contradicted_probe_claims"].keys())
            findings.append(prompt_finding)
            self.knowledge.record_discovery_and_probe(
                embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
                mcp_tools_sha256=contract.mcp_tools_sha256, tools=self.world.policy_tools(), task_id=dev_tid,
                round_idx=r, probe_source=probe_src, finding=compact_finding, obs_snapshot=r_obs, seed=probe_seed,
                mcp_trace=raw_trace, split_kind=self.objective.envelope.split_kind,
            )
            save_recording(f"explore-{dev_tid}-r{r}-{self._llm_call_count}", {"task_id": dev_tid, "seed": probe_seed, "round": r, "call_id": self._llm_call_count, "episode_generation": self.world.episode_generation, "probe_source": probe_src, "finding": finding, "provenance": prov})

        # Phase B: Iterative CaP Synthesis, Governed Execution, Gate-2 Verification & Tri-Path Routing
        max_iters = max(1, int(self.objective.slos.max_evolution_iters))
        best_source: str | None = None
        best_evidence: ExecutionEvidence | None = None
        best_verdict: ObjectiveVerdict | None = None
        episode_snapshots: dict[str, dict[str, Any]] = {}
        broaden_after_scope_rejection, regression_notes, fault_history, iter_summaries, latest_reverted = set(), [], [], [], ""
        last_route: FeedbackRoute | None = None
        last_verdict: ObjectiveVerdict | None = None

        all_episodes, disc_probes, unresolved_sigs, latest_hyp_ledger = [], [], [], None
        # Restore the persisted equivalence-class ledger so FIXED invariants and REGRESSED history survive restarts.
        challenge_ledger = ChallengeLedger.load_json(self.workspace_dir / "runtime" / "challenge_ledger.json")
        stationary_history = {}
        scoped_history = ScopedRepairHistory(self.traces, save_recording, instr, self.objective)

        def _finish(conv: bool, ph: str, rt: FeedbackRoute, vd: ObjectiveVerdict, *, promo: dict[str, Any] | None = None, src: str | None = None, diag: str | None = None) -> EvolutionOutcome:
            return EvolutionOutcome(
                converged=conv, phase=ph, route=rt, final_verdict=vd, iterations_count=len(iter_summaries),
                llm_calls_count=self._llm_call_count, explore_rounds_completed=explore_rounds, world_contract=contract.to_dict(),
                promoted_skill=promo, best_policy_source=src, best_policy_sha256=None if src is None else digest(src),
                system_diagnosis_path=diag, iteration_summaries=tuple(iter_summaries),
                resource_usage=summarize_workspace_resource_usage(self.traces.llm_log_path, episodes=all_episodes, sim_resets=sim_resets_used, run_id=self._active_run_id, start_record_index=run_start_idx),
                discriminative_probes=tuple(disc_probes),
            )

        def _run_tracked_ep(src_code: str, *, tid: str, sd: int, org: str, req_id: bool, tag: str, it_idx: int) -> ExecutionEvidence:
            nonlocal sim_resets_used
            episode_tag = f"{tag}--{self._active_run_id}"
            sim_resets_used += 1
            try:
                ep_rst = self.world.reset_episode(tid, seed=sd, require_episode_identity=req_id)
            except Exception:
                ev_err = self.runtime.execute_episode(
                    src_code, task_id=tid, seed=sd, split_kind=self.objective.envelope.split_kind,
                    author_origin=org, require_episode_identity=req_id,
                    max_calls=self.objective.slos.max_mcp_calls_per_episode, run_tag=episode_tag, reset_before_exec=True,
                    on_wire=wire_for(episode_tag),
                )
                all_episodes.append(ev_err.to_dict())
                return ev_err
            ep_instr = str((instr if (tid == dev_tid and sd == dev_seed and task_instruction is not None) else ep_rst.get("instruction")) or "").strip()
            ep_obs0 = self.world.read_initial_observation()
            ep_v0 = self.world.capture_camera_views(cam_dir, f"{tag}_init_step0")
            ev_out = self.runtime.execute_episode(
                src_code, task_id=tid, seed=sd, split_kind=self.objective.envelope.split_kind,
                author_origin=org, instruction_override=ep_instr, reset_before_exec=False,
                require_episode_identity=req_id, max_calls=self.objective.slos.max_mcp_calls_per_episode, run_tag=episode_tag,
                on_wire=wire_for(episode_tag),
            )
            all_episodes.append(ev_out.to_dict())
            ep_obst = self.world.read_initial_observation() if (ev_out.ast_compliant and not ev_out.infra_failure) else {}
            ep_vt = self.world.capture_camera_views(cam_dir, f"{tag}_term_step{ev_out.physical_steps}") if (ev_out.ast_compliant and not ev_out.infra_failure) else []
            episode_snapshots[ev_out.evidence_id] = {
                "evidence_id": ev_out.evidence_id, "candidate_skill_sha256": ev_out.skill_sha256, "iter_index": it_idx,
                "task_id": ev_out.task_id, "seed": ev_out.seed, "instruction": ep_instr,
                "episode_generation": self.world.episode_generation, "identity_verified": ep_rst.get("identity_verified") is True,
                "initial": {"phase": "initial_after_reset", "step_id": 0, "observation": ep_obs0, "camera_views": ep_v0, "omitted_camera_views_reason": None if ep_v0 else "no_calibrated_image_resource_exposed"},
                "terminal": {"phase": "terminal_after_execution", "physical_steps": ev_out.physical_steps, "total_calls": ev_out.total_calls, "observation": ep_obst, "camera_views": ep_vt, "omitted_camera_views_reason": None if ep_vt else "no_calibrated_image_resource_exposed"},
            }
            return ev_out

        for it in range(max_iters):
            if it == 0 and resume_policy_source:
                origin, cand_src = "llm_resume", resume_policy_source
            else:
                origin = "llm_compile" if best_source is None else "llm_repair"
                bound_views: list[Path] = []
                img_manifest: list[dict[str, Any]] = []
                unbound_reason: str | None = dev_init_group["omitted_camera_views_reason"]
                for pv in dev_init_views:
                    bound_views.append(pv)
                    img_manifest.append({"image_index": len(bound_views), "file": pv.name, "role": "primary_dev_initial", "task_id": dev_tid, "seed": dev_seed, "phase": "initial_after_reset", "step_id": dev_init_step})
                rep_snap: dict[str, Any] | None = None
                if best_source is not None and best_evidence is not None:
                    cand_snap = episode_snapshots.get(best_evidence.evidence_id)
                    if cand_snap is not None and cand_snap.get("candidate_skill_sha256") == best_evidence.skill_sha256:
                        rep_snap = cand_snap
                        is_cross = (best_evidence.task_id, best_evidence.seed) != (dev_tid, dev_seed)
                        for phase in (("initial", "terminal") if is_cross else ("terminal",)):
                            timing = {"phase": "initial_after_reset", "step_id": 0} if phase == "initial" else {"phase": "terminal_after_execution", "physical_steps": best_evidence.physical_steps}
                            for pv in rep_snap[phase]["camera_views"]:
                                bound_views.append(pv)
                                img_manifest.append({**timing, "image_index": len(bound_views), "file": pv.name, "role": f"repair_target_{phase}", "task_id": best_evidence.task_id, "seed": best_evidence.seed, "evidence_id": best_evidence.evidence_id, "candidate_skill_sha256": best_evidence.skill_sha256})
                        if not rep_snap["terminal"]["camera_views"]:
                            unbound_reason = rep_snap["terminal"]["omitted_camera_views_reason"]
                    else:
                        unbound_reason = "no_bound_episode_snapshot_for_repair_evidence"
                cmap = challenge_ledger.render_prompt_map()
                if cmap and best_evidence is not None:
                    d_hit = next((challenge_ledger.diff_parent_child(ch["challenge_id"]) for ch in challenge_ledger.list_challenges() if ch["status"] in ("OPEN", "REGRESSED") and "first_diverged_index" in challenge_ledger.diff_parent_child(ch["challenge_id"])), None)
                    if d_hit:
                        diff_ln = f"\nPARENT->CHILD DIFF ({d_hit['challenge_id']} {d_hit['case_id']} {str(d_hit['parent_evidence_id']).split('--')[0]}->{str(d_hit['child_evidence_id']).split('--')[0]}): step_idx={d_hit['first_diverged_index']} fields={d_hit['diff_fields']}"
                        if len(cmap) + len(diff_ln) <= 1950: cmap += diff_ln
                p_prompt = self._build_policy_prompt(contract=contract, task_instruction=instr, obs=obs0, findings=findings, empirical_traces=empirical_traces, baseline_source=best_source, baseline_evidence=best_evidence, regression_notes=regression_notes, dev_init_group=dev_init_group, repair_snapshot=rep_snap, image_manifest=img_manifest, unbound_image_reason=unbound_reason, hypothesis_ledger=latest_hyp_ledger, discriminative_probes=disc_probes, challenge_map=cmap, latest_reverted=latest_reverted)
                if self._last_prompt_evidence_incomplete and last_route is not None and last_verdict is not None:
                    save_recording(f"evidence-incomplete-{dev_tid}-it{it}", {"evidence_incomplete": True, "iter_index": it, "evidence_id": best_evidence.evidence_id if best_evidence else None, "task_id": best_evidence.task_id if best_evidence else dev_tid, "seed": best_evidence.seed if best_evidence else dev_seed, "candidate_sha256": None if best_source is None else digest(best_source)})
                    return _finish(False, "stopped_evidence_incomplete", last_route, last_verdict, src=best_source)
                target_path = getattr(self, "_repair_target_path", None) if origin == "llm_repair" else None
                if target_path and digest(best_source) in broaden_after_scope_rejection:
                    target_path = None
                    p_prompt += "\nA previous edit required changes outside the selected definition. Submit a full repair preserving established contracts."
                if prior := scoped_history.previous(best_evidence, target_path, disc_probes, findings):
                    iter_summaries[-1]["scoped_repair_successor"] = prior
                    p_prompt += "\nPrevious development repair (unverified): " + json.dumps(prior)
                    if prior["repeat"]:
                        return _finish(False, "stopped_unresolved_uncertainty", replace(last_route, reason="Same scoped repair lacks distinguishing evidence.", allow_code_evolution=False, halt_evolution_loop=True), last_verdict, src=best_source)
                if target_path:
                    p_prompt += (f"\nSCOPED REPAIR: Return only the definition of {target_path}, preserving its signature. "
                                 "The engine retains all code outside it. Put any new private-to-this-repair helpers inside that definition.")
                try:
                    raw_cand = self._invoke_llm(origin=origin, prompt=p_prompt, iter_index=it, images=bound_views, baseline_source=best_source, target_path=target_path)
                    origin = self._last_llm_origin
                    cand_src = self._ensure_ast_valid(raw_cand, entry_fn="run_policy", origin=origin, iter_index=it, baseline_source=best_source, target_path=target_path)
                except _RepairScopeMismatch:
                    broaden_after_scope_rejection.add(digest(best_source))
                    regression_notes.append(f"iter_{it}: lexical repair for {target_path} did not preserve its parent scope.")
                    continue

            dev_ev = _run_tracked_ep(
                cand_src, tid=dev_tid, sd=dev_seed, org=origin,
                req_id=self.objective.envelope.requires_multiseed_identity, tag=f"s1-{dev_tid}-it{it}-s{dev_seed}", it_idx=it,
            )
            if dev_ev.mcp_trace:
                empirical_traces.append(dev_ev.mcp_trace)
                _, ledger = self._format_empirical_budget_note([dev_ev.mcp_trace], self.world.policy_tools())
                t_stats = ledger.get("tools") or ledger.get("tool_stats")
                if isinstance(t_stats, Mapping):
                    self.knowledge.record_empirical_calibration(
                        embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
                        mcp_tools_sha256=contract.mcp_tools_sha256, step_stats_by_tool=t_stats,
                        split_kind=self.objective.envelope.split_kind, evidence_id=dev_ev.evidence_id,
                    )

            evidence_batch: list[ExecutionEvidence] = [dev_ev]
            by_case: dict[tuple[str, int], ExecutionEvidence] = {(dev_tid, dev_seed): dev_ev}
            overlapping_cases: list[str] = []
            gate2_aborted_on_infra = False
            if dev_ev.task_passed and not self._is_non_repairable_system_fault(dev_ev) and (len(verify_seeds) > 1 or reg_cases):
                for vs in verify_seeds:
                    if (dev_tid, vs) in by_case:
                        continue
                    g2_ev = _run_tracked_ep(cand_src, tid=dev_tid, sd=vs, org=origin, req_id=True, tag=f"s1-g2-{dev_tid}-it{it}-s{vs}", it_idx=it)
                    evidence_batch.append(g2_ev); by_case[(dev_tid, vs)] = g2_ev
                    if self._is_non_repairable_system_fault(g2_ev):
                        gate2_aborted_on_infra = True; break
                if not gate2_aborted_on_infra:
                    for r_tid, r_seed in reg_cases:
                        if (r_tid, r_seed) in by_case:
                            overlapping_cases.append(f"{r_tid}:s{r_seed}"); continue
                        reg_ev = _run_tracked_ep(cand_src, tid=r_tid, sd=r_seed, org=origin, req_id=True, tag=f"s1-reg-{r_tid}-it{it}-s{r_seed}", it_idx=it)
                        evidence_batch.append(reg_ev); by_case[(r_tid, r_seed)] = reg_ev
                        if self._is_non_repairable_system_fault(reg_ev):
                            gate2_aborted_on_infra = True; break

            verdict = self.objective.evaluate(
                evidence_batch, author_origin=origin, iter_index=it,
                baseline_passed_cases=tuple(f"{task}:{seed}" for task, seed in reg_cases),
                required_verify_cases=tuple(f"{dev_tid}:{s}" for s in verify_seeds),
            )
            passed_dev_seeds = sorted({e.seed for e in evidence_batch if e.task_id == dev_tid and e.seed in verify_seeds and e.task_passed})
            reg_ev_rows = [by_case[rc] for rc in reg_cases if rc in by_case]
            reg_failed = [f"{e.task_id}:s{e.seed}" for e in reg_ev_rows if not e.task_passed]
            reg_passed = sum(1 for e in reg_ev_rows if e.task_passed)
            reg_summary: dict[str, Any] | None = (
                {
                    "all_passed": (len(passed_dev_seeds) == len(verify_seeds)) and (len(reg_ev_rows) == len(reg_cases)) and (len(reg_failed) == 0),
                    "passed": reg_passed, "total": len(reg_cases), "failed_tasks": reg_failed,
                    "verified_seeds": passed_dev_seeds, "required_seeds": list(verify_seeds),
                    **({"overlapping_cases": overlapping_cases} if overlapping_cases else {}),
                }
                if (len(verify_seeds) > 1 or reg_cases) else None)

            fail_ev = next((e for e in evidence_batch if not e.task_passed), dev_ev)
            has_batch_infra = any(e.infra_failure for e in evidence_batch if not e.task_passed)
            if not verdict.satisfied and dev_ev.task_passed and not has_batch_infra:
                failed_cases = [f"{e.task_id}:s{e.seed}" for e in evidence_batch if not e.task_passed]
                fail_attr = {
                    "layer": "policy",
                    "code": "gate2_multiseed_or_regression_failed" if failed_cases else "objective_slo_or_veto_gap",
                    "recommended_owner": "sira_policy", "auto_repair_eligible": True,
                    "summary": (
                        f"Gate 2 blocked promotion to main: failed {failed_cases} (passing seeds={passed_dev_seeds})."
                        if failed_cases else f"Objective unsatisfied: vetoes={list(verdict.hard_veto_violations)}, gaps={list(verdict.slo_gaps)}"
                    ),
                }
            else:
                fail_attr = dict(fail_ev.attribution)

            scoped = probe_contact_request_scope(self, fail_ev, episode_snapshots.get(fail_ev.evidence_id) or {}, disc_probes, save_recording, wire_for(fail_ev.evidence_id)) if len(evidence_batch) == 1 else None
            route = self.router.route([replace(fail_ev, attribution=scoped) if scoped else fail_ev, *(e for e in evidence_batch if e is not fail_ev)],
                                      verdict, self.objective, iter_index=it, prior_fault_signatures=fault_history)
            regressed_cids = challenge_ledger.record_batch(evidence_batch, iter_index=it, repair_scope=str(analyze_policy_subroutines(cand_src, (str(fail_attr.get("code") or ""),)).get("repair_scope") or ""))
            if regressed_cids: regression_notes.append(f"iter_{it} regressed previously FIXED challenges {regressed_cids} ({fail_ev.task_id}:s{fail_ev.seed}).")
            challenge_ledger.save_json(self.workspace_dir / "runtime" / "challenge_ledger.json")
            git_sha = self.knowledge.record_policy_iteration(
                embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
                mcp_tools_sha256=contract.mcp_tools_sha256, task_id=dev_tid, iter_index=it, origin=origin,
                source=cand_src, attribution=None if verdict.satisfied else fail_attr, passed=verdict.satisfied,
                split_kind=self.objective.envelope.split_kind, evidence_id=fail_ev.evidence_id,
            )

            def _promote_cand(v_res: Mapping[str, Any]) -> dict[str, Any]:
                return self.knowledge.promote_verified_skill_to_main(
                    embodiment_id=contract.execution_authority, evidence_source=contract.evidence_source,
                    mcp_tools_sha256=contract.mcp_tools_sha256, urdf_sha256=contract.urdf_sha256,
                    task_id=dev_tid, task_instruction=instr, policy_source=cand_src, verify_result=v_res,
                    verified_seeds=tuple(passed_dev_seeds), min_verified_seeds=len(verify_seeds),
                    human_interventions=0, regression_summary=reg_summary, author_origin=origin,
                    charter_satisfied=verdict.satisfied, verify_llm_lineage=True, tools=self.world.policy_tools(),
                    expected_main_sha=session_base_main_sha or None,
                )

            honest_vres = {**dict(dev_ev.verifier_result), "passed": bool(dev_ev.task_passed)}
            promo_attempt = (
                _promote_cand(honest_vres)
                if (dev_ev.task_passed and bool(passed_dev_seeds) and not has_batch_infra and verdict.hard_veto_passed and sum(e.human_interventions for e in evidence_batch) == 0 and origin != "manual_edit")
                else None
            )
            iter_summaries.append({
                "iter_index": it, "origin": origin, "source": cand_src, "source_sha256": digest(cand_src),
                "satisfied": verdict.satisfied, "passed_episodes": verdict.passed_episodes, "total_episodes": verdict.total_episodes,
                "mean_score_100": verdict.mean_score_100, "physical_steps": verdict.total_physical_steps, "route_path": route.path,
                "attribution": fail_attr if not verdict.satisfied else {"layer": "none", "code": "passed"},
                "attribution_tag": f"{route.attribution_layer}/{route.attribution_code}", "promotion": promo_attempt, "git_commit": git_sha,
            })
            self._log("EVOLVE", f"iter_{it} ({origin}) -> {'SATISFIED' if verdict.satisfied else route.path} [{route.attribution_layer}/{route.attribution_code}] ({verdict.passed_episodes}/{verdict.total_episodes} eps, steps={verdict.total_physical_steps})")

            last_route, last_verdict = route, verdict
            if route.path == PATH_OBJECTIVE_SATISFIED and dev_ev.task_passed and len(passed_dev_seeds) == len(verify_seeds):
                promo = promo_attempt or _promote_cand({**honest_vres, "score_100": verdict.mean_score_100})
                iter_summaries[-1]["promotion"] = promo
                if not bool(promo.get("promoted")):
                    return _finish(False, str(promo.get("stage") or "parent_ref_conflict"), route, verdict, promo=promo, src=cand_src)
                self._log("GIT", f"Promoted verified skill -> `main` ({promo.get('policy_version')}, commit={promo.get('commit')}).")
                return _finish(True, "verified", route, verdict, promo=promo, src=cand_src)

            reverted_this_iter = False
            if best_verdict is None or verdict.progress_rank > best_verdict.progress_rank:
                best_source, best_evidence, best_verdict, latest_reverted = cand_src, fail_ev, verdict, ""
                stationary_history.pop("revert_streak", None)
            else:
                reverted_this_iter = True
                if origin == "llm_subroutine_repair":
                    recorded = verdict.progress_rank == best_verdict.progress_rank and scoped_history.record_tie(best_evidence, fail_ev, target_path, cand_src)
                    if not recorded and route.path == PATH_1_POLICY_EVOLUTION and (broaden_note := scoped_history.should_broaden(best_evidence, fail_ev, target_path, cand_src)):
                        broaden_after_scope_rejection.add(digest(best_source)); regression_notes.append(f"iter_{it} {broaden_note}")
                why = "tied without verifiable progress" if verdict.progress_rank == best_verdict.progress_rank else "regressed"
                regression_notes.append(f"iter_{it} candidate sha={digest(cand_src)[:12]} ({fail_ev.task_id}:s{fail_ev.seed}, receipt=sira-evidence-{fail_ev.evidence_id}.json) {why} ({route.attribution_layer}/{route.attribution_code}, score={verdict.mean_score_100}, phys_steps={verdict.total_physical_steps}, act_refusals={verdict.total_actuation_refusals}, detail={str(fail_attr.get('summary') or '')[:180]}); kept baseline sha={digest(best_source)[:12] if best_source else 'none'}.")
                if best_source is not None and best_evidence is not None:
                    latest_reverted = build_reverted_attempt_witness(best_source, best_evidence, cand_src, fail_ev, iter_index=it, why=why)

            p_lim = max(1, max(2, int(self.objective.slos.stagnation_patience)) - 1)
            regressed_ambig = (route.path == PATH_2_SYSTEM_DIAGNOSIS and route.attribution_code == "target_label_ambiguity" and not has_batch_infra and best_evidence is not None and best_verdict is not None and verdict.progress_rank < best_verdict.progress_rank and (best_evidence.task_id, best_evidence.seed) == (fail_ev.task_id, fail_ev.seed) and (best_evidence.attribution or {}).get("code") != "target_label_ambiguity" and (it + 1) < max_iters and not (len(fault_history) >= p_lim and all(s == ("perception", "target_label_ambiguity") for s in fault_history[-p_lim:])))
            if not regressed_ambig and (route.path == PATH_2_SYSTEM_DIAGNOSIS or route.halt_evolution_loop or route.path != PATH_1_POLICY_EVOLUTION):
                diag_path = save_recording(f"system-diagnosis-{route.system_diagnosis.diagnosis_id}", route.system_diagnosis.to_dict()).as_posix() if route.system_diagnosis is not None else None
                return _finish(False, "system_diagnosis" if route.path == PATH_2_SYSTEM_DIAGNOSIS else "attributed", route, verdict, src=best_source, diag=diag_path)

            fault_history.append((route.attribution_layer, route.attribution_code))
            if it + 1 < max_iters:
                target_ev = best_evidence or fail_ev
                snap = episode_snapshots.get(target_ev.evidence_id) or {}
                def observation_cursor(phase):
                    return ((snap.get(phase, {}).get("observation") or {}).get("es_get_scene_summary") or {}).get("cursor")
                latest_hyp_ledger = build_failure_hypothesis_ledger(target_ev, self.world.policy_tools(),
                    initial_cursor=observation_cursor("initial"), terminal_cursor=observation_cursor("terminal"))
                cand_hyp = latest_hyp_ledger if target_ev is fail_ev else build_failure_hypothesis_ledger(fail_ev, self.world.policy_tools())
                u_sig = str(latest_hyp_ledger.get("uncertainty_signature") or "")
                enabled = self.objective.slos.enable_discriminative_probe
                exhausted = not enabled or sum(bool(p.get("probe_executed")) for p in disc_probes) >= self.objective.slos.max_discriminative_probes
                if exhausted:
                    comparable = fail_ev if cand_hyp.get("probe_decision") == "eligible_for_discriminative_probe" else {}
                    repeated = repeated_stationary_clearance(comparable, stationary_history, [(e.task_id, e.seed, e.task_passed, e.score_100) for e in evidence_batch])
                    if repeated:
                        iter_summaries[-1]["unresolved_repetition"] = repeated
                        halted = replace(route, reason=repeated["reason"], allow_code_evolution=False, halt_evolution_loop=True)
                        return _finish(False, "stopped_unresolved_uncertainty", halted, verdict, src=best_source)
                if reverted_this_iter and best_source is not None:
                    stag = track_repeated_revert_stagnation(digest(best_source), fail_ev, route, stationary_history, patience=self.objective.slos.stagnation_patience, objective_results=[(e.task_id, e.seed, bool(e.task_passed)) for e in evidence_batch])
                    if stag:
                        iter_summaries[-1]["stagnation_escalation"] = stag
                        return _finish(False, "stopped_unresolved_uncertainty", replace(route, reason=stag["reason"], allow_code_evolution=False, halt_evolution_loop=True), verdict, src=best_source)
                if enabled and (p_dec := latest_hyp_ledger.get("probe_decision")):
                    if p_dec == "unresolved_target_evidence":
                        # The returned target is not one of the queried targets and is not current: no root cause is
                        # established, so neither a read-only probe nor a policy repair can be built on it (sira-0pd).
                        return _finish(False, "stopped_unresolved_uncertainty",
                                       replace(route, reason="unresolved_target_evidence",
                                               allow_code_evolution=False, halt_evolution_loop=True),
                                       verdict, src=best_source)
                    if p_dec == "unresolved_identity_ambiguity":
                        # A pre-contact identity pause with no engagement: no read-only probe can supply the missing
                        # identity evidence and a policy repair cannot resolve it either, so the honest disposition is
                        # to stop unresolved instead of churning repairs on inapplicable hypotheses (sira-zgu, J/K).
                        return _finish(False, "stopped_unresolved_uncertainty",
                                       replace(route, reason="unresolved_identity_ambiguity",
                                               allow_code_evolution=False, halt_evolution_loop=True),
                                       verdict, src=best_source)
                    if p_dec == "eligible_for_discriminative_probe" and not exhausted:
                        generation = snap.get("episode_generation")
                        binding = {
                            "evidence_id": target_ev.evidence_id, "skill_sha256": target_ev.skill_sha256,
                            "task_id": target_ev.task_id, "seed": target_ev.seed, "episode_generation": generation,
                        }
                        latest_hyp_ledger["terminal_binding"] = binding
                        dp_src, dp_find, dp_prov = None, {}, {}
                        live = (target_ev is evidence_batch[-1] and snap.get("identity_verified")
                                and generation == self.world.episode_generation)
                        if live:
                            dp_prompt = build_discriminative_probe_prompt(
                                system_prompt=UNIVERSAL_CAP_SYSTEM_PROMPT, tools_block=format_mcp_tools_for_prompt([
                                    t for t in self.world.policy_tools() if (t.get("annotations") or {}).get("readOnlyHint") is True
                                ]), robo_summary=ROBO_STD_API_SUMMARY, task_instruction=snap["instruction"],
                                task_id=target_ev.task_id, seed=target_ev.seed, ledger=latest_hyp_ledger,
                            )
                            dp_src = self._ensure_ast_valid(self._invoke_llm(origin=f"discriminative_probe_it{it}", prompt=dp_prompt, iter_index=it), entry_fn="run_probe", origin=f"discriminative_probe_it{it}", iter_index=it)
                            if generation == self.world.episode_generation:
                                dp_find = self.runtime.execute_probe(dp_src, task_id=target_ev.task_id, seed=target_ev.seed, round_idx=explore_rounds + len(disc_probes) + 1, max_calls=12, read_only=True, on_wire=wire_for(target_ev.evidence_id))
                                if generation == self.world.episode_generation:
                                    dp_find["terminal_binding"] = binding
                                    dp_prov = classify_probe_finding_provenance(probe_source=dp_src, finding=dp_find, mcp_trace=dp_find.get("mcp_trace") or (), task_id=target_ev.task_id, seed=target_ev.seed)
                        dp_out = evaluate_discriminative_probe_outcome(latest_hyp_ledger, dp_find, dp_prov)
                        disc_probes.append(dp_out)
                        save_recording(f"discriminative-probe-{target_ev.task_id}-it{it}", {"iter_index": it, **binding, "ledger": latest_hyp_ledger, "probe_source": dp_src, "finding": dp_find, "evaluation": dp_out})
                        if dp_out["resolution_status"] == "remains_unresolved" and dp_out["probe_executed"]:
                            halted = replace(route, reason=dp_out["unresolved_reason"], allow_code_evolution=False, halt_evolution_loop=True)
                            return _finish(False, "stopped_unresolved_uncertainty", halted, verdict, src=best_source)
                        if dp_out["resolution_status"] == "remains_unresolved" and u_sig: unresolved_sigs.append(u_sig)
                    elif p_dec == "unresolved_no_discriminative_tool" and u_sig:
                        unresolved_sigs.append(u_sig)
                        return _finish(False, "stopped_unresolved_uncertainty", route, verdict, src=best_source)
                if u_sig and unresolved_sigs.count(u_sig) >= 2:
                    return _finish(False, "stopped_unresolved_uncertainty", route, verdict, src=best_source)

        assert last_verdict is not None and last_route is not None
        return _finish(False, "attributed", last_route, last_verdict, src=best_source)
