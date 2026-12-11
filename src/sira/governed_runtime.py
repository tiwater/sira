"""First-Class Domain Primitive 5: `GovernedRuntime` (Online `0`-LLM Safety & Transactional Hypervisor).

Pure Python stdlib, strictly embodiment- and domain-agnostic (`AGENTS.md` §1.3, `docs/architecture.md` §0.1).
Executes frozen or candidate CaP skills (`run_policy(mcp, params)`) and bounded diagnostic probes (`run_probe(mcp)`)
with ZERO LLM imports or calls, enforcing:
  1. Post-reset contract & URDF drift verification (`expected_contract`) BEFORE preflight or actuation
  2. Fail-closed AST & live post-reset MCP JSON-Schema preflight (`check_mcp_policy_ast`)
  3. Strict privilege isolation (`params` receives ONLY `{"instruction": ...}` — zero `task_id` or `seed`)
  4. SQLite WAL `Intent-Before-Dispatch` journaling & intent-keyed duplicate non-idempotent guard (`GovernedMcpProxy`)
  5. Path-0 `query_command_status` reconciliation gate on `status == "unknown"`
  6. Typed separation of read-only dry-run `preview_motion` refusals from physical actuation `limit_refusals` (`sira-sz3`)
  7. Immutable `ExecutionEvidence` emission (explicitly `unverified` / `task_passed=False` when `verify_after_exec=False`)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from .attribution import classify_mcp_execution
from .embodied_world import EmbodiedWorld, WorldContractDigest
from .execution_evidence import ExecutionEvidence
from .knowledge_base import ExecutableKnowledgeBase
from .mcp_protocol import check_mcp_contract_compatibility
from .sandbox import (
    AST_CHECKER_BUILD,
    CancellationToken,
    ExecutionAbortedError,
    GovernedMcpProxy,
    GovernedSkillInvoker,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)
from .self_audit import build_causal_episode_digest, profile_mcp_trace


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_episode_score_100(verify_res: Mapping[str, Any], passed: bool) -> float:
    """Extract normalized [0, 100] episode score from verifier metrics (`pbw`, `score_100`, `native_score_100`) or pass/fail verdict."""
    for src in (verify_res, verify_res.get("metrics") if isinstance(verify_res.get("metrics"), Mapping) else {}):
        if not isinstance(src, Mapping):
            continue
        pbw = src.get("pbw")
        if isinstance(pbw, (int, float)) and not isinstance(pbw, bool):
            val = float(pbw)
            return round(val * 100.0 if val <= 1.0001 else val, 2)
        for key in ("score_100", "native_score_100"):
            sc = src.get(key)
            if isinstance(sc, (int, float)) and not isinstance(sc, bool):
                return round(float(sc), 2)
    return 100.0 if passed else 0.0


def _check_contract_drift(
    live: WorldContractDigest,
    expected: WorldContractDigest | Mapping[str, Any],
    *,
    live_tools: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    exp_d = expected.to_dict() if hasattr(expected, "to_dict") else dict(expected)
    drifts: list[str] = []
    for field_name in ("execution_authority", "urdf_sha256", "evidence_source"):
        exp_val = str(exp_d.get(field_name) or "")
        live_val = str(getattr(live, field_name, "") or "")
        if exp_val and live_val != exp_val:
            drifts.append(f"{field_name}: expected {exp_val[:16]!r}, post-reset live {live_val[:16]!r}")
    exp_sha = str(exp_d.get("mcp_tools_sha256") or "")
    has_exp_contracts = isinstance(exp_d.get("mcp_tool_contracts"), Mapping) and bool(exp_d.get("mcp_tool_contracts"))
    if exp_sha or has_exp_contracts:
        if live_tools:
            compat = check_mcp_contract_compatibility(
                exp_d, live_tools, expected_sha=exp_sha,
                expected_version=exp_d.get("mcp_contract_version"),
            )
            if not compat.get("compatible"):
                drifts.extend(str(r) for r in (compat.get("reasons") or ["mcp_contract_incompatible"]))
        elif exp_sha and str(live.mcp_tools_sha256 or "")[: len(exp_sha)] != exp_sha[: len(str(live.mcp_tools_sha256 or ""))]:
            drifts.append(f"mcp_tools_sha256: expected {exp_sha[:16]!r}, post-reset live {str(live.mcp_tools_sha256)[:16]!r}")
    return drifts


class GovernedRuntime:
    """First-class `0`-LLM online execution & transactional safety kernel."""

    def __init__(
        self,
        world: EmbodiedWorld,
        *,
        journal_path: Path,
        recordings_dir: Path | None = None,
        knowledge: ExecutableKnowledgeBase | None = None,
    ) -> None:
        self.world = world
        self.journal_path = Path(journal_path)
        self.recordings_dir = None if recordings_dir is None else Path(recordings_dir)
        self.knowledge = knowledge

    def preflight(self, source: str, *, entry_fn: str = "run_policy") -> dict[str, Any]:
        """Run deterministic AST + live MCP JSON-Schema preflight without touching physical actuators."""
        policy_tools = self.world.policy_tools()
        gate = check_mcp_policy_ast(
            source,
            allowed_tools=[str(t["name"]) for t in policy_tools],
            entry_fn=entry_fn,
            tools=policy_tools,
        )

        return {**gate, "ast_checker_build": dict(AST_CHECKER_BUILD)}

    def _build_skill_invoker(
        self,
        proxy: GovernedMcpProxy,
        policy_tools: list[dict[str, Any]],
        contract: WorldContractDigest,
    ) -> GovernedSkillInvoker | None:
        if self.knowledge is None:
            return None
        mounted = self.knowledge.load_active_skills(
            current_embodiment=contract.execution_authority,
            current_tools_sha=contract.mcp_tools_sha256,
            current_evidence=contract.evidence_source,
            current_urdf_sha=contract.urdf_sha256 or None,
            current_tools=policy_tools,
        )
        if not mounted:
            return None
        return GovernedSkillInvoker(
            skills_by_name=mounted,
            proxy=proxy,
            allowed_tools=[str(t["name"]) for t in policy_tools],
            tools=policy_tools,
        )

    def execute_episode(
        self,
        source: str,
        *,
        task_id: str,
        seed: int = 0,
        split_kind: str = "seen_dev",
        author_origin: str = "frozen_compiled",
        entry_fn: str = "run_policy",
        expected_contract: WorldContractDigest | Mapping[str, Any] | None = None,
        instruction_override: str | None = None,
        reset_before_exec: bool = True,
        require_episode_identity: bool = False,
        verify_after_exec: bool = True,
        max_calls: int = 800,
        run_tag: str | None = None,
        persist_recording: bool = True,
        cancel_token: CancellationToken | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
        on_step_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> ExecutionEvidence:
        """Execute ONE episode strictly under post-reset contract verification + AST sandbox + SQLite WAL (`0` LLM calls)."""
        def finish(evidence: ExecutionEvidence) -> ExecutionEvidence:
            if persist_recording and self.recordings_dir is not None:
                evidence.write_json(self.recordings_dir)
            return evidence

        skill_sha = _sha256_text(source)
        def infrastructure_failure(code, detail, owner, contract, summary=None):
            return finish(ExecutionEvidence(
                evidence_id=ev_id, task_id=tid, seed=sd, split_kind=split_kind, skill_sha256=skill_sha,
                author_origin=author_origin, world_contract=contract.to_dict(), infra_failure=True,
                verifier_result={"passed": False, "infra_failure": True, "detail": detail},
                attribution={"layer": "infrastructure", "code": code, "recommended_owner": owner,
                             "auto_repair_eligible": False, "summary": summary or detail},
                runtime_error=detail,
            ))

        scored_input = bool(require_episode_identity or split_kind != "seen_dev")
        if scored_input and not (type(task_id) is str and bool(task_id.strip()) and type(seed) is int):
            err_msg = f"RuntimeError: Scored episode execution requires strictly typed (str, int) identity before reset, got ({task_id!r}, {seed!r})"
            ev_id = f"{run_tag or 'invalid'}-{time.time_ns()}"
            tid = task_id.strip() if type(task_id) is str and task_id.strip() else str(task_id or "invalid")
            sd = seed if type(seed) is int else -1
            return infrastructure_failure("episode_reset_failed", err_msg, "host_driver_or_verifier", self.world.discover_contract())
        tid = task_id.strip() if type(task_id) is str and task_id.strip() else str(task_id or "default")
        sd = seed if type(seed) is int else int(seed)
        tag = str(run_tag or f"{tid}-s{sd}-{time.time_ns()}")
        ev_id = f"{tag}-{time.time_ns()}"

        # 1. Reset episode FIRST so post-reset embodiment/URDF/tool state is authoritative before preflight or actuation.
        instruction = str(instruction_override or self.world.last_instruction or "").strip()
        if reset_before_exec:
            try:
                rst = self.world.reset_episode(tid, seed=sd, require_episode_identity=require_episode_identity)
                instruction = str(rst.get("instruction") or instruction).strip()
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                return infrastructure_failure("episode_reset_failed", err_msg, "host_driver_or_verifier",
                                              self.world.discover_contract(), f"Episode reset failed for {tid}:s{sd}: {err_msg}")

        # 2. Discover authoritative post-reset contract & verify against frozen `expected_contract` BEFORE any dispatch.
        contract = self.world.discover_contract(force=True)
        policy_tools = self.world.policy_tools()
        if expected_contract is not None:
            drifts = _check_contract_drift(contract, expected_contract, live_tools=policy_tools)
            if drifts:
                drift_msg = f"Post-reset contract/kinematics drift blocked execution: {'; '.join(drifts)}"
                return infrastructure_failure("post_reset_contract_drift", drift_msg, "embodied_world_contract", contract)

        # 3. Run AST + post-reset MCP schema preflight fail-closed.
        ast_gate = self.preflight(source, entry_fn=entry_fn)
        if not ast_gate.get("compliant"):
            violations = tuple(str(v) for v in (ast_gate.get("violations") or ast_gate.get("issues") or ()))
            attr = classify_mcp_execution(
                ast_check=ast_gate,
                proxy=None,
                verify_result={"passed": False, "detail": "AST preflight rejected policy"},
                runtime_error=f"ast_rejected: {list(violations)}",
            )
            ev = ExecutionEvidence(
                evidence_id=ev_id,
                task_id=tid,
                seed=sd,
                split_kind=split_kind,
                skill_sha256=skill_sha,
                author_origin=author_origin,
                world_contract=contract.to_dict(),
                ast_compliant=False,
                ast_checker_build=ast_gate["ast_checker_build"],
                ast_violations=violations,
                task_passed=False,
                score_100=0.0,
                verifier_result={"passed": False, "detail": "AST preflight rejected policy"},
                attribution=attr,
                runtime_error=f"ast_rejected: {list(violations)}",
            )
            return finish(ev)

        # 4. Execute under GovernedMcpProxy + post-reset contract-filtered dependency skills.
        proxy = GovernedMcpProxy(
            self.world.mcp_client,
            policy_tools,
            journal_path=self.journal_path,
            run_tag=tag,
            max_calls=max(1, int(max_calls)),
            block_actuation_on_pending_unknown=True,
            cancel_token=cancel_token,
            on_wire=on_wire,
            on_step_event=on_step_event,
        )
        skill_invoker = self._build_skill_invoker(proxy, policy_tools, contract)

        # Privilege-free params: ONLY natural-language `instruction` (ZERO `task_id` or `seed` leakage!)
        clean_params: dict[str, Any] = {"instruction": instruction}
        aborted = False
        try:
            ret_val, runtime_err = execute_sandboxed_python(
                source,
                proxy,
                entry_fn=entry_fn,
                params=clean_params,
                skill_invoker=skill_invoker,
            )
        except ExecutionAbortedError as abort_exc:
            aborted = True
            ret_val = None
            runtime_err = str(abort_exc)

        if verify_after_exec and not aborted:
            verify_res = self.world.verify_episode(tid)
        elif aborted:
            verify_res = {"passed": False, "status": "aborted", "detail": "Execution aborted"}
        else:
            verify_res = {
                "passed": False,
                "status": "unverified",
                "detail": "Verification skipped (unverified diagnostic run)",
            }

        infra_fail = bool(verify_res.get("infra_failure") or getattr(proxy, "output_contract_violations", None))
        attr = classify_mcp_execution(
            ast_check=ast_gate, proxy=proxy, verify_result=verify_res,
            runtime_error=runtime_err, aborted=aborted, policy_return=ret_val,
        )
        if infra_fail and attr.get("layer") == "policy":
            attr = {
                "layer": "infrastructure",
                "code": "verifier_unavailable",
                "recommended_owner": "host_driver_or_verifier",
                "auto_repair_eligible": False,
                "summary": str(verify_res.get("detail") or "Episode verifier reported infrastructure failure"),
            }

        dup_count = int(proxy.duplicate_non_idempotent_count)
        unreconciled = bool(
            proxy.pending_unknown
            or (proxy.unknown_events_observed > 0 and not proxy.queried_after_unknown)
        )
        passed = (
            bool(verify_after_exec)
            and bool(verify_res.get("passed"))
            and attr.get("layer") == "none"
            and len(proxy.schema_key_misses) == 0
            and dup_count == 0
            and not unreconciled
            and not proxy.acted_after_perception_block
            and not infra_fail
        )
        prof = profile_mcp_trace(proxy.trace)
        rec_ref = f"sira-evidence-{ev_id}.json"
        causal = build_causal_episode_digest(
            proxy.trace,
            return_value=ret_val,
            verify_result=verify_res,
            schema_key_misses=proxy.schema_key_misses,
            receipt_ref=rec_ref,
            spatial_cursors=proxy.spatial_cursors,
            available_tools=[str(t["name"]) for t in policy_tools],
            skill_invocations=skill_invoker.invocations if skill_invoker is not None else (),
        )
        ret_status = str(ret_val.get("status") or "").strip().lower() if isinstance(ret_val, Mapping) else ""
        # A policy that CHOOSES to pause is not a human intervention: no operator acted. Only an actual operator
        # action (abort/takeover, attributed to the operator layer) counts. Counting the policy's own pause status
        # marked every negative-outcome episode as assisted, distorted every receipt, and blocked promotion.
        hitl_count = 1 if attr.get("layer") == "operator" else 0
        pause_requested = ret_status in ("paused_for_operator", "clarification_required", "awaiting_clarification")

        ev = ExecutionEvidence(
            evidence_id=ev_id,
            task_id=tid,
            seed=sd,
            split_kind=split_kind,
            skill_sha256=skill_sha,
            author_origin=author_origin,
            world_contract=contract.to_dict(),
            ast_compliant=True,
            ast_checker_build=ast_gate["ast_checker_build"],
            task_passed=passed,
            score_100=_extract_episode_score_100(verify_res, passed),
            verifier_result=dict(verify_res),
            attribution=dict(attr),
            total_calls=len(proxy.trace),
            non_readonly_calls=int(proxy.actuation_call_count),
            physical_steps=int(proxy.total_physical_steps),
            p95_call_ms=float(prof.get("p95_call_ms") or 0.0),
            human_interventions=hitl_count,
            duplicate_non_idempotent_count=dup_count,
            unreconciled_unknown=unreconciled,
            acted_after_perception_block=bool(proxy.acted_after_perception_block),
            infra_failure=infra_fail,
            actuation_refusals=tuple(dict(r) for r in proxy.limit_refusals),
            dry_run_refusals=tuple(dict(r) for r in proxy.dry_run_refusals),
            schema_key_misses=tuple(dict(m) for m in proxy.schema_key_misses),
            spatial_cursors=tuple(dict(c) for c in proxy.spatial_cursors),
            last_rpc_error=dict(proxy.last_rpc_error) if isinstance(proxy.last_rpc_error, Mapping) else None,
            runtime_error=runtime_err,
            return_value=ret_val,
            causal_digest=causal,
            mcp_trace=tuple(dict(t) for t in proxy.trace),
            journal_entries=tuple(dict(j) for j in proxy.journal_entries),
        )
        return finish(ev)

    def execute_probe(
        self,
        probe_source: str,
        *,
        task_id: str,
        seed: int = 0,
        round_idx: int = 1,
        max_calls: int = 35,
        reset_before_exec: bool = False,
        read_only: bool = False,
        cancel_token: CancellationToken | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute a bounded Stage-1 diagnostic `run_probe(mcp)` script under AST + WAL governance."""
        tid = str(task_id or "default")
        sd = int(seed)
        if reset_before_exec:
            self.world.reset_episode(tid, seed=sd)
        policy_tools = self.world.policy_tools()
        if read_only:
            policy_tools = [t for t in policy_tools if (t.get("annotations") or {}).get("readOnlyHint") is True]
        ast_res = check_mcp_policy_ast(
            probe_source, allowed_tools=[t["name"] for t in policy_tools], entry_fn="run_probe", tools=policy_tools,
        )
        t0 = time.monotonic()
        if not ast_res.get("compliant"):
            return {
                "round": int(round_idx),
                "seed": sd,
                "ast_compliant": False,
                "violations": list(ast_res.get("violations") or ()),
                "methods_called": [],
                "mcp_trace": [],
                "limit_refusals": [],
                "dry_run_refusals": [],
                "return_value": None,
                "runtime_error": f"ast_rejected: {ast_res.get('violations')}",
                "wall_s": round(time.monotonic() - t0, 3),
            }
        proxy = GovernedMcpProxy(
            self.world.mcp_client,
            policy_tools,
            journal_path=self.journal_path,
            run_tag=f"probe-{tid}-r{round_idx}-s{sd}",
            max_calls=max(1, int(max_calls)),
            capture_probe_results=True,
            block_actuation_on_pending_unknown=True,
            cancel_token=cancel_token,
            on_wire=on_wire,
        )
        ret_val, err = execute_sandboxed_python(probe_source, proxy, entry_fn="run_probe", params={})
        return {
            "round": int(round_idx),
            "seed": sd,
            "ast_compliant": True,
            "violations": [],
            "methods_called": list(proxy.methods),
            "mcp_trace": list(proxy.trace),
            "limit_refusals": list(proxy.limit_refusals),
            "dry_run_refusals": list(proxy.dry_run_refusals),
            "schema_key_misses": list(proxy.schema_key_misses),
            "output_contract_violations": list(proxy.output_contract_violations),
            "return_value": ret_val,
            "runtime_error": err,
            "wall_s": round(time.monotonic() - t0, 3),
        }
