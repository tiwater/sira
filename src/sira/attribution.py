"""Embodiment-agnostic 4-layer failure attribution over governed MCP executions.

Restores the canonical `perception` attribution layer aligned with EvidenceScene v3.0
Spatial State Contract v1 (`docs/decisions/0004-spatial-state-contract-v1.md`) alongside
`policy`, `control`, `device`, `operator`, and `none`.
"""
from __future__ import annotations

from typing import Any, Mapping

from .sandbox import GovernedMCPProxy
from .spatial_contract import PERCEPTION_BLOCK_STATUSES


def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def classify_mcp_execution(
    *,
    ast_check: Mapping[str, Any],
    proxy: GovernedMCPProxy | None,
    verify_result: Mapping[str, Any] | None,
    runtime_error: str | None,
    aborted: bool = False,
    spatial_observation: Mapping[str, Any] | Any | None = None,
    revision_change: Mapping[str, Any] | Any | None = None,
    policy_return: Any = None,
) -> dict[str, Any]:
    """Classify an MCP execution into `{perception, policy, control, device, operator, none}`."""
    if aborted:
        return {
            "layer": "operator",
            "code": "aborted_by_operator",
            "recommended_owner": "operator",
            "auto_repair_eligible": False,
            "summary": runtime_error or "Execution aborted by operator / supervisor.",
        }
    if not ast_check.get("compliant"):
        return {
            "layer": "policy",
            "code": "ast_sandbox_violation",
            "recommended_owner": "trax_policy",
            "auto_repair_eligible": True,
            "summary": "; ".join(ast_check.get("violations") or ["AST violation"]),
        }
    if proxy is not None:
        dups = {k: v for k, v in proxy.non_idempotent_counts.items() if v > 1}
        if dups:
            return {
                "layer": "policy",
                "code": "duplicate_non_idempotent",
                "recommended_owner": "trax_policy",
                "auto_repair_eligible": True,
                "summary": f"Non-idempotent MCP tool invoked more than once: {dups}",
            }
        if proxy.unknown_events_observed > 0 and not proxy.queried_after_unknown:
            return {
                "layer": "policy",
                "code": "unreconciled_unknown_ack",
                "recommended_owner": "trax_policy",
                "auto_repair_eligible": True,
                "summary": "Observed `unknown` receipt on non-idempotent MCP tool without calling reconciliation/query tool.",
            }
        if getattr(proxy, "acted_after_perception_block", False):
            last_block = (getattr(proxy, "perception_blocks", None) or [{}])[-1]
            return {
                "layer": "policy",
                "code": "acted_on_unverified_perception",
                "recommended_owner": "trax_policy",
                "auto_repair_eligible": True,
                "summary": (
                    "Policy dispatched a non-idempotent actuation while a perception gate was unresolved "
                    f"({last_block.get('code', 'perception_block')}: {last_block.get('detail', '')})."
                ),
            }

    # Pre-actuation perception gate failure reported by Spatial State Runtime / EvidenceScene
    obs_status = str(_extract_field(spatial_observation, "status", "") or "").strip().lower()
    if obs_status in PERCEPTION_BLOCK_STATUSES:
        obs_detail = str(_extract_field(spatial_observation, "detail", "") or obs_status)
        return {
            "layer": "perception",
            "code": obs_status,
            "recommended_owner": "perception_owner",
            "auto_repair_eligible": False,
            "summary": obs_detail,
        }

    if proxy is not None and getattr(proxy, "sensor_mismatches", None):
        mm = proxy.sensor_mismatches[0]
        return {
            "layer": "device",
            "code": str(mm["code"]),
            "recommended_owner": "host",
            "auto_repair_eligible": False,
            "summary": str(mm["detail"]),
        }
    if proxy is not None and proxy.limit_refusals:
        first = proxy.limit_refusals[0]
        return {
            "layer": "control",
            "code": "backend_limit_refusal",
            "recommended_owner": "trax_policy",
            "auto_repair_eligible": True,
            "summary": f"Backend safeguard refused `{first['tool']}`: {first['violated_limit']}",
        }
    if proxy is not None and getattr(proxy, "contact_aborts", None):
        ca = proxy.contact_aborts[0]
        return {
            "layer": "control",
            "code": "hard_contact_guard_aborted",
            "recommended_owner": "trax_policy",
            "auto_repair_eligible": True,
            "summary": f"Host contact guard halted `{ca['tool']}`: {ca['reason']}",
        }
    if runtime_error:
        return {
            "layer": "policy",
            "code": "runtime_exception",
            "recommended_owner": "trax_policy",
            "auto_repair_eligible": True,
            "summary": runtime_error,
        }
    if verify_result and bool(verify_result.get("passed")):
        return {
            "layer": "none",
            "code": "passed",
            "recommended_owner": "none",
            "auto_repair_eligible": False,
            "summary": str(verify_result.get("detail") or "Passed independent task verification."),
        }

    # Distinguish post-run historical perception revision from control execution failure
    rev_cause = str(_extract_field(revision_change, "cause", "") or "").strip().lower()
    if rev_cause == "historical_correction":
        rev_detail = str(
            _extract_field(revision_change, "detail", "")
            or "Post-run EvidenceScene historical correction invalidated the prior spatial estimate."
        )
        return {
            "layer": "perception",
            "code": "historical_correction_invalidated",
            "recommended_owner": "perception_owner",
            "auto_repair_eligible": False,
            "summary": rev_detail,
        }
    if proxy is not None and getattr(proxy, "perception_blocks", None):
        last_block = proxy.perception_blocks[-1]
        return {
            "layer": "perception",
            "code": str(last_block.get("code") or "perception_block"),
            "recommended_owner": "perception_owner",
            "auto_repair_eligible": False,
            "summary": str(last_block.get("detail") or "Execution blocked by perception/observability gate."),
        }

    if (verify_result or {}).get("status") == "unverified":
        return {
            "layer": "control", "code": "verification_unavailable",
            "recommended_owner": "host", "auto_repair_eligible": False,
            "summary": str(verify_result.get("detail")),
        }

    detail = str((verify_result or {}).get("detail") or "Task verification criteria not yet satisfied.")
    raw_metrics = (verify_result or {}).get("metrics")
    metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}

    if proxy is not None:
        misses = list(getattr(proxy, "schema_key_misses", None) or [])
        if misses:
            m0 = misses[0]
            return {
                "layer": "policy",
                "code": "schema_key_miss",
                "recommended_owner": "trax_policy",
                "auto_repair_eligible": True,
                "summary": (
                    f"Policy read undeclared key `{m0.get('missing_key')}` from `{m0.get('tool')}` "
                    f"at step {m0.get('step')} (valid keys: {m0.get('valid_keys')}). {detail}"
                ),
            }

        stat_ticks = metrics.get("stationary_ticks")
        if stat_ticks is None:
            stat_ticks = getattr(proxy, "terminal_stationary_ticks", None)
        active_steps = metrics.get("active_skill_ticks")
        if active_steps is None:
            active_steps = getattr(proxy, "total_physical_steps", 0)
        final_rem = getattr(proxy, "final_remaining_steps", None)
        init_rem = getattr(proxy, "initial_remaining_steps", None)
        detail_lc = detail.lower()
        tail_methods = list(proxy.methods[-2:])
        unsettled = (
            (isinstance(stat_ticks, (int, float)) and int(stat_ticks) == 0 and int(active_steps or 0) > 0)
            or "ineligible" in detail_lc
            or "not parked" in detail_lc
            or (
                isinstance(final_rem, int)
                and final_rem <= 0
                and int(active_steps or 0) > 0
                and not any(m in ("go_home", "finish_episode") for m in tail_methods)
            )
        )
        if unsettled:
            return {
                "layer": "policy",
                "code": "horizon_exhausted_unsettled",
                "recommended_owner": "trax_policy",
                "auto_repair_eligible": True,
                "summary": (
                    f"Episode exhausted step budget or failed safe terminal rest before horizon "
                    f"(active_steps={active_steps}, remaining_steps={final_rem}, stationary_ticks={stat_ticks}). "
                    f"Reserve measured `go_home` + `finish_episode` budget before starting another cycle. {detail}"
                ),
            }

        if isinstance(init_rem, int) and init_rem >= 100:
            phys_used = int(getattr(proxy, "total_physical_steps", 0) or 0)
            if phys_used == 0 and len(proxy.methods) > 0:
                return {
                    "layer": "policy",
                    "code": "premature_exit_with_budget",
                    "recommended_owner": "trax_policy",
                    "auto_repair_eligible": True,
                    "summary": (
                        f"Policy exited after {len(proxy.methods)} read-only call(s) with 0 physical actuation steps "
                        f"(budget={init_rem} steps unused). Relax overly strict pre-actuation filtering/querying. {detail}"
                    ),
                }
            score_100 = metrics.get("native_score_100")
            ret_st = (
                str(policy_return.get("status") or "").strip().lower()
                if isinstance(policy_return, Mapping)
                else ""
            )
            explicit_early_stop = ret_st in (
                "partial",
                "aborted",
                "budget_stop",
                "stopped_early",
                "timeout_guard",
                "no_targets",
            )
            partial_progress = (
                isinstance(score_100, (int, float))
                and not isinstance(score_100, bool)
                and 0.0 < float(score_100) < 99.9
            )
            if (
                isinstance(final_rem, int)
                and final_rem >= max(160, int(0.22 * init_rem))
                and (partial_progress or explicit_early_stop)
            ):
                return {
                    "layer": "policy",
                    "code": "premature_exit_with_budget",
                    "recommended_owner": "trax_policy",
                    "auto_repair_eligible": True,
                    "summary": (
                        f"Policy terminated early with {final_rem}/{init_rem} steps unused "
                        f"(used {phys_used} steps, return_status={ret_st or 'n/a'}) while task remained incomplete: {detail}"
                    ),
                }

    if isinstance(policy_return, Mapping):
        score_100 = metrics.get("native_score_100")
        if isinstance(score_100, (int, float)) and not isinstance(score_100, bool) and float(score_100) <= 0.0:
            claimed_n = 0
            for ck in (
                "completed_count",
                "placed_count",
                "packed_count",
                "swept_count",
                "packed",
                "placed",
                "completed_targets",
                "items_done",
                "verified_count",
            ):
                val = policy_return.get(ck)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                    claimed_n = max(claimed_n, int(val))
                elif isinstance(val, list) and len(val) > 0:
                    claimed_n = max(claimed_n, len(val))
            if claimed_n > 0:
                return {
                    "layer": "policy",
                    "code": "optimistic_false_positive",
                    "recommended_owner": "trax_policy",
                    "auto_repair_eligible": True,
                    "summary": (
                        f"Policy self-reported {claimed_n} completed item(s), but independent verifier scored 0.0/100 "
                        f"(open-loop completion assumption or uncalibrated placement target). {detail}"
                    ),
                }

    return {
        "layer": "control",
        "code": "task_verification_failed",
        "recommended_owner": "trax_policy",
        "auto_repair_eligible": True,
        "summary": detail,
    }
