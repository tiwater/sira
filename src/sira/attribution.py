"""Embodiment-agnostic 4-layer failure attribution over governed MCP executions.

Restores the canonical `perception` attribution layer aligned with EvidenceScene v3.0
Spatial State Contract v1 (`docs/decisions/0004-spatial-state-contract-v1.md`) alongside
`policy`, `control`, `device`, `operator`, and `none`.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from .sandbox import GovernedMcpProxy
from .spatial_contract import PERCEPTION_BLOCK_STATUSES


def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _policy_repair(code: str, summary: str) -> dict[str, Any]:
    return {"layer": "policy", "code": code, "recommended_owner": "trax_policy",
            "auto_repair_eligible": True, "summary": summary}


def _paused_target_ambiguity(trace: list[dict[str, Any]], policy_return: Any) -> str | None:
    """Check the last targeted spatial read against the identity evidence at that revision."""
    if _extract_field(policy_return, "status") not in ("paused_for_operator", "clarification_required", "awaiting_clarification"):
        return None
    reads = [step for step in trace if str(step.get("action", "")).startswith("es_")]
    if not reads:
        return None
    last = reads[-1]
    outcome = last.get("outcome") or {}
    cursor = outcome.get("cursor")
    if not cursor or outcome.get("cursor_source") != "step_receipt":
        return None
    anchor = last
    if anchor.get("action") == "es_observe_roi" and not isinstance((anchor.get("arguments") or {}).get("entity_id"), str):
        for step in reversed(reads[:-1]):
            obs = step.get("outcome") or {}
            if obs.get("cursor_source") != "step_receipt" or obs.get("cursor") != cursor:
                break
            if isinstance((step.get("arguments") or {}).get("entity_id"), str) or step.get("action") == "es_get_scene_summary":
                anchor = step
                break
    args = anchor.get("arguments") or {}
    targets = [args["entity_id"]] if isinstance(args.get("entity_id"), str) else []
    if not targets and anchor.get("action") == "es_get_scene_summary" and isinstance(args.get("concepts"), list):
        targets = [term for term in args["concepts"] if isinstance(term, str) and term]
    if not targets:
        return None
    blocked_id = _extract_field(policy_return, "blocked_entity_id")
    if len(targets) > 1 and blocked_id is not None:
        if blocked_id not in targets or _extract_field(policy_return, "scene_cursor") != cursor:
            return None
        targets = [blocked_id]
    for step in reversed(reads):
        obs = step.get("outcome") or {}
        if obs.get("cursor_source") != "step_receipt" or obs.get("cursor") != cursor:
            break
        if step.get("action") == "es_get_scene_summary":
            entities = step.get("spatial_entities") or {}
            if len(targets) > 1:
                # A batch read cannot identify which concept a draft paused on.
                if not all((entities.get(t) or {}).get("label_ambiguity") is True for t in targets):
                    return None
                return f"EvidenceScene flagged every requested concept {targets!r} as label-ambiguous at {cursor}."
            for target in targets:
                measurement = entities.get(target) or {}
                if measurement.get("label_ambiguity") is True:
                    cameras = measurement.get("observing_camera_ids")
                    peers = measurement.get("physical_continuity_peers")
                    return (f"EvidenceScene flagged queried entity {target!r} as label-ambiguous at {cursor}. "
                            f"Observing cameras: {cameras!r}. Continuity peers: {peers!r}. "
                            "Obtain independent identity evidence before dispatch.")
            break
    return None


def _untried_observation(proxy):
    """Match an ES request to a measured movable camera and a still-relevant identity question."""
    if not {"move_arms", "preview_motion"}.issubset(getattr(proxy, "_tools_by_name", {})):
        return None
    last = proxy.trace[-1]
    final = last.get("outcome") or {}
    cursor = final.get("cursor") or {}
    concepts = (last.get("arguments") or {}).get("concepts") or []
    entities = last.get("spatial_entities") or {}
    if (last.get("action") != "es_get_scene_summary" or not isinstance(concepts, list) or len(concepts) != 1
            or not isinstance(concepts[0], str) or (entities.get(concepts[0]) or {}).get("label_ambiguity") is not True
            or not isinstance(cursor.get("epoch"), int) or not isinstance(cursor.get("revision"), int)
            or final.get("freshness_status") != "fresh" or final.get("cursor_source") != "step_receipt"
            or not str(final.get("source") or "").startswith("evidencescene_")):
        return None
    label = concepts[0]
    peers = (entities.get(label) or {}).get("physical_continuity_peers") or []
    cameras = {}
    resolved = set()
    candidate = None
    for step in proxy.trace[:-1]:
        tool, args, outcome = step.get("action"), step.get("arguments") or {}, step.get("outcome") or {}
        if tool == "get_robot_state":
            if candidate:
                return None
            cameras = outcome.get("mobile_camera_parents") or {}
            candidate = None
            continue
        stamp = outcome.get("cursor") or {}
        if (tool not in ("es_query_affordances", "es_get_scene_summary") or outcome.get("cursor_source") != "step_receipt"
                or not isinstance(stamp.get("revision"), int) or stamp.get("epoch") != cursor.get("epoch")
                or not stamp.get("scene_id") or stamp.get("scene_id") != cursor.get("scene_id")):
            return None
        if tool == "es_get_scene_summary":
            if candidate:
                return None
            resolved = {(eid, stamp["revision"]) for eid, obs in (step.get("spatial_entities") or {}).items()
                        if obs.get("label_ambiguity") is False and obs.get("visibility") == "verified"
                        and outcome.get("source") == final["source"] and outcome.get("freshness_status") == "fresh"}
            continue
        hint = outcome.get("reobservation_hint") or {}
        if candidate and (outcome.get("decision") not in ("unknown", "blocked") or args.get("entity_id") != candidate["entity_id"]
                          or stamp != candidate["cursor"] or outcome.get("source") != final["source"]):
            return None
        if not isinstance(hint, Mapping):
            continue
        eid, camera = args.get("entity_id"), hint.get("recommended_camera_id")
        if (eid in peers and label in ((entities.get(eid) or {}).get("physical_continuity_peers") or [])
                and (eid, stamp["revision"]) in resolved and cursor.get("revision") == stamp["revision"] + 1
                and outcome.get("source") == final["source"] and outcome.get("decision") == "unknown"
                and outcome.get("freshness_status") == "fresh" and eid == outcome.get("entity_id") == hint.get("target_entity_id")
                and camera in cameras and hint.get("recommended_viewpoint_xyz_m")
                and hint.get("camera_repositioning_supported") is not False):
            candidate = {"entity_id": eid, "camera_id": camera, "parent_effector_id": cameras[camera],
                         "cursor": stamp, "recommended_viewpoint_xyz_m": hint["recommended_viewpoint_xyz_m"]}
    return candidate


def _pause_after_approach_read(trace: list[dict[str, Any]], policy_return: Any) -> str | None:
    """Describe a policy exit based on an observed call boundary, without guessing its local predicate."""
    if not trace or _extract_field(policy_return, "status") != "paused_for_operator":
        return None
    last = trace[-1]
    out = last.get("outcome") or {}
    cursor = out.get("cursor")
    if (last.get("action") != "es_query_affordances" or out.get("verdict_field") != "approach_clearance"
            or out.get("decision") != "clear" or out.get("cursor_source") != "step_receipt"
            or not isinstance(cursor, Mapping)):
        return None
    freshness = out.get("freshness_status")
    if freshness is None:  # Older outcome projections retained freshness only in the producer preview.
        try:
            preview = json.loads(last.get("result_preview") or "{}")
        except (ValueError, TypeError):
            return None
        freshness = _extract_field(preview, "freshness_status")
    if freshness != "fresh":
        return None
    for step in trace[:-1]:
        prev = step.get("outcome") or {}
        earlier = prev.get("cursor") or {}
        if (prev.get("cursor_source") == "step_receipt" and earlier.get("scene_id") == cursor.get("scene_id")
                and earlier.get("epoch") == cursor.get("epoch")
                and isinstance(earlier.get("revision"), int) and isinstance(cursor.get("revision"), int)
                and earlier["revision"] > cursor["revision"]):
            return None
    args = last.get("arguments") or {}
    return (f"The policy paused immediately after es_query_affordances for {args.get('entity_id')!r} "
            f"returned approach_clearance=clear at {dict(cursor)}. No subsequent contact-segment "
            f"preview or actuation was observed. Policy-reported reason: {_extract_field(policy_return, 'summary')!r}.")


def terminal_affordance_pause(trace: list[dict[str, Any]], policy_return: Any) -> dict[str, Any] | None:
    """Bind the pause to its final entity and report only what that receipt establishes."""
    if not trace or _extract_field(policy_return, "status") != "paused_for_operator":
        return None
    last = trace[-1]
    out = last.get("outcome") or {}
    data = out.get("aperture_evidence") or {}
    cursor = out.get("cursor")
    entity = out.get("entity_id")
    args = last.get("arguments") or {}
    if (last.get("action") != "es_query_affordances" or not entity or not cursor
            or out.get("freshness_status") != "fresh" or out.get("cursor_source") != "step_receipt"
            or entity != args.get("entity_id") or entity != _extract_field(policy_return, "blocked_entity_id")
            or cursor != data.get("cursor") or cursor != _extract_field(policy_return, "scene_cursor")):
        return None
    binding = {"entity_id": entity, "scene_cursor": cursor, "step": last.get("step")}
    if (data.get("status") == "blocked" and out.get("decision") == "blocked" and out.get("measured_blocked_approaches")
            and str(out.get("source", "")).startswith("evidencescene_")):
        return {"terminal_target": binding, "layer": "control", "code": "queried_approaches_measurably_blocked",
                "recommended_owner": "runtime_resolution", "auto_repair_eligible": False,
                "summary": f"{out['measured_blocked_approaches']} tested approaches to {entity!r} met measured obstacles at {cursor}."}
    if data.get("status") == "blocked" and data.get("reason") == "no_feasible_affordance_proposal":
        previews = [(s.get("outcome") or {}) for s in trace[:-1] if s.get("action") == "preview_motion"]
        if any(p.get("decision") == "unknown" for p in previews) and all(
                p.get("decision") in ("unknown", "blocked", "limit_refusal") and p.get("safe_travel_distance_m") == 0
                and (p.get("cursor") or {}).get("epoch") == cursor.get("epoch")
                and (p.get("cursor") or {}).get("scene_id") == cursor.get("scene_id") for p in previews):
            return {"terminal_target": binding, "layer": "control", "code": "no_certified_transit_or_contact",
                    "recommended_owner": "runtime_resolution", "auto_repair_eligible": False,
                    "summary": "The final contact query supplied no candidate. No preview certified travel. "
                               "Observed collisions and IK refusals exclude only the tested paths; a policy defect is unverified."}
    if (data.get("exceeds") is True and data.get("reason") == "ungraspable_exceeds_jaw_width"
            and data.get("status") in ("blocked", "insufficient_grasp_geometry")):
        return {"terminal_target": binding, "layer": "control", "code": "queried_grasp_exceeds_jaw_width", "recommended_owner": "embodiment_or_task_owner",
                "auto_repair_eligible": False, "summary": f"ES rejected the tested grasp geometry for {entity!r} "
                f"at {cursor} for the queried aperture. Other candidates and hardware failure are unverified."}
    if (data.get("exceeds") is False and data.get("status") == "ready" and data.get("ik_feasible") is True
            and out.get("verdict_field") == "approach_clearance" and out.get("decision") == "clear"):
        measured = next(((step.get("outcome") or {}).get("max_jaw_width_m") for step in reversed(trace[:-1])
                         if step.get("action") == "get_robot_state"), None)
        return {"terminal_target": binding, "layer": "policy", "code": "paused_after_ready_candidate", "recommended_owner": "trax_policy",
                "auto_repair_eligible": True, "summary": f"The policy paused on {entity!r} at {cursor}. "
                f"ES reported a ready candidate, required aperture {data.get('required_m')} m, no aperture excess, "
                f"and a clear approach. The declared jaw limit was {measured} m. Jaw margin, contact feasibility "
                f"and the reason for the local branch are unverified. Policy report: {_extract_field(policy_return, 'summary')!r}."}
    return None


def _annotate_skill_fault_origin(attr: dict[str, Any], proxy: GovernedMcpProxy | None, runtime_error: str | None) -> dict[str, Any]:
    """Attribute nested sub-skill failures distinctly to callee skill+version vs outer caller policy (`sira-yu6`)."""
    if attr.get("layer") == "none" or proxy is None: return attr
    invs = [r for r in (getattr(proxy, "skill_invocations", None) or ()) if isinstance(r, Mapping)]
    if not invs: return attr
    failed = next((r for r in reversed(invs) if r.get("ok") is False), None)
    if failed is None:
        fail_step = next((int(seq[0]["step"]) for name in ("limit_refusals", "contact_aborts", "schema_key_misses") if (seq := getattr(proxy, name, None) or ()) and isinstance(seq[0], Mapping) and isinstance(seq[0].get("step"), int)), None)
        if fail_step is not None and (span := [r for r in invs if int(r.get("start_step") or 0) <= fail_step <= int(r.get("end_step") or 0)]):
            failed = max(span, key=lambda r: int(r.get("depth") or 1))
    out = dict(attr)
    if failed is not None:
        sname, ver = str(failed.get("skill_name") or ""), str(failed.get("policy_version") or str(failed.get("code_sha256") or "")[:12])
        out["fault_origin"] = {
            "scope": "sub_skill", "skill_name": sname, "caller_skill": str(failed.get("caller_skill") or "root_policy"),
            "policy_version": failed.get("policy_version"), "code_sha256": str(failed.get("code_sha256") or ""),
            "depth": int(failed.get("depth") or 1), "start_step": int(failed.get("start_step") or 0),
            "end_step": int(failed.get("end_step") or 0), "physical_steps": int(failed.get("physical_steps") or 0),
        }
        tag = f"[sub-skill `{sname}`@{ver}]"
        if tag not in str(out.get("summary") or ""): out["summary"] = f"{tag} {out.get('summary') or ''}".strip()
    else:
        out["fault_origin"] = {"scope": "caller_policy", "invoked_skills": [{"skill_name": str(r.get("skill_name") or ""), "policy_version": r.get("policy_version"), "code_sha256": str(r.get("code_sha256") or "")[:12], "physical_steps": int(r.get("physical_steps") or 0), "ok": bool(r.get("ok", True))} for r in invs]}
    return out


def recovered_refusal_rows(trace):  # re-exported for the classifier; implemented in self_audit
    from .self_audit import recovered_refusal_rows as _impl

    return _impl(trace)


def _controlled_verifier_text(verify_result: Mapping[str, Any] | None) -> str:
    """Controlled, non-disclosing description of the independent verifier outcome (`sira-kwzo`).

    The scorer's own wording stays on the independent scoring side: it can carry exact simulator state that no
    filter can enumerate, and attribution summaries reach prompts, the challenge ledger and FORBIDDEN.md.
    """
    if not isinstance(verify_result, Mapping):
        return ""
    if bool(verify_result.get("passed")):
        return "Passed independent task verification."
    if str(verify_result.get("status") or "") == "unverified":
        return "Independent verification unavailable."
    return "Independent verification reported the task criteria as not satisfied."


def classify_mcp_execution(
    *, ast_check: Mapping[str, Any], proxy: GovernedMcpProxy | None, verify_result: Mapping[str, Any] | None,
    runtime_error: str | None, aborted: bool = False, spatial_observation: Mapping[str, Any] | Any | None = None,
    revision_change: Mapping[str, Any] | Any | None = None, policy_return: Any = None,
) -> dict[str, Any]:
    """Classify an MCP execution into `{perception, policy, control, device, operator, none}`."""
    from .self_audit import recovered_refusal_rows

    out = _annotate_skill_fault_origin(_classify_mcp_execution_core(ast_check=ast_check, proxy=proxy, verify_result=verify_result, runtime_error=runtime_error, aborted=aborted, spatial_observation=spatial_observation, revision_change=revision_change, policy_return=policy_return), proxy, runtime_error)
    recovered = recovered_refusal_rows(getattr(proxy, "trace", None) or ()) if proxy is not None else []
    if recovered:
        # The refusal and its command identity stay in the immutable trace and in the attribution as history; the
        # classified cause above is the terminal one (sira-96w6).
        out = {**out, "recovered_refusals": recovered}
    return out


def _classify_mcp_execution_core(
    *, ast_check: Mapping[str, Any], proxy: GovernedMcpProxy | None, verify_result: Mapping[str, Any] | None,
    runtime_error: str | None, aborted: bool = False, spatial_observation: Mapping[str, Any] | Any | None = None,
    revision_change: Mapping[str, Any] | Any | None = None, policy_return: Any = None,
) -> dict[str, Any]:
    if aborted:
        return {
            "layer": "operator",
            "code": "aborted_by_operator",
            "recommended_owner": "operator",
            "auto_repair_eligible": False,
            "summary": runtime_error or "Execution aborted by operator / supervisor.",
        }
    if not ast_check.get("compliant"):
        return _policy_repair(
            "ast_sandbox_violation",
            "; ".join(ast_check.get("violations") or ["AST violation"]),
        )
    if proxy is not None:
        intent_counts = getattr(proxy, "non_idempotent_intent_counts", None)
        dup_source = intent_counts if isinstance(intent_counts, Mapping) and intent_counts else proxy.non_idempotent_counts
        dups = {k: v for k, v in dup_source.items() if v > 1}
        if dups:
            return _policy_repair(
                "duplicate_non_idempotent",
                f"Non-idempotent MCP tool invoked more than once: {dups}",
            )
        if proxy.unknown_events_observed > 0 and not proxy.queried_after_unknown:
            return _policy_repair(
                "unreconciled_unknown_ack",
                "Observed `unknown` receipt on non-idempotent MCP tool without calling reconciliation/query tool.",
            )
        if getattr(proxy, "acted_after_perception_block", False):
            first = getattr(proxy, "first_unsafe_dispatch", {})
            last_block = first.get("block") or (getattr(proxy, "perception_blocks", None) or [{}])[-1]
            return _policy_repair(
                "acted_on_unverified_perception",
                "Policy dispatched a non-idempotent actuation while a perception gate was unresolved "
                f"(dispatch step {first.get('step')}, block step {last_block.get('step')}, {last_block.get('code', 'perception_block')}: {last_block.get('detail', '')}).",
            )

    obs_status = str(_extract_field(spatial_observation, "status", "") or "").strip().lower()
    if obs_status in PERCEPTION_BLOCK_STATUSES:
        obs_detail = str(_extract_field(spatial_observation, "detail", "") or obs_status)
        return {"layer": "perception", "code": obs_status, "recommended_owner": "perception_owner", "auto_repair_eligible": False, "summary": obs_detail}
    if proxy is not None and getattr(proxy, "sensor_mismatches", None):
        mm = proxy.sensor_mismatches[0]
        return {"layer": "device", "code": str(mm["code"]), "recommended_owner": "host", "auto_repair_eligible": False, "summary": str(mm["detail"])}
    # A refusal that a later equivalent command confirmed as recovered is history, not the terminal cause
    # (sira-96w6): the episode is classified from its terminal state and the refusal stays in the trace and in the
    # attribution as recorded history. The proxy itself is never mutated here.
    _active_refusals = list(getattr(proxy, "limit_refusals", None) or ()) if proxy is not None else []
    if _active_refusals:
        _recovered_steps = {r.get("step") for r in recovered_refusal_rows(getattr(proxy, "trace", None) or ())}
        _active_refusals = [r for r in _active_refusals if r.get("step") not in _recovered_steps]
    if _active_refusals:
        first = _active_refusals[0]
        if first.get("refusal_source") == "governed_runtime" and first.get("violated_limit") == "unresolved_motion_preview":
            return _policy_repair("refused_unverified_motion", f"Governed runtime refused {first['tool']} before dispatch: {first.get('telemetry')}.")
        return {"layer": "control", "code": "backend_limit_refusal", "recommended_owner": "trax_policy", "auto_repair_eligible": True, "summary": f"Backend safeguard refused `{first['tool']}`: {first['violated_limit']}"}
    if proxy is not None and getattr(proxy, "contact_aborts", None):
        ca = proxy.contact_aborts[0]
        return {"layer": "control", "code": "hard_contact_guard_aborted", "recommended_owner": "trax_policy", "auto_repair_eligible": True, "summary": f"Host contact guard halted `{ca['tool']}`: {ca['reason']}"}
    if proxy is not None and getattr(proxy, "output_contract_violations", None):
        v0 = proxy.output_contract_violations[0]
        v_tool = str(v0.get("tool") or "")
        return {"layer": "infrastructure", "code": "mcp_output_contract_violation", "recommended_owner": "perception_owner" if v_tool.startswith("es_") else "embodied_world_contract", "auto_repair_eligible": False, "summary": f"MCP tool `{v_tool}` violated declared outputSchema ({v0.get('boundary')}): {v0.get('detail')}"}
    if runtime_error and proxy is not None and getattr(proxy, "last_rpc_error", None):
        rpc_err = proxy.last_rpc_error
        err_tool = str(rpc_err.get("tool") or "")
        err_code = rpc_err.get("code")
        if err_code == -32000 and err_tool.startswith("es_"):
            return {
                "layer": "perception",
                "code": "perception_backend_error",
                "recommended_owner": "perception_owner",
                "auto_repair_eligible": False,
                "summary": (
                    f"Plane-2 perception tool `{err_tool}` raised backend error ({err_code}): "
                    f"{rpc_err.get('message') or runtime_error}"
                ),
            }
    if runtime_error:
        return _policy_repair(
            "runtime_exception",
            runtime_error,
        )
    if proxy is not None:
        misses = list(getattr(proxy, "schema_key_misses", None) or [])
        if misses:
            m0 = misses[0]
            detail_msg = ""  # scorer free text never enters a model-visible summary (sira-kwzo)
            return _policy_repair(
                "schema_key_miss",
                (
                    f"Policy read undeclared key `{m0.get('missing_key')}` from `{m0.get('tool')}` "
                    f"at step {m0.get('step')} (valid keys: {m0.get('valid_keys')}). {detail_msg}"
                ).strip(),
            )
    if verify_result and bool(verify_result.get("passed")):
        return {
            "layer": "none",
            "code": "passed",
            "recommended_owner": "none",
            "auto_repair_eligible": False,
            "summary": _controlled_verifier_text(verify_result),
        }

    terminal_fault = getattr(proxy, "_terminal_helper_fault", None)
    fault = terminal_fault[1] if isinstance(terminal_fault, tuple) and terminal_fault[0] is policy_return else None
    if (isinstance(fault, Mapping) and fault["mcp_calls"] == proxy.call_count and _extract_field(policy_return, "status") in
            ("paused_for_operator", "clarification_required", "awaiting_clarification")):
        return {
            "layer": "policy", "code": "caught_helper_exception", "recommended_owner": "trax_policy",
            "auto_repair_eligible": True, "helper_fault": dict(fault),
            "summary": f"The policy returned its pause while handling {fault['exception_type']} "
                       f"from {fault['helper']} at source line {fault['line']}.",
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
    if proxy is not None and not getattr(proxy, "total_physical_steps", 0) and not getattr(proxy, "actuation_call_count", 0):
        ambiguity = _paused_target_ambiguity(getattr(proxy, "trace", []), policy_return)
        if ambiguity:
            opportunity = _untried_observation(proxy)
            if opportunity:
                return {"layer": "policy", "code": "untried_owner_observation", "recommended_owner": "trax_policy",
                        "auto_repair_eligible": True, "observation_opportunity": opportunity,
                        "summary": f"{ambiguity} The owner requested another view of a previously resolved peer. "
                                   "Its camera has an observed movable mount and a guarded preview is available. "
                                   "Reachability and independent identity remain unverified."}
            # A legitimate negative observation, not a contract violation: the policy may not "repair" it, but the
            # run must not circuit-break on the first occurrence either (docs/self-improvement.md §3.4). The router
            # escalates to Path 2 once the same non-policy fault repeats for `stagnation_patience`.
            return {"layer": "perception", "code": "target_label_ambiguity", "recommended_owner": "perception_owner",
                    "auto_repair_eligible": False, "negative_observation": True, "summary": ambiguity}
        terminal_pause = terminal_affordance_pause(getattr(proxy, "trace", []), policy_return)
        if terminal_pause:
            return terminal_pause
    if proxy is not None and getattr(proxy, "perception_blocks", None):
        last_block = proxy.perception_blocks[-1]
        detail_txt = str(last_block.get("detail") or "Execution blocked by perception/observability gate.")
        low_det = detail_txt.lower()
        u_cause = str(last_block.get("unknown_cause") or "").strip().lower()
        rec_act = str(last_block.get("recovery_action") or "").strip().lower()
        # Policy-side entity lookup misses, policy-chosen trajectory/viewpoint rejections, OR
        # post-actuation observability loss on an entity whose exact query ALREADY returned ready/clear
        # earlier in the same episode are auto-repairable planning choices — distinct from broken sensors!
        trace_rows = getattr(proxy, "trace", ()) or ()
        blk_tool, blk_step = str(last_block.get("tool") or ""), int(last_block.get("step") or 0)
        blk_row = next((r for r in trace_rows if int(r.get("step") or 0) == blk_step and str(r.get("action") or "") == blk_tool), None)
        blk_args = (blk_row or {}).get("arguments") or {}
        blk_eid, blk_mode = str(blk_args.get("entity_id") or "").strip(), str(blk_args.get("contact_mode") or "").strip()
        prior_ready_step = 0
        if blk_tool and blk_eid and blk_step > 1 and not any(t in low_det for t in ("stale", "clock", "calibrat", "timeout", "rpc", "transport", "historical")):
            for r in trace_rows:
                st = int(r.get("step") or 0)
                if st >= blk_step: break
                r_args = r.get("arguments") or {}
                if (str(r.get("action") or "") == blk_tool and str(r_args.get("entity_id") or "").strip() == blk_eid
                        and (not blk_mode or str(r_args.get("contact_mode") or "").strip() == blk_mode)):
                    out_r = r.get("outcome") or {}
                    if str(out_r.get("status") or "").lower() in ("ready", "ok", "verified") or str(out_r.get("decision") or "").lower() in ("clear", "ok", "verified"):
                        prior_ready_step = st; break
        post_act_obs_loss = bool(prior_ready_step and any(prior_ready_step < int(r.get("step") or 0) < blk_step and r.get("read_only") is False for r in trace_rows))
        superseded_alias: str | None = None
        if blk_eid and "entity_unknown" in low_det and not any(t in low_det for t in ("stale", "clock", "calibrat", "timeout", "rpc", "transport", "historical")):
            def _fresh_cursor(out_m: Any) -> tuple[str, int, int] | None:
                if not isinstance(out_m, Mapping) or out_m.get("cursor_source") != "step_receipt" or out_m.get("freshness_status") != "fresh":
                    return None
                c = out_m.get("cursor")
                if not isinstance(c, Mapping) or not isinstance(c.get("scene_id"), str) or not c["scene_id"].strip() or type(c.get("epoch")) is not int or type(c.get("revision")) is not int:
                    return None
                return (c["scene_id"].strip(), c["epoch"], c["revision"])

            blk_cur = _fresh_cursor((blk_row or {}).get("outcome"))
            last_sum = next((r for r in reversed(trace_rows) if int(r.get("step") or 0) < blk_step and str(r.get("action") or "") == "es_get_scene_summary" and isinstance(r.get("spatial_entities"), Mapping)), None)
            ls_step = int((last_sum or {}).get("step") or 0)
            ls_cur = _fresh_cursor((last_sum or {}).get("outcome"))
            moved_since = bool(last_sum and any(ls_step < int(r.get("step") or 0) < blk_step and r.get("read_only") is False for r in trace_rows))
            sp_ents = ((last_sum or {}).get("spatial_entities") or {}) if (blk_cur is not None and blk_cur == ls_cur and not moved_since) else {}
            blk_ent = sp_ents.get(blk_eid) if isinstance(sp_ents, Mapping) else None
            alias = blk_ent.get("superseded_by_entity_id") if isinstance(blk_ent, Mapping) else None
            if (isinstance(blk_ent, Mapping) and blk_ent.get("visibility") == "unknown" and blk_ent.get("lifecycle_state") == "in_fov_verified"
                    and isinstance(alias, str) and alias.strip() and alias != blk_eid
                    and isinstance(sp_ents.get(alias), Mapping) and sp_ents[alias].get("visibility") == "verified"):
                superseded_alias = alias
        if superseded_alias:
            detail_txt = f"{detail_txt} (ES certified entity `{blk_eid}` superseded by verified `{superseded_alias}` at the same cursor; query `{superseded_alias}` instead)"
        blk_out = (blk_row or {}).get("outcome") if isinstance(blk_row, Mapping) else {}
        blk_out = blk_out if isinstance(blk_out, Mapping) else {}
        c_phase = str(last_block.get("collision_phase") or blk_out.get("collision_phase") or "").strip().lower()
        blk_target = str(last_block.get("blocking_entity_id") or blk_out.get("blocking_entity_id") or "").strip()
        rh_map = last_block.get("reobservation_hint") if isinstance(last_block.get("reobservation_hint"), Mapping) else (blk_out.get("reobservation_hint") if isinstance(blk_out.get("reobservation_hint"), Mapping) else {})
        # Collect targets queried/certified prior to this block and same-cursor ES entity/alias links.
        def _norm_cur(raw_c: Any) -> tuple[str, int, int] | None:
            if not isinstance(raw_c, Mapping): return None
            sid, ep, rv = raw_c.get("scene_id"), raw_c.get("epoch"), raw_c.get("revision")
            if isinstance(sid, str) and sid.strip() and type(ep) is int and type(rv) is int: return (sid.strip(), ep, rv)
            return None

        blk_cur_key = _norm_cur(last_block.get("cursor") or blk_out.get("cursor"))
        queried_targets, tried_previews = set(), 0
        def effector(tool_name, args):
            explicit = args.get("arm") or args.get("effector_id")
            if explicit:
                return explicit
            tool = getattr(proxy, "_tools_by_name", {}).get(tool_name, {})
            props = (tool.get("inputSchema") or {}).get("properties") or {}
            arms = (props.get("arm") or props.get("effector_id") or {}).get("enum") or ()
            if arms and (tool_name != "es_check_swept_clearance" or len(arms) == 1):
                return arms[0]
            return None

        block_arm = effector(blk_tool, blk_args)
        current_binding_id = None
        offered_ids: set[str] = set()
        bound_candidate_ids: set[str] = set()
        candidate_count_for_target = 0
        same_cursor_entities: dict[str, dict[str, Any]] = {}
        same_cursor_entity_ids: set[str] = set()
        for r in trace_rows:
            st = int(r.get("step") or 0)
            if blk_step and st > blk_step: break
            ra, rargs, rout = str(r.get("action") or ""), r.get("arguments") or {}, r.get("outcome") or {}
            rcur_key = _norm_cur(rout.get("cursor"))
            if blk_cur_key is None or rcur_key != blk_cur_key:
                continue
            for entity_id, entity in (r.get("spatial_entities") or {}).items():
                if isinstance(entity, Mapping):
                    same_cursor_entities.setdefault(str(entity_id), {}).update(entity)
            same_cursor_entity_ids.update(r.get("spatial_entity_ids") or ())
            arm = effector(ra, rargs)
            if ra == "es_query_affordances":
                target = rargs.get("entity_id")
                if not isinstance(target, str):
                    continue
                queried_targets.add(target)
                if arm != block_arm or target != blk_target or rout.get("decision") not in ("clear", "ready", "ok", "verified"):
                    continue
                entity = (r.get("spatial_entities") or {}).get(target) or {}
                candidate_count_for_target = int(entity.get("candidate_count") or 0)
                offered_ids = set(entity.get("candidate_ids") or ())
            elif ra in ("preview_motion", "es_check_swept_clearance") and (r is blk_row or arm == block_arm):
                binding = rargs.get("contact_candidate")
                if isinstance(binding, Mapping) and _norm_cur(binding.get("cursor")) == blk_cur_key:
                    cid = binding.get("candidate_id")
                    entity_id = binding.get("entity_id")
                    if isinstance(cid, str) and cid and (entity_id == blk_target or (entity_id is None and cid in offered_ids)):
                        bound_candidate_ids.add(cid)
                        if r is blk_row:
                            current_binding_id = cid
                if ra == "preview_motion" and st < blk_step:
                    tried_previews += 1
        # Resolve exact target match or ES-provided alias at the same cursor (never prefix-guess obj_/res_!).
        same_cursor_aliases = set(queried_targets)
        for q_id in list(queried_targets):
            qe = same_cursor_entities.get(q_id)
            if isinstance(qe, Mapping):
                for ak in ("superseded_by_entity_id", "promoted_from_residual_id"):
                    av = qe.get(ak)
                    if isinstance(av, str) and av.strip(): same_cursor_aliases.add(av.strip())
        blk_same_cur = same_cursor_entities.get(blk_target) if blk_target else None
        if isinstance(blk_same_cur, Mapping):
            for ak in ("superseded_by_entity_id", "promoted_from_residual_id"):
                av = blk_same_cur.get(ak)
                if isinstance(av, str) and av.strip() and av.strip() in queried_targets:
                    same_cursor_aliases.add(blk_target)
        unused_certified_alt = candidate_count_for_target > 1 and tried_previews == 0
        # `terminal_target` is pure geometry (final segment + distance) and says NOTHING about intent. Only a query
        # that carried a contact_candidate binding may be called an intended-contact block: an unbound free-space
        # preview whose near-endpoint blocker merely shares a name with an earlier queried entity is not one
        # (sira-ok14). The physical blocked verdict is untouched either way.
        terminal_target_self_any_binding = (
            c_phase == "terminal_target" and bool(blk_target) and (blk_target in same_cursor_aliases)
        )
        blocked_query_bound = isinstance(blk_args.get("contact_candidate"), Mapping)
        intended_contact_intent_unresolved = bool(terminal_target_self_any_binding and not blocked_query_bound)
        is_terminal_target_self = terminal_target_self_any_binding and blocked_query_bound
        # If terminal_target names a raw id absent from the same-cursor summary (neither exact target nor known neighbor),
        # identity is unresolved (§4.1 row 4): never claim intended contact or route to blind Path-1 repair.
        is_terminal_target_unresolved = (
            c_phase == "terminal_target" and bool(blk_target) and bool(queried_targets)
            and (blk_target not in same_cursor_aliases) and (blk_target not in same_cursor_entities)
            # A blocker that the summary lists at this cursor is a KNOWN entity, not an unresolved identity: the
            # bounded geometry projection must never be read as "absent from the scene".
            and (blk_target not in same_cursor_entity_ids)
            and not unused_certified_alt
        )
        is_fixed_cam_unrecoverable = (
            u_cause == "out_of_camera_fov" and rec_act == "reobservation_unavailable_fixed_cameras" and not post_act_obs_loss
            and (blk_tool == "es_query_affordances" or (blk_tool in ("preview_motion", "es_check_swept_clearance") and rh_map.get("camera_repositioning_supported") is False and not unused_certified_alt and sum(1 for r in trace_rows if r.get("action") == blk_tool and (r.get("outcome") or {}).get("reason") == "out_of_camera_fov") >= 2))
        )
        is_fixed_self_occ_deadlock = (
            u_cause == "robot_self_occlusion" and rh_map.get("camera_repositioning_supported") is False
            and blk_tool in ("preview_motion", "es_check_swept_clearance") and not unused_certified_alt
            and int(getattr(proxy, "total_physical_steps", 0) or 0) > 0
            and sum(1 for r in trace_rows if r.get("action") == blk_tool and (r.get("outcome") or {}).get("reason") == "robot_self_occlusion") >= 2
        )
        # Check whether an advertised, unexhausted reobservation path exists (Path 0/1 reobservation before Path 2 halt).
        has_reobs_hint = isinstance(rh_map, Mapping) and bool(
            rh_map.get("recommended_viewpoint_xyz_m") or rh_map.get("recommended_camera_id")
            or rh_map.get("recommended_camera_role") in ("mobile", "wrist")
            or rec_act in ("reposition_occluding_robot_links_and_reingest", "reposition_camera_or_target_and_reingest")
        ) and rh_map.get("camera_repositioning_supported") is not False
        reobs_tried = any(
            int(r.get("step") or 0) > blk_step and str(r.get("action") or "") in ("es_observe_roi", "es_get_scene_summary", "move_arms")
            for r in trace_rows
        ) if blk_step else False
        reobs_available = bool(has_reobs_hint and not reobs_tried and not any(t in low_det for t in ("stale", "clock", "calibrat", "timeout", "rpc", "transport", "historical")))
        # Omitting an AVAILABLE certified binding is a policy choice; it is judged on the pre-binding verdict so an
        # unbound query with real alternatives stays a bounded repair rather than an intent dispute.
        omitted_certified_binding = bool(terminal_target_self_any_binding and candidate_count_for_target > 1
                                         and not current_binding_id and not blocked_query_bound)
        # The policy bound a candidate and was still blocked, but perception certified MORE candidates than it tried:
        # an untried certified alternative is a policy choice, so this is a bounded repair rather than a halt.
        unexhausted_certified_alternatives = bool(
            is_terminal_target_self and candidate_count_for_target > 1
            and bool(offered_ids - bound_candidate_ids) and current_binding_id is not None
        )
        # Binding a candidate does not establish why its sweep was blocked. Use the producer's reason.
        bound_corridor_miss = bool(current_binding_id and "terminal_segment_outside_candidate_approach_corridor"
                                   in (low_det, u_cause, blk_out.get("reason")))
        if omitted_certified_binding or unexhausted_certified_alternatives or bound_corridor_miss:
            is_terminal_target_self = False
        # The producer states whether the verdict depends on unresolved contact attachment (sira-612w). A block
        # that does is a perception gap, not a policy path error, so it must not be routed to blind Path-1 repair.
        attachment_dependent_block = bool((blk_out or {}).get("attachment_dependent") is True)
        if attachment_dependent_block and not (omitted_certified_binding or unexhausted_certified_alternatives):
            is_terminal_target_unresolved = is_terminal_target_unresolved or bool(c_phase == "terminal_target")
        is_contract_or_perception_block = (is_terminal_target_self or is_terminal_target_unresolved
                                           or is_fixed_cam_unrecoverable or is_fixed_self_occ_deadlock
                                           or attachment_dependent_block)
        is_policy_recoverable = omitted_certified_binding or unexhausted_certified_alternatives or bound_corridor_miss or ((not is_contract_or_perception_block) and (
            post_act_obs_loss
            or bool(superseded_alias)
            or u_cause in ("robot_self_occlusion", "foreground_occlusion", "out_of_camera_fov", "unmeasured_initial_orientation")
            or rec_act in ("reposition_occluding_robot_links_and_reingest", "reposition_camera_or_target_and_reingest")
            or any(tok in low_det for tok in (
                "entity_not_bound", "not_found", "unknown_entity", "invalid_region",
                "robot_self_occlusion", "foreground_occlusion", "out_of_camera_fov",
                "swept_corridor_enters_unobserved", "approach_corridor_unobserved", "vertical_approach_corridor_unobserved",
                "obstacle_surface_measured", "measured_collision", "swept_volume_collision", "swept_corridor_blocked",
                "no_valid_grasp", "no_feasible_affordance_proposal", "all_grasp_proposals_blocked_by_neighbors",
                "all_grasp_proposals_filtered_by_max_tilt_rad", "all_grasp_proposals_ik_unreachable",
                "no_candidate_waypoint_path_verified", "receptacle_full",
                "lateral_jaw_clearance_blocked", "approach_corridor_blocked", "blocking_entity",
            )))
        )
        # Reobservation-eligible perception unknown stays layer="perception" with auto_repair_eligible=True so
        # TriPathRouter lets one bounded repair attempt try the advertised reobservation, then halts if it repeats!
        is_reobs_eligible = (not is_contract_or_perception_block) and (not is_policy_recoverable) and reobs_available
        owner = "trax_policy" if (is_policy_recoverable or is_reobs_eligible) else ("embodied_world_contract" if is_terminal_target_self else "perception_owner")
        code_out = "terminal_target_identity_unresolved" if is_terminal_target_unresolved else str(last_block.get("code") or "perception_block")
        out_attr: dict[str, Any] = {
            "layer": "policy" if is_policy_recoverable else "perception",
            "code": code_out,
            "recommended_owner": owner,
            "auto_repair_eligible": bool(is_policy_recoverable or is_reobs_eligible),
            "summary": detail_txt,
        }
        if unexhausted_certified_alternatives and not omitted_certified_binding:
            out_attr["code"] = "unexhausted_certified_contact_candidates"
            out_attr["summary"] = f"{detail_txt} Untried certified candidates remain for `{blk_target}` at this cursor."
        if omitted_certified_binding:
            out_attr["code"] = "omitted_certified_contact_candidate"
            out_attr["summary"] = f"{detail_txt} The blocked sweep omitted a certified contact candidate for `{blk_target}`."
        if bound_corridor_miss and not (omitted_certified_binding or unexhausted_certified_alternatives):
            out_attr["code"] = "bound_terminal_corridor_miss"
            out_attr["summary"] = f"{detail_txt} The terminal segment was outside the bound candidate's approach corridor."
        if current_binding_id:
            out_attr["contact_candidate_id"] = current_binding_id
        if (out_attr.get("layer") == "perception" and not is_contract_or_perception_block
                and out_attr.get("code") not in ("perception_backend_error", "mcp_output_contract_violation")):
            # A plain query verdict (unknown/blocked the policy may work around) is a legitimate negative
            # observation: the run escalates to Path 2 on repeated occurrence, not on the first one
            # (docs/self-improvement.md §3.4). A contract/capability block (terminal-target self block, fixed-camera
            # unrecoverable, self-occlusion deadlock) stays an immediate Path-2 circuit-breaker.
            out_attr["negative_observation"] = True
        if c_phase: out_attr["collision_phase"] = c_phase
        if blk_target: out_attr["blocking_entity_id"] = blk_target
        if is_terminal_target_self: out_attr["intended_contact_target_block"] = True
        if intended_contact_intent_unresolved and not is_terminal_target_self:
            # The producer never claimed this query intended contact, and no binding says otherwise. Say so instead
            # of inferring a contract fault from a name coincidence; the blocked verdict itself still stands.
            out_attr["intended_contact_intent_unresolved"] = True
        if is_terminal_target_unresolved: out_attr["attribution_unresolved"] = True
        if u_cause == "robot_self_occlusion": out_attr["robot_self_block"] = True
        if is_reobs_eligible: out_attr["reobservation_available"] = True
        if is_contract_or_perception_block:
            out_attr["blocking_receipt"] = {k: last_block[k] for k in ("step", "tool", "code", "collision_phase", "blocking_entity_id", "unknown_cause", "recovery_action", "distance_to_goal_m", "safe_travel_fraction", "cursor") if last_block.get(k) is not None}
        return out_attr

    if (verify_result or {}).get("status") == "unverified":
        return {
            "layer": "control", "code": "verification_unavailable",
            "recommended_owner": "host", "auto_repair_eligible": False,
            "summary": _controlled_verifier_text(verify_result),
        }

    raw_detail = str((verify_result or {}).get("detail") or "")  # classification input only, never emitted
    detail = _controlled_verifier_text(verify_result) or "Task verification criteria not yet satisfied."
    detail_lc_source = raw_detail.lower()
    raw_metrics = (verify_result or {}).get("metrics")
    metrics: Mapping[str, Any] = raw_metrics if isinstance(raw_metrics, Mapping) else {}

    if proxy is not None:
        stat_ticks = metrics.get("stationary_ticks")
        if stat_ticks is None:
            stat_ticks = getattr(proxy, "terminal_stationary_ticks", None)
        active_steps = metrics.get("active_skill_ticks")
        if active_steps is None:
            active_steps = getattr(proxy, "total_physical_steps", 0)
        final_rem = getattr(proxy, "final_remaining_steps", None)
        init_rem = getattr(proxy, "initial_remaining_steps", None)
        detail_lc = detail_lc_source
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
            return _policy_repair(
                "horizon_exhausted_unsettled",
                f"Episode exhausted step budget or failed safe terminal rest before horizon "
                f"(active_steps={active_steps}, remaining_steps={final_rem}, stationary_ticks={stat_ticks}). "
                f"Reserve measured `go_home` + `finish_episode` budget before starting another cycle. {detail}",
            )

        phys_used = int(getattr(proxy, "total_physical_steps", 0) or 0)
        act_calls = int(getattr(proxy, "actuation_call_count", 0) or 0)
        if phys_used == 0 and act_calls == 0 and len(proxy.methods) > 0 and (init_rem is None or int(init_rem) >= 4):
            trace = getattr(proxy, "trace", ())
            last = trace[-1] if trace else {}
            outcome = last.get("outcome") or {}
            if (last.get("action") == "es_query_affordances"
                    and outcome.get("decision") == "insufficient_grasp_geometry"
                    and outcome.get("cursor_source") == "step_receipt" and outcome.get("cursor")
                    and outcome.get("freshness_status") == "fresh"
                    and _extract_field(policy_return, "status") == "paused_for_operator"):
                args = last.get("arguments") or {}
                return _policy_repair(
                    "paused_after_insufficient_grasp_geometry",
                    f"The final affordance query for {args.get('entity_id')!r} "
                    f"with contact_mode={args.get('contact_mode')!r} reported "
                    f"{outcome.get('reason') or 'insufficient_grasp_geometry'} at {outcome['cursor']}. "
                    "The policy paused before dispatch. This receipt covers the queried geometry.",
                )
            return _policy_repair(
                "zero_actuation_self_block",
                f"Policy exited after {len(proxy.methods)} read-only call(s) with 0 actuation dispatches "
                f"(remaining_steps={init_rem}). Compare the exit condition and the arguments and receipts "
                f"of exploratory and runtime reads. Re-establish missing evidence in the current scene. {detail}",
            )

        if isinstance(init_rem, int) and init_rem >= 100:
            if phys_used == 0 and len(proxy.methods) > 0:
                return _policy_repair(
                    "premature_exit_with_budget",
                    f"Policy exited after {len(proxy.methods)} call(s) with 0 physical actuation steps "
                    f"(budget={init_rem} steps unused). Relax overly strict pre-actuation filtering/querying. {detail}",
                )
            score_100 = metrics.get("native_score_100")
            ret_st = (
                str(policy_return.get("status") or "").strip().lower()
                if isinstance(policy_return, Mapping)
                else ""
            )
            explicit_early_stop = ret_st in ("partial", "aborted", "budget_stop", "stopped_early", "timeout_guard", "no_targets")
            partial_progress = isinstance(score_100, (int, float)) and not isinstance(score_100, bool) and 0.0 < float(score_100) < 99.9
            if isinstance(final_rem, int) and final_rem >= max(160, int(0.22 * init_rem)) and (partial_progress or explicit_early_stop):
                return _policy_repair("premature_exit_with_budget", f"Policy terminated early with {final_rem}/{init_rem} steps unused (used {phys_used} steps, return_status={ret_st or 'n/a'}) while task remained incomplete: {detail}")

    if isinstance(policy_return, Mapping):
        score_100 = metrics.get("native_score_100")
        if isinstance(score_100, (int, float)) and not isinstance(score_100, bool) and float(score_100) <= 0.0:
            claimed_n = 0
            for ck in ("completed_count", "placed_count", "packed_count", "swept_count", "packed", "placed", "completed_targets", "items_done", "verified_count"):
                val = policy_return.get(ck)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0: claimed_n = max(claimed_n, int(val))
                elif isinstance(val, list) and len(val) > 0: claimed_n = max(claimed_n, len(val))
            if claimed_n > 0:
                return _policy_repair("optimistic_false_positive", f"Policy self-reported {claimed_n} completed item(s), but independent verifier scored 0.0/100 (open-loop completion assumption or uncalibrated placement target). {detail}")

    if proxy is not None and getattr(proxy, "total_physical_steps", 0) > 0 and verify_result and verify_result.get("passed") is False:
        if pause := _pause_after_approach_read(getattr(proxy, "trace", []), policy_return):
            return _policy_repair("paused_after_clear_approach", pause)

    return {"layer": "control", "code": "task_verification_failed", "recommended_owner": "trax_policy", "auto_repair_eligible": True, "summary": detail}
