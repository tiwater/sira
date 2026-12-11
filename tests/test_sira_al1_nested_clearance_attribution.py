"""sira-al1: attribution must surface a nested swept-clearance block even when preview_motion says done."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

from sira.attribution import classify_mcp_execution
from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import GovernedMcpProxy, execute_sandboxed_python

POLICY = """\
def run_policy(mcp, params):
    mcp.preview_motion(arm="left_arm", waypoints_xyz_m=[[0.1, 0.0, 0.2]])
    return {"status": "paused_for_operator", "summary": "Measured clearance does not permit this path."}
"""

POLICY_TWICE = """\
def run_policy(mcp, params):
    mcp.preview_motion(arm="left_arm", waypoints_xyz_m=[[0.1, 0.0, 0.2]])
    mcp.preview_motion(arm="left_arm", waypoints_xyz_m=[[0.1, 0.0, 0.2]])
    return {"status": "paused_for_operator", "summary": "Measured clearance does not permit this path."}
"""


def _cursor(revision: int) -> dict[str, Any]:
    return {"scene_id": "sira_scene", "epoch": 3, "revision": revision}


def _blocked_payload(revision: int = 2) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "done",
        "physical_steps": 0,
        "violated_limit": None,
        "telemetry": {},
        # Top-level dry-run success deliberately masks the nested measured blockage.
        "swept_clearance": {
            "decision": "blocked",
            "safe_travel_fraction": 0.1429,
            "blocking_entity_id": "obj_14",
            "reason": "swept_volume_collision_with_measured_surface",
            "unknown_cause": None,
            "reobservation_hint": {"recovery_action": "replan_clearance_path"},
            "cursor": _cursor(revision),
            "scene_cursor": _cursor(revision),
        },
    }


def _clear_payload(revision: int) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "done",
        "physical_steps": 0,
        "violated_limit": None,
        "telemetry": {},
        "swept_clearance": {
            "decision": "clear",
            "safe_travel_fraction": 1.0,
            "blocking_entity_id": None,
            "reason": "swept_corridor_verified_observed_free",
            "cursor": _cursor(revision),
            "scene_cursor": _cursor(revision),
        },
    }


def _run(payloads: list[dict[str, Any]], tmp_path: Path, *, policy: str = POLICY) -> tuple[GovernedMcpProxy, Any, str | None]:
    queue = deque(payloads)
    server = McpServer("al1-fixture")
    server.register_tool(
        McpToolSpec(
            name="preview_motion",
            description="Dry-run fixture with nested swept clearance.",
            input_schema={
                "type": "object",
                "properties": {"arm": {"type": "string"}, "waypoints_xyz_m": {"type": "array"}},
                "additionalProperties": False,
            },
            read_only=True,
            idempotent=True,
        ),
        lambda _args: dict(queue.popleft()),
    )
    client = McpClient(transport="local", local_server=server)
    proxy = GovernedMcpProxy(client, server.list_tools_dicts(), journal_path=tmp_path / "al1.sqlite", run_tag="al1")
    ret, err = execute_sandboxed_python(policy, proxy, entry_fn="run_policy", params={})
    return proxy, ret, err


def _attribute(proxy: GovernedMcpProxy, ret: Any, verify: dict[str, Any]) -> dict[str, Any]:
    return classify_mcp_execution(
        ast_check={"compliant": True},
        proxy=proxy,
        verify_result=verify,
        runtime_error=None,
        policy_return=ret,
    )


def test_nested_swept_block_is_attributed_even_when_preview_says_done(tmp_path: Path) -> None:
    proxy, ret, err = _run([_blocked_payload()], tmp_path)
    assert err is None
    assert proxy.perception_blocks and proxy.perception_blocks[-1]["code"] == "swept_corridor_blocked"
    block = proxy.perception_blocks[-1]
    assert block["blocking_entity_id"] == "obj_14" and block["safe_travel_fraction"] == 0.1429
    assert "swept_volume_collision" in block["detail"]
    assert proxy.dry_run_refusals and proxy.dry_run_refusals[-1]["violated_limit"] == "swept_clearance_blocked"

    attr = _attribute(proxy, ret, {"passed": False, "detail": "task_verification_failed"})
    assert attr["layer"] == "policy" and attr["code"] == "swept_corridor_blocked"
    assert attr["auto_repair_eligible"] is True
    assert "obj_14" in attr["summary"] and "0.1429" in attr["summary"]


def test_later_clear_preview_at_newer_cursor_resolves_block(tmp_path: Path) -> None:
    proxy, ret, err = _run([_blocked_payload(revision=2), _clear_payload(revision=4)], tmp_path, policy=POLICY_TWICE)
    assert err is None
    assert proxy.perception_blocks == []
    proxy.total_physical_steps = 2975  # the episode did move; only the clearance block was resolved
    proxy.actuation_call_count = 12
    attr = _attribute(proxy, ret, {"passed": False, "detail": "task_verification_failed"})
    assert attr["code"] == "task_verification_failed"  # resolved clearance is not reported as unresolved


def test_stale_clear_preview_does_not_resolve_block(tmp_path: Path) -> None:
    proxy, ret, err = _run([_blocked_payload(revision=4), _clear_payload(revision=1)], tmp_path, policy=POLICY_TWICE)
    assert err is None
    assert proxy.perception_blocks and proxy.perception_blocks[-1]["cursor"]["revision"] == 4
    attr = _attribute(proxy, ret, {"passed": False, "detail": "task_verification_failed"})
    assert attr["layer"] == "policy" and attr["code"] == "swept_corridor_blocked"


def test_missing_verifier_controls_remain_verification_unavailable(tmp_path: Path) -> None:
    plain = {"ok": True, "status": "done", "physical_steps": 0, "violated_limit": None, "telemetry": {}}
    proxy, ret, err = _run([plain], tmp_path)
    assert err is None
    attr = _attribute(proxy, ret, {"status": "unverified", "passed": False, "detail": "No verifier receipt."})
    assert attr["layer"] == "control" and attr["code"] == "verification_unavailable"


def test_post_motion_pause_uses_only_the_last_fresh_approach_receipt(tmp_path: Path) -> None:
    from sira.self_audit import extract_step_outcome_projection

    proxy, ret, err = _run([_clear_payload(2)], tmp_path)
    assert err is None
    proxy.total_physical_steps = 10
    proxy.actuation_call_count = 1
    step = {"step": 3, "action": "es_query_affordances", "arguments": {"entity_id": "fixture-part"}}
    payload = {"status": "ready", "freshness_status": "fresh", "cursor": _cursor(3),
               "approach_clearance": {"decision": "clear", "scene_cursor": _cursor(3)}}
    step["outcome"] = extract_step_outcome_projection(step, raw_payload=payload)
    proxy.trace.append(step)
    verifier = {"passed": False, "detail": "native SLO missed"}
    expected = _attribute(proxy, ret, verifier)
    assert expected["code"] == "paused_after_clear_approach"
    assert "approach_clearance=clear" in expected["summary"] and "No subsequent contact-segment preview" in expected["summary"]
    # A claimed pause reason cannot establish the producer's verdict or freshness.
    for change in ({"decision": "blocked"}, {"freshness_status": "stale"}, {"cursor": _cursor(1)},
                   {"cursor_source": "episode_active_cursor"}):
        proxy.trace[-1] = {**step, "outcome": {**step["outcome"], **change}}
        assert _attribute(proxy, ret, verifier)["code"] != "paused_after_clear_approach"
    proxy.trace[-1] = step
    assert _attribute(proxy, {"status": "completed"}, verifier)["code"] != "paused_after_clear_approach"
    assert _attribute(proxy, ret, {"passed": True})["code"] == "passed"


def test_paused_geometry_diagnosis_requires_direct_fresh_final_receipt(tmp_path: Path) -> None:
    proxy, ret, err = _run([_clear_payload(2)], tmp_path)
    assert err is None
    outcome = {"decision": "insufficient_grasp_geometry", "reason": "ungraspable_exceeds_jaw_width",
               "cursor_source": "step_receipt", "cursor": _cursor(3), "freshness_status": "fresh"}
    step = {"action": "es_query_affordances", "arguments": {"entity_id": "part", "contact_mode": "wrap"}}
    proxy.trace.append({**step, "outcome": outcome})
    verifier = {"passed": False, "detail": "no progress"}
    result = _attribute(proxy, ret, verifier)
    assert result["code"] == "paused_after_insufficient_grasp_geometry"
    assert "ungraspable_exceeds_jaw_width" in result["summary"]
    for change in ({"cursor_source": "episode_active_cursor"}, {"freshness_status": "stale"}):
        proxy.trace[-1] = {**step, "outcome": {**outcome, **change}}
        assert _attribute(proxy, ret, verifier)["code"] != result["code"]


def test_zero_safe_prefix_preserves_independent_sampled_collision_distance(tmp_path: Path) -> None:
    from sira.self_audit import build_causal_episode_digest

    payload = _blocked_payload()
    payload["swept_clearance"].update(safe_travel_distance_m=0.0, safe_travel_fraction=0.0,
                                      first_collision_path_distance_m=0.175,
                                      first_unobserved_path_distance_m=0.0)
    proxy, ret, err = _run([payload], tmp_path)
    assert err is None
    outcome = proxy.trace[-1]["outcome"]
    assert outcome["decision"] == "blocked" and outcome["safe_travel_fraction"] == 0.0
    for field, distance in (("first_collision_path_distance_m", 0.175), ("first_unobserved_path_distance_m", 0.0)):
        assert outcome[field] == proxy.perception_blocks[-1][field] == proxy.dry_run_refusals[-1][field] == distance
        assert field in str(build_causal_episode_digest(proxy.trace))
    detail = _attribute(proxy, ret, {"passed": False})["summary"]
    assert "certified_prefix_fraction=0.0" in detail and "first_collision_path_distance_m=0.175" in detail


def test_ik_rejection_survives_clear_approach_projection_and_archived_receipt() -> None:
    import json
    from sira.self_audit import extract_step_outcome_projection

    step = {"step": 5, "action": "es_query_affordances"}
    payload = {"decision": "blocked", "reason": "all_grasp_proposals_ik_unreachable",
               "cursor": _cursor(3), "approach_clearance": {"decision": "clear", "cursor": _cursor(2)}}
    outcome = extract_step_outcome_projection(step, raw_payload=payload)
    assert (outcome["decision"], outcome["reason"], outcome["cursor"]) == (
        "blocked", payload["reason"], _cursor(3))
    archived = {**step, "outcome": {"decision": "clear", "verdict_field": "approach_clearance"},
                "result_preview": json.dumps(payload)}
    assert extract_step_outcome_projection(archived) == outcome


def test_terminal_affordance_pause_binds_target_and_preserves_aperture_uncertainty():
    from types import SimpleNamespace
    from sira.self_audit import extract_step_outcome_projection

    cursor = {"scene_id": "fixture", "epoch": 2, "revision": 3}
    last = {"step": 3, "action": "es_query_affordances", "arguments": {"entity_id": "cup", "max_jaw_width_m": 0.09}}
    ready = {
        "entity_id": "cup", "cursor": cursor, "decision": "ready", "status": "ready",
        "freshness_status": "fresh", "ungraspable_exceeds_jaw_width": False,
        "best_proposal": {"required_jaw_width_m": 0.09, "ik_feasible": True},
        "approach_clearance": {"decision": "clear", "scene_cursor": cursor},
    }
    state = {"step": 1, "action": "get_robot_state"}
    state["outcome"] = extract_step_outcome_projection(state, raw_payload={"embodiment": {"max_jaw_width_m": 0.09}})
    old = {"step": 2, "action": "es_query_affordances", "arguments": {"entity_id": "carafe"}}
    old_block = {"step": 2, "code": "decision_unknown", "detail": "carafe opposing faces unobserved"}
    proxy = SimpleNamespace(trace=[state, old, last], non_idempotent_counts={}, unknown_events_observed=0,
                            limit_refusals=[], perception_blocks=[old_block])
    pause = {"status": "paused_for_operator", "blocked_entity_id": "cup", "scene_cursor": cursor}
    def classify(payload, returned):
        last["outcome"] = extract_step_outcome_projection(last, raw_payload=payload)
        return _attribute(proxy, returned, {"passed": False})

    for reason in ("Aperture was too large.", "Neighbor clearance is unconfirmed.", "Contact posture is unconfirmed."):
        attribution = classify(ready, {**pause, "summary": reason})
        assert attribution["code"] == "paused_after_ready_candidate"
        assert reason in attribution["summary"] and "reason for the local branch are unverified" in attribution["summary"]
    over = {**ready, "decision": "insufficient_grasp_geometry", "status": "insufficient_grasp_geometry",
            "ungraspable_exceeds_jaw_width": True, "reason": "ungraspable_exceeds_jaw_width", "best_proposal": None}
    genuine = classify(over, pause)
    assert genuine["code"] == "queried_grasp_exceeds_jaw_width" and not genuine["auto_repair_eligible"]
    for returned in ({**pause, "blocked_entity_id": "other"}, {**pause, "scene_cursor": {**cursor, "revision": 2}}):
        assert classify(ready, returned)["code"] != "paused_after_ready_candidate"
    assert classify({**ready, "freshness_status": "stale"}, pause)["code"] != "paused_after_ready_candidate"


def test_terminal_target_keeps_historical_observations_out_of_probe_selection():
    from sira.probing import build_failure_hypothesis_ledger

    older = {"scene_id": "sira_scene", "epoch": 3, "revision": 2}
    latest = {**older, "revision": 3}
    entity = "cup"
    earlier_issue = {"tool": "es_query_affordances", "decision": "unknown", "cursor": older,
                     "reason": "opposing_handle_contacts_require_reobservation", "count": 2,
                     "first_step": 3, "last_step": 7, "sample": {"reobservation_hint": {"target_entity_id": "carafe"}}}
    terminal = {"step": 9, "action": "es_query_affordances", "arguments": {"entity_id": entity},
                "outcome": {"entity_id": entity, "decision": "clear", "verdict_field": "approach_clearance",
                            "cursor_source": "step_receipt", "cursor": latest, "freshness_status": "fresh",
                            "aperture_evidence": {"status": "ready", "exceeds": False, "ik_feasible": True,
                                                  "required_m": 0.090, "cursor": latest}}}
    ret = {"status": "paused_for_operator", "blocked_entity_id": entity, "scene_cursor": latest}
    receipt = {"mcp_trace": [terminal], "return_value": ret, "physical_steps": 0,
               "causal_digest": {"decision_outcomes": [earlier_issue]}, "attribution": {"auto_repair_eligible": True}}
    tools = [{"name": "es_query_affordances", "annotations": {"readOnlyHint": True}}]
    ledger = build_failure_hypothesis_ledger(receipt, tools)
    assert ledger["terminal_target"] == {"entity_id": entity, "scene_cursor": latest, "step": 9}
    assert ledger["missing_observations"] == [] and ledger["hypotheses"] == []
    assert ledger["historical_missing_observations"][0]["sample"] == earlier_issue["sample"]
    assert ledger["probe_decision"] == "skip_direct_diagnosis_sufficient"
    unbound = build_failure_hypothesis_ledger({**receipt, "return_value": {**ret, "scene_cursor": older}}, tools)
    assert unbound["probe_decision"] == "eligible_for_discriminative_probe" and unbound["missing_observations"]


def test_sira_11rx_mixed_transit_evidence_does_not_establish_a_policy_defect():
    from types import SimpleNamespace
    cursor = _cursor(7)
    reason = "no_feasible_affordance_proposal"
    end = {"step": 8, "action": "es_query_affordances", "arguments": {"entity_id": "item"},
           "outcome": {"entity_id": "item", "cursor": cursor, "freshness_status": "fresh", "cursor_source": "step_receipt",
                       "aperture_evidence": {"cursor": cursor, "status": "blocked", "reason": reason}}}
    pause = {"status": "paused_for_operator", "blocked_entity_id": "item", "scene_cursor": cursor}
    def classify(decisions):
        previews = [{"action": "preview_motion", "outcome": {"cursor": cursor, "decision": d,
                     "safe_travel_distance_m": 0}} for d in decisions]
        proxy = SimpleNamespace(trace=[*previews, end], non_idempotent_counts={}, unknown_events_observed=0,
                                limit_refusals=[], perception_blocks=[{"code": "decision_blocked", "detail": reason}])
        return _attribute(proxy, pause, {"passed": False})
    mixed = classify(["unknown", "blocked", "limit_refusal"])
    assert mixed["code"] == "no_certified_transit_or_contact" and not mixed["auto_repair_eligible"]
    for decisions in (["blocked"], ["limit_refusal"], ["unknown", "clear"]):
        assert classify(decisions)["auto_repair_eligible"]


def test_sira_h767_readonly_mode_control_preserves_constraints_and_transit(tmp_path):
    from types import SimpleNamespace as N
    from sira.probing import probe_contact_request_scope
    cur = _cursor(7)
    args = {"entity_id": "vessel", "arm": "left", "contact_mode": "specific", "keep_upright": True, "intent": "use the specified part"}
    alternative = {"cursor": cur, "status": "ready", "freshness_status": "fresh", "entity_id": "vessel", "source": "evidencescene_fixture",
                   "best_proposal": {"candidate_id": "c", "target_part": "other", "ik_feasible": True,
                                     "approach_clearance": {"scene_cursor": cur, "candidate_id": "c", "decision": "clear"}}}
    calls = []
    class Client:
        def rpc(self, method, params):
            calls.append((method, params))
            return {}, {"result": {"structuredContent": alternative}}, 0
    tool = {"name": "es_query_affordances", "annotations": {"readOnlyHint": True, "idempotentHint": True},
            "inputSchema": {"type": "object", "additionalProperties": True, "properties": {"contact_mode": {"enum": ["specific", "auto"]}}}}
    engine = N(objective=N(slos=N(enable_discriminative_probe=True, max_discriminative_probes=1)), _cancel_token=None,
               runtime=N(journal_path=tmp_path/"journal.sqlite"), world=N(mcp_client=Client(), policy_tools=lambda:[tool], episode_generation=4))
    end = {"action": "es_query_affordances", "read_only": True, "arguments": args, "outcome": {"decision": "unknown",
           "entity_id":"vessel", "cursor":cur, "source":"evidencescene_fixture", "cursor_source":"step_receipt", "freshness_status":"fresh",
           "reobservation_hint":{"target_entity_id":"vessel"}}}
    summary = {"action": "es_get_scene_summary", "outcome":{"cursor":cur},
               "spatial_entities":{"vessel":{"visibility":"verified","label_ambiguity":False}}}
    ev = N(split_kind="seen_dev", infra_failure=False, runtime_error=None, physical_steps=0, non_readonly_calls=0,
           evidence_id="e", skill_sha256="p", seed=0, task_id="fixture", attribution={"code":"decision_unknown"},
           return_value={"status":"paused_for_operator","blocked_entity_id":"vessel","scene_cursor":cur}, mcp_trace=[summary,end])
    snapshot = {"identity_verified":True,"episode_generation":4,"instruction":"Use the specified part only."}
    saved, rows = [], []
    def probe():
        return probe_contact_request_scope(engine,ev,snapshot,rows,lambda k,v:saved.append(v),None)
    diagnosis = probe()
    assert diagnosis["code"] == "contact_request_specific_uncertainty" and not diagnosis["auto_repair_eligible"]
    assert saved[0]["instruction_compatibility"] == saved[0]["transit_clearance"] == "unverified"
    assert calls == [("tools/call", {"name":"es_query_affordances","arguments":{**args,"contact_mode":"auto"}})]
    assert probe() is None and len(calls) == 1
    rows.clear()
    alternative["best_proposal"]["ik_feasible"] = False
    assert probe() is None and len(calls) == 2
    rows.clear()
    ev.infra_failure = True
    assert probe() is None and len(calls) == 2


def test_sira_lp2r_bound_blocked_sweeps_are_geometric_exclusions():
    from copy import deepcopy
    from sira.attribution import terminal_affordance_pause
    from sira.self_audit import extract_step_outcome_projection
    cur = _cursor(4)
    step = {"action":"es_query_affordances", "arguments":{"entity_id":"part"}}
    pause = {"status":"paused_for_operator", "blocked_entity_id":"part", "scene_cursor":cur}
    sweep = {"decision":"blocked", "scene_cursor":cur, "freshness_status":"fresh", "first_obstacle_xyz_m":[0,.1,.3],
             "supporting_observations":[{"observation_id":"sensor-3","epoch":cur["epoch"],"revision":4}]}
    raw = {"entity_id":"part", "status":"blocked", "decision":"blocked", "scene_cursor":cur, "source":"evidencescene_fixture",
           "freshness_status":"fresh", "metrics":{"handle_approach_receipts":[deepcopy(sweep), deepcopy(sweep)]}}
    def attribution():
        outcome = extract_step_outcome_projection(step, raw_payload=raw)
        return terminal_affordance_pause([{**step, "outcome":outcome}],pause)
    assert attribution()["code"] == "queried_approaches_measurably_blocked"
    for change in ({"decision":"unknown"},{"first_obstacle_xyz_m":None},{"supporting_observations":[]},{"scene_cursor":_cursor(3)}):
        raw["metrics"]["handle_approach_receipts"][0] = {**sweep, **change}
        assert attribution() is None


def test_sira_4hyb_arm_preview_veto_is_before_dispatch_and_preserves_aperture(tmp_path):
    host_calls = []
    server = McpServer("preview-gate")
    previews = deque([_blocked_payload(3), _clear_payload(2), _clear_payload(4)])
    def action(args):
        host_calls.append(args)
        return {"ok": True, "status":"done","physical_steps":1}
    for name in ("preview_motion","move_arms","set_gripper"):
        read = name == "preview_motion"
        server.register_tool(McpToolSpec(name=name, description=name, read_only=read,idempotent=read,
                             input_schema={"type":"object","additionalProperties":True}),
                             (lambda args: previews.popleft()) if read else action)
    proxy = GovernedMcpProxy(McpClient(transport="local",local_server=server),server.list_tools_dicts(),
                             journal_path=tmp_path/"wal", run_tag="fixture")
    path=[[.2,0,.3]]
    proxy.preview_motion(arm="left",waypoints_xyz_m=path)
    proxy.set_gripper(arm="left",open_ratio=.35,command_id="prepare")
    assert not proxy.acted_after_perception_block
    proxy.preview_motion(arm="left",waypoints_xyz_m=path)
    refused=proxy.move_arms(waypoints_by_arm={"left":path},command_id="veto")
    assert refused["physical_steps"] == 0 and not refused["ok"] and len(host_calls) == 1
    assert _attribute(proxy,{},{"passed":False})["code"] == "refused_unverified_motion"
    proxy.preview_motion(arm="left",waypoints_xyz_m=path)
    assert proxy.move_arms(waypoints_by_arm={"left":path},command_id="allowed")["ok"]
    assert len(host_calls) == 2


def test_sira_edvv_first_uncertainty_and_failure_are_separate_steps():
    from sira.self_audit import build_causal_episode_digest, localize_episode_stage_timeline
    trace=[{"step":i,"action":"preview_motion","state":d,"outcome":{"decision":d}} for i,d in
           [(2,"unknown"),(5,"blocked"),(7,"blocked")]]
    result=localize_episode_stage_timeline(trace,verify_result={"passed":False})
    assert result["first_uncertain_step"] == 2 and result["first_failed_step"] == 5
    for step in trace:
        step["arguments"] = {"arm":"left"}
    trace.insert(0, {"step":1, "action":"set_gripper", "read_only":False, "arguments":{"arm":"left"}, "telemetry":{"phys_steps":3}})
    trace.append({"step":8, "action":"set_gripper", "read_only":False, "arguments":{"arm":"left"}, "telemetry":{"phys_steps":7}})
    assert build_causal_episode_digest(trace)["gripper_activity_by_arm"]["left"] == {
        "calls":2, "physical_steps":10, "after_first_rejected_preview":1, "first_gripper_step_after_rejected_preview":8}


def test_post_actuation_observability_loss_after_prior_ready_routes_to_policy_repair():
    from types import SimpleNamespace

    def _run(trace, detail="opposing_handle_contacts_require_reobservation", step=6):
        proxy = SimpleNamespace(
            trace=trace,
            perception_blocks=[{"step": step, "tool": "es_query_affordances", "code": "decision_unknown", "detail": detail}],
            total_physical_steps=860 if any(r.get("read_only") is False for r in trace) else 0,
            actuation_call_count=sum(1 for r in trace if r.get("read_only") is False),
            non_idempotent_counts={}, duplicate_non_idempotent=False, unreconciled_unknown=False,
            unknown_events_observed=0, queried_after_unknown=False, stale_world_acted=False,
            acted_after_perception_block=False, actuation_refusals=[], dry_run_refusals=[],
            limit_refusals=[], schema_key_misses=[], call_count=len(trace), rpc_errors=[],
        )
        return classify_mcp_execution(
            ast_check={"compliant": True}, runtime_error=None, proxy=proxy,
            policy_return={"status": "paused_for_operator", "summary": detail}, verify_result={"passed": False},
        )

    # Positive control: same (tool, entity_id) returned clear/ready before physical actuation, then unknown on re-query -> policy repair.
    trace_ok = [
        {"step": 2, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "outcome": {"decision": "clear"}},
        {"step": 4, "action": "move_arms", "read_only": False, "arguments": {"waypoints_by_arm": {"left_arm": []}}, "outcome": {"decision": "done"}},
        {"step": 6, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe"}, "outcome": {"decision": "unknown"}},
    ]
    res_pos = _run(trace_ok)
    assert res_pos["code"] == "decision_unknown" and res_pos["layer"] == "policy" and res_pos["auto_repair_eligible"] is True

    # Negative control 1: no prior ready call on that entity -> stays perception fault.
    res_no_prior = _run([trace_ok[1], trace_ok[2]])
    assert res_no_prior["code"] == "decision_unknown" and res_no_prior["layer"] == "perception" and res_no_prior["auto_repair_eligible"] is False

    # Negative control 2: no physical actuation between ready and unknown (spontaneous sensor collapse) -> stays perception fault.
    res_no_act = _run([trace_ok[0], trace_ok[2]])
    assert res_no_act["code"] == "decision_unknown" and res_no_act["layer"] == "perception" and res_no_act["auto_repair_eligible"] is False

    # Negative control 3: different entity succeeded earlier -> stays perception fault.
    res_diff_eid = _run([{**trace_ok[0], "arguments": {"entity_id": "cup"}}, trace_ok[1], trace_ok[2]])
    assert res_diff_eid["code"] == "decision_unknown" and res_diff_eid["layer"] == "perception" and res_diff_eid["auto_repair_eligible"] is False

    # Positive control 2: later different contact_mode ready call after actuation must not mask earlier matching-mode ready before actuation.
    trace_multi = [
        {"step": 2, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe", "contact_mode": "handle_wrap"}, "outcome": {"decision": "clear"}},
        {"step": 4, "action": "move_arms", "read_only": False, "arguments": {"waypoints_by_arm": {"left_arm": []}}, "outcome": {"decision": "done"}},
        {"step": 5, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe", "contact_mode": "antipodal"}, "outcome": {"decision": "clear"}},
        {"step": 6, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carafe", "contact_mode": "handle_wrap"}, "outcome": {"decision": "unknown"}},
    ]
    res_multi = _run(trace_multi)
    assert res_multi["code"] == "decision_unknown" and res_multi["layer"] == "policy" and res_multi["auto_repair_eligible"] is True

    # Negative control 5: only a different contact_mode succeeded before actuation -> stays perception fault.
    res_diff_mode = _run([{**trace_multi[0], "arguments": {"entity_id": "carafe", "contact_mode": "antipodal"}}, trace_multi[1], trace_multi[3]])
    assert res_diff_mode["code"] == "decision_unknown" and res_diff_mode["layer"] == "perception" and res_diff_mode["auto_repair_eligible"] is False

    # Negative control 4: stale clock / calibration fault after actuation -> stays perception fault.
    res_stale = _run(trace_ok, detail="stale_sensor_clock_mismatch")
    assert res_stale["code"] == "decision_unknown" and res_stale["layer"] == "perception" and res_stale["auto_repair_eligible"] is False


def test_sira_tg9y_superseded_verified_alias_routes_to_policy_while_genuine_occlusion_stays_perception() -> None:
    """sira-tg9y: only ES-owned explicit superseded_by_entity_id bound to the exact fresh step_receipt cursor routes to policy repair; proximity alone, adjacent unrelated entities, and refreshed/stale cursors preserve perception uncertainty."""
    from copy import deepcopy
    from types import SimpleNamespace
    from sira.attribution import classify_mcp_execution
    from sira.self_audit import project_spatial_entity_evidence

    cur4 = {"scene_id": "sira_scene", "epoch": 5, "revision": 4}
    # Verify self_audit preserves ES-owned superseded_by_entity_id without fabricating it
    projected = project_spatial_entity_evidence(
        "es_get_scene_summary", {},
        {
            "entity_states_3d": {
                "bowl": {"obb": {"center_xyz_m": [0.2095, -0.0557, 0.018]}, "visibility": "verified"},
                "blue bowl": {"obb": {"center_xyz_m": [0.2095, -0.0557, 0.018]}, "visibility": "unknown", "superseded_by_entity_id": "bowl"},
                "table_surface": {"obb": {"center_xyz_m": [0.2095, -0.0557, 0.008]}, "visibility": "verified"},
            },
            "entity_lifecycles": {
                "bowl": {"state": "in_fov_verified"}, "blue bowl": {"state": "in_fov_verified"}, "table_surface": {"state": "in_fov_verified"},
            },
        },
    )
    assert projected["blue bowl"]["superseded_by_entity_id"] == "bowl"
    assert "superseded_by_entity_id" not in projected["table_surface"]

    base_trace = [
        {
            "step": 5, "action": "es_get_scene_summary", "read_only": True,
            "arguments": {"refresh": True, "concepts": ["bowl", "cloth"]},
            "spatial_entities": deepcopy(projected),
            "outcome": {"step": 5, "tool": "es_get_scene_summary", "decision": "ok", "cursor": cur4, "cursor_source": "step_receipt", "freshness_status": "fresh"},
        },
        {
            "step": 8, "action": "es_query_affordances", "read_only": True,
            "arguments": {"entity_id": "blue bowl", "contact_mode": "rim_pinch"},
            "outcome": {"step": 8, "tool": "es_query_affordances", "decision": "unknown", "reason": "entity_unknown_requires_reobservation",
                        "cursor": cur4, "cursor_source": "step_receipt", "freshness_status": "fresh"},
        },
    ]

    def _run(trace: list[dict], *, detail: str = "entity_unknown_requires_reobservation") -> dict:
        proxy = SimpleNamespace(
            trace=trace, non_idempotent_counts={}, unknown_events_observed=0, queried_after_unknown=False,
            limit_refusals=[], actuation_refusals=[], dry_run_refusals=[], schema_key_misses=[],
            output_contract_violations=[], unresolved_steps=[], unresolved_commands=[], failed_calls=[],
            methods=[s["action"] for s in trace], total_physical_steps=0, non_readonly_calls=0,
            helper_faults=[], caught_helper_faults=[], skill_call_stack=[], skill_invocations=[], skill_faults=[],
            perception_blocks=[{"step": 8, "tool": "es_query_affordances", "code": "decision_unknown", "detail": detail}],
        )
        return classify_mcp_execution(
            ast_check={"compliant": True}, proxy=proxy, runtime_error=None,
            policy_return={"status": "paused_for_operator", "summary": "Live spatial queries found no feasible bowl grasp."},
            verify_result={"passed": False},
        )

    # Positive control: ES-owned explicit superseded_by_entity_id='bowl' bound to exact matching fresh step_receipt cursor
    pos = _run(base_trace)
    assert pos["layer"] == "policy" and pos["auto_repair_eligible"] is True and "`bowl`" in pos["summary"]

    # Negative control 1 (arch control): adjacent unrelated verified `table_surface` 10mm below unknown `blue bowl` (NO ES continuity) -> MUST stay perception!
    t_adj = deepcopy(base_trace)
    t_adj[0]["spatial_entities"].pop("bowl")
    t_adj[0]["spatial_entities"]["blue bowl"].pop("superseded_by_entity_id")
    r_adj = _run(t_adj)
    assert r_adj["layer"] == "perception" and r_adj["auto_repair_eligible"] is False

    # Negative control 2 (arch control): refreshed cursor between summary (rev 4) and affordance query (rev 5) -> MUST stay perception!
    t_refreshed = deepcopy(base_trace)
    t_refreshed[1]["outcome"]["cursor"] = {**cur4, "revision": 5}
    r_refreshed = _run(t_refreshed)
    assert r_refreshed["layer"] == "perception" and r_refreshed["auto_repair_eligible"] is False

    # Negative control 3: inherited cursor_source, stale freshness_status on EITHER receipt, or incomplete cursor (missing epoch/revision) -> MUST stay perception!
    for idx, patch in (
        (1, {"cursor_source": "episode_active_cursor"}),
        (1, {"freshness_status": "stale"}),
        (0, {"freshness_status": "stale"}),
        (0, {"cursor_source": "episode_active_cursor"}),
    ):
        t_cur = deepcopy(base_trace)
        t_cur[idx]["outcome"].update(patch)
        r_cur = _run(t_cur)
        assert r_cur["layer"] == "perception" and r_cur["auto_repair_eligible"] is False
    for bad_cur in ({"scene_id": "sira_scene"}, {"scene_id": "sira_scene", "epoch": 5}, {"scene_id": "", "epoch": 5, "revision": 4}, {"scene_id": "sira_scene", "epoch": True, "revision": 4}):
        t_inc = deepcopy(base_trace)
        t_inc[0]["outcome"]["cursor"] = dict(bad_cur)
        t_inc[1]["outcome"]["cursor"] = dict(bad_cur)
        r_inc = _run(t_inc)
        assert r_inc["layer"] == "perception" and r_inc["auto_repair_eligible"] is False

    # Negative control 4: genuine occlusion (target alias absent / unverified) or occluded lifecycle -> MUST stay perception!
    t_occ = deepcopy(base_trace)
    t_occ[0]["spatial_entities"]["bowl"]["visibility"] = "unknown"
    assert _run(t_occ)["layer"] == "perception"
    t_lc = deepcopy(base_trace)
    t_lc[0]["spatial_entities"]["blue bowl"]["lifecycle_state"] = "occluded"
    assert _run(t_lc)["layer"] == "perception"

    # Negative control 5: physical robot motion occurred between summary and affordance query -> MUST stay perception!
    t_moved = [base_trace[0], {"step": 6, "action": "move_arms", "read_only": False, "outcome": {"decision": "done"}}, base_trace[1]]
    assert _run(t_moved)["layer"] == "perception"


def test_sira_trce_tool_capsule_parity_and_fixed_camera_fov_attribution() -> None:
    """Plane-3 tool_capsules_local parity across RobotSpec/affordances/preview + Plane-4 fixed-camera FOV attribution (`sira-trce`)."""
    from types import SimpleNamespace
    from sira.canonical_mcp_host import SiraCanonicalMcpHost
    from sira.robot_driver import ActuatorCommand, ActuatorReceipt, EmbodimentSpec, RawSensorBundle

    spec = EmbodimentSpec(embodiment_id="widowx_fixed", frame_id="base_link", arms=("arm",), cameras=("main",), max_jaw_width_m=0.075)
    t_len, t_rad = spec.effective_tool_capsule_dims()
    assert t_len == 0.036 and t_rad == 0.018

    class _StubDriver:
        def get_embodiment_spec(self) -> EmbodimentSpec: return spec
        def reset(self, task_id: str, seed: int) -> dict[str, Any]: return {"task_id": task_id, "seed": seed}
        def read_raw_sensors(self) -> RawSensorBundle:
            return RawSensorBundle(instruction="pick", step_id=0, remaining_steps=50, eef_poses_by_arm={"arm": {"xyz_m": [0.2, 0.0, 0.2]}}, gripper_widths_by_arm={"arm": 0.075})
        def step_actuators(self, cmd: ActuatorCommand) -> ActuatorReceipt:
            return ActuatorReceipt(ok=True, status="done", physical_steps=0, telemetry={})
        def verify_episode(self) -> dict[str, Any]: return {"passed": False}

    captured: dict[str, Any] = {}
    class _StubBridge:
        has_ingested = True
        def upsert_robot_spec(self, **kw: Any) -> dict[str, Any]:
            captured["upsert"] = kw
            return {"status": "ok"}
        def query_entity_affordances(self, entity_id: str, **kw: Any) -> dict[str, Any]:
            captured["affordance"] = kw
            return {"status": "ready", "decision": "ready", "cursor": _cursor(1), "scene_cursor": _cursor(1), "candidates": []}

    host = SiraCanonicalMcpHost(_StubDriver(), es_bridge=_StubBridge())
    exp_cap = ({"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, -t_len], "radius_m": t_rad},)
    assert captured["upsert"]["tool_capsules_local"] == exp_cap

    host._handle_es_query_affordances({"entity_id": "carrot", "arm": "arm"})
    assert captured["affordance"]["tool_capsules_local"] == exp_cap

    # When driver publishes exact dynamic per-arm capsules, affordance query MUST forward them verbatim.
    dyn_caps = ({"p0_local_m": [0.0, 0.0, 0.0], "p1_local_m": [0.0, 0.0, -0.11], "radius_m": 0.025},)
    host._latest_sensors = RawSensorBundle(instruction="pick", step_id=0, remaining_steps=50, eef_poses_by_arm={"arm": {"xyz_m": [0.2, 0.0, 0.2]}}, tool_capsules_local_by_arm={"arm": dyn_caps})
    host._handle_es_query_affordances({"entity_id": "carrot", "arm": "arm"})
    assert captured["affordance"]["tool_capsules_local"] == dyn_caps

    # Plane 4: fixed-camera affordance out_of_camera_fov without prior ready+motion -> perception (non-repairable)
    def _classify_block(tool: str, u_cause: str, rec_act: str, trace: list[dict[str, Any]]) -> dict[str, Any]:
        blk = {"step": len(trace), "tool": tool, "code": "decision_unknown", "detail": f"{u_cause} ({rec_act})",
               "unknown_cause": u_cause, "recovery_action": rec_act}
        proxy = SimpleNamespace(trace=trace, non_idempotent_counts={}, unknown_events_observed=0, limit_refusals=[],
                                contact_aborts=[], output_contract_violations=[], schema_key_misses=[],
                                total_physical_steps=0, actuation_call_count=0, perception_blocks=[blk])
        return _attribute(proxy, {"status": "paused_for_operator"}, {"passed": False})

    blk_step = {"step": 1, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carrot"}, "outcome": {"decision": "unknown"}}
    unrec = _classify_block("es_query_affordances", "out_of_camera_fov", "reobservation_unavailable_fixed_cameras", [blk_step])
    assert unrec["layer"] == "perception" and unrec["auto_repair_eligible"] is False

    # Negative control 1: post-actuation observability loss (prior ready + move_arms pushed target out of FOV) -> policy!
    post_loss_trace = [
        {"step": 1, "action": "es_query_affordances", "read_only": True, "arguments": {"entity_id": "carrot"}, "outcome": {"status": "ready", "decision": "clear"}},
        {"step": 2, "action": "move_arms", "read_only": False, "outcome": {"decision": "done"}},
        {**blk_step, "step": 3},
    ]
    assert _classify_block("es_query_affordances", "out_of_camera_fov", "reobservation_unavailable_fixed_cameras", post_loss_trace)["layer"] == "policy"

    # Negative control 2: movable camera available -> policy!
    assert _classify_block("es_query_affordances", "out_of_camera_fov", "reposition_camera_or_target_and_reingest", [blk_step])["layer"] == "policy"

    # Negative control 3: preview_motion out_of_camera_fov (policy chose too-high waypoint) -> policy!
    pm_step = {"step": 1, "action": "preview_motion", "read_only": True, "arguments": {"arm": "arm"}, "outcome": {"decision": "unknown"}}
    assert _classify_block("preview_motion", "out_of_camera_fov", "reobservation_unavailable_fixed_cameras", [pm_step])["layer"] == "policy"

    # Negative control 4: robot_self_occlusion on fixed camera -> policy (can move occluding links)!
    assert _classify_block("es_query_affordances", "robot_self_occlusion", "reposition_occluding_robot_links_and_reingest", [blk_step])["layer"] == "policy"


