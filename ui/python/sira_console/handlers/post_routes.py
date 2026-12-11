"""POST command dispatcher for SIRA UI v2 (`dispatch_post_route`)."""
from __future__ import annotations

from http import HTTPStatus
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from sira.review_settings import save_review_round_limit

from ..scenarios import ScenarioConflict
from .audit_mcp_api import normalize_mcp_catalog
from .workspace_api import (
    WorkspaceNotFoundError,
    create_workspace_entry,
    switch_workspace_entry,
)


def dispatch_post_route(
    app: Any,
    path: str,
    body: Mapping[str, Any],
    json_response: Callable[[Any, int], Any],
) -> Any:
    if path in ("/api/workspaces", "/api/workspaces/create"):
        root_app = getattr(app, "_root_app", app)
        try:
            payload, status_code = create_workspace_entry(root_app, body)
            return json_response(payload, status_code)
        except FileExistsError as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.CONFLICT))
        except ValueError as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.BAD_REQUEST))
    if path in ("/api/workspaces/switch", "/api/workspaces/select"):
        root_app = getattr(app, "_root_app", app)
        try:
            payload, status_code = switch_workspace_entry(root_app, body)
            return json_response(payload, status_code)
        except WorkspaceNotFoundError as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.NOT_FOUND))
        except ValueError as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.BAD_REQUEST))
    if path == "/api/settings/models":
        return json_response(app.agent.set_model_availability(body.get("key"), body.get("enabled")), 200)
    if path == "/api/settings/review":
        return json_response({"max_review_rounds": save_review_round_limit(body.get("max_review_rounds"))}, 200)
    if path in ("/api/scenarios/create", "/api/scenarios/update", "/api/scenarios/delete"):
        try:
            app.scenarios.change(path.rsplit("/", 1)[1], body)
        except ScenarioConflict as exc:
            return json_response({"error": str(exc)}, int(HTTPStatus.CONFLICT))
        return json_response({"ok": True}, 200)
    if path == "/api/ops/episode/start":
        return json_response(app.episodes.start_async(body), 200)
    if path == "/api/ops/episode/abort":
        return json_response(app.episodes.abort(str(body.get("reason") or "Operator requested stop")), 200)
    if path == "/api/confirm":
        return json_response(app.driver.confirm_object(str(body.get("object_id", ""))), 200)
    if path == "/api/scene/select_surface":
        return json_response(app.select_scene_surface(body), 200)
    if path == "/api/reset":
        with app._lock:
            return json_response(app.driver.reset_scenario({"preset": str(body.get("preset", "default"))}), 200)
    if path == "/api/run":
        return json_response(app.run_single_scenario(body), 200)
    if path == "/api/shift/reconcile":
        return json_response(app.reconcile_ui_shift(body["command_id"]), 200)
    if path == "/api/shift/run":
        return json_response(app.run_ui_shift(body), 200)
    if path == "/api/embodiment/switch":
        if body.get("host_url") and not app.custom_hosts_enabled:
            return json_response(
                {"status": "unavailable", "detail": "Custom host connections are disabled for this console."},
                200,
            )
        return json_response(app.switch_embodiment(body), 200)
    if path in ("/api/mcp/inspect", "/api/mcp/call", "/api/mcp/read_resource"):
        if body.get("url") or body.get("command") or (
            "transport" in body and (path != "/api/mcp/inspect" or body["transport"] not in ("auto", "active"))
        ):
            return json_response(
                {"error": "Choose the configured MCP connection or the active host. Configure external transports when launching the console."},
                int(HTTPStatus.BAD_REQUEST),
            )
        with app._lock:
            if path == "/api/mcp/inspect":
                app._mcp_catalog_id = None
                catalog = normalize_mcp_catalog(app.mcp.inspect(body))
                app._mcp_catalog_id = uuid4().hex
                return json_response({**catalog, "catalog_id": app._mcp_catalog_id}, 200)
            if not app._mcp_catalog_id or body.get("catalog_id") != app._mcp_catalog_id:
                return json_response({"status": "catalog_changed"}, 200)
            invoke = app.mcp.call_tool if path == "/api/mcp/call" else app.mcp.read_resource
            result = invoke(body)
            result["state"] = normalize_mcp_catalog(result.get("state") or {})
            result["state"]["catalog_id"] = app._mcp_catalog_id
            return json_response(result, 200)
    if path == "/api/kb/rollback":
        return json_response(app.agent.rollback_to_commit(str(body.get("sha") or "")), 200)
    if path == "/api/kb/run_skill":
        return json_response(app.run_skill_request(body), 200)
    if path == "/api/evolve/probe":
        return json_response(app.agent.start_explore_async(body), 200)
    if path == "/api/evolve/synthesize":
        return json_response(app.agent.start_synthesize_async(body), 200)
    if path == "/api/evolve/execute":
        return json_response(app.agent.start_execute_async(body), 200)
    if path == "/api/evolve/verify_seeds":
        return json_response(app.agent.start_verify_multiseed_async(body), 200)
    if path == "/api/evolve/optimize_speed":
        return json_response(app.agent.start_optimize_speed_async(body), 200)
    req_body = dict(body)
    if path in ("/api/run/step", "/api/run/loop") and "scenario_id" in req_body:
        saved = next((item for item in app.active_scenarios() if item["id"] == req_body["scenario_id"]), None)
        if saved is None or saved["revision"] != req_body.get("scenario_revision"):
            return json_response({"status": "declined", "detail": "Scenario changed. Review it before starting."}, 200)
        req_body.update(task_id=saved["task_id"], task_instruction=saved["instruction"], explore_rounds=saved["rounds"])
    if path == "/api/run/step":
        return json_response(app.agent.start_step_async(req_body), 200)
    if path in ("/api/run/loop", "/api/evolve/auto"):
        return json_response(app.agent.start_closed_loop_async(req_body), 200)
    if path == "/api/evolve/abort":
        return json_response(app.agent.abort(str(req_body.get("reason") or "Aborted by operator")), 200)
    if path == "/api/evolve/select":
        return json_response(app.agent.select_iteration(int(req_body.get("iter_index", 0))), 200)
    if path == "/api/evolve/reset":
        return json_response(
            app.agent.reset_session(
                task_instruction=req_body.get("task_instruction"),
                task_id=req_body.get("task_id") or req_body.get("scenario_key"),
                explore_rounds=req_body.get("explore_rounds"),
            ),
            200,
        )
    if path == "/api/execution/start":
        return json_response(app.start_execution_job(req_body), 200)
    if path == "/api/execution/reset_task":
        return json_response(app.reset_execution_task(req_body), 200)
    if path == "/api/execution/confirm_recovery":
        return json_response(app.hitl.confirm_recovery(), 200)
    if path == "/api/execution/takeover":
        return json_response(
            app.hitl.request_takeover(reason=str(req_body.get("reason") or "Operator clicked Take over")),
            200,
        )
    if path == "/api/execution/select_target":
        return json_response(app.hitl.select_target(str(req_body.get("object_id") or "")), 200)
    if path == "/api/execution/pick_selected":
        return json_response(
            app.hitl.execute_selected_pick(
                max_drift_m=float(req_body.get("max_drift_m", 0.025)),
                replace_held=bool(req_body.get("replace_held", False)),
            ),
            200,
        )
    if path == "/api/execution/select_zone":
        return json_response(app.hitl.select_zone(str(req_body.get("zone_id") or "")), 200)
    if path == "/api/execution/place_selected":
        return json_response(app.hitl.execute_selected_place(max_drift_m=float(req_body.get("max_drift_m", 0.025))), 200)
    if path == "/api/execution/execute_operation":
        raw_steps = req_body.get("steps")
        steps = list(raw_steps) if isinstance(raw_steps, Sequence) and not isinstance(raw_steps, (str, bytes)) else []
        return json_response(
            app.hitl.execute_deduced_operation(steps=steps, max_drift_m=float(req_body.get("max_drift_m", 0.025))),
            200,
        )
    if path == "/api/execution/resolve_clarification":
        raw_cand_rev = req_body.get("candidate_revision")
        return json_response(
            app.hitl.resolve_clarification(
                selected_option=str(req_body.get("selected_option") or ""),
                request_id=str(req_body["request_id"]) if req_body.get("request_id") else None,
                candidate_revision=int(raw_cand_rev) if raw_cand_rev is not None else None,
                operator_note=str(req_body.get("operator_note") or ""),
                max_drift_m=float(req_body.get("max_drift_m", 0.025)),
            ),
            200,
        )
    if path == "/api/execution/interference":
        return json_response(
            app.hitl.apply_interference(
                kind=str(req_body.get("kind") or ""),
                params=req_body.get("params") if isinstance(req_body.get("params"), Mapping) else {},
            ),
            200,
        )
    if path == "/api/execution/rescan_scene":
        return json_response(app.hitl.rescan_scene(), 200)
    if path == "/api/execution/manual_action":
        return json_response(
            app.hitl.execute_manual_action(action=str(req_body.get("action") or ""), params=req_body.get("params") or {}),
            200,
        )
    if path == "/api/execution/return_control":
        raw_disp = req_body.get("disposition")
        return json_response(
            app.hitl.return_control(
                disposition=str(raw_disp) if raw_disp else None,
                operator_note=str(req_body.get("operator_note") or ""),
                destination_zone=str(req_body["destination_zone"]) if req_body.get("destination_zone") else None,
                resumption_mode=str(req_body.get("resumption_mode") or "auto"),
                max_drift_m=float(req_body.get("max_drift_m", 0.025)),
                force_continue=bool(req_body.get("force_continue", False)),
                reconcile_command_ids=list(req_body.get("reconcile_command_ids") or ()),
            ),
            200,
        )
    if path == "/api/execution/abort":
        return json_response(app.hitl.abort_job(str(req_body.get("reason") or "Aborted by operator")), 200)
    if path == "/api/execution/classify_correction":
        rec = app.hitl.corrections.update_disposition(
            str(req_body.get("correction_id") or ""),
            str(req_body.get("disposition") or "skill_defect"),
            operator_note=req_body.get("operator_note"),
            regression_suite=app.hitl.regression_suite,
        )
        with app.hitl._cond:
            if app.hitl._last_result and app.hitl._last_result.get("correction_id") == rec.correction_id:
                app.hitl._last_result["disposition"] = rec.disposition
                if app.hitl._last_result.get("task_passed"):
                    app.hitl._last_result["status"] = (
                        "completed_with_order_override" if rec.disposition == "order_override" else "completed_assisted"
                    )
        return json_response({"ok": True, "correction": rec.to_dict()}, 200)
    if path == "/api/execution/compile_correction":
        return json_response(app.agent.start_compile_from_corrections_async(req_body), 200)
    return json_response({"error": "Not found"}, int(HTTPStatus.NOT_FOUND))
