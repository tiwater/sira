"""Plane 2/3 Audit, Governance, MCP Workbench, Knowledge Base, and Embodiment helpers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from sira.self_audit import AuditLedger

from ..journal_reader import read_persisted_journal_entries, read_persisted_llm_traces
from .spatial_api import read_mcp_json_resource


def normalize_mcp_catalog(catalog: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(catalog)
    tools = out.get("tools")
    if isinstance(tools, list):
        norm_tools = []
        for item in tools:
            if not isinstance(item, Mapping):
                continue
            t = dict(item)
            ann = dict(t["annotations"]) if isinstance(t.get("annotations"), Mapping) else {}
            if any(
                bool(v)
                for k, v in ann.items()
                if isinstance(k, str) and k.lower().endswith(("reconciliationrequired", "requiresreconciliation"))
            ):
                ann["siraReconciliationRequired"] = True
            t["annotations"] = ann
            norm_tools.append(t)
        out["tools"] = norm_tools
    return out


def normalize_embodiments_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(snapshot)
    matrix = out.get("rax_matrix")
    if isinstance(matrix, list):
        norm_rows = []
        for item in matrix:
            if not isinstance(item, Mapping):
                continue
            r = dict(item)
            status_key = next((k for k in r if isinstance(k, str) and k.endswith("_status")), "")
            result_key = next((k for k in r if isinstance(k, str) and k.endswith("_result")), "")
            r["sira_status"] = str(r.get("sira_status") or (r.get(status_key) if status_key else "") or "")
            r["sira_result"] = str(r.get("sira_result") or (r.get(result_key) if result_key else "") or "")
            norm_rows.append(r)
        out["rax_matrix"] = norm_rows
    return out


def driver_archived_skills(app: Any) -> list[dict[str, Any]]:
    fn = getattr(app.driver, "archived_leaderboard_skills", None)
    if not callable(fn):
        return []
    return [
        {
            "skill_name": str(raw.get("skill_label") or raw.get("task_id") or ""),
            "task_id": str(raw.get("task_id") or ""),
            "embodiment_id": str(raw.get("embodiment_id") or ""),
            "evidence_source": str(raw.get("evidence_source") or "simulator"),
            "source_sha256": str(raw.get("source_sha256") or ""),
            "mcp_tools_sha256": str(raw.get("mcp_tools_sha256") or ""),
            "urdf_sha256": str(raw.get("urdf_sha256") or ""),
            "verified_utc": str(raw.get("verified_utc") or "archived"),
            "promotion_stage": "leaderboard_archive",
            "verify_detail": f"Archived Leaderboard policy ({raw.get('method_id') or 'verified'})",
            "skill_md_path": str(raw.get("skill_md_path") or ""),
            "skill_py_path": str(raw["skill_py_path"]),
            "status": "active",
            "_archive_py_abspath": str(raw.get("archive_py_abspath") or ""),
            "_archive_md_content": str(raw.get("archive_md_content") or ""),
        }
        for raw in (fn(app.workspace_dir) or [])
        if isinstance(raw, Mapping) and raw.get("skill_py_path")
    ]


def read_kb_or_archive_file(app: Any, rel_path: str) -> str:
    rel = str(rel_path or "").strip()
    if rel.startswith("archive:"):
        for item in driver_archived_skills(app):
            if item["skill_py_path"] == rel:
                p = Path(item["_archive_py_abspath"])
                return p.read_text(encoding="utf-8") if p.is_file() else ""
            if item["skill_md_path"] == rel:
                return str(item.get("_archive_md_content") or "")
        return ""
    return app.agent.kb.read_text_file(rel)


def run_skill_request(app: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    skill_path = str(body.get("skill_py_path") or "").strip()
    req_body = dict(body)
    source_override: str | None = None
    if skill_path.startswith("archive:"):
        archived = next((s for s in driver_archived_skills(app) if s["skill_py_path"] == skill_path), None)
        if archived is None:
            raise FileNotFoundError(f"Archived Leaderboard skill unavailable on active host: {skill_path}")
        source_override = read_kb_or_archive_file(app, skill_path)
        lb_tasks = {row["task_id"]: row for row in app._leaderboard_scenarios()}
        req_tid = str(req_body.get("task_id") or "").strip()
        if not req_tid or req_tid == archived["skill_name"]:
            req_tid = archived["task_id"]
            req_body["task_id"] = req_tid
        if "seed" not in req_body and req_tid in lb_tasks:
            req_body["seed"] = int(lb_tasks[req_tid].get("default_seed", 0))
    return app.agent.start_run_skill_async(req_body, skill_source_override=source_override)


def fetch_embodiment_manifest(app: Any) -> dict[str, Any] | None:
    return read_mcp_json_resource(app, "/embodiment/manifest")


def summarize_mcp_safety(app: Any) -> dict[str, Any] | None:
    tools: list[dict[str, Any]] = []
    endpoint_label = ""
    with app._lock:
        state = app.mcp.get_state()
        if state.get("tools"):
            tools = list(state.get("tools") or [])
            endpoint_label = str(state.get("endpoint_label") or "")
    if not tools:
        try:
            client, endpoint_label = app._resolve_active_mcp_client()
            _, resp, _ = client.rpc("tools/list", {})
            raw_tools = (resp.get("result") or {}).get("tools") or []
            if isinstance(raw_tools, list):
                tools = [t for t in raw_tools if isinstance(t, dict)]
        except Exception:  # noqa: BLE001
            return None
    if not tools:
        return None
    canonical = json.dumps(
        [
            {"name": t.get("name"), "inputSchema": t.get("inputSchema"), "annotations": t.get("annotations")}
            for t in tools
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    tools_sha = hashlib.sha256(canonical).hexdigest()
    classified: list[dict[str, Any]] = []
    journaled: list[str] = []
    destructive: list[str] = []
    read_only: list[str] = []
    actuation: list[str] = []
    for t in tools:
        name = str(t.get("name") or "")
        ann = t.get("annotations") if isinstance(t.get("annotations"), dict) else {}
        is_ro = bool(ann.get("readOnlyHint"))
        is_idemp = ann.get("idempotentHint", True) is not False
        is_dest = bool(ann.get("destructiveHint"))
        recon_flag = any(
            bool(v)
            for k, v in ann.items()
            if isinstance(k, str) and k.lower().endswith(("reconciliationrequired", "requiresreconciliation"))
        )
        needs_recon = bool(recon_flag or (not is_idemp) or is_dest)
        if needs_recon:
            journaled.append(name)
        if is_dest:
            destructive.append(name)
        if is_ro:
            read_only.append(name)
        else:
            actuation.append(name)
        classified.append(
            {
                "name": name,
                "description": str(t.get("description") or ""),
                "read_only": is_ro,
                "idempotent": is_idemp,
                "destructive": is_dest,
                "sira_reconciliation_required": needs_recon,
                "journaled": needs_recon,
            }
        )
    return {
        "endpoint_label": endpoint_label,
        "tools_sha256": tools_sha,
        "total_tools": len(tools),
        "journaled_tools": journaled,
        "destructive_tools": destructive,
        "read_only_tools": read_only,
        "actuation_tools": actuation,
        "tools": classified,
    }


def get_audit_ledger_snapshot(app: Any) -> dict[str, Any]:
    from .workspace_api import build_enriched_kb_snapshot

    ledger_path = app.workspace_dir / "traces" / "self_audit_ledger.jsonl"
    rows = AuditLedger(ledger_path).read_all()
    journal_rows = read_persisted_journal_entries(app.workspace_dir, limit=60)
    llm_rows = read_persisted_llm_traces(app.workspace_dir, limit=30)
    cap = app.driver.discover_capabilities(allow_busy=True)
    wid = str(getattr(app, "active_workspace_id", "default") or "default")
    kb_snap = build_enriched_kb_snapshot(app)
    return {
        "workspace": kb_snap.get("workspace"),
        "ledger_path": (
            "workspace/traces/self_audit_ledger.jsonl"
            if wid == "default"
            else f"workspaces/{wid}/traces/self_audit_ledger.jsonl"
        ),
        "evidence_source": app.driver.evidence_source,
        "driver": app.driver.driver_name,
        "capability_check": cap.to_dict(),
        "records": rows[-20:],
        "manifest": fetch_embodiment_manifest(app),
        "journal_entries": journal_rows,
        "llm_calls": llm_rows,
        "mcp_safety": summarize_mcp_safety(app),
        "cap_governance": {
            "branch": kb_snap.get("branch"),
            "policy_semver_tags": kb_snap.get("policy_semver_tags") or [],
            "latest_policy_version": kb_snap.get("latest_policy_version"),
            "next_policy_semver": kb_snap.get("next_policy_semver"),
            "mounted_skills": kb_snap.get("mounted_skills") or [],
            "gate2_summary": kb_snap.get("gate2_summary"),
            "facts_calibration": kb_snap.get("facts_calibration") or [],
            "benchmark_log_entries": kb_snap.get("benchmark_log_entries") or [],
        },
    }


_RUN_FILE = re.compile(r"(?P<prefix>sira-evidence-s1-.+|system-diagnosis-.+|stage1-outcome)--(?P<run>evolve-[0-9a-f]{32})(?:-(?P<stamp>[0-9]+))?\.json")


def offline_receipt(workspace: Path, filename: str) -> dict[str, Any] | None:
    if not _RUN_FILE.fullmatch(filename) or Path(filename).name != filename:
        return None
    folder = workspace / "recordings"
    path = folder / filename
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    try:
        document = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) and document.get("split_kind") == "seen_dev" else None


def recent_offline_runs(workspace: Path, limit: int = 12) -> list[dict[str, Any]]:
    folder = workspace / "recordings"
    items = [(m, p.name) for p in folder.glob("*.json") if (m := _RUN_FILE.fullmatch(p.name))]
    episodes = sorted(((int(m["stamp"]), m["run"], name) for m, name in items
                       if m["stamp"] and name.startswith("sira-evidence-")), reverse=True)
    history = []
    seen = set()
    has_stage2 = any(folder.glob("sira-evidence-s2-*.json"))
    for _, run, filename in episodes:
        if run in seen:
            continue
        episode = offline_receipt(workspace, filename)
        if episode is None or filename != f"sira-evidence-{episode.get('evidence_id')}.json":
            continue
        related = [(n, offline_receipt(workspace, n)) for m, n in items
                   if m["run"] == run and not n.startswith("sira-evidence-")]
        diagnosis = next((n for n, doc in related if doc and doc.get("evidence_id") == episode["evidence_id"]), None)
        outcome = next((doc for n, doc in related if doc and n.startswith("stage1-outcome-") and doc.get("evolve_run_id") == run), {})
        history.append({"run_id": run, "task": episode.get("task_id"), "seed": episode.get("seed"),
                "skill_sha256": episode.get("skill_sha256"), "passed": episode.get("task_passed"),
                "phase": outcome.get("phase"), "promotion": bool(outcome.get("policy_version") and outcome.get("promoted_skill_path")) if outcome else False if diagnosis else None,
                "receipt": filename, "diagnosis": diagnosis,
                "workspace_has_stage2_receipts": has_stage2})
        seen.add(run)
        if len(history) >= limit:
            break
    return history


def get_persisted_diagnostics(app: Any) -> dict[str, Any]:
    return {
        "offline_runs": recent_offline_runs(app.workspace_dir),
        "llm_calls": read_persisted_llm_traces(app.workspace_dir, limit=30),
        "journal_entries": read_persisted_journal_entries(app.workspace_dir, limit=40),
    }


def switch_embodiment(app: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    with app._lock:
        drv, meta = app.embodiments.switch(
            target_id=body.get("target_id"),
            host_url=body.get("host_url"),
            evidence_source=body.get("evidence_source"),
            label=body.get("label"),
        )
        app.driver = drv
        drv_es = str(getattr(drv, "evidencescene_url", "") or "").strip().rstrip("/")
        app.evidencescene_url = drv_es if drv_es else app._default_evidencescene_url
        app.observation_id = uuid4().hex
        app._mcp_catalog_id = None
        app._cam_cache.clear()
        lbl = str(meta.get("label") or drv.driver_name)
        app.agent.set_backend_changed(lbl)
        lb_tasks = app._leaderboard_scenarios()
        req_tid = str(body.get("task_id") or "").strip()
        chosen = next((t for t in lb_tasks if t["task_id"] == req_tid), lb_tasks[0] if lb_tasks else None)
        if chosen is not None:
            seed_val = int(body.get("seed", chosen.get("default_seed", 0)))
            reset_fn = getattr(drv, "reset_task", None)
            if callable(reset_fn) and req_tid:
                try:
                    reset_fn(task_id=chosen["task_id"], seed=seed_val)
                except Exception:  # noqa: BLE001
                    pass
            if not app.agent.get_state().get("busy"):
                app.agent.reset_session(
                    task_instruction=chosen["instruction"],
                    task_id=chosen["task_id"],
                    explore_rounds=int(chosen.get("rounds", 2)),
                )
    app.notify_stream()
    return {
        "status": "switched",
        "active_embodiment": meta,
        "embodiments": app.embodiments.snapshot(),
        "state": app.get_state(),
    }
