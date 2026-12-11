"""Read-only readers for SQLite WAL intent journals, LLM draft traces, and audit ledgers."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any


def read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def read_sqlite_journal_file(db_path: Path, source_label: str, limit: int = 50) -> list[dict[str, Any]]:
    """Read real ACID SQLite WAL intent-journal rows from a single `.sqlite` / `.sqlite3` file."""
    if not db_path.is_file():
        return []
    conn = None
    rows_out: list[dict[str, Any]] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "commands" not in tables:
            return []
        cur = conn.execute(
            "SELECT rowid, id, request, receipt FROM commands ORDER BY rowid DESC LIMIT ?",
            (limit,),
        )
        for r in cur.fetchall():
            raw_req = r["request"]
            raw_rcpt = r["receipt"]
            try:
                req_obj = json.loads(raw_req) if isinstance(raw_req, str) and raw_req else {}
            except ValueError:
                req_obj = {"raw": raw_req}
            try:
                rcpt_obj = json.loads(raw_rcpt) if isinstance(raw_rcpt, str) and raw_rcpt else None
            except ValueError:
                rcpt_obj = {"raw": raw_rcpt} if raw_rcpt else None
            args = req_obj.get("arguments") if isinstance(req_obj, dict) else None
            tool_name = (req_obj.get("tool") or req_obj.get("method")) if isinstance(req_obj, dict) else None
            cmd_id = args.get("command_id") if isinstance(args, dict) else None
            status = (
                rcpt_obj.get("status")
                if isinstance(rcpt_obj, dict)
                else ("pending_no_receipt" if rcpt_obj is None else str(rcpt_obj))
            )
            latency_ms = rcpt_obj.get("latency_ms") if isinstance(rcpt_obj, dict) else None
            spatial_cursor = (
                req_obj.get("spatial_cursor")
                or (rcpt_obj.get("cursor") if isinstance(rcpt_obj, dict) else None)
                or (rcpt_obj.get("scene_cursor") if isinstance(rcpt_obj, dict) else None)
            )
            rows_out.append(
                {
                    "source_db": source_label,
                    "id": str(r["id"]),
                    "tool": str(tool_name or ""),
                    "command_id": str(cmd_id) if cmd_id is not None else None,
                    "status": str(status or "unknown"),
                    "latency_ms": latency_ms,
                    "spatial_cursor": spatial_cursor,
                    "request": req_obj,
                    "receipt": rcpt_obj,
                }
            )
    except Exception:  # noqa: BLE001
        return []
    finally:
        if conn is not None:
            conn.close()
    return rows_out


def read_persisted_journal_entries(workspace_dir: Path, limit: int = 60) -> list[dict[str, Any]]:
    """Aggregate WAL intent-journal rows across `runtime/*.sqlite` and recent `episodes/*/intents.sqlite3`."""
    rows_out: list[dict[str, Any]] = []
    runtime_dir = workspace_dir / "runtime"
    if runtime_dir.is_dir():
        for db_name in ("agent_journal.sqlite", "mcp_journal.sqlite"):
            rows_out.extend(read_sqlite_journal_file(runtime_dir / db_name, db_name, limit=limit))

    episodes_dir = workspace_dir / "episodes"
    if episodes_dir.is_dir():
        ep_dbs = sorted(
            episodes_dir.glob("*/intents.sqlite3"),
            key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
            reverse=True,
        )[:5]
        for db_path in ep_dbs:
            label = f"episodes/{db_path.parent.name}/intents.sqlite3"
            rows_out.extend(read_sqlite_journal_file(db_path, label, limit=max(10, limit // 2)))

    return rows_out[:limit]


def read_persisted_llm_traces(workspace_dir: Path, limit: int = 30) -> list[dict[str, Any]]:
    """Read recent persisted LLM draft prompt/response records (`draft=True, hardware_approval=False`)."""
    trace_path = workspace_dir / "traces" / "llm_calls.jsonl"
    if not trace_path.is_file():
        return []
    try:
        lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for raw in lines[-limit:]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        out.append(
            {
                "recorded_utc": obj.get("recorded_utc"),
                "call_id": obj.get("call_id"),
                "iter_index": obj.get("iter_index"),
                "origin": obj.get("origin"),
                "provider": obj.get("provider"),
                "model": obj.get("model"),
                "status": obj.get("status"),
                "wall_s": obj.get("wall_s"),
                "prompt_chars": obj.get("prompt_chars"),
                "response_chars": obj.get("response_chars"),
                "prompt": obj.get("prompt"),
                "raw_response": obj.get("raw_response"),
                "extracted_sha256": obj.get("extracted_sha256"),
                "persisted": True,
                "is_draft": True,
                "hardware_approval": False,
            }
        )
    return out
