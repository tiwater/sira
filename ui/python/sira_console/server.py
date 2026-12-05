"""Standalone, host-independent web observer and operations interface (`trax.ui`).

Built purely on Python's stdlib ``http.server`` with real static frontend files under
``trax/ui/static/`` (zero external web dependencies, zero core private-symbol coupling,
zero built-in robot URDFs—URDF and meshes are fetched dynamically from the active
embodiment host via MCP/HTTP with strict path-traversal and ETag handling).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlparse
import urllib.error
import urllib.request

from .scenarios import ScenarioConflict, ScenarioLibrary
from sira.agent_engine import SiraAgentEngine
from sira.autonomy import AutonomyPromotionLedger
from sira.benchmark import (
    PolicyEntry,
    builtin_reference_policy_source,
    render_benchmark_html,
)
from sira.config import SceneConfig
from sira.review_settings import review_round_limit, save_review_round_limit
from sira.embodiments import EmbodimentManager, load_archived_policy_comparison
from sira.hitl import HITLSessionController
from sira.host_driver import SceneHostDriver
from sira.mcp_protocol import MCPClient, MCPInspectorController
from sira.operations import reconcile_shift_order, run_continuous_shift
from sira.workcell import WorkcellConflict, WorkcellReservation, pending_order, require_clear_workcell
from sira.plugin import read_safe_robot_asset, rewrite_urdf_mesh_uris
from sira.portability import check_policy_portability
from sira.profiler import aggregate_trial_profiles
from sira.regression import RegressionSuite
from sira.release import ReleaseRegistry
from sira.self_audit import AuditLedger

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _read_persisted_journal_entries(workspace_dir: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Read real ACID SQLite intent-journal rows from workspace/runtime/*.sqlite (read-only)."""
    runtime_dir = workspace_dir / "runtime"
    if not runtime_dir.is_dir():
        return []
    rows_out: list[dict[str, Any]] = []
    for db_name in ("agent_journal.sqlite", "mcp_journal.sqlite"):
        db_path = runtime_dir / db_name
        if not db_path.is_file():
            continue
        conn = None
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "commands" not in tables:
                continue
            cur = conn.execute("SELECT rowid, id, request, receipt FROM commands ORDER BY rowid DESC LIMIT ?", (limit,))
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
                status = rcpt_obj.get("status") if isinstance(rcpt_obj, dict) else ("pending_no_receipt" if rcpt_obj is None else str(rcpt_obj))
                latency_ms = rcpt_obj.get("latency_ms") if isinstance(rcpt_obj, dict) else None
                spatial_cursor = req_obj.get("spatial_cursor") if isinstance(req_obj, dict) else None
                rows_out.append(
                    {
                        "source_db": db_name,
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
            continue
        finally:
            if conn is not None:
                conn.close()
    return rows_out[:limit]


def _read_persisted_llm_traces(workspace_dir: Path, limit: int = 30) -> list[dict[str, Any]]:
    """Read the most recent persisted LLM prompt/response records from workspace/traces/llm_calls.jsonl."""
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
            }
        )
    return out


_BENCHMARK_ARCHIVES = {
    "towel_shift": ("Towel folding · continuous shift", "deformable-towel-closed-loop/evolution_report.json"),
    "libero_spatial": ("LIBERO Spatial", "trax-2.0-m1/libero-spatial-full/libero_report.json"),
    "libero_object_blind": ("LIBERO Object Blind", "trax-2.0-m1/libero-object-blind/libero_report.json"),
    "robosuite_v4": ("Robosuite v4", "trax-2.0-m1/robosuite-v4/robosuite_prior_work_report.json"),
    "cafebench_v2": ("CafeBench v2", "goal-v2-20261122/cafebench-v2/cafebench_v2_report.json"),
    "sim2sim_stage2": ("Sim-to-Sim Stage 2", "goal-v3-simex-parity/sim2sim-stage2/sim2sim_report.json"),
}


def _archive_root(workspace_dir: Path) -> Path:
    candidate = workspace_dir.parent / "experiments"
    return candidate if candidate.is_dir() else workspace_dir.parent


def _towel_shift_methods(report: Mapping[str, Any]) -> dict[str, Any]:
    shift = report.get("continuous_endurance_shift") or {}
    training = report.get("discovery_provenance") or {}
    methods = {}
    for key, label in (("v_final_evolved", "SIRA final policy"), ("v1_initial_discovered", "SIRA initial policy")):
        cycle = shift.get(key)
        if not isinstance(cycle, dict):
            continue
        p95_ms = cycle.get("p95_ms")
        row = {
            "label": label, "passed": cycle.get("passed_cycles"), "total": cycle.get("num_cycles"),
            "pass_rate": cycle.get("pass_rate"), "eval_llm_calls": cycle.get("online_llm_or_vla_calls"),
            "p95_wall_s": round(p95_ms / 1000, 3) if isinstance(p95_ms, (float, int)) else None,
            "mid_shift_resets": cycle.get("mid_shift_resets"), "operator_pauses": cycle.get("paused_for_operator"),
            "duplicate_non_idempotent_count": cycle.get("duplicate_non_idempotent"),
        }
        if key == "v_final_evolved":
            row.update(dev_llm_calls=training.get("total_offline_llm_calls"), probe_rounds=training.get("explore_rounds"))
        methods[key] = row
    return methods


def _load_m1_archive_summary(workspace_dir: Path) -> dict[str, Any]:
    root = _archive_root(workspace_dir)
    out: dict[str, Any] = {}
    for key, (label, relative) in _BENCHMARK_ARCHIVES.items():
        report = root / relative
        data = _read_optional_json(report)
        if data:
            methods = _towel_shift_methods(data) if key == "towel_shift" else data.get("summary_by_method") or {}
            if key == "towel_shift" and not methods:
                continue
            out[key] = {
                "label": label,
                "evidence_source": data.get("evidence_source"),
                "summary_by_method": methods,
                "paired_mcnemar_craft_vs": data.get("paired_mcnemar_craft_vs") or {},
                "report_available": report.with_suffix(".html").is_file(),
            }
    return out


class SiraUIApp:
    """Thread-safe controller backing optional SIRA UI HTTP endpoints."""

    def __init__(
        self,
        config: SceneConfig,
        driver: SceneHostDriver,
        workspace_dir: str | Path,
        *,
        policies: Sequence[PolicyEntry] = (),
        default_mcp_url: str | None = None,
        default_mcp_stdio: str | None = None,
        evidencescene_url: str | None = None,
    ) -> None:
        self.config = config
        self.custom_hosts_enabled = os.environ.get("TRAX_UI_DISABLE_CUSTOM_HOSTS") != "1"
        self.driver = driver
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.scenarios = ScenarioLibrary(self.workspace_dir)
        self._lock = threading.RLock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.evidencescene_url = (
            (
                evidencescene_url
                or getattr(driver, "evidencescene_url", None)
                or os.environ.get("SIRA_EVIDENCESCENE_URL")
                or os.environ.get("TRAX_EVIDENCESCENE_URL")
                or "http://127.0.0.1:8895"
            )
            .strip()
            .rstrip("/")
        )
        self._default_evidencescene_url = self.evidencescene_url
        self._run_state: dict[str, Any] = {
            "running": False,
            "label": "",
            "started_at": None,
            "elapsed_s": 0.0,
            "last_result": None,
            "error": None,
        }
        self.observation_id = uuid4().hex
        self._mcp_catalog_id: str | None = None
        self._cam_cache: dict[str, tuple[float, bytes, str]] = {}
        self._policies: dict[str, PolicyEntry] = {}
        self._default_mcp_url = (default_mcp_url or "").strip() or None
        self._default_mcp_stdio = [tok for tok in (default_mcp_stdio or "").split() if tok] or None
        self._stdio_client: MCPClient | None = (
            MCPClient(transport="stdio", command=self._default_mcp_stdio, timeout_s=15.0)
            if self._default_mcp_stdio
            else None
        )

        seen_hashes: set[str] = set()
        reg_dir = self.workspace_dir / "registry"
        if (reg_dir / "registry.json").is_file():
            reg = ReleaseRegistry(reg_dir)
            if reg.active_version_id:
                src = reg.get_policy_source()
                entry = PolicyEntry(
                    policy_id="active_release",
                    label=f"SIRA Frozen Release ({reg.active_version_id})",
                    source=src,
                    origin="craft_published",
                )
                self._policies[entry.policy_id] = entry
                seen_hashes.add(entry.source_sha256)

        for pol in policies:
            if pol.source_sha256 in seen_hashes:
                continue
            self._policies[pol.policy_id] = pol
            seen_hashes.add(pol.source_sha256)

        ref = PolicyEntry(
            policy_id="craft_reference",
            label="SIRA Reference Baseline",
            source=builtin_reference_policy_source(),
            origin="reference",
        )
        if ref.source_sha256 not in seen_hashes:
            self._policies[ref.policy_id] = ref

        self.embodiments = EmbodimentManager(self.config, self.driver, self.workspace_dir)
        self.mcp = MCPInspectorController(
            self.workspace_dir,
            lambda: self.driver,
            self._lock,
            configured_client=self._resolve_active_mcp_client if (self._default_mcp_url or self._default_mcp_stdio) else None,
        )
        self._m1_archive = _load_m1_archive_summary(self.workspace_dir)
        self.agent = SiraAgentEngine(
            self.workspace_dir,
            self._resolve_active_mcp_client,
            on_wire=self.mcp.record_external_wire,
        )
        self.hitl = HITLSessionController(
            self.workspace_dir,
            driver_getter=lambda: self.driver,
            mcp_client_factory=self._resolve_active_mcp_client,
            on_wire=self.mcp.record_external_wire,
        )
        restored = self.embodiments.restore_persisted(allow_custom_hosts=self.custom_hosts_enabled)
        if restored is not None:
            drv, meta = restored
            self.driver = drv
            drv_es = str(getattr(drv, "evidencescene_url", "") or "").strip().rstrip("/")
            self.evidencescene_url = drv_es if drv_es else self._default_evidencescene_url
            self.observation_id = uuid4().hex
            lbl = str(meta.get("label") or drv.driver_name)
            self.agent.set_backend_changed(lbl)
            lb_tasks = self._leaderboard_scenarios()
            if lb_tasks:
                chosen = lb_tasks[0]
                self.agent.reset_session(
                    task_instruction=chosen["instruction"],
                    task_id=chosen["task_id"],
                    explore_rounds=int(chosen.get("rounds", 2)),
                )

    def close(self) -> None:
        self._closed = True
        self.agent._notify_stream()
        self.mcp.close()
        self.embodiments.close_extra_drivers()
        if self._stdio_client is not None:
            self._stdio_client.close()
            self._stdio_client = None

    def _resolve_active_mcp_client(self) -> tuple[MCPClient, str]:
        if self._stdio_client is not None and self._default_mcp_stdio:
            return self._stdio_client, " ".join(self._default_mcp_stdio)
        if self._default_mcp_url:
            return MCPClient(transport="http", url=self._default_mcp_url, timeout_s=15.0), self._default_mcp_url
        drv = self.driver
        drv_mcp_url = str(getattr(drv, "mcp_url", "") or "").strip()
        if drv_mcp_url:
            return MCPClient(transport="http", url=drv_mcp_url, timeout_s=15.0), f"Remote MCP ({drv_mcp_url})"
        if drv.driver_name == "http" and hasattr(drv, "config"):
            base = drv.config.host.normalized_base_url  # type: ignore[attr-defined]
            mcp_url = f"{base}/mcp"
            return MCPClient(transport="http", url=mcp_url, timeout_s=15.0), f"Active HTTP Host ({mcp_url})"
        from sira.mcp_protocol import build_driver_mcp_server

        return (
            MCPClient(transport="local", local_server=build_driver_mcp_server(drv, self._lock)),
            f"In-Process Backend ({drv.driver_name})",
        )

    def _leaderboard_scenarios(self) -> list[dict[str, Any]]:
        drv = self.driver
        if not callable(getattr(drv, "archived_leaderboard_skills", None)):
            return []
        cat_fn = getattr(drv, "low_level_task_catalog", None)
        if not callable(cat_fn):
            return []
        out: list[dict[str, Any]] = []
        for row in cat_fn() or []:
            if not isinstance(row, Mapping) or not row.get("task_id"):
                continue
            tid = str(row["task_id"])
            out.append(
                {
                    "id": tid,
                    "name": str(row.get("title") or tid),
                    "task_id": tid,
                    "instruction": str(row.get("instruction") or ""),
                    "rounds": int(row.get("rounds", 2)),
                    "revision": 1,
                    "default_seed": int(row.get("default_seed", 0)),
                    "readonly_leaderboard": True,
                }
            )
        return out

    def active_scenarios(self) -> list[dict[str, Any]]:
        lb = self._leaderboard_scenarios()
        if not lb:
            return self.scenarios.records()
        lb_ids = {item["id"] for item in lb}
        custom = [r for r in self.scenarios.records() if r.get("id") not in lb_ids]
        return [*lb, *custom]

    def _driver_archived_skills(self) -> list[dict[str, Any]]:
        fn = getattr(self.driver, "archived_leaderboard_skills", None)
        if not callable(fn):
            return []
        out: list[dict[str, Any]] = []
        for raw in fn(self.workspace_dir) or []:
            if not isinstance(raw, Mapping) or not raw.get("skill_py_path"):
                continue
            tid = str(raw.get("task_id") or "")
            out.append(
                {
                    "skill_name": str(raw.get("skill_label") or tid),
                    "task_id": tid,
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
            )
        return out

    def read_kb_or_archive_file(self, rel_path: str) -> str:
        rel = str(rel_path or "").strip()
        if rel.startswith("archive:"):
            for item in self._driver_archived_skills():
                if item["skill_py_path"] == rel:
                    p = Path(item["_archive_py_abspath"])
                    return p.read_text(encoding="utf-8") if p.is_file() else ""
                if item["skill_md_path"] == rel:
                    return str(item.get("_archive_md_content") or "")
            return ""
        return self.agent.kb.read_text_file(rel)

    def run_skill_request(self, body: Mapping[str, Any]) -> dict[str, Any]:
        skill_path = str(body.get("skill_py_path") or "").strip()
        req_body = dict(body)
        source_override: str | None = None
        if skill_path.startswith("archive:"):
            archived = next((s for s in self._driver_archived_skills() if s["skill_py_path"] == skill_path), None)
            if archived is None:
                raise FileNotFoundError(f"Archived Leaderboard skill unavailable on active host: {skill_path}")
            source_override = self.read_kb_or_archive_file(skill_path)
            lb_tasks = {row["task_id"]: row for row in self._leaderboard_scenarios()}
            req_tid = str(req_body.get("task_id") or "").strip()
            if not req_tid or req_tid == archived["skill_name"]:
                req_tid = archived["task_id"]
                req_body["task_id"] = req_tid
            if "seed" not in req_body and req_tid in lb_tasks:
                req_body["seed"] = int(lb_tasks[req_tid].get("default_seed", 0))
        return self.agent.start_run_skill_async(req_body, skill_source_override=source_override)

    def get_agent_state(self) -> dict[str, Any]:
        st = self.agent.get_state()
        lb_scenarios = self._leaderboard_scenarios()
        if lb_scenarios:
            t_profiles = {row["task_id"]: row["name"] for row in lb_scenarios}
            t_instrs = {row["task_id"]: row["instruction"] for row in lb_scenarios}
            t_profiles.update(dict(st.get("task_profiles") or {}))
            t_instrs.update(dict(st.get("task_instructions") or {}))
            st["task_profiles"] = t_profiles
            st["task_instructions"] = t_instrs
        archived_public = [
            {k: v for k, v in item.items() if not k.startswith("_")}
            for item in self._driver_archived_skills()
        ]
        if archived_public:
            existing = list(st.get("available_skills") or [])
            seen_paths = {str(s.get("skill_py_path") or "") for s in existing if isinstance(s, Mapping)}
            st["available_skills"] = [
                *existing,
                *[s for s in archived_public if s["skill_py_path"] not in seen_paths],
            ]
        st["scenarios"] = self.active_scenarios()
        st["m1_archive"] = self._m1_archive
        return st

    def _starter_tabletop_policy_source(self) -> str:
        return (
            "def pick_and_place(mcp, obj, zone, table_z):\n"
            "    ox, oy = obj['world_m'][0], obj['world_m'][1]\n"
            "    zx, zy = zone[0], zone[1]\n"
            "    mcp.set_gripper(open_ratio=1.0)\n"
            "    mcp.move_ee(x=ox, y=oy, z=table_z + 0.155, steps=80)\n"
            "    mcp.move_ee(x=ox, y=oy, z=table_z + 0.052, steps=80)\n"
            "    mcp.set_gripper(open_ratio=0.0)\n"
            "    mcp.move_ee(x=ox, y=oy, z=table_z + 0.16, steps=80)\n"
            "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)\n"
            "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)\n"
            "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.055, steps=80)\n"
            "    mcp.set_gripper(open_ratio=1.0)\n"
            "    mcp.move_ee(x=zx, y=zy, z=table_z + 0.16, steps=80)\n"
            "    mcp.go_home()\n\n"
            "def run_policy(mcp, params):\n"
            "    scene = mcp.get_scene_objects()\n"
            "    objs = scene.get('objects') or []\n"
            "    if not objs:\n"
            "        return {'status': 'no_objects'}\n"
            "    target = objs[0]\n"
            "    zone = (scene.get('zones') or {}).get('target_zone_a') or [0.38, -0.17, 1.0]\n"
            "    table_z = scene.get('table_top_z_m') or 1.0\n"
            "    pick_and_place(mcp, target, zone, table_z)\n"
            "    return {'status': 'completed', 'picked': target.get('id')}\n"
        )

    def _list_executable_policies(self, agent_st: Mapping[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sk in agent_st.get("available_skills") or []:
            if not isinstance(sk, Mapping) or not sk.get("skill_py_path"):
                continue
            out.append(
                {
                    "id": f"skill:{sk['skill_py_path']}",
                    "label": f"Skill · {sk.get('skill_name')} ({sk.get('status')})",
                    "kind": "skill",
                    "skill_py_path": sk["skill_py_path"],
                    "task_id": sk.get("task_id") or sk.get("skill_name"),
                }
            )
        for it in reversed(list(agent_st.get("iterations") or [])):
            if not isinstance(it, Mapping) or not (it.get("ast_check") or {}).get("compliant"):
                continue
            out.append(
                {
                    "id": f"iter:{it['iter_index']}",
                    "label": f"Revision · {it.get('label')}",
                    "kind": "iteration",
                    "iter_index": it["iter_index"],
                }
            )
        out.append(
            {
                "id": "builtin:starter_pick_first",
                "label": "Baseline · Pick first tabletop object (v1)",
                "kind": "builtin",
            }
        )
        return out

    def get_execution_state(self) -> dict[str, Any]:
        hitl_st = self.hitl.get_state()
        agent_st = self.get_agent_state()
        telem = self._fetch_live_mcp_telemetry() or {}
        scene = telem.get("scene") if isinstance(telem.get("scene"), Mapping) else telem
        robot = telem.get("robot") if isinstance(telem.get("robot"), Mapping) else {}
        tasks = telem.get("tasks") if isinstance(telem.get("tasks"), Mapping) else {}
        task_profiles = dict(agent_st.get("task_profiles") or {})
        task_instructions = dict(agent_st.get("task_instructions") or {})
        for tid, meta in tasks.items():
            if isinstance(meta, Mapping):
                task_profiles.setdefault(str(tid), str(meta.get("label") or tid))
                task_instructions.setdefault(str(tid), str(meta.get("instruction") or ""))
        raw_objs = (scene or {}).get("objects") if isinstance(scene, Mapping) else None
        if isinstance(raw_objs, Mapping):
            objs = [
                {
                    "id": str(k),
                    "object_id": str(k),
                    "label": str(k),
                    "world_m": list(v.get("pos") or v.get("world_m") or v.get("center_world_m") or []),
                }
                for k, v in raw_objs.items()
                if isinstance(v, Mapping)
            ]
        elif isinstance(raw_objs, Sequence) and not isinstance(raw_objs, (str, bytes)):
            objs = [dict(o) for o in raw_objs if isinstance(o, Mapping)]
        else:
            objs = []
        deduced = self.hitl.deduce_current_operations(
            scene_override=scene if isinstance(scene, Mapping) else None,
            robot_override=robot if isinstance(robot, Mapping) else None,
        )
        return {
            **hitl_st,
            "pending_order": pending_order(self.workspace_dir),
            "deduced_operations": deduced,
            "scene_objects": objs,
            "scene_zones": dict((scene or {}).get("zones") or {}) if isinstance(scene, Mapping) else {},
            "scene_observability_status": str((scene or {}).get("status") or "ok") if isinstance(scene, Mapping) else "ok",
            "scene_occupied_zones": dict((scene or {}).get("occupied_zones") or {}) if isinstance(scene, Mapping) else {},
            "robot_state": dict(robot),
            "executable_policies": self._list_executable_policies(agent_st),
            "task_profiles": task_profiles,
            "task_instructions": task_instructions,
            "compiler_busy": bool(agent_st.get("busy")),
            "compiler_busy_detail": str(agent_st.get("busy_detail") or ""),
            "last_hitl_compile_report": agent_st.get("last_hitl_compile_report"),
        }

    def start_execution_job(self, body: Mapping[str, Any]) -> dict[str, Any]:
        agent_st = self.get_agent_state()
        sel_id = str(body.get("policy_ref") or "builtin:starter_pick_first").strip()
        source = str(body.get("policy_source") or "").strip()
        policy_id = sel_id
        if not source:
            if sel_id.startswith("skill:"):
                rel = sel_id[len("skill:") :]
                source = self.read_kb_or_archive_file(rel)
            elif sel_id.startswith("iter:"):
                idx = int(sel_id[len("iter:") :])
                iters = list(agent_st.get("iterations") or [])
                if 0 <= idx < len(iters):
                    source = str(iters[idx].get("source") or "")
            else:
                source = self._starter_tabletop_policy_source()
        if not source.strip():
            return {"ok": False, "status": "missing_policy", "detail": "Selected policy source is empty."}

        task_id = str(body.get("task_id") or "pick_green_and_place_zone").strip()
        task_instruction = str(body.get("task_instruction") or "").strip()
        if not task_instruction:
            task_instruction = str((agent_st.get("task_instructions") or {}).get(task_id) or "")
        seed = int(body.get("seed", 0))
        step_delay_ms = int(body.get("step_delay_ms", 450))
        pause_before_actuation = bool(body.get("pause_before_actuation", False))
        return self.hitl.start_job(
            policy_source=source,
            policy_id=policy_id,
            task_id=task_id,
            task_instruction=task_instruction,
            seed=seed,
            step_delay_ms=step_delay_ms,
            pause_before_actuation=pause_before_actuation,
            reset_before_run=bool(body.get("reset_before_run", True)),
        )

    def reset_execution_task(self, body: Mapping[str, Any]) -> dict[str, Any]:
        task_id = str(body.get("task_id") or "pick_green_and_place_zone").strip()
        seed = int(body.get("seed", 0))

        def _fallback_reset() -> Mapping[str, Any]:
            with self._lock:
                return self.driver.reset_scenario({"preset": "sim_dual_cup" if "green" in task_id else "default"})

        return self.hitl.reset_task(task_id=task_id, seed=seed, fallback_reset_fn=_fallback_reset)

    def _fetch_live_mcp_telemetry(self) -> dict[str, Any] | None:
        try:
            client, _ = self._resolve_active_mcp_client()
            _, resp, _ = client.rpc("resources/read", {"uri": "trax://scene/state"})
            contents = (resp.get("result") or {}).get("contents") or []
            if contents and contents[0].get("text"):
                return json.loads(str(contents[0]["text"]))
        except Exception:  # noqa: BLE001
            return None
        return None

    def fetch_embodiment_manifest(self) -> dict[str, Any] | None:
        try:
            client, _ = self._resolve_active_mcp_client()
            _, resp, _ = client.rpc("resources/read", {"uri": "trax://embodiment/manifest"})
            contents = (resp.get("result") or {}).get("contents") or []
            if contents and contents[0].get("text"):
                return json.loads(str(contents[0]["text"]))
        except Exception:  # noqa: BLE001
            return None
        return None

    def _summarize_mcp_safety(self) -> dict[str, Any] | None:
        tools: list[dict[str, Any]] = []
        endpoint_label = ""
        with self._lock:
            state = self.mcp.get_state()
            if state.get("tools"):
                tools = list(state.get("tools") or [])
                endpoint_label = str(state.get("endpoint_label") or "")
        if not tools:
            try:
                client, endpoint_label = self._resolve_active_mcp_client()
                _, resp, _ = client.rpc("tools/list", {})
                raw_tools = (resp.get("result") or {}).get("tools") or []
                if isinstance(raw_tools, list):
                    tools = [t for t in raw_tools if isinstance(t, dict)]
            except Exception:  # noqa: BLE001
                return None
        if not tools:
            return None
        canonical = json.dumps(
            [{"name": t.get("name"), "inputSchema": t.get("inputSchema"), "annotations": t.get("annotations")} for t in tools],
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
            needs_recon = bool(ann.get("traxReconciliationRequired") or ann.get("traxRequiresReconciliation") or (not is_idemp) or is_dest)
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

    def get_audit_ledger_snapshot(self) -> dict[str, Any]:
        ledger_path = self.workspace_dir / "traces" / "self_audit_ledger.jsonl"
        rows = AuditLedger(ledger_path).read_all()
        return {
            "ledger_path": "workspace/traces/self_audit_ledger.jsonl",
            "records": rows[-20:],
            "manifest": self.fetch_embodiment_manifest(),
            "journal_entries": _read_persisted_journal_entries(self.workspace_dir, limit=50),
            "mcp_safety": self._summarize_mcp_safety(),
        }

    def get_persisted_diagnostics(self) -> dict[str, Any]:
        return {
            "llm_calls": _read_persisted_llm_traces(self.workspace_dir, limit=30),
            "journal_entries": _read_persisted_journal_entries(self.workspace_dir, limit=30),
        }

    def fetch_scene_reconstruction(self) -> dict[str, Any] | None:
        """Fetch EvidenceScene 3D surfel reconstruction & observability from active host."""
        fn = getattr(self.driver, "reconstruct_scene_evidencescene", None)
        if callable(fn):
            return fn()
        if self.driver.driver_name == "http" and hasattr(self.driver, "config"):
            base = self.driver.config.host.normalized_base_url  # type: ignore[attr-defined]
            try:
                with self._opener.open(f"{base}/scene/reconstruction", timeout=10.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception:  # noqa: BLE001
                return None
        return None

    def fetch_scene_snapshot(self) -> dict[str, Any] | None:
        """Fetch committed EvidenceScene v3 SpatialSnapshot v1 from active in-process Zenoh driver, EvidenceScene service, or host."""
        in_proc = getattr(self.driver, "handle_evidencescene_request", None)
        if callable(in_proc):
            fn = getattr(self.driver, "get_spatial_snapshot_dict", None)
            if callable(fn):
                return fn()
        if self.evidencescene_url:
            try:
                with self._opener.open(f"{self.evidencescene_url}/v1/snapshot", timeout=6.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception:  # noqa: BLE001
                pass
        fn = getattr(self.driver, "get_spatial_snapshot_dict", None)
        if callable(fn):
            return fn()
        if self.driver.driver_name == "http" and hasattr(self.driver, "config"):
            base = self.driver.config.host.normalized_base_url  # type: ignore[attr-defined]
            try:
                with self._opener.open(f"{base}/scene/snapshot", timeout=10.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception:  # noqa: BLE001
                return None
        return None

    def proxy_evidencescene(
        self,
        method: str,
        subpath: str,
        *,
        query: str = "",
        body: bytes | None = None,
        if_none_match: str = "",
    ) -> tuple[int, bytes, str, str]:
        """Reverse-proxy EvidenceScene v3 Human Visual Interface & Machine API cleanly under `/evidencescene/*`."""
        in_proc = getattr(self.driver, "handle_evidencescene_request", None)
        if callable(in_proc):
            return in_proc(method, subpath, query=query, body=body, if_none_match=if_none_match)
        cleaned = "/" + subpath.lstrip("/")
        url = f"{self.evidencescene_url}{cleaned}"
        if query:
            url = f"{url}?{query}"
        headers: dict[str, str] = {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if if_none_match:
            headers["If-None-Match"] = if_none_match
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=12.0) as resp:
                data = resp.read()
                mime = resp.headers.get("Content-Type") or "application/octet-stream"
                etag = resp.headers.get("ETag") or ""
                return int(resp.status), data, mime, etag
        except urllib.error.HTTPError as exc:
            err_body = exc.read()
            mime = exc.headers.get("Content-Type") if exc.headers else "application/json; charset=utf-8"
            etag = exc.headers.get("ETag") if exc.headers else ""
            return int(exc.code), err_body, mime or "application/json; charset=utf-8", etag or ""
        except Exception as exc:  # noqa: BLE001
            payload = json.dumps({"error": f"EvidenceScene service unavailable at {self.evidencescene_url}: {exc}"}).encode("utf-8")
            return int(HTTPStatus.BAD_GATEWAY), payload, "application/json; charset=utf-8", ""

    def select_scene_surface(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Commit an operator-selected measured surface vertex into the EvidenceScene v3 SceneStore."""
        in_proc = getattr(self.driver, "handle_evidencescene_request", None)
        if callable(in_proc):
            _, raw, _, _ = in_proc("POST", "/v1/select_surface", body=json.dumps(dict(body)).encode("utf-8"))
            return json.loads(raw.decode("utf-8"))
        if self.evidencescene_url:
            req = urllib.request.Request(
                f"{self.evidencescene_url}/v1/select_surface",
                data=json.dumps(dict(body)).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            with self._opener.open(req, timeout=8.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        fn = getattr(self.driver, "low_level_select_surface_target", None)
        if callable(fn):
            return fn(
                expected_cursor=body.get("expected_cursor"),
                entity_id=str(body.get("entity_id") or "auto"),
                point_index=int(body["point_index"]) if body.get("point_index") is not None else None,
                target_xyz_m=body.get("target_xyz_m"),
                reviewer_id=str(body.get("reviewer_id") or "ui_operator"),
                reason=str(body.get("reason") or "3d_twin_surface_selection"),
            )
        if self.driver.driver_name == "http" and hasattr(self.driver, "config"):
            base = self.driver.config.host.normalized_base_url  # type: ignore[attr-defined]
            req = urllib.request.Request(
                f"{base}/scene/select_surface",
                data=json.dumps(dict(body)).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            with self._opener.open(req, timeout=8.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        raise ValueError("Active host does not support EvidenceScene surface selection")

    def fetch_robot_urdf(self) -> str | None:
        """Fetch active embodiment URDF via MCP `trax://robot/urdf` and normalize mesh URLs for browser."""
        try:
            client, _ = self._resolve_active_mcp_client()
            _, resp, _ = client.rpc("resources/read", {"uri": "trax://robot/urdf"})
            contents = (resp.get("result") or {}).get("contents") or []
            if contents and contents[0].get("text"):
                raw_urdf = str(contents[0]["text"])
                return rewrite_urdf_mesh_uris(raw_urdf, asset_url_prefix="api/robot/assets")
        except Exception:  # noqa: BLE001
            return None
        return None

    def fetch_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        """Fetch validated binary robot asset (mesh/URDF) from local plugin or remote HTTP host."""
        resolver = getattr(self.driver, "resolve_robot_asset", None)
        if callable(resolver):
            return resolver(rel_path)
        if self.driver.driver_name == "http" and hasattr(self.driver, "config"):
            cleaned = (rel_path or "").strip().lstrip("/")
            if not cleaned or ".." in Path(cleaned).parts:
                return None
            base = self.driver.config.host.normalized_base_url  # type: ignore[attr-defined]
            url = f"{base}/assets/robot/{cleaned}"
            try:
                with self._opener.open(url, timeout=8.0) as resp:
                    data = resp.read()
                    mime = resp.headers.get("Content-Type") or "application/octet-stream"
                    etag = resp.headers.get("ETag") or ""
                    return data, mime, etag
            except Exception:  # noqa: BLE001
                return None
        return None

    def switch_embodiment(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            drv, meta = self.embodiments.switch(
                target_id=body.get("target_id"),
                host_url=body.get("host_url"),
                evidence_source=body.get("evidence_source"),
                label=body.get("label"),
            )
            self.driver = drv
            drv_es = str(getattr(drv, "evidencescene_url", "") or "").strip().rstrip("/")
            if drv_es:
                self.evidencescene_url = drv_es
            else:
                self.evidencescene_url = self._default_evidencescene_url
            self.observation_id = uuid4().hex
            self._mcp_catalog_id = None
            self._cam_cache.clear()
            lbl = str(meta.get("label") or drv.driver_name)
            self.agent.set_backend_changed(lbl)
            lb_tasks = self._leaderboard_scenarios()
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
                if not self.agent.get_state().get("busy"):
                    self.agent.reset_session(
                        task_instruction=chosen["instruction"],
                        task_id=chosen["task_id"],
                        explore_rounds=int(chosen.get("rounds", 2)),
                    )
        return {
            "status": "switched",
            "active_embodiment": meta,
            "embodiments": self.embodiments.snapshot(),
            "state": self.get_state(),
        }

    def compare_archived_policy(self, params: Mapping[str, list[str]]) -> dict[str, Any]:
        suite_key = (params.get("suite") or [""])[0]
        task_key = (params.get("task") or [""])[0]
        left_m = (params.get("left") or ["craft_full"])[0]
        right_m = (params.get("right") or ["rax_protocol"])[0]
        return load_archived_policy_comparison(
            self.workspace_dir,
            suite_key=suite_key,
            task_key=task_key,
            left_method=left_m,
            right_method=right_m,
        )

    def _active_release_id(self) -> str | None:
        reg_dir = self.workspace_dir / "registry"
        if (reg_dir / "registry.json").is_file():
            return ReleaseRegistry(reg_dir).active_version_id
        return None

    def _load_benchmark(self) -> dict[str, Any] | None:
        for candidate in (
            self.workspace_dir / "cafebench-v1" / "cafebench_results.json",
            self.workspace_dir / "benchmark" / "benchmark_results.json",
            self.workspace_dir / "benchmark_results.json",
        ):
            data = _read_optional_json(candidate)
            if data is not None:
                return data
        return None

    def _snapshot_run_state(self) -> dict[str, Any]:
        rs = dict(self._run_state)
        if rs["running"] and rs["started_at"] is not None:
            rs["elapsed_s"] = round(time.monotonic() - rs["started_at"], 1)
        rs.pop("started_at", None)
        return rs

    def fetch_camera_cached(self, camera_name: str, ttl_s: float = 0.08) -> tuple[bytes, str] | None:
        with self._lock:
            observation_id, driver = self.observation_id, self.driver
            cached = self._cam_cache.get(camera_name)
        now = time.monotonic()
        if cached and (now - cached[0]) <= ttl_s:
            return cached[1], cached[2]
        img = driver.fetch_camera_image(camera_name)
        with self._lock:
            if observation_id != self.observation_id:
                return None
            if img is not None:
                self._cam_cache[camera_name] = (now, img[0], img[1])
        return img

    def get_live(self) -> dict[str, Any]:
        with self._lock:
            observation_id, driver = self.observation_id, self.driver
        obs = driver.observe_scene()
        mcp_state = self._fetch_live_mcp_telemetry()
        runtime = driver.get_live_runtime()
        if observation_id != self.observation_id:
            return {"error": "Host changed while reading observation"}
        env_fn = getattr(driver, "get_environment_interference_state", None)
        live_env = env_fn() if callable(env_fn) else None
        return {
            "observation_id": observation_id,
            "scene_observation": {
                **obs.to_dict(),
                "raw_snapshot": obs.raw_snapshot,
            },
            "mcp_telemetry": mcp_state,
            "environment_interference": live_env,
            "live_runtime": runtime,
            "run_state": self._snapshot_run_state(),
            "evolution": self.get_agent_state(),
        }

    def get_state(self) -> dict[str, Any]:
        cap = self.driver.discover_capabilities(allow_busy=True)
        obs = self.driver.observe_scene()
        bm = self._load_benchmark()
        p2_tput = _read_optional_json(self.workspace_dir / "phase2_profile_and_throughput.json")
        if p2_tput and p2_tput.get("aggregate_profile"):
            profiler_data = p2_tput["aggregate_profile"]
        elif bm and bm.get("trials"):
            profiler_data = aggregate_trial_profiles(bm["trials"])
        else:
            profiler_data = aggregate_trial_profiles([])

        reg_path = self.workspace_dir / "regression_suite.json"
        reg_cases = [c.to_dict() for c in RegressionSuite(reg_path).cases] if reg_path.is_file() else []
        portability = {pid: check_policy_portability(pol.source) for pid, pol in self._policies.items()}

        promo_gate = None
        auto_path = self.workspace_dir / "autonomy_ledger.json"
        active_rel_id = self._active_release_id()
        if auto_path.is_file() and active_rel_id and "active_release" in self._policies:
            pol_sha = self._policies["active_release"].source_sha256
            promo_gate = AutonomyPromotionLedger(auto_path).check_promotion(
                policy_sha256=pol_sha,
                target_stage="physical_live",
            )

        scr_sessions: list[dict[str, Any]] = []
        scr_root = self.workspace_dir / "screening"
        if scr_root.is_dir():
            for p in sorted(scr_root.glob("*/session.json")):
                item = _read_optional_json(p)
                if item is not None:
                    scr_sessions.append(item)

        emb_snap = self.embodiments.snapshot()
        active_emb_id = emb_snap.get("active_id")
        active_emb = next((t for t in (emb_snap.get("targets") or []) if t.get("id") == active_emb_id), None)

        return {
            "observation_id": self.observation_id,
            "driver": self.driver.driver_name,
            "evidence_source": self.driver.evidence_source,
            "active_embodiment": (
                {
                    "id": active_emb.get("id"),
                    "label": active_emb.get("label"),
                    "evidence_source": active_emb.get("evidence_source"),
                }
                if isinstance(active_emb, dict)
                else None
            ),
            "active_release": active_rel_id,
            "capability_check": cap.to_dict(),
            "scene_observation": {
                **obs.to_dict(),
                "raw_snapshot": obs.raw_snapshot,
            },
            "live_runtime": self.driver.get_live_runtime(),
            "run_state": self._snapshot_run_state(),
            "cameras": list(self.driver.list_cameras()),
            "sim_view_available": _driver_supports_sim_view(self.driver),
            "sim_scene_available": _driver_supports_sim_scene(self.driver),
            "policies": [p.to_meta() for p in self._policies.values()],
            "benchmark": bm,
            "workspace_summary": _read_optional_json(self.workspace_dir / "summary.json"),
            "registry": _read_optional_json(self.workspace_dir / "registry" / "registry.json"),
            "phase2_profiler": profiler_data,
            "regression_cases": reg_cases,
            "portability_checks": portability,
            "autonomy_physical_gate": promo_gate,
            "pending_order": pending_order(self.workspace_dir),
            "latest_shift_report": _read_optional_json(self.workspace_dir / "latest_shift_report.json"),
            "screening_sessions": scr_sessions,
        }

    def get_policy(self, policy_id: str) -> dict[str, Any]:
        pol = self._policies[policy_id]
        return {**pol.to_meta(), "source": pol.source}

    def _build_scenario(self, body: Mapping[str, Any]) -> tuple[PolicyEntry, dict[str, Any]]:
        pol_id = str(body.get("policy_id") or "craft_reference")
        pol = self._policies[pol_id]
        preset = str(body.get("preset") or "default")
        slip = body.get("fault_inject_slip_xy_m")
        if slip is None and body.get("fault_slip"):
            slip = [0.038, -0.012]
        scenario: dict[str, Any] = {
            "preset": preset,
            "cup_a_xy": body.get("cup_a_xy"),
            "cup_b_xy": body.get("cup_b_xy"),
            "order_id": str(body.get("order_id") or "A042"),
            "target_slot": str(body.get("target_slot") or "$SLOT_PICKUP_1"),
            "fault_inject_slip_xy_m": slip,
            "simulate_timeout": bool(body.get("simulate_timeout")),
            "expect_status": "paused_for_operator" if preset == "sim_dual_cup" else "completed",
        }
        return pol, scenario

    def run_single_scenario(self, body: Mapping[str, Any]) -> dict[str, Any]:
        pol, scenario = self._build_scenario(body)
        with self._lock:
            self.driver.reset_scenario(scenario)
            cmd_id = f"ui-{pol.policy_id}-{time.time_ns()}"
            return self.driver.run_policy_scenario(pol.source, command_id=cmd_id, scenario=scenario)

    def run_ui_shift(self, body: Mapping[str, Any]) -> dict[str, Any]:
        reg_suite = RegressionSuite(self.workspace_dir / "regression_suite.json")
        with self._lock:
            registry = ReleaseRegistry(self.workspace_dir / "registry")
            pol_id = str(body.get("policy_id") or ("active_release" if registry.active_release else "craft_reference"))
            source = registry.get_policy_source() if pol_id == "active_release" else self._policies[pol_id].source
            return run_continuous_shift(
                self.driver,
                self.config,
                self.workspace_dir,
                policy_source=source,
                release_registry=registry,
                verify_frozen_release=bool(registry.active_version_id or self.driver.evidence_source == "physical_robot"),
                orders=body.get("orders"),
                shift_id=body.get("shift_id"),
                regression_suite=reg_suite,
                enable_journal_proxy=bool(body.get("enable_journal_proxy", True)),
            )


def _driver_supports_sim_view(driver: Any) -> bool:
    check = getattr(driver, "sim_view_available", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:  # noqa: BLE001
            return False
    return callable(getattr(driver, "render_sim_view", None))


def _driver_supports_sim_scene(driver: Any) -> bool:
    check = getattr(driver, "sim_scene_available", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:  # noqa: BLE001
            return False
    return callable(getattr(driver, "get_sim_scene_manifest", None))


def _read_static_asset(rel_name: str) -> tuple[bytes, str] | None:
    cleaned = (rel_name or "").strip().lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        return None
    root = _STATIC_DIR.resolve()
    cand = (root / cleaned).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        return None
    if not cand.is_file():
        return None
    mime = _STATIC_MIME.get(cand.suffix.lower(), "application/octet-stream")
    return cand.read_bytes(), mime


@dataclass
class UIResponse:
    body: bytes = b""
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)


def _byte_response(data: bytes, content_type: str, status: int = 200, *, cache_control: str = "no-store", etag: str = "") -> UIResponse:
    headers = {"Content-Type": content_type, "Cache-Control": cache_control}
    if etag:
        headers["ETag"] = etag
    return UIResponse(data, status, headers)


def _json_response(payload: Any, status: int = 200) -> UIResponse:
    return _byte_response(json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)


def _strip_subpath(path: str) -> str:
    for prefix in ("/sira/", "/trax/"):
        if path.startswith(prefix):
            return path[len(prefix) - 1:]
    return path


def ui_get(app: SiraUIApp, target: str, headers: Mapping[str, str]) -> UIResponse:
    parsed = urlparse(target)
    raw_path = parsed.path
    if raw_path in ("/", "/index.html", "/trax", "/sira"):
        return UIResponse(status=HTTPStatus.FOUND, headers={"Location": "/sira/"})
    path = _strip_subpath(raw_path)
    if path in ("/favicon.ico", "/favicon.svg"):
        asset = _read_static_asset("favicon.svg")
        if asset is not None:
            return _byte_response(asset[0], asset[1], cache_control="public, max-age=3600")
    if path == "/static/index.html":
        return UIResponse(status=HTTPStatus.FOUND, headers={"Location": "/sira/"})
    if path in ("/", "/index.html", "/train", "/execution", "/skills", "/knowledge", "/diagnostics", "/mcp", "/benchmarks", "/governance", "/settings") or path.startswith(("/skills/", "/settings/")):
        if raw_path.startswith("/trax/"):
            return UIResponse(status=HTTPStatus.FOUND, headers={"Location": "/sira" + path + ("?" + parsed.query if parsed.query else "")})
        asset = _read_static_asset("dist/index.html")
        if asset is None:
            return _json_response({"error": "Build the frontend with npm run build in ui/ or install the built console wheel."}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            return _byte_response(asset[0], asset[1])
    if path in ("/evidencescene", "/evidencescene/"):
        return UIResponse(status=HTTPStatus.FOUND, headers={"Location": raw_path.rstrip("/") + "/viewer"})
    if path == "/evidencescene/viewer":
        path = "/static/viewer.html"
    elif path.startswith("/evidencescene/static/"):
        path = path.removeprefix("/evidencescene")
    if path.startswith("/evidencescene/"):
        sub = path[len("/evidencescene") :]
        status, data, mime, etag = app.proxy_evidencescene(
            "GET",
            sub,
            query=parsed.query,
            if_none_match=headers.get("If-None-Match") or "",
        )
        if status == HTTPStatus.NOT_MODIFIED:
            return UIResponse(status=HTTPStatus.NOT_MODIFIED, headers={"ETag": etag} if etag else {})
        cc = "public, max-age=3600" if "/robot/assets/" in sub else "no-store"
        return _byte_response(data, mime, status=status, cache_control=cc, etag=etag)
    if path.startswith("/assets/"):
        path = "/static/dist" + path
    if path.startswith("/static/"):
        rel = path[len("/static/") :]
        asset = _read_static_asset(rel)
        if asset is None:
            return _json_response({"error": f"Static asset not found: {rel}"}, HTTPStatus.NOT_FOUND)
        else:
            return _byte_response(asset[0], asset[1], cache_control="public, max-age=60")
    if path == "/api/state":
        return _json_response(app.get_state())
    if path == "/api/live":
        return _json_response(app.get_live())
    if path == "/api/settings/models":
        return _json_response(app.agent.model_settings(refresh="refresh" in parsed.query))
    if path == "/api/settings/review":
        try:
            return _json_response({"max_review_rounds": review_round_limit()})
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
    if path == "/api/evolve/state":
        return _json_response(app.get_agent_state())
    if path == "/api/execution/state":
        return _json_response(app.get_execution_state())
    if path == "/api/embodiments":
        return _json_response({**app.embodiments.snapshot(), "custom_hosts_enabled": app.custom_hosts_enabled})
    if path == "/api/mcp/state":
        with app._lock:
            catalog = app.mcp.get_state()
            if app._mcp_catalog_id is None:
                catalog.update(tools=[], resources=[], prompt_contract_preview="", endpoint_label="")
            return _json_response({**catalog, "catalog_id": app._mcp_catalog_id})
    if path == "/api/kb/state":
        return _json_response(app.agent.get_kb_snapshot())
    if path == "/api/audit/ledger":
        return _json_response(app.get_audit_ledger_snapshot())
    if path == "/api/diagnostics/traces":
        return _json_response(app.get_persisted_diagnostics())
    if path == "/api/kb/diff":
        qs = parse_qs(parsed.query)
        sha = (qs.get("sha") or [""])[0]
        parent = (qs.get("parent") or [None])[0]
        return _json_response({"sha": sha, "diff": app.agent.kb.git_diff(sha, parent)})
    if path == "/api/kb/file":
        qs = parse_qs(parsed.query)
        rel = (qs.get("path") or [""])[0]
        return _json_response({"path": rel, "content": app.read_kb_or_archive_file(rel)})
    if path == "/api/robot/urdf":
        urdf_xml = app.fetch_robot_urdf()
        if urdf_xml is None:
            return _json_response({"error": "Active embodiment does not expose a URDF resource"}, HTTPStatus.NOT_FOUND)
        else:
            return _byte_response(urdf_xml.encode("utf-8"), "application/xml; charset=utf-8")
    if path == "/api/scene/reconstruction":
        recon = app.fetch_scene_reconstruction()
        if recon is None:
            return _json_response({"error": "Scene reconstruction unavailable on active backend"}, HTTPStatus.NOT_FOUND)
        else:
            return _json_response(recon)
    if path == "/api/scene/snapshot":
        snap = app.fetch_scene_snapshot()
        if snap is None:
            return _json_response({"error": "SpatialSnapshot v1 unavailable on active backend"}, HTTPStatus.NOT_FOUND)
        else:
            return _json_response(snap)
    if path.startswith("/api/robot/assets/"):
        rel = path[len("/api/robot/assets/") :]
        asset = app.fetch_robot_asset(rel)
        if asset is None:
            return _json_response({"error": f"Robot asset not found: {rel}"}, HTTPStatus.NOT_FOUND)
        else:
            data, mime, etag = asset
            if etag and headers.get("If-None-Match") == etag:
                return UIResponse(status=HTTPStatus.NOT_MODIFIED, headers={"ETag": etag} if etag else {})
            return _byte_response(data, mime, cache_control="public, max-age=3600", etag=etag)
    if path == "/api/compare/policy":
        try:
            return _json_response(app.compare_archived_policy(parse_qs(parsed.query)))
        except KeyError as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.NOT_FOUND)
    if path.startswith("/archive-reports/"):
        key = path.removeprefix("/archive-reports/").removesuffix(".html")
        archive = _BENCHMARK_ARCHIVES.get(key)
        if archive:
            report = (_archive_root(app.workspace_dir) / archive[1]).with_suffix(".html")
            if report.is_file():
                response = _byte_response(report.read_bytes(), "text/html; charset=utf-8")
                response.headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
                return response
        return _json_response({"error": "Archived report unavailable"}, HTTPStatus.NOT_FOUND)
    if path == "/benchmark_report.html":
        bm = app._load_benchmark()
        if bm:
            return _byte_response(render_benchmark_html(bm).encode("utf-8"), "text/html; charset=utf-8")
        else:
            return _byte_response(b"<h3>No benchmark report generated yet.</h3>", "text/html; charset=utf-8", 404)
    if path.startswith("/api/policy/"):
        pid = path[len("/api/policy/") :]
        try:
            return _json_response(app.get_policy(pid))
        except KeyError:
            return _json_response({"error": f"Unknown policy: {pid}"}, HTTPStatus.NOT_FOUND)
    if path == "/api/sim-view":
        with app._lock:
            observation_id = app.observation_id
            driver = app.driver
            render = getattr(driver, "render_sim_view", None)
        if not _driver_supports_sim_view(driver) or not callable(render):
            return _json_response({"error": "Simulator view unavailable"}, HTTPStatus.NOT_FOUND)
        params = parse_qs(parsed.query)
        try:
            azimuth = float(params.get("azimuth", ["60"])[0])
            elevation = float(params.get("elevation", ["-24"])[0])
            distance = float(params.get("distance", ["1.25"])[0])
            if not (-360 <= azimuth <= 360 and -89 <= elevation <= 0 and 0.25 <= distance <= 4):
                raise ValueError
        except ValueError:
            return _json_response({"error": "Invalid observer camera parameters"}, HTTPStatus.BAD_REQUEST)
        try:
            frame = render(azimuth, elevation, distance)
        except (RuntimeError, TimeoutError) as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        response = _byte_response(frame, "image/jpeg")
        response.headers["X-Trax-Observation-Id"] = observation_id
        return response
    if path == "/api/sim-scene/manifest":
        with app._lock:
            observation_id = app.observation_id
            driver = app.driver
            fn = getattr(driver, "get_sim_scene_manifest", None)
        if not _driver_supports_sim_scene(driver) or not callable(fn):
            return _json_response({"error": "Simulator 3D scene manifest unavailable"}, HTTPStatus.NOT_FOUND)
        try:
            payload = fn()
        except (RuntimeError, TimeoutError) as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        response = _json_response(payload)
        response.headers["X-Trax-Observation-Id"] = observation_id
        return response
    if path == "/api/sim-scene/poses":
        with app._lock:
            observation_id = app.observation_id
            driver = app.driver
            fn = getattr(driver, "get_sim_scene_poses", None)
        if not _driver_supports_sim_scene(driver) or not callable(fn):
            return _json_response({"error": "Simulator 3D scene poses unavailable"}, HTTPStatus.NOT_FOUND)
        try:
            payload = fn()
        except (RuntimeError, TimeoutError) as exc:
            return _json_response({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        response = _json_response(payload)
        response.headers["X-Trax-Observation-Id"] = observation_id
        return response
    if path.startswith("/api/sim-scene/mesh/") or path.startswith("/api/sim-scene/tex/"):
        is_mesh = path.startswith("/api/sim-scene/mesh/")
        raw_id = path[len("/api/sim-scene/mesh/") :] if is_mesh else path[len("/api/sim-scene/tex/") :]
        with app._lock:
            observation_id = app.observation_id
            driver = app.driver
            fn = getattr(driver, "get_sim_scene_mesh" if is_mesh else "get_sim_scene_texture", None)
        if not _driver_supports_sim_scene(driver) or not callable(fn):
            return _json_response({"error": "Simulator 3D scene asset unavailable"}, HTTPStatus.NOT_FOUND)
        try:
            asset_id = int(raw_id)
        except ValueError:
            return _json_response({"error": "Invalid asset id"}, HTTPStatus.BAD_REQUEST)
        asset = fn(asset_id)
        if asset is None:
            return _json_response({"error": f"Simulator scene asset not found: {asset_id}"}, HTTPStatus.NOT_FOUND)
        data, mime, etag = asset
        if etag and headers.get("If-None-Match") == etag:
            return UIResponse(status=HTTPStatus.NOT_MODIFIED, headers={"ETag": etag})
        return _byte_response(data, mime, cache_control="public, max-age=3600", etag=etag)
    if path.startswith("/api/camera/"):
        cam = path[len("/api/camera/") :]
        observation_id = app.observation_id
        img = app.fetch_camera_cached(cam)
        if img is None:
            return _json_response({"error": f"Camera unavailable: {cam}"}, HTTPStatus.NOT_FOUND)
        else:
            if observation_id != app.observation_id:
                return _json_response({"error": "Host changed while reading camera"}, HTTPStatus.CONFLICT)
            response = _byte_response(img[0], img[1])
            response.headers["X-Trax-Observation-Id"] = observation_id
            return response
    return _json_response({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def ui_post(app: SiraUIApp, target: str, raw: bytes) -> UIResponse:
    parsed = urlparse(target)
    path = _strip_subpath(parsed.path)
    if path.startswith("/evidencescene/"):
        sub = path[len("/evidencescene") :]
        status, data, mime, etag = app.proxy_evidencescene("POST", sub, query=parsed.query, body=raw)
        return _byte_response(data, mime, status=status, etag=etag)
    try:
        body = json.loads(raw) if raw.strip() else {}
        if path == "/api/settings/models":
            return _json_response(app.agent.set_model_availability(body.get("key"), body.get("enabled")))
        if path == "/api/settings/review":
            return _json_response({"max_review_rounds": save_review_round_limit(body.get("max_review_rounds"))})
        if path in ("/api/scenarios/create", "/api/scenarios/update", "/api/scenarios/delete"):
            try:
                app.scenarios.change(path.rsplit("/", 1)[1], body)
            except ScenarioConflict as exc:
                return _json_response({"error": str(exc)}, HTTPStatus.CONFLICT)
            return _json_response({"ok": True})
        if path == "/api/confirm":
            return _json_response(app.driver.confirm_object(str(body.get("object_id", ""))))
        if path == "/api/scene/select_surface":
            return _json_response(app.select_scene_surface(body))
        if path == "/api/reset":
            with app._lock:
                return _json_response(app.driver.reset_scenario({"preset": str(body.get("preset", "default"))}))
        if path == "/api/run":
            return _json_response(app.run_single_scenario(body))
        if path == "/api/shift/reconcile":
            return _json_response(reconcile_shift_order(app.driver, app.config, app.workspace_dir, body["command_id"]))
        if path == "/api/shift/run":
            return _json_response(app.run_ui_shift(body))
        if path == "/api/embodiment/switch":
            if body.get("host_url") and not app.custom_hosts_enabled:
                return _json_response({"status": "unavailable", "detail": "Custom host connections are disabled for this console."})
            return _json_response(app.switch_embodiment(body))
        if path in ("/api/mcp/inspect", "/api/mcp/call", "/api/mcp/read_resource"):
            if body.get("url") or body.get("command") or (
                "transport" in body and (path != "/api/mcp/inspect" or body["transport"] not in ("auto", "active"))
            ):
                return _json_response({"error": "Choose the configured MCP connection or the active host. Configure external transports when launching the console."}, HTTPStatus.BAD_REQUEST)
            with app._lock:
                if path == "/api/mcp/inspect":
                    app._mcp_catalog_id = None
                    catalog = app.mcp.inspect(body)
                    app._mcp_catalog_id = uuid4().hex
                    return _json_response({**catalog, "catalog_id": app._mcp_catalog_id})
                if not app._mcp_catalog_id or body.get("catalog_id") != app._mcp_catalog_id:
                    return _json_response({"status": "catalog_changed"})
                invoke = app.mcp.call_tool if path == "/api/mcp/call" else app.mcp.read_resource
                result = invoke(body)
                result["state"]["catalog_id"] = app._mcp_catalog_id
                return _json_response(result)
        if path == "/api/kb/rollback":
            return _json_response(app.agent.rollback_to_commit(str(body.get("sha") or "")))
        if path == "/api/kb/run_skill":
            return _json_response(app.run_skill_request(body))
        if path == "/api/evolve/probe":
            return _json_response(app.agent.start_explore_async(body))
        if path == "/api/evolve/synthesize":
            return _json_response(app.agent.start_synthesize_async(body))
        if path == "/api/evolve/execute":
            return _json_response(app.agent.start_execute_async(body))
        if path == "/api/evolve/verify_seeds":
            return _json_response(app.agent.start_verify_multiseed_async(body))
        if path == "/api/evolve/optimize_speed":
            return _json_response(app.agent.start_optimize_speed_async(body))
        if path in ("/api/run/step", "/api/run/loop") and "scenario_id" in body:
            saved = next((item for item in app.active_scenarios() if item["id"] == body["scenario_id"]), None)
            if saved is None or saved["revision"] != body.get("scenario_revision"):
                return _json_response({"status": "declined", "detail": "Scenario changed. Review it in Train before starting."})
            body.update(task_id=saved["task_id"], task_instruction=saved["instruction"], explore_rounds=saved["rounds"])
        if path == "/api/run/step":
            return _json_response(app.agent.start_step_async(body))
        if path == "/api/run/loop":
            return _json_response(app.agent.start_closed_loop_async(body))
        if path == "/api/evolve/auto":
            return _json_response(app.agent.start_closed_loop_async(body))
        if path == "/api/evolve/abort":
            return _json_response(app.agent.abort(str(body.get("reason") or "Aborted by operator")))
        if path == "/api/evolve/select":
            return _json_response(app.agent.select_iteration(int(body.get("iter_index", 0))))
        if path == "/api/evolve/reset":
            state = app.agent.reset_session(
                task_instruction=body.get("task_instruction"),
                task_id=body.get("task_id") or body.get("scenario_key"),
                explore_rounds=body.get("explore_rounds"),
            )
            return _json_response(state)
        if path == "/api/execution/start":
            return _json_response(app.start_execution_job(body))
        if path == "/api/execution/reset_task":
            return _json_response(app.reset_execution_task(body))
        if path == "/api/execution/confirm_recovery":
            return _json_response(app.hitl.confirm_recovery())
        if path == "/api/execution/takeover":
            return _json_response(app.hitl.request_takeover(reason=str(body.get("reason") or "Operator clicked Take over")))
        if path == "/api/execution/select_target":
            return _json_response(app.hitl.select_target(str(body.get("object_id") or "")))
        if path == "/api/execution/pick_selected":
            return _json_response(
                app.hitl.execute_selected_pick(
                    max_drift_m=float(body.get("max_drift_m", 0.025)),
                    replace_held=bool(body.get("replace_held", False)),
                )
            )
        if path == "/api/execution/select_zone":
            return _json_response(app.hitl.select_zone(str(body.get("zone_id") or "")))
        if path == "/api/execution/place_selected":
            return _json_response(app.hitl.execute_selected_place(max_drift_m=float(body.get("max_drift_m", 0.025))))
        if path == "/api/execution/execute_operation":
            raw_steps = body.get("steps")
            steps = list(raw_steps) if isinstance(raw_steps, Sequence) and not isinstance(raw_steps, (str, bytes)) else []
            return _json_response(
                app.hitl.execute_deduced_operation(
                    steps=steps,
                    max_drift_m=float(body.get("max_drift_m", 0.025)),
                )
            )
        if path == "/api/execution/resolve_clarification":
            raw_cand_rev = body.get("candidate_revision")
            return _json_response(
                app.hitl.resolve_clarification(
                    selected_option=str(body.get("selected_option") or ""),
                    request_id=str(body["request_id"]) if body.get("request_id") else None,
                    candidate_revision=int(raw_cand_rev) if raw_cand_rev is not None else None,
                    operator_note=str(body.get("operator_note") or ""),
                    max_drift_m=float(body.get("max_drift_m", 0.025)),
                )
            )
        if path == "/api/execution/interference":
            return _json_response(
                app.hitl.apply_interference(
                    kind=str(body.get("kind") or ""),
                    params=body.get("params") if isinstance(body.get("params"), Mapping) else {},
                )
            )
        if path == "/api/execution/rescan_scene":
            return _json_response(app.hitl.rescan_scene())
        if path == "/api/execution/manual_action":
            return _json_response(app.hitl.execute_manual_action(action=str(body.get("action") or ""), params=body.get("params") or {}))
        if path == "/api/execution/return_control":
            raw_disp = body.get("disposition")
            return _json_response(
                app.hitl.return_control(
                    disposition=str(raw_disp) if raw_disp else None,
                    operator_note=str(body.get("operator_note") or ""),
                    destination_zone=str(body["destination_zone"]) if body.get("destination_zone") else None,
                    resumption_mode=str(body.get("resumption_mode") or "auto"),
                    max_drift_m=float(body.get("max_drift_m", 0.025)),
                    force_continue=bool(body.get("force_continue", False)),
                    reconcile_command_ids=list(body.get("reconcile_command_ids") or ()),
                )
            )
        if path == "/api/execution/abort":
            return _json_response(app.hitl.abort_job(str(body.get("reason") or "Aborted by operator")))
        if path == "/api/execution/classify_correction":
            rec = app.hitl.corrections.update_disposition(
                str(body.get("correction_id") or ""),
                str(body.get("disposition") or "skill_defect"),
                operator_note=body.get("operator_note"),
                regression_suite=app.hitl.regression_suite,
            )
            with app.hitl._cond:
                if app.hitl._last_result and app.hitl._last_result.get("correction_id") == rec.correction_id:
                    app.hitl._last_result["disposition"] = rec.disposition
                    if app.hitl._last_result.get("task_passed"):
                        app.hitl._last_result["status"] = (
                            "completed_with_order_override" if rec.disposition == "order_override" else "completed_assisted"
                        )
            return _json_response({"ok": True, "correction": rec.to_dict()})
        if path == "/api/execution/compile_correction":
            return _json_response(app.agent.start_compile_from_corrections_async(body))
        return _json_response({"error": "Not found"}, HTTPStatus.NOT_FOUND)
    except WorkcellConflict as exc:
        return _json_response({"error": str(exc)}, HTTPStatus.CONFLICT)
    except Exception as exc:  # noqa: BLE001
        return _json_response({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def create_ui_server(
    app: SiraUIApp,
    *,
    host: str = "127.0.0.1",
    port: int = 8860,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving SIRA UI."""

    # A background job retains its workspace reservation between operator requests.
    # The monitor releases it even when the browser disconnects.
    admission = threading.Lock()
    reservation = None

    def active():
        return app.agent.busy or not app.hitl.can_start_or_reset()[0]

    def release_when_idle(owned):
        nonlocal reservation
        while True:
            time.sleep(0.1)
            with admission:
                if reservation is not owned:
                    return
                if not active():
                    owned.close()
                    reservation = None
                    return

    def dispatch(target, raw):
        nonlocal reservation
        path = _strip_subpath(urlparse(target).path)
        if path.startswith(("/api/settings/", "/api/scenarios/")) or path in ("/api/mcp/inspect", "/api/mcp/read_resource"):
            return ui_post(app, target, raw)
        if not admission.acquire(blocking=False):
            raise WorkcellConflict("A workcell command is in progress")
        try:
            first = reservation is None
            if first:
                reservation = WorkcellReservation(app.workspace_dir)
            try:
                with reservation.use():
                    if first:
                        app.hitl.refresh_recovery()
                    execution = path.startswith("/api/execution/")
                    if path != "/api/shift/reconcile":
                        require_clear_workcell(app.workspace_dir, allow_hitl=execution)
                    if app.agent.using_execution_host and path != "/api/evolve/abort":
                        raise WorkcellConflict("Training is using this workcell")
                    if not execution and path != "/api/evolve/abort" and not app.hitl.can_start_or_reset()[0]:
                        raise WorkcellConflict("Finish the active operator intervention in Execution")
                    return ui_post(app, target, raw)
            finally:
                if first:
                    if active():
                        threading.Thread(target=release_when_idle, args=(reservation,), daemon=True).start()
                    else:
                        reservation.close()
                        reservation = None
        finally:
            admission.release()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _reply(self, result: UIResponse) -> None:
            try:
                self.send_response(result.status)
                for name, value in result.headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(result.body)))
                self.end_headers()
                self.wfile.write(result.body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _serve_evolve_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            last_seq = -1
            try:
                while not getattr(app, "_closed", False):
                    cur_seq = app.agent.stream_seq
                    if cur_seq != last_seq:
                        last_seq = cur_seq
                        payload = json.dumps(app.get_agent_state(), ensure_ascii=False)
                        frame = f"event: evolve_state\ndata: {payload}\n\n".encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                    else:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                    if getattr(app, "_closed", False):
                        break
                    app.agent.wait_for_stream_seq(last_seq, timeout_s=2.0)
            except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                return

        def do_GET(self) -> None:
            if _strip_subpath(urlparse(self.path).path) == "/api/evolve/stream":
                self._serve_evolve_sse()
                return
            self._reply(ui_get(app, self.path, self.headers))

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                self._reply(dispatch(self.path, raw))
            except WorkcellConflict as exc:
                self._reply(_json_response({"error": str(exc)}, HTTPStatus.CONFLICT))

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv

TraxUIApp = SiraUIApp
