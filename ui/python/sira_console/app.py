"""Thread-safe application state and domain orchestrator for SIRA UI v2 (`SiraUIApp`)."""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.request
from uuid import uuid4

from sira.benchmark import PolicyEntry, builtin_reference_policy_source
from sira.config import SceneConfig
from sira.embodiments import EmbodimentManager
from sira.host_driver import SceneHostDriver
from sira.mcp_protocol import McpClient
from sira.release import ReleaseRegistry

from .handlers.audit_mcp_api import (
    driver_archived_skills,
    get_audit_ledger_snapshot,
    get_persisted_diagnostics,
    read_kb_or_archive_file,
    run_skill_request,
    switch_embodiment,
)
from .handlers.evaluation_api import (
    compare_archived_policy,
    load_benchmarks_overview,
    load_receipt_replay,
)
from .handlers.ops_api import (
    reconcile_ui_shift_helper,
    run_ui_shift_helper,
)
from .handlers.spatial_api import (
    build_unified_spatial_state,
    fetch_robot_asset,
    fetch_robot_urdf,
    fetch_scene_reconstruction,
    fetch_scene_snapshot,
    proxy_evidencescene,
    read_mcp_json_resource,
    select_scene_surface,
)
from .handlers.state_builder import (
    build_execution_state,
    build_host_state,
    run_single_scenario_helper,
    start_execution_job_helper,
)
from .handlers.workspace_api import (
    build_enriched_kb_snapshot,
    close_all_workspace_slots,
    init_workspace_management,
)
from .journal_reader import read_optional_json


class SiraUIApp:
    """Thread-safe controller backing SIRA UI v2 HTTP and SSE endpoints."""

    def __init__(
        self,
        config: SceneConfig,
        driver: SceneHostDriver,
        workspace_dir: str | Path,
        *,
        workspaces_root: str | Path | None = None,
        policies: Sequence[PolicyEntry] = (),
        default_mcp_url: str | None = None,
        default_mcp_stdio: str | None = None,
        evidencescene_url: str | None = None,
    ) -> None:
        self.config = config
        self.custom_hosts_enabled = os.environ.get("SIRA_UI_DISABLE_CUSTOM_HOSTS") != "1"
        self.driver = driver
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._stream_cond = threading.Condition()
        self._stream_seq = 0
        self._closed = False
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.evidencescene_url = (
            (
                evidencescene_url
                or getattr(driver, "evidencescene_url", None)
                or os.environ.get("SIRA_EVIDENCESCENE_URL")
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
        self._stdio_client: McpClient | None = (
            McpClient(transport="stdio", command=self._default_mcp_stdio, timeout_s=15.0)
            if self._default_mcp_stdio
            else None
        )

        seen_hashes: set[str] = set()
        reg_dir = self.workspace_dir / "registry"
        if (reg_dir / "registry.json").is_file():
            reg = ReleaseRegistry(reg_dir)
            if reg.active_version_id:
                entry = PolicyEntry(
                    policy_id="active_release",
                    label=f"SIRA Frozen Release ({reg.active_version_id})",
                    source=reg.get_policy_source(),
                    origin="sira_published",
                )
                self._policies[entry.policy_id] = entry
                seen_hashes.add(entry.source_sha256)

        for pol in policies:
            if pol.source_sha256 not in seen_hashes:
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
            self._policies["sira_reference"] = PolicyEntry(
                policy_id="sira_reference",
                label="SIRA Reference Baseline",
                source=ref.source,
                origin="reference",
            )

        self.embodiments = EmbodimentManager(self.config, self.driver, self.workspace_dir)
        init_workspace_management(self, self.workspace_dir, workspaces_root=workspaces_root)

        restored = self.embodiments.restore_persisted(allow_custom_hosts=self.custom_hosts_enabled)
        if restored is not None:
            drv, meta = restored
            self.driver = drv
            drv_es = str(getattr(drv, "evidencescene_url", "") or "").strip().rstrip("/")
            self.evidencescene_url = drv_es if drv_es else self._default_evidencescene_url
            self.observation_id = uuid4().hex
            self.agent.set_backend_changed(str(meta.get("label") or drv.driver_name))
            lb_tasks = self._leaderboard_scenarios()
            if lb_tasks:
                chosen = lb_tasks[0]
                self.agent.reset_session(
                    task_instruction=chosen["instruction"],
                    task_id=chosen["task_id"],
                    explore_rounds=int(chosen.get("rounds", 2)),
                )

    def notify_stream(self) -> None:
        with self._stream_cond:
            self._stream_seq += 1
            self._stream_cond.notify_all()

    def combined_stream_seq(self) -> int:
        with self._stream_cond:
            return self._stream_seq + int(getattr(self.agent, "stream_seq", 0))

    def wait_for_stream_change(self, last_seq: int, timeout_s: float = 1.5) -> int:
        cur = self.combined_stream_seq()
        if cur != last_seq:
            return cur
        with self._stream_cond:
            self._stream_cond.wait(timeout=timeout_s)
        return self.combined_stream_seq()

    def close(self) -> None:
        self._closed = True
        self.notify_stream()
        close_all_workspace_slots(self)
        self.embodiments.close_extra_drivers()
        if self._stdio_client is not None:
            self._stdio_client.close()
            self._stdio_client = None

    def _resolve_active_mcp_client(self) -> tuple[McpClient, str]:
        if self._stdio_client is not None and self._default_mcp_stdio:
            return self._stdio_client, " ".join(self._default_mcp_stdio)
        if self._default_mcp_url:
            return McpClient(transport="http", url=self._default_mcp_url, timeout_s=15.0), self._default_mcp_url
        drv = self.driver
        drv_mcp_url = str(getattr(drv, "mcp_url", "") or "").strip()
        if drv_mcp_url:
            return McpClient(transport="http", url=drv_mcp_url, timeout_s=15.0), f"Remote MCP ({drv_mcp_url})"
        if drv.driver_name == "http" and hasattr(drv, "config"):
            base = drv.config.host.normalized_base_url  # type: ignore[attr-defined]
            return McpClient(transport="http", url=f"{base}/mcp", timeout_s=15.0), f"Active HTTP Host ({base}/mcp)"
        from sira.mcp_protocol import build_driver_mcp_server

        return (
            McpClient(transport="local", local_server=build_driver_mcp_server(drv, self._lock)),
            f"In-Process Backend ({drv.driver_name})",
        )

    def _leaderboard_scenarios(self) -> list[dict[str, Any]]:
        drv = self.driver
        cat_fn = getattr(drv, "low_level_task_catalog", None)
        if not callable(cat_fn):
            return []
        raw_cat = cat_fn()
        if not isinstance(raw_cat, list):
            return []
        is_lb = callable(getattr(drv, "archived_leaderboard_skills", None))
        return [
            {
                "id": str(row["task_id"]),
                "name": str(row.get("title") or row["task_id"]),
                "task_id": str(row["task_id"]),
                "instruction": str(row.get("instruction") or ""),
                "rounds": int(row.get("rounds", 2)),
                "revision": 1,
                "mode": "skill_distill",
                "max_turns": 16,
                "default_seed": int(row.get("default_seed", 0)),
                "readonly_leaderboard": is_lb,
            }
            for row in raw_cat
            if isinstance(row, Mapping) and row.get("task_id")
        ]

    def active_scenarios(self) -> list[dict[str, Any]]:
        lb = self._leaderboard_scenarios()
        if not lb:
            return self.scenarios.records()
        lb_ids = {item["id"] for item in lb}
        return [*lb, *(r for r in self.scenarios.records() if r.get("id") not in lb_ids)]

    _driver_archived_skills = driver_archived_skills
    read_kb_or_archive_file = read_kb_or_archive_file
    run_skill_request = run_skill_request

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
        existing_skills: list[dict[str, Any]] = []
        for raw_sk in list(st.get("available_skills") or []):
            if not isinstance(raw_sk, Mapping):
                continue
            sk_d = dict(raw_sk)
            reg_sum = sk_d.get("regression_summary") if isinstance(sk_d.get("regression_summary"), Mapping) else None
            sk_d["regressed_tasks"] = list(reg_sum.get("failed_tasks") or []) if reg_sum is not None else []
            sk_d["mounted_in_sandbox"] = bool(
                sk_d.get("status") == "active"
                and not str(sk_d.get("skill_py_path") or "").startswith("archive:")
            )
            existing_skills.append(sk_d)
        st["available_skills"] = existing_skills
        archived_public = [{k: v for k, v in item.items() if not k.startswith("_")} for item in self._driver_archived_skills()]
        if archived_public:
            seen = {str(s.get("skill_py_path") or "") for s in existing_skills}
            st["available_skills"] = [*existing_skills, *(s for s in archived_public if s["skill_py_path"] not in seen)]
        spec_obj = getattr(self, "active_workspace_spec", None)
        if hasattr(spec_obj, "to_dict"):
            st["workspace"] = spec_obj.to_dict()
        st["scenarios"] = self.active_scenarios()
        st["m1_archive"] = self._m1_archive
        return st

    def reset_execution_task(self, body: Mapping[str, Any]) -> dict[str, Any]:
        task_id = str(body.get("task_id") or "pick_green_and_place_zone").strip()
        seed = int(body.get("seed", 0))

        def _fallback_reset() -> Mapping[str, Any]:
            with self._lock:
                return self.driver.reset_scenario({"preset": "sim_dual_cup" if "green" in task_id else "default"})

        return self.hitl.reset_task(task_id=task_id, seed=seed, fallback_reset_fn=_fallback_reset)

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
        mcp_state = read_mcp_json_resource(self, "/scene/state")
        runtime = driver.get_live_runtime()
        if observation_id != self.observation_id:
            return {"error": "Host changed while reading observation"}
        env_fn = getattr(driver, "get_environment_interference_state", None)
        return {
            "observation_id": observation_id,
            "scene_observation": {**obs.to_dict(), "raw_snapshot": obs.raw_snapshot},
            "mcp_telemetry": mcp_state,
            "environment_interference": env_fn() if callable(env_fn) else None,
            "live_runtime": runtime,
            "run_state": self._snapshot_run_state(),
            "evolution": self.get_agent_state(),
        }

    def _snapshot_run_state(self) -> dict[str, Any]:
        rs = dict(self._run_state)
        if rs["running"] and rs["started_at"] is not None:
            rs["elapsed_s"] = round(time.monotonic() - rs["started_at"], 1)
        rs.pop("started_at", None)
        return rs

    def _load_benchmark(self) -> dict[str, Any] | None:
        for rel in ("cafebench-v1/cafebench_results.json", "benchmark/benchmark_results.json", "benchmark_results.json"):
            data = read_optional_json(self.workspace_dir / rel)
            if data is not None:
                return data
        return None

    def get_policy(self, policy_id: str) -> dict[str, Any]:
        pol = self._policies[policy_id]
        return {**pol.to_meta(), "source": pol.source}

    get_state = build_host_state
    get_kb_state = build_enriched_kb_snapshot
    get_execution_state = build_execution_state
    start_execution_job = start_execution_job_helper
    run_single_scenario = run_single_scenario_helper
    get_audit_ledger_snapshot = get_audit_ledger_snapshot
    get_persisted_diagnostics = get_persisted_diagnostics
    switch_embodiment = switch_embodiment
    fetch_scene_reconstruction = fetch_scene_reconstruction
    fetch_scene_snapshot = fetch_scene_snapshot
    proxy_evidencescene = proxy_evidencescene
    select_scene_surface = select_scene_surface
    fetch_robot_urdf = fetch_robot_urdf
    fetch_robot_asset = fetch_robot_asset
    build_unified_spatial_state = build_unified_spatial_state
    compare_archived_policy = compare_archived_policy
    load_benchmarks_overview = load_benchmarks_overview
    load_receipt_replay = load_receipt_replay
    run_ui_shift = run_ui_shift_helper
    reconcile_ui_shift = reconcile_ui_shift_helper
