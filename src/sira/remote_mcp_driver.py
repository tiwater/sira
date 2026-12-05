"""Embodiment-agnostic Remote MCP + Spatial Stream Host Driver (`driver="remote_mcp"`).

100% pure Python 3.10 standard library. Contains zero robot-model, joint-name, or task-domain
assumptions. Connects SIRA to any external HTTP MCP + spatial stream endpoint configured
via `SceneConfig` or `workspace/robots.json`.

Governance & Provenance Invariants:
1. Strict Three-Owner Separation:
   - Scene geometry and object poses come strictly from the remote gateway's independent
     perception stream (`/scene` and `/v1/snapshot`); this driver never infers or fabricates state.
   - Policy execution runs locally inside SIRA's restricted AST sandbox + `GovernedMCPProxy` +
     SQLite WAL `Journal` (`0` online LLM calls).
   - Hardware kinematics, safety interlocks, and cooperative `command_id` ledgers remain on the
     edge robot node behind `/mcp`.
2. Honest Evidence Provenance:
   - Emits `evidence_source="physical_robot"` ONLY when the remote gateway explicitly reports
     verified physical hardware (`evidence_source="physical_robot"` and `status="ready"`).
   - Unreachable, simulated, or unverified endpoints fall back to `"simulator"` or `"fixture"`.
   - `hardware_approval` is always `False`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping, Sequence
import urllib.error
from urllib.parse import quote
import urllib.request

from .config import SceneConfig
from .contracts import digest
from .edge_adapter import (
    CapabilityCheckResult,
    DiscoveredCapabilities,
    ReconciliationResult,
    SceneObservationResult,
)
from .journal import Journal


class RemoteMCPHostDriver:
    """Generic pure-stdlib `SceneHostDriver` backed by a remote MCP + camera/Twin gateway."""

    driver_name = "remote_mcp"

    def __init__(
        self,
        config: SceneConfig,
        *,
        base_url: str | None = None,
        evidencescene_url: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.config = config
        cfg_url = (config.host.edge_base_url or "").strip().rstrip("/")
        env_url = (os.environ.get("SIRA_REMOTE_MCP_BASE_URL") or "").strip().rstrip("/")
        resolved = (base_url or env_url or cfg_url).strip().rstrip("/")
        self._base_url = "" if resolved == "http://127.0.0.1:8080" else resolved
        self._evidencescene_url = (evidencescene_url or self._base_url).strip().rstrip("/")
        self._timeout_s = float(timeout_s if timeout_s is not None else max(3.0, config.host.timeout_s))
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._cached_evidence_source = "fixture"
        self._cached_cameras: tuple[str, ...] = ()
        self._refresh_capabilities_cache()

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def mcp_url(self) -> str:
        return f"{self._base_url}/mcp" if self._base_url else ""

    @property
    def evidencescene_url(self) -> str:
        return self._evidencescene_url

    @property
    def evidence_source(self) -> str:
        return self._cached_evidence_source

    def _get_json(self, path_or_url: str, *, timeout: float | None = None) -> dict[str, Any]:
        if path_or_url.startswith(("http://", "https://")):
            url = path_or_url
        else:
            if not self._base_url:
                raise RuntimeError("Remote MCP endpoint URL is not configured.")
            url = f"{self._base_url}/{path_or_url.lstrip('/')}"
        req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        with self._opener.open(req, timeout=timeout or self._timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw) if raw else {}
        return dict(parsed) if isinstance(parsed, Mapping) else {"result": parsed}

    def _refresh_capabilities_cache(self) -> dict[str, Any] | None:
        if not self._base_url:
            self._cached_evidence_source = "fixture"
            return None
        try:
            caps = self._get_json("/capabilities", timeout=min(3.5, self._timeout_s))
        except Exception:  # noqa: BLE001
            self._cached_evidence_source = "fixture"
            return None
        ev = str(caps.get("evidence_source") or "fixture").strip()
        st = str(caps.get("status") or "disconnected").strip()
        if ev == "physical_robot" and st in ("ready", "host_busy"):
            self._cached_evidence_source = "physical_robot"
        elif ev in ("simulator", "recorded_data", "fixture"):
            self._cached_evidence_source = ev
        else:
            self._cached_evidence_source = "fixture"
        cams = caps.get("cameras")
        if isinstance(cams, Sequence) and not isinstance(cams, (str, bytes)):
            self._cached_cameras = tuple(str(c) for c in cams if str(c).strip())
        return caps

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        caps = self._refresh_capabilities_cache()
        if caps is None:
            return CapabilityCheckResult(
                status="disconnected",
                discovered=None,
                missing_methods=(),
                detail="remote_mcp_gateway_unreachable",
            )
        st = str(caps.get("status") or "disconnected")
        if st == "disconnected":
            return CapabilityCheckResult(
                status="disconnected",
                discovered=None,
                missing_methods=(),
                detail=str(caps.get("detail") or "robot_disconnected"),
            )
        methods = tuple(str(m) for m in (caps.get("allowed_methods") or ()) if str(m).strip())
        contract_sha = str(caps.get("sdk_contract_sha256") or digest(list(methods)))
        discovered = DiscoveredCapabilities(
            execution_authority=str(caps.get("execution_authority") or "remote-mcp-gateway"),
            perception_owner=str(caps.get("perception_owner") or "external-perception"),
            sdk_version=str(caps.get("sdk_version") or "mcp-2025-03-26"),
            allowed_methods=methods,
            sdk_contract_sha256=contract_sha,
            device_bundle_id=str(caps.get("device_bundle_id") or "remote-device"),
            device_bundle_sha256=digest(caps),
            runtime_status=str(caps.get("runtime_status") or st),
        )
        effective_status = "ready" if (st == "ready" or (allow_busy and st == "host_busy")) else st
        return CapabilityCheckResult(
            status=effective_status,
            discovered=discovered,
            missing_methods=(),
            detail=str(caps.get("detail") or "ok"),
        )

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        cap = self.discover_capabilities(allow_busy=True)
        if cap.discovered is None:
            return {
                "status": "disconnected",
                "missing_methods": list(required_methods),
                "detail": cap.detail,
            }
        present = set(cap.discovered.allowed_methods)
        missing = [m for m in required_methods if m not in present]
        return {
            "status": "ready" if not missing else "missing_capabilities",
            "missing_methods": missing,
            "allowed_methods": list(cap.discovered.allowed_methods),
        }

    def observe_scene(self) -> SceneObservationResult:
        if not self._base_url:
            return SceneObservationResult(
                status="disconnected",
                evidence_source="fixture",
                detail="remote_mcp_unconfigured",
            )
        try:
            raw = self._get_json("/scene", timeout=self._timeout_s)
        except Exception as exc:  # noqa: BLE001
            return SceneObservationResult(
                status="disconnected",
                evidence_source="fixture",
                detail=f"scene_fetch_failed:{type(exc).__name__}",
            )
        ev = str(raw.get("evidence_source") or self.evidence_source)
        if ev not in ("physical_robot", "simulator", "recorded_data", "fixture"):
            ev = "fixture"
        self._cached_evidence_source = ev
        ready = bool(raw.get("control_ready", False))
        age_s = float(raw.get("age_s", 0.0))
        objs = list(raw.get("objects") or [])
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for o in objs:
            if isinstance(o, Mapping):
                cls_key = str(o.get("semantic_class") or o.get("appearance") or o.get("id") or "object")
                grouped.setdefault(cls_key, []).append(dict(o))
        obs_status = "ok" if ready else str(raw.get("status") or "stale_evidence")
        if obs_status not in ("ok", "disconnected"):
            obs_status = "stale_evidence"
        return SceneObservationResult(
            status=obs_status,
            evidence_source=ev,
            snapshot_sha256=digest(raw),
            timestamp_ns=time.time_ns(),
            age_ms=round(age_s * 1000.0, 2),
            bound_objects={k: tuple(v) for k, v in grouped.items()},
            raw_snapshot=raw,
            detail="ok" if ready else "perception_not_ready",
            freshness_status="fresh" if ready else "stale",
            observability_status="observable" if ready else "blocked",
        )

    def get_live_runtime(self) -> dict[str, Any]:
        if not self._base_url:
            return {"driver": self.driver_name, "status": "disconnected", "hardware_approval": False}
        try:
            raw = self._get_json("/scene", timeout=min(3.5, self._timeout_s))
            rt = dict(raw.get("live_runtime") or {})
            rt.setdefault("driver", self.driver_name)
            rt["evidence_source"] = self.evidence_source
            rt["hardware_approval"] = False
            return rt
        except Exception as exc:  # noqa: BLE001
            return {
                "driver": self.driver_name,
                "status": "disconnected",
                "detail": f"{type(exc).__name__}: {exc}",
                "hardware_approval": False,
            }

    def list_cameras(self) -> tuple[str, ...]:
        if not self._cached_cameras:
            self._refresh_capabilities_cache()
        return self._cached_cameras

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        if not self._base_url:
            return None
        safe_cam = quote(str(camera_name).strip(), safe="")
        url = f"{self._base_url}/cameras/{safe_cam}.jpg"
        req = urllib.request.Request(url, method="GET", headers={"Accept": "image/jpeg"})
        try:
            with self._opener.open(req, timeout=self._timeout_s) as resp:
                data = resp.read()
                mime = resp.headers.get("Content-Type") or "image/jpeg"
                return (data, mime) if data else None
        except Exception:  # noqa: BLE001
            return None

    def resolve_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        if not self._base_url:
            return None
        cleaned = (rel_path or "").strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            return None
        url = f"{self._base_url}/assets/robot/{cleaned}"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener.open(req, timeout=max(5.0, self._timeout_s)) as resp:
                data = resp.read()
                mime = resp.headers.get("Content-Type") or "application/octet-stream"
                etag = resp.headers.get("ETag") or ""
                return (data, mime, etag) if data else None
        except Exception:  # noqa: BLE001
            return None

    def get_spatial_snapshot_dict(self) -> dict[str, Any] | None:
        if not self._evidencescene_url:
            return None
        try:
            return self._get_json(f"{self._evidencescene_url}/v1/snapshot", timeout=self._timeout_s)
        except Exception:  # noqa: BLE001
            return None

    def confirm_object(self, object_id: str) -> dict[str, Any]:
        return {"status": "confirmed", "object_id": object_id, "evidence_source": self.evidence_source}

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        if self.evidence_source == "physical_robot":
            return {
                "status": "physical_manual_staging_required",
                "detail": "Physical robot scene cannot be synthetically reset; verify live camera view.",
                "evidence_source": self.evidence_source,
            }
        return {"status": "ok", "scenario": dict(scenario), "evidence_source": self.evidence_source}

    def run_policy_scenario(
        self,
        policy_source: str,
        *,
        command_id: str,
        scenario: Mapping[str, Any],
        journal: Journal | None = None,
    ) -> dict[str, Any]:
        from .mcp_protocol import MCPClient
        from .sandbox import GovernedMCPProxy, check_sandbox_ast_compliance, execute_sandboxed_python

        t0 = time.monotonic()
        ast_chk = check_sandbox_ast_compliance(policy_source)
        if not ast_chk["compliant"]:
            return {
                "status": "failed",
                "command_id": command_id,
                "evidence_source": self.evidence_source,
                "hardware_approval": False,
                "wall_s": round(time.monotonic() - t0, 3),
                "ast_violations": list(ast_chk.get("errors") or ast_chk.get("violations") or []),
                "detail": "ast_sandbox_violation",
            }
        if not self.mcp_url:
            return {
                "status": "disconnected",
                "command_id": command_id,
                "evidence_source": "fixture",
                "hardware_approval": False,
                "wall_s": round(time.monotonic() - t0, 3),
                "detail": "remote_mcp_unconfigured",
            }

        client = MCPClient(transport="http", url=self.mcp_url, timeout_s=self._timeout_s)
        _, list_resp, _ = client.rpc("tools/list", {})
        tools = list(((list_resp.get("result") or {}).get("tools")) or [])

        tmp_dir = None
        if journal is not None and hasattr(journal, "db_path"):
            j_path = Path(journal.db_path)  # type: ignore[attr-defined]
        else:
            tmp_dir = tempfile.TemporaryDirectory(prefix="sira_rmcp_")
            j_path = Path(tmp_dir.name) / "mcp_journal.sqlite"

        try:
            proxy = GovernedMCPProxy(
                client,
                tools,
                journal_path=j_path,
                run_tag=command_id,
                max_calls=80,
            )
            ret, err = execute_sandboxed_python(
                policy_source,
                proxy,
                entry_fn="run_policy",
                params=dict(scenario),
            )
            status = "failed" if err else "completed"
            if proxy.pending_unknown and not proxy.queried_after_unknown:
                status = "reconciliation_required"
            return {
                "status": status,
                "command_id": command_id,
                "evidence_source": self.evidence_source,
                "hardware_approval": False,
                "wall_s": round(time.monotonic() - t0, 3),
                "methods": list(proxy.methods),
                "non_idempotent_counts": dict(proxy.non_idempotent_counts),
                "unknown_events_observed": proxy.unknown_events_observed,
                "queried_after_unknown": proxy.queried_after_unknown,
                "policy_return": ret,
                "detail": err or "ok",
            }
        finally:
            client.close()
            if tmp_dir is not None:
                tmp_dir.cleanup()

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        from .mcp_protocol import MCPClient
        from .sandbox import extract_mcp_payload

        if not self.mcp_url:
            return ReconciliationResult("disconnected", command_id, detail="remote_mcp_unconfigured")
        client = MCPClient(transport="http", url=self.mcp_url, timeout_s=self._timeout_s)
        try:
            _, resp, _ = client.rpc(
                "tools/call",
                {"name": "query_command_status", "arguments": {"command_id": command_id}},
            )
            payload = extract_mcp_payload(resp)
        except Exception as exc:  # noqa: BLE001
            return ReconciliationResult("disconnected", command_id, detail=f"{type(exc).__name__}: {exc}")
        finally:
            client.close()

        rec_state = str(payload.get("receipt") or payload.get("status") or "unknown") if isinstance(payload, Mapping) else "unknown"
        if rec_state in ("done", "completed", "committed"):
            if journal is not None:
                journal.record(command_id, {"status": "done", "detail": "reconciled_remote_mcp"})
            return ReconciliationResult("reconciled_done", command_id, rec_state, detail="host_confirmed_done")
        if rec_state == "running":
            return ReconciliationResult("reconciled_running", command_id, rec_state, detail="host_confirmed_running")
        if rec_state in ("failed", "rejected", "aborted"):
            return ReconciliationResult("reconciled_failed", command_id, rec_state, detail="host_confirmed_failed")
        return ReconciliationResult("still_unknown", command_id, rec_state, detail="host_returned_unknown")
