"""Unified, embodiment-agnostic SIRA Closed-Loop Agent & Governance Engine over MCP.

Pure Python stdlib (zero external dependencies). Connects to ANY robot embodiment exposing
a standard MCP JSON-RPC 2.0 backend (`tools/list`, `tools/call`, `resources/list`, `resources/read`):
  1. Dynamic MCP Discovery (zero hardcoded robot verbs or domain assumptions)
  2. Multi-Turn LLM Active Exploration (LLM writes & runs diagnostic Python probes live via MCP)
  3. Modular Policy Compilation (LLM synthesizes deterministic `run_policy(mcp, params)`)
  4. Transactional Governed Execution (AST Sandbox + SQLite Intent Journal for non-idempotent MCP tools)
  5. 4-Layer Attribution & Selective Subroutine Diff Repair
"""
from __future__ import annotations

import base64
from contextlib import ExitStack
import difflib
import json
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .attribution import classify_mcp_execution
from .contracts import digest
from .hitl import (
    CorrectionStore,
    DISPOSITION_CLARIFICATION_NEEDED,
    DISPOSITION_ROBOT_RECOVERY_DEFECT,
    DISPOSITION_SKILL_DEFECT,
)
from .knowledge_base import AuditTraceStore, ExecutableKnowledgeBase
from .model_profiles import ModelAvailability, ModelProfile, discover_profiles, load_profile, model_groups
from .llm import cancellable_call, make_live_llm_fn
from .mcp_protocol import MCPClient, MCP_PROTOCOL_VERSION, build_driver_mcp_server, format_mcp_tools_for_prompt
from .probing import analyze_policy_subroutines
from .self_audit import (
    build_causal_episode_digest,
    evaluate_behavioral_acceptance,
    evaluate_pareto_gate,
    extract_empirical_tool_ledger,
    percentile,
    profile_mcp_trace,
    summarize_physical_execution_events,
)
from .sandbox import (
    CancellationToken,
    ExecutionAbortedError,
    FORBIDDEN_CALLS as _FORBIDDEN_CALLS,
    GovernedMCPProxy,
    SAFE_BUILTINS as _SAFE_BUILTINS,
    check_mcp_policy_ast,
    execute_sandboxed_python as _execute_sandboxed_python,
    extract_mcp_payload as _extract_mcp_payload,
)

LLMCallable = Callable[[str], dict[str, Any]]


_PLAN_EFFECTS = (
    "For each stage, identify the effect required by the next stage and a discovered observation "
    "that can confirm it. Read fresh evidence after the action and branch on the observed result; "
    "a command acknowledgement alone does not establish a physical effect. "
    "Because the compiled skill will execute with zero LLM calls across unseen randomized workspace "
    "layouts, never hardcode exploration-seed coordinates, narrow search radii around initial poses, "
    "or fixed left/right destination sides; discover all target, tool, and destination poses and "
    "select reachable effectors dynamically on every run. "
    "When an action applies lateral contact force toward a movable receptacle or object on a low-friction "
    "surface, brace or hold it steady with an available effector (releasing gently afterward) so contact "
    "does not push it away. "
    "When a task involves multiple independent objects or strokes, attempt and complete all reachable "
    "targets within the episode step budget rather than aborting over a single uncertain item or "
    "wasting steps returning home between every step, and always reserve budget to return to home "
    "and finalize cleanly at the end."
)


def _verify_outcome(client, tool_names, task_id):
    unavailable = {"passed": False, "status": "unverified", "metrics": {}}
    if "verify_task" not in tool_names:
        return {**unavailable, "detail": "No verifier exposed"}
    try:
        _, response, _ = client.rpc("tools/call", {"name": "verify_task", "arguments": {"task_id": task_id}})
        if (response.get("result") or {}).get("isError"):
            raise ValueError("Host reported a verifier error")
        result = _extract_mcp_payload(response)
        if not isinstance(result, Mapping) or not isinstance(result.get("passed"), bool):
            raise ValueError("Verifier did not return a boolean passed field")
        return dict(result)
    except Exception as exc:
        return {**unavailable, "detail": str(exc)}


def _utc_hms() -> str:
    return time.strftime("%H:%M:%S", time.gmtime())


def _revision_baseline(iteration: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the evidence used to start a repair or refinement, even after a rerun."""
    execution = iteration["execution"]
    return {
        "iter_index": iteration["iter_index"],
        "source_sha256": iteration["source_sha256"],
        "attribution": dict(iteration.get("attribution") or {}),
        "task_passed": execution.get("task_passed"),
        "verify_result": dict(execution.get("verify_result") or {}),
        "wall_s": execution.get("wall_s"),
        "evidence_source": execution.get("evidence_source"),
        "call_count": len(execution.get("methods") or []),
        "bottleneck_tool": (execution.get("profile") or {}).get("bottleneck_tool"),
    }


def _compute_unified_diff(prev_source: str, new_source: str, prev_label: str, new_label: str) -> str:
    if not prev_source:
        return ""
    return "\n".join(
        difflib.unified_diff(
            prev_source.splitlines(),
            new_source.splitlines(),
            fromfile=prev_label,
            tofile=new_label,
            lineterm="",
            n=3,
        )
    )


DEFAULT_TASK_PROFILES: dict[str, dict[str, str]] = {
    "pick_and_place_zone": {
        "label": "Pick Red Object -> Place on Target Zone A",
        "instruction": (
            "Explore the robot workspace and object pose, grasp `red_cylinder`, lift it cleanly "
            "above the tabletop, transport it to `target_zone_a`, release the gripper, and retract "
            "safely so `verify_task` passes."
        ),
    },
    "pick_green_and_place_zone": {
        "label": "Pick Green Object -> Place on Target Zone A (Dual-Object)",
        "instruction": (
            "Observe the tabletop objects (`red_cylinder` and `green_cylinder`), grasp ONLY `green_cylinder`, "
            "lift it cleanly above the tabletop, transport it to `target_zone_a`, release the gripper, and "
            "retract safely so `verify_task` passes without placing `red_cylinder` on `target_zone_a`."
        ),
    },
    "lift_red_object": {
        "label": "Grasp & Lift Red Object (>= 10 cm)",
        "instruction": (
            "Explore robot end-effector reachability and gripper closure around `red_cylinder`, then grasp and "
            "lift `red_cylinder` at least 10 cm above the tabletop without hitting "
            "workspace or joint limit refusals."
        ),
    },
    "place_and_activate_station": {
        "label": "Place on Station Pad + Non-Idempotent Activation (Reconcile)",
        "instruction": (
            "Pick `red_cylinder`, place it onto `station_pad` within 25 mm, release the gripper, "
            "and invoke the non-idempotent `activate_workstation` tool ONCE with a stable `command_id`. "
            "If `activate_workstation` returns receipt `unknown`, reconcile via `query_command_status` "
            "instead of re-triggering."
        ),
    },
}


class SiraAgentEngine:
    """Unified MCP-native closed-loop Explore -> Compile -> Governed Exec -> Iterate engine."""

    def __init__(
        self,
        workspace_dir: Path,
        resolve_mcp_client: Callable[[], tuple[MCPClient, str]],
        *,
        llm_fn: LLMCallable | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._resolve_mcp_client = resolve_mcp_client
        self._model_profile = load_profile(self.workspace_dir)
        self._preferred_profile = self._model_profile
        self._availability = ModelAvailability(self.workspace_dir)
        self._catalog_lock = threading.Lock()
        self._catalog_time = 0.0
        self._providers = []
        self._llm_fn = llm_fn
        self._on_wire = on_wire
        self._state_lock = threading.RLock()
        self._stream_cond = threading.Condition()
        self._stream_seq: int = 0
        self._live_steps: list[dict[str, Any]] = []
        self._exec_lock = threading.RLock()
        self.traces = AuditTraceStore(self.workspace_dir)
        self.kb = ExecutableKnowledgeBase(self.workspace_dir)
        self.corrections = CorrectionStore(self.workspace_dir)
        self._journal_path = self.traces.runtime_dir / "agent_journal.sqlite"

        self._phase: str = "idle"
        self._busy: bool = False
        self._compiling_offline = False
        self._busy_detail: str = ""
        self._cancel_token: CancellationToken | None = None
        self._task_id: str = "pick_and_place_zone"
        self._task_instruction: str = DEFAULT_TASK_PROFILES["pick_and_place_zone"]["instruction"]
        self._explore_rounds: int = 2
        self._seed: int = 0

        self._mcp_endpoint: str = ""
        self._server_info: dict[str, Any] | None = None
        self._mcp_tools_sha256: str = ""
        self._discovered_tools: list[dict[str, Any]] = []
        self._discovered_resources: list[dict[str, Any]] = []
        self._active_probe: tuple[int, GovernedMCPProxy] | None = None
        self._active_mcp_run: dict[str, Any] | None = None
        self._exploration_findings: list[dict[str, Any]] = []
        self._seed_observation_survey: list[dict[str, Any]] = []
        self._empirical_probe_traces: list[list[dict[str, Any]]] = []
        self._iterations: list[dict[str, Any]] = []
        self._active_iter_idx: int = -1
        self._llm_calls: list[dict[str, Any]] = []
        self._pending_llm_call: dict[str, Any] | None = None
        self._pending_llm_started_mono: float | None = None
        self._executed_runs: list[dict[str, Any]] = []
        self._event_log: list[dict[str, str]] = []
        self._last_verify: dict[str, Any] | None = None
        self._last_skill_replay: dict[str, Any] | None = None
        self._last_skill_replay_error: dict[str, str] | None = None
        self._last_multiseed: dict[str, Any] | None = None
        self._last_hitl_compile_report: dict[str, Any] | None = None

        self._log("INIT", f"SIRA MCP Agent Engine + Git Knowledge Base ready (branch={self.kb.current_branch()}).")

    def _emit_wire(self, entry: dict[str, Any]) -> None:
        self.traces.append_mcp_wire(entry)
        if self._on_wire is not None:
            self._on_wire(entry)

    def _active_embodiment_id(self) -> str:
        info = self._server_info or {}
        return str(info.get("execution_authority") or info.get("name") or "unknown-embodiment")

    def _active_evidence_source(self) -> str:
        info = self._server_info or {}
        return str(info.get("evidence_source") or "simulator")

    def _active_urdf_sha(self) -> str:
        info = self._server_info or {}
        return str(info.get("urdf_sha256") or "")

    @property
    def busy(self) -> bool:
        with self._state_lock:
            return self._busy

    @property
    def using_execution_host(self) -> bool:
        with self._state_lock:
            return self._busy and not self._compiling_offline

    def abort(self, reason: str = "Aborted by operator") -> dict[str, Any]:
        """Cooperatively cancel any running exploration, LLM call, policy execution, or closed loop."""
        with self._state_lock:
            tok = self._cancel_token
            was_busy = self._busy
            if tok is not None:
                tok.cancel(reason)
            if was_busy:
                self._busy_detail = f"Aborting: {reason}..."
                self._log("ABORT", f"Operator abort requested: {reason}")
        return {"aborted": True, "was_busy": was_busy, "reason": reason}

    def _notify_stream(self) -> None:
        with self._stream_cond:
            self._stream_seq += 1
            self._stream_cond.notify_all()

    @property
    def stream_seq(self) -> int:
        with self._stream_cond:
            return self._stream_seq

    def wait_for_stream_seq(self, after_seq: int, timeout_s: float = 10.0) -> int:
        with self._stream_cond:
            if self._stream_seq <= after_seq:
                self._stream_cond.wait(timeout=max(0.05, float(timeout_s)))
            return self._stream_seq

    def _clear_live_steps(self) -> None:
        with self._state_lock:
            self._live_steps = []
        self._notify_stream()

    def _start_live_step(
        self,
        *,
        phase: str,
        kind: str,
        title: str,
        detail: str = "",
        badge: str = "",
    ) -> int:
        with self._state_lock:
            seq = (self._live_steps[-1]["seq"] + 1) if self._live_steps else 1
            entry: dict[str, Any] = {
                "seq": seq,
                "phase": phase,
                "kind": kind,
                "badge": badge or kind.upper(),
                "status": "running",
                "title": title,
                "detail": detail,
                "started_utc": _utc_hms(),
                "_started_mono": time.monotonic(),
                "duration_ms": None,
            }
            self._live_steps.append(entry)
            if len(self._live_steps) > 160:
                self._live_steps = self._live_steps[-160:]
        self._notify_stream()
        return seq

    def _update_live_step(self, seq: int, *, detail: str | None = None, title: str | None = None) -> None:
        changed = False
        with self._state_lock:
            for item in reversed(self._live_steps):
                if item["seq"] == seq:
                    if detail is not None and item.get("detail") != detail:
                        item["detail"] = detail
                        changed = True
                    if title is not None and item.get("title") != title:
                        item["title"] = title
                        changed = True
                    break
        if changed:
            self._notify_stream()

    def _finish_live_step(
        self,
        seq: int,
        *,
        status: str = "done",
        detail: str | None = None,
        duration_ms: float | None = None,
    ) -> None:
        with self._state_lock:
            for item in reversed(self._live_steps):
                if item["seq"] == seq:
                    item["status"] = status
                    if detail is not None:
                        item["detail"] = detail
                    if duration_ms is not None:
                        item["duration_ms"] = round(float(duration_ms), 1)
                    elif isinstance(item.get("_started_mono"), (int, float)):
                        item["duration_ms"] = round(max(0.0, (time.monotonic() - float(item["_started_mono"])) * 1000.0), 1)
                    break
        self._notify_stream()

    def _snapshot_live_steps(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        out: list[dict[str, Any]] = []
        for item in self._live_steps[-120:]:
            row = {k: v for k, v in item.items() if not k.startswith("_")}
            if row.get("status") == "running" and isinstance(item.get("_started_mono"), (int, float)):
                row["elapsed_ms"] = round(max(0.0, (now - float(item["_started_mono"])) * 1000.0), 1)
            out.append(row)
        return out

    def _log(self, tag: str, message: str) -> None:
        self._event_log.append({"t": _utc_hms(), "tag": tag, "msg": message})
        if len(self._event_log) > 150:
            self._event_log = self._event_log[-150:]
        self._notify_stream()

    def model_settings(self, refresh=False):
        with self._catalog_lock:
            if refresh or not self._providers or time.monotonic() - self._catalog_time > 120:
                self._providers = discover_profiles()
                self._catalog_time = time.monotonic()
            providers = self._providers
        overrides = self._availability.overrides()
        catalog = []
        for agent in providers:
            models = model_groups(agent)
            for model in models:
                model["enabled"] = overrides.get(model["key"], model["recommended"])
            catalog.append({key: agent[key] for key in ("provider", "label", "status")} | {"models": models})
        return {"providers": catalog, "preferred": self._preferred_profile.id}

    def set_model_availability(self, key, enabled):
        if type(enabled) is not bool:
            raise ValueError("Model availability must be true or false.")
        if not any(model["key"] == key for agent in self.model_settings()["providers"] for model in agent["models"]):
            raise ValueError("Unknown model.")
        with self._state_lock:
            self._availability.set(key, enabled)
        return {"key": key, "enabled": enabled}

    def _resolve_run_model(self, requested):
        if self._llm_fn is not None and not requested:
            return self._model_profile
        choices = [p for agent in self.model_settings()["providers"] for m in agent["models"] if m["enabled"]
                   for p in m["profiles"]]
        profile_id = requested or self._preferred_profile.id
        choice = next((p for p in choices if p["id"] == profile_id), None)
        if choice is None and not requested:
            choice = next((p for p in choices if p["reasoning_effort"] == "medium"), next(iter(choices), None))
        if choice is None:
            raise ValueError("Choose an enabled training model.")
        return ModelProfile(choice["provider"], choice["model"], choice["reasoning_effort"])

    def _get_llm(
        self,
        *,
        images: Sequence[Path] = (),
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> LLMCallable:
        if self._llm_fn is not None:
            return self._llm_fn
        return make_live_llm_fn(
            provider=self._model_profile.provider,
            model=self._model_profile.model,
            reasoning_effort=self._model_profile.reasoning_effort,
            timeout_s=720.0,
            max_retries=1,
            images=images,
            on_progress=on_progress,
        )

    def _make_step_listener(self, stage_label: str) -> Callable[[str, Mapping[str, Any]], None]:
        active_step_seqs: dict[Any, int] = {}

        def _fmt_args(args: Mapping[str, Any] | None) -> str:
            if not args:
                return ""
            parts: list[str] = []
            for k, v in args.items():
                if k in ("command_id", "assessment_id") or v is None:
                    continue
                if isinstance(v, float):
                    parts.append(f"{k}={v:.3f}")
                elif isinstance(v, (int, bool)):
                    parts.append(f"{k}={v}")
                elif isinstance(v, str) and len(v) <= 28:
                    parts.append(f'{k}="{v}"')
                elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v):
                    parts.append(f"{k}=[" + ", ".join(f"{float(x):.3f}" for x in v) + "]")
                if len(parts) >= 4:
                    break
            return ", ".join(parts)

        def _fmt_outcome(entry: Mapping[str, Any]) -> str:
            st = str(entry.get("state") or "done")
            hr = entry.get("host_result") if isinstance(entry.get("host_result"), Mapping) else None
            if hr is None and isinstance(entry.get("result_preview"), str):
                try:
                    parsed = json.loads(entry["result_preview"])
                    if isinstance(parsed, Mapping):
                        hr = parsed
                except ValueError:
                    hr = None
            if isinstance(hr, Mapping):
                ee = hr.get("ee_pos_m")
                if entry.get("action") == "get_robot_state" and isinstance(ee, Sequence) and len(ee) == 3:
                    try:
                        return f"ee=({float(ee[0]):.3f}, {float(ee[1]):.3f}, {float(ee[2]):.3f}) m"
                    except (TypeError, ValueError):
                        pass
                objs = hr.get("objects")
                if entry.get("action") == "get_scene_objects" and isinstance(objs, Sequence) and not isinstance(objs, (str, bytes)):
                    return f"{len(objs)} object{'s' if len(objs) != 1 else ''} reported"
                if entry.get("action") == "move_ee" and hr.get("ok") is True:
                    err_mm = hr.get("tracking_error_mm")
                    return f"acknowledged · tracking error {err_mm} mm" if isinstance(err_mm, (int, float)) else "move acknowledged"
                if entry.get("action") == "verify_task" and isinstance(hr.get("passed"), bool):
                    det = str(hr.get("detail") or "").strip()
                    return ("PASS" if hr["passed"] else "FAIL") + (f" · {det[:90]}" if det else "")
                if hr.get("reason"):
                    return f"{st} · {str(hr['reason'])[:90]}"
            telem_err = ((entry.get("telemetry") or {}).get("err")) if isinstance(entry.get("telemetry"), Mapping) else None
            if telem_err:
                return f"{st} · {str(telem_err)[:90]}"
            return st

        def _on_step(event_kind: str, step_entry: Mapping[str, Any]) -> None:
            step_num = step_entry.get("step", "?")
            act = str(step_entry.get("action") or "tool")
            args = step_entry.get("arguments") if isinstance(step_entry.get("arguments"), Mapping) else None
            arg_str = _fmt_args(args)
            non_idem = bool(step_entry.get("non_idempotent"))
            badge = "WAL" if non_idem else "MCP"
            phase_name = "explore" if stage_label.lower().startswith("explore") else "execute"
            if event_kind == "started":
                with self._state_lock:
                    if self._busy:
                        self._busy_detail = f"{stage_label} · Step #{step_num} `{act}` in flight..."
                seq = self._start_live_step(
                    phase=phase_name,
                    kind="mcp_tool",
                    badge=badge,
                    title=f"{stage_label} · #{step_num} {act}({arg_str})",
                    detail="SQLite WAL intent claimed · awaiting host completion…" if non_idem else "Awaiting host reply…",
                )
                active_step_seqs[step_num] = seq
            elif event_kind == "completed":
                st = str(step_entry.get("state") or "done")
                ms = step_entry.get("latency_ms")
                ms_txt = f" ({float(ms):.0f} ms)" if isinstance(ms, (int, float)) else ""
                with self._state_lock:
                    if self._busy:
                        self._busy_detail = f"{stage_label} · Step #{step_num} `{act}` -> {st}{ms_txt}"
                seq = active_step_seqs.pop(step_num, None)
                warn = any(tok in st.lower() for tok in ("refus", "unknown", "timeout", "block", "unsatisfied", "error", "fail"))
                if seq is not None:
                    self._finish_live_step(
                        seq,
                        status="warning" if warn else "done",
                        detail=_fmt_outcome(step_entry),
                        duration_ms=float(ms) if isinstance(ms, (int, float)) else None,
                    )
            elif event_kind == "failed":
                with self._state_lock:
                    if self._busy:
                        self._busy_detail = f"{stage_label} · Step #{step_num} `{act}` outcome unconfirmed"
                seq = active_step_seqs.pop(step_num, None)
                if seq is not None:
                    self._finish_live_step(seq, status="failed", detail="Call attempted · host outcome unconfirmed")

        return _on_step

    def _begin_mcp_run(
        self,
        *,
        kind: str,
        label: str,
        proxy: GovernedMCPProxy,
        iter_index: int | None = None,
        round_idx: int | None = None,
        seed: int | None = None,
    ) -> None:
        with self._state_lock:
            self._active_mcp_run = {
                "kind": kind,
                "label": label,
                "proxy": proxy,
                "iter_index": iter_index,
                "round": round_idx,
                "seed": seed,
                "started_utc": _utc_hms(),
                "started_mono": time.monotonic(),
            }

    def _end_mcp_run(self) -> None:
        with self._state_lock:
            self._active_mcp_run = None

    def _capture_mcp_camera_views(
        self,
        client: MCPClient,
        resources: Sequence[Mapping[str, Any]],
        tag: str,
        *,
        max_views: int = 1,
    ) -> list[Path]:
        """Read standard `trax://cameras/*` MCP image resources during offline exploration/synthesis."""
        if self._llm_fn is not None or self._model_profile.provider != "codex_cli":
            return []
        cam_res = [
            r
            for r in resources
            if str(r.get("uri") or "").startswith("trax://cameras/")
            and str(r.get("mimeType") or "").startswith("image/")
        ]
        if not cam_res:
            return []
        views_dir = self.traces.traces_dir / "views"
        views_dir.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        for idx, res in enumerate(cam_res[:max_views]):
            uri = str(res["uri"])
            try:
                _, resp, _ = client.rpc("resources/read", {"uri": uri})
                contents = ((resp.get("result") or {}).get("contents")) or []
                if not contents or not isinstance(contents[0], Mapping) or "blob" not in contents[0]:
                    continue
                raw = base64.b64decode(str(contents[0]["blob"]))
                ext = ".png" if "png" in str(contents[0].get("mimeType") or "") else ".jpg"
                safe_cam = re.sub(r"[^A-Za-z0-9_-]", "_", uri.rsplit("/", 1)[-1])
                dst = views_dir / f"{tag}_{idx}_{safe_cam}{ext}"
                dst.write_bytes(raw)
                out.append(dst)
            except Exception:
                continue
        return out

    def answer_question(self, prompt: str) -> str:
        """Generate a text reply; chat has no MCP tools or host actuation path."""
        result = self._get_llm()(prompt)
        return str(result.get("raw_output") or result.get("source") or "")

    def _discover_mcp_sync(self, target: tuple[MCPClient, str] | None = None) -> tuple[MCPClient, str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        t0 = time.monotonic()
        client, endpoint_label = target or self._resolve_mcp_client()
        track_step = self._busy
        step_seq = (
            self._start_live_step(
                phase="discover",
                kind="mcp_discover",
                badge="MCP",
                title="Discover host MCP tools & resources",
                detail=endpoint_label,
            )
            if track_step
            else None
        )
        try:
            init_req, init_resp, init_ms = client.rpc(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "trax-agent-engine", "version": "0.2.0"},
                },
            )
            tools_req, tools_resp, tools_ms = client.rpc("tools/list", {})
            res_req, res_resp, res_ms = client.rpc("resources/list", {})
            for m, rq, rs, ms in (
                ("initialize", init_req, init_resp, init_ms),
                ("tools/list", tools_req, tools_resp, tools_ms),
                ("resources/list", res_req, res_resp, res_ms),
            ):
                self._emit_wire({"t": _utc_hms(), "method": m, "latency_ms": ms, "ok": "error" not in rs, "request": rq, "response": rs})

            if "error" in init_resp:
                raise RuntimeError(f"MCP initialize failed: {init_resp['error']}")
            if "error" in tools_resp:
                raise RuntimeError(f"MCP tools/list failed: {tools_resp['error']}")

            info = (init_resp.get("result") or {}).get("serverInfo") or {}
            tools = list((tools_resp.get("result") or {}).get("tools") or [])
            resources = list((res_resp.get("result") or {}).get("resources") or [])
            tools_sha = digest(
                [{"name": t.get("name"), "schema": t.get("inputSchema"), "ann": t.get("annotations")} for t in tools]
            )

            with self._state_lock:
                self._mcp_endpoint = endpoint_label
                self._server_info = info
                self._mcp_tools_sha256 = tools_sha
                self._discovered_tools = tools
                self._discovered_resources = resources
            if step_seq is not None:
                self._finish_live_step(
                    step_seq,
                    status="done",
                    detail=f"{len(tools)} tools · {len(resources)} resources · {info.get('name', endpoint_label)}",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
            return client, endpoint_label, info, tools, resources
        except Exception as exc:
            if step_seq is not None:
                self._finish_live_step(step_seq, status="failed", detail=str(exc))
            raise

    @staticmethod
    def _read_initial_observation(client: MCPClient, tools: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        legacy = ("get_robot_state", "get_scene_objects", "observe_scene")
        by_name = {t["name"]: t for t in tools}
        obs: dict[str, Any] = {}
        for fn in dict.fromkeys((*legacy, *by_name)):
            if fn not in by_name:
                continue
            tool = by_name[fn]
            ann = tool.get("annotations") or {}
            if ann.get("readOnlyHint", fn in legacy) is not True or ann.get("destructiveHint"):
                continue
            if fn not in legacy and ann.get("traxInitialObservation") is not True:
                continue
            if (tool.get("inputSchema") or {}).get("required"):
                continue
            try:
                _, resp, _ = client.rpc("tools/call", {"name": fn, "arguments": {}})
                if (resp.get("result") or {}).get("isError"):
                    raise ValueError("Host reported an observation error")
                obs[fn] = _extract_mcp_payload(resp)
            except Exception as exc:
                obs[fn] = {"status": "unavailable", "detail": str(exc)}
        return obs

    def _reset_backend_if_supported(self, client: MCPClient, tools: Sequence[Mapping[str, Any]], task_id: str, seed: int) -> dict[str, Any]:
        if self._cancel_token:
            self._cancel_token.raise_if_cancelled()
        names = {str(t.get("name")) for t in tools}
        if "reset_task" in names:
            _, resp, _ = client.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": task_id, "seed": seed}})
            try:
                payload = _extract_mcp_payload(resp)
                if isinstance(payload, Mapping) and isinstance(payload.get("policy_params"), Mapping):
                    return dict(payload["policy_params"])
            except Exception:  # noqa: BLE001
                pass
        elif "reset_scenario" in names:
            client.rpc("tools/call", {"name": "reset_scenario", "arguments": {"preset": "default"}})
        return {}

    def _invoke_llm_tracked(
        self,
        *,
        origin: str,
        prompt: str,
        iter_index: int | None,
        images: Sequence[Path] = (),
    ) -> tuple[dict[str, Any], str]:
        with self._state_lock:
            started = _utc_hms()
            cid = len(self._llm_calls) + 1
            self._pending_llm_started_mono = time.monotonic()
            self._pending_llm_call = {
                "call_id": cid,
                "iter_index": iter_index,
                "origin": origin,
                "provider": self._model_profile.provider if self._llm_fn is None else "custom_llm",
                "model": self._model_profile.model,
                "reasoning_effort": self._model_profile.reasoning_effort,
                "status": "running",
                "stream_status": "connecting",
                "started_utc": started,
                "prompt": prompt,
                "prompt_chars": len(prompt),
                "images": [str(p) for p in images],
                "raw_response": None,
                "response_chars": 0,
                "reasoning_preview": "",
                "draft_preview": "",
            }
            self._log("LLM", f"Call #{cid} ({origin}, prompt={len(prompt)} chars, images={len(images)}) dispatched to LLM...")

        human_llm_title = (
            f"Draft diagnostic probe ({origin.replace('explore_probe_', '').upper()})"
            if origin.startswith("explore_probe_")
            else "Compile Python policy from exploration findings"
            if origin == "llm_compile"
            else "Repair Python policy from failure attribution"
            if origin == "llm_repair"
            else "Fix AST sandbox preflight violation"
            if "ast_fix" in origin
            else "Optimize policy latency (Pareto refinement)"
            if origin == "speed_optimize"
            else f"Model call ({origin})"
        )
        llm_step_seq = self._start_live_step(
            phase="explore" if origin.startswith("explore") else "synthesize",
            kind="llm_call",
            badge="LLM",
            title=human_llm_title,
            detail=f"{self._model_profile.model} · prompt {len(prompt)} chars" + (f" + {len(images)} camera view(s)" if images else ""),
        )

        def _on_llm_progress(prog: dict[str, Any]) -> None:
            step_detail: str | None = None
            with self._state_lock:
                if self._pending_llm_call is None or self._pending_llm_call.get("call_id") != cid:
                    return
                for key in ("stream_status", "reasoning_preview", "draft_preview", "response_chars", "retry_attempt"):
                    if key in prog:
                        self._pending_llm_call[key] = prog[key]
                r_prev = str(self._pending_llm_call.get("reasoning_preview") or "").strip()
                d_prev = str(self._pending_llm_call.get("draft_preview") or "").strip()
                chars = int(self._pending_llm_call.get("response_chars") or 0)
                if d_prev:
                    line_cnt = len(d_prev.splitlines())
                    step_detail = f"Writing Python draft ({line_cnt} lines · {chars} chars)…"
                elif r_prev:
                    last_line = [ln.strip() for ln in r_prev.splitlines() if ln.strip()][-1]
                    step_detail = f"Reasoning: {last_line[:120]}"
            if step_detail:
                self._update_live_step(llm_step_seq, detail=step_detail)
            else:
                self._notify_stream()

        try:
            res = cancellable_call(self._get_llm(images=images, on_progress=_on_llm_progress), prompt, self._cancel_token)
        except Exception as exc:
            self._finish_live_step(llm_step_seq, status="failed", detail=str(exc)[:140])
            raise
        finally:
            with self._state_lock:
                self._pending_llm_call = None
                self._pending_llm_started_mono = None
            self._notify_stream()

        source = str(res.get("source") or "").strip()
        raw_resp = str(res.get("raw_output") if res.get("raw_output") is not None else source)
        self._finish_live_step(
            llm_step_seq,
            status="done",
            detail=f"Returned {len(source.splitlines())} Python lines ({len(raw_resp)} chars)",
            duration_ms=float(res.get("wall_s") or 0.0) * 1000.0 if res.get("wall_s") else None,
        )
        with self._state_lock:
            rec = {
                "call_id": len(self._llm_calls) + 1,
                "iter_index": iter_index,
                "origin": origin,
                "provider": self._model_profile.provider if self._llm_fn is None else "custom_llm",
                "model": str(res.get("model", self._model_profile.model)),
                "reasoning_effort": str(res.get("reasoning_effort", self._model_profile.reasoning_effort)),
                "status": "completed",
                "started_utc": started,
                "completed_utc": _utc_hms(),
                "wall_s": res.get("wall_s", 0.0),
                "prompt": prompt,
                "prompt_chars": len(prompt),
                "raw_response": raw_resp,
                "response_chars": len(raw_resp),
                "extracted_source": source,
                "extracted_sha256": digest(source),
            }
            self._llm_calls.append(rec)
            self.traces.append_llm_call(rec)
            self._log("LLM", f"Call #{rec['call_id']} ({origin}) returned {rec['response_chars']} chars in {rec['wall_s']}s.")
        return rec, source

    def _build_explore_prompt(
        self,
        *,
        round_idx: int,
        total_rounds: int,
        tools: Sequence[Mapping[str, Any]],
        obs: Mapping[str, Any],
        prior_findings: Sequence[Mapping[str, Any]],
    ) -> str:
        tool_doc = format_mcp_tools_for_prompt(tools)
        kb_block = self.kb.render_prompt_knowledge_block(
            embodiment_id=self._active_embodiment_id(),
            mcp_tools_sha256=self._mcp_tools_sha256,
            evidence_source=self._active_evidence_source(),
        )
        prior_txt = json.dumps(list(prior_findings), indent=2, ensure_ascii=False) if prior_findings else "(none yet)"
        survey_block = ""
        if len(self._seed_observation_survey) > 1:
            survey_block = (
                "CROSS-SEED INITIAL OBSERVATION SURVEY (note layout/instance diversity across seeds — never hardcode a single seed):\n"
                + json.dumps(self._seed_observation_survey, indent=2, ensure_ascii=False)
            )
        focus = (
            "CALIBRATION FOCUS (Round 1 — Multi-View Perception, 3D Affordances & Active Re-Observation): "
            "Identify the earliest uncertain prerequisite of the requested task across available cameras/sensors. "
            "Survey workspace targets, tools, and receptacles/zones, verify candidate detection queries do not falsely "
            "overlap receptacles/fixtures (`prior_consistency != 'conflict'`), and when 3D stereo, region, or structural "
            "affordance tools abstain (`valid == False` or `decision == 'unknown'`) with a `reobservation_hint`, actively "
            "move the recommended wrist/mobile camera to `recommended_viewpoint_xyz_m` and re-query to measure true 3D "
            "surface/rim elevation and grasp affordances rather than assuming tall structures lie at support height."
            if round_idx == 1 else
            "CALIBRATION FOCUS (Round 2 — Closed-Loop Actuation & Empirical Step-Budget Calibration): "
            "Execute one minimal, reversible closed-loop physical interaction + safe retract/`go_home` using prior findings "
            "so SIRA empirically measures real `physical_steps` (`step_id` / `remaining_steps` delta) per tool, exact return "
            "dictionary keys, and post-action physical state changes (`finger_width_m` / pose delta vs command acknowledgement)."
        )
        return "\n".join(
            [
                f"You are SIRA's Active Physical Exploration Agent (Exploration Round {round_idx}/{total_rounds}).",
                "Your goal is to write a short, concrete diagnostic Python function `def run_probe(mcp):` that actively",
                "interacts with the robot through its dynamically discovered MCP tools to gather real physical measurements",
                "from the host. Distinguish measured effects, command acknowledgements and unknown outcomes.",
                "",
                tool_doc,
                "",
                *([f"GOVERNED KNOWLEDGE BASE (Runtime FACTS + FORBIDDEN + Contract-Valid Skills):\n{kb_block}", ""] if kb_block else []),
                f"TARGET TASK ({self._task_id}):\n{self._task_instruction}",
                "",
                *([survey_block, ""] if survey_block else []),
                f"LIVE OBSERVATION BEFORE ROUND {round_idx}:\n{json.dumps(obs, indent=2, ensure_ascii=False)}",
                "",
                f"PRIOR EXPLORATION FINDINGS:\n{prior_txt}",
                "",
                focus,
                "",
                "STRICT AST SANDBOX RULES:",
                "- Define `def run_probe(mcp):` returning a dict summarizing what you measured.",
                "- Call ONLY tools listed in `tools/list` above via `mcp.<tool_name>(...)` and read ONLY keys declared in each tool's `returns={...}` (`outputSchema`).",
                "- NO imports, NO class definitions, NO leading-underscore names/attributes, NO lambda, NO exec/eval/open.",
                "- Return ONLY the Python code inside a ```python block.",
            ]
        )

    def _run_explore_sync(
        self,
        *,
        rounds: int,
        task_id: str,
        seed: int,
        seeds: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        def clear_live_probe() -> None:
            with self._state_lock:
                self._active_probe = None
                self._active_mcp_run = None

        with self._exec_lock, ExitStack() as cleanup:
            cleanup.callback(clear_live_probe)
            client, ep_label, info, tools, resources = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            self._log(
                "MCP",
                f"Discovered {len(tools)} MCP tools & {len(resources)} resources on {info.get('name', ep_label)} ({ep_label}).",
            )
            emb_id = self._active_embodiment_id()
            if self.kb.current_branch() == "main":
                br = self.kb.begin_session_branch(emb_id, task_id)
                self._log("GIT", f"Created isolated knowledge branch `{br}` off `main`.")
            seed_seq = [int(s) for s in seeds] if seeds else [int(seed)]
            findings: list[dict[str, Any]] = []
            probe_traces: list[list[dict[str, Any]]] = []
            total_r = max(1, min(3, rounds))

            survey_rows: list[dict[str, Any]] = []
            if len(seed_seq) > 1 and "reset_task" in tool_names:
                for sv_seed in seed_seq[:3]:
                    self._reset_backend_if_supported(client, tools, task_id, sv_seed)
                    sv_obs = self._read_initial_observation(client, tools)
                    survey_rows.append({"seed": sv_seed, "initial_observation": sv_obs})
                self._reset_backend_if_supported(client, tools, task_id, seed_seq[0])
            with self._state_lock:
                self._seed_observation_survey = survey_rows
                self._empirical_probe_traces = []

            for r in range(1, total_r + 1):
                cur_seed = seed_seq[(r - 1) % len(seed_seq)]
                self._reset_backend_if_supported(client, tools, task_id, cur_seed)
                with self._state_lock:
                    self._phase = "exploring"
                    self._busy_detail = f"Stage 1 Explore Round {r}/{rounds} (seed={cur_seed}): LLM writing diagnostic MCP probe..."
                obs_seq = self._start_live_step(
                    phase="explore",
                    kind="observation",
                    badge="OBS",
                    title=f"Explore R{r}/{total_r} · Read initial robot & scene state",
                    detail=f"seed={cur_seed}",
                )
                obs = self._read_initial_observation(client, tools)
                views = self._capture_mcp_camera_views(client, resources, f"explore_r{r}")
                self._finish_live_step(
                    obs_seq,
                    status="done",
                    detail=f"Read {', '.join(obs.keys()) or 'host state'}" + (f" + {len(views)} camera frame" if views else ""),
                )
                prompt = self._build_explore_prompt(
                    round_idx=r,
                    total_rounds=rounds,
                    tools=tools,
                    obs=obs,
                    prior_findings=findings,
                )
                llm_rec, probe_src = self._invoke_llm_tracked(
                    origin=f"explore_probe_r{r}",
                    prompt=prompt,
                    iter_index=None,
                    images=views,
                )
                ast_seq = self._start_live_step(
                    phase="explore",
                    kind="ast_check",
                    badge="AST",
                    title=f"Explore R{r}/{total_r} · AST sandbox preflight check",
                )
                ast_res = check_mcp_policy_ast(probe_src, allowed_tools=tool_names, entry_fn="run_probe", tools=tools)
                if not ast_res["compliant"]:
                    probe_fix_prompt = "\n".join(
                        [
                            "Your diagnostic probe failed SIRA's AST / MCP schema preflight check.",
                            f"VIOLATIONS:\n{json.dumps(ast_res['violations'], indent=2)}",
                            "",
                            format_mcp_tools_for_prompt(tools),
                            "",
                            "Fix ONLY the violations above while preserving diagnostic intent. Return ONLY Python code defining `def run_probe(mcp):`.",
                            "```python",
                            probe_src,
                            "```",
                        ]
                    )
                    llm_rec, probe_src = self._invoke_llm_tracked(
                        origin=f"explore_probe_r{r}_ast_fix",
                        prompt=probe_fix_prompt,
                        iter_index=None,
                    )
                    ast_res = check_mcp_policy_ast(probe_src, allowed_tools=tool_names, entry_fn="run_probe", tools=tools)
                self._finish_live_step(
                    ast_seq,
                    status="done" if ast_res["compliant"] else "failed",
                    detail=(
                        f"COMPLIANT · tools: {', '.join(ast_res['called_tools']) or 'none'}"
                        if ast_res["compliant"]
                        else f"BLOCKED · {'; '.join(ast_res['violations'])[:120]}"
                    ),
                )
                with self._state_lock:
                    self._busy_detail = f"Stage 1 Explore Round {r}/{rounds}: Executing probe live on robot via MCP..."

                t0 = time.monotonic()
                stage_lbl = f"Explore R{r}/{total_r}"
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=self._journal_path,
                    run_tag=f"probe-r{r}",
                    max_calls=35,
                    capture_probe_results=True,
                    cancel_token=self._cancel_token,
                    on_wire=self._emit_wire,
                    on_step_event=self._make_step_listener(stage_lbl),
                )
                ret_val: Any = None
                err: str | None = None
                if ast_res["compliant"]:
                    with self._state_lock:
                        self._active_probe = (r, proxy)
                    self._begin_mcp_run(kind="explore_probe", label=stage_lbl, proxy=proxy, round_idx=r, seed=cur_seed)
                    try:
                        ret_val, err = _execute_sandboxed_python(
                            probe_src,
                            proxy,
                            entry_fn="run_probe",
                            params={"task_id": task_id, "round": r},
                        )
                    finally:
                        self._end_mcp_run()
                else:
                    err = "; ".join(ast_res["violations"])
                wall_s = round(time.monotonic() - t0, 3)

                obs_after = self._read_initial_observation(client, tools)
                probe_traces.append(list(proxy.trace))
                round_ledger = extract_empirical_tool_ledger([proxy.trace])
                finding = {
                    "round": r,
                    "seed": cur_seed,
                    "llm_call_id": llm_rec["call_id"],
                    "probe_sha256": digest(probe_src)[:12],
                    "ast_compliant": ast_res["compliant"],
                    "wall_s": wall_s,
                    "methods_called": list(proxy.methods),
                    "empirical_tool_ledger": round_ledger,
                    "schema_key_misses": list(proxy.schema_key_misses),
                    "limit_refusals": list(proxy.limit_refusals),
                    "unknown_events": proxy.unknown_events_observed,
                    "queried_after_unknown": proxy.queried_after_unknown,
                    "return_value": ret_val,
                    "error": err,
                    "post_probe_robot": obs_after.get("get_robot_state"),
                    "post_probe_objects": (obs_after.get("get_scene_objects") or {}).get("objects"),
                }
                findings.append(finding)

                git_sha = self.kb.record_discovery_and_probe(
                    embodiment_id=emb_id,
                    evidence_source=self._active_evidence_source(),
                    mcp_tools_sha256=self._mcp_tools_sha256,
                    tools=tools,
                    task_id=task_id,
                    round_idx=r,
                    probe_source=probe_src,
                    finding=finding,
                    obs_snapshot=obs,
                )
                kb_seq = self._start_live_step(
                    phase="explore",
                    kind="git_commit",
                    badge="GIT",
                    title=f"Explore R{r}/{total_r} · Commit probe finding to Git KB",
                )
                self._finish_live_step(
                    kb_seq,
                    status="warning" if err else "done",
                    detail=f"{len(proxy.methods)} MCP calls · commit {git_sha or '-'}" + (f" · {err[:80]}" if err else ""),
                )
                self.traces.save_recording(
                    f"explore-{task_id}-r{r}-{llm_rec['call_id']}",
                    {"stage": f"explore_r{r}", "finding": finding, "mcp_trace": proxy.trace},
                )

                with self._state_lock:
                    self._active_probe = None
                    self._exploration_findings = list(findings)
                    self._empirical_probe_traces = list(probe_traces)
                    self._executed_runs.append(
                        {
                            "run_index": len(self._executed_runs) + 1,
                            "stage": f"01_explore_r{r}",
                            "journal_entries": list(proxy.journal_entries),
                            "finding": finding,
                            "label": f"Explore Probe R{r} (LLM+MCP)",
                            "iter_index": None,
                            "command_id": f"probe-r{r}-{llm_rec['call_id']}",
                            "scenario_key": task_id,
                            "source": probe_src,
                            "source_sha256": digest(probe_src),
                            "ast_check": ast_res,
                            "methods": list(proxy.methods),
                            "status": "error" if err else "probed",
                            "task_passed": err is None,
                            "wall_s": wall_s,
                            "git_commit": git_sha,
                            "executed_utc": _utc_hms(),
                        }
                    )
                    self._log(
                        "PROBE",
                        f"Explore R{r}/{rounds} finished in {wall_s}s: {len(proxy.methods)} MCP calls"
                        + (f" | git={git_sha}" if git_sha else "")
                        + (f" | err={err}" if err else f" | refusals={len(proxy.limit_refusals)}"),
                    )
                if r == total_r:
                    self._reset_backend_if_supported(client, tools, task_id, seed_seq[0])

            with self._state_lock:
                self._phase = "explored"
            return findings

    def _build_compile_prompt(
        self,
        *,
        tools: Sequence[Mapping[str, Any]],
        obs: Mapping[str, Any],
        prev_iter: Mapping[str, Any] | None,
        negative_history: Sequence[str],
    ) -> tuple[str, str]:
        tool_doc = format_mcp_tools_for_prompt(tools)
        kb_block = self.kb.render_prompt_knowledge_block(
            embodiment_id=self._active_embodiment_id(),
            mcp_tools_sha256=self._mcp_tools_sha256,
            evidence_source=self._active_evidence_source(),
        )
        hitl_block = self.corrections.render_prompt_corrections_block(
            embodiment_id=self._active_embodiment_id(),
            task_id=self._task_id,
        )
        findings_txt = (
            json.dumps(self._exploration_findings, indent=2, ensure_ascii=False)
            if self._exploration_findings
            else "(no exploration rounds run yet)"
        )
        prior_traces: list[Sequence[Mapping[str, Any]]] = list(self._empirical_probe_traces)
        for it_hist in self._iterations:
            ex_hist = it_hist.get("execution") or {}
            tr_hist = ex_hist.get("mcp_trace")
            if isinstance(tr_hist, list) and tr_hist:
                prior_traces.append(tr_hist)
        empirical_ledger = extract_empirical_tool_ledger(prior_traces) if prior_traces else {}
        ledger_block = (
            "EMPIRICAL TOOL STEP-BUDGET & OUTPUT-KEY LEDGER (measured directly on host — DO NOT guess step costs or output keys):\n"
            + json.dumps(empirical_ledger, indent=2, ensure_ascii=False)
            if empirical_ledger.get("tools")
            else ""
        )
        survey_block = (
            "CROSS-SEED INITIAL OBSERVATION SURVEY (handle layout/object diversity dynamically across seeds):\n"
            + json.dumps(self._seed_observation_survey, indent=2, ensure_ascii=False)
            if len(self._seed_observation_survey) > 1
            else ""
        )
        if prev_iter is None or not prev_iter.get("execution"):
            origin = "llm_compile"
            prompt = "\n".join(
                [
                    "You are SIRA's Policy Compilation Engine.",
                    "Compile the empirical exploration findings below into a clean, modular, deterministic Python",
                    "policy `def run_policy(mcp, params):` that solves the task reliably via the discovered MCP tools.",
                    "",
                    tool_doc,
                    "",
                    *([f"GOVERNED KNOWLEDGE BASE (Runtime FACTS + FORBIDDEN + Contract-Valid Skills):\n{kb_block}", ""] if kb_block else []),
                    *([hitl_block, ""] if hitl_block else []),
                    f"TASK ({self._task_id}):\n{self._task_instruction}",
                    "",
                    *([survey_block, ""] if survey_block else []),
                    f"CURRENT OBSERVATION:\n{json.dumps(obs, indent=2, ensure_ascii=False)}",
                    "",
                    *([ledger_block, ""] if ledger_block else []),
                    f"STAGE-1 EMPIRICAL EXPLORATION FINDINGS:\n{findings_txt}",
                    "",
                    "REQUIREMENTS:",
                    "- Define `def run_policy(mcp, params):` returning a dict `{'status': 'completed', ...}`.",
                    "- Call MCP tools directly as `mcp.<tool_name>(...)` (never store or wrap `mcp.<tool_name>` method references inside dicts/variables) and read ONLY keys declared in each tool's `returns={...}` (`outputSchema`) or recorded in the Empirical Ledger above.",
                    "- Ground loop continuation and terminal `go_home` / `finish_episode` step reserves in the measured `phys_steps_avg` / `phys_steps_max` from the Empirical Ledger: attempt all reachable targets while `remaining_steps` covers the next action plus `go_home`, and always settle cleanly at home before horizon.",
                    "- Respect perceptual abstention (`decision == 'unknown'` or `valid == False`) and `reobservation_hint`s: use active `move_eef` re-observation once to calibrate tall/concave container 3D geometry or to clear arm occlusion (`go_home`), while avoiding redundant extra `move_eef` camera trips before every individual tabletop grasp when `detect_objects` already supplies affordance-ranked grasp candidates and `grasp_object(..., use_wrist_cam_servo=True)` performs close-range wrist-camera servoing at hover.",
                    "- Ground grasp and placement geometry in measured 3D affordances & oriented footprints when exposed: filter out `'conflict'` detections (`prior_consistency`), respect `avoid_parts` / `preferred_affordance` (compensating placement XY for off-center handle/rim grasps via `pick_point_xy_m` vs `pick_center_xy_m` / `grasp_offset_from_center_xy_m`), and pass measured receptacle orientation/extents (`receptacle_yaw_rad`, `receptacle_extent_major_m`, `receptacle_extent_minor_m`, `recommended_yaw_rad`) when planning multi-object slots inside rotated containers.",
                    "- Keep the policy concise, direct, and readable (target <= 350 lines): avoid redundant pre-staging moves or overly strict visual self-rejection gates that abort valid grasps, releases, or strokes.",
                    _PLAN_EFFECTS,
                    "- Respect host-reported operating limits and read live state through discovered tools.",
                    "- Structure stages to be state-guarded and re-entrant: check live robot/scene state before each stage (skipping acquisition if already holding the target, or skipping placement if already placed) and honor `(params.get('hitl_resume') or {}).get('committed_non_idempotent_tools')` so resuming after operator intervention completes remaining stages cleanly.",
                    "- For ANY non-idempotent tool (`idempotentHint: false` / `destructiveHint: true`), pass a stable `command_id` and call it AT MOST ONCE; if its declared outcome key in `returns={...}` (such as `status == 'unknown'` or `receipt == 'unknown'` ONLY when declared in `returns={...}`) reports an unknown outcome, call `query_command_status(command_id)` to reconcile instead of re-calling.",
                    "- Strict AST sandbox: NO imports, NO class definitions, NO leading-underscore identifiers, NO lambda, NO exec/eval.",
                    "- Return ONLY the complete Python code inside a ```python block.",
                ]
            )
            return origin, prompt

        origin = "llm_repair"
        ex = prev_iter["execution"]
        attr = prev_iter.get("attribution") or {}
        sub = prev_iter.get("subroutines") or {}
        neg_txt = "\n".join(f"  - {x}" for x in negative_history[-4:]) if negative_history else "  (none)"
        causal_digest = ex.get("causal_digest") or build_causal_episode_digest(
            ex.get("mcp_trace") or [],
            return_value=ex.get("return_value"),
            verify_result=ex.get("verify_result"),
            schema_key_misses=ex.get("schema_key_misses") or (),
        )
        beh_acc = ex.get("behavioral_acceptance") or evaluate_behavioral_acceptance(prev_iter)
        mseed_diag = ex.get("multiseed_diagnostics")
        mseed_block = ""
        if isinstance(mseed_diag, list) and len(mseed_diag) > 1:
            passing_s = [s.get("seed") for s in mseed_diag if s.get("passed")]
            failing_s = [s.get("seed") for s in mseed_diag if not s.get("passed")]
            mseed_block = (
                f"- Cross-Seed Non-Regression Matrix (PASSING seeds={passing_s} MUST NOT REGRESS; fix FAILING seeds={failing_s}):\n"
                f"  {json.dumps(mseed_diag, ensure_ascii=False, default=str)[:9000]}"
            )
        prompt = "\n".join(
            [
                "You are SIRA's Offline Policy Repair Engine. Formulate a precise root-cause repair grounded in the",
                "Behavioral Acceptance Verdict, Empirical Step-Budget Ledger, and Full-Episode Causal Digest below.",
                "Preserve working stages and passing-seed behaviors while fixing the diagnosed stage defect; if the policy",
                "has grown > 400 lines, wastes step budget on redundant moves, or aborts prematurely on overly strict gates, streamline it.",
                "",
                tool_doc,
                "",
                *([f"GOVERNED KNOWLEDGE BASE (Runtime FACTS + FORBIDDEN + Contract-Valid Skills):\n{kb_block}", ""] if kb_block else []),
                *([hitl_block, ""] if hitl_block else []),
                f"TASK ({self._task_id}):\n{self._task_instruction}",
                "",
                *([survey_block, ""] if survey_block else []),
                *([ledger_block, ""] if ledger_block else []),
                f"STAGE-1 EXPLORATION FINDINGS:\n{findings_txt}",
                "",
                _PLAN_EFFECTS,
                f"CURRENT OBSERVATION:\n{json.dumps(obs, ensure_ascii=False)}",
                "PREVIOUS ITERATION FAILURE & ACCEPTANCE DIAGNOSTICS:",
                f"- 4-Layer Attribution: layer={attr.get('layer')} code={attr.get('code')} ({attr.get('summary')})",
                f"- Behavioral Acceptance Gate Verdict: {json.dumps(beh_acc, ensure_ascii=False)}",
                f"- Policy-reported outcome (self-report): {json.dumps(ex.get('return_value'), ensure_ascii=False, default=str)[:4500]}",
                f"- Independent Verifier: {json.dumps(ex.get('verify_result') or {}, ensure_ascii=False)}",
                f"- Backend Limit Refusals: {json.dumps(ex.get('limit_refusals') or [], ensure_ascii=False)}",
                f"- Non-idempotent calls: {json.dumps(ex.get('non_idempotent_counts') or {})} | unknown={ex.get('unknown_events_observed')} | reconciled={ex.get('queried_after_unknown')}",
                *([mseed_block] if mseed_block else []),
                f"- Full-Episode Causal Diagnostic Digest (all anomalies, actuation timeline & step budget):\n{json.dumps(causal_digest, ensure_ascii=False, default=str)[:7500]}",
                f"- AST Subroutine Scope & Freeze Guidance: {json.dumps(sub, ensure_ascii=False)}",
                f"- Prior Failed Iterations:\n{neg_txt}",
                "",
                "PREVIOUS PYTHON POLICY SOURCE:",
                "```python",
                str(prev_iter.get("source") or ""),
                "```",
                "",
                "STRICT CONTRACT & SANDBOX RULES:",
                "- Call MCP tools directly as `mcp.<tool_name>(...)` (never store bound `mcp.<tool_name>` references in dicts/variables) and read ONLY keys declared in each tool's `returns={...}` (`outputSchema`).",
                "- Honor `reobservation_hint` on `'unknown'` / `valid == False` perception verdicts, `avoid_parts` / `grasp_offset_from_center_xy_m` on off-center handle/rim grasps, and `receptacle_yaw_rad` / `recommended_yaw_rad` on rotated receptacles.",
                "- Return ONLY the complete repaired Python policy defining `def run_policy(mcp, params):` (keeping stages state-guarded and re-entrant on live state + `hitl_resume`) inside a ```python block.",
            ]
        )
        return origin, prompt

    def _synthesize_sync(self, *, force_fresh: bool = False, target: tuple[MCPClient, str] | None = None) -> dict[str, Any]:
        with self._exec_lock:
            client, _, _, tools, resources = self._discover_mcp_sync(target)
            tool_names = [str(t["name"]) for t in tools]
            obs = self._read_initial_observation(client, tools)
            cur_views = self._capture_mcp_camera_views(client, resources, f"syn_{len(self._iterations)}")

        with self._state_lock:
            prev_iter = None
            if not force_fresh and self._iterations:
                executed_cands = [
                    it
                    for it in self._iterations
                    if it.get("ast_check", {}).get("compliant")
                    and it.get("execution")
                    and not it["execution"].get("task_passed")
                    and it["execution"].get("host_runtime_status") != "ast_preflight_rejected"
                ]
                if executed_cands:
                    def _cand_rank(it: Mapping[str, Any]) -> tuple[Any, ...]:
                        acc = evaluate_behavioral_acceptance(it)
                        return (*tuple(acc["rank_tuple"]), int(it["iter_index"]))

                    prev_iter = max(executed_cands, key=_cand_rank)
            neg_hist: list[str] = []
            for it in self._iterations:
                ex_it = it.get("execution")
                if not ex_it or ex_it.get("task_passed"):
                    continue
                ver_it = ex_it.get("verify_result") or {}
                sc_it = float(((ver_it.get("metrics") or {}).get("native_score_100")) or 0.0)
                refs_it = len(ex_it.get("limit_refusals") or [])
                attr_it = it.get("attribution") or {}
                ev_preview = "; ".join(summarize_physical_execution_events(ex_it.get("mcp_trace") or [], max_events=3))
                neg_line = (
                    f"iter_{it['iter_index']}: score={sc_it:.2f}/100, refusals={refs_it}, "
                    f"attr={attr_it.get('layer')}/{attr_it.get('code')}"
                )
                if ev_preview:
                    neg_line += f" | events: {ev_preview}"
                neg_hist.append(neg_line)
            origin, prompt = self._build_compile_prompt(
                tools=tools,
                obs=obs,
                prev_iter=prev_iter,
                negative_history=neg_hist,
            )
            attach_views: list[Path] = []
            if prev_iter is not None:
                post_paths = [
                    Path(p)
                    for p in ((prev_iter.get("execution") or {}).get("post_camera_views") or [])
                    if Path(p).is_file()
                ]
                init_paths = [Path(p) for p in getattr(self, "_initial_camera_views", ()) if Path(p).is_file()]
                if init_paths and post_paths:
                    attach_views.extend(init_paths[:1])
                    attach_views.extend(post_paths[:3])
                    prompt = (
                        prompt
                        + "\n\nATTACHED CAMERA IMAGES: Image 1 is an initial reset workspace view; subsequent attached images are the post-execution camera views across evaluated seeds from the previous failed iteration."
                    )
                elif post_paths:
                    attach_views.extend(post_paths[:3])
                    prompt = (
                        prompt
                        + "\n\nATTACHED CAMERA IMAGES: Post-execution camera views across evaluated seeds from the previous failed iteration."
                    )
            else:
                self._initial_camera_views = list(cur_views)
                attach_views.extend(cur_views[:1])
                if attach_views:
                    prompt = prompt + "\n\nATTACHED CAMERA IMAGE: Live workspace camera view from `trax://cameras/*`."
            next_idx = len(self._iterations)
            baseline = _revision_baseline(prev_iter) if prev_iter else None
            comparison_idx = int(prev_iter["iter_index"]) if prev_iter is not None else self._active_iter_idx
            prev_src = str(self._iterations[comparison_idx]["source"]) if 0 <= comparison_idx < len(self._iterations) else ""

        llm_rec, source = self._invoke_llm_tracked(origin=origin, prompt=prompt, iter_index=next_idx, images=attach_views)
        ast_seq = self._start_live_step(
            phase="synthesize",
            kind="ast_check",
            badge="AST",
            title=f"Rev {next_idx} · AST sandbox preflight check",
        )
        ast_res = check_mcp_policy_ast(source, allowed_tools=tool_names, entry_fn="run_policy", tools=tools)
        self._finish_live_step(
            ast_seq,
            status="done" if ast_res["compliant"] else "warning",
            detail=(
                f"COMPLIANT · tools: {', '.join(ast_res['called_tools']) or 'none'}"
                if ast_res["compliant"]
                else f"{len(ast_res['violations'])} violation(s) · auto-repairing"
            ),
        )
        for fix_attempt in range(2):
            if ast_res["compliant"]:
                break
            fix_prompt = "\n".join(
                [
                    "Your Python policy failed SIRA's strict AST & MCP I/O schema preflight check.",
                    f"AST / SCHEMA VIOLATIONS:\n{json.dumps(ast_res['violations'], indent=2)}",
                    "",
                    "Fix ONLY the syntax, sandbox, or MCP input/output schema key violations above (replace any undeclared return dictionary keys with exact keys from `returns={...}`, fix missing/unknown arguments, replace `lambda` with `def`, remove `import`/`class`/leading underscores) while preserving all task logic.",
                    format_mcp_tools_for_prompt(tools),
                    "",
                    "DRAFT TO FIX:",
                    "```python",
                    source,
                    "```",
                    "",
                    "Return ONLY the complete corrected Python policy defining `def run_policy(mcp, params):` inside a ```python block.",
                ]
            )
            llm_rec, source = self._invoke_llm_tracked(
                origin=f"{origin}_ast_fix{fix_attempt + 1}",
                prompt=fix_prompt,
                iter_index=next_idx,
            )
            ast_res = check_mcp_policy_ast(source, allowed_tools=tool_names, entry_fn="run_policy", tools=tools)
        sub = analyze_policy_subroutines(source, failure_codes=())

        with self._state_lock:
            idx = len(self._iterations)
            prev_lbl = f"iter_{comparison_idx}" if prev_src else ""
            diff_txt = _compute_unified_diff(prev_src, source, prev_lbl, f"iter_{idx} ({origin})")
            rec = {
                "iter_index": idx,
                "label": f"iter_{idx} ({origin})",
                "revision_baseline": baseline,
                "origin": origin,
                "policy_id": f"trax_iter_{idx}",
                "source": source,
                "source_sha256": digest(source),
                "unified_diff": diff_txt,
                "ast_check": ast_res,
                "subroutines": sub,
                "llm_meta": llm_rec,
                "execution": None,
                "attribution": None,
                "journal_entries": [],
                "after_run_count": len(self._executed_runs),
                "created_utc": _utc_hms(),
            }
            self._iterations.append(rec)
            self._active_iter_idx = idx
            self._phase = "synthesized"
            ast_tag = "COMPLIANT" if ast_res["compliant"] else f"BLOCKED ({len(ast_res['violations'])} violations)"
            self._log("AST", f"iter_{idx} ({origin}) -> AST {ast_tag} | tools={ast_res['called_tools']}.")
            return rec

    def _execute_sync(self, *, edited_source: str | None = None, task_id: str | None = None) -> dict[str, Any]:
        with self._exec_lock:
            client, _, info, tools, resources = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]

            with self._state_lock:
                if task_id and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(task_id).strip()):
                    self._task_id = str(task_id).strip()
                cur_idx = self._active_iter_idx
                if edited_source is not None and edited_source.strip():
                    cleaned = edited_source.strip()
                    existing_src = self._iterations[cur_idx]["source"].strip() if 0 <= cur_idx < len(self._iterations) else ""
                    if cleaned != existing_src:
                        idx = len(self._iterations)
                        ast_res = check_mcp_policy_ast(cleaned, allowed_tools=tool_names, entry_fn="run_policy", tools=tools)
                        sub = analyze_policy_subroutines(cleaned, failure_codes=())
                        diff_txt = _compute_unified_diff(existing_src, cleaned, f"iter_{cur_idx}", f"iter_{idx} (manual_edit)")
                        self._iterations.append(
                            {
                                "iter_index": idx,
                                "label": f"iter_{idx} (manual_edit)",
                                "origin": "manual_edit",
                                "policy_id": f"trax_iter_{idx}",
                                "source": cleaned,
                                "source_sha256": digest(cleaned),
                                "unified_diff": diff_txt,
                                "ast_check": ast_res,
                                "subroutines": sub,
                                "llm_meta": None,
                                "execution": None,
                                "attribution": None,
                                "journal_entries": [],
                                "after_run_count": len(self._executed_runs),
                                "created_utc": _utc_hms(),
                            }
                        )
                        self._active_iter_idx = idx
                        cur_idx = idx
                        self._log("EDIT", f"Saved manual Python edit as iter_{idx}.")

                if not (0 <= cur_idx < len(self._iterations)):
                    raise ValueError("No Python policy iteration exists yet. Click 2. Compile Policy (LLM) or Run Closed Loop.")
                target_iter = self._iterations[cur_idx]
                source = str(target_iter["source"])

            ast_res = check_mcp_policy_ast(source, allowed_tools=tool_names, entry_fn="run_policy", tools=tools)
            cmd_id = f"trax-exec-it{cur_idx}-{time.time_ns()}"
            t0 = time.monotonic()

            if not ast_res["compliant"]:
                attr = classify_mcp_execution(ast_check=ast_res, proxy=None, verify_result=None, runtime_error=None)
                exec_res = {
                    "task_passed": False,
                    "host_runtime_status": "ast_preflight_rejected",
                    "wall_s": 0.0,
                    "methods": [],
                    "mcp_trace": [],
                    "limit_refusals": [],
                    "non_idempotent_counts": {},
                    "duplicate_non_idempotent": False,
                    "unknown_events_observed": 0,
                    "queried_after_unknown": True,
                    "verify_result": {"passed": False, "detail": attr["summary"], "metrics": {}},
                    "evidence_source": info.get("evidence_source", "simulator"),
                }
                journal_entries: list[dict[str, Any]] = []
            else:
                seed_sfx = f"_s{self._seed}" if self._seed is not None else ""
                host_params = self._reset_backend_if_supported(client, tools, self._task_id, self._seed)
                stage_lbl = f"Execute Rev {cur_idx}"
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=self._journal_path,
                    run_tag=f"it{cur_idx}{seed_sfx}",
                    max_calls=800,
                    cancel_token=self._cancel_token,
                    on_wire=self._emit_wire,
                    on_step_event=self._make_step_listener(stage_lbl),
                )
                with self._state_lock:
                    self._log("EXEC", f"Running iter_{cur_idx} inside AST sandbox + SQLite MCP governance (task={self._task_id})...")
                aborted = False
                self._begin_mcp_run(kind="policy_exec", label=stage_lbl, proxy=proxy, iter_index=cur_idx, seed=self._seed)
                try:
                    ret_val, runtime_err = _execute_sandboxed_python(
                        source,
                        proxy,
                        entry_fn="run_policy",
                        params={**host_params, "task_id": self._task_id, "command_prefix": f"it{cur_idx}{seed_sfx}"},
                    )
                except ExecutionAbortedError as abort_exc:
                    aborted = True
                    ret_val = None
                    runtime_err = str(abort_exc)
                finally:
                    self._end_mcp_run()
                post_views = self._capture_mcp_camera_views(client, resources, f"post_it{cur_idx}{seed_sfx}") if not aborted else []
                ver_seq = self._start_live_step(
                    phase="execute",
                    kind="verify_gate",
                    badge="VERIFY",
                    title=f"Execute Rev {cur_idx} · Independent outcome verification",
                )
                verify_res = _verify_outcome(client, tool_names, self._task_id) if not aborted else {
                    "passed": False, "detail": "Execution aborted", "metrics": {},
                }

                wall_s = round(time.monotonic() - t0, 3)
                attr = classify_mcp_execution(
                    ast_check=ast_res,
                    proxy=proxy,
                    verify_result=verify_res,
                    runtime_error=runtime_err,
                    aborted=aborted,
                    policy_return=ret_val,
                )
                dups = any(v > 1 for v in proxy.non_idempotent_counts.values())
                passed = bool(verify_res.get("passed")) and (attr["layer"] == "none") and len(proxy.schema_key_misses) == 0
                self._finish_live_step(
                    ver_seq,
                    status="done" if passed else ("failed" if not aborted else "warning"),
                    detail=(
                        f"PASS · {verify_res.get('detail', '')}".strip(" ·")
                        if passed
                        else f"FAIL ({attr.get('layer')}/{attr.get('code')}) · {attr.get('summary', '')[:110]}"
                    ),
                )
                exec_profile = profile_mcp_trace(proxy.trace)
                causal_digest = build_causal_episode_digest(
                    proxy.trace,
                    return_value=ret_val,
                    verify_result=verify_res,
                    schema_key_misses=proxy.schema_key_misses,
                )
                exec_res = {
                    "task_passed": passed,
                    "host_runtime_status": "completed" if passed else attr["code"],
                    "wall_s": wall_s,
                    "methods": list(proxy.methods),
                    "mcp_trace": list(proxy.trace),
                    "profile": exec_profile,
                    "causal_digest": causal_digest,
                    "schema_key_misses": list(proxy.schema_key_misses),
                    "limit_refusals": list(proxy.limit_refusals),
                    "non_idempotent_counts": dict(proxy.non_idempotent_counts),
                    "duplicate_non_idempotent": dups,
                    "unknown_events_observed": proxy.unknown_events_observed,
                    "queried_after_unknown": proxy.queried_after_unknown,
                    "return_value": ret_val,
                    "runtime_error": runtime_err,
                    "verify_result": verify_res,
                    "post_camera_views": [str(p) for p in post_views],
                    "evidence_source": info.get("evidence_source", "simulator"),
                    "executed_command_id": cmd_id,
                    "executed_sha256": digest(source),
                }
                exec_res["behavioral_acceptance"] = evaluate_behavioral_acceptance(
                    {"ast_check": ast_res, "execution": exec_res, "attribution": attr}
                )
                journal_entries = list(proxy.journal_entries)

            failure_codes = () if exec_res["task_passed"] else (str(attr.get("code") or ""),)
            sub = analyze_policy_subroutines(source, failure_codes=failure_codes)

            emb_id = self._active_embodiment_id()
            ev_src = self._active_evidence_source()
            if self.kb.current_branch() == "main":
                br = self.kb.begin_session_branch(emb_id, self._task_id)
                self._log("GIT", f"Created isolated knowledge branch `{br}` off `main`.")

            git_commit = self.kb.record_policy_iteration(
                embodiment_id=emb_id,
                evidence_source=ev_src,
                mcp_tools_sha256=self._mcp_tools_sha256,
                task_id=self._task_id,
                iter_index=cur_idx,
                origin=str(self._iterations[cur_idx].get("origin") or "policy"),
                source=source,
                attribution=attr,
                passed=bool(exec_res["task_passed"]),
            )
            self.traces.save_recording(
                cmd_id,
                {
                    "stage": "policy_exec",
                    "iter_index": cur_idx,
                    "task_id": self._task_id,
                    "embodiment_id": emb_id,
                    "git_commit": git_commit,
                    "attribution": attr,
                    "execution": exec_res,
                },
            )
            promotion_info: dict[str, Any] | None = None
            if exec_res["task_passed"]:
                promotion_info = self.kb.promote_verified_skill_to_main(
                    embodiment_id=emb_id,
                    evidence_source=ev_src,
                    mcp_tools_sha256=self._mcp_tools_sha256,
                    urdf_sha256=self._active_urdf_sha(),
                    task_id=self._task_id,
                    task_instruction=self._task_instruction,
                    policy_source=source,
                    verify_result=exec_res.get("verify_result") or {"passed": True},
                    verified_seeds=(self._seed,),
                )

            with self._state_lock:
                target_iter = self._iterations[cur_idx]
                target_iter["ast_check"] = ast_res
                target_iter["execution"] = exec_res
                target_iter["attribution"] = attr
                target_iter["journal_entries"] = journal_entries
                target_iter["subroutines"] = sub
                target_iter["git_commit"] = git_commit
                target_iter["promotion"] = promotion_info
                self._last_verify = exec_res.get("verify_result")
                self._executed_runs.append(
                    {
                        "run_index": len(self._executed_runs) + 1,
                        "stage": "03_policy_exec",
                        "journal_entries": list(journal_entries),
                        "label": f"iter_{cur_idx} ({target_iter.get('origin')})",
                        "iter_index": cur_idx,
                        "command_id": cmd_id,
                        "scenario_key": self._task_id,
                        "source": source,
                        "source_sha256": digest(source),
                        "ast_check": ast_res,
                        "methods": list(exec_res.get("methods") or []),
                        "status": str(exec_res.get("host_runtime_status") or ""),
                        "task_passed": bool(exec_res.get("task_passed")),
                        "wall_s": exec_res.get("wall_s", 0.0),
                        "git_commit": git_commit,
                        "executed_utc": _utc_hms(),
                    }
                )
                self._phase = "verified" if exec_res["task_passed"] else "attributed"
                verdict = "PASS" if exec_res["task_passed"] else f"FAIL ({attr['layer']}/{attr['code']})"
                self._log(
                    "EXEC",
                    f"iter_{cur_idx} -> {verdict} | {exec_res['wall_s']}s | {len(exec_res['methods'])} MCP calls | "
                    f"git={git_commit or '-'} | {(exec_res.get('verify_result') or {}).get('detail', '')}",
                )
                if promotion_info:
                    self._log(
                        "GIT",
                        f"Promoted verified skill -> `main` ({promotion_info['commit']}) & tagged `{promotion_info['tag']}`.",
                    )
                return target_iter

    # --- Public Async & State APIs ---

    def set_backend_changed(self, label: str) -> None:
        with self._state_lock:
            if self._busy:
                raise RuntimeError("Cannot switch embodiment while agent loop is running.")
            self._phase = "idle"
            self._last_multiseed = None
            self._last_skill_replay = None
            self._last_skill_replay_error = None
            self._mcp_tools_sha256 = ""
            self._server_info = None
            self._discovered_tools = []
            self._discovered_resources = []
            self._exploration_findings = []
            self._seed_observation_survey = []
            self._empirical_probe_traces = []
            self._log("HOST", f"Switched active MCP backend -> {label}. Ready for dynamic MCP discovery & exploration.")

    def select_iteration(self, index: int) -> dict[str, Any]:
        with self._state_lock:
            if 0 <= index < len(self._iterations):
                self._active_iter_idx = index
        return self.get_state()

    def reset_session(
        self,
        *,
        task_instruction: str | None = None,
        task_id: str | None = None,
        explore_rounds: int | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            if task_id:
                tid = str(task_id).strip()
                if tid in DEFAULT_TASK_PROFILES:
                    self._task_id = tid
                    if not task_instruction:
                        self._task_instruction = DEFAULT_TASK_PROFILES[tid]["instruction"]
                elif re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tid):
                    self._task_id = tid
            if task_instruction is not None and task_instruction.strip():
                self._task_instruction = task_instruction.strip()
            if explore_rounds is not None:
                self._explore_rounds = max(1, min(3, int(explore_rounds)))
            self._phase = "idle"
            self._exploration_findings = []
            self._seed_observation_survey = []
            self._empirical_probe_traces = []
            self._iterations = []
            self._active_iter_idx = -1
            self._llm_calls = []
            self._pending_llm_call = None
            self._executed_runs = []
            self._last_verify = None
            self._last_multiseed = None
            self._event_log = []
            self._live_steps = []
            self._log("RESET", f"Fresh MCP Agent session ready (task={self._task_id}, explore_rounds={self._explore_rounds}).")
        return self.get_state()

    def _next_step(self) -> str | None:
        if self._busy:
            return None
        if self._phase == "idle" and not self._iterations and not self._executed_runs:
            return "explore"
        if self._phase == "explored":
            return "synthesize"
        if self._active_iter_idx < 0 or self._active_iter_idx != len(self._iterations) - 1:
            return None
        if self._phase == "synthesized":
            return "execute"
        if self._phase == "attributed":
            return "repair"
        return None

    def start_step_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Advance only the requested stage, using the engine's current task and revision."""
        with self._state_lock:
            step = body.get("step")
            if not step or step != self._next_step():
                return {"status": "unavailable", "detail": "This step is no longer available. Check the current experiment."}
            if step == "explore":
                return self.start_explore_async(body)
            if step == "execute":
                return self.start_execute_async({})
            return self.start_synthesize_async({"force_fresh": step == "synthesize"})

    def start_explore_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            try:
                self._model_profile = self._resolve_run_model(body.get("model_profile"))
            except ValueError as exc:
                return {"status": "unavailable", "detail": str(exc)}
            tid = str(body.get("task_id") or body.get("scenario_key") or self._task_id)
            if tid in DEFAULT_TASK_PROFILES:
                self._task_id = tid
            if body.get("task_instruction"):
                self._task_instruction = str(body["task_instruction"]).strip()
            rounds = max(1, min(3, int(body.get("explore_rounds") or self._explore_rounds)))
            self._explore_rounds = rounds
            self._cancel_token = CancellationToken()
            self._busy = True
            self._phase = "exploring"
            self._busy_detail = f"Stage 1: Discovering MCP tools & running {rounds} LLM exploration round(s)..."

        def _worker() -> None:
            try:
                self._run_explore_sync(rounds=rounds, task_id=self._task_id, seed=self._seed)
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Exploration failed: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    if self._cancel_token and self._cancel_token.is_cancelled:
                        self._phase = "aborted"
                    self._cancel_token = None
                    self._busy = False
                    self._busy_detail = ""

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "phase": "exploring", "explore_rounds": rounds}

    def start_synthesize_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            tid = str(body.get("task_id") or body.get("scenario_key") or self._task_id)
            if tid in DEFAULT_TASK_PROFILES:
                self._task_id = tid
            if body.get("task_instruction"):
                self._task_instruction = str(body["task_instruction"]).strip()
            force_fresh = bool(body.get("force_fresh", False))
            self._cancel_token = CancellationToken()
            self._busy = True
            self._phase = "synthesizing"
            self._busy_detail = "Stage 2: Compiling exploration findings into modular Python policy..."

        def _worker() -> None:
            try:
                self._synthesize_sync(force_fresh=force_fresh)
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Policy compilation failed: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    if self._cancel_token and self._cancel_token.is_cancelled:
                        self._phase = "aborted"
                    self._cancel_token = None
                    self._busy = False
                    self._busy_detail = ""

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "phase": "synthesizing"}

    def start_execute_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            tid = str(body.get("task_id") or body.get("scenario_key") or self._task_id)
            edited = body.get("source")
            self._cancel_token = CancellationToken()
            self._busy = True
            self._phase = "executing"
            self._busy_detail = "Stage 3: Executing Python policy via governed MCP proxy + SQLite Journal..."

        def _worker() -> None:
            try:
                self._execute_sync(edited_source=str(edited) if edited is not None else None, task_id=tid)
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Governed execution failed: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    if self._cancel_token and self._cancel_token.is_cancelled:
                        self._phase = "aborted"
                    self._cancel_token = None
                    self._busy = False
                    self._busy_detail = ""

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "phase": "executing"}

    def start_closed_loop_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            if not body.get("fresh", True) and (self._iterations or self._executed_runs):
                if body.get("model_profile", self._model_profile.id) != self._model_profile.id:
                    return {"status": "unavailable", "detail": "An existing run retains its model and effort."}
            else:
                try:
                    self._model_profile = self._resolve_run_model(body.get("model_profile"))
                except ValueError as exc:
                    return {"status": "unavailable", "detail": str(exc)}
            tid = str(body.get("task_id") or body.get("scenario_key") or self._task_id)
            if tid in DEFAULT_TASK_PROFILES:
                self._task_id = tid
            if body.get("task_instruction"):
                self._task_instruction = str(body["task_instruction"]).strip()
            rounds = max(1, min(3, int(body.get("explore_rounds") or self._explore_rounds)))
            max_iters = max(1, min(4, int(body.get("max_iters", 3))))
            self._explore_rounds = rounds
            if bool(body.get("fresh", True)):
                self._exploration_findings = []
                self._seed_observation_survey = []
                self._empirical_probe_traces = []
                self._iterations = []
                self._active_iter_idx = -1
                self._llm_calls = []
                self._pending_llm_call = None
                self._executed_runs = []
                self._last_verify = None
                self._live_steps = []
            self._busy = True
            self._cancel_token = CancellationToken()
            self._phase = "exploring"
            self._busy_detail = f"Closed Loop: Stage 1 Exploring ({rounds} rounds)..."
            self._log("LOOP", f"=== Starting MCP Closed Loop (task={self._task_id}, explore_rounds={rounds}, max_iters={max_iters}) ===")

        def _worker() -> None:
            try:
                tok = self._cancel_token
                self._run_explore_sync(rounds=rounds, task_id=self._task_id, seed=self._seed)
                for step in range(1, max_iters + 1):
                    if tok is not None:
                        tok.raise_if_cancelled()
                    with self._state_lock:
                        self._phase = "synthesizing" if step == 1 else "iterating"
                        self._busy_detail = f"Iteration {step}/{max_iters}: LLM compiling/repairing Python policy..."
                    self._synthesize_sync(force_fresh=(step == 1))
                    if tok is not None:
                        tok.raise_if_cancelled()

                    with self._state_lock:
                        self._phase = "executing"
                        self._busy_detail = f"Iteration {step}/{max_iters}: Executing Python via MCP + SQLite Journal..."
                    it_rec = self._execute_sync(task_id=self._task_id)
                    if (it_rec.get("execution") or {}).get("task_passed"):
                        with self._state_lock:
                            self._phase = "verified"
                            self._log("LOOP", f"=== Converged at iter_{it_rec['iter_index']} (PASS) ===")
                        return
                    attr = it_rec.get("attribution") or {}
                    if attr.get("code") == "aborted_by_operator":
                        with self._state_lock:
                            self._phase = "aborted"
                        return
                    if attr.get("auto_repair_eligible") is False:
                        with self._state_lock:
                            self._phase = "attributed"
                            self._log("LOOP", str(attr.get("summary")))
                        return
                    with self._state_lock:
                        self._log(
                            "ITER",
                            f"iter_{it_rec['iter_index']} failed ({attr.get('layer')}/{attr.get('code')}); feeding diagnostics into next repair iteration...",
                        )
                with self._state_lock:
                    self._log("LOOP", f"=== Reached max_iters={max_iters} budget ===")
            except ExecutionAbortedError as exc:
                with self._state_lock:
                    self._log("ABORT", f"Closed loop stopped cleanly: {exc}")
                    self._phase = "aborted"
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Closed loop aborted: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    self._busy = False
                    self._busy_detail = ""
                    self._cancel_token = None

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "phase": "exploring", "explore_rounds": rounds, "max_iters": max_iters}

    def run_skill_sync(
        self,
        *,
        skill_py_path: str,
        task_id: str | None = None,
        seed: int = 0,
        skill_source_override: str | None = None,
    ) -> dict[str, Any]:
        """Execute a verified skill directly from the Knowledge Base (or host Leaderboard archive) with ZERO LLM calls."""
        with self._exec_lock:
            src = skill_source_override if skill_source_override is not None else self.kb.read_text_file(skill_py_path)
            if not src.strip():
                raise FileNotFoundError(f"Skill file not found in knowledge base: {skill_py_path}")
            client, _, info, tools, _ = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            if skill_source_override is None:
                skills = self.kb.list_skills(
                    current_embodiment=self._active_embodiment_id(),
                    current_tools_sha=self._mcp_tools_sha256,
                    current_evidence=self._active_evidence_source(),
                    current_urdf_sha=self._active_urdf_sha(),
                )
                skill = next((item for item in skills if item["skill_py_path"] == skill_py_path), None)
                if skill and skill["status"] in {"other_embodiment", "stale_contract", "stale_kinematics"}:
                    raise RuntimeError(f"Skill is incompatible with the current host ({skill['status']})")
            tid = str(task_id or Path(skill_py_path).parent.name or self._task_id)
            ast_res = check_mcp_policy_ast(src, allowed_tools=tool_names, entry_fn="run_policy", tools=tools)
            if not ast_res["compliant"]:
                raise RuntimeError(f"Skill failed AST preflight: {ast_res['violations']}")

            host_params = self._reset_backend_if_supported(client, tools, tid, int(seed))
            cmd_id = f"trax-skill-{tid}-{time.time_ns()}"
            t0 = time.monotonic()
            stage_lbl = f"Skill {tid}"
            proxy = GovernedMCPProxy(
                client,
                tools,
                journal_path=self._journal_path,
                run_tag=f"skill-{tid}-s{int(seed)}",
                max_calls=800,
                cancel_token=self._cancel_token,
                on_wire=self._emit_wire,
                on_step_event=self._make_step_listener(stage_lbl),
            )
            with self._state_lock:
                self._clear_live_steps()
                self._log("SKILL", f"Executing verified skill `{skill_py_path}` (0 LLM calls, governed MCP + SQLite Journal)...")
            aborted = False
            self._begin_mcp_run(kind="skill_replay", label=stage_lbl, proxy=proxy, seed=int(seed))
            try:
                ret_val, runtime_err = _execute_sandboxed_python(
                    src,
                    proxy,
                    entry_fn="run_policy",
                    params={**host_params, "task_id": tid, "command_prefix": f"skill-{tid}-s{int(seed)}"},
                )
            except ExecutionAbortedError as abort_exc:
                aborted = True
                ret_val = None
                runtime_err = str(abort_exc)
            finally:
                self._end_mcp_run()

            verify_res = _verify_outcome(client, tool_names, tid) if not aborted else {
                "passed": False, "detail": "Execution aborted", "metrics": {},
            }

            wall_s = round(time.monotonic() - t0, 3)
            attr = classify_mcp_execution(
                ast_check=ast_res,
                proxy=proxy,
                verify_result=verify_res,
                runtime_error=runtime_err,
                aborted=aborted,
            )
            dups = any(v > 1 for v in proxy.non_idempotent_counts.values())
            passed = bool(verify_res.get("passed")) and (attr["layer"] == "none")
            prof = profile_mcp_trace(proxy.trace)
            replay_rec = {
                "skill_py_path": skill_py_path,
                "task_id": tid,
                "seed": int(seed),
                "llm_calls": 0,
                "task_passed": passed,
                "wall_s": wall_s,
                "calls": len(proxy.methods),
                "methods": list(proxy.methods),
                "profile": prof,
                "non_idempotent_counts": dict(proxy.non_idempotent_counts),
                "duplicate_non_idempotent": dups,
                "verify_result": verify_res,
                "attribution": attr,
                "journal_entries": list(proxy.journal_entries),
                "executed_utc": _utc_hms(),
            }
            self.traces.save_recording(cmd_id, {"stage": "skill_replay", **replay_rec})
            with self._state_lock:
                self._last_skill_replay = replay_rec
                self._last_skill_replay_error = None
                self._last_verify = verify_res
                self._executed_runs.append(
                    {
                        "run_index": len(self._executed_runs) + 1,
                        "stage": "04_skill_replay",
                        "journal_entries": replay_rec["journal_entries"],
                        "label": f"Skill Replay (0-LLM · {tid})",
                        "iter_index": None,
                        "command_id": cmd_id,
                        "scenario_key": tid,
                        "source": src,
                        "source_sha256": digest(src),
                        "ast_check": ast_res,
                        "methods": list(proxy.methods),
                        "status": "completed" if passed else attr["code"],
                        "task_passed": passed,
                        "wall_s": wall_s,
                        "profile": prof,
                        "executed_utc": _utc_hms(),
                    }
                )
                self._phase = "verified" if passed else ("aborted" if aborted else "attributed")
                verdict = "PASS" if passed else f"FAIL ({attr['code']})"
                self._log(
                    "SKILL",
                    f"Skill `{tid}` (0-LLM) -> {verdict} in {wall_s}s ({len(proxy.methods)} MCP calls, "
                    f"bottleneck={prof.get('bottleneck_tool') or '-'}) | {verify_res.get('detail', '')}",
                )
            return replay_rec

    def start_run_skill_async(
        self,
        body: Mapping[str, Any],
        *,
        skill_source_override: str | None = None,
    ) -> dict[str, Any]:
        skill_path = str(body.get("skill_py_path") or "").strip()
        if not skill_path:
            raise ValueError("skill_py_path is required")
        tid = body.get("task_id")
        seed = int(body.get("seed", 0))
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            self._busy = True
            self._cancel_token = CancellationToken()
            self._phase = "executing"
            self._busy_detail = f"Running Verified Skill (0-LLM): {skill_path}..."
            self._last_skill_replay_error = None
            if (self._last_skill_replay or {}).get("skill_py_path") == skill_path:
                self._last_skill_replay = None

        def _worker() -> None:
            try:
                self.run_skill_sync(
                    skill_py_path=skill_path,
                    task_id=str(tid) if tid else None,
                    seed=seed,
                    skill_source_override=skill_source_override,
                )
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Skill replay failed: {exc}")
                    self._last_skill_replay_error = {"skill_py_path": skill_path, "detail": str(exc)}
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    self._busy = False
                    self._busy_detail = ""
                    self._cancel_token = None

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "skill_py_path": skill_path, "llm_calls": 0}

    def verify_multiseed_sync(
        self, *, seeds: Sequence[int] = (0, 1, 2), task_id: str | None = None,
        expected_source_sha256: str | None = None, expected_iter_index: int | None = None,
    ) -> dict[str, Any]:
        """Verify active policy across multiple seeds and promote `--no-ff` to `main` only if all pass."""
        with self._exec_lock:
            client, _, info, tools, _ = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            with self._state_lock:
                cur_idx = self._active_iter_idx
                if not (0 <= cur_idx < len(self._iterations)):
                    raise ValueError("No policy iteration available to verify across seeds.")
                revision = self._iterations[cur_idx]
                if ((expected_source_sha256 is not None and revision["source_sha256"] != expected_source_sha256)
                        or (expected_iter_index is not None and revision["iter_index"] != expected_iter_index)):
                    raise ValueError("Active revision changed. Select the revision and verify again.")
                src = str(revision["source"])
                tid = str(task_id or self._task_id)

            ast_res = check_mcp_policy_ast(src, allowed_tools=tool_names, entry_fn="run_policy", tools=tools)
            if not ast_res["compliant"]:
                raise RuntimeError(f"Policy failed AST gate: {ast_res['violations']}")

            seed_list = [int(s) for s in seeds]
            results: list[dict[str, Any]] = []
            latencies_ms: list[float] = []
            passed_seeds: list[int] = []
            for s in seed_list:
                if self._cancel_token is not None:
                    self._cancel_token.raise_if_cancelled()
                with self._state_lock:
                    self._busy_detail = f"Multi-Seed Verification: seed={s} ({len(results)+1}/{len(seed_list)})..."
                host_params = self._reset_backend_if_supported(client, tools, tid, s)
                t0 = time.monotonic()
                stage_lbl = f"Verify seed {s} ({len(results)+1}/{len(seed_list)})"
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=self._journal_path,
                    run_tag=f"mseed-s{s}",
                    max_calls=800,
                    cancel_token=self._cancel_token,
                    on_wire=self._emit_wire,
                    on_step_event=self._make_step_listener(stage_lbl),
                )
                self._begin_mcp_run(kind="multiseed_verify", label=stage_lbl, proxy=proxy, iter_index=cur_idx, seed=s)
                try:
                    ret_val, runtime_err = _execute_sandboxed_python(
                        src,
                        proxy,
                        entry_fn="run_policy",
                        params={**host_params, "task_id": tid, "command_prefix": f"mseed-s{s}", "seed": s},
                    )
                finally:
                    self._end_mcp_run()
                verify_res = _verify_outcome(client, tool_names, tid)
                wall_s = round(time.monotonic() - t0, 3)
                latencies_ms.append(wall_s * 1000.0)
                attr = classify_mcp_execution(ast_check=ast_res, proxy=proxy, verify_result=verify_res, runtime_error=runtime_err)
                ok = bool(verify_res.get("passed")) and (attr["layer"] == "none")
                if ok:
                    passed_seeds.append(s)
                results.append({"seed": s, "passed": ok, "wall_s": wall_s, "calls": len(proxy.methods), "detail": verify_res.get("detail", "")})

            all_passed = len(passed_seeds) == len(seed_list)
            promo: dict[str, Any] | None = None
            if passed_seeds:
                promo = self.kb.promote_verified_skill_to_main(
                    embodiment_id=self._active_embodiment_id(),
                    evidence_source=self._active_evidence_source(),
                    mcp_tools_sha256=self._mcp_tools_sha256,
                    urdf_sha256=self._active_urdf_sha(),
                    task_id=tid,
                    task_instruction=self._task_instruction,
                    policy_source=src,
                    verify_result={
                        "passed": True,
                        "detail": f"Multi-seed {len(passed_seeds)}/{len(seed_list)} PASS | p95={round(percentile(latencies_ms, 95.0)/1000.0, 2)}s",
                        "metrics": {"passed_seeds": len(passed_seeds), "total_seeds": len(seed_list), "p95_s": round(percentile(latencies_ms, 95.0)/1000.0, 3)},
                    },
                    verified_seeds=passed_seeds,
                    min_verified_seeds=len(seed_list),
                )
            summary = {
                "task_id": tid,
                "iter_index": revision["iter_index"],
                "source_sha256": digest(src),
                "evidence_source": info.get("evidence_source"),
                "seeds": seed_list,
                "passed_seeds": passed_seeds,
                "all_passed": all_passed,
                "p50_s": round(percentile(latencies_ms, 50.0) / 1000.0, 3),
                "p95_s": round(percentile(latencies_ms, 95.0) / 1000.0, 3),
                "results": results,
                "promotion": promo,
            }
            with self._state_lock:
                self._last_multiseed = summary
                if revision.get("source_sha256") == summary["source_sha256"]:
                    revision["seed_verification"] = summary
                self._phase = "verified" if all_passed else "attributed"
                self._log(
                    "VERIFY",
                    f"Multi-seed gate ({tid}): {len(passed_seeds)}/{len(seed_list)} PASS | p95={summary['p95_s']}s | "
                    f"stage={(promo or {}).get('stage', 'failed')}",
                )
            return summary

    def start_verify_multiseed_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        raw_seeds = body.get("seeds") or [0, 1, 2]
        seeds = [int(s) for s in raw_seeds][:5]
        tid = body.get("task_id")
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            self._busy = True
            self._cancel_token = CancellationToken()
            self._phase = "executing"
            self._busy_detail = f"Running {len(seeds)}-seed verification gate..."

        def _worker() -> None:
            try:
                self.verify_multiseed_sync(
                    seeds=seeds, task_id=str(tid) if tid else None,
                    expected_source_sha256=body.get("source_sha256"), expected_iter_index=body.get("iter_index"),
                )
            except ExecutionAbortedError as exc:
                with self._state_lock:
                    self._log("ABORT", f"Multi-seed verification stopped: {exc}")
                    self._phase = "aborted"
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Multi-seed verification failed: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    self._busy = False
                    self._busy_detail = ""
                    self._cancel_token = None

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "seeds": seeds}

    def optimize_speed_sync(self) -> dict[str, Any]:
        """Pareto Speed Refinement: streamline a passing policy using Profiler diagnostics and re-verify."""
        with self._exec_lock:
            client, _, info, tools, _ = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            with self._state_lock:
                cur_idx = self._active_iter_idx
                if not (0 <= cur_idx < len(self._iterations)):
                    raise ValueError("No policy iteration exists yet. Run Closed Loop first.")
                base_iter = self._iterations[cur_idx]
                base_ex = base_iter.get("execution") or {}
                if not base_ex.get("task_passed"):
                    raise ValueError("Speed optimization requires a currently PASSING policy iteration.")
                base_src = str(base_iter["source"])
                base_prof = base_ex.get("profile") or profile_mcp_trace(base_ex.get("mcp_trace") or [])
                base_wall_s = float(base_ex.get("wall_s") or 0.0)
                baseline = _revision_baseline(base_iter)

            prompt = "\n".join(
                [
                    "You are SIRA's Pareto Speed Refinement Optimizer.",
                    "The current Python policy ALREADY PASSES independent task verification.",
                    "Produce a cleaner, faster, smoother `def run_policy(mcp, params):` that maintains 100% accuracy and safety",
                    "(zero limit_refusal, zero duplicate non-idempotent calls) while minimizing total wall-clock time and redundant MCP calls.",
                    "",
                    format_mcp_tools_for_prompt(tools),
                    "",
                    f"CURRENT PASSING POLICY (wall={base_wall_s}s, calls={len(base_ex.get('methods') or [])}):",
                    "```python",
                    base_src,
                    "```",
                    "",
                    f"EXECUTION PROFILER REPORT:\n{json.dumps(base_prof, indent=2, ensure_ascii=False)}",
                    "",
                    "OPTIMIZATION GUIDELINES:",
                    _PLAN_EFFECTS,
                    "- Preserve reads that establish prerequisites or confirm action effects; remove only redundant reads.",
                    "- Where a motion tool accepts `steps`, use smooth minimal steps (e.g. 16-24 for transit, 18-24 for precision grasp/place) without losing accuracy.",
                    "- Keep all safety margins, workspace bounds, and non-idempotent reconciliation intact.",
                    "- Follow all AST sandbox rules (no imports, no leading underscores, no lambda). Return ONLY Python code.",
                ]
            )
            llm_rec, opt_src = self._invoke_llm_tracked(origin="speed_optimize", prompt=prompt, iter_index=len(self._iterations))
            ast_res = check_mcp_policy_ast(opt_src, allowed_tools=tool_names, entry_fn="run_policy")
            sub = analyze_policy_subroutines(opt_src, failure_codes=())
            with self._state_lock:
                idx = len(self._iterations)
                diff_txt = _compute_unified_diff(base_src, opt_src, f"iter_{cur_idx}", f"iter_{idx} (speed_opt)")
                self._iterations.append(
                    {
                        "iter_index": idx,
                        "label": f"iter_{idx} (speed_opt)",
                        "origin": "speed_optimize",
                        "revision_baseline": baseline,
                        "policy_id": f"trax_iter_{idx}",
                        "source": opt_src,
                        "source_sha256": digest(opt_src),
                        "unified_diff": diff_txt,
                        "ast_check": ast_res,
                        "subroutines": sub,
                        "llm_meta": llm_rec,
                        "execution": None,
                        "attribution": None,
                        "journal_entries": [],
                        "after_run_count": len(self._executed_runs),
                        "created_utc": _utc_hms(),
                    }
                )
                self._active_iter_idx = idx

            exec_iter = self._execute_sync(task_id=self._task_id)
            opt_ex = exec_iter.get("execution") or {}
            decision = evaluate_pareto_gate(
                {
                    "hard_checks": {"ast": True},
                    "accuracy": 1.0,
                    "p95_ms": base_wall_s * 1000.0,
                    "duplicate_non_idempotent": 0,
                    "unreconciled_unknown": 0,
                },
                {
                    "hard_checks": {"ast": bool((exec_iter.get("ast_check") or {}).get("compliant"))},
                    "accuracy": 1.0 if opt_ex.get("task_passed") else 0.0,
                    "p95_ms": float(opt_ex.get("wall_s") or 0.0) * 1000.0,
                    "duplicate_non_idempotent": 1 if opt_ex.get("duplicate_non_idempotent") else 0,
                    "unreconciled_unknown": 0 if opt_ex.get("queried_after_unknown", True) else 1,
                },
                min_speedup_pct=3.0,
            )
            with self._state_lock:
                exec_iter["pareto_decision"] = decision.to_dict()
                self._log("PARETO", f"Speed refinement iter_{exec_iter['iter_index']}: {decision.reason_code} — {decision.detail}")
            return exec_iter

    def start_optimize_speed_async(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            self._busy = True
            self._cancel_token = CancellationToken()
            self._phase = "iterating"
            self._busy_detail = "Pareto Speed Refinement: optimizing latency & redundant MCP calls..."

        def _worker() -> None:
            try:
                self.optimize_speed_sync()
            except ExecutionAbortedError as exc:
                with self._state_lock:
                    self._log("ABORT", f"Speed refinement stopped: {exc}")
                    self._phase = "aborted"
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._log("ERROR", f"Speed refinement failed: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    self._busy = False
                    self._busy_detail = ""
                    self._cancel_token = None

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "phase": "speed_optimize"}

    def get_kb_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            emb = self._active_embodiment_id() if self._server_info else None
            sha = self._mcp_tools_sha256 or None
            ev = self._active_evidence_source() if self._server_info else None
            urdf_sha = self._active_urdf_sha() or None
        return self.kb.snapshot(
            current_embodiment=emb,
            current_tools_sha=sha,
            current_evidence=ev,
            current_urdf_sha=urdf_sha,
            trace_stats=self.traces.stats(),
        )

    def rollback_to_commit(self, commit_sha: str) -> dict[str, Any]:
        with self._exec_lock:
            res = self.kb.rollback_policy_from_commit(commit_sha, self._task_id)
            src = res["source"]
            tool_names = [str(t["name"]) for t in self._discovered_tools]
            ast_res = check_mcp_policy_ast(src, allowed_tools=tool_names, entry_fn="run_policy")
            sub = analyze_policy_subroutines(src, failure_codes=())
            with self._state_lock:
                idx = len(self._iterations)
                prev_src = str(self._iterations[self._active_iter_idx]["source"]) if 0 <= self._active_iter_idx < len(self._iterations) else ""
                diff_txt = _compute_unified_diff(prev_src, src, f"iter_{self._active_iter_idx}", f"iter_{idx} (git_rollback)")
                self._iterations.append(
                    {
                        "iter_index": idx,
                        "label": f"iter_{idx} (rollback {res['from_commit'][:7]})",
                        "origin": "git_rollback",
                        "policy_id": f"trax_iter_{idx}",
                        "source": src,
                        "source_sha256": digest(src),
                        "unified_diff": diff_txt,
                        "ast_check": ast_res,
                        "subroutines": sub,
                        "llm_meta": None,
                        "execution": None,
                        "attribution": None,
                        "journal_entries": [],
                        "git_commit": res.get("new_commit"),
                        "after_run_count": len(self._executed_runs),
                        "created_utc": _utc_hms(),
                    }
                )
                self._active_iter_idx = idx
                self._log("GIT", f"Rolled back `{res['restored_file']}` from commit {res['from_commit'][:7]} -> iter_{idx}.")
            return {"rollback": res, "kb": self.get_kb_snapshot(), "state": self.get_state()}

    def _build_step_value_summary(self) -> dict[str, Any]:
        """Summarize quantitative progression across Explore -> Compile -> Verify -> Optimize -> 0-LLM Skill."""
        findings = self._exploration_findings
        explore_refusals = sum(len(f.get("limit_refusals") or []) for f in findings)
        explore_calls = sum(len(f.get("methods_called") or []) for f in findings)

        first_pass = next((it for it in self._iterations if (it.get("execution") or {}).get("task_passed")), None)
        opt_pass = next(
            (it for it in reversed(self._iterations) if it.get("origin") == "speed_optimize" and (it.get("execution") or {}).get("task_passed")),
            None,
        )
        ast_blocked = sum(1 for it in self._iterations if not (it.get("ast_check") or {}).get("compliant", True))
        first_wall = float((first_pass.get("execution") or {}).get("wall_s") or 0.0) if first_pass else None
        opt_wall = float((opt_pass.get("execution") or {}).get("wall_s") or 0.0) if opt_pass else None
        speedup_pct = (
            round(((first_wall - opt_wall) / first_wall) * 100.0, 1)
            if (first_wall and opt_wall and first_wall > 1e-6)
            else None
        )
        return {
            "explore_rounds_done": len(findings),
            "explore_mcp_calls": explore_calls,
            "explore_refusals_found": explore_refusals,
            "ast_blocked_iters": ast_blocked,
            "first_pass_iter": first_pass["iter_index"] if first_pass else None,
            "first_pass_wall_s": first_wall,
            "first_pass_calls": len((first_pass.get("execution") or {}).get("methods") or []) if first_pass else None,
            "optimized_iter": opt_pass["iter_index"] if opt_pass else None,
            "optimized_wall_s": opt_wall,
            "optimized_speedup_pct": speedup_pct,
            "last_skill_replay": self._last_skill_replay,
            "last_skill_replay_error": self._last_skill_replay_error,
            "last_multiseed": self._last_multiseed,
        }

    def _build_live_pipeline(self) -> list[dict[str, Any]]:
        discovered = len(self._discovered_tools)
        findings_done = len(self._exploration_findings)
        total_rounds = max(1, self._explore_rounds)
        iters = self._iterations
        active_it = iters[self._active_iter_idx] if 0 <= self._active_iter_idx < len(iters) else (iters[-1] if iters else None)
        pending_llm = self._pending_llm_call
        active_run = self._active_mcp_run

        disc_status = "done" if discovered > 0 else ("active" if self._busy else "pending")
        disc_detail = f"{discovered} tools · {len(self._discovered_resources)} resources" if discovered > 0 else (
            "Discovering MCP capabilities…" if self._busy else "Awaiting run"
        )

        if self._phase == "exploring":
            exp_status = "active"
            cur_r = (active_run or {}).get("round") or min(findings_done + 1, total_rounds)
            if pending_llm and str(pending_llm.get("origin") or "").startswith("explore"):
                exp_detail = f"Round {cur_r}/{total_rounds} · LLM drafting probe"
            elif active_run and active_run.get("kind") == "explore_probe":
                exp_detail = f"Round {cur_r}/{total_rounds} · {active_run['proxy'].call_count} MCP calls"
            else:
                exp_detail = f"Round {cur_r}/{total_rounds}"
        elif findings_done > 0:
            exp_status = "done"
            total_calls = sum(len(f.get("methods_called") or []) for f in self._exploration_findings)
            exp_detail = f"{findings_done}/{total_rounds} rounds · {total_calls} calls"
        elif iters:
            exp_status = "skipped"
            exp_detail = "Skipped"
        else:
            exp_status = "pending"
            exp_detail = f"{total_rounds} round{'s' if total_rounds != 1 else ''}"

        if self._phase in ("synthesizing", "iterating") or (
            pending_llm and not str(pending_llm.get("origin") or "").startswith("explore")
        ):
            syn_status = "active"
            orig = str((pending_llm or {}).get("origin") or "compile").replace("llm_", "")
            syn_detail = f"LLM {orig} (#{(pending_llm or {}).get('call_id', len(self._llm_calls) + 1)})"
        elif active_it is not None:
            ast_ok = bool((active_it.get("ast_check") or {}).get("compliant"))
            syn_status = "done" if ast_ok else "failed"
            syn_detail = f"Rev {active_it['iter_index']} · {'AST ok' if ast_ok else 'AST blocked'}"
        else:
            syn_status = "pending"
            syn_detail = "Pending exploration"

        ex = (active_it or {}).get("execution") if active_it else None
        if self._phase == "executing" or (active_run and active_run.get("kind") != "explore_probe"):
            exec_status = "active"
            if active_run:
                exec_detail = f"{active_run['label']} · {active_run['proxy'].call_count} calls"
            else:
                exec_detail = "Verifying outcome…"
        elif ex is not None:
            passed = bool(ex.get("task_passed"))
            exec_status = "done" if passed else "failed"
            exec_detail = (
                f"{'PASS' if passed else 'FAIL'} · {ex.get('wall_s', 0)}s · {len(ex.get('methods') or [])} calls"
            )
        else:
            exec_status = "pending"
            exec_detail = "Awaiting policy"

        return [
            {"id": "discover", "label": "1. MCP discovery", "status": disc_status, "detail": disc_detail},
            {"id": "explore", "label": "2. Physical explore", "status": exp_status, "detail": exp_detail},
            {"id": "synthesize", "label": "3. Policy synthesis", "status": syn_status, "detail": syn_detail},
            {"id": "execute", "label": "4. Governed execute", "status": exec_status, "detail": exec_detail},
        ]

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            emb = self._active_embodiment_id() if self._server_info else None
            sha = self._mcp_tools_sha256 or None
            ev = self._active_evidence_source() if self._server_info else None
            urdf_sha = self._active_urdf_sha() or None
            skills = self.kb.list_skills(
                current_embodiment=emb,
                current_tools_sha=sha,
                current_evidence=ev,
                current_urdf_sha=urdf_sha,
            )
            pending_llm: dict[str, Any] | None = None
            if self._pending_llm_call is not None:
                pending_llm = dict(self._pending_llm_call)
                if self._pending_llm_started_mono is not None:
                    pending_llm["elapsed_s"] = round(max(0.0, time.monotonic() - self._pending_llm_started_mono), 1)
            active_mcp_snap: dict[str, Any] | None = None
            if self._active_mcp_run is not None:
                run_proxy: GovernedMCPProxy = self._active_mcp_run["proxy"]
                active_mcp_snap = {
                    "kind": self._active_mcp_run["kind"],
                    "label": self._active_mcp_run["label"],
                    "iter_index": self._active_mcp_run.get("iter_index"),
                    "round": self._active_mcp_run.get("round"),
                    "seed": self._active_mcp_run.get("seed"),
                    "started_utc": self._active_mcp_run["started_utc"],
                    "elapsed_s": round(max(0.0, time.monotonic() - float(self._active_mcp_run["started_mono"])), 1),
                    "call_count": run_proxy.call_count,
                    "in_flight": run_proxy.snapshot_in_flight(),
                    "actions": list(run_proxy.trace[-40:]),
                    "limit_refusals_count": len(run_proxy.limit_refusals),
                    "non_idempotent_count": sum(run_proxy.non_idempotent_counts.values()),
                }
            return {
                "engine": "trax_mcp_agent_v2",
                "model_profile": self._model_profile.id,
                "next_step": self._next_step(),
                "stop_requested": bool(self._cancel_token and self._cancel_token.is_cancelled),
                "phase": self._phase,
                "busy": self._busy,
                "busy_detail": self._busy_detail,
                "stream_seq": self._stream_seq,
                "live_pipeline": self._build_live_pipeline(),
                "live_steps": self._snapshot_live_steps(),
                "task_id": self._task_id,
                "scenario_key": self._task_id,
                "task_instruction": self._task_instruction,
                "task_profiles": {k: v["label"] for k, v in DEFAULT_TASK_PROFILES.items()},
                "task_instructions": {k: v["instruction"] for k, v in DEFAULT_TASK_PROFILES.items()},
                "explore_rounds": self._explore_rounds,
                "mcp_endpoint": self._mcp_endpoint,
                "server_info": self._server_info,
                "mcp_tools_sha256": self._mcp_tools_sha256[:16],
                "kb_branch": self.kb.current_branch(),
                "discovered_tools_count": len(self._discovered_tools),
                "discovered_tools": [t.get("name") for t in self._discovered_tools],
                "discovered_resources_count": len(self._discovered_resources),
                "active_probe": (
                    {
                        "round": self._active_probe[0],
                        "actions": self._active_probe[1].trace.copy(),
                        "in_flight": self._active_probe[1].snapshot_in_flight(),
                    }
                    if self._active_probe is not None
                    else None
                ),
                "active_mcp_run": active_mcp_snap,
                "exploration_findings": list(self._exploration_findings),
                "iterations": list(self._iterations),
                "active_iter_index": self._active_iter_idx,
                "llm_calls": list(self._llm_calls),
                "pending_llm_call": pending_llm,
                "executed_runs": list(self._executed_runs),
                "last_verify": self._last_verify,
                "last_hitl_compile_report": self._last_hitl_compile_report,
                "step_value_summary": self._build_step_value_summary(),
                "available_skills": skills,
                "event_log": list(self._event_log),
            }

    def compile_and_verify_from_correction_sync(
        self,
        *,
        correction_id: str | None = None,
        verify_seeds: Sequence[int] = (0, 1),
        control_tasks: Sequence[str] = ("pick_and_place_zone",),
        max_repair_rounds: int = 2,
    ) -> dict[str, Any]:
        """Compile a revised 0-LLM skill from an unresolved HITL correction and verify unaided (0 interventions) across moved layouts & controls."""
        if not verify_seeds:
            raise ValueError("Select at least one verification layout")
        with self._exec_lock, ExitStack() as cleanup:
            active_client, _ = self._resolve_mcp_client()
            live_driver = getattr(active_client.local_server, "bound_driver", None)
            new_driver = getattr(live_driver, "new_verification_driver", None)
            if not callable(new_driver):
                raise ValueError("Correction replay requires a separate verification workcell")
            verification_driver = new_driver()
            if verification_driver is live_driver:
                raise ValueError("Verification workcell must be independent of execution")
            close = getattr(verification_driver, "close", None)
            if callable(close):
                cleanup.callback(close)
            target = (
                MCPClient(transport="local", local_server=build_driver_mcp_server(verification_driver)),
                "Correction verification workcell",
            )
            client, _, info, tools, _ = self._discover_mcp_sync(target)
            tool_names = [str(t["name"]) for t in tools]
            emb_id = self._active_embodiment_id()
            ev_src = info.get("evidence_source")
            identities = {emb_id, info.get("embodiment_id"), info.get("driver")}
            eligible = {DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT, DISPOSITION_CLARIFICATION_NEEDED}
            if correction_id:
                rec = self.corrections.get(correction_id)
            else:
                candidates = self.corrections.list_records(unresolved_only=True, limit=None)
                rec = next((r for r in candidates if r.embodiment_id in identities
                            and r.disposition in eligible and r.evidence_source == ev_src), None)
            if (rec is None or rec.resolved or rec.embodiment_id not in identities
                    or rec.evidence_source != ev_src or rec.disposition not in eligible):
                raise ValueError("No matching unresolved intervention for this verification workcell")
            needs_disturbed_replay = rec.disposition == DISPOSITION_ROBOT_RECOVERY_DEFECT or bool(
                rec.pre_intervention.get("interference_events")
            )
            interf_fn = getattr(verification_driver, "apply_physical_interference", None)
            if needs_disturbed_replay and not callable(interf_fn):
                raise ValueError("Required disturbance replay is unavailable on this workcell")
            if not {"reset_task", "verify_task"}.issubset(tool_names):
                raise ValueError("Verification requires seeded task reset and independent task verification")

            with self._state_lock:
                self._task_id = rec.task_id
                if rec.task_instruction:
                    self._task_instruction = rec.task_instruction
                elif rec.task_id in DEFAULT_TASK_PROFILES:
                    self._task_instruction = DEFAULT_TASK_PROFILES[rec.task_id]["instruction"]

                # Seed the baseline policy that required operator intervention so repair preserves working stages
                if rec.policy_source.strip() and not any(it.get("source_sha256") == rec.policy_sha256 for it in self._iterations):
                    base_ast = check_mcp_policy_ast(rec.policy_source, allowed_tools=tool_names, entry_fn="run_policy")
                    base_sub = analyze_policy_subroutines(rec.policy_source, failure_codes=("unexpected_human_intervention",))
                    prop = rec.pre_intervention.get("proposed_call") or {}
                    idx0 = len(self._iterations)
                    self._iterations.append(
                        {
                            "iter_index": idx0,
                            "label": f"iter_{idx0} (baseline_hitl_intervened)",
                            "origin": "hitl_baseline",
                            "policy_id": rec.policy_id or f"trax_iter_{idx0}",
                            "source": rec.policy_source,
                            "source_sha256": rec.policy_sha256 or digest(rec.policy_source),
                            "unified_diff": "",
                            "ast_check": base_ast,
                            "subroutines": base_sub,
                            "llm_meta": None,
                            "execution": {
                                "task_passed": False,
                                "host_runtime_status": "unexpected_human_intervention",
                                "human_interventions": 1,
                                "wall_s": 0.0,
                                "methods": [str(e.get("action") or "") for e in (rec.pre_intervention.get("trace_prefix") or [])],
                                "mcp_trace": list(rec.pre_intervention.get("trace_prefix") or []),
                                "limit_refusals": [],
                                "non_idempotent_counts": {},
                                "unknown_events_observed": 0,
                                "queried_after_unknown": True,
                                "return_value": {"proposed_before_takeover": prop},
                                "verify_result": {
                                    "passed": False,
                                    "detail": (
                                        f"Operator intervened ({rec.intervention.get('mode')}): policy proposed "
                                        f"{prop.get('tool')} toward {prop.get('inferred_zone_id') or prop.get('inferred_target_id')}, "
                                        f"operator selected {rec.intervention.get('selected_zone_id') or rec.intervention.get('selected_target_id')}."
                                    ),
                                    "metrics": {},
                                },
                                "evidence_source": ev_src,
                            },
                            "attribution": {
                                "layer": "policy",
                                "code": "unexpected_human_intervention",
                                "summary": (
                                    f"Human takeover required on `{rec.task_id}`: proposed "
                                    f"`{prop.get('inferred_zone_id') or prop.get('inferred_target_id')}` "
                                    f"instead of `{rec.intervention.get('selected_zone_id') or rec.intervention.get('selected_target_id')}`."
                                ),
                            },
                            "journal_entries": [],
                            "after_run_count": len(self._executed_runs),
                            "created_utc": _utc_hms(),
                        }
                    )
                    self._active_iter_idx = idx0

            max_rounds = max(1, min(3, int(max_repair_rounds)))
            cand_iter: dict[str, Any] = {}
            source = ""
            trials: list[dict[str, Any]] = []
            all_passed_unaided = False

            for round_idx in range(max_rounds):
                cand_iter = self._synthesize_sync(force_fresh=False, target=target)
                source = str(cand_iter["source"])
                ast_res = cand_iter["ast_check"]
                if not ast_res["compliant"]:
                    if round_idx + 1 == max_rounds:
                        report = {
                            "ok": False,
                            "correction_id": rec.correction_id,
                            "candidate_sha256": digest(source),
                            "resolved": False,
                            "detail": "Synthesized candidate failed AST sandbox preflight.",
                            "trials": [],
                        }
                        with self._state_lock:
                            self._last_hitl_compile_report = report
                        return report
                    continue

                trials = []
                all_passed_unaided = True

                # 1. Verify unaided on target task across original + moved/swapped object seeds
                for s in verify_seeds:
                    trial_res = self._run_unaided_verification_trial(
                        client,
                        tools,
                        tool_names,
                        source=source,
                        task_id=rec.task_id,
                        seed=int(s),
                        role="target_layout_seed" if int(s) == 0 else "moved_objects_seed",
                        expect_clarification=(rec.disposition == DISPOSITION_CLARIFICATION_NEEDED),
                    )
                    trials.append(trial_res)
                    if not trial_res["passed_unaided"]:
                        all_passed_unaided = False

                # 2. Verify non-regression on previously working control tasks (unaided)
                if rec.disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT):
                    for ctrl_tid in control_tasks:
                        if str(ctrl_tid) == rec.task_id:
                            continue
                        ctrl_res = self._run_unaided_verification_trial(
                            client,
                            tools,
                            tool_names,
                            source=source,
                            task_id=str(ctrl_tid),
                            seed=0,
                            role="control_preserved_pick",
                            expect_clarification=False,
                        )
                        trials.append(ctrl_res)
                        if not ctrl_res["passed_unaided"]:
                            all_passed_unaided = False

                # 3. Verify closed-loop robot self-correction under non-ideal physical disturbances when applicable
                if needs_disturbed_replay:
                    disturbance_profiles = (
                        (
                            "disturbed_bump_and_noise",
                            {
                                "sensor_noise": True,
                                "domain_randomization": True,
                                "arm_bump_on_approach": True,
                                "arm_slip_on_transit": "none",
                                "camera_occlusion": "none",
                            },
                        ),
                        (
                            "disturbed_slip_and_occlusion",
                            {
                                "sensor_noise": True,
                                "domain_randomization": True,
                                "arm_bump_on_approach": False,
                                "arm_slip_on_transit": "in_workspace",
                                "camera_occlusion": "transient",
                            },
                        ),
                    )
                    try:
                        for role_name, dist_cfg in disturbance_profiles:
                            configured = interf_fn(kind="configure_environment", params=dist_cfg)
                            if configured.get("ok") is not True:
                                raise ValueError(f"Required disturbance configuration failed: {configured}")
                            dist_res = self._run_unaided_verification_trial(
                                client,
                                tools,
                                tool_names,
                                source=source,
                                task_id=rec.task_id,
                                seed=0,
                                role=role_name,
                                expect_clarification=False,
                            )
                            dist_res["disturbance_profile"] = dist_cfg
                            trials.append(dist_res)
                            if not dist_res["passed_unaided"]:
                                all_passed_unaided = False
                    finally:
                        interf_fn(kind="reset_disturbances", params={})

                if all_passed_unaided:
                    break

                # Record failing trial diagnostics on cand_iter so next repair round fixes the exact seed failure
                first_fail = next((t for t in trials if not t["passed_unaided"]), trials[0])
                passed_cnt = sum(1 for t in trials if t["passed_unaided"])
                with self._state_lock:
                    cand_iter["execution"] = {
                        **first_fail,
                        "task_passed": False,
                        "host_runtime_status": "task_verification_failed",
                        "limit_refusals": first_fail.get("limit_refusals") or [],
                        "non_idempotent_counts": {},
                        "unknown_events_observed": 0,
                        "queried_after_unknown": True,
                        "evidence_source": ev_src,
                    }
                    cand_iter["attribution"] = {
                        "layer": "policy",
                        "code": "task_verification_failed",
                        "summary": (
                            f"Passed {passed_cnt}/{len(trials)} unaided trials; failed on {first_fail['task_id']} "
                            f"(seed={first_fail['seed']}, role={first_fail['role']}): "
                            f"return={json.dumps(first_fail.get('return_value'), ensure_ascii=False)} | "
                            f"verify={json.dumps(first_fail.get('verify_result'), ensure_ascii=False)}"
                        ),
                    }

            # Freeze the candidate before selecting a fresh layout. This verdict
            # is never fed back into the repair loop that produced the candidate.
            holdout = None
            if all_passed_unaided:
                holdout_seed = max(1, *map(int, verify_seeds)) + 1 + secrets.randbelow(1_000_000)
                holdout = self._run_unaided_verification_trial(
                    client, tools, tool_names, source=source, task_id=rec.task_id, seed=holdout_seed,
                    role="independent_acceptance", expect_clarification=rec.disposition == DISPOSITION_CLARIFICATION_NEEDED,
                )
                holdout["candidate_sha256"] = digest(source)
                all_passed_unaided = holdout["passed_unaided"]

            promo_info: dict[str, Any] | None = None
            if all_passed_unaided:
                if self.kb.current_branch() == "main":
                    self.kb.begin_session_branch(emb_id, rec.task_id)
                if rec.disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT):
                    promo_info = self.kb.promote_verified_skill_to_main(
                        embodiment_id=emb_id,
                        evidence_source=ev_src,
                        mcp_tools_sha256=self._mcp_tools_sha256,
                        urdf_sha256=self._active_urdf_sha(),
                        task_id=rec.task_id,
                        task_instruction=self._task_instruction,
                        policy_source=source,
                        verify_result=holdout["verify_result"],
                        verified_seeds=[*map(int, verify_seeds), holdout["seed"]],
                        min_verified_seeds=2,
                        human_interventions=0,
                    )
                summary_payload = {
                    "candidate_iter_index": cand_iter["iter_index"],
                    "candidate_sha256": digest(source),
                    "evidence_source": ev_src,
                    "all_passed_unaided": True,
                    "human_interventions": 0,
                    "online_llm_calls_during_replay": 0,
                    "trials": trials,
                    "holdout": holdout,
                    "promotion": promo_info,
                }
                self.corrections.mark_resolved(
                    rec.correction_id,
                    resolved_by_sha256=digest(source),
                    verification_summary=summary_payload,
                )
            report = {
                "ok": all_passed_unaided,
                "correction_id": rec.correction_id,
                "disposition": rec.disposition,
                "candidate_iter_index": cand_iter["iter_index"],
                "candidate_sha256": digest(source),
                "evidence_source": ev_src,
                "resolved": all_passed_unaided,
                "human_interventions": 0,
                "online_llm_calls_during_replay": 0,
                "trials": trials,
                "promotion": promo_info,
                "holdout": holdout,
            }
            with self._state_lock:
                cand_iter["execution"] = trials[0] if trials else None
                cand_iter["promotion"] = promo_info
                self._last_hitl_compile_report = report
                self._phase = "verified" if all_passed_unaided else "attributed"
                self._log(
                    "HITL",
                    f"Correction `{rec.correction_id}` -> iter_{cand_iter['iter_index']} unaided replay: "
                    f"{'RESOLVED (0 interventions)' if all_passed_unaided else 'UNRESOLVED'} ({len(trials)} trials).",
                )
            return report

    def _run_unaided_verification_trial(
        self,
        client: MCPClient,
        tools: Sequence[Mapping[str, Any]],
        tool_names: Sequence[str],
        *,
        source: str,
        task_id: str,
        seed: int,
        role: str,
        expect_clarification: bool,
    ) -> dict[str, Any]:
        if self._cancel_token:
            self._cancel_token.raise_if_cancelled()
        _, reply, _ = client.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": task_id, "seed": seed}})
        reset = _extract_mcp_payload(reply)
        if ((reply.get("result") or {}).get("isError") or not isinstance(reset, Mapping) or reset.get("status") != "reset"
                or reset.get("ok") is False or reset.get("task_id") != task_id or reset.get("seed") != seed):
            raise ValueError(f"Verification host did not confirm reset for {task_id}, seed {seed}")
        t0 = time.monotonic()
        proxy = GovernedMCPProxy(
            client,
            tools,
            journal_path=self._journal_path,
            run_tag=f"hitl-verify-{task_id}-s{seed}-{time.time_ns()}",
            max_calls=800,
            cancel_token=self._cancel_token,
            on_wire=self._emit_wire,
        )
        ret_val, runtime_err = _execute_sandboxed_python(
            source,
            proxy,
            entry_fn="run_policy",
            params={"task_id": task_id, "seed": seed},
        )
        wall_s = round(time.monotonic() - t0, 3)
        if expect_clarification:
            asked = isinstance(ret_val, Mapping) and str(ret_val.get("status") or "") in (
                "clarification_required",
                "paused_for_operator",
            )
            read_only = {t["name"] for t in tools if (t.get("annotations") or {}).get("readOnlyHint") is True}
            no_guess_motion = all(name in read_only for name in proxy.methods)
            asked_before_motion = asked and no_guess_motion and runtime_err is None
            passed_unaided = False
            verify_res: dict[str, Any] = {
                "task_id": task_id,
                "passed": False,
                "detail": "Clarification requires a verified outcome after binding" if asked_before_motion
                          else "Policy failed to request clarification before motion",
                "metrics": {"clarification_resumption_verified": False},
            }
            raw_cands = list(ret_val.get("candidates") or ret_val.get("options") or []) if isinstance(ret_val, Mapping) else []
            cand_ids = [
                str(c.get("id") or c.get("object_id") if isinstance(c, Mapping) else c).strip()
                for c in raw_cands
                if str(c.get("id") or c.get("object_id") if isinstance(c, Mapping) else c).strip()
            ]
            if asked_before_motion and cand_ids and "verify_task" in tool_names:
                chosen_cand = cand_ids[0] if role == "independent_acceptance" else cand_ids[-1]
                ret_val2, runtime_err2 = _execute_sandboxed_python(
                    source,
                    proxy,
                    entry_fn="run_policy",
                    params={
                        "task_id": task_id,
                        "seed": seed,
                        "operator_clarification": {
                            "request_id": "verify-clar-1",
                            "selected_option": chosen_cand,
                            "confirmed_target_id": chosen_cand,
                            "authoritative_scene_state": False,
                        },
                        "target_object_id": chosen_cand,
                    },
                )
                ret_val = {"phase1_clarification": ret_val, "phase2_resumed": ret_val2}
                runtime_err = runtime_err2
                v2 = _verify_outcome(client, tool_names, task_id)
                placed_id = (v2.get("metrics") or {}).get("placed_id") if isinstance(v2.get("metrics"), Mapping) else None
                ast_ok = {"compliant": True, "violations": []}
                attr2 = classify_mcp_execution(ast_check=ast_ok, proxy=proxy, verify_result=v2, runtime_error=runtime_err2)
                target_matched = str(placed_id) == chosen_cand
                passed_unaided = bool(v2.get("passed")) and target_matched and (attr2["layer"] == "none")
                verify_res = {
                    **v2,
                    "passed": passed_unaided,
                    "detail": (
                        f"Asked without guessing, then executed confirmed `{chosen_cand}`: {v2.get('detail', '')}"
                        if passed_unaided
                        else f"Clarification resumption failed for `{chosen_cand}`: {v2.get('detail', '')}"
                    ),
                    "metrics": {**(dict(v2.get("metrics") or {})), "clarification_resumption_verified": passed_unaided},
                }
                wall_s = round(time.monotonic() - t0, 3)
        else:
            verify_res = _verify_outcome(client, tool_names, task_id)
            ast_ok = {"compliant": True, "violations": []}
            attr = classify_mcp_execution(ast_check=ast_ok, proxy=proxy, verify_result=verify_res, runtime_error=runtime_err)
            passed_unaided = bool(verify_res.get("passed")) and (attr["layer"] == "none")

        return {
            "role": role,
            "task_id": task_id,
            "seed": seed,
            "task_passed": passed_unaided,
            "passed_unaided": passed_unaided,
            "human_interventions": 0,
            "online_llm_calls": 0,
            "wall_s": wall_s,
            "methods": list(proxy.methods),
            "mcp_trace": list(proxy.trace[-12:]),
            "limit_refusals": list(proxy.limit_refusals),
            "return_value": ret_val,
            "runtime_error": runtime_err,
            "verify_result": verify_res,
        }

    def start_compile_from_corrections_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            try:
                self._model_profile = self._resolve_run_model(body.get("model_profile"))
            except ValueError as exc:
                return {"status": "unavailable", "detail": str(exc)}
            corr_id = str(body.get("correction_id") or "").strip() or None
            raw_seeds = body.get("verify_seeds")
            seeds = [int(s) for s in raw_seeds] if isinstance(raw_seeds, Sequence) and not isinstance(raw_seeds, (str, bytes)) else [0, 1]
            raw_ctrl = body.get("control_tasks")
            ctrls = [str(c) for c in raw_ctrl] if isinstance(raw_ctrl, Sequence) and not isinstance(raw_ctrl, (str, bytes)) else ["pick_and_place_zone"]
            self._cancel_token = CancellationToken()
            self._busy = True
            self._compiling_offline = True
            self._phase = "synthesizing"
            self._busy_detail = "Compiling HITL correction into 0-LLM skill & verifying unaided across moved layouts..."

        def _worker() -> None:
            try:
                self.compile_and_verify_from_correction_sync(
                    correction_id=corr_id,
                    verify_seeds=seeds,
                    control_tasks=ctrls,
                )
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._last_hitl_compile_report = {"ok": False, "resolved": False, "correction_id": corr_id,
                                                      "detail": str(exc), "trials": []}
                    self._log("ERROR", f"HITL skill compilation failed: {exc}")
                    self._phase = "idle"
            finally:
                with self._state_lock:
                    if self._cancel_token and self._cancel_token.is_cancelled:
                        self._phase = "aborted"
                    self._cancel_token = None
                    self._compiling_offline = False
                    self._busy = False
                    self._busy_detail = ""

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "started", "phase": "synthesizing"}

TraxAgentEngine = SiraAgentEngine
