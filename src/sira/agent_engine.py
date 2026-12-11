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
from .embodied_world import EmbodiedWorld
from .episode_state import EpisodeBlackboard
from .evolution_engine import EvolutionEngine, EvolutionOutcome
from .execution_evidence import ExecutionEvidence, TriPathRouter
from .governed_runtime import GovernedRuntime
from .objective import Objective, OperationalSLOs, VariationEnvelope
from .hitl import (
    CorrectionStore,
    DISPOSITION_CLARIFICATION_NEEDED,
    DISPOSITION_ROBOT_RECOVERY_DEFECT,
    DISPOSITION_SKILL_DEFECT,
)
from .knowledge_base import AuditTraceStore, ExecutableKnowledgeBase
from .model_profiles import ModelAvailability, ModelProfile, discover_profiles, load_profile, model_groups
from .llm import cancellable_call, make_live_llm_fn
from .mcp_protocol import (
    HARNESS_ONLY_TOOLS,
    McpClient,
    McpServer,
    MCP_PROTOCOL_VERSION,
    build_driver_mcp_server,
    compute_mcp_tools_sha256,
    filter_policy_visible_tools,
    format_mcp_tools_for_prompt,
)
from .online_controller import (
    OnlineEpisodeConfig,
    OnlineEpisodeController,
    TurnObservation,
    TurnPromptContext,
    discover_mcp_tools,
)
from .probing import analyze_policy_subroutines
from .robo_std import ROBO_STD_API_SUMMARY
from .self_audit import (
    build_causal_episode_digest,
    evaluate_behavioral_acceptance,
    evaluate_pareto_gate,
    extract_empirical_tool_ledger,
    percentile,
    profile_mcp_trace,
    rank_offline_repair_candidate,
    summarize_failed_iteration_regression,
    summarize_physical_execution_events,
)
from .sandbox import (
    CancellationToken,
    ExecutionAbortedError,
    FORBIDDEN_CALLS as _FORBIDDEN_CALLS,
    GovernedMcpProxy,
    GovernedSkillInvoker,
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
    "wasting steps returning home between every step; when the task permits returning to home at "
    "completion (rather than holding a terminal posture aloft), reserve budget to return home cleanly."
)


def _filter_tool_arguments(
    tools: Sequence[Mapping[str, Any]] | None,
    tool_name: str,
    candidate_args: Mapping[str, Any],
) -> dict[str, Any]:
    """Filter optional harness arguments against a tool's declared MCP inputSchema."""
    if not tools:
        return dict(candidate_args)
    spec = next((t for t in tools if isinstance(t, Mapping) and str(t.get("name") or "") == tool_name), None)
    if not isinstance(spec, Mapping):
        return dict(candidate_args)
    schema = spec.get("inputSchema")
    if not isinstance(schema, Mapping):
        return dict(candidate_args)
    if schema.get("additionalProperties") is True:
        return dict(candidate_args)
    props = schema.get("properties")
    if isinstance(props, Mapping):
        return {k: v for k, v in candidate_args.items() if k in props}
    return dict(candidate_args)


def _verify_outcome(client, tool_names, task_id, tools=None):
    unavailable = {"passed": False, "status": "unverified", "verifier_unavailable": True, "metrics": {}}
    if "verify_task" not in tool_names:
        return {**unavailable, "detail": "No verifier exposed"}
    try:
        verify_args = _filter_tool_arguments(tools, "verify_task", {"task_id": task_id})
        _, response, _ = client.rpc("tools/call", {"name": "verify_task", "arguments": verify_args})
        if response.get("error") or (response.get("result") or {}).get("isError"):
            raise ValueError("Host reported a verifier error")
        result = _extract_mcp_payload(response)
        if not isinstance(result, Mapping) or not isinstance(result.get("passed"), bool):
            raise ValueError("Verifier did not return a boolean passed field")
        return dict(result)
    except Exception as exc:
        return {**unavailable, "detail": str(exc)}


class BackendResetError(RuntimeError):
    """Raised when the harness reset_task / reset_scenario endpoint fails or mismatches episode identity."""


def _iteration_is_promotable(iteration: Mapping[str, Any]) -> bool:
    """Only autonomous LLM-synthesized or provenance-verified resume iterations may promote to EKB main."""
    origin = str(iteration.get("origin") or "").strip().lower()
    if not origin or origin == "manual_edit" or "manual" in origin:
        return False
    return bool(iteration.get("llm_meta")) or origin.startswith("resume:")


def _diagnostic_only_promotion(reason: str) -> dict[str, Any]:
    """Interactive single-step paths stage candidates on the session branch but NEVER publish EKB `main`.

    `docs/self-improvement.md` §2 fixes ONE promotion entry: `EvolutionEngine` (Six-Primitive trunk) plus the
    HITL correction distillation that replays unaided through the same governed kernel. Legacy console steps
    keep their diagnostics and Git session-branch history, so no weaker gate can mint a Stage-2 skill.
    """
    return {"promoted": False, "stage": "diagnostic_only", "reason": reason}


def _governed_pass(proxy: GovernedMcpProxy, verify_res: Mapping[str, Any], attr: Mapping[str, Any]) -> bool:
    """Stage-2-equivalent pass conjunction (`GovernedRuntime.execute_episode`).

    No verification path may mint an EKB `main` skill under a weaker gate than the frozen Stage-2 kernel.
    """
    return (
        bool(verify_res.get("passed"))
        and attr.get("layer") == "none"
        and len(proxy.schema_key_misses) == 0
        and int(proxy.duplicate_non_idempotent_count) == 0
        and not (proxy.pending_unknown or (proxy.unknown_events_observed > 0 and not proxy.queried_after_unknown))
        and not proxy.acted_after_perception_block
        and not bool(verify_res.get("infra_failure"))
    )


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


def _compact_prompt_json(obj: Any, *, max_chars: int = 5000) -> str:
    """Serialize JSON compactly for prompts, stripping redundant per-camera pixel arrays when oversized."""
    txt = json.dumps(obj, ensure_ascii=False, default=str)
    if len(txt) <= max_chars:
        return json.dumps(obj, indent=2, ensure_ascii=False, default=str)[:max_chars]

    def _strip(val: Any) -> Any:
        if isinstance(val, Mapping):
            out: dict[str, Any] = {}
            for k, v in val.items():
                if k in ("projected_bboxes_by_cam", "provenance_sources", "mean_lab", "supporting_observations"):
                    continue
                out[k] = _strip(v)
            return out
        if isinstance(val, list):
            return [_strip(x) for x in val[:16]]
        return val

    trimmed = json.dumps(_strip(obj), ensure_ascii=False, default=str)
    if len(trimmed) > max_chars:
        return trimmed[: max_chars - 32] + f"... [truncated {len(trimmed) - max_chars} chars]"
    return trimmed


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
        resolve_mcp_client: Callable[[], tuple[McpClient, str]],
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
        self._active_probe: tuple[int, GovernedMcpProxy] | None = None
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

    def _interactive_proxy(self, client: McpClient, tools: Sequence[Mapping[str, Any]], run_tag: str, stage_label: str,
                           *, max_calls: int = 800, capture_probe_results: bool = False) -> GovernedMcpProxy:
        return GovernedMcpProxy(
            client, tools, journal_path=self._journal_path, run_tag=run_tag, max_calls=max_calls,
            capture_probe_results=capture_probe_results, cancel_token=self._cancel_token,
            on_wire=self._emit_wire, on_step_event=self._make_step_listener(stage_label),
        )

    def _begin_mcp_run(
        self,
        *,
        kind: str,
        label: str,
        proxy: GovernedMcpProxy,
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
        client: McpClient,
        resources: Sequence[Mapping[str, Any]],
        tag: str,
        *,
        max_views: int = 1,
    ) -> list[Path]:
        """Read standard `sira://cameras/*` MCP image resources during offline exploration/synthesis."""
        if self._llm_fn is not None or self._model_profile.provider != "codex_cli":
            return []
        cam_res = [
            r
            for r in resources
            if str(r.get("uri") or "").startswith(("sira://cameras/", "trax://cameras/"))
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

    def _discover_mcp_sync(self, target: tuple[McpClient, str] | None = None) -> tuple[McpClient, str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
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
            tools_sha = compute_mcp_tools_sha256(tools, exclude_harness_tools=True)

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
    def _read_initial_observation(client: McpClient, tools: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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

    def _reset_backend_if_supported(
        self,
        client: McpClient,
        tools: Sequence[Mapping[str, Any]],
        task_id: str,
        seed: int,
        *,
        strict: bool = True,
        require_episode_identity: bool = False,
    ) -> dict[str, Any]:
        if self._cancel_token:
            self._cancel_token.raise_if_cancelled()
        names = {str(t.get("name")) for t in tools}
        if "reset_task" in names:
            reset_args = _filter_tool_arguments(tools, "reset_task", {"task_id": task_id, "seed": seed})
            if require_episode_identity and ("task_id" not in reset_args or "seed" not in reset_args):
                raise BackendResetError(
                    f"reset_task schema lacks explicit task_id/seed arguments required for independent replay ({sorted(reset_args)})"
                )
            _, resp, _ = client.rpc("tools/call", {"name": "reset_task", "arguments": reset_args})
            if resp.get("error") or (resp.get("result") or {}).get("isError"):
                err_msg = resp.get("error") or (resp.get("result") or {}).get("content")
                self._log("RESET", f"reset_task({task_id}, seed={seed}) failed: {err_msg}")
                if strict or require_episode_identity:
                    raise BackendResetError(f"reset_task({task_id}, seed={seed}) failed: {err_msg}")
                return {}
            payload = _extract_mcp_payload(resp)
            if require_episode_identity and not isinstance(payload, Mapping):
                raise BackendResetError(f"reset_task({task_id}, seed={seed}) did not return an episode identity mapping")
            if isinstance(payload, Mapping):
                p_stat = str(payload.get("status") or "").strip().lower()
                if payload.get("ok") is False or p_stat in ("error", "failed", "unavailable"):
                    err_msg = payload.get("error") or payload.get("detail") or p_stat or "reset_failed"
                    self._log("RESET", f"reset_task({task_id}, seed={seed}) rejected: {err_msg}")
                    if strict or require_episode_identity:
                        raise BackendResetError(f"reset_task({task_id}, seed={seed}) rejected: {err_msg}")
                    return {}
                if require_episode_identity and (payload.get("task_id") is None or payload.get("seed") is None):
                    raise BackendResetError(
                        f"reset_task({task_id}, seed={seed}) omitted positive episode identity acknowledgement (task_id/seed)"
                    )
                if require_episode_identity and payload.get("task_id") is not None and str(payload["task_id"]) != str(task_id):
                    msg = f"reset_task episode mismatch: expected task_id={task_id!r}, got {payload.get('task_id')!r}"
                    self._log("RESET", msg)
                    raise BackendResetError(msg)
                if require_episode_identity and payload.get("seed") is not None and int(payload["seed"]) != int(seed):
                    msg = f"reset_task seed mismatch: expected seed={int(seed)}, got {payload.get('seed')!r}"
                    self._log("RESET", msg)
                    raise BackendResetError(msg)
                if isinstance(payload.get("policy_params"), Mapping):
                    return dict(payload["policy_params"])
        elif "reset_scenario" in names:
            if require_episode_identity:
                raise BackendResetError(
                    f"Host exposes reset_scenario without episode-scoped reset_task({task_id}, seed={seed})"
                )
            scen_args = _filter_tool_arguments(tools, "reset_scenario", {"preset": "default"})
            _, resp, _ = client.rpc("tools/call", {"name": "reset_scenario", "arguments": scen_args})
            if strict and (resp.get("error") or (resp.get("result") or {}).get("isError")):
                raise BackendResetError(f"reset_scenario failed: {resp.get('error') or resp.get('result')}")
        elif require_episode_identity:
            raise BackendResetError(
                f"Host exposes no reset_task capability for independent multi-seed/regression replay ({task_id}, seed={seed})"
            )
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
                "prompt_chars": len(prompt), "raw_response": raw_resp, "response_chars": len(raw_resp),
                "extracted_source": source, "extracted_sha256": digest(source),
                **({"knowledge_retrieval": self.kb.last_retrieval_receipt} if getattr(self.kb, "last_retrieval_receipt", None) else {}),
            }
            self._llm_calls.append(rec)
            self.traces.append_llm_call(rec)
            self._log("LLM", f"Call #{rec['call_id']} ({origin}) returned {rec['response_chars']} chars in {rec['wall_s']}s.")
        return rec, source

    def _build_explore_prompt(self, *, round_idx: int, total_rounds: int, tools: Sequence[Mapping[str, Any]], obs: Mapping[str, Any], prior_findings: Sequence[Mapping[str, Any]]) -> str:
        tool_doc = format_mcp_tools_for_prompt(tools)
        kb_block = self.kb.render_prompt_knowledge_block(
            embodiment_id=self._active_embodiment_id(), mcp_tools_sha256=self._mcp_tools_sha256,
            evidence_source=self._active_evidence_source(), current_task_id=self._task_id,
            current_task_instruction=self._task_instruction, current_tools=tools,
        )
        prior_txt = _compact_prompt_json(list(prior_findings), max_chars=4500) if prior_findings else "(none yet)"
        survey_block = ""
        if len(self._seed_observation_survey) > 1:
            survey_block = (
                "CROSS-SEED INITIAL OBSERVATION SURVEY (note layout/instance diversity across seeds — never hardcode a single seed):\n"
                + _compact_prompt_json(self._seed_observation_survey, max_chars=3500)
            )
        focus = (
            "CALIBRATION FOCUS (Round 1 — Read-Only Sensor & Spatial Schema Inspection): "
            "Identify the earliest uncertain prerequisite of the requested task across available sensors, "
            "and query the discovered read-only robot-state and spatial perception tools to inspect exact return schemas, "
            "coordinate frames, cursor revisions, and perceptual abstention statuses (`status` / `decision` == `'unknown'`). "
            "Never assume unmeasured geometry or invent dictionary keys absent from each tool's declared `returns={...}`."
            if round_idx == 1 else
            "CALIBRATION FOCUS (Round 2 — Reversible Actuation & Step-Budget Calibration): "
            "Execute one minimal, reversible physical primitive followed by `go_home` (when available) so SIRA empirically "
            "measures real `physical_steps` (`step_id` / `remaining_steps` delta) per tool, exact return dictionary keys, "
            "and measured post-action state deltas versus command acknowledgements."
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
                ROBO_STD_API_SUMMARY,
                *([f"GOVERNED KNOWLEDGE BASE (Runtime FACTS + FORBIDDEN + Contract-Valid Skills):\n{kb_block}", ""] if kb_block else []),
                f"TARGET TASK ({self._task_id}):\n{self._task_instruction}",
                "",
                *([survey_block, ""] if survey_block else []),
                f"LIVE OBSERVATION BEFORE ROUND {round_idx}:\n{_compact_prompt_json(obs, max_chars=4500)}",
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
            harness_tool_names = [str(t["name"]) for t in tools]
            policy_tools = filter_policy_visible_tools(tools)
            policy_tool_names = [str(t["name"]) for t in policy_tools]
            self._log(
                "MCP",
                f"Discovered {len(policy_tools)} policy MCP tools (+{len(tools) - len(policy_tools)} harness) & {len(resources)} resources on {info.get('name', ep_label)} ({ep_label}).",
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
            if len(seed_seq) > 1 and "reset_task" in harness_tool_names:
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
                    tools=policy_tools,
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
                ast_res = check_mcp_policy_ast(probe_src, allowed_tools=policy_tool_names, entry_fn="run_probe", tools=policy_tools)
                if not ast_res["compliant"]:
                    probe_fix_prompt = "\n".join(
                        [
                            "Your diagnostic probe failed SIRA's AST / MCP schema preflight check.",
                            f"VIOLATIONS:\n{json.dumps(ast_res['violations'], indent=2)}",
                            "",
                            f"{format_mcp_tools_for_prompt(policy_tools)}\n\n{ROBO_STD_API_SUMMARY}",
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
                    ast_res = check_mcp_policy_ast(probe_src, allowed_tools=policy_tool_names, entry_fn="run_probe", tools=policy_tools)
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
                proxy = self._interactive_proxy(client, policy_tools, f"probe-r{r}", stage_lbl, max_calls=35, capture_probe_results=True)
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
                    tools=policy_tools,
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

    def _build_compile_prompt(self, *, tools: Sequence[Mapping[str, Any]], obs: Mapping[str, Any], prev_iter: Mapping[str, Any] | None, negative_history: Sequence[str], reverted_regressions: Sequence[str] = ()) -> tuple[str, str]:
        from .self_audit import project_verifier_feedback_for_model, scrub_model_visible_text
        tool_doc = format_mcp_tools_for_prompt(tools)
        kb_block = self.kb.render_prompt_knowledge_block(
            embodiment_id=self._active_embodiment_id(), mcp_tools_sha256=self._mcp_tools_sha256,
            evidence_source=self._active_evidence_source(), current_task_id=self._task_id,
            current_task_instruction=self._task_instruction, current_tools=tools,
        )
        hitl_block = self.corrections.render_prompt_corrections_block(embodiment_id=self._active_embodiment_id(), task_id=self._task_id)
        if self._exploration_findings:
            per_r = max(1200, 5500 // len(self._exploration_findings))
            findings_txt = "\n".join(_compact_prompt_json(f, max_chars=per_r) for f in self._exploration_findings)
        else:
            findings_txt = "(no exploration rounds run yet)"
        prior_traces: list[Sequence[Mapping[str, Any]]] = list(self._empirical_probe_traces)
        for it_hist in self._iterations:
            ex_hist = it_hist.get("execution") or {}
            tr_hist = ex_hist.get("mcp_trace")
            if isinstance(tr_hist, list) and tr_hist:
                prior_traces.append(tr_hist)
        empirical_ledger = extract_empirical_tool_ledger(prior_traces) if prior_traces else {}
        ledger_block = (
            "EMPIRICAL TOOL STEP-BUDGET & OUTPUT-KEY LEDGER (measured directly on host — DO NOT guess step costs or output keys):\n"
            + _compact_prompt_json(empirical_ledger, max_chars=4000)
            if empirical_ledger.get("tools")
            else ""
        )
        survey_block = (
            "CROSS-SEED INITIAL OBSERVATION SURVEY (handle layout/object diversity dynamically across seeds):\n"
            + _compact_prompt_json(self._seed_observation_survey, max_chars=3500)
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
                    ROBO_STD_API_SUMMARY,
                    *([f"GOVERNED KNOWLEDGE BASE (Runtime FACTS + FORBIDDEN + Contract-Valid Skills):\n{kb_block}", ""] if kb_block else []),
                    *([hitl_block, ""] if hitl_block else []),
                    f"TASK ({self._task_id}):\n{self._task_instruction}",
                    "",
                    *([survey_block, ""] if survey_block else []),
                    f"CURRENT OBSERVATION:\n{_compact_prompt_json(obs, max_chars=4500)}",
                    "",
                    *([ledger_block, ""] if ledger_block else []),
                    f"STAGE-1 EMPIRICAL EXPLORATION FINDINGS:\n{findings_txt}",
                    "",
                    "REQUIREMENTS:",
                    "- Define `def run_policy(mcp, params):` returning a dict `{'status': 'completed', ...}`.",
                    "- Call MCP tools directly as `mcp.<tool_name>(...)` (never store or wrap `mcp.<tool_name>` method references inside dicts/variables) and read ONLY keys declared in each tool's `returns={...}` (`outputSchema`) or recorded in the Empirical Ledger above.",
                    "- Ground loop continuation and step budgets in measured `budget_steps_avg` / `budget_steps_max` (live `remaining_steps` delta; do NOT confuse `phys_steps_*` substeps with `remaining_steps`) from the Empirical Ledger.",
                    "- Respect perceptual abstention (check `decision == 'unknown'` or `status == 'unknown'` ONLY when `decision` or `status` is declared in that tool's `returns={...}`) and cursor revisions: never read undeclared keys on actuation/preview receipts (`ok`, `status`), never fabricate unmeasured coordinates, and verify physical outcomes via measured sensor/spatial state deltas rather than command acknowledgements alone.",
                    "- Keep the policy concise, modular, and deterministic (target <= 160 lines): use pre-injected `math` and `robo.*` helpers directly instead of reimplementing vector/SE(3) math.",
                    _PLAN_EFFECTS,
                    "- Respect host-reported operating limits and read live state through discovered tools.",
                    *(
                        [
                            "- Structure stages to be state-guarded and re-entrant, honoring `(params.get('hitl_resume') or {}).get('committed_non_idempotent_tools')`."
                        ]
                        if hitl_block
                        else []
                    ),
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
            passing_s = [f"{s.get('task_id')}:s{s.get('seed')}" for s in mseed_diag if s.get("passed")]
            failing_entries = [s for s in mseed_diag if not s.get("passed")]
            failing_s = [f"{s.get('task_id')}:s{s.get('seed')}" for s in failing_entries]
            per_budget = max(1800, 12000 // max(1, len(failing_entries)))
            entry_lines = [
                f"  - {e.get('task_id')}:s{e.get('seed')} ({e.get('kind')}): "
                f"{json.dumps(e, ensure_ascii=False, default=str)[:per_budget]}"
                for e in failing_entries
            ]
            mseed_block = (
                f"- Cross-Seed / Regression Gate-2 Matrix (PASSING={passing_s} MUST NOT REGRESS; diagnose and fix ALL FAILING={failing_s}):\n"
                + "\n".join(entry_lines)
            )
        git_diff_main = self.kb.git_diff_against_main(pathspec="policies/", max_chars=2500)
        diff_block = (
            f"- Git Diff vs Last Promoted `main` (`git diff main..HEAD -- policies/`):\n```diff\n{git_diff_main}\n```"
            if git_diff_main
            else ""
        )
        prompt = "\n".join(
            [
                "You are SIRA's Offline Policy Repair Engine. Formulate a precise root-cause repair grounded in the",
                "Behavioral Acceptance Verdict, Empirical Step-Budget Ledger, Git Diff, and Full-Episode Causal Digest below.",
                "Preserve working stages and passing-seed behaviors while patching ONLY the diagnosed failing subroutine(s); if the policy",
                "has grown > 250 lines, wastes step budget on redundant moves, or reimplements `robo.*` math by hand, streamline it using `robo.*`.",
                "",
                tool_doc,
                "",
                ROBO_STD_API_SUMMARY,
                *([f"GOVERNED KNOWLEDGE BASE (Runtime FACTS + FORBIDDEN + Contract-Valid Skills):\n{kb_block}", ""] if kb_block else []),
                *([hitl_block, ""] if hitl_block else []),
                f"TASK ({self._task_id}):\n{self._task_instruction}",
                "",
                *([survey_block, ""] if survey_block else []),
                *([ledger_block, ""] if ledger_block else []),
                f"STAGE-1 EXPLORATION FINDINGS:\n{findings_txt}",
                "",
                _PLAN_EFFECTS,
                f"CURRENT OBSERVATION:\n{_compact_prompt_json(obs, max_chars=3500)}",
                "PREVIOUS ITERATION FAILURE & ACCEPTANCE DIAGNOSTICS:",
                f"- 4-Layer Attribution: layer={attr.get('layer')} code={attr.get('code')} ({attr.get('summary')})",
                f"- Behavioral Acceptance Gate Verdict: {json.dumps(beh_acc, ensure_ascii=False)}",
                f"- Policy-reported outcome (self-report): {json.dumps(ex.get('return_value'), ensure_ascii=False, default=str)[:4500]}",
                f"- Independent Verifier: {json.dumps(project_verifier_feedback_for_model(ex.get('verify_result')), ensure_ascii=False)}",
                f"- Backend Limit Refusals: {json.dumps(ex.get('limit_refusals') or [], ensure_ascii=False)}",
                f"- Non-idempotent calls: {json.dumps(ex.get('non_idempotent_counts') or {})} | unknown={ex.get('unknown_events_observed')} | reconciled={ex.get('queried_after_unknown')}",
                *([mseed_block] if mseed_block else []),
                *([diff_block] if diff_block else []),
                f"- Full-Episode Causal Diagnostic Digest (all anomalies, tail calls, actuation timeline & step budget):\n{json.dumps(causal_digest, ensure_ascii=False, default=str)[:12000]}",
                f"- AST Subroutine Scope & Freeze Guidance: {json.dumps(sub, ensure_ascii=False)}",
                *(
                    [
                        f"- Reverted Newer Attempt(s) (regressed below baseline iter_{prev_iter.get('iter_index')} — diagnose and DO NOT repeat):\n"
                        + "\n".join(f"  * {r}" for r in reverted_regressions)
                    ]
                    if reverted_regressions
                    else []
                ),
                f"- Prior Failed Iterations:\n{neg_txt}",
                "",
                "PREVIOUS PYTHON POLICY SOURCE:",
                "```python",
                str(prev_iter.get("source") or ""),
                "```",
                "",
                "STRICT CONTRACT & SANDBOX RULES:",
                "- Follow AST sandbox rules strictly (no `import`, no `lambda` — use named `def`, no `type()` — use `isinstance()`, no leading underscores on locals). Call MCP tools directly as `mcp.<tool_name>(...)` (never store bound `mcp.<tool_name>` references in dicts/variables) and read ONLY keys declared in each tool's `returns={...}` (`outputSchema`).",
                "- Honor perceptual abstention (`decision == 'unknown'` or `status == 'unknown'` ONLY on tools whose `returns={...}` declares `decision` or `status`), cursor consistency, and host limit refusals (`ok == False`, `status == 'limit_refusal'`) strictly through declared tool `returns={...}` schemas.",
                "- Return ONLY the complete repaired Python policy defining `def run_policy(mcp, params):` (keeping stages state-guarded and re-entrant on live state + `hitl_resume`) inside a ```python block.",
            ]
        )
        return origin, prompt

    def _synthesize_sync(self, *, force_fresh: bool = False, target: tuple[McpClient, str] | None = None) -> dict[str, Any]:
        with self._exec_lock:
            client, _, _, tools, resources = self._discover_mcp_sync(target)
            policy_tools = filter_policy_visible_tools(tools)
            policy_tool_names = [str(t["name"]) for t in policy_tools]
            obs = self._read_initial_observation(client, policy_tools)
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
                    prev_iter = max(executed_cands, key=rank_offline_repair_candidate)
            neg_hist: list[str] = []
            reverted_hist: list[str] = []
            base_idx = int(prev_iter["iter_index"]) if prev_iter is not None else -1
            for it in self._iterations:
                ex_it = it.get("execution")
                if not ex_it or ex_it.get("task_passed"):
                    continue
                summary_line = summarize_failed_iteration_regression(it)
                ev_preview = "; ".join(summarize_physical_execution_events(ex_it.get("mcp_trace") or [], max_events=2))
                if ev_preview:
                    summary_line += f" | events: {ev_preview}"
                neg_hist.append(summary_line)
                if prev_iter is not None and int(it.get("iter_index", -1)) > base_idx:
                    reverted_hist.append(summary_line)
            origin, prompt = self._build_compile_prompt(
                tools=policy_tools,
                obs=obs,
                prev_iter=prev_iter,
                negative_history=neg_hist,
                reverted_regressions=reverted_hist,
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
                    prompt = prompt + "\n\nATTACHED CAMERA IMAGE: Live workspace camera view from `sira://cameras/*`."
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
        ast_res = check_mcp_policy_ast(source, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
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
                    f"{format_mcp_tools_for_prompt(policy_tools)}\n\n{ROBO_STD_API_SUMMARY}",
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
            ast_res = check_mcp_policy_ast(source, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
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

    def _build_skill_invoker(
        self,
        proxy: GovernedMcpProxy,
        tools: Sequence[Mapping[str, Any]],
    ) -> GovernedSkillInvoker:
        mounted = self.kb.load_active_skills(
            current_embodiment=self._active_embodiment_id(),
            current_tools_sha=self._mcp_tools_sha256,
            current_evidence=self._active_evidence_source(),
            current_urdf_sha=self._active_urdf_sha() or None,
        )
        return GovernedSkillInvoker(
            skills_by_name=mounted,
            proxy=proxy,
            allowed_tools=[str(t["name"]) for t in tools if t.get("name")],
            tools=tools,
        )

    def _calibrate_facts_from_trace(self, trace: Sequence[Mapping[str, Any]]) -> None:
        if not trace:
            return
        ledger = extract_empirical_tool_ledger([trace])
        widths: list[float] = []
        for step in trace:
            prev_txt = step.get("result_preview")
            if isinstance(prev_txt, str) and "gripper_widths_by_arm" in prev_txt:
                try:
                    parsed = json.loads(prev_txt)
                except ValueError:
                    continue
                gw = parsed.get("gripper_widths_by_arm") if isinstance(parsed, Mapping) else None
                if isinstance(gw, Mapping):
                    for v in gw.values():
                        if isinstance(v, (int, float)):
                            widths.append(float(v))
        tool_stats = ledger.get("tools") if isinstance(ledger, Mapping) else {}
        if tool_stats or widths:
            self.kb.record_empirical_calibration(
                embodiment_id=self._active_embodiment_id(),
                evidence_source=self._active_evidence_source(),
                mcp_tools_sha256=self._mcp_tools_sha256,
                step_stats_by_tool=tool_stats,
                gripper_widths_m=widths,
            )

    def _execute_sync(
        self,
        *,
        edited_source: str | None = None,
        task_id: str | None = None,
        defer_promotion: bool = False,
    ) -> dict[str, Any]:
        from .self_audit import scrub_model_visible_text
        with self._exec_lock:
            client, _, info, tools, resources = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            policy_tools = filter_policy_visible_tools(tools)
            policy_tool_names = [str(t["name"]) for t in policy_tools]

            with self._state_lock:
                if task_id and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(task_id).strip()):
                    self._task_id = str(task_id).strip()
                cur_idx = self._active_iter_idx
                if edited_source is not None and edited_source.strip():
                    cleaned = edited_source.strip()
                    existing_src = self._iterations[cur_idx]["source"].strip() if 0 <= cur_idx < len(self._iterations) else ""
                    if cleaned != existing_src:
                        idx = len(self._iterations)
                        ast_res = check_mcp_policy_ast(cleaned, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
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

            ast_res = check_mcp_policy_ast(source, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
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
                proxy = self._interactive_proxy(client, policy_tools, f"it{cur_idx}{seed_sfx}", stage_lbl)
                with self._state_lock:
                    self._log("EXEC", f"Running iter_{cur_idx} inside AST sandbox + SQLite MCP governance (task={self._task_id})...")
                aborted = False
                self._begin_mcp_run(kind="policy_exec", label=stage_lbl, proxy=proxy, iter_index=cur_idx, seed=self._seed)
                skill_invoker = self._build_skill_invoker(proxy, policy_tools)
                try:
                    ret_val, runtime_err = _execute_sandboxed_python(
                        source,
                        proxy,
                        entry_fn="run_policy",
                        params={**host_params, "task_id": self._task_id, "command_prefix": f"it{cur_idx}{seed_sfx}"},
                        skill_invoker=skill_invoker,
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
                verify_res = _verify_outcome(client, tool_names, self._task_id, tools=tools) if not aborted else {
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
            is_promotable = _iteration_is_promotable(target_iter)
            if is_promotable:
                self._calibrate_facts_from_trace(exec_res.get("mcp_trace") or ())
            promotion_info: dict[str, Any] | None = None
            if exec_res["task_passed"] and not defer_promotion:
                promotion_info = _diagnostic_only_promotion(
                    "Interactive single-step execution never publishes EKB `main`; run the Stage-1 closed loop "
                    "(EvolutionEngine trunk) or HITL correction distillation to promote a verified skill."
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
                    f"git={git_commit or '-'} | {scrub_model_visible_text(str((exec_res.get('verify_result') or {}).get('detail', '')))}",
                )
                if promotion_info:
                    self._log("GIT", f"Skill decision: stage={promotion_info.get('stage')} — {promotion_info.get('reason')}")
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

    def _clear_run_history(self) -> None:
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
            self._clear_run_history()
            self._last_multiseed = None
            self._event_log = []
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

    def _begin_stage(self, phase: str, detail: str) -> None:
        """Reserve the engine's single worker slot while its state lock is held."""
        self._cancel_token = CancellationToken()
        self._busy = True
        self._phase = phase
        self._busy_detail = detail

    def _set_requested_task(self, body: Mapping[str, Any], *, accept_seed: bool = False) -> None:
        tid = str(body.get("task_id") or body.get("scenario_key") or self._task_id).strip()
        if tid in DEFAULT_TASK_PROFILES or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tid):
            self._task_id = tid
        if accept_seed and body.get("seed") is not None:
            self._seed = int(body["seed"])
        if body.get("task_instruction"):
            self._task_instruction = str(body["task_instruction"]).strip()

    def _start_stage_worker(
        self, operation: Callable[[], Any], label: str, *, abort_on_token: bool = False,
        report_abort: bool = False, on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Run an admitted UI stage; publish its terminal state before releasing the busy slot."""
        def worker() -> None:
            try:
                operation()
            except Exception as exc:
                with self._state_lock:
                    if report_abort and isinstance(exc, ExecutionAbortedError):
                        self._log("ABORT", f"{label} stopped: {exc}")
                        self._phase = "aborted"
                    else:
                        if on_error is not None:
                            on_error(exc)
                        self._log("ERROR", f"{label} failed: {exc}")
                        self._phase = "idle"
            finally:
                with self._state_lock:
                    if abort_on_token and self._cancel_token and self._cancel_token.is_cancelled:
                        self._phase = "aborted"
                    self._cancel_token = None
                    self._busy = False
                    self._busy_detail = ""

        threading.Thread(target=worker, daemon=True).start()

    def start_explore_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            try:
                self._model_profile = self._resolve_run_model(body.get("model_profile"))
            except ValueError as exc:
                return {"status": "unavailable", "detail": str(exc)}
            self._set_requested_task(body, accept_seed=True)
            rounds = max(1, min(3, int(body.get("explore_rounds") or self._explore_rounds)))
            self._explore_rounds = rounds
            self._begin_stage("exploring", f"Stage 1: Discovering MCP tools & running {rounds} LLM exploration round(s)...")

        self._start_stage_worker(
            lambda: self._run_explore_sync(rounds=rounds, task_id=self._task_id, seed=self._seed),
            "Exploration", abort_on_token=True,
        )
        return {"status": "started", "phase": "exploring", "explore_rounds": rounds}

    def start_synthesize_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            self._set_requested_task(body)
            force_fresh = bool(body.get("force_fresh", False))
            self._begin_stage("synthesizing", "Stage 2: Compiling exploration findings into modular Python policy...")

        self._start_stage_worker(
            lambda: self._synthesize_sync(force_fresh=force_fresh), "Policy compilation", abort_on_token=True,
        )
        return {"status": "started", "phase": "synthesizing"}

    def start_execute_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            if self._busy:
                return {"status": "busy", "detail": self._busy_detail}
            tid = str(body.get("task_id") or body.get("scenario_key") or self._task_id)
            edited = body.get("source")
            self._begin_stage("executing", "Stage 3: Executing Python policy via governed MCP proxy + SQLite Journal...")

        self._start_stage_worker(
            lambda: self._execute_sync(edited_source=str(edited) if edited is not None else None, task_id=tid),
            "Governed execution", abort_on_token=True,
        )
        return {"status": "started", "phase": "executing"}

    def start_closed_loop_async(self, body: Mapping[str, Any]) -> dict[str, Any]:
        split_kind = str(body.get("split_kind") or "seen_dev").strip()
        if not VariationEnvelope(split_kind=split_kind).allows_inner_loop_evolution:
            raise PermissionError(f"Stage-1 closed-loop evolution forbidden on quarantined split `{split_kind}`.")
        if "resume_policy_source" in body:
            return {"status": "declined", "detail": "Stage 1 resume requires a workspace Git checkpoint (resume_git_rev)."}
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
            self._set_requested_task(body, accept_seed=True)
            rounds = max(0, min(3, int(body.get("explore_rounds") if body.get("explore_rounds") is not None else self._explore_rounds)))
            max_iters = max(1, min(10, int(body.get("max_iters", 3))))
            resume_git_rev = body.get("resume_git_rev")
            raw_vseeds = body.get("verify_seeds")
            verify_seeds: list[int] = (
                sorted({int(s) for s in raw_vseeds})
                if isinstance(raw_vseeds, Sequence) and not isinstance(raw_vseeds, (str, bytes)) and raw_vseeds
                else [int(self._seed)]
            )
            if int(self._seed) not in verify_seeds:
                verify_seeds.insert(0, int(self._seed))
            raw_reg = body.get("regression_tasks") or ()
            regression_tasks: list[tuple[str, int]] = []
            for item in raw_reg:
                if isinstance(item, Mapping) and item.get("task_id"):
                    regression_tasks.append((str(item["task_id"]), int(item.get("seed", 0))))
                elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                    regression_tasks.append((str(item[0]), int(item[1])))
                elif isinstance(item, str) and item.strip():
                    regression_tasks.append((item.strip(), 0))
            require_gate2 = (len(verify_seeds) > 1) or bool(regression_tasks)
            self._explore_rounds = rounds
            # `docs/self-improvement.md` §2: the Stage-1 trunk is `EvolutionEngine`. The legacy interactive
            # loop stays reachable ONLY by explicit `entry="legacy"` opt-in and can never publish EKB `main`.
            use_primitives = bool(resume_git_rev) or str(body.get("entry") or "primitives").strip().lower() != "legacy"

            if bool(body.get("fresh", True)):
                self._clear_run_history()
            stage_detail = (
                f"Stage 1 evolve_with_primitives ({rounds} explore rounds, {max_iters} iterations)..."
                if use_primitives
                else f"Closed Loop: Stage 1 Exploring ({rounds} rounds)..."
            )
            self._begin_stage("exploring", stage_detail)
            self._log("LOOP", f"=== Starting MCP Closed Loop (task={self._task_id}, explore_rounds={rounds}, max_iters={max_iters}, entry={'primitives' if use_primitives else 'legacy'}) ===")

        def _run_gate2_check(source_code: str, iter_idx: int) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
            client, _, _, tools, _ = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            policy_tools = filter_policy_visible_tools(tools)
            passed_seeds: list[int] = [int(self._seed)]
            seed_diags: list[dict[str, Any]] = [
                {"task_id": self._task_id, "seed": int(self._seed), "passed": True, "kind": "dev_seed"}
            ]
            reg_failed: list[str] = []
            reg_passed = 0
            cases = [
                ("dev_seed", self._task_id, int(seed), f"gate2-it{iter_idx}-s{seed}", f"g2-s{seed}")
                for seed in verify_seeds if int(seed) != int(self._seed)
            ]
            cases.extend(
                ("regression", task, int(seed), f"reg-it{iter_idx}-{task}-s{seed}", f"reg-{task}-s{seed}")
                for task, seed in regression_tasks
            )
            for kind, task, seed, tag, prefix in cases:
                try:
                    host_p = self._reset_backend_if_supported(
                        client, tools, task, seed, strict=True, require_episode_identity=True
                    )
                except BackendResetError as reset_exc:
                    if kind == "regression":
                        reg_failed.append(f"{task}:s{seed}")
                    seed_diags.append(
                        {
                            "task_id": task,
                            "seed": seed,
                            "passed": False,
                            "kind": kind,
                            "mcp_calls": 0,
                            "runtime_error": str(reset_exc),
                            "infra_failure": True,
                            "verify_result": {"passed": False, "status": "reset_failed", "detail": str(reset_exc)},
                        }
                    )
                    break
                p_gate = GovernedMcpProxy(
                    client, policy_tools, journal_path=self._journal_path,
                    run_tag=tag, max_calls=800,
                    cancel_token=self._cancel_token, on_wire=self._emit_wire,
                )
                sk_inv = self._build_skill_invoker(p_gate, policy_tools)
                rv, rerr = _execute_sandboxed_python(
                    source_code, p_gate, entry_fn="run_policy",
                    params={**host_p, "task_id": task, "seed": seed, "command_prefix": prefix},
                    skill_invoker=sk_inv,
                )
                vr = _verify_outcome(client, tool_names, task, tools=tools)
                v_unavail = bool(vr.get("verifier_unavailable")) or str(vr.get("status") or "").lower() in ("unverified", "unavailable", "error")
                ok = bool(vr.get("passed")) and not v_unavail and rerr is None and len(p_gate.schema_key_misses) == 0 and not p_gate.pending_unknown
                diag_entry: dict[str, Any] = {
                    "task_id": task, "seed": seed, "passed": ok, "kind": kind,
                    "mcp_calls": len(p_gate.trace),
                    "runtime_error": rerr, "verify_result": vr, "return_value": rv,
                    "infra_failure": v_unavail,
                }
                if kind == "regression":
                    if ok:
                        reg_passed += 1
                    else:
                        reg_failed.append(f"{task}:s{seed}")
                elif ok:
                    passed_seeds.append(seed)
                if not ok:
                    diag_entry["schema_key_misses"] = list(p_gate.schema_key_misses)
                    diag_entry["limit_refusals"] = list(p_gate.limit_refusals)
                    diag_entry["causal_digest"] = build_causal_episode_digest(
                        p_gate.trace,
                        return_value=rv,
                        verify_result=vr,
                        schema_key_misses=p_gate.schema_key_misses,
                    )
                seed_diags.append(diag_entry)
                if v_unavail:
                    break
            reg_summary = {
                "all_passed": (len(passed_seeds) == len(verify_seeds)) and (len(reg_failed) == 0),
                "passed": reg_passed,
                "total": len(regression_tasks),
                "failed_tasks": reg_failed,
                "verified_seeds": sorted(passed_seeds),
                "required_seeds": list(verify_seeds),
            }
            return sorted(passed_seeds), seed_diags, reg_summary

        def _worker() -> None:
            try:
                tok = self._cancel_token
                if use_primitives:
                    objective = Objective(
                        slos=OperationalSLOs(max_evolution_iters=max_iters, max_explore_rounds=rounds),
                        envelope=VariationEnvelope(dev_task_id=self._task_id, dev_seed=self._seed,
                                                   verify_seeds=tuple(verify_seeds), regression_cases=tuple(regression_tasks)),
                    )
                    self.evolve_with_primitives(
                        objective=objective,
                        task_instruction=self._task_instruction or None,
                        resume_git_rev=str(resume_git_rev) if resume_git_rev else None,
                    )
                    return
                self._run_explore_sync(rounds=max(1, rounds), task_id=self._task_id, seed=self._seed)
                for step in range(1, max_iters + 1):
                    if tok is not None:
                        tok.raise_if_cancelled()
                    with self._state_lock:
                        self._phase = "synthesizing" if (step == 1) else "iterating"
                        self._busy_detail = f"Iteration {step}/{max_iters}: LLM compiling/repairing Python policy..."
                    self._synthesize_sync(force_fresh=(step == 1))
                    if tok is not None:
                        tok.raise_if_cancelled()

                    with self._state_lock:
                        self._phase = "executing"
                        self._busy_detail = f"Iteration {step}/{max_iters}: Executing Python via MCP + SQLite Journal..."
                    it_rec = self._execute_sync(task_id=self._task_id, defer_promotion=require_gate2)
                    if (it_rec.get("execution") or {}).get("task_passed"):
                        if not require_gate2:
                            with self._state_lock:
                                self._phase = "verified"
                                self._log("LOOP", f"=== Converged at iter_{it_rec['iter_index']} (PASS) ===")
                            return
                        p_seeds, g2_diags, reg_sum = _run_gate2_check(str(it_rec["source"]), int(it_rec["iter_index"]))
                        promo = _diagnostic_only_promotion(
                            "Legacy closed-loop Gate-2 is diagnostic only; EKB `main` is published exclusively by the "
                            "EvolutionEngine trunk (and HITL correction distillation)."
                        )
                        with self._state_lock:
                            it_rec["execution"]["multiseed_diagnostics"] = g2_diags
                            it_rec["execution"]["regression_summary"] = reg_sum
                            it_rec["promotion"] = promo
                        if all(bool(d.get("passed")) for d in g2_diags):
                            with self._state_lock:
                                self._phase = "verified"
                                self._log(
                                    "LOOP",
                                    f"=== Gate-2 passed at iter_{it_rec['iter_index']} (seeds={p_seeds}); candidate staged on the "
                                    "session branch, EKB `main` untouched (trunk-only promotion) ===",
                                )
                            return
                        fail_lbls = [f"{d['task_id']}:s{d['seed']}" for d in g2_diags if not d.get("passed")]
                        has_infra_err = any(bool(d.get("infra_failure")) for d in g2_diags if not d.get("passed"))
                        if has_infra_err:
                            g2_attr = {
                                "layer": "infrastructure",
                                "code": "gate2_reset_or_verifier_unavailable",
                                "recommended_owner": "host_driver_or_verifier",
                                "auto_repair_eligible": False,
                                "summary": f"Gate 2 halted on harness reset/verifier failure across {fail_lbls}; preserving infrastructure attribution.",
                            }
                        else:
                            g2_attr = {
                                "layer": "policy",
                                "code": "gate2_multiseed_or_regression_failed",
                                "recommended_owner": "trax_policy",
                                "auto_repair_eligible": True,
                                "summary": f"Gate 2 blocked promotion to main: failed {fail_lbls} (passing seeds={p_seeds}).",
                            }
                        with self._state_lock:
                            self._phase = "attributed"
                            it_rec["execution"]["task_passed"] = False
                            it_rec["attribution"] = g2_attr
                            self._log("GATE2", g2_attr["summary"])
                        if has_infra_err:
                            return
                        continue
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
            policy_tools = filter_policy_visible_tools(tools)
            policy_tool_names = [str(t["name"]) for t in policy_tools]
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
            ast_res = check_mcp_policy_ast(src, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
            if not ast_res["compliant"]:
                raise RuntimeError(f"Skill failed AST preflight: {ast_res['violations']}")

            host_params = self._reset_backend_if_supported(client, tools, tid, int(seed))
            cmd_id = f"trax-skill-{tid}-{time.time_ns()}"
            t0 = time.monotonic()
            stage_lbl = f"Skill {tid}"
            proxy = self._interactive_proxy(client, policy_tools, f"skill-{tid}-s{int(seed)}", stage_lbl)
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

            verify_res = _verify_outcome(client, tool_names, tid, tools=tools) if not aborted else {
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
            self._begin_stage("executing", f"Running Verified Skill (0-LLM): {skill_path}...")
            self._last_skill_replay_error = None
            if (self._last_skill_replay or {}).get("skill_py_path") == skill_path:
                self._last_skill_replay = None

        def record_failure(exc: Exception) -> None:
            self._last_skill_replay_error = {"skill_py_path": skill_path, "detail": str(exc)}

        self._start_stage_worker(
            lambda: self.run_skill_sync(
                skill_py_path=skill_path, task_id=str(tid) if tid else None,
                seed=seed, skill_source_override=skill_source_override,
            ),
            "Skill replay", on_error=record_failure,
        )
        return {"status": "started", "skill_py_path": skill_path, "llm_calls": 0}

    def verify_multiseed_sync(
        self, *, seeds: Sequence[int] = (0, 1, 2), task_id: str | None = None,
        expected_source_sha256: str | None = None, expected_iter_index: int | None = None,
    ) -> dict[str, Any]:
        """Verify active policy across multiple seeds and promote `--no-ff` to `main` only if all pass."""
        with self._exec_lock:
            client, _, info, tools, _ = self._discover_mcp_sync()
            tool_names = [str(t["name"]) for t in tools]
            policy_tools = filter_policy_visible_tools(tools)
            policy_tool_names = [str(t["name"]) for t in policy_tools]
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

            ast_res = check_mcp_policy_ast(src, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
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
                try:
                    host_params = self._reset_backend_if_supported(
                        client, tools, tid, s, strict=True, require_episode_identity=True
                    )
                except BackendResetError as reset_exc:
                    results.append({"seed": s, "passed": False, "wall_s": 0.0, "calls": 0, "detail": str(reset_exc), "infra_failure": True})
                    continue
                t0 = time.monotonic()
                stage_lbl = f"Verify seed {s} ({len(results)+1}/{len(seed_list)})"
                proxy = self._interactive_proxy(client, policy_tools, f"mseed-s{s}", stage_lbl)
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
                verify_res = _verify_outcome(client, tool_names, tid, tools=tools)
                wall_s = round(time.monotonic() - t0, 3)
                latencies_ms.append(wall_s * 1000.0)
                attr = classify_mcp_execution(ast_check=ast_res, proxy=proxy, verify_result=verify_res, runtime_error=runtime_err)
                ok = bool(verify_res.get("passed")) and not bool(verify_res.get("verifier_unavailable")) and (attr["layer"] == "none")
                if ok:
                    passed_seeds.append(s)
                results.append({"seed": s, "passed": ok, "wall_s": wall_s, "calls": len(proxy.methods), "detail": verify_res.get("detail", "")})

            all_passed = len(passed_seeds) == len(seed_list)
            promo: dict[str, Any] | None = None
            if passed_seeds:
                promo = _diagnostic_only_promotion(
                    "Multi-seed console verification is diagnostic only; publish EKB `main` through the "
                    "EvolutionEngine trunk (or HITL correction distillation)."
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
            self._begin_stage("executing", f"Running {len(seeds)}-seed verification gate...")

        self._start_stage_worker(
            lambda: self.verify_multiseed_sync(
                seeds=seeds, task_id=str(tid) if tid else None,
                expected_source_sha256=body.get("source_sha256"), expected_iter_index=body.get("iter_index"),
            ),
            "Multi-seed verification", report_abort=True,
        )
        return {"status": "started", "seeds": seeds}

    def optimize_speed_sync(self) -> dict[str, Any]:
        """Pareto Speed Refinement: streamline a passing policy using Profiler diagnostics and re-verify."""
        with self._exec_lock:
            client, _, info, tools, _ = self._discover_mcp_sync()
            policy_tools = filter_policy_visible_tools(tools)
            policy_tool_names = [str(t["name"]) for t in policy_tools]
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
                    f"{format_mcp_tools_for_prompt(policy_tools)}\n\n{ROBO_STD_API_SUMMARY}",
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
                    "- Coalesce consecutive compatible waypoint segments where safe without sacrificing terminal accuracy.",
                    "- Keep all safety margins, workspace bounds, and non-idempotent reconciliation intact.",
                    "- Follow all AST sandbox rules (no imports, no leading underscores, no lambda). Return ONLY Python code.",
                ]
            )
            llm_rec, opt_src = self._invoke_llm_tracked(origin="speed_optimize", prompt=prompt, iter_index=len(self._iterations))
            ast_res = check_mcp_policy_ast(opt_src, allowed_tools=policy_tool_names, entry_fn="run_policy", tools=policy_tools)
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
            self._begin_stage("iterating", "Pareto Speed Refinement: optimizing latency & redundant MCP calls...")

        self._start_stage_worker(self.optimize_speed_sync, "Speed refinement", report_abort=True)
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
                run_proxy: GovernedMcpProxy = self._active_mcp_run["proxy"]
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
        from .self_audit import project_verifier_feedback_for_model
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
                McpClient(transport="local", local_server=build_driver_mcp_server(verification_driver)),
                "Correction verification workcell",
            )
            client, _, info, tools, _ = self._discover_mcp_sync(target)
            tool_names = [str(t["name"]) for t in tools]
            # Parent-ref CAS guard: publish only onto the `main` head this distillation started from.
            hitl_base_main_sha = self.kb.get_main_head_sha() if hasattr(self.kb, "get_main_head_sha") else ""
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
                            f"verify={json.dumps(project_verifier_feedback_for_model(first_fail.get('verify_result')), ensure_ascii=False)}"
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
                    hv = Objective().evaluate(
                        [{"task_id": t["task_id"], "seed": t["seed"], "ast_compliant": True, "task_passed": bool(t["passed_unaided"])} for t in [*trials, holdout]],
                        author_origin="hitl_offline_revision", iter_index=int(cand_iter["iter_index"]),
                    )
                    promo_info = self.kb.promote_verified_skill_to_main(
                        embodiment_id=emb_id, evidence_source=ev_src, mcp_tools_sha256=self._mcp_tools_sha256,
                        urdf_sha256=self._active_urdf_sha(), task_id=rec.task_id, task_instruction=self._task_instruction,
                        policy_source=source, verify_result=holdout["verify_result"],
                        verified_seeds=[*map(int, verify_seeds), holdout["seed"]], min_verified_seeds=2,
                        human_interventions=0, author_origin="hitl_offline_revision",
                        charter_satisfied=bool(all_passed_unaided and hv.satisfied), verify_llm_lineage=True,
                        tools=filter_policy_visible_tools(tools), expected_main_sha=hitl_base_main_sha or None,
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
        client: McpClient,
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
        # An unaided trial must be indistinguishable from Stage 2: same AST preflight, same privilege-free
        # params (`instruction` only), and the same governed pass criteria as `GovernedRuntime.execute_episode`.
        policy_tools = filter_policy_visible_tools(tools)
        ast_gate = check_mcp_policy_ast(
            source, allowed_tools=[str(t["name"]) for t in policy_tools], entry_fn="run_policy", tools=policy_tools,
        )
        # The instruction must come from THIS episode's host state, never from the session's own task.
        instruction = str(reset.get("instruction") or "").strip()
        if not instruction and "get_robot_state" in tool_names:
            _, rs_reply, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
            rs_payload = _extract_mcp_payload(rs_reply)
            if isinstance(rs_payload, Mapping):
                instruction = str(rs_payload.get("instruction") or "").strip()
        if not instruction:
            drv = getattr(getattr(client, "local_server", None), "bound_driver", None)
            cat_fn = getattr(drv, "low_level_task_catalog", None)
            if callable(cat_fn):
                instruction = str(((cat_fn() or {}).get(task_id) or {}).get("instruction") or "").strip()
        if not instruction:
            instruction = str(self._task_instruction or "").strip()
        t0 = time.monotonic()
        proxy = GovernedMcpProxy(
            client,
            policy_tools,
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
            params={"instruction": instruction},
        )
        if not ast_gate.get("compliant"):
            runtime_err = f"ast_rejected: {ast_gate.get('violations') or ast_gate.get('issues') or []}"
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
                v2 = _verify_outcome(client, tool_names, task_id, tools=tools)
                placed_id = (v2.get("metrics") or {}).get("placed_id") if isinstance(v2.get("metrics"), Mapping) else None
                ast_ok = {"compliant": True, "violations": []}
                attr2 = classify_mcp_execution(ast_check=ast_ok, proxy=proxy, verify_result=v2, runtime_error=runtime_err2)
                target_matched = str(placed_id) == chosen_cand
                passed_unaided = target_matched and _governed_pass(proxy, v2, attr2)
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
            verify_res = _verify_outcome(client, tool_names, task_id, tools=tools)
            ast_ok = {"compliant": bool(ast_gate.get("compliant")), "violations": list(ast_gate.get("violations") or ())}
            attr = classify_mcp_execution(ast_check=ast_ok, proxy=proxy, verify_result=verify_res, runtime_error=runtime_err)
            passed_unaided = _governed_pass(proxy, verify_res, attr)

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
            self._compiling_offline = True
            self._begin_stage("synthesizing", "Compiling HITL correction into 0-LLM skill & verifying unaided across moved layouts...")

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

    @staticmethod
    def run_online_episode(
        *,
        instruction: str,
        out_dir: Path,
        observe_turn: Callable[[int, EpisodeBlackboard, Path], TurnObservation],
        client: McpClient | None = None,
        server: McpServer | None = None,
        config: OnlineEpisodeConfig | None = None,
        blackboard: EpisodeBlackboard | None = None,
        system_prompt: str = "",
        prompt_builder: Callable[[TurnPromptContext], str] | None = None,
        delta_prompt_builder: Callable[[TurnPromptContext], str] | None = None,
        on_after_turn: Callable[
            [int, Any, str | None, list[dict[str, Any]], GovernedMcpProxy | None, EpisodeBlackboard],
            Mapping[str, Any] | None,
        ]
        | None = None,
        done_gate: Callable[[Any, int, int, EpisodeBlackboard, GovernedMcpProxy | None], tuple[bool, str | None]]
        | None = None,
        on_finalize: Callable[[McpClient, list[dict[str, Any]], Path, EpisodeBlackboard], Mapping[str, Any] | None]
        | None = None,
        extra_params_fn: Callable[[int, EpisodeBlackboard], Mapping[str, Any]] | None = None,
        llm_fn: Callable[[str, tuple[Path, ...], dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run a governed closed-loop multi-turn online episode through SIRA's unified MCP runtime."""
        controller = OnlineEpisodeController(
            client=client,
            server=server,
            config=config,
            blackboard=blackboard,
            system_prompt=system_prompt,
            llm_fn=llm_fn,
        )
        return controller.run_episode(
            instruction=instruction,
            out_dir=out_dir,
            observe_turn=observe_turn,
            prompt_builder=prompt_builder,
            delta_prompt_builder=delta_prompt_builder,
            on_after_turn=on_after_turn,
            done_gate=done_gate,
            on_finalize=on_finalize,
            extra_params_fn=extra_params_fn,
        )

    def evolve_with_primitives(
        self,
        *,
        objective: Objective,
        world: EmbodiedWorld | None = None,
        task_instruction: str | None = None,
        resume_git_rev: str | None = None,
    ) -> EvolutionOutcome:
        """Execute Stage-1 CaP evolution via the Six First-Class Domain Primitives and mirror state."""
        if world is None:
            mcp_client, _ = self._resolve_mcp_client()
            world = EmbodiedWorld(mcp_client=mcp_client)
        runtime = GovernedRuntime(
            world,
            journal_path=self._journal_path,
            recordings_dir=self.traces.recordings_dir,
            knowledge=self.kb,
        )
        router = TriPathRouter()
        evo = EvolutionEngine(
            objective=objective,
            world=world,
            knowledge=self.kb,
            runtime=runtime,
            router=router,
            traces=self.traces,
            workspace_dir=self.workspace_dir,
            model_profile=self._model_profile,
            llm_fn=self._llm_fn,
            on_log=self._log,
            cancel_token=self._cancel_token,
            on_wire=self._emit_wire,
        )
        outcome = evo.evolve(
            task_instruction=task_instruction,
            resume_git_rev=resume_git_rev,
        )
        with self._state_lock:
            self._iterations = [
                {
                    "iter_index": row["iter_index"],
                    "label": f"iter_{row['iter_index']} ({row['origin']})",
                    "origin": row["origin"],
                    "source": row["source"],
                    "source_sha256": row["source_sha256"],
                    "attribution": row["attribution"],
                    "promotion": row["promotion"],
                    "git_commit": row["git_commit"],
                    "execution": {
                        "task_passed": bool(row["satisfied"]),
                        "passed_episodes": row["passed_episodes"],
                        "total_episodes": row["total_episodes"],
                        "mean_score_100": row["mean_score_100"],
                        "physical_steps": row["physical_steps"],
                        "route_path": row["route_path"],
                    },
                }
                for row in outcome.iteration_summaries
            ]
            self._active_iter_idx = len(self._iterations) - 1
            self._phase = outcome.phase
        return outcome

    @staticmethod
    def execute_compiled_policy(
        *,
        source: str,
        journal_path: Path | None = None,
        client: McpClient | None = None,
        server: McpServer | None = None,
        params: Mapping[str, Any] | None = None,
        entry_fn: str = "run_policy",
        exclude_tools: Sequence[str] = tuple(sorted(HARNESS_ONLY_TOOLS)),
        run_tag: str = "compiled",
        max_calls: int = 800,
        mcp_timeout_s: float = 60.0,
        workspace_dir: Path | None = None,
        expected_contract: Any | None = None,
        expected_tools_sha256: str | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
        episode_runtime: GovernedRuntime | None = None,
        scored_case: tuple[str, int] | None = None,
        split_kind: str | None = None,
    ) -> dict[str, Any] | ExecutionEvidence:
        """Run a frozen policy with zero generation.

        Scored cases return a complete GovernedRuntime episode receipt. Direct
        MCP clients receive standalone execution diagnostics without scoring.
        """
        from .mcp_protocol import check_mcp_contract_compatibility

        if episode_runtime is not None or scored_case is not None or split_kind is not None:
            if episode_runtime is None or scored_case is None or not split_kind or expected_contract is None:
                raise ValueError("Scored execution requires the episode runtime, case, split and frozen world contract")
            if (client is not None or server is not None or params is not None or journal_path is not None
                    or workspace_dir is not None or expected_tools_sha256 or set(exclude_tools) != HARNESS_ONLY_TOOLS):
                raise ValueError("The scored runtime owns its transport, policy parameters, journal and tool contract")
            task_id, seed = scored_case
            return episode_runtime.execute_episode(
                source, task_id=task_id, seed=seed, split_kind=split_kind, author_origin="frozen_ekb_main",
                entry_fn=entry_fn, expected_contract=expected_contract, require_episode_identity=True,
                max_calls=max_calls, run_tag=run_tag, on_wire=on_wire,
            )
        if journal_path is None:
            raise ValueError("MCP execution requires a journal_path")
        if client is None and server is None:
            raise ValueError("Provide either an McpClient or an McpServer")
        mcp_client = client if client is not None else McpClient(transport="local", local_server=server, timeout_s=float(mcp_timeout_s))
        server_info, tool_specs, allowed_tools = discover_mcp_tools(mcp_client, exclude_tools=exclude_tools)
        t0 = time.monotonic()
        if expected_contract is not None or expected_tools_sha256:
            exp_d = expected_contract.to_dict() if hasattr(expected_contract, "to_dict") else (dict(expected_contract) if isinstance(expected_contract, Mapping) else None)
            c_issues: list[str] = []
            if isinstance(exp_d, Mapping):
                live_auth = str(server_info.get("execution_authority") or server_info.get("name") or "")
                live_urdf = str(server_info.get("urdf_sha256") or "")
                live_ev = str(server_info.get("evidence_source") or "")
                for fk, lv in (("execution_authority", live_auth), ("urdf_sha256", live_urdf), ("evidence_source", live_ev)):
                    ev_exp = str(exp_d.get(fk) or "")
                    if ev_exp and lv and lv != ev_exp:
                        c_issues.append(f"{fk}: expected {ev_exp[:16]!r}, live {lv[:16]!r}")
            compat = check_mcp_contract_compatibility(
                exp_d if exp_d is not None else expected_contract, tool_specs,
                expected_sha=str(expected_tools_sha256 or (exp_d.get("mcp_tools_sha256") if isinstance(exp_d, Mapping) else "") or ""),
                expected_version=(exp_d.get("mcp_contract_version") if isinstance(exp_d, Mapping) else None),
            )
            if not compat.get("compatible"):
                c_issues.extend(str(r) for r in (compat.get("reasons") or ("mcp_contract_incompatible",)))
            if c_issues:
                return {
                    "engine": "SiraAgentEngine.execute_compiled_policy", "server_info": server_info,
                    "contract_compatible": False, "contract_issues": c_issues,
                    "ast_compliant": True, "ast_issues": [], "return_value": None,
                    "runtime_error": f"contract_incompatible: {'; '.join(c_issues)}",
                    "trace": [], "pending_unknown": False, "limit_refusals": [], "dry_run_refusals": [],
                    "wall_s": round(time.monotonic() - t0, 4),
                }
        ast_gate = check_mcp_policy_ast(source, allowed_tools=allowed_tools, entry_fn=entry_fn, tools=tool_specs)
        if not ast_gate.get("compliant"):
            return {
                "engine": "SiraAgentEngine.execute_compiled_policy", "server_info": server_info,
                "contract_compatible": True, "contract_issues": [],
                "ast_compliant": False, "ast_issues": ast_gate.get("issues") or ast_gate.get("violations") or [],
                "return_value": None, "runtime_error": f"ast_rejected: {ast_gate.get('issues') or ast_gate.get('violations')}",
                "trace": [], "pending_unknown": False, "limit_refusals": [], "dry_run_refusals": [],
                "wall_s": round(time.monotonic() - t0, 4),
            }
        wire_sink = on_wire
        if wire_sink is None and workspace_dir is not None:
            try:
                wire_sink = AuditTraceStore(Path(workspace_dir)).append_mcp_wire
            except Exception:
                wire_sink = None
        proxy = GovernedMcpProxy(
            mcp_client, tool_specs, journal_path=Path(journal_path), run_tag=str(run_tag),
            max_calls=int(max_calls), block_actuation_on_pending_unknown=True,
            on_wire=wire_sink,
        )
        skill_invoker: GovernedSkillInvoker | None = None
        if workspace_dir is not None and (Path(workspace_dir) / "knowledge").is_dir():
            kb = ExecutableKnowledgeBase(Path(workspace_dir))
            emb_id = str(server_info.get("execution_authority") or server_info.get("name") or "")
            tools_sha = compute_mcp_tools_sha256(tool_specs, exclude_harness_tools=True)
            mounted = kb.load_active_skills(
                current_embodiment=emb_id or None, current_tools_sha=tools_sha,
                current_evidence=str(server_info.get("evidence_source") or "simulator"),
                current_urdf_sha=str(server_info.get("urdf_sha256") or "") or None,
                current_tools=tool_specs,
            )
            skill_invoker = GovernedSkillInvoker(skills_by_name=mounted, proxy=proxy, allowed_tools=allowed_tools, tools=tool_specs)
        ret_val, runtime_err = _execute_sandboxed_python(source, proxy, entry_fn=entry_fn, params=dict(params or {}), skill_invoker=skill_invoker)
        return {
            "engine": "SiraAgentEngine.execute_compiled_policy", "server_info": server_info,
            "contract_compatible": True, "contract_issues": [],
            "ast_compliant": True, "ast_issues": [], "return_value": ret_val, "runtime_error": runtime_err,
            "trace": list(proxy.trace), "skill_invocations": list(skill_invoker.invocations) if skill_invoker is not None else [],
            "pending_unknown": bool(getattr(proxy, "pending_unknown", False)),
            "limit_refusals": list(getattr(proxy, "limit_refusals", ()) or ()),
            "dry_run_refusals": list(getattr(proxy, "dry_run_refusals", ()) or ()),
            "output_contract_violations": list(getattr(proxy, "output_contract_violations", ()) or ()),
            "wall_s": round(time.monotonic() - t0, 4),
        }

