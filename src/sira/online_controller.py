"""Unified closed-loop online multi-turn MCP execution controller for SIRA.

Pure Python stdlib (zero third-party imports, zero robot/domain/benchmark tokens).
Consolidates the governed online VLM-to-Python runtime into one SIRA core module
so physical robots and benchmark adapters share the exact same execution plane:
  1. Dynamic MCP tool discovery (`tools/list`) with dev-only tool exclusion.
  2. Persistent backend thread support (`sira.backends.invoke_backend` with
     `persistent_session=True`, periodic clean refresh, and broken-thread fallback
     to full `EpisodeBlackboard` re-injection).
  3. Static AST sandbox gate (`check_mcp_policy_ast`) and governed execution
     (`execute_sandboxed_python` + `GovernedMcpProxy` + SQLite WAL intent journal).
  4. Cross-turn `EpisodeBlackboard` (`SubgoalLedger`, `VisitedStationMap`,
     `FailedHotspotRegistry`, audited working vars, compact turn digest).
  5. Governed `done=True` gate enforcing reconciliation of unknown physical receipts
     and `EvidenceScene`-cursor verification of declared subgoals.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from sira.backends import invoke_backend
from sira.episode_state import EpisodeBlackboard
from sira.llm import strip_code_fence
from sira.mcp_protocol import (
    McpClient,
    McpServer,
    format_mcp_tool_signatures,
    format_mcp_tools_for_prompt,
)
from sira.sandbox import (
    GovernedMcpProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)


@dataclass(frozen=True)
class OnlineEpisodeConfig:
    """Configuration for a governed closed-loop multi-turn SIRA episode."""

    provider: str = "codex_cli"
    model: str | None = None
    reasoning_effort: str | None = None
    max_turns: int = 24
    llm_timeout_s: float = 180.0
    max_calls_per_turn: int = 45
    max_actuation_calls_per_turn: int | None = None
    max_readonly_calls_per_turn: int | None = 160
    entry_fn: str = "run_policy"
    persistent_session: bool = True
    session_reset_every: int = 20
    exclude_tools: tuple[str, ...] = ("reset_task", "verify_task")
    enforce_subgoal_done_gate: bool = True
    max_llm_retries: int = 2
    retry_backoff_s: float = 1.5
    recent_digest_excluded: int = 5
    trace_preview_chars: int = 400
    version_tag: str = "sira-online"
    mcp_timeout_s: float = 60.0
    verbose: bool = False


@dataclass
class TurnObservation:
    """Adapter-supplied observation bundle for a single online turn."""

    robot_state: Mapping[str, Any] = field(default_factory=dict)
    images_full: tuple[Path, ...] = ()
    captions_full: tuple[str, ...] = ()
    images_delta: tuple[Path, ...] = ()
    captions_delta: tuple[str, ...] = ()
    scene_cursor: Mapping[str, Any] | None = None
    scene_delta: Mapping[str, Any] | None = None
    evidencescene_snapshot: Mapping[str, Any] | None = None
    extra_context: Mapping[str, Any] = field(default_factory=dict)
    step_count: int | None = None
    stop_episode: bool = False
    stop_reason: str = ""
    force_fresh_session: bool = False


@dataclass(frozen=True)
class TurnPromptContext:
    """Structured context passed to prompt builders for each turn."""

    instruction: str
    turn_idx: int
    max_turns: int
    robot_state: Mapping[str, Any]
    blackboard_view: Mapping[str, Any]
    evidencescene_snapshot: Mapping[str, Any] | None
    scene_delta: Mapping[str, Any] | None
    extra_context: Mapping[str, Any]
    history: tuple[Mapping[str, Any], ...]
    last_turn_receipt: Mapping[str, Any] | None
    image_captions: tuple[str, ...]
    pending_reconcile_warning: str
    tool_specs: tuple[Mapping[str, Any], ...]
    is_delta: bool

    def compact_tool_signatures(
        self,
        *,
        receiver: str = "sdk",
        include_optional: bool = True,
        max_optional: int | None = 16,
    ) -> str:
        """Render one-line required/optional signatures directly from live MCP `tools/list` schemas."""
        return format_mcp_tool_signatures(
            list(self.tool_specs),
            receiver=receiver,
            include_optional=include_optional,
            max_optional=max_optional,
        )


def _sync_blackboard_vars(
    blackboard: EpisodeBlackboard,
    state_before: Mapping[str, Any],
    state_after: Mapping[str, Any],
    exec_result: Any,
) -> dict[str, Any]:
    changed: list[str] = []
    deleted: list[str] = []
    rejected: dict[str, str] = {}

    merged_after = dict(state_after)
    if isinstance(exec_result, Mapping):
        wm = exec_result.get("working_memory")
        if isinstance(wm, Mapping):
            merged_after.update(wm)

    for key in sorted(set(state_before.keys()) - set(merged_after.keys())):
        blackboard.delete_var(key)
        deleted.append(key)

    for key, val in merged_after.items():
        if key not in state_before or state_before[key] != val:
            res = blackboard.set_var(key, val)
            if res.get("ok"):
                changed.append(str(key))
            else:
                rejected[str(key)] = str(res.get("reason") or "rejected")

    return {"changed": changed, "deleted": deleted, "rejected": rejected}


def _summarize_trace(
    turn_idx: int,
    exec_result: Any,
    exec_error: str | None,
    trace: Sequence[Mapping[str, Any]],
    *,
    governance_note: str | None = None,
    last_command_id: str | None = None,
    budget_snapshot: Mapping[str, Any] | None = None,
    stall_escalation_hints: Sequence[Mapping[str, Any]] = (),
    preview_chars: int = 400,
) -> dict[str, Any]:
    calls = []
    cap = max(80, int(preview_chars))
    for tr in trace[:16]:
        item: dict[str, Any] = {
            "action": str(tr.get("action") or ""),
            "status": str(tr.get("state") or tr.get("status") or ""),
            "preview": str(tr.get("result_preview") or "")[:cap],
        }
        if tr.get("command_id"):
            item["command_id"] = str(tr["command_id"])
        calls.append(item)
    out: dict[str, Any] = {
        "turn": int(turn_idx),
        "tool_calls": calls,
        "result": exec_result,
        "error": exec_error,
    }
    if governance_note:
        out["governance_note"] = governance_note
    if last_command_id:
        out["last_command_id"] = str(last_command_id)
    if isinstance(budget_snapshot, Mapping) and budget_snapshot:
        out["budget"] = dict(budget_snapshot)
    if stall_escalation_hints:
        out["stall_escalation_hints"] = [dict(h) for h in stall_escalation_hints]
    return out


def default_build_prompt(ctx: TurnPromptContext, *, system_prompt: str = "") -> str:
    """Task-neutral default SIRA prompt builder using live MCP tool schemas & EpisodeBlackboard."""
    header = system_prompt.strip()
    recv = "sdk" if "(sdk," in header or "`sdk." in header else "mcp"
    sig_text = ctx.compact_tool_signatures(receiver=recv)
    if not header:
        tools_text = format_mcp_tools_for_prompt(list(ctx.tool_specs))
        header = (
            "You are SIRA, a general-purpose governed robotics controller operating strictly through "
            "task-neutral MCP tools.\n"
            "Rules:\n"
            "- Never fabricate unobserved scene state; verify physical outcomes with calibrated sensors.\n"
            "- If any non-idempotent command returns an unknown receipt, reconcile via `query_command_status` "
            "before issuing further physical actions.\n"
            "- Return ONLY ONE fenced Python code block defining `def run_policy(mcp, params):` using safe "
            "Python builtins (no imports, no classes, no private `_` names), returning a JSON-serializable dict "
            "`{\"done\": bool, \"summary\": str}`.\n\n"
            + (f"## Live MCP Tool Signatures\n{sig_text}\n\n" if sig_text else "")
            + f"## Available MCP Tools\n{tools_text}"
        )
    elif sig_text and "## Live MCP Tool Signatures" not in header:
        header = f"{header}\n\n## Live MCP Tool Signatures\n{sig_text}"

    payload: dict[str, Any] = {
        "instruction": ctx.instruction,
        "turn": ctx.turn_idx,
        "max_turns": ctx.max_turns,
        "robot_state": dict(ctx.robot_state),
        "blackboard": dict(ctx.blackboard_view),
    }
    if ctx.evidencescene_snapshot is not None:
        payload["evidencescene"] = dict(ctx.evidencescene_snapshot)
    if ctx.scene_delta is not None:
        payload["scene_delta"] = dict(ctx.scene_delta)
    if ctx.extra_context:
        payload["context"] = dict(ctx.extra_context)
    if ctx.pending_reconcile_warning:
        payload["reconciliation_required"] = ctx.pending_reconcile_warning
    if ctx.is_delta:
        if ctx.last_turn_receipt is not None:
            payload["last_turn_receipt"] = dict(ctx.last_turn_receipt)
    else:
        payload["recent_history"] = [dict(h) for h in ctx.history[-5:]]

    captions_block = ""
    if ctx.image_captions:
        captions_block = "\n\n## Attached Images\n" + "\n".join(f"- {c}" for c in ctx.image_captions)

    if ctx.is_delta:
        return (
            f"## Turn {ctx.turn_idx}/{ctx.max_turns} Live Delta Update\n"
            "```json\n"
            + json.dumps(payload, indent=2, default=str)
            + "\n```"
            + captions_block
            + "\n\nEmit ONLY ONE fenced Python code block defining `def run_policy(mcp, params):`."
        )

    return (
        header
        + "\n\n## Current Episode State (JSON)\n```json\n"
        + json.dumps(payload, indent=2, default=str)
        + "\n```"
        + captions_block
        + "\n\nEmit ONLY ONE fenced Python code block defining `def run_policy(mcp, params):`."
    )


def discover_mcp_tools(
    client: McpClient,
    *,
    exclude_tools: Sequence[str] = ("reset_task", "verify_task"),
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Initialize MCP session if needed and return `(server_info, filtered_specs, allowed_names)`."""
    excluded = {str(t) for t in exclude_tools}
    server_info: dict[str, Any] = {}
    try:
        _, init_resp, _ = client.rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "sira-online-controller", "version": "0.4.0"},
            },
        )
        if isinstance(init_resp, Mapping):
            res = init_resp.get("result")
            if isinstance(res, Mapping):
                server_info = dict(res.get("serverInfo") or {})
    except Exception:
        pass

    _, list_resp, _ = client.rpc("tools/list", {})
    raw_tools: Sequence[Any] = ()
    if isinstance(list_resp, Mapping):
        res = list_resp.get("result")
        if isinstance(res, Mapping) and isinstance(res.get("tools"), Sequence):
            raw_tools = res["tools"]
        elif isinstance(list_resp.get("tools"), Sequence):
            raw_tools = list_resp["tools"]

    filtered_specs: list[dict[str, Any]] = []
    allowed_names: list[str] = []
    for spec in raw_tools:
        if not isinstance(spec, Mapping):
            continue
        name = str(spec.get("name") or "").strip()
        if not name or name in excluded:
            continue
        filtered_specs.append(dict(spec))
        allowed_names.append(name)
    return server_info, filtered_specs, allowed_names


_TERMINAL_HANDOFF_OUTCOMES = frozenset({"terminal_unreachable", "terminal_blocked", "terminal_handoff"})


def _parse_explicit_terminal_handoff(exec_result: Any) -> tuple[bool, str]:
    """Return `(True, reason)` ONLY when a policy explicitly declares an unrecoverable terminal handoff."""
    if not isinstance(exec_result, Mapping):
        return False, ""
    outcome = str(exec_result.get("outcome") or "").strip().lower()
    flag = exec_result.get("terminal_handoff") is True
    if not (flag or outcome in _TERMINAL_HANDOFF_OUTCOMES):
        return False, ""
    reason = str(exec_result.get("handoff_reason") or exec_result.get("reason") or exec_result.get("summary") or "").strip()
    if not reason:
        return False, ""
    return True, reason


class OnlineEpisodeController:
    """Unified governed closed-loop multi-turn controller for SIRA."""

    def __init__(
        self,
        *,
        client: McpClient | None = None,
        server: McpServer | None = None,
        config: OnlineEpisodeConfig | None = None,
        blackboard: EpisodeBlackboard | None = None,
        system_prompt: str = "",
        llm_fn: Callable[[str, tuple[Path, ...], dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        if client is None and server is None:
            raise ValueError("Provide either an McpClient or an McpServer")
        self.config = config or OnlineEpisodeConfig()
        self.client = (
            client
            if client is not None
            else McpClient(transport="local", local_server=server, timeout_s=self.config.mcp_timeout_s)
        )
        self.blackboard = blackboard if blackboard is not None else EpisodeBlackboard()
        self.system_prompt = str(system_prompt or "")
        self.llm_fn = llm_fn

    def _evaluate_core_done_gate(
        self,
        exec_result: Any,
        *,
        turn_idx: int,
        proxy: GovernedMcpProxy | None,
        custom_gate: Callable[..., tuple[bool, str | None]] | None = None,
    ) -> tuple[bool, str | None]:
        wants_done = bool(isinstance(exec_result, Mapping) and exec_result.get("done"))
        if not wants_done:
            return False, None

        if proxy is not None and getattr(proxy, "pending_unknown", False):
            return (
                False,
                "unreconciled_unknown_physical_outcome: call query_command_status before reporting done=True",
            )

        if self.config.enforce_subgoal_done_gate and turn_idx < int(self.config.max_turns):
            readiness = self.blackboard.assess_completion_readiness()
            if int(readiness.get("declared_count", 0)) > 0 and not bool(readiness.get("ready_to_finish")):
                is_handoff, _ = _parse_explicit_terminal_handoff(exec_result)
                if not (
                    is_handoff
                    and turn_idx >= 2
                    and bool(readiness.get("all_unverified_explicitly_failed"))
                ):
                    unv = [str(u.get("subgoal_id")) for u in readiness.get("unverified_subgoals", ())]
                    return (
                        False,
                        f"unverified_declared_subgoals({','.join(unv)}): verify with EvidenceScene cursor before done=True",
                    )

        if custom_gate is not None:
            return custom_gate(exec_result, turn_idx, int(self.config.max_turns), self.blackboard, proxy)
        return True, None

    def run_episode(
        self,
        *,
        instruction: str,
        out_dir: Path,
        observe_turn: Callable[[int, EpisodeBlackboard, Path], TurnObservation],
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
    ) -> dict[str, Any]:
        """Execute a complete governed multi-turn online episode and persist full receipts."""
        cfg = self.config
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        turns_dir = out_path / "turns"
        turns_dir.mkdir(parents=True, exist_ok=True)
        journal_path = out_path / "intents.sqlite3"

        server_info, tool_specs, allowed_tools = discover_mcp_tools(
            self.client,
            exclude_tools=cfg.exclude_tools,
        )

        use_persistent = bool(cfg.persistent_session and (self.llm_fn is not None or cfg.provider == "codex_cli"))
        session_id: str | None = None
        session_turns = 0

        history: list[dict[str, Any]] = []
        turn_records: list[dict[str, Any]] = []
        pending_reconcile = ""
        carry_pending_unknown = False
        carry_pending_cid: str | None = None
        pending_unknown_events = 0
        total_tool_calls = 0
        actor_done = False
        terminal_handoff = False
        actor_done_reason = ""
        stop_reason = ""
        t_ep0 = time.monotonic()

        for turn_idx in range(1, int(cfg.max_turns) + 1):
            t_turn0 = time.monotonic()
            obs = observe_turn(turn_idx, self.blackboard, turns_dir)
            if obs.stop_episode:
                stop_reason = str(obs.stop_reason or "adapter_requested_stop")
                break

            self.blackboard.advance_turn(turn_idx, scene_cursor=obs.scene_cursor)
            bb_view = self.blackboard.prompt_view(recent_turns_excluded=int(cfg.recent_digest_excluded))

            if obs.force_fresh_session:
                session_id = None
                session_turns = 0
            elif use_persistent and session_id is not None and session_turns >= max(4, int(cfg.session_reset_every)):
                session_id = None
                session_turns = 0

            imgs_full = tuple(obs.images_full)
            caps_full = tuple(obs.captions_full)
            imgs_delta = tuple(obs.images_delta) if obs.images_delta else imgs_full
            caps_delta = tuple(obs.captions_delta) if obs.captions_delta else caps_full

            full_ctx = TurnPromptContext(
                instruction=instruction,
                turn_idx=turn_idx,
                max_turns=int(cfg.max_turns),
                robot_state=obs.robot_state,
                blackboard_view=bb_view,
                evidencescene_snapshot=obs.evidencescene_snapshot,
                scene_delta=obs.scene_delta,
                extra_context=obs.extra_context,
                history=tuple(history),
                last_turn_receipt=history[-1] if history else None,
                image_captions=caps_full,
                pending_reconcile_warning=pending_reconcile,
                tool_specs=tuple(tool_specs),
                is_delta=False,
            )
            delta_ctx = TurnPromptContext(
                instruction=instruction,
                turn_idx=turn_idx,
                max_turns=int(cfg.max_turns),
                robot_state=obs.robot_state,
                blackboard_view=bb_view,
                evidencescene_snapshot=obs.evidencescene_snapshot,
                scene_delta=obs.scene_delta,
                extra_context=obs.extra_context,
                history=tuple(history),
                last_turn_receipt=history[-1] if history else None,
                image_captions=caps_delta,
                pending_reconcile_warning=pending_reconcile,
                tool_specs=tuple(tool_specs),
                is_delta=True,
            )

            full_prompt = (
                prompt_builder(full_ctx)
                if prompt_builder is not None
                else default_build_prompt(full_ctx, system_prompt=self.system_prompt)
            )
            delta_prompt = (
                delta_prompt_builder(delta_ctx)
                if delta_prompt_builder is not None
                else (
                    prompt_builder(delta_ctx)
                    if prompt_builder is not None
                    else default_build_prompt(delta_ctx, system_prompt=self.system_prompt)
                )
            )

            llm_error: str | None = None
            raw_output = ""
            source = ""
            llm_wall_s = 0.0
            resumed_this_turn = False
            prompt_used = full_prompt
            max_attempts = max(1, int(cfg.max_llm_retries))

            for attempt in range(max_attempts):
                use_resume_now = bool(use_persistent and session_id is not None and attempt == 0)
                prompt_used = delta_prompt if use_resume_now else full_prompt
                turn_images = imgs_delta if use_resume_now else imgs_full
                t_llm0 = time.monotonic()
                try:
                    invoke_kwargs: dict[str, Any] = {
                        "model": cfg.model,
                        "reasoning_effort": cfg.reasoning_effort,
                        "images": turn_images,
                    }
                    if use_persistent:
                        invoke_kwargs["persistent_session"] = True
                        invoke_kwargs["session_id"] = session_id if use_resume_now else None
                    if self.llm_fn is not None:
                        resp = self.llm_fn(prompt_used, turn_images, invoke_kwargs)
                    else:
                        resp = invoke_backend(
                            cfg.provider,
                            prompt_used,
                            float(cfg.llm_timeout_s),
                            **invoke_kwargs,
                        )
                    llm_wall_s = round(time.monotonic() - t_llm0, 3)
                    raw_output = str(resp.get("raw_output") or "")
                    source = strip_code_fence(raw_output)
                    resumed_this_turn = use_resume_now
                    if use_persistent:
                        new_sid = resp.get("session_id")
                        if new_sid:
                            session_id = str(new_sid)
                            session_turns = (session_turns + 1) if use_resume_now else 1
                    llm_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    llm_wall_s = round(time.monotonic() - t_llm0, 3)
                    llm_error = repr(exc)
                    if use_resume_now:
                        session_id = None
                        session_turns = 0
                    if attempt + 1 < max_attempts and cfg.retry_backoff_s > 0:
                        time.sleep(float(cfg.retry_backoff_s))

            (turns_dir / f"turn_{turn_idx:02d}_prompt.txt").write_text(prompt_used, encoding="utf-8")
            (turns_dir / f"turn_{turn_idx:02d}_raw.txt").write_text(raw_output, encoding="utf-8")
            (turns_dir / f"turn_{turn_idx:02d}_policy.py").write_text(source, encoding="utf-8")

            steps_before = int(obs.step_count) if obs.step_count is not None else 0
            exec_result: Any = None
            exec_error: str | None = None
            trace: list[dict[str, Any]] = []
            ast_gate: dict[str, Any] = {"compliant": False, "issues": []}
            state_sync: dict[str, Any] = {"changed": [], "deleted": [], "rejected": {}}
            proxy: GovernedMcpProxy | None = None

            if llm_error is not None:
                exec_error = f"llm_error: {llm_error}"
            else:
                ast_gate = check_mcp_policy_ast(
                    source,
                    allowed_tools=allowed_tools,
                    entry_fn=cfg.entry_fn,
                    tools=tool_specs,
                )
                if not ast_gate.get("compliant"):
                    issues = ast_gate.get("issues") or ast_gate.get("violations")
                    exec_error = f"ast_rejected: {issues}"
                else:
                    use_split_budget = (
                        cfg.max_actuation_calls_per_turn is not None
                        or cfg.max_readonly_calls_per_turn is not None
                    )
                    proxy = GovernedMcpProxy(
                        self.client,
                        tool_specs,
                        journal_path=journal_path,
                        run_tag=f"{cfg.version_tag}-t{turn_idx:02d}-{uuid.uuid4().hex[:8]}",
                        max_calls=int(cfg.max_calls_per_turn),
                        max_actuation_calls=(
                            int(cfg.max_actuation_calls_per_turn)
                            if cfg.max_actuation_calls_per_turn is not None
                            else (int(cfg.max_calls_per_turn) if use_split_budget else None)
                        ),
                        max_readonly_calls=(
                            int(cfg.max_readonly_calls_per_turn)
                            if cfg.max_readonly_calls_per_turn is not None
                            else None
                        ),
                        block_actuation_on_pending_unknown=True,
                    )
                    if carry_pending_unknown:
                        proxy.pending_unknown = True
                        proxy.queried_after_unknown = False
                        proxy.pending_unknown_command_id = carry_pending_cid
                    state_before = self.blackboard.export_vars_copy()
                    state_box = deepcopy(state_before)
                    params: dict[str, Any] = {
                        "instruction": instruction,
                        "turn": turn_idx,
                        "max_turns": int(cfg.max_turns),
                        "state": state_box,
                        "working_memory": state_box,
                    }
                    if extra_params_fn is not None:
                        extra_p = extra_params_fn(turn_idx, self.blackboard)
                        if isinstance(extra_p, Mapping):
                            params.update(extra_p)
                    exec_result, exec_error = execute_sandboxed_python(
                        source,
                        proxy,
                        entry_fn=cfg.entry_fn,
                        params=params,
                    )
                    trace = list(proxy.trace)
                    total_tool_calls += len(trace)
                    state_sync = _sync_blackboard_vars(self.blackboard, state_before, state_box, exec_result)
                    if proxy.last_command_id:
                        self.blackboard.record_last_command_id(proxy.last_command_id)
                    if int(getattr(proxy, "unknown_events_observed", 0)) > 0:
                        pending_unknown_events += int(proxy.unknown_events_observed)
                    if getattr(proxy, "pending_unknown", False):
                        carry_pending_unknown = True
                        carry_pending_cid = proxy.pending_unknown_command_id or proxy.last_command_id
                        cid_hint = f"(command_id={carry_pending_cid!r})" if carry_pending_cid else ""
                        pending_reconcile = (
                            "A prior non-idempotent command returned an unknown/partial outcome. "
                            f"Call `query_command_status{cid_hint}` to reconcile before further physical actuation."
                        )
                    else:
                        carry_pending_unknown = False
                        carry_pending_cid = None
                        pending_reconcile = ""

            after_meta: Mapping[str, Any] = {}
            if on_after_turn is not None:
                raw_after = on_after_turn(turn_idx, exec_result, exec_error, trace, proxy, self.blackboard)
                if isinstance(raw_after, Mapping):
                    after_meta = raw_after

            steps_after = int(after_meta.get("step_after", steps_before))
            after_cursor = after_meta.get("scene_cursor")
            if isinstance(after_cursor, Mapping):
                self.blackboard.advance_turn(turn_idx, scene_cursor=after_cursor)

            allow_done, done_blocked_note = self._evaluate_core_done_gate(
                exec_result,
                turn_idx=turn_idx,
                proxy=proxy,
                custom_gate=done_gate,
            )

            cur_cursor = self.blackboard.latest_scene_cursor
            digest_summary = (
                str(exec_result.get("summary") or "")
                if isinstance(exec_result, Mapping)
                else str(exec_result or "")
            )
            if done_blocked_note:
                digest_summary = f"{digest_summary} [BLOCKED: {done_blocked_note}]".strip()
            self.blackboard.record_turn_digest(
                turn=turn_idx,
                steps_before=steps_before,
                steps_after=steps_after,
                actions=[str(c.get("action") or "") for c in trace],
                summary=digest_summary,
                error=exec_error or done_blocked_note,
                scene_revision=None if cur_cursor is None else int(cur_cursor["revision"]),
            )

            stall_escalations = self.blackboard.ingest_trace_stall_events(trace, turn=turn_idx)
            budget_snap = proxy.budget_snapshot() if proxy is not None else None
            last_cmd_id = proxy.last_command_id if proxy is not None else self.blackboard.last_command_id

            hist_entry = _summarize_trace(
                turn_idx,
                exec_result,
                exec_error,
                trace,
                governance_note=done_blocked_note,
                last_command_id=last_cmd_id,
                budget_snapshot=budget_snap,
                stall_escalation_hints=stall_escalations,
                preview_chars=int(cfg.trace_preview_chars),
            )
            history.append(hist_entry)

            turn_rec = {
                "turn": turn_idx,
                "llm_wall_s": llm_wall_s,
                "turn_wall_s": round(time.monotonic() - t_turn0, 3),
                "session_resumed": resumed_this_turn,
                "session_id": session_id,
                "steps_before": steps_before,
                "steps_after": steps_after,
                "steps_delta": max(0, steps_after - steps_before),
                "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()[:16] if source else "",
                "ast_compliant": bool(ast_gate.get("compliant")),
                "result": exec_result,
                "error": exec_error,
                "governance_note": done_blocked_note,
                "last_command_id": last_cmd_id,
                "budget": budget_snap,
                "stall_escalation_hints": stall_escalations,
                "state_sync": state_sync,
                "scene_cursor": cur_cursor,
                "trace_count": len(trace),
                "trace": trace,
                "done_allowed": allow_done,
            }
            turn_records.append(turn_rec)
            (turns_dir / f"turn_{turn_idx:02d}_receipt.json").write_text(
                json.dumps(turn_rec, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            if cfg.verbose:
                print(
                    f"[sira-online t{turn_idx:02d}/{cfg.max_turns}] steps={steps_before}->{steps_after} "
                    f"calls={len(trace)} llm={llm_wall_s:.1f}s resumed={resumed_this_turn} "
                    f"err={exec_error!r} gate={done_blocked_note!r}",
                    flush=True,
                )

            if allow_done:
                actor_done = True
                is_handoff, handoff_reason = _parse_explicit_terminal_handoff(exec_result)
                if is_handoff:
                    terminal_handoff = True
                    actor_done_reason = f"terminal_handoff: {handoff_reason}"
                    stop_reason = "terminal_handoff"
                else:
                    actor_done_reason = (
                        str(exec_result.get("summary") or "actor_reported_done")
                        if isinstance(exec_result, Mapping)
                        else "actor_reported_done"
                    )
                    stop_reason = "actor_done"
                break
            if bool(after_meta.get("episode_ended")):
                stop_reason = str(after_meta.get("stop_reason") or "episode_ended")
                break

        finalize_receipt: dict[str, Any] | None = None
        if on_finalize is not None:
            raw_fin = on_finalize(self.client, tool_specs, journal_path, self.blackboard)
            if isinstance(raw_fin, Mapping):
                finalize_receipt = dict(raw_fin)

        summary = {
            "engine": "SiraAgentEngine.run_online_episode",
            "version_tag": cfg.version_tag,
            "instruction": instruction,
            "server_info": server_info,
            "provider": cfg.provider,
            "model": cfg.model,
            "reasoning_effort": cfg.reasoning_effort,
            "persistent_session_enabled": use_persistent,
            "session_resumed_turns": sum(1 for r in turn_records if r.get("session_resumed")),
            "turns_executed": len(turn_records),
            "max_turns": int(cfg.max_turns),
            "total_tool_calls": total_tool_calls,
            "pending_unknown_events": pending_unknown_events,
            "actor_done": actor_done,
            "terminal_handoff": terminal_handoff,
            "actor_done_reason": actor_done_reason,
            "stop_reason": stop_reason or ("max_turns_reached" if len(turn_records) >= int(cfg.max_turns) else "completed"),
            "wall_s": round(time.monotonic() - t_ep0, 3),
            "journal_path": str(journal_path),
            "finalize_receipt": finalize_receipt,
            "blackboard_final": self.blackboard.to_dict(),
            "turns": turn_records,
        }
        (out_path / "episode_summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return summary
