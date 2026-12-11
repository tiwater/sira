"""Model transports extracted from ticos-edge; no execution authority or paid fallback.

TRAX_MODEL is required. TRAX_REASONING_EFFORT defaults to medium.
Codex CLI authentication remains CLI-owned; API uses OPENAI_API_KEY.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time
from .model_profiles import agent_environment, cli_binary, dsh_profile_args
from .sandbox import CancellationToken
from typing import Any, Callable
import urllib.error
import urllib.request

ProgressCallback = Callable[[dict[str, Any]], None]


def _emit_progress(on_progress: ProgressCallback | None, payload: dict[str, Any]) -> None:
    if on_progress is None:
        return
    try:
        on_progress(payload)
    except Exception:  # noqa: BLE001
        pass


def _consume_codex_jsonl(line: str, state: dict[str, Any]) -> dict[str, Any] | None:
    raw = line.strip()
    if not raw or not raw.startswith("{"):
        return None
    try:
        event = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None

    etype = str(event.get("type") or "")
    if isinstance(event.get("usage"), dict):
        state["usage"] = dict(event["usage"])
    elif isinstance((event.get("response") or {}).get("usage"), dict):
        state["usage"] = dict(event["response"]["usage"])
    items: dict[str, tuple[str, str]] = state.setdefault("items", {})
    item_order: list[str] = state.setdefault("item_order", [])

    if etype in {"item.started", "item.updated", "item.completed"} and isinstance(event.get("item"), dict):
        item = event["item"]
        itype = str(item.get("type") or "")
        iid = str(item.get("id") or f"{itype}-{len(item_order)}")
        text_parts: list[str] = []
        if isinstance(item.get("text"), str) and item["text"]:
            text_parts.append(item["text"])
        for field in ("summary", "content"):
            seq = item.get(field)
            if isinstance(seq, list):
                for part in seq:
                    if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                        text_parts.append(part["text"])
                    elif isinstance(part, str) and part:
                        text_parts.append(part)
        joined = "\n".join(text_parts).strip()
        if iid not in items:
            item_order.append(iid)
        items[iid] = (itype, joined)
    elif etype in {"response.reasoning_summary_text.delta", "agent_reasoning_delta"}:
        state["reasoning_delta"] = str(state.get("reasoning_delta") or "") + str(event.get("delta") or "")
    elif etype in {"response.output_text.delta", "agent_message_delta"}:
        state["draft_delta"] = str(state.get("draft_delta") or "") + str(event.get("delta") or "")
    elif isinstance(event.get("msg"), dict):
        msg = event["msg"]
        mtype = str(msg.get("type") or "")
        if mtype == "agent_reasoning_delta":
            state["reasoning_delta"] = str(state.get("reasoning_delta") or "") + str(msg.get("delta") or "")
        elif mtype == "agent_reasoning" and isinstance(msg.get("text"), str):
            state["reasoning_msg"] = msg["text"]
        elif mtype == "agent_message_delta":
            state["draft_delta"] = str(state.get("draft_delta") or "") + str(msg.get("delta") or "")
        elif mtype == "agent_message":
            txt = msg.get("message") if isinstance(msg.get("message"), str) else msg.get("text")
            if isinstance(txt, str):
                state["draft_msg"] = txt
        elif mtype == "token_count" and isinstance(msg.get("info"), dict):
            tu = msg["info"].get("total_token_usage") or msg["info"].get("last_token_usage")
            if isinstance(tu, dict):
                state["usage"] = dict(tu)

    item_reasoning = "\n\n".join(
        items[iid][1] for iid in item_order if items[iid][0] == "reasoning" and items[iid][1]
    )
    item_draft = "\n\n".join(
        items[iid][1]
        for iid in item_order
        if items[iid][0] in {"agent_message", "message", "output_text"} and items[iid][1]
    )
    reasoning = (item_reasoning or str(state.get("reasoning_msg") or "") or str(state.get("reasoning_delta") or "")).strip()
    draft = (item_draft or str(state.get("draft_msg") or "") or str(state.get("draft_delta") or "")).strip()
    if draft:
        state["last_draft"] = draft
    status = "generating_code" if draft else ("reasoning" if reasoning else ("thinking" if etype else "connecting"))
    snap = {
        "stream_status": status,
        "reasoning_preview": reasoning[-2400:] if reasoning else "",
        "draft_preview": draft[-6000:] if draft else "",
        "response_chars": len(draft) if draft else len(reasoning),
    }
    if snap == state.get("last_emitted"):
        return None
    state["last_emitted"] = dict(snap)
    return snap


def _run_streaming_subprocess(
    command: list[str],
    *,
    prompt_payload: str,
    timeout_s: float,
    cancel_token: CancellationToken | None,
    on_line: Callable[[str], None],
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout_label: str = "model process",
) -> int:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        start_new_session=True,
    ) as proc:
        def _write_stdin() -> None:
            if proc.stdin is None:
                return
            try:
                if prompt_payload:
                    proc.stdin.write(prompt_payload)
                    proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        def _read_stdout() -> None:
            if proc.stdout is None:
                return
            try:
                for raw_line in iter(proc.stdout.readline, ""):
                    on_line(raw_line)
            except (OSError, ValueError):
                pass

        writer = threading.Thread(target=_write_stdin, daemon=True)
        reader = threading.Thread(target=_read_stdout, daemon=True)
        writer.start()
        reader.start()
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(timeout_label)
                try:
                    proc.wait(timeout=min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
            reader.join(timeout=1.0)
            writer.join(timeout=0.5)
        return int(proc.returncode or 0)


def _local_completion(
    provider: str,
    model: str,
    prompt: str,
    timeout_s: float,
    token: CancellationToken | None,
    on_progress: ProgressCallback | None = None,
) -> tuple[str, dict[str, Any] | None]:
    binary = cli_binary(provider)
    if provider == "agy_cli":
        deny = [action + "(*)" for action in ("command", "mcp", "read_file", "write_file", "read_url", "execute_url")]
        settings = {"allowNonWorkspaceAccess": False, "permissions": {"deny": deny}}
        command = [binary, "--model", model, "--sandbox", "--disable-slash-commands",
                   "--settings", json.dumps(settings), "--input-format", "stream-json", "--output-format", "stream-json"]
        payload = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
    else:
        command = [binary, "run", "--provider", "deepseek-official", "--model", model,
                   "--permission-mode", "read-only", "--output-format", "text", *dsh_profile_args()]
        payload = prompt

    lines: list[str] = []
    acc_thought: list[str] = []
    acc_draft: list[str] = []

    def _handle_line(line: str) -> None:
        lines.append(line)
        if on_progress is None:
            return
        if provider == "agy_cli":
            s = line.strip()
            if not s.startswith("{"):
                return
            try:
                ev = json.loads(s)
            except ValueError:
                return
            if not isinstance(ev, dict):
                return
            if ev.get("event") in {"thought", "reasoning"} and isinstance(ev.get("text"), str):
                acc_thought.append(ev["text"])
            elif ev.get("event") in {"delta", "message", "assistant"}:
                txt = ev.get("text") or (ev.get("message") or {}).get("content")
                if isinstance(txt, str):
                    acc_draft.append(txt)
            elif ev.get("event") == "result" and isinstance((ev.get("result") or {}).get("response"), str):
                acc_draft.clear()
                acc_draft.append(ev["result"]["response"])
            r_txt = "".join(acc_thought).strip()
            d_txt = "".join(acc_draft).strip()
            _emit_progress(
                on_progress,
                {
                    "stream_status": "generating_code" if d_txt else ("reasoning" if r_txt else "thinking"),
                    "reasoning_preview": r_txt[-2400:],
                    "draft_preview": d_txt[-6000:],
                    "response_chars": len(d_txt) if d_txt else len(r_txt),
                },
            )
        else:
            acc_draft.append(line)
            d_txt = "".join(acc_draft)
            _emit_progress(
                on_progress,
                {
                    "stream_status": "generating_code",
                    "reasoning_preview": "",
                    "draft_preview": d_txt[-6000:],
                    "response_chars": len(d_txt),
                },
            )

    with tempfile.TemporaryDirectory(prefix="trax-model-") as directory:
        rc = _run_streaming_subprocess(
            command,
            prompt_payload=payload,
            timeout_s=timeout_s,
            cancel_token=token,
            on_line=_handle_line,
            cwd=directory,
            env=agent_environment(),
            timeout_label=f"{provider} exceeded its generation deadline",
        )
        if rc:
            raise RuntimeError(f"{provider} generation failed (exit {rc})")
    output = "".join(lines)
    if provider == "agy_cli":
        for line in output.splitlines():
            event = json.loads(line)
            if event.get("event") == "result" and event["result"].get("status") == "SUCCESS":
                res_obj = event["result"]
                u = res_obj.get("usage") if isinstance(res_obj.get("usage"), dict) else (event.get("usage") if isinstance(event.get("usage"), dict) else None)
                return res_obj["response"], u
        raise RuntimeError("AGY did not return a completed response")
    return output, None


def _extract_codex_jsonl_meta(stdout_text: str) -> tuple[str | None, dict[str, Any] | None]:
    tid_out: str | None = None
    usage_out: dict[str, Any] | None = None
    for line in (stdout_text or "").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if isinstance(ev, dict):
            tid = ev.get("thread_id") or ev.get("session_id")
            if tid_out is None and isinstance(tid, str) and tid.strip():
                tid_out = tid.strip()
            if isinstance(ev.get("usage"), dict):
                usage_out = dict(ev["usage"])
            elif isinstance((ev.get("response") or {}).get("usage"), dict):
                usage_out = dict(ev["response"]["usage"])
            elif isinstance((ev.get("msg") or {}).get("info"), dict):
                tu = ev["msg"]["info"].get("total_token_usage") or ev["msg"]["info"].get("last_token_usage")
                if isinstance(tu, dict):
                    usage_out = dict(tu)
    return tid_out, usage_out


def invoke_backend(
    provider: str,
    prompt: str,
    timeout_s: float,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    cancel_token: CancellationToken | None = None,
    images: tuple[Path, ...] = (),
    on_progress: ProgressCallback | None = None,
    session_id: str | None = None,
    persistent_session: bool = False,
) -> dict[str, Any]:
    effort = (reasoning_effort if reasoning_effort is not None else os.environ.get("TRAX_REASONING_EFFORT", "medium")).strip()
    allowed_efforts = {"low", "medium", "high", "xhigh"}
    if provider == "codex_cli":
        allowed_efforts.update(("none", "minimal", "max", "ultra", "default"))
    if provider == "agy_cli":
        allowed_efforts.update(("max", "default"))
    if provider == "dsh_cli":
        allowed_efforts = {"default"}
    if effort not in allowed_efforts:
        raise ValueError("Unsupported TRAX_REASONING_EFFORT for this provider")
    resolved_model = (model if model is not None else os.environ.get("TRAX_MODEL", "")).strip()
    if not resolved_model:
        raise ValueError("TRAX_MODEL must name an available model for the selected backend")
    model = resolved_model
    if images and provider != "codex_cli":
        raise ValueError("Image attachments require codex_cli")
    captured_session_id: str | None = None
    raw_usage: dict[str, Any] | None = None
    if provider == "codex_cli":
        binary = os.environ.get("TRAX_CODEX_BIN", "codex")
        use_persistent = bool(persistent_session)
        resume_sid = str(session_id).strip() if (use_persistent and session_id) else None
        need_json = True
        # Keep project instructions, plugins and MCP out of the compiler context.
        # Authentication remains owned by Codex; never extract or forward OAuth tokens.
        with tempfile.TemporaryDirectory(prefix="craft-generation-") as directory:
            output = Path(directory) / "policy.txt"
            if resume_sid:
                command = [
                    binary, "exec", "resume", "--ignore-user-config", "--ignore-rules",
                    "--skip-git-repo-check",
                    "-c", "features.shell_tool=false", "-c", 'web_search="disabled"',
                    "-c", 'forced_login_method="chatgpt"',
                    *(["-c", f'model_reasoning_effort="{effort}"'] if effort != "default" else []),
                    *(["--json"] if need_json else []),
                    "--model", model,
                    "--output-last-message", str(output),
                    *(arg for path in images for arg in ("--image", str(path.resolve(strict=True)))),
                    resume_sid, "-",
                ]
            else:
                command = [
                    binary, "exec", "--ignore-user-config", "--ignore-rules",
                    *([] if use_persistent else ["--ephemeral"]),
                    "--skip-git-repo-check", "--sandbox", "read-only",
                    "-c", "features.shell_tool=false", "-c", 'web_search="disabled"',
                    "-c", 'forced_login_method="chatgpt"',
                    *(["-c", f'model_reasoning_effort="{effort}"'] if effort != "default" else []),
                    *(["--json"] if need_json else []),
                    "--cd", directory, "--model", model,
                    "--output-last-message", str(output),
                    *(arg for path in images for arg in ("--image", str(path.resolve(strict=True)))), "-",
                ]
            env = agent_environment()
            for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
                env.pop(key, None)
            codex_state: dict[str, Any] = {}
            if cancel_token is None and on_progress is None:
                try:
                    result = subprocess.run(command, cwd=directory, input=prompt, text=True,
                                            capture_output=True, timeout=timeout_s, env=env)
                except subprocess.TimeoutExpired:
                    raise TimeoutError(f"codex exec timed out after {timeout_s}s") from None
                rc = result.returncode
                tid_parsed, raw_usage = _extract_codex_jsonl_meta(getattr(result, "stdout", "") or "")
                if use_persistent:
                    captured_session_id = tid_parsed or resume_sid
            else:
                _emit_progress(on_progress, {"stream_status": "connecting", "reasoning_preview": "", "draft_preview": "", "response_chars": 0})

                def _on_codex_line(line: str) -> None:
                    if use_persistent and "thread_id" not in codex_state:
                        tid, _ = _extract_codex_jsonl_meta(line)
                        if tid:
                            codex_state["thread_id"] = tid
                    snap = _consume_codex_jsonl(line, codex_state)
                    if snap is not None:
                        _emit_progress(on_progress, snap)

                rc = _run_streaming_subprocess(
                    command,
                    prompt_payload=prompt,
                    timeout_s=timeout_s,
                    cancel_token=cancel_token,
                    on_line=_on_codex_line,
                    cwd=directory,
                    env=env,
                    timeout_label=f"codex exec timed out after {timeout_s}s",
                )
                if use_persistent:
                    captured_session_id = str(codex_state.get("thread_id") or "") or resume_sid
                if isinstance(codex_state.get("usage"), dict):
                    raw_usage = dict(codex_state["usage"])
            if rc:
                # CLI logs can contain prompt data; don't echo them to consumers.
                raise RuntimeError(f"codex exec failed (code={rc}); check CLI login and quota")
            raw = output.read_text() if output.exists() else str(codex_state.get("last_draft") or "")
        generator = "codex-cli-live"
    elif provider in {"agy_cli", "dsh_cli"}:
        binary = cli_binary(provider)
        raw, raw_usage = _local_completion(provider, model, prompt, timeout_s, cancel_token, on_progress=on_progress)
        generator = provider + "-live"
    elif provider == "openai_api":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is required for openai_api")
        req_dict: dict[str, Any] = {
            "model": model,
            "input": prompt,
            "store": False,
            "reasoning": {"effort": effort},
            "tools": [],
            "max_output_tokens": 8192,
        }
        if on_progress is not None:
            req_dict["stream"] = True
        body = json.dumps(req_dict).encode()
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        if on_progress is not None:
            headers["Accept"] = "text/event-stream"
        request = urllib.request.Request("https://api.openai.com/v1/responses", data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                if on_progress is None:
                    payload = json.load(response)
                    if payload.get("status") != "completed":
                        raise RuntimeError("OpenAI Responses API did not complete the policy")
                    if isinstance(payload.get("usage"), dict):
                        raw_usage = dict(payload["usage"])
                    raw = "\n".join(
                        part["text"] for item in payload.get("output", [])
                        if item.get("type") == "message"
                        for part in item.get("content", []) if part.get("type") == "output_text"
                    )
                else:
                    _emit_progress(on_progress, {"stream_status": "connecting", "reasoning_preview": "", "draft_preview": "", "response_chars": 0})
                    r_parts: list[str] = []
                    d_parts: list[str] = []
                    completed_payload: dict[str, Any] | None = None
                    for raw_bytes in response:
                        if cancel_token is not None:
                            cancel_token.raise_if_cancelled()
                        line_str = raw_bytes.decode("utf-8", errors="replace").strip() if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes).strip()
                        if not line_str.startswith("data:"):
                            continue
                        data_str = line_str[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            ev = json.loads(data_str)
                        except ValueError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        et = str(ev.get("type") or "")
                        if et == "response.reasoning_summary_text.delta" and isinstance(ev.get("delta"), str):
                            r_parts.append(ev["delta"])
                        elif et == "response.output_text.delta" and isinstance(ev.get("delta"), str):
                            d_parts.append(ev["delta"])
                        elif et == "response.completed" and isinstance(ev.get("response"), dict):
                            completed_payload = ev["response"]
                        r_now = "".join(r_parts)
                        d_now = "".join(d_parts)
                        _emit_progress(
                            on_progress,
                            {
                                "stream_status": "generating_code" if d_now else ("reasoning" if r_now else "thinking"),
                                "reasoning_preview": r_now[-2400:],
                                "draft_preview": d_now[-6000:],
                                "response_chars": len(d_now) if d_now else len(r_now),
                            },
                        )
                    if completed_payload is not None:
                        if completed_payload.get("status") != "completed":
                            raise RuntimeError("OpenAI Responses API did not complete the policy")
                        if isinstance(completed_payload.get("usage"), dict):
                            raw_usage = dict(completed_payload["usage"])
                        raw_completed = "\n".join(
                            part["text"] for item in completed_payload.get("output", [])
                            if item.get("type") == "message"
                            for part in item.get("content", []) if part.get("type") == "output_text"
                        )
                        raw = raw_completed or "".join(d_parts)
                    else:
                        raw = "".join(d_parts)
                        if not raw.strip():
                            raise RuntimeError("OpenAI Responses API stream ended before completion")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OpenAI Responses API failed (HTTP {exc.code})") from None
        generator, binary = "openai-api-live", "openai-responses-api"
    else:
        raise ValueError(f"Unknown TRAX_LLM_PROVIDER: {provider}")
    if not raw.strip():
        raise RuntimeError(f"{provider} returned an empty policy")
    out_dict: dict[str, Any] = {
        "raw_output": raw,
        "generator": generator,
        "binary": binary,
        "model": model,
        "reasoning_effort": effort,
    }
    if raw_usage is not None:
        out_dict["usage"] = raw_usage
    if persistent_session and captured_session_id:
        out_dict["session_id"] = captured_session_id
    return out_dict
