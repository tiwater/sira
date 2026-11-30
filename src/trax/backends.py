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
import time
from .model_profiles import agent_environment, cli_binary, dsh_profile_args
from .sandbox import CancellationToken
from typing import Any
import urllib.error
import urllib.request


def _local_completion(provider, model, prompt, timeout_s, token):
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
    with tempfile.TemporaryDirectory(prefix="trax-model-") as directory:
        with subprocess.Popen(command, cwd=directory, env=agent_environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, start_new_session=True) as proc:
            deadline = time.monotonic() + timeout_s
            try:
                while True:
                    if token:
                        token.raise_if_cancelled()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"{provider} exceeded its generation deadline")
                    try:
                        output, _ = proc.communicate(payload, timeout=min(0.2, remaining) if token else remaining)
                        break
                    except subprocess.TimeoutExpired:
                        payload = None
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if proc.returncode:
                raise RuntimeError(f"{provider} generation failed (exit {proc.returncode})")
    if provider == "agy_cli":
        for line in output.splitlines():
            event = json.loads(line)
            if event.get("event") == "result" and event["result"].get("status") == "SUCCESS":
                return event["result"]["response"]
        raise RuntimeError("AGY did not return a completed response")
    return output


def invoke_backend(
    provider: str,
    prompt: str,
    timeout_s: float,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    cancel_token: CancellationToken | None = None,
    images: tuple[Path, ...] = (),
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
    if provider == "codex_cli":
        binary = os.environ.get("TRAX_CODEX_BIN", "codex")
        # Keep project instructions, plugins and MCP out of the compiler context.
        # Authentication remains owned by Codex; never extract or forward OAuth tokens.
        with tempfile.TemporaryDirectory(prefix="craft-generation-") as directory:
            output = Path(directory) / "policy.txt"
            command = [
                binary, "exec", "--ignore-user-config", "--ignore-rules",
                "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                "-c", "features.shell_tool=false", "-c", 'web_search="disabled"',
                "-c", 'forced_login_method="chatgpt"',
                *(["-c", f'model_reasoning_effort="{effort}"'] if effort != "default" else []),
                "--cd", directory, "--model", model,
                "--output-last-message", str(output),
                *(arg for path in images for arg in ("--image", str(path.resolve(strict=True)))), "-",
            ]
            env = agent_environment()
            for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
                env.pop(key, None)
            try:
                if cancel_token is None:
                    result = subprocess.run(command, input=prompt, text=True,
                                            capture_output=True, timeout=timeout_s, env=env)
                else:
                    cancel_token.raise_if_cancelled()
                    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, text=True, env=env) as result:
                        deadline = time.monotonic() + timeout_s
                        data = prompt
                        try:
                            while True:
                                cancel_token.raise_if_cancelled()
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    raise subprocess.TimeoutExpired(command, timeout_s)
                                try:
                                    result.communicate(data, timeout=min(remaining, 0.1))
                                    break
                                except subprocess.TimeoutExpired:
                                    data = None
                        finally:
                            if result.poll() is None:
                                result.kill()
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"codex exec timed out after {timeout_s}s") from None
            if result.returncode:
                # CLI logs can contain prompt data; don't echo them to consumers.
                raise RuntimeError(f"codex exec failed (code={result.returncode}); check CLI login and quota")
            raw = output.read_text() if output.exists() else ""
        generator = "codex-cli-live"
    elif provider in {"agy_cli", "dsh_cli"}:
        binary = cli_binary(provider)
        raw = _local_completion(provider, model, prompt, timeout_s, cancel_token)
        generator = provider + "-live"
    elif provider == "openai_api":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is required for openai_api")
        body = json.dumps({"model": model, "input": prompt, "store": False,
                           "reasoning": {"effort": effort},
                           "tools": [], "max_output_tokens": 8192}).encode()
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses", data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OpenAI Responses API failed (HTTP {exc.code})") from None
        if payload.get("status") != "completed":
            raise RuntimeError("OpenAI Responses API did not complete the policy")
        raw = "\n".join(
            part["text"] for item in payload.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", []) if part.get("type") == "output_text"
        )
        generator, binary = "openai-api-live", "openai-responses-api"
    else:
        raise ValueError(f"Unknown TRAX_LLM_PROVIDER: {provider}")
    if not raw.strip():
        raise RuntimeError(f"{provider} returned an empty policy")
    return {"raw_output": raw, "generator": generator, "binary": binary,
            "model": model, "reasoning_effort": effort}
