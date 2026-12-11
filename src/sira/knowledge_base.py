"""Git-versioned Executable Knowledge Base (`workspace/knowledge/`) and Audit Trace Store (`workspace/traces/`).

Pure Python stdlib (zero external dependencies). Implements SIRA's governed four-zone workspace:
  1. `knowledge/`   — Independent Git repository for versioned robot knowledge:
                      * `FACTS.md`      (Runtime-owned objective physical & MCP facts; LLM read-only)
                      * `FORBIDDEN.md`  (4-Layer attribution negative constraints; deduplicated)
                      * `probes/`       (Executed diagnostic exploration Python scripts)
                      * `policies/`     (Compiled & repaired task Python policies)
                      * `skills/<emb>/` (Contract-bound, evidence-tiered verified `SKILL.md` + `skill.py`)
  2. `runtime/`     — ACID SQLite WAL transactional ledgers (`agent_journal.sqlite`, `mcp_journal.sqlite`)
  3. `traces/`      — Append-only JSONL audit receipts (`llm_calls.jsonl`, `mcp_wire.jsonl`)
  4. `recordings/`  — Raw telemetry & verification snapshots (`<run_id>.json`)

Git Governance Invariant:
  All exploration and repair iterations commit on isolated `session/<embodiment>/<task>-<ts>` branches.
  Only policies passing AST preflight + independent `verify_task=PASS` + zero non-idempotent violations
  are promoted via `--no-ff` merge onto protected `main` with an immutable `verified/...` Git tag.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None  # type: ignore[assignment]
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
from uuid import uuid4
from typing import Any, Callable, Mapping, Sequence

from .contracts import digest
from .llm import strip_code_fence
from .self_audit import project_verifier_feedback_for_model
from .mcp_protocol import MCP_CONTRACT_DIGEST_VERSION, canonicalize_mcp_tool_contracts, check_mcp_contract_compatibility
from .probing import classify_probe_finding_provenance, splice_repaired_subroutines
from .self_audit import _utc_iso, compact_json_preview


def _distill_probe_return_value(ret_val: Any, *, max_chars: int = 1200) -> str:
    if isinstance(ret_val, Mapping):
        narrative = {"status", "summary", "note", "notes", "reason"}
        ordered: dict[str, Any] = {str(k): v for k, v in ret_val.items() if str(k) not in narrative}
        if "status" in ret_val: ordered["status"] = ret_val["status"]
        if "summary" in ret_val: ordered["summary"] = str(ret_val["summary"])[:64]
        return compact_json_preview(ordered, max_chars=max_chars, max_depth=6, max_dict_items=28, max_list_items=8, max_str_chars=72)
    return compact_json_preview(ret_val, max_chars=max_chars, max_depth=6, max_dict_items=28, max_list_items=8, max_str_chars=72)


def _utc_compact() -> str: return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
def _slug(text: str) -> str: return re.sub(r"[^a-zA-Z0-9._-]+", "-", str(text or "default").strip()).strip("-").lower()[:48] or "default"

def _atomic_write_text(path: Path, content: str, *, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(content); fh.flush(); os.fsync(fh.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)

def _require_stage1_writable_split(split_kind: str) -> None:
    if str(split_kind or "seen_dev").strip() != "seen_dev": raise PermissionError(f"Quarantined split {split_kind!r} cannot write to Stage-1 ExecutableKnowledgeBase.")

class AuditTraceStore:
    """Append-only JSONL audit store under `workspace/traces/` and `workspace/recordings/`."""
    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.traces_dir, self.recordings_dir, self.runtime_dir = self.workspace_dir / "traces", self.workspace_dir / "recordings", self.workspace_dir / "runtime"
        for d in (self.traces_dir, self.recordings_dir, self.runtime_dir): d.mkdir(parents=True, exist_ok=True)
        self._lock = _CrossProcessRLock(self.traces_dir / ".append.lock")
    @property
    def llm_log_path(self) -> Path: return self.traces_dir / "llm_calls.jsonl"
    @property
    def mcp_wire_path(self) -> Path: return self.traces_dir / "mcp_wire.jsonl"
    def _append(self, path: Path, record: Mapping[str, Any]) -> None:
        with self._lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"recorded_utc": _utc_iso(), **record}, ensure_ascii=False) + "\n")
    def append_llm_call(self, record: Mapping[str, Any]) -> None: self._append(self.llm_log_path, record)
    def append_mcp_wire(self, record: Mapping[str, Any]) -> None: self._append(self.mcp_wire_path, record)
    def save_recording(self, run_id: str, payload: Mapping[str, Any], *, evolve_run_id: str | None = None,
                       split_kind: str = "seen_dev") -> Path:
        stem = _slug(run_id)
        document = {"recorded_utc": _utc_iso(), **payload, "recording_id": run_id}
        if evolve_run_id is not None:
            _require_stage1_writable_split(split_kind)
            document.update(evolve_run_id=evolve_run_id, split_kind=split_kind)
            stem += "--" + _slug(evolve_run_id)
        content = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
        out = self.recordings_dir / f"{stem}.json"
        while True:
            try:
                _atomic_write_text(out, content, replace=False)
                return out
            except FileExistsError:
                out = self.recordings_dir / f"{stem}--{uuid4().hex}.json"
    def stats(self) -> dict[str, Any]:
        _cl = lambda p: sum(1 for _ in p.open("r", encoding="utf-8", errors="ignore")) if p.is_file() else 0
        recs = list(self.recordings_dir.glob("*.json")) if self.recordings_dir.is_dir() else []
        sqlites = [p.name for p in sorted(self.runtime_dir.glob("*.sqlite"))] if self.runtime_dir.is_dir() else []
        return {"runtime_dir": str(self.runtime_dir.name), "sqlite_ledgers": sqlites, "llm_calls_logged": _cl(self.llm_log_path), "mcp_wire_logged": _cl(self.mcp_wire_path), "recordings_count": len(recs)}


class _CrossProcessRLock:
    """Reentrant thread + cross-process advisory file lock with fresh-disk reload and rollback hooks (`sira-abm`)."""
    def __init__(self, lock_path: Path, on_enter: Callable[[], None] | None = None, on_rollback: Callable[[], None] | None = None) -> None:
        self._tlock, self._path, self._on_enter, self._on_rollback, self._depth, self._fd = threading.RLock(), lock_path, on_enter, on_rollback, 0, None
    def __enter__(self) -> _CrossProcessRLock:
        self._tlock.acquire()
        if self._depth == 0:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, 0o600)
            if _fcntl is not None: _fcntl.flock(self._fd, _fcntl.LOCK_EX)
            if self._on_enter is not None: self._on_enter()
        self._depth += 1
        return self
    def __exit__(self, exc_type: Any, _v: Any, _tb: Any) -> None:
        self._depth -= 1
        try:
            if self._depth == 0:
                if exc_type is not None:
                    cb = self._on_rollback or self._on_enter
                    if cb is not None:
                        try: cb()
                        except Exception: pass  # noqa: BLE001
                if self._fd is not None:
                    try:
                        if _fcntl is not None: _fcntl.flock(self._fd, _fcntl.LOCK_UN)
                    finally:
                        os.close(self._fd); self._fd = None
        finally: self._tlock.release()


_RETRIEVAL_STOP_TOKENS = frozenset({
    "a", "an", "and", "at", "by", "do", "for", "from", "in", "into", "is", "it",
    "of", "on", "only", "or", "robot", "run", "scene", "state", "task", "the", "to", "using", "with", "workspace",
})


def _rel_tokens(*parts: str | None) -> set[str]:
    raw = " ".join(str(p or "") for p in parts).lower()
    return {t for t in re.findall(r"[a-z0-9]{2,}", raw) if t not in _RETRIEVAL_STOP_TOKENS and not t.isdigit()}


class ExecutableKnowledgeBase:
    """Git-versioned Executable Robot Knowledge Base under `workspace/knowledge/`."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.repo_dir = self.workspace_dir / "knowledge"
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self._facts_state_path = self.repo_dir / ".sira_facts_index.json"
        self._legacy_facts_state_path = self.repo_dir / ".trax_facts_index.json"
        self._forbidden_state_path = self.repo_dir / ".sira_forbidden_index.json"
        self._legacy_forbidden_state_path = self.repo_dir / ".trax_forbidden_index.json"
        self._facts: dict[str, dict[str, Any]] = {}
        self._forbidden: dict[str, dict[str, Any]] = {}
        self._active_branch: str = "main"
        self.last_retrieval_receipt: dict[str, Any] | None = None
        self._lock = _CrossProcessRLock(
            self.workspace_dir / ".sira_ekb.lock", on_enter=self._load_indexes, on_rollback=self._rollback_uncommitted_indexes,
        )
        self._ensure_git_repo()
        with self._lock:
            pass

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(["git", *args], cwd=str(self.repo_dir), capture_output=True, text=True, check=False)
        if check and proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc

    def _rollback_uncommitted_indexes(self) -> None:
        if (self.repo_dir / ".git").is_dir():
            for rel in ("FACTS.md", self._facts_state_path.name, "FORBIDDEN.md", self._forbidden_state_path.name):
                self._git("checkout", "HEAD", "--", rel, check=False)
        self._load_indexes()

    def _ensure_git_repo(self) -> None:
        with self._lock:
            git_dir = self.repo_dir / ".git"
            if not git_dir.is_dir():
                init = self._git("init", "-b", "main", check=False)
                if init.returncode != 0:
                    self._git("init")
                    self._git("checkout", "-B", "main")
                self._git("config", "user.name", "SIRA Runtime")
                self._git("config", "user.email", "sira-runtime@tiwater.local")
                self._git("config", "commit.gpgsign", "false")
                for sub in ("probes", "policies", "skills"):
                    (self.repo_dir / sub).mkdir(parents=True, exist_ok=True)
                self._write_facts_md()
                self._write_forbidden_md()
                (self.repo_dir / "README.md").write_text(
                    "# SIRA Executable Knowledge Base\n\n"
                    "- `FACTS.md`: Runtime-owned objective physical & MCP contract invariants (LLM read-only).\n"
                    "- `FORBIDDEN.md`: 4-Layer attribution deduplicated negative constraints.\n"
                    "- `probes/`: Executed diagnostic exploration scripts.\n"
                    "- `policies/`: Compiled task Python policies.\n"
                    "- `skills/<embodiment>/`: Contract-bound, evidence-tiered verified skills promoted to `main`.\n",
                    encoding="utf-8",
                )
                self._git("add", "-A")
                self._git("commit", "-m", "chore(kb): initialize SIRA executable knowledge base")
            else:
                self.current_branch()

    def _load_indexes(self) -> None:
        def load(path, legacy, current):
            source = path if path.is_file() else legacy
            try:
                return json.loads(source.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return current
            except ValueError:
                return {}
        self._facts = load(self._facts_state_path, self._legacy_facts_state_path, self._facts)
        self._forbidden = load(self._forbidden_state_path, self._legacy_forbidden_state_path, self._forbidden)

    @staticmethod
    def _facts_scope_key(embodiment_id: str, evidence_source: str, mcp_tools_sha256: str) -> str:
        return f"{_slug(embodiment_id)}::{str(evidence_source or 'simulator').strip()}::{(mcp_tools_sha256 or '')[:16]}"

    def _render_facts_records(
        self, records: Sequence[tuple[str, Mapping[str, Any]]], *,
        filter_task_id: str | None = None, filter_seed: int | None = None,
    ) -> list[str]:
        out: list[str] = []
        for _scope_key, rec in records:
            emb_id = str(rec.get("embodiment_id") or _scope_key.split("::")[0])
            ev_tier = str(rec.get("evidence_source") or "simulator")
            sha_short = str(rec.get("mcp_tools_sha256") or "")
            out.append(f"## Embodiment: `{emb_id}` (tier=`{ev_tier}`, contract=`{sha_short or 'unscoped'}`)")
            out.append(f"- **Evidence tier:** `{ev_tier}`")
            out.append(f"- **MCP tools contract (`sha256`):** `{sha_short}` ({rec.get('tools_count', 0)} tools)")
            if rec.get("non_idempotent_tools"):
                out.append(f"- **Non-idempotent / journaled tools:** `{', '.join(rec['non_idempotent_tools'])}`")
            if rec.get("workspace_bounds_m"):
                out.append(f"- **Workspace bounds (m):** `{json.dumps(rec['workspace_bounds_m'], sort_keys=True)}`")
            if rec.get("preferred_reach_range_m"):
                out.append(f"- **Preferred reach range (m):** `{json.dumps(rec['preferred_reach_range_m'])}`")
            if rec.get("max_jaw_width_m") is not None:
                out.append(f"- **Max jaw width (m):** `{rec['max_jaw_width_m']}`")
            if rec.get("empirical_budget_step_calibration"):
                out.append(f"- **Empirical budget steps per primitive (`remaining_steps` delta):** `{json.dumps(rec['empirical_budget_step_calibration'], sort_keys=True)}`")
            if rec.get("empirical_step_calibration"):
                out.append(f"- **Empirical physical steps per primitive (internal substeps, not budget):** `{json.dumps(rec['empirical_step_calibration'], sort_keys=True)}`")
            if rec.get("observed_gripper_width_range_m"):
                out.append(f"- **Observed gripper width range (m):** `{json.dumps(rec['observed_gripper_width_range_m'])}`")
            if rec.get("measured_observations"):
                out.append("- **Measured host capability receipts:**")
                for item in rec["measured_observations"][-8:]:
                    out.append(f"  - {item}")
            ep_obs = [
                ep for ep in (rec.get("episode_transient_observations") or ())
                if isinstance(ep, Mapping)
                and (filter_task_id is None or ep.get("task_id") == filter_task_id)
                and (filter_seed is None or ep.get("seed") == int(filter_seed))
            ]
            if ep_obs:
                out.append("- **Episode-scoped trace-derived observations (`episode_transient` — re-confirm live across episodes):**")
                for ep in ep_obs[-6:]:
                    out.append(
                        f"  - [task=`{ep.get('task_id')}` seed={ep.get('seed')} R{ep.get('round')} "
                        f"tools={ep.get('source_tools')} cursors={ep.get('cursors')}] "
                        f"trace_derived={_distill_probe_return_value(ep.get('trace_derived_values'))}"
                    )
            out.append("")
        return out

    def _write_facts_md(self) -> None:
        lines = ["# SIRA Verified Physical & Interface Facts (`FACTS.md`)", "",
            "> **Ownership:** Runtime-written exclusively from live MCP telemetry and backend safeguards (read-only to LLM).",
            f"> **Updated:** {_utc_iso()}", ""]
        if not self._facts:
            lines.append("_(No live embodiment facts recorded yet. Run Stage 1 Exploration.)_")
        else:
            lines.extend(self._render_facts_records(sorted(self._facts.items())))
        _atomic_write_text(self.repo_dir / "FACTS.md", "\n".join(lines).rstrip() + "\n")
        _atomic_write_text(self._facts_state_path, json.dumps(self._facts, indent=2, sort_keys=True) + "\n")

    def _write_forbidden_md(self) -> None:
        lines = ["# SIRA Negative Constraints & Failure Boundaries (`FORBIDDEN.md`)", "",
            "> **Ownership:** Written exclusively by SIRA 4-Layer Attribution (deduplicated by failure class).",
            f"> **Updated:** {_utc_iso()}", ""]
        active_forb = [(k, it) for k, it in sorted(self._forbidden.items()) if not bool(it.get("retracted"))]
        if not active_forb:
            lines.append("_(No negative constraints recorded yet.)_")
        else:
            for _key, item in active_forb:
                lines.append(
                    f"- **`[{item['layer']}/{item['code']}]`** (embodiment=`{item['embodiment_id']}`, "
                    f"occurrences={item['count']}, evidence=`{item['evidence_source']}`): {item['summary']}"
                )
        _atomic_write_text(self.repo_dir / "FORBIDDEN.md", "\n".join(lines).rstrip() + "\n")
        _atomic_write_text(self._forbidden_state_path, json.dumps(self._forbidden, indent=2, sort_keys=True) + "\n")

    def get_main_head_sha(self) -> str:
        with self._lock:
            res = self._git("rev-parse", "refs/heads/main", check=False)
            return res.stdout.strip() if res.returncode == 0 else ""

    def current_branch(self) -> str:
        with self._lock:
            res = self._git("rev-parse", "--abbrev-ref", "HEAD", check=False)
            if res.returncode == 0 and res.stdout.strip():
                self._active_branch = res.stdout.strip()
            return self._active_branch

    def begin_session_branch(self, embodiment_id: str, task_id: str) -> str:
        """Create and switch to an isolated `session/<embodiment>/<task>-<ts>` branch off `main`."""
        with self._lock:
            # Guard against dirty working tree before switching branches
            dirty = self._git("status", "--porcelain", check=False).stdout.strip()
            if dirty:
                self._git("add", "-A")
                self._git("commit", "-m", "chore(kb): auto-save uncommitted session files before branch switch", check=False)
            self._git("checkout", "main")
            branch = f"session/{_slug(embodiment_id)}/{_slug(task_id)}-{_utc_compact()}"
            # Ensure unique branch name if two sessions start within the same second
            if self._git("show-ref", "--verify", "--quiet", f"refs/heads/{branch}", check=False).returncode == 0:
                branch = f"{branch}-{digest(f'{branch}-{_utc_iso()}')[:4]}"
            self._git("checkout", "-b", branch)
            self._active_branch = branch
            return branch

    def commit_if_dirty(self, subject: str, *, trailers: Mapping[str, str] | None = None, paths: Sequence[str] | None = None) -> str | None:
        with self._lock:
            scoped_paths = ([str(p) for p in paths if str(p).strip() and (self.repo_dir / str(p)).exists()] if paths is not None else None)
            if paths is not None and not scoped_paths:
                return None
            if scoped_paths:
                self._git("add", "--", *scoped_paths)
                st = self._git("status", "--porcelain", "--", *scoped_paths)
            else:
                self._git("add", "-A")
                st = self._git("status", "--porcelain")
            if not st.stdout.strip():
                return None
            msg = "\n".join([subject, *(["", *[f"{k}: {v}" for k, v in trailers.items()]] if trailers else [])])
            self._git("commit", "-m", msg, *(["--only", "--", *scoped_paths] if scoped_paths else []))
            return self._git("rev-parse", "--short", "HEAD").stdout.strip()

    def record_discovery_and_probe(
        self, *, embodiment_id: str, evidence_source: str, mcp_tools_sha256: str, tools: Sequence[Mapping[str, Any]],
        task_id: str, round_idx: int, probe_source: str, finding: Mapping[str, Any], obs_snapshot: Mapping[str, Any],
        seed: int = 0, mcp_trace: Sequence[Mapping[str, Any]] = (), split_kind: str = "seen_dev", evidence_id: str | None = None,
    ) -> str | None:
        """Runtime-write ONLY verified host capability/limit facts into `FACTS.md` (`sira-pef`) + save probe script."""
        _require_stage1_writable_split(split_kind)
        with self._lock:
            emb = _slug(embodiment_id)
            sha_short = (mcp_tools_sha256 or "")[:16]
            scope_key = self._facts_scope_key(emb, evidence_source, sha_short)
            rec = self._facts.setdefault(
                scope_key,
                {
                    "embodiment_id": emb, "evidence_source": evidence_source, "mcp_tools_sha256": sha_short,
                    "tools_count": len(tools), "non_idempotent_tools": [], "workspace_bounds_m": {},
                    "zones": {}, "measured_observations": [],
                },
            )
            if evidence_id:
                seen_ids = list(rec.get("processed_event_ids") or ())
                if evidence_id in seen_ids:
                    return None
                rec["processed_event_ids"] = [*seen_ids, str(evidence_id)][-64:]
            rec["embodiment_id"], rec["evidence_source"], rec["mcp_tools_sha256"], rec["tools_count"] = emb, evidence_source, sha_short, len(tools)
            rec["non_idempotent_tools"] = sorted(
                str(t["name"]) for t in tools
                if ((t.get("annotations") or {}).get("idempotentHint") is False) or bool((t.get("annotations") or {}).get("destructiveHint"))
            )
            obs_errs = obs_snapshot.get("_initial_observation_errors") if isinstance(obs_snapshot.get("_initial_observation_errors"), Mapping) else {}
            robot = obs_snapshot.get("get_robot_state") if "get_robot_state" not in obs_errs else None
            if isinstance(robot, Mapping):
                emb_block = robot.get("embodiment") if isinstance(robot.get("embodiment"), Mapping) else {}
                ws_bounds = robot.get("workspace_bounds_m") or emb_block.get("workspace_bounds_m")
                if ws_bounds: rec["workspace_bounds_m"] = dict(ws_bounds)
                if emb_block.get("preferred_reach_range_m"): rec["preferred_reach_range_m"] = list(emb_block["preferred_reach_range_m"])
                if emb_block.get("max_jaw_width_m") is not None: rec["max_jaw_width_m"] = float(emb_block["max_jaw_width_m"])

            eff_trace = list(mcp_trace) if mcp_trace else list(finding.get("mcp_trace") or ())
            eff_seed = int(finding.get("seed", seed))
            prov = classify_probe_finding_provenance(probe_source=probe_source, finding=finding, mcp_trace=eff_trace, task_id=task_id, seed=eff_seed)
            host_obs, unresolved = prov["host_observations"], prov["unresolved_observations"]
            if host_obs:
                obs_line = (
                    f"[{task_id}:s{eff_seed} R{round_idx} tier={evidence_source} contract={sha_short[:8]}] "
                    f"verified_host_calls={len(host_obs)}, tools={prov['source_tools']}, "
                    f"unresolved={len(unresolved)}, refusals={len(finding.get('limit_refusals') or [])}"
                )
                if obs_line not in rec["measured_observations"]:
                    rec["measured_observations"].append(obs_line)
                    rec["measured_observations"] = rec["measured_observations"][-12:]
                if prov["trace_derived_values"]:
                    ep_list = rec.setdefault("episode_transient_observations", [])
                    ep_entry = {
                        "task_id": task_id, "seed": eff_seed, "round": int(round_idx),
                        "source_tools": prov["source_tools"], "cursors": prov["episode_scope"]["cursors"],
                        "trace_derived_values": prov["trace_derived_values"],
                    }
                    if ep_entry not in ep_list:
                        ep_list.append(ep_entry)
                        rec["episode_transient_observations"] = ep_list[-12:]
            for ref in finding.get("limit_refusals") or []:
                self._add_forbidden_unlocked(embodiment_id=emb, evidence_source=evidence_source, mcp_tools_sha256=sha_short, layer="control", code="backend_limit_refusal", summary=f"{ref.get('tool')}: {ref.get('violated_limit')}", evidence_id=evidence_id)

            probes_dir = self.repo_dir / "probes"
            probes_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(probes_dir / f"{_slug(task_id)}_r{round_idx}.py", probe_source.rstrip() + "\n")
            self._write_facts_md()
            self._write_forbidden_md()
            return self.commit_if_dirty(
                f"explore({task_id}/r{round_idx}): record probe & measured facts on {emb}",
                trailers={"TRAX-Stage": f"explore_r{round_idx}", "TRAX-Embodiment": emb, "TRAX-MCP-Contract": mcp_tools_sha256[:16], "TRAX-Evidence": evidence_source},
            )

    def _add_forbidden_unlocked(
        self, *, embodiment_id: str, evidence_source: str, layer: str, code: str,
        summary: str, mcp_tools_sha256: str = "", evidence_id: str | None = None,
    ) -> None:
        if code in ("unknown", "out_of_camera_fov", "foreground_occlusion", "robot_self_occlusion", "insufficient_observability", "visibility_gap"):
            return
        sha_short = (mcp_tools_sha256 or "")[:16]
        key = f"{_slug(embodiment_id)}|{evidence_source}|{sha_short}|{layer}|{code}|{summary[:90]}"
        entry = self._forbidden.get(key)
        if entry is None:
            self._forbidden[key] = {
                "embodiment_id": _slug(embodiment_id), "evidence_source": evidence_source, "mcp_tools_sha256": sha_short,
                "layer": layer, "code": code, "summary": summary[:240], "count": 1, "last_utc": _utc_iso(),
                **({"event_ids": [str(evidence_id)]} if evidence_id else {}),
            }
        else:
            ev_ids = list(entry.get("event_ids") or ())
            if evidence_id and str(evidence_id) in ev_ids:
                return
            if evidence_id:
                entry["event_ids"] = [*ev_ids, str(evidence_id)][-64:]
            entry["count"] = int(entry.get("count", 1)) + 1
            entry["last_utc"] = _utc_iso()

    def retract_or_narrow_knowledge(
        self, *, embodiment_id: str, evidence_source: str, mcp_tools_sha256: str = "",
        fact_keys: Sequence[str] = (), forbidden_codes: Sequence[str] = (),
        narrowed_updates: Mapping[str, Any] | None = None, reason: str, contradicting_receipt_ref: str = "",
    ) -> dict[str, Any]:
        """Retract or narrow contradicted EKB facts/constraints while preserving full Git & index audit history (`sira-gyb`)."""
        with self._lock:
            emb = _slug(embodiment_id)
            sha_short = (mcp_tools_sha256 or "")[:16]
            ret_facts, ret_forb = 0, 0
            for k, rec in self._facts.items():
                if str(rec.get("embodiment_id") or k.split("::")[0]) != emb or str(rec.get("evidence_source") or "") != str(evidence_source):
                    continue
                if sha_short and rec.get("mcp_tools_sha256") and str(rec.get("mcp_tools_sha256")) != sha_short:
                    continue
                for fk in fact_keys:
                    if fk in rec:
                        rec.setdefault("retracted_facts", []).append({
                            "field": fk, "prior_value": rec.pop(fk), "reason": reason,
                            "contradicting_receipt_ref": contradicting_receipt_ref, "retracted_utc": _utc_iso(),
                        })
                        ret_facts += 1
                if narrowed_updates:
                    for nk, nv in narrowed_updates.items():
                        rec[str(nk)] = nv
            code_set = set(str(c) for c in forbidden_codes)
            for _k, item in self._forbidden.items():
                if str(item.get("embodiment_id") or "") != emb or str(item.get("evidence_source") or "") != str(evidence_source):
                    continue
                if sha_short and item.get("mcp_tools_sha256") and str(item.get("mcp_tools_sha256")) != sha_short:
                    continue
                if not item.get("retracted") and ("*" in code_set or str(item.get("code") or "") in code_set):
                    item["retracted"] = True
                    item["retracted_reason"] = str(reason)
                    item["retracted_receipt_ref"] = str(contradicting_receipt_ref)
                    item["retracted_utc"] = _utc_iso()
                    ret_forb += 1
            self._write_facts_md()
            self._write_forbidden_md()
            sha = self.commit_if_dirty(
                f"retract({emb}): retract/narrow contradicted EKB knowledge",
                trailers={"SIRA-Retraction-Reason": str(reason)[:120], "SIRA-Receipt-Ref": str(contradicting_receipt_ref)[:80]},
                paths=("FACTS.md", self._facts_state_path.name, "FORBIDDEN.md", self._forbidden_state_path.name),
            )
            return {"retracted_facts_count": ret_facts, "retracted_forbidden_count": ret_forb, "commit": sha}

    def record_policy_iteration(
        self, *, embodiment_id: str, evidence_source: str, mcp_tools_sha256: str, task_id: str,
        iter_index: int, origin: str, source: str, attribution: Mapping[str, Any] | None, passed: bool,
        split_kind: str = "seen_dev", evidence_id: str | None = None,
    ) -> str | None:
        """Write compiled/repaired policy to `policies/<task_id>.py`, update `FORBIDDEN.md` on failure, and commit."""
        _require_stage1_writable_split(split_kind)
        with self._lock:
            emb = _slug(embodiment_id)
            is_manual = str(origin or "").strip().lower() == "manual_edit" or "manual" in str(origin or "").lower()
            target_subdir = "manual_baselines" if is_manual else "policies"
            policies_dir = self.repo_dir / target_subdir
            policies_dir.mkdir(parents=True, exist_ok=True)
            rel_file = f"{target_subdir}/{_slug(task_id)}.py"
            _atomic_write_text(self.repo_dir / rel_file, source)

            staged_paths = [rel_file]
            if not is_manual and not passed and attribution and attribution.get("layer") not in (None, "none"):
                self._add_forbidden_unlocked(
                    embodiment_id=emb, evidence_source=evidence_source, mcp_tools_sha256=mcp_tools_sha256,
                    layer=str(attribution.get("layer") or "policy"), code=str(attribution.get("code") or "failed"),
                    summary=str(attribution.get("summary") or "execution failed"), evidence_id=evidence_id,
                )
                self._write_forbidden_md()
                staged_paths.extend(["FORBIDDEN.md", self._forbidden_state_path.name])

            verdict = "PASS" if passed else f"FAIL({(attribution or {}).get('code', 'pending')})"
            return self.commit_if_dirty(
                f"policy({task_id}/it{iter_index}): {origin} -> {verdict}",
                trailers={"TRAX-Source-SHA256": hashlib.sha256(source.encode()).hexdigest(), "TRAX-Stage": origin, "TRAX-Iter": str(iter_index), "TRAX-Verdict": verdict, "TRAX-Embodiment": emb, "TRAX-MCP-Contract": mcp_tools_sha256[:16], "TRAX-Evidence": evidence_source},
                paths=staged_paths,
            )

    def record_empirical_calibration(
        self, *, embodiment_id: str, evidence_source: str = "simulator", mcp_tools_sha256: str = "",
        step_stats_by_tool: Mapping[str, Mapping[str, Any]] | None = None, gripper_widths_m: Sequence[float] = (),
        split_kind: str = "seen_dev", evidence_id: str | None = None,
    ) -> None:
        """Runtime-only deterministic calibration update for FACTS.md (scoped by embodiment, tier, and contract)."""
        _require_stage1_writable_split(split_kind)
        with self._lock:
            emb = _slug(embodiment_id)
            sha_short = (mcp_tools_sha256 or "")[:16]
            scope_key = self._facts_scope_key(emb, evidence_source, sha_short)
            rec = self._facts.setdefault(
                scope_key,
                {
                    "embodiment_id": emb, "evidence_source": evidence_source, "mcp_tools_sha256": sha_short,
                    "tools_count": 0, "non_idempotent_tools": [], "workspace_bounds_m": {}, "zones": {}, "measured_observations": [],
                },
            )
            clean_w = [round(float(w), 5) for w in gripper_widths_m if isinstance(w, (int, float))]
            if evidence_id:
                ev_key = str(evidence_id)
                ev_sig = digest(json.dumps({"s": step_stats_by_tool or {}, "w": clean_w}, sort_keys=True))[:16]
                ev_digests = dict(rec.get("event_digests") or {})
                seen_ids = list(rec.get("processed_event_ids") or ())
                if ev_key in seen_ids:
                    if ev_digests.get(ev_key) not in (None, ev_sig):
                        raise ValueError(f"Conflicting empirical calibration payload for duplicate evidence_id={ev_key!r}")
                    return
                seen_ids = [*seen_ids, ev_key][-64:]
                rec["processed_event_ids"] = seen_ids
                ev_digests[ev_key] = ev_sig
                rec["event_digests"] = {k: ev_digests[k] for k in seen_ids if k in ev_digests}
            if step_stats_by_tool:
                cal, bcal = dict(rec.get("empirical_step_calibration") or {}), dict(rec.get("empirical_budget_step_calibration") or {})
                for tname, stat in step_stats_by_tool.items():
                    if not isinstance(stat, Mapping): continue
                    for target, k_avg, k_max in ((bcal, "budget_steps_avg", "budget_steps_max"), (cal, "phys_steps_avg", "phys_steps_max")):
                        a, m = stat.get(k_avg), stat.get(k_max)
                        if a is not None or m is not None:
                            prev = target.get(str(tname)) or {}
                            target[str(tname)] = {"avg": round(float(a if a is not None else m), 2), "max": round(max(float(prev.get("max", 0.0)), float(m if m is not None else a)), 2)}
                if bcal: rec["empirical_budget_step_calibration"] = bcal
                if cal: rec["empirical_step_calibration"] = cal
            if clean_w:
                prev_rng = rec.get("observed_gripper_width_range_m")
                lo, hi = min(clean_w), max(clean_w)
                if isinstance(prev_rng, Sequence) and len(prev_rng) >= 2:
                    lo, hi = min(lo, float(prev_rng[0])), max(hi, float(prev_rng[1]))
                rec["observed_gripper_width_range_m"] = [round(lo, 5), round(hi, 5)]
            self._write_facts_md()
            self.commit_if_dirty(
                f"facts({emb}): update empirical calibration",
                trailers={"TRAX-Stage": "calibration", "TRAX-Embodiment": emb, "TRAX-MCP-Contract": sha_short, "TRAX-Evidence": evidence_source},
                paths=("FACTS.md", self._facts_state_path.name),
            )

    def next_policy_semver_tag(self, *, bump: str = "patch") -> str:
        """Return next monotonic workspace policy SemVer tag (`policy/v0.1.0`, `policy/v0.1.1`, ...)."""
        with self._lock:
            res = self._git("tag", "-l", "policy/v*", check=False)
            versions = [(int(m.group(1)), int(m.group(2)), int(m.group(3))) for raw in (res.stdout or "").splitlines() if (m := re.fullmatch(r"policy/v(\d+)\.(\d+)\.(\d+)", raw.strip()))]
            if not versions: return "policy/v0.1.0"
            maj, minor, patch = max(versions)
            return f"policy/v{maj + 1}.0.0" if bump == "major" else (f"policy/v{maj}.{minor + 1}.0" if bump == "minor" else f"policy/v{maj}.{minor}.{patch + 1}")

    def promote_verified_skill_to_main(
        self, *, embodiment_id: str, evidence_source: str, mcp_tools_sha256: str, task_id: str,
        task_instruction: str, policy_source: str, verify_result: Mapping[str, Any], urdf_sha256: str = "",
        verified_seeds: Sequence[int] | None = None, min_verified_seeds: int = 1, spatial_requirements: Sequence[Mapping[str, Any]] = (),
        human_interventions: int = 0, regression_summary: Mapping[str, Any] | None = None, policy_semver: str | None = None,
        author_origin: str = "sira_llm", charter_satisfied: bool = False, verify_llm_lineage: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None, expected_main_sha: str | None = None,
    ) -> dict[str, Any]:
        """Stage a verified skill and merge `--no-ff` to `main` ONLY when authorship + charter + lineage + seed + regression gates pass."""
        norm_origin = str(author_origin or "").strip().lower()
        if not norm_origin or norm_origin == "manual_edit" or "manual" in norm_origin:
            raise ValueError(
                "Cannot promote manual console edit to ExecutableKnowledgeBase main: Stage-1 autonomous LLM authorship is required."
            )
        if not bool(verify_result.get("passed")):
            raise ValueError("Cannot promote unverified policy to main: independent verify_task did not pass.")
        if type(human_interventions) is not int or human_interventions != 0:
            raise ValueError(
                "Cannot promote assisted run to ExecutableKnowledgeBase: requires verified completion with human_interventions == 0."
            )

        if verified_seeds is None:
            raise ValueError("Cannot promote policy to ExecutableKnowledgeBase without explicit verified_seeds.")
        if isinstance(verified_seeds, (str, bytes)) or any(type(s) is not int for s in verified_seeds):
            raise ValueError("verified_seeds must be a sequence of explicit integer seeds.")
        unique_seeds = sorted(set(verified_seeds))
        if not unique_seeds:
            raise ValueError("Cannot promote policy to ExecutableKnowledgeBase without at least one verified seed.")
        req_seeds = max(1, int(min_verified_seeds))
        reg_ok = True if regression_summary is None else bool(regression_summary.get("all_passed", False))
        meets_main_gate = bool(charter_satisfied) and (len(unique_seeds) >= req_seeds) and reg_ok
        lineage_info: dict[str, Any] | None = None
        if meets_main_gate:
            if not verify_llm_lineage:
                raise ValueError(
                    "Cannot promote skill to ExecutableKnowledgeBase main with verify_llm_lineage=False: untruncated traces/llm_calls.jsonl lineage is mandatory."
                )
            lineage_info = self._verify_llm_synthesis_lineage(policy_source, evidence_source=evidence_source)
        spatial_reqs = [dict(r) for r in spatial_requirements]

        with self._lock:
            emb = _slug(embodiment_id)
            sk_name = _slug(task_id)
            sk_dir = self.repo_dir / "skills" / emb / sk_name
            sk_dir.mkdir(parents=True, exist_ok=True)

            normalized_src = policy_source.rstrip() + "\n"
            code_sha = digest(policy_source)[:16]
            source_sha = hashlib.sha256(normalized_src.encode("utf-8")).hexdigest()
            urdf_short = (urdf_sha256 or "")[:16]
            live_main_full = self._git("rev-parse", "refs/heads/main", check=False).stdout.strip()
            if meets_main_gate:
                main_meta_show = self._git("show", f"refs/heads/main:skills/{emb}/{sk_name}/meta.json", check=False)
                if main_meta_show.returncode == 0:
                    try:
                        m_prev = json.loads(main_meta_show.stdout)
                    except ValueError:
                        m_prev = {}
                    prev_seeds = sorted({int(s) for s in (m_prev.get("verified_seeds") or ())}) if isinstance(m_prev.get("verified_seeds"), Sequence) else []
                    prev_reg_raw = m_prev.get("regression_summary")
                    prev_req = int(m_prev.get("required_seeds") or len((prev_reg_raw or {}).get("required_seeds") or prev_seeds) or 1)
                    _norm_reg = lambda rg: (dict(rg) if isinstance(rg, Mapping) and int(rg.get("total") or 0) > 0 else None)
                    if (m_prev.get("embodiment_id") == emb and m_prev.get("skill_name") == sk_name
                        and m_prev.get("source_sha256") == source_sha and m_prev.get("mcp_tools_sha256") == mcp_tools_sha256[:16]
                        and str(m_prev.get("urdf_sha256") or "") == urdf_short and str(m_prev.get("evidence_source") or "") == str(evidence_source)
                        and prev_seeds == unique_seeds and len(prev_seeds) >= req_seeds and prev_req == req_seeds
                        and list(m_prev.get("spatial_requirements") or []) == spatial_reqs and _norm_reg(prev_reg_raw) == _norm_reg(regression_summary)
                        and m_prev.get("promotion_stage") == "verified_main"):
                        return {
                            "promoted": True, "idempotent_replay": True, "stage": "verified_main", "branch": "main",
                            "commit": live_main_full[:7], "tag": None, "skill_py_path": f"skills/{emb}/{sk_name}/skill.py",
                            "policy_version": m_prev.get("policy_version"), "verified_seeds": prev_seeds,
                            "required_seeds": req_seeds, "skill_path": f"skills/{emb}/{sk_name}/SKILL.md",
                        }
            has_parent_conflict = bool(meets_main_gate and expected_main_sha and live_main_full and not live_main_full.startswith(str(expected_main_sha).strip()))
            promo_stage = (
                "parent_ref_conflict"
                if has_parent_conflict
                else ("verified_main" if meets_main_gate else ("blocked_regression" if not reg_ok else ("blocked_slo" if not charter_satisfied else "candidate")))
            )
            semver_tag = (policy_semver or self.next_policy_semver_tag()) if (meets_main_gate and not has_parent_conflict) else None
            meta = {
                "skill_name": sk_name, "embodiment_id": emb, "mcp_tools_sha256": mcp_tools_sha256[:16],
                "mcp_contract_version": MCP_CONTRACT_DIGEST_VERSION,
                **({"mcp_tool_contracts": canonicalize_mcp_tool_contracts(tools)} if tools is not None else {}),
                "urdf_sha256": urdf_short, "task_instruction": str(task_instruction or ""),
                "evidence_source": evidence_source, "author_origin": str(author_origin), "code_sha256": code_sha, "source_sha256": source_sha,
                "provenance_kind": lineage_info["provenance_kind"] if lineage_info else ("fixture_evidence" if str(evidence_source).lower() == "fixture" else "official_run_provenance"),
                "lineage_mode": None if lineage_info is None else lineage_info["lineage_mode"],
                "verified_utc": _utc_iso(), "verified_seeds": unique_seeds, "required_seeds": req_seeds,
                "promotion_stage": promo_stage, "policy_version": semver_tag,
                # The knowledge base is a model-visible prompt summary and the source of later resumes, so it stores
                # the safe scorer projection only: no object poses, no unknown private scorer field (sira-kwzo).
                "verify_metrics": dict(project_verifier_feedback_for_model(verify_result).get("metrics") or {}),
                "verify_detail": str(project_verifier_feedback_for_model(verify_result).get("detail")
                                     or project_verifier_feedback_for_model(verify_result).get("summary") or ""),
                "spatial_requirements": spatial_reqs, "regression_summary": dict(regression_summary) if regression_summary is not None else None,
            }
            skill_md = "\n".join([
                "---", f"skill_name: {meta['skill_name']}", f"embodiment_id: {meta['embodiment_id']}", f"mcp_tools_sha256: {meta['mcp_tools_sha256']}",
                *([f"urdf_sha256: {urdf_short}"] if urdf_short else []), f"evidence_source: {meta['evidence_source']}", f"code_sha256: {meta['code_sha256']}",
                f"verified_seeds: {json.dumps(unique_seeds)}", f"promotion_stage: {meta['promotion_stage']}",
                *([f"policy_version: {semver_tag}"] if semver_tag else []),
                *([f"spatial_requirements: {json.dumps(spatial_reqs, sort_keys=True)}"] if spatial_reqs else []),
                f"verified_utc: {meta['verified_utc']}", "---", "", f"# Verified Skill: `{sk_name}` (`{emb}`)", "",
                f"- **Task Scope:** {task_instruction}", f"- **Independent Verification:** `{meta['verify_detail']}`",
                f"- **Verified Seeds:** `{unique_seeds}` (required >= {req_seeds})", f"- **Metrics:** `{json.dumps(meta['verify_metrics'], sort_keys=True)}`",
                f"- **Contract Binding:** Valid only while MCP `tools/list` digest equals `{meta['mcp_tools_sha256']}`" + (f" and URDF digest equals `{urdf_short}`." if urdf_short else "."), "",
            ])
            _atomic_write_text(sk_dir / "SKILL.md", skill_md)
            _atomic_write_text(sk_dir / "skill.py", normalized_src)
            _atomic_write_text(sk_dir / "meta.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
            self._rebuild_skill_index_unlocked(emb)

            cur_branch = self.current_branch()
            stage_word = f"promote verified executable skill ({semver_tag})" if (meets_main_gate and not has_parent_conflict) else ("parent ref conflict on main" if has_parent_conflict else ("blocked by regression gate" if not reg_ok else "stage candidate skill (awaiting multi-seed gate)"))
            trailers = {"TRAX-Skill": sk_name, "TRAX-MCP-Contract": mcp_tools_sha256[:16], "TRAX-Evidence": evidence_source, "TRAX-Verified-Seeds": ",".join(str(s) for s in unique_seeds), "SIRA-Policy-SHA": code_sha}
            if semver_tag:
                trailers["SIRA-Policy-Version"] = semver_tag
            if regression_summary is not None:
                trailers["SIRA-Regression-Passed"] = f"{regression_summary.get('passed', 0)}/{regression_summary.get('total', 0)}"
            commit_sha = self.commit_if_dirty(f"skill({emb}/{sk_name}): {stage_word} (sha={code_sha[:8]})", trailers=trailers)

            if not meets_main_gate or has_parent_conflict:
                return {
                    "promoted": False, "idempotent_replay": False, "stage": promo_stage, "branch": cur_branch,
                    "commit": commit_sha or self._git("rev-parse", "--short", "HEAD").stdout.strip(),
                    "tag": None, "policy_version": None, "verified_seeds": unique_seeds, "required_seeds": req_seeds,
                    "regressed_tasks": list((regression_summary or {}).get("failed_tasks") or []), "skill_path": f"skills/{emb}/{sk_name}/SKILL.md",
                    **({"expected_main_sha": expected_main_sha, "actual_main_sha": live_main_full[:12], "requires_reverification": True} if has_parent_conflict else {}),
                }

            tag_name = f"verified/{emb}/{sk_name}-{_utc_compact()}"
            if cur_branch != "main":
                self._git("checkout", "main")
                self._git("merge", "--no-ff", cur_branch, "-m", f"merge({cur_branch}): verified promotion of {sk_name} ({semver_tag})")
                self._active_branch = "main"
            self._git("tag", "-f", tag_name)
            if semver_tag:
                self._git("tag", "-f", semver_tag)
            merge_sha = self._git("rev-parse", "--short", "HEAD").stdout.strip()
            return {
                "promoted": True, "idempotent_replay": False, "stage": "verified_main", "branch": "main", "merged_from": cur_branch,
                "commit": merge_sha, "tag": tag_name, "skill_py_path": f"skills/{emb}/{sk_name}/skill.py",
                "policy_version": semver_tag, "verified_seeds": unique_seeds, "required_seeds": req_seeds,
                "skill_path": f"skills/{emb}/{sk_name}/SKILL.md",
            }

    def _rebuild_skill_index_unlocked(self, emb: str) -> None:
        emb_dir = self.repo_dir / "skills" / emb
        if not emb_dir.is_dir(): return
        lines = [f"# Verified Skills Index — `{emb}`", ""]
        for meta_file in sorted(emb_dir.glob("*/meta.json")):
            try: m = json.loads(meta_file.read_text(encoding="utf-8"))
            except ValueError: continue
            lines.append(f"- **`{m['skill_name']}`** | evidence=`{m['evidence_source']}` | contract=`{m['mcp_tools_sha256']}` | {m.get('verify_detail', '')}")
        _atomic_write_text(emb_dir / "INDEX.md", "\n".join(lines).rstrip() + "\n")

    def list_skills(
        self, *, current_embodiment: str | None = None, current_tools_sha: str | None = None,
        current_evidence: str | None = None, current_urdf_sha: str | None = None,
        current_tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """List promoted/candidate skills with versioned MCP contract, URDF, and sim-to-real checks (`sira-tf3`)."""
        out, skills_root = [], self.repo_dir / "skills"
        if not skills_root.is_dir(): return out
        cur_emb, cur_sha, cur_urdf = (_slug(current_embodiment) if current_embodiment else None), (current_tools_sha or "")[:16], (current_urdf_sha or "")[:16]
        for meta_file in sorted(skills_root.glob("*/*/meta.json")):
            try: m = json.loads(meta_file.read_text(encoding="utf-8"))
            except ValueError: continue
            status, compat_info, contract_reason = "active", None, ""
            if current_tools is not None and (cur_sha or m.get("mcp_tools_sha256") or m.get("mcp_tool_contracts")):
                compat_info = check_mcp_contract_compatibility(m, current_tools, expected_sha=str(m.get("mcp_tools_sha256") or ""), expected_version=m.get("mcp_contract_version"))
            if m.get("promotion_stage") in ("candidate", "blocked_regression", "blocked_slo", "parent_ref_conflict"): status = str(m.get("promotion_stage"))
            elif cur_emb and m.get("embodiment_id") != cur_emb: status = "other_embodiment"
            elif compat_info is not None and not compat_info.get("compatible"):
                status, contract_reason = "stale_contract", "; ".join(str(r) for r in (compat_info.get("reasons") or ()))
            elif compat_info is None and cur_sha and m.get("mcp_tools_sha256") != cur_sha:
                status, contract_reason = "stale_contract", f"mcp_tools_sha256: expected {str(m.get('mcp_tools_sha256'))!r}, live {cur_sha!r}"
            elif cur_urdf and m.get("urdf_sha256") and m.get("urdf_sha256") != cur_urdf: status = "stale_kinematics"
            elif current_evidence == "physical_robot" and m.get("evidence_source") != "physical_robot": status = "advisory_sim_prior"
            rel_base = meta_file.parent.relative_to(self.repo_dir).as_posix()
            pol_sha = str(m.get("source_sha256") or m.get("policy_sha256") or m.get("code_sha256") or "")
            out.append({**m, "policy_sha256": pol_sha, "status": status, **({"contract_compatibility": compat_info} if compat_info is not None else {}), **({"contract_reason": contract_reason} if contract_reason else {}), "skill_md_path": f"{rel_base}/SKILL.md", "skill_py_path": f"{rel_base}/skill.py"})
        return out

    def load_active_skills(
        self, *, current_embodiment: str | None = None, current_tools_sha: str | None = None,
        current_evidence: str | None = None, current_urdf_sha: str | None = None,
        current_tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Load strictly `active` contract-valid frozen skills on `main` for sandbox `skills.invoke(...)`."""
        skills = self.list_skills(current_embodiment=current_embodiment, current_tools_sha=current_tools_sha, current_evidence=current_evidence, current_urdf_sha=current_urdf_sha, current_tools=current_tools)
        mounted: dict[str, dict[str, Any]] = {}
        for sk in skills:
            if sk.get("status") != "active": continue
            src = self.read_text_file(str(sk.get("skill_py_path") or ""))
            if src.strip():
                mounted[str(sk["skill_name"])] = {"source": src, "source_sha256": str(sk.get("source_sha256") or ""), "policy_version": sk.get("policy_version"), "skill_py_path": sk.get("skill_py_path")}
        return mounted

    def select_prompt_knowledge(
        self, *, embodiment_id: str, mcp_tools_sha256: str, evidence_source: str,
        urdf_sha256: str = "", current_task_id: str | None = None, current_task_instruction: str | None = None,
        current_seed: int | None = None, current_tools: Sequence[Mapping[str, Any]] | None = None,
        max_chars: int = 4800, available_input_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Select scope-compatible, task-relevant EKB knowledge under char/token budget with audit receipt (`sira-1s5`)."""
        parts: list[str] = []
        emb, sha_short, urdf_short = _slug(embodiment_id), (mcp_tools_sha256 or "")[:16], (urdf_sha256 or "")[:16]
        eff_budget = min(max(600, int(max_chars)), max(600, int(available_input_tokens) * 4)) if available_input_tokens is not None else max(600, int(max_chars))
        selected: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        used = 0
        with self._lock:
            scoped_facts = [
                (k, rec) for k, rec in sorted(self._facts.items())
                if str(rec.get("embodiment_id") or k.split("::")[0]) == emb and str(rec.get("evidence_source") or "") == str(evidence_source)
                and (not sha_short or not rec.get("mcp_tools_sha256") or str(rec.get("mcp_tools_sha256")) == sha_short)
            ]
            if scoped_facts:
                f_lim = min(1800, max(350, int(eff_budget * 0.45)))
                facts_txt = ("# Scoped Embodiment & Contract Facts\n\n" + "\n".join(self._render_facts_records(scoped_facts, filter_task_id=current_task_id, filter_seed=current_seed)).strip())[:f_lim]
                parts.append(facts_txt); used += len(facts_txt) + 2
                selected.append({"kind": "facts", "scope_keys": [k for k, _ in scoped_facts], "chars": len(facts_txt), "conditions": {"embodiment_id": emb, "evidence_source": str(evidence_source), "mcp_tools_sha256": sha_short}})
            scoped_forb = [
                item for _k, item in sorted(self._forbidden.items())
                if not bool(item.get("retracted")) and str(item.get("embodiment_id") or "") == emb and str(item.get("evidence_source") or "") == str(evidence_source)
                and (not sha_short or not item.get("mcp_tools_sha256") or str(item.get("mcp_tools_sha256")) == sha_short)
            ]
            if scoped_forb and used + 120 < eff_budget:
                b_lim = min(1400, max(240, eff_budget - used - 200))
                forb_txt = "\n".join(["# Scoped Negative Constraints (`FORBIDDEN.md`)", *[f"- **`[{it['layer']}/{it['code']}]`** (embodiment=`{it['embodiment_id']}`, occurrences={it['count']}, evidence=`{it['evidence_source']}`): {it['summary']}" for it in scoped_forb]])[:b_lim]
                parts.append(forb_txt); used += len(forb_txt) + 2
                selected.append({"kind": "forbidden", "count": len(scoped_forb), "chars": len(forb_txt), "conditions": {"embodiment_id": emb, "evidence_source": str(evidence_source), "mcp_tools_sha256": sha_short}})
            skills = self.list_skills(current_embodiment=embodiment_id, current_tools_sha=mcp_tools_sha256, current_evidence=evidence_source, current_urdf_sha=urdf_sha256 or None, current_tools=current_tools)
            q_tokens = _rel_tokens(current_task_id, current_task_instruction)
            has_task_query = bool((current_task_id and str(current_task_id).strip()) or (current_task_instruction and str(current_task_instruction).strip()))
            def _semver_key(item: Mapping[str, Any]) -> tuple[int, int, int]:
                m = re.fullmatch(r"policy/v(\d+)\.(\d+)\.(\d+)", str(item.get("policy_version") or "").strip())
                return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)
            sk_lines: list[str] = []
            for s in sorted(skills, key=_semver_key, reverse=True):
                sname, st = str(s.get("skill_name") or ""), str(s.get("status") or "")
                cond = {"embodiment_id": s.get("embodiment_id"), "mcp_tools_sha256": s.get("mcp_tools_sha256"), "urdf_sha256": s.get("urdf_sha256"), "evidence_source": s.get("evidence_source"), "status": st}
                if st not in ("active", "advisory_sim_prior"):
                    excluded.append({"kind": "skill", "skill_name": sname, "reason": st, "conditions": cond}); continue
                scope_txt = str(s.get("task_instruction") or "").strip()
                if not scope_txt:
                    md_txt = self.read_text_file(str(s.get("skill_md_path") or ""))
                    m_sc = re.search(r"-\s+\*\*Task Scope:\*\*\s*(.+)", md_txt)
                    scope_txt = m_sc.group(1).strip() if m_sc else ""
                is_same = bool(current_task_id and _slug(current_task_id) == _slug(sname))
                sk_tokens = _rel_tokens(sname, scope_txt, str(s.get("verify_detail") or ""))
                shared = sorted(q_tokens & sk_tokens)
                if has_task_query and not is_same and not shared:
                    excluded.append({"kind": "skill", "skill_name": sname, "reason": "unrelated_task_zero_token_overlap", "skill_tokens": sorted(sk_tokens), "conditions": cond}); continue
                tier = "VERIFIED" if st == "active" else "ADVISORY_SIM_PRIOR (must re-verify on physical robot)"
                ver_tag = f" {s['policy_version']}" if s.get("policy_version") else ""
                code_src = self.read_text_file(str(s.get("skill_py_path") or "")).strip()
                io_c = _extract_skill_io_contract(code_src, s)
                params_sig = ", ".join(f"{k!r}: ..." for k in io_c["input_keys"])
                ret_sig = ", ".join(io_c["output_keys"]) if io_c["output_keys"] else "dict"
                card = (
                    f"- `{sname}`{ver_tag} [{tier}, compat={io_c['compatibility_mode']}, sha={str(s.get('policy_sha256') or '')[:12]}]"
                    f" | call=`skills.invoke({sname!r}, {{{params_sig}}})` | returns=`{{{ret_sig}}}`"
                    + (f" | scope={scope_txt[:100]!r}" if scope_txt else "")
                    + f" | pre={io_c['preconditions']} | post={io_c['postconditions']}"
                    + f" | seeds={s.get('verified_seeds') or []} | contract=`{s.get('mcp_tools_sha256')}`"
                )
                mode, entry_txt, src_injected = "composable_contract", card, False
                if is_same and st == "active":
                    rem_for_src = eff_budget - used - len(card) - 160
                    if code_src and rem_for_src >= 240:
                        entry_txt = f"{card}\n```python\n{code_src[:min(len(code_src), rem_for_src)]}\n```"
                        mode, src_injected = "same_task_source", True
                hdr_cost = 110 if not sk_lines else 0
                if used + hdr_cost + len(entry_txt) > eff_budget:
                    excluded.append({"kind": "skill", "skill_name": sname, "reason": "budget_exceeded", "needed_chars": len(entry_txt), "conditions": cond}); continue
                if not sk_lines:
                    hdr = "CONTRACT-VERIFIED REUSABLE SKILLS IN KNOWLEDGE BASE (compose active skills via `skills.invoke('<name>', params)`):"
                    sk_lines.append(hdr); used += len(hdr) + 1
                sk_lines.append(entry_txt); used += len(entry_txt) + 1
                selected.append({"kind": "skill", "skill_name": sname, "policy_version": s.get("policy_version"), "inclusion_mode": mode, "source_injected": src_injected, "shared_tokens": shared, "io_contract": io_c, "chars": len(entry_txt), "conditions": cond})
            if sk_lines:
                parts.append("\n".join(sk_lines))
        rendered = "\n\n".join(parts)
        receipt = {
            "query": {"embodiment_id": emb, "mcp_tools_sha256": sha_short, "urdf_sha256": urdf_short, "evidence_source": str(evidence_source), "task_id": current_task_id, "task_instruction": current_task_instruction, "seed": current_seed, "query_tokens": sorted(q_tokens)},
            "budget": {"max_chars": int(max_chars), "available_input_tokens": available_input_tokens, "effective_char_budget": eff_budget, "used_chars": len(rendered), "estimated_tokens": (len(rendered) + 3) // 4},
            "selected_entries": selected, "excluded_entries": excluded,
        }
        self.last_retrieval_receipt = receipt
        return {"rendered_block": rendered, "receipt": receipt}

    def render_prompt_knowledge_block(
        self, *, embodiment_id: str, mcp_tools_sha256: str, evidence_source: str,
        urdf_sha256: str = "", current_task_id: str | None = None, current_task_instruction: str | None = None,
        current_seed: int | None = None, current_tools: Sequence[Mapping[str, Any]] | None = None,
        max_chars: int = 4800, available_input_tokens: int | None = None,
    ) -> str:
        """Render strictly scope-filtered, relevance-selected FACTS + FORBIDDEN + composable skills (`sira-1s5`)."""
        return str(self.select_prompt_knowledge(
            embodiment_id=embodiment_id, mcp_tools_sha256=mcp_tools_sha256, evidence_source=evidence_source,
            urdf_sha256=urdf_sha256, current_task_id=current_task_id, current_task_instruction=current_task_instruction,
            current_seed=current_seed, current_tools=current_tools, max_chars=max_chars, available_input_tokens=available_input_tokens,
        )["rendered_block"])

    def read_text_file(self, rel_path: str) -> str:
        alias_map = {".trax_facts_index.json": ".sira_facts_index.json", ".trax_forbidden_index.json": ".sira_forbidden_index.json"}
        safe = (self.repo_dir / rel_path).resolve()
        if not str(safe).startswith(str(self.repo_dir.resolve())): return ""
        if not safe.is_file() and rel_path in alias_map:
            alt = (self.repo_dir / alias_map[rel_path]).resolve()
            if alt.is_file(): safe = alt
        return safe.read_text(encoding="utf-8", errors="replace") if safe.is_file() else ""

    def git_log(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            res = self._git("log", "--all", f"-n{max(1, min(60, limit))}", "--pretty=format:%h%x1f%H%x1f%ai%x1f%D%x1f%s", check=False)
            if res.returncode != 0 or not res.stdout.strip(): return []
            return [{"short_sha": p[0], "sha": p[1], "date": p[2][:19], "refs": p[3].strip(), "subject": p[4].strip()} for ln in res.stdout.splitlines() if len(p := ln.split("\x1f")) >= 5]

    def git_diff(self, commit_sha: str, parent_sha: str | None = None) -> str:
        with self._lock:
            sha = re.sub(r"[^0-9a-fA-F]", "", str(commit_sha or ""))
            if not sha: return ""
            res = self._git("diff", re.sub(r"[^0-9a-fA-F]", "", str(parent_sha)), sha, check=False) if parent_sha else self._git("show", "--format=fuller", "--stat", "--patch", sha, check=False)
            return res.stdout if res.returncode == 0 else (res.stderr or "")

    def git_diff_against_main(self, *, pathspec: str = "policies/", max_chars: int = 3500) -> str:
        """Return unified diff of current session branch against `main` (or HEAD~1 when on `main`)."""
        with self._lock:
            cur = self.current_branch()
            res = self._git(*(["diff", "main..HEAD", "--", pathspec] if cur != "main" else ["diff", "HEAD~1..HEAD", "--", pathspec]), check=False)
            return res.stdout[: max(256, int(max_chars))] if (res.returncode == 0 and res.stdout.strip()) else ""

    def record_blind_eval_receipt(
        self, *, policy_version: str, policy_sha256: str, mcp_tools_sha256: str,
        split_kind: str, passed: int, total: int, online_llm_calls: int = 0, notes: str = "",
    ) -> str | None:
        """Append an immutable Stage-2 blind evaluation receipt line to `BENCHMARK_LOG.md`."""
        with self._lock:
            log_path = self.repo_dir / "BENCHMARK_LOG.md"
            if not log_path.is_file():
                _atomic_write_text(log_path, "# Workspace Policy Evaluation Log (`BENCHMARK_LOG.md`)\n\n| UTC | Policy Tag | Policy SHA | Contract SHA | Split | Pass | Rate | Online LLM | Notes |\n| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |\n")
            pct = 100.0 * int(passed) / max(1, int(total))
            row = f"| {_utc_iso()} | `{policy_version}` | `{policy_sha256[:12]}` | `{mcp_tools_sha256[:12]}` | `{split_kind}` | {int(passed)}/{int(total)} | {pct:.1f}% | {int(online_llm_calls)} | {notes} |\n"
            _atomic_write_text(log_path, log_path.read_text(encoding="utf-8") + row)
            return self.commit_if_dirty(
                f"eval({split_kind}): {policy_version} scored {int(passed)}/{int(total)} ({pct:.1f}%)",
                trailers={"SIRA-Policy-Version": str(policy_version), "SIRA-Policy-SHA": str(policy_sha256[:16]), "SIRA-Split": str(split_kind), "SIRA-Online-LLM-Calls": str(int(online_llm_calls))},
                paths=("BENCHMARK_LOG.md",),
            )

    def rollback_policy_from_commit(self, commit_sha: str, task_id: str) -> dict[str, Any]:
        """Restore `policies/<task_id>.py` from any historical Git commit and commit the rollback cleanly."""
        with self._lock:
            sha = re.sub(r"[^0-9a-fA-F]", "", str(commit_sha or ""))
            if not sha:
                raise ValueError("Invalid commit SHA")
            rel = f"policies/{_slug(task_id)}.py"
            show = self._git("show", f"{sha}:{rel}", check=False)
            if show.returncode != 0:
                ls = self._git("ls-tree", "-r", "--name-only", sha, "policies/", check=False)
                cands = [ln.strip() for ln in ls.stdout.splitlines() if ln.strip().endswith(".py")]
                if not cands:
                    raise FileNotFoundError(f"Commit {sha} does not contain any policy under policies/")
                rel = cands[0]
                show = self._git("show", f"{sha}:{rel}")
            restored_src = show.stdout
            _atomic_write_text(self.repo_dir / rel, restored_src)
            new_sha = self.commit_if_dirty(f"rollback({rel}): restore policy from commit {sha[:8]}", trailers={"TRAX-Rollback-From": sha[:12]})
            return {"restored_file": rel, "from_commit": sha[:12], "new_commit": new_sha, "source": restored_src, "branch": self.current_branch()}

    def snapshot(
        self, *, current_embodiment: str | None = None, current_tools_sha: str | None = None,
        current_evidence: str | None = None, current_urdf_sha: str | None = None, trace_stats: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            branches_raw = self._git("branch", "--format=%(refname:short)", check=False).stdout.splitlines()
            tags_raw = self._git("tag", "--sort=-creatordate", check=False).stdout.splitlines()
            return {
                "repo_path": "workspace/knowledge", "branch": self.current_branch(),
                "branches": [b.strip() for b in branches_raw if b.strip()], "tags": [t.strip() for t in tags_raw[:20] if t.strip()],
                "facts_md": self.read_text_file("FACTS.md"), "forbidden_md": self.read_text_file("FORBIDDEN.md"),
                "skills": self.list_skills(current_embodiment=current_embodiment, current_tools_sha=current_tools_sha, current_evidence=current_evidence, current_urdf_sha=current_urdf_sha),
                "git_log": self.git_log(25), "workspace_stats": dict(trace_stats or {}),
            }

    def _verify_llm_synthesis_lineage(self, policy_source: str, *, evidence_source: str | None = None) -> dict[str, Any]:
        """Fail-closed untruncated Stage-1 synthesis lineage check against `traces/llm_calls.jsonl`."""
        return validate_llm_synthesis_lineage(
            self.workspace_dir / "traces" / "llm_calls.jsonl", policy_source, evidence_source=evidence_source,
        )

    def list_executable_skills(
        self, *, current_embodiment: str | None = None, current_tools_sha: str | None = None,
        current_evidence: str | None = None, current_urdf_sha: str | None = None,
    ) -> list["ExecutableSkill"]:
        rows = self.list_skills(current_embodiment=current_embodiment, current_tools_sha=current_tools_sha, current_evidence=current_evidence, current_urdf_sha=current_urdf_sha)
        return [
            ExecutableSkill(
                skill_name=str(r.get("skill_name") or ""), embodiment_id=str(r.get("embodiment_id") or ""),
                policy_version=str(r.get("policy_version") or ""), policy_sha256=str(r.get("policy_sha256") or ""),
                mcp_tools_sha256=str(r.get("mcp_tools_sha256") or ""), urdf_sha256=str(r.get("urdf_sha256") or ""),
                evidence_source=str(r.get("evidence_source") or "simulator"), status=str(r.get("status") or ""),
                skill_py_path=str(r.get("skill_py_path") or ""), verified_seeds=tuple(int(s) for s in (r.get("verified_seeds") or ())),
            )
            for r in rows
        ]


def _extract_skill_io_contract(source: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    """Extract task-agnostic callable I/O contract & verified pre/post invariants via AST + metadata (`sira-yu6`)."""
    in_keys, out_keys, tools_used = ["instruction"], [], set()
    try:
        tree = ast.parse(source) if source else None
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "params" and node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    if node.args[0].value not in in_keys: in_keys.append(node.args[0].value)
                elif node.func.value.id == "mcp": tools_used.add(node.func.attr)
            elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "params" and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                if node.slice.value not in in_keys: in_keys.append(node.slice.value)
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
                for k in node.value.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value not in out_keys: out_keys.append(k.value)
    compat = meta.get("contract_compatibility") if isinstance(meta.get("contract_compatibility"), Mapping) else {}
    compat_mode = str(compat.get("mode") or ("exact" if compat.get("compatible", True) else "stale"))
    pre = [p for p, cond in (("preflight_checked", bool(tools_used & {"preview_motion", "es_check_swept_clearance"})), ("spatial_grounded", any(t.startswith("es_") for t in tools_used))) if cond] or ["contract_bound"]
    post = [p for p, cond in (("post_action_verified", bool(tools_used & {"es_verify_relocation", "es_query_scene_delta", "es_assess_local_roi_change", "get_robot_state"})), (f"verified:{str(meta.get('verify_detail') or '')[:48]}", bool(meta.get("verify_detail")))) if cond] or ["independent_verifier_passed"]
    return {"input_keys": in_keys[:6], "output_keys": out_keys[:6], "compatibility_mode": compat_mode, "preconditions": pre, "postconditions": post}


_POLICY_ORIGINS = ("llm_compile", "llm_repair", "llm_subroutine_repair", "hitl_offline_revision")
_FIXTURE_LLM_TOKENS = frozenset({"fixture", "mock", "custom_llm", "mock_offline_compiler"})


def validate_llm_synthesis_lineage(
    llm_log: Path, policy_source: str, *, evidence_source: str | None = None, err_prefix: str = "Lineage check failed",
) -> dict[str, Any]:
    """Verify untruncated Stage-1 synthesis/repair records and exact `(parent, patch -> result)` splice derivations."""
    norm_src = (policy_source or "").strip()
    if not norm_src: raise ValueError(f"{err_prefix}: empty policy_source")
    if not llm_log.is_file(): raise ValueError(f"{err_prefix}: missing LLM synthesis trace {llm_log}")
    derived: dict[str, tuple[str, str, list[tuple[str, str, str]]]] = {}

    def _register(src_txt: str, mode: str, chain: list[tuple[str, str, str]]) -> None:
        keys = {digest(src_txt), digest(src_txt.strip())}
        try: keys.add(digest(ast.unparse(ast.parse(src_txt.strip()))))
        except SyntaxError: pass
        for k in keys: derived[k] = (src_txt.strip(), mode, chain)

    valid_cnt, incomplete_cnt = 0, 0
    for line in llm_log.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row, Mapping): incomplete_cnt += 1; continue
        origin = str(row.get("origin") or "").strip()
        if origin.startswith(("explore_probe", "discriminative_probe")) or str(row.get("status") or "completed") != "completed": continue
        prompt, raw_resp, raw_ext = row.get("prompt"), row.get("raw_response"), row.get("extracted_source")
        prov, model = str(row.get("provider") or "").strip(), str(row.get("model") or "").strip()
        p_chars, r_chars, e_sha = row.get("prompt_chars"), row.get("response_chars"), row.get("extracted_sha256")
        if (
            not origin.startswith(_POLICY_ORIGINS) or "manual" in origin.lower()
            or not isinstance(prompt, str) or not prompt.strip() or type(p_chars) is not int or p_chars != len(prompt)
            or not isinstance(raw_resp, str) or not raw_resp.strip() or type(r_chars) is not int or r_chars != len(raw_resp)
            or not isinstance(raw_ext, str) or not raw_ext.strip() or strip_code_fence(raw_resp).strip() != raw_ext.strip()
            or (e_sha is not None and str(e_sha) not in (digest(raw_ext), digest(raw_ext.strip())))
            or not prov or not model
        ):
            incomplete_cnt += 1
            continue
        ext = raw_ext.strip()
        try:
            ext_tree = ast.parse(ext)
        except SyntaxError:
            continue
        valid_cnt += 1
        meta_t = (origin, prov, model)
        has_entry = any(isinstance(n, ast.FunctionDef) and n.name == "run_policy" for n in ext_tree.body)
        parent_sha = row.get("splice_parent_sha256")
        spliced_sha = row.get("spliced_source_sha256")
        scoped = "splice_target_path" in row
        target_path = row.get("splice_target_path")
        if row.get("scope_rejected") or (scoped and (not isinstance(target_path, str) or not spliced_sha or not parent_sha)):
            continue
        if has_entry and parent_sha is None:
            _register(raw_ext, "full_synthesis", [meta_t])
        elif "repair" in origin and type(parent_sha) is str and parent_sha in derived:
            parent_src, _, parent_chain = derived[parent_sha]
            recomputed, ok = splice_repaired_subroutines(parent_src, ext, entry_fn="run_policy", target_path=target_path)
            if not ok or (spliced_sha is not None and str(spliced_sha) not in (digest(recomputed), digest(recomputed.strip()))):
                incomplete_cnt += 1
                continue
            _register(recomputed, "subroutine_repair", [*parent_chain, meta_t])
        else:
            incomplete_cnt += 1
    if valid_cnt == 0:
        detail = f" ({incomplete_cnt} incomplete/invalid synthesis record(s) refused)" if incomplete_cnt else ""
        raise ValueError(f"{err_prefix}: 0 complete untruncated LLM synthesis records in {llm_log}{detail}")
    cand_keys = [digest(policy_source), digest(norm_src)]
    try:
        cand_keys.append(digest(ast.unparse(ast.parse(norm_src))))
    except SyntaxError as exc:
        raise ValueError(f"{err_prefix}: policy_source syntax error: {exc}") from exc
    matched = next((derived[k] for k in cand_keys if k in derived), None)
    if matched is None:
        detail = f" ({incomplete_cnt} incomplete/unmatched record(s) refused)" if incomplete_cnt else ""
        raise ValueError(f"{err_prefix}: top-level `run_policy` has no LLM synthesis lineage{detail}")
    _, lineage_mode, contrib = matched
    origins, provs, models = sorted({o for o, _, _ in contrib}), sorted({p for _, p, _ in contrib}), sorted({m for _, _, m in contrib})
    is_fix = str(evidence_source or "").strip().lower() == "fixture" or any(x.lower() in _FIXTURE_LLM_TOKENS for x in (*provs, *models))
    return {
        "verified": True, "lineage_mode": lineage_mode,
        "provenance_kind": "fixture_evidence" if is_fix else "official_run_provenance",
        "evidence_source": str(evidence_source or "unknown"), "llm_calls_verified": valid_cnt,
        "contributing_origins": origins, "contributing_providers": provs, "contributing_models": models,
    }


@dataclass(frozen=True)
class ExecutableSkill:
    """First-class typed view of a contract-pinned, Git-versioned CaP skill in `ExecutableKnowledge`."""
    skill_name: str; embodiment_id: str; policy_version: str; policy_sha256: str; mcp_tools_sha256: str
    urdf_sha256: str; evidence_source: str; status: str; skill_py_path: str; verified_seeds: tuple[int, ...] = ()
    def to_dict(self) -> dict[str, Any]: return {**asdict(self), "verified_seeds": list(self.verified_seeds)}


@dataclass(frozen=True)
class EmpiricalInvariant:
    """First-class typed view of a distilled positive (`fact`) or negative (`forbidden`) physical invariant."""
    kind: str; embodiment_id: str; evidence_source: str; mcp_tools_sha256: str; code: str; summary: str
    def to_dict(self) -> dict[str, Any]: return asdict(self)


ExecutableKnowledge = ExecutableKnowledgeBase
