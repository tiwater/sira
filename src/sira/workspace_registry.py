"""Project- and sub-board-scoped workspace isolation (`workspaces/<workspaceId>/`).

Pure Python stdlib. Keeps each deployment, robot workcell, or benchmark sub-board's
Git-versioned Executable Knowledge Base (`knowledge/`), SQLite WAL ledgers (`runtime/`),
untruncated LLM/MCP audit traces (`traces/`), and rollout recordings (`recordings/`)
strictly isolated on disk with path-traversal protection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Sequence, TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from .embodied_world import WorldContractDigest

WORKSPACE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
WORKSPACE_SUBZONES: tuple[str, ...] = ("knowledge", "runtime", "traces", "recordings")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_workspace_id(workspace_id: str) -> str:
    """Validate and return a safe workspace slug (rejects traversal and empty IDs)."""
    cleaned = str(workspace_id or "").strip()
    if not WORKSPACE_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid workspace_id {workspace_id!r}: must match {WORKSPACE_ID_RE.pattern} "
            "(lowercase alphanumeric, '-', '_', 1..64 chars, no path separators)."
        )
    return cleaned


@dataclass(frozen=True)
class WorkspaceSpec:
    """Persistent metadata for one isolated SIRA project/workcell workspace."""

    workspace_id: str
    name: str
    project_group: str = "default"
    sub_board: str = ""
    embodiment_id: str = "unknown"
    evidence_tier: str = "simulator"
    description: str = ""
    created_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkspaceSpec:
        wid = validate_workspace_id(str(data.get("workspace_id") or ""))
        return cls(
            workspace_id=wid,
            name=str(data.get("name") or wid),
            project_group=str(data.get("project_group") or "default"),
            sub_board=str(data.get("sub_board") or ""),
            embodiment_id=str(data.get("embodiment_id") or "unknown"),
            evidence_tier=str(data.get("evidence_tier") or "simulator"),
            description=str(data.get("description") or ""),
            created_utc=str(data.get("created_utc") or ""),
        )


class WorkspaceRegistry:
    """Manages isolated four-zone workspaces under `<root_dir>/<workspaceId>/`."""

    def __init__(self, root_dir: str | Path = Path("workspaces")) -> None:
        self.root_dir = Path(root_dir).resolve()

    def workspace_path(self, workspace_id: str) -> Path:
        wid = validate_workspace_id(workspace_id)
        candidate = (self.root_dir / wid).resolve()
        if candidate.parent != self.root_dir:
            raise ValueError(f"Workspace path escapes root directory: {workspace_id!r}")
        return candidate

    def create(
        self,
        workspace_id: str,
        *,
        name: str | None = None,
        project_group: str = "default",
        sub_board: str = "",
        embodiment_id: str = "unknown",
        evidence_tier: str = "simulator",
        description: str = "",
        exist_ok: bool = True,
    ) -> tuple[WorkspaceSpec, Path]:
        ws_dir = self.workspace_path(workspace_id)
        meta_path = ws_dir / "workspace.json"
        if meta_path.is_file():
            if not exist_ok:
                raise FileExistsError(f"Workspace already exists: {workspace_id!r}")
            return self.get(workspace_id), ws_dir
        ws_dir.mkdir(parents=True, exist_ok=True)
        for sub in WORKSPACE_SUBZONES:
            (ws_dir / sub).mkdir(parents=True, exist_ok=True)
        spec = WorkspaceSpec(
            workspace_id=validate_workspace_id(workspace_id),
            name=str(name or workspace_id),
            project_group=str(project_group or "default"),
            sub_board=str(sub_board or ""),
            embodiment_id=str(embodiment_id or "unknown"),
            evidence_tier=str(evidence_tier or "simulator"),
            description=str(description or ""),
            created_utc=_utc_iso(),
        )
        meta_path.write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8")
        return spec, ws_dir

    def get(self, workspace_id: str) -> WorkspaceSpec:
        ws_dir = self.workspace_path(workspace_id)
        meta_path = ws_dir / "workspace.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Workspace not found: {workspace_id!r}")
        return WorkspaceSpec.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))

    def list_workspaces(self, *, project_group: str | None = None) -> list[WorkspaceSpec]:
        if not self.root_dir.is_dir():
            return []
        specs: list[WorkspaceSpec] = []
        for entry in sorted(self.root_dir.iterdir()):
            meta_path = entry / "workspace.json"
            if not entry.is_dir() or not meta_path.is_file():
                continue
            try:
                spec = WorkspaceSpec.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
            except Exception:
                continue
            if project_group is not None and spec.project_group != project_group:
                continue
            specs.append(spec)
        return specs

    def grouped_workspaces(self) -> dict[str, list[dict[str, Any]]]:
        """Group workspace manifests by `project_group` for UI switchers and fleet views."""
        groups: dict[str, list[dict[str, Any]]] = {}
        for spec in self.list_workspaces():
            groups.setdefault(spec.project_group, []).append(spec.to_dict())
        return groups


def read_stage1_checkpoint(
    ws_dir: Path, revspec: str, task: str, contract: WorldContractDigest,
) -> str:
    """Read a committed development artifact with a matching execution receipt and synthesis trace."""
    from .knowledge_base import _slug, validate_llm_synthesis_lineage
    from .mcp_protocol import check_mcp_contract_compatibility

    revision, sep, path = revspec.partition(":")
    if not revision or not sep:
        raise ValueError("Stage 1 resume requires a Git revision and EKB policy path")
    git = ["git", "-C", str(ws_dir / "knowledge")]
    def read(*arguments: str) -> str:
        return subprocess.check_output([*git, *arguments]).decode("utf-8")
    def verified(candidate: str) -> str:
        lineage = validate_llm_synthesis_lineage(ws_dir / "traces" / "llm_calls.jsonl", candidate, evidence_source=contract.evidence_source)
        if contract.evidence_source != "fixture" and lineage["provenance_kind"] == "fixture_evidence":
            raise ValueError("Fixture synthesis lineage cannot resume at this evidence tier")
        return candidate
    commit = read("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").strip()
    source = read("cat-file", "blob", f"{commit}:{path}")
    if path.startswith("skills/"):
        if len(Path(path).parts) != 4 or Path(path).name != "skill.py":
            raise ValueError("Invalid promoted skill checkpoint path")
        meta_path = Path(path).with_name("meta.json").as_posix()
        if subprocess.check_output([*git, "status", "--porcelain", "--", path, meta_path]):
            raise ValueError("Dirty promoted skill checkpoint")
        manifest = json.loads(subprocess.check_output([*git, "show", f"{commit}:{meta_path}"]))
        tag = str(manifest.get("policy_version") or "")
        if (manifest.get("promotion_stage") != "verified_main" or not manifest.get("verified_seeds")
                or not re.fullmatch(r"policy/v[0-9]+\.[0-9]+\.[0-9]+", tag)
                or subprocess.run([*git, "merge-base", "--is-ancestor", commit, "refs/heads/main"]).returncode
                or read("show", f"refs/tags/{tag}:{path}") != source
                or json.loads(read("show", f"refs/tags/{tag}:{meta_path}")) != manifest
                or manifest.get("source_sha256") != hashlib.sha256(source.encode()).hexdigest()
                or manifest.get("embodiment_id") != _slug(contract.execution_authority)
                or manifest.get("urdf_sha256") != contract.urdf_sha256[:16]
                or manifest.get("evidence_source") != contract.evidence_source
                or not check_mcp_contract_compatibility(manifest, list(contract.mcp_tool_contracts.values()))["compatible"]):
            raise ValueError("Promoted skill checkpoint lacks compatible verified Git provenance")
        return verified(source)
    if path != f"policies/{_slug(task)}.py":
        raise ValueError("Checkpoint path does not match the development task")
    if read("status", "--porcelain", "--", path).strip():
        raise ValueError("Checkpoint file is dirty")
    branch_pattern = f"refs/heads/session/{_slug(contract.execution_authority)}/{_slug(task)}-*"
    if not read("for-each-ref", "--contains", commit, "--format=%(refname)", branch_pattern).strip():
        raise ValueError("Checkpoint is outside the task's development session history")
    trailers = read("show", "-s", "--format=%(trailers:only,unfold)", commit)
    meta = dict(line.split(": ", 1) for line in trailers.splitlines() if ": " in line)
    iteration = meta.get("TRAX-Iter", "")
    origin = meta.get("TRAX-Stage", "")
    if (not iteration.isdecimal() or origin not in {"llm_compile", "llm_repair", "llm_subroutine_repair", "llm_resume"}
            or meta.get("TRAX-Evidence") != contract.evidence_source
            or meta.get("TRAX-Embodiment") != _slug(contract.execution_authority)):
        raise ValueError("Checkpoint commit lacks matching development iteration metadata")
    # Older EKBs canonicalized the last newline. Accept only unambiguous, receipt-attested bytes.
    declared_sha = meta.get("TRAX-Source-SHA256")
    variants = (source,) if declared_sha else (source, source.removesuffix("\n"))
    receipt_sources = {hashlib.sha256(candidate.encode()).hexdigest(): candidate for candidate in variants}
    matches: set[str] = set()
    receipt_name = re.compile(r"sira-evidence-s1-" + re.escape(task) + rf"-it{iteration}-s-?\d+(?:--evolve-[0-9a-f]{{32}})?-\d+\.json")
    for recording in (ws_dir / "recordings").glob("sira-evidence-s1-*.json"):
        if not receipt_name.fullmatch(recording.name):
            continue
        receipt = json.loads(recording.read_text(encoding="utf-8"))
        old = receipt.get("world_contract") or {}
        candidate = receipt_sources.get(receipt.get("skill_sha256"))
        if (candidate is None or (declared_sha and declared_sha != receipt.get("skill_sha256")) or receipt.get("task_id") != task
                or receipt.get("split_kind") != "seen_dev" or receipt.get("author_origin") != origin
                or old.get("execution_authority") != contract.execution_authority
                or old.get("evidence_source") != contract.evidence_source
                or old.get("urdf_sha256") != contract.urdf_sha256
                or not old.get("mcp_tools_sha256") or old["mcp_tools_sha256"][:16] != meta.get("TRAX-MCP-Contract")):
            continue
        if old["mcp_tools_sha256"] != contract.mcp_tools_sha256 and not check_mcp_contract_compatibility(
            old, list(contract.mcp_tool_contracts.values()),
        )["compatible"]:
            continue
        matches.add(candidate)
    if len(matches) == 1:
        return verified(matches.pop())
    if matches:
        raise ValueError("Ambiguous legacy checkpoint bytes across matching development receipts")
    raise ValueError("Checkpoint has no matching development receipt for its source and live contract")


def record_stage1_exposure(
    ws_dir: Path,
    *,
    task_seeds: Sequence[tuple[str, int]],
    exposure_domain: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Merge Stage-1 development exposure into `runtime/stage1_exposure.json` (docs/self-improvement.md §5).

    Exposure must be recorded no matter how Stage 1 was entered — CLI runner or a direct `EvolutionEngine`
    call — otherwise a later held-out receipt cannot prove the absence of overlap and must be refused.
    """
    import fcntl
    import json
    import os
    import threading

    exp_path = Path(ws_dir) / "runtime" / "stage1_exposure.json"
    exp_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = exp_path.with_name("stage1_exposure.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            existing = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.is_file() else {}
            if not isinstance(existing, dict):
                existing = {}
            # Never conflict with a runner-written domain: the engine records exposure for ANY entry path and must
            # not invalidate a manifest that already carries a driver-scoped domain.
            stored_domain = existing.get("exposure_domain")
            exposed = {str(p) for p in (existing.get("exposed_task_seeds") or ())}
            unseeded = {str(t) for t in (existing.get("unseeded_exposed_tasks") or ())}
            if not exp_path.is_file():
                # No manifest yet: never under-count. Reconstruct prior Stage-1 exposure exactly as the canonical
                # runner does (explore recordings, Stage-1 evidence, legacy exec recordings, promoted skill seeds).
                all_seen: set[str] = set()
                seeded: set[str] = set()
                rec_dir = Path(ws_dir) / "recordings"
                if rec_dir.is_dir():
                    for rec in sorted(rec_dir.glob("explore-*.json")):
                        try:
                            doc = json.loads(rec.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        finding = doc.get("finding") if isinstance(doc.get("finding"), dict) else {}
                        stem = rec.stem[len("explore-"):]
                        tid = str(doc.get("task_id") or (stem.rsplit("-r", 1)[0] if "-r" in stem else "") or "").strip()
                        if tid:
                            all_seen.add(tid)
                            seed = doc.get("seed", finding.get("seed"))
                            if seed is not None:
                                exposed.add(f"{tid}:{int(seed)}")
                                seeded.add(tid)
                    for rec in rec_dir.glob("sira-evidence-s1-*.json"):
                        try:
                            doc = json.loads(rec.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        if doc.get("split_kind") == "seen_dev" and doc.get("task_id"):
                            tid = str(doc["task_id"])
                            all_seen.add(tid)
                            if type(doc.get("seed")) is int:
                                exposed.add(f"{tid}:{doc['seed']}")
                                seeded.add(tid)
                    for rec in sorted(rec_dir.glob("trax-exec-*.json")):
                        try:
                            doc = json.loads(rec.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        tid = str(doc.get("task_id") or "").strip()
                        if tid:
                            all_seen.add(tid)
                        ex = doc.get("execution") if isinstance(doc.get("execution"), dict) else {}
                        for d in ex.get("multiseed_diagnostics") or ():
                            if isinstance(d, dict) and d.get("task_id") and d.get("seed") is not None:
                                dt = str(d["task_id"]).strip()
                                exposed.add(f"{dt}:{int(d['seed'])}")
                                seeded.add(dt)
                        vr_m = ((ex.get("verify_result") or {}).get("metrics") or {}) if isinstance(ex.get("verify_result"), dict) else {}
                        if tid and vr_m.get("seed") is not None:
                            exposed.add(f"{tid}:{int(vr_m['seed'])}")
                            seeded.add(tid)
                skills_dir = Path(ws_dir) / "knowledge" / "skills"
                if skills_dir.is_dir():
                    for mf in sorted(skills_dir.glob("*/*/meta.json")):
                        try:
                            meta = json.loads(mf.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        tid = str(meta.get("skill_name") or "").strip()
                        if tid:
                            all_seen.add(tid)
                            for sd in meta.get("verified_seeds") or ():
                                exposed.add(f"{tid}:{int(sd)}")
                                seeded.add(tid)
                unseeded |= (all_seen - seeded)
            exposed.update(f"{str(t)}:{int(s)}" for t, s in task_seeds)
            status = "unverified_legacy_exposure" if (existing.get("status") == "unverified_legacy_exposure" or unseeded) else "verified_manifest"
            payload: dict[str, Any] = {
                "status": status,
                "exposed_task_seeds": sorted(exposed),
                "unseeded_exposed_tasks": sorted(unseeded),
            }
            if stored_domain:
                payload["exposure_domain"] = stored_domain
            tmp_path = exp_path.with_name(f".stage1_exposure.{os.getpid()}.{threading.get_ident()}.tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, exp_path)
            return payload
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
