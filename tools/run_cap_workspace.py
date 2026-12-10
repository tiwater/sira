#!/usr/bin/env python3
"""Embodiment-agnostic Two-Phase CaP Workspace Runner (Stage 1 Offline Evolution + Stage 2 0-CodeGen Eval).

Connects ANY Plane-1 `RobotDriver` (`module:ClassName`) to Plane-2 `EvidenceScene` (optional SAM 3)
and Plane-3 `SiraCanonicalMcpHost`, then drives Plane-4 `SiraAgentEngine` inside an isolated
project workspace (`workspaces/<workspaceId>/`).

ZERO benchmark-specific code, ZERO hand-authored policies, ZERO online code generation during Stage 2.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sira.agent_engine import SiraAgentEngine
from sira.embodied_world import EmbodiedWorld, WorldContractDigest, validate_sam3_dependencies
from sira.evolution_engine import resolve_model_profile
from sira.execution_evidence import ExecutionEvidence, TriPathRouter
from sira.governed_runtime import GovernedRuntime
from sira.knowledge_base import AuditTraceStore, ExecutableKnowledge, ExecutableKnowledgeBase, _slug, validate_llm_synthesis_lineage
from sira.mcp_protocol import check_mcp_contract_compatibility
from sira.objective import HardInvariants, Objective, OperationalSLOs, VariationEnvelope
from sira.self_audit import summarize_workspace_resource_usage
from sira.workspace_registry import WorkspaceRegistry, read_stage1_checkpoint as _read_stage1_checkpoint


def _load_class(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"Expected `module.path:ClassName`, got {spec!r}")
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def _parse_task_seeds(raw: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for item in (raw or "").split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" in tok:
            tid, s = tok.rsplit(":", 1)
            out.append((tid.strip(), int(s)))
        else:
            out.append((tok, 0))
    return out


def _build_es_bridge(*, use_evidencescene: bool, use_sam3: bool) -> Any | None:
    if not use_evidencescene:
        return None
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    seg = None
    if use_sam3:
        validate_sam3_dependencies(strict=True)
        from evidencescene.perception import SAM3ConceptSegmenter

        seg = SAM3ConceptSegmenter(local_files_only=True)
    return SiraEvidenceSceneBridge(concept_segmenter=seg)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_sira_policy_provenance(
    *,
    ws_dir: Path,
    policy_source: str,
    policy_version: str | None = None,
    policy_file: Path | None = None,
    current_embodiment: str | None = None,
    current_tools_sha: str | None = None,
    current_evidence: str | None = None,
    current_urdf_sha: str | None = None,
    current_tools: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed provenance & contract gate ensuring evaluated/resumed CaP code was synthesized by SiraAgentEngine.

    Blocks ghostwritten policies (`--policy-file /tmp/...`, `benchmarks/*_policies/*.py`, or manual edits
    inside `workspaces/<id>/knowledge/`) and contract/tier mismatches by verifying:
      1. Clean Git EKB `refs/heads/main` ancestry + exact byte SHA-256 match on an `active` contract-valid skill.
      2. Untruncated AST synthesis lineage in `workspaces/<id>/traces/llm_calls.jsonl` (`llm_calls >= 1`).
    """
    kb_dir = (ws_dir / "knowledge").resolve()
    if not kb_dir.is_dir():
        raise ValueError(f"Provenance check failed: workspace knowledge repo missing at {kb_dir}")
    if policy_file is not None:
        resolved_pf = policy_file.resolve()
        try:
            resolved_pf.relative_to(kb_dir)
        except ValueError as exc:
            raise ValueError(
                f"Provenance check failed: --policy-file {policy_file} lies outside workspace EKB {kb_dir}"
            ) from exc

    norm_src = policy_source.strip()
    if not norm_src:
        raise ValueError("Provenance check failed: empty policy_source")
    raw_sha = _sha256_text(policy_source)

    # 1. Verify clean EKB Git `main` ancestry + active live contract/tier/embodiment compatibility
    kb = ExecutableKnowledgeBase(ws_dir)
    all_skills = kb.list_skills(
        current_embodiment=current_embodiment,
        current_tools_sha=current_tools_sha,
        current_evidence=current_evidence,
        current_urdf_sha=current_urdf_sha,
        current_tools=current_tools,
    )
    matched_skill: dict[str, Any] | None = None
    for sk in all_skills:
        rel_py = str(sk.get("skill_py_path") or "").strip()
        if not rel_py:
            continue
        if policy_version and str(sk.get("policy_version") or "") != str(policy_version):
            continue
        dirty = subprocess.check_output(
            ["git", "-C", str(kb_dir), "status", "--porcelain", "--", rel_py],
            text=True,
        ).strip()
        if dirty:
            raise ValueError(f"Provenance check failed: uncommitted manual edits detected on {rel_py} ({dirty})")
        commit_ref = str(policy_version or sk.get("policy_version") or "refs/heads/main")
        anc = subprocess.run(
            ["git", "-C", str(kb_dir), "merge-base", "--is-ancestor", commit_ref, "refs/heads/main"],
            capture_output=True,
        )
        if anc.returncode != 0:
            continue
        try:
            committed_src = subprocess.check_output(
                ["git", "-C", str(kb_dir), "show", f"{commit_ref}:{rel_py}"],
                text=True,
            )
        except subprocess.CalledProcessError:
            continue
        if _sha256_text(committed_src) == raw_sha:
            if sk.get("status") != "active":
                c_reason = f"; reason={sk['contract_reason']}" if sk.get("contract_reason") else ""
                raise ValueError(
                    f"Provenance/transfer gate rejected skill `{sk.get('skill_name')}`: status={sk.get('status')!r} "
                    f"(contract, kinematics, embodiment, or evidence-tier mismatch{c_reason})"
                )
            matched_skill = sk
            frozen_meta = json.loads(subprocess.check_output(
                ["git", "-C", str(kb_dir), "show", f"{commit_ref}:{Path(rel_py).with_name('meta.json').as_posix()}"],
                text=True,
            ))
            break
    if matched_skill is None:
        raise ValueError(
            "Provenance check failed: policy_source does not match any clean main-branch promoted skill in workspace EKB"
        )

    # 2. Verify complete untruncated Stage-1 LLM synthesis lineage in traces/llm_calls.jsonl
    lineage = validate_llm_synthesis_lineage(
        ws_dir / "traces" / "llm_calls.jsonl",
        policy_source,
        evidence_source=str(matched_skill.get("evidence_source") or current_evidence or "unknown"),
        err_prefix="Provenance check failed",
    )

    return {
        **lineage,
        "skill_name": matched_skill.get("skill_name"),
        "frozen_verified_seeds": frozen_meta["verified_seeds"],
        "policy_version": matched_skill.get("policy_version"),
    }


_EXPOSURE_LOCK = threading.Lock()


def _record_stage1_exposure(
    ws_dir: Path,
    *,
    dev_task: str,
    dev_seed: int,
    verify_seeds: list[int] | None,
    regression_tasks: list[tuple[str, int]] | None,
    exposure_domain: Mapping[str, str] | None = None,
) -> None:
    """Persist Stage-1 task/seed exposure transactionally with cross-thread and cross-process writer serialization."""
    exp_path = ws_dir / "runtime" / "stage1_exposure.json"
    exp_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = exp_path.parent / "stage1_exposure.lock"
    with _EXPOSURE_LOCK, lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            prev_pairs, prev_unseeded, prev_status = _load_or_reconstruct_stage1_exposure(ws_dir)
            existing = json.loads(exp_path.read_text()) if exp_path.is_file() else {}
            stored_domain = existing.get("exposure_domain")
            if stored_domain and exposure_domain and stored_domain != exposure_domain:
                raise ValueError("Stage-1 exposure manifest belongs to a different driver or embodiment")
            exposed: set[str] = set(prev_pairs)
            exposed.add(f"{dev_task}:{int(dev_seed)}")
            for s in verify_seeds or ():
                exposed.add(f"{dev_task}:{int(s)}")
            for tid, s in regression_tasks or ():
                exposed.add(f"{tid}:{int(s)}")
            merged_status = (
                "unverified_legacy_exposure"
                if (prev_status == "unverified_legacy_exposure" or prev_unseeded)
                else "verified_manifest"
            )
            payload = {
                "status": merged_status,
                "exposed_task_seeds": sorted(exposed),
                "unseeded_exposed_tasks": sorted(prev_unseeded),
            }
            # Keep legacy history conservatively scoped when its exact driver was never recorded.
            if stored_domain or (exposure_domain and prev_status == "fresh_workspace"):
                payload["exposure_domain"] = stored_domain or dict(exposure_domain)
            tmp_path = exp_path.with_name(f".stage1_exposure.{os.getpid()}.{threading.get_ident()}.tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, exp_path)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _load_or_reconstruct_stage1_exposure(ws_dir: Path, *, persist: bool = True) -> tuple[set[str], set[str], str]:
    """Load `runtime/stage1_exposure.json`, or reconstruct Stage-1 exposure from workspace recordings/skills.

    Returns ``(exposed_task_seeds, unseeded_exposed_tasks, status)`` where ``status`` is one of
    ``"verified_manifest"``, ``"reconstructed_from_traces"``, ``"fresh_workspace"``, or ``"unverified_legacy_exposure"``.
    Raises ``ValueError`` if an existing ``stage1_exposure.json`` is corrupt or malformed.
    """
    exp_path = ws_dir / "runtime" / "stage1_exposure.json"
    if exp_path.is_file():
        try:
            raw = json.loads(exp_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Unreadable Stage-1 exposure manifest {exp_path}: {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("exposed_task_seeds"), list):
            raise ValueError(f"Malformed Stage-1 exposure manifest {exp_path}: missing `exposed_task_seeds` list")
        pairs = {str(x) for x in raw["exposed_task_seeds"] if str(x).strip()}
        unseeded = {str(x) for x in (raw.get("unseeded_exposed_tasks") or ()) if str(x).strip()}
        st = str(raw.get("status") or "verified_manifest")
        return pairs, unseeded, st

    pairs: set[str] = set()
    seeded_tasks: set[str] = set()
    all_seen_tasks: set[str] = set()
    rec_dir = ws_dir / "recordings"
    if rec_dir.is_dir():
        for p in sorted(rec_dir.glob("explore-*.json")):
            # Filename convention: explore-<task_id>-r<round>-<call_id>.json
            stem = p.stem[len("explore-") :]
            m_tid = stem.rsplit("-r", 1)[0] if "-r" in stem else ""
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            finding = doc.get("finding") if isinstance(doc.get("finding"), dict) else {}
            tid = str(doc.get("task_id") or m_tid or "").strip()
            if tid:
                all_seen_tasks.add(tid)
                seed = doc.get("seed", finding.get("seed"))
                if seed is not None:
                    pairs.add(f"{tid}:{int(seed)}")
                    seeded_tasks.add(tid)
        for p in rec_dir.glob("sira-evidence-s1-*.json"):
            doc = json.loads(p.read_text(encoding="utf-8"))
            if doc.get("split_kind") == "seen_dev" and doc.get("task_id"):
                tid = str(doc["task_id"])
                all_seen_tasks.add(tid)
                if type(doc.get("seed")) is int:
                    pairs.add(f"{tid}:{doc['seed']}")
                    seeded_tasks.add(tid)
        for p in sorted(rec_dir.glob("trax-exec-*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            tid = str(doc.get("task_id") or "").strip()
            if tid:
                all_seen_tasks.add(tid)
            ex = doc.get("execution") if isinstance(doc.get("execution"), dict) else {}
            for d in ex.get("multiseed_diagnostics") or ():
                if isinstance(d, dict) and d.get("task_id") and d.get("seed") is not None:
                    dt = str(d["task_id"]).strip()
                    pairs.add(f"{dt}:{int(d['seed'])}")
                    seeded_tasks.add(dt)
            vr_m = ((ex.get("verify_result") or {}).get("metrics") or {}) if isinstance(ex.get("verify_result"), dict) else {}
            if tid and vr_m.get("seed") is not None:
                pairs.add(f"{tid}:{int(vr_m['seed'])}")
                seeded_tasks.add(tid)

    skills_dir = ws_dir / "knowledge" / "skills"
    if skills_dir.is_dir():
        for mf in sorted(skills_dir.glob("*/*/meta.json")):
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            tid = str(meta.get("skill_name") or "").strip()
            if tid:
                all_seen_tasks.add(tid)
                for s in meta.get("verified_seeds") or ():
                    pairs.add(f"{tid}:{int(s)}")
                    seeded_tasks.add(tid)

    unseeded_tasks = all_seen_tasks - seeded_tasks
    has_prior_stage1 = bool(pairs or all_seen_tasks or (ws_dir / "traces" / "llm_calls.jsonl").is_file())
    if not has_prior_stage1:
        return set(), set(), "fresh_workspace"
    if unseeded_tasks or not pairs:
        return pairs, unseeded_tasks, "unverified_legacy_exposure"

    if not persist:
        return pairs, set(), "reconstructed_from_traces"
    exp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_recon = exp_path.with_name(f".stage1_exposure.recon.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_recon.write_text(
        json.dumps(
            {
                "status": "reconstructed_from_traces",
                "exposed_task_seeds": sorted(pairs),
                "unseeded_exposed_tasks": [],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_recon, exp_path)
    return pairs, set(), "reconstructed_from_traces"


def _exposure_domain(driver: Any, contract: WorldContractDigest) -> dict[str, str]:
    return {"driver": f"{type(driver).__module__}:{type(driver).__qualname__}",
            "embodiment_id": contract.embodiment_id, "evidence_tier": contract.evidence_source}


def _verify_split_quarantine(
    ws_dir: Path, *, eval_tasks: list[tuple[str, int]], split_kind: str,
    exposure_domain: Mapping[str, str] | None = None,
    frozen_skill: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    exposed, unseeded_tasks, status = _load_or_reconstruct_stage1_exposure(ws_dir)
    consulted = [ws_dir.name]
    if split_kind != "seen_dev":
        if frozen_skill:
            for tid, seed in eval_tasks:
                if _slug(tid) == frozen_skill["skill_name"] and seed in frozen_skill["frozen_verified_seeds"]:
                    exposed.add(f"{tid}:{seed}")
        if exposure_domain:
            registered = {p.parent for p in ws_dir.parent.glob("*/workspace.json")}
            registered.update(p.parent.parent for p in ws_dir.parent.glob("*/runtime/stage1_exposure.json"))
            for sibling in sorted(registered):
                if sibling == ws_dir:
                    continue
                manifest = sibling / "runtime" / "stage1_exposure.json"
                metadata = sibling / "workspace.json"
                info = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
                archived = None
                if manifest.is_file():
                    try:
                        archived = json.loads(manifest.read_text(encoding="utf-8")).get("exposure_domain")
                    except (ValueError, AttributeError):
                        if not info or info.get("embodiment_id") == exposure_domain["embodiment_id"]:
                            raise ValueError(f"Unreadable Stage-1 exposure manifest {manifest}")
                if archived is not None:
                    if not isinstance(archived, Mapping) or not all(isinstance(archived.get(key), str) and archived[key] for key in exposure_domain):
                        raise ValueError(f"Malformed Stage-1 exposure domain in {manifest}")
                    if archived != exposure_domain:
                        continue
                elif (info.get("embodiment_id") != exposure_domain["embodiment_id"]
                      or info.get("evidence_tier") != exposure_domain["evidence_tier"]):
                    continue
                pairs, unknown, archive_status = _load_or_reconstruct_stage1_exposure(sibling, persist=False)
                exposed.update(pairs)
                unseeded_tasks.update(unknown)
                consulted.append(sibling.name)
                if archive_status == "unverified_legacy_exposure":
                    status = archive_status
                    if not unknown:
                        raise ValueError(f"Unverified Stage-1 exposure in {sibling}: development tasks are unknown")
        overlaps = sorted(
            f"{tid}:{int(s)}"
            for tid, s in eval_tasks
            if f"{tid}:{int(s)}" in exposed or tid in unseeded_tasks
        )
        if overlaps:
            raise ValueError(
                f"Split quarantine violation: split_kind={split_kind!r} overlaps Stage-1 exposed task/seed set {overlaps} (checked {consulted})"
            )
    return {
        "status": status,
        "exposed_count": len(exposed),
        "checked_workspaces": consulted,
        "unseeded_exposed_tasks": sorted(unseeded_tasks),
    }


def run_stage1_evolve(
    *,
    ws_dir: Path,
    driver: Any,
    bridge: Any | None,
    dev_task: str,
    dev_seed: int,
    verify_seeds: list[int] | None = None,
    min_verify_seeds: int = 1,
    seed_strata: list[str] | None = None,
    require_closed_loop: bool = False,
    regression_tasks: list[tuple[str, int]] | None = None,
    explore_rounds: int,
    max_iters: int,
    model_profile: str | None,
    resume_git_rev: str | None = None,
    enable_discriminative_probe: bool = False,
    max_calls: int = 800,
) -> dict[str, Any]:
    world = EmbodiedWorld(driver=driver, es_bridge=bridge, include_harness_tools=True)
    contract = world.discover_contract()

    _record_stage1_exposure(
        ws_dir,
        dev_task=dev_task,
        dev_seed=dev_seed,
        verify_seeds=verify_seeds,
        regression_tasks=regression_tasks,
        exposure_domain=_exposure_domain(driver, contract),
    )

    eff_vseeds = tuple(dict.fromkeys([int(dev_seed), *[int(s) for s in (verify_seeds or ())]]))
    eff_strata = tuple(str(s).strip() for s in (seed_strata or ()) if str(s).strip())
    objective = Objective(
        charter_id=f"{ws_dir.name}:{dev_task}",
        hard_invariants=HardInvariants(require_closed_loop_verification=bool(require_closed_loop)),
        slos=OperationalSLOs(
            enable_discriminative_probe=enable_discriminative_probe,
            max_explore_rounds=int(explore_rounds),
            max_evolution_iters=int(max_iters),
            max_mcp_calls_per_episode=int(max_calls),
        ),
        envelope=VariationEnvelope(
            dev_task_id=dev_task,
            dev_seed=int(dev_seed),
            verify_seeds=eff_vseeds,
            min_verify_seeds=max(1, int(min_verify_seeds)),
            seed_strata=eff_strata if len(eff_strata) == len(eff_vseeds) else (),
            regression_cases=tuple((str(t), int(s)) for t, s in (regression_tasks or ())),
            split_kind="seen_dev",
        ),
    )

    engine = SiraAgentEngine(
        workspace_dir=ws_dir,
        resolve_mcp_client=lambda: (world.mcp_client, f"local:{contract.execution_authority}"),
    )
    if model_profile:
        engine._model_profile = resolve_model_profile(model_profile, ws_dir)
    orig_log = engine._log

    def _echo_log(tag: str, msg: str) -> None:
        orig_log(tag, msg)
        print(f"[STAGE1] [{tag}] {msg}", flush=True)

    engine._log = _echo_log  # type: ignore[method-assign]
    outcome = engine.evolve_with_primitives(
        objective=objective,
        world=world,
        resume_git_rev=resume_git_rev,
    )
    contract = world.discover_contract()

    promoted_path: Path | None = None
    promoted_ver: str | None = None
    if outcome.converged and outcome.promoted_skill:
        rel_sk = str(outcome.promoted_skill.get("skill_py_path") or "").strip()
        if rel_sk and (ws_dir / "knowledge" / rel_sk).is_file():
            promoted_path = ws_dir / "knowledge" / rel_sk
        promoted_ver = str(outcome.promoted_skill.get("policy_version") or "") or None
    if promoted_path is None and outcome.converged:
        for sk in engine.kb.list_executable_skills(
            current_embodiment=contract.execution_authority,
            current_tools_sha=contract.mcp_tools_sha256,
            current_evidence=contract.evidence_source,
            current_urdf_sha=contract.urdf_sha256,
            current_tools=world.policy_tools(),
        ):
            cand_p = ws_dir / "knowledge" / sk.skill_py_path
            if sk.status == "active" and sk.policy_version and cand_p.is_file():
                promoted_path = cand_p
                promoted_ver = sk.policy_version
                break

    best_source: str | None = None
    source_origin = "unpromoted"
    if promoted_path is not None:
        best_source = promoted_path.read_text(encoding="utf-8")
        source_origin = f"ekb_main:{promoted_path.relative_to(ws_dir).as_posix()}"

    summary = {
        "phase": outcome.phase,
        "converged": outcome.converged,
        "route_path": outcome.route.path,
        "route_reason": outcome.route.reason,
        "dev_task": dev_task,
        "dev_seed": int(dev_seed),
        "iterations_count": outcome.iterations_count,
        "llm_calls_count": outcome.llm_calls_count,
        "mcp_tools_sha256": contract.mcp_tools_sha256,
        "source_origin": source_origin,
        "promoted_skill_path": None if promoted_path is None else promoted_path.relative_to(ws_dir).as_posix(),
        "policy_version": promoted_ver,
        "policy_sha256": None if best_source is None else _sha256_text(best_source),
        "policy_source": best_source,
        "system_diagnosis_path": outcome.system_diagnosis_path,
        "model_profile": model_profile or "default",
        "resource_usage": outcome.resource_usage or summarize_workspace_resource_usage(ws_dir),
    }
    run_id = summary["resource_usage"].get("evolve_run_id")
    if run_id:
        engine.traces.save_recording("stage1-outcome", {k: v for k, v in summary.items() if k not in {"policy_source", "resource_usage"}}, evolve_run_id=run_id)
    return summary


def run_stage2_eval(
    *,
    ws_dir: Path,
    driver: Any,
    bridge: Any | None,
    policy_source: str,
    policy_origin: str,
    policy_version: str | None = None,
    policy_file: Path | None = None,
    eval_tasks: list[tuple[str, int]],
    split_kind: str,
    max_calls: int = 800,
) -> dict[str, Any]:
    for pair in eval_tasks:
        if not (isinstance(pair, tuple) and len(pair) == 2 and type(pair[0]) is str and bool(pair[0].strip()) and type(pair[1]) is int):
            raise ValueError(f"Stage-2 scored eval requires strictly typed (str, int) task/seed pairs before reset, got {pair!r}")
    world = EmbodiedWorld(driver=driver, es_bridge=bridge, include_harness_tools=False)
    frozen_contract = world.discover_contract()
    provenance = verify_sira_policy_provenance(
        ws_dir=ws_dir,
        policy_source=policy_source,
        policy_version=policy_version,
        policy_file=policy_file,
        current_embodiment=frozen_contract.execution_authority,
        current_tools_sha=frozen_contract.mcp_tools_sha256,
        current_evidence=frozen_contract.evidence_source,
        current_urdf_sha=frozen_contract.urdf_sha256,
        current_tools=world.policy_tools(),
    )
    quarantine_info = _verify_split_quarantine(ws_dir, eval_tasks=eval_tasks, split_kind=split_kind,
                                              exposure_domain=_exposure_domain(driver, frozen_contract), frozen_skill=provenance)
    policy_sha = _sha256_text(policy_source)

    objective = Objective(
        charter_id=f"{ws_dir.name}:eval:{split_kind}",
        hard_invariants=HardInvariants(),
        slos=OperationalSLOs(max_mcp_calls_per_episode=int(max_calls)),
        envelope=VariationEnvelope(
            eval_cases=tuple((t.strip(), s) for t, s in eval_tasks),
            split_kind=split_kind,
        ),
    )
    knowledge = ExecutableKnowledge(ws_dir)
    journal_path = ws_dir / "runtime" / "stage2_online_eval.sqlite"
    runtime = GovernedRuntime(
        world,
        journal_path=journal_path,
        recordings_dir=ws_dir / "recordings",
        knowledge=knowledge,
    )
    router = TriPathRouter()

    results: list[dict[str, Any]] = []
    evidence_batch: list[ExecutionEvidence] = []
    t_all = time.monotonic()

    # Observable 0-LLM proof: Stage 2 must append ZERO rows to the workspace synthesis trace.
    llm_log = ws_dir / "traces" / "llm_calls.jsonl"

    def _llm_trace_rows() -> int:
        try:
            return len(llm_log.read_text(encoding="utf-8").splitlines())
        except OSError:
            return 0

    llm_rows_before = _llm_trace_rows()

    for idx, (task_id, seed) in enumerate(eval_tasks):
        t0 = time.monotonic()
        ev = SiraAgentEngine.execute_compiled_policy(
            source=policy_source,
            episode_runtime=runtime,
            scored_case=(task_id.strip(), seed),
            split_kind=split_kind,
            expected_contract=frozen_contract,
            max_calls=int(max_calls),
            run_tag=f"s2-{task_id}-s{seed}-{idx}",
            on_wire=AuditTraceStore(ws_dir).append_mcp_wire,
        )
        evidence_batch.append(ev)
        wall_s = round(time.monotonic() - t0, 2)
        row = {
            "evidence_id": ev.evidence_id,
            "policy_sha256": ev.skill_sha256,
            "task_id": task_id.strip(),
            "seed": seed,
            "instruction": world.last_instruction,
            "passed": ev.task_passed,
            "score_100": ev.score_100,
            "ast_compliant": ev.ast_compliant,
            "pending_unknown": ev.unreconciled_unknown,
            "runtime_error": ev.runtime_error,
            "mcp_calls": ev.total_calls,
            "physical_steps": ev.physical_steps,
            "return_value": ev.return_value,
            "verify": ev.verifier_result,
            "attribution": ev.attribution,
            "wall_s": wall_s,
            "online_llm_calls": 0,
        }
        results.append(row)
        print(
            f"[STAGE2 {idx + 1}/{len(eval_tasks)}] {task_id}:s{seed} -> "
            f"{'PASS' if ev.task_passed else 'FAIL'} | calls={row['mcp_calls']} | wall={wall_s}s | "
            f"{ev.verifier_result.get('summary') or ''} | err={ev.runtime_error}",
            flush=True,
        )

    verdict = objective.evaluate(evidence_batch, author_origin="frozen_ekb_main")
    route = router.route(evidence_batch, verdict, objective)
    online_llm_calls = _llm_trace_rows() - llm_rows_before
    if online_llm_calls != 0:
        raise RuntimeError(
            f"Stage-2 0-LLM invariant violated: {online_llm_calls} new synthesis record(s) appeared in {llm_log}"
        )

    def _extract_verify_metric(ver_obj: Mapping[str, Any] | None, key: str) -> float | None:
        if not isinstance(ver_obj, Mapping):
            return None
        top_v = ver_obj.get(key)
        if isinstance(top_v, (int, float)) and not isinstance(top_v, bool):
            return float(top_v)
        m_v = (ver_obj.get("metrics") or {}).get(key) if isinstance(ver_obj.get("metrics"), Mapping) else None
        if isinstance(m_v, (int, float)) and not isinstance(m_v, bool):
            return float(m_v)
        return None

    n_pass = sum(1 for r in results if r["passed"])
    n_total = len(results)
    pbw_vals = [v for v in (_extract_verify_metric(r.get("verify"), "pbw") for r in results) if v is not None]
    e2e_vals = [v for v in (_extract_verify_metric(r.get("verify"), "e2e") for r in results) if v is not None]
    receipt: dict[str, Any] = {
        "schema": "sira.two_phase_cap.receipt.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workspace_id": ws_dir.name,
        "evidence_source": frozen_contract.evidence_source,
        "provenance_kind": provenance["provenance_kind"],
        "split_kind": split_kind,
        "policy_origin": policy_origin,
        "policy_sha256": policy_sha,
        "provenance": provenance,
        "exposure_quarantine": quarantine_info,
        "mcp_tools_sha256": frozen_contract.mcp_tools_sha256,
        "urdf_sha256": frozen_contract.urdf_sha256,
        "online_llm_calls": online_llm_calls,
        "passed": n_pass,
        "total": n_total,
        "pass_rate_pct": round(100.0 * n_pass / max(1, n_total), 2),
        "objective_verdict": verdict.to_dict(),
        "feedback_route": route.to_dict(),
        "wall_s": round(time.monotonic() - t_all, 2),
        "episodes": results,
    }
    if pbw_vals:
        receipt["mean_pbw"] = round(sum(pbw_vals) / len(pbw_vals), 6)
    if e2e_vals:
        receipt["e2e_rate"] = round(sum(e2e_vals) / len(e2e_vals), 6)
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = ws_dir / "recordings" / f"cap_eval_{split_kind}_{ts_slug}.json"
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    receipt["receipt_path"] = out_path.as_posix()
    if (ws_dir / "knowledge").is_dir():
        try:
            kb = ExecutableKnowledgeBase(ws_dir)
            kb.record_blind_eval_receipt(
                policy_version=str(policy_version or policy_origin),
                policy_sha256=policy_sha,
                mcp_tools_sha256=frozen_contract.mcp_tools_sha256,
                split_kind=split_kind,
                passed=n_pass,
                total=n_total,
                online_llm_calls=online_llm_calls,
                notes=out_path.name,
            )
        except Exception:
            pass
    return receipt


def publish_receipt_to_local_leaderboard(
    receipt: dict[str, Any],
    *,
    axis_id: str,
    suite: str,
    track: str,
    policy_version: str,
) -> Path:
    """Archive a scrubbed Two-Phase CaP receipt into benchmarks/receipts/ and update sira-ui & docs."""
    import re
    import subprocess

    private_re = re.compile(r"(?:/home/[^/\"'\s]+|/Users/[^/\"'\s]+|/tmp/[^/\"'\s]+)")
    ws_id = str(receipt["workspace_id"])
    split_kind = str(receipt.get("split_kind") or "unseen_blind")
    exp_q = receipt.get("exposure_quarantine") if isinstance(receipt.get("exposure_quarantine"), Mapping) else {}
    if split_kind != "seen_dev" and exp_q.get("status") == "unverified_legacy_exposure":
        raise ValueError(
            f"Publication refused for {ws_id} ({split_kind}): Stage-1 seed exposure is unverified (`unverified_legacy_exposure`)"
        )
    if split_kind == "full_official_frozen":
        suite_manifest_path = REPO_ROOT / "benchmarks" / "official_suite_manifests.json"
        if not suite_manifest_path.is_file():
            raise ValueError(
                f"Full official frozen publication requires {suite_manifest_path} to verify suite completeness"
            )
        suite_axes = (json.loads(suite_manifest_path.read_text(encoding="utf-8")).get("axes") or {})
        axis_spec = suite_axes.get(axis_id)
        if not isinstance(axis_spec, Mapping):
            raise ValueError(
                f"Axis {axis_id!r} is not registered in official_suite_manifests.json for `full_official_frozen` publication"
            )
        ep_rows = [
            (str(ep.get("task_id") or ""), int(ep.get("seed", 0)))
            for ep in (receipt.get("episodes") or ())
            if isinstance(ep, Mapping) and ep.get("task_id") is not None
        ]
        unique_eps = set(ep_rows)
        req_eps = int(axis_spec.get("required_episodes") or 1)
        if len(unique_eps) != len(ep_rows):
            raise ValueError(
                f"Full official frozen publication rejected for axis {axis_id!r}: duplicate task/seed episodes detected"
            )
        if len(unique_eps) != req_eps:
            raise ValueError(
                f"Full official frozen publication rejected for axis {axis_id!r}: receipt covers {len(unique_eps)} "
                f"unique episodes, official manifest requires {req_eps}"
            )
        req_pairs_raw = axis_spec.get("required_task_seeds")
        req_tasks = [str(t) for t in (axis_spec.get("required_tasks") or ()) if str(t).strip()]
        req_seeds = [int(s) for s in (axis_spec.get("required_seeds") or ())]
        if isinstance(req_pairs_raw, list) and req_pairs_raw:
            expected_pairs = {(str(p[0]), int(p[1])) for p in req_pairs_raw}
            if unique_eps != expected_pairs:
                raise ValueError(
                    f"Full official frozen publication rejected for axis {axis_id!r}: exact task/seed set mismatch"
                )
        elif req_tasks and req_seeds:
            expected_pairs = {(t, s) for t in req_tasks for s in req_seeds}
            if unique_eps != expected_pairs:
                raise ValueError(
                    f"Full official frozen publication rejected for axis {axis_id!r}: exact task/seed grid mismatch"
                )
        else:
            raise ValueError(
                f"Full official frozen publication refused for axis {axis_id!r}: "
                "official_suite_manifests.json lacks authoritative required_task_seeds or required_tasks+required_seeds"
            )

    ev_src_norm = str(receipt.get("evidence_source") or "simulator").strip().lower()
    prov_obj = receipt.get("provenance") if isinstance(receipt.get("provenance"), Mapping) else {}
    prov_kind = str(
        receipt.get("provenance_kind")
        or prov_obj.get("provenance_kind")
        or ("fixture_evidence" if ev_src_norm == "fixture" else "official_run_provenance")
    )
    if (ev_src_norm == "fixture" or prov_kind == "fixture_evidence") and str(suite or "").strip().lower() != "fixture":
        raise ValueError(
            f"Publication refused for {ws_id}: fixture evidence ({prov_kind}) cannot be published to official suite {suite!r}"
        )

    dest_dir = REPO_ROOT / "benchmarks" / "receipts" / "cap-v01" / ws_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    clean_receipt = dict(receipt)
    clean_receipt.pop("receipt_path", None)
    clean_txt = private_re.sub("<workspace>", json.dumps(clean_receipt, indent=2, ensure_ascii=False, default=str)) + "\n"
    ts_raw = str(clean_receipt.get("timestamp_utc") or "")
    ts_digits = re.sub(r"[^0-9]", "", ts_raw)[:14] or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    content_sig = hashlib.sha256(clean_txt.encode("utf-8")).hexdigest()[:10]
    dest_path = dest_dir / f"{clean_receipt['split_kind']}_{ts_digits}_{content_sig}.json"
    dest_path.write_text(clean_txt, encoding="utf-8")
    rel_receipt = dest_path.relative_to(REPO_ROOT).as_posix()
    scope = (
        "full_frozen"
        if split_kind == "full_official_frozen"
        else ("partial_unseen" if split_kind == "unseen_blind" else "diagnostic")
    )
    scope_label = (
        "Full Frozen"
        if scope == "full_frozen"
        else ("Unseen Blind" if scope == "partial_unseen" else "Seen Dev Diag")
    )
    has_pbw = isinstance(receipt.get("mean_pbw"), (int, float))
    score = float(receipt["mean_pbw"]) * 100.0 if has_pbw else float(receipt.get("pass_rate_pct") or 0.0)
    metric_name = "PBW × 100" if has_pbw else "Official SR (%)"
    passed = int(receipt.get("passed") or 0)
    total = int(receipt.get("total") or 0)

    # Resolve active EvidenceScene version dynamically from receipts metadata / runtime
    es_ver_str = "unknown"
    prog_path = REPO_ROOT / "benchmarks" / "receipts" / "leaderboard-progress.json"
    if prog_path.is_file():
        _meta = (json.loads(prog_path.read_text(encoding="utf-8")).get("metadata") or {})
        _v = str(_meta.get("evidencescene_version") or "").strip()
        _c = str(_meta.get("evidencescene_commit") or "").strip()
        if _v:
            es_ver_str = f"{_v}@{_c}" if _c else _v

    # 1. Upsert into benchmarks/receipts/test-runs.jsonl (idempotent per workspace + receipt content)
    from tools.record_benchmark_run import DEFAULT_LEDGER, load_ledger, save_ledger

    rows = load_ledger(DEFAULT_LEDGER)
    rows.append(
        {
            "run_id": f"{suite.lower()}:{ws_id}:{dest_path.stem}",
            "recorded_utc": str(receipt.get("timestamp_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
            "suite": suite,
            "track": track,
            "scope": scope,
            "sira_version": f"{policy_version} (0 online LLM)",
            "evidencescene_version": es_ver_str,
            "evidence_source": str(receipt.get("evidence_source") or "simulator"),
            "provenance_kind": prov_kind,
            "official_submission": False,
            "metric_name": metric_name,
            "score": round(score, 2),
            "passed": passed,
            "total": total,
            "receipt_path": rel_receipt,
            "notes": f"Two-Phase CaP · {split_kind} · policy_sha={str(receipt.get('policy_sha256', ''))[:12]} · 0 online LLM",
        }
    )
    save_ledger(rows, DEFAULT_LEDGER)

    # 2. Update benchmarks/receipts/leaderboard-progress.json
    if prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        prog["updated_at_local"] = datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M%z")
        for ax in prog.get("axes") or []:
            if ax.get("axis_id") == axis_id:
                ax["sira_value"] = round(score, 1)
                ax["sira_version"] = f"{policy_version} (0 online LLM)"
                ax["sample_text"] = f"{passed} / {total} ({split_kind})"
                ax["scope"] = scope
                ax["scope_label"] = scope_label
                ax["receipt_path"] = rel_receipt
                ax["notes"] = (
                    f"Clean Two-Phase CaP ({policy_version}, sha={str(receipt.get('policy_sha256', ''))[:12]}): "
                    f"{passed}/{total} ({score:.1f}%) on {split_kind}, 0 online LLM calls."
                )
        prog_path.write_text(json.dumps(prog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Re-render docs/benchmarks.html + radar SVG cleanly
    subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "render_leaderboard_benchmark_page.py")], check=False)
    return dest_path


def main() -> int:
    ap = argparse.ArgumentParser(description="SIRA Two-Phase CaP Workspace Runner")
    ap.add_argument("--workspace-id", required=True)
    ap.add_argument("--workspaces-root", default="workspaces")
    ap.add_argument("--project-group", default="default")
    ap.add_argument("--sub-board", default="")
    ap.add_argument("--driver", required=True, help="Plane-1 RobotDriver `module:ClassName`")
    ap.add_argument("--stage", choices=("evolve", "eval", "both"), default="both")
    ap.add_argument("--use-evidencescene", action="store_true", default=True)
    ap.add_argument("--no-evidencescene", action="store_false", dest="use_evidencescene")
    ap.add_argument("--use-sam3", action="store_true", default=False)
    ap.add_argument("--dev-task", default="all1_plate")
    ap.add_argument("--dev-seed", type=int, default=0)
    ap.add_argument("--verify-seeds", default="", help="Comma-separated Gate-2 dev seeds (recommended >=4 stratified layouts, e.g. 0,1,2,3)")
    ap.add_argument("--min-verify-seeds", type=int, default=1, help="Minimum distinct seen_dev seeds required to pass Gate-2 promotion to EKB main")
    ap.add_argument("--seed-strata", default="", help="Optional comma-separated layout stratum labels aligned with --verify-seeds")
    ap.add_argument("--require-closed-loop", action="store_true", default=False, help="Block Gate-2 promotion on open-loop blind motion or unverified completion drafts")
    ap.add_argument("--regression-tasks", default="", help="Comma-separated `task_id:seed` Gate-2 regression tasks")
    ap.add_argument("--explore-rounds", type=int, default=1)
    ap.add_argument("--enable-discriminative-probe", action="store_true", help="Allow a bounded offline probe to distinguish competing failure hypotheses.")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--model-profile", default=None)
    ap.add_argument("--resume-git-rev", default=None, help="Resume Stage 1 from an existing EKB Git revspec (e.g. <sha>:policies/<task>.py)")
    ap.add_argument("--policy-file", default=None, help="Existing frozen SIRA-generated policy file for --stage eval")
    ap.add_argument("--policy-version", default=None, help="Optional SemVer policy tag label (e.g. policy/v0.1.0) for --stage eval")
    ap.add_argument("--eval-tasks", default="", help="Comma-separated `task_id:seed` list for Stage 2 0-codegen eval")
    ap.add_argument("--split-kind", choices=("seen_dev", "unseen_blind", "full_official_frozen"), default="unseen_blind")
    ap.add_argument("--max-calls", type=int, default=800)
    ap.add_argument("--publish-axis", default="", help="Optional leaderboard-progress.json axis_id to update live")
    ap.add_argument("--publish-track", default="", help="Optional track display name for test-runs.jsonl")
    args = ap.parse_args()

    driver_cls = _load_class(args.driver)
    driver = driver_cls()
    spec = driver.get_embodiment_spec()

    reg = WorkspaceRegistry(Path(args.workspaces_root))
    _, ws_dir = reg.create(
        args.workspace_id,
        name=f"{args.project_group} {args.sub_board or args.workspace_id}".strip(),
        project_group=args.project_group,
        sub_board=args.sub_board,
        embodiment_id=spec.embodiment_id,
        evidence_tier=spec.evidence_source,
        exist_ok=True,
    )

    bridge = _build_es_bridge(use_evidencescene=args.use_evidencescene, use_sam3=args.use_sam3)
    try:
        policy_source: str | None = None
        policy_origin = "none"
        policy_version: str | None = None
        stage1_summary: dict[str, Any] | None = None

        if args.stage in ("evolve", "both"):
            v_seeds = [int(x.strip()) for x in args.verify_seeds.split(",") if x.strip()] if args.verify_seeds else None
            s_strata = [x.strip() for x in args.seed_strata.split(",") if x.strip()] if args.seed_strata else None
            reg_tasks = _parse_task_seeds(args.regression_tasks) if args.regression_tasks else None
            stage1_summary = run_stage1_evolve(
                ws_dir=ws_dir,
                driver=driver,
                bridge=bridge,
                dev_task=args.dev_task,
                dev_seed=args.dev_seed,
                verify_seeds=v_seeds,
                min_verify_seeds=args.min_verify_seeds,
                seed_strata=s_strata,
                require_closed_loop=args.require_closed_loop,
                regression_tasks=reg_tasks,
                explore_rounds=args.explore_rounds,
                max_iters=args.max_iters,
                model_profile=args.model_profile,
                enable_discriminative_probe=args.enable_discriminative_probe,
                resume_git_rev=args.resume_git_rev,
                max_calls=args.max_calls,
            )
            policy_source = stage1_summary.pop("policy_source", None)
            policy_origin = str(stage1_summary.get("source_origin") or "none")
            policy_version = stage1_summary.get("policy_version")
            print("[STAGE1 SUMMARY]", json.dumps(stage1_summary, indent=2), flush=True)

        if args.stage in ("eval", "both"):
            pf_obj: Path | None = None
            if args.policy_file:
                pf_obj = Path(args.policy_file)
                policy_source = pf_obj.read_text(encoding="utf-8")
                policy_origin = f"ekb_file:{pf_obj.as_posix()}"
            if args.policy_version:
                policy_version = str(args.policy_version)
            if not policy_source:
                print(
                    "ERROR: No promoted EKB SIRA-generated policy available for Stage 2 evaluation "
                    "(Stage 1 did not promote or --policy-file was omitted).",
                    file=sys.stderr,
                )
                return 2
            eval_list = _parse_task_seeds(args.eval_tasks)
            if not eval_list:
                print("ERROR: --eval-tasks is required for Stage 2 evaluation.", file=sys.stderr)
                return 2
            receipt = run_stage2_eval(
                ws_dir=ws_dir,
                driver=driver,
                bridge=bridge,
                policy_source=policy_source,
                policy_origin=policy_origin,
                policy_version=policy_version,
                policy_file=pf_obj,
                eval_tasks=eval_list,
                split_kind=args.split_kind,
                max_calls=args.max_calls,
            )
            should_publish = bool(args.publish_axis)
            if should_publish and args.stage == "both" and not (stage1_summary and stage1_summary.get("converged")):
                should_publish = False
                print(
                    "[PUBLISH SKIPPED] Stage 1 did not promote a verified policy to main; "
                    "skipping leaderboard-progress.json update for unpromoted draft.",
                    flush=True,
                )
            if should_publish:
                pub_path = publish_receipt_to_local_leaderboard(
                    receipt,
                    axis_id=args.publish_axis,
                    suite=args.project_group,
                    track=args.publish_track or args.sub_board or args.publish_axis,
                    policy_version=str(policy_version or policy_origin),
                )
                print(f"[PUBLISHED] {pub_path.relative_to(REPO_ROOT).as_posix()}", flush=True)
            print(
                "[STAGE2 SUMMARY]",
                json.dumps(
                    {
                        "workspace_id": receipt["workspace_id"],
                        "split_kind": receipt["split_kind"],
                        "policy_origin": receipt["policy_origin"],
                        "policy_sha256": receipt["policy_sha256"][:16],
                        "online_llm_calls": receipt["online_llm_calls"],
                        "passed": receipt["passed"],
                        "total": receipt["total"],
                        "pass_rate_pct": receipt["pass_rate_pct"],
                        "receipt_path": receipt["receipt_path"],
                    },
                    indent=2,
                ),
                flush=True,
            )
    finally:
        try:
            if bridge is not None:
                bridge.close()
        finally:
            if hasattr(driver, "close"):
                driver.close()
            elif hasattr(driver, "__exit__"):
                driver.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
