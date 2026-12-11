"""Benchmarks, Leaderboard Progress, Policy Comparison, and Offline Receipt Replay endpoints."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping

from sira.embodiments import load_archived_policy_comparison

from ..journal_reader import read_optional_json, read_sqlite_journal_file
from .radar_builder import build_multi_radar_views

_PRIVATE_PATH_RE = re.compile(r"(?:/home/[^/\"'\s]+|/Users/[^/\"'\s]+|/tmp/[^/\"'\s]+)")


def scrub_private_paths(value: Any) -> Any:
    """Recursively strip any machine-local `/home/...` or `/tmp/...` prefix before serving JSON."""
    if isinstance(value, str):
        return _PRIVATE_PATH_RE.sub("<workspace>", value)
    if isinstance(value, list):
        return [scrub_private_paths(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): scrub_private_paths(v) for k, v in value.items()}
    return value


def receipts_root(workspace_dir: Path) -> Path:
    for cand in (
        workspace_dir.parent / "benchmarks" / "receipts",
        Path(__file__).resolve().parents[4] / "benchmarks" / "receipts",
        workspace_dir.parent,
    ):
        if cand.is_dir():
            return cand
    return workspace_dir.parent


def _m1_dir_prefix(root: Path) -> str:
    found = next((p.name for p in sorted(root.glob("*-2.0-m1")) if p.is_dir()), "m1-archive")
    return found


def benchmark_archive_specs(root: Path) -> dict[str, tuple[str, str]]:
    m1 = _m1_dir_prefix(root)
    return {
        "towel_shift": ("Towel folding · continuous shift", "deformable-towel-closed-loop/evolution_report.json"),
        "libero_spatial": ("LIBERO Spatial", f"{m1}/libero-spatial-full/libero_report.json"),
        "libero_object_blind": ("LIBERO Object Blind", f"{m1}/libero-object-blind/libero_report.json"),
        "robosuite_v4": ("Robosuite v4", f"{m1}/robosuite-v4/robosuite_prior_work_report.json"),
        "cafebench_v2": ("CafeBench v2", "goal-v2-20261122/cafebench-v2/cafebench_v2_report.json"),
        "sim2sim_stage2": ("Sim-to-Sim Stage 2", "goal-v3-simex-parity/sim2sim-stage2/sim2sim_report.json"),
    }


def _towel_shift_methods(report: Mapping[str, Any]) -> dict[str, Any]:
    shift = report.get("continuous_endurance_shift") or {}
    training = report.get("discovery_provenance") or {}
    methods: dict[str, Any] = {}
    for key, label in (("v_final_evolved", "SIRA final policy"), ("v1_initial_discovered", "SIRA initial policy")):
        cycle = shift.get(key)
        if not isinstance(cycle, dict):
            continue
        p95_ms = cycle.get("p95_ms")
        row: dict[str, Any] = {
            "label": label,
            "passed": cycle.get("passed_cycles"),
            "total": cycle.get("num_cycles"),
            "pass_rate": cycle.get("pass_rate"),
            "eval_llm_calls": cycle.get("online_llm_or_vla_calls"),
            "p95_wall_s": round(p95_ms / 1000, 3) if isinstance(p95_ms, (float, int)) else None,
            "mid_shift_resets": cycle.get("mid_shift_resets"),
            "operator_pauses": cycle.get("paused_for_operator"),
            "duplicate_non_idempotent_count": cycle.get("duplicate_non_idempotent"),
        }
        if key == "v_final_evolved":
            row.update(
                dev_llm_calls=training.get("total_offline_llm_calls"),
                probe_rounds=training.get("explore_rounds"),
            )
        methods[key] = row
    return methods


def load_m1_archive_summary(workspace_dir: Path) -> dict[str, Any]:
    root = receipts_root(workspace_dir)
    out: dict[str, Any] = {}
    for key, (label, relative) in benchmark_archive_specs(root).items():
        report = root / relative
        data = read_optional_json(report)
        if data:
            methods = _towel_shift_methods(data) if key == "towel_shift" else data.get("summary_by_method") or {}
            if key == "towel_shift" and not methods:
                continue
            paired = data.get("paired_mcnemar_sira_vs") or data.get("paired_mcnemar_craft_vs") or {}
            out[key] = {
                "label": label,
                "evidence_source": data.get("evidence_source") or "simulator",
                "summary_by_method": scrub_private_paths(methods),
                "paired_mcnemar_sira_vs": scrub_private_paths(paired),
                "paired_mcnemar_craft_vs": scrub_private_paths(paired),
                "report_available": report.with_suffix(".html").is_file(),
            }
    return out


def resolve_archive_html_report(workspace_dir: Path, key: str) -> bytes | None:
    root = receipts_root(workspace_dir)
    spec = benchmark_archive_specs(root).get(key)
    if not spec:
        return None
    report = (root / spec[1]).with_suffix(".html")
    return report.read_bytes() if report.is_file() else None


def _load_test_runs_ledger(root: Path) -> list[dict[str, Any]]:
    ledger_file = root / "test-runs.jsonl"
    if not ledger_file.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in ledger_file.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, dict):
                rows.append(obj)
    except (OSError, ValueError):
        return []
    rows.sort(key=lambda r: (str(r.get("recorded_utc") or ""), str(r.get("run_id") or "")), reverse=True)
    return rows


def load_benchmarks_overview(app: Any) -> dict[str, Any]:
    """Return 3-Plane Leaderboard progress, unified test-runs ledger, M1 archives, and replayable bundles."""
    root = receipts_root(app.workspace_dir)
    progress = read_optional_json(root / "leaderboard-progress.json") or {}
    test_runs = _load_test_runs_ledger(root)

    receipt_bundles: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for axis in progress.get("axes") or []:
        if not isinstance(axis, Mapping):
            continue
        if str(axis.get("scope") or "").strip().lower() == "unrun":
            continue
        rel = str(axis.get("receipt_path") or "").strip()
        rel_sub = rel[len("benchmarks/receipts/") :] if rel.startswith("benchmarks/receipts/") else rel
        if not rel_sub or rel_sub in seen_paths:
            continue
        cand = (root / rel_sub).resolve()
        try:
            cand.relative_to(root.resolve())
        except ValueError:
            continue
        if cand.exists():
            seen_paths.add(rel_sub)
            receipt_bundles.append(
                {
                    "id": f"receipt:{rel_sub}",
                    "kind": "leaderboard_receipt",
                    "group": axis.get("group"),
                    "label": f"{axis.get('label_top')} · {axis.get('label_sub')} ({axis.get('sira_version')})",
                    "version": axis.get("sira_version"),
                    "scope": axis.get("scope"),
                    "scope_label": axis.get("scope_label"),
                    "sira_value": axis.get("sira_value"),
                    "leader_value": axis.get("leader_value"),
                    "leader_name": axis.get("leader_name"),
                    "evidence_source": "simulator",
                    "official_submission": False,
                    "path": rel_sub,
                }
            )

    for run in test_runs:
        rel = str(run.get("receipt_path") or "").strip()
        rel_sub = rel[len("benchmarks/receipts/") :] if rel.startswith("benchmarks/receipts/") else rel
        if not rel_sub or rel_sub in seen_paths:
            continue
        cand = (root / rel_sub).resolve()
        try:
            cand.relative_to(root.resolve())
        except ValueError:
            continue
        if cand.exists():
            seen_paths.add(rel_sub)
            receipt_bundles.append(
                {
                    "id": f"receipt:{rel_sub}",
                    "kind": "leaderboard_receipt",
                    "group": run.get("suite"),
                    "label": f"{run.get('suite')} · {run.get('track')} ({run.get('sira_version')})",
                    "version": run.get("sira_version"),
                    "scope": run.get("scope"),
                    "scope_label": str(run.get("scope") or "").replace("_", " ").title(),
                    "sira_value": run.get("score"),
                    "evidence_source": str(run.get("evidence_source") or "simulator"),
                    "official_submission": False,
                    "path": rel_sub,
                }
            )

    for ep in app.episodes.list_episodes(limit=15):
        receipt_bundles.append(
            {
                "id": f"episode:{ep['episode_id']}",
                "kind": "workspace_episode",
                "group": "Live Workspace",
                "label": f"Episode · {ep['episode_id']}",
                "version": "sira-ui-v2",
                "scope": "workspace_episode",
                "scope_label": "Recorded Online Episode",
                "evidence_source": ep.get("evidence_source") or app.driver.evidence_source,
                "official_submission": False,
                "path": ep["episode_id"],
                "turns_executed": ep.get("turns_executed", 0),
                "status": ep.get("status"),
                "instruction": ep.get("instruction"),
            }
        )

    radar_views = build_multi_radar_views(root, progress) if progress else {"overall_radar": {"axes": []}, "board_radars": []}

    return scrub_private_paths(
        {
            "schema": "sira.benchmarks_overview.v2",
            "leaderboard_progress": progress,
            "radar_views": radar_views,
            "test_runs": test_runs,
            "m1_archive": load_m1_archive_summary(app.workspace_dir),
            "replay_bundles": receipt_bundles,
        }
    )


def load_receipt_replay(app: Any, target: str) -> dict[str, Any] | None:
    """Load an offline turn-by-turn episode bundle OR a frozen leaderboard summary + jsonl slice."""
    cleaned = (target or "").strip()
    if not cleaned:
        return None

    if cleaned.startswith("episode:"):
        ep_id = cleaned[len("episode:") :].strip("/")
        if not ep_id or ".." in Path(ep_id).parts:
            return None
        ep_dir = (app.workspace_dir / "episodes" / ep_id).resolve()
        try:
            ep_dir.relative_to((app.workspace_dir / "episodes").resolve())
        except ValueError:
            return None
        if not ep_dir.is_dir():
            return None
        return scrub_private_paths(_read_episode_directory_bundle(ep_dir, ep_id))

    rel = cleaned[len("receipt:") :] if cleaned.startswith("receipt:") else cleaned
    rel = rel.removeprefix("benchmarks/receipts/").lstrip("/")
    if not rel or ".." in Path(rel).parts:
        return None
    root = receipts_root(app.workspace_dir).resolve()
    cand = (root / rel).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        return None
    if not cand.exists():
        return None

    if cand.is_dir():
        return scrub_private_paths(_read_episode_directory_bundle(cand, rel))

    summary = read_optional_json(cand) or {}
    episodes_rows: list[dict[str, Any]] = []
    for inline_key in ("episodes", "cases", "results", "trials"):
        inline_val = summary.get(inline_key)
        if isinstance(inline_val, list) and inline_val and isinstance(inline_val[0], dict):
            episodes_rows = [dict(r) for r in inline_val[:64] if isinstance(r, dict)]
            break
    if not episodes_rows and isinstance(summary.get("per_task"), Mapping):
        for t_key, t_val in list(summary["per_task"].items())[:64]:
            if isinstance(t_val, Mapping):
                passed_flag = bool(
                    t_val.get("passed")
                    or t_val.get("official_success")
                    or (isinstance(t_val.get("passed_final"), int) and t_val.get("passed_final", 0) > 0)
                    or (isinstance(t_val.get("official_successes"), int) and t_val.get("official_successes", 0) > 0)
                )
                episodes_rows.append({"task_id": str(t_key), "passed": passed_flag, **dict(t_val)})
    # Check companion `*_episodes.jsonl` if present
    stem = cand.name.replace("_summary.json", "_episodes.jsonl")
    jsonl_cand = cand.parent / stem
    if not episodes_rows and jsonl_cand.is_file() and jsonl_cand != cand:
        try:
            for line in jsonl_cand.read_text(encoding="utf-8", errors="replace").splitlines()[:48]:
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        episodes_rows.append(obj)
        except (OSError, ValueError):
            pass

    md_notes = ""
    md_cand = cand.with_suffix(".md")
    if md_cand.is_file():
        try:
            md_notes = md_cand.read_text(encoding="utf-8", errors="replace")[:12000]
        except OSError:
            pass

    return scrub_private_paths(
        {
            "kind": "leaderboard_receipt",
            "path": rel,
            "evidence_source": summary.get("evidence_source") or "simulator",
            "official_submission": False,
            "privileged": False,
            "hardware_approval": False,
            "summary": summary,
            "episodes": episodes_rows,
            "notes_markdown": md_notes,
        }
    )


def _read_episode_directory_bundle(ep_dir: Path, bundle_id: str) -> dict[str, Any]:
    summary = (
        read_optional_json(ep_dir / "episode_summary.json")
        or read_optional_json(ep_dir / "summary.json")
        or {}
    )
    blackboard = read_optional_json(ep_dir / "blackboard.json") or {}
    journal = read_sqlite_journal_file(ep_dir / "intents.sqlite3", f"{bundle_id}/intents.sqlite3", limit=80)
    turns: list[dict[str, Any]] = []
    turns_root = ep_dir / "turns"
    if turns_root.is_dir():
        for td in sorted(p for p in turns_root.iterdir() if p.is_dir())[:64]:
            t_meta = read_optional_json(td / "turn_receipt.json") or read_optional_json(td / "meta.json") or {}
            code = ""
            for cf in ("policy.py", "draft.py", "response.txt"):
                if (td / cf).is_file():
                    code = (td / cf).read_text(encoding="utf-8", errors="replace")[:16000]
                    break
            cams = [
                p.name
                for p in sorted(td.iterdir())
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".svg")
            ]
            turns.append(
                {
                    "turn_dir": td.name,
                    "meta": t_meta,
                    "code": code,
                    "is_draft": True,
                    "hardware_approval": False,
                    "cameras": cams,
                }
            )
    return {
        "kind": "episode_bundle",
        "bundle_id": bundle_id,
        "evidence_source": summary.get("evidence_source") or "simulator",
        "official_submission": False,
        "hardware_approval": False,
        "summary": summary,
        "blackboard": blackboard,
        "turns": turns,
        "journal_entries": journal,
    }


def compare_archived_policy(app: Any, params: Mapping[str, list[str]]) -> dict[str, Any]:
    suite_key = (params.get("suite") or [""])[0]
    task_key = (params.get("task") or [""])[0]
    left_m = (params.get("left") or ["craft_full"])[0]
    right_m = (params.get("right") or ["rax_protocol"])[0]
    return scrub_private_paths(
        load_archived_policy_comparison(
            app.workspace_dir,
            suite_key=suite_key,
            task_key=task_key,
            left_method=left_m,
            right_method=right_m,
        )
    )
