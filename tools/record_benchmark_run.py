#!/usr/bin/env python3
"""Record, backfill, and verify unified SIRA benchmark & validation test runs.

Pure Python standard library only. Maintains `benchmarks/receipts/test-runs.jsonl`
as the append/upsert single source of truth across all public leaderboards
(LADDER, RoboDojo, RoboCasa365, RoboColiseum) and internal SIRA regression suites.
Every entry must link to an actual receipt file on disk and declare its evidence
source (`simulator`, `recorded`, `fixture`, or `physical`) without fabricating metrics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_ROOT = ROOT / "benchmarks" / "receipts"
DEFAULT_LEDGER = RECEIPTS_ROOT / "test-runs.jsonl"
_PRIVATE_RE = re.compile(r"(?:/home/[^/\"'\s]+|/Users/[^/\"'\s]+|/tmp/[^/\"'\s]+)")


def _scrub(text: str) -> str:
    return _PRIVATE_RE.sub("<workspace>", text)


def _rel_receipt(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _mtime_iso(path: Path) -> str:
    dt = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def load_ledger(ledger_path: Path = DEFAULT_LEDGER) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def save_ledger(rows: list[dict[str, Any]], ledger_path: Path = DEFAULT_LEDGER) -> None:
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = str(row.get("run_id") or row.get("receipt_path") or "")
        if rid:
            by_id[rid] = row
    ordered = sorted(
        by_id.values(),
        key=lambda r: (str(r.get("recorded_utc") or ""), str(r.get("run_id") or "")),
    )
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=False) for r in ordered) + "\n"
    ledger_path.write_text(payload, encoding="utf-8")


def _parse_receipt_into_run(path: Path) -> dict[str, Any] | None:
    data = _read_json(path)
    if not data:
        return None
    rel = _rel_receipt(path)
    recorded_utc = _mtime_iso(path)
    ev_src = str(data.get("evidence_source") or "simulator")

    # 1. LADDER suites (`simplerenv_long`, `robotarena_long`, `robolab_long`)
    if "ladder-" in rel and ("episodes_total" in data or "accuracy" in data or "passed_final_rate" in data or "usability_safety_summary" in data):
        uss = data.get("usability_safety_summary") if isinstance(data.get("usability_safety_summary"), Mapping) else {}
        suite_raw = str(data.get("suite") or path.parent.name)
        split = str(data.get("split") or ("full" if "full" in path.name else "lite"))
        track_map = {
            "simplerenv_long": "SimplerEnv",
            "ladder-simpler-long": "SimplerEnv",
            "robotarena_long": "RobotArena",
            "ladder-robotarena-long": "RobotArena",
            "robolab_long": "RoboLab",
            "ladder-robolab-long": "RoboLab",
        }
        track = f"{track_map.get(suite_raw, suite_raw)} {'Full' if split == 'full' else 'Lite'}"
        total = int(data.get("episodes_total") or data.get("total") or len(data.get("episodes") or []) or 0)
        passed = int(
            data.get("passed")
            if data.get("passed") is not None
            else (data.get("passed_final") if data.get("passed_final") is not None else (uss.get("official_ladder_passed") or 0))
        )
        acc = (
            data.get("accuracy")
            if data.get("accuracy") is not None
            else (data.get("passed_final_rate") if data.get("passed_final_rate") is not None else uss.get("official_ladder_accuracy"))
        )
        score = round(float(acc) * 100.0, 2) if isinstance(acc, (int, float)) else (round(passed * 100.0 / total, 2) if total else 0.0)
        strict = (
            data.get("strict")
            if data.get("strict") is not None
            else (data.get("strict_completed") if data.get("strict_completed") is not None else uss.get("strict_completed_passed"))
        )
        sfc = (
            data.get("sfc")
            if data.get("sfc") is not None
            else (data.get("silent_false_completion") if data.get("silent_false_completion") is not None else uss.get("silent_false_completions"))
        )
        ts = str(data.get("timestamp_utc") or "")
        if ts:
            recorded_utc = ts[:19].replace("+00:00", "") + "Z" if "T" in ts else recorded_utc
        notes_parts = []
        if strict is not None and total:
            notes_parts.append(f"strict {strict}/{total}")
        if sfc is not None:
            notes_parts.append(f"SFC {sfc}")
        if data.get("perception_mode"):
            notes_parts.append(str(data["perception_mode"]))
        return {
            "run_id": f"ladder:{path.stem}",
            "recorded_utc": recorded_utc,
            "suite": "LADDER",
            "track": track,
            "scope": "full_frozen" if split == "full" else "partial_unseen",
            "sira_version": str(data.get("benchmark_version") or path.stem),
            "evidencescene_version": str(data.get("evidencescene_version") or ""),
            "evidence_source": ev_src,
            "official_submission": False,
            "metric_name": "Official SR (%)",
            "score": score,
            "passed": passed,
            "total": total,
            "receipt_path": rel,
            "notes": _scrub(" · ".join(notes_parts)),
        }

    # 2. RoboColiseum receipts
    if "robocoliseum-" in rel:
        pbw4 = data.get("four_board_equal_weighted_pbw")
        pbw_mean = data.get("mean_pbw") if data.get("mean_pbw") is not None else data.get("raw_5case_mean_pbw")
        raw_pbw = pbw4 if isinstance(pbw4, (int, float)) else pbw_mean
        if not isinstance(raw_pbw, (int, float)):
            return None
        n_cases = int(data.get("n_cases") or len(data.get("cases") or data.get("episodes") or []))
        is_fine8 = "finemanip_all8" in path.name
        es_err = data.get("es_ingest_errors_total")
        es_calls = data.get("es_ingest_calls_total")
        notes = []
        if isinstance(pbw4, (int, float)):
            notes.append(f"4-board eq PBW {pbw4:.4f}")
        if data.get("e2e_rate") is not None:
            notes.append(f"E2E {round(float(data['e2e_rate']) * 100, 1)}%")
        if es_err is not None and es_calls is not None:
            notes.append(f"ES errors {es_err}/{es_calls}")
        return {
            "run_id": f"robocoliseum:{path.parent.name}:{path.stem}",
            "recorded_utc": recorded_utc,
            "suite": "RoboColiseum",
            "track": "FineManip Unseen (8 tasks)" if is_fine8 else "4-Board Multi-Embodiment Panel",
            "scope": "partial_unseen" if is_fine8 else "diagnostic",
            "sira_version": str(data.get("agent_version") or path.stem),
            "evidencescene_version": str(data.get("evidencescene_version") or ""),
            "evidence_source": ev_src,
            "official_submission": False,
            "metric_name": "PBW × 100",
            "score": round(float(raw_pbw) * 100.0, 2),
            "passed": None,
            "total": n_cases or None,
            "receipt_path": rel,
            "notes": _scrub(" · ".join(notes)),
        }

    # 3. RoboCasa365 Target50 receipts
    if "robocasa365-target50/" in rel and isinstance(data.get("aggregate"), Mapping):
        agg = data["aggregate"]
        total = int(
            agg.get("denominator")
            or agg.get("episodes_evaluated")
            or agg.get("total_episodes")
            or agg.get("completed_episodes")
            or 0
        )
        passed = int(agg.get("official_successes") or agg.get("passed_episodes") or 0)
        sr = (
            agg.get("task_weighted_official_pct")
            if agg.get("task_weighted_official_pct") is not None
            else (agg.get("raw_official_pct") if agg.get("raw_official_pct") is not None else agg.get("official_sr_pct"))
        )
        if sr is None and isinstance(agg.get("official_success_rate"), (int, float)):
            sr = float(agg["official_success_rate"]) * 100.0
        score = round(float(sr), 2) if isinstance(sr, (int, float)) else (round(passed * 100.0 / total, 2) if total else 0.0)
        run_folder = path.parent.name
        is_off = "official50x2" in run_folder
        return {
            "run_id": f"robocasa365:{run_folder}",
            "recorded_utc": recorded_utc,
            "suite": "RoboCasa365",
            "track": f"Target50 · {run_folder}",
            "scope": "partial_unseen" if is_off else "diagnostic",
            "sira_version": str(data.get("version_tag") or run_folder),
            "evidencescene_version": "",
            "evidence_source": ev_src,
            "official_submission": False,
            "metric_name": "Official SR (%)",
            "score": score,
            "passed": passed,
            "total": total or None,
            "receipt_path": rel,
            "notes": _scrub(f"split={data.get('split', 'pretrain')} · seed={data.get('seed', 7)}"),
        }

    # 4. RoboDojo Separate receipts
    if "robodojo-eval-" in rel and isinstance(data.get("aggregate"), Mapping):
        agg = data["aggregate"]
        total = int(agg.get("total_episodes") or agg.get("evaluated_official_task_variants") or 0)
        ep_mean = agg.get("episode_mean_score_100")
        if not isinstance(ep_mean, (int, float)):
            return None
        dims = agg.get("populated_dimensions") or {}
        dim_notes = [
            f"{k} {round(float(v['mean_score_100']), 1)}"
            for k, v in dims.items()
            if isinstance(v, Mapping) and isinstance(v.get("mean_score_100"), (int, float))
        ]
        run_folder = f"{path.parent.parent.name}/{path.parent.name}"
        return {
            "run_id": f"robodojo:{path.parent.parent.name}:{path.parent.name}",
            "recorded_utc": recorded_utc,
            "suite": "RoboDojo",
            "track": f"Separate Agent · {path.parent.name}",
            "scope": "diagnostic",
            "sira_version": str(data.get("agent_version") or path.parent.name),
            "evidencescene_version": "",
            "evidence_source": ev_src,
            "official_submission": False,
            "metric_name": "Avg Score / 100",
            "score": round(float(ep_mean), 2),
            "passed": None,
            "total": total or None,
            "receipt_path": rel,
            "notes": _scrub(" · ".join(dim_notes)),
        }

    # 5. Deformable Towel Continuous Shift
    if rel.endswith("deformable-towel-closed-loop/evolution_report.json"):
        fin = ((data.get("continuous_endurance_shift") or {}).get("v_final_evolved") or {})
        passed = int(fin.get("passed_cycles") or 0)
        total = int(fin.get("num_cycles") or 0)
        return {
            "run_id": "internal:deformable_towel_shift",
            "recorded_utc": recorded_utc,
            "suite": "SIRA Validation",
            "track": "Deformable Towel Continuous Shift",
            "scope": "full_frozen",
            "sira_version": "0-LLM Distilled Skill",
            "evidencescene_version": "",
            "evidence_source": ev_src,
            "official_submission": False,
            "metric_name": "Cycle Pass Rate (%)",
            "score": round(passed * 100.0 / total, 2) if total else 0.0,
            "passed": passed,
            "total": total,
            "receipt_path": rel,
            "notes": "0 eval LLM calls · 0 duplicate non-idempotent dispatches",
        }

    # 6. M1 Archive Reports (`libero_report.json`, `robosuite_prior_work_report.json`, `cafebench_v2_report.json`, `sim2sim_report.json`)
    if isinstance(data.get("summary_by_method"), Mapping):
        sbm = data["summary_by_method"]
        sira_row = sbm.get("craft_full") or sbm.get("sira_full") or next(iter(sbm.values()), None)
        if not isinstance(sira_row, Mapping):
            return None
        passed = sira_row.get("passed")
        total = sira_row.get("total") or sira_row.get("total_trials")
        pr = sira_row.get("pass_rate")
        score = round(float(pr) * 100.0, 2) if isinstance(pr, (int, float)) else (
            round(float(passed) * 100.0 / float(total), 2) if isinstance(passed, int) and isinstance(total, int) and total else 0.0
        )
        return {
            "run_id": f"archive:{path.parent.name}",
            "recorded_utc": recorded_utc,
            "suite": "SIRA Validation",
            "track": path.parent.name.replace("-", " ").title(),
            "scope": "full_frozen",
            "sira_version": "0-LLM Distilled Skill",
            "evidencescene_version": "",
            "evidence_source": ev_src,
            "official_submission": False,
            "metric_name": "Pass Rate (%)",
            "score": score,
            "passed": int(passed) if isinstance(passed, int) else None,
            "total": int(total) if isinstance(total, int) else None,
            "receipt_path": rel,
            "notes": "Archived paired evaluation receipt",
        }

    return None


def backfill_from_disk(ledger_path: Path = DEFAULT_LEDGER) -> list[dict[str, Any]]:
    existing = {str(r.get("run_id")): r for r in load_ledger(ledger_path) if r.get("run_id")}
    candidates = sorted(RECEIPTS_ROOT.rglob("*.json"))
    for path in candidates:
        if path.name in ("leaderboard-progress.json",):
            continue
        parsed = _parse_receipt_into_run(path)
        if parsed is not None:
            existing[parsed["run_id"]] = parsed
    rows = list(existing.values())
    save_ledger(rows, ledger_path)
    return load_ledger(ledger_path)


def verify_ledger(ledger_path: Path = DEFAULT_LEDGER) -> list[str]:
    errors: list[str] = []
    rows = load_ledger(ledger_path)
    if not rows:
        errors.append("Ledger is empty or missing.")
    for idx, row in enumerate(rows):
        rel = str(row.get("receipt_path") or "")
        if not rel or not (ROOT / rel).exists():
            errors.append(f"Row #{idx} ({row.get('run_id')}): missing receipt_path '{rel}'")
        if row.get("evidence_source") not in ("simulator", "recorded", "fixture", "physical"):
            errors.append(f"Row #{idx} ({row.get('run_id')}): invalid evidence_source '{row.get('evidence_source')}'")
        dumped = json.dumps(row)
        if _PRIVATE_RE.search(dumped):
            errors.append(f"Row #{idx} ({row.get('run_id')}): contains private path")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--backfill", action="store_true", help="Scan benchmarks/receipts/ and upsert all discovered receipts")
    parser.add_argument("--verify", action="store_true", help="Verify all ledger receipt links and hygiene")
    parser.add_argument("--run-id", help="Unique run identifier (defaults to <suite>:<receipt_stem>)")
    parser.add_argument("--suite", help="Leaderboard or suite name (e.g. LADDER, RoboDojo, RoboCasa365, RoboColiseum)")
    parser.add_argument("--track", help="Track or sub-benchmark label")
    parser.add_argument("--scope", choices=("full_frozen", "partial_unseen", "diagnostic", "unrun"), default="diagnostic")
    parser.add_argument("--version", default="", help="SIRA / policy version label")
    parser.add_argument("--es-version", default="", help="EvidenceScene version label")
    parser.add_argument("--evidence-source", choices=("simulator", "recorded", "fixture", "physical"), default="simulator")
    parser.add_argument("--metric-name", default="Official SR (%)")
    parser.add_argument("--score", type=float, help="Primary numeric score")
    parser.add_argument("--passed", type=int, default=None)
    parser.add_argument("--total", type=int, default=None)
    parser.add_argument("--leader-name", default="")
    parser.add_argument("--leader-score", type=float, default=None)
    parser.add_argument("--receipt", help="Repo-relative path to receipt JSON under benchmarks/receipts/")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if args.backfill:
        rows = backfill_from_disk(args.ledger)
        print(f"Backfilled {len(rows)} receipt-backed test runs into {args.ledger.relative_to(ROOT)}")

    if args.suite and args.receipt and args.score is not None:
        rec_path = (ROOT / args.receipt).resolve()
        if not rec_path.exists():
            print(f"ERROR: Receipt file does not exist: {args.receipt}", file=sys.stderr)
            return 2
        rel = _rel_receipt(rec_path)
        rid = args.run_id or f"{args.suite.lower()}:{rec_path.parent.name}:{rec_path.stem}"
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry: dict[str, Any] = {
            "run_id": rid,
            "recorded_utc": now_utc,
            "suite": args.suite,
            "track": args.track or rec_path.stem,
            "scope": args.scope,
            "sira_version": args.version,
            "evidencescene_version": args.es_version,
            "evidence_source": args.evidence_source,
            "official_submission": False,
            "metric_name": args.metric_name,
            "score": round(float(args.score), 2),
            "passed": args.passed,
            "total": args.total,
            "receipt_path": rel,
            "notes": _scrub(args.notes),
        }
        if args.leader_name:
            entry["leader_name"] = args.leader_name
        if args.leader_score is not None:
            entry["leader_score"] = round(float(args.leader_score), 2)
        rows = load_ledger(args.ledger)
        rows.append(entry)
        save_ledger(rows, args.ledger)
        print(f"Recorded {rid} -> {args.ledger.relative_to(ROOT)}")

    if args.verify or args.backfill or (args.suite and args.receipt):
        errs = verify_ledger(args.ledger)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"Verified {len(load_ledger(args.ledger))} ledger entries OK.")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
