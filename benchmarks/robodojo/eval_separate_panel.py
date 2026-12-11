"""Multi-task, multi-seed evaluation harness for Separate-track SIRA on RoboDojo.

Strictly preserves benchmark isolation (`AGENTS.md` + Official RoboDojo Agent Track Rules):
- Task IDs, seeds, official dimension taxonomy, and native scoring live strictly in this
  benchmark harness — NEVER in `src/sira/` or the Separate agent prompt.
- The Separate agent (`sira_agent_runner.run_separate_episode`) never receives `task_id`,
  `seed`, `reset_task`, `verify_task`, or simulator ground truth.
- Local evaluation summaries explicitly record environment metadata, sample counts, variance,
  and task coverage, and are strictly distinguished from official leaderboard rankings.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from benchmarks.robodojo.sira_agent_runner import (
    SeparateAgentConfig,
    run_separate_episode,
)
from sira.mcp_protocol import McpClient
from sira.sandbox import extract_mcp_payload

# Official RoboDojo Agent Track non-Open dimensions (`Avg. w/o Open`, 34 tasks / 46 task-variant rows)
OFFICIAL_TASK_DIMENSIONS: dict[str, str] = {
    # GeneralizationStd (12)
    "stack_bowls": "GeneralizationStd",
    "push_T": "GeneralizationStd",
    "pack_objects_into_box": "GeneralizationStd",
    "fold_clothes": "GeneralizationStd",
    "hang_mugs": "GeneralizationStd",
    "sweep_blocks": "GeneralizationStd",
    "pour_liquid_into_cup": "GeneralizationStd",
    "make_toast": "GeneralizationStd",
    "arrange_largest_number": "GeneralizationStd",
    "sort_nesting_dolls_by_size": "GeneralizationStd",
    "store_laptop_and_headphones": "GeneralizationStd",
    "stack_blocks": "GeneralizationStd",
    # GeneralizationRand (12)
    "stack_bowls_random": "GeneralizationRand",
    "push_T_random": "GeneralizationRand",
    "pack_objects_into_box_random": "GeneralizationRand",
    "fold_clothes_random": "GeneralizationRand",
    "hang_mugs_random": "GeneralizationRand",
    "sweep_blocks_random": "GeneralizationRand",
    "pour_liquid_into_cup_random": "GeneralizationRand",
    "make_toast_random": "GeneralizationRand",
    "arrange_largest_number_random": "GeneralizationRand",
    "sort_nesting_dolls_by_size_random": "GeneralizationRand",
    "store_laptop_and_headphones_random": "GeneralizationRand",
    "stack_blocks_random": "GeneralizationRand",
    # Precision (8)
    "fasten_screws": "Precision",
    "insert_tubes": "Precision",
    "plug_in_charger": "Precision",
    "pour_balls_into_vase": "Precision",
    "play_Xylophone": "Precision",
    "deposit_coin": "Precision",
    "insert_key": "Precision",
    "build_tower": "Precision",
    # Long-Horizon (8)
    "put_bottles_into_dustbin": "Long-Horizon",
    "play_tic_tac_toe": "Long-Horizon",
    "classify_objects": "Long-Horizon",
    "fill_pen_holder": "Long-Horizon",
    "fill_egg_holder": "Long-Horizon",
    "organize_table": "Long-Horizon",
    "play_stacking_toy": "Long-Horizon",
    "make_kong": "Long-Horizon",
    # Memory (6)
    "cover_blocks": "Memory",
    "match_and_pick_from_conveyor": "Memory",
    "swap_T": "Memory",
    "press_by_number": "Memory",
    "imitate_sorting_sequence": "Memory",
    "swap_blocks": "Memory",
}


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / len(vals)
    return round(m, 2), round(math.sqrt(var), 2)


def compute_native_panel_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-episode native RoboDojo records into per-task and official dimension summaries."""
    by_task: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        by_task.setdefault(str(rec["task_id"]), []).append(rec)

    per_task: dict[str, dict[str, Any]] = {}
    dim_buckets: dict[str, list[tuple[float, float]]] = {}
    for tid, rows in sorted(by_task.items()):
        scores = [float(r.get("native_score_100") or 0.0) for r in rows]
        srs = [100.0 if bool(r.get("native_success")) else 0.0 for r in rows]
        sc_mean, sc_std = _mean_std(scores)
        sr_mean, sr_std = _mean_std(srs)
        dim = OFFICIAL_TASK_DIMENSIONS.get(tid, "Other")
        per_task[tid] = {
            "dimension": dim,
            "n_episodes": len(rows),
            "seeds": [int(r["seed"]) for r in rows],
            "mean_score_100": sc_mean,
            "std_score_100": sc_std,
            "mean_sr_pct": sr_mean,
            "std_sr_pct": sr_std,
            "scores_100": scores,
        }
        if dim != "Other":
            dim_buckets.setdefault(dim, []).append((sc_mean, sr_mean))

    dim_summary: dict[str, dict[str, Any]] = {}
    for dim, pairs in sorted(dim_buckets.items()):
        dim_summary[dim] = {
            "evaluated_tasks": len(pairs),
            "mean_score_100": round(sum(p[0] for p in pairs) / len(pairs), 2),
            "mean_sr_pct": round(sum(p[1] for p in pairs) / len(pairs), 2),
        }

    # Official 4-dimension `Avg. (w/o Open)` merges GeneralizationStd + GeneralizationRand -> Generalization
    top_dims: dict[str, tuple[float, float]] = {}
    gen_parts = [dim_summary[d] for d in ("GeneralizationStd", "GeneralizationRand") if d in dim_summary]
    if gen_parts:
        top_dims["Generalization"] = (
            round(sum(p["mean_score_100"] for p in gen_parts) / len(gen_parts), 2),
            round(sum(p["mean_sr_pct"] for p in gen_parts) / len(gen_parts), 2),
        )
    for d in ("Precision", "Long-Horizon", "Memory"):
        if d in dim_summary:
            top_dims[d] = (dim_summary[d]["mean_score_100"], dim_summary[d]["mean_sr_pct"])

    all_scores = [float(r.get("native_score_100") or 0.0) for r in records]
    all_srs = [100.0 if bool(r.get("native_success")) else 0.0 for r in records]
    ep_sc_mean, ep_sc_std = _mean_std(all_scores)
    ep_sr_mean, ep_sr_std = _mean_std(all_srs)

    avg_wo_open_score = (
        round(sum(v[0] for v in top_dims.values()) / len(top_dims), 2) if top_dims else 0.0
    )
    avg_wo_open_sr = (
        round(sum(v[1] for v in top_dims.values()) / len(top_dims), 2) if top_dims else 0.0
    )
    eval_official_tasks = sum(1 for tid in per_task if tid in OFFICIAL_TASK_DIMENSIONS)
    return {
        "scope": "local_evaluation_not_official_leaderboard",
        "total_episodes": len(records),
        "evaluated_official_task_variants": eval_official_tasks,
        "official_non_open_total_variants": len(OFFICIAL_TASK_DIMENSIONS),
        "episode_mean_score_100": ep_sc_mean,
        "episode_std_score_100": ep_sc_std,
        "episode_mean_sr_pct": ep_sr_mean,
        "episode_std_sr_pct": ep_sr_std,
        "populated_dimensions": {
            k: {"mean_score_100": v[0], "mean_sr_pct": v[1]} for k, v in top_dims.items()
        },
        "sub_dimensions": dim_summary,
        "populated_avg_wo_open_score_100": avg_wo_open_score,
        "populated_avg_wo_open_sr_pct": avg_wo_open_sr,
        "per_task": per_task,
    }


def _portable_path_str(path: Path) -> str:
    """Return a portable path string (`~/...` for paths inside user home) with zero hard-coded machine paths."""
    resolved = Path(path).expanduser().resolve()
    home = Path.home().resolve()
    try:
        rel = resolved.relative_to(home)
        return f"~/{rel.as_posix()}"
    except ValueError:
        return resolved.as_posix()


def run_panel(
    *,
    client: McpClient,
    cases: Sequence[tuple[str, int]],
    output_dir: Path,
    config: SeparateAgentConfig,
    environment_meta: Mapping[str, Any] | None = None,
    llm_fn: Callable[[str, tuple[Path, ...]], dict[str, Any]] | None = None,
    resume: bool = False,
    infra_retries: int = 1,
) -> dict[str, Any]:
    """Run a sequence of `(task_id, seed)` episodes over an MCP server with native verification."""
    from benchmarks.robodojo.sira_agent_runner import _is_fatal_infra_text

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    def _write_report() -> dict[str, Any]:
        agg = compute_native_panel_metrics(records)
        rep = {
            "track": "RoboDojo-Agent (Separate, frozen task-agnostic)",
            "agent_version": config.version_tag,
            "provider": config.provider,
            "model": config.model,
            "reasoning_effort": config.reasoning_effort,
            "environment": dict(environment_meta or {}),
            "aggregate": agg,
            "episodes": records,
        }
        (output_dir / "panel_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    for idx, (task_id, seed) in enumerate(cases, start=1):
        case_dir = output_dir / f"{idx:02d}_{task_id}_s{seed}"
        case_dir.mkdir(parents=True, exist_ok=True)
        verdict_file = case_dir / "native_verdict.json"
        if resume and verdict_file.is_file():
            prev = json.loads(verdict_file.read_text(encoding="utf-8"))
            if prev.get("native_status") not in ("episode_error", "infra_error"):
                records.append(prev)
                print(
                    f"[panel {idx}/{len(cases)}] RESUMED {task_id} s={seed} -> "
                    f"score={prev.get('native_score_100')}/100 pass={prev.get('native_success')}",
                    flush=True,
                )
                _write_report()
                continue

        max_attempts = 1 + max(0, int(infra_retries))
        rec: dict[str, Any] | None = None
        for attempt in range(1, max_attempts + 1):
            t_ep0 = time.monotonic()
            attempt_dir = case_dir if attempt == 1 else (case_dir / f"retry_{attempt - 1}")
            attempt_dir.mkdir(parents=True, exist_ok=True)
            try:
                _, reset_resp, _ = client.rpc(
                    "tools/call",
                    {"name": "reset_task", "arguments": {"task_id": str(task_id), "seed": int(seed)}},
                )
                reset_pl = extract_mcp_payload(reset_resp)
                if reset_pl.get("status") != "ok":
                    raise RuntimeError(f"reset_task({task_id}, {seed}) failed: {reset_pl}")

                ep_summary = run_separate_episode(
                    client=client,
                    out_dir=attempt_dir,
                    config=config,
                    llm_fn=llm_fn,
                )

                if ep_summary.get("stop_reason") == "infra_error" or ep_summary.get("infra_error"):
                    infra_detail = str(ep_summary.get("infra_error") or "remote_infra_disconnect")[:900]
                    rec = {
                        "index": idx,
                        "task_id": str(task_id),
                        "seed": int(seed),
                        "episode_id": str(reset_pl.get("episode_id") or ep_summary.get("episode_id") or ""),
                        "native_passed": False,
                        "native_success": False,
                        "native_score_100": 0.0,
                        "native_status": "infra_error",
                        "active_skill_ticks": None,
                        "stationary_ticks": None,
                        "detail": f"infra_error: {infra_detail}",
                        "turns_executed": ep_summary.get("turns_executed", 0),
                        "total_tool_calls": ep_summary.get("total_tool_calls", ep_summary.get("tool_calls", 0)),
                        "contact_aborts": ep_summary.get("contact_aborts", 0),
                        "slip_aborts": ep_summary.get("slip_aborts", 0),
                        "wall_seconds": ep_summary.get("wall_seconds", round(time.monotonic() - t_ep0, 3)),
                        "case_dir": _portable_path_str(attempt_dir),
                    }
                    if attempt < max_attempts:
                        print(
                            f"[panel {idx}/{len(cases)}] INFRA DISCONNECT on {task_id} s={seed} "
                            f"(attempt {attempt}/{max_attempts}) -> reconnecting fresh episode | {infra_detail[:180]}",
                            flush=True,
                        )
                        continue
                    break

                _, ver_resp, _ = client.rpc(
                    "tools/call",
                    {"name": "verify_task", "arguments": {"task_id": str(task_id)}},
                )
                ver_pl = extract_mcp_payload(ver_resp)
                metrics = dict(ver_pl.get("metrics") or {})
                raw_score = metrics.get("native_score_100")
                native_score = float(raw_score) if raw_score is not None else (100.0 if ver_pl.get("passed") else 0.0)
                rec = {
                    "index": idx,
                    "task_id": str(task_id),
                    "seed": int(seed),
                    "episode_id": str(reset_pl.get("episode_id") or ep_summary.get("episode_id") or ""),
                    "native_passed": bool(ver_pl.get("passed")),
                    "native_success": bool(metrics.get("native_success") is True or ver_pl.get("passed")),
                    "native_score_100": round(native_score, 2),
                    "native_status": str(metrics.get("native_status") or ver_pl.get("status") or ""),
                    "active_skill_ticks": metrics.get("active_skill_ticks"),
                    "stationary_ticks": metrics.get("stationary_ticks"),
                    "detail": str(ver_pl.get("detail") or ""),
                    "turns_executed": ep_summary.get("turns_executed"),
                    "total_tool_calls": ep_summary.get("total_tool_calls", ep_summary.get("tool_calls")),
                    "contact_aborts": ep_summary.get("contact_aborts", 0),
                    "slip_aborts": ep_summary.get("slip_aborts", 0),
                    "wall_seconds": ep_summary.get("wall_seconds"),
                    "case_dir": _portable_path_str(attempt_dir),
                }
                break
            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {exc}"
                is_infra = _is_fatal_infra_text(err_txt)
                rec = {
                    "index": idx,
                    "task_id": str(task_id),
                    "seed": int(seed),
                    "episode_id": "",
                    "native_passed": False,
                    "native_success": False,
                    "native_score_100": 0.0,
                    "native_status": "infra_error" if is_infra else "episode_error",
                    "active_skill_ticks": None,
                    "stationary_ticks": None,
                    "detail": err_txt[:1000],
                    "turns_executed": 0,
                    "total_tool_calls": 0,
                    "contact_aborts": 0,
                    "slip_aborts": 0,
                    "wall_seconds": round(time.monotonic() - t_ep0, 3),
                    "case_dir": _portable_path_str(attempt_dir),
                }
                if is_infra and attempt < max_attempts:
                    print(
                        f"[panel {idx}/{len(cases)}] INFRA EXCEPTION on {task_id} s={seed} "
                        f"(attempt {attempt}/{max_attempts}) -> reconnecting fresh episode | {err_txt[:180]}",
                        flush=True,
                    )
                    continue
                break
        assert rec is not None
        records.append(rec)
        verdict_file.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        _write_report()
        print(
            f"[panel {idx}/{len(cases)}] {task_id} s={seed} -> score={rec['native_score_100']}/100 "
            f"pass={rec['native_success']} turns={rec['turns_executed']} wall={rec['wall_seconds']}s | {rec['detail']}",
            flush=True,
        )

    return _write_report()


def _parse_cases(spec_items: Sequence[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for item in spec_items:
        task, sep, seeds_s = item.partition(":")
        if not sep or not task.strip():
            raise ValueError(f"Expected 'task_id:seed1,seed2', got {item!r}")
        for tok in seeds_s.split(","):
            tok = tok.strip()
            if tok:
                out.append((task.strip(), int(tok)))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp-url", default="", help="HTTP MCP endpoint (e.g. http://127.0.0.1:18890/mcp)")
    parser.add_argument("--colab-session", default="", help="Optional Colab GPU session name to run Isaac Sim 5.1 remotely")
    parser.add_argument("--colab-auth", default="adc", help="Colab CLI auth strategy (default: adc)")
    parser.add_argument("--robodojo-root", type=Path, default=None, help="Local RoboDojo config/URDF dir when using --colab-session")
    parser.add_argument("--sam3-url", default="", help="Optional read-only SAM3 HTTP server base URL (or SIRA_SAM3_URL env)")
    parser.add_argument(
        "--fast-stereo-url",
        default="",
        help="Optional read-only C-Fast-FoundationStereo HTTP server base URL (or SIRA_FAST_STEREO_URL env)",
    )
    parser.add_argument("--clip-dir", type=Path, default=None, help="Optional local CLIP model directory")
    parser.add_argument("--dinov2-dir", type=Path, default=None, help="Optional local DINOv2 model directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for panel traces and panel_report.json")
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="Evaluation case spec 'task_id:seed1,seed2' (repeatable)",
    )
    parser.add_argument("--provider", default="codex_cli")
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--llm-timeout-s", type=float, default=180.0)
    parser.add_argument("--env-label", default="", help="Execution environment label (e.g. 'Colab T4 High-RAM IsaacSim 5.1')")
    parser.add_argument("--resume", action="store_true", help="Skip cases that already have a non-error native_verdict.json")
    parser.add_argument("--infra-retries", type=int, default=1, help="Fresh-episode auto-reconnect retries on fatal remote infra_error")
    args = parser.parse_args(argv)

    cases = _parse_cases(args.case)
    cfg = SeparateAgentConfig(
        provider=args.provider,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_turns=args.max_turns,
        llm_timeout_s=args.llm_timeout_s,
    )
    host_driver = None
    if args.colab_session:
        if args.robodojo_root is None:
            raise ValueError("--robodojo-root is required when using --colab-session")
        from benchmarks.robodojo.colab_rpc_bridge import make_colab_episode_factory
        from benchmarks.robodojo.mcp_embodiment import (
            BimanualKinematicsPlanner,
            CalibratedVisionOwner,
            RoboDojoBimanualMcpHost,
        )

        sam3_url = str(args.sam3_url or os.environ.get("SIRA_SAM3_URL") or "").strip() or None
        fast_stereo_url = str(args.fast_stereo_url or os.environ.get("SIRA_FAST_STEREO_URL") or "").strip() or None
        kin = BimanualKinematicsPlanner(args.robodojo_root)
        vis = CalibratedVisionOwner(
            args.robodojo_root,
            kin,
            sam3_url=sam3_url,
            fast_stereo_url=fast_stereo_url,
            clip_path=args.clip_dir if (args.clip_dir and args.clip_dir.exists()) else None,
            dinov2_path=args.dinov2_dir if (args.dinov2_dir and args.dinov2_dir.exists()) else None,
        )
        factory = make_colab_episode_factory(
            session_name=args.colab_session,
            output_root=args.output_dir / "sim_episodes",
            auth=args.colab_auth,
            policy_version=cfg.version_tag,
        )
        host_driver = RoboDojoBimanualMcpHost(
            robodojo_root=args.robodojo_root,
            episode_factory=factory,
            vision=vis,
            kinematics=kin,
            default_task_id=cases[0][0],
            default_seed=cases[0][1],
            published_panel_mode=False,
        )
        srv = host_driver.create_mcp_server()
        client = McpClient(transport="local", local_server=srv)
    elif args.mcp_url:
        client = McpClient(transport="http", url=args.mcp_url, timeout_s=900.0)
    else:
        raise ValueError("Specify either --mcp-url or --colab-session")

    try:
        report = run_panel(
            client=client,
            cases=cases,
            output_dir=args.output_dir,
            config=cfg,
            environment_meta={
                "label": args.env_label or (f"Colab:{args.colab_session}" if args.colab_session else args.mcp_url),
                "sam3_enabled": bool(args.sam3_url or os.environ.get("SIRA_SAM3_URL")),
                "fast_stereo_enabled": bool(args.fast_stereo_url or os.environ.get("SIRA_FAST_STEREO_URL")),
            },
            resume=bool(args.resume),
            infra_retries=int(args.infra_retries),
        )
    finally:
        if host_driver is not None:
            host_driver.close()
    print(json.dumps(report["aggregate"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
