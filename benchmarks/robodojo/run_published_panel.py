"""Prospective 0-LLM evaluation of a frozen TRAX MCP Python skill on a 20-layout RoboDojo published panel.

Executes a frozen `def run_policy(mcp, params):` skill across the 20 published scenarios
(`standard` 0..9 + `random` 0..9) under `published_panel_mode=True` (`reset_task` and `verify_task`
absent from `tools/list`), full `GovernedMcpProxy` + SQLite WAL intent-before-dispatch journaling,
zero online LLM/VLM calls (`model_calls == 0`), and `full_skill_report` receipt verification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any, Sequence

from sira.attribution import classify_mcp_execution
from sira.mcp_protocol import McpClient, MCP_PROTOCOL_VERSION
from sira.sandbox import (
    GovernedMcpProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)
from sira.self_audit import profile_mcp_trace

from .full_skill_report import report as full_skill_report
from .mcp_embodiment import (
    BimanualKinematicsPlanner,
    CalibratedVisionOwner,
    RoboDojoBimanualMcpHost,
    make_subprocess_episode_factory,
)


def _eval_case_worker(job: dict[str, Any]) -> dict[str, Any]:
    runtime_env_path = Path(job["runtime_env"])
    panel_path = Path(job["panel_manifest"])
    skill_path = Path(job["skill_py"])
    case_index = int(job["case_index"])
    case_out_dir = Path(job["case_out_dir"])
    base_port = int(job["base_port"])

    from hybrid_rollout.robodojo.evaluation import case_identity, read_panel

    case_out_dir.mkdir(parents=True, exist_ok=True)
    panel = read_panel(panel_path)
    case = panel["cases"][case_index]
    identity = case_identity(panel, case)

    source = skill_path.read_text(encoding="utf-8")
    skill_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    existing_report = case_out_dir / "case_report.json"
    if existing_report.is_file():
        try:
            cached = json.loads(existing_report.read_text(encoding="utf-8"))
            if (
                cached.get("skill_sha256") == skill_sha256
                and isinstance(cached.get("audit"), dict)
                and cached["audit"].get("eligible_for_matched_panel") is True
            ):
                return cached
        except Exception:
            pass
    variant = str(case.get("variant") or case.get("split") or "standard")
    case_tag = f"{case_index:02d}_{variant}_{int(case['layout_id']):02d}"

    case_file = case_out_dir / "selected_case.json"
    case_file.write_text(
        json.dumps({"case": case, "identity": identity}, indent=2) + "\n",
        encoding="utf-8",
    )

    rt = json.loads(runtime_env_path.read_text(encoding="utf-8"))
    dojo_root = Path(rt["dojo"])
    dino_dir = Path(rt["dino_dir"])
    clip_dir = Path(rt.get("clip_dir") or (Path(rt["root"]) / "models" / "clip-vit-base-patch32"))
    dinov2_dir = Path(rt.get("dinov2_dir") or (Path(rt["root"]) / "models" / "dinov2-small"))

    kin = BimanualKinematicsPlanner(dojo_root)
    vis = CalibratedVisionOwner(
        dojo_root,
        kin,
        detector_path=dino_dir,
        clip_path=clip_dir if clip_dir.exists() else None,
        dinov2_path=dinov2_dir if dinov2_dir.exists() else None,
    )
    runtime_task = str(identity["runtime_task"])
    eval_seed = int(identity["eval_seed"])
    reset_seed = int(case["reset_seed"])

    factory = make_subprocess_episode_factory(
        runtime_env_json=runtime_env_path,
        output_root=case_out_dir / "native_ep",
        base_port=base_port,
        eval_manifest=panel_path,
        case_file=case_file,
        eval_seed=eval_seed,
        policy_version=f"trax-mcp-skill/{skill_sha256[:16]}",
    )
    host = RoboDojoBimanualMcpHost(
        robodojo_root=dojo_root,
        episode_factory=factory,
        vision=vis,
        kinematics=kin,
        default_task_id=runtime_task,
        default_seed=reset_seed,
        published_panel_mode=True,
    )

    ep_frames_dir: Path | None = None
    try:
        mcp_server = host.create_mcp_server()
        client = McpClient(transport="local", local_server=mcp_server)
        _, init_resp, _ = client.rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "trax-published-panel-runner", "version": "0.1.0"},
            },
        )
        _, tools_resp, _ = client.rpc("tools/list", {})
        tools = list((tools_resp.get("result") or {}).get("tools") or [])
        tool_names = [str(t["name"]) for t in tools]
        if "reset_task" in tool_names or "verify_task" in tool_names:
            raise RuntimeError(f"Published panel isolation violated: {tool_names}")

        ast_res = check_mcp_policy_ast(source, allowed_tools=tool_names, entry_fn="run_policy")
        if not ast_res["compliant"]:
            raise RuntimeError(f"Frozen skill failed AST preflight: {ast_res['violations']}")

        wire_path = case_out_dir / "mcp_wire.jsonl"

        def _on_wire(entry: dict[str, Any]) -> None:
            with wire_path.open("a", encoding="utf-8") as wf:
                wf.write(json.dumps(entry, ensure_ascii=False) + "\n")

        t0 = time.monotonic()
        proxy = GovernedMcpProxy(
            client,
            tools,
            journal_path=case_out_dir / "agent_journal.sqlite",
            run_tag=case_tag,
            max_calls=800,
            on_wire=_on_wire,
        )
        ret_val, runtime_err = execute_sandboxed_python(
            source,
            proxy,
            entry_fn="run_policy",
            params={"task_id": str(panel["task"]), "command_prefix": case_tag},
        )
        if "finish_episode" not in proxy.methods and "finish_episode" in tool_names:
            if proxy.pending_unknown and "query_command_status" in tool_names:
                proxy.query_command_status(command_id=f"{case_tag}-reconcile")
            proxy.finish_episode(command_id=f"{case_tag}-auto-finish", park_at_home=True)

        wall_s = round(time.monotonic() - t0, 3)
        attr = classify_mcp_execution(
            ast_check=ast_res,
            proxy=proxy,
            verify_result=None,
            runtime_error=runtime_err,
        )
        ep = host.active_episode
        if not ep.finished:
            ep.finish(park_at_home=True, reason="panel_runner_finalize")
        audit = full_skill_report(ep.controller_dir, ep.sim_dir)
        ep_frames_dir = ep.sim_dir / ep.episode_id
    finally:
        host.close()
    if ep_frames_dir is not None and ep_frames_dir.is_dir():
        import shutil

        shutil.rmtree(ep_frames_dir, ignore_errors=True)

    rec = {
        "case_index": case_index,
        "case_tag": case_tag,
        "split": variant,
        "layout_id": int(case["layout_id"]),
        "skill_sha256": skill_sha256,
        "online_llm_calls": 0,
        "wall_s": wall_s,
        "mcp_calls": len(proxy.methods),
        "attribution": attr,
        "profile": profile_mcp_trace(proxy.trace),
        "return_value": ret_val,
        "runtime_error": runtime_err,
        "audit": audit,
    }
    (case_out_dir / "case_report.json").write_text(
        json.dumps(rec, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return rec


def run_panel(
    *,
    runtime_env: Path,
    panel_manifest: Path,
    skill_py: Path,
    output_dir: Path,
    workers: int = 1,
    case_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(Path(panel_manifest).read_text(encoding="utf-8"))
    source = Path(skill_py).read_text(encoding="utf-8")
    skill_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()

    indices = list(case_indices) if case_indices is not None else list(range(len(panel["cases"])))
    jobs = []
    for slot, idx in enumerate(indices):
        c = panel["cases"][idx]
        c_var = str(c.get("variant") or c.get("split") or "standard")
        tag = f"{idx:02d}_{c_var}_{int(c['layout_id']):02d}"
        jobs.append(
            {
                "runtime_env": str(Path(runtime_env).resolve()),
                "panel_manifest": str(Path(panel_manifest).resolve()),
                "skill_py": str(Path(skill_py).resolve()),
                "case_index": int(idx),
                "case_out_dir": str((output_dir / "cases" / tag).resolve()),
                "base_port": 19200 + (slot * 10),
            }
        )

    t0 = time.monotonic()
    results_by_idx: dict[int, dict[str, Any]] = {}
    if int(workers) <= 1:
        for job in jobs:
            rec = _eval_case_worker(job)
            results_by_idx[rec["case_index"]] = rec
            aud = rec["audit"]
            print(
                f"[panel] {rec['case_index']+1:02d}/{len(panel['cases'])} {rec['case_tag']} -> "
                f"success={aud['native_success']} score={aud['native_score_100']} "
                f"active={aud['active_skill_ticks']} stat={aud['stationary_ticks']} "
                f"calls={rec['mcp_calls']} wall={rec['wall_s']}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            futs = {pool.submit(_eval_case_worker, job): job["case_index"] for job in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                results_by_idx[rec["case_index"]] = rec
                aud = rec["audit"]
                print(
                    f"[panel] {rec['case_index']+1:02d}/{len(panel['cases'])} {rec['case_tag']} -> "
                    f"success={aud['native_success']} score={aud['native_score_100']} "
                    f"active={aud['active_skill_ticks']} stat={aud['stationary_ticks']} "
                    f"calls={rec['mcp_calls']} wall={rec['wall_s']}s",
                    flush=True,
                )

    ordered = [results_by_idx[i] for i in sorted(results_by_idx)]
    n_cases = len(ordered)
    successes = sum(1 for r in ordered if r["audit"].get("native_success") is True)
    scores = [float(r["audit"].get("native_score_100") or 0.0) for r in ordered]
    eligible = all(bool(r["audit"].get("eligible_for_matched_panel")) for r in ordered)

    summary = {
        "evidence_source": "simulator",
        "split": "published_panel",
        "task": panel["task"],
        "panel_id": panel["panel_id"],
        "panel_sha256": panel["panel_sha256"],
        "skill_path": str(skill_py),
        "skill_sha256": skill_sha256,
        "online_llm_calls_total": 0,
        "cases_evaluated": n_cases,
        "all_eligible_for_matched_panel": eligible,
        "success_count": successes,
        "success_rate_pct": round(100.0 * successes / max(1, n_cases), 2),
        "mean_score_100": round(sum(scores) / max(1, n_cases), 2),
        "total_wall_s": round(time.monotonic() - t0, 3),
        "per_case": [
            {
                "case_index": r["case_index"],
                "case_tag": r["case_tag"],
                "split": r["split"],
                "layout_id": r["layout_id"],
                "eligible_for_matched_panel": r["audit"]["eligible_for_matched_panel"],
                "native_success": r["audit"]["native_success"],
                "native_score_100": r["audit"]["native_score_100"],
                "active_skill_ticks": r["audit"]["active_skill_ticks"],
                "stationary_ticks": r["audit"]["stationary_ticks"],
                "mcp_calls": r["mcp_calls"],
                "wall_s": r["wall_s"],
            }
            for r in ordered
        ],
    }
    (output_dir / "panel_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-env", type=Path, required=True)
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--skill-py", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cases", type=int, nargs="*", default=None)
    args = parser.parse_args(argv)
    summary = run_panel(
        runtime_env=args.runtime_env,
        panel_manifest=args.panel_manifest,
        skill_py=args.skill_py,
        output_dir=args.output_dir,
        workers=args.workers,
        case_indices=args.cases,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_case"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
