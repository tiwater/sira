"""Run unmodified `TraxAgentEngine` or a frozen compiled TRAX MCP skill against a RoboDojo MCP endpoint.

Contains ZERO task-specific logic, object tables, or simulator ground-truth queries:
  - `develop`: Connects `TraxAgentEngine` (`src/trax/agent_engine.py`) to an HTTP `/mcp` server,
    reads the task instruction dynamically from `get_robot_state()`, runs multi-round active
    exploration (`def run_probe(mcp):`), compiles & repairs `def run_policy(mcp, params):`,
    and commits all probes, policies, and verified skills into `ExecutableKnowledgeBase`.
  - `eval-skill`: Executes a frozen compiled `def run_policy(mcp, params):` skill against a
    single-episode MCP endpoint via `GovernedMCPProxy` + SQLite WAL intent journal with
    ZERO online LLM calls (`O(0)` inference).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

from trax.agent_engine import TraxAgentEngine
from trax.attribution import classify_mcp_execution
from trax.contracts import digest
from trax.mcp_protocol import MCPClient, MCP_PROTOCOL_VERSION
from trax.probing import analyze_policy_subroutines
from trax.sandbox import (
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
    extract_mcp_payload,
)
from trax.self_audit import profile_mcp_trace, summarize_physical_execution_events


def _discover(client: MCPClient) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _, init_resp, _ = client.rpc(
        "initialize",
        {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "trax-robodojo-runner", "version": "0.3.0"},
        },
    )
    if "error" in init_resp:
        raise RuntimeError(f"MCP initialize failed: {init_resp['error']}")
    _, tools_resp, _ = client.rpc("tools/list", {})
    if "error" in tools_resp:
        raise RuntimeError(f"MCP tools/list failed: {tools_resp['error']}")
    info = (init_resp.get("result") or {}).get("serverInfo") or {}
    tools = list((tools_resp.get("result") or {}).get("tools") or [])
    return info, tools


def _hydrate_resume_state(engine: TraxAgentEngine, workspace_dir: Path, tool_names: Sequence[str]) -> list[dict[str, Any]]:
    from trax.probing import analyze_policy_subroutines

    rec_dir = workspace_dir / "recordings"
    findings: list[dict[str, Any]] = []
    for p in sorted(rec_dir.glob("explore-*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d.get("finding"), dict):
            findings.append(d["finding"])

    llm_by_iter: dict[int, dict[str, Any]] = {}
    llm_calls: list[dict[str, Any]] = []
    llm_file = workspace_dir / "traces" / "llm_calls.jsonl"
    if llm_file.is_file():
        for line in llm_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            llm_calls.append(row)
            if row.get("iter_index") is not None:
                llm_by_iter[int(row["iter_index"])] = row

    exec_groups: dict[int, list[dict[str, Any]]] = {}
    for p in sorted(rec_dir.glob("trax-exec-it*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("iter_index") is not None:
            exec_groups.setdefault(int(d["iter_index"]), []).append(d)

    exec_by_iter: dict[int, dict[str, Any]] = {}
    for idx, group in exec_groups.items():
        if len(group) == 1:
            exec_by_iter[idx] = group[0]
        else:
            scores = [
                float(((((g.get("execution") or {}).get("verify_result") or {}).get("metrics") or {}).get("native_score_100")) or 0.0)
                for g in group
            ]
            worst = min(group, key=lambda g: float(((((g.get("execution") or {}).get("verify_result") or {}).get("metrics") or {}).get("native_score_100")) or 0.0))
            merged = dict(worst)
            m_ex = dict(worst.get("execution") or {})
            all_views: list[str] = []
            for g in group:
                for vp in ((g.get("execution") or {}).get("post_camera_views") or []):
                    if str(vp) not in all_views:
                        all_views.append(str(vp))
            if all_views:
                m_ex["post_camera_views"] = all_views
            m_ex["return_value"] = {
                "multiseed_runs": [
                    {
                        "verify": (g.get("execution") or {}).get("verify_result"),
                        "return_value": (g.get("execution") or {}).get("return_value"),
                        "limit_refusals": (g.get("execution") or {}).get("limit_refusals"),
                        "physical_events": summarize_physical_execution_events(((g.get("execution") or {}).get("mcp_trace") or []), max_events=8),
                    }
                    for g in group
                ]
            }
            v_cp = dict(m_ex.get("verify_result") or {})
            met_cp = dict(v_cp.get("metrics") or {})
            met_cp["native_score_100"] = round(sum(scores) / len(scores), 2)
            met_cp["per_seed_scores_100"] = scores
            v_cp["metrics"] = met_cp
            m_ex["verify_result"] = v_cp
            merged["execution"] = m_ex
            exec_by_iter[idx] = merged

    iters: list[dict[str, Any]] = []
    seed_policy_fallback = workspace_dir / "seed_policy.py"
    for idx in sorted(set(llm_by_iter) | set(exec_by_iter)):
        lrow = llm_by_iter.get(idx, {})
        erow = exec_by_iter.get(idx, {})
        src = str(lrow.get("extracted_source") or "")
        origin = str(lrow.get("origin") or "llm_repair")
        if not src and idx == 0 and seed_policy_fallback.is_file():
            src = seed_policy_fallback.read_text(encoding="utf-8")
            origin = "seed_policy"
        ast_res = check_mcp_policy_ast(src, allowed_tools=tool_names, entry_fn="run_policy") if src else {"compliant": False, "violations": ["empty"], "called_tools": []}
        attr = erow.get("attribution")
        fcodes = (attr["code"],) if isinstance(attr, dict) and attr.get("code") else ()
        sub = analyze_policy_subroutines(src, failure_codes=fcodes) if src else {}
        iters.append(
            {
                "iter_index": idx,
                "label": f"iter_{idx} ({origin})",
                "revision_baseline": None,
                "origin": origin,
                "policy_id": f"trax_iter_{idx}",
                "source": src,
                "source_sha256": digest(src),
                "unified_diff": "",
                "ast_check": ast_res,
                "subroutines": sub,
                "llm_meta": lrow,
                "execution": erow.get("execution"),
                "attribution": attr,
                "journal_entries": [],
                "after_run_count": idx,
                "created_utc": str(lrow.get("completed_utc") or ""),
            }
        )

    init_views = sorted((workspace_dir / "traces" / "views").glob("syn_0_*"))
    with engine._state_lock:
        engine._exploration_findings = list(findings)
        engine._llm_calls = list(llm_calls)
        engine._iterations = list(iters)
        # Set active_iter_idx to the highest-scoring physically executed AST-compliant iteration
        valid_exec = [
            it
            for it in iters
            if it.get("ast_check", {}).get("compliant")
            and it.get("execution")
            and (it.get("execution") or {}).get("host_runtime_status") != "ast_preflight_rejected"
        ]
        if valid_exec:
            best_it = max(
                valid_exec,
                key=lambda it: (
                    float(((((it.get("execution") or {}).get("verify_result") or {}).get("metrics") or {}).get("native_score_100")) or 0.0),
                    int(it["iter_index"]),
                ),
            )
            engine._active_iter_idx = int(best_it["iter_index"])
        else:
            engine._active_iter_idx = len(iters) - 1
        engine._initial_camera_views = list(init_views[:1])
    return findings


def run_develop(
    *,
    mcp_url: str,
    workspace_dir: Path,
    task_id: str,
    seed: int,
    explore_rounds: int,
    max_iters: int,
    model_profile: str | None,
    resume: bool = False,
    dev_seeds: Sequence[int] | None = None,
    seed_policy: Path | None = None,
) -> dict[str, Any]:
    workspace_dir = Path(workspace_dir)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in dev_seeds] if dev_seeds else [int(seed)]

    def _resolve() -> tuple[MCPClient, str]:
        return MCPClient(transport="http", url=mcp_url, timeout_s=600.0), mcp_url

    client, _ = _resolve()
    _, tools = _discover(client)
    tool_names = [str(t.get("name")) for t in tools]
    names = set(tool_names)
    if "reset_task" in names and not resume:
        client.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": task_id, "seed": int(seed_list[0])}})
    _, st_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
    st_payload = extract_mcp_payload(st_resp)
    instruction = str(st_payload.get("instruction") or "").strip()
    if not instruction:
        raise RuntimeError(f"Empty task instruction returned by {mcp_url}: {st_payload}")

    engine = TraxAgentEngine(workspace_dir, _resolve)
    if model_profile:
        engine._model_profile = engine._resolve_run_model(model_profile)
    engine._seed = int(seed_list[0])
    engine.reset_session(task_id=task_id, task_instruction=instruction, explore_rounds=explore_rounds)

    t0 = time.monotonic()
    if resume:
        findings = _hydrate_resume_state(engine, workspace_dir, tool_names)
        print(
            f"[trax-mcp] Resuming {task_id} seeds={seed_list} from iter_{engine._active_iter_idx} "
            f"({len(findings)} explore findings, {len(engine._iterations)} prior iters)...",
            flush=True,
        )
    else:
        print(f"[trax-mcp] Starting Stage 1 Explore ({explore_rounds} rounds) on {task_id} seeds={seed_list}: {instruction!r}", flush=True)
        findings = engine._run_explore_sync(rounds=explore_rounds, task_id=task_id, seed=int(seed_list[0]), seeds=seed_list)
        for f in findings:
            print(
                f"[trax-mcp] Explore R{f['round']}: ast={f['ast_compliant']} calls={len(f['methods_called'])} "
                f"wall={f['wall_s']}s err={f['error']}",
                flush=True,
            )

    def _exec_multiseed(ast_compliant: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        engine._seed = int(seed_list[0])
        it_rec = engine._execute_sync(task_id=task_id)
        ex_loc = it_rec.get("execution") or {}
        attr_loc = it_rec.get("attribution") or {}
        ver_loc = ex_loc.get("verify_result") or {}
        print(
            f"[trax-mcp] iter_{it_rec['iter_index']} EXEC(s={seed_list[0]}) -> passed={ex_loc.get('task_passed')} | "
            f"attr={attr_loc.get('layer')}/{attr_loc.get('code')} | calls={len(ex_loc.get('methods') or [])} | "
            f"wall={ex_loc.get('wall_s')}s | detail={ver_loc.get('detail')}",
            flush=True,
        )
        if ast_compliant and len(seed_list) > 1:
            seed_scores = [float(((ver_loc.get("metrics") or {}).get("native_score_100")) or 0.0)]
            seed_passed = [bool(ex_loc.get("task_passed"))]
            seed_views = [str(v) for v in (ex_loc.get("post_camera_views") or [])]
            seed_summaries = [{"seed": seed_list[0], "passed": bool(ex_loc.get("task_passed")), "verify": ver_loc, "return_value": ex_loc.get("return_value"), "limit_refusals": ex_loc.get("limit_refusals"), "physical_events": summarize_physical_execution_events(ex_loc.get("mcp_trace") or [], max_events=8)}]
            worst_rec = it_rec
            worst_sc = seed_scores[0] + (1000.0 if seed_passed[0] else 0.0)
            for extra_s in seed_list[1:]:
                engine._seed = int(extra_s)
                extra_rec = engine._execute_sync(task_id=task_id)
                e_ex = extra_rec.get("execution") or {}
                e_attr = extra_rec.get("attribution") or {}
                e_ver = e_ex.get("verify_result") or {}
                e_sc = float(((e_ver.get("metrics") or {}).get("native_score_100")) or 0.0)
                e_pass = bool(e_ex.get("task_passed"))
                seed_scores.append(e_sc)
                seed_passed.append(e_pass)
                for vp in (e_ex.get("post_camera_views") or []):
                    if str(vp) not in seed_views:
                        seed_views.append(str(vp))
                seed_summaries.append({"seed": extra_s, "passed": e_pass, "verify": e_ver, "return_value": e_ex.get("return_value"), "limit_refusals": e_ex.get("limit_refusals"), "physical_events": summarize_physical_execution_events(e_ex.get("mcp_trace") or [], max_events=8)})
                print(
                    f"[trax-mcp] iter_{it_rec['iter_index']} EXEC(s={extra_s}) -> passed={e_pass} | "
                    f"attr={e_attr.get('layer')}/{e_attr.get('code')} | calls={len(e_ex.get('methods') or [])} | "
                    f"wall={e_ex.get('wall_s')}s | detail={e_ver.get('detail')}",
                    flush=True,
                )
                cand_rank = e_sc + (1000.0 if e_pass else 0.0)
                if cand_rank < worst_sc:
                    worst_sc = cand_rank
                    worst_rec = extra_rec
            mean_sc = round(sum(seed_scores) / len(seed_scores), 2)
            all_pass = all(seed_passed)
            print(f"[trax-mcp] iter_{it_rec['iter_index']} MULTI-SEED {seed_list} -> all_passed={all_pass} mean_score={mean_sc}/100", flush=True)
            with engine._state_lock:
                cur_it = engine._iterations[it_rec["iter_index"]]
                cur_it["execution"] = dict(worst_rec["execution"])
                cur_it["attribution"] = dict(worst_rec["attribution"])
                cur_it["execution"]["task_passed"] = all_pass
                cur_it["execution"]["post_camera_views"] = seed_views
                cur_it["execution"]["return_value"] = {"multiseed_results": seed_summaries}
                v_copy = dict(cur_it["execution"].get("verify_result") or {})
                m_copy = dict(v_copy.get("metrics") or {})
                m_copy["native_score_100"] = mean_sc
                m_copy["per_seed_scores_100"] = seed_scores
                v_copy["metrics"] = m_copy
                v_copy["passed"] = all_pass
                v_copy["detail"] = f"Multi-seed {seed_list}: all_passed={all_pass}, mean_score={mean_sc}/100, per_seed={seed_scores} | worst: {v_copy.get('detail')}"
                cur_it["execution"]["verify_result"] = v_copy
                if not all_pass and cur_it["attribution"].get("layer") == "none":
                    cur_it["attribution"] = {"layer": "control", "code": "task_verification_failed", "summary": v_copy["detail"], "auto_repair_eligible": True}
            ex_loc = cur_it["execution"]
            attr_loc = cur_it["attribution"]
        return ex_loc, attr_loc

    already_passed = False
    if seed_policy is not None:
        sp_src = Path(seed_policy).read_text(encoding="utf-8")
        (workspace_dir / "seed_policy.py").write_text(sp_src, encoding="utf-8")
        sp_ast = check_mcp_policy_ast(sp_src, allowed_tools=tool_names, entry_fn="run_policy")
        with engine._state_lock:
            sp_idx = len(engine._iterations)
            engine._iterations.append(
                {
                    "iter_index": sp_idx,
                    "label": f"iter_{sp_idx} (seed_policy)",
                    "revision_baseline": None,
                    "origin": "seed_policy",
                    "policy_id": f"trax_iter_{sp_idx}",
                    "source": sp_src,
                    "source_sha256": digest(sp_src),
                    "unified_diff": "",
                    "ast_check": sp_ast,
                    "subroutines": analyze_policy_subroutines(sp_src, failure_codes=()),
                    "llm_meta": {},
                    "execution": None,
                    "attribution": None,
                    "journal_entries": [],
                    "after_run_count": sp_idx,
                    "created_utc": "",
                }
            )
            engine._active_iter_idx = sp_idx
        print(f"[trax-mcp] Evaluating seed_policy as iter_{sp_idx} (0 LLM calls) on seeds={seed_list}...", flush=True)
        sp_ex, _ = _exec_multiseed(bool(sp_ast["compliant"]))
        already_passed = bool(sp_ex.get("task_passed"))

    for step in range(1, (0 if already_passed else max_iters) + 1):
        print(f"[trax-mcp] Iteration {step}/{max_iters}: Synthesizing/repairing Python policy via {engine._model_profile.id}...", flush=True)
        syn = engine._synthesize_sync(force_fresh=(step == 1 and not resume and seed_policy is None))
        print(
            f"[trax-mcp] iter_{syn['iter_index']} ({syn['origin']}): AST compliant={syn['ast_check']['compliant']} "
            f"tools={syn['ast_check']['called_tools']}",
            flush=True,
        )
        ex, attr = _exec_multiseed(bool(syn["ast_check"]["compliant"]))

        if ex.get("task_passed"):
            break
        if attr.get("auto_repair_eligible") is False:
            break
        with engine._state_lock:
            valid_cands = [
                it
                for it in engine._iterations
                if it.get("ast_check", {}).get("compliant")
                and it.get("execution")
                and (it.get("execution") or {}).get("host_runtime_status") != "ast_preflight_rejected"
            ]
            if valid_cands:
                top_it = max(
                    valid_cands,
                    key=lambda it: (
                        float(((((it.get("execution") or {}).get("verify_result") or {}).get("metrics") or {}).get("native_score_100")) or 0.0),
                        int(it["iter_index"]),
                    ),
                )
                engine._active_iter_idx = int(top_it["iter_index"])

    state = engine.get_state()
    best_iter = None
    best_score = -1.0
    for it in state["iterations"]:
        if not (it.get("ast_check") or {}).get("compliant"):
            continue
        ex = it.get("execution") or {}
        if not ex or ex.get("host_runtime_status") == "ast_preflight_rejected":
            continue
        ver = ex.get("verify_result") or {}
        metrics = ver.get("metrics") or {}
        sc = float(metrics.get("native_score_100") or 0.0)
        if ex.get("task_passed"):
            sc += 1000.0
        if sc >= best_score:
            best_score = sc
            best_iter = it

    selected_policy_path = workspace_dir / f"selected_{task_id}_policy.py"
    if best_iter is not None:
        selected_policy_path.write_text(str(best_iter["source"]).rstrip() + "\n", encoding="utf-8")

    summary = {
        "task_id": task_id,
        "development_seed": int(seed),
        "instruction": instruction,
        "model_profile": state["model_profile"],
        "mcp_tools_sha256": state["mcp_tools_sha256"],
        "llm_calls_count": len(state["llm_calls"]),
        "total_wall_s": round(time.monotonic() - t0, 3),
        "explore_rounds": len(findings),
        "iterations_count": len(state["iterations"]),
        "promoted_skills": state["available_skills"],
        "selected_iter_index": best_iter["iter_index"] if best_iter else None,
        "selected_policy_path": str(selected_policy_path) if best_iter else None,
        "selected_policy_sha256": best_iter["source_sha256"] if best_iter else None,
        "selected_verify_result": (best_iter.get("execution") or {}).get("verify_result") if best_iter else None,
    }
    (workspace_dir / "development_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_eval_skill(
    *,
    mcp_url: str,
    skill_py: Path,
    output_dir: Path,
    task_id: str,
    case_tag: str,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(skill_py).read_text(encoding="utf-8")
    client = MCPClient(transport="http", url=mcp_url, timeout_s=600.0)
    info, tools = _discover(client)
    tool_names = [str(t["name"]) for t in tools]

    ast_res = check_mcp_policy_ast(source, allowed_tools=tool_names, entry_fn="run_policy")
    if not ast_res["compliant"]:
        raise RuntimeError(f"Frozen skill failed AST preflight: {ast_res['violations']}")

    wire_path = output_dir / "mcp_wire.jsonl"

    def _on_wire(entry: dict[str, Any]) -> None:
        with wire_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    t0 = time.monotonic()
    proxy = GovernedMCPProxy(
        client,
        tools,
        journal_path=output_dir / "agent_journal.sqlite",
        run_tag=case_tag,
        max_calls=800,
        on_wire=_on_wire,
    )
    ret_val, runtime_err = execute_sandboxed_python(
        source,
        proxy,
        entry_fn="run_policy",
        params={"task_id": task_id, "command_prefix": case_tag},
    )
    # Ensure episode is cleanly finalized on the MCP host if the policy returned early without calling finish_episode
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
    record = {
        "case_tag": case_tag,
        "task_id": task_id,
        "evidence_source": info.get("evidence_source", "simulator"),
        "skill_py": str(skill_py),
        "skill_sha256": digest(source),
        "llm_calls": 0,
        "wall_s": wall_s,
        "mcp_calls": len(proxy.methods),
        "methods": list(proxy.methods),
        "profile": profile_mcp_trace(proxy.trace),
        "limit_refusals": list(proxy.limit_refusals),
        "non_idempotent_counts": dict(proxy.non_idempotent_counts),
        "unknown_events_observed": proxy.unknown_events_observed,
        "queried_after_unknown": proxy.queried_after_unknown,
        "return_value": ret_val,
        "runtime_error": runtime_err,
        "pre_verdict_attribution": attr,
    }
    (output_dir / "trax_eval_execution.json").write_text(
        json.dumps(record, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    dev = sub.add_parser("develop")
    dev.add_argument("--mcp-url", default="http://127.0.0.1:18890/mcp")
    dev.add_argument("--workspace", type=Path, required=True)
    dev.add_argument("--task", required=True)
    dev.add_argument("--seed", type=int, default=11)
    dev.add_argument("--dev-seeds", type=int, nargs="*", default=None)
    dev.add_argument("--explore-rounds", type=int, default=2)
    dev.add_argument("--max-iters", type=int, default=3)
    dev.add_argument("--model-profile", default=None)
    dev.add_argument("--resume", action="store_true")
    dev.add_argument("--seed-policy", type=Path, default=None)

    ev = sub.add_parser("eval-skill")
    ev.add_argument("--mcp-url", default="http://127.0.0.1:18890/mcp")
    ev.add_argument("--skill-py", type=Path, required=True)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--task", required=True)
    ev.add_argument("--case-tag", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "develop":
        res = run_develop(
            mcp_url=args.mcp_url,
            workspace_dir=args.workspace,
            task_id=args.task,
            seed=args.seed,
            explore_rounds=args.explore_rounds,
            max_iters=args.max_iters,
            model_profile=args.model_profile,
            resume=bool(args.resume),
            dev_seeds=args.dev_seeds,
            seed_policy=args.seed_policy,
        )
        print(json.dumps(res, indent=2))
    else:
        res = run_eval_skill(
            mcp_url=args.mcp_url,
            skill_py=args.skill_py,
            output_dir=args.output,
            task_id=args.task,
            case_tag=args.case_tag,
        )
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
