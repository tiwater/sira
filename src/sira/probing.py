"""Task-agnostic, budget-capped Active Physical Probing over public host SDKs.

Instead of encoding task-specific physics constants into prompts (which leaks oracle
knowledge) or burning thousands of open-ended offline calls (as in full Stage-1
SimEX population discovery), SIRA runs short, structured diagnostic probes strictly
through the public host SDK whenever development stalls (``dev_passed == 0``).

Strict architectural invariants (per ``AGENTS.md``):
- **Public SDK only**: Probes call only the same host SDK methods available to every
  evaluated policy; they never inspect privileged simulator state or internal physics.
- **Honest budget accounting**: Every probe rollout is counted in ``sim_resets`` and
  persisted as a JSON artifact with explicit ``evidence_source``.
- **Pure Python stdlib**: Zero external dependencies in core SIRA.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ast
import json
import math
import symtable
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from .contracts import canonical, digest, utc_now as _utc_now


@dataclass(frozen=True)
class ProbeFinding:
    """One empirically measured physical/interface relationship from a public-SDK probe."""

    finding_id: str
    probe_kind: str  # grasp_offset_scan | articulated_sweep | stall_clearance | host_safety_boundary
    summary: str
    measurements: Mapping[str, Any]
    evidence_source: str

    def to_dict(self) -> dict[str, Any]:
        return {"finding_id": self.finding_id, "probe_kind": self.probe_kind, "summary": self.summary, "measurements": dict(self.measurements), "evidence_source": self.evidence_source}


@dataclass(frozen=True)
class ProbeReport:
    """Persistent, auditable summary of an Active Physical Probing session."""
    probe_id: str
    task_name: str
    evidence_source: str
    sim_resets_used: int
    wall_s: float
    findings: tuple[ProbeFinding, ...]
    raw_samples: tuple[Mapping[str, Any], ...] = ()
    created_at_utc: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {"probe_id": self.probe_id, "task_name": self.task_name, "evidence_source": self.evidence_source, "sim_resets_used": self.sim_resets_used, "wall_s": round(self.wall_s, 3), "findings": [f.to_dict() for f in self.findings], "raw_samples": [dict(s) for s in self.raw_samples], "created_at_utc": self.created_at_utc}

    def render_prompt_block(self) -> str:
        """Render concise, purely factual empirical measurements for LLM conditioning."""
        if not self.findings: return ""
        return "\n".join([f"Empirical Active-Probe Findings (measured via public SDK, evidence_source={self.evidence_source}, resets={self.sim_resets_used}):", *[f"- [{f.probe_kind}] {f.summary} | data={json.dumps(f.measurements, sort_keys=True)}" for f in self.findings]])

    def save(self, path: str | Path) -> None:
        out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out)


# ---------------------------------------------------------------------------
# Generic, Task-Agnostic Public-SDK Probe Programs (Zero Task Hardcoding)
# ---------------------------------------------------------------------------

def build_grasp_offset_scan_probe_source(
    *,
    radial_offsets_m: Sequence[float] = (0.0, 0.03, 0.055, -0.03, -0.055),
) -> str:
    """Return a task-agnostic public-SDK probe that empirically tests grasp offsets along an object's local X axis.

    Note: The probe discovers which target object exists dynamically from ``sdk.get_state()['objects']``
    and tests a symmetric geometric scan centered at 0.0 without knowing the task name.
    """
    offs_repr = repr([round(float(r), 4) for r in radial_offsets_m])
    return f"""def run_policy(sdk):
    st0 = sdk.get_state()
    objs = st0.get("objects") or {{}}
    obj_names = sorted(k for k in objs.keys() if k != "door")
    if not obj_names:
        return {{"status": "done", "probe": "grasp_offset_scan", "samples": []}}
    target = obj_names[0]
    samples = []
    for r in {offs_repr}:
        st = sdk.get_state()
        if st["steps_used"] > st["max_steps"] - 70:
            break
        o = st["objects"][target]
        pos = o["pos"]
        yaw = o["yaw"]
        z0 = pos[2]
        gx = pos[0] + r * cos(yaw)
        gy = pos[1] + r * sin(yaw)
        sdk.set_gripper("open", steps=6)
        sdk.move_to([gx, gy, z0 + 0.10], yaw=yaw, gripper="open", max_steps=25, tol=0.015)
        sdk.move_to([gx, gy, z0], yaw=yaw, gripper="open", max_steps=25, tol=0.015)
        g = sdk.set_gripper("close", steps=14)
        sdk.move_to([gx, gy, z0 + 0.10], yaw=yaw, gripper="close", max_steps=25, tol=0.015)
        st_after = sdk.get_state()
        z1 = st_after["objects"][target]["pos"][2]
        samples.append({{
            "target": target,
            "local_offset_m": r,
            "closed_width_m": round(g["gripper_width"], 4),
            "lift_delta_m": round(z1 - z0, 4),
            "eef_pos": [round(v, 4) for v in st_after["eef_pos"]],
        }})
        sdk.set_gripper("open", steps=6)
    return {{"status": "done", "probe": "grasp_offset_scan", "target": target, "samples": samples}}
"""


def build_articulated_sweep_probe_source() -> str:
    """Return a task-agnostic public-SDK probe for articulated mechanisms exposing handle/hinge telemetry.

    Approaches the first articulated handle object along the robot-facing direction,
    performs a monotonic downward press sweep recording ``handle_qpos`` and ``hinge_qpos``,
    then performs a pull sweep while recording when hinge motion starts.
    """
    return """def run_policy(sdk):
    st0 = sdk.get_state()
    objs = st0.get("objects") or {}
    if "handle" not in objs:
        return {"status": "done", "probe": "articulated_sweep", "samples": []}
    h0 = objs["handle"]["pos"]
    eef0 = st0["eef_pos"]
    dy_sign = 1.0 if (eef0[1] - h0[1]) >= 0.0 else -1.0
    dx_sign = 1.0 if (eef0[0] - h0[0]) >= 0.0 else -1.0
    sdk.set_gripper("open", steps=8)
    sdk.move_to([h0[0], h0[1] + dy_sign * 0.07, h0[2] + 0.04], gripper="open", max_steps=45, tol=0.015)
    sdk.move_to([h0[0], h0[1] + dy_sign * 0.01, h0[2] + 0.005], gripper="open", max_steps=45, tol=0.012)
    sdk.set_gripper("close", steps=14)
    press_curve = []
    for i in range(14):
        st = sdk.get_state()
        if st["steps_used"] > st["max_steps"] - 110:
            break
        prev_z = st["eef_pos"][2]
        prev_h = st["handle_qpos"] or 0.0
        sdk.move_delta([0.0, 0.0, -0.022], gripper="close", steps=10)
        st2 = sdk.get_state()
        cur_z = st2["eef_pos"][2]
        cur_h = st2["handle_qpos"] or 0.0
        press_curve.append({
            "step": i + 1,
            "eef_z": round(cur_z, 4),
            "handle_qpos": round(cur_h, 4),
            "hinge_qpos": round(st2["hinge_qpos"] or 0.0, 4),
        })
        if i >= 3 and abs(cur_z - prev_z) < 0.002 and abs(cur_h - prev_h) < 0.01:
            break
    pull_curve = []
    for i in range(10):
        st = sdk.get_state()
        if st["steps_used"] > st["max_steps"] - 20:
            break
        sdk.move_delta([dx_sign * 0.015, dy_sign * 0.038, -0.004], gripper="close", steps=10)
        st2 = sdk.get_state()
        pull_curve.append({
            "step": i + 1,
            "eef_pos": [round(v, 4) for v in st2["eef_pos"]],
            "handle_qpos": round(st2["handle_qpos"] or 0.0, 4),
            "hinge_qpos": round(st2["hinge_qpos"] or 0.0, 4),
        })
    return {
        "status": "done",
        "probe": "articulated_sweep",
        "approach_signs": {"dx_sign": dx_sign, "dy_sign": dy_sign},
        "press_curve": press_curve,
        "pull_curve": pull_curve,
    }
"""


def parse_probe_telemetry(
    task_name: str,
    probe_outputs: Sequence[Mapping[str, Any]],
    *,
    evidence_source: str = "simulator",
    sim_resets_used: int = 0,
    wall_s: float = 0.0,
) -> ProbeReport:
    """Summarize raw public-SDK probe outputs into factual, quantitative ``ProbeFinding`` entries."""
    findings: list[ProbeFinding] = []
    raw_samples: list[Mapping[str, Any]] = []

    for idx, out in enumerate(probe_outputs, start=1):
        kind = str(out.get("probe") or "unknown")
        raw_samples.append(dict(out))
        if kind == "grasp_offset_scan":
            samples = list(out.get("samples") or [])
            if samples:
                def _grasp_quality(s: Mapping[str, Any]) -> float:
                    lift = float(s.get("lift_delta_m", 0.0))
                    width = float(s.get("closed_width_m", 0.0))
                    retained = s.get("retained")
                    # Reject empty-gripper collision bounces (width < 0.007m or object detached from EEF)
                    if retained is False or (lift >= 0.03 and width < 0.007):
                        return -1.0
                    if lift < 0.03:
                        return lift
                    # Among verified lifts (>=0.03m), saturate lift at 0.06m and favor secure closing margin
                    return min(lift, 0.06) + 0.25 * max(0.0, 0.06 - width)

                best = max(samples, key=_grasp_quality)
                lifted = [
                    s for s in samples
                    if float(s.get("lift_delta_m", 0.0)) >= 0.03
                    and float(s.get("closed_width_m", 0.0)) >= 0.007
                    and s.get("retained") is not False
                ]
                frame = str(out.get("frame") or ("world_free_space_radial" if "approach_angle_rad" in best else "object_local_x"))
                is_world_radial = frame == "world_free_space_radial" or ("approach_angle_rad" in best)
                if is_world_radial:
                    summary = (
                        f"Scanned {len(samples)} free-space radial/center grasps on `{out.get('target', 'object')}` "
                        f"(frame={frame}, NOT random object yaw); best empirical lift={best.get('lift_delta_m')}m "
                        f"at radius_m={best.get('local_offset_m')}, z_offset_m={best.get('z_offset_m')}, "
                        f"world_angle_rad={best.get('approach_angle_rad')}, gripper_yaw_rad={best.get('gripper_yaw_rad')} "
                        f"(jaw_rel_rad={best.get('jaw_rel_angle_rad')}, clearance_m={best.get('clearance_m')}, "
                        f"closed_width={best.get('closed_width_m')}m; {len(lifted)}/{len(samples)} samples lifted >=0.03m)."
                    )
                else:
                    summary = (
                        f"Scanned {len(samples)} local X offsets on `{out.get('target', 'object')}`; "
                        f"best empirical lift={best.get('lift_delta_m')}m at local_offset_m={best.get('local_offset_m')} "
                        f"(closed_width={best.get('closed_width_m')}m; {len(lifted)}/{len(samples)} offsets lifted >=0.03m)."
                    )
                meas: dict[str, Any] = {"target": out.get("target"), "frame": frame, "best_local_offset_m": best.get("local_offset_m"), "best_lift_delta_m": best.get("lift_delta_m"), "best_closed_width_m": best.get("closed_width_m")}
                for opt_k in ("z_offset_m", "approach_angle_rad", "gripper_yaw_rad", "jaw_rel_angle_rad", "clearance_m"):
                    if best.get(opt_k) is not None: meas[f"best_{opt_k}"] = best.get(opt_k)
                _kmap = (("offset_m", "local_offset_m"), ("z_offset_m", "z_offset_m"), ("angle_rad", "approach_angle_rad"), ("gripper_yaw_rad", "gripper_yaw_rad"), ("jaw_rel_rad", "jaw_rel_angle_rad"), ("clearance_m", "clearance_m"), ("lift_m", "lift_delta_m"), ("width_m", "closed_width_m"))
                meas["all_samples"] = [{k_out: s.get(k_in) for k_out, k_in in _kmap if s.get(k_in) is not None} for s in samples]
                findings.append(ProbeFinding(finding_id=f"probe_{idx:02d}_grasp_offset", probe_kind=kind, summary=summary, measurements=meas, evidence_source=evidence_source))
        elif kind == "articulated_sweep":
            press = list(out.get("press_curve") or [])
            pull = list(out.get("pull_curve") or [])
            max_press_h = max((float(p.get("handle_qpos", 0.0)) for p in press), default=0.0)
            max_pull_hinge = max((float(p.get("hinge_qpos", 0.0)) for p in pull), default=0.0)
            first_hinge_move = next(
                (p for p in (press + pull) if float(p.get("hinge_qpos", 0.0)) >= 0.03),
                None,
            )
            unlatch_obs = (
                float(first_hinge_move.get("handle_qpos", max_press_h))
                if first_hinge_move is not None
                else None
            )
            summary = (
                f"Downward press sweep reached max handle_qpos={max_press_h:.3f} rad; "
                f"subsequent pull sweep reached max hinge_qpos={max_pull_hinge:.3f} rad "
                f"(approach_signs={out.get('approach_signs')}, "
                f"first_hinge_motion_at_handle_qpos={unlatch_obs})."
            )
            findings.append(
                ProbeFinding(
                    finding_id=f"probe_{idx:02d}_articulated",
                    probe_kind=kind,
                    summary=summary,
                    measurements={
                        "approach_signs": out.get("approach_signs"),
                        "max_press_handle_qpos": round(max_press_h, 4),
                        "max_pull_hinge_qpos": round(max_pull_hinge, 4),
                        "first_hinge_motion_handle_qpos": round(unlatch_obs, 4) if unlatch_obs is not None else None,
                        "press_steps": len(press),
                        "pull_steps": len(pull),
                    },
                    evidence_source=evidence_source,
                )
            )
        elif kind == "host_safety_boundary":
            findings.append(
                ProbeFinding(
                    finding_id=f"probe_{idx:02d}_host_boundary",
                    probe_kind=kind,
                    summary=str(out.get("summary") or "Measured host safety boundary via public SDK."),
                    measurements=dict(out.get("measurements") or {}),
                    evidence_source=evidence_source,
                )
            )

    pid = f"probe-{task_name.lower()}-{digest({'t': task_name, 'n': len(findings), 's': raw_samples})[:8]}"
    return ProbeReport(
        probe_id=pid,
        task_name=task_name,
        evidence_source=evidence_source,
        sim_resets_used=sim_resets_used,
        wall_s=wall_s,
        findings=tuple(findings),
        raw_samples=tuple(raw_samples),
    )


def build_llm_hypothesis_synthesis_prompt(
    *,
    task_description: str,
    sdk_contract: str,
    baseline_source: str,
    failure_telemetry: Sequence[Mapping[str, Any]],
    probe_report: ProbeReport | None = None,
    max_hypotheses: int = 3,
) -> str:
    """Build a task-agnostic prompt asking an LLM to synthesize K distinct diagnostic hypotheses.

    Zero hardcoded task knowledge: the LLM must derive hypotheses solely from the
    shared contract, failure telemetry, and optional empirical public-SDK probe findings.
    """
    payload = {
        "max_hypotheses": max(1, int(max_hypotheses)),
        "failure_telemetry": list(failure_telemetry),
        "empirical_probe_findings": probe_report.to_dict()["findings"] if probe_report else [],
    }
    return "\n".join(
        [
            "You are a robotics systems diagnostician.",
            f"Analyze the factual failure telemetry and empirical probe measurements below and propose "
            f"up to {max(1, int(max_hypotheses))} DISTINCT, testable, mechanistic repair hypotheses.",
            "Do NOT guess hidden simulator internals; ground every hypothesis in observed telemetry/probe numbers.",
            "Output ONLY a JSON list of objects with keys: `hypothesis_id`, `title`, `diagnosis`, `proposed_strategy`.",
            "",
            task_description,
            "",
            sdk_contract,
            "",
            "Baseline Policy Source:",
            "```python",
            baseline_source.strip(),
            "```",
            "",
            "Diagnostic Telemetry (JSON):",
            canonical(payload),
        ]
    )


def parse_llm_hypotheses_json(raw_text: str, *, max_hypotheses: int = 3) -> list[dict[str, str]]:
    """Robustly extract structured hypotheses JSON from an LLM response."""
    text = raw_text.strip()
    if "```" in text:
        for chunk in text.split("```"):
            c = chunk.strip()
            if c.startswith("json"): c = c[4:].strip()
            if c.startswith("["): text = c; break
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start: return []
    try: parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError: return []
    if not isinstance(parsed, list): return []
    out: list[dict[str, str]] = []
    for idx, item in enumerate(parsed[: max(1, int(max_hypotheses))], start=1):
        if not isinstance(item, Mapping): continue
        strategy = str(item.get("proposed_strategy") or item.get("strategy") or "").strip()
        if not strategy: continue
        out.append({"hypothesis_id": str(item.get("hypothesis_id") or f"llm_hyp_{idx:02d}").strip(), "title": str(item.get("title") or f"Hypothesis {idx}").strip(), "diagnosis": str(item.get("diagnosis") or "").strip(), "proposed_strategy": strategy})
    return out


# ---------------------------------------------------------------------------
# AST-Based Selective Subroutine Repair Analysis (RAX Section 5.5.2 Pattern)
# ---------------------------------------------------------------------------

def analyze_policy_subroutines(
    policy_source: str,
    failure_codes: Sequence[str],
    *,
    return_value: Any = None,
    runtime_error: str | None = None,
    last_failed_tool: str | None = None,
) -> dict[str, Any]:
    """Inspect a policy's AST (including nested helpers inside `run_policy`) to scope selective repairs (`sira-3ob`)."""
    try:
        tree = ast.parse(policy_source)
    except SyntaxError:
        return {"subroutines": [], "suspect_subroutines": [], "freeze_hint": "", "repair_scope": "syntax_fix"}

    err_line: int | None = None
    if runtime_error:
        import re as _re
        m_ln = _re.search(r"[Ll]ine\s+(\d+)", str(runtime_error))
        if m_ln:
            err_line = int(m_ln.group(1))
    needle_msgs = [
        str(x).strip() for x in (
            (return_value.get("summary") if isinstance(return_value, Mapping) else None),
            (return_value.get("reason") if isinstance(return_value, Mapping) else None),
            runtime_error,
        )
        if isinstance(x, str) and len(x.strip()) >= 8
    ]

    subroutines: list[dict[str, Any]] = []
    suspect: list[str] = []

    def _collect_fn(fn_node: ast.FunctionDef, parent_name: str | None = None) -> None:
        direct_calls: set[str] = set()
        str_lits: list[str] = []
        nested_defs: list[ast.FunctionDef] = []
        stack = list(fn_node.body)
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.FunctionDef):
                nested_defs.append(cur)
                continue
            if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and isinstance(cur.func.value, ast.Name) and cur.func.value.id in ("mcp", "sdk"):
                direct_calls.add(cur.func.attr)
            elif isinstance(cur, ast.Constant) and isinstance(cur.value, str) and len(cur.value) >= 8:
                str_lits.append(cur.value)
            stack.extend(ast.iter_child_nodes(cur))
        nested_defs.sort(key=lambda n: int(n.lineno))
        for nd in nested_defs:
            _collect_fn(nd, f"{parent_name}.{fn_node.name}" if parent_name else fn_node.name)
        s_ln, e_ln = int(fn_node.lineno), int(getattr(fn_node, "end_lineno", fn_node.lineno) or fn_node.lineno)
        qname = f"{parent_name}.{fn_node.name}" if parent_name else fn_node.name
        if fn_node.name == "run_policy" and nested_defs:
            subroutines.append({"name": fn_node.name, "lines": e_ln - s_ln + 1, "nested_helpers": [nd.name for nd in nested_defs], "sdk_methods": sorted(direct_calls)})
            return
        hit_msg = any(any(lit in nm or nm in lit for nm in needle_msgs) for lit in str_lits)
        hit_ln = err_line is not None and s_ln <= err_line <= e_ln
        hit_tool = bool(last_failed_tool and last_failed_tool in direct_calls)
        is_susp = bool(hit_msg or hit_ln or hit_tool)
        if is_susp and qname not in suspect:
            suspect.append(qname)
        subroutines.append({"name": qname, "start_line": s_ln, "end_line": e_ln, "lines": e_ln - s_ln + 1, "sdk_methods": sorted(direct_calls), **({"suspect": True} if is_susp else {})})

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            _collect_fn(node, None)
    subroutines.sort(key=lambda r: (0 if r.get("suspect") else (2 if r.get("name") == "run_policy" else 1), int(r.get("start_line", 999999))))

    codes = set(failure_codes)
    if codes & {"schema_key_miss", "ast_sandbox_violation"}:
        repair_scope, freeze_hint = "schema_and_contract_alignment", "Fix undeclared MCP tool output/input dictionary keys to match exact `outputSchema` / `inputSchema` without altering working physical control logic."
    elif codes & {"horizon_exhausted_unsettled"}:
        repair_scope, freeze_hint = "step_budget_and_terminal_rest", "Preserve working acquisition and placement geometry; tighten loop step-budget reserve using empirically measured per-tool `budget_steps_*` (`remaining_steps` delta, not internal `phys_steps_*` substeps) so terminal settling/return completes before horizon."
    elif codes & {"premature_exit_with_budget", "zero_actuation_self_block"}:
        repair_scope, freeze_hint = "loop_continuation_and_target_discovery", "Preserve working grasp/placement primitives; relax overly strict internal abort/reserve thresholds or broaden target discovery so remaining reachable targets are completed within the unused step budget."
    elif codes & {"optimistic_false_positive"}:
        repair_scope, freeze_hint = "post_action_corroboration_and_target_calibration", "Policy assumed open-loop success while physical placement missed or slipped. Calibrate 3D destination coordinates/elevation and corroborate post-release physical state before counting subgoals complete."
    elif codes & {"backend_limit_refusal"}:
        repair_scope, freeze_hint = "workspace_reachability_and_arm_selection", "Host refused an unreachable or colliding target pose. Select a reachable effector (`reachable_arms`) or clamp waypoint Z/XY inside verified workspace bounds before actuation."
    elif codes & {"insertion_too_high_or_step_exhausted", "insertion_or_release_precision_error"}:
        repair_scope, freeze_hint = "downstream_alignment_and_seating", "Upstream approach/grasp succeeded (object was lifted). Keep working grasp/helper subroutines frozen; focus edits on goal-alignment, grasp-offset compensation, step budget margin, and final seating/release."
    elif codes & {"transport_or_goal_alignment_error"}:
        repair_scope, freeze_hint = "transport_and_goal_alignment", "Upstream grasp succeeded. Keep working grasp subroutines frozen; rewrite the transport/clearance and goal-centering stage."
    elif codes & {"door_pull_arc_incomplete"}:
        repair_scope, freeze_hint = "post_unlatch_pull_trajectory", "Initial contact/unlatch started moving the hinge. Preserve the working approach/unlatch subroutine and rewrite the sustained pull-arc tracking stage."
    elif codes & {"never_closed_gripper_early_abort", "grasp_missed_or_slip", "approach_missed_object", "handle_approach_missed", "latch_not_unlatched"}:
        repair_scope, freeze_hint = "upstream_approach_and_contact", "Failure occurs before stable grasp/release. Preserve low-level servo helpers if clean, and rewrite the approach/contact/actuation subroutine grounded in telemetry and probe data."
    else:
        repair_scope, freeze_hint = "general_policy_stage", "Preserve verified helper functions and rewrite only the failing control stage."

    return {"subroutines": subroutines, **({"suspect_subroutines": suspect} if suspect else {}), "repair_scope": repair_scope, "freeze_hint": freeze_hint}


def splice_repaired_subroutines(
    baseline_source: str,
    patch_source: str,
    *,
    entry_fn: str = "run_policy",
    target_path: str | None = None,
) -> tuple[str, bool]:
    """Splice engine-repaired top-level helper subroutines into `baseline_source` when `patch_source` omits `entry_fn`."""
    try:
        patch_tree = ast.parse(patch_source)
        base_tree = ast.parse(baseline_source)
    except SyntaxError:
        return patch_source, False
    if target_path is not None:
        # Select only unconditional, uniquely bound lexical definitions. A sibling
        # or caller edit requires a separate broader repair under its own lineage.
        path = target_path.split(".")
        if len(path) < 2 or path[0] != entry_fn or not all(name.isidentifier() for name in path):
            return patch_source, False

        def locate(tree, parts):
            parent = tree
            for name in parts:
                defs = [n for n in parent.body if isinstance(n, ast.FunctionDef) and n.name == name]
                if len(defs) != 1 or (isinstance(parent, ast.FunctionDef) and
                                      any(isinstance(arg, ast.arg) and arg.arg == name for arg in ast.walk(parent.args))):
                    return None
                target = defs[0]
                stack = list(parent.body)
                while stack:
                    node = stack.pop()
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node is not target and node.name == name:
                            return None
                        continue
                    if isinstance(node, ast.ExceptHandler) and node.name == name:
                        return None
                    if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
                        return None
                    stack.extend(ast.iter_child_nodes(node))
                parent = target
            return parent

        old = locate(base_tree, path)
        standalone = len(patch_tree.body) == 1 and getattr(patch_tree.body[0], "name", None) == path[-1]
        new = locate(patch_tree, [path[-1]] if standalone else path)
        if old is None or new is None or ast.dump(old.args) != ast.dump(new.args) or new.decorator_list:
            return patch_source, False
        if ast.dump(old) == ast.dump(new):
            return patch_source, False
        old.body = new.body
        merged = ast.unparse(base_tree) + "\n"
        if not standalone:
            def closure_bindings(source):
                table = symtable.symtable(source, "<repair>", "exec")
                for name in path:
                    table = next(child for child in table.get_children() if child.get_name() == name)
                return set(table.get_frees())
            try:
                dependencies = closure_bindings(patch_source)
                if closure_bindings(merged) != dependencies:
                    return patch_source, False
                for dep in dependencies:
                    for parent_end in range(len(path) - 1, 0, -1):
                        local = locate(base_tree, [*path[:parent_end], dep])
                        supplied = locate(patch_tree, [*path[:parent_end], dep])
                        if local is not None or supplied is not None:
                            if local is None or supplied is None or ast.dump(local.args) != ast.dump(supplied.args):
                                return patch_source, False
                            break
            except (SyntaxError, StopIteration):
                return patch_source, False
        return merged, True
    patch_fns = {n.name: n for n in patch_tree.body if isinstance(n, ast.FunctionDef)}
    if not patch_fns or entry_fn in patch_fns or any(not isinstance(n, ast.FunctionDef) for n in patch_tree.body):
        return patch_source, False
    if not any(isinstance(n, ast.FunctionDef) and n.name == entry_fn for n in base_tree.body):
        return patch_source, False
    replaced: set[str] = set()
    merged_body: list[ast.stmt] = []
    for node in base_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in patch_fns:
            merged_body.append(patch_fns[node.name])
            replaced.add(node.name)
        else:
            if isinstance(node, ast.FunctionDef) and node.name == entry_fn:
                for fn_name, fn_node in patch_fns.items():
                    if fn_name not in replaced:
                        merged_body.append(fn_node)
                        replaced.add(fn_name)
            merged_body.append(node)
    merged_mod = ast.Module(body=merged_body, type_ignores=[])
    return ast.unparse(merged_mod) + "\n", True


_UNRESOLVED_TRACE_STATUSES = frozenset({"unknown", "unavailable", "error", "stale", "insufficient_observability", "conflict", "outcome_unconfirmed"})
_POSITIVE_CLAIM_KEYS = frozenset({"ok", "clear", "reachable", "ik_ok", "feasible", "clearance_ok", "passed", "motion_ok"})


def _collect_receipt_leaves(node: Any, key_vals: dict[str, list[Any]], strs: set[str], nums: list[float]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)) and math.isfinite(float(node)):
        nums.append(float(node))
    elif isinstance(node, str) and node:
        strs.add(node)
    elif isinstance(node, Mapping):
        for k, v in node.items():
            ks = str(k)
            if isinstance(v, (bool, int, float, str)) and (not isinstance(v, float) or math.isfinite(v)):
                key_vals.setdefault(ks, []).append(v)
            _collect_receipt_leaves(v, key_vals, strs, nums)
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
        for el in node:
            _collect_receipt_leaves(el, key_vals, strs, nums)


def _lookup_tainted_path(path: str, tmap: Mapping[str, bool]) -> bool | None:
    if path in tmap: return bool(tmap[path])
    parts = path.split(".")
    for k, v in tmap.items():
        if "*" in k:
            kp = k.split(".")
            if len(kp) == len(parts) and all(a == "*" or a == b for a, b in zip(kp, parts)): return bool(v)
    return None


def _probe_ast_tainted_return_paths(probe_source: str, verified_tools: set[str]) -> tuple[dict[str, bool], bool]:
    try: tree = ast.parse(probe_source)
    except SyntaxError: return {}, False
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_probe"), None)
    if fn is None or not fn.args.args or not verified_tools: return {}, False
    mcp_param = fn.args.args[0].arg
    tainted_vars: set[str] = set()
    assigned_non_none: set[str] = set()
    dict_var_paths: dict[str, dict[str, bool]] = {}
    nested_fns: dict[str, ast.FunctionDef] = {}
    ret_paths: dict[str, bool] = {}
    any_tainted_ret = False

    def _sub_path(node: ast.AST) -> tuple[str, str] | None:
        parts, cur = [], node
        while isinstance(cur, ast.Subscript):
            sl = cur.slice
            parts.append(sl.value if isinstance(sl, ast.Constant) and isinstance(sl.value, str) else "*")
            cur = cur.value
        return (cur.id, ".".join(reversed(parts))) if (isinstance(cur, ast.Name) and parts) else None

    def _expr_tainted(expr: ast.AST | None, tv: set[str], dp: Mapping[str, Mapping[str, bool]]) -> bool:
        if expr is None or isinstance(expr, ast.Constant): return False
        if (sp := _sub_path(expr)) and sp[0] in dp:
            if (hit := _lookup_tainted_path(sp[1], dp[sp[0]])) is not None: return hit
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            if isinstance(expr.func.value, ast.Name) and expr.func.value.id == mcp_param and expr.func.attr in verified_tools: return True
            if expr.func.attr == "get" and isinstance(expr.func.value, ast.Name) and expr.func.value.id in dp and expr.args and isinstance(expr.args[0], ast.Constant) and isinstance(expr.args[0].value, str):
                if (hit := _lookup_tainted_path(expr.args[0].value, dp[expr.func.value.id])) is not None: return hit
        if isinstance(expr, ast.Name): return expr.id in tv
        return any(_expr_tainted(ch, tv, dp) for ch in ast.iter_child_nodes(expr))

    def _set_leaf(rmap: dict[str, bool], key: str, val: bool, merge: bool) -> None:
        rmap[key] = (rmap[key] and val) if (merge and key in rmap) else val

    def _assign_path(rmap: dict[str, bool], prefix: str, expr: ast.AST, merge: bool, tv: set[str], dp: Mapping[str, Mapping[str, bool]]) -> None:
        if not merge and prefix:
            rmap.pop(prefix, None)
            for k in [k for k in rmap if k.startswith(prefix + ".")]: del rmap[k]
        if isinstance(expr, ast.Dict):
            for k, v in zip(expr.keys, expr.values):
                if v is None: continue
                k_seg = k.value if isinstance(k, ast.Constant) and isinstance(k.value, str) else "*"
                _assign_path(rmap, f"{prefix}.{k_seg}" if prefix else k_seg, v, merge or k_seg == "*", tv, dp)
        elif isinstance(expr, ast.Name) and expr.id in dp:
            for sk, sv in dp[expr.id].items(): _set_leaf(rmap, f"{prefix}.{sk}" if prefix else sk, sv, merge)
        elif prefix:
            _set_leaf(rmap, prefix, _expr_tainted(expr, tv, dp), merge)

    def _eval_ret(expr: ast.AST, tv: set[str], dp: dict[str, dict[str, bool]], depth: int = 0) -> tuple[dict[str, bool], bool]:
        rm: dict[str, bool] = {}
        if isinstance(expr, ast.Dict): _assign_path(rm, "", expr, False, tv, dp); return rm, False
        if isinstance(expr, ast.Name) and expr.id in dp: return dict(dp[expr.id]), False
        if depth < 2 and isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in nested_fns:
            cal = nested_fns[expr.func.id]
            ltv, ldp, lann = set(tv), {k: dict(v) for k, v in dp.items()}, set(assigned_non_none)
            for p_arg, a_expr in zip(cal.args.args, expr.args):
                if isinstance(a_expr, ast.Name) and a_expr.id in dp: ldp[p_arg.arg] = dict(dp[a_expr.id]); ltv.discard(p_arg.arg)
                elif _expr_tainted(a_expr, tv, dp): ltv.add(p_arg.arg); ldp.pop(p_arg.arg, None)
                else: ltv.discard(p_arg.arg); ldp.pop(p_arg.arg, None)
                lann.add(p_arg.arg)
            c_rm: dict[str, bool] = {}; c_any = [False]
            _walk(cal.body, False, ltv, ldp, lann, c_rm, c_any, depth + 1)
            return c_rm, c_any[0]
        return {}, _expr_tainted(expr, tv, dp)

    def _walk(stmts: Sequence[ast.stmt], in_br: bool, tv: set[str], dp: dict[str, dict[str, bool]], ann: set[str], out_rm: dict[str, bool], out_any: list[bool], depth: int = 0) -> None:
        for st in stmts:
            if isinstance(st, ast.FunctionDef): nested_fns[st.name] = st
            elif isinstance(st, ast.Assign):
                is_none_lit = isinstance(st.value, ast.Constant) and st.value.value is None
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        if not is_none_lit: ann.add(tgt.id)
                        if isinstance(st.value, ast.Dict) or (isinstance(st.value, ast.Name) and st.value.id in dp):
                            dm: dict[str, bool] = {}; _assign_path(dm, "", st.value, False, tv, dp)
                            if in_br and tgt.id in dp:
                                for k, v in dm.items(): _set_leaf(dp[tgt.id], k, v, True)
                            else: dp[tgt.id] = dm
                            if not in_br: tv.discard(tgt.id)
                        elif depth < 2 and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name) and st.value.func.id in nested_fns:
                            dm, is_t = _eval_ret(st.value, tv, dp, depth)
                            if dm: dp[tgt.id] = dm
                            if is_t: tv.add(tgt.id)
                            elif not in_br: tv.discard(tgt.id)
                        else:
                            vt = _expr_tainted(st.value, tv, dp)
                            if not in_br: dp.pop(tgt.id, None)
                            if vt: tv.add(tgt.id)
                            elif not in_br: tv.discard(tgt.id)
                    elif sp := _sub_path(tgt):
                        rmap = dp.setdefault(sp[0], {})
                        if sp[0] in tv and "" not in rmap: rmap[""] = True; tv.discard(sp[0])
                        _assign_path(rmap, sp[1], st.value, in_br or "*" in sp[1], tv, dp)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute) and st.value.func.attr == "update" and st.value.args:
                obj = st.value.func.value
                sp = (obj.id, "") if isinstance(obj, ast.Name) else _sub_path(obj)
                if sp is not None:
                    rmap = dp.setdefault(sp[0], {})
                    if sp[0] in tv and "" not in rmap: rmap[""] = True; tv.discard(sp[0])
                    _assign_path(rmap, sp[1], st.value.args[0], True, tv, dp)
            elif isinstance(st, ast.If):
                st_tv, st_dp, st_ann = set(tv), {k: dict(v) for k, v in dp.items()}, set(ann)
                b_tv, b_dp, b_ann = set(st_tv), {k: dict(v) for k, v in st_dp.items()}, set(st_ann)
                _walk(st.body, True, b_tv, b_dp, b_ann, out_rm, out_any, depth)
                e_tv, e_dp, e_ann = set(st_tv), {k: dict(v) for k, v in st_dp.items()}, set(st_ann)
                _walk(st.orelse, True, e_tv, e_dp, e_ann, out_rm, out_any, depth)
                tv.clear(); tv.update((b_tv & e_tv) | (((b_tv - st_tv) - st_ann) if not st.orelse else set()))
                ann.update(b_ann | e_ann)
                dp.clear()
                for k in set(b_dp) | set(e_dp):
                    md = dict(e_dp.get(k, {}))
                    for pk, pv in b_dp.get(k, {}).items(): md[pk] = (md[pk] and pv) if pk in md else pv
                    dp[k] = md
            elif isinstance(st, (ast.For, ast.While)):
                if isinstance(st, ast.For) and _expr_tainted(st.iter, tv, dp):
                    for n in ast.walk(st.target):
                        if isinstance(n, ast.Name): tv.add(n.id)
                _walk(st.body, True, tv, dp, ann, out_rm, out_any, depth); _walk(st.orelse, True, tv, dp, ann, out_rm, out_any, depth)
            elif isinstance(st, ast.With): _walk(st.body, in_br, tv, dp, ann, out_rm, out_any, depth)
            elif isinstance(st, ast.Try):
                _walk(st.body, True, tv, dp, ann, out_rm, out_any, depth)
                for h in st.handlers: _walk(h.body, True, tv, dp, ann, out_rm, out_any, depth)
                _walk(st.orelse, True, tv, dp, ann, out_rm, out_any, depth); _walk(st.finalbody, True, tv, dp, ann, out_rm, out_any, depth)
            elif isinstance(st, ast.Return) and st.value is not None:
                rm, is_t = _eval_ret(st.value, tv, dp, depth)
                out_any[0] = out_any[0] or is_t
                for kp, v_t in rm.items():
                    if kp == "": out_any[0] = out_any[0] or v_t
                    else: out_rm[kp] = (out_rm[kp] and v_t) if kp in out_rm else v_t

    any_box = [False]
    _walk(fn.body, False, tainted_vars, dict_var_paths, assigned_non_none, ret_paths, any_box)
    return ret_paths, any_box[0]


def _scalar_conflicts_all(claimed: Any, host_vals: Sequence[Any]) -> bool:
    if not host_vals: return False
    for hv in host_vals:
        if isinstance(claimed, bool) or isinstance(hv, bool):
            if isinstance(claimed, bool) and isinstance(hv, bool) and claimed == hv: return False
        elif isinstance(claimed, (int, float)) and isinstance(hv, (int, float)):
            if abs(float(claimed) - float(hv)) <= 1e-3: return False
        elif isinstance(claimed, str) and isinstance(hv, str) and claimed.strip() == hv.strip(): return False
    return True


def _number_traceable_to_receipts(val: float, nums: Sequence[float]) -> bool:
    if any(abs(val - a) <= 1e-3 for a in nums): return True
    capped = list(nums[:40])
    return any(any(abs(val - c) <= 1e-3 for c in (a + b, a - b, b - a, 0.5 * (a + b), abs(a - b))) for i, a in enumerate(capped) for b in capped[i:])


def classify_probe_finding_provenance(
    *, probe_source: str, finding: Mapping[str, Any], mcp_trace: Sequence[Mapping[str, Any]], task_id: str, seed: int = 0,
) -> dict[str, Any]:
    """Separate verified host receipts, traceable derived values, generator hypotheses, contradictions, and unresolved calls (`sira-pef`)."""
    host_obs, unresolved, cursors, key_vals, rec_strs, rec_nums, verified_tools = [], [], [], {}, set(), [], set()
    had_refusal_or_block = had_positive_ok = False
    for step in mcp_trace:
        if not isinstance(step, Mapping): continue
        tname, state_s = str(step.get("action") or "").strip(), str(step.get("state") or "").strip()
        pp = step.get("probe_payload") if isinstance(step.get("probe_payload"), Mapping) else (step.get("host_result") if isinstance(step.get("host_result"), Mapping) else {})
        st_low, dec_low, details = str(pp.get("status") or "").strip().lower(), str(pp.get("decision") or "").strip().lower(), pp
        if tname == "preview_motion" and pp.get("ok") is True and st_low == "done" and not dec_low and isinstance(pp.get("swept_clearance"), Mapping):
            details, dec_low = pp["swept_clearance"], str(pp["swept_clearance"].get("decision") or "").strip().lower()
        is_bad_state = (state_s in ("CONTRACT_VIOLATION", "outcome_unconfirmed") or state_s.upper().startswith("UNKNOWN")
                        or bool(step.get("output_contract_violation")) or st_low in _UNRESOLVED_TRACE_STATUSES or dec_low in _UNRESOLVED_TRACE_STATUSES)
        if is_bad_state:
            unresolved.append({"task_id": task_id, "seed": int(seed), "step": step.get("step"), "tool": tname, "state": state_s, "status": dec_low if dec_low in _UNRESOLVED_TRACE_STATUSES else st_low or "unresolved", "reason": step.get("output_contract_violation") or details.get("reason") or state_s})
            if details is not pp and not step.get("output_contract_violation"):
                unresolved[-1].update({key: details[key] for key in ("scene_cursor", "safe_travel_distance_m", "first_unobserved_path_distance_m") if details.get(key) is not None})
            hint = details.get("reobservation_hint")
            if isinstance(hint, Mapping) and not step.get("output_contract_violation") and state_s.lower() in ("done", "unknown") and "unknown" in (st_low, dec_low):
                recovery = {k: hint[k][:140] for k in ("target_entity_id", "recommended_camera_id", "recommended_camera_role") if isinstance(hint.get(k), str) and hint[k]}
                if recovery: unresolved[-1]["reobservation_hint"] = recovery
            continue
        verified_tools.add(tname)
        cur = details.get("cursor") or details.get("scene_cursor")
        if isinstance(cur, Mapping): cursors.append(dict(cur))
        if st_low == "limit_refusal" or state_s.startswith("LIMIT_REFUSAL") or pp.get("ok") is False or dec_low == "blocked": had_refusal_or_block = True
        elif pp.get("ok") is True or dec_low in ("clear", "ok", "ready"): had_positive_ok = True
        _collect_receipt_leaves(pp, key_vals, rec_strs, rec_nums); rec_strs.add(tname)
        host_obs.append({"task_id": task_id, "seed": int(seed), "step": step.get("step"), "tool": tname, "state": state_s, "cursor": dict(cur) if isinstance(cur, Mapping) else None,
                         "scope": "embodiment_or_episode_proprioception" if tname == "get_robot_state" else "episode_transient", "requires_reconfirmation_across_episodes": True, "receipt": dict(pp)})
    ret_val = finding.get("return_value")
    derived, hypotheses, contradicted = {}, {}, {}
    probe_failed = bool(finding.get("runtime_error")) or not bool(finding.get("ast_compliant", True)) or bool(finding.get("output_contract_violations"))
    if ret_val is not None:
        tainted_paths, any_ret_tainted = _probe_ast_tainted_return_paths(probe_source, verified_tools)
        _probe_env_statuses = frozenset({"completed", "paused_for_operator", "done", "ok"})

        def _classify_node(val_map: Mapping[str, Any], prefix: str, parent_tainted: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            d_out, h_out, c_out = {}, {}, {}
            for raw_k, v in val_map.items():
                k = str(raw_k); p = f"{prefix}.{k}" if prefix else k
                if probe_failed or not host_obs: h_out[k] = v; continue
                hit_t = _lookup_tainted_path(p, tainted_paths)
                node_tainted = hit_t if hit_t is not None else parent_tainted
                if isinstance(v, Mapping):
                    sub_d, sub_h, sub_c = _classify_node(v, p, node_tainted)
                    if sub_d: d_out[k] = sub_d
                    if sub_h: h_out[k] = sub_h
                    if sub_c: c_out[k] = sub_c
                    continue
                is_env_status = not prefix and k == "status" and isinstance(v, str) and v in _probe_env_statuses
                if not node_tainted and not is_env_status and k in key_vals and isinstance(v, (bool, int, float, str)) and _scalar_conflicts_all(v, key_vals[k]):
                    c_out[k] = {"claimed": v, "host_receipt_values": key_vals[k]}; continue
                if not node_tainted and had_refusal_or_block and not had_positive_ok and v is True and k.lower() in _POSITIVE_CLAIM_KEYS:
                    c_out[k] = {"claimed": v, "reason": "contradicts_host_refusal_or_blocked_receipt"}; continue
                v_kv: dict[str, list[Any]] = {}; v_strs: set[str] = set(); v_nums: list[float] = []
                _collect_receipt_leaves(v, v_kv, v_strs, v_nums)
                has_ungrounded_str = False if isinstance(v, bool) else any(s not in rec_strs for s in v_strs)
                is_tainted = node_tainted or (any_ret_tainted and p == "_return")
                nums_ok = all(_number_traceable_to_receipts(n, rec_nums) for n in v_nums) if v_nums else bool(v_strs or isinstance(v, bool))
                if not has_ungrounded_str and (is_tainted or (hit_t is None and nums_ok and (v_nums or v_strs))): d_out[k] = v
                else: h_out[k] = v
            return d_out, h_out, c_out

        derived, hypotheses, contradicted = _classify_node(ret_val if isinstance(ret_val, Mapping) else {"_return": ret_val}, "")

    return {
        "episode_scope": {"task_id": task_id, "seed": int(seed), "cursors": cursors[:4], "transient_scene_values_require_live_reconfirmation": True},
        "source_tools": sorted(verified_tools), "host_observations": host_obs, "trace_derived_values": derived,
        "unverified_probe_hypotheses": hypotheses, "contradicted_probe_claims": contradicted, "unresolved_observations": unresolved,
    }


_VISIBILITY_GAP_DECISIONS: frozenset[str] = frozenset(
    {"unknown", "unavailable", "insufficient_observability", "stale", "outcome_unconfirmed"}
)
_BLOCKED_DECISIONS: frozenset[str] = frozenset({"blocked", "limit_refusal", "refused"})


def _observed_motion_windows(
    trace: Sequence[Mapping[str, Any]], initial_cursor: Mapping[str, Any] | None = None,
    terminal_cursor: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Bind candidate entity/arm selectors to measured cursors bracketing one recorded arm motion."""
    from .self_audit import extract_step_outcome_projection

    cursor = initial_cursor
    selected = {}
    closed_on = {}
    pending = []
    windows = []
    for step in [*trace, {"outcome": {"cursor": terminal_cursor, "cursor_source": "step_receipt"}}]:
        args = step.get("arguments") or {}
        tool = step.get("action")
        outcome = extract_step_outcome_projection(step)
        current = outcome.get("cursor") if outcome.get("cursor_source") == "step_receipt" else None
        if isinstance(current, Mapping):
            for entity, arm, before in pending:
                if (before.get("scene_id") and before.get("scene_id") == current.get("scene_id")
                        and before.get("epoch") == current.get("epoch") and type(before.get("revision")) is int
                        and type(current.get("revision")) is int and before["revision"] < current["revision"]):
                    windows.append({"entity_id": entity, "effector_id": arm,
                                    "before_cursor": dict(before), "after_cursor": dict(current)})
            pending.clear()
            cursor = current
        if tool == "es_query_affordances" and args.get("arm") and args.get("entity_id"):
            selected[args["arm"]] = args["entity_id"]
        if tool == "preview_motion" and args.get("arm") and args.get("held_entity_id"):
            selected[args["arm"]] = args["held_entity_id"]
        if tool == "set_gripper" and args.get("arm"):
            arm = args["arm"]
            closing = args.get("preset") in ("close", "pinch", "wrap") or args.get("open_ratio") == 0
            if closing and step.get("state") == "done" and arm in selected:
                closed_on[arm] = selected[arm]
            else:
                closed_on.pop(arm, None)
        if tool == "move_arms" and step.get("state") == "done" and isinstance(cursor, Mapping):
            # A pregrasp approach can legitimately move while the target stays still.
            # Only motion following a target-associated closure tests retention.
            pending = [(closed_on[arm], arm, cursor) for arm in (args.get("waypoints_by_arm") or {}) if arm in closed_on]
            cursor = None  # A second motion needs its own intervening observation.
        elif step.get("read_only") is False:
            pending.clear()
            cursor = None
    return windows


def _motion_verdict_tools(missing: Sequence[Mapping[str, Any]]) -> set[str]:
    tools = {item.get("tool") for item in missing}
    if "preview_motion" in tools:
        return {"preview_motion"}  # Includes live-start pose and driver feasibility.
    return tools.intersection({"es_check_swept_clearance", "es_check_whole_arm_clearance"})


def probe_contact_request_scope(engine, evidence, snapshot, previous, save, wire):
    """A single dev-only control for a mode-specific ES unknown, never permission to change parts."""
    from .sandbox import ExecutionAbortedError, GovernedMcpProxy
    cfg, world = engine.objective.slos, engine.world
    if (not cfg.enable_discriminative_probe or sum(bool(p.get("probe_executed")) for p in previous) >= cfg.max_discriminative_probes
            or any(p.get("kind") == "contact_request_scope" for p in previous) or evidence.split_kind != "seen_dev"
            or evidence.infra_failure or evidence.runtime_error or evidence.physical_steps or evidence.non_readonly_calls
            or evidence.attribution.get("code") != "decision_unknown" or not snapshot.get("identity_verified")
            or world.episode_generation != snapshot.get("episode_generation") or not evidence.mcp_trace):
        return None
    last, pause = evidence.mcp_trace[-1], evidence.return_value or {}
    args, out = last.get("arguments") or {}, last.get("outcome") or {}
    mode, entity, cursor = args.get("contact_mode"), args.get("entity_id"), out.get("cursor")
    if (last.get("action") != "es_query_affordances" or last.get("read_only") is not True or not entity or not args.get("arm")
            or not mode or mode == "auto" or not isinstance(pause, Mapping) or pause.get("status") != "paused_for_operator"
            or entity != pause.get("blocked_entity_id") or entity != out.get("entity_id") or not cursor
            or cursor != pause.get("scene_cursor") or out.get("decision") != "unknown" or out.get("freshness_status") != "fresh"
            or out.get("cursor_source") != "step_receipt" or not str(out.get("source", "")).startswith("evidencescene_")
            or (out.get("reobservation_hint") or {}).get("target_entity_id") != entity):
        return None
    summaries = [s for s in evidence.mcp_trace if s.get("action") == "es_get_scene_summary" and (s.get("outcome") or {}).get("cursor") == cursor]
    observed = (summaries[-1].get("spatial_entities") or {}).get(entity, {}) if summaries else {}
    if observed.get("visibility") != "verified" or observed.get("label_ambiguity") is not False:
        return None
    tool = next((t for t in world.policy_tools() if t.get("name") == last["action"]), {})
    modes = (tool.get("inputSchema", {}).get("properties", {}).get("contact_mode") or {}).get("enum") or ()
    if tool.get("annotations", {}).get("readOnlyHint") is not True or "auto" not in modes or mode not in modes:
        return None
    control = {**args, "contact_mode": "auto"}
    if any(s.get("action") == last["action"] and s.get("arguments") == control and (s.get("outcome") or {}).get("cursor") == cursor for s in evidence.mcp_trace):
        return None
    proxy = GovernedMcpProxy(world.mcp_client, [tool], journal_path=engine.runtime.journal_path, run_tag=evidence.evidence_id,
                             max_calls=1, capture_probe_results=True, on_wire=wire, cancel_token=engine._cancel_token)
    row = {"kind": "contact_request_scope", "probe_executed": True, "target_evidence_id": evidence.evidence_id,
           "target_candidate_skill_sha256": evidence.skill_sha256, "task_id": evidence.task_id, "seed": evidence.seed,
           "episode_generation": snapshot["episode_generation"], "instruction": snapshot["instruction"], "original_arguments": args,
           "arguments": control, "cursor": cursor, "resolution_status": "remains_unresolved"}
    try:
        payload = getattr(proxy, last["action"])(**control)
        best = payload.get("best_proposal") or {}
        local = best.get("approach_clearance") or {}
        if (world.episode_generation == row["episode_generation"] and payload.get("entity_id") == entity and payload.get("cursor") == cursor
                and payload.get("source") == out["source"] and payload.get("freshness_status") == "fresh" and payload.get("status") == "ready"
                and best.get("ik_feasible") is True and best.get("candidate_id") and not proxy.output_contract_violations
                and local.get("decision") == "clear" and local.get("scene_cursor") == cursor and local.get("candidate_id") == best["candidate_id"]):
            row.update(resolution_status="alternative_contact_observed", candidate_id=best["candidate_id"], target_part=best.get("target_part"),
                       instruction_compatibility="unverified", transit_clearance="unverified")
    except ExecutionAbortedError:
        raise
    except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
        row["error"] = str(exc)
    row["mcp_trace"] = proxy.trace
    previous.append(row)
    save("contact-request-scope-" + evidence.evidence_id, row)
    if row["resolution_status"] == "alternative_contact_observed":
        return {"layer": "control", "code": "contact_request_specific_uncertainty", "recommended_owner": "runtime_resolution",
                "auto_repair_eligible": False, "summary": "A same-episode alternative mode produced a local candidate. "
                "Compatibility with the instruction, original contact mode and transit remain unverified."}
    return None


def _target_observations(evidence, entity):
    """Categorical owner observations; new calls, revisions, raw coordinates and ticks confer no credit."""
    facts = set()
    for step in evidence.mcp_trace:
        out = step.get("outcome") or {}
        if not (step.get("read_only") is True and out.get("cursor_source") == "step_receipt"
                and out.get("freshness_status") == "fresh" and out.get("cursor")):
            continue
        item = (step.get("spatial_entities") or {}).get(entity) or {}
        if item and str(out.get("source", "")).startswith("evidencescene_"):
            facts.add(canonical(["entity", item.get("visibility"), item.get("label_ambiguity"), sorted(item.get("observing_camera_ids") or ())]))
        if out.get("entity_id") == entity and (step.get("arguments") or {}).get("entity_id") == entity:
            facts.add(canonical([step.get("action"), out.get("decision"), out.get("reason"), out.get("verdict_field")]))
    return facts


class ScopedRepairHistory:
    """Workspace-local development failures; records carry no executable source or verifier credit."""
    def __init__(self, traces, save, instruction, objective):
        self.traces, self.save = traces, save
        self.inputs, self._tie_counts = {}, {}
        self.charter = digest([instruction, objective.charter_id, objective.envelope.to_dict(), objective.hard_invariants.to_dict()])

    def _key(self, ev, path):
        return {"charter": self.charter, "split": ev.split_kind, "case": [ev.task_id, ev.seed], "parent_sha256": ev.skill_sha256,
                "contract": digest(ev.world_contract), "path": path, "fault": ev.attribution.get("code"),
                "entity": (ev.return_value or {}).get("blocked_entity_id") if isinstance(ev.return_value, Mapping) else None}

    def record_tie(self, parent, child, scope, source):
        if (not scope or not parent or parent.split_kind != "seen_dev" or child.split_kind != "seen_dev"
                or (parent.task_id, parent.seed, parent.world_contract) != (child.task_id, child.seed, child.world_contract)
                or not isinstance(child.return_value, Mapping) or child.task_passed or child.infra_failure):
            return False
        key = self._key(parent, scope)
        successors = analyze_policy_subroutines(source, (child.attribution.get("code"),), return_value=child.return_value).get("suspect_subroutines") or []
        events = [s for s in child.mcp_trace if s.get("read_only") and (s.get("outcome") or {}).get("cursor") and (s.get("outcome") or {}).get("cursor_source") == "step_receipt"
                  and (s.get("outcome") or {}).get("decision") in ("unknown", "blocked", "limit_refusal")]
        if (child.attribution.get("code") == key["fault"] or len(successors) != 1 or successors[0] == scope or not events
                or not key["entity"] or not (baseline := _target_observations(parent, key["entity"]))):
            return False
        observed = set(_target_observations(child, key["entity"]))
        row = events[0]
        note = {"key":key, "tested_inputs": self.inputs.get(digest(key), sorted(baseline)), "child_facts": sorted(observed),
                "parent_receipt": parent.evidence_id, "successor_receipt": child.evidence_id, "successor_sha256": child.skill_sha256,
                "successor_scope":successors[0], "successor_fault":child.attribution.get("code"),
                "observation":{k:row["outcome"].get(k) for k in ("tool","step","cursor","decision","reason")}}
        self.save("scoped-repair-" + digest(key)[:26], note)
        return True

    def should_broaden(self, parent, child, scope, source):
        if not scope or not parent or not child or child.task_passed or child.infra_failure:
            return None
        tkey = (parent.skill_sha256, str(scope))
        self._tie_counts[tkey] = self._tie_counts.get(tkey, 0) + 1
        p_code, c_code = str((parent.attribution or {}).get("code") or ""), str((child.attribution or {}).get("code") or "")
        subs = analyze_policy_subroutines(source, (c_code,), return_value=child.return_value).get("suspect_subroutines") or []
        summary = str((child.attribution or {}).get("summary") or "")[:220]
        if (c_code and c_code != p_code) or (bool(subs) and scope not in subs):
            return f"scoped repair of {scope} exposed downstream {c_code or 'failure'} ({summary}); broadening next repair to full policy."
        if self._tie_counts[tkey] >= 1:
            return f"scoped repair of {scope} made no verifiable progress ({c_code or 'failure'}: {summary}); broadening next repair to full policy."
        return None

    def _bound_receipts(self, note, key):
        for ref, sha in (("parent_receipt", key["parent_sha256"]), ("successor_receipt", note.get("successor_sha256"))):
            eid = note.get(ref)
            if not isinstance(eid, str) or not eid or Path(eid).name != eid:
                return False
            doc = json.loads((self.traces.recordings_dir / f"sira-evidence-{eid}.json").read_text())
            if (not isinstance(doc, dict) or doc.get("evidence_id") != eid or doc.get("split_kind") != "seen_dev" or doc.get("skill_sha256") != sha
                    or [doc.get("task_id"), doc.get("seed")] != key["case"] or digest(doc.get("world_contract")) != key["contract"]):
                return False
        return True

    def previous(self, parent, scope, probes, findings=()):
        if not parent or parent.split_kind != "seen_dev" or not scope:
            return None
        key = self._key(parent, scope)
        notes = []
        for path in self.traces.recordings_dir.glob("scoped-repair-" + digest(key)[:26] + "--*.json"):
            try:
                note = json.loads(path.read_text())
                if (isinstance(note, dict) and note.get("split_kind") == "seen_dev" and note.get("key") == key
                        and self._bound_receipts(note, key)):
                    notes.append(note)
            except (OSError, ValueError):
                continue
        facts = _target_observations(parent, key["entity"])
        if not facts:
            return None
        for finding in findings:
            for obs in finding.get("host_observations", ()):
                receipt = obs.get("receipt") or {}
                if ([obs.get("task_id"), obs.get("seed")] == key["case"] and receipt.get("entity_id") == key["entity"]
                        and obs.get("cursor") and receipt.get("cursor") == obs["cursor"] and receipt.get("freshness_status") == "fresh"):
                    facts.add(canonical(["probe", obs.get("tool"), receipt.get("decision"), receipt.get("reason"), receipt.get("contact_mode")]))
        for p in probes:
            if p.get("target_evidence_id") == parent.evidence_id and p.get("supported_hypothesis_id"):
                facts.add(canonical(["discriminated", p["supported_hypothesis_id"], p.get("selected_decision"),
                                     [(o.get("tool"), o.get("request_sha256"), o.get("decision")) for o in p.get("observed_projections", ())]]))
        for note in notes:
            facts.update(note["child_facts"])
        self.inputs[digest(key)] = sorted(facts)
        if notes:
            repeated = [n for n in notes if facts == set(n["tested_inputs"])]
            last = max(repeated or notes, key=lambda n: str(n.get("recorded_utc")))
            return {"repeat": bool(repeated), "new_observations": sorted(facts - set(last["tested_inputs"])), **{k:last.get(k) for k in ("parent_receipt", "successor_receipt", "successor_sha256",
                    "successor_scope", "successor_fault", "observation")}}
        return None


def _stationary_clearance_witness(evidence):
    """Compare actual dev receipts only when a bound target had no certified initial travel."""
    ev = evidence if isinstance(evidence, Mapping) else evidence.to_dict()
    ret = ev.get("return_value") or {}
    if not isinstance(ret, Mapping) or ev.get("split_kind") != "seen_dev" or ev.get("task_passed"):
        return None
    target, cursor = ret.get("blocked_entity_id"), ret.get("scene_cursor")
    if not target or not isinstance(cursor, Mapping) or not all(k in cursor for k in ("scene_id", "epoch", "revision")):
        return None
    facts = set()
    bound = previewed = calibrated = False
    for row in ev.get("mcp_trace", ()):
        tool, out, args = row.get("action"), row.get("outcome") or {}, row.get("arguments") or {}
        stamp = out.get("cursor") or {}
        if tool in ("set_gripper", "es_observe_roi"):
            try:
                measured = out.get("observed_roi") or json.loads(row.get("result_preview") or "{}")
            except (TypeError, ValueError):
                return None
            if not isinstance(measured, Mapping):
                return None
        if tool == "hold" and row.get("read_only") is False and out.get("decision") == "done":
            continue
        if row.get("read_only") is not True:
            if (tool != "set_gripper" or out.get("decision") != "done" or row.get("read_only") is not False
                    or args.get("open_ratio") != 1 or (measured.get("telemetry") or {}).get("gripper_completion") != "target_reached"):
                return None
            facts.add(canonical(["gripper", {k: v for k, v in args.items() if k != "command_id"}]))
        elif tool == "get_robot_state":
            if out.get("camera_pose_fingerprint"):
                calibrated = True
                facts.add(canonical(["camera_pose", out["camera_pose_fingerprint"]]))
        elif (out.get("cursor_source") != "step_receipt" or
              any(stamp.get(k) != cursor[k] for k in ("scene_id", "epoch"))):
            return None
        elif tool == "preview_motion":
            if (out.get("verdict_field") != "swept_clearance" or out.get("decision") not in ("blocked", "unknown", "limit_refusal")
                    or out.get("safe_travel_distance_m") != 0 or out.get("safe_travel_fraction") != 0):
                return None
            previewed = True
            facts.add(canonical(["preview", args.get("arm"), out.get("decision"), None if out.get("decision") == "limit_refusal" else out.get("reason"),
                                 out.get("blocking_entity_id"), out.get("first_blocking_xyz_m")]))
        elif (out.get("freshness_status") != "fresh" or not (str(out.get("source", "")).startswith("evidencescene_")
              or (tool == "es_query_affordances" and out.get("verdict_field") == "approach_clearance"
                  and (out.get("aperture_evidence") or {}).get("cursor") == stamp))):
            return None
        elif tool == "es_get_scene_summary":
            for eid, obs in (row.get("spatial_entities") or {}).items():
                if obs.get("visibility") == "verified":
                    bound |= eid == target and stamp == cursor and obs.get("label_ambiguity") is False
                    facts.add(canonical(["entity", eid, obs.get("center_xyz_m"), obs.get("label_ambiguity"), obs.get("observing_camera_ids")]))
        elif tool == "es_query_affordances":
            facts.add(canonical(["affordance", out.get("entity_id"), out.get("decision"), out.get("reason"), args.get("contact_mode"),
                                 {k: v for k, v in (out.get("aperture_evidence") or {}).items() if k != "cursor"}]))
        elif tool == "es_observe_roi" and out.get("decision") == "ok":
            fraction = measured.get("valid_depth_fraction")
            if measured.get("camera_id") != args.get("camera") or type(fraction) not in (int, float) or not 0 < fraction <= 1:
                return None
            if not measured.get("camera_id"):
                return None
            facts.add(canonical(["view", measured["camera_id"], measured.get("depth_quantiles_m"), measured.get("verified_entity_set_sha256")]))
        else:
            return None
    tier = (ev.get("world_contract") or {}).get("evidence_source")
    if not bound or not previewed or (not calibrated and tier not in ("fixture", "simulator")):
        return None
    case = (ev.get("task_id"), ev.get("seed"), (ev.get("world_contract") or {}).get("mcp_tools_sha256"),
            target, cursor["scene_id"], ev.get("score_100"))
    return case, facts, ev["evidence_id"]


def _norm_roi_bbox(raw_bbox: Any, image_hw: Any) -> tuple[float, float, float, float] | None | str:
    if raw_bbox is None:
        return None
    if not isinstance(raw_bbox, Sequence) or isinstance(raw_bbox, (str, bytes)) or len(raw_bbox) < 4:
        return "invalid"
    try:
        x0, y0, x1, y1 = (float(raw_bbox[i]) for i in range(4))
    except (TypeError, ValueError):
        return "invalid"
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        return "invalid"
    if isinstance(image_hw, Sequence) and not isinstance(image_hw, (str, bytes)) and len(image_hw) >= 2:
        try:
            h, w = float(image_hw[0]), float(image_hw[1])
            if h > 0 and w > 0 and x0 <= 1.0 and y0 <= 1.0 and x1 >= w - 1.0 and y1 >= h - 1.0:
                return None
        except (TypeError, ValueError):
            pass
    return (x0, y0, x1, y1)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return (inter / union) if union > 0.0 else 0.0


def _roi_subsumed(new_r: Mapping[str, Any], seen_rois: Sequence[Mapping[str, Any]]) -> bool:
    for old_r in seen_rois:
        if any(new_r[k] != old_r[k] for k in ("cam", "target_eid", "decision", "observability", "shape_status", "shape_reason", "shape_summary", "dominant_color", "symbol_readout", "ent_sha")):
            continue
        nb, ob = new_r["bbox"], old_r["bbox"]
        if (nb is None) != (ob is None) or (nb is not None and _bbox_iou(nb, ob) < 0.80):
            continue
        if any((new_r[k] is None) != (old_r[k] is None) or (new_r[k] is not None and abs(new_r[k] - old_r[k]) > tol)
               for k, tol in (("vdf", 0.05), ("p50", 0.015), ("p10", 0.025), ("p90", 0.025))):
            continue
        return True
    return False


def _zero_actuation_pause_witness(evidence):
    """Build host-verified evidence witness for read-only zero-actuation pauses (`sira-0pd`)."""
    ev = evidence if isinstance(evidence, Mapping) else evidence.to_dict()
    ret = ev.get("return_value")
    if (ev.get("split_kind") != "seen_dev" or ev.get("task_passed") or ev.get("infra_failure")
            or ev.get("ast_compliant", True) is not True or ev.get("schema_key_misses") or ev.get("runtime_error")
            or int(ev.get("physical_steps") or 0) != 0 or int(ev.get("non_readonly_calls") or 0) != 0
            or (ev.get("attribution") or {}).get("code") != "zero_actuation_self_block"
            or not isinstance(ret, Mapping)
            or str(ret.get("status") or "").strip().lower() not in ("paused_for_operator", "clarification_required", "awaiting_clarification")):
        return None
    trace = ev.get("mcp_trace") or ()
    if not trace or any(r.get("read_only") is not True for r in trace):
        return None
    facts, rois, scene_id, epoch = set(), [], None, None
    for row in trace:
        tool, out, args = str(row.get("action") or ""), row.get("outcome") or {}, row.get("arguments") or {}
        if tool == "get_robot_state":
            if out.get("camera_pose_fingerprint"): facts.add(canonical(["cam_pose", out["camera_pose_fingerprint"]]))
            continue
        if tool.startswith("es_"):
            stamp = out.get("cursor")
            if (out.get("cursor_source") != "step_receipt" or out.get("freshness_status") != "fresh"
                    or not str(out.get("source") or "").startswith("evidencescene_")
                    or not isinstance(stamp, Mapping) or not isinstance(stamp.get("scene_id"), str)
                    or not stamp["scene_id"].strip() or type(stamp.get("epoch")) is not int or type(stamp.get("revision")) is not int):
                return None
            if scene_id is None: scene_id, epoch = stamp["scene_id"].strip(), stamp["epoch"]
            elif (stamp["scene_id"].strip(), stamp["epoch"]) != (scene_id, epoch): return None
            if tool == "es_get_scene_summary":
                ver = [(eid, obs) for eid, obs in (row.get("spatial_entities") or {}).items() if isinstance(obs, Mapping) and obs.get("visibility") == "verified"]
                facts.add(canonical(["summary", any(not str(e).startswith("obj_") and o.get("label_ambiguity") is False for e, o in ver), any(o.get("label_ambiguity") is True for _, o in ver)]))
            elif tool == "es_observe_roi":
                roi = out.get("observed_roi") if isinstance(out.get("observed_roi"), Mapping) else {}
                cam = roi.get("camera_id") or args.get("camera")
                if not isinstance(cam, str) or not cam: return None
                raw_bbox = roi.get("bbox_px") if roi.get("bbox_px") is not None else args.get("bbox_px")
                bbox = _norm_roi_bbox(raw_bbox, roi.get("image_size_hw"))
                if bbox == "invalid": return None
                raw_eid = args.get("entity_id")
                target_eid = raw_eid.strip() if isinstance(raw_eid, str) and raw_eid.strip() else None
                dq = roi.get("depth_quantiles_m") if isinstance(roi.get("depth_quantiles_m"), Mapping) else {}
                def _opt_f(v: Any) -> float | None:
                    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) else None
                rec = {
                    "cam": cam, "target_eid": target_eid,
                    "bbox": bbox, "decision": out.get("decision"), "observability": roi.get("observability"),
                    "shape_status": roi.get("shape_status"), "shape_reason": roi.get("shape_reason"),
                    "shape_summary": canonical(roi["shape_summary"]) if isinstance(roi.get("shape_summary"), Mapping) else None,
                    "dominant_color": roi.get("dominant_color"),
                    "symbol_readout": canonical(roi["symbol_readout"]) if roi.get("symbol_readout") else None,
                    "ent_sha": roi.get("verified_entity_set_sha256") if (bbox is not None or target_eid is not None) else None,
                    "vdf": _opt_f(roi.get("valid_depth_fraction")),
                    "p10": _opt_f(dq.get("p10")), "p50": _opt_f(dq.get("p50")), "p90": _opt_f(dq.get("p90")),
                }
                if not _roi_subsumed(rec, rois):
                    rois.append(rec)
            else:
                facts.add(canonical(["query", tool, args.get("entity_id"), args.get("contact_mode"), out.get("decision"), out.get("reason")]))
        elif tool == "preview_motion":
            facts.add(canonical(["query", tool, args.get("arm"), None, out.get("decision"), out.get("reason")]))
        else:
            facts.add(canonical(["other", tool, out.get("decision"), out.get("reason")]))
    if scene_id is None or (not facts and not rois):
        return None
    case = (ev.get("task_id"), ev.get("seed"), (ev.get("world_contract") or {}).get("mcp_tools_sha256"), scene_id, ev.get("score_100"))
    return case, (facts, rois), str(ev.get("evidence_id") or "")


def repeated_zero_actuation_pause(evidence, history, objective_results=()):
    witness = _zero_actuation_pause_witness(evidence)
    previous = history.pop("zero_act", None)
    if not witness:
        return None
    case, (facts, rois), evidence_id = witness
    case = (*case, tuple(sorted(objective_results)))
    if previous and case == previous[0] and evidence_id != previous[2]:
        seen_facts, seen_rois, count = set(previous[1][0]), list(previous[1][1]), int(previous[3])
        new_rois = [r for r in rois if not _roi_subsumed(r, seen_rois)]
        if facts <= seen_facts and not new_rois and count >= 2:
            history["zero_act"] = (case, (seen_facts, seen_rois), evidence_id, count + 1)
            return {"previous_evidence_id": previous[2], "evidence_id": evidence_id,
                    "reason": "Zero-actuation pause repeated without materially new verified observation evidence."}
        history["zero_act"] = (case, (seen_facts | facts, [*seen_rois, *new_rois]), evidence_id, count + 1)
        return None
    history["zero_act"] = (case, (set(facts), list(rois)), evidence_id, 1)
    return None


def repeated_stationary_clearance(evidence, history, objective_results=()):
    witness = _stationary_clearance_witness(evidence)
    previous = history.pop("last", None)
    if witness:
        history.pop("zero_act", None)
        case, facts, evidence_id = witness
        case = (*case, tuple(sorted(objective_results)))
        history["last"] = case, facts, evidence_id
        if previous and case == previous[0] and evidence_id != previous[2] and facts <= previous[1]:
            return {"previous_evidence_id": previous[2], "evidence_id": evidence_id, "entity_id": case[3],
                    "reason": "Diagnostic probe budget exhausted; the stationary target has no newly certified travel or observation."}
        return None
    return repeated_zero_actuation_pause(evidence, history, objective_results)


def _typed_terminal_refusal(trace: Sequence[Mapping[str, Any]], ev_d: Mapping[str, Any]) -> dict[str, Any] | None:
    """A typed, already-reconciled host refusal that ended the episode (sira-zgu, case M).

    The refusal IS the immediate, offline-repairable failure: a read-only spatial probe cannot diagnose the cause of
    a known local safeguard, so routing it to a visibility/geometry discriminator halts the run with zero repairs.
    Only a refusal that dispatched nothing, needs no reconciliation and that the policy itself paused on qualifies:
    an unreconciled command keeps Path 0, and a genuine spatial unknown keeps its normal hypotheses.
    """
    from .self_audit import _extract_refusal_evidence

    rows = [r for r in trace if isinstance(r, Mapping) and not r.get("read_only", False)]
    if not rows:
        return None
    last = rows[-1]
    ev = _extract_refusal_evidence(last)
    if not ev or ev.get("requires_reconciliation") is not False or ev.get("physical_steps") != 0:
        return None
    ret = ev_d.get("return_value") if isinstance(ev_d.get("return_value"), Mapping) else {}
    if str(ret.get("status") or "") not in ("paused_for_operator", "clarification_required", "awaiting_clarification"):
        return None
    if ev["violated_limit"] not in str(ret.get("summary") or ""):
        return None
    return {"tool": str(last.get("action") or ""), "step": int(last.get("step") or 0), **ev, "repair_target": "policy_source"}


def build_failure_hypothesis_ledger(
    evidence: Mapping[str, Any] | Any,
    policy_tools: Sequence[Mapping[str, Any]],
    *, initial_cursor: Mapping[str, Any] | None = None, terminal_cursor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Group failure outcomes into excluded blocked candidates vs visibility gaps & competing hypotheses (`sira-zgu`)."""
    from .self_audit import build_causal_episode_digest, build_target_evidence, extract_step_outcome_projection

    ev_d = evidence.to_dict() if hasattr(evidence, "to_dict") else (dict(evidence) if isinstance(evidence, Mapping) else dict(getattr(evidence, "__dict__", {}) or {}))
    ev_id, cd, trace = str(ev_d.get("evidence_id") or ""), dict(ev_d.get("causal_digest") or {}), list(ev_d.get("mcp_trace") or ())
    rec_ref = f"sira-evidence-{ev_id}.json" if ev_id else None
    if not cd.get("decision_outcomes") and trace:
        cd = build_causal_episode_digest(trace, return_value=ev_d.get("return_value"), verify_result=ev_d.get("verifier_result"), schema_key_misses=ev_d.get("schema_key_misses") or (), receipt_ref=rec_ref, spatial_cursors=ev_d.get("spatial_cursors") or ())
    rec_ref = str(cd.get("receipt_ref") or rec_ref or "")
    outcomes = [o for o in (cd.get("decision_outcomes") or ()) if isinstance(o, Mapping)]
    excluded_candidates: list[dict[str, Any]] = []
    missing_observations: list[dict[str, Any]] = []
    raw_event_count = len(trace) if trace else sum(int(o.get("count") or 0) for o in outcomes)
    for grp in outcomes:
        dec = str(grp.get("decision") or "").strip().lower()
        row = {"tool": grp.get("tool"), "decision": dec, "reason": grp.get("reason"), "count": int(grp.get("count") or 1), "first_step": grp.get("first_step"), "last_step": grp.get("last_step"), "cursor": grp.get("cursor"), "sample": grp.get("sample")}
        if dec in _BLOCKED_DECISIONS: excluded_candidates.append({**row, "solidifiable_as_blocked": True})
        elif dec in _VISIBILITY_GAP_DECISIONS: missing_observations.append({**row, "solidifiable_as_blocked": False, "forbid_obstacle_solidification": True})

    attr = ev_d.get("attribution") if isinstance(ev_d.get("attribution"), Mapping) else {}
    attr_code, schema_misses, act_refs = str(attr.get("code") or ""), list(ev_d.get("schema_key_misses") or ()), list(ev_d.get("actuation_refusals") or ())
    # Hypothesis APPLICABILITY (sira-zgu, cases J/K): arm or camera movement is not evidence of a grasp/release
    # challenge, so the post-engagement family may only be proposed when the episode actually actuated the gripper.
    gripper_actuated = any(str(r.get("action") or "") == "set_gripper" for r in trace)
    # Identity is ambiguous only when NO entity carries an established, verified, non-ambiguous label: one such
    # entity resolves the identity and must not be routed to an unresolved halt (sira-zgu, case J vs K).
    ro_tools = [str(t.get("name")) for t in policy_tools if bool((t.get("annotations") or {}).get("readOnlyHint"))]
    stage_loc = cd.get("stage_localization") if isinstance(cd.get("stage_localization"), Mapping) else {}
    first_stage = stage_loc.get("first_failed_stage")
    first_failed_step = stage_loc.get("first_failed_step") if isinstance(stage_loc.get("first_failed_step"), int) else None
    recovered_stages = {str(s) for s in (stage_loc.get("recovered_stages") or ())}
    hypotheses: list[dict[str, Any]] = []
    disc_tools: list[str] = []
    local_program_fault: dict[str, Any] | None = None
    typed_local_refusal: dict[str, Any] | None = None
    typed_refusal = _typed_terminal_refusal(trace, ev_d)
    # The entity a policy QUERIED and the entity it RETURNED are separate facts (sira-0pd): when the returned target
    # is not one of the queried targets and is not current at the terminal cursor, no root cause is established and
    # a repair would only churn on an identity switch. Contact evidence stays separate either way.
    target_evidence = build_target_evidence(ev_d)
    _returned_view = (target_evidence or {}).get("returned_entity") or {}
    target_mismatch_unresolved = bool(
        target_evidence and target_evidence.get("queried_equals_returned") is False
        and _returned_view.get("identity_status") != "current")
    clearance_disc = {"preview_motion", "es_check_swept_clearance", "es_check_whole_arm_clearance", "es_query_affordances", "es_propose_drop_slots", "es_assess_local_roi_change", "es_observe_local_roi"}
    verify_disc = {"es_verify_relocation", "es_verify_contact", "es_verify_containment", "es_verify_lift_evacuation", "es_verify_separation", "es_verify_tool_tip_clearance", "es_verify_post_action", "es_assess_local_roi_change", "es_query_scene_delta"}
    resolved_upstream_obs: list[dict[str, Any]] = []
    if first_stage == "post_action_verification" or ("feasibility_and_clearance_check" in recovered_stages and int(ev_d.get("physical_steps") or 0) > 0):
        kept_missing: list[dict[str, Any]] = []
        for m_obs in missing_observations:
            m_last = m_obs.get("last_step") if isinstance(m_obs.get("last_step"), int) else 0
            is_up = ("feasibility_and_clearance_check" in recovered_stages and str(m_obs.get("tool") or "") in clearance_disc and (first_failed_step is None or m_last < first_failed_step))
            (resolved_upstream_obs if (is_up or (first_stage == "post_action_verification" and first_failed_step is not None and m_last < first_failed_step)) else kept_missing).append(m_obs)
        missing_observations = kept_missing
    # The witness must belong to the BLOCKED TARGET at the TERMINAL cursor and be the unique current exact match: an
    # unrelated entity or an earlier cursor must not establish identity, and a second exact match makes it ambiguous
    # even when that row falls outside the bounded projection (sira-zgu semantic controls). An episode that still has
    # missing SPATIAL observations is an ordinary visibility/corridor question and keeps its normal hypotheses.
    _ret = ev_d.get("return_value") if isinstance(ev_d.get("return_value"), Mapping) else {}
    _blocked_target = str(_ret.get("blocked_entity_id") or "")
    _ret_status = str(_ret.get("status") or "")
    _terminal_cursor = next((r.get("outcome", {}).get("cursor") for r in reversed(trace)
                             if isinstance(r.get("outcome"), Mapping) and isinstance(r["outcome"].get("cursor"), Mapping)), None)

    def _cur_eq(a: Any, b: Any) -> bool:
        if not isinstance(a, Mapping) or not isinstance(b, Mapping):
            return False
        return all(a.get(k) == b.get(k) for k in ("scene_id", "epoch", "revision"))

    _target_entries = [se for r in trace
                      for eid, se in ((r.get("spatial_entities") or {}).items()
                                      if isinstance(r.get("spatial_entities"), Mapping) else ())
                      if eid == _blocked_target and isinstance(se, Mapping)]
    identity_established = bool(_blocked_target) and any(
        se.get("label_ambiguity") is False and str(se.get("visibility") or "") == "verified"
        and isinstance(se.get("concept_label"), str) and se["concept_label"].strip()
        and _cur_eq(se.get("last_verified_cursor"), _terminal_cursor)
        and int(se.get("exact_label_match_count") or 1) == 1
        for se in _target_entries
    )
    identity_ambiguous = bool(
        _blocked_target and not missing_observations and not gripper_actuated
        and _ret_status in ("paused_for_operator", "clarification_required", "awaiting_clarification")
        and not identity_established
    )
    from .attribution import terminal_affordance_pause
    terminal = terminal_affordance_pause(trace, ev_d.get("return_value")) if not ev_d.get("physical_steps") else None

    historical_missing = []
    if terminal: historical_missing, missing_observations = missing_observations, []
    if bool(ev_d.get("unreconciled_unknown")): probe_decision = "skip_path0_reconciliation_required"
    elif bool(ev_d.get("infra_failure")) or not bool(attr.get("auto_repair_eligible", True)): probe_decision = "skip_path2_system_fault"
    elif (attr_code == "runtime_exception" and bool(attr.get("auto_repair_eligible", True))
          and not missing_observations and not schema_misses and not act_refs
          and bool(ev_d.get("ast_compliant", True))):
        # A directly diagnosed, repairable LOCAL PROGRAM FAULT in an otherwise settled episode (sira-zgu, case H):
        # the observed exception IS the repair target. Deriving engagement/release hypotheses from physical_steps
        # here diverted the run into a spatial probe that then lacked an ordered before/after pair and terminated
        # with zero policy repairs. Pending WAL, infrastructure faults and physical vetoes still take precedence
        # because they are decided above; an episode with missing spatial observations still probes normally.
        probe_decision = "skip_direct_diagnosis_sufficient"
        local_program_fault = {
            "attribution_code": attr_code,
            "error": str(ev_d.get("runtime_error") or attr.get("summary") or "")[:400],
            "repair_target": "policy_source",
            "observed_after_movement": bool(int(ev_d.get("physical_steps") or 0) > 0),
        }
    elif typed_refusal is not None and attr_code == "backend_limit_refusal":
        # A typed, reconciled terminal host refusal is a KNOWN local cause: the measured telemetry and the remedy
        # are already in the receipt, so a spatial discriminator could only stall the run (sira-zgu, case M). The
        # refusal evidence is preserved as the repair target; secondary spatial uncertainty stays visible.
        probe_decision = "skip_direct_diagnosis_sufficient"
        typed_local_refusal = typed_refusal
    elif terminal or (not bool(ev_d.get("ast_compliant", True))) or schema_misses or (act_refs and not missing_observations and attr_code in ("backend_limit_refusal", "schema_key_miss", "ast_sandbox_violation")):
        probe_decision = "skip_direct_diagnosis_sufficient"
    elif target_mismatch_unresolved:
        # The policy named a target it did not query, and that target is not current: the honest disposition is
        # unresolved rather than a probe or a repair built on a switch the evidence does not explain (sira-0pd).
        probe_decision = "unresolved_target_evidence"
    elif identity_ambiguous and not gripper_actuated:
        # A terminal identity pause with no engagement: no read-only probe can supply the missing identity evidence,
        # so the honest disposition is unresolved rather than a probe (or a repair) built on inapplicable hypotheses.
        probe_decision = "unresolved_identity_ambiguity"
    else:
        if missing_observations:
            reasons_seen = sorted({str(m.get("reason") or m.get("decision")) for m in missing_observations})
            m_tools = {str(m.get("tool") or "") for m in missing_observations if m.get("tool")}
            is_corridor = bool(m_tools & clearance_disc) or any(
                str(m.get("reason") or "") in ("out_of_camera_fov", "foreground_occlusion", "robot_self_occlusion") or "corridor" in str(m.get("reason") or "")
                for m in missing_observations
            )
            cand_disc = (m_tools | clearance_disc) if is_corridor else ((m_tools - {"get_robot_state"}) or (set(ro_tools) - {"get_robot_state"}))
            motion_scope = _motion_verdict_tools(missing_observations)
            disc_tools = sorted((motion_scope or cand_disc) & set(ro_tools))
            base_cursors = [dict(m["cursor"]) for m in missing_observations if isinstance(m.get("cursor"), Mapping)]
            hypotheses = [
                {
                    "hypothesis_id": "h1_visibility_or_viewpoint_gap",
                    "explanation": f"Swept corridor or target region is physically free/reachable, but rays lacked visibility ({reasons_seen}).",
                    "expected_observation": "A required query in the predicate certifies the tested candidate as clear.",
                    "decision_if_supported": "repair_in_fov_corridor_or_reobserve",
                    "predicate": {"required_tools": disc_tools, "positive_decisions": ["clear", "verified", "passed", "yes"], "require_target_args": is_corridor, "baseline_cursors": base_cursors},
                },
                {
                    "hypothesis_id": "h2_true_geometric_or_kinematic_obstruction",
                    "explanation": "A re-tested candidate is excluded by a measured obstruction or a kinematic limit; other candidates remain undecided.",
                    "expected_observation": "The required query reports a measured obstruction or a limit refusal for the tested candidates.",
                    "decision_if_supported": "repair_alternate_contact_mode_or_safe_hold",
                    "predicate": {"required_tools": disc_tools, "negative_decisions": sorted(_BLOCKED_DECISIONS), "require_target_args": is_corridor, "baseline_cursors": base_cursors},
                },
            ]
        elif int(ev_d.get("physical_steps") or 0) > 0 and not bool(ev_d.get("task_passed")) and gripper_actuated:
            # Arm or camera movement alone is NOT evidence of a grasp/release challenge (sira-zgu, cases J/K): the
            # post-engagement family is only applicable when the episode actually actuated the gripper.
            disc_tools = sorted(set(ro_tools) & verify_disc)
            if first_stage == "post_action_verification":
                hypotheses = [
                    {
                        "hypothesis_id": "h1_physical_tracking_or_engagement_deficit",
                        "explanation": "Post-actuation measured pose, contact, or object displacement fell short of physical engagement/placement targets.",
                        "expected_observation": "`measured_state` (`eef_poses_by_arm`, `gripper_widths_by_arm`) or spatial `es_verify_*` confirms physical pose/contact error.",
                        "decision_if_supported": "repair_actuation_pose_or_acquisition_geometry",
                        "predicate": {"required_tools": disc_tools, "positive_decisions": ["not_present", "failed", "no"], "require_target_args": True},
                    },
                    {
                        "hypothesis_id": "h2_post_action_check_or_downstream_release_mismatch",
                        "explanation": "Actuation reached physical target (`measured_state` / symmetry-resolved pose matches), but policy post-action check (`jaw_symmetry_period_rad` / tolerance) or terminal release rejected or missed verifier criteria.",
                        "expected_observation": "`measured_state` (`eef_poses_by_arm`, `telemetry`) confirms physical convergence while policy self-check or downstream release/verify diverges.",
                        "decision_if_supported": "repair_post_action_verification_and_continue_execution",
                        "predicate": {"required_tools": disc_tools, "positive_decisions": ["verified", "passed", "yes", "relocated", "contained", "retained"], "require_target_args": True},
                    },
                ]
            else:
                hypotheses = [
                    {
                        "hypothesis_id": "h1_acquisition_or_engagement_miss",
                        "explanation": "Upstream contact/acquisition missed or slipped before target displacement.",
                        "expected_observation": "Read-only state/spatial query shows target unmoved at support or effector width empty/unengaged.",
                        "decision_if_supported": "repair_upstream_acquisition_geometry",
                        "predicate": {"required_tools": disc_tools, "positive_decisions": ["not_present", "failed", "no"], "require_target_args": True},
                    },
                    {
                        "hypothesis_id": "h2_downstream_alignment_or_release_miss",
                        "explanation": "Upstream acquisition succeeded, but downstream goal alignment, clearance, or terminal release missed verifier criteria.",
                        "expected_observation": "Read-only state/spatial query confirms feasible grasp/displacement while destination slot or clearance offset differs.",
                        "decision_if_supported": "repair_downstream_transport_and_release",
                        "predicate": {"required_tools": disc_tools, "positive_decisions": ["verified", "passed", "yes", "relocated", "contained", "retained"], "require_target_args": True},
                    },
                ]
        elif (int(ev_d.get("physical_steps") or 0) == 0 and attr_code == "zero_actuation_self_block"
              and isinstance(ev_d.get("return_value"), Mapping)
              and str(ev_d["return_value"].get("status") or "").strip().lower() in ("paused_for_operator", "clarification_required", "awaiting_clarification")
              and any(str(s.get("action") or "").startswith("es_") for s in trace)):
            disc_tools = sorted(set(ro_tools) & {"es_get_scene_summary", "es_observe_roi", "es_query_affordances", "es_query_pixels", "es_query_precision_feature"})
            if disc_tools:
                hypotheses = [
                    {
                        "hypothesis_id": "h1_unresolved_target_grounding_or_observability",
                        "explanation": "Read-only observations did not establish unique target geometry or affordance readiness; alternate concept queries, bounded ROI crops, or affordance checks are needed.",
                        "expected_observation": "A targeted spatial query returns ready, verified, or clear target geometry or affordance evidence.",
                        "decision_if_supported": "repair_target_grounding_and_actuate",
                        "predicate": {"required_tools": disc_tools, "positive_decisions": ["ready", "verified", "clear"], "require_target_args": True},
                    },
                    {
                        "hypothesis_id": "h2_policy_over_filtering_or_observation_gap",
                        "explanation": "A targeted spatial or affordance query reports a measured block or visibility gap rather than a ready candidate.",
                        "expected_observation": "A targeted spatial query returns blocked or unknown on the queried candidate.",
                        "decision_if_supported": "repair_alternate_observation_or_safe_hold",
                        "predicate": {"required_tools": disc_tools, "negative_decisions": sorted(_BLOCKED_DECISIONS | _VISIBILITY_GAP_DECISIONS), "require_target_args": True},
                    },
                ]
        if not hypotheses:
            probe_decision = "skip_direct_diagnosis_sufficient"
        elif not disc_tools:
            probe_decision = "unresolved_no_discriminative_tool"
        else:
            probe_decision = "eligible_for_discriminative_probe"

    preview_requests = {}
    if "preview_motion" in disc_tools:
        for step in trace:
            args = step.get("arguments") or {}
            if (step.get("action") == "preview_motion" and args.get("arm") and args.get("waypoints_xyz_m")
                    and extract_step_outcome_projection(step).get("decision") == "unknown"):
                preview_requests.setdefault(digest(args), {"step": step.get("step"), "arguments": args})
    sig_payload = {"stage": first_stage, "attr": attr_code, "missing": [(m.get("tool"), m.get("decision"), m.get("reason")) for m in missing_observations], "excluded_n": len(excluded_candidates)}
    windows = _observed_motion_windows(trace, initial_cursor, terminal_cursor) if not missing_observations and "es_query_scene_delta" in disc_tools else []
    return {
        **({"terminal_target": terminal["terminal_target"], "historical_missing_observations": historical_missing} if terminal else {}),
        **({"motion_windows": windows[-12:]} if windows else {}),
        **({"preview_requests": list(preview_requests.values())[:12], "distinct_uncertain_preview_requests": len(preview_requests)} if "preview_motion" in disc_tools else {}),
        "evidence_id": ev_d.get("evidence_id"), "candidate_skill_sha256": ev_d.get("skill_sha256"),
        "receipt_ref": rec_ref or None, "task_id": ev_d.get("task_id"), "seed": ev_d.get("seed"),
        "raw_event_count": raw_event_count, "first_failed_stage": first_stage,
        "excluded_candidates": excluded_candidates, "missing_observations": missing_observations,
        **({"resolved_upstream_observations": resolved_upstream_obs} if resolved_upstream_obs else {}),
        "available_readonly_tools": ro_tools, "discriminative_tools": disc_tools,
        "probe_decision": probe_decision, "hypotheses": hypotheses, "uncertainty_signature": digest(sig_payload)[:16],
        **({"local_program_fault": local_program_fault} if local_program_fault else {}),
        **({"typed_local_refusal": typed_local_refusal} if typed_local_refusal else {}),
        **({"target_evidence": target_evidence} if target_evidence else {}),
    }


def build_discriminative_probe_prompt(*, system_prompt: str, tools_block: str, robo_summary: str, task_instruction: str, task_id: str, seed: int, ledger: Mapping[str, Any]) -> str:
    """Build a bounded read-only `run_probe(mcp)` prompt to discriminate pre-declared failure hypotheses (`sira-zgu`)."""
    return "\n\n".join([
        system_prompt,
        f"## Stage 1 Failure-Triggered Discriminative Probe (`{task_id}`, seed={seed})\n"
        "Write `def run_probe(mcp):` using ONLY mounted read-only tools (max 12 calls) to gather one factual observation "
        "discriminating between the pre-declared competing hypotheses below. Return a concise JSON dict of measured receipts.",
        f"TASK INSTRUCTION: {task_instruction}", tools_block, robo_summary,
        "FAILURE HYPOTHESIS & EVIDENCE LEDGER:\n" + json.dumps(dict(ledger), ensure_ascii=False, indent=2),
    ])


def evaluate_discriminative_probe_outcome(ledger: Mapping[str, Any], probe_finding: Mapping[str, Any], probe_provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Update repair decision strictly from host-verified probe receipts matching predeclared predicates & episode scope (`sira-zgu`)."""
    from .self_audit import extract_step_outcome_projection

    hyps = list(ledger.get("hypotheses") or ())
    h1 = hyps[0] if len(hyps) >= 1 and isinstance(hyps[0], Mapping) else {}
    h2 = hyps[1] if len(hyps) >= 2 and isinstance(hyps[1], Mapping) else {}
    host_obs = list(probe_provenance.get("host_observations") or ())
    verified_steps = {(o.get("step"), o.get("tool")) for o in host_obs}
    raw_trace = [s for s in (probe_finding.get("mcp_trace") or ()) if isinstance(s, Mapping)]
    projs = [extract_step_outcome_projection(s) for s in raw_trace]
    derived = probe_provenance.get("trace_derived_values") if isinstance(probe_provenance.get("trace_derived_values"), Mapping) else {}

    ep_scope = probe_provenance.get("episode_scope") if isinstance(probe_provenance.get("episode_scope"), Mapping) else {}
    exp_tid, exp_seed = ledger.get("task_id"), ledger.get("seed")
    ep_mismatch = (exp_tid is not None and ep_scope.get("task_id") not in (None, exp_tid)) or (exp_seed is not None and ep_scope.get("seed") is not None and int(ep_scope["seed"]) != int(exp_seed))
    pred1 = h1.get("predicate") if isinstance(h1.get("predicate"), Mapping) else {}
    pred2 = h2.get("predicate") if isinstance(h2.get("predicate"), Mapping) else {}
    req_tools = set(pred1.get("required_tools") or ledger.get("discriminative_tools") or ())
    if h1.get("hypothesis_id") == "h1_visibility_or_viewpoint_gap":
        if (motion_scope := _motion_verdict_tools(ledger.get("missing_observations") or ())): req_tools &= motion_scope
    base_cursors = [c for c in (pred1.get("baseline_cursors") or ()) if isinstance(c, Mapping)]
    min_epoch = max((int(c["epoch"]) for c in base_cursors if isinstance(c.get("epoch"), int)), default=None)
    base_scenes = {str(c["scene_id"]) for c in base_cursors if c.get("scene_id")}
    seen_epochs, cursor_conflict = set(), False
    for s_raw, p in zip(raw_trace, projs):
        if str(p.get("decision") or "").lower() in ("conflict", "stale") or (isinstance(s_raw.get("probe_payload"), Mapping) and bool(s_raw["probe_payload"].get("resnapshot_required"))):
            cursor_conflict = True
        if isinstance((cur := p.get("cursor")), Mapping):
            if base_scenes and cur.get("scene_id") and str(cur["scene_id"]) not in base_scenes: cursor_conflict = True
            if isinstance(cur.get("epoch"), int):
                seen_epochs.add(int(cur["epoch"]))
                if min_epoch is not None and int(cur["epoch"]) != min_epoch: cursor_conflict = True
    if len(seen_epochs) > 1: cursor_conflict = True

    matched_previews, sup_h, res_status, unresolved_reason = {}, {}, "remains_unresolved", None
    if ledger.get("probe_decision") != "eligible_for_discriminative_probe" or not req_tools: unresolved_reason = "probe_not_eligible"
    elif ledger.get("terminal_binding") and probe_finding.get("terminal_binding") != ledger["terminal_binding"]: unresolved_reason = "target_terminal_episode_unavailable"
    elif probe_finding.get("runtime_error") or probe_finding.get("ast_compliant") is False: unresolved_reason = "probe_execution_failed"
    elif not host_obs or not projs: unresolved_reason = "no_verified_host_observations"
    elif ep_mismatch: unresolved_reason = "episode_identity_mismatch"
    elif cursor_conflict: unresolved_reason = "temporal_or_cursor_conflict"
    else:
        req_args = bool(pred1.get("require_target_args"))
        pos1 = {str(x).lower() for x in (pred1.get("positive_decisions") or ("clear", "verified", "passed", "yes"))}
        pos2 = {str(x).lower() for x in (pred2.get("positive_decisions") or ())}
        neg2 = {str(x).lower() for x in (pred2.get("negative_decisions") or _BLOCKED_DECISIONS)}
        rel, by_arg = [], {}
        matched_but_unusable = 0
        for s_raw, p in zip(raw_trace, projs):
            tname = str(p.get("tool") or "")
            if tname not in req_tools or (s_raw.get("step"), tname) not in verified_steps or (req_args and not s_raw.get("arguments")):
                # A query the predicate NEEDS that actually ran and answered in this episode, but is not a verified
                # probe host call: that is "executed with insufficient evidence", not "no matching query" (sira-zgu).
                # Only tools the predicate requires are counted, so an absent query still reports no match.
                if tname in req_tools and isinstance(p.get("decision"), str) and str(p.get("decision")).strip():
                    matched_but_unusable += 1
                continue
            if tname == "preview_motion":
                original = next((r for r in ledger.get("preview_requests", ()) if r["arguments"] == s_raw.get("arguments")), None)
                if not original: continue
                matched_previews[s_raw.get("step")] = original["step"]
            akey, d_lc = f"{tname}:{json.dumps(s_raw.get('arguments') or {}, sort_keys=True, default=str)}", str(p.get("decision") or "").lower()
            if tname == "es_query_scene_delta":
                args, actual = (s_raw.get("arguments") or {}), (s_raw.get("probe_payload") or {})
                check, selector = (actual.get("observed_comotion") or {}), (args.get("observed_comotion") or {})
                metrics = check.get("metrics") or {}
                window = {**{k: selector.get(k) for k in ("entity_id", "effector_id")}, **{k: args.get(k) for k in ("before_cursor", "after_cursor")}}
                captures = metrics.get("observation_ids")
                if (window not in ledger.get("motion_windows", ()) or not ledger.get("terminal_binding")
                        or any(actual.get(k) != window[k] for k in ("before_cursor", "after_cursor"))
                        or check.get("cursor") != window["after_cursor"] or any(check.get(k) != window[k] for k in ("entity_id", "effector_id"))
                        or check.get("status") not in ("yes", "no") or check["status"] != metrics.get("observed_comotion")
                        or not isinstance(captures, list) or len(captures) != 2
                        or not all(isinstance(v, str) and v for v in captures) or captures[0] == captures[1]):
                    # The matching query ran and answered, but its verdict is not a usable yes/no (sira-zgu):
                    # that is "executed with insufficient evidence", not "no matching query".
                    matched_but_unusable += 1
                    continue
                d_lc = check["status"]
            rel.append((akey, d_lc))
            slot = by_arg.setdefault(akey, set())
            if d_lc in pos1: slot.add("h1")
            if d_lc in (pos2 or neg2): slot.add("h2")
        if not rel:
            unresolved_reason = ("predicate_matching_observation_insufficient_evidence" if matched_but_unusable
                                 else "no_predicate_matching_observation")
        elif any(len(v) > 1 for v in by_arg.values()): unresolved_reason = "conflicting_predicate_verdicts"
        elif pos2:
            h1_hit, h2_hit = any(d in pos1 for _, d in rel), any(d in pos2 for _, d in rel)
            if h1_hit and not h2_hit and h1: sup_h, res_status = h1, "resolved_h1"
            elif h2_hit and not h1_hit and h2: sup_h, res_status = h2, "resolved_h2"
            else: unresolved_reason = "ambiguous_or_conflicting_verdicts"
        elif any(d in pos1 for _, d in rel) and any(d in neg2 for _, d in rel): unresolved_reason = "conflicting_predicate_verdicts"
        elif any(d in pos1 for _, d in rel) and h1: sup_h, res_status = h1, "resolved_h1"
        elif all(d in neg2 for _, d in rel) and h2: sup_h, res_status = h2, "resolved_h2"
        else: unresolved_reason = "predicate_unsatisfied"

    return {
        "probe_executed": bool(probe_finding), "terminal_binding": probe_finding.get("terminal_binding"),
        "target_evidence_id": ledger.get("evidence_id"), "target_candidate_skill_sha256": ledger.get("candidate_skill_sha256"),
        "target_task_id": ledger.get("task_id"), "target_seed": ledger.get("seed"), "receipt_ref": ledger.get("receipt_ref"),
        "predeclared_hypotheses": hyps, "verified_host_calls": len(host_obs),
        "observed_projections": [
            {"step": p.get("step"), "tool": p.get("tool"), "decision": p.get("decision"), "reason": p.get("reason"), "cursor": p.get("cursor"),
             **({"arm": raw["arguments"].get("arm"), "request_sha256": digest(raw["arguments"]), "matched_baseline_step": matched_previews.get(raw.get("step"))} if p.get("tool") == "preview_motion" and raw.get("arguments") else {})}
            for raw, p in list(zip(raw_trace, projs))[:12]
        ],
        "trace_derived_values": dict(derived), "supported_hypothesis_id": sup_h.get("hypothesis_id"),
        "selected_decision": sup_h.get("decision_if_supported") or "hold_or_preserve_uncertainty",
        "resolution_status": res_status, **({"unresolved_reason": unresolved_reason} if unresolved_reason else {}),
    }


def build_reverted_attempt_witness(
    parent_source: str, parent_evidence: Any, child_source: str, child_evidence: Any,
    *, iter_index: int, why: str, max_chars: int = 2100,
) -> str:
    """Compact parent-vs-child diff & first-divergence trace witness for a reverted/tied Stage-1 attempt (`sira-9qgz`)."""
    import difflib
    def _slim(r: Mapping[str, Any]) -> dict[str, Any]:
        out = r.get("outcome") if isinstance(r.get("outcome"), Mapping) else {}
        return {"step": r.get("step"), "action": r.get("action"), "state": r.get("state"), "decision": out.get("decision", r.get("decision")), "reason": out.get("reason", r.get("reason")), "args": str(r.get("arguments") or "")[:110], "preview": str(r.get("result_preview") or "")[:130]}
    def _key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        out = r.get("outcome") if isinstance(r.get("outcome"), Mapping) else {}
        return (r.get("action"), r.get("state"), out.get("decision", r.get("decision")), out.get("reason", r.get("reason")), json.dumps(r.get("arguments") or {}, sort_keys=True, default=str))
    diff_lines = list(difflib.unified_diff((parent_source or "").splitlines(), (child_source or "").splitlines(), n=1))[2:]
    diff_txt = "\n".join(diff_lines) if diff_lines else "(identical source)"
    same_ep = (parent_evidence.task_id, parent_evidence.seed) == (child_evidence.task_id, child_evidence.seed)
    pt, ct = list(parent_evidence.mcp_trace or ()), list(child_evidence.mcp_trace or ())
    cattr = dict(child_evidence.attribution or {})
    payload: dict[str, Any] = {
        "iter_index": int(iter_index), "outcome": str(why), "same_episode": same_ep,
        "parent": {"sha256": str(parent_evidence.skill_sha256), "evidence_id": str(parent_evidence.evidence_id), "receipt_ref": f"sira-evidence-{parent_evidence.evidence_id}.json", "episode": f"{parent_evidence.task_id}:s{parent_evidence.seed}"},
        "child": {"sha256": str(child_evidence.skill_sha256), "evidence_id": str(child_evidence.evidence_id), "receipt_ref": f"sira-evidence-{child_evidence.evidence_id}.json", "episode": f"{child_evidence.task_id}:s{child_evidence.seed}", "score_100": child_evidence.score_100, "physical_steps": child_evidence.physical_steps, "actuation_refusals": len(child_evidence.actuation_refusals or ()), "attribution": {"layer": cattr.get("layer"), "code": cattr.get("code"), "summary": str(cattr.get("summary") or "")[:160]}},
        "code_diff_vs_baseline": diff_txt[:650],
    }
    # The first divergence is usually early, while the candidate's repairable refusal can be much later: attach the
    # final typed refusal of each side with its measured telemetry and remedy inside the existing budget, so a
    # reverted child is not reduced to a refusal code (sira-9qgz). A side without such a receipt stays absent.
    from .self_audit import _extract_refusal_evidence, recovered_refusal_rows

    def _final_refusal(rows: list[Any], recovered_steps: set[Any]) -> dict[str, Any] | None:
        for row in reversed(rows):
            if not isinstance(row, Mapping) or row.get("read_only") or row.get("step") in recovered_steps:
                continue
            refusal = _extract_refusal_evidence(row)
            if refusal:
                return {"step": row.get("step"), "tool": str(row.get("action") or ""), **refusal}
        return None

    # A refusal that a later equivalent command confirmed as recovered is history, not the child's failure
    # (sira-96w6): it is reported as recovered history and never as the final refusal.
    _parent_recovered, _child_recovered = recovered_refusal_rows(pt), recovered_refusal_rows(ct)
    _parent_refusal = _final_refusal(pt, {r.get("step") for r in _parent_recovered})
    _child_refusal = _final_refusal(ct, {r.get("step") for r in _child_recovered})
    if _parent_refusal is not None:
        payload["parent_final_refusal"] = _parent_refusal
    if _child_refusal is not None:
        payload["child_final_refusal"] = _child_refusal
    if _parent_recovered:
        payload["parent_recovered_refusals"] = _parent_recovered
    if _child_recovered:
        payload["child_recovered_refusals"] = _child_recovered
    if same_ep:
        div = next((i for i in range(min(len(pt), len(ct))) if _key(pt[i]) != _key(ct[i])), min(len(pt), len(ct)))
        payload["first_diverged_index"] = div
        payload["parent_steps"] = [_slim(r) for r in pt[max(0, div - 1):div + 2]]
        payload["child_steps"] = [_slim(r) for r in ct[max(0, div - 1):div + 2]]
    else:
        negs = [r for r in ct if str((r.get("outcome") or {}).get("decision") if isinstance(r.get("outcome"), Mapping) else r.get("decision") or "").lower() in (_BLOCKED_DECISIONS | _VISIBILITY_GAP_DECISIONS | {"error", "failed", "refused", "limit_refusal"})]
        payload["child_steps"] = [_slim(r) for r in (negs[:2] or ct[-2:])]
    for d_lim, p_lim in ((650, 130), (350, 70), (160, 0)):
        payload["code_diff_vs_baseline"] = diff_txt[:d_lim]
        if p_lim < 130:
            for k in ("parent_steps", "child_steps"):
                if k in payload: payload[k] = [{sk: (sv[:p_lim] if sk == "preview" else sv) for sk, sv in s.items() if not (p_lim == 0 and sk == "preview")} for s in payload[k]]
        out_txt = json.dumps(payload, ensure_ascii=False)
        if len(out_txt) <= max_chars: return out_txt
    payload.pop("parent_steps", None); payload["child_steps"] = payload.get("child_steps", [])[:1]
    return json.dumps(payload, ensure_ascii=False)[:max_chars]


def track_repeated_revert_stagnation(
    baseline_sha: str, fail_ev: Any, route: Any, history: dict[str, Any], *, patience: int = 3, objective_results: Sequence[Any] = (),
) -> dict[str, Any] | None:
    """Detect >=patience consecutive reverted/tied attempts on unchanged baseline + identical blocker (`sira-9qgz`)."""
    blocker = ""
    for row in reversed(list(fail_ev.mcp_trace or ())):
        if not isinstance(row, Mapping): continue
        pp = row.get("probe_payload") if isinstance(row.get("probe_payload"), Mapping) else {}
        sc = pp.get("swept_clearance") if isinstance(pp.get("swept_clearance"), Mapping) else {}
        out = row.get("outcome") if isinstance(row.get("outcome"), Mapping) else {}
        blk, rsn = (sc.get("blocking_entity_id") or pp.get("blocking_entity_id") or out.get("blocking_entity_id")), (sc.get("reason") or pp.get("reason") or out.get("reason"))
        if blk or str(sc.get("decision") or out.get("decision") or "").lower() in (_BLOCKED_DECISIONS | _VISIBILITY_GAP_DECISIONS):
            blocker = f"{row.get('action')}:{blk or ''}:{str(rsn or '')[:60]}"; break
    if not blocker: blocker = str((fail_ev.attribution or {}).get("summary") or fail_ev.runtime_error or "")[:80]
    sig = (str(baseline_sha), f"{fail_ev.task_id}:s{fail_ev.seed}", str(route.attribution_layer), str(route.attribution_code), blocker, tuple(sorted(objective_results)))
    prev = history.get("revert_streak")
    ids = list(prev[1]) if (prev and prev[0] == sig) else []
    ev_id = str(fail_ev.evidence_id or "")
    if ev_id and ev_id not in ids: ids.append(ev_id)
    history["revert_streak"] = (sig, ids)
    if len(ids) >= max(3, int(patience)):
        return {"baseline_sha256": str(baseline_sha), "case_id": sig[1], "attribution_tag": f"{sig[2]}/{sig[3]}", "root_blocker": blocker, "consecutive_reverts": len(ids), "evidence_ids": ids,
                "reason": f"Repeatedly reverted {len(ids)}x on unchanged baseline {str(baseline_sha)[:12]} with identical blocker ({sig[2]}/{sig[3]}: {blocker})."}
    return None


def project_explore_coverage(mcp_trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Extract narrow host-receipt-derived ActiveProbe coverage facts (zero untrusted probe claims; `sira-9qgz`)."""
    called, arms, blocked, auto_targets = set(), set(), [], set()
    for s in mcp_trace:
        if not isinstance(s, Mapping) or s.get("output_contract_violation") or str(s.get("state") or "") in ("CONTRACT_VIOLATION", "outcome_unconfirmed"): continue
        act, args = str(s.get("action") or "").strip(), (s.get("arguments") or {}) if isinstance(s.get("arguments"), Mapping) else {}
        if not act: continue
        called.add(act)
        if args.get("arm"): arms.add(str(args["arm"]))
        if isinstance(args.get("waypoints_by_arm"), Mapping): arms.update(str(k) for k in args["waypoints_by_arm"] if k)
        if act == "es_query_affordances":
            eid, arm, cm = str(args.get("entity_id") or ""), str(args.get("arm") or ""), args.get("contact_mode")
            out = s.get("outcome") if isinstance(s.get("outcome"), Mapping) else {}
            pp = s.get("probe_payload") if isinstance(s.get("probe_payload"), Mapping) else (s.get("host_result") if isinstance(s.get("host_result"), Mapping) else {})
            dec = str(out.get("decision") or pp.get("decision") or pp.get("status") or s.get("state") or "").strip().lower()
            if cm in (None, "", "auto"):
                if dec not in ("error", "failed"): auto_targets.add((eid, arm))
            elif dec in (_BLOCKED_DECISIONS | _VISIBILITY_GAP_DECISIONS):
                blocked.append({"entity_id": eid, "arm": arm, "contact_mode": str(cm)})
    return {"called_tools": sorted(called), "covered_arms": sorted(arms), "blocked_affordances": blocked, "auto_affordance_targets": [{"entity_id": e, "arm": a} for e, a in sorted(auto_targets)]}


def build_explore_coverage_guidance(round_idx: int, total_rounds: int, policy_tools: Sequence[Mapping[str, Any]], obs: Mapping[str, Any], prior_coverage: Sequence[Mapping[str, Any]] = ()) -> str:
    """Domain-agnostic ActiveProbe coverage guidance driven solely by mounted catalog and receipt-derived coverage (`sira-9qgz`)."""
    ro_names = [str(t.get("name")) for t in policy_tools if bool((t.get("annotations") or {}).get("readOnlyHint"))]
    pref = [n for n in ("get_robot_state", "es_get_scene_summary", "es_query_affordances", "es_query_precision_feature", "es_observe_roi", "preview_motion") if n in ro_names] or ro_names[:4]
    ro_str = ", ".join(f"`{n}`" for n in pref) if pref else "(no read-only query tools mounted in current catalog)"
    rs = obs.get("get_robot_state") if isinstance(obs, Mapping) and isinstance(obs.get("get_robot_state"), Mapping) else {}
    arms = [str(a) for a in ((rs.get("embodiment") or {}).get("arms") or ()) if str(a)]
    if round_idx == 1:
        arm_note = f" Cover ALL declared arms ({arms}), not just one." if len(arms) > 1 else ""
        feat_tools = [t for t in ("es_query_precision_feature", "es_observe_roi") if t in ro_names]
        feat_note = f" Probe {'/'.join(f'`{t}`' for t in feat_tools)} on fine task features." if feat_tools else ""
        targets = ["`frame_id`", "workspace bounds", "ALL task-referenced entities"]
        if "es_query_affordances" in ro_names: targets.append("affordance candidates (fallback to `contact_mode='auto'` if a specific mode blocks)")
        if "preview_motion" in ro_names: targets.append("dry-run `preview_motion` feasibility")
        return f"Round 1 Focus (Read-Only Sensor & Spatial Coverage): Query mounted read-only tools ({ro_str}) to inspect {', '.join(targets)}.{arm_note}{feat_note}"
    seen_arms, blocked_pairs, auto_targets, called_tools = set(), set(), set(), set()
    for cov in prior_coverage:
        if not isinstance(cov, Mapping): continue
        called_tools.update(str(x) for x in (cov.get("called_tools") or ()) if x)
        seen_arms.update(str(x) for x in (cov.get("covered_arms") or ()) if x)
        for t in (cov.get("auto_affordance_targets") or ()):
            if isinstance(t, Mapping): auto_targets.add((str(t.get("entity_id") or ""), str(t.get("arm") or "")))
        for b in (cov.get("blocked_affordances") or ()):
            if isinstance(b, Mapping) and b.get("contact_mode"): blocked_pairs.add((str(b.get("entity_id") or ""), str(b.get("arm") or ""), str(b["contact_mode"])))
    blocked_modes = sorted({cm for eid, arm, cm in blocked_pairs if (eid, arm) not in auto_targets})
    gaps = []
    if len(arms) > 1 and (uncov := [a for a in arms if a not in seen_arms]): gaps.append(f"probe uncovered arm(s) {uncov}")
    if blocked_modes and "es_query_affordances" in ro_names: gaps.append(f"retry `es_query_affordances` with fallback `contact_mode='auto'` (prior blocked mode(s): {blocked_modes})")
    if "es_query_precision_feature" in ro_names and "es_query_precision_feature" not in called_tools: gaps.append("check `es_query_precision_feature` on secondary/fine task features")
    gap_txt = (" Coverage gaps to close: " + "; ".join(gaps) + ".") if gaps else ""
    return f"Round {round_idx}/{total_rounds} Focus: Resolve remaining multi-entity/multi-arm sensor or spatial uncertainty using mounted read-only tools ({ro_str}).{gap_txt}"


def _challenge_signature(ev: ExecutionEvidence) -> tuple[str, str, str, str, str]:
    attr, cd = ev.attribution or {}, ev.causal_digest or {}
    layer, code = str(attr.get("layer") or "policy"), str(attr.get("code") or "failed")
    outs = [o for o in (cd.get("decision_outcomes") or ()) if isinstance(o, Mapping)]
    bad = next((o for o in outs if str(o.get("decision") or "") in ("unknown", "blocked", "unavailable", "conflict", "stale", "insufficient_grasp_geometry", "limit_refusal", "error")), outs[0] if outs else None)
    if bad is not None:
        return (layer, code, str(bad.get("tool") or ""), str(bad.get("decision") or ""), str(bad.get("reason") or ""))
    anoms = [a for a in (cd.get("anomalous_and_negative_calls") or ()) if isinstance(a, Mapping)]
    return (layer, code, str(anoms[0].get("action") or ""), str(anoms[0].get("state") or ""), str((anoms[0].get("outcome") or {}).get("reason") or "")) if anoms else (layer, code, "", "", "")


def _step_cmp(s: Mapping[str, Any]) -> tuple[str, str, str, str, str, str]:
    out = s.get("outcome") if isinstance(s.get("outcome"), Mapping) else {}
    args = s.get("arguments") if isinstance(s.get("arguments"), Mapping) else {}
    return (str(s.get("action") or ""), str(s.get("state") or ""), str(out.get("decision") or s.get("decision") or ""), str(out.get("reason") or s.get("reason") or ""), str(out.get("verdict_field") or ""), json.dumps(args, sort_keys=True, ensure_ascii=False, default=str) if args else "")


_STEP_CMP_FIELDS = ("action", "state", "outcome.decision", "outcome.reason", "outcome.verdict_field", "arguments")


class ChallengeLedger:
    """Equivalence-class failure ledger & Stage-1 read-only diagnostic inspector (`docs/self-improvement.md` §4.1)."""

    def __init__(self) -> None:
        self._by_sig: dict[tuple[str, str, str, str, str], str] = {}
        self._entries: dict[str, dict[str, Any]] = {}
        self._ev_by_id: dict[str, ExecutionEvidence] = {}
        self._last_ev_by_case: dict[str, str] = {}

    def record_batch(self, evidence_batch: Sequence[ExecutionEvidence], *, iter_index: int, repair_scope: str = "") -> list[str]:
        dev_batch = [ev for ev in evidence_batch if ev.split_kind == "seen_dev"]
        if not dev_batch: return []
        ordered = [ev for _, ev in sorted(enumerate(dev_batch), key=lambda t: (f"{t[1].task_id}:s{t[1].seed}", t[0]))]
        touched_cids, regressed_ids, prev_cl = set(), [], {cid: ent["status"] for cid, ent in self._entries.items()}
        batch_cands: dict[str, str] = {}
        def _upd(ent: dict[str, Any], ckey: str, st: str, ev: ExecutionEvidence, cand: str, prev_id: str | None) -> None:
            hist = list((ent["case_states"].get(ckey) or {}).get("history", []))
            hist.append({"iter": int(iter_index), "candidate_sha": str(ev.skill_sha256 or ""), "candidate_key": cand, "evidence_id": ev.evidence_id, "passed": bool(ev.task_passed)})
            ent["case_states"][ckey] = {"status": st, "last_iter": int(iter_index), "last_candidate_sha": str(ev.skill_sha256 or ""), "last_candidate_key": cand, "last_evidence_id": ev.evidence_id, "parent_evidence_id": prev_id, "last_verdict": "pass" if ev.task_passed else "fail", "history": hist}
        for ev in ordered:
            ckey, cand = f"{ev.task_id}:s{ev.seed}", (str(ev.skill_sha256 or "") or f"iter:{int(iter_index)}")
            prev_id = self._last_ev_by_case.get(ckey)
            self._ev_by_id[ev.evidence_id], self._last_ev_by_case[ckey] = ev, ev.evidence_id
            if not ev.task_passed:
                sig = _challenge_signature(ev)
                cid = self._by_sig.get(sig)
                if cid is None:
                    cid = f"CH-{len(self._entries) + 1:02d}"; self._by_sig[sig] = cid
                    self._entries[cid] = {"challenge_id": cid, "status": "OPEN", "signature": list(sig), "cases": [ckey], "case_states": {}, "rep_case": ckey, "rep_evidence_id": ev.evidence_id, "parent_evidence_id": prev_id, "last_candidate_sha": str(ev.skill_sha256 or ""), "bound_subroutine": repair_scope, "invariant": str((ev.attribution or {}).get("summary") or ev.runtime_error or f"{sig[0]}/{sig[1]}")[:140], "last_iter": int(iter_index)}
                ent = self._entries[cid]
                if ckey not in ent["cases"]: ent["cases"] = sorted([*ent["cases"], ckey])
                prev_st = ent["case_states"].get(ckey) or {}
                c_st = "REGRESSED" if (prev_st.get("status") == "FIXED" or prev_st.get("last_verdict") == "pass" or prev_cl.get(cid) == "FIXED") else "OPEN"
                _upd(ent, ckey, c_st, ev, cand, prev_id)
                if repair_scope: ent["bound_subroutine"] = repair_scope
                touched_cids.add(cid); batch_cands[cid] = cand
                for ocid, oent in self._entries.items():
                    if ocid != cid and ckey in oent["cases"]:
                        ost = oent["case_states"].get(ckey)
                        if ost and ost.get("status") == "FIXED" and ost.get("last_candidate_key") != cand: ost["status"] = "UNTESTED"
                        touched_cids.add(ocid); batch_cands[ocid] = cand
            else:
                for cid, ent in self._entries.items():
                    if ckey not in ent["cases"]: continue
                    _upd(ent, ckey, "FIXED", ev, cand, prev_id); touched_cids.add(cid); batch_cands[cid] = cand
        prio = {"REGRESSED": 0, "OPEN": 1, "UNTESTED": 2, "FIXED": 3}
        for cid in sorted(touched_cids):
            ent, tc, cs = self._entries[cid], batch_cands.get(cid, ""), self._entries[cid]["case_states"]
            for c in ent["cases"]:
                st = cs.get(c)
                if st and st.get("status") == "FIXED" and tc and st.get("last_candidate_key") != tc: st["status"] = "UNTESTED"
            sts = [cs[c]["status"] for c in ent["cases"] if c in cs]
            if any(s == "REGRESSED" for s in sts):
                ent["status"] = "REGRESSED"
                if cid not in regressed_ids: regressed_ids.append(cid)
            elif len(sts) == len(ent["cases"]) and all(s == "FIXED" for s in sts) and len({cs[c].get("last_candidate_key") for c in ent["cases"]}) == 1:
                ent["status"] = "FIXED"
            else: ent["status"] = "OPEN"
            rep = min(ent["cases"], key=lambda c: (prio.get((cs.get(c) or {}).get("status", "OPEN"), 9), c))
            rst = cs[rep]
            ent["rep_case"], ent["rep_evidence_id"], ent["parent_evidence_id"], ent["last_candidate_sha"], ent["last_iter"] = rep, rst["last_evidence_id"], rst["parent_evidence_id"], rst["last_candidate_sha"], int(iter_index)
        return regressed_ids

    def list_challenges(self) -> list[dict[str, Any]]: return [json.loads(json.dumps(v, default=str)) for v in self._entries.values()]

    def inspect_challenge(self, challenge_id: str, *, case_id: str | None = None, view: str = "first_divergence", step_range: tuple[int, int] | None = None) -> dict[str, Any]:
        from .self_audit import project_verifier_feedback_for_model
        ent = self._entries.get(str(challenge_id))
        if ent is None: return {"error": f"unknown_challenge:{challenge_id}"}
        tc = str(case_id) if case_id is not None else str(ent["rep_case"])
        ev = self._ev_by_id.get(str(((ent.get("case_states") or {}).get(tc) or {}).get("last_evidence_id") or ""))
        if ev is None or f"{ev.task_id}:s{ev.seed}" != tc: return {"challenge_id": challenge_id, "case_id": tc, "error": "evidence_unavailable"}
        trace = list(ev.mcp_trace)
        if view == "negative_outcomes": return {"challenge_id": challenge_id, "case_id": tc, "rep_case": ent["rep_case"], "evidence_id": ev.evidence_id, "decision_outcomes": list((ev.causal_digest or {}).get("decision_outcomes") or ()), "actuation_refusals": list(ev.actuation_refusals)[:4], "dry_run_refusals": list(ev.dry_run_refusals)[:4]}
        if view == "step_range" and step_range is not None:
            lo, hi = max(1, int(step_range[0])), int(step_range[1])
            return {"challenge_id": challenge_id, "case_id": tc, "rep_case": ent["rep_case"], "evidence_id": ev.evidence_id, "steps": [s for s in trace if lo <= int(s.get("step") or 0) <= hi][:12]}
        anoms = list((ev.causal_digest or {}).get("anomalous_and_negative_calls") or ())
        div_step = int(anoms[0].get("step") or 1) if anoms else (int(trace[-1].get("step") or 1) if trace else 1)
        return {"challenge_id": challenge_id, "status": ent["status"], "case_id": tc, "rep_case": ent["rep_case"], "evidence_id": ev.evidence_id, "case_states": {k: v["status"] for k, v in ent["case_states"].items()}, "attribution": ev.attribution, "first_diverged_step": div_step, "steps": [s for s in trace if abs(int(s.get("step") or 0) - div_step) <= 1][:5], "verifier_result": project_verifier_feedback_for_model(ev.verifier_result)}

    def diff_parent_child(self, challenge_id: str, *, case_id: str | None = None, window: int = 4) -> dict[str, Any]:
        ent = self._entries.get(str(challenge_id))
        if ent is None: return {"error": f"unknown_challenge:{challenge_id}"}
        cs, rep = ent.get("case_states") or {}, str(ent["rep_case"])
        if case_id is not None: tc = str(case_id)
        elif (cs.get(rep) or {}).get("parent_evidence_id"): tc = rep
        else:
            wp = [c for c in ent["cases"] if (cs.get(c) or {}).get("parent_evidence_id")]
            tc = max(wp, key=lambda c: (int(cs[c].get("last_iter", -1)), c)) if wp else rep
        st = cs.get(tc) or {}
        child, parent = self._ev_by_id.get(str(st.get("last_evidence_id") or "")), self._ev_by_id.get(str(st.get("parent_evidence_id") or ""))
        if child is None or parent is None or f"{child.task_id}:s{child.seed}" != tc or f"{parent.task_id}:s{parent.seed}" != tc:
            return {"challenge_id": challenge_id, "case_id": tc, "rep_case": tc, "error": "parent_or_child_unavailable"}
        pt, ct = list(parent.mcp_trace), list(child.mcp_trace)
        div_idx = next((i for i in range(min(len(pt), len(ct))) if _step_cmp(pt[i]) != _step_cmp(ct[i])), min(len(pt), len(ct)))
        df = ([f for f, a, b in zip(_STEP_CMP_FIELDS, _step_cmp(pt[div_idx]), _step_cmp(ct[div_idx])) if a != b] if div_idx < min(len(pt), len(ct)) else (["trace_length"] if len(pt) != len(ct) else []))
        lo, w = max(0, div_idx - 1), max(1, int(window))
        slim = lambda rows: [{"step": r.get("step"), "action": r.get("action"), "state": r.get("state"), "decision": (r.get("outcome") or {}).get("decision") if isinstance(r.get("outcome"), Mapping) else r.get("decision"), "reason": (r.get("outcome") or {}).get("reason") if isinstance(r.get("outcome"), Mapping) else r.get("reason"), "arguments": r.get("arguments"), "preview": str(r.get("result_preview") or "")[:160]} for r in rows[lo : lo + w]]
        return {"challenge_id": challenge_id, "case_id": tc, "rep_case": tc, "parent_evidence_id": parent.evidence_id, "child_evidence_id": child.evidence_id, "first_diverged_index": div_idx, "diff_fields": df, "parent_steps": slim(pt), "child_steps": slim(ct)}

    def render_prompt_map(self, *, max_chars: int = 1800) -> str:
        lines, used, prio = [], 0, {"REGRESSED": 0, "FIXED": 1, "OPEN": 2}
        for ent in sorted(self._entries.values(), key=lambda e: (prio.get(e["status"], 9), e["challenge_id"])):
            sig, cs = ent["signature"], ent.get("case_states") or {}
            n_fix = sum(1 for c in ent["cases"] if (cs.get(c) or {}).get("status") == "FIXED")
            sig_s = f"{sig[0]}/{sig[1]}" + (f"|{sig[2]}:{sig[3]}" if sig[2] else "") + (f"({sig[4]})" if sig[4] else "")
            line = f"- {ent['challenge_id']} [{ent['status']}] cases={n_fix}/{len(ent['cases'])}fixed(rep={ent['rep_case']}) sig={sig_s}" + (f" scope={ent['bound_subroutine']}" if ent.get("bound_subroutine") else "") + f" — {ent['invariant'][:90]}"
            if used + len(line) + 1 > max_chars: break
            lines.append(line); used += len(line) + 1
        return "\n".join(lines)

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"schema": "sira.challenge_ledger.v1", "challenges": self.list_challenges()}, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        tmp.replace(path); return path

    def restore(self, entries: Sequence[Mapping[str, Any]]) -> None:
        """Re-adopt persisted equivalence classes (statuses + case pointers); evidence objects stay per-process."""
        for ent in entries:
            if not isinstance(ent, Mapping): continue
            cid, sig = str(ent.get("challenge_id") or ""), tuple(str(x) for x in (ent.get("signature") or ()))
            if not cid or len(sig) != 5 or cid in self._entries: continue
            self._entries[cid] = {**dict(ent), "challenge_id": cid, "signature": list(sig)}
            self._by_sig[sig] = cid
            self._last_ev_by_case.update({
                str(ck): str(cs["last_evidence_id"]) for ck, cs in (ent.get("case_states") or {}).items()
                if isinstance(cs, Mapping) and cs.get("last_evidence_id")
            })

    @classmethod
    def load_json(cls, path: Path) -> "ChallengeLedger":
        """Reload `runtime/challenge_ledger.json` so FIXED invariants survive a restart (`docs/self-improvement.md` §4.1/§5)."""
        ledger = cls()
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ledger
        if isinstance(payload, Mapping) and str(payload.get("schema") or "") == "sira.challenge_ledger.v1":
            ledger.restore(payload.get("challenges") or ())
        return ledger
