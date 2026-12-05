"""Governed Human-in-the-Loop (HITL) takeover, stage resumption, live clarification, and distillation.

Preserves SIRA's three-owner separation during live execution interventions (ADR 0005):
1. Perception Owner owns observed entities, zones, appearances, and scene revisions (`step_seq`);
   operator selections and clarification bindings (`authoritative_scene_state=False`) never
   fabricate hidden scene truth or mutate perception labels.
2. Host Actuation Owner owns exclusive control arbitration (`control_owner` in
   `{"policy", "operator"}`), physical stop/hold confirmation (`request_takeover`),
   bounded object pick (`operator_pick_object`), bounded zone placement (`operator_place_object`),
   manual teleop primitives (`operator_manual_action`), and `return_control` receipt checks.
   Local cancellation or thread suspension alone never claims the robot has stopped.
3. SIRA Governance owns pre-dispatch pause gates, live policy-initiated clarification pauses
   (`awaiting_clarification` / `resolve_clarification`), 5-mode stage resumption
   (`continue_paused_call`, `policy_resume_hook`, `stateful_policy_reentry`,
   `ast_post_stage_continuation`, `resume_from_grasp`), continuous SQLite WAL intent journaling
   across policy and operator actions, atomic `CorrectionRecord` capture, three-way semantic
   disposition (`skill_defect`, `order_override`, `clarification_needed`), and zero-intervention
   regression gating (`requires_unassisted_replay=True`).
"""
from __future__ import annotations

import ast
from collections import deque
import copy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from .attribution import classify_mcp_execution
from .contracts import digest
from .journal import Journal
from .mcp_protocol import MCPClient
from .probing import analyze_policy_subroutines
from .regression import RegressionSuite
from .sandbox import (
    CancellationToken,
    ExecutionAbortedError,
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)
from .self_audit import profile_mcp_trace
from .teaching import ClarificationRequest

DISPOSITION_SKILL_DEFECT = "skill_defect"
DISPOSITION_ROBOT_RECOVERY_DEFECT = "robot_recovery_defect"
DISPOSITION_ORDER_OVERRIDE = "order_override"
DISPOSITION_CLARIFICATION_NEEDED = "clarification_needed"
VALID_DISPOSITIONS = (
    DISPOSITION_SKILL_DEFECT,
    DISPOSITION_ROBOT_RECOVERY_DEFECT,
    DISPOSITION_ORDER_OVERRIDE,
    DISPOSITION_CLARIFICATION_NEEDED,
)

VALID_RESUMPTION_MODES = (
    "auto",
    "continue_paused_call",
    "policy_resume_hook",
    "stateful_policy_reentry",
    "ast_post_stage_continuation",
    "resume_from_grasp",
    "operator_completed",
)

_READ_ONLY_TOOL_NAMES = frozenset(
    {
        "get_robot_state",
        "get_scene_objects",
        "observe_scene",
        "discover_capabilities",
        "get_order",
        "query_command_status",
        "verify_task",
        "assess_spatial_requirements",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class _HandbackSupersedeError(ExecutionAbortedError):
    """Internal control-flow signal terminating a superseded policy prefix on handback."""

    def __init__(
        self,
        mode: str,
        *,
        destination_zone: str | None = None,
        resume_context: Mapping[str, Any] | None = None,
        sliced_source: str | None = None,
    ) -> None:
        super().__init__(mode)
        self.mode = mode
        self.destination_zone = destination_zone
        self.resume_context = dict(resume_context or {})
        self.sliced_source = sliced_source


def extract_object_xy(obj: Mapping[str, Any]) -> tuple[float, float] | None:
    """Extract 2D world XY coordinates in meters from a host or MCP scene object."""
    for key in ("world_m", "center_world_m", "world", "center_xy_m"):
        val = obj.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) >= 2:
            try:
                return (float(val[0]), float(val[1]))
            except (TypeError, ValueError):
                continue
    return None


def extract_object_xyz(obj: Mapping[str, Any], default_z: float = 1.035) -> list[float] | None:
    """Extract 3D world XYZ coordinates in meters from a host or MCP scene object."""
    for key in ("world_m", "center_world_m", "world"):
        val = obj.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) >= 3:
            try:
                return [round(float(val[0]), 4), round(float(val[1]), 4), round(float(val[2]), 4)]
            except (TypeError, ValueError):
                continue
    xy = extract_object_xy(obj)
    if xy is not None:
        return [round(xy[0], 4), round(xy[1], 4), round(float(default_z), 4)]
    return None


def _extract_call_xy(call_args: Mapping[str, Any]) -> tuple[float, float] | None:
    tx = call_args.get("x")
    ty = call_args.get("y")
    if tx is None or ty is None:
        tw = call_args.get("target_world") or call_args.get("target_xyz_m")
        if isinstance(tw, Sequence) and not isinstance(tw, (str, bytes)) and len(tw) >= 2:
            tx, ty = tw[0], tw[1]
    if tx is None or ty is None:
        return None
    try:
        return (float(tx), float(ty))
    except (TypeError, ValueError):
        return None


def infer_proposed_target_object(
    call_args: Mapping[str, Any],
    scene: Mapping[str, Any] | None,
    *,
    held_object_id: str | None = None,
    max_xy_radius_m: float = 0.085,
) -> str | None:
    """Identify which observed tabletop object a proposed MCP actuation call is targeting, if any."""
    for key in ("object_id", "entity_id", "target_id", "cup_id"):
        explicit = call_args.get(key)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()

    if not isinstance(scene, Mapping):
        return None
    objs = scene.get("objects")
    if not isinstance(objs, Sequence) or isinstance(objs, (str, bytes)):
        return None
    xy_call = _extract_call_xy(call_args)
    if xy_call is None:
        return None

    fx, fy = xy_call
    best_id: str | None = None
    best_dist = float(max_xy_radius_m)
    for raw in objs:
        if not isinstance(raw, Mapping):
            continue
        oid = str(raw.get("id") or raw.get("object_id") or "").strip()
        if not oid:
            continue
        if bool(raw.get("grasped")) or (held_object_id and oid == held_object_id):
            continue
        xy = extract_object_xy(raw)
        if xy is None:
            continue
        dist = math.hypot(fx - xy[0], fy - xy[1])
        if dist <= best_dist:
            best_dist = dist
            best_id = oid
    return best_id


def infer_proposed_target_zone(
    call_args: Mapping[str, Any],
    scene: Mapping[str, Any] | None,
    *,
    max_xy_radius_m: float = 0.065,
) -> str | None:
    """Identify which observed target zone a proposed MCP actuation call is targeting, if any."""
    for key in ("zone_id", "destination_zone", "target_zone", "zone"):
        explicit = call_args.get(key)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()

    if not isinstance(scene, Mapping):
        return None
    zones = scene.get("zones")
    if not isinstance(zones, Mapping) or not zones:
        return None
    xy_call = _extract_call_xy(call_args)
    if xy_call is None:
        return None

    fx, fy = xy_call
    best_zone: str | None = None
    best_dist = float(max_xy_radius_m)
    for z_name, z_coords in zones.items():
        if not isinstance(z_coords, Sequence) or isinstance(z_coords, (str, bytes)) or len(z_coords) < 2:
            continue
        try:
            zx, zy = float(z_coords[0]), float(z_coords[1])
        except (TypeError, ValueError):
            continue
        dist = math.hypot(fx - zx, fy - zy)
        if dist <= best_dist:
            best_dist = dist
            best_zone = str(z_name)
    return best_zone


def detect_unobservable_distinction(
    scene: Mapping[str, Any] | None,
    candidate_ids: Sequence[str] | None = None,
) -> bool:
    """Return True when multiple candidate objects share identical observable features."""
    if not isinstance(scene, Mapping):
        return False
    if bool(scene.get("ambiguous_targets")):
        return True
    raw_objs = scene.get("objects")
    if not isinstance(raw_objs, Sequence) or isinstance(raw_objs, (str, bytes)):
        return False
    allowed = {str(cid) for cid in candidate_ids} if candidate_ids else None
    appearances: list[str] = []
    for obj in raw_objs:
        if not isinstance(obj, Mapping):
            continue
        oid = str(obj.get("id") or obj.get("object_id") or "").strip()
        if not oid or (allowed is not None and oid not in allowed):
            continue
        if bool(obj.get("observable_ambiguous")):
            return True
        obs_sig = str(
            obj.get("observable_class")
            or obj.get("appearance")
            or obj.get("semantic_class")
            or obj.get("label")
            or oid
        ).strip().lower()
        appearances.append(obs_sig)
    return len(appearances) >= 2 and len(set(appearances)) == 1


def infer_expected_target_from_instruction(
    task_instruction: str,
    task_id: str,
    scene: Mapping[str, Any] | None,
) -> str | None:
    """Match a unique observed object referenced by `task_instruction` or `task_id`."""
    if not isinstance(scene, Mapping):
        return None
    raw_objs = scene.get("objects")
    if not isinstance(raw_objs, Sequence) or isinstance(raw_objs, (str, bytes)):
        return None
    haystack = f"{task_id} {task_instruction}".lower()
    matched: list[str] = []
    for obj in raw_objs:
        if not isinstance(obj, Mapping):
            continue
        oid = str(obj.get("id") or obj.get("object_id") or "").strip()
        if not oid:
            continue
        oid_low = oid.lower()
        if oid_low in haystack:
            matched.append(oid)
            continue
        tokens = [
            t
            for t in re.split(r"[^a-z0-9]+", oid_low)
            if len(t) >= 3 and t not in ("obj", "object", "cylinder", "item")
        ]
        if tokens and any(re.search(rf"\b{re.escape(tok)}\b", haystack) for tok in tokens):
            matched.append(oid)
    unique = list(dict.fromkeys(matched))
    return unique[0] if len(unique) == 1 else None


def infer_destination_zone(
    task_instruction: str,
    task_id: str,
    scene: Mapping[str, Any] | None,
) -> str | None:
    """Infer target placement zone name from instruction/task_id against observed `scene['zones']`."""
    if not isinstance(scene, Mapping):
        return None
    zones = scene.get("zones")
    if not isinstance(zones, Mapping) or not zones:
        return None
    haystack = f"{task_id} {task_instruction}".lower()
    if "lift" in haystack and "place" not in haystack and "zone" not in haystack and "pad" not in haystack and "station" not in haystack:
        return None
    for z_name in zones:
        if str(z_name).lower() in haystack:
            return str(z_name)
    if ("station" in haystack or "pad" in haystack) and "station_pad" in zones:
        return "station_pad"
    if "place" in haystack or "zone" in haystack:
        if "target_zone_a" in zones:
            return "target_zone_a"
        return str(next(iter(zones.keys())))
    return None


def _collect_mcp_calls(node: ast.AST) -> list[tuple[str, ast.Call]]:
    """Collect `(tool_name, Call)` pairs for `mcp.<tool>(...)` / `sdk.<tool>(...)` in `node`."""
    found: list[tuple[str, ast.Call]] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
            if sub.func.value.id in ("mcp", "sdk"):
                found.append((sub.func.attr, sub))
    return found


def _extract_gripper_ratio(call_node: ast.Call) -> float | None:
    val_node: ast.AST | None = None
    for kw in call_node.keywords:
        if kw.arg == "open_ratio":
            val_node = kw.value
            break
    if val_node is None and call_node.args:
        val_node = call_node.args[0]
    if isinstance(val_node, ast.Constant) and isinstance(val_node.value, (int, float)):
        return float(val_node.value)
    return None


def _extract_move_xy_ast_sig(call_node: ast.Call) -> tuple[str, str] | None:
    x_node: ast.AST | None = None
    y_node: ast.AST | None = None
    for kw in call_node.keywords:
        if kw.arg == "x":
            x_node = kw.value
        elif kw.arg == "y":
            y_node = kw.value
    if x_node is None and len(call_node.args) >= 2:
        x_node, y_node = call_node.args[0], call_node.args[1]
    if x_node is None or y_node is None:
        return None
    return (ast.dump(x_node), ast.dump(y_node))


def inspect_policy_resumption_capabilities(source: str) -> dict[str, Any]:
    """Static AST analysis of policy stage-resumption and clarification capabilities."""
    caps = {
        "has_resume_policy": False,
        "reads_hitl_resume": False,
        "reads_operator_clarification": False,
        "guards_grasped_state": False,
        "stateful_reentry_safe": False,
    }
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return caps

    run_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "resume_policy":
                caps["has_resume_policy"] = True
            elif node.name == "run_policy":
                run_fn = node

    for sub in ast.walk(tree):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value == "hitl_resume":
                caps["reads_hitl_resume"] = True
            elif sub.value in ("operator_clarification", "confirmed_target_id", "operator_confirmed_cup_id"):
                caps["reads_operator_clarification"] = True
        elif isinstance(sub, ast.Name):
            if sub.id == "hitl_resume":
                caps["reads_hitl_resume"] = True
            elif sub.id == "operator_clarification":
                caps["reads_operator_clarification"] = True

    if run_fn is not None:
        saw_unconditional_gripper = False
        for stmt in run_fn.body:
            if isinstance(stmt, ast.FunctionDef):
                continue
            if isinstance(stmt, ast.If):
                if "grasped_object_id" in ast.dump(stmt) and not saw_unconditional_gripper:
                    caps["guards_grasped_state"] = True
                    break
            for tool_name, _ in _collect_mcp_calls(stmt):
                if tool_name == "set_gripper":
                    saw_unconditional_gripper = True
            # Also detect calls via internal dispatcher helper `call("set_gripper", ...)`
            for sub in ast.walk(stmt):
                if not isinstance(sub, ast.If) and isinstance(sub, ast.Call) and sub.args:
                    first = sub.args[0]
                    if isinstance(first, ast.Constant) and first.value == "set_gripper":
                        saw_unconditional_gripper = True

    caps["stateful_reentry_safe"] = bool(caps["reads_hitl_resume"] or caps["guards_grasped_state"])
    return caps


def build_ast_post_stage_source(
    source: str,
    *,
    completed_stage: str,
    selected_zone_id: str | None = None,
    allowed_tools: Sequence[str] = (),
) -> tuple[str | None, dict[str, Any]]:
    """Construct an AST-sliced continuation module for unstructured sequential policies.

    Preserves all read-only setup/variable bindings while eliding mutating MCP calls
    belonging to the already-completed `"grasp"` or `"place"` prefix. Never fabricates
    synthetic MCP receipts.
    """
    if completed_stage not in ("grasp", "place"):
        return None, {"reason": "unsupported_stage"}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None, {"reason": "syntax_error"}

    fn_map: dict[str, ast.FunctionDef] = {
        n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    run_fn = fn_map.get("run_policy")
    if run_fn is None:
        return None, {"reason": "missing_run_policy"}

    def _find_grasp_and_release(fn_node: ast.FunctionDef) -> tuple[int | None, int | None]:
        g_idx: int | None = None
        r_idx: int | None = None
        for idx, st in enumerate(fn_node.body):
            for t_name, c_node in _collect_mcp_calls(st):
                if t_name == "set_gripper":
                    ratio = _extract_gripper_ratio(c_node)
                    if ratio is not None and ratio <= 0.25 and g_idx is None:
                        g_idx = idx
                    elif ratio is not None and ratio >= 0.5 and g_idx is not None and r_idx is None:
                        r_idx = idx
        return g_idx, r_idx

    target_fn: ast.FunctionDef | None = None
    idx_grasp, idx_release = _find_grasp_and_release(run_fn)
    helper_call_idx_in_run: int | None = None
    if idx_grasp is not None:
        target_fn = run_fn
    else:
        for r_idx, st in enumerate(run_fn.body):
            for sub in ast.walk(st):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in fn_map:
                    cand_fn = fn_map[sub.func.id]
                    g_i, rel_i = _find_grasp_and_release(cand_fn)
                    if g_i is not None:
                        target_fn = cand_fn
                        idx_grasp, idx_release = g_i, rel_i
                        helper_call_idx_in_run = r_idx
                        break
            if target_fn is not None:
                break

    if target_fn is None or idx_grasp is None:
        return None, {"reason": "no_grasp_boundary"}
    if completed_stage == "place" and idx_release is None:
        return None, {"reason": "no_release_boundary"}

    def _stmt_has_mutating_calls(st: ast.stmt) -> bool:
        for t_name, _ in _collect_mcp_calls(st):
            if t_name not in _READ_ONLY_TOOL_NAMES:
                return True
        return False

    if completed_stage == "grasp":
        cut_after = idx_grasp
        # If statement immediately after grasp is vertical lift at same (x, y) as pre-grasp approach/descend, elide it too
        pre_xy_sigs = {
            sig
            for st in target_fn.body[:idx_grasp]
            for t_name, c_node in _collect_mcp_calls(st)
            if t_name == "move_ee"
            for sig in (_extract_move_xy_ast_sig(c_node),)
            if sig is not None
        }
        if cut_after + 1 < len(target_fn.body):
            nxt_calls = _collect_mcp_calls(target_fn.body[cut_after + 1])
            if len(nxt_calls) == 1 and nxt_calls[0][0] == "move_ee":
                nxt_sig = _extract_move_xy_ast_sig(nxt_calls[0][1])
                if nxt_sig is not None and nxt_sig in pre_xy_sigs:
                    cut_after += 1
    else:
        assert idx_release is not None
        cut_after = idx_release
        place_xy_sigs = {
            sig
            for st in target_fn.body[idx_grasp + 1 : idx_release]
            for t_name, c_node in _collect_mcp_calls(st)
            if t_name == "move_ee"
            for sig in (_extract_move_xy_ast_sig(c_node),)
            if sig is not None
        }
        if cut_after + 1 < len(target_fn.body):
            nxt_calls = _collect_mcp_calls(target_fn.body[cut_after + 1])
            if len(nxt_calls) == 1 and nxt_calls[0][0] == "move_ee":
                nxt_sig = _extract_move_xy_ast_sig(nxt_calls[0][1])
                if nxt_sig is not None and nxt_sig in place_xy_sigs:
                    cut_after += 1

    # Count post-placement mutating tools (excluding go_home / reset_task) across target_fn and run_policy
    post_placement_tools: list[str] = []
    rel_anchor = idx_release if idx_release is not None else cut_after
    for st in target_fn.body[rel_anchor + 1 :]:
        for t_name, _ in _collect_mcp_calls(st):
            if t_name not in _READ_ONLY_TOOL_NAMES and t_name not in ("go_home", "reset_task", "move_ee"):
                post_placement_tools.append(t_name)
    if helper_call_idx_in_run is not None:
        for st in run_fn.body[helper_call_idx_in_run + 1 :]:
            for t_name, _ in _collect_mcp_calls(st):
                if t_name not in _READ_ONLY_TOOL_NAMES and t_name not in ("go_home", "reset_task"):
                    post_placement_tools.append(t_name)

    sliced_tree = copy.deepcopy(tree)
    sliced_fn_map = {n.name: n for n in sliced_tree.body if isinstance(n, ast.FunctionDef)}
    s_target = sliced_fn_map[target_fn.name]
    s_run = sliced_fn_map["run_policy"]

    new_body: list[ast.stmt] = []
    for idx, st in enumerate(s_target.body):
        if idx <= cut_after:
            if not _stmt_has_mutating_calls(st):
                new_body.append(st)
        else:
            new_body.append(st)
    if not new_body:
        new_body.append(ast.Pass())
    s_target.body = new_body

    # If operator explicitly overrode destination zone, rebind `zone` in run_policy if `zone` & `scene` are present
    if selected_zone_id and completed_stage == "grasp":
        assigned_names = {
            sub.id
            for st in s_run.body
            for sub in ast.walk(st)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
        }
        if "zone" in assigned_names and "scene" in assigned_names:
            rebind_stmt = ast.parse(
                f"zone = (scene.get('zones') or {{}}).get({json.dumps(str(selected_zone_id))}) or zone"
            ).body[0]
            insert_at = helper_call_idx_in_run if helper_call_idx_in_run is not None else max(0, cut_after)
            insert_at = min(insert_at, len(s_run.body))
            s_run.body.insert(insert_at, rebind_stmt)

    sliced_source = ast.unparse(sliced_tree)
    ast_res = check_mcp_policy_ast(sliced_source, allowed_tools=allowed_tools, entry_fn="run_policy")
    if not ast_res["compliant"]:
        return None, {"reason": "ast_validation_failed", "violations": ast_res["violations"]}

    remaining_mutating = [
        t_name
        for node in sliced_tree.body
        if isinstance(node, ast.FunctionDef)
        for t_name, _ in _collect_mcp_calls(node)
        if t_name not in _READ_ONLY_TOOL_NAMES
    ]
    return sliced_source, {
        "stage_fn": target_fn.name,
        "completed_stage": completed_stage,
        "post_placement_tools": post_placement_tools,
        "remaining_mutating_tools": remaining_mutating,
    }


@dataclass(frozen=True)
class CorrectionRecord:
    """Durable record linking pre-intervention observation, policy proposal, operator change, and verified outcome."""

    correction_id: str
    captured_at_utc: str
    embodiment_id: str
    evidence_source: str
    task_id: str
    task_instruction: str
    expected_target_id: str | None
    policy_id: str
    policy_sha256: str
    policy_source: str
    pre_intervention: Mapping[str, Any]
    intervention: Mapping[str, Any]
    post_intervention: Mapping[str, Any]
    disposition: str
    clarification_request: Mapping[str, Any] | None = None
    regression_case_id: str | None = None
    resolved: bool = False
    resolved_by_sha256: str | None = None
    resolved_at_utc: str | None = None
    verification_summary: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "correction_id": self.correction_id,
            "captured_at_utc": self.captured_at_utc,
            "embodiment_id": self.embodiment_id,
            "evidence_source": self.evidence_source,
            "task_id": self.task_id,
            "task_instruction": self.task_instruction,
            "expected_target_id": self.expected_target_id,
            "policy_id": self.policy_id,
            "policy_sha256": self.policy_sha256,
            "policy_source": self.policy_source,
            "pre_intervention": dict(self.pre_intervention),
            "intervention": dict(self.intervention),
            "post_intervention": dict(self.post_intervention),
            "disposition": self.disposition,
            "clarification_request": dict(self.clarification_request) if self.clarification_request else None,
            "regression_case_id": self.regression_case_id,
            "resolved": bool(self.resolved),
            "resolved_by_sha256": self.resolved_by_sha256,
            "resolved_at_utc": self.resolved_at_utc,
            "verification_summary": dict(self.verification_summary) if self.verification_summary else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CorrectionRecord:
        return cls(
            correction_id=str(data["correction_id"]),
            captured_at_utc=str(data["captured_at_utc"]),
            embodiment_id=str(data.get("embodiment_id", "unknown")),
            evidence_source=str(data.get("evidence_source", "unknown")),
            task_id=str(data.get("task_id", "default")),
            task_instruction=str(data.get("task_instruction", "")),
            expected_target_id=str(data["expected_target_id"]) if data.get("expected_target_id") else None,
            policy_id=str(data.get("policy_id", "policy")),
            policy_sha256=str(data.get("policy_sha256", "")),
            policy_source=str(data.get("policy_source", "")),
            pre_intervention=dict(data.get("pre_intervention") or {}),
            intervention=dict(data.get("intervention") or {}),
            post_intervention=dict(data.get("post_intervention") or {}),
            disposition=str(data.get("disposition", DISPOSITION_SKILL_DEFECT)),
            clarification_request=dict(data["clarification_request"]) if data.get("clarification_request") else None,
            regression_case_id=str(data["regression_case_id"]) if data.get("regression_case_id") else None,
            resolved=bool(data.get("resolved", False)),
            resolved_by_sha256=str(data["resolved_by_sha256"]) if data.get("resolved_by_sha256") else None,
            resolved_at_utc=str(data["resolved_at_utc"]) if data.get("resolved_at_utc") else None,
            verification_summary=dict(data["verification_summary"]) if data.get("verification_summary") else None,
        )


class CorrectionStore:
    """Atomic JSON store for captured HITL `CorrectionRecord` artifacts."""

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.dir = self.workspace_dir / "recordings" / "corrections"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path_for(self, correction_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(correction_id).strip())
        return self.dir / f"{safe}.json"

    def save(self, record: CorrectionRecord) -> CorrectionRecord:
        with self._lock:
            _write_json_atomic(self._path_for(record.correction_id), record.to_dict())
        return record

    def get(self, correction_id: str) -> CorrectionRecord | None:
        path = self._path_for(correction_id)
        if not path.is_file():
            return None
        try:
            return CorrectionRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            return None

    def list_records(
        self,
        *,
        embodiment_id: str | None = None,
        task_id: str | None = None,
        unresolved_only: bool = False,
        limit: int | None = 50,
    ) -> list[CorrectionRecord]:
        with self._lock:
            if not self.dir.is_dir():
                return []
            items: list[CorrectionRecord] = []
            for path in sorted(self.dir.glob("*.json")):
                try:
                    rec = CorrectionRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError, KeyError):
                    continue
                if embodiment_id and rec.embodiment_id != embodiment_id:
                    continue
                if task_id and rec.task_id != task_id:
                    continue
                if unresolved_only and rec.resolved:
                    continue
                items.append(rec)
            items.sort(key=lambda r: r.captured_at_utc, reverse=True)
            return items[:limit]

    def update_disposition(
        self,
        correction_id: str,
        disposition: str,
        *,
        operator_note: str | None = None,
        regression_suite: RegressionSuite | None = None,
    ) -> CorrectionRecord:
        if disposition not in VALID_DISPOSITIONS:
            raise ValueError(f"Unsupported disposition {disposition!r}; expected one of {VALID_DISPOSITIONS}")
        with self._lock:
            rec = self.get(correction_id)
            if rec is None:
                raise KeyError(f"Unknown correction_id: {correction_id}")
            interv = dict(rec.intervention)
            if operator_note is not None:
                interv["operator_note"] = str(operator_note).strip()
            clar_dict = dict(rec.clarification_request) if rec.clarification_request else None
            reg_id = rec.regression_case_id

            if disposition == DISPOSITION_CLARIFICATION_NEEDED and clar_dict is None:
                objs = ((rec.pre_intervention.get("scene_before") or {}).get("objects") or [])
                opts = tuple(
                    str(o.get("id") or o.get("object_id"))
                    for o in objs
                    if isinstance(o, Mapping) and (o.get("id") or o.get("object_id"))
                )
                clar = ClarificationRequest(
                    request_id=f"clar-{uuid4().hex[:8]}",
                    reason="unobservable_target_distinction",
                    question=f"Multiple objects match task '{rec.task_id}' without observable distinction; which object should be selected?",
                    required_kind="object_binding",
                    blocking=True,
                )
                clar_dict = {**clar.to_dict(), "options": list(opts or ("abort_and_escalate",)), "authoritative_scene_state": False}
            elif disposition == DISPOSITION_ORDER_OVERRIDE:
                reg_id = None
            elif disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT) and regression_suite is not None and not reg_id:
                reg_case = mint_regression_from_correction(rec, regression_suite)
                if reg_case is not None:
                    reg_id = reg_case.case_id

            updated = CorrectionRecord(
                correction_id=rec.correction_id,
                captured_at_utc=rec.captured_at_utc,
                embodiment_id=rec.embodiment_id,
                evidence_source=rec.evidence_source,
                task_id=rec.task_id,
                task_instruction=rec.task_instruction,
                expected_target_id=rec.expected_target_id,
                policy_id=rec.policy_id,
                policy_sha256=rec.policy_sha256,
                policy_source=rec.policy_source,
                pre_intervention=rec.pre_intervention,
                intervention=interv,
                post_intervention=rec.post_intervention,
                disposition=disposition,
                clarification_request=clar_dict,
                regression_case_id=reg_id,
                resolved=False if disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT, DISPOSITION_CLARIFICATION_NEEDED) else True,
                resolved_by_sha256=None,
                resolved_at_utc=_utc_now() if disposition == DISPOSITION_ORDER_OVERRIDE else None,
                verification_summary=rec.verification_summary,
            )
            return self.save(updated)

    def mark_resolved(
        self,
        correction_id: str,
        *,
        resolved_by_sha256: str,
        verification_summary: Mapping[str, Any],
    ) -> CorrectionRecord | None:
        with self._lock:
            rec = self.get(correction_id)
            if rec is None:
                return None
            updated = CorrectionRecord(
                correction_id=rec.correction_id,
                captured_at_utc=rec.captured_at_utc,
                embodiment_id=rec.embodiment_id,
                evidence_source=rec.evidence_source,
                task_id=rec.task_id,
                task_instruction=rec.task_instruction,
                expected_target_id=rec.expected_target_id,
                policy_id=rec.policy_id,
                policy_sha256=rec.policy_sha256,
                policy_source=rec.policy_source,
                pre_intervention=rec.pre_intervention,
                intervention=rec.intervention,
                post_intervention=rec.post_intervention,
                disposition=rec.disposition,
                clarification_request=rec.clarification_request,
                regression_case_id=rec.regression_case_id,
                resolved=True,
                resolved_by_sha256=str(resolved_by_sha256),
                resolved_at_utc=_utc_now(),
                verification_summary=dict(verification_summary),
            )
            return self.save(updated)

    def render_prompt_corrections_block(
        self,
        *,
        embodiment_id: str,
        task_id: str | None = None,
        max_records: int = 5,
    ) -> str:
        """Render unresolved skill-defect and clarification HITL records for offline compilation."""
        records = [
            r
            for r in self.list_records(embodiment_id=embodiment_id, unresolved_only=True, limit=25)
            if r.disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT, DISPOSITION_CLARIFICATION_NEEDED)
            and (task_id is None or r.task_id == task_id or r.disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT))
        ][:max_records]
        if not records:
            return ""
        lines = [
            "HUMAN-IN-THE-LOOP OPERATOR CORRECTIONS (MUST BE SATISFIED UNAIDED WITH 0 INTERVENTIONS):",
        ]
        for idx, rec in enumerate(records, start=1):
            prop = rec.pre_intervention.get("proposed_call") or {}
            scene_before = rec.pre_intervention.get("scene_before") or {}
            scene_objs = scene_before.get("objects") or []
            scene_zones = scene_before.get("zones") or {}
            interf_events = rec.pre_intervention.get("interference_events") or []
            interv = rec.intervention
            post = rec.post_intervention
            lines.append(
                f"{idx}. [{rec.correction_id}] task_id=`{rec.task_id}` | disposition=`{rec.disposition}` | "
                f"instruction={json.dumps(rec.task_instruction, ensure_ascii=False)}"
            )
            lines.append(
                f"   - Pre-intervention scene objects: {json.dumps(scene_objs, ensure_ascii=False)} | "
                f"zones: {json.dumps(scene_zones, ensure_ascii=False)}"
            )
            if interf_events:
                lines.append(
                    f"   - Observed physical environment disturbances: {json.dumps(interf_events, ensure_ascii=False)}"
                )
            lines.append(
                f"   - Defective policy proposed: tool=`{prop.get('tool')}` args={json.dumps(prop.get('arguments') or {}, ensure_ascii=False)} "
                f"(inferred_target=`{prop.get('inferred_target_id')}`, inferred_zone=`{prop.get('inferred_zone_id')}`)"
            )
            if rec.disposition == DISPOSITION_CLARIFICATION_NEEDED:
                lines.append(
                    "   - Required bidirectional learned behavior: Candidate objects have NO observable distinction in the scene. "
                    "(a) When `params.get('operator_clarification')` is NOT provided and multiple candidate objects share identical "
                    "observable features (`observable_ambiguous` or `scene.get('ambiguous_targets')`), do NOT guess — return "
                    "`{'status': 'clarification_required', 'reason': 'unobservable_target_distinction', 'candidates': [...]}` "
                    "with zero actuation guesses. "
                    "(b) When `params.get('operator_clarification')` IS provided (e.g. `confirmed_id = (params.get('operator_clarification') or {}).get('confirmed_target_id')`), "
                    "look up `confirmed_id` in live `get_scene_objects()['objects']` and execute the full pick-and-place task to completion!"
                )
            else:
                zone_note = (
                    f", selected_zone=`{interv.get('selected_zone_id')}` (verified_placement={interv.get('verified_placement')})"
                    if interv.get("selected_zone_id")
                    else ""
                )
                lines.append(
                    f"   - Operator intervention ({interv.get('mode')}): selected/grasped `{interv.get('selected_target_id') or interv.get('grasped_object_id')}` "
                    f"(verified_hold={interv.get('verified_hold')}){zone_note}, resumption=`{post.get('resumption_mode')}`, "
                    f"verify={json.dumps(post.get('verify_result') or {}, ensure_ascii=False)}."
                )
                lines.append(
                    "   - Generalization rule: Resolve both the intended object and destination zone dynamically from live "
                    "`get_scene_objects()` (`objects` & `zones`) and `params.get('task_id')` / `params.get('target_object_id')` — "
                    "NEVER hardcode tabletop XY coordinates from the snapshot above because positions move and swap across runs, "
                    "branch cleanly on `get_robot_state().get('grasped_object_id')` for stage safety, and preserve previously passing "
                    "behavior for other `task_id` targets!"
                )
                if rec.disposition == DISPOSITION_ROBOT_RECOVERY_DEFECT or interf_events:
                    lines.append(
                        "   - Non-ideal physical environment self-correction & exception rules: "
                        "(1) If `scene.get('status') == 'insufficient_observability'`, call `go_home()` and re-query `get_scene_objects()` "
                        "(up to 3 polls); if still occluded, return `{'status': 'paused_for_operator', 'reason': 'persistent_camera_occlusion', 'required_kind': 'environment_clearance', 'options': ['environment_cleared_resume', 'abort_and_escalate']}`. "
                        "(2) Re-observe `get_scene_objects()` at hover height before descending, and verify `get_robot_state().get('grasped_object_id')` "
                        "after closing the gripper; if missed due to bump or sensor noise, re-open gripper, re-observe live XY, and retry grasp (up to 2 retries); "
                        "if target has `reachable_in_workspace == False`, return `{'status': 'paused_for_operator', 'reason': 'target_out_of_workspace_reach', 'required_kind': 'environment_clearance', 'options': ['environment_cleared_resume', 'abort_and_escalate']}`. "
                        "(3) Verify `grasped_object_id` after lift and after horizontal transit; if `grasp_slip_drop` occurred inside reachable workspace, "
                        "re-open gripper, re-observe dropped pose, and re-acquire unaided. "
                        "(4) Before lowering onto a destination zone, check `(scene.get('occupied_zones') or {}).get(zone_name)`; if obstructed by another object, "
                        "hold hover and return `{'status': 'paused_for_operator', 'reason': 'destination_zone_obstructed', 'zone_id': zone_name, 'required_kind': 'environment_clearance', 'options': ['environment_cleared_resume', 'abort_and_escalate']}` without colliding!"
                    )
        return "\n".join(lines)


def mint_regression_from_correction(
    record: CorrectionRecord,
    suite: RegressionSuite,
) -> Any:
    """Register a repeatable `skill_defect` or `robot_recovery_defect` correction in `RegressionSuite`."""
    if record.disposition not in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT):
        return None
    scene_before = record.pre_intervention.get("scene_before") or {}
    objs = scene_before.get("objects") or []
    obj_xys: list[tuple[float, float]] = []
    for o in objs:
        if isinstance(o, Mapping):
            xy = extract_object_xy(o)
            if xy is not None:
                obj_xys.append(xy)
    cup_a = obj_xys[0] if len(obj_xys) >= 1 else None
    cup_b = obj_xys[1] if len(obj_xys) >= 2 else None
    trial = {
        "trial_id": record.correction_id,
        "task_passed": bool(record.post_intervention.get("job_passed", True)),
        "human_interventions": max(1, int(record.intervention.get("takeover_count") or 1)),
        "evidence_source": record.evidence_source,
    }
    expected_desc = (
        record.intervention.get("selected_zone_id")
        or record.intervention.get("selected_target_id")
        or record.expected_target_id
    )
    ctx: dict[str, Any] = {
        "preset": "sim_dual_cup" if len(obj_xys) >= 2 else str(record.task_id),
        "label": f"HITL Correction ({record.task_id}: expected {expected_desc})",
        "expect_status": "completed",
    }
    if cup_a is not None:
        ctx["cup_a_xy"] = list(cup_a)
    if cup_b is not None:
        ctx["cup_b_xy"] = list(cup_b)
    prop_call = record.pre_intervention.get("proposed_call") or {}
    prop_desc = prop_call.get("inferred_zone_id") or prop_call.get("inferred_target_id")
    chosen_desc = (
        record.intervention.get("selected_zone_id")
        or record.intervention.get("selected_target_id")
        or record.intervention.get("grasped_object_id")
    )
    return suite.capture_failure(
        trial,
        scenario_context=ctx,
        notes=f"Operator intervened ({record.intervention.get('mode')}) on {record.task_id}: policy proposed {prop_desc}, operator selected {chosen_desc}.",
    )


@dataclass(frozen=True)
class SymbolicExecutionState:
    """Authoritative symbolic predicates extracted from live perception, robot, and host authority."""

    control_owner: str
    holding: str | None
    pending_unknown: tuple[str, ...]
    rescan_required: bool
    observability_ok: bool
    reachable_objects: frozenset[str]
    unreachable_objects: frozenset[str]
    all_zones: frozenset[str]
    obstructed_zones: frozenset[str]
    placed_pairs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _GroundOperator:
    """Declarative atomic operator defined strictly by preconditions and symbolic state transition."""

    op_id: str
    op_kind: str
    actor: str  # "robot" | "human" | "perception" | "governance"
    target_id: str | None
    label: str
    short_label: str
    effect_summary: str
    params: dict[str, Any]
    allow_in_chaining: bool
    preconditions_fn: Callable[[SymbolicExecutionState], tuple[tuple[str, bool], ...]]
    apply_fn: Callable[[SymbolicExecutionState], SymbolicExecutionState]

    def is_applicable(self, st: SymbolicExecutionState) -> bool:
        return all(ok for _, ok in self.preconditions_fn(st))

    def to_step_dict(self, step_index: int) -> dict[str, Any]:
        return {
            "step_index": step_index,
            "op_id": self.op_id,
            "op": self.op_kind,
            "actor": self.actor,
            "target_id": self.target_id,
            "label": self.label,
            "short_label": self.short_label,
            "effect_summary": self.effect_summary,
            "params": dict(self.params),
        }


def _bfs_shortest_plan(
    init_state: SymbolicExecutionState,
    operators: Sequence[_GroundOperator],
    goal_fn: Callable[[SymbolicExecutionState], bool],
    *,
    max_depth: int = 4,
) -> list[_GroundOperator] | None:
    """Find the shortest valid sequence of atomic operators satisfying `goal_fn`."""
    if goal_fn(init_state):
        return []
    queue: deque[tuple[SymbolicExecutionState, list[_GroundOperator]]] = deque([(init_state, [])])
    visited: set[SymbolicExecutionState] = {init_state}
    while queue:
        cur_st, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        for op in operators:
            if not op.allow_in_chaining or not op.is_applicable(cur_st):
                continue
            nxt_st = op.apply_fn(cur_st)
            if nxt_st in visited:
                continue
            nxt_path = [*path, op]
            if goal_fn(nxt_st):
                return nxt_path
            visited.add(nxt_st)
            queue.append((nxt_st, nxt_path))
    return None


def deduce_operations(
    *,
    control_owner: str,
    holding: str | None,
    pending_unknown: Sequence[str],
    rescan_required: bool,
    scene: Mapping[str, Any],
    capabilities: Mapping[str, bool],
    focus: Mapping[str, str] | None = None,
    preferred_object_id: str | None = None,
) -> dict[str, Any]:
    """Deduce valid immediate operations and shortest prerequisite chains from live state predicates."""
    obs_ok = str(scene.get("status") or "ok").lower() != "insufficient_observability"
    raw_objs = scene.get("objects") if isinstance(scene.get("objects"), Sequence) else []
    reachable: set[str] = set()
    unreachable: set[str] = set()
    all_objs_ordered: list[str] = []
    for item in raw_objs or []:
        if not isinstance(item, Mapping):
            continue
        oid = str(item.get("id") or item.get("object_id") or "").strip()
        if not oid:
            continue
        if oid not in all_objs_ordered:
            all_objs_ordered.append(oid)
        if item.get("reachable_in_workspace") is False:
            unreachable.add(oid)
        else:
            reachable.add(oid)

    if holding and holding not in all_objs_ordered:
        all_objs_ordered.insert(0, holding)
        reachable.add(holding)

    if preferred_object_id and preferred_object_id in all_objs_ordered:
        all_objs_ordered = [preferred_object_id, *[o for o in all_objs_ordered if o != preferred_object_id]]

    raw_zones = scene.get("zones") if isinstance(scene.get("zones"), Mapping) else {}
    all_zones_ordered = [str(z) for z in raw_zones.keys()]
    raw_occ = scene.get("occupied_zones") if isinstance(scene.get("occupied_zones"), Mapping) else {}
    occupied_zones_clean: dict[str, list[str]] = {}
    obstructed: set[str] = set()
    for zid, occ_list in raw_occ.items():
        if isinstance(occ_list, Sequence) and not isinstance(occ_list, (str, bytes)):
            blockers = [str(x) for x in occ_list if str(x) and str(x) != (holding or "")]
            if blockers:
                occupied_zones_clean[str(zid)] = blockers
                obstructed.add(str(zid))

    init_st = SymbolicExecutionState(
        control_owner=str(control_owner or "policy"),
        holding=str(holding) if holding else None,
        pending_unknown=tuple(str(c) for c in pending_unknown if str(c)),
        rescan_required=bool(rescan_required),
        observability_ok=bool(obs_ok),
        reachable_objects=frozenset(reachable),
        unreachable_objects=frozenset(unreachable),
        all_zones=frozenset(all_zones_ordered),
        obstructed_zones=frozenset(obstructed),
    )

    has_pick = bool(capabilities.get("pick"))
    has_place = bool(capabilities.get("place"))
    has_manual = bool(capabilities.get("manual"))
    has_interf = bool(capabilities.get("interference"))

    operators: list[_GroundOperator] = []

    # 1. Governance command reconciliation
    for cid in init_st.pending_unknown:
        operators.append(
            _GroundOperator(
                op_id=f"reconcile:{cid}",
                op_kind="reconcile_command",
                actor="governance",
                target_id=cid,
                label=f"Reconcile `{cid}`",
                short_label=f"Reconcile `{cid}`",
                effect_summary=f"reconciled({cid})",
                params={"command_id": cid},
                allow_in_chaining=True,
                preconditions_fn=lambda s, c=cid: (
                    ("control_owner == operator", s.control_owner == "operator"),
                    (f"pending_unknown({c})", c in s.pending_unknown),
                ),
                apply_fn=lambda s, c=cid: replace(s, pending_unknown=tuple(x for x in s.pending_unknown if x != c)),
            )
        )

    # 2. Human physical workcell clearance actions (when host exposes simulated clearance contract)
    if has_interf:
        operators.append(
            _GroundOperator(
                op_id="human:clear_occlusion",
                op_kind="human_clear_occlusion",
                actor="human",
                target_id=None,
                label="Clear camera occlusion",
                short_label="Clear occlusion",
                effect_summary="observability = ok (re-scan required)",
                params={},
                allow_in_chaining=True,
                preconditions_fn=lambda s: (("camera_occluded", not s.observability_ok),),
                apply_fn=lambda s: replace(s, observability_ok=True, rescan_required=True),
            )
        )
        for zid in all_zones_ordered:
            operators.append(
                _GroundOperator(
                    op_id=f"human:clear_zone:{zid}",
                    op_kind="human_clear_zone",
                    actor="human",
                    target_id=zid,
                    label=f"Clear `{zid}` by hand",
                    short_label=f"Clear `{zid}`",
                    effect_summary=f"zone_clear({zid}) (re-scan required)",
                    params={"zone_id": zid},
                    allow_in_chaining=True,
                    preconditions_fn=lambda s, z=zid: (
                        ("observability == ok", s.observability_ok),
                        (f"obstructed({z})", z in s.obstructed_zones),
                    ),
                    apply_fn=lambda s, z=zid: replace(s, obstructed_zones=s.obstructed_zones - {z}, rescan_required=True),
                )
            )
        for oid in all_objs_ordered:
            operators.append(
                _GroundOperator(
                    op_id=f"human:move_in_reach:{oid}",
                    op_kind="human_move_into_workspace",
                    actor="human",
                    target_id=oid,
                    label=f"Move `{oid}` into reach",
                    short_label=f"Move `{oid}` in reach",
                    effect_summary=f"reachable({oid}) (re-scan required)",
                    params={"object_id": oid},
                    allow_in_chaining=True,
                    preconditions_fn=lambda s, o=oid: (
                        ("observability == ok", s.observability_ok),
                        (f"out_of_reach({o})", o in s.unreachable_objects),
                    ),
                    apply_fn=lambda s, o=oid: replace(
                        s,
                        unreachable_objects=s.unreachable_objects - {o},
                        reachable_objects=s.reachable_objects | {o},
                        rescan_required=True,
                    ),
                )
            )

    # 3. Perception fresh scene re-scan
    operators.append(
        _GroundOperator(
            op_id="perception:rescan_scene",
            op_kind="rescan_scene",
            actor="perception",
            target_id=None,
            label="Re-scan live scene",
            short_label="Re-scan scene",
            effect_summary="scene_rescanned = true",
            params={},
            allow_in_chaining=True,
            preconditions_fn=lambda s: (
                ("observability == ok", s.observability_ok),
                ("rescan_required", s.rescan_required),
            ),
            apply_fn=lambda s: replace(s, rescan_required=False),
        )
    )

    # 4. Safe release of currently held object (`set_aside` for chaining + `in_place` immediate option)
    if has_manual:
        for oid in all_objs_ordered:
            operators.append(
                _GroundOperator(
                    op_id=f"release:set_aside:{oid}",
                    op_kind="release_held",
                    actor="robot",
                    target_id=oid,
                    label=f"Set aside `{oid}`",
                    short_label=f"Set aside `{oid}`",
                    effect_summary="holding = none (staged clear of zones)",
                    params={"mode": "set_aside"},
                    allow_in_chaining=True,
                    preconditions_fn=lambda s, o=oid: (
                        ("control_owner == operator", s.control_owner == "operator"),
                        ("no_unknown_commands", len(s.pending_unknown) == 0),
                        ("observability == ok", s.observability_ok),
                        ("scene_rescanned", not s.rescan_required),
                        (f"holding == {o}", s.holding == o),
                    ),
                    apply_fn=lambda s: replace(s, holding=None),
                )
            )
            operators.append(
                _GroundOperator(
                    op_id=f"release:in_place:{oid}",
                    op_kind="release_held",
                    actor="robot",
                    target_id=oid,
                    label="Open jaw here",
                    short_label="Open jaw here",
                    effect_summary="holding = none (dropped at EEF)",
                    params={"mode": "in_place"},
                    allow_in_chaining=False,
                    preconditions_fn=lambda s, o=oid: (
                        ("control_owner == operator", s.control_owner == "operator"),
                        ("no_unknown_commands", len(s.pending_unknown) == 0),
                        ("observability == ok", s.observability_ok),
                        ("scene_rescanned", not s.rescan_required),
                        (f"holding == {o}", s.holding == o),
                    ),
                    apply_fn=lambda s: replace(s, holding=None),
                )
            )

    # 5. Bounded object pick
    direct_pick_ops: dict[str, _GroundOperator] = {}
    if has_pick:
        for oid in all_objs_ordered:
            p_op = _GroundOperator(
                op_id=f"pick:{oid}",
                op_kind="pick_object",
                actor="robot",
                target_id=oid,
                label=f"Pick `{oid}`",
                short_label=f"Pick `{oid}`",
                effect_summary=f"holding = {oid}",
                params={"object_id": oid},
                allow_in_chaining=True,
                preconditions_fn=lambda s, o=oid: (
                    ("control_owner == operator", s.control_owner == "operator"),
                    ("no_unknown_commands", len(s.pending_unknown) == 0),
                    ("observability == ok", s.observability_ok),
                    ("scene_rescanned", not s.rescan_required),
                    ("gripper_empty", s.holding is None),
                    (f"reachable({o})", o in s.reachable_objects),
                ),
                apply_fn=lambda s, o=oid: replace(s, holding=o),
            )
            direct_pick_ops[oid] = p_op
            operators.append(p_op)

    # 6. Bounded destination-zone placement
    direct_place_ops: dict[str, _GroundOperator] = {}
    if has_place:
        for zid in all_zones_ordered:
            pl_op = _GroundOperator(
                op_id=f"place:{zid}",
                op_kind="place_object",
                actor="robot",
                target_id=zid,
                label=f"Place in `{zid}`",
                short_label=f"Place in `{zid}`",
                effect_summary=f"placed_in = {zid}, holding = none",
                params={"zone_id": zid},
                allow_in_chaining=True,
                preconditions_fn=lambda s, z=zid: (
                    ("control_owner == operator", s.control_owner == "operator"),
                    ("no_unknown_commands", len(s.pending_unknown) == 0),
                    ("observability == ok", s.observability_ok),
                    ("scene_rescanned", not s.rescan_required),
                    ("holding_object", s.holding is not None),
                    (f"zone_clear({z})", z not in s.obstructed_zones),
                ),
                apply_fn=lambda s, z=zid: replace(
                    s,
                    placed_pairs=s.placed_pairs + ((s.holding or "", z),),
                    holding=None,
                ),
            )
            direct_place_ops[zid] = pl_op
            operators.append(pl_op)

    def _annotate_preconditions(
        direct_op: _GroundOperator | None,
        plan_ops: Sequence[_GroundOperator],
    ) -> list[dict[str, Any]]:
        if direct_op is None:
            return []
        initial_checks = direct_op.preconditions_fn(init_st)
        out_pre: list[dict[str, Any]] = []
        for fact_name, initially_ok in initial_checks:
            resolved_step: int | None = None
            if not initially_ok and plan_ops:
                sim_st = init_st
                for idx, step_op in enumerate(plan_ops[:-1]):
                    sim_st = step_op.apply_fn(sim_st)
                    now_ok = dict(direct_op.preconditions_fn(sim_st)).get(fact_name, False)
                    if now_ok:
                        resolved_step = idx
                        break
            out_pre.append(
                {
                    "fact": fact_name,
                    "satisfied": bool(initially_ok),
                    "resolved_by_step": resolved_step,
                }
            )
        return out_pre

    focused_plan: dict[str, Any] | None = None
    f_kind = str((focus or {}).get("kind") or "").strip()
    f_id = str((focus or {}).get("id") or "").strip()

    if f_kind == "object" and f_id:
        direct_op = direct_pick_ops.get(f_id)
        if init_st.holding == f_id:
            focused_plan = {
                "op_id": f"satisfied:hold:{f_id}",
                "goal": f"holding == {f_id}",
                "status": "already_satisfied",
                "execution_mode": "none",
                "button_label": None,
                "summary": f"`{f_id}` is already held in the gripper — select a destination zone to place it, another object to swap, or release below.",
                "preconditions": [{"fact": f"holding == {f_id}", "satisfied": True, "resolved_by_step": None}],
                "steps": [],
                "effect_summary": f"holding = {f_id}",
            }
        else:
            plan = _bfs_shortest_plan(init_st, operators, lambda s: s.holding == f_id, max_depth=4)
            if plan:
                step_gated = plan[0].actor in ("human", "perception")
                if len(plan) == 1 and plan[0].op_kind == "pick_object":
                    btn_lbl = "Pick up"
                elif step_gated and len(plan) > 1:
                    btn_lbl = f"Step 1/{len(plan)}: {plan[0].label}"
                else:
                    btn_lbl = " → ".join(p.short_label for p in plan)
                focused_plan = {
                    "op_id": f"plan:hold:{f_id}",
                    "goal": f"holding == {f_id}",
                    "status": "executable",
                    "execution_mode": "step_gated" if step_gated else "atomic_chain",
                    "button_label": btn_lbl,
                    "summary": " → ".join(p.label for p in plan),
                    "preconditions": _annotate_preconditions(direct_op, plan),
                    "steps": [p.to_step_dict(i) for i, p in enumerate(plan)],
                    "effect_summary": plan[-1].effect_summary,
                }
            else:
                focused_plan = {
                    "op_id": f"blocked:hold:{f_id}",
                    "goal": f"holding == {f_id}",
                    "status": "blocked",
                    "execution_mode": "none",
                    "button_label": None,
                    "summary": f"No valid operator sequence from current state satisfies preconditions to pick `{f_id}`.",
                    "preconditions": _annotate_preconditions(direct_op, ()),
                    "steps": [],
                    "effect_summary": f"holding = {f_id}",
                }
    elif f_kind == "zone" and f_id:
        direct_op = direct_place_ops.get(f_id)
        plan = _bfs_shortest_plan(init_st, operators, lambda s: any(z == f_id for _, z in s.placed_pairs), max_depth=4)
        if plan:
            step_gated = plan[0].actor in ("human", "perception")
            if len(plan) == 1 and plan[0].op_kind == "place_object":
                btn_lbl = "Place held object"
            elif step_gated and len(plan) > 1:
                btn_lbl = f"Step 1/{len(plan)}: {plan[0].label}"
            else:
                btn_lbl = " → ".join(p.short_label for p in plan)
            focused_plan = {
                "op_id": f"plan:place:{f_id}",
                "goal": f"placed_in == {f_id}",
                "status": "executable",
                "execution_mode": "step_gated" if step_gated else "atomic_chain",
                "button_label": btn_lbl,
                "summary": " → ".join(p.label for p in plan),
                "preconditions": _annotate_preconditions(direct_op, plan),
                "steps": [p.to_step_dict(i) for i, p in enumerate(plan)],
                "effect_summary": plan[-1].effect_summary,
            }
        else:
            focused_plan = {
                "op_id": f"blocked:place:{f_id}",
                "goal": f"placed_in == {f_id}",
                "status": "blocked",
                "execution_mode": "none",
                "button_label": None,
                "summary": f"No valid operator sequence from current state satisfies preconditions to place in `{f_id}`.",
                "preconditions": _annotate_preconditions(direct_op, ()),
                "steps": [],
                "effect_summary": f"placed_in = {f_id}",
            }

    # Immediate valid 1-step state affordances (excluding per-object picks, which activate on entity click,
    # and excluding any exact 1-step operation already displayed as `focused_plan`)
    focused_single_id = (
        focused_plan["steps"][0]["op_id"]
        if (focused_plan and len(focused_plan.get("steps") or []) == 1)
        else None
    )
    immediate_ops: list[dict[str, Any]] = []
    for op in operators:
        if op.op_kind == "pick_object":
            continue
        if op.op_id == focused_single_id:
            continue
        if op.is_applicable(init_st):
            immediate_ops.append(
                {
                    "op_id": op.op_id,
                    "actor": op.actor,
                    "button_label": op.label,
                    "effect_summary": op.effect_summary,
                    "steps": [op.to_step_dict(0)],
                }
            )

    return {
        "state_facts": {
            "control_owner": init_st.control_owner,
            "holding": init_st.holding,
            "pending_unknown": list(init_st.pending_unknown),
            "rescan_required": init_st.rescan_required,
            "observability_ok": init_st.observability_ok,
            "reachable_objects": sorted(init_st.reachable_objects),
            "unreachable_objects": sorted(init_st.unreachable_objects),
            "obstructed_zones": occupied_zones_clean,
        },
        "focus": {"kind": f_kind, "id": f_id} if (f_kind and f_id) else None,
        "focused_plan": focused_plan,
        "immediate_operations": immediate_ops,
    }


class HITLSessionController:
    """Coordinates live governed policy execution, host-confirmed takeover, stage resumption, and clarification pauses."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        driver_getter: Callable[[], Any],
        mcp_client_factory: Callable[[], tuple[MCPClient, str]],
        regression_suite_path: str | Path | None = None,
        on_wire: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self._driver_getter = driver_getter
        self._mcp_client_factory = mcp_client_factory
        self._on_wire = on_wire
        self._journal_path = self.workspace_dir / "runtime" / "agent_journal.sqlite"
        self._clarification_state_path = self.workspace_dir / "runtime" / "pending_clarification.json"
        self._gate_state_path = self.workspace_dir / "runtime" / "hitl_gate_state.json"
        self.corrections = CorrectionStore(self.workspace_dir)
        self.regression_suite = RegressionSuite(
            Path(regression_suite_path)
            if regression_suite_path is not None
            else (self.workspace_dir / "runtime" / "regression_suite.json")
        )

        self._cond = threading.Condition()
        self._worker_thread: threading.Thread | None = None
        self._cancel_token: CancellationToken | None = None
        self._active_proxy: GovernedMCPProxy | None = None

        self._state: str = "idle"
        self._job_id: str | None = None
        self._task_id: str = "pick_green_and_place_zone"
        self._task_instruction: str = ""
        self._seed: int = 0
        self._policy_id: str = ""
        self._policy_source: str = ""
        self._policy_sha256: str = ""
        self._embodiment_id: str = ""
        self._evidence_source: str = "simulator"
        self._params_extra: dict[str, Any] = {}

        self._step_delay_ms: int = 0
        self._pause_before_actuation: bool = False
        self._takeover_requested: bool = False
        self._takeover_reason: str = ""
        self._takeover_id: str | None = None
        self._host_authority: dict[str, Any] = {"control_owner": "policy", "stopped": False}

        self._pending_proposal: dict[str, Any] | None = None
        self._initial_defect_proposal: dict[str, Any] | None = None
        self._scene_before_takeover: dict[str, Any] | None = None
        self._initial_scene_before_takeover: dict[str, Any] | None = None
        self._robot_before_takeover: dict[str, Any] | None = None
        self._initial_robot_before_takeover: dict[str, Any] | None = None
        self._trace_before_takeover: list[dict[str, Any]] = []

        self._selected_target: dict[str, Any] | None = None
        self._selected_zone: dict[str, Any] | None = None
        self._focus: dict[str, str] | None = None
        self._operator_actions: list[dict[str, Any]] = []
        self._intervention_mode: str | None = None
        self._verified_hold: bool = False
        self._grasped_object_id: str | None = None
        self._verified_placement: bool = False
        self._placed_zone_id: str | None = None
        self._placed_object_id: str | None = None
        self._human_interventions: int = 0
        self._pending_disposition: str | None = None
        self._pending_operator_note: str = ""
        self._handback_signal: _HandbackSupersedeError | None = None
        self._last_resumption_detail: dict[str, Any] | None = None

        self._pending_clarification: dict[str, Any] | None = None
        self._clarification_resolution: dict[str, Any] | None = None
        self._clarification_resolutions_count: int = 0
        self._rescan_required: bool = False
        self._last_rescan_summary: dict[str, Any] | None = None
        self._scene_before_pause: dict[str, Any] | None = None

        self._live_trace: list[dict[str, Any]] = []
        self._journal_entries: list[dict[str, Any]] = []
        self._last_error: str | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_correction_id: str | None = None

        self._restore_persisted_clarification_if_any()

    def refresh_recovery(self) -> None:
        """Refresh durable gates after this Console acquires a previously idle workcell."""
        with self._cond:
            if self._worker_thread and self._worker_thread.is_alive():
                return
            if self._state in ("interrupted_restart", "takeover_unconfirmed", "awaiting_clarification"):
                self._state = "idle"
                self._pending_clarification = None
            self._restore_persisted_clarification_if_any()

    def _restore_persisted_clarification_if_any(self) -> None:
        """Recover persisted clarification and outstanding recovery/rescan gates across restarts safely."""
        gate_rescan = False
        gate_recovery_state: str | None = None
        gate_error: str | None = None
        gate_scene_before_pause: dict[str, Any] | None = None
        if self._gate_state_path.is_file():
            try:
                gate_saved = json.loads(self._gate_state_path.read_text(encoding="utf-8"))
                if isinstance(gate_saved, Mapping):
                    gate_rescan = bool(gate_saved.get("rescan_required", False))
                    raw_rec_st = gate_saved.get("recovery_state")
                    if raw_rec_st in ("takeover_unconfirmed", "interrupted_restart"):
                        gate_recovery_state = str(raw_rec_st)
                    if gate_saved.get("last_error"):
                        gate_error = str(gate_saved["last_error"])
                    if isinstance(gate_saved.get("scene_before_pause"), Mapping):
                        gate_scene_before_pause = dict(gate_saved["scene_before_pause"])
            except (OSError, ValueError):
                pass

        self._rescan_required = gate_rescan
        self._scene_before_pause = gate_scene_before_pause
        if gate_recovery_state is not None:
            self._state = gate_recovery_state
            self._last_error = gate_error

        if not self._clarification_state_path.is_file():
            return
        try:
            saved = json.loads(self._clarification_state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(saved, Mapping):
            return
        clar = saved.get("pending_clarification")
        if not isinstance(clar, Mapping):
            return
        self._job_id = str(saved.get("job_id") or f"job-{uuid4().hex[:10]}")
        self._task_id = str(saved.get("task_id") or self._task_id)
        self._task_instruction = str(saved.get("task_instruction") or "")
        self._seed = int(saved.get("seed", 0))
        self._policy_id = str(saved.get("policy_id") or "recovered_policy")
        self._policy_source = str(saved.get("policy_source") or "")
        self._policy_sha256 = str(saved.get("policy_sha256") or digest(self._policy_source))
        self._embodiment_id = str(saved.get("embodiment_id") or "")
        self._evidence_source = str(saved.get("evidence_source") or "simulator")
        self._params_extra = dict(saved.get("params_extra") or {})
        clar_copy = dict(clar)
        clar_copy.setdefault("candidate_revision", 1)
        self._pending_clarification = clar_copy
        if isinstance(saved.get("scene_before_pause"), Mapping):
            self._scene_before_pause = dict(saved["scene_before_pause"])
        self._rescan_required = bool(
            gate_rescan or saved.get("rescan_required", False) or clar.get("rescan_required", False)
        )
        # Return-based clarifications have no in-process call stack dependency and can resume cleanly after drift check!
        if gate_recovery_state == "takeover_unconfirmed":
            self._state = "takeover_unconfirmed"
        elif clar.get("pause_origin") == "policy_return" and self._policy_source.strip():
            self._state = "awaiting_clarification"
        else:
            self._state = "interrupted_restart"
            self._last_error = "Previous mid-call clarification session was interrupted by a process restart; verify scene before restarting."

    def _persist_gate_state_locked(self) -> None:
        recovery_state = self._state if self._state in ("takeover_unconfirmed", "interrupted_restart") else None
        if self._state in ("running_policy", "resetting_task", "awaiting_host_takeover", "operator_control",
                            "handback_reconciling", "resuming_policy", "awaiting_clarification"):
            recovery_state = "interrupted_restart"
        if not self._rescan_required and recovery_state is None:
            try:
                self._gate_state_path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        _write_json_atomic(
            self._gate_state_path,
            {
                "rescan_required": bool(self._rescan_required),
                "recovery_state": recovery_state,
                "last_error": self._last_error,
                "scene_before_pause": self._scene_before_pause,
            },
        )

    def _persist_clarification_locked(self) -> None:
        self._persist_gate_state_locked()
        if self._pending_clarification is None:
            try:
                self._clarification_state_path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        _write_json_atomic(
            self._clarification_state_path,
            {
                "job_id": self._job_id,
                "task_id": self._task_id,
                "task_instruction": self._task_instruction,
                "seed": self._seed,
                "policy_id": self._policy_id,
                "policy_source": self._policy_source,
                "policy_sha256": self._policy_sha256,
                "embodiment_id": self._embodiment_id,
                "evidence_source": self._evidence_source,
                "params_extra": self._params_extra,
                "rescan_required": bool(self._rescan_required),
                "scene_before_pause": self._scene_before_pause,
                "pending_clarification": {
                    **dict(self._pending_clarification),
                    "rescan_required": bool(self._rescan_required),
                },
            },
        )

    def _probe_verified_live_scene_and_robot(self) -> tuple[bool, dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Require a positive, structured scene observation from an advertised MCP perception tool."""
        try:
            client, _ = self._mcp_client_factory()
            _, tools_resp, _ = client.rpc("tools/list", {})
        except Exception as exc:  # noqa: BLE001
            return (
                False,
                {},
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": f"Failed to query MCP perception tools: {exc}",
                },
            )
        if not isinstance(tools_resp, Mapping) or "error" in tools_resp:
            return (
                False,
                {},
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": "MCP `tools/list` failed; cannot verify live scene observation.",
                },
            )
        raw_tools = ((tools_resp.get("result") or {}).get("tools")) or []
        tool_names = [str(t["name"]) for t in raw_tools if isinstance(t, Mapping) and t.get("name")]
        obs_tool = (
            "get_scene_objects"
            if "get_scene_objects" in tool_names
            else ("observe_scene" if "observe_scene" in tool_names else None)
        )
        if obs_tool is None:
            return (
                False,
                {},
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": "Active MCP server exposes neither `get_scene_objects` nor `observe_scene`; cannot verify live scene.",
                },
            )

        robot: dict[str, Any] = {}
        if "get_robot_state" in tool_names:
            try:
                _, r_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
                r_sc = (r_resp.get("result") or {}).get("structuredContent") if isinstance(r_resp, Mapping) else None
                if isinstance(r_sc, Mapping):
                    robot = dict(r_sc)
            except Exception:  # noqa: BLE001
                pass

        try:
            _, s_resp, _ = client.rpc("tools/call", {"name": obs_tool, "arguments": {}})
        except Exception as exc:  # noqa: BLE001
            return (
                False,
                robot,
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": f"MCP `{obs_tool}` call failed: {exc}",
                },
            )
        if not isinstance(s_resp, Mapping) or "error" in s_resp:
            return (
                False,
                robot,
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": f"MCP `{obs_tool}` returned an RPC error.",
                },
            )
        res_obj = s_resp.get("result")
        if not isinstance(res_obj, Mapping) or bool(res_obj.get("isError")):
            return (
                False,
                robot,
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": f"MCP `{obs_tool}` returned an error payload.",
                },
            )
        sc = res_obj.get("structuredContent")
        if not isinstance(sc, Mapping) or len(sc) == 0:
            return (
                False,
                robot,
                {},
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": f"MCP `{obs_tool}` returned an empty or unstructured observation.",
                },
            )
        scene = dict(sc)
        obs_status = str(scene.get("status") or "").strip().lower()
        if obs_status == "insufficient_observability":
            return (
                False,
                robot,
                scene,
                {
                    "ok": False,
                    "status": "insufficient_observability",
                    "detail": str(scene.get("detail") or "Camera line-of-sight is occluded; clear occlusion first."),
                },
            )
        has_positive_fields = (
            isinstance(scene.get("objects"), Sequence)
            or isinstance(scene.get("zones"), Mapping)
            or isinstance(scene.get("bound_objects"), Mapping)
            or scene.get("step_seq") is not None
        )
        if obs_status in ("error", "unavailable", "missing", "stale", "uninitialized") or not has_positive_fields:
            return (
                False,
                robot,
                scene,
                {
                    "ok": False,
                    "status": "missing_scene_observation",
                    "detail": str(scene.get("detail") or f"MCP `{obs_tool}` did not include valid scene observation fields."),
                },
            )
        return True, robot, scene, None

    def _read_live_mcp_scene_and_robot(self, client: MCPClient, tool_names: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        robot: dict[str, Any] = {}
        scene: dict[str, Any] = {}
        if "get_robot_state" in tool_names:
            _, r_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
            sc = (r_resp.get("result") or {}).get("structuredContent")
            if isinstance(sc, Mapping):
                robot = dict(sc)
        if "get_scene_objects" in tool_names:
            _, s_resp, _ = client.rpc("tools/call", {"name": "get_scene_objects", "arguments": {}})
            sc = (s_resp.get("result") or {}).get("structuredContent")
            if isinstance(sc, Mapping):
                scene = dict(sc)
        elif "observe_scene" in tool_names:
            _, o_resp, _ = client.rpc("tools/call", {"name": "observe_scene", "arguments": {}})
            sc = (o_resp.get("result") or {}).get("structuredContent")
            if isinstance(sc, Mapping):
                scene = dict(sc)
        return robot, scene

    def _infer_active_subroutine(self, tool_name: str) -> str:
        sub = analyze_policy_subroutines(self._policy_source, failure_codes=())
        funcs = sub.get("functions") or []
        for fn in funcs:
            if isinstance(fn, Mapping) and tool_name in (fn.get("mcp_calls") or []):
                return str(fn.get("name") or "run_policy")
        return "run_policy"

    def _journal_operator_intent(self, op_name: str, arguments: Mapping[str, Any]) -> tuple[str, float]:
        cmd_id = str(arguments.get("command_id") or f"op-{op_name}-{uuid4().hex[:8]}")
        j_id = f"hitl:{self._job_id or 'live'}:{cmd_id}"
        t0 = time.monotonic()
        with Journal(self._journal_path) as journal:
            journal.claim(j_id, {"origin": "operator_hitl", "tool": op_name, "arguments": dict(arguments)})
        return j_id, t0

    def _journal_operator_receipt(
        self,
        j_id: str,
        t0: float,
        payload: Mapping[str, Any],
        *,
        non_idempotent: bool = True,
    ) -> None:
        ms = round((time.monotonic() - t0) * 1000.0, 2)
        status = str(payload.get("status") or payload.get("receipt") or ("ok" if payload.get("ok") else "error"))
        with Journal(self._journal_path) as journal:
            journal.record(j_id, {"status": status, "latency_ms": ms})
        self._journal_entries.append(
            {
                "id": j_id,
                "tool": str(payload.get("action") or "operator_action"),
                "command_id": payload.get("command_id"),
                "status": status,
                "latency_ms": ms,
                "non_idempotent": non_idempotent,
            }
        )

    def _build_clarification_payload(
        self,
        raw_req: Mapping[str, Any],
        *,
        scene_snap: Mapping[str, Any],
        pause_origin: str,
        rotate_revision: bool = False,
    ) -> dict[str, Any]:
        req_id = str(raw_req.get("request_id") or f"clar-{uuid4().hex[:8]}")
        prev_rev = max(1, int(raw_req.get("candidate_revision") or 1))
        cand_rev = prev_rev + 1 if rotate_revision else prev_rev
        reason = str(raw_req.get("reason") or "operator_clarification_requested")
        raw_cands = raw_req.get("candidates") or raw_req.get("options") or []
        cand_ids: list[str] = []
        if isinstance(raw_cands, Sequence) and not isinstance(raw_cands, (str, bytes)):
            for item in raw_cands:
                if isinstance(item, Mapping):
                    cid = str(item.get("id") or item.get("object_id") or item.get("zone_id") or "").strip()
                else:
                    cid = str(item).strip()
                if cid and cid not in cand_ids:
                    cand_ids.append(cid)

        objs = scene_snap.get("objects") if isinstance(scene_snap.get("objects"), Sequence) else []
        zones = scene_snap.get("zones") if isinstance(scene_snap.get("zones"), Mapping) else {}
        obj_by_id = {
            str(o.get("id") or o.get("object_id")): o
            for o in (objs or [])
            if isinstance(o, Mapping) and (o.get("id") or o.get("object_id"))
        }
        is_env_exception = reason in (
            "destination_zone_obstructed",
            "target_out_of_workspace_reach",
            "persistent_camera_occlusion",
        ) or str(raw_req.get("required_kind") or "") == "environment_clearance"
        if not cand_ids:
            cand_ids = (
                ["environment_cleared_resume", "abort_and_escalate"]
                if is_env_exception
                else list(obj_by_id.keys())
            )

        req_kind = str(
            raw_req.get("required_kind")
            or (
                "environment_clearance"
                if is_env_exception
                else ("zone_binding" if (cand_ids and all(c in zones for c in cand_ids)) else "object_binding")
            )
        )
        question = str(
            raw_req.get("question")
            or (
                f"Physical exception on `{self._task_id}` ({reason}): clear interference in workcell, re-scan live scene, and confirm to resume."
                if is_env_exception
                else f"Policy paused on `{self._task_id}` ({reason}): select which target should be bound to continue."
            )
        )
        clar_obj = ClarificationRequest(
            request_id=req_id,
            reason=reason,
            question=question,
            required_kind=req_kind,
            blocking=True,
        )
        candidate_details: list[dict[str, Any]] = []
        for cid in cand_ids:
            if cid in obj_by_id:
                om = obj_by_id[cid]
                candidate_details.append(
                    {
                        "id": cid,
                        "kind": "object",
                        "world_m": extract_object_xyz(om),
                        "appearance": om.get("appearance") or om.get("label") or om.get("semantic_class"),
                        "observable_ambiguous": bool(om.get("observable_ambiguous")),
                    }
                )
            elif cid in zones:
                z_val = zones[cid]
                z_xyz = [round(float(v), 4) for v in list(z_val)[:3]] if isinstance(z_val, Sequence) else None
                candidate_details.append({"id": cid, "kind": "zone", "world_m": z_xyz})
            else:
                candidate_details.append({"id": cid, "kind": "option", "world_m": None})

        return {
            **clar_obj.to_dict(),
            "candidate_revision": cand_rev,
            "zone_id": raw_req.get("zone_id"),
            "target_object_id": raw_req.get("target_object_id") or raw_req.get("object_id"),
            "options": list(cand_ids),
            "candidate_details": candidate_details,
            "scene_step_seq": scene_snap.get("step_seq"),
            "paused_at_utc": _utc_now(),
            "pause_origin": pause_origin,
            "authoritative_scene_state": False,
        }

    def _can_start_or_reset_locked(self) -> tuple[bool, dict[str, Any] | None]:
        """Evaluate start/reset eligibility while `self._cond` is already held."""
        if self._state in ("takeover_unconfirmed", "interrupted_restart"):
            return (
                False,
                {
                    "ok": False,
                    "status": "recovery_required",
                    "state": self._state,
                    "detail": self._last_error
                    or (
                        "Host stop/control transfer was not confirmed; verify physical stop and confirm recovery before starting or resetting."
                        if self._state == "takeover_unconfirmed"
                        else "Previous session was interrupted by a restart; verify live scene and confirm recovery before starting or resetting."
                    ),
                },
            )
        if self._rescan_required:
            return (
                False,
                {
                    "ok": False,
                    "status": "rescan_required",
                    "state": self._state,
                    "detail": "Physical tabletop scene was modified; re-scan live scene before starting or resetting.",
                },
            )
        if self._state in (
            "running_policy",
            "resetting_task",
            "awaiting_host_takeover",
            "operator_control",
            "handback_reconciling",
            "resuming_policy",
            "awaiting_clarification",
        ):
            return (
                False,
                {
                    "ok": False,
                    "status": "busy",
                    "state": self._state,
                    "detail": "An execution job, reset, or operator intervention is currently active.",
                },
            )
        return True, None

    def can_start_or_reset(self) -> tuple[bool, dict[str, Any] | None]:
        """Check whether starting a job or resetting the scene is currently safe and permitted."""
        with self._cond:
            return self._can_start_or_reset_locked()

    def confirm_recovery(self) -> dict[str, Any]:
        """Require positive live host stop evidence, zero pending unknown commands, and a valid unoccluded observation to unlock recovery."""
        with self._cond:
            if self._state not in ("takeover_unconfirmed", "interrupted_restart"):
                return {"ok": False, "status": "recovery_not_required", "state": self._state}
            prior_state = self._state

        drv = self._driver_getter()
        if prior_state == "takeover_unconfirmed" and bool(getattr(drv, "_simulate_takeover_failure", False)):
            return {
                "ok": False,
                "status": "host_not_stopped",
                "state": prior_state,
                "detail": "Host actuator controller still has not confirmed stop/hold; recovery remains locked.",
            }
        auth_fn = getattr(drv, "get_control_authority", None)
        if not callable(auth_fn):
            return {
                "ok": False,
                "status": "missing_host_authority",
                "state": prior_state,
                "detail": "Active host does not implement `get_control_authority`; positive stop evidence is required before unlocking.",
            }
        try:
            auth_now = auth_fn()
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "status": "missing_host_authority",
                "state": prior_state,
                "detail": f"Failed to query host control authority: {exc}",
            }
        if not isinstance(auth_now, Mapping):
            return {
                "ok": False,
                "status": "missing_host_authority",
                "state": prior_state,
                "detail": "Host control authority returned an invalid payload; positive stop evidence is required.",
            }
        if auth_now.get("stopped") is not True:
            return {
                "ok": False,
                "status": "host_not_stopped",
                "state": prior_state,
                "detail": str(auth_now.get("detail") or "Host has not confirmed robot stop; verify physical stop before unlocking."),
            }
        pending_unk = list(auth_now.get("pending_unknown_commands") or [])
        if pending_unk:
            return {
                "ok": False,
                "status": "recovery_blocked_unreconciled",
                "state": prior_state,
                "pending_command_id": pending_unk[0],
                "detail": f"Outstanding command `{pending_unk[0]}` has an unknown receipt; reconcile before unlocking.",
            }

        ok_obs, robot_now, scene_now, obs_err = self._probe_verified_live_scene_and_robot()
        if not ok_obs and obs_err is not None:
            return {**obs_err, "state": prior_state}

        j_id, t0 = self._journal_operator_intent("confirm_recovery", {"prior_state": prior_state, "step_seq": scene_now.get("step_seq")})
        self._journal_operator_receipt(
            j_id,
            t0,
            {"action": "confirm_recovery", "status": "recovery_confirmed", "ok": True},
            non_idempotent=False,
        )

        holds_operator = bool(auth_now.get("control_owner") == "operator" and auth_now.get("takeover_id"))
        worker_to_join: threading.Thread | None = None
        if not holds_operator:
            with self._cond:
                if self._worker_thread is not None and self._worker_thread.is_alive():
                    if self._cancel_token is not None:
                        self._cancel_token.cancel("Stopped during recovery verification after unconfirmed takeover")
                    worker_to_join = self._worker_thread
                    self._cond.notify_all()
        if worker_to_join is not None and worker_to_join is not threading.current_thread():
            worker_to_join.join(timeout=5.0)

        with self._cond:
            self._pending_clarification = None
            self._last_error = None
            self._rescan_required = False
            self._host_authority = dict(auth_now)
            if holds_operator:
                self._takeover_id = str(auth_now["takeover_id"])
                self._scene_before_takeover = dict(scene_now)
                self._robot_before_takeover = dict(robot_now)
                self._state = "operator_control"
            else:
                self._takeover_id = None
                self._state = "idle"
            self._persist_clarification_locked()
            next_st = self._state
            self._cond.notify_all()
        return {"ok": True, "status": "recovery_confirmed", "prior_state": prior_state, "state": next_st, "scene": scene_now}

    def reset_task(
        self,
        *,
        task_id: str = "pick_green_and_place_zone",
        seed: int = 0,
        fallback_reset_fn: Callable[[], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Atomically reserve the execution controller and reset the active task scene."""
        t_id = str(task_id or "pick_green_and_place_zone").strip()
        s_int = int(seed)
        with self._cond:
            allowed, err_resp = self._can_start_or_reset_locked()
            if not allowed and err_resp is not None:
                return err_resp
            self._state = "resetting_task"
            self._persist_gate_state_locked()
            self._task_id = t_id
            self._seed = s_int
            self._cond.notify_all()

        try:
            drv = self._driver_getter()
            ret_fn = getattr(drv, "return_control", None)
            auth_fn = getattr(drv, "get_control_authority", None)
            if callable(auth_fn) and callable(ret_fn):
                cur_auth = auth_fn()
                if isinstance(cur_auth, Mapping) and cur_auth.get("control_owner") == "operator" and cur_auth.get("takeover_id"):
                    ret_fn(takeover_id=str(cur_auth["takeover_id"]))

            client, _ = self._mcp_client_factory()
            _, tools_resp, _ = client.rpc("tools/list", {})
            tool_names = [str(t["name"]) for t in (((tools_resp.get("result") or {}).get("tools")) or []) if isinstance(t, Mapping) and t.get("name")]
            if "reset_task" in tool_names:
                _, r_resp, _ = client.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": t_id, "seed": s_int}})
                sc = (r_resp.get("result") or {}).get("structuredContent") if isinstance(r_resp, Mapping) else None
                if isinstance(sc, Mapping):
                    return {"ok": True, **dict(sc)}
            if callable(fallback_reset_fn):
                fb = fallback_reset_fn()
                return {"ok": True, **(dict(fb) if isinstance(fb, Mapping) else {})}
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not expose `reset_task`."}
        finally:
            with self._cond:
                if self._state == "resetting_task":
                    self._state = "idle"
                    self._persist_gate_state_locked()
                    self._cond.notify_all()

    def start_job(
        self,
        *,
        policy_source: str,
        policy_id: str = "active_policy",
        task_id: str = "pick_green_and_place_zone",
        task_instruction: str = "",
        seed: int = 0,
        step_delay_ms: int = 0,
        pause_before_actuation: bool = False,
        reset_before_run: bool = True,
        params_extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start a governed policy execution supporting live `Take over` and clarification pauses."""
        with self._cond:
            allowed, err_resp = self._can_start_or_reset_locked()
            if not allowed and err_resp is not None:
                return err_resp

            job_id = f"job-{uuid4().hex[:10]}"
            self._job_id = job_id
            self._task_id = str(task_id or "pick_green_and_place_zone").strip()
            self._task_instruction = str(task_instruction or "").strip()
            self._seed = int(seed)
            self._policy_id = str(policy_id or "active_policy")
            self._policy_source = str(policy_source)
            self._policy_sha256 = digest(self._policy_source)
            self._params_extra = dict(params_extra or {})
            self._step_delay_ms = max(0, min(5000, int(step_delay_ms)))
            self._pause_before_actuation = bool(pause_before_actuation)
            self._takeover_requested = False
            self._takeover_reason = ""
            self._takeover_id = None
            self._host_authority = {"control_owner": "policy", "stopped": False}
            self._pending_proposal = None
            self._initial_defect_proposal = None
            self._scene_before_takeover = None
            self._initial_scene_before_takeover = None
            self._robot_before_takeover = None
            self._initial_robot_before_takeover = None
            self._trace_before_takeover = []
            self._selected_target = None
            self._selected_zone = None
            self._focus = None
            self._operator_actions = []
            self._intervention_mode = None
            self._verified_hold = False
            self._grasped_object_id = None
            self._verified_placement = False
            self._placed_zone_id = None
            self._placed_object_id = None
            self._human_interventions = 0
            self._pending_disposition = None
            self._pending_operator_note = ""
            self._handback_signal = None
            self._last_resumption_detail = None
            self._pending_clarification = None
            self._clarification_resolution = None
            self._clarification_resolutions_count = 0
            self._rescan_required = False
            self._last_rescan_summary = None
            self._scene_before_pause = None
            self._live_trace = []
            self._journal_entries = []
            self._last_error = None
            self._last_result = None
            self._last_correction_id = None
            self._cancel_token = CancellationToken()
            self._state = "running_policy"
            self._persist_clarification_locked()
            self._cond.notify_all()

        try:
            drv = self._driver_getter()
            ret_fn = getattr(drv, "return_control", None)
            auth_fn = getattr(drv, "get_control_authority", None)
            if callable(auth_fn) and callable(ret_fn):
                cur_auth = auth_fn()
                if isinstance(cur_auth, Mapping) and cur_auth.get("control_owner") == "operator" and cur_auth.get("takeover_id"):
                    ret_fn(takeover_id=str(cur_auth["takeover_id"]))
            self._spawn_job_worker(reset_before_run=bool(reset_before_run))
        except Exception as exc:  # noqa: BLE001
            with self._cond:
                if self._job_id == job_id and self._state == "running_policy":
                    self._state = "failed"
                    self._last_error = str(exc)
                    self._persist_gate_state_locked()
                    self._cond.notify_all()
            raise
        return {"ok": True, "status": "started", "job_id": job_id, "state": "running_policy"}

    def _spawn_job_worker(self, *, reset_before_run: bool) -> None:
        extra = dict(self._params_extra)

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                client, _ = self._mcp_client_factory()
                _, init_resp, _ = client.rpc("initialize", {"protocolVersion": "2025-03-26"})
                srv_info = (init_resp.get("result") or {}).get("serverInfo") or {}
                _, tools_resp, _ = client.rpc("tools/list", {})
                tools = list(((tools_resp.get("result") or {}).get("tools")) or [])
                tool_names = [str(t["name"]) for t in tools]

                drv_now = self._driver_getter()
                manifest_fn = getattr(drv_now, "embodiment_manifest", None)
                emb_id = str(srv_info.get("name") or getattr(drv_now, "driver_name", "unknown"))
                if callable(manifest_fn):
                    try:
                        emb_id = str(manifest_fn().embodiment_id)
                    except Exception:  # noqa: BLE001
                        pass
                ev_src = str(getattr(drv_now, "evidence_source", srv_info.get("evidence_source", "simulator")))

                if not self._task_instruction:
                    cat_fn = getattr(drv_now, "low_level_task_catalog", None)
                    if callable(cat_fn):
                        cat = cat_fn() or {}
                        if self._task_id in cat:
                            self._task_instruction = str(cat[self._task_id].get("instruction") or "")

                with self._cond:
                    self._embodiment_id = emb_id
                    self._evidence_source = ev_src

                ast_res = check_mcp_policy_ast(self._policy_source, allowed_tools=tool_names, entry_fn="run_policy")
                if not ast_res["compliant"]:
                    with self._cond:
                        if self._state not in ("takeover_unconfirmed", "interrupted_restart"):
                            self._state = "failed"
                        self._persist_gate_state_locked()
                        self._last_error = "; ".join(ast_res["violations"])
                        self._last_result = {
                            "job_id": self._job_id,
                            "task_passed": False,
                            "task_passed_unassisted": False,
                            "human_interventions": 0,
                            "status": "ast_preflight_rejected",
                            "detail": self._last_error,
                        }
                        self._cond.notify_all()
                    return

                host_reset_params: dict[str, Any] = {}
                if reset_before_run and "reset_task" in tool_names:
                    _, r_resp, _ = client.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": self._task_id, "seed": self._seed}})
                    try:
                        r_payload = extract_mcp_payload(r_resp)
                        if isinstance(r_payload, Mapping) and isinstance(r_payload.get("policy_params"), Mapping):
                            host_reset_params = dict(r_payload["policy_params"])
                    except Exception:  # noqa: BLE001
                        pass

                def _before_mcp_call(
                    tool_name: str,
                    call_args: Mapping[str, Any],
                    trace_so_far: list[dict[str, Any]],
                    is_read_only: bool,
                ) -> None:
                    with self._cond:
                        self._live_trace = list(trace_so_far)
                    if is_read_only:
                        return
                    robot_now, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
                    held_now = str(robot_now.get("grasped_object_id")) if robot_now.get("grasped_object_id") else None
                    inferred_obj = infer_proposed_target_object(call_args, scene_now, held_object_id=held_now)
                    inferred_zone = infer_proposed_target_zone(call_args, scene_now)
                    proposal = {
                        "step_index": len(trace_so_far) + 1,
                        "subroutine": self._infer_active_subroutine(tool_name),
                        "tool": tool_name,
                        "arguments": dict(call_args),
                        "inferred_target_id": inferred_obj,
                        "inferred_zone_id": inferred_zone,
                    }
                    with self._cond:
                        self._pending_proposal = proposal
                        if self._pause_before_actuation and not self._takeover_requested and self._human_interventions == 0:
                            self._pause_before_actuation = False
                            self._engage_takeover_locked(
                                reason="Paused before actuation for operator inspection",
                                robot_snap=robot_now,
                                scene_snap=scene_now,
                                trace_snap=list(trace_so_far),
                            )
                        elif self._takeover_requested:
                            self._engage_takeover_locked(
                                reason=self._takeover_reason or "Operator requested takeover",
                                robot_snap=robot_now,
                                scene_snap=scene_now,
                                trace_snap=list(trace_so_far),
                            )

                    if self._step_delay_ms > 0:
                        deadline = time.monotonic() + (self._step_delay_ms / 1000.0)
                        with self._cond:
                            while not self._takeover_requested and time.monotonic() < deadline:
                                if self._cancel_token and self._cancel_token.is_cancelled:
                                    break
                                rem = max(0.005, deadline - time.monotonic())
                                self._cond.wait(timeout=min(0.05, rem))
                            if self._takeover_requested and self._state in ("running_policy", "resuming_policy"):
                                self._engage_takeover_locked(
                                    reason=self._takeover_reason or "Operator requested takeover",
                                    robot_snap=robot_now,
                                    scene_snap=scene_now,
                                    trace_snap=list(trace_so_far),
                                )

                    with self._cond:
                        while self._state in (
                            "awaiting_host_takeover",
                            "takeover_unconfirmed",
                            "operator_control",
                            "handback_reconciling",
                        ):
                            if self._cancel_token and self._cancel_token.is_cancelled:
                                raise ExecutionAbortedError("Execution aborted during operator takeover")
                            self._cond.wait(timeout=0.1)
                        if self._handback_signal is not None:
                            sig = self._handback_signal
                            self._handback_signal = None
                            raise sig

                def _after_mcp_call(
                    tool_name: str,
                    call_args: Mapping[str, Any],
                    payload: Any,
                ) -> Any:
                    if tool_name != "request_operator_confirmation":
                        return payload
                    _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
                    raw_req = dict(call_args)
                    if isinstance(payload, Mapping):
                        raw_req = {**dict(payload), **dict(call_args)}
                    with self._cond:
                        self._pending_clarification = self._build_clarification_payload(
                            raw_req,
                            scene_snap=scene_now,
                            pause_origin="mcp_tool_call",
                        )
                        self._clarification_resolution = None
                        self._state = "awaiting_clarification"
                        self._persist_clarification_locked()
                        self._cond.notify_all()
                        while self._state in (
                            "awaiting_clarification",
                            "awaiting_host_takeover",
                            "takeover_unconfirmed",
                            "operator_control",
                            "handback_reconciling",
                        ):
                            if self._cancel_token and self._cancel_token.is_cancelled:
                                raise ExecutionAbortedError("Execution aborted while awaiting operator clarification")
                            self._cond.wait(timeout=0.1)
                        if self._handback_signal is not None:
                            sig = self._handback_signal
                            self._handback_signal = None
                            raise sig
                        resolution = dict(self._clarification_resolution or {})
                    return {
                        **(dict(payload) if isinstance(payload, Mapping) else {}),
                        "ok": True,
                        "status": "confirmed",
                        "receipt": "confirmed",
                        "selected_option": resolution.get("selected_option"),
                        "confirmed_target_id": resolution.get("confirmed_target_id"),
                        "confirmed_zone_id": resolution.get("confirmed_zone_id"),
                        "operator_note": resolution.get("operator_note", ""),
                        "authoritative_scene_state": False,
                    }

                def _on_hitl_step_event(event_kind: str, _entry: Mapping[str, Any]) -> None:
                    if event_kind in ("completed", "failed"):
                        with self._cond:
                            if self._active_proxy is not None:
                                self._live_trace = list(self._active_proxy.trace)
                                self._journal_entries = list(self._active_proxy.journal_entries)

                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=self._journal_path,
                    run_tag=self._job_id or "hitl",
                    max_calls=800,
                    cancel_token=self._cancel_token,
                    on_wire=self._on_wire,
                    before_call=_before_mcp_call,
                    after_call=_after_mcp_call,
                    on_step_event=_on_hitl_step_event,
                )
                with self._cond:
                    self._active_proxy = proxy

                run_params: dict[str, Any] = {
                    "command_prefix": self._job_id or "hitl",
                    **host_reset_params,
                    "task_id": self._task_id,
                    "seed": self._seed,
                    **extra,
                }
                resumption_mode = "none"
                resumption_calls: list[dict[str, Any]] = []
                ret_val: Any = None
                runtime_err: str | None = None
                aborted = False

                active_entry_fn = "run_policy"
                active_source = self._policy_source
                max_loops = 6

                for _loop_idx in range(max_loops):
                    try:
                        ret_val, runtime_err = execute_sandboxed_python(
                            active_source,
                            proxy,
                            entry_fn=active_entry_fn,
                            params=run_params,
                        )
                    except _HandbackSupersedeError as handback_sig:
                        resumption_mode = handback_sig.mode
                        run_params = {**run_params, "hitl_resume": dict(handback_sig.resume_context)}
                        if handback_sig.destination_zone:
                            run_params["destination_zone"] = handback_sig.destination_zone

                        if handback_sig.mode == "policy_resume_hook":
                            active_source = self._policy_source
                            active_entry_fn = "resume_policy"
                            continue
                        if handback_sig.mode == "stateful_policy_reentry":
                            active_source = self._policy_source
                            active_entry_fn = "run_policy"
                            continue
                        if handback_sig.mode == "ast_post_stage_continuation" and handback_sig.sliced_source:
                            active_source = handback_sig.sliced_source
                            active_entry_fn = "run_policy"
                            continue
                        if handback_sig.mode == "resume_from_grasp":
                            resumption_calls = self._complete_placement_after_grasp(
                                proxy,
                                client,
                                tool_names,
                                destination_zone=handback_sig.destination_zone,
                            )
                            ret_val = {
                                "status": "completed_via_handback_resumption",
                                "resumption_mode": resumption_mode,
                                "resumption_calls": len(resumption_calls),
                            }
                            break
                        if handback_sig.mode in ("operator_completed_full_task", "operator_completed"):
                            resumption_mode = "operator_completed_full_task"
                            ret_val = {"status": "completed_by_operator_teleop"}
                            break
                        break
                    except ExecutionAbortedError as exc:
                        aborted = True
                        runtime_err = str(exc)
                        break

                    # Check if policy returned a structured clarification / operator confirmation pause
                    is_clar_return = (
                        runtime_err is None
                        and isinstance(ret_val, Mapping)
                        and str(ret_val.get("status") or "") in ("clarification_required", "paused_for_operator")
                    )
                    if not is_clar_return:
                        break

                    _, scene_clar = self._read_live_mcp_scene_and_robot(client, tool_names)
                    with self._cond:
                        self._scene_before_pause = dict(scene_clar)
                        self._pending_clarification = self._build_clarification_payload(
                            ret_val,
                            scene_snap=scene_clar,
                            pause_origin="policy_return",
                        )
                        self._clarification_resolution = None
                        self._state = "awaiting_clarification"
                        self._persist_clarification_locked()
                        self._cond.notify_all()

                        while self._state in (
                            "awaiting_clarification",
                            "awaiting_host_takeover",
                            "takeover_unconfirmed",
                            "operator_control",
                            "handback_reconciling",
                        ):
                            if self._cancel_token and self._cancel_token.is_cancelled:
                                aborted = True
                                runtime_err = self._cancel_token.reason or "Execution aborted while awaiting clarification"
                                break
                            self._cond.wait(timeout=0.1)

                        if aborted:
                            break

                        if self._handback_signal is not None:
                            # Operator chose `Take over` instead of answering the clarification option
                            sig = self._handback_signal
                            self._handback_signal = None
                            resumption_mode = sig.mode
                            run_params = {**run_params, "hitl_resume": dict(sig.resume_context)}
                            if sig.mode == "policy_resume_hook":
                                active_source = self._policy_source
                                active_entry_fn = "resume_policy"
                                continue
                            if sig.mode == "stateful_policy_reentry":
                                active_source = self._policy_source
                                active_entry_fn = "run_policy"
                                continue
                            if sig.mode == "ast_post_stage_continuation" and sig.sliced_source:
                                active_source = sig.sliced_source
                                active_entry_fn = "run_policy"
                                continue
                            if sig.mode == "resume_from_grasp":
                                resumption_calls = self._complete_placement_after_grasp(
                                    proxy,
                                    client,
                                    tool_names,
                                    destination_zone=sig.destination_zone,
                                )
                                ret_val = {
                                    "status": "completed_via_handback_resumption",
                                    "resumption_mode": resumption_mode,
                                    "resumption_calls": len(resumption_calls),
                                }
                                break
                            ret_val = {"status": "completed_by_operator_teleop"}
                            break

                        resolution = dict(self._clarification_resolution or {})
                        if resolution.get("escalated"):
                            ret_val = {"status": "escalated_to_operator", "resolution": resolution}
                            break
                        run_params = {**run_params, "operator_clarification": resolution}
                        if resolution.get("confirmed_target_id"):
                            run_params["target_object_id"] = resolution["confirmed_target_id"]
                        if resolution.get("confirmed_zone_id"):
                            run_params["destination_zone"] = resolution["confirmed_zone_id"]
                        active_source = self._policy_source
                        active_entry_fn = "run_policy"

                if resumption_mode == "none" and self._last_resumption_detail:
                    resumption_mode = str(self._last_resumption_detail.get("mode") or "none")

                robot_end, scene_end = self._read_live_mcp_scene_and_robot(client, tool_names)
                verify_res: dict[str, Any] = {"passed": False, "detail": "unverified", "metrics": {}}
                if not aborted and "verify_task" in tool_names:
                    _, v_resp, _ = client.rpc("tools/call", {"name": "verify_task", "arguments": {"task_id": self._task_id}})
                    v_sc = (v_resp.get("result") or {}).get("structuredContent")
                    if isinstance(v_sc, Mapping):
                        verify_res = dict(v_sc)

                # If operator bound a specific target via live clarification, verify that exact object satisfied the task
                confirmed_clar_target = (self._clarification_resolution or {}).get("confirmed_target_id")
                placed_metric_id = (verify_res.get("metrics") or {}).get("placed_id") if isinstance(verify_res.get("metrics"), Mapping) else None
                if confirmed_clar_target and placed_metric_id and str(placed_metric_id) != str(confirmed_clar_target):
                    verify_res = {
                        **verify_res,
                        "passed": False,
                        "detail": f"Expected operator-confirmed `{confirmed_clar_target}`, but `{placed_metric_id}` was placed.",
                    }

                wall_s = round(time.monotonic() - t0, 3)
                attr = classify_mcp_execution(
                    ast_check=ast_res,
                    proxy=proxy,
                    verify_result=verify_res,
                    runtime_error=runtime_err,
                    aborted=aborted,
                )
                job_passed = bool(verify_res.get("passed")) and (attr["layer"] == "none")

                with self._cond:
                    interventions = int(self._human_interventions)
                    clar_count = int(self._clarification_resolutions_count)
                    unassisted_pass = bool(job_passed and interventions == 0 and clar_count == 0)
                    self._live_trace = list(proxy.trace)
                    merged_journal = list(proxy.journal_entries) + list(self._journal_entries)
                    self._journal_entries = merged_journal
                    self._active_proxy = None
                    self._pending_clarification = None
                    self._persist_clarification_locked()

                    correction_rec: CorrectionRecord | None = None
                    if interventions > 0:
                        correction_rec = self._finalize_correction_record_locked(
                            resumption_mode=resumption_mode,
                            resumption_calls=resumption_calls,
                            robot_after=robot_end,
                            scene_after=scene_end,
                            verify_result=verify_res,
                            job_passed=job_passed,
                        )
                        self._last_correction_id = correction_rec.correction_id

                    if self._state in ("takeover_unconfirmed", "interrupted_restart"):
                        final_status = "aborted" if aborted else "failed"
                        next_state = self._state
                    elif aborted:
                        final_status = "aborted"
                        next_state = "aborted"
                    elif job_passed and interventions > 0:
                        final_status = (
                            "completed_with_order_override"
                            if (correction_rec and correction_rec.disposition == DISPOSITION_ORDER_OVERRIDE)
                            else "completed_assisted"
                        )
                        next_state = "completed_assisted"
                    elif job_passed and clar_count > 0:
                        final_status = "completed_with_clarification"
                        next_state = "completed_with_clarification"
                    elif unassisted_pass:
                        final_status = "completed"
                        next_state = "completed_unassisted"
                    else:
                        final_status = "failed"
                        next_state = "failed"

                    self._state = next_state
                    self._persist_gate_state_locked()
                    self._pending_proposal = None
                    self._last_result = {
                        "job_id": self._job_id,
                        "embodiment_id": self._embodiment_id,
                        "evidence_source": self._evidence_source,
                        "task_id": self._task_id,
                        "seed": self._seed,
                        "policy_id": self._policy_id,
                        "policy_sha256": self._policy_sha256,
                        "status": final_status,
                        "task_passed": job_passed,
                        "task_passed_unassisted": unassisted_pass,
                        "human_interventions": interventions,
                        "clarification_resolutions": clar_count,
                        "resumption_mode": resumption_mode,
                        "wall_s": wall_s,
                        "verify_result": verify_res,
                        "attribution": attr if (unassisted_pass or (job_passed and clar_count > 0 and interventions == 0)) else (
                            {
                                "layer": "policy",
                                "code": "unexpected_human_intervention",
                                "summary": "Job completed only with human operator takeover; unassisted skill replay required.",
                            }
                            if (
                                job_passed
                                and interventions > 0
                                and (
                                    not correction_rec
                                    or correction_rec.disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT)
                                )
                            )
                            else attr
                        ),
                        "return_value": ret_val,
                        "runtime_error": runtime_err,
                        "methods": list(proxy.methods),
                        "mcp_trace": list(proxy.trace),
                        "profile": profile_mcp_trace(proxy.trace),
                        "journal_entries": merged_journal,
                        "correction_id": correction_rec.correction_id if correction_rec else None,
                        "disposition": correction_rec.disposition if correction_rec else None,
                        "regression_case_id": correction_rec.regression_case_id if correction_rec else None,
                    }
                    self._cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                with self._cond:
                    self._active_proxy = None
                    if self._state not in ("takeover_unconfirmed", "interrupted_restart"):
                        self._state = "failed"
                    self._last_error = str(exc)
                    self._persist_gate_state_locked()
                    self._last_result = {
                        "job_id": self._job_id,
                        "task_passed": False,
                        "task_passed_unassisted": False,
                        "human_interventions": int(self._human_interventions),
                        "status": "error",
                        "detail": str(exc),
                    }
                    self._cond.notify_all()

        t = threading.Thread(target=_worker, daemon=True, name=f"trax-hitl-{self._job_id}")
        self._worker_thread = t
        t.start()

    def resolve_clarification(
        self,
        *,
        selected_option: str,
        request_id: str | None = None,
        candidate_revision: int | None = None,
        operator_note: str = "",
        max_drift_m: float = 0.025,
    ) -> dict[str, Any]:
        """Resolve a live `awaiting_clarification` pause with request-ID, candidate-revision, drift, and reconciliation checks."""
        opt = str(selected_option or "").strip()
        if not opt:
            return {"ok": False, "status": "missing_selected_option", "detail": "Select an option to resolve clarification."}

        with self._cond:
            if self._state != "awaiting_clarification" or self._pending_clarification is None:
                return {"ok": False, "status": "no_pending_clarification", "state": self._state}
            clar_snap = dict(self._pending_clarification)

        req_id_chk = str(request_id or "").strip()
        active_req_id = str(clar_snap.get("request_id") or "").strip()
        active_rev = max(1, int(clar_snap.get("candidate_revision") or 1))
        if req_id_chk and active_req_id and req_id_chk != active_req_id:
            return {
                "ok": False,
                "status": "stale_clarification_request",
                "expected_request_id": active_req_id,
                "received_request_id": req_id_chk,
                "detail": f"Clarification request `{req_id_chk}` is stale (active request is `{active_req_id}`); review current candidates and confirm again.",
            }
        if opt != "abort_and_escalate" and candidate_revision is not None and int(candidate_revision) != active_rev:
            return {
                "ok": False,
                "status": "stale_clarification_revision",
                "expected_candidate_revision": active_rev,
                "received_candidate_revision": int(candidate_revision),
                "detail": (
                    f"Clarification candidates were refreshed (revision {active_rev}, received {int(candidate_revision)}); "
                    "review updated candidate positions and confirm again."
                ),
            }

        drv = self._driver_getter()
        auth_fn = getattr(drv, "get_control_authority", None)
        if callable(auth_fn):
            auth_now = auth_fn()
            pending_unk = list(auth_now.get("pending_unknown_commands") or [])
            if pending_unk:
                return {
                    "ok": False,
                    "status": "clarification_blocked_unreconciled",
                    "pending_command_id": pending_unk[0],
                    "detail": f"Outstanding command `{pending_unk[0]}` has an unknown receipt; reconcile before resuming.",
                }

        if opt != "abort_and_escalate":
            with self._cond:
                if self._rescan_required:
                    return {
                        "ok": False,
                        "status": "rescan_required_before_resume",
                        "detail": "Physical tabletop scene was modified; click Re-scan live scene before resuming.",
                    }

        if opt == "abort_and_escalate":
            j_id, t0 = self._journal_operator_intent(
                "resolve_clarification",
                {"request_id": clar_snap.get("request_id"), "selected_option": opt, "operator_note": operator_note},
            )
            self._journal_operator_receipt(
                j_id,
                t0,
                {"action": "resolve_clarification", "status": "escalated_to_operator", "ok": True},
                non_idempotent=False,
            )
            with self._cond:
                self._clarification_resolution = {"request_id": clar_snap.get("request_id"), "selected_option": opt, "escalated": True}
                self._pending_clarification = None
                self._persist_clarification_locked()
                if self._worker_thread is not None and self._worker_thread.is_alive():
                    self._state = "running_policy"
                    self._cond.notify_all()
                else:
                    self._state = "aborted"
                return {"ok": True, "status": "escalated_to_operator"}

        allowed_opts = list(clar_snap.get("options") or [])
        if allowed_opts and opt not in allowed_opts:
            return {
                "ok": False,
                "status": "invalid_clarification_option",
                "detail": f"Option `{opt}` is not among candidate options {allowed_opts}.",
            }

        client, _ = self._mcp_client_factory()
        _, tools_resp, _ = client.rpc("tools/list", {})
        tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
        _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
        objs_now = scene_now.get("objects") if isinstance(scene_now.get("objects"), Sequence) else []
        zones_now = scene_now.get("zones") if isinstance(scene_now.get("zones"), Mapping) else {}

        if clar_snap.get("required_kind") == "environment_clearance" or opt == "environment_cleared_resume":
            if str(scene_now.get("status") or "").lower() == "insufficient_observability":
                return {
                    "ok": False,
                    "status": "exception_not_cleared",
                    "detail": "Camera line-of-sight is still occluded (`insufficient_observability`); clear occlusion before resuming.",
                }
            reason_code = str(clar_snap.get("reason") or "")
            if reason_code == "destination_zone_obstructed":
                z_chk = str(clar_snap.get("zone_id") or infer_destination_zone(self._task_instruction, self._task_id, scene_now) or "")
                occ = (scene_now.get("occupied_zones") or {}).get(z_chk) if isinstance(scene_now.get("occupied_zones"), Mapping) else None
                if occ:
                    return {
                        "ok": False,
                        "status": "exception_not_cleared",
                        "detail": f"Zone `{z_chk}` is still obstructed by {occ}; physically clear obstruction before resuming.",
                    }
            elif reason_code == "target_out_of_workspace_reach":
                req_tid = clar_snap.get("target_object_id") or infer_expected_target_from_instruction(self._task_instruction, self._task_id, scene_now)
                out_objs = [
                    str(o.get("id") or o.get("object_id"))
                    for o in (objs_now or [])
                    if isinstance(o, Mapping)
                    and o.get("reachable_in_workspace") is False
                    and (not req_tid or str(o.get("id") or o.get("object_id")) == str(req_tid))
                ]
                if out_objs:
                    return {
                        "ok": False,
                        "status": "exception_not_cleared",
                        "detail": f"Target {out_objs} is still outside reachable workspace bounds; move it into workspace first.",
                    }

        cand_details = list(clar_snap.get("candidate_details") or [])
        prior_cand = next((c for c in cand_details if isinstance(c, Mapping) and c.get("id") == opt), None)
        confirmed_target_id: str | None = None
        confirmed_zone_id: str | None = None

        matched_obj = next(
            (o for o in (objs_now or []) if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == opt),
            None,
        )
        if prior_cand and prior_cand.get("kind") == "object":
            if matched_obj is None:
                with self._cond:
                    self._pending_clarification = self._build_clarification_payload(
                        clar_snap,
                        scene_snap=scene_now,
                        pause_origin=str(clar_snap.get("pause_origin") or "policy_return"),
                        rotate_revision=True,
                    )
                    self._persist_clarification_locked()
                return {
                    "ok": False,
                    "status": "target_not_observed",
                    "detail": f"Candidate `{opt}` is no longer present in the live observation.",
                }
            live_xy = extract_object_xy(matched_obj)
            prior_xyz = prior_cand.get("world_m")
            if live_xy is not None and isinstance(prior_xyz, Sequence) and len(prior_xyz) >= 2:
                drift_m = math.hypot(live_xy[0] - float(prior_xyz[0]), live_xy[1] - float(prior_xyz[1]))
                if drift_m > float(max_drift_m):
                    with self._cond:
                        self._pending_clarification = self._build_clarification_payload(
                            clar_snap,
                            scene_snap=scene_now,
                            pause_origin=str(clar_snap.get("pause_origin") or "policy_return"),
                            rotate_revision=True,
                        )
                        self._persist_clarification_locked()
                    return {
                        "ok": False,
                        "status": "target_identity_drift",
                        "drift_m": round(drift_m, 4),
                        "max_drift_m": round(float(max_drift_m), 4),
                        "detail": (
                            f"Candidate `{opt}` moved {drift_m*1000.0:.1f}mm (> {float(max_drift_m)*1000.0:.1f}mm) "
                            "while awaiting clarification; candidates refreshed from live scene."
                        ),
                    }
            confirmed_target_id = opt
        elif matched_obj is not None:
            confirmed_target_id = opt
        elif opt in zones_now:
            z_live = zones_now[opt]
            prior_xyz = prior_cand.get("world_m") if prior_cand else None
            if isinstance(z_live, Sequence) and len(z_live) >= 2 and isinstance(prior_xyz, Sequence) and len(prior_xyz) >= 2:
                drift_m = math.hypot(float(z_live[0]) - float(prior_xyz[0]), float(z_live[1]) - float(prior_xyz[1]))
                if drift_m > float(max_drift_m):
                    with self._cond:
                        self._pending_clarification = self._build_clarification_payload(
                            clar_snap,
                            scene_snap=scene_now,
                            pause_origin=str(clar_snap.get("pause_origin") or "policy_return"),
                            rotate_revision=True,
                        )
                        self._persist_clarification_locked()
                    return {
                        "ok": False,
                        "status": "target_identity_drift",
                        "drift_m": round(drift_m, 4),
                        "detail": f"Zone `{opt}` shifted {drift_m*1000.0:.1f}mm while awaiting clarification.",
                    }
            confirmed_zone_id = opt

        if active_rev > 1 and candidate_revision is None:
            return {
                "ok": False,
                "status": "stale_clarification_revision",
                "expected_candidate_revision": active_rev,
                "received_candidate_revision": None,
                "detail": (
                    f"Clarification candidates were refreshed (revision {active_rev}); "
                    "re-select from the refreshed candidates and submit with the current candidate_revision."
                ),
            }

        binding = {
            "request_id": clar_snap.get("request_id"),
            "candidate_revision": active_rev,
            "selected_option": opt,
            "confirmed_target_id": confirmed_target_id,
            "confirmed_zone_id": confirmed_zone_id,
            "operator_note": str(operator_note or "").strip(),
            "resolved_at_utc": _utc_now(),
            "scene_step_seq": scene_now.get("step_seq"),
            "authoritative_scene_state": False,
        }

        need_restart_worker = False
        with self._cond:
            if self._state != "awaiting_clarification" or self._pending_clarification is None:
                return {"ok": False, "status": "no_pending_clarification", "state": self._state}
            if str(self._pending_clarification.get("request_id") or "") != active_req_id:
                return {
                    "ok": False,
                    "status": "stale_clarification_request",
                    "expected_request_id": self._pending_clarification.get("request_id"),
                    "received_request_id": active_req_id,
                    "detail": "Active clarification request changed before resolution could commit.",
                }
            live_rev = max(1, int(self._pending_clarification.get("candidate_revision") or 1))
            if live_rev != active_rev:
                return {
                    "ok": False,
                    "status": "stale_clarification_revision",
                    "expected_candidate_revision": live_rev,
                    "received_candidate_revision": candidate_revision if candidate_revision is not None else active_rev,
                    "detail": f"Clarification candidates rotated to revision {live_rev} before resolution could commit; review and confirm again.",
                }
            if self._rescan_required:
                return {
                    "ok": False,
                    "status": "rescan_required_before_resume",
                    "detail": "Physical tabletop scene was modified; click Re-scan live scene before resuming.",
                }
            self._clarification_resolution = binding
            self._clarification_resolutions_count += 1
            self._pending_clarification = None
            self._persist_clarification_locked()
            worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()
            if worker_alive:
                self._state = "running_policy"
                self._cond.notify_all()
            else:
                # Recovered return-based clarification across a controller restart!
                self._params_extra = {
                    **self._params_extra,
                    "operator_clarification": binding,
                    **({"target_object_id": confirmed_target_id} if confirmed_target_id else {}),
                    **({"destination_zone": confirmed_zone_id} if confirmed_zone_id else {}),
                }
                self._cancel_token = CancellationToken()
                self._state = "running_policy"
                need_restart_worker = True

        if confirmed_target_id and callable(getattr(drv, "confirm_object", None)):
            try:
                drv.confirm_object(confirmed_target_id)
            except Exception:  # noqa: BLE001
                pass

        j_id, t0 = self._journal_operator_intent("resolve_clarification", binding)
        self._journal_operator_receipt(
            j_id,
            t0,
            {"action": "resolve_clarification", "status": "clarification_resolved", "ok": True},
            non_idempotent=False,
        )

        if need_restart_worker:
            self._spawn_job_worker(reset_before_run=False)

        return {"ok": True, "status": "clarification_resolved", "state": "running_policy", "resolution": binding}

    def _engage_takeover_locked(
        self,
        *,
        reason: str,
        robot_snap: Mapping[str, Any],
        scene_snap: Mapping[str, Any],
        trace_snap: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Suspend new policy commands and request explicit host control-transfer confirmation."""
        self._takeover_requested = False
        self._state = "awaiting_host_takeover"
        self._persist_gate_state_locked()
        self._takeover_id = f"takeover-{uuid4().hex[:8]}"
        self._scene_before_takeover = dict(scene_snap)
        self._robot_before_takeover = dict(robot_snap)
        self._trace_before_takeover = list(trace_snap)
        if self._initial_scene_before_takeover is None:
            self._initial_scene_before_takeover = dict(scene_snap)
            self._initial_robot_before_takeover = dict(robot_snap)
            if self._pending_proposal is not None:
                self._initial_defect_proposal = dict(self._pending_proposal)

        drv = self._driver_getter()
        if not self._embodiment_id:
            self._embodiment_id = getattr(drv, "driver_name", "unknown")
            self._evidence_source = getattr(drv, "evidence_source", "unknown")
        req_fn = getattr(drv, "request_takeover", None)
        if not callable(req_fn):
            self._state = "takeover_unconfirmed"
            self._host_authority = {
                "ok": False,
                "status": "takeover_unsupported_by_host",
                "control_owner": "unknown",
                "stopped": False,
                "detail": "Active host does not implement documented request_takeover capability contract.",
            }
            self._persist_gate_state_locked()
            self._cond.notify_all()
            return dict(self._host_authority)

        try:
            ack = req_fn(takeover_id=self._takeover_id, reason=reason)
        except Exception as exc:  # noqa: BLE001
            ack = {"ok": False, "status": "host_takeover_error", "detail": str(exc), "stopped": False}

        confirmed = (
            isinstance(ack, Mapping)
            and bool(ack.get("ok"))
            and ack.get("control_owner") == "operator"
            and bool(ack.get("stopped"))
        )
        self._host_authority = dict(ack) if isinstance(ack, Mapping) else {"ok": False, "stopped": False}
        if confirmed:
            self._state = "operator_control"
            self._selected_target = None
            self._selected_zone = None
            self._focus = None
            if isinstance(ack.get("scene"), Mapping):
                self._scene_before_takeover = dict(ack["scene"])
                if self._initial_scene_before_takeover is None:
                    self._initial_scene_before_takeover = dict(ack["scene"])
            if isinstance(ack.get("robot"), Mapping):
                self._robot_before_takeover = dict(ack["robot"])
                if self._initial_robot_before_takeover is None:
                    self._initial_robot_before_takeover = dict(ack["robot"])
                if ack["robot"].get("grasped_object_id"):
                    self._grasped_object_id = str(ack["robot"]["grasped_object_id"])
                    self._verified_hold = True
        else:
            self._state = "takeover_unconfirmed"
        self._persist_gate_state_locked()
        self._cond.notify_all()
        return dict(self._host_authority)

    def request_takeover(self, *, reason: str = "Operator clicked Take over") -> dict[str, Any]:
        """Operator triggers `Take over` on the live job."""
        with self._cond:
            if self._state == "resetting_task":
                return {"ok": False, "status": "busy", "state": self._state, "detail": "Task reset is currently in progress."}
            if self._state == "operator_control":
                return {"ok": True, "status": "already_in_operator_control", "state": self._state, "authority": dict(self._host_authority)}
            if self._state == "takeover_unconfirmed":
                return {"ok": False, "status": "takeover_unconfirmed", "state": self._state, "authority": dict(self._host_authority)}
            if self._state in ("running_policy", "resuming_policy"):
                self._takeover_requested = True
                self._takeover_reason = str(reason or "Operator clicked Take over")
                self._cond.notify_all()
                deadline = time.monotonic() + 5.0
                while self._state in ("running_policy", "resuming_policy") and time.monotonic() < deadline:
                    self._cond.wait(timeout=0.05)
                if self._state == "operator_control":
                    return {"ok": True, "status": "host_confirmed_takeover", "state": self._state, "takeover_id": self._takeover_id, "authority": dict(self._host_authority)}
                if self._state == "takeover_unconfirmed":
                    return {"ok": False, "status": "takeover_unconfirmed", "state": self._state, "authority": dict(self._host_authority)}
                return {"ok": True, "status": "takeover_pending_current_step", "state": self._state}

            if self._state == "awaiting_clarification":
                self._pending_clarification = None
                self._persist_clarification_locked()
                client, _ = self._mcp_client_factory()
                _, tools_resp, _ = client.rpc("tools/list", {})
                tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
                robot_now, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
                ack = self._engage_takeover_locked(
                    reason=str(reason or "Operator took over from clarification pause"),
                    robot_snap=robot_now,
                    scene_snap=scene_now,
                    trace_snap=list(self._live_trace),
                )
                return {
                    "ok": self._state == "operator_control",
                    "status": "host_confirmed_takeover" if self._state == "operator_control" else "takeover_unconfirmed",
                    "state": self._state,
                    "takeover_id": self._takeover_id,
                    "authority": ack,
                }

            if self._state == "interrupted_restart":
                return {
                    "ok": False,
                    "status": "recovery_required",
                    "state": self._state,
                    "detail": self._last_error
                    or "Previous session was interrupted by a restart; verify live scene and confirm recovery first.",
                }

            if self._state in (
                "failed",
                "idle",
                "aborted",
                "completed_unassisted",
                "completed_assisted",
                "completed_with_clarification",
            ):
                drv_cur = self._driver_getter()
                active_tid = getattr(drv_cur, "_active_task_id", None)
                if isinstance(active_tid, str) and active_tid.strip():
                    self._task_id = active_tid.strip()
                self._selected_target = None
                self._selected_zone = None
                self._operator_actions = []
                self._intervention_mode = None
                self._verified_hold = False
                self._grasped_object_id = None
                self._verified_placement = False
                self._placed_zone_id = None
                self._placed_object_id = None
                self._pending_disposition = None
                self._initial_scene_before_takeover = None
                self._initial_robot_before_takeover = None
                self._initial_defect_proposal = None
                client, _ = self._mcp_client_factory()
                _, tools_resp, _ = client.rpc("tools/list", {})
                tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
                robot_now, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
                if self._job_id is None:
                    self._job_id = f"job-{uuid4().hex[:10]}"
                ack = self._engage_takeover_locked(
                    reason=str(reason or "Operator reactive takeover"),
                    robot_snap=robot_now,
                    scene_snap=scene_now,
                    trace_snap=list(self._live_trace),
                )
                return {
                    "ok": self._state == "operator_control",
                    "status": "host_confirmed_takeover" if self._state == "operator_control" else "takeover_unconfirmed",
                    "state": self._state,
                    "takeover_id": self._takeover_id,
                    "authority": ack,
                }
            return {"ok": False, "status": "invalid_state", "state": self._state}

    def select_target(self, object_id: str) -> dict[str, Any]:
        """Step 1 of `Select target -> Pick up`: highlight an observed scene object for operator confirmation."""
        oid = str(object_id or "").strip()
        if not oid:
            return {"ok": False, "status": "missing_object_id"}
        with self._cond:
            if self._state != "operator_control":
                return {
                    "ok": False,
                    "status": "takeover_required",
                    "detail": "Host-confirmed takeover is required before selecting an intervention target.",
                }
            client, _ = self._mcp_client_factory()
            _, tools_resp, _ = client.rpc("tools/list", {})
            tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
            _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
            objs = scene_now.get("objects") or []
            matched = next(
                (o for o in objs if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == oid),
                None,
            )
            if matched is None:
                return {"ok": False, "status": "target_not_observed", "detail": f"Object `{oid}` is not present in the live observation."}
            xyz = extract_object_xyz(matched)
            sel = {
                "object_id": oid,
                "world_m": xyz,
                "step_seq": scene_now.get("step_seq"),
                "highlighted_at_utc": _utc_now(),
            }
            self._selected_target = sel
            self._focus = {"kind": "object", "id": oid}
            return {"ok": True, "status": "target_highlighted", "selected_target": sel}

    def _execute_single_pick(self, *, max_drift_m: float = 0.025) -> dict[str, Any]:
        """Execute atomic `operator_pick_object` for `self._selected_target` and verify hold."""
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "takeover_unconfirmed", "detail": "Control has not been confirmed by the host."}
            if self._rescan_required:
                return {
                    "ok": False,
                    "status": "rescan_required_before_motion",
                    "detail": "Physical tabletop scene was modified; re-scan live scene before robot motion.",
                }
            if self._selected_target is None:
                return {"ok": False, "status": "no_target_selected", "detail": "Select and confirm an observed object first."}
            sel = dict(self._selected_target)
            takeover_id = self._takeover_id

        drv = self._driver_getter()
        pick_fn = getattr(drv, "operator_pick_object", None)
        if not callable(pick_fn):
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `operator_pick_object`."}

        cmd_id = f"op-pick-{sel['object_id']}-{uuid4().hex[:6]}"
        j_id, t0 = self._journal_operator_intent(
            "operator_pick_object",
            {"takeover_id": takeover_id, "object_id": sel["object_id"], "expected_world_m": sel["world_m"], "command_id": cmd_id},
        )
        res = pick_fn(
            takeover_id=takeover_id,
            object_id=str(sel["object_id"]),
            expected_step_seq=sel.get("step_seq"),
            expected_world_m=sel.get("world_m"),
            max_drift_m=float(max_drift_m),
            command_id=cmd_id,
        )
        self._journal_operator_receipt(j_id, t0, {**dict(res), "action": "operator_pick_object", "command_id": cmd_id})

        with self._cond:
            self._operator_actions.append({"kind": "select_target_pick", "selection": sel, "result": dict(res)})
            if not res.get("ok"):
                if res.get("status") == "target_identity_drift":
                    self._selected_target = None
                return dict(res)
            self._intervention_mode = "select_target_pick"
            self._verified_hold = bool(res.get("verified_hold"))
            self._grasped_object_id = str(res.get("grasped_object_id")) if res.get("grasped_object_id") else None
            return dict(res)

    def execute_selected_pick(self, *, max_drift_m: float = 0.025, replace_held: bool = False) -> dict[str, Any]:
        """Execute atomic pick (`replace_held=False`) or delegate to deduced chain (`replace_held=True`)."""
        if not replace_held:
            return self._execute_single_pick(max_drift_m=max_drift_m)
        with self._cond:
            if self._selected_target is None:
                return {"ok": False, "status": "no_target_selected", "detail": "Select and confirm an observed object first."}
            oid = str(self._selected_target["object_id"])
        deduced = self.deduce_current_operations(focus_override={"kind": "object", "id": oid})
        f_plan = deduced.get("focused_plan") or {}
        if f_plan.get("status") != "executable" or not f_plan.get("steps"):
            return self._execute_single_pick(max_drift_m=max_drift_m)
        return self.execute_deduced_operation(steps=f_plan["steps"], max_drift_m=max_drift_m)

    def select_zone(self, zone_id: str) -> dict[str, Any]:
        """Step 1 of `Select zone -> Place held object`: highlight an observed destination zone."""
        zid = str(zone_id or "").strip()
        if not zid:
            return {"ok": False, "status": "missing_zone_id"}
        with self._cond:
            if self._state != "operator_control":
                return {
                    "ok": False,
                    "status": "takeover_required",
                    "detail": "Host-confirmed takeover is required before selecting a destination zone.",
                }
            client, _ = self._mcp_client_factory()
            _, tools_resp, _ = client.rpc("tools/list", {})
            tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
            _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
            zones = scene_now.get("zones") if isinstance(scene_now.get("zones"), Mapping) else {}
            if zid not in zones:
                return {"ok": False, "status": "zone_not_observed", "detail": f"Zone `{zid}` is not present in the live observation."}
            z_raw = zones[zid]
            z_xyz = [round(float(v), 4) for v in list(z_raw)[:3]] if isinstance(z_raw, Sequence) else None
            sel = {
                "zone_id": zid,
                "world_m": z_xyz,
                "step_seq": scene_now.get("step_seq"),
                "highlighted_at_utc": _utc_now(),
            }
            self._selected_zone = sel
            self._focus = {"kind": "zone", "id": zid}
            return {"ok": True, "status": "zone_highlighted", "selected_zone": sel}

    def get_available_operator_actions(self) -> list[dict[str, Any]]:
        """Return host-evaluated operator actions with governance-only re-scan gating (zero ontology assumptions)."""
        drv = self._driver_getter()
        fn = getattr(drv, "get_operator_actions", None)
        raw_actions = list(fn()) if callable(fn) else []
        with self._cond:
            rescan_req = bool(self._rescan_required)
        if not rescan_req:
            return raw_actions
        gated: list[dict[str, Any]] = [
            {
                "action_id": "governance:rescan_scene",
                "label": "Re-scan live scene",
                "target_kind": "none",
                "target_id": None,
                "enabled": True,
                "blocked_reason": None,
                "variant": "primary",
                "dispatch": {"endpoint": "rescan_scene", "payload": {}},
            }
        ]
        for item in raw_actions:
            if not isinstance(item, Mapping):
                continue
            entry = dict(item)
            if not str(entry.get("action_id") or "").startswith("reconcile:"):
                entry["enabled"] = False
                entry["blocked_reason"] = "Re-scan scene first"
            gated.append(entry)
        return gated

    def deduce_current_operations(
        self,
        *,
        scene_override: Mapping[str, Any] | None = None,
        robot_override: Mapping[str, Any] | None = None,
        focus_override: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Deduce immediate valid operations and shortest prerequisite chains from live authoritative state."""
        drv = self._driver_getter()
        auth_fn = getattr(drv, "get_control_authority", None)
        live_auth = auth_fn() if callable(auth_fn) else {}
        if scene_override is not None:
            scene_now = dict(scene_override)
            robot_now = dict(robot_override or {})
        elif self._state in ("operator_control", "awaiting_clarification"):
            try:
                client, _ = self._mcp_client_factory()
                _, tools_resp, _ = client.rpc("tools/list", {})
                tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
                robot_now, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
            except Exception:  # noqa: BLE001
                scene_now = dict(self._scene_before_takeover or {})
                robot_now = dict(self._robot_before_takeover or {})
        else:
            scene_now = dict(self._scene_before_takeover or {})
            robot_now = dict(self._robot_before_takeover or {})

        with self._cond:
            ctrl_owner = str(
                (live_auth.get("control_owner") if isinstance(live_auth, Mapping) else None)
                or self._host_authority.get("control_owner")
                or ("operator" if self._state == "operator_control" else "policy")
            )
            held_now = (
                str(
                    self._grasped_object_id
                    or robot_now.get("grasped_object_id")
                    or (live_auth.get("grasped_object_id") if isinstance(live_auth, Mapping) else None)
                    or ""
                ).strip()
                or None
            )
            pending_unk = list(
                (live_auth.get("pending_unknown_commands") if isinstance(live_auth, Mapping) else None)
                or self._host_authority.get("pending_unknown_commands")
                or ()
            )
            rescan_req = bool(self._rescan_required)
            focus = dict(focus_override) if focus_override is not None else (dict(self._focus) if self._focus else None)
            pref_obj = (
                str(self._selected_target["object_id"])
                if self._selected_target and self._selected_target.get("object_id")
                else infer_expected_target_from_instruction(self._task_instruction, self._task_id, scene_now)
            )

        caps = {
            "pick": callable(getattr(drv, "operator_pick_object", None)),
            "place": callable(getattr(drv, "operator_place_object", None)),
            "manual": callable(getattr(drv, "operator_manual_action", None)),
            "interference": callable(getattr(drv, "apply_physical_interference", None)),
        }
        return deduce_operations(
            control_owner=ctrl_owner,
            holding=held_now,
            pending_unknown=pending_unk,
            rescan_required=rescan_req,
            scene=scene_now,
            capabilities=caps,
            focus=focus,
            preferred_object_id=pref_obj,
        )

    def execute_deduced_operation(
        self,
        *,
        steps: Sequence[Mapping[str, Any]],
        max_drift_m: float = 0.025,
    ) -> dict[str, Any]:
        """Execute a deduced step sequence as a draft plan, verifying live preconditions & drift before each step."""
        step_list = [dict(s) for s in steps if isinstance(s, Mapping)]
        if not step_list:
            return {"ok": False, "status": "empty_operation_plan", "detail": "No executable steps in deduced plan."}

        # Human tabletop & perception re-scan steps are step-gated so fresh perception is confirmed before robot motion
        first = step_list[0]
        first_op = str(first.get("op") or "")
        if first_op in ("human_clear_occlusion", "human_clear_zone", "human_move_into_workspace"):
            interf_kind = "human_move_object_into_workspace" if first_op == "human_move_into_workspace" else first_op
            res = self.apply_interference(kind=interf_kind, params=first.get("params") or {})
            return {
                **dict(res),
                "completed_steps": 1 if res.get("ok") else 0,
                "total_planned_steps": len(step_list),
                "step_gated": True,
            }
        if first_op == "rescan_scene":
            res = self.rescan_scene()
            return {
                **dict(res),
                "completed_steps": 1 if res.get("ok") else 0,
                "total_planned_steps": len(step_list),
                "step_gated": True,
            }

        with self._cond:
            orig_sel_target = dict(self._selected_target) if self._selected_target else None

        released_prev: str | None = None
        last_res: dict[str, Any] = {"ok": False, "status": "not_executed"}

        for idx, step in enumerate(step_list):
            op_kind = str(step.get("op") or "")
            target_id = str(step.get("target_id") or "").strip() or None
            s_params = dict(step.get("params") or {})

            # Before releasing a held object as part of a chain toward `pick_object`, verify target hasn't already drifted
            if op_kind == "release_held":
                next_pick = next((s for s in step_list[idx + 1 :] if s.get("op") == "pick_object"), None)
                if next_pick and orig_sel_target and str(orig_sel_target.get("object_id")) == str(next_pick.get("target_id")):
                    client, _ = self._mcp_client_factory()
                    _, tools_resp, _ = client.rpc("tools/list", {})
                    t_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
                    _, live_sc = self._read_live_mcp_scene_and_robot(client, t_names)
                    live_match = next(
                        (
                            o
                            for o in (live_sc.get("objects") or [])
                            if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == str(next_pick.get("target_id"))
                        ),
                        None,
                    )
                    if live_match is None:
                        return {
                            "ok": False,
                            "status": "target_not_observed",
                            "failed_step_index": idx,
                            "detail": f"Target `{next_pick.get('target_id')}` is no longer present in live observation.",
                        }
                    l_xy = extract_object_xy(live_match)
                    o_xyz = orig_sel_target.get("world_m")
                    if l_xy is not None and isinstance(o_xyz, Sequence) and len(o_xyz) >= 2:
                        d_pre = math.hypot(l_xy[0] - float(o_xyz[0]), l_xy[1] - float(o_xyz[1]))
                        if d_pre > float(max_drift_m):
                            with self._cond:
                                self._selected_target = None
                            return {
                                "ok": False,
                                "status": "target_identity_drift",
                                "drift_m": round(d_pre, 4),
                                "failed_step_index": idx,
                                "detail": f"Target `{next_pick.get('target_id')}` drifted {d_pre*1000.0:.1f}mm before release.",
                            }

                last_res = self.execute_manual_action(action="release_held", params=s_params)
                if not last_res.get("ok"):
                    return {**dict(last_res), "failed_step_index": idx, "completed_steps": idx}
                released_prev = str(last_res.get("released_object_id") or target_id or "") or None
            elif op_kind == "reconcile_command" and target_id:
                last_res = self.execute_manual_action(action="reconcile_command", params={"command_id": target_id})
                if not last_res.get("ok"):
                    return {**dict(last_res), "failed_step_index": idx, "completed_steps": idx}
            elif op_kind == "pick_object" and target_id:
                if orig_sel_target and str(orig_sel_target.get("object_id")) == target_id:
                    # Verify setting aside previous object did not disturb originally highlighted target
                    with self._cond:
                        cur_sel = dict(self._selected_target) if self._selected_target else None
                    o_xyz = orig_sel_target.get("world_m")
                    c_xyz = (cur_sel or {}).get("world_m")
                    if isinstance(o_xyz, Sequence) and len(o_xyz) >= 2 and isinstance(c_xyz, Sequence) and len(c_xyz) >= 2:
                        d_post = math.hypot(float(c_xyz[0]) - float(o_xyz[0]), float(c_xyz[1]) - float(o_xyz[1]))
                        if d_post > float(max_drift_m):
                            with self._cond:
                                self._selected_target = None
                            return {
                                "ok": False,
                                "status": "target_identity_drift",
                                "drift_m": round(d_post, 4),
                                "failed_step_index": idx,
                                "detail": f"Target `{target_id}` shifted {d_post*1000.0:.1f}mm during prerequisite step.",
                            }
                else:
                    sel_res = self.select_target(target_id)
                    if not sel_res.get("ok"):
                        return {**dict(sel_res), "failed_step_index": idx, "completed_steps": idx}
                last_res = self._execute_single_pick(max_drift_m=max_drift_m)
                if not last_res.get("ok"):
                    return {**dict(last_res), "failed_step_index": idx, "completed_steps": idx}
                if released_prev:
                    with self._cond:
                        self._intervention_mode = "replace_held_and_pick"
                    last_res = {**dict(last_res), "released_previous_object_id": released_prev}
            elif op_kind == "place_object" and target_id:
                with self._cond:
                    cur_z = (self._selected_zone or {}).get("zone_id")
                if cur_z != target_id:
                    z_res = self.select_zone(target_id)
                    if not z_res.get("ok"):
                        return {**dict(z_res), "failed_step_index": idx, "completed_steps": idx}
                last_res = self.execute_selected_place(max_drift_m=max_drift_m)
                if not last_res.get("ok"):
                    return {**dict(last_res), "failed_step_index": idx, "completed_steps": idx}
            else:
                return {"ok": False, "status": "unsupported_step_op", "failed_step_index": idx, "detail": f"Unsupported deduced step `{op_kind}`."}

        return {
            **dict(last_res),
            "completed_steps": len(step_list),
            "total_planned_steps": len(step_list),
        }

    def execute_selected_place(self, *, max_drift_m: float = 0.025) -> dict[str, Any]:
        """Step 2 of `Select zone -> Place held object`: verify zone binding, place held object, and verify release."""
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "takeover_unconfirmed", "detail": "Control has not been confirmed by the host."}
            if self._rescan_required:
                return {
                    "ok": False,
                    "status": "rescan_required_before_motion",
                    "detail": "Physical tabletop scene was modified; re-scan live scene before robot motion.",
                }
            if self._selected_zone is None:
                return {"ok": False, "status": "no_zone_selected", "detail": "Select and confirm an observed destination zone first."}
            sel = dict(self._selected_zone)
            takeover_id = self._takeover_id

        drv = self._driver_getter()
        place_fn = getattr(drv, "operator_place_object", None)
        if not callable(place_fn):
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `operator_place_object`."}

        cmd_id = f"op-place-{sel['zone_id']}-{uuid4().hex[:6]}"
        j_id, t0 = self._journal_operator_intent(
            "operator_place_object",
            {"takeover_id": takeover_id, "zone_id": sel["zone_id"], "expected_zone_world_m": sel["world_m"], "command_id": cmd_id},
        )
        res = place_fn(
            takeover_id=takeover_id,
            zone_id=str(sel["zone_id"]),
            expected_step_seq=sel.get("step_seq"),
            expected_zone_world_m=sel.get("world_m"),
            max_drift_m=float(max_drift_m),
            command_id=cmd_id,
        )
        self._journal_operator_receipt(j_id, t0, {**dict(res), "action": "operator_place_object", "command_id": cmd_id})

        with self._cond:
            self._operator_actions.append({"kind": "select_zone_place", "selection": sel, "result": dict(res)})
            if not res.get("ok"):
                if res.get("status") == "target_identity_drift":
                    self._selected_zone = None
                return dict(res)
            self._intervention_mode = "select_zone_place"
            self._verified_placement = bool(res.get("verified_placement"))
            self._placed_zone_id = str(sel["zone_id"])
            self._placed_object_id = str(res.get("object_id")) if res.get("object_id") else self._placed_object_id
            self._grasped_object_id = None
            self._verified_hold = False
            return dict(res)

    def execute_manual_action(self, *, action: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Execute a governed manual/teleoperation command while host confirms operator control."""
        act_name = str(action or "").strip()
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "takeover_unconfirmed", "detail": "Control has not been confirmed by the host."}
            if self._rescan_required and act_name != "reconcile_command":
                return {
                    "ok": False,
                    "status": "rescan_required_before_motion",
                    "detail": "Physical tabletop scene was modified; re-scan live scene before manual robot motion.",
                }
            takeover_id = self._takeover_id

        drv = self._driver_getter()
        man_fn = getattr(drv, "operator_manual_action", None)
        if not callable(man_fn):
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `operator_manual_action`."}

        p_dict = dict(params or {})
        cmd_id = str(p_dict.get("command_id") or f"op-man-{action}-{uuid4().hex[:6]}")
        j_id, t0 = self._journal_operator_intent(
            f"operator_manual:{action}",
            {"takeover_id": takeover_id, "action": action, "params": p_dict, "command_id": cmd_id},
        )
        res = man_fn(takeover_id=takeover_id, action=str(action), params=p_dict, command_id=cmd_id)
        self._journal_operator_receipt(
            j_id,
            t0,
            {**dict(res), "action": f"operator_manual:{action}", "command_id": cmd_id},
            non_idempotent=(str(action) != "reconcile_command"),
        )

        with self._cond:
            self._operator_actions.append({"kind": "manual_drive", "action": action, "params": p_dict, "result": dict(res)})
            if res.get("ok"):
                if str(action) == "reconcile_command" and self._active_proxy is not None:
                    self._active_proxy.mark_reconciled_by_operator(str(p_dict.get("command_id") or ""))
                elif self._intervention_mode is None:
                    self._intervention_mode = "manual_drive"
                if "grasped_object_id" in res:
                    self._grasped_object_id = str(res["grasped_object_id"]) if res.get("grasped_object_id") else None
                    self._verified_hold = bool(self._grasped_object_id)
                if self._selected_target is not None and isinstance(res.get("scene"), Mapping):
                    sel_oid = str(self._selected_target.get("object_id") or "")
                    fresh_objs = res["scene"].get("objects") or []
                    matched_fresh = next(
                        (o for o in fresh_objs if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == sel_oid),
                        None,
                    )
                    if matched_fresh is not None:
                        self._selected_target = {
                            **dict(self._selected_target),
                            "world_m": extract_object_xyz(matched_fresh),
                            "step_seq": res["scene"].get("step_seq"),
                        }
            return dict(res)

    def _check_continue_in_place_drift(
        self,
        *,
        robot_now: Mapping[str, Any],
        scene_now: Mapping[str, Any],
        max_drift_m: float,
    ) -> str | None:
        """Return drift violation message if robot EEF or proposed target moved beyond `max_drift_m`."""
        robot_before = self._robot_before_takeover or {}
        ee_before = robot_before.get("ee_pos_m")
        ee_now = robot_now.get("ee_pos_m")
        if (
            isinstance(ee_before, Sequence)
            and isinstance(ee_now, Sequence)
            and len(ee_before) >= 3
            and len(ee_now) >= 3
        ):
            ee_drift = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(ee_now[:3], ee_before[:3])))
            if ee_drift > float(max_drift_m):
                return (
                    f"End-effector moved {ee_drift*1000.0:.1f}mm (> {float(max_drift_m)*1000.0:.1f}mm) during takeover; "
                    "cannot blindly dispatch paused call in-place."
                )

        prop = self._pending_proposal or {}
        target_id = prop.get("inferred_target_id")
        if target_id:
            objs_before = (self._scene_before_takeover or {}).get("objects") or []
            objs_now = scene_now.get("objects") or []
            ob_b = next((o for o in objs_before if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == target_id), None)
            ob_n = next((o for o in objs_now if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == target_id), None)
            if ob_b is not None and ob_n is None:
                return f"Paused call target `{target_id}` is no longer present in the live observation."
            if ob_b is not None and ob_n is not None:
                xy_b = extract_object_xy(ob_b)
                xy_n = extract_object_xy(ob_n)
                if xy_b is not None and xy_n is not None:
                    t_drift = math.hypot(xy_n[0] - xy_b[0], xy_n[1] - xy_b[1])
                    if t_drift > float(max_drift_m):
                        return (
                            f"Paused call target `{target_id}` drifted {t_drift*1000.0:.1f}mm (> {float(max_drift_m)*1000.0:.1f}mm); "
                            "choose stage resumption instead of in-place continuation."
                        )
        return None

    def _select_resumption_plan(
        self,
        *,
        requested_mode: str,
        grasped_now: str | None,
        target_zone: str | None,
        robot_after: Mapping[str, Any],
        scene_after: Mapping[str, Any],
        tool_names: Sequence[str],
    ) -> tuple[str, str | None, dict[str, Any]]:
        """Choose the safest, most general resumption mode for the active policy & live robot/scene state."""
        caps = inspect_policy_resumption_capabilities(self._policy_source)
        committed_tools = list((self._active_proxy.non_idempotent_counts if self._active_proxy else {}).keys())
        resume_ctx: dict[str, Any] = {
            "resumed_from_takeover": True,
            "takeover_id": self._takeover_id,
            "interrupted_proposal": dict(self._pending_proposal) if self._pending_proposal else None,
            "operator_mode": self._intervention_mode,
            "grasped_object_id": grasped_now,
            "placed_object_id": self._placed_object_id,
            "placed_zone_id": self._placed_zone_id,
            "destination_zone": target_zone,
            "committed_non_idempotent_tools": committed_tools,
            "robot_after_handback": dict(robot_after),
            "scene_step_seq": scene_after.get("step_seq"),
        }

        if requested_mode == "operator_completed":
            return "operator_completed_full_task", None, resume_ctx
        if requested_mode == "resume_from_grasp":
            return ("resume_from_grasp" if grasped_now else "operator_completed_full_task"), None, resume_ctx

        if caps["has_resume_policy"] and requested_mode in ("auto", "policy_resume_hook"):
            return "policy_resume_hook", None, resume_ctx

        if caps["stateful_reentry_safe"] and requested_mode in ("auto", "stateful_policy_reentry"):
            return "stateful_policy_reentry", None, resume_ctx

        if self._policy_source.strip() and requested_mode in ("auto", "ast_post_stage_continuation"):
            completed_stage = "grasp" if grasped_now else "place"
            sliced_src, slice_meta = build_ast_post_stage_source(
                self._policy_source,
                completed_stage=completed_stage,
                selected_zone_id=target_zone,
                allowed_tools=tool_names,
            )
            post_tools = list(slice_meta.get("post_placement_tools") or [])
            if sliced_src is not None:
                if requested_mode == "ast_post_stage_continuation":
                    return "ast_post_stage_continuation", sliced_src, {**resume_ctx, "ast_slice": slice_meta}
                # In `auto`: use AST post-stage continuation whenever downstream stages exist beyond simple placement
                if post_tools:
                    return "ast_post_stage_continuation", sliced_src, {**resume_ctx, "ast_slice": slice_meta}

        if grasped_now:
            return "resume_from_grasp", None, resume_ctx
        return "operator_completed_full_task", None, resume_ctx

    def apply_interference(self, *, kind: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Apply simulated physical interference or execute a human tabletop clearance action."""
        drv = self._driver_getter()
        fn = getattr(drv, "apply_physical_interference", None)
        if not callable(fn):
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `apply_physical_interference`."}
        p_dict = dict(params or {})
        res = fn(kind=str(kind or ""), params=p_dict)
        if res.get("ok") and res.get("human_physical_scene_change"):
            j_id, t0 = self._journal_operator_intent(f"human_tabletop:{kind}", {"kind": kind, "params": p_dict})
            self._journal_operator_receipt(
                j_id,
                t0,
                {"action": f"human_tabletop:{kind}", "status": "applied", "ok": True},
                non_idempotent=True,
            )
            with self._cond:
                if self._scene_before_pause is None and self._scene_before_takeover is not None:
                    self._scene_before_pause = dict(self._scene_before_takeover)
                self._rescan_required = True
                self._last_rescan_summary = None
                self._persist_clarification_locked()
                self._cond.notify_all()
            res = {**dict(res), "rescan_required": True}
        return dict(res)

    def rescan_scene(self) -> dict[str, Any]:
        """Run a fresh authoritative perception scan after human tabletop changes to unlock resumption."""
        ok_obs, robot_now, scene_now, obs_err = self._probe_verified_live_scene_and_robot()
        if not ok_obs and obs_err is not None:
            with self._cond:
                still_req = bool(self._rescan_required)
            return {
                **obs_err,
                "rescan_required": still_req,
            }

        with self._cond:
            prior_scene = self._scene_before_pause or self._scene_before_takeover or {}
            prior_objs = {
                str(o.get("id") or o.get("object_id")): extract_object_xy(o)
                for o in (prior_scene.get("objects") or [])
                if isinstance(o, Mapping) and (o.get("id") or o.get("object_id"))
            }
            moved: list[dict[str, Any]] = []
            for obj in (scene_now.get("objects") or []):
                if not isinstance(obj, Mapping):
                    continue
                oid = str(obj.get("id") or obj.get("object_id") or "")
                xy_now = extract_object_xy(obj)
                xy_old = prior_objs.get(oid)
                if oid and xy_now is not None and xy_old is not None:
                    shift_mm = round(math.hypot(xy_now[0] - xy_old[0], xy_now[1] - xy_old[1]) * 1000.0, 1)
                    if shift_mm >= 5.0:
                        moved.append({"object_id": oid, "shift_mm": shift_mm, "world_m": extract_object_xyz(obj)})
            summary = {
                "rescanned_at_utc": _utc_now(),
                "step_seq": scene_now.get("step_seq"),
                "observability_status": "ok",
                "objects_moved": moved,
                "occupied_zones": dict(scene_now.get("occupied_zones") or {}),
            }
            self._scene_before_takeover = dict(scene_now)
            self._robot_before_takeover = dict(robot_now)
            self._rescan_required = False
            self._last_rescan_summary = summary
            if self._pending_clarification is not None:
                self._pending_clarification = self._build_clarification_payload(
                    self._pending_clarification,
                    scene_snap=scene_now,
                    pause_origin=str(self._pending_clarification.get("pause_origin") or "policy_return"),
                    rotate_revision=True,
                )
            self._persist_clarification_locked()
            self._cond.notify_all()

        j_id, t0 = self._journal_operator_intent("rescan_scene", {"step_seq": summary["step_seq"]})
        self._journal_operator_receipt(
            j_id,
            t0,
            {"action": "rescan_scene", "status": "scene_rescanned", "ok": True},
            non_idempotent=False,
        )
        return {"ok": True, "status": "scene_rescanned", "rescan_required": False, "rescan_summary": summary, "scene": scene_now}

    def return_control(
        self,
        *,
        disposition: str | None = None,
        operator_note: str = "",
        destination_zone: str | None = None,
        resumption_mode: str = "auto",
        max_drift_m: float = 0.025,
        force_continue: bool = False,
        reconcile_command_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Reconcile outstanding commands, hand control back to SIRA, and resume remaining stages."""
        req_mode = str(resumption_mode or "auto").strip()
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "not_in_operator_control", "state": self._state}
            if self._rescan_required:
                return {
                    "ok": False,
                    "status": "rescan_required_before_resume",
                    "state": "operator_control",
                    "detail": "Physical tabletop scene was modified during takeover; click Re-scan live scene before returning control.",
                }
            if disposition is not None and disposition not in VALID_DISPOSITIONS:
                return {"ok": False, "status": "invalid_disposition", "detail": f"Expected one of {VALID_DISPOSITIONS}"}
            if req_mode not in VALID_RESUMPTION_MODES:
                return {"ok": False, "status": "invalid_resumption_mode", "detail": f"Expected one of {VALID_RESUMPTION_MODES}"}
            takeover_id = self._takeover_id
            worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()
            physical_op_actions = [
                a
                for a in self._operator_actions
                if a.get("action") != "reconcile_command" and (a.get("result") or {}).get("ok")
            ]
            explicit_zone = destination_zone or (self._selected_zone or {}).get("zone_id")

        client, _ = self._mcp_client_factory()
        _, tools_resp, _ = client.rpc("tools/list", {})
        tools = list(((tools_resp.get("result") or {}).get("tools")) or [])
        tool_names = [str(t["name"]) for t in tools]

        want_in_place = worker_alive and (
            req_mode == "continue_paused_call"
            or (req_mode == "auto" and len(physical_op_actions) == 0 and explicit_zone is None and self._pending_proposal is not None)
        )
        if want_in_place and not force_continue:
            robot_chk, scene_chk = self._read_live_mcp_scene_and_robot(client, tool_names)
            drift_err = self._check_continue_in_place_drift(
                robot_now=robot_chk,
                scene_now=scene_chk,
                max_drift_m=float(max_drift_m),
            )
            if drift_err is not None:
                return {
                    "ok": False,
                    "status": "resumption_blocked_scene_drift",
                    "state": "operator_control",
                    "detail": drift_err,
                }

        with self._cond:
            self._state = "handback_reconciling"

        drv = self._driver_getter()
        ret_fn = getattr(drv, "return_control", None)
        if not callable(ret_fn):
            with self._cond:
                self._state = "operator_control"
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `return_control`."}

        hb = ret_fn(takeover_id=takeover_id, reconcile_command_ids=list(reconcile_command_ids))
        with self._cond:
            if not hb.get("ok"):
                self._state = "operator_control"
                self._host_authority = dict(hb)
                return dict(hb)

            self._host_authority = dict(hb)
            if reconcile_command_ids and self._active_proxy is not None:
                self._active_proxy.mark_reconciled_by_operator(",".join(str(c) for c in reconcile_command_ids))

            robot_after = dict(hb.get("robot") or {})
            scene_after = dict(hb.get("scene") or {})
            grasped_now = str(robot_after["grasped_object_id"]) if robot_after.get("grasped_object_id") else None
            if grasped_now:
                self._grasped_object_id = grasped_now
                self._verified_hold = True
            else:
                self._grasped_object_id = None
                self._verified_hold = False

            if want_in_place:
                if len(physical_op_actions) > 0:
                    self._human_interventions += 1
                    self._pending_disposition = disposition
                    self._pending_operator_note = str(operator_note or "").strip()
                self._last_resumption_detail = {"mode": "continue_paused_call"}
                self._handback_signal = None
                self._state = "running_policy"
                self._cond.notify_all()
                return {
                    "ok": True,
                    "status": "control_returned_continuing_in_place",
                    "resumption_mode": "continue_paused_call",
                    "state": self._state,
                }

            self._human_interventions += 1
            self._pending_disposition = disposition
            self._pending_operator_note = str(operator_note or "").strip()
            target_zone = explicit_zone or infer_destination_zone(self._task_instruction, self._task_id, scene_after)
            chosen_mode, sliced_src, resume_ctx = self._select_resumption_plan(
                requested_mode=req_mode,
                grasped_now=grasped_now,
                target_zone=target_zone,
                robot_after=robot_after,
                scene_after=scene_after,
                tool_names=tool_names,
            )
            self._last_resumption_detail = {"mode": chosen_mode, "destination_zone": target_zone}

            if worker_alive:
                self._state = "resuming_policy"
                self._handback_signal = _HandbackSupersedeError(
                    chosen_mode,
                    destination_zone=target_zone,
                    resume_context=resume_ctx,
                    sliced_source=sliced_src,
                )
                self._cond.notify_all()
                return {
                    "ok": True,
                    "status": "control_returned_resuming",
                    "resumption_mode": chosen_mode,
                    "state": self._state,
                    "grasped_object_id": grasped_now,
                    "destination_zone": target_zone,
                }

            # Reactive takeover path (no active worker thread before takeover): execute chosen resumption synchronously
            resumption_calls: list[dict[str, Any]] = []
            proxy = GovernedMCPProxy(
                client,
                tools,
                journal_path=self._journal_path,
                run_tag=f"{self._job_id}-resume",
                max_calls=200,
                on_wire=self._on_wire,
            )
            run_params = {"task_id": self._task_id, "seed": self._seed, **self._params_extra, "hitl_resume": resume_ctx}
            if target_zone:
                run_params["destination_zone"] = target_zone

            if chosen_mode == "policy_resume_hook":
                execute_sandboxed_python(self._policy_source, proxy, entry_fn="resume_policy", params=run_params)
            elif chosen_mode == "stateful_policy_reentry":
                execute_sandboxed_python(self._policy_source, proxy, entry_fn="run_policy", params=run_params)
            elif chosen_mode == "ast_post_stage_continuation" and sliced_src:
                execute_sandboxed_python(sliced_src, proxy, entry_fn="run_policy", params=run_params)
            elif chosen_mode == "resume_from_grasp" and grasped_now and target_zone:
                resumption_calls = self._complete_placement_after_grasp(
                    proxy,
                    client,
                    tool_names,
                    destination_zone=target_zone,
                )
            self._live_trace.extend(proxy.trace)
            self._journal_entries.extend(proxy.journal_entries)

            robot_end, scene_end = self._read_live_mcp_scene_and_robot(client, tool_names)
            verify_res: dict[str, Any] = {"passed": False, "detail": "unverified", "metrics": {}}
            if "verify_task" in tool_names:
                _, v_resp, _ = client.rpc("tools/call", {"name": "verify_task", "arguments": {"task_id": self._task_id}})
                v_sc = (v_resp.get("result") or {}).get("structuredContent")
                if isinstance(v_sc, Mapping):
                    verify_res = dict(v_sc)
            job_passed = bool(verify_res.get("passed"))
            rec = self._finalize_correction_record_locked(
                resumption_mode=chosen_mode,
                resumption_calls=resumption_calls,
                robot_after=robot_end,
                scene_after=scene_end,
                verify_result=verify_res,
                job_passed=job_passed,
            )
            self._last_correction_id = rec.correction_id
            sync_status = (
                ("completed_with_order_override" if rec.disposition == DISPOSITION_ORDER_OVERRIDE else "completed_assisted")
                if job_passed
                else "failed"
            )
            self._state = "completed_assisted" if job_passed else "failed"
            self._persist_gate_state_locked()
            self._last_result = {
                "job_id": self._job_id,
                "task_id": self._task_id,
                "status": sync_status,
                "task_passed": job_passed,
                "task_passed_unassisted": False,
                "human_interventions": int(self._human_interventions),
                "resumption_mode": chosen_mode,
                "verify_result": verify_res,
                "correction_id": rec.correction_id,
                "disposition": rec.disposition,
                "regression_case_id": rec.regression_case_id,
            }
            return {
                "ok": True,
                "status": sync_status,
                "resumption_mode": chosen_mode,
                "correction_id": rec.correction_id,
                "verify_result": verify_res,
            }

    def _complete_placement_after_grasp(
        self,
        proxy: GovernedMCPProxy,
        client: MCPClient,
        tool_names: Sequence[str],
        *,
        destination_zone: str | None,
    ) -> list[dict[str, Any]]:
        """Execute remaining governed placement & release stage once operator has grasped the intended object."""
        calls: list[dict[str, Any]] = []
        if destination_zone is None and "verify_task" in tool_names:
            v_now = getattr(proxy, "verify_task")(task_id=self._task_id)
            calls.append({"tool": "verify_task", "result": v_now})
            if isinstance(v_now, Mapping) and v_now.get("passed"):
                return calls

        _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
        zones = scene_now.get("zones") if isinstance(scene_now.get("zones"), Mapping) else {}
        table_z = float(scene_now.get("table_top_z_m") or 1.0)
        z_name = destination_zone or ("target_zone_a" if "target_zone_a" in zones else (next(iter(zones)) if zones else None))
        if z_name and z_name in zones and "move_ee" in tool_names and "set_gripper" in tool_names:
            z_xyz = zones[z_name]
            zx, zy = float(z_xyz[0]), float(z_xyz[1])
            hover_z = round(table_z + 0.16, 4)
            place_z = round(table_z + 0.055, 4)
            r_lift = getattr(proxy, "move_ee")(x=zx, y=zy, z=hover_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "transit_to_zone", "zone": z_name, "result": r_lift})
            r_desc = getattr(proxy, "move_ee")(x=zx, y=zy, z=place_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "descend_to_zone", "zone": z_name, "result": r_desc})
            r_settle = getattr(proxy, "move_ee")(x=zx, y=zy, z=place_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "settle_on_zone", "zone": z_name, "result": r_settle})
            r_open = getattr(proxy, "set_gripper")(open_ratio=1.0)
            calls.append({"tool": "set_gripper", "stage": "release", "result": r_open})
            r_ret = getattr(proxy, "move_ee")(x=zx, y=zy, z=hover_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "retract_above_zone", "result": r_ret})
            if "go_home" in tool_names:
                r_home = getattr(proxy, "go_home")()
                calls.append({"tool": "go_home", "stage": "home", "result": r_home})
        return calls

    def _finalize_correction_record_locked(
        self,
        *,
        resumption_mode: str,
        resumption_calls: Sequence[Mapping[str, Any]],
        robot_after: Mapping[str, Any],
        scene_after: Mapping[str, Any],
        verify_result: Mapping[str, Any],
        job_passed: bool,
    ) -> CorrectionRecord:
        scene_before = dict(self._initial_scene_before_takeover or self._scene_before_takeover or {})
        robot_before = dict(self._initial_robot_before_takeover or self._robot_before_takeover or {})
        defect_proposal = dict(self._initial_defect_proposal or self._pending_proposal or {}) if (self._initial_defect_proposal or self._pending_proposal) else None

        expected_id = infer_expected_target_from_instruction(self._task_instruction, self._task_id, scene_before)
        chosen_id = (
            (self._selected_target or {}).get("object_id")
            or self._placed_object_id
            or self._grasped_object_id
            or robot_after.get("grasped_object_id")
        )
        chosen_zone_id = self._placed_zone_id or (self._selected_zone or {}).get("zone_id")
        proposed_id = (defect_proposal or {}).get("inferred_target_id")

        drv_cur = self._driver_getter()
        env_fn = getattr(drv_cur, "get_environment_interference_state", None)
        env_state = env_fn() if callable(env_fn) else {}
        interf_events = list(env_state.get("events") or []) if isinstance(env_state, Mapping) else []
        recoverable_disturbance = any(
            isinstance(ev, Mapping)
            and (
                ev.get("kind") == "external_object_bump"
                or (ev.get("kind") == "grasp_slip_drop" and ev.get("drop_mode") != "out_of_reach")
                or (ev.get("kind") == "camera_occlusion" and ev.get("mode") == "transient")
            )
            for ev in interf_events
        )

        disp = self._pending_disposition
        if disp is None:
            if detect_unobservable_distinction(scene_before):
                disp = DISPOSITION_CLARIFICATION_NEEDED
            elif recoverable_disturbance and (not expected_id or chosen_id == expected_id):
                disp = DISPOSITION_ROBOT_RECOVERY_DEFECT
            elif expected_id and proposed_id == expected_id and chosen_id and chosen_id != expected_id and not chosen_zone_id:
                disp = DISPOSITION_ORDER_OVERRIDE
            else:
                disp = DISPOSITION_SKILL_DEFECT

        clar_dict: dict[str, Any] | None = None
        if disp == DISPOSITION_CLARIFICATION_NEEDED:
            objs = scene_before.get("objects") or []
            opts = tuple(
                str(o.get("id") or o.get("object_id"))
                for o in objs
                if isinstance(o, Mapping) and (o.get("id") or o.get("object_id"))
            )
            clar = ClarificationRequest(
                request_id=f"clar-{uuid4().hex[:8]}",
                reason="unobservable_target_distinction",
                question=f"Objects in `{self._task_id}` have no observable distinction; ask operator before selecting.",
                required_kind="object_binding",
                blocking=True,
            )
            clar_dict = {**clar.to_dict(), "options": list(opts or ("abort_and_escalate",)), "authoritative_scene_state": False}

        corr_id = f"corr-{int(time.time())}-{uuid4().hex[:6]}"
        draft = CorrectionRecord(
            correction_id=corr_id,
            captured_at_utc=_utc_now(),
            embodiment_id=self._embodiment_id or "unknown",
            evidence_source=self._evidence_source or "simulator",
            task_id=self._task_id,
            task_instruction=self._task_instruction,
            expected_target_id=expected_id,
            policy_id=self._policy_id,
            policy_sha256=self._policy_sha256,
            policy_source=self._policy_source,
            pre_intervention={
                "step_index": (defect_proposal or {}).get("step_index", len(self._trace_before_takeover)),
                "active_subroutine": (defect_proposal or {}).get("subroutine", "run_policy"),
                "proposed_call": defect_proposal,
                "robot_before": robot_before,
                "scene_before": scene_before,
                "interference_events": interf_events,
                "trace_prefix": list(self._trace_before_takeover[-8:]),
            },
            intervention={
                "takeover_id": self._takeover_id,
                "takeover_count": int(self._human_interventions),
                "host_confirmed": True,
                "mode": self._intervention_mode
                or ("select_zone_place" if self._selected_zone else ("select_target_pick" if self._selected_target else "manual_drive")),
                "selected_target_id": str(chosen_id) if chosen_id else None,
                "selected_zone_id": str(chosen_zone_id) if chosen_zone_id else None,
                "operator_actions": list(self._operator_actions),
                "verified_hold": bool(self._verified_hold or self._placed_object_id),
                "verified_placement": bool(self._verified_placement),
                "grasped_object_id": self._grasped_object_id,
                "operator_note": self._pending_operator_note,
            },
            post_intervention={
                "handback_status": "control_returned",
                "resumption_mode": resumption_mode,
                "resumption_calls": [dict(c) for c in resumption_calls],
                "robot_after": dict(robot_after),
                "scene_after": dict(scene_after),
                "verify_result": dict(verify_result),
                "job_passed": bool(job_passed),
            },
            disposition=disp,
            clarification_request=clar_dict,
            regression_case_id=None,
            resolved=(disp == DISPOSITION_ORDER_OVERRIDE),
            resolved_at_utc=_utc_now() if disp == DISPOSITION_ORDER_OVERRIDE else None,
        )
        reg_id: str | None = None
        if disp in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT):
            reg_case = mint_regression_from_correction(draft, self.regression_suite)
            if reg_case is not None:
                reg_id = reg_case.case_id
                draft = CorrectionRecord(**{**draft.to_dict(), "regression_case_id": reg_id})  # type: ignore[arg-type]
        return self.corrections.save(draft)

    def abort_job(self, reason: str = "Aborted by operator") -> dict[str, Any]:
        with self._cond:
            if self._cancel_token is not None:
                self._cancel_token.cancel(reason)
            recovery_locked = self._state in ("takeover_unconfirmed", "interrupted_restart")
            self._pending_clarification = None
            if not recovery_locked:
                drv = self._driver_getter()
                if self._takeover_id and callable(getattr(drv, "return_control", None)):
                    try:
                        drv.return_control(takeover_id=self._takeover_id)
                    except Exception:  # noqa: BLE001
                        pass
                self._state = "aborted"
            self._persist_clarification_locked()
            preserved_state = self._state
            worker = self._worker_thread
            self._cond.notify_all()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=5.0)
        if recovery_locked:
            return {
                "ok": False,
                "status": "recovery_required",
                "state": preserved_state,
                "reason": reason,
                "detail": "Active execution cancelled, but recovery verification is still required before starting or resetting.",
            }
        return {"ok": True, "status": "aborted", "state": "aborted", "reason": reason}

    def wait_for_state(self, target_states: Sequence[str], *, timeout_s: float = 15.0) -> str:
        """Wait until controller enters one of `target_states` (used by deterministic tests)."""
        targets = set(target_states)
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while self._state not in targets and time.monotonic() < deadline:
                self._cond.wait(timeout=0.05)
            return self._state

    def get_state(self) -> dict[str, Any]:
        """Return full live HITL execution, authority, proposal, clarification, and correction snapshot."""
        drv = self._driver_getter()
        auth_fn = getattr(drv, "get_control_authority", None)
        live_auth = auth_fn() if callable(auth_fn) else None
        env_fn = getattr(drv, "get_environment_interference_state", None)
        live_env = env_fn() if callable(env_fn) else None
        resumption_caps = inspect_policy_resumption_capabilities(self._policy_source) if self._policy_source else {}
        deduced = self.deduce_current_operations()
        available_actions = self.get_available_operator_actions()
        with self._cond:
            records = [r.to_dict() for r in self.corrections.list_records(limit=20)]
            return {
                "can_start_or_reset": self._can_start_or_reset_locked()[0],
                "state": self._state,
                "job_id": self._job_id,
                "embodiment_id": self._embodiment_id or getattr(drv, "driver_name", "unknown"),
                "evidence_source": self._evidence_source or getattr(drv, "evidence_source", "simulator"),
                "task_id": self._task_id,
                "task_instruction": self._task_instruction,
                "seed": self._seed,
                "policy_id": self._policy_id,
                "policy_sha256": self._policy_sha256,
                "policy_resumption_capabilities": resumption_caps,
                "available_actions": available_actions,
                "deduced_operations": deduced,
                "human_interventions": int(self._human_interventions),
                "clarification_resolutions": int(self._clarification_resolutions_count),
                "rescan_required": bool(self._rescan_required),
                "last_rescan_summary": dict(self._last_rescan_summary) if self._last_rescan_summary else None,
                "environment_interference": dict(live_env) if isinstance(live_env, Mapping) else None,
                "takeover_id": self._takeover_id,
                "host_authority": (
                    {**(dict(live_auth) if isinstance(live_auth, Mapping) else {}), **dict(self._host_authority)}
                    if self._state == "takeover_unconfirmed"
                    else (live_auth if isinstance(live_auth, Mapping) else dict(self._host_authority))
                ),
                "pending_proposal": dict(self._pending_proposal) if self._pending_proposal else None,
                "pending_clarification": dict(self._pending_clarification) if self._pending_clarification else None,
                "scene_before_takeover": dict(self._scene_before_takeover) if self._scene_before_takeover else None,
                "selected_target": dict(self._selected_target) if self._selected_target else None,
                "selected_zone": dict(self._selected_zone) if self._selected_zone else None,
                "intervention_mode": self._intervention_mode,
                "verified_hold": bool(self._verified_hold),
                "verified_placement": bool(self._verified_placement),
                "grasped_object_id": self._grasped_object_id,
                "placed_zone_id": self._placed_zone_id,
                "operator_actions": list(self._operator_actions),
                "in_flight_call": self._active_proxy.snapshot_in_flight() if self._active_proxy is not None else None,
                "live_trace": list(self._live_trace[-25:]),
                "journal_entries": list(self._journal_entries[-25:]),
                "last_error": self._last_error,
                "last_result": dict(self._last_result) if self._last_result else None,
                "last_correction_id": self._last_correction_id,
                "corrections": records,
                "unresolved_skill_defects": sum(
                    1
                    for r in records
                    if not r.get("resolved")
                    and r.get("disposition") in (DISPOSITION_SKILL_DEFECT, DISPOSITION_ROBOT_RECOVERY_DEFECT, DISPOSITION_CLARIFICATION_NEEDED)
                ),
            }
