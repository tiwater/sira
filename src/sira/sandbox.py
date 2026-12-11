"""AST sandbox preflight, cancellation token, and SQLite-journaled MCP execution proxy.

Pure Python stdlib. Enforces static AST safety, runtime call budgets, cooperative
operator abort/E-Stop cancellation, and intent-before-dispatch SQLite journaling for
any MCP tool marked `idempotentHint: false` or `destructiveHint: true`.
"""
from __future__ import annotations

import ast
import builtins
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path
import symtable
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .journal import Journal
from .mcp_protocol import McpClient, _utc_hms, reconciled_command_status, validate_mcp_tool_arguments, validate_mcp_tool_output
from .robo_std import ROBO_SANDBOX_NAMESPACE, _ReadOnlyNamespace
from .self_audit import loaded_code_identity, compact_json_preview, compact_json_value, extract_step_outcome_projection, format_policy_runtime_error, project_spatial_entity_evidence
from .spatial_contract import CONTACT_VERIFICATION_BLOCK_VERDICTS, PERCEPTION_BLOCK_STATUSES, SceneCursor, refused_motion_preview


AST_CHECKER_BUILD = loaded_code_identity(sys._getframe().f_code)


class ExecutionAbortedError(RuntimeError):
    """Raised when an operator or supervisor cancels an active closed-loop/policy execution."""


class McpOutputContractError(RuntimeError):
    """Raised when an MCP tool response violates its declared JSON-Schema `outputSchema`."""


class CancellationToken:
    """Thread-safe cooperative cancellation token for live exploration, LLM, and policy runs."""

    def __init__(self) -> None:
        self._event, self._lock, self._reason = threading.Event(), threading.Lock(), ""

    def cancel(self, reason: str = "Aborted by operator") -> None:
        with self._lock:
            if not self._reason: self._reason = reason or "Aborted by operator"
        self._event.set()

    def wait(self, timeout: float) -> bool: return self._event.wait(timeout)

    @property
    def is_cancelled(self) -> bool: return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock: return self._reason

    def raise_if_cancelled(self) -> None:
        if self._event.is_set(): raise ExecutionAbortedError(self.reason or "Execution aborted")


SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int, "isinstance": isinstance,
    "iter": iter, "len": len, "list": list, "map": map, "max": max, "min": min, "next": next,
    "ord": ord, "pow": pow, "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "math": math, "robo": ROBO_SANDBOX_NAMESPACE,
    "pi": math.pi, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "atan2": math.atan2, "sqrt": math.sqrt, "hypot": math.hypot, "fabs": math.fabs,
    "Exception": Exception, "ValueError": ValueError, "RuntimeError": RuntimeError,
    "KeyError": KeyError, "TypeError": TypeError, "AttributeError": AttributeError,
    "IndexError": IndexError, "LookupError": LookupError, "ZeroDivisionError": ZeroDivisionError,
    "ArithmeticError": ArithmeticError,
}

FORBIDDEN_CALLS = frozenset({
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "breakpoint",
})

_FORBIDDEN_HOST_AST_NODES = (
    ast.Import, ast.ImportFrom, ast.ClassDef, ast.With,
    ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Lambda,
)


def check_sandbox_ast_compliance(source: str) -> dict[str, Any]:
    """Static AST compliance check for host-sandboxed Python policies."""
    try: tree = ast.parse(source)
    except SyntaxError as exc: return {"compliant": False, "issues": [f"SyntaxError line {exc.lineno}: {exc.msg}"]}
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run_policy" for n in tree.body):
        return {"compliant": False, "issues": ["Missing required `def run_policy(sdk, params):` entry point"]}
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_HOST_AST_NODES): issues.append(f"Line {getattr(node, 'lineno', '?')}: forbidden construct `{type(node).__name__}`")
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("_"): issues.append(f"Line {node.lineno}: function name `{node.name}` starts with `_`")
        elif isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_": issues.append(f"Line {node.lineno}: identifier `{node.id}` starts with `_`")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"): issues.append(f"Line {node.lineno}: attribute `.{node.attr}` starts with `_`")
    return {"compliant": len(issues) == 0, "issues": issues}


_COMMON_ENVELOPE_KEYS = frozenset({
    "status", "ok", "receipt", "command_id", "journal_id", "detail", "reason",
    "error", "violated_limit", "physical_steps", "executed_steps", "step_id",
    "remaining_steps", "episode_finished", "cursor", "observability", "resnapshot_required",
})


def _iter_scope_nodes(root: ast.AST) -> list[ast.AST]:
    """Yield AST nodes within `root` without descending into nested function definitions."""
    out, stack = [], list(ast.iter_child_nodes(root))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)): continue
        out.append(cur); stack.extend(ast.iter_child_nodes(cur))
    return out


def _is_empty_fallback_ast(node: ast.AST) -> bool:
    return (isinstance(node, ast.Constant) and node.value is None) or (isinstance(node, ast.Dict) and not node.keys) or (isinstance(node, (ast.List, ast.Tuple)) and not node.elts)


def _is_closed_object_schema(schema: Mapping[str, Any]) -> bool:
    stype = schema.get("type")
    is_object = stype == "object" or (isinstance(stype, Sequence) and not isinstance(stype, (str, bytes)) and "object" in stype)
    return is_object and schema.get("additionalProperties") is False and isinstance(schema.get("properties"), Mapping)


def _mcp_tool_ref(expr: ast.AST, tools_by_name: Mapping[str, Mapping[str, Any]], alias_env: Mapping[str, str] | None) -> str | None:
    """Resolve an expression that denotes an MCP tool *callable* (e.g. `mcp.move_arms`, or an alias)."""
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in ("mcp", "sdk"):
        return expr.attr if expr.attr in tools_by_name else None
    if isinstance(expr, ast.Name) and alias_env and expr.id in alias_env:
        return alias_env[expr.id] if alias_env[expr.id] in tools_by_name else None
    if (
        isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and isinstance(expr.slice, ast.Constant)
        and isinstance(expr.slice.value, str) and alias_env and f"{expr.value.id}[{expr.slice.value}]" in alias_env
    ):
        return alias_env[f"{expr.value.id}[{expr.slice.value}]"]
    return None


def _intersect_receipts(receipts):
    """Retain fields guaranteed by every proven closed receipt alternative."""
    if not receipts or any(r is None or not isinstance(r[1], Mapping) or not _is_closed_object_schema(r[1]) for r in receipts):
        return None
    if all(r == receipts[0] for r in receipts):
        return receipts[0]
    fields = [schema["properties"] for _, schema in receipts]
    common = set(fields[0]).intersection(*fields[1:])
    props = {k: fields[0][k] if all(f[k] == fields[0][k] for f in fields) else {} for k in common}
    return "|".join(dict.fromkeys(label for label, _ in receipts)), {"type": "object", "additionalProperties": False, "properties": props}


_ReturnSchemas = Mapping[str | tuple[str, int, int], tuple[str, Mapping[str, Any]]]


def _resolve_expr_schema(
    expr: ast.AST, var_env: Mapping[str, tuple[str, Mapping[str, Any]]], tools_by_name: Mapping[str, Mapping[str, Any]],
    alias_env: Mapping[str, str] | None = None, fn_returns: _ReturnSchemas | None = None,
    tool_ref_env: Mapping[str, tuple[str, Mapping[str, Any]]] | None = None,
) -> tuple[str, Mapping[str, Any]] | None:
    if isinstance(expr, ast.Call):
        resolved_tname = _mcp_tool_ref(expr.func, tools_by_name, alias_env)
        if isinstance(expr.func, ast.Name):
            name = expr.func.id
            if name in (tool_ref_env or {}):
                return tool_ref_env[name]
            if name not in (alias_env or {}) and name in (fn_returns or {}):
                return fn_returns[name]
        if resolved_tname is not None:
            tspec = tools_by_name.get(resolved_tname)
            out_sch = tspec.get("outputSchema") if isinstance(tspec, Mapping) else None
            if isinstance(out_sch, Mapping): return (resolved_tname, out_sch)
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "get" and expr.args and isinstance(expr.args[0], ast.Constant) and isinstance(expr.args[0].value, str):
            return _resolve_expr_schema(ast.Subscript(value=expr.func.value, slice=expr.args[0]), var_env, tools_by_name, alias_env, fn_returns, tool_ref_env)
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "extract_best_grasp" and expr.args:
            return _resolve_expr_schema(ast.Subscript(value=expr.args[0], slice=ast.Constant("best_candidate")), var_env, tools_by_name, alias_env, fn_returns, tool_ref_env)
        return None
    if isinstance(expr, ast.Name):
        return var_env.get(expr.id)
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or) and len(expr.values) >= 2:
        resolved = [r for v in expr.values if not _is_empty_fallback_ast(v) and (r := _resolve_expr_schema(v, var_env, tools_by_name, alias_env, fn_returns, tool_ref_env)) is not None]
        if resolved:
            return resolved[0] if len(resolved) == 1 else _intersect_receipts(resolved)
        return None
    if isinstance(expr, ast.Subscript):
        base = _resolve_expr_schema(expr.value, var_env, tools_by_name, alias_env, fn_returns, tool_ref_env)
        if base is None:
            return None
        lbl, b_sch = base
        slc = expr.slice
        if isinstance(slc, ast.Constant) and isinstance(slc.value, str):
            props = b_sch.get("properties") if isinstance(b_sch.get("properties"), Mapping) else {}
            sub_sch = props.get(slc.value)
            if isinstance(sub_sch, Mapping):
                return (f"{lbl}.{slc.value}", sub_sch)
            return None
        if b_sch.get("type") == "array" and isinstance(b_sch.get("items"), Mapping):
            if isinstance(slc, ast.Slice):
                return (lbl, b_sch)
            return (f"{lbl}[]", b_sch["items"])
    return None


def _extract_const_str_seq(expr: ast.AST, seq_env: Mapping[str, tuple[str, ...]] | None = None) -> tuple[str, ...] | None:
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)) and expr.elts and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in expr.elts):
        return tuple(str(e.value) for e in expr.elts)  # type: ignore[attr-defined]
    if seq_env and isinstance(expr, ast.Name) and expr.id in seq_env:
        return seq_env[expr.id]
    return None


def _extract_in_guards(test_expr: ast.AST, key_bindings: Mapping[str, str] | None = None, want_true: bool = True) -> tuple[list[tuple[str, str, bool]], bool]:
    """Extract `(var_name, key, present)` guards guaranteed when `test_expr` evaluates to `want_true`."""
    if isinstance(test_expr, ast.Compare) and len(test_expr.ops) == 1 and len(test_expr.comparators) == 1:
        op, left, right = test_expr.ops[0], test_expr.left, test_expr.comparators[0]
        l_str = left.value if (isinstance(left, ast.Constant) and isinstance(left.value, str)) else (key_bindings.get(left.id) if (key_bindings and isinstance(left, ast.Name)) else None)
        if isinstance(op, (ast.In, ast.NotIn)) and isinstance(l_str, str) and isinstance(right, ast.Name):
            pos = isinstance(op, ast.In)
            return [(right.id, l_str, pos if want_true else (not pos))], False
    if isinstance(test_expr, ast.UnaryOp) and isinstance(test_expr.op, ast.Not):
        return _extract_in_guards(test_expr.operand, key_bindings, not want_true)
    if isinstance(test_expr, ast.BoolOp) and ((want_true and isinstance(test_expr.op, ast.And)) or ((not want_true) and isinstance(test_expr.op, ast.Or))):
        guards, other = [], False
        for val in test_expr.values:
            sub_g, sub_o = _extract_in_guards(val, key_bindings, want_true)
            guards.extend(sub_g); other = other or sub_o
        return guards, other
    return [], True


def _block_always_terminates(stmts: Sequence[ast.stmt], *, in_loop: bool) -> bool:
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise)) or (in_loop and isinstance(st, (ast.Break, ast.Continue))): return True
        if isinstance(st, ast.If) and st.orelse and _block_always_terminates(st.body, in_loop=in_loop) and _block_always_terminates(st.orelse, in_loop=in_loop): return True
        if isinstance(st, ast.With) and _block_always_terminates(st.body, in_loop=in_loop): return True
        if isinstance(st, ast.Try) and ((st.finalbody and _block_always_terminates(st.finalbody, in_loop=in_loop)) or (_block_always_terminates(st.body, in_loop=in_loop) and all(_block_always_terminates(h.body, in_loop=in_loop) for h in st.handlers))): return True
    return False


def _mutated_var_names(nodes: Sequence[ast.AST]) -> set[str]:
    out: set[str] = set()
    stack: list[ast.AST] = list(nodes)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)): continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)): out.add(cur.id)
        elif isinstance(cur, ast.ExceptHandler) and isinstance(cur.name, str): out.add(cur.name)
        elif isinstance(cur, ast.Delete):
            for t in cur.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name): out.add(t.value.id)
        elif isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute) and cur.func.attr in ("pop", "clear", "update", "popitem") and isinstance(cur.func.value, ast.Name):
            out.add(cur.func.value.id)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _union_closed_schemas(items):
    labels = dict.fromkeys(label for label, _ in items)
    properties = {key: value for _, schema in items for key, value in schema["properties"].items()}
    return "|".join(labels), {"type": "object", "additionalProperties": False, "properties": properties}


def _infer_function_var_env(
    fn_node: ast.FunctionDef,
    tools_by_name: Mapping[str, Mapping[str, Any]],
    param_schemas: Mapping[str, list[tuple[str, Mapping[str, Any]]]] | None = None,
    fn_returns: _ReturnSchemas | None = None,
    tool_ref_env: Mapping[str, tuple[str, Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, tuple[str, Mapping[str, Any]]], dict[str, str], list[ast.AST]]:
    scope_nodes = _iter_scope_nodes(fn_node)
    assigns_by_var: dict[str, list[tuple[str | tuple[str, int, int], ast.AST]]] = {}
    alias_env: dict[str, str] = {}
    param_env: dict[str, tuple[str, Mapping[str, Any]]] = {}
    tainted_vars: set[str] = set()
    for a in fn_node.args.args:
        ps = (param_schemas or {}).get(a.arg)
        if ps and all(_is_closed_object_schema(s[1]) for s in ps):
            param_env[a.arg] = _union_closed_schemas(ps)
        else:
            tainted_vars.add(a.arg)
    for node in scope_nodes:
        if isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tgt_id = node.targets[0].id
                assigns_by_var.setdefault(tgt_id, []).append(("assign", node.value))
                if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name) and node.value.value.id in ("mcp", "sdk"):
                    alias_env[tgt_id] = node.value.attr
                elif isinstance(node.value, ast.Dict):
                    for dk, dv in zip(node.value.keys, node.value.values):
                        if isinstance(dk, ast.Constant) and isinstance(dk.value, str) and isinstance(dv, ast.Attribute) and isinstance(dv.value, ast.Name) and dv.value.id in ("mcp", "sdk"):
                            alias_env[f"{tgt_id}[{dk.value}]"] = dv.attr
            elif (len(node.targets) == 1 and isinstance(target := node.targets[0], (ast.Tuple, ast.List))
                  and all(isinstance(item, ast.Name) for item in target.elts)
                  and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)):
                for i, item in enumerate(target.elts):
                    slot = (node.value.func.id, len(target.elts), i)
                    assigns_by_var.setdefault(item.id, []).append((slot, node.value))
            else:
                for tgt in node.targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            tainted_vars.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assigns_by_var.setdefault(node.target.id, []).append(("assign", node.value))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            tainted_vars.add(node.target.id)
        elif isinstance(node, (ast.For, ast.comprehension)):
            if isinstance(node.target, ast.Name):
                assigns_by_var.setdefault(node.target.id, []).append(("iter", node.iter))
            else:
                for sub in ast.walk(node.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        tainted_vars.add(sub.id)
    var_env: dict[str, tuple[str, Mapping[str, Any]]] = {k: v for k, v in param_env.items() if k not in tainted_vars}
    for _ in range(3):
        next_env: dict[str, tuple[str, Mapping[str, Any]]] = {k: v for k, v in param_env.items() if k not in tainted_vars}
        for vname, rhs_list in assigns_by_var.items():
            if vname in tainted_vars:
                continue
            resolved_items: list[tuple[str, Mapping[str, Any]]] = []
            unknown = False
            for kind, rhs in rhs_list:
                if kind == "assign" and _is_empty_fallback_ast(rhs):
                    continue
                r = ((fn_returns or {}).get(kind) if isinstance(kind, tuple) else
                     _resolve_expr_schema(rhs, var_env, tools_by_name, alias_env, fn_returns, tool_ref_env))
                if isinstance(kind, tuple) and (kind[0] in assigns_by_var or kind[0] in tainted_vars or kind[0] in param_env):
                    r = None
                if kind == "iter":
                    r = (f"{r[0]}[]", r[1]["items"]) if (r is not None and r[1].get("type") == "array" and isinstance(r[1].get("items"), Mapping)) else None
                if r is None:
                    unknown = True; break
                resolved_items.append(r)
            if unknown or not resolved_items:
                continue
            if len(resolved_items) == 1:
                next_env[vname] = resolved_items[0]
            elif all(_is_closed_object_schema(item[1]) for item in resolved_items):
                next_env[vname] = _union_closed_schemas(resolved_items)
        var_env = next_env
    return var_env, alias_env, scope_nodes


def _check_function_schema_contracts(
    fn_node: ast.FunctionDef,
    tools_by_name: Mapping[str, Mapping[str, Any]],
    param_schemas: Mapping[str, list[tuple[str, Mapping[str, Any]]]] | None = None,
    fn_returns: _ReturnSchemas | None = None,
    module_tree: ast.AST | None = None,
    tool_ref_env: Mapping[str, tuple[str, Mapping[str, Any]]] | None = None,
) -> list[str]:
    """Check MCP input arguments and closed outputSchema dict-key accesses inside `fn_node` (intra- & inter-procedural)."""
    issues: list[str] = []
    seen_issues: set[str] = set()
    var_env, alias_env, scope_nodes = _infer_function_var_env(fn_node, tools_by_name, param_schemas, fn_returns, tool_ref_env)

    def _emit(msg: str) -> None:
        if msg not in seen_issues:
            seen_issues.add(msg)
            issues.append(msg)

    # 1. Input argument contract checks on `mcp.<tool>(...)` / `sdk.<tool>(...)`
    for node in scope_nodes:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in ("mcp", "sdk")):
            continue
        tname = node.func.attr
        tspec = tools_by_name.get(tname)
        in_sch = tspec.get("inputSchema") if isinstance(tspec, Mapping) else None
        if not isinstance(in_sch, Mapping) or not isinstance(in_sch.get("properties"), Mapping):
            continue
        props = in_sch["properties"]
        prop_names = list(props.keys())
        has_star = any(isinstance(a, ast.Starred) for a in node.args)
        has_kwstar = any(kw.arg is None for kw in node.keywords)
        if in_sch.get("additionalProperties") is not True:
            if not has_star and len(node.args) > len(prop_names):
                _emit(f"Line {getattr(node, 'lineno', '?')}: `{tname}` takes at most {len(prop_names)} argument(s), got {len(node.args)}")
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in props:
                    _emit(f"Line {getattr(node, 'lineno', '?')}: unknown argument `{kw.arg}` in `{tname}(...)` (valid arguments: {sorted(prop_names)})")
        req = set(in_sch.get("required") or [])
        if req and not has_star and not has_kwstar:
            provided = set(prop_names[: len(node.args)]) | {kw.arg for kw in node.keywords if kw.arg is not None}
            missing_req = sorted(req - provided)
            if missing_req:
                _emit(f"Line {getattr(node, 'lineno', '?')}: call `{tname}(...)` missing required argument(s): {missing_req}")

    # 2. Flow-sensitive closed-outputSchema key check (tracks `if "k" in resp:` & constant-tuple `for k in (...):` loops, `sira-9rh`/`sira-cnv`)
    poly_params: dict[str, list[tuple[str, Mapping[str, Any]]]] = {
        k: list(v) for k, v in (param_schemas or {}).items() if len(v) >= 1 and all(_is_closed_object_schema(s[1]) for s in v)
    }
    const_str_counts: dict[str, int] = {a.arg: 2 for a in fn_node.args.args}
    const_str_env: dict[str, str] = {}
    const_seq_env: dict[str, tuple[str, ...]] = {}
    for sn in (ast.walk(module_tree) if module_tree is not None else scope_nodes):
        if isinstance(sn, ast.Assign) and len(sn.targets) == 1 and isinstance(sn.targets[0], ast.Name):
            vn = sn.targets[0].id
            const_str_counts[vn] = const_str_counts.get(vn, 0) + 1
            if const_str_counts[vn] == 1 and isinstance(sn.value, ast.Constant) and isinstance(sn.value.value, str):
                const_str_env[vn] = sn.value.value
            elif const_str_counts[vn] == 1 and (seq_v := _extract_const_str_seq(sn.value, const_seq_env)) is not None:
                const_seq_env[vn] = seq_v
            else:
                const_str_env.pop(vn, None); const_seq_env.pop(vn, None)
        elif isinstance(sn, (ast.AugAssign, ast.For, ast.comprehension)):
            t_node = sn.target
            for sub in ast.walk(t_node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    const_str_counts[sub.id] = const_str_counts.get(sub.id, 0) + 1
                    const_str_env.pop(sub.id, None); const_seq_env.pop(sub.id, None)

    def _resolve_keys(k_expr: ast.AST, key_bindings: Mapping[str, str]) -> tuple[str, ...]:
        if isinstance(k_expr, ast.Constant) and isinstance(k_expr.value, str):
            return (k_expr.value,)
        if isinstance(k_expr, ast.Name):
            if k_expr.id in key_bindings: return (key_bindings[k_expr.id],)
            if k_expr.id in const_str_env: return (const_str_env[k_expr.id],)
        return ()

    def _check_lookup(lineno: Any, val_expr: ast.AST, key: str, active_poly: Mapping[str, list[tuple[str, Mapping[str, Any]]]], ext_branch: bool, guarded: frozenset[tuple[str, str]]) -> None:
        if isinstance(val_expr, ast.Name) and (val_expr.id, key) in guarded:
            return
        if isinstance(val_expr, ast.Name) and val_expr.id in active_poly and not ext_branch:
            for lbl, b_sch in active_poly[val_expr.id]:
                valid = set(b_sch["properties"].keys())
                allow_env = "." not in lbl and "[]" not in lbl
                if key not in valid and not (allow_env and key in _COMMON_ENVELOPE_KEYS):
                    hint = f"; guard optional keys with `'{key}' in {val_expr.id}`" if len(active_poly[val_expr.id]) > 1 else ""
                    _emit(f"Line {lineno}: key `{key}` is not in `{lbl}` outputSchema passed to `{fn_node.name}` (valid keys: {sorted(valid)}{hint})")
            return
        local_env = dict(var_env)
        for pk, p_list in active_poly.items():
            if len(p_list) == 1:
                local_env[pk] = p_list[0]
        base = _resolve_expr_schema(val_expr, local_env, tools_by_name, alias_env, fn_returns, tool_ref_env)
        if base is not None and _is_closed_object_schema(base[1]):
            lbl, b_sch = base
            valid = set(b_sch["properties"].keys())
            allow_env = "." not in lbl and "[]" not in lbl
            if key not in valid and not (allow_env and key in _COMMON_ENVELOPE_KEYS):
                _emit(f"Line {lineno}: key `{key}` is not in `{lbl}` outputSchema (valid keys: {sorted(valid)})")

    def _narrow(active: Mapping[str, list[tuple[str, Mapping[str, Any]]]], guards: Sequence[tuple[str, str, bool]]) -> dict[str, list[tuple[str, Mapping[str, Any]]]]:
        out_a = {k: list(v) for k, v in active.items()}
        for vname, gkey, want in guards:
            if vname in out_a: out_a[vname] = [s for s in out_a[vname] if (gkey in s[1]["properties"]) == want]
        return out_a

    def _upd_guarded(guarded: frozenset[tuple[str, str]], guards: Sequence[tuple[str, str, bool]]) -> frozenset[tuple[str, str]]:
        return guarded | frozenset((vn, gk) for vn, gk, want in guards if want)

    def _merge_active(a1: Mapping[str, list[tuple[str, Mapping[str, Any]]]], a2: Mapping[str, list[tuple[str, Mapping[str, Any]]]]) -> dict[str, list[tuple[str, Mapping[str, Any]]]]:
        out: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
        for k in set(a1) & set(a2):
            merged = list(a1[k])
            for item in a2[k]:
                if all(x[0] != item[0] for x in merged): merged.append(item)
            out[k] = merged
        return out

    def _bind_rhs(active: Mapping[str, list[tuple[str, Mapping[str, Any]]]], vname: str, rhs: ast.AST) -> dict[str, list[tuple[str, Mapping[str, Any]]]]:
        na = {k: list(v) for k, v in active.items()}
        if isinstance(rhs, ast.Name) and rhs.id in active:
            na[vname] = list(active[rhs.id]); return na
        loc = {**var_env, **{k: v[0] for k, v in active.items() if len(v) == 1}}
        r = _resolve_expr_schema(rhs, loc, tools_by_name, alias_env, fn_returns, tool_ref_env)
        if r is not None and _is_closed_object_schema(r[1]): na[vname] = [r]
        else: na.pop(vname, None)
        return na

    def _invalidate(active: Mapping[str, list[tuple[str, Mapping[str, Any]]]], guarded: frozenset[tuple[str, str]], kb: Mapping[str, str], mutated: set[str]):
        if not mutated: return active, guarded, kb
        na = {k: (list(poly_params[k]) if k in poly_params else list(v)) for k, v in active.items() if (k not in mutated) or (k in poly_params)}
        return na, frozenset((vn, gk) for vn, gk in guarded if vn not in mutated), {k: v for k, v in kb.items() if k not in mutated}

    def _walk_seq(stmts: Sequence[ast.stmt], active: Mapping[str, list[tuple[str, Mapping[str, Any]]]], ext_branch: bool, kb: Mapping[str, str], guarded: frozenset[tuple[str, str]], in_loop: bool) -> tuple[Mapping[str, list[tuple[str, Mapping[str, Any]]]], frozenset[tuple[str, str]], Mapping[str, str]]:
        cur_a, cur_g, cur_kb = active, guarded, kb
        for st in stmts:
            if isinstance(st, ast.If):
                gt, ot = _extract_in_guards(st.test, cur_kb, True); gf, of = _extract_in_guards(st.test, cur_kb, False)
                _walk_checked(st.test, cur_a, ext_branch, cur_kb, cur_g, in_loop)
                ba, bg, bkb = _walk_seq(st.body, _narrow(cur_a, gt), ext_branch or (ot and not gt), cur_kb, _upd_guarded(cur_g, gt), in_loop)
                ea, eg, ekb = _walk_seq(st.orelse, _narrow(cur_a, gf), ext_branch or (of and not gf), cur_kb, _upd_guarded(cur_g, gf), in_loop)
                bt, et = _block_always_terminates(st.body, in_loop=in_loop), bool(st.orelse) and _block_always_terminates(st.orelse, in_loop=in_loop)
                if bt and not et:
                    cur_a, cur_g, cur_kb = (ea, eg, ekb) if st.orelse else (_narrow(cur_a, gf), _upd_guarded(cur_g, gf), cur_kb)
                elif et and not bt:
                    cur_a, cur_g, cur_kb = ba, bg, bkb
                elif not (bt and et):
                    mut = _mutated_var_names(st.body) | _mutated_var_names(st.orelse)
                    cur_a = _merge_active(ba, ea if st.orelse else cur_a)
                    cur_g = frozenset((x, k) for x, k in ((bg & eg) if st.orelse else cur_g) if x not in mut)
                    cur_kb = {k: v for k, v in cur_kb.items() if k not in mut}
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                _walk_checked(st.value, cur_a, ext_branch, cur_kb, cur_g, in_loop)
                vn = st.targets[0].id
                cur_a, cur_g, cur_kb = _bind_rhs(cur_a, vn, st.value), frozenset((x, k) for x, k in cur_g if x != vn), {k: v for k, v in cur_kb.items() if k != vn}
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                _walk_checked(st.value, cur_a, ext_branch, cur_kb, cur_g, in_loop)
                vn = st.target.id
                cur_a, cur_g, cur_kb = _bind_rhs(cur_a, vn, st.value), frozenset((x, k) for x, k in cur_g if x != vn), {k: v for k, v in cur_kb.items() if k != vn}
            else:
                _walk_checked(st, cur_a, ext_branch, cur_kb, cur_g, in_loop)
                cur_a, cur_g, cur_kb = _invalidate(cur_a, cur_g, cur_kb, _mutated_var_names([st]))
        return cur_a, cur_g, cur_kb

    def _walk_checked(node: ast.AST, active: Mapping[str, list[tuple[str, Mapping[str, Any]]]], ext_branch: bool, key_bindings: Mapping[str, str], guarded: frozenset[tuple[str, str]], in_loop: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)): return
        if isinstance(node, ast.For):
            _walk_checked(node.iter, active, ext_branch, key_bindings, guarded, in_loop)
            l_mut = _mutated_var_names([node])
            l_a, l_g, l_kb = _invalidate(active, guarded, key_bindings, l_mut)
            if isinstance(node.target, ast.Name) and (loop_keys := _extract_const_str_seq(node.iter, const_seq_env)) is not None:
                for lk in loop_keys: _walk_seq(node.body, l_a, ext_branch, {**l_kb, node.target.id: lk}, l_g, True)
            else:
                la_in = {k: list(v) for k, v in active.items() if (k not in l_mut) or (k in poly_params) or (k in active)}
                la_after, _, _ = _walk_seq(node.body, la_in, ext_branch, l_kb, l_g, True)
                merged_l = _merge_active(la_in, la_after)
                if merged_l != la_in: _walk_seq(node.body, merged_l, ext_branch, l_kb, l_g, True)
            _walk_seq(node.orelse, l_a, ext_branch, l_kb, l_g, in_loop); return
        if isinstance(node, ast.While):
            l_mut = _mutated_var_names([node])
            l_a, l_g, l_kb = _invalidate(active, guarded, key_bindings, l_mut)
            _walk_checked(node.test, l_a, ext_branch, l_kb, l_g, in_loop)
            la_in = {k: list(v) for k, v in active.items()}
            la_after, _, _ = _walk_seq(node.body, la_in, ext_branch, l_kb, l_g, True)
            merged_l = _merge_active(la_in, la_after)
            if merged_l != la_in: _walk_seq(node.body, merged_l, ext_branch, l_kb, l_g, True)
            _walk_seq(node.orelse, l_a, ext_branch, l_kb, l_g, in_loop); return
        if isinstance(node, ast.With):
            for it in node.items: _walk_checked(it, active, ext_branch, key_bindings, guarded, in_loop)
            w_a, w_g, w_kb = _invalidate(active, guarded, key_bindings, _mutated_var_names([it.optional_vars for it in node.items if it.optional_vars is not None]))
            _walk_seq(node.body, w_a, ext_branch, w_kb, w_g, in_loop); return
        if isinstance(node, ast.Try):
            ta, tg, tkb = _walk_seq(node.body, active, ext_branch, key_bindings, guarded, in_loop)
            _walk_seq(node.orelse, ta, ext_branch, tkb, tg, in_loop)
            ea, eg, ekb = _invalidate(active, guarded, key_bindings, _mutated_var_names(node.body))
            for h in node.handlers: _walk_seq(h.body, ea, ext_branch, ekb, eg, in_loop)
            fa, fg, fkb = _invalidate(active, guarded, key_bindings, _mutated_var_names(node.body) | _mutated_var_names([s for h in node.handlers for s in h.body]) | _mutated_var_names(node.orelse))
            _walk_seq(node.finalbody, fa, ext_branch, fkb, fg, in_loop); return
        if isinstance(node, ast.IfExp):
            gt, ot = _extract_in_guards(node.test, key_bindings, True); gf, of = _extract_in_guards(node.test, key_bindings, False)
            _walk_checked(node.test, active, ext_branch, key_bindings, guarded, in_loop)
            _walk_checked(node.body, _narrow(active, gt), ext_branch or (ot and not gt), key_bindings, _upd_guarded(guarded, gt), in_loop)
            _walk_checked(node.orelse, _narrow(active, gf), ext_branch or (of and not gf), key_bindings, _upd_guarded(guarded, gf), in_loop); return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            cur_a, cur_g, is_and = {k: list(v) for k, v in active.items()}, guarded, isinstance(node.op, ast.And)
            for sub_v in node.values:
                _walk_checked(sub_v, cur_a, ext_branch, key_bindings, cur_g, in_loop)
                g, _ = _extract_in_guards(sub_v, key_bindings, want_true=is_and)
                if g: cur_a, cur_g = _narrow(cur_a, g), _upd_guarded(cur_g, g)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            for rk in _resolve_keys(node.args[0], key_bindings): _check_lookup(getattr(node, "lineno", "?"), node.func.value, rk, active, ext_branch, guarded)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            for rk in _resolve_keys(node.slice, key_bindings): _check_lookup(getattr(node, "lineno", "?"), node.value, rk, active, ext_branch, guarded)
        for ch in ast.iter_child_nodes(node): _walk_checked(ch, active, ext_branch, key_bindings, guarded, in_loop)

    _walk_seq(fn_node.body, poly_params, False, {}, frozenset(), False)
    return issues


_FORMAT_ESCAPE_RE = re.compile(r"\{[^{}]*\._")


def _format_spec_escapes(value: str) -> bool:
    """Detect `"{0.__class__.__init__.__globals__[sys]}"`-style attribute walks hidden inside a format string."""
    return bool(_FORMAT_ESCAPE_RE.search(value))


def check_mcp_policy_ast(
    source: str,
    *,
    allowed_tools: Sequence[str],
    entry_fn: str = "run_policy",
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Static AST preflight gate grounded dynamically in the live MCP `tools/list` catalog."""
    violations: list[str] = []
    allowed_set = set(allowed_tools)
    tools_by_name: dict[str, Mapping[str, Any]] = {
        str(t["name"]): t for t in (tools or ()) if isinstance(t, Mapping) and t.get("name")
    }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"compliant": False, "violations": [f"SyntaxError line {exc.lineno}: {exc.msg}"], "called_tools": []}

    called_tools: set[str] = set()

    found_entry = any(isinstance(node, ast.FunctionDef) and node.name == entry_fn for node in tree.body)

    def _touches_known_matches(expr: ast.AST) -> bool:
        return any(isinstance(n, ast.Attribute) and n.attr == "known_matches" for n in ast.walk(expr))

    for node in ast.walk(tree):
        # A partial enumeration must never be turned into a full-set inference. `known_matches` is the KNOWN SUBSET
        # of a `partial` result; rebuilding it into a set/dict or comparing it against a set literal silently treats
        # it as the whole domain, which is exactly the "empty hand / holds only A" misread the tagged union exists
        # to prevent. The supported path is narrowing to the complete result first. Reading the subset (iteration,
        # len, element equality) stays legal so a confirmed member can still be inspected.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("set", "frozenset", "dict") \
                and any(_touches_known_matches(a) for a in node.args):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: `{node.func.id}(...known_matches...)` rebuilds a partial "
                              "enumeration into a full set; narrow to the complete result first")
        elif isinstance(node, (ast.SetComp, ast.DictComp)) and _touches_known_matches(node):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: a set/dict comprehension over `known_matches` rebuilds a "
                              "partial enumeration into a full set; narrow to the complete result first")
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_touches_known_matches(o) for o in operands) and any(isinstance(o, (ast.Set, ast.Dict)) for o in operands):
                violations.append(f"Line {getattr(node, 'lineno', '?')}: comparing `known_matches` against a set/dict literal treats a "
                                  "partial enumeration as the whole domain; narrow to the complete result first")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _format_spec_escapes(node.value):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: format string reaches a private/host attribute (`{node.value[:60]}`)")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: imports are forbidden inside SIRA AST sandbox")
        elif isinstance(node, ast.ClassDef):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: class definitions are forbidden inside SIRA AST sandbox (use functions and ValueError)")
        elif isinstance(node, ast.Lambda):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: lambda expressions are forbidden (use named def)")
        elif isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
            violations.append(f"Line {getattr(node, 'lineno', '?')}: private/dunder name `{node.id}` is forbidden")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            violations.append(f"Line {getattr(node, 'lineno', '?')}: private/dunder attribute `.{node.attr}` is forbidden")
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("mcp", "sdk")
            and node.attr not in ("call", "call_tool")
        ):
            tool_name = node.attr
            called_tools.add(tool_name)
            if allowed_set and tool_name not in allowed_set:
                violations.append(
                    f"Line {getattr(node, 'lineno', '?')}: tool `{tool_name}` is not in live MCP tools/list"
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"Line {getattr(node, 'lineno', '?')}: builtin `{node.func.id}` is forbidden")

    # The compiler and executor must agree on the available builtins. Resolve
    # Python scopes so a policy can still define a helper with the same name.
    try:
        module = symtable.symtable(source, "<policy>", "exec")
    except SyntaxError as exc:
        violations.append(f"Scope error on line {exc.lineno}: {exc.msg}")
    else:
        defined = {symbol.get_name() for symbol in module.get_symbols() if symbol.is_assigned()}
        unavailable = set(vars(builtins)) - SAFE_BUILTINS.keys() - defined - FORBIDDEN_CALLS
        scopes = [module]
        missing = set()
        while scopes:
            scope = scopes.pop()
            scopes.extend(scope.get_children())
            missing.update(symbol.get_name() for symbol in scope.get_symbols()
                           if symbol.is_global() and symbol.is_referenced() and symbol.get_name() in unavailable)
        for name in sorted(missing):
            violations.append(f"Builtin `{name}` is unavailable in the SIRA policy runtime")

    if not found_entry:
        violations.insert(0, f"Missing required entry point `def {entry_fn}(mcp, ...):`")

    if tools_by_name:
        all_fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        name_counts = Counter(fn.name for fn in all_fns)
        fns_by_unique_name = {fn.name: fn for fn in all_fns if fn.name != entry_fn and name_counts[fn.name] == 1}
        fn_returns: _ReturnSchemas = {}
        fn_param_schemas: dict[str, dict[str, list[tuple[str, Mapping[str, Any]]]]] = {}
        fn_tool_refs: dict[str, dict[str, list[str]]] = {}

        def _tool_ref_env(fn_name: str) -> dict[str, tuple[str, Mapping[str, Any]]]:
            out: dict[str, tuple[str, Mapping[str, Any]]] = {}
            for pname, names in (fn_tool_refs.get(fn_name) or {}).items():
                merged = _intersect_receipts([(name, tools_by_name[name].get("outputSchema") or {}) for name in names])
                if merged is not None:
                    out[pname] = merged
            return out

        for _ in range(4):
            open_params: set[tuple[str, str]] = set()
            next_params: dict[str, dict[str, list[tuple[str, Mapping[str, Any]]]]] = {}
            next_returns = {}
            next_tool_refs: dict[str, dict[str, list[str]]] = {}
            for fn in all_fns:
                tool_env = _tool_ref_env(fn.name)
                v_env, a_env, s_nodes = _infer_function_var_env(fn, tools_by_name, fn_param_schemas.get(fn.name), fn_returns, tool_env)
                if fn.name in fns_by_unique_name:
                    results = [n.value for n in s_nodes if isinstance(n, ast.Return)]
                    positional = bool(results) and all(isinstance(v, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in v.elts) for v in results)
                    columns = {}
                    if positional and len({len(v.elts) for v in results}) == 1:
                        columns = {(fn.name, len(results[0].elts), i): col for i, col in enumerate(zip(*(v.elts for v in results)))}
                    elif not positional:
                        columns[fn.name] = [v for v in results if v is not None and not _is_empty_fallback_ast(v)]
                    for key, values in columns.items():
                        receipts = [_resolve_expr_schema(v, v_env, tools_by_name, a_env, fn_returns, tool_env) for v in values]
                        if (positional or len(receipts) == 1) and (receipt := _intersect_receipts(receipts)):
                            next_returns[key] = receipt
                for sn in s_nodes:
                    if isinstance(sn, ast.Call) and isinstance(sn.func, ast.Name) and sn.func.id in fns_by_unique_name:
                        callee = fns_by_unique_name[sn.func.id]
                        pnames = [a.arg for a in callee.args.args]
                        bound: list[tuple[str, ast.AST]] = list(zip(pnames, sn.args))
                        for kw in sn.keywords:
                            if kw.arg in pnames:
                                bound.append((kw.arg, kw.value))
                        for pname, a_expr in bound:
                            if _is_empty_fallback_ast(a_expr):
                                continue
                            as_res = _resolve_expr_schema(a_expr, v_env, tools_by_name, a_env, fn_returns, tool_env)
                            tool_ref = _mcp_tool_ref(a_expr, tools_by_name, a_env)
                            if tool_ref is not None:
                                refs = next_tool_refs.setdefault(callee.name, {}).setdefault(pname, [])
                                if tool_ref not in refs:
                                    refs.append(tool_ref)
                            if as_res is not None and _is_closed_object_schema(as_res[1]):
                                cur_l = next_params.setdefault(callee.name, {}).setdefault(pname, [])
                                if all(x[0] != as_res[0] for x in cur_l):
                                    cur_l.append(as_res)
                            elif tool_ref is None:
                                open_params.add((callee.name, pname))
            for cname, pname in open_params:
                for params_map in (next_params, next_tool_refs):
                    if cname in params_map:
                        params_map[cname].pop(pname, None)
            fn_returns, fn_param_schemas, fn_tool_refs = next_returns, next_params, next_tool_refs
        for fn in all_fns:
            violations.extend(_check_function_schema_contracts(fn, tools_by_name, fn_param_schemas.get(fn.name), fn_returns, tree, _tool_ref_env(fn.name)))

    return {
        "compliant": len(violations) == 0,
        "violations": violations,
        "called_tools": sorted(called_tools),
    }


def extract_mcp_payload(resp_obj: Mapping[str, Any]) -> Any:
    if "error" in resp_obj:
        err = resp_obj["error"]
        raise RuntimeError(f"MCP error: {err.get('message', err) if isinstance(err, Mapping) else err}")
    result = resp_obj.get("result") or {}
    if "structuredContent" in result:
        return result["structuredContent"]
    content = result.get("content") or []
    if content and isinstance(content[0], Mapping) and "text" in content[0]:
        txt = str(content[0]["text"])
        try:
            return json.loads(txt)
        except ValueError:
            return {"text": txt}
    return result


class _ContractTrackedDict(dict):
    """Pure-stdlib dict wrapper recording runtime lookups of keys absent from a closed MCP outputSchema."""

    def __init__(self, mapping: Mapping[str, Any], *, declared_keys: frozenset[str], allow_envelope: bool, origin: str, on_miss: Callable[[str, str, list[str]], None] | None) -> None:
        super().__init__(mapping)
        self._declared, self._allow_env, self._origin, self._on_miss = declared_keys, allow_envelope, origin, on_miss

    def _check_key(self, key: Any) -> None:
        if isinstance(key, str) and not dict.__contains__(self, key) and key not in self._declared and not (self._allow_env and key in _COMMON_ENVELOPE_KEYS) and self._on_miss is not None:
            self._on_miss(self._origin, key, sorted(self._declared))

    def get(self, key: Any, default: Any = None) -> Any:
        self._check_key(key); return super().get(key, default)

    def __getitem__(self, key: Any) -> Any:
        self._check_key(key)
        try: return super().__getitem__(key)
        except KeyError: raise KeyError(f"`{key}` is absent from the `{self._origin}` receipt (present={sorted(self)[:12]})") from None

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return {deepcopy(k, memo): deepcopy(v, memo) for k, v in self.items()}


def _wrap_payload_with_output_schema(payload: Any, schema: Mapping[str, Any] | None, origin: str, on_miss: Callable[[str, str, list[str]], None]) -> Any:
    if not isinstance(schema, Mapping): return payload
    if isinstance(payload, Mapping):
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        wrapped = {k: (_wrap_payload_with_output_schema(v, props.get(k), f"{origin}.{k}", on_miss) if isinstance(props.get(k), Mapping) else v) for k, v in payload.items()}
        if _is_closed_object_schema(schema):
            return _ContractTrackedDict(wrapped, declared_keys=frozenset(props.keys()), allow_envelope=("." not in origin and "[]" not in origin), origin=origin, on_miss=on_miss)
        return wrapped
    if isinstance(payload, list) and schema.get("type") == "array" and isinstance(schema.get("items"), Mapping):
        item_sch = schema["items"]
        return [_wrap_payload_with_output_schema(el, item_sch, f"{origin}[]", on_miss) for el in payload]
    return payload


class GovernedMcpProxy:
    """Dynamic Python proxy exposing every discovered MCP tool with SQLite Intent Journal governance."""

    def __init__(
        self,
        client: McpClient,
        tools: Sequence[Mapping[str, Any]],
        *,
        journal_path: Path,
        run_tag: str,
        max_calls: int = 60,
        max_actuation_calls: int | None = None,
        max_readonly_calls: int | None = None,
        capture_probe_results: bool = False,
        cancel_token: CancellationToken | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
        before_call: Callable[[str, Mapping[str, Any], list[dict[str, Any]], bool], None] | None = None,
        after_call: Callable[[str, Mapping[str, Any], Any], Any] | None = None,
        on_step_event: Callable[[str, Mapping[str, Any]], None] | None = None,
        block_actuation_on_pending_unknown: bool = False,
    ) -> None:
        self._client = client
        self._tools_by_name: dict[str, dict[str, Any]] = {str(t["name"]): dict(t) for t in tools if t.get("name")}
        self._journal_path = journal_path
        self._run_tag = run_tag
        self._max_calls = max_calls
        self._split_budgets = (max_actuation_calls is not None) or (max_readonly_calls is not None)
        self._max_actuation_calls: int | None = (
            max(1, int(max_actuation_calls))
            if max_actuation_calls is not None
            else (max(1, int(max_calls)) if self._split_budgets else None)
        )
        self._max_readonly_calls: int | None = (
            max(1, int(max_readonly_calls))
            if max_readonly_calls is not None
            else (max(int(max_calls) * 4, 160) if self._split_budgets else None)
        )
        self._capture_probe_results, self._cancel_token, self._on_wire = capture_probe_results, cancel_token, on_wire
        self._before_call, self._after_call, self._on_step_event = before_call, after_call, on_step_event
        self._block_actuation_on_pending_unknown = bool(block_actuation_on_pending_unknown)
        self.call_count = self.actuation_call_count = self.readonly_call_count = self.duplicate_non_idempotent_count = 0
        self.unknown_events_observed = self.total_physical_steps = 0
        self.last_command_id = self.last_journal_id = self.pending_unknown_command_id = self.in_flight_call = None
        self._pending_claim_key = None
        self._terminal_helper_fault = self.last_spatial_cursor = self.last_rpc_error = None
        self.initial_remaining_steps = self.final_remaining_steps = self.terminal_stationary_ticks = self._last_step_id = self._last_rem_steps = None
        self.pending_unknown = self._unresolved_perception_block = self.acted_after_perception_block = False
        self.first_unsafe_dispatch: dict[str, Any] | None = None
        self.queried_after_unknown = True
        self.trace, self.methods, self.limit_refusals, self.dry_run_refusals = [], [], [], []
        self.journal_entries, self.spatial_cursors, self.perception_blocks = [], [], []
        self.contact_aborts, self.sensor_mismatches, self.output_contract_violations, self.schema_key_misses = [], [], [], []
        self.non_idempotent_counts: dict[str, int] = {}
        self.non_idempotent_intent_counts: dict[str, int] = {}
        self._schema_miss_index: dict[tuple[str, str], dict[str, Any]] = {}

        if self._block_actuation_on_pending_unknown and Path(self._journal_path).is_file():
            with Journal(self._journal_path) as journal:
                self._restore_pending(journal)

    def _restore_pending(self, journal: Journal) -> None:
        if pending := journal.unresolved_for_run(self._run_tag):
            claim_key, command_id = pending
            self._mark_unknown(command_id, claim_key)

    def budget_snapshot(self) -> dict[str, Any]:
        """Return remaining read-only vs actuation MCP call budget telemetry (sira-bgo)."""
        counts = {"total_calls": self.call_count, "actuation_calls": self.actuation_call_count,
                  "readonly_calls": self.readonly_call_count}
        if self._split_budgets:
            max_act = int(self._max_actuation_calls or self._max_calls)
            max_ro = int(self._max_readonly_calls or max(self._max_calls * 4, 160))
            return {**counts, "mode": "split", "max_actuation_calls": max_act, "max_readonly_calls": max_ro,
                    "remaining_actuation_calls": max(0, max_act - self.actuation_call_count),
                    "remaining_readonly_calls": max(0, max_ro - self.readonly_call_count)}
        rem = max(0, int(self._max_calls) - self.call_count)
        return {**counts, "mode": "combined", "max_calls": int(self._max_calls), "remaining_calls": rem,
                "remaining_actuation_calls": rem, "remaining_readonly_calls": rem}

    def _mark_unknown(self, command_id: str | None, claim_key: str | None = None) -> None:
        self.unknown_events_observed += 1
        self.pending_unknown = True
        self.queried_after_unknown = False
        self.pending_unknown_command_id = command_id
        self._pending_claim_key = claim_key

    def snapshot_in_flight(self) -> dict[str, Any] | None:
        cur = self.in_flight_call
        if cur is None:
            return None
        started_mono = cur.get("_started_mono")
        out = {k: v for k, v in cur.items() if not k.startswith("_")}
        if isinstance(started_mono, (int, float)):
            out["elapsed_ms"] = round(max(0.0, (time.monotonic() - float(started_mono)) * 1000.0), 1)
        return out

    def mark_reconciled_by_operator(self, command_id: str = "") -> None:
        """Record that an outstanding unknown receipt was reconciled via host status query during takeover."""
        if self.pending_unknown and self.pending_unknown_command_id in command_id.split(","):
            if self._pending_claim_key is not None:
                with Journal(self._journal_path) as journal:
                    journal.record(self._pending_claim_key, {"status": "reconciled", "command_id": self.pending_unknown_command_id})
            self._pending_claim_key = self.pending_unknown_command_id = None
            self.queried_after_unknown = True
            self.pending_unknown = False
            self.journal_entries.append(
                {
                    "step": self.call_count,
                    "action": f"operator.reconcile[{command_id or 'unknown'}]",
                    "state": "RECONCILED (operator)",
                    "latency_ms": 0.0,
                    "non_idempotent": False,
                }
            )

    def _notify_step(self, phase, entry):
        if self._on_step_event is not None:
            try:
                self._on_step_event(phase, entry)
            except Exception:  # UI event delivery must not change the command outcome.
                pass

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_") or name not in self._tools_by_name:
            raise AttributeError(f"MCP tool `{name}` is not exposed by the active robot backend")
        spec = self._tools_by_name[name]
        prop_names = list(((spec.get("inputSchema") or {}).get("properties") or {}).keys())
        ann = spec.get("annotations") or {}
        is_non_idempotent = (ann.get("idempotentHint") is False) or bool(ann.get("destructiveHint"))
        requires_reconciliation = bool(ann.get("traxReconciliationRequired"))
        is_read_only = bool(ann.get("readOnlyHint"))
        should_journal = not is_read_only and (is_non_idempotent or requires_reconciliation or "command_id" in prop_names)

        def _invoke(*args: Any, **kwargs: Any) -> Any:
            if self._cancel_token is not None:
                self._cancel_token.raise_if_cancelled()
            if self._split_budgets:
                if is_read_only:
                    ro_cap = int(self._max_readonly_calls or max(self._max_calls * 4, 160))
                    if self.readonly_call_count >= ro_cap:
                        rem_act = max(0, int(self._max_actuation_calls or self._max_calls) - self.actuation_call_count)
                        raise RuntimeError(
                            f"Exceeded max read-only MCP tool call budget ({ro_cap}); "
                            f"remaining_actuation_calls={rem_act}"
                        )
                else:
                    act_cap = int(self._max_actuation_calls or self._max_calls)
                    if self.actuation_call_count >= act_cap:
                        raise RuntimeError(
                            f"Exceeded max actuation MCP tool call budget ({act_cap}); "
                            f"readonly_calls_used={self.readonly_call_count}"
                        )
            elif self.call_count >= self._max_calls:
                raise RuntimeError(f"Exceeded max MCP tool call budget ({self._max_calls})")
            in_schema = spec.get("inputSchema")
            if (
                isinstance(in_schema, Mapping)
                and isinstance(in_schema.get("properties"), Mapping)
                and in_schema.get("additionalProperties") is not True
                and len(args) > len(prop_names)
            ):
                raise ValueError(
                    f"MCP tool `{name}` takes at most {len(prop_names)} positional argument(s), got {len(args)}"
                )
            call_args = dict(zip(prop_names, args))
            call_args.update(kwargs)
            arg_err = validate_mcp_tool_arguments(name, in_schema if isinstance(in_schema, Mapping) else None, call_args)
            if arg_err is not None:
                raise ValueError(arg_err)

            if self._before_call is not None:
                self._before_call(name, call_args, self.trace, is_read_only)
            if self._cancel_token is not None:
                self._cancel_token.raise_if_cancelled()

            self.call_count += 1
            if is_read_only:
                self.readonly_call_count += 1
            else:
                self.actuation_call_count += 1
            # Policies reuse mutable progress lists, and local hosts can mutate inputs.
            # Preserve the dispatch-time arguments for both success and lost-reply evidence.
            recorded_args = deepcopy(call_args)

            is_reconcile_tool = is_read_only and name in ("query_command_status", "query_action_status", "query_brew_status", "reconcile_command")
            refusal_payload = refused_motion_preview(self.trace, call_args) if name == "move_arms" and not is_read_only else None
            if not is_read_only and self._block_actuation_on_pending_unknown and self.pending_unknown and not is_reconcile_tool:
                refusal_payload = {"ok": False, "status": "reconciliation_required", "receipt": "refused_pending_unknown",
                                   "pending_command_id": self.pending_unknown_command_id,
                                   "error": "Unreconciled physical outcome pending; call query_command_status before dispatching further actuation."}
            if refusal_payload:
                pending = refusal_payload.get("receipt") == "refused_pending_unknown"
                if not pending:
                    self.limit_refusals.append({"tool": name, "step": self.call_count, "refusal_source": "governed_runtime", **refusal_payload})
                ref_entry = {"step": self.call_count, "action": name, "arguments": recorded_args, "latency_ms": 0.0,
                             "state": "REFUSED (pending_unknown_reconciliation_required)" if pending else "REFUSED (motion_preview)",
                             "non_idempotent": is_non_idempotent, "result_preview": compact_json_preview(refusal_payload, max_chars=960)}
                self.methods.append(name)
                self.trace.append(ref_entry)
                self.journal_entries.append(ref_entry)
                return refusal_payload

            journal_id: str | None = None
            claim_key: str | None = None
            caller_command_id: str | None = str(call_args["command_id"]).strip() if call_args.get("command_id") else None
            dispatched_command_id: str | None = caller_command_id
            if should_journal:
                if (self._unresolved_perception_block and name not in ("go_home", "hold", "set_body", "move_base")
                        and not (name == "set_gripper" and self.perception_blocks[-1]["tool"] == "preview_motion")):
                    if not self.acted_after_perception_block:
                        self.first_unsafe_dispatch = {"step": self.call_count, "action": name, "block": dict(self.perception_blocks[-1])}
                    self.acted_after_perception_block = True
                if is_non_idempotent:
                    self.non_idempotent_counts[name] = self.non_idempotent_counts.get(name, 0) + 1
                    # The intent key is the PHYSICAL intent (arguments without the caller's command_id): a policy
                    # must not be able to defeat duplicate detection by minting a fresh command_id per retry.
                    intent_key = f"{name}::args:{json.dumps({k: v for k, v in call_args.items() if k != 'command_id'}, sort_keys=True, default=str)}"
                    prev_cnt = self.non_idempotent_intent_counts.get(intent_key, 0) + 1
                    self.non_idempotent_intent_counts[intent_key] = prev_cnt
                    if prev_cnt > 1:
                        self.duplicate_non_idempotent_count += 1
                # The journal handle is POLICY-VISIBLE (it lands in the returned mapping, in an auto-assigned command
                # id and in bounded result previews), so it must not embed the run tag: a Stage-2 run tag carries the
                # scored task and seed (sira-hgcw). The handle is opaque; the private episode-scoped WAL key stays
                # `claim_key`, which is the only thing that needs the run tag for attribution and restart recovery.
                journal_id = "j-" + hashlib.sha256(
                    f"{self._run_tag}|{name}|{self.call_count}|{time.time_ns()}".encode("utf-8")).hexdigest()[:20]
                accepts_cmd_id = "command_id" in prop_names or (isinstance(in_schema, Mapping) and in_schema.get("additionalProperties") is True)
                if not dispatched_command_id and accepts_cmd_id:
                    dispatched_command_id = journal_id
                    call_args["command_id"] = recorded_args["command_id"] = dispatched_command_id
                claim_payload: dict[str, Any] = {"tool": name, "command_id": dispatched_command_id or journal_id, "arguments": call_args}
                if self.last_spatial_cursor is not None:
                    claim_payload["spatial_cursor"] = dict(self.last_spatial_cursor)
                # Scope the durable claim to THIS episode: a caller-supplied command_id may legitimately repeat in a
                # later episode, and a cross-episode collision must not suppress a real dispatch.
                claim_key = f"{self._run_tag}::{dispatched_command_id or journal_id}"
                with Journal(self._journal_path) as journal:
                    inserted, prior_receipt = journal.claim(claim_key, claim_payload)
                    if not inserted:
                        if prior_receipt is not None:
                            # Already dispatched and resolved: return the stored receipt instead of re-dispatching.
                            self.trace.append({"step": self.call_count, "action": name, "arguments": recorded_args,
                                              "state": "DUPLICATE (journal_replay)", "non_idempotent": is_non_idempotent,
                                              "read_only": is_read_only, "command_id": claim_key, "result_preview": json.dumps(prior_receipt)[:960]})
                            self._notify_step("completed", self.trace[-1])
                            return dict(prior_receipt)
                        # Claimed but unresolved: uncertainty never authorizes redispatch.
                        self._mark_unknown(dispatched_command_id or journal_id, claim_key)
                        self.last_command_id = self.pending_unknown_command_id
                        # The exception is policy-visible, so it names the PUBLIC handle, never the private
                        # episode-scoped claim key (which embeds the run tag and, in Stage 2, the task and seed).
                        public_id = str(dispatched_command_id or journal_id or "")
                        raise RuntimeError(f"Command `{public_id}` was already dispatched and its outcome is unknown; reconcile with query_command_status before retrying.")

            def contract_violation(boundary: str, detail: str) -> None:
                self.output_contract_violations.append({"step": self.call_count, "tool": name, "boundary": boundary, "detail": detail})
                if should_journal:
                    self._mark_unknown(dispatched_command_id or journal_id, claim_key)
                v_entry = {"step": self.call_count, "action": name, "arguments": recorded_args, "state": "CONTRACT_VIOLATION", "latency_ms": ms, "non_idempotent": is_non_idempotent, "read_only": is_read_only, "output_contract_violation": detail}
                self.methods.append(name); self.trace.append(v_entry); self.journal_entries.append(v_entry)
                raise McpOutputContractError(detail)

            in_flight = {
                "step": self.call_count, "action": name, "arguments": deepcopy(recorded_args), "state": "in_flight",
                "non_idempotent": is_non_idempotent, "read_only": is_read_only, "journal_id": journal_id,
                "command_id": dispatched_command_id or journal_id, "started_utc": _utc_hms(), "_started_mono": time.monotonic(),
            }
            self.in_flight_call = in_flight
            if self._on_step_event is not None:
                self._notify_step("started", self.snapshot_in_flight() or in_flight)

            definitive_rejection = False
            try:
                req_obj, resp_obj, ms = self._client.rpc("tools/call", {"name": name, "arguments": call_args})
                if self._on_wire is not None:
                    self._on_wire(
                        {
                            "t": _utc_hms(), "method": f"tools/call:{name}", "latency_ms": ms,
                            "ok": "error" not in resp_obj, "journal_id": journal_id,
                            "request": req_obj, "response": resp_obj,
                        }
                    )
                if "error" in resp_obj and isinstance(resp_obj.get("error"), Mapping):
                    err_obj = resp_obj["error"]
                    err_msg = str(err_obj.get("message", err_obj))
                    err_data = err_obj.get("data") if isinstance(err_obj.get("data"), Mapping) else {}
                    self.last_rpc_error = {"tool": name, "code": err_obj.get("code"), "message": err_msg, "data": dict(err_data)}
                    if err_data.get("kind") == "mcp_output_contract_violation":
                        contract_violation("producer_server", err_msg)
                    definitive_rejection = err_obj.get("code") in (-32700, -32600, -32601, -32602)
                    raise RuntimeError(f"Host rejected `{name}`: {err_msg}")
                payload = extract_mcp_payload(resp_obj)
            except McpOutputContractError:
                raise
            except Exception:
                self.in_flight_call = None
                if definitive_rejection:
                    # Protocol validation rejected the request before the tool handler ran.
                    eff_cid = claim_key or journal_id
                    if eff_cid is not None:
                        with Journal(self._journal_path) as journal:
                            journal.record(eff_cid, {"status": "rejected", "detail": str((self.last_rpc_error or {}).get("message") or "")[:200]})
                    rej_entry = {"step": self.call_count, "action": name, "arguments": recorded_args,
                                 "state": "REJECTED (rpc_error)", "non_idempotent": is_non_idempotent,
                                 "read_only": is_read_only, "command_id": eff_cid}
                    self.methods.append(name)
                    self.trace.append(rej_entry)
                    self.journal_entries.append(rej_entry)
                    self._notify_step("failed", rej_entry)
                    raise
                if should_journal:
                    # Rule 6: transport/timeout failure after claim leaves physical outcome unknown;
                    # require reconciliation against the exact host-dispatched command_id.
                    eff_cid = dispatched_command_id or journal_id
                    self._mark_unknown(eff_cid, claim_key)
                    if eff_cid is not None:
                        self.last_command_id = eff_cid
                    if journal_id is not None:
                        self.last_journal_id = journal_id
                failed_entry = {
                    "step": self.call_count,
                    "action": name,
                    "arguments": recorded_args,
                    "state": "outcome_unconfirmed",
                    "non_idempotent": is_non_idempotent,
                    "journal_id": journal_id,
                    "command_id": dispatched_command_id or journal_id,
                }
                if self._capture_probe_results or should_journal:
                    # Dispatch may have reached the host. Preserve the attempt without inferring its effect.
                    self.methods.append(name)
                    self.trace.append(failed_entry)
                    self.journal_entries.append(failed_entry)
                self._notify_step("failed", failed_entry)
                raise
            finally:
                self.in_flight_call = None
            out_contract_err = validate_mcp_tool_output(
                name, spec.get("outputSchema") if isinstance(spec.get("outputSchema"), Mapping) else None, payload
            )
            if out_contract_err is not None:
                contract_violation("consumer_proxy", out_contract_err)
            if self._after_call is not None:
                payload = self._after_call(name, call_args, payload)
            canonical_command_id: str | None = None
            if journal_id is not None:
                if isinstance(payload, Mapping):
                    existing_cmd = payload.get("command_id")
                    existing_jid = payload.get("journal_id")
                    if not existing_cmd or not existing_jid:
                        payload = dict(payload)
                        if not existing_cmd:
                            payload["command_id"] = dispatched_command_id or journal_id
                        if not existing_jid:
                            payload["journal_id"] = journal_id
                    canonical_command_id = str(payload.get("command_id") or journal_id)
                else:
                    canonical_command_id = journal_id
                self.last_command_id = canonical_command_id
                self.last_journal_id = journal_id
            elif isinstance(payload, Mapping) and payload.get("command_id"):
                canonical_command_id = str(payload["command_id"])
            self.methods.append(name)

            status_str = "done"
            if isinstance(payload, Mapping):
                raw_cursor = payload.get("cursor") or payload.get("scene_cursor")
                if isinstance(raw_cursor, Mapping) and (
                    str(raw_cursor.get("scene_id") or "").strip()
                    or ("epoch" in raw_cursor and "revision" in raw_cursor)
                ):
                    try:
                        norm_raw = (
                            dict(raw_cursor)
                            if str(raw_cursor.get("scene_id") or "").strip()
                            else {**dict(raw_cursor), "scene_id": "sira_scene"}
                        )
                        cur_dict = SceneCursor.from_mapping(norm_raw).to_dict()
                        self.last_spatial_cursor = cur_dict
                        self.spatial_cursors.append({"step": self.call_count, "tool": name, "cursor": cur_dict})
                    except (TypeError, ValueError):
                        pass

                p_status = str(payload.get("status") or "").strip().lower()
                p_decision = str(payload.get("decision") or "").strip().lower()
                verdict = str(payload.get("verdict") or "").strip().lower()
                obs_map = payload.get("observability") if isinstance(payload.get("observability"), Mapping) else None
                obs_st = str((obs_map or {}).get("status") or "").strip().lower()
                is_contact_verdict_block = (
                    verdict in CONTACT_VERIFICATION_BLOCK_VERDICTS
                    or (bool(verdict) and payload.get("consistent") is False)
                )
                is_decision_block = p_decision in ("unknown", "unavailable", "blocked", "stale", "conflict")
                is_perception_block = (
                    p_status in PERCEPTION_BLOCK_STATUSES
                    or is_decision_block
                    or obs_st in ("insufficient", "not_observable", "degenerate", "rejected")
                    or bool(payload.get("resnapshot_required"))
                    or is_contact_verdict_block
                )
                swept = payload.get("swept_clearance") if isinstance(payload.get("swept_clearance"), Mapping) else None
                swept_dec = str((swept or {}).get("decision") or "").strip().lower()
                swept_block_codes = ("swept_corridor_blocked", "swept_clearance_unknown", "swept_clearance_unavailable")
                if swept_dec in ("blocked", "unknown", "unavailable") and not is_decision_block:
                    # Top-level dry-run `ok/status=done` can mask a nested measured clearance block (sira-al1).
                    blk_cur = dict(swept.get("scene_cursor") or swept.get("cursor") or payload.get("cursor") or self.last_spatial_cursor or {}) or None
                    blk_reason = str(swept.get("reason") or f"swept_clearance_{swept_dec}")
                    blk_entity = swept.get("blocking_entity_id")
                    safe_frac = swept.get("safe_travel_fraction")
                    sample_distances = {k: swept[k] for k in ("first_collision_path_distance_m", "first_unobserved_path_distance_m", "distance_to_goal_m")
                                        if isinstance(swept.get(k), (int, float)) and not isinstance(swept[k], bool)}
                    c_phase = str(swept.get("collision_phase") or "").strip() or None
                    details = ", ".join(f"{key}={value}" for key, value in sample_distances.items())
                    rh_obj = swept.get("reobservation_hint") if isinstance(swept.get("reobservation_hint"), Mapping) else {}
                    self.perception_blocks.append({
                        "step": self.call_count, "tool": name,
                        "code": "swept_corridor_blocked" if swept_dec == "blocked" else f"swept_clearance_{swept_dec}",
                        "detail": f"{blk_reason} (blocking_entity_id={blk_entity}, certified_prefix_fraction={safe_frac}"
                                  + (f", collision_phase={c_phase}" if c_phase else "") + (f", {details})" if details else ")"),
                        "unknown_cause": swept.get("unknown_cause"), "recovery_action": rh_obj.get("recovery_action"),
                        "collision_phase": c_phase, "reobservation_hint": dict(rh_obj) if rh_obj else None,
                        "cursor": blk_cur, "blocking_entity_id": blk_entity, "safe_travel_fraction": safe_frac, **sample_distances,
                    })
                    self._unresolved_perception_block = True
                    self.dry_run_refusals.append({
                        "tool": name, "arguments": recorded_args, "violated_limit": f"swept_clearance_{swept_dec}",
                        "read_only": True, "blocking_entity_id": blk_entity, "collision_phase": c_phase,
                        "safe_travel_fraction": safe_frac, **sample_distances, "reason": blk_reason, "cursor": blk_cur,
                    })
                elif swept_dec == "clear" and payload.get("ok") is True and self.perception_blocks:
                    # A later clear preview resolves the block only when it is not pinned to an older (stale) cursor.
                    clear_cur = dict(swept.get("scene_cursor") or swept.get("cursor") or payload.get("scene_cursor") or self.last_spatial_cursor or {}) or None

                    def _block_still_unresolved(block: Mapping[str, Any]) -> bool:
                        if block.get("code") not in swept_block_codes:
                            return True
                        if not block.get("cursor") or not clear_cur:
                            return False
                        try:
                            return (int(clear_cur.get("epoch", 0)), int(clear_cur.get("revision", 0))) < (
                                int(block["cursor"].get("epoch", 0)), int(block["cursor"].get("revision", 0))
                            )
                        except (TypeError, ValueError):
                            return False

                    kept = [b for b in self.perception_blocks if _block_still_unresolved(b)]
                    self.perception_blocks = kept
                    if not kept:
                        self._unresolved_perception_block = False
                if is_perception_block:
                    if bool(payload.get("resnapshot_required")):
                        block_code = "resnapshot_required"
                    elif is_contact_verdict_block:
                        block_code = verdict or "contact_verification_inconsistent"
                    elif is_decision_block:
                        block_code = f"decision_{p_decision}"
                    elif obs_st in ("insufficient", "not_observable", "degenerate", "rejected") and p_status in (
                        "",
                        "unsatisfied",
                        "insufficient_observability",
                    ):
                        block_code = "insufficient_observability"
                    elif p_status in PERCEPTION_BLOCK_STATUSES:
                        block_code = p_status
                    else:
                        block_code = "insufficient_observability"
                    u_cause = payload.get("unknown_cause")
                    rh_obj = payload.get("reobservation_hint")
                    for sv in payload.values():
                        if isinstance(sv, Mapping):
                            if not u_cause and isinstance(sv.get("unknown_cause"), str) and sv["unknown_cause"].strip():
                                u_cause = sv["unknown_cause"]
                            if not isinstance(rh_obj, Mapping) and isinstance(sv.get("reobservation_hint"), Mapping):
                                rh_obj = sv["reobservation_hint"]
                    rec_act = rh_obj.get("recovery_action") if isinstance(rh_obj, Mapping) else None
                    c_phase = str(payload.get("collision_phase") or "").strip() or None
                    blk_ent = payload.get("blocking_entity_id")
                    self.perception_blocks.append({
                        "step": self.call_count, "tool": name, "code": block_code,
                        "detail": str(payload.get("detail") or payload.get("reason") or (obs_map or {}).get("reason") or block_code),
                        "unknown_cause": str(u_cause).strip() if isinstance(u_cause, str) and u_cause.strip() else None,
                        "recovery_action": str(rec_act).strip() if isinstance(rec_act, str) and rec_act.strip() else None,
                        "reobservation_hint": dict(rh_obj) if isinstance(rh_obj, Mapping) and rh_obj else None,
                        **({"collision_phase": c_phase} if c_phase else {}),
                        **({"blocking_entity_id": blk_ent} if blk_ent is not None else {}),
                        **({"distance_to_goal_m": payload["distance_to_goal_m"]} if isinstance(payload.get("distance_to_goal_m"), (int, float)) and not isinstance(payload.get("distance_to_goal_m"), bool) else {}),
                        "cursor": dict(self.last_spatial_cursor) if self.last_spatial_cursor else None,
                    })
                    self._unresolved_perception_block = True
                elif is_read_only and (
                    p_status in ("ok", "satisfied", "fresh", "ready")
                    or p_decision in ("clear", "ready", "ok", "aligned", "seated", "contained", "retained", "separated", "changed", "open", "closed", "verified", "relocated", "verified_relocated", "yes")
                    or (verdict in ("expected_surface_contact", "consistent_free_motion") and payload.get("consistent") is True)
                    or (payload.get("ok") is True and swept_dec == "clear")
                ):
                    self._unresolved_perception_block = False

                contact_rec = (
                    payload.get("contact_receipt")
                    if isinstance(payload.get("contact_receipt"), Mapping)
                    else payload
                )
                obs_sens = str(contact_rec.get("observer_sensor_status") or "").strip().lower()
                if obs_sens in ("sensor_drift_or_untared", "sensor_blind_or_upstream_link_collision"):
                    self.sensor_mismatches.append(
                        {
                            "step": self.call_count,
                            "tool": name,
                            "code": obs_sens,
                            "detail": str(contact_rec.get("observer_sensor_detail") or obs_sens),
                        }
                    )
                post_stop_st = str(contact_rec.get("post_stop_state") or "").strip().lower()
                if p_status == "hard_guard_aborted" or post_stop_st == "hard_guard_aborted":
                    halt_detail = str(
                        contact_rec.get("halt_reason")
                        or payload.get("reason")
                        or "hard_guard_aborted"
                    )
                    self.contact_aborts.append(
                        {"step": self.call_count, "tool": name, "reason": halt_detail}
                    )
                    if not is_read_only and (is_non_idempotent or bool(payload.get("requires_reconciliation"))):
                        self._mark_unknown(dispatched_command_id or canonical_command_id, claim_key)

                if payload.get("status") == "limit_refusal":
                    status_str = f"LIMIT_REFUSAL: {payload.get('violated_limit', '')}"
                    ref_item = {
                        "step": self.call_count,
                        "tool": name,
                        "arguments": recorded_args,
                        "violated_limit": payload.get("violated_limit"),
                        "read_only": bool(is_read_only),
                    }
                    if is_read_only:
                        self.dry_run_refusals.append(ref_item)
                    else:
                        self.limit_refusals.append(ref_item)
                elif not is_read_only and (payload.get("receipt") == "unknown" or p_status == "unknown"):
                    status_str = "UNKNOWN (ack timeout)"
                    self._mark_unknown(dispatched_command_id or canonical_command_id, claim_key)
                elif payload.get("receipt"):
                    status_str = str(payload["receipt"])
                elif payload.get("status"):
                    status_str = str(payload["status"])

            if self.pending_unknown and is_reconcile_tool:
                req_cid = recorded_args.get("command_id")
                if req_cid and req_cid == self.pending_unknown_command_id and reconciled_command_status(payload, req_cid):
                    resolved_key = self._pending_claim_key
                    self.queried_after_unknown = True
                    self.pending_unknown = False
                    self.pending_unknown_command_id = None
                    self._pending_claim_key = None
                    if resolved_key is not None:
                        with Journal(self._journal_path) as journal:
                            journal.record(resolved_key, dict(payload))
                            self._restore_pending(journal)
                    status_str = f"RECONCILED ({status_str})"
                    if isinstance(payload, Mapping) and isinstance(payload.get("physical_steps"), (int, float)) and not isinstance(payload.get("physical_steps"), bool):
                        self.total_physical_steps += max(0, int(payload["physical_steps"]))

            if claim_key is not None and claim_key != self._pending_claim_key:
                with Journal(self._journal_path) as journal:
                    journal.record(claim_key, {"status": status_str, "latency_ms": ms})

            compact_res = compact_json_preview(payload, max_chars=960)
            telemetry: dict[str, Any] = {}
            if isinstance(payload, Mapping):
                raw_arms = payload.get("arms")
                if isinstance(raw_arms, Mapping):
                    arms_snap: dict[str, Any] = {}
                    for a_name, a_val in raw_arms.items():
                        if isinstance(a_val, Mapping):
                            tip = a_val.get("fingertip_xyz_m") or a_val.get("xyz_m")
                            snap_a: dict[str, Any] = {}
                            if isinstance(tip, Sequence) and len(tip) >= 3:
                                snap_a["xy"] = [round(float(tip[0]), 4), round(float(tip[1]), 4)]
                                snap_a["z"] = round(float(tip[2]), 4)
                            if "finger_width_m" in a_val and a_val["finger_width_m"] is not None:
                                snap_a["w"] = round(float(a_val["finger_width_m"]), 4)
                            if "gripper_cmd" in a_val and a_val["gripper_cmd"] is not None:
                                snap_a["g"] = round(float(a_val["gripper_cmd"]), 3)
                            if snap_a:
                                arms_snap[str(a_name)] = snap_a
                    if arms_snap:
                        telemetry["arms"] = arms_snap
                raw_objs = payload.get("objects")
                if isinstance(raw_objs, Sequence) and not isinstance(raw_objs, (str, bytes)):
                    objs_snap: list[dict[str, Any]] = []
                    for obj in list(raw_objs)[:6]:
                        if isinstance(obj, Mapping):
                            cxy = obj.get("center_xy_m")
                            if isinstance(cxy, Sequence) and len(cxy) >= 2:
                                objs_snap.append(
                                    {
                                        "q": str(obj.get("query") or obj.get("label") or ""),
                                        "s": round(float(obj.get("score") or 0.0), 3),
                                        "xy": [round(float(cxy[0]), 4), round(float(cxy[1]), 4)],
                                        "ext": [
                                            round(float(obj.get("extent_major_m") or 0.0), 3),
                                            round(float(obj.get("extent_minor_m") or 0.0), 3),
                                        ],
                                    }
                                )
                    if objs_snap:
                        telemetry["objects"] = objs_snap
                if payload.get("remaining_steps") is not None:
                    try:
                        telemetry["rem"] = int(payload["remaining_steps"])
                    except (TypeError, ValueError):
                        pass
                def integer_field(*keys):
                    for key in keys:
                        value = payload.get(key)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            return int(value)
                    return None

                cur_step_id = integer_field("step_id", "steps_used")
                cur_rem = telemetry.get("rem")
                max_ep = integer_field("max_episode_steps", "max_steps")
                if self.initial_remaining_steps is None:
                    if max_ep is not None and max_ep > 0:
                        self.initial_remaining_steps = max_ep
                    elif cur_rem is not None and cur_step_id is not None:
                        self.initial_remaining_steps = cur_rem + cur_step_id
                    elif cur_rem is not None:
                        self.initial_remaining_steps = cur_rem
                phys_steps = 0
                if not is_read_only:
                    executed_steps = integer_field("executed_steps", "physical_steps")
                    if executed_steps is not None:
                        phys_steps = max(0, executed_steps)
                    elif cur_step_id is not None and self._last_step_id is not None and cur_step_id >= self._last_step_id:
                        phys_steps = cur_step_id - self._last_step_id
                    elif cur_rem is not None and self._last_rem_steps is not None and cur_rem <= self._last_rem_steps:
                        phys_steps = self._last_rem_steps - cur_rem
                    self.total_physical_steps += phys_steps
                if cur_step_id is not None:
                    self._last_step_id = cur_step_id
                    telemetry["step_id"] = cur_step_id
                elif phys_steps > 0 and self._last_step_id is not None:
                    self._last_step_id += phys_steps
                if cur_rem is not None:
                    self._last_rem_steps = cur_rem
                    self.final_remaining_steps = cur_rem
                if phys_steps > 0 or not is_read_only:
                    telemetry["phys_steps"] = phys_steps
                stat_ticks = integer_field("stationary_ticks")
                if stat_ticks is not None:
                    self.terminal_stationary_ticks = int(stat_ticks)
                    telemetry["stationary_ticks"] = int(stat_ticks)
                if status_str.lower() not in ("ok", "committed", "completed", "applied", "done", "ready", "clear", "verified", "registered") and not status_str.startswith("RECONCILED"):
                    err_txt = str(payload.get("reason") or payload.get("detail") or "").strip()
                    if err_txt:
                        telemetry["err"] = err_txt[:160]
                raw_clipped = payload.get("clipped_axes")
                if isinstance(raw_clipped, Sequence) and not isinstance(raw_clipped, (str, bytes)) and raw_clipped:
                    telemetry["clipped_axes"] = [str(a) for a in raw_clipped[:6]]
                for axis_key in ("blocked_axis", "blocked_direction", "stall_axis"):
                    if payload.get(axis_key):
                        telemetry[axis_key] = str(payload[axis_key])[:40]
            entry = {
                "step": self.call_count, "action": name, "arguments": recorded_args, "state": status_str,
                "latency_ms": ms, "non_idempotent": is_non_idempotent, "read_only": is_read_only,
                "journal_id": journal_id, "command_id": canonical_command_id, "result_preview": compact_res,
            }
            if isinstance(payload, Mapping):
                out_props = ((spec.get("outputSchema") or {}).get("properties") or {}) if isinstance(spec.get("outputSchema"), Mapping) else {}
                allow_top = set(str(k) for k in out_props.keys()) if (out_props and (spec.get("outputSchema") or {}).get("additionalProperties") is False) else None
                entry["result_keys"] = sorted(str(k) for k in payload.keys() if str(k) != "__more_keys__" and (allow_top is None or str(k) in allow_top))
                nested_rk: dict[str, list[str]] = {}
                for sk, sv in payload.items():
                    if allow_top is not None and str(sk) not in allow_top:
                        continue
                    if isinstance(sv, Mapping) and sv:
                        sub_ks = sorted(str(nk) for nk in sv.keys() if str(nk) != "__more_keys__")
                        first_v = next(iter(sv.values()))
                        if not all(isinstance(v, Mapping) and bool(v) for v in sv.values()):
                            nested_rk[str(sk)] = sub_ks[:40]
                        elif isinstance(first_v, Mapping) and first_v:
                            nested_rk[f"{sk}[*]"] = sorted(str(nk) for nk in first_v.keys() if str(nk) != "__more_keys__")[:40]
                    elif isinstance(sv, Sequence) and not isinstance(sv, (str, bytes)) and sv and isinstance(sv[0], Mapping):
                        nested_rk[f"{sk}[0]"] = sorted(str(nk) for nk in sv[0].keys() if str(nk) != "__more_keys__")[:40]
                if nested_rk:
                    entry["nested_result_keys"] = nested_rk
                entity_evidence = project_spatial_entity_evidence(name, recorded_args, payload)
                if entity_evidence:
                    entry["spatial_entities"] = entity_evidence
                # The geometry projection is bounded (max 4 entities), so an entity beyond that slice would look
                # "absent from the scene" to attribution. Record the complete id list so presence is a fact and a
                # bounded projection can never be read as absence.
                _es_states = payload.get("entity_states_3d")
                if isinstance(_es_states, Mapping) and _es_states:
                    entry["spatial_entity_ids"] = sorted(str(k) for k in _es_states.keys())[:64]
            # The UI may describe the host reply, separately from a probe's own return value.
            if self._capture_probe_results and isinstance(payload, Mapping):
                fields = ("ok", "status", "reason", "decision", "ee_pos_m", "grasped_object_id", "tracking_error_mm", "missing_evidence", "passed")
                entry["host_result"] = {k: payload[k] for k in fields if k in payload}
                entry["probe_payload"] = compact_json_value(payload, max_depth=5, max_dict_items=24, max_list_items=8, max_str_chars=180)
            if telemetry:
                entry["telemetry"] = telemetry
            if isinstance(payload, Mapping):
                entry["outcome"] = extract_step_outcome_projection(entry, raw_payload=payload, active_cursor=self.last_spatial_cursor)
                if isinstance(entry["outcome"].get("cursor"), Mapping) and entry["outcome"].get("cursor_source") == "step_receipt":
                    cur_d = dict(entry["outcome"]["cursor"])
                    if self.last_spatial_cursor != cur_d:
                        self.last_spatial_cursor = cur_d
                        if not self.spatial_cursors or self.spatial_cursors[-1].get("step") != self.call_count:
                            self.spatial_cursors.append({"step": self.call_count, "tool": name, "cursor": cur_d})
            self.trace.append(entry)
            self.journal_entries.append(entry)
            if journal_id is not None:
                self.journal_entries.append({"step": self.call_count, "action": f"sqlite.journal[{name}]", "state": f"COMMITTED ({status_str})", "latency_ms": 0.0, "non_idempotent": True, "journal_id": journal_id})
            self._notify_step("completed", entry)
            out_schema = spec.get("outputSchema")
            if isinstance(out_schema, Mapping):
                step_num_now = self.call_count

                def _record_schema_miss(origin: str, bad_key: str, valid_keys: list[str]) -> None:
                    mk = (origin, bad_key)
                    existing = self._schema_miss_index.get(mk)
                    if existing is not None:
                        existing["count"] = int(existing["count"]) + 1
                        return
                    if len(self.schema_key_misses) >= 32:
                        return
                    rec_miss = {"step": step_num_now, "tool": origin, "missing_key": bad_key, "valid_keys": valid_keys, "count": 1}
                    self._schema_miss_index[mk] = rec_miss
                    self.schema_key_misses.append(rec_miss)

                payload = _wrap_payload_with_output_schema(payload, out_schema, name, _record_schema_miss)
            return payload

        return _invoke


class _EmptySkillInvoker:
    """Default read-only stub exposed as `skills` when no workspace EKB skills are mounted."""

    def list_available(self) -> list[str]:
        return []

    def invoke(self, skill_name: str, params: Mapping[str, Any] | None = None) -> Any:
        raise ValueError(f"No active EKB skills are mounted (requested `{skill_name}`)")


class GovernedSkillInvoker:
    """Sandbox bridge allowing policies to compose contract-valid frozen EKB main skills under shared WAL/AST guards."""

    def __init__(self, *, skills_by_name: Mapping[str, Mapping[str, Any]], proxy: GovernedMcpProxy,
                 allowed_tools: Sequence[str], tools: Sequence[Mapping[str, Any]] | None = None, max_depth: int = 3) -> None:
        self._skills: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in skills_by_name.items()}
        self._proxy, self._allowed_tools, self._tools = proxy, tuple(str(t) for t in allowed_tools), tuple(tools or ())
        self._max_depth = max(1, int(max_depth))
        self._active_stack: list[str] = []
        self.invocations: list[dict[str, Any]] = []
        self._proxy.skill_invocations = self.invocations

    def list_available(self) -> list[str]:
        return sorted(self._skills.keys())

    def invoke(self, skill_name: str, params: Mapping[str, Any] | None = None) -> Any:
        name = str(skill_name or "").strip()
        if name not in self._skills:
            raise ValueError(f"Unknown or non-active EKB skill `{name}` (available: {sorted(self._skills.keys())})")
        if name in self._active_stack:
            raise RuntimeError(f"Recursive skill cycle detected: {' -> '.join([*self._active_stack, name])}")
        if len(self._active_stack) >= self._max_depth:
            raise RuntimeError(f"Exceeded max skill composition depth ({self._max_depth})")
        entry = self._skills[name]
        source, expected_sha = str(entry.get("source") or ""), str(entry.get("source_sha256") or "")
        if expected_sha:
            actual_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()[: len(expected_sha)]
            if actual_sha != expected_sha:
                raise RuntimeError(f"EKB skill `{name}` SHA-256 mismatch (expected {expected_sha}, got {actual_sha})")
        ast_chk = check_mcp_policy_ast(source, allowed_tools=self._allowed_tools, entry_fn="run_policy", tools=self._tools)
        if not ast_chk.get("compliant"):
            raise RuntimeError(f"EKB skill `{name}` failed AST preflight: {ast_chk.get('violations')}")
        caller, depth = (self._active_stack[-1] if self._active_stack else "root_policy"), len(self._active_stack) + 1
        start_step, start_phys, start_act = self._proxy.call_count + 1, int(self._proxy.total_physical_steps), int(self._proxy.actuation_call_count)
        self._active_stack.append(name)
        try:
            ret, err = execute_sandboxed_python(source, self._proxy, entry_fn="run_policy", params=dict(params or {}), skill_invoker=self)
            end_step = self._proxy.call_count
            ret_st = str(ret.get("status") or "").strip().lower() if isinstance(ret, Mapping) else None
            self.invocations.append({
                "skill_name": name, "caller_skill": caller, "depth": depth, "code_sha256": expected_sha,
                "policy_version": entry.get("policy_version"), "start_step": start_step, "end_step": end_step,
                "mcp_calls": max(0, end_step - start_step + 1) if end_step >= start_step else 0,
                "actuation_calls": int(self._proxy.actuation_call_count) - start_act,
                "physical_steps": int(self._proxy.total_physical_steps) - start_phys,
                "return_status": ret_st or None, "ok": err is None, "error": err,
            })
            if err is not None:
                raise RuntimeError(f"Sub-skill `{name}` ({entry.get('policy_version') or expected_sha[:12]}) failed: {err}")
            return ret
        finally:
            self._active_stack.pop()


class _HelperExitObserver:
    """Observe a caught pure-helper fault only when its handler returns the actual exit value."""

    def __init__(self, namespace: dict[str, Any], proxy: GovernedMcpProxy):
        self.namespace = namespace
        self.proxy = proxy
        self.error = None
        self.origin = None
        self.exit_value = None
        self.exit_origin = None
        self.frames = {}
        self.enabled_tracing = False

    def wrap(self, path, helper):
        def call(*args, **kwargs):
            try:
                return helper(*args, **kwargs)
            except Exception as exc:
                frame = sys._getframe(1)
                self.error = exc
                self.origin = {
                    "helper": path, "exception_type": type(exc).__name__,
                    "line": frame.f_lineno, "mcp_calls": self.proxy.call_count,
                }
                # Enable line events only after a helper error. Other threads and the normal
                # robot/sensor path never need a trace hook for successful computations.
                if sys.gettrace() is None:
                    sys.settrace(lambda *_a: None)
                    self.enabled_tracing = True
                while frame is not None and frame.f_globals is self.namespace:
                    if frame not in self.frames:
                        self.frames[frame] = [frame.f_trace, None]
                        frame.f_trace = self._trace
                    frame = frame.f_back
                raise
        return call

    def _trace(self, frame, event, arg):
        saved = self.frames[frame]
        if saved[0] is not None:
            saved[0] = saved[0](frame, event, arg)
        if event == "line":
            saved[1] = self.origin if sys.exc_info()[1] is self.error else None
        elif event == "return" and saved[1] and isinstance(arg, dict):
            self.exit_value, self.exit_origin = arg, saved[1]
        return self._trace

    def finish(self):
        for frame, (previous, _) in self.frames.items():
            frame.f_trace = previous
        if self.enabled_tracing:
            sys.settrace(None)
        self.frames.clear()
        self.error = None


class _PolicyMcpFacade:
    """Policy-visible view of the governed proxy: ONLY discovered tool names are reachable.

    The proxy itself carries governance state and mutators (`mark_reconciled_by_operator`, `pending_unknown`,
    `call_count`, `trace`, `journal_entries`, ...). Handing the proxy object to generated code let an alias
    (`p = mcp`) reach all of it and forge reconciliation, reset budgets and erase evidence.
    """

    __slots__ = ("_proxy",)

    def __init__(self, proxy: "GovernedMcpProxy") -> None:
        object.__setattr__(self, "_proxy", proxy)

    def __getattr__(self, name: str):
        proxy = object.__getattribute__(self, "_proxy")
        tools = object.__getattribute__(proxy, "__dict__").get("_tools_by_name", {})
        # `hasattr(proxy, name)` would be True for every tool (the proxy's __getattr__ binds them), so test the
        # real attribute surface instead: a tool may never shadow governance state.
        shadows_host = hasattr(type(proxy), name) or name in object.__getattribute__(proxy, "__dict__")
        if name.startswith("_") or name not in tools or shadows_host:
            raise AttributeError(f"MCP tool `{name}` is not exposed by the active robot backend")
        return getattr(proxy, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("policy code may not mutate the MCP host")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("policy code may not mutate the MCP host")


def execute_sandboxed_python(
    source: str,
    proxy: GovernedMcpProxy,
    *,
    entry_fn: str,
    params: Mapping[str, Any],
    skill_invoker: GovernedSkillInvoker | None = None,
) -> tuple[Any, str | None]:
    """Execute AST-verified Python policy/probe inside a restricted stdlib-only namespace."""
    builtins_ns = dict(SAFE_BUILTINS)
    builtins_ns["skills"] = skill_invoker if skill_invoker is not None else _EmptySkillInvoker()
    ns: dict[str, Any] = {"__builtins__": builtins_ns}
    observer = None
    if entry_fn == "run_policy" and isinstance(proxy, GovernedMcpProxy) and "except" in source:
        observer = _HelperExitObserver(ns, proxy)
        groups = {}
        for group in dir(ROBO_SANDBOX_NAMESPACE):
            helpers = getattr(ROBO_SANDBOX_NAMESPACE, group)
            groups[group] = _ReadOnlyNamespace({
                name: observer.wrap(f"robo.{group}.{name}", getattr(helpers, name)) for name in dir(helpers)
            })
        builtins_ns["robo"] = _ReadOnlyNamespace(groups)
    try:
        compiled = compile(source, f"<trax:{entry_fn}>", "exec")
        exec(compiled, ns, ns)  # noqa: S102
        fn = ns.get(entry_fn)
        if not callable(fn):
            return None, f"Entry point `{entry_fn}` not found or not callable"
        code = fn.__code__
        policy_mcp = _PolicyMcpFacade(proxy) if isinstance(proxy, GovernedMcpProxy) else proxy
        if code.co_argcount >= 2:
            ret = fn(policy_mcp, dict(params))
        else:
            ret = fn(policy_mcp)
        if observer and ret is observer.exit_value and observer.exit_origin and proxy.call_count == observer.exit_origin["mcp_calls"]:
            proxy._terminal_helper_fault = (ret, observer.exit_origin)
        return ret, None
    except ExecutionAbortedError:
        raise
    except Exception as exc:  # noqa: BLE001
        return None, format_policy_runtime_error(exc, source)
    finally:
        if observer is not None:
            observer.finish()
