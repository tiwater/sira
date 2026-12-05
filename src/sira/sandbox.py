"""AST sandbox preflight, cancellation token, and SQLite-journaled MCP execution proxy.

Pure Python stdlib. Enforces static AST safety, runtime call budgets, cooperative
operator abort/E-Stop cancellation, and intent-before-dispatch SQLite journaling for
any MCP tool marked `idempotentHint: false` or `destructiveHint: true`.
"""
from __future__ import annotations

import ast
import builtins
from copy import deepcopy
import json
import math
from pathlib import Path
import symtable
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .journal import Journal
from .mcp_protocol import MCPClient
from .spatial_contract import (
    CONTACT_VERIFICATION_BLOCK_VERDICTS,
    PERCEPTION_BLOCK_STATUSES,
    SceneCursor,
)


class ExecutionAbortedError(RuntimeError):
    """Raised when an operator or supervisor cancels an active closed-loop/policy execution."""


class CancellationToken:
    """Thread-safe cooperative cancellation token for live exploration, LLM, and policy runs."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str = ""

    def cancel(self, reason: str = "Aborted by operator") -> None:
        with self._lock:
            if not self._reason:
                self._reason = reason or "Aborted by operator"
        self._event.set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise ExecutionAbortedError(self.reason or "Execution aborted")


SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "ord": ord,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "math": math,
    "pi": math.pi,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "hypot": math.hypot,
    "fabs": math.fabs,
    "Exception": Exception,
    "ValueError": ValueError,
    "RuntimeError": RuntimeError,
    "KeyError": KeyError,
    "TypeError": TypeError,
}

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
    }
)

_FORBIDDEN_HOST_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.With,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.Lambda,
)


def _utc_hms() -> str:
    return time.strftime("%H:%M:%S", time.gmtime())


def check_sandbox_ast_compliance(source: str) -> dict[str, Any]:
    """Static AST compliance check for host-sandboxed Python policies."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"compliant": False, "issues": [f"SyntaxError line {exc.lineno}: {exc.msg}"]}
    has_run_policy = any(isinstance(n, ast.FunctionDef) and n.name == "run_policy" for n in tree.body)
    if not has_run_policy:
        return {"compliant": False, "issues": ["Missing required `def run_policy(sdk, params):` entry point"]}
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_HOST_AST_NODES):
            issues.append(f"Line {getattr(node, 'lineno', '?')}: forbidden construct `{type(node).__name__}`")
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
            issues.append(f"Line {node.lineno}: function name `{node.name}` starts with `_`")
        elif isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
            issues.append(f"Line {node.lineno}: identifier `{node.id}` starts with `_`")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            issues.append(f"Line {node.lineno}: attribute `.{node.attr}` starts with `_`")
    return {"compliant": len(issues) == 0, "issues": issues}


_COMMON_ENVELOPE_KEYS = frozenset(
    {
        "status",
        "ok",
        "receipt",
        "command_id",
        "detail",
        "reason",
        "error",
        "violated_limit",
        "physical_steps",
        "executed_steps",
        "step_id",
        "remaining_steps",
        "episode_finished",
        "cursor",
        "observability",
        "resnapshot_required",
    }
)


def _iter_scope_nodes(root: ast.AST) -> list[ast.AST]:
    """Yield AST nodes within `root` without descending into nested function definitions."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(root))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _is_empty_fallback_ast(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    if isinstance(node, ast.Dict) and not node.keys:
        return True
    if isinstance(node, (ast.List, ast.Tuple)) and not node.elts:
        return True
    return False


def _is_closed_object_schema(schema: Mapping[str, Any]) -> bool:
    return (
        schema.get("type") == "object"
        and schema.get("additionalProperties") is False
        and isinstance(schema.get("properties"), Mapping)
    )


def _resolve_expr_schema(
    expr: ast.AST,
    var_env: Mapping[str, tuple[str, Mapping[str, Any]]],
    tools_by_name: Mapping[str, Mapping[str, Any]],
    alias_env: Mapping[str, str] | None = None,
) -> tuple[str, Mapping[str, Any]] | None:
    if isinstance(expr, ast.Call):
        resolved_tname: str | None = None
        if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
            if expr.func.value.id in ("mcp", "sdk"):
                resolved_tname = expr.func.attr
        elif isinstance(expr.func, ast.Name) and alias_env and expr.func.id in alias_env:
            resolved_tname = alias_env[expr.func.id]
        elif (
            isinstance(expr.func, ast.Subscript)
            and isinstance(expr.func.value, ast.Name)
            and isinstance(expr.func.slice, ast.Constant)
            and isinstance(expr.func.slice.value, str)
            and alias_env
            and f"{expr.func.value.id}[{expr.func.slice.value}]" in alias_env
        ):
            resolved_tname = alias_env[f"{expr.func.value.id}[{expr.func.slice.value}]"]
        if resolved_tname is not None:
            tspec = tools_by_name.get(resolved_tname)
            out_sch = tspec.get("outputSchema") if isinstance(tspec, Mapping) else None
            if isinstance(out_sch, Mapping):
                return (resolved_tname, out_sch)
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "get"
            and expr.args
            and isinstance(expr.args[0], ast.Constant)
            and isinstance(expr.args[0].value, str)
        ):
            base = _resolve_expr_schema(expr.func.value, var_env, tools_by_name, alias_env)
            if base is not None:
                lbl, b_sch = base
                props = b_sch.get("properties") if isinstance(b_sch.get("properties"), Mapping) else {}
                sub_sch = props.get(expr.args[0].value)
                if isinstance(sub_sch, Mapping):
                    return (f"{lbl}.{expr.args[0].value}", sub_sch)
        return None
    if isinstance(expr, ast.Name):
        return var_env.get(expr.id)
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or) and len(expr.values) >= 2:
        first = _resolve_expr_schema(expr.values[0], var_env, tools_by_name, alias_env)
        if first is not None and all(_is_empty_fallback_ast(v) for v in expr.values[1:]):
            return first
        return None
    if isinstance(expr, ast.Subscript):
        base = _resolve_expr_schema(expr.value, var_env, tools_by_name, alias_env)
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


def _check_function_schema_contracts(
    fn_node: ast.FunctionDef,
    tools_by_name: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Check MCP input arguments and closed outputSchema dict-key accesses inside `fn_node`."""
    issues: list[str] = []
    seen_issues: set[str] = set()
    scope_nodes = _iter_scope_nodes(fn_node)

    def _emit(msg: str) -> None:
        if msg not in seen_issues:
            seen_issues.add(msg)
            issues.append(msg)

    # 1. Input argument contract checks on `mcp.<tool>(...)` / `sdk.<tool>(...)`
    for node in scope_nodes:
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("mcp", "sdk")
        ):
            continue
        tname = node.func.attr
        tspec = tools_by_name.get(tname)
        if not isinstance(tspec, Mapping):
            continue
        in_sch = tspec.get("inputSchema")
        if not isinstance(in_sch, Mapping) or not isinstance(in_sch.get("properties"), Mapping):
            continue
        props = in_sch["properties"]
        prop_names = list(props.keys())
        has_star = any(isinstance(a, ast.Starred) for a in node.args)
        has_kwstar = any(kw.arg is None for kw in node.keywords)
        if in_sch.get("additionalProperties") is False:
            if not has_star and len(node.args) > len(prop_names):
                _emit(
                    f"Line {getattr(node, 'lineno', '?')}: `{tname}` takes at most {len(prop_names)} argument(s), got {len(node.args)}"
                )
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in props:
                    _emit(
                        f"Line {getattr(node, 'lineno', '?')}: unknown argument `{kw.arg}` in `{tname}(...)` "
                        f"(valid arguments: {sorted(prop_names)})"
                    )
        req = set(in_sch.get("required") or [])
        if req and not has_star and not has_kwstar:
            provided = set(prop_names[: len(node.args)]) | {kw.arg for kw in node.keywords if kw.arg is not None}
            missing_req = sorted(req - provided)
            if missing_req:
                _emit(
                    f"Line {getattr(node, 'lineno', '?')}: call `{tname}(...)` missing required argument(s): {missing_req}"
                )

    # 2. Collect intra-procedural variable assignments & MCP method aliases for outputSchema propagation
    assigns_by_var: dict[str, list[tuple[str, ast.AST]]] = {}
    alias_env: dict[str, str] = {}
    tainted_vars: set[str] = {a.arg for a in fn_node.args.args}
    for node in scope_nodes:
        if isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tgt_id = node.targets[0].id
                assigns_by_var.setdefault(tgt_id, []).append(("assign", node.value))
                if (
                    isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id in ("mcp", "sdk")
                ):
                    alias_env[tgt_id] = node.value.attr
                elif isinstance(node.value, ast.Dict):
                    for dk, dv in zip(node.value.keys, node.value.values):
                        if (
                            isinstance(dk, ast.Constant)
                            and isinstance(dk.value, str)
                            and isinstance(dv, ast.Attribute)
                            and isinstance(dv.value, ast.Name)
                            and dv.value.id in ("mcp", "sdk")
                        ):
                            alias_env[f"{tgt_id}[{dk.value}]"] = dv.attr
            else:
                for tgt in node.targets:
                    for sub in ast.walk(tgt):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                            tainted_vars.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assigns_by_var.setdefault(node.target.id, []).append(("assign", node.value))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            tainted_vars.add(node.target.id)
        elif isinstance(node, ast.For):
            if isinstance(node.target, ast.Name):
                assigns_by_var.setdefault(node.target.id, []).append(("iter", node.iter))
            else:
                for sub in ast.walk(node.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        tainted_vars.add(sub.id)
        elif isinstance(node, ast.comprehension):
            if isinstance(node.target, ast.Name):
                assigns_by_var.setdefault(node.target.id, []).append(("iter", node.iter))
            else:
                for sub in ast.walk(node.target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        tainted_vars.add(sub.id)

    var_env: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for _ in range(3):
        next_env: dict[str, tuple[str, Mapping[str, Any]]] = {}
        for vname, rhs_list in assigns_by_var.items():
            if vname in tainted_vars:
                continue
            resolved_items: list[tuple[str, Mapping[str, Any]]] = []
            unknown = False
            for kind, rhs in rhs_list:
                if kind == "assign" and _is_empty_fallback_ast(rhs):
                    continue
                if kind == "assign":
                    r = _resolve_expr_schema(rhs, var_env, tools_by_name, alias_env)
                else:
                    it_r = _resolve_expr_schema(rhs, var_env, tools_by_name, alias_env)
                    if it_r is not None and it_r[1].get("type") == "array" and isinstance(it_r[1].get("items"), Mapping):
                        r = (f"{it_r[0]}[]", it_r[1]["items"])
                    else:
                        r = None
                if r is None:
                    unknown = True
                    break
                resolved_items.append(r)
            if unknown or not resolved_items:
                continue
            if len(resolved_items) == 1:
                next_env[vname] = resolved_items[0]
            elif all(_is_closed_object_schema(item[1]) for item in resolved_items):
                merged_props: dict[str, Any] = {}
                labels: list[str] = []
                for lbl, sch in resolved_items:
                    if lbl not in labels:
                        labels.append(lbl)
                    merged_props.update(dict(sch["properties"]))
                next_env[vname] = (
                    "|".join(labels),
                    {"type": "object", "additionalProperties": False, "properties": merged_props},
                )
        var_env = next_env

    # 3. Validate constant string key lookups on closed-outputSchema expressions
    for node in scope_nodes:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            key = node.args[0].value
            base = _resolve_expr_schema(node.func.value, var_env, tools_by_name, alias_env)
            if base is not None and _is_closed_object_schema(base[1]):
                lbl, b_sch = base
                valid = set(b_sch["properties"].keys())
                allow_env = "." not in lbl and "[]" not in lbl
                if key not in valid and not (allow_env and key in _COMMON_ENVELOPE_KEYS):
                    _emit(
                        f"Line {getattr(node, 'lineno', '?')}: key `{key}` is not in `{lbl}` outputSchema "
                        f"(valid keys: {sorted(valid)})"
                    )
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            key = node.slice.value
            base = _resolve_expr_schema(node.value, var_env, tools_by_name, alias_env)
            if base is not None and _is_closed_object_schema(base[1]):
                lbl, b_sch = base
                valid = set(b_sch["properties"].keys())
                allow_env = "." not in lbl and "[]" not in lbl
                if key not in valid and not (allow_env and key in _COMMON_ENVELOPE_KEYS):
                    _emit(
                        f"Line {getattr(node, 'lineno', '?')}: key `{key}` is not in `{lbl}` outputSchema "
                        f"(valid keys: {sorted(valid)})"
                    )
    return issues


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

    found_entry = False
    called_tools: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_fn:
            found_entry = True

    for node in ast.walk(tree):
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
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                violations.extend(_check_function_schema_contracts(node, tools_by_name))

    return {
        "compliant": len(violations) == 0,
        "violations": violations,
        "called_tools": sorted(called_tools),
    }


def extract_mcp_payload(resp_obj: Mapping[str, Any]) -> Any:
    if "error" in resp_obj:
        raise RuntimeError(f"MCP error: {resp_obj['error'].get('message', resp_obj['error'])}")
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

    def __init__(
        self,
        mapping: Mapping[str, Any],
        *,
        declared_keys: frozenset[str],
        allow_envelope: bool,
        origin: str,
        on_miss: Callable[[str, str, list[str]], None] | None,
    ) -> None:
        super().__init__(mapping)
        self._declared = declared_keys
        self._allow_env = allow_envelope
        self._origin = origin
        self._on_miss = on_miss

    def _check_key(self, key: Any) -> None:
        if isinstance(key, str) and not dict.__contains__(self, key):
            if key not in self._declared and not (self._allow_env and key in _COMMON_ENVELOPE_KEYS):
                if self._on_miss is not None:
                    self._on_miss(self._origin, key, sorted(self._declared))

    def get(self, key: Any, default: Any = None) -> Any:
        self._check_key(key)
        return super().get(key, default)

    def __getitem__(self, key: Any) -> Any:
        self._check_key(key)
        return super().__getitem__(key)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return {deepcopy(k, memo): deepcopy(v, memo) for k, v in self.items()}


def _wrap_payload_with_output_schema(
    payload: Any,
    schema: Mapping[str, Any] | None,
    origin: str,
    on_miss: Callable[[str, str, list[str]], None],
) -> Any:
    if not isinstance(schema, Mapping):
        return payload
    if isinstance(payload, Mapping):
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        wrapped = {
            k: _wrap_payload_with_output_schema(v, props.get(k), f"{origin}.{k}", on_miss)
            if isinstance(props.get(k), Mapping)
            else v
            for k, v in payload.items()
        }
        if _is_closed_object_schema(schema):
            return _ContractTrackedDict(
                wrapped,
                declared_keys=frozenset(props.keys()),
                allow_envelope=("." not in origin and "[]" not in origin),
                origin=origin,
                on_miss=on_miss,
            )
        return wrapped
    if isinstance(payload, list) and schema.get("type") == "array" and isinstance(schema.get("items"), Mapping):
        item_sch = schema["items"]
        return [_wrap_payload_with_output_schema(el, item_sch, f"{origin}[]", on_miss) for el in payload]
    return payload


class GovernedMCPProxy:
    """Dynamic Python proxy exposing every discovered MCP tool with SQLite Intent Journal governance."""

    def __init__(
        self,
        client: MCPClient,
        tools: Sequence[Mapping[str, Any]],
        *,
        journal_path: Path,
        run_tag: str,
        max_calls: int = 60,
        capture_probe_results: bool = False,
        cancel_token: CancellationToken | None = None,
        on_wire: Callable[[dict[str, Any]], None] | None = None,
        before_call: Callable[[str, Mapping[str, Any], list[dict[str, Any]], bool], None] | None = None,
        after_call: Callable[[str, Mapping[str, Any], Any], Any] | None = None,
        on_step_event: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._client = client
        self._tools_by_name: dict[str, dict[str, Any]] = {str(t["name"]): dict(t) for t in tools if t.get("name")}
        self._journal_path = journal_path
        self._run_tag = run_tag
        self._max_calls = max_calls
        self._capture_probe_results = capture_probe_results
        self._cancel_token = cancel_token
        self._on_wire = on_wire
        self._before_call = before_call
        self._after_call = after_call
        self._on_step_event = on_step_event

        self.call_count: int = 0
        self.in_flight_call: dict[str, Any] | None = None
        self.trace: list[dict[str, Any]] = []
        self.methods: list[str] = []
        self.non_idempotent_counts: dict[str, int] = {}
        self.limit_refusals: list[dict[str, Any]] = []
        self.unknown_events_observed: int = 0
        self.pending_unknown: bool = False
        self.queried_after_unknown: bool = True
        self.journal_entries: list[dict[str, Any]] = []
        self.spatial_cursors: list[dict[str, Any]] = []
        self.last_spatial_cursor: dict[str, Any] | None = None
        self.perception_blocks: list[dict[str, Any]] = []
        self._unresolved_perception_block: bool = False
        self.acted_after_perception_block: bool = False
        self.contact_aborts: list[dict[str, Any]] = []
        self.sensor_mismatches: list[dict[str, Any]] = []
        self.schema_key_misses: list[dict[str, Any]] = []
        self._schema_miss_index: dict[tuple[str, str], dict[str, Any]] = {}
        self.initial_remaining_steps: int | None = None
        self.final_remaining_steps: int | None = None
        self.total_physical_steps: int = 0
        self.terminal_stationary_ticks: int | None = None
        self._last_step_id: int | None = None
        self._last_rem_steps: int | None = None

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
        if self.pending_unknown:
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

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_") or name not in self._tools_by_name:
            raise AttributeError(f"MCP tool `{name}` is not exposed by the active robot backend")
        spec = self._tools_by_name[name]
        prop_names = list(((spec.get("inputSchema") or {}).get("properties") or {}).keys())
        ann = spec.get("annotations") or {}
        is_non_idempotent = (ann.get("idempotentHint") is False) or bool(ann.get("destructiveHint"))
        is_read_only = bool(ann.get("readOnlyHint"))

        def _invoke(*args: Any, **kwargs: Any) -> Any:
            if self._cancel_token is not None:
                self._cancel_token.raise_if_cancelled()
            if self.call_count >= self._max_calls:
                raise RuntimeError(f"Exceeded max MCP tool call budget ({self._max_calls})")
            call_args: dict[str, Any] = {}
            for pos_val, prop_k in zip(args, prop_names):
                call_args[prop_k] = pos_val
            call_args.update(kwargs)

            if self._before_call is not None:
                self._before_call(name, call_args, self.trace, is_read_only)
            if self._cancel_token is not None:
                self._cancel_token.raise_if_cancelled()

            self.call_count += 1
            # Policies reuse mutable progress lists, and local hosts can mutate inputs.
            # Preserve the dispatch-time arguments for both success and lost-reply evidence.
            recorded_args = deepcopy(call_args)

            journal_id: str | None = None
            if is_non_idempotent:
                if self._unresolved_perception_block:
                    self.acted_after_perception_block = True
                self.non_idempotent_counts[name] = self.non_idempotent_counts.get(name, 0) + 1
                journal_id = f"{self._run_tag}-{name}-{self.call_count}-{time.time_ns()}"
                claim_payload: dict[str, Any] = {"tool": name, "arguments": call_args}
                if self.last_spatial_cursor is not None:
                    claim_payload["spatial_cursor"] = dict(self.last_spatial_cursor)
                with Journal(self._journal_path) as journal:
                    journal.claim(journal_id, claim_payload)

            in_flight = {
                "step": self.call_count,
                "action": name,
                "arguments": deepcopy(recorded_args),
                "state": "in_flight",
                "non_idempotent": is_non_idempotent,
                "read_only": is_read_only,
                "journal_id": journal_id,
                "started_utc": _utc_hms(),
                "_started_mono": time.monotonic(),
            }
            self.in_flight_call = in_flight
            if self._on_step_event is not None:
                try:
                    self._on_step_event("started", self.snapshot_in_flight() or in_flight)
                except Exception:  # noqa: BLE001
                    pass

            try:
                req_obj, resp_obj, ms = self._client.rpc("tools/call", {"name": name, "arguments": call_args})
                if self._on_wire is not None:
                    self._on_wire(
                        {
                            "t": _utc_hms(),
                            "method": f"tools/call:{name}",
                            "latency_ms": ms,
                            "ok": "error" not in resp_obj,
                            "journal_id": journal_id,
                            "request": req_obj,
                            "response": resp_obj,
                        }
                    )
                payload = extract_mcp_payload(resp_obj)
            except Exception:
                self.in_flight_call = None
                failed_entry = {
                    "step": self.call_count,
                    "action": name,
                    "arguments": recorded_args,
                    "state": "outcome_unconfirmed",
                    "non_idempotent": is_non_idempotent,
                    "journal_id": journal_id,
                }
                if self._capture_probe_results:
                    # Dispatch may have reached the host. Preserve the attempt without inferring its effect.
                    self.methods.append(name)
                    self.trace.append(failed_entry)
                    self.journal_entries.append(failed_entry)
                if self._on_step_event is not None:
                    try:
                        self._on_step_event("failed", failed_entry)
                    except Exception:  # noqa: BLE001
                        pass
                raise
            finally:
                self.in_flight_call = None
            if self._after_call is not None:
                payload = self._after_call(name, call_args, payload)
            self.methods.append(name)

            status_str = "done"
            if isinstance(payload, Mapping):
                raw_cursor = payload.get("cursor")
                if isinstance(raw_cursor, Mapping) and str(raw_cursor.get("scene_id") or "").strip():
                    try:
                        cur_dict = SceneCursor.from_mapping(raw_cursor).to_dict()
                        self.last_spatial_cursor = cur_dict
                        self.spatial_cursors.append({"step": self.call_count, "tool": name, "cursor": cur_dict})
                    except (TypeError, ValueError):
                        pass

                p_status = str(payload.get("status") or "").strip().lower()
                verdict = str(payload.get("verdict") or "").strip().lower()
                obs_map = payload.get("observability") if isinstance(payload.get("observability"), Mapping) else None
                obs_st = str((obs_map or {}).get("status") or "").strip().lower()
                is_contact_verdict_block = (
                    verdict in CONTACT_VERIFICATION_BLOCK_VERDICTS
                    or (bool(verdict) and payload.get("consistent") is False)
                )
                is_perception_block = (
                    p_status in PERCEPTION_BLOCK_STATUSES
                    or obs_st in ("insufficient", "not_observable", "degenerate", "rejected")
                    or bool(payload.get("resnapshot_required"))
                    or is_contact_verdict_block
                )
                if is_perception_block:
                    if bool(payload.get("resnapshot_required")):
                        block_code = "resnapshot_required"
                    elif is_contact_verdict_block:
                        block_code = verdict or "contact_verification_inconsistent"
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
                    self.perception_blocks.append(
                        {
                            "step": self.call_count,
                            "tool": name,
                            "code": block_code,
                            "detail": str(
                                payload.get("detail")
                                or payload.get("reason")
                                or (obs_map or {}).get("reason")
                                or block_code
                            ),
                            "cursor": dict(self.last_spatial_cursor) if self.last_spatial_cursor else None,
                        }
                    )
                    self._unresolved_perception_block = True
                elif is_read_only and (
                    p_status in ("ok", "satisfied", "fresh", "ready")
                    or (verdict in ("expected_surface_contact", "consistent_free_motion") and payload.get("consistent") is True)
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
                    if is_non_idempotent or bool(payload.get("requires_reconciliation")):
                        self.unknown_events_observed += 1
                        self.pending_unknown = True
                        self.queried_after_unknown = False

                if payload.get("status") == "limit_refusal":
                    status_str = f"LIMIT_REFUSAL: {payload.get('violated_limit', '')}"
                    self.limit_refusals.append(
                        {"tool": name, "arguments": recorded_args, "violated_limit": payload.get("violated_limit")}
                    )
                elif payload.get("receipt") == "unknown":
                    status_str = "UNKNOWN (ack timeout)"
                    self.unknown_events_observed += 1
                    self.pending_unknown = True
                    self.queried_after_unknown = False
                elif payload.get("receipt"):
                    status_str = str(payload["receipt"])
                elif payload.get("status"):
                    status_str = str(payload["status"])

            if self.pending_unknown and ("query" in name or "status" in name or "reconcil" in name):
                self.queried_after_unknown = True
                self.pending_unknown = False
                status_str = f"RECONCILED ({status_str})"

            if journal_id is not None:
                with Journal(self._journal_path) as journal:
                    journal.record(journal_id, {"status": status_str, "latency_ms": ms})

            compact_res = json.dumps(payload, ensure_ascii=False)
            if len(compact_res) > 280:
                compact_res = compact_res[:277] + "..."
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
                cur_step_id: int | None = None
                for skey in ("step_id", "steps_used"):
                    sval = payload.get(skey)
                    if isinstance(sval, (int, float)) and not isinstance(sval, bool):
                        cur_step_id = int(sval)
                        break
                cur_rem = telemetry.get("rem")
                max_ep: int | None = None
                for mkey in ("max_episode_steps", "max_steps"):
                    mval = payload.get(mkey)
                    if isinstance(mval, (int, float)) and not isinstance(mval, bool):
                        max_ep = int(mval)
                        break
                if self.initial_remaining_steps is None:
                    if max_ep is not None and max_ep > 0:
                        self.initial_remaining_steps = max_ep
                    elif cur_rem is not None and cur_step_id is not None:
                        self.initial_remaining_steps = cur_rem + cur_step_id
                    elif cur_rem is not None:
                        self.initial_remaining_steps = cur_rem
                phys_steps = 0
                if isinstance(payload.get("executed_steps"), (int, float)) and not isinstance(payload.get("executed_steps"), bool):
                    phys_steps = max(0, int(payload["executed_steps"]))
                elif isinstance(payload.get("physical_steps"), (int, float)) and not isinstance(payload.get("physical_steps"), bool):
                    phys_steps = max(0, int(payload["physical_steps"]))
                elif cur_step_id is not None and self._last_step_id is not None and cur_step_id >= self._last_step_id:
                    phys_steps = cur_step_id - self._last_step_id
                elif cur_rem is not None and self._last_rem_steps is not None and cur_rem <= self._last_rem_steps:
                    phys_steps = self._last_rem_steps - cur_rem
                self.total_physical_steps += phys_steps
                if cur_step_id is not None:
                    self._last_step_id = cur_step_id
                    telemetry["step_id"] = cur_step_id
                if cur_rem is not None:
                    self._last_rem_steps = cur_rem
                    self.final_remaining_steps = cur_rem
                if phys_steps > 0 or not is_read_only:
                    telemetry["phys_steps"] = phys_steps
                stat_ticks = payload.get("stationary_ticks")
                if isinstance(stat_ticks, (int, float)) and not isinstance(stat_ticks, bool):
                    self.terminal_stationary_ticks = int(stat_ticks)
                    telemetry["stationary_ticks"] = int(stat_ticks)
                if status_str not in ("ok", "committed", "completed", "applied"):
                    err_txt = str(payload.get("reason") or payload.get("detail") or "").strip()
                    if err_txt:
                        telemetry["err"] = err_txt[:160]
            entry = {
                "step": self.call_count,
                "action": name,
                "arguments": recorded_args,
                "state": status_str,
                "latency_ms": ms,
                "non_idempotent": is_non_idempotent,
                "read_only": is_read_only,
                "journal_id": journal_id,
                "result_preview": compact_res,
            }
            # The UI may describe the host reply, separately from a probe's own return value.
            if self._capture_probe_results and isinstance(payload, Mapping):
                fields = ("ok", "status", "reason", "decision", "ee_pos_m", "grasped_object_id",
                          "tracking_error_mm", "missing_evidence", "passed")
                entry["host_result"] = {k: payload[k] for k in fields if k in payload}
            if telemetry:
                entry["telemetry"] = telemetry
            self.trace.append(entry)
            self.journal_entries.append(entry)
            if journal_id is not None:
                self.journal_entries.append(
                    {
                        "step": self.call_count,
                        "action": f"sqlite.journal[{name}]",
                        "state": f"COMMITTED ({status_str})",
                        "latency_ms": 0.0,
                        "non_idempotent": True,
                        "journal_id": journal_id,
                    }
                )
            if self._on_step_event is not None:
                try:
                    self._on_step_event("completed", entry)
                except Exception:  # noqa: BLE001
                    pass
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
                    rec_miss = {
                        "step": step_num_now,
                        "tool": origin,
                        "missing_key": bad_key,
                        "valid_keys": valid_keys,
                        "count": 1,
                    }
                    self._schema_miss_index[mk] = rec_miss
                    self.schema_key_misses.append(rec_miss)

                payload = _wrap_payload_with_output_schema(payload, out_schema, name, _record_schema_miss)
            return payload

        return _invoke


def execute_sandboxed_python(
    source: str,
    proxy: GovernedMCPProxy,
    *,
    entry_fn: str,
    params: Mapping[str, Any],
) -> tuple[Any, str | None]:
    """Execute AST-verified Python policy/probe inside a restricted stdlib-only namespace."""
    ns: dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS)}
    try:
        compiled = compile(source, f"<trax:{entry_fn}>", "exec")
        exec(compiled, ns, ns)  # noqa: S102
        fn = ns.get(entry_fn)
        if not callable(fn):
            return None, f"Entry point `{entry_fn}` not found or not callable"
        code = fn.__code__
        if code.co_argcount >= 2:
            ret = fn(proxy, dict(params))
        else:
            ret = fn(proxy)
        return ret, None
    except ExecutionAbortedError:
        raise
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
