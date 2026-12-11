"""Pure-stdlib Model Context Protocol (MCP) JSON-RPC 2.0 server, persistent client, and inspector.

Zero third-party dependencies and zero hardcoded robot-model or domain assumptions.
- ``McpServer`` implements JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`,
  `resources/list`, `resources/read`) and can be served over HTTP (`/mcp`) or `stdio`.
- ``build_driver_mcp_server`` uses strict dependency inversion: any backend implementing
  ``register_mcp(server, lock)`` registers its own tools, resources, manifest, and URDF.
- ``McpClient`` supports Streamable HTTP (`/mcp`), **persistent bidirectional `stdio`**
  subprocesses (for arbitrary external/unknown robots), and in-process servers.
"""
from __future__ import annotations

import atexit
import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

from .host_driver import SceneHostDriver
from .journal import Journal, digest

MCP_PROTOCOL_VERSION = "2025-03-26"
HARNESS_ONLY_TOOLS = frozenset({"reset_task", "verify_task", "reset_scenario", "verify_outcome", "verify_episode"})


def filter_policy_visible_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return ONLY legal robot/spatial MCP tools, excluding harness-only reset/verify endpoints."""
    return [
        dict(t)
        for t in tools
        if str(t.get("name") or "") not in HARNESS_ONLY_TOOLS
        and not bool((t.get("annotations") or {}).get("traxHarnessOnly"))
    ]


def _utc_hms() -> str:
    return time.strftime("%H:%M:%S", time.gmtime())


@dataclass(frozen=True)
class McpToolSpec:
    """MCP tool descriptor with JSON Schema and transactional annotations."""

    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = False
    idempotent: bool = True
    destructive: bool = False
    requires_reconciliation: bool = False
    initial_observation: bool = False
    output_schema: dict[str, Any] | None = None

    def to_mcp_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.read_only,
                "idempotentHint": self.idempotent,
                "destructiveHint": self.destructive,
                "openWorldHint": False,
                "traxReconciliationRequired": self.requires_reconciliation,
                **({"traxInitialObservation": True} if self.initial_observation else {}),
            },
        }
        if self.output_schema is not None:
            out["outputSchema"] = self.output_schema
        return out


@dataclass(frozen=True)
class McpResourceSpec:
    """MCP resource descriptor (e.g. embodiment manifest, URDF, live state, cameras)."""

    uri: str
    name: str
    description: str
    mime_type: str = "application/json"

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
        }


MCP_CONTRACT_DIGEST_VERSION = 2
_PROSE_SCHEMA_KEYS = frozenset({"description", "title", "examples", "$comment"})


def _strip_schema_prose(node: Any) -> Any:
    if isinstance(node, Mapping):
        out: dict[str, Any] = {}
        for k in sorted(str(key) for key in node.keys()):
            if k in _PROSE_SCHEMA_KEYS:
                continue
            val = node[k]
            if k == "required" and isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                out[k] = sorted(str(x) for x in val)
            else:
                out[k] = _strip_schema_prose(val)
        return out
    if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
        return [_strip_schema_prose(item) for item in node]
    return node


def _canonical_tool_annotations(ann: Any) -> dict[str, Any]:
    raw = ann if isinstance(ann, Mapping) else {}
    init_obs = bool(raw.get("initialObservationHint") or raw.get("traxInitialObservation"))
    return {
        "readOnlyHint": bool(raw.get("readOnlyHint", False)),
        "idempotentHint": bool(raw.get("idempotentHint", True)),
        "destructiveHint": bool(raw.get("destructiveHint", False)),
        "openWorldHint": bool(raw.get("openWorldHint", False)),
        "traxReconciliationRequired": bool(raw.get("traxReconciliationRequired", False)),
        "initialObservationHint": init_obs,
    }


def canonicalize_mcp_tool_contracts(
    tools: Sequence[Mapping[str, Any]],
    *,
    exclude_harness_tools: bool = True,
) -> dict[str, dict[str, Any]]:
    """Return order- and prose-independent structural MCP tool contracts keyed by sorted tool name."""
    by_name: dict[str, dict[str, Any]] = {}
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        name = str(t.get("name") or "").strip()
        if not name:
            continue
        if exclude_harness_tools and (name in HARNESS_ONLY_TOOLS or bool((t.get("annotations") or {}).get("traxHarnessOnly"))):
            continue
        by_name[name] = {
            "name": name,
            "inputSchema": _strip_schema_prose(t.get("inputSchema")) if isinstance(t.get("inputSchema"), Mapping) else None,
            "outputSchema": _strip_schema_prose(t.get("outputSchema")) if isinstance(t.get("outputSchema"), Mapping) else None,
            "annotations": _canonical_tool_annotations(t.get("annotations")),
        }
    return {k: by_name[k] for k in sorted(by_name)}


def compute_legacy_mcp_tools_sha256_v1(
    tools: Sequence[Mapping[str, Any]],
    *,
    exclude_harness_tools: bool = True,
    sort_by_name: bool = False,
) -> str:
    """Read-only recognizer for legacy v1 MCP digests (which omitted outputSchema and depended on list order)."""
    items = [
        {"name": t.get("name"), "schema": t.get("inputSchema"), "ann": t.get("annotations")}
        for t in tools
        if not exclude_harness_tools or str(t.get("name") or "") not in HARNESS_ONLY_TOOLS
    ]
    if sort_by_name:
        items = sorted(items, key=lambda item: str(item.get("name") or ""))
    return digest(items)


def compute_mcp_tools_sha256(
    tools: Sequence[Mapping[str, Any]],
    *,
    exclude_harness_tools: bool = True,
) -> str:
    """Compute a versioned, order- and prose-independent SHA-256 contract digest over input+output+annotations."""
    contracts = canonicalize_mcp_tool_contracts(tools, exclude_harness_tools=exclude_harness_tools)
    return digest({"version": MCP_CONTRACT_DIGEST_VERSION, "tools": [contracts[k] for k in sorted(contracts)]})


def _schema_type_set(sch: Any) -> set[str] | None:
    if not isinstance(sch, Mapping) or "type" not in sch:
        return None
    st = sch["type"]
    if isinstance(st, str):
        return {st}
    if isinstance(st, Sequence) and not isinstance(st, (str, bytes)):
        return {str(x) for x in st}
    return None


def _type_set_accepts(superset: set[str] | None, subset: set[str] | None) -> bool:
    if superset is None:
        return True
    if subset is None:
        return False
    eff_super = set(superset) | ({"integer"} if "number" in superset else set())
    return subset.issubset(eff_super)


def _compare_output_subschema(path: str, exp_sch: Any, live_sch: Any, reasons: list[str], extensions: list[str]) -> None:
    if not isinstance(exp_sch, Mapping):
        return
    if not isinstance(live_sch, Mapping):
        reasons.append(f"removed_output_schema:{path}")
        return
    exp_t, live_t = _schema_type_set(exp_sch), _schema_type_set(live_sch)
    if exp_t is not None and not _type_set_accepts(exp_t, live_t):
        reasons.append(f"incompatible_output_type:{path}: expected {sorted(exp_t)}, live {sorted(live_t) if live_t else 'untyped'}")
        return
    exp_enum = exp_sch.get("enum")
    live_enum = live_sch.get("enum")
    if isinstance(exp_enum, Sequence) and not isinstance(exp_enum, (str, bytes)):
        if not (isinstance(live_enum, Sequence) and not isinstance(live_enum, (str, bytes)) and set(live_enum).issubset(set(exp_enum))):
            reasons.append(f"widened_or_removed_output_enum:{path}")
    exp_req = set(str(r) for r in (exp_sch.get("required") or ()))
    live_req = set(str(r) for r in (live_sch.get("required") or ()))
    for r_miss in sorted(exp_req - live_req):
        reasons.append(f"dropped_required_output_field:{path}.{r_miss}")
    exp_props = exp_sch.get("properties") if isinstance(exp_sch.get("properties"), Mapping) else {}
    live_props = live_sch.get("properties") if isinstance(live_sch.get("properties"), Mapping) else {}
    for pk in sorted(exp_props.keys()):
        if pk not in live_props:
            reasons.append(f"removed_output_field:{path}.{pk}")
        else:
            _compare_output_subschema(f"{path}.{pk}", exp_props[pk], live_props[pk], reasons, extensions)
    for extra_k in sorted(set(live_props.keys()) - set(exp_props.keys())):
        extensions.append(f"added_output_field:{path}.{extra_k}")
    if isinstance(exp_sch.get("items"), Mapping):
        _compare_output_subschema(f"{path}[]", exp_sch["items"], live_sch.get("items"), reasons, extensions)


def _compare_input_subschema(tool_name: str, exp_in: Any, live_in: Any, reasons: list[str], extensions: list[str]) -> None:
    exp_m = exp_in if isinstance(exp_in, Mapping) else {}
    live_m = live_in if isinstance(live_in, Mapping) else {}
    exp_req = set(str(r) for r in (exp_m.get("required") or ()))
    live_req = set(str(r) for r in (live_m.get("required") or ()))
    for new_req in sorted(live_req - exp_req):
        reasons.append(f"added_required_input:{tool_name}.{new_req}")
    exp_props = exp_m.get("properties") if isinstance(exp_m.get("properties"), Mapping) else {}
    live_props = live_m.get("properties") if isinstance(live_m.get("properties"), Mapping) else {}
    for pk in sorted(exp_props.keys()):
        if pk not in live_props:
            if live_m.get("additionalProperties") is not True:
                reasons.append(f"removed_input_property:{tool_name}.{pk}")
            continue
        ep, lp = exp_props[pk], live_props[pk]
        exp_t, live_t = _schema_type_set(ep), _schema_type_set(lp)
        if exp_t is not None and not _type_set_accepts(live_t, exp_t):
            reasons.append(f"incompatible_input_type:{tool_name}.{pk}: expected {sorted(exp_t)}, live {sorted(live_t) if live_t else 'any'}")
        exp_enum = ep.get("enum") if isinstance(ep, Mapping) else None
        live_enum = lp.get("enum") if isinstance(lp, Mapping) else None
        if isinstance(exp_enum, Sequence) and not isinstance(exp_enum, (str, bytes)) and isinstance(live_enum, Sequence) and not isinstance(live_enum, (str, bytes)):
            if not set(exp_enum).issubset(set(live_enum)):
                reasons.append(f"narrowed_input_enum:{tool_name}.{pk}")
            elif set(live_enum) - set(exp_enum):
                extensions.append(f"widened_input_enum:{tool_name}.{pk}")
    for extra_k in sorted(set(live_props.keys()) - set(exp_props.keys()) - (live_req - exp_req)):
        extensions.append(f"added_optional_input:{tool_name}.{extra_k}")


def check_mcp_contract_compatibility(
    expected: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    live_tools: Sequence[Mapping[str, Any]],
    *,
    expected_sha: str = "",
    expected_version: int | None = None,
    exclude_harness_tools: bool = True,
) -> dict[str, Any]:
    """Verify live MCP tools against a frozen v2 contract or read-only legacy v1 SHA before policy dispatch."""
    live_contracts = canonicalize_mcp_tool_contracts(live_tools, exclude_harness_tools=exclude_harness_tools)
    live_sha = compute_mcp_tools_sha256(live_tools, exclude_harness_tools=exclude_harness_tools)
    exp_contracts: Mapping[str, Any] | None = None
    exp_ver = expected_version
    exp_s = str(expected_sha or "").strip()
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        exp_contracts = canonicalize_mcp_tool_contracts(expected, exclude_harness_tools=exclude_harness_tools)
        exp_s = exp_s or compute_mcp_tools_sha256(expected, exclude_harness_tools=exclude_harness_tools)
        exp_ver = exp_ver or MCP_CONTRACT_DIGEST_VERSION
    elif isinstance(expected, Mapping):
        if "mcp_tool_contracts" in expected and isinstance(expected.get("mcp_tool_contracts"), Mapping) and expected["mcp_tool_contracts"]:
            exp_contracts = expected["mcp_tool_contracts"]
        elif all(isinstance(v, Mapping) and ("inputSchema" in v or "outputSchema" in v) for v in expected.values()) and expected:
            exp_contracts = expected
        exp_s = exp_s or str(expected.get("mcp_tools_sha256") or "").strip()
        if exp_ver is None and expected.get("mcp_contract_version") is not None:
            exp_ver = int(expected["mcp_contract_version"])

    def _sha_eq(a: str, b: str) -> bool:
        if not a or not b:
            return False
        n = min(len(a), len(b))
        return n >= 12 and a[:n] == b[:n]

    if exp_s and _sha_eq(exp_s, live_sha):
        return {"compatible": True, "mode": "exact_v2", "live_sha256": live_sha, "reasons": [], "extensions": []}

    if exp_contracts:
        reasons: list[str] = []
        extensions: list[str] = []
        for tname in sorted(exp_contracts.keys()):
            if tname not in live_contracts:
                reasons.append(f"missing_tool:{tname}")
                continue
            ec, lc = exp_contracts[tname], live_contracts[tname]
            ea = ec.get("annotations") if isinstance(ec.get("annotations"), Mapping) else {}
            la = lc.get("annotations") if isinstance(lc.get("annotations"), Mapping) else {}
            if ea.get("readOnlyHint") and not la.get("readOnlyHint"):
                reasons.append(f"weakened_readonly_annotation:{tname}")
            if ea.get("idempotentHint", True) and not la.get("idempotentHint", True):
                reasons.append(f"weakened_idempotent_annotation:{tname}")
            if bool(ea.get("traxReconciliationRequired")) != bool(la.get("traxReconciliationRequired")):
                reasons.append(f"changed_reconciliation_annotation:{tname}")
            _compare_input_subschema(tname, ec.get("inputSchema"), lc.get("inputSchema"), reasons, extensions)
            if isinstance(ec.get("outputSchema"), Mapping) and ec.get("outputSchema"):
                _compare_output_subschema(tname, ec.get("outputSchema"), lc.get("outputSchema"), reasons, extensions)
        for extra_tool in sorted(set(live_contracts.keys()) - set(exp_contracts.keys())):
            extra_ann = (live_contracts[extra_tool].get("annotations") or {}) if isinstance(live_contracts.get(extra_tool), Mapping) else {}
            if extra_ann.get("readOnlyHint") is True:
                extensions.append(f"added_optional_readonly_tool:{extra_tool}")
            else:
                reasons.append(f"added_actuation_tool:{extra_tool}")
        if not reasons:
            return {
                "compatible": True,
                "mode": "compatible_extension" if extensions else "structural_v2",
                "live_sha256": live_sha,
                "reasons": [],
                "extensions": extensions,
            }
        return {"compatible": False, "mode": "incompatible", "live_sha256": live_sha, "reasons": reasons, "extensions": extensions}

    if exp_s:
        v1_exact = compute_legacy_mcp_tools_sha256_v1(live_tools, exclude_harness_tools=exclude_harness_tools, sort_by_name=False)
        v1_sorted = compute_legacy_mcp_tools_sha256_v1(live_tools, exclude_harness_tools=exclude_harness_tools, sort_by_name=True)
        if (exp_ver in (None, 1)) and (_sha_eq(exp_s, v1_exact) or _sha_eq(exp_s, v1_sorted)):
            return {
                "compatible": False,
                "mode": "legacy_v1_unpinned_output",
                "legacy_v1_input_compatible": True,
                "live_sha256": live_sha,
                "reasons": [
                    f"legacy_v1_unpinned_output_schema: frozen v1 digest {exp_s[:16]!r} matches input+annotations "
                    f"but did not pin outputSchema (target v2={live_sha[:16]!r})"
                ],
                "extensions": [],
            }
        return {
            "compatible": False,
            "mode": "legacy_v1_mismatch" if exp_ver in (None, 1) else "sha_mismatch",
            "legacy_v1_input_compatible": False,
            "live_sha256": live_sha,
            "reasons": [f"mcp_tools_sha256: expected {exp_s[:16]!r}, post-reset live {live_sha[:16]!r}"],
            "extensions": [],
        }
    return {"compatible": True, "mode": "unconstrained", "live_sha256": live_sha, "reasons": [], "extensions": []}


def _matches_json_type(val: Any, tname: str) -> bool:
    if tname == "null":
        return val is None
    if tname == "boolean":
        return isinstance(val, bool)
    if tname == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if tname == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    if tname == "string":
        return isinstance(val, str)
    if tname == "object":
        return isinstance(val, Mapping)
    if tname == "array":
        return isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray))
    return True


def _validate_output_node(val: Any, schema: Mapping[str, Any], path: str) -> str | None:
    for comb_key in ("anyOf", "oneOf"):
        opts = schema.get(comb_key)
        if isinstance(opts, Sequence) and not isinstance(opts, (str, bytes)) and opts:
            errs = [_validate_output_node(val, opt, path) for opt in opts if isinstance(opt, Mapping)]
            if any(e is None for e in errs):
                break
            return f"{path}: value {val!r} failed {comb_key} ({errs[0]})"
    if isinstance(schema.get("allOf"), Sequence) and not isinstance(schema.get("allOf"), (str, bytes)):
        for sub in schema["allOf"]:
            if isinstance(sub, Mapping):
                err = _validate_output_node(val, sub, path)
                if err is not None:
                    return err
    if "const" in schema and val != schema["const"]:
        return f"{path}: expected const {schema['const']!r}, got {val!r}"
    stype = schema.get("type")
    allowed_types = (
        [stype]
        if isinstance(stype, str)
        else ([str(x) for x in stype] if isinstance(stype, Sequence) and not isinstance(stype, (str, bytes)) else [])
    )
    if allowed_types and not any(_matches_json_type(val, tn) for tn in allowed_types):
        return f"{path}: expected type {allowed_types}, got {type(val).__name__} ({val!r})"
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)):
        if not (val is None and "null" in allowed_types and None not in enum_vals) and val not in enum_vals:
            return f"{path}: value {val!r} not in declared enum {list(enum_vals)}"
    if isinstance(val, Mapping):
        req = schema.get("required")
        if isinstance(req, Sequence) and not isinstance(req, (str, bytes)):
            missing = [str(k) for k in req if str(k) not in val]
            if missing:
                return f"{path}: missing required output field(s) {missing}"
        props = schema.get("properties")
        if isinstance(props, Mapping):
            for pk, p_sch in props.items():
                if pk in val and isinstance(p_sch, Mapping):
                    err = _validate_output_node(val[pk], p_sch, f"{path}.{pk}")
                    if err is not None:
                        return err
    elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        items_sch = schema.get("items")
        if isinstance(items_sch, Mapping):
            for idx, item in enumerate(val):
                err = _validate_output_node(item, items_sch, f"{path}[{idx}]")
                if err is not None:
                    return err
        elif isinstance(items_sch, Sequence) and not isinstance(items_sch, (str, bytes)):
            for idx, sub_s in enumerate(items_sch):
                if idx < len(val) and isinstance(sub_s, Mapping):
                    err = _validate_output_node(val[idx], sub_s, f"{path}[{idx}]")
                    if err is not None:
                        return err
    return None


def validate_mcp_tool_output(
    tool_name: str,
    output_schema: Mapping[str, Any] | None,
    payload: Any,
) -> str | None:
    """Validate an MCP tool return payload against its declared JSON-Schema `outputSchema` (`None` if undeclared)."""
    if not isinstance(output_schema, Mapping) or not output_schema:
        return None
    err = _validate_output_node(payload, output_schema, f"{tool_name}.output")
    return None if err is None else f"MCP output contract violation on `{tool_name}`: {err}"


def reconciled_command_status(payload: Any, command_id: str) -> str | None:
    """Read a terminal command outcome from a status query tied to the dispatched id.

    The response must name this command. A missing id, a different id, or ``found: false``
    does not lift the veto. A non-terminal field such as ``in_flight`` or ``not_found``
    does not cancel a definite field on the same receipt (``receipt: reconciled``).
    """
    if not isinstance(payload, Mapping) or payload.get("command_id") != command_id or payload.get("found") is False:
        return None
    ledger = payload.get("ledger")
    sources = [payload]
    if isinstance(ledger, Mapping):
        if ledger.get("command_id", command_id) != command_id or ledger.get("found") is False:
            return None
        sources.append(ledger)
    terminal = {"done", "settled", "completed", "committed", "reconciled", "executed",
                "limit_refusal", "refused", "aborted", "failed", "cancelled", "canceled", "rejected",
                "not_executed", "not_dispatched", "halted_contact", "hard_guard_aborted", "partial_halt", "stopped"}
    outcome = None
    for source in sources:
        if source.get("requires_reconciliation") is True:
            return None
        if source.get("committed") is True:
            outcome = "committed"
        for key in ("receipt", "ledger_state", "command_status", "state", "status"):
            if key not in source:
                continue
            value = source[key]
            if key == "status" and value == "ok":
                continue  # Success of the lookup alone says nothing about the command.
            if isinstance(value, str) and value.strip().lower() in terminal:
                outcome = value.strip().lower()
    return outcome


def validate_mcp_tool_arguments(
    tool_name: str,
    input_schema: Mapping[str, Any] | None,
    arguments: Mapping[str, Any] | None,
) -> str | None:
    """Validate MCP tool keyword arguments against JSON Schema `properties` and `enum` constraints (fail-closed)."""
    if not isinstance(input_schema, Mapping):
        return None
    props = input_schema.get("properties")
    if not isinstance(props, Mapping):
        return None
    args_map = arguments if isinstance(arguments, Mapping) else {}
    if input_schema.get("additionalProperties") is not True:
        unknown = sorted(str(k) for k in args_map.keys() if str(k) not in props)
        if unknown:
            valid = sorted(str(k) for k in props.keys())
            return f"Unknown argument(s) {unknown} for MCP tool `{tool_name}` (valid arguments: {valid})"
    for key, val in args_map.items():
        k_str = str(key)
        prop_schema = props.get(k_str)
        if not isinstance(prop_schema, Mapping):
            continue
        if prop_schema.get("type") == "array" and ("minItems" in prop_schema or "maxItems" in prop_schema):
            lo, hi = prop_schema.get("minItems"), prop_schema.get("maxItems")
            if (not _matches_json_type(val, "array") or (lo is not None and len(val) < lo)
                    or (hi is not None and len(val) > hi)):
                shape = f"exactly {lo}" if lo == hi else f"between {lo or 0} and {hi if hi is not None else 'unbounded'}"
                return f"{tool_name}.{k_str}: expected an array with {shape} items"
            err = _validate_output_node(val, prop_schema, f"{tool_name}.{k_str}")
            if err:
                return err
        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)):
            if val is None:
                stype = prop_schema.get("type")
                allows_null = (
                    stype == "null"
                    or (isinstance(stype, Sequence) and not isinstance(stype, (str, bytes)) and "null" in stype)
                )
                if allows_null:
                    continue
            if val not in enum_vals:
                return (
                    f"Invalid value {val!r} for argument `{k_str}` of MCP tool `{tool_name}` "
                    f"(allowed: {list(enum_vals)})"
                )
    return None


def _short_schema_type(prop_schema: Any) -> str:
    if not isinstance(prop_schema, Mapping):
        return "any"
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)) and len(enum_vals) > 0:
        shown = [json.dumps(v) for v in enum_vals[:6]]
        if len(enum_vals) > 6:
            shown.append(f"...+{len(enum_vals) - 6}")
        return "|".join(shown)
    stype = prop_schema.get("type")
    if isinstance(stype, str):
        if stype == "array":
            items = prop_schema.get("items")
            if isinstance(items, Mapping) and isinstance(items.get("type"), str):
                return f"list[{items['type']}]"
            return "list"
        return stype
    if isinstance(stype, Sequence) and not isinstance(stype, (str, bytes)):
        return "|".join(str(x) for x in stype)
    return "any"


def format_mcp_tool_signatures(
    tools: Sequence[Mapping[str, Any]],
    *,
    receiver: str = "sdk",
    include_optional: bool = True,
    max_optional: int | None = None,
) -> str:
    """Auto-render compact one-line `<receiver>.<tool>(req1=..., [opt1=?])` signatures from live MCP schemas."""
    recv = str(receiver or "sdk").strip() or "sdk"
    lines: list[str] = []
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        name = str(t.get("name") or "").strip()
        if not name:
            continue
        in_sch = t.get("inputSchema") if isinstance(t.get("inputSchema"), Mapping) else {}
        props = in_sch.get("properties") if isinstance(in_sch.get("properties"), Mapping) else {}
        req_raw = [str(r) for r in (in_sch.get("required") or []) if str(r)]
        req_set = set(req_raw)
        raw_opt_keys = [str(k) for k in props.keys() if str(k) not in req_set]
        priority_safety_keys = {"grip", "dry_run", "guard_mode", "preset", "command_id"}

        def _opt_priority(key_name: str) -> int:
            ps_k = props.get(key_name)
            has_enum = (
                isinstance(ps_k, Mapping)
                and isinstance(ps_k.get("enum"), Sequence)
                and not isinstance(ps_k.get("enum"), (str, bytes))
                and len(ps_k.get("enum")) > 0
            )
            if has_enum:
                return 0
            if key_name in priority_safety_keys:
                return 1
            return 2

        opt_keys = sorted(raw_opt_keys, key=_opt_priority)
        parts: list[str] = [f"{r}=<{_short_schema_type(props.get(r))}>" for r in req_raw]
        if include_optional and opt_keys:
            cap = len(opt_keys) if max_optional is None else max(1, int(max_optional))
            shown: list[str] = []
            for k in opt_keys[:cap]:
                ps = props.get(k)
                if isinstance(ps, Mapping) and isinstance(ps.get("enum"), Sequence) and not isinstance(ps.get("enum"), (str, bytes)):
                    shown.append(f"{k}=<{_short_schema_type(ps)}>")
                else:
                    shown.append(f"{k}=?")
            if len(opt_keys) > cap:
                shown.append(f"...+{len(opt_keys) - cap}")
            parts.append("[" + ", ".join(shown) + "]")
        ann = t.get("annotations") if isinstance(t.get("annotations"), Mapping) else {}
        tags: list[str] = []
        if ann.get("readOnlyHint"):
            tags.append("read-only")
        if ann.get("idempotentHint") is False or ann.get("destructiveHint"):
            tags.append("journaled")
        tag_s = f"  # {', '.join(tags)}" if tags else ""
        lines.append(f"- `{recv}.{name}({', '.join(parts)})`{tag_s}")
    return "\n".join(lines)


class McpServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server for embodiment tools and resources."""

    def __init__(
        self,
        name: str,
        version: str = "0.4.0",
        *,
        embodiment_meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.version = version
        self.embodiment_meta = dict(embodiment_meta or {})
        self._tools: dict[str, tuple[McpToolSpec, Callable[[dict[str, Any]], Any]]] = {}
        self._resources: dict[str, tuple[McpResourceSpec, Callable[[], tuple[str, bytes | str]]]] = {}

    def set_embodiment_meta(self, meta: Mapping[str, Any]) -> None:
        self.embodiment_meta.update(dict(meta))

    def register_tool(self, spec: McpToolSpec, handler: Callable[[dict[str, Any]], Any]) -> None:
        self._tools[spec.name] = (spec, handler)

    def register_resource(
        self,
        spec: McpResourceSpec,
        reader: Callable[[], tuple[str, bytes | str]],
    ) -> None:
        self._resources[spec.uri] = (spec, reader)

    def server_info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "protocolVersion": MCP_PROTOCOL_VERSION,
            **self.embodiment_meta,
        }

    def list_tools_dicts(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_dict() for spec, _ in self._tools.values()]

    def list_resources_dicts(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_dict() for spec, _ in self._resources.values()]

    def handle_rpc(self, req: Mapping[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = str(req.get("method") or "")
        params = req.get("params") or {}
        if not isinstance(params, Mapping):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params (expected object)"},
            }

        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": False},
                        },
                        "serverInfo": self.server_info(),
                    },
                }

            if method in ("notifications/initialized", "ping"):
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": self.list_tools_dicts()},
                }

            if method == "tools/call":
                tool_name = str(params.get("name") or "")
                arguments = dict(params.get("arguments") or {})
                if tool_name not in self._tools:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown MCP tool: {tool_name}"},
                    }
                spec, handler = self._tools[tool_name]
                arg_err = validate_mcp_tool_arguments(tool_name, spec.input_schema, arguments)
                if arg_err is not None:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": arg_err},
                    }
                out = handler(arguments)
                out_err = validate_mcp_tool_output(tool_name, spec.output_schema, out)
                if out_err is not None:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {
                            "code": -32603,
                            "message": out_err,
                            "data": {"kind": "mcp_output_contract_violation", "tool": tool_name},
                        },
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                        "structuredContent": out,
                        "isError": False,
                    },
                }

            if method == "resources/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"resources": self.list_resources_dicts()},
                }

            if method == "resources/read":
                uri = str(params.get("uri") or "")
                res_entry = self._resources.get(uri) or (self._resources.get("sira://" + uri[7:]) if uri.startswith("trax://") else None)
                if res_entry is None:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown MCP resource: {uri}"},
                    }
                _, reader = res_entry
                mime, payload = reader()
                if isinstance(payload, bytes):
                    content_item = {
                        "uri": uri,
                        "mimeType": mime,
                        "blob": base64.b64encode(payload).decode("ascii"),
                    }
                else:
                    content_item = {
                        "uri": uri,
                        "mimeType": mime,
                        "text": str(payload),
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"contents": [content_item]},
                }

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> None:
        """Run a persistent newline-delimited JSON-RPC 2.0 loop over stdin/stdout."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            else:
                if not isinstance(req, Mapping):
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid JSON-RPC request"},
                    }
                else:
                    resp = self.handle_rpc(req)
                    # JSON-RPC 2.0 notifications omit id and expect no reply
                    if "id" not in req:
                        continue
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def _locked_call(lock: threading.RLock | threading.Lock, fn: Callable[[], Any]) -> Any:
    with lock:
        return fn()


def _register_camera_resources(server: McpServer, driver: SceneHostDriver, authority: str) -> None:
    for cam in driver.list_cameras():
        cam_name = str(cam)

        def _make_cam_reader(c: str) -> Callable[[], tuple[str, bytes | str]]:
            def _read() -> tuple[str, bytes | str]:
                img = driver.fetch_camera_image(c)
                if img is None:
                    return ("text/plain", f"Camera {c} unavailable")
                return (img[1], img[0])

            return _read

        server.register_resource(
            McpResourceSpec(
                uri=f"sira://cameras/{cam_name}",
                name=f"Camera: {cam_name}",
                description=f"Live rendered camera frame from {authority} ({cam_name}).",
                mime_type="image/jpeg",
            ),
            _make_cam_reader(cam_name),
        )


def build_driver_mcp_server(
    driver: SceneHostDriver,
    lock: threading.RLock | threading.Lock | None = None,
) -> McpServer:
    """Expose any SIRA `SceneHostDriver` as an MCP server via dependency inversion.

    Any backend plugin implementing ``register_mcp(server, lock)`` owns and registers
    its own tools, resources, embodiment manifest, and URDF. Legacy drivers without
    ``register_mcp`` receive generic contract-reflective discovery & scene tools only.
    """
    guard = lock if lock is not None else threading.RLock()
    cap = None
    try:
        cap = driver.discover_capabilities(allow_busy=True)
    except Exception:  # noqa: BLE001
        cap = None
    disc = cap.discovered if cap else None
    authority = disc.execution_authority if disc else driver.driver_name

    srv = McpServer(
        name=f"trax-mcp-{authority}",
        version="0.4.0",
        embodiment_meta={
            "execution_authority": authority,
            "perception_owner": disc.perception_owner if disc else "host",
            "evidence_source": driver.evidence_source,
            "driver": driver.driver_name,
            "sdk_contract_sha256": (disc.sdk_contract_sha256 if disc else "")[:16],
        },
    )
    srv.bound_driver = driver  # type: ignore[attr-defined]

    # Preferred plugin path: backend registers its own tools, resources, manifest, and URDF.
    if hasattr(driver, "register_mcp") and callable(getattr(driver, "register_mcp")):
        driver.register_mcp(srv, guard)  # type: ignore[attr-defined]
        if hasattr(driver, "embodiment_manifest") and callable(getattr(driver, "embodiment_manifest")):
            manifest = driver.embodiment_manifest()  # type: ignore[attr-defined]
            manifest_dict = manifest.to_dict() if hasattr(manifest, "to_dict") else dict(manifest)
            srv.set_embodiment_meta(
                {
                    "embodiment_id": manifest_dict.get("embodiment_id", authority),
                    "urdf_uri": manifest_dict.get("urdf_uri"),
                    "urdf_sha256": manifest_dict.get("urdf_sha256", ""),
                    "mesh_base_url": manifest_dict.get("mesh_base_url"),
                }
            )
            if "sira://embodiment/manifest" not in srv._resources:
                srv.register_resource(
                    McpResourceSpec(
                        uri="sira://embodiment/manifest",
                        name="Embodiment Manifest",
                        description="Authoritative backend-owned embodiment metadata, URDF digest, and physics notes.",
                        mime_type="application/json",
                    ),
                    lambda m=manifest_dict: ("application/json", json.dumps(m, indent=2)),
                )
        _register_camera_resources(srv, driver, authority)
        return srv

    # Generic fallback for legacy drivers that only implement SceneHostDriver
    srv.register_tool(
        McpToolSpec(
            name="observe_scene",
            description="Read authoritative host-owned scene observation snapshot.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            read_only=True,
            idempotent=True,
        ),
        lambda args: driver.observe_scene().raw_snapshot or driver.observe_scene().to_dict(),
    )
    srv.register_tool(
        McpToolSpec(
            name="discover_capabilities",
            description="Query host execution authority, perception owner, allowed methods, and contract digest.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            read_only=True,
            idempotent=True,
        ),
        lambda args: driver.discover_capabilities(allow_busy=True).to_dict(),
    )
    srv.register_tool(
        McpToolSpec(
            name="reset_scenario",
            description="Reset host environment to a named scenario preset.",
            input_schema={
                "type": "object",
                "properties": {"preset": {"type": "string", "default": "default"}},
            },
            read_only=False,
            idempotent=True,
        ),
        lambda args: _locked_call(guard, lambda: driver.reset_scenario({"preset": str(args.get("preset") or "default")})),
    )
    srv.register_resource(
        McpResourceSpec(
            uri="sira://scene/state",
            name="Live Authoritative Scene Snapshot",
            description="Current host-owned scene observation JSON.",
            mime_type="application/json",
        ),
        lambda: ("application/json", json.dumps(driver.observe_scene().raw_snapshot or driver.observe_scene().to_dict(), indent=2)),
    )
    srv.register_resource(
        McpResourceSpec(
            uri="sira://capabilities/contract",
            name="Host Capability Contract",
            description="Authoritative capability discovery receipt and SHA-256 contract digest.",
            mime_type="application/json",
        ),
        lambda: ("application/json", json.dumps(driver.discover_capabilities(allow_busy=True).to_dict(), indent=2)),
    )
    _register_camera_resources(srv, driver, authority)
    return srv


def _compact_schema_shape(
    schema: Mapping[str, Any], depth: int = 0, _seen: dict[str, str] | None = None, _path: str = "",
) -> Any:
    """Render a concise structural key/type map from an MCP JSON Schema for prompt grounding."""
    seen = {} if _seen is None else _seen
    stype = schema.get("type")

    def _is_object_type(value: Any) -> bool:
        return value == "object" or (isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and "object" in value)

    props = schema.get("properties")
    if _is_object_type(stype) and isinstance(props, Mapping):
        if depth >= 4:
            return "object"
        rendered = {
            str(k): _compact_schema_shape(v, depth + 1, seen, f"{_path}.{k}" if _path else str(k)) if isinstance(v, Mapping) else "any"
            for k, v in props.items()
        }
        if depth >= 1 and len(props) >= 24:
            sig = json.dumps(rendered, sort_keys=True, ensure_ascii=False)
            if sig in seen:
                return f"<same_schema_as:{seen[sig]}>"
            seen[sig] = _path
        return rendered
    values = schema.get("additionalProperties")
    if _is_object_type(stype) and isinstance(values, Mapping) and depth < 3:
        return {"*": _compact_schema_shape(values, depth + 1, seen, f"{_path}.*" if _path else "*")}
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, Sequence) and not isinstance(enum_vals, (str, bytes)) and 0 < len(enum_vals) <= 3:
        desc = str(schema.get("description") or "").strip()
        vals = "|".join("null" if v is None else json.dumps(v) for v in enum_vals)
        return f"{vals} ({desc})" if desc else vals
    if isinstance(stype, list) and all(isinstance(t, str) for t in stype):
        return "|".join(stype)
    if stype == "array":
        items = schema.get("items")
        if isinstance(items, Mapping):
            if _is_object_type(items.get("type")) and isinstance(items.get("properties"), Mapping):
                return [_compact_schema_shape(items, depth + 1, seen, f"{_path}[]")]
            return f"array<{items.get('type', 'any')}>"
        return "array"
    return stype if isinstance(stype, str) else "any"


def format_mcp_tools_for_prompt(
    tools: Sequence[Mapping[str, Any]], *, compact: bool = False, full_tools: Sequence[str] = (),
) -> str:
    """Format dynamically discovered MCP tools/list schemas into a compact LLM grounding contract."""
    full_set = {str(x) for x in full_tools if x}
    lines = ["DYNAMICALLY DISCOVERED MCP TOOLS (`tools/list`" + (", compact repair view" if compact else "") + "):"]
    for t in tools:
        ann = t.get("annotations") or {}
        tags = ([*(["read-only"] if ann.get("readOnlyHint") else []), *(["NON-IDEMPOTENT/JOURNALED"] if ann.get("idempotentHint") is False else []), *(["destructive"] if ann.get("destructiveHint") else [])])
        tag_str, name, in_schema, out_schema = (f" [{', '.join(tags)}]" if tags else ""), str(t.get("name") or ""), (t.get("inputSchema") or {}), t.get("outputSchema")
        if compact and name not in full_set:
            req = set(in_schema.get("required") or ()) if isinstance(in_schema, Mapping) else set()
            props = (in_schema.get("properties") or {}) if isinstance(in_schema, Mapping) else {}
            arg_parts: list[str] = []
            for k, v in props.items():
                if not isinstance(v, Mapping): arg_parts.append(str(k)); continue
                ev = v.get("enum")
                st = "|".join("null" if x is None else json.dumps(x) for x in ev) if (isinstance(ev, Sequence) and not isinstance(ev, (str, bytes)) and 0 < len(ev) <= 6) else _compact_schema_shape(v, depth=3)
                if isinstance(st, (dict, list)): st = json.dumps(st, ensure_ascii=False, separators=(",", ":"))
                arg_parts.append(f"{k}{'*' if k in req else ''}:{st}")
            ret_keys = list((out_schema.get("properties") or {}).keys()) if isinstance(out_schema, Mapping) else []
            lines.append(f"- `{name}`{tag_str}({', '.join(arg_parts)})" + (f" -> {{{','.join(ret_keys)}}}" if ret_keys else ""))
            continue
        ret_str = f" | returns={json.dumps(_compact_schema_shape(out_schema), ensure_ascii=False)}" if (isinstance(out_schema, Mapping) and out_schema) else ""
        lines.append(f"- `{name}`{tag_str}: {t.get('description', '')} | schema={json.dumps(in_schema, ensure_ascii=False)}{ret_str}")
    return "\n".join(lines)


class _PersistentStdioSession:
    """Persistent bidirectional newline-delimited JSON-RPC 2.0 subprocess session."""

    def __init__(self, command: Sequence[str]) -> None:
        self.command = [str(c) for c in command]
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._stdout_q: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        self._stdout_q = queue.Queue()
        self._stderr_lines = []
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        proc = self._proc

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    self._stdout_q.put(line)
            finally:
                self._stdout_q.put(None)

        def _read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                self._stderr_lines.append(line.rstrip())
                if len(self._stderr_lines) > 40:
                    self._stderr_lines = self._stderr_lines[-40:]

        self._reader_thread = threading.Thread(target=_read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()
        return proc

    def send_rpc(self, req_obj: Mapping[str, Any], *, timeout_s: float) -> dict[str, Any]:
        req_id = req_obj.get("id")
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None
            try:
                proc.stdin.write(json.dumps(req_obj, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except BrokenPipeError as exc:
                err_tail = "\n".join(self._stderr_lines[-8:])
                self.close()
                raise RuntimeError(f"Stdio MCP process terminated unexpectedly: {err_tail}") from exc

            deadline = time.monotonic() + max(0.5, float(timeout_s))
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    err_tail = "\n".join(self._stderr_lines[-8:])
                    raise TimeoutError(
                        f"Stdio MCP RPC `{req_obj.get('method')}` timed out after {timeout_s:.1f}s. stderr={err_tail}"
                    )
                try:
                    line = self._stdout_q.get(timeout=min(rem, 0.25))
                except queue.Empty:
                    if proc.poll() is not None:
                        err_tail = "\n".join(self._stderr_lines[-8:])
                        rc = proc.returncode
                        self.close()
                        raise RuntimeError(f"Stdio MCP server exited (rc={rc}): {err_tail}")
                    continue

                if line is None:
                    err_tail = "\n".join(self._stderr_lines[-8:])
                    rc = proc.poll()
                    self.close()
                    raise RuntimeError(f"Stdio MCP server closed stdout (rc={rc}): {err_tail}")

                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except ValueError:
                    # Ignore non-JSON diagnostic log lines emitted on stdout
                    continue
                if isinstance(msg, dict) and (req_id is None or msg.get("id") == req_id):
                    return msg

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:  # noqa: BLE001
                    pass


class McpClient:
    """Pure-stdlib MCP JSON-RPC 2.0 client supporting HTTP (`/mcp`), persistent `stdio`, and local servers."""

    def __init__(
        self,
        *,
        transport: str = "http",
        url: str | None = None,
        command: Sequence[str] | None = None,
        local_server: McpServer | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.transport = transport
        self.url = (url or "").strip()
        self.command = list(command or [])
        self.local_server = local_server
        self.timeout_s = timeout_s
        self._seq = 0
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._stdio_session: _PersistentStdioSession | None = (
            _PersistentStdioSession(self.command) if transport == "stdio" and self.command else None
        )
        if self._stdio_session is not None:
            atexit.register(self.close)

    def __enter__(self) -> McpClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._stdio_session is not None:
            self._stdio_session.close()

    def _next_id(self) -> int:
        self._seq += 1
        return self._seq

    def rpc(self, method: str, params: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], float]:
        """Send one JSON-RPC 2.0 request and return (raw_request, raw_response, latency_ms)."""
        req_obj: dict[str, Any] = {"jsonrpc": "2.0", "id": self._next_id(), "method": method}
        if params is not None:
            req_obj["params"] = dict(params)
        t0 = time.monotonic()

        if self.transport == "local":
            if self.local_server is None:
                raise RuntimeError("Local MCP server is not bound")
            resp_obj = self.local_server.handle_rpc(req_obj)
        elif self.transport == "http":
            if not self.url:
                raise ValueError("HTTP MCP transport requires a target URL (e.g. http://127.0.0.1:8880/mcp)")
            raw = json.dumps(req_obj).encode("utf-8")
            http_req = urllib.request.Request(
                self.url,
                data=raw,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                method="POST",
            )
            body = ""
            for attempt, delay_s in enumerate((0.6, 1.5, 3.0, 0.0)):
                try:
                    with self._opener.open(http_req, timeout=self.timeout_s) as resp:
                        body = resp.read().decode("utf-8", errors="replace").strip()
                    break
                except urllib.error.URLError as exc:
                    # Only retry pre-connect TCP SYN refusal (zero bytes transmitted); never retry timeouts/resets.
                    if isinstance(exc.reason, ConnectionRefusedError) and delay_s > 0.0:
                        time.sleep(delay_s)
                        continue
                    raise
            if body.startswith("data:") or "\ndata:" in body:
                data_lines = [ln[5:].strip() for ln in body.splitlines() if ln.startswith("data:")]
                body = data_lines[-1] if data_lines else "{}"
            resp_obj = json.loads(body) if body else {}
        elif self.transport == "stdio":
            if not self.command:
                raise ValueError("Stdio MCP transport requires a command list")
            if self._stdio_session is None:
                self._stdio_session = _PersistentStdioSession(self.command)
            resp_obj = self._stdio_session.send_rpc(req_obj, timeout_s=self.timeout_s)
        else:
            raise ValueError(f"Unsupported MCP transport: {self.transport}")

        ms = round((time.monotonic() - t0) * 1000.0, 2)
        return req_obj, resp_obj, ms


class McpInspectorController:
    """Stateful MCP discovery & live tool-invocation workbench."""

    def __init__(
        self, workspace_dir: Path, get_active_driver: Callable[[], SceneHostDriver], lock: threading.Lock,
        *, configured_client: Callable[[], tuple[McpClient, str]] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self._get_active_driver = get_active_driver
        self._configured_client = configured_client
        self._driver_lock = lock
        self._state_lock = threading.RLock()
        runtime_dir = self.workspace_dir / "runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        self._journal_path = runtime_dir / "mcp_journal.sqlite"

        self._endpoint_label: str = "Active Host (Auto)"
        self._transport: str = "http"
        self._url: str = ""
        self._command: list[str] = []
        self._persistent_stdio_client: McpClient | None = None
        self._server_info: dict[str, Any] | None = None
        self._tools: list[dict[str, Any]] = []
        self._resources: list[dict[str, Any]] = []
        self._wire_log: list[dict[str, Any]] = []
        self._last_error: str | None = None

    def close(self) -> None:
        if self._persistent_stdio_client is not None:
            self._persistent_stdio_client.close()
            self._persistent_stdio_client = None

    def _resolve_client(self, body: Mapping[str, Any] | None = None) -> tuple[McpClient, str, str, str, list[str]]:
        b = dict(body or {})
        transport = str(b.get("transport") or "auto").strip().lower()
        url = str(b.get("url") or "").strip()
        cmd = b.get("command") or []
        if isinstance(cmd, str):
            cmd = [tok for tok in cmd.split() if tok]
        def http_connection(address, label):
            return McpClient(transport="http", url=address, timeout_s=15.0), label, "http", address, []

        cmd_list = [str(x) for x in cmd]

        if transport in {"auto", "configured"} and self._configured_client is not None:
            client, _ = self._configured_client()
            return client, f"Configured host ({client.transport})", "configured", "", []
        if transport in {"auto", "active"} or (transport == "http" and not url):
            drv = self._get_active_driver()
            drv_mcp_url = str(getattr(drv, "mcp_url", "") or "").strip()
            if drv_mcp_url:
                return http_connection(drv_mcp_url, f"Remote MCP ({drv_mcp_url})")
            if drv.driver_name == "http" and hasattr(drv, "config"):
                mcp_url = f"{drv.config.host.normalized_base_url}/mcp"
                return http_connection(mcp_url, f"Active HTTP Host ({mcp_url})")
            return self._local_connection(drv)

        if transport == "http":
            return http_connection(url, url)
        if transport == "stdio":
            with self._state_lock:
                if self._persistent_stdio_client is not None and self._persistent_stdio_client.command == cmd_list:
                    client = self._persistent_stdio_client
                else:
                    if self._persistent_stdio_client is not None:
                        self._persistent_stdio_client.close()
                    client = McpClient(transport="stdio", command=cmd_list, timeout_s=15.0)
                    self._persistent_stdio_client = client
            return client, " ".join(cmd_list), "stdio", "", cmd_list
        if transport == "local":
            drv = self._get_active_driver()
            return self._local_connection(drv)
        raise ValueError(f"Unsupported transport: {transport}")

    def _local_connection(self, drv):
        local_srv = build_driver_mcp_server(drv, self._driver_lock)
        return (
            McpClient(transport="local", local_server=local_srv),
            f"In-Process Driver ({drv.driver_name})",
            "local",
            "local://active-driver",
            [],
        )

    def _append_wire(
        self,
        *,
        method: str,
        request: dict[str, Any],
        response: dict[str, Any],
        latency_ms: float,
        journal_id: str | None = None,
    ) -> None:
        resp_copy = json.loads(json.dumps(response))
        contents = (resp_copy.get("result") or {}).get("contents")
        if isinstance(contents, list):
            for item in contents:
                if isinstance(item, dict) and isinstance(item.get("blob"), str) and len(item["blob"]) > 240:
                    item["blob"] = f"<base64 {len(item['blob'])} chars omitted from wire log>"
        self._wire_log.append(
            {
                "t": _utc_hms(),
                "method": method,
                "latency_ms": latency_ms,
                "ok": "error" not in response,
                "journal_id": journal_id,
                "request": request,
                "response": resp_copy,
            }
        )
        if len(self._wire_log) > 60:
            self._wire_log = self._wire_log[-60:]

    def inspect(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        client, label, transport, url, cmd = self._resolve_client(body)
        try:
            init_req, init_resp, init_ms = client.rpc(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "sira-ui-inspector", "version": "0.4.0"},
                },
            )
            tools_req, tools_resp, tools_ms = client.rpc("tools/list", {})
            res_req, res_resp, res_ms = client.rpc("resources/list", {})

            if "error" in init_resp:
                raise RuntimeError(init_resp["error"].get("message", "initialize failed"))
            if "error" in tools_resp:
                raise RuntimeError(tools_resp["error"].get("message", "tools/list failed"))

            server_info = (init_resp.get("result") or {}).get("serverInfo") or {}
            tools = (tools_resp.get("result") or {}).get("tools") or []
            resources = (res_resp.get("result") or {}).get("resources") or []

            with self._state_lock:
                self._endpoint_label = label
                self._transport = transport
                self._url = url
                self._command = cmd
                self._server_info = server_info
                self._tools = list(tools)
                self._resources = list(resources)
                self._last_error = None
                self._append_wire(method="initialize", request=init_req, response=init_resp, latency_ms=init_ms)
                self._append_wire(method="tools/list", request=tools_req, response=tools_resp, latency_ms=tools_ms)
                self._append_wire(method="resources/list", request=res_req, response=res_resp, latency_ms=res_ms)
        except Exception as exc:  # noqa: BLE001
            with self._state_lock:
                self._last_error = str(exc)
            raise
        return self.get_state()

    def call_tool(self, body: Mapping[str, Any]) -> dict[str, Any]:
        tool_name = str(body.get("tool_name") or "").strip()
        if not tool_name:
            raise ValueError("tool_name is required")
        arguments = dict(body.get("arguments") or {})
        use_journal = bool(body.get("use_journal", True))

        with self._state_lock:
            tool_meta = next((t for t in self._tools if t.get("name") == tool_name), None)
            default_body = {
                "transport": body.get("transport") or self._transport or "auto",
                "url": body.get("url") or self._url,
                "command": body.get("command") or self._command,
            }
        client, _, _, _, _ = self._resolve_client(default_body)

        ann = (tool_meta or {}).get("annotations") or {}
        is_non_idempotent = (ann.get("idempotentHint") is False) or bool(ann.get("destructiveHint"))
        journal_id: str | None = None

        if use_journal and is_non_idempotent:
            journal_id = f"mcp-{tool_name}-{time.time_ns()}"
            with Journal(self._journal_path) as journal:
                journal.claim(journal_id, {"action": f"mcp:{tool_name}", "arguments": arguments})

        req_obj, resp_obj, ms = client.rpc("tools/call", {"name": tool_name, "arguments": arguments})

        result = resp_obj.get("result") or {}
        structured = result.get("structuredContent") or {}
        outcome_unconfirmed = is_non_idempotent and isinstance(structured, Mapping) and (
            structured.get("receipt") == "unknown"
            or structured.get("status") in ("unknown", "unknown_outcome")
            or structured.get("queried_after_unknown") is False
        )
        if journal_id is not None:
            status = "unknown" if outcome_unconfirmed else "error" if "error" in resp_obj or result.get("isError") else "done"
            receipt = {"status": status, "latency_ms": ms}
            with Journal(self._journal_path) as journal:
                journal.record(journal_id, receipt)

        with self._state_lock:
            self._append_wire(
                method=f"tools/call:{tool_name}",
                request=req_obj,
                response=resp_obj,
                latency_ms=ms,
                journal_id=journal_id,
            )

        return {
            "tool_name": tool_name,
            "latency_ms": ms,
            "journal_id": journal_id,
            "non_idempotent": is_non_idempotent,
            "outcome_unconfirmed": outcome_unconfirmed,
            "request": req_obj,
            "response": resp_obj,
            "state": self.get_state(),
        }

    def read_resource(self, body: Mapping[str, Any]) -> dict[str, Any]:
        uri = str(body.get("uri") or "").strip()
        if not uri:
            raise ValueError("uri is required")
        with self._state_lock:
            default_body = {
                "transport": body.get("transport") or self._transport or "auto",
                "url": body.get("url") or self._url,
                "command": body.get("command") or self._command,
            }
        client, _, _, _, _ = self._resolve_client(default_body)
        req_obj, resp_obj, ms = client.rpc("resources/read", {"uri": uri})
        with self._state_lock:
            self._append_wire(method=f"resources/read:{uri}", request=req_obj, response=resp_obj, latency_ms=ms)
        return {
            "uri": uri,
            "latency_ms": ms,
            "request": req_obj,
            "response": resp_obj,
            "state": self.get_state(),
        }

    def record_external_wire(self, entry: Mapping[str, Any]) -> None:
        with self._state_lock:
            self._append_wire(
                method=str(entry.get("method") or "rpc"),
                request=dict(entry.get("request") or {}),
                response=dict(entry.get("response") or {}),
                latency_ms=float(entry.get("latency_ms") or 0.0),
                journal_id=entry.get("journal_id"),
            )

    def get_state(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "endpoint_label": self._endpoint_label,
                "transport": self._transport,
                "url": self._url,
                "command": list(self._command),
                "server_info": self._server_info,
                "tools": list(self._tools),
                "resources": list(self._resources),
                "prompt_contract_preview": format_mcp_tools_for_prompt(self._tools) if self._tools else "",
                "wire_log": list(self._wire_log),
                "last_error": self._last_error,
            }
