"""Standing contract-conformance test for every policy-visible `es_*` tool (challenge class CH-S-012).

A drift between the outputSchema our host declares and what EvidenceScene actually produces makes the governed
runtime raise `mcp_output_contract_violation` and halt a SCORED episode. That must fail here instead.

Observed drift of this class: `es_get_scene_summary.entity_state.part_of` was declared `string|null` while
EvidenceScene builds `part_of_map: dict[str, list[str]]` and emits `[]` for parentless entities
(RM75 rm75-goal-10 iter_3 stopped with an infrastructure contract violation on a normal summary response).

The test calls each tool with minimal arguments built from its OWN inputSchema (so it exercises the real
producer), then validates the real response against the declared outputSchema.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

ENTITY = "glass coffee carafe"
# Tools that must answer on this scene; the rest may legitimately reject minimal arguments.
# Minimal VALID calls for tools whose required arguments are a closed enum rather than free text.
_EXPLICIT_ARGS = {
    "es_evaluate_claim": {"predicate": "present", "exists": True},
    "es_find_matches": {"predicate": "present"},
}

MUST_ANSWER = {
    "es_get_scene_summary", "es_query_affordances", "es_check_swept_clearance", "es_observe_roi",
    "es_verify_relocation", "es_query_scene_delta", "es_query_pixels", "es_query_articulation",
    "es_propose_drop_slots",
}


def _sample(prop: str, schema: dict[str, Any], ctx: dict[str, Any]) -> Any:
    t = schema.get("type")
    types = t if isinstance(t, list) else [t]
    if "string" in types:
        if prop in ("entity_id", "item_entity_id", "fixture_id", "receptacle_id", "target_entity_id", "query", "concept"):
            return ctx["entity"]
        if prop == "arm":
            return "left_arm"
        if prop in ("contact_mode", "expected_kind"):
            return "auto"
        if prop == "camera_id":
            return "head_cam"
        return "auto"
    if "number" in types or "integer" in types:
        return 4 if "max" in prop else 0.1
    if "boolean" in types:
        return True
    if "array" in types:
        if prop in ("concepts", "queries", "entity_ids"):
            return [ctx["entity"]]
        if prop in ("waypoints_xyz_m", "waypoints"):
            return ctx["waypoints"]
        if prop == "roi_center_xyz_m":
            return ctx["roi_center"]
        if prop == "pixel_uv":
            return [[240, 180]]
        return []
    if "object" in types:
        return {}
    return None


def test_every_policy_visible_es_tool_response_matches_its_declared_output_schema() -> None:
    # Gate on the heaviest dependency FIRST and skip before touching mujoco: importing mujoco early in a pytest
    # process perturbs the GL state of later tests (test_training_browser's webgl continuity failed only when this
    # file was collected, even though this test skips in a torch-less environment).
    pytest.importorskip("torch", reason="SAM3 segmentation needs torch")
    mujoco = pytest.importorskip("mujoco")
    try:
        from evidencescene.perception import SAM3ConceptSegmenter  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"evidencescene perception unavailable: {exc}")
    try:
        from sira.canonical_mcp_host import SiraCanonicalMcpHost
        from sira.evidencescene_bridge import SiraEvidenceSceneBridge
        from sira.mcp_protocol import McpClient, validate_mcp_tool_output
        from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"sira realman driver unavailable: {exc}")

    try:
        drv = MuJoCoRealManCafeHostDriver()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"realman simulator unavailable (no GL?): {exc}")
    try:
        segmenter = SAM3ConceptSegmenter(local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"SAM3 unavailable: {exc}")

    with SiraEvidenceSceneBridge(concept_segmenter=segmenter) as bridge:
        host = SiraCanonicalMcpHost(drv, es_bridge=bridge, include_harness_tools=False)
        client = McpClient(transport="local", local_server=host.build_mcp_server())
        client.rpc("initialize", {})

        def call(name: str, args: dict[str, Any]) -> Any:
            _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": args})
            return (resp.get("result") or {}).get("structuredContent") or {"error": resp.get("error")}

        call("reset_task", {"task_id": "pour_coffee_midair", "seed": 0})
        call("set_gripper", {"arm": "left_arm", "open_ratio": 1.0})
        for _ in range(3):
            call("get_robot_state", {})
            call("es_get_scene_summary", {"refresh": True, "concepts": [ENTITY, "bottom kraft paper cup"]})

        aff = call("es_query_affordances", {"entity_id": ENTITY, "arm": "left_arm", "contact_mode": "auto", "max_candidates": 4})
        best = aff.get("best_candidate") or ((aff.get("candidates") or [{}])[0])
        pre, gr = best.get("pregrasp_pose_4x4"), best.get("grasp_pose_4x4")
        waypoints = ([[[round(float(v), 6) for v in row] for row in m] for m in (pre, gr)]
                     if (pre and gr) else [[0.40, 0.25, 1.00], [0.42, 0.25, 1.00]])
        summary = call("es_get_scene_summary", {"refresh": True, "concepts": [ENTITY]})
        states = summary.get("entity_states_3d") or {}
        first = next(iter(states.values()), {}) if isinstance(states, dict) else {}
        obb = first.get("obb") if isinstance(first, dict) else None
        roi_center = (obb or {}).get("center_xyz_m") if isinstance(obb, dict) else None
        ctx = {"entity": ENTITY, "waypoints": waypoints,
               "roi_center": [float(v) for v in roi_center] if isinstance(roi_center, list) and len(roi_center) == 3 else [0.52, 0.25, 0.95]}

        tools = {t["name"]: t for t in (client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []}
        es_tools = sorted(n for n in tools if n.startswith("es_"))
        assert es_tools, "no policy-visible es_* tools exposed"
        violations: list[str] = []
        for name in es_tools:
            tool = tools[name]
            schema = tool.get("inputSchema") or {}
            props = schema.get("properties") or {}
            # The semantic tools take a closed predicate vocabulary, so the generic sampler cannot build a valid
            # call for them; exercise them for real so their declared outputSchema is validated too.
            args = _EXPLICIT_ARGS.get(name) or {k: _sample(k, props.get(k) or {}, ctx) for k in (schema.get("required") or [])}
            out = call(name, args)
            if not isinstance(out, dict) or "error" in out:
                message = json.dumps(out, ensure_ascii=False)[:160]
                if name in MUST_ANSWER:
                    violations.append(f"{name}: did not answer with minimal required args ({message})")
                elif not message.strip():
                    violations.append(f"{name}: rejected without a message")
                continue
            err = validate_mcp_tool_output(name, tool.get("outputSchema"), out)
            if err is not None:
                violations.append(f"{name}: {err}")
        assert not violations, "declared outputSchema drifted from the producer:\n  " + "\n  ".join(violations)


def test_semantic_adapter_preserves_unknown_and_the_partial_union() -> None:
    """The adapter must not collapse a tri-state verdict or a partial enumeration.

    ES requires: unknown claim results and PartialMatches are preserved, including a partial enumeration with
    ZERO known matches. A partial result must never expose `matches`, so a known subset cannot be read as the
    whole domain; `unknown` must never become `refuted`.
    """
    pytest.importorskip("torch", reason="SAM3 segmentation needs torch")
    pytest.importorskip("mujoco")
    try:
        from evidencescene.perception import SAM3ConceptSegmenter  # type: ignore[import-not-found]
        from sira.canonical_mcp_host import SiraCanonicalMcpHost
        from sira.evidencescene_bridge import SiraEvidenceSceneBridge
        from sira.mcp_protocol import McpClient
        from sira.mujoco_realman_cafe_driver import MuJoCoRealManCafeHostDriver
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"sira/evidencescene stack unavailable: {exc}")
    try:
        drv = MuJoCoRealManCafeHostDriver()
        segmenter = SAM3ConceptSegmenter(local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"realman simulator or SAM3 unavailable: {exc}")

    with SiraEvidenceSceneBridge(concept_segmenter=segmenter) as bridge:
        host = SiraCanonicalMcpHost(drv, es_bridge=bridge, include_harness_tools=True)
        client = McpClient(transport="local", local_server=host.build_mcp_server())
        client.rpc("initialize", {})

        def call(name: str, args: dict[str, Any]) -> Any:
            _, resp, _ = client.rpc("tools/call", {"name": name, "arguments": args})
            return (resp.get("result") or {}).get("structuredContent") or {"error": resp.get("error")}

        call("reset_task", {"task_id": "pour_coffee_midair", "seed": 0})
        for _ in range(3):
            call("get_robot_state", {})
            call("es_get_scene_summary", {"refresh": True, "concepts": [ENTITY, "bottom kraft paper cup"]})

        claim = call("es_evaluate_claim", {"predicate": "holds", "effector": {"effector_id": "left_arm"}, "exists": True})
        assert claim.get("status") in ("supported", "refuted", "unknown")
        assert claim.get("is_unknown") is (claim.get("status") == "unknown")
        assert not (claim.get("is_refuted") and claim.get("status") == "unknown"), "unknown must never become refuted"

        for args in ({"predicate": "holds", "effector": {"effector_id": "left_arm"}}, {"predicate": "present"}):
            found = call("es_find_matches", args)
            kind = found.get("result_kind")
            assert kind in ("complete", "partial")
            # The union is preserved: exactly one of the two collections is exposed.
            assert ("matches" in found) != ("known_matches" in found), found
            if kind == "partial":
                assert "partial_reason" in found and str(found["partial_reason"]).strip()
                assert isinstance(found.get("known_matches"), list)
