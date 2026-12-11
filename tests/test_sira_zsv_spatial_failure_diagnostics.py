"""sira-zsv: FAILURE DIAGNOSTICS must preserve queried entity 3D evidence and keep failing subroutine bodies."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.mcp_protocol import McpClient
from sira.sandbox import GovernedMcpProxy, execute_sandboxed_python
from sira.self_audit import (
    _prioritize_subroutine_analysis,
    build_causal_episode_digest,
    format_repair_failure_diagnostics,
    project_spatial_entity_evidence,
)
from tests.test_m1_canonical_mcp_and_two_phase_cap import _FixtureArmDriver

LATEST_CURSOR = {"scene_id": "sira_scene", "epoch": 7, "revision": 9}


class _SpatialStubBridge:
    """Live-shaped ES receipt carrying the measured carrot geometry from a lift attempt."""

    frame_id = "base_link"
    has_ingested = True
    concept_segmenter_available = False
    latest_cursor = dict(LATEST_CURSOR)

    def upsert_robot_spec(self, **_kwargs: Any) -> None:
        return None

    def get_entity_states(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "decision": "ok",
            "cursor": dict(LATEST_CURSOR),
            "frame_id": "base_link",
            "entity_state": None,
            "entity_states_3d": {
                "carrot": {
                    "entity_id": "carrot",
                    "obb": {"center_xyz_m": [0.2038, 0.0857, 0.0447], "extents_xyz_m": [0.02, 0.02, 0.05]},
                    "visibility": "visible",
                    "voxel_count": 421,
                    "contained_in": "",
                    "supported_by": "table",
                }
            },
            "entity_lifecycles": {
                "carrot": {"entity_id": "carrot", "state": "held", "world_xyz_m": [0.2039, 0.0856, 0.0448]}
            },
            "source": "stub",
        }


def _run_spatial_policy(tmp_path: Path) -> tuple[list[dict[str, Any]], Any]:
    host = SiraCanonicalMcpHost(_FixtureArmDriver(), es_bridge=_SpatialStubBridge(), include_harness_tools=False)
    server = host.build_mcp_server()
    tools = server.list_tools_dicts()
    client = McpClient(transport="local", local_server=server)
    client.rpc("initialize", {})
    proxy = GovernedMcpProxy(client, tools, journal_path=tmp_path / "zsv.sqlite", run_tag="zsv")
    policy = """\
def run_policy(mcp, params):
    scene = mcp.es_get_scene_summary(entity_id="carrot", refresh=True)
    carrot = scene.get("entity_state")
    if not isinstance(carrot, dict):
        return {"status": "paused_for_operator", "summary": "Carrot state unavailable."}
    return {"status": "paused_for_operator", "summary": "Carrot did not follow the gripper."}
"""
    _, err = execute_sandboxed_python(policy, proxy, entry_fn="run_policy", params={})
    assert err is None, err
    return proxy.trace, proxy


def test_spatial_receipt_projects_entity_evidence_into_tail_calls(tmp_path: Path) -> None:
    trace, proxy = _run_spatial_policy(tmp_path)
    step = next(s for s in trace if s.get("action") == "es_get_scene_summary")
    evidence = step.get("spatial_entities") or {}
    assert evidence["carrot"]["center_xyz_m"] == [0.2038, 0.0857, 0.0447]
    assert evidence["carrot"]["visibility"] == "visible"
    assert evidence["carrot"]["voxel_count"] == 421
    assert evidence["carrot"]["lifecycle_state"] == "held"

    digest = build_causal_episode_digest(trace, return_value={"status": "paused_for_operator"})
    tail = next(t for t in digest["tail_calls"] if t.get("action") == "es_get_scene_summary")
    assert tail["entity_evidence"]["carrot"]["center_xyz_m"] == [0.2038, 0.0857, 0.0447]
    assert tail["entity_evidence"]["carrot"]["lifecycle_state"] == "held"

    rendered = format_repair_failure_diagnostics({"causal_digest": digest}, max_chars=7600)
    assert "center_xyz_m" in rendered and "0.2038" in rendered
    assert "lifecycle_state" in rendered and "held" in rendered
    assert "voxel_count" in rendered and "421" in rendered
    assert "<dict " not in rendered and "<list " not in rendered
    assert "__more_keys__" not in rendered


def test_collapsed_previews_never_fabricate_entity_geometry() -> None:
    """The archived v8 preview collapsed every entity dict; projection must stay empty rather than invent poses."""
    collapsed = (
        '{"cursor": {"scene_id": "sira_scene", "epoch": 7, "revision": 9}, "status": "ok", "decision": "ok", '
        '"entity_states_3d": {"carrot": "<dict len=21 keys=[\'entity_id\', \'obb\']>"}, '
        '"entity_lifecycles": {"carrot": "<dict len=11 keys=[\'entity_id\', \'state\']>"}}'
    )
    parsed = json.loads(collapsed)
    assert project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": "carrot"}, parsed) == {}


def test_verify_relocation_receipt_projects_matched_centroid() -> None:
    payload = {
        "status": "ok",
        "decision": "unchanged",
        "entity_id": "carrot",
        "matched_centroid_xyz_m": [0.3212, -0.0401, 0.0302],
        "added_volume_cm3": 1.75,
    }
    evidence = project_spatial_entity_evidence("es_verify_relocation", {"entity_id": "carrot"}, payload)
    assert evidence["carrot"]["matched_centroid_xyz_m"] == [0.3212, -0.0401, 0.0302]
    assert evidence["carrot"]["added_volume_cm3"] == 1.75


def test_subroutine_cap_keeps_suspect_and_action_helpers_over_tiny_utilities() -> None:
    subroutines = [
        {"name": "require", "start_line": 8, "lines": 3, "sdk_methods": []},
        {"name": "evidence", "start_line": 12, "lines": 5, "sdk_methods": []},
        {"name": "state", "start_line": 18, "lines": 2, "sdk_methods": []},
        {"name": "command", "start_line": 21, "lines": 14, "sdk_methods": ["move_arms"]},
        {"name": "preview", "start_line": 36, "lines": 11, "sdk_methods": ["preview_motion"]},
        {"name": "move", "start_line": 48, "lines": 9, "sdk_methods": ["move_arms"]},
        {"name": "run_policy.execute_verified", "start_line": 345, "lines": 25, "sdk_methods": [], "suspect": True},
    ]
    analysis = {
        "suspect_subroutines": ["run_policy.execute_verified"],
        "repair_scope": "post_action_corroboration",
        "freeze_hint": "keep grasp",
        "subroutines": subroutines,
    }
    prioritized = _prioritize_subroutine_analysis(analysis, 5)
    names = [r["name"] for r in prioritized["subroutines"]]
    assert "run_policy.execute_verified" in names  # suspect NEVER dropped
    assert {"command", "preview", "move"}.issubset(set(names))
    assert prioritized["subroutines_omitted"] == 2
    assert "require" not in names and "state" not in names

    minimal = _prioritize_subroutine_analysis(analysis, 2)
    assert minimal["subroutines"][0]["name"] == "run_policy.execute_verified"
    assert minimal["subroutines"][1]["sdk_methods"]

    noise = {f"note_{i:02d}": "x" * 400 for i in range(12)}
    rendered = format_repair_failure_diagnostics(
        {"subroutine_analysis": analysis, "extra_context": noise}, max_chars=1200
    )
    shown = json.loads(rendered)["subroutine_analysis"]
    assert [r["name"] for r in shown["subroutines"]] == ["run_policy.execute_verified", "command"]
    assert shown["subroutines_omitted"] == 5


def test_ambiguous_subregion_preserves_conflicting_camera_evidence():
    views = [
        {"peer_camera": "overview", "peer_mask_evidence": "reconciled_instances",
         "same_depth_samples": 366, "inside_peer_mask": 365, "observation": "supports"},
        {"peer_camera": "wrist", "peer_mask_evidence": "direct_instance",
         "same_depth_samples": 404, "inside_peer_mask": 17, "observation": "contradicts"},
    ]
    relation = {"status": "derived_overlap_contradicted", "attachment_status": "unverified", "observations": views}
    sources = {"head": ["direct_instance"], "wrist": ["projected_text_crop"]}
    state = {"label_ambiguity": True, "metrics": {"surface_subregion_evidence": {"parent": relation},
                                                  "mask_evidence_by_camera": sources}}
    result = project_spatial_entity_evidence("es_get_scene_summary", {}, {"entity_states_3d": {"part": state}})
    assert result["part"]["label_ambiguity"] is True
    assert result["part"]["surface_subregion_evidence"] == {"parent": relation}
    assert result["part"]["mask_evidence_by_camera"] == sources


def test_discovery_does_not_count_a_completed_unknown_preview_as_feasible():
    from sira.probing import classify_probe_finding_provenance

    def preview(step, decision):
        return {"step": step, "action": "preview_motion", "state": "done",
                "probe_payload": {"ok": True, "status": "done", "swept_clearance": {
                    "decision": decision, "reason": decision, "scene_cursor": {"rev": step}, "reobservation_hint": {"recommended_camera_id": "wrist"}}}}

    report = classify_probe_finding_provenance(probe_source="", finding={}, task_id="test", seed=1,
        mcp_trace=[preview(1, "unknown"), preview(2, "blocked"), preview(3, "clear")])
    assert [step["step"] for step in report["host_observations"]] == [2, 3]
    missing, = report["unresolved_observations"]
    assert (missing["step"], missing["status"], missing["reason"]) == (1, "unknown", "unknown")
    assert missing["reobservation_hint"] == {"recommended_camera_id": "wrist"}
    assert [step["cursor"] for step in report["host_observations"]] == [{"rev": 2}, {"rev": 3}]
    assert missing["scene_cursor"] == {"rev": 1}
