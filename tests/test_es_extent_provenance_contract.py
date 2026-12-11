"""Schema discovery and the compact snapshot row must carry the OBB extent provenance (`sira-s3vh` / `es-fph`).

A published OBB extent is not self-describing: a consumer taking the compact row, or discovering the tool schema,
must be able to tell measured material from conservative inferred space and compare it against the observed height.
A legacy producer that publishes no provenance stays unspecified -- nothing is invented here.
"""
from __future__ import annotations

from types import SimpleNamespace

from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.evidencescene_bridge import SiraEvidenceSceneBridge
from tests.test_m1_canonical_mcp_and_two_phase_cap import _FixtureArmDriver

_ROW = {
    "obb": {"center_xyz_m": [0.0, 0.0, 0.13], "extents_xyz_m": [0.06, 0.06, 0.213], "principal_axis_xyz": [0.0, 0.0, 1.0]},
    "visibility": "verified",
    "obb_extent_provenance": "conservative_inferred_space", "obb_extent_underdetermined": "partial_support",
    "provenance_sources": ["mask:fixture:1", "support_hypothesis:container_floor:outer"],
    "height": {"z_min_m": 0.225, "z_max_m": 0.225, "support_plane_z_m": 0.012},
}
_LEGACY_ROW = {
    "obb": {"center_xyz_m": [0.0, 0.0, 0.05], "extents_xyz_m": [0.06, 0.06, 0.05], "principal_axis_xyz": [0.0, 0.0, 1.0]},
    "visibility": "verified", "obb_extent_provenance": None, "obb_extent_underdetermined": None,
}


def _bridge(rows: dict) -> SiraEvidenceSceneBridge:
    bridge = object.__new__(SiraEvidenceSceneBridge)
    bridge._available = bridge._has_ingested = True
    bridge._version = "fixture"
    bridge._scene = SimpleNamespace(queries=SimpleNamespace(entities=lambda **kwargs: {"status": "ok", "entity_states_3d": rows}))
    return bridge


def test_compact_snapshot_row_keeps_the_extent_provenance():
    row = _bridge({"inner": _ROW}).get_entity_summary()[0]
    assert row["obb_extent_provenance"] == "conservative_inferred_space"
    assert row["obb_extent_underdetermined"] == "partial_support"
    assert row["height"] == {"z_min_m": 0.225, "z_max_m": 0.225, "support_plane_z_m": 0.012}
    assert row["provenance_sources"] == ["mask:fixture:1", "support_hypothesis:container_floor:outer"]
    # The geometry itself is unchanged: this is disclosure, not a different envelope.
    assert row["extents_xyz_m"] == [0.06, 0.06, 0.213]


def test_legacy_producer_stays_unspecified():
    row = _bridge({"inner": _LEGACY_ROW}).get_entity_summary()[0]
    for key in ("obb_extent_provenance", "obb_extent_underdetermined", "height", "provenance_sources"):
        assert key not in row, key


def test_schema_discovery_declares_the_provenance():
    host = SiraCanonicalMcpHost(_FixtureArmDriver(has_mobile_base=True, has_torso=True, arms=("left", "right")),
                                es_bridge=object(), include_harness_tools=False)
    tools = host.build_mcp_server().list_tools_dicts()
    summary = next(t for t in tools if t["name"] == "es_get_scene_summary")
    props = summary["outputSchema"]["properties"]
    for declared in (props["entity_state"]["properties"],
                     props["entity_states_3d"]["additionalProperties"]["properties"]):
        assert declared["obb_extent_provenance"] == {"type": ["string", "null"]}
        assert declared["obb_extent_underdetermined"] == {"type": ["string", "null"]}
        assert declared["provenance_sources"]["items"] == {"type": "string"}
        assert declared["height"] == {"type": ["object", "null"]}
