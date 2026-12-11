"""Producer-declared provenance and inference markers must survive the bounded entity projection (`es-fph`).

A consumer that only sees the geometry cannot tell a measured material extent from a hypothesized one, so whatever
explicit marker the perception producer publishes under a provenance / inferred / underdetermined key is kept
verbatim and bounded. No verdict is invented on this side.
"""
from __future__ import annotations

from sira.self_audit import project_spatial_entity_evidence


def test_producer_provenance_markers_survive_the_bounded_projection():
    state = {
        "obb": {"center_xyz_m": [0.1, 0.2, 0.3]},
        "visibility": "verified",
        "concept_label": "kraft paper cup",
        "provenance_sources": ["mask:sam3:sam3_text:cup:0", "mask:sam3:sam3_text:cup:1"],
        "obb_inferred_from_support_hypothesis": True,
        "obb_underdetermined": "partial_support",
        "metrics": {"inferred_region_provenance": "container_floor", "point_count": 412},
        "unrelated_field": "dropped",
    }
    projected = project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": "cup-1"},
                                                {"entity_states_3d": {"cup-1": state}})
    row = projected["cup-1"]
    assert row["provenance_sources"] == ["mask:sam3:sam3_text:cup:0", "mask:sam3:sam3_text:cup:1"]
    assert row["obb_inferred_from_support_hypothesis"] is True
    assert row["obb_underdetermined"] == "partial_support"
    assert row["inferred_region_provenance"] == "container_floor"
    # The projection stays bounded: unrelated producer fields are still dropped.
    assert "unrelated_field" not in row and "point_count" not in row


def test_shipped_es_fph_markers_reach_the_policy_visible_row():
    """The marker EvidenceScene ships at 3ba46bef must survive verbatim, including past the provenance bound."""
    measured = [f"mask:sam3:sam3_text:cup:{i}" for i in range(10)]
    state = {
        "obb": {"center_xyz_m": [0.1, 0.2, 0.3]}, "visibility": "verified", "concept_label": "kraft paper cup",
        "obb_extent_provenance": "conservative_inferred_space", "obb_extent_underdetermined": "partial_support",
        "provenance_sources": [*measured, "support_hypothesis:container_floor:obj_0"],
    }
    row = project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": "cup-1"},
                                          {"entity_states_3d": {"cup-1": state}})["cup-1"]
    assert row["obb_extent_provenance"] == "conservative_inferred_space"
    assert row["obb_extent_underdetermined"] == "partial_support"
    # The measured sources keep their order and the appended inference marker is not lost to the bound.
    assert row["provenance_sources"][:8] == measured[:8]
    assert "support_hypothesis:container_floor:obj_0" in row["provenance_sources"]


def test_absent_provenance_stays_absent():
    projected = project_spatial_entity_evidence("es_get_scene_summary", {"entity_id": "cup-1"},
                                                {"entity_states_3d": {"cup-1": {"obb": {"center_xyz_m": [0.0, 0.0, 0.0]},
                                                                                  "visibility": "verified"}}})
    assert "provenance_sources" not in projected["cup-1"]
    assert not any(k for k in projected["cup-1"] if "inferred" in k or "underdetermined" in k or "provenance" in k)
