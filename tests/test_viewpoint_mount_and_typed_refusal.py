"""Regressions for the capture-bound viewpoint mount contract and typed terminal host refusals.

- `sira-6tnz`: viewpoint-reachability applicability follows the calibrated camera/arm mount, not the role spelling.
- `sira-zgu`: a typed, reconciled terminal host refusal is an offline-repairable cause, never a spatial probe target.
- `sira-u76`: the measured refusal telemetry and its machine-readable remedy survive the repair diagnostics.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from sira.canonical_mcp_host import SiraCanonicalMcpHost
from sira.probing import build_failure_hypothesis_ledger
from sira.self_audit import build_causal_episode_digest, format_repair_failure_diagnostics

_ARM_CAMERA = {
    "camera_id": "left_wrist", "parent_effector_id": "left_arm",
    "world_from_camera_4x4": [[1.0, 0.0, 0.0, 0.40], [0.0, 1.0, 0.0, 0.20], [0.0, 0.0, 1.0, 1.00], [0.0, 0.0, 0.0, 1.0]],
}
_FIXED_CAMERA = {
    "camera_id": "overview", "parent_effector_id": None,
    "world_from_camera_4x4": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -1.0], [0.0, 0.0, 1.0, 1.80], [0.0, 0.0, 0.0, 1.0]],
}
_EEF_POSES = {"left_arm": {"xyz_m": [0.38, 0.18, 0.95], "rot_3x3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}
_READ_ONLY_TOOLS = [
    {"name": "es_query_affordances", "annotations": {"readOnlyHint": True}},
    {"name": "es_observe_local_roi", "annotations": {"readOnlyHint": True}},
]


def _mount_host(camera_poses):
    host = object.__new__(SiraCanonicalMcpHost)
    raw = SimpleNamespace(
        frames=tuple(SimpleNamespace(camera_id=c["camera_id"], world_from_camera_4x4=c["world_from_camera_4x4"]) for c in camera_poses),
        camera_poses=tuple(camera_poses), eef_poses_by_arm=_EEF_POSES,
    )
    host._reach_state = raw
    host.driver = SimpleNamespace(read_raw_sensors=lambda: raw)
    host.spec = SimpleNamespace(workspace_bounds_m={"x": [-1.0, 1.0], "y": [-1.0, 1.0], "z": [0.0, 2.0]})
    return host


def _hint(camera_id: str, role: str) -> dict:
    return {"recommended_viewpoint_xyz_m": [0.42, 0.22, 1.05], "recommended_camera_id": camera_id,
            "recommended_camera_role": role}


def test_sira_6tnz_mount_binding_decides_applicability_not_the_role_label():
    """A generic role must not veto an arm-mounted camera, and `wrist` must not invent a mount that is not there."""
    host = _mount_host([_ARM_CAMERA, _FIXED_CAMERA])
    generic = host._viewpoint_reachability(_hint("left_wrist", "mobile"))
    narrow = host._viewpoint_reachability(_hint("left_wrist", "wrist"))
    assert generic["applicable"] is True and narrow["applicable"] is True
    for key in ("arm", "reachability", "required_tcp_at_current_pose_xyz_m", "mount_offset_tcp_xyz_m"):
        assert generic[key] == narrow[key], key
    assert generic["reachability"] == "reachable_at_current_pose"
    # The calibration is the identity: a fixed-world camera stays inapplicable under BOTH role labels.
    for role in ("mobile", "wrist"):
        fixed = host._viewpoint_reachability(_hint("overview", role))
        assert fixed["applicable"] is False and fixed["reason"] == "camera_not_arm_mounted", role
        unknown = host._viewpoint_reachability(_hint("absent", role))
        assert unknown["applicable"] is False and unknown["reason"] == "camera_mount_calibration_unavailable", role
    # Without a capture-bound camera calibration there is no mount to annotate.
    host_no_cal = _mount_host([_ARM_CAMERA])
    host_no_cal._reach_state = SimpleNamespace(frames=host_no_cal._reach_state.frames, eef_poses_by_arm=_EEF_POSES)
    host_no_cal.driver = SimpleNamespace(read_raw_sensors=lambda: host_no_cal._reach_state)
    uncalibrated = host_no_cal._viewpoint_reachability(_hint("left_wrist", "wrist"))
    assert uncalibrated["applicable"] is False and uncalibrated["reason"] == "camera_mount_calibration_unavailable"


def _refusal_evidence(**receipt_overrides) -> dict:
    receipt = {
        "ok": False, "status": "limit_refusal", "violated_limit": "non_static_tare_rejected", "physical_steps": 0,
        "command_id": "midair-1-2", "requires_reconciliation": False,
        "telemetry": {"arm": "left_arm", "joint_speed_norm": 0.0907,
                      "remedy": "arm_not_at_rest_settle_before_contact_guarded_motion"},
    }
    receipt.update(receipt_overrides)
    terminal = {
        "step": 17, "action": "move_arms", "read_only": False, "state": "LIMIT_REFUSAL: non_static_tare_rejected",
        "outcome": {"step": 17, "tool": "move_arms", "decision": "limit_refusal", "reason": "non_static_tare_rejected", "cursor": None},
        "telemetry": {"rem": 79, "phys_steps": 0}, "result_preview": json.dumps(receipt),
    }
    earlier_unknown = {
        "step": 4, "action": "es_query_affordances", "read_only": True, "state": "ok",
        "outcome": {"step": 4, "tool": "es_query_affordances", "decision": "unknown",
                    "reason": "opposing_handle_contacts_require_reobservation", "cursor": None},
        "telemetry": {}, "result_preview": json.dumps({"decision": "unknown", "reason": "opposing_handle_contacts_require_reobservation"}),
    }
    return {
        "evidence_id": "ev-m-it0", "task_id": "pour_coffee_midair", "seed": 0, "split_kind": "seen_dev",
        "skill_sha256": "a" * 64, "physical_steps": 1201, "task_passed": False, "ast_compliant": True,
        "attribution": {"layer": "control", "code": "backend_limit_refusal", "auto_repair_eligible": True},
        "mcp_trace": [earlier_unknown, terminal],
        "return_value": {"status": "paused_for_operator", "summary": "Command midair-1-2 stopped: non_static_tare_rejected"},
        "schema_key_misses": [],
        "actuation_refusals": [{"step": 17, "tool": "move_arms", "violated_limit": "non_static_tare_rejected", "read_only": False}],
    }


def _ledger(evidence: dict) -> dict:
    return build_failure_hypothesis_ledger(evidence, _READ_ONLY_TOOLS)


def test_sira_zgu_typed_terminal_refusal_is_repaired_offline_not_probed():
    ledger = _ledger(_refusal_evidence())
    assert ledger["probe_decision"] == "skip_direct_diagnosis_sufficient"
    refusal = ledger["typed_local_refusal"]
    assert refusal["violated_limit"] == "non_static_tare_rejected" and refusal["tool"] == "move_arms"
    assert refusal["requires_reconciliation"] is False and refusal["physical_steps"] == 0
    assert refusal["telemetry"]["joint_speed_norm"] == 0.0907
    assert refusal["telemetry"]["remedy"] == "arm_not_at_rest_settle_before_contact_guarded_motion"
    assert not ledger["hypotheses"]


def test_sira_zgu_refusal_controls_keep_their_own_disposition():
    # An unreconciled command keeps Path 0; a refusal that dispatched steps, or that the policy did not pause on,
    # is not a diagnosed terminal cause; a genuine spatial unknown still probes.
    pending = _refusal_evidence()
    pending["unreconciled_unknown"] = True
    assert _ledger(pending)["probe_decision"] == "skip_path0_reconciliation_required"

    for evidence in (_refusal_evidence(requires_reconciliation=True), _refusal_evidence(physical_steps=12),
                     {**_refusal_evidence(), "return_value": {"status": "paused_for_operator", "summary": "No certified contact"}}):
        ledger = _ledger(evidence)
        assert "typed_local_refusal" not in ledger
        assert ledger["probe_decision"] != "skip_direct_diagnosis_sufficient"

    unknown = _refusal_evidence()
    unknown["mcp_trace"] = unknown["mcp_trace"][:1]
    unknown["attribution"] = {"layer": "perception", "code": "decision_unknown", "auto_repair_eligible": True}
    unknown["actuation_refusals"] = []
    assert "typed_local_refusal" not in _ledger(unknown)


def test_sira_u76_refusal_telemetry_and_remedy_survive_every_diagnostics_budget():
    evidence = _refusal_evidence()
    digest = build_causal_episode_digest(evidence["mcp_trace"], return_value=evidence["return_value"],
                                         verify_result={"passed": False})
    assert any("refusal_evidence" in row for row in digest["tail_calls"])
    diag = {"causal_digest": digest, "attribution": evidence["attribution"], "hypothesis_ledger": _ledger(evidence)}
    for cap in (7600, 3600, 1800):
        text = format_repair_failure_diagnostics(diag, max_chars=cap)
        assert len(text) <= cap
        json.loads(text)  # the evolution loop parses this block
        assert "non_static_tare_rejected" in text
        assert "joint_speed_norm" in text
        assert "arm_not_at_rest_settle_before_contact_guarded_motion" in text
