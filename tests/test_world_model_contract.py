"""Unit tests for `sira.world_model_contract` covering safety, restart, drift, and MCP governance."""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import pytest

from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python
from sira.spatial_contract import ClockTimestamp, SceneCursor
from sira.world_model_contract import (
    CounterfactualScreeningResult,
    LatentKeyframeState,
    StationROISpec,
    TransitionSurpriseAssessment,
    WorldModelCheckpointManifest,
    calibrate_conformal_surprise_threshold,
    register_world_model_mcp_tools,
    validate_keyframe_transition_pair,
)


def _kf(
    kf_id: str,
    *,
    scene_id: str = "cell_01",
    epoch: int = 1,
    revision: int = 1,
    clock_id: str = "mono",
    ns: int = 100_000_000,
    roi_ids: tuple[str, ...] = ("disp", "rim"),
    latent_dim: int = 768,
) -> LatentKeyframeState:
    return LatentKeyframeState(
        keyframe_id=kf_id,
        cursor=SceneCursor(scene_id=scene_id, epoch=epoch, revision=revision),
        observation_time=ClockTimestamp(clock_id=clock_id, ns=ns),
        evidence_source="fixture",
        roi_ids=roi_ids,
        latent_dim=latent_dim,
        latent_sha256="a" * 64,
        encode_latency_ms=1.2,
    )


def test_transition_pair_rejects_identity_drift_epoch_restart_stale_and_cross_clock() -> None:
    base = _kf("k0", scene_id="cell_01", epoch=2, revision=5, clock_id="mono", ns=100)

    # 1. Valid progression
    ok, st, _ = validate_keyframe_transition_pair(
        base, _kf("k1", scene_id="cell_01", epoch=2, revision=6, clock_id="mono", ns=200)
    )
    assert ok is True and st == "ok"

    # 2. Scene identity drift
    ok, st, reason = validate_keyframe_transition_pair(
        base, _kf("k1", scene_id="cell_02", epoch=2, revision=6, clock_id="mono", ns=200)
    )
    assert ok is False and st == "stale_or_discontinuous_cursor" and "scene_id" in reason

    # 3. Service / host restart (epoch jump)
    ok, st, reason = validate_keyframe_transition_pair(
        base, _kf("k1", scene_id="cell_01", epoch=3, revision=1, clock_id="mono", ns=200)
    )
    assert ok is False and st == "stale_or_discontinuous_cursor" and "epoch_reset" in reason

    # 4. Cached / stale frame (revision did not advance)
    ok, st, reason = validate_keyframe_transition_pair(
        base, _kf("k1", scene_id="cell_01", epoch=2, revision=5, clock_id="mono", ns=200)
    )
    assert ok is False and st == "stale_or_discontinuous_cursor" and "after_revision" in reason

    # 5. Cross-clock comparison & inverted timestamps
    ok, st, _ = validate_keyframe_transition_pair(
        base, _kf("k1", scene_id="cell_01", epoch=2, revision=6, clock_id="wall", ns=200)
    )
    assert ok is False and st == "cross_clock_or_inverted_time"

    ok, st, _ = validate_keyframe_transition_pair(
        base, _kf("k1", scene_id="cell_01", epoch=2, revision=6, clock_id="mono", ns=90)
    )
    assert ok is False and st == "cross_clock_or_inverted_time"


def test_non_idempotent_surprise_forbids_auto_recovery_and_never_claims_completion() -> None:
    idemp_alert = TransitionSurpriseAssessment(
        status="surprise_alert",
        action_name="extract_item",
        action_idempotent=True,
        surprise_l2=0.62,
        calibrated_threshold=0.35,
        evidence_source="fixture",
    )
    assert idemp_alert.authoritative_completion is False
    assert idemp_alert.anomaly_detected is True
    assert idemp_alert.auto_recovery_permitted is True
    assert idemp_alert.requires_reconciliation_or_handoff is False

    non_idemp_alert = TransitionSurpriseAssessment(
        status="surprise_alert",
        action_name="dispense_fluid",
        action_idempotent=False,
        surprise_l2=0.71,
        calibrated_threshold=0.35,
        evidence_source="fixture",
    )
    assert non_idemp_alert.authoritative_completion is False
    assert non_idemp_alert.auto_recovery_permitted is False
    assert non_idemp_alert.requires_reconciliation_or_handoff is True


def test_manifest_enforces_zero_anomaly_labels_and_provenance() -> None:
    spec = StationROISpec("zone_a", "cam_head", (0.1, 0.2, 0.5, 0.7))
    m = WorldModelCheckpointManifest(
        model_id="wm_test",
        backbone_id="facebook/dinov2-small",
        training_evidence_source="recorded_data",
        hardware_approval=False,
        roi_specs=(spec,),
        action_names=("act_1",),
        action_dim=3,
        latent_dim=1536,
        nominal_train_episodes=40,
        nominal_calib_episodes=10,
        anomaly_labels_used=0,
        calibrated_thresholds={"act_1": 0.28},
        weights_sha256="b" * 64,
    )
    restored = WorldModelCheckpointManifest.from_mapping(m.to_dict())
    assert restored.training_evidence_source == "recorded_data"
    assert restored.hardware_approval is False
    assert restored.roi_layout_sha256() == m.roi_layout_sha256()

    with pytest.raises(ValueError, match="anomaly_labels_used == 0"):
        WorldModelCheckpointManifest(
            model_id="bad",
            backbone_id="facebook/dinov2-small",
            training_evidence_source="recorded_data",
            hardware_approval=False,
            roi_specs=(spec,),
            action_names=("act_1",),
            action_dim=3,
            latent_dim=1536,
            nominal_train_episodes=40,
            nominal_calib_episodes=10,
            anomaly_labels_used=5,
            calibrated_thresholds={},
            weights_sha256="b" * 64,
        )


def test_conformal_calibration_monotone_bound() -> None:
    bound = calibrate_conformal_surprise_threshold([0.08, 0.11, 0.12, 0.15, 0.10], safety_margin_scale=1.2, min_additive_pad=0.01)
    assert bound >= 0.15 * 1.2 + 0.01 - 1e-6


class _FixtureWorldModelGate:
    evidence_source = "fixture"

    def __init__(self, *, inject_surprise: bool = True) -> None:
        self.inject_surprise = inject_surprise
        self.rev = 0
        self.separated = False

    def manifest(self) -> None:
        return None

    def capture_keyframe_from_host(self) -> LatentKeyframeState:
        self.rev += 1
        return _kf(f"kf_{self.rev}", revision=self.rev, ns=self.rev * 10_000_000)

    def assess_transition(
        self,
        *,
        before_keyframe_id: str,
        after_keyframe_id: str,
        action_name: str,
        action_vec: Sequence[float],
        action_idempotent: bool = True,
        focus_roi_ids: Sequence[str] | None = None,
    ) -> TransitionSurpriseAssessment:
        is_anom = self.inject_surprise and not self.separated
        return TransitionSurpriseAssessment(
            status="surprise_alert" if is_anom else "nominal",
            action_name=action_name,
            action_idempotent=action_idempotent,
            surprise_l2=0.58 if is_anom else 0.11,
            calibrated_threshold=0.30,
            evidence_source="fixture",
            infer_latency_ms=0.25,
            reason="stuck_pair" if is_anom else "nominal",
        )

    def screen_candidate_actions(
        self,
        *,
        keyframe_id: str,
        action_name: str,
        candidates: Sequence[Mapping[str, Any]],
        action_vecs: Sequence[Sequence[float]],
        tie_break_costs: Sequence[float] | None = None,
    ) -> CounterfactualScreeningResult:
        return CounterfactualScreeningResult(
            status="ok",
            action_name=action_name,
            keyframe_id=keyframe_id,
            recommended_index=1,
            recommended_action=dict(candidates[1]),
            candidate_risks=(0.82, 0.04),
            evidence_source="fixture",
            infer_latency_ms=0.21,
        )


def test_mcp_world_model_tools_governed_execution() -> None:
    gate = _FixtureWorldModelGate(inject_surprise=True)
    srv = McpServer(name="wm-fixture-cell", version="1.0.0")
    wm_tools = register_world_model_mcp_tools(srv, gate)

    placed_offsets: list[float] = []
    srv.register_tool(
        McpToolSpec("extract_unit", "Extract top unit", {"type": "object", "properties": {}}, read_only=False, idempotent=True),
        lambda _a: {"ok": True},
    )
    srv.register_tool(
        McpToolSpec("separate_unit", "Separate stuck unit", {"type": "object", "properties": {}}, read_only=False, idempotent=True),
        lambda _a: setattr(gate, "separated", True) or {"ok": True},
    )
    srv.register_tool(
        McpToolSpec(
            "place_unit",
            "Place unit with offset",
            {"type": "object", "properties": {"offset_mm": {"type": "number"}}},
            read_only=False,
            idempotent=True,
        ),
        lambda a: placed_offsets.append(float(a["offset_mm"])) or {"ok": True},
    )

    policy_src = """def run_policy(mcp, params):
    k0 = mcp.wm_capture_keyframe()
    mcp.extract_unit()
    k1 = mcp.wm_capture_keyframe()
    chk = mcp.wm_assess_transition(
        before_keyframe_id=k0["keyframe_id"],
        after_keyframe_id=k1["keyframe_id"],
        action_name="extract_unit",
        action_vec=[1.0, 0.0],
        action_idempotent=True,
    )
    if chk["anomaly_detected"] and chk["auto_recovery_permitted"]:
        mcp.separate_unit()
    k2 = mcp.wm_capture_keyframe()
    scr = mcp.wm_screen_actions(
        keyframe_id=k2["keyframe_id"],
        action_name="place_unit",
        candidates=[{"offset_mm": 0.0}, {"offset_mm": 28.0}],
        action_vecs=[[0.0, 0.0], [0.0, 0.7]],
    )
    mcp.place_unit(offset_mm=scr["recommended_action"]["offset_mm"])
    return {"status": "completed", "offset_mm": scr["recommended_action"]["offset_mm"]}
"""
    allowed = list(wm_tools) + ["extract_unit", "separate_unit", "place_unit"]
    ast_chk = check_mcp_policy_ast(policy_src, allowed_tools=allowed, entry_fn="run_policy")
    assert ast_chk["compliant"] is True

    client = McpClient(transport="local", local_server=srv)
    tools = list((client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or [])
    with tempfile.TemporaryDirectory() as tmp:
        proxy = GovernedMcpProxy(client, tools, journal_path=Path(tmp) / "wm.sqlite", run_tag="t1", max_calls=20)
        ret, err = execute_sandboxed_python(policy_src, proxy, entry_fn="run_policy", params={})

    assert err is None
    assert gate.separated is True
    assert placed_offsets == [28.0]
    assert ret == {"status": "completed", "offset_mm": 28.0}
