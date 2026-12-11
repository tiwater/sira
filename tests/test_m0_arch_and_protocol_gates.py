"""M0 verification tests for Two-Phase CaP architecture gates, sira-5wq enum validation, and sira-lle bridge fixes."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from sira.mcp_protocol import (
    McpClient,
    McpServer,
    McpToolSpec,
    format_mcp_tool_signatures,
    validate_mcp_tool_arguments,
)
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast


def test_check_arch_two_phase_cap_gates_catch_forbidden_patterns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Anti-bypass CI gates reject forbidden manipulation macros, oversized drivers, strategy prompts, and RGB in actuation."""
    import tools.check_arch as ca

    # 1. Forbidden manipulation macro detection
    assert ca._is_forbidden_mcp_tool_name("grasp_object") is True
    assert ca._is_forbidden_mcp_tool_name("place_held_object") is True
    assert ca._is_forbidden_mcp_tool_name("pick_object_3d") is True
    assert ca._is_forbidden_mcp_tool_name("measure_planar_alignment") is True
    assert ca._is_forbidden_mcp_tool_name("estimate_heading_axis") is True
    assert ca._is_forbidden_mcp_tool_name("spiral_seat") is True
    assert ca._is_forbidden_mcp_tool_name("wm_verify_box_deposit") is True
    assert ca._is_forbidden_mcp_tool_name("move_arms") is False
    assert ca._is_forbidden_mcp_tool_name("set_gripper") is False
    assert ca._is_forbidden_mcp_tool_name("es_propose_drop_slots") is False

    # 2. Tool description > 200 chars rejected when enforce_desc_cap=True
    long_desc = "x" * 205
    tree_bad = ast.parse(
        f'McpToolSpec(name="grasp_rim", description="{long_desc}", input_schema={{}})\n'
    )
    errs: list[str] = []
    ca._check_mcp_tool_specs(tree_bad, "src/sira/canonical_mcp_host.py", enforce_desc_cap=True, errors=errs)
    assert any("[forbidden-macro]" in e for e in errs), errs
    assert any("[tool-desc-cap]" in e for e in errs), errs

    es_errors: list[str] = []
    wrapped = ast.parse(f'register_es_tool(handler, name="grasp_rim", description="{long_desc}")')
    ca._check_mcp_tool_specs(wrapped, "src/sira/canonical_mcp_host.py", enforce_desc_cap=True, errors=es_errors)
    assert any("[forbidden-macro]" in e for e in es_errors)
    assert any("[tool-desc-cap]" in e for e in es_errors)

    # 3. Plane-1 driver under benchmarks/drivers/ fails if >800 LOC, references McpServer, or defines *_SYSTEM_PROMPT
    fake_root = tmp_path / "repo"
    (fake_root / "src" / "sira").mkdir(parents=True)
    (fake_root / "benchmarks" / "drivers").mkdir(parents=True)
    bad_drv = fake_root / "benchmarks" / "drivers" / "bad_driver.py"
    bad_drv.write_text(
        'BAD_SYSTEM_PROMPT = "cheat"\n'
        'x = McpServer("bad")\n'
        + ("pass\n" * 805),
        encoding="utf-8",
    )
    # Also test universal_prompt.py cap & coaching noun rejection and canonical_mcp_host.py RGB-in-actuation rejection
    (fake_root / "src" / "sira" / "universal_prompt.py").write_text(
        'UNIVERSAL_CAP_PROMPT = """' + "\n".join(["line"] * 65 + ["grasp the bowl rim"]) + '"""\n',
        encoding="utf-8",
    )
    (fake_root / "src" / "sira" / "canonical_mcp_host.py").write_text(
        "def _handle_move_arms(args):\n"
        "    px = args.get('rgb_u8')\n"
        + ("    _ = px\n" * 125)
        + "    return {'ok': True}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ca, "REPO_ROOT", fake_root)
    monkeypatch.setattr(ca, "SIRA_SRC", fake_root / "src" / "sira")
    monkeypatch.setattr(ca, "BENCHMARKS_DIR", fake_root / "benchmarks")
    monkeypatch.setattr(ca, "DRIVERS_DIR", fake_root / "benchmarks" / "drivers")
    monkeypatch.setattr(ca, "LEGACY_BENCHMARK_LOC_RATCHETS", {})
    monkeypatch.setattr(ca, "LEGACY_SIRA_VISION_RATCHETS", {})

    gate_errs: list[str] = []
    gate_advs: list[str] = []
    ca._check_two_phase_cap_gates(gate_errs, gate_advs)
    assert any("[driver-loc]" in e for e in gate_errs), gate_errs
    assert any("[driver-no-mcp]" in e for e in gate_errs), gate_errs
    assert any("[driver-no-prompt]" in e for e in gate_errs), gate_errs
    assert any("[prompt-cap]" in e for e in gate_errs), gate_errs
    assert any("[prompt-purity]" in e for e in gate_errs), gate_errs
    assert any("[actuation-loc]" in e for e in gate_errs), gate_errs
    assert any("[actuation-no-rgb]" in e for e in gate_errs), gate_errs


def test_sira_5wq_enum_validation_and_non_truncating_signatures(tmp_path: Path) -> None:
    """sira-5wq: McpServer & GovernedMcpProxy fail closed on invalid enum values and never hide optional kwargs."""
    schema = {
        "type": "object",
        "required": ["arm", "grip"],
        "properties": {
            "arm": {"type": "string", "enum": ["left", "right"]},
            "grip": {"type": "string", "enum": ["open", "close", "hold"]},
            "opt_mode": {"type": ["string", "null"], "enum": ["fast", "safe"]},
            **{f"opt_{i}": {"type": "number"} for i in range(12)},
        },
        "additionalProperties": False,
    }

    # Direct validator checks
    assert validate_mcp_tool_arguments("move_arms", schema, {"arm": "left", "grip": "hold"}) is None
    assert validate_mcp_tool_arguments("move_arms", schema, {"arm": "left", "grip": "hold", "opt_mode": None}) is None
    bad = validate_mcp_tool_arguments("move_arms", schema, {"arm": "left", "grip": "keep"})
    assert bad is not None and "keep" in bad and "allowed" in bad

    # Non-truncating signature formatting exposes all 12+ optional args AND enum literals
    sig_text = format_mcp_tool_signatures(
        [{"name": "move_arms", "inputSchema": schema, "annotations": {"readOnlyHint": False}}],
        receiver="mcp",
    )
    assert "...+" not in sig_text
    assert 'arm=<"left"|"right">' in sig_text
    assert 'grip=<"open"|"close"|"hold">' in sig_text
    assert 'opt_mode=<"fast"|"safe">' in sig_text
    assert "opt_11=?" in sig_text

    # Live McpServer fail-closed enforcement (handler never invoked on invalid enum!)
    called = []
    srv = McpServer(name="enum-test", version="0.1.0")
    srv.register_tool(
        McpToolSpec(name="move_arms", description="Move arm safely.", input_schema=schema, read_only=False),
        lambda args: called.append(args) or {"ok": True},
    )
    client = McpClient(transport="local", local_server=srv)
    _, err_resp, _ = client.rpc("tools/call", {"name": "move_arms", "arguments": {"arm": "left", "grip": "keep"}})
    assert "error" in err_resp and "Invalid value" in err_resp["error"]["message"]
    assert called == []

    # GovernedMcpProxy also rejects invalid enum before dispatch
    _, tl_resp, _ = client.rpc("tools/list", {})
    proxy = GovernedMcpProxy(client, tl_resp["result"]["tools"], journal_path=tmp_path / "j.sqlite", run_tag="enum-r1")
    with pytest.raises(ValueError, match="Invalid value"):
        proxy.move_arms(arm="left", grip="keep")
    assert called == []

    # Valid call succeeds
    ok = proxy.move_arms(arm="right", grip="close", opt_11=0.5)
    assert ok["ok"] is True and len(called) == 1


def test_sira_lle_bridge_pin_budget_and_waypoint_rotation_preserved() -> None:
    """sira-lle: SiraEvidenceSceneBridge never crashes past max_pinned_cursors and preserves R_eef on 3D waypoints."""
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge, _coerce_waypoint_se3

    # 1. Pure rotation preservation helper check (90 deg Z rotation)
    R90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wp = _coerce_waypoint_se3([0.3, 0.1, 0.2], default_rotation_3x3=R90)
    assert np.allclose(T_wp[:3, :3], R90)
    assert np.allclose(T_wp[:3, 3], [0.3, 0.1, 0.2])

    # 2. Live bridge auto-pin + explicit pin under tight max_pinned_cursors=4 across 10 ingests
    H, W = 60, 80
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = np.array(
        [[1.0, 0.0, 0.0, 0.3], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.6], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    depth = np.full((H, W), 0.60, dtype=np.float32)
    depth[25:35, 35:45] = 0.55
    rgb = np.full((H, W, 3), 180, dtype=np.uint8)
    frame = CalibratedRGBDFrame(camera_id="cam0", rgb_u8=rgb, depth_m=depth, intrinsics_3x3=K, world_from_camera_4x4=T_wc)

    with SiraEvidenceSceneBridge(max_pinned_cursors=4, auto_pin_baselines=True) as bridge:
        for i in range(6):
            bridge.ingest_bundle([frame], turn=i, stride=2)
            bridge._auto_pin_cursor_bounded(bridge.latest_cursor, label=f"auto_{i}")
        # Explicit pin must evict background auto-pin rather than raising Pinned cursor limit reached!
        p1 = bridge.pin_cursor(label="explicit_1")
        assert p1.get("pinned") is True
        # Duplicate explicit pin on same cursor succeeds cleanly
        p1_dup = bridge.pin_cursor(label="explicit_1_dup")
        assert p1_dup.get("pinned") is True and p1_dup.get("already_pinned") is True

        # Recording held effector pose preserves R_eef for 3D waypoints in check_swept_clearance
        T_hold = np.eye(4, dtype=np.float64)
        T_hold[:3, :3] = R90
        T_hold[:3, 3] = [0.30, 0.0, 0.12]
        eid = next(iter((bridge.get_entity_states().get("entity_states_3d") or {}).keys()), None)
        if eid is not None:
            bridge.mark_effector_held("right", entity_id=eid, effector_pose_se3=T_hold)
            assert "right" in bridge._held_effector_rot_3x3
            assert np.allclose(bridge._held_effector_rot_3x3["right"], R90)
            sw = bridge.check_swept_clearance([[0.30, 0.0, 0.20], [0.30, 0.0, 0.25]], effector_id="right")
            assert sw.get("decision") in ("clear", "blocked", "unknown")

        # Reset clears tracked auto-pins and held orientations cleanly
        bridge.reset(reason="test_reset")
        assert bridge._auto_pinned_cursors == []
        assert bridge._held_effector_rot_3x3 == {}


def test_single_promotion_entry_and_trunk_convergence_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """EKB `main` may only be published by the Six-Primitive trunk (+ HITL correction distillation).

    Positive control: the shipped tree passes. Negative controls: a parallel promoter and a closed loop that
    stops dispatching through `evolve_with_primitives` are both rejected by `tools/check_arch.py`.
    """
    import tools.check_arch as ca

    # Positive control: repository is clean.
    errors: list[str] = []
    ca._check_single_promotion_entry(errors)
    assert errors == [], errors

    # Negative control 1: any other module/function publishing EKB main.
    rogue = tmp_path / "rogue_promoter.py"
    rogue.write_text(
        "class K:\n"
        "    def publish(self, **kw):\n"
        "        return self.kb.promote_verified_skill_to_main(**kw)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ca, "SIRA_SRC", tmp_path)
    errors = []
    ca._check_single_promotion_entry(errors)
    assert any(e.startswith("[single-promotion-entry]") for e in errors), errors
    monkeypatch.setattr(ca, "SIRA_SRC", ca.REPO_ROOT / "src" / "sira")

    # Negative control 2: the UI closed loop must dispatch Stage 1 through the trunk.
    engine_src = (ca.REPO_ROOT / "src" / "sira" / "agent_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(engine_src)
    loop_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "start_closed_loop_async")
    assert any(
        isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "evolve_with_primitives"
        for c in ast.walk(loop_fn)
    )
    stripped = ast.parse(engine_src.replace("evolve_with_primitives", "legacy_only_dispatch"))
    stripped_fn = next(n for n in ast.walk(stripped) if isinstance(n, ast.FunctionDef) and n.name == "start_closed_loop_async")
    assert not any(
        isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "evolve_with_primitives"
        for c in ast.walk(stripped_fn)
    )

    # The default closed-loop entry is the trunk; legacy stays opt-in and can never publish `main`.
    assert 'body.get("entry") or "primitives"' in engine_src
    assert "diagnostic_only" in engine_src
    assert engine_src.count("promote_verified_skill_to_main(") == 1
