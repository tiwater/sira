"""Unit & compliance tests for the frozen Separate-track SIRA RoboDojo agent runner."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

PIL_Image = pytest.importorskip("PIL.Image")

from benchmarks.robodojo.full_skill_report import report as full_skill_report
from benchmarks.robodojo.sira_agent_runner import (
    ROBO_DOJO_SIRA_SYSTEM_PROMPT,
    SeparateAgentConfig,
    prompt_sha256,
    run_separate_episode,
)
from sira.mcp_protocol import McpClient
from tests.test_robodojo_mcp_embodiment import _build_host


def test_separate_prompt_contains_no_task_ids_or_private_paths() -> None:
    forbidden = (
        "pack_objects_into_box",
        "sweep_blocks",
        "stack_bowls",
        "push_T",
        "fasten_screws",
        "play_tic_tac_toe",
        "cover_blocks",
        "/home/",
        "/data/",
        "127.0.0.1",
        "scene_layout.json",
    )
    for tok in forbidden:
        assert tok not in ROBO_DOJO_SIRA_SYSTEM_PROMPT, f"Forbidden token in Separate prompt: {tok}"
    assert len(prompt_sha256()) == 64


def test_separate_runner_ast_recovery_memory_isolation_and_autofinalize(tmp_path: Path) -> None:
    host, rpcs = _build_host(tmp_path / "run1", published_panel_mode=False)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    seen_prompts: list[str] = []
    seen_images: list[tuple[Path, ...]] = []
    turn_counter = {"n": 0}

    def _stub_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        turn_counter["n"] += 1
        seen_prompts.append(prompt)
        seen_images.append(images)
        if turn_counter["n"] == 1:
            assert len(images) == 1 and images[0].is_file()
        else:
            # Turn >= 2 pins Turn-1 initial scene + live current composite!
            assert len(images) >= 2 and all(p.is_file() for p in images)
            assert images[0] == seen_images[0][0]
        im = PIL_Image.open(images[0])
        assert im.size == (640, 720)
        # Never leak benchmark task_id or layout seed into the observation JSON
        obs_json_txt = prompt.split("## Current Episode Observation (JSON)")[-1]
        assert "pack_objects_into_box" not in obs_json_txt
        assert '"seed"' not in obs_json_txt

        if turn_counter["n"] == 1:
            # Emit AST-disallowed import + dev-only reset_task -> MUST be rejected with 0 steps
            code = "import os\ndef run_policy(mcp, params):\n    mcp.reset_task()\n    return {'done': False}\n"
            return {"raw_output": f"```python\n{code}```"}
        if turn_counter["n"] == 2:
            # Must see AST rejection from turn 1 in recent_turn_history
            assert "ast_rejected" in obs_json_txt
            code = "\n".join(
                [
                    "def run_policy(mcp, params):",
                    "    st = mcp.get_robot_state()",
                    "    dets = mcp.detect_objects(queries=['blue bar', 'tray'])",
                    "    px = mcp.measure_pixel(u=205.0, v=220.0, camera='cam_high', plane_z_offset_m=0.015)",
                    "    mv = mcp.move_eef(arm='left', x=-0.22, y=-0.08, z=st['table_z_m'] + 0.06, in_jaw_yaw_rad=0.0)",
                    "    return {",
                    "        'done': False,",
                    "        'summary': 'Localized and moved arm',",
                    "        'working_memory': {'detected_count': dets['count'], 'px_ok': px['status'] == 'ok', 'mv_ok': mv['status'] == 'ok'},",
                    "        'next_focus': 'verify and finish',",
                    "    }",
                ]
            )
            return {"raw_output": f"```python\n{code}```"}
        # Turn 3 verifies episode-local working_memory persisted from Turn 2, then marks done=True
        assert '"detected_count": 2' in obs_json_txt
        code = "\n".join(
            [
                "def run_policy(mcp, params):",
                "    return {'done': True, 'summary': 'Task visually verified complete', 'working_memory': params.get('working_memory', {}), 'next_focus': ''}",
            ]
        )
        return {"raw_output": f"```python\n{code}```"}

    cfg = SeparateAgentConfig(max_turns=6, auto_finalize=True)
    summary = run_separate_episode(client=client, out_dir=tmp_path / "ep_out", config=cfg, llm_fn=_stub_llm)

    assert summary["turns_executed"] == 3
    assert summary["turns"][0]["steps_executed"] == 0
    assert "ast_rejected" in str(summary["turns"][0]["error"])
    assert summary["turns"][1]["steps_executed"] > 0
    assert summary["actor_done"] is True
    assert summary["episode_finished"] is True
    assert (tmp_path / "ep_out" / "episode_summary.json").is_file()

    # Upstream full_skill_report validates parked open-home completion
    ep_dir = tmp_path / "run1" / f"ep_{len(rpcs):02d}"
    audit = full_skill_report(ep_dir / "controller", ep_dir / "sim")
    assert audit["native_success"] is True
    assert audit["native_score_100"] == 100.0


def test_separate_runner_reconciles_unknown_outcome_across_turns(tmp_path: Path) -> None:
    host, rpcs = _build_host(tmp_path / "run_unk", published_panel_mode=True)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)
    # Trigger active episode creation so we can inject a transport drop on the first move
    _ = host.get_robot_state()
    rpcs[0].inject_mode = "transport_error"

    turns = {"n": 0}

    def _stub_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        turns["n"] += 1
        if turns["n"] == 1:
            code = "\n".join(
                [
                    "def run_policy(mcp, params):",
                    "    st = mcp.get_robot_state()",
                    "    r = mcp.move_eef(arm='left', x=-0.22, y=-0.10, z=st['table_z_m'] + 0.08, command_id='cmd-unk-1')",
                    "    return {'done': False, 'summary': str(r.get('receipt')), 'working_memory': {'unk_cid': 'cmd-unk-1'}, 'next_focus': 'reconcile'}",
                ]
            )
            return {"raw_output": f"```python\n{code}```"}
        # Turn 2 must receive the reconciliation warning and reconcile before actuating
        assert "reconciliation_required" in prompt
        code = "\n".join(
            [
                "def run_policy(mcp, params):",
                "    rec = mcp.query_command_status(command_id='cmd-unk-1')",
                "    h = mcp.go_home()",
                "    return {'done': True, 'summary': f\"reconciled={rec.get('receipt')}, home={h.get('status')}\", 'working_memory': {}, 'next_focus': ''}",
            ]
        )
        return {"raw_output": f"```python\n{code}```"}

    summary = run_separate_episode(
        client=client,
        out_dir=tmp_path / "ep_unk_out",
        config=SeparateAgentConfig(max_turns=4, auto_finalize=True),
        llm_fn=_stub_llm,
    )
    assert summary["turns_executed"] == 2
    assert summary["actor_done"] is True
    assert summary["episode_finished"] is True
    assert "reconciled=reconciled" in str(summary["turns"][1]["result"]["summary"])


def test_eval_separate_panel_metrics_and_multi_case_isolation(tmp_path: Path) -> None:
    from benchmarks.robodojo.eval_separate_panel import (
        OFFICIAL_TASK_DIMENSIONS,
        compute_native_panel_metrics,
        run_panel,
    )

    assert len(OFFICIAL_TASK_DIMENSIONS) == 46
    agg = compute_native_panel_metrics(
        [
            {"task_id": "pack_objects_into_box", "seed": 0, "native_score_100": 80.0, "native_success": True},
            {"task_id": "pack_objects_into_box", "seed": 1, "native_score_100": 60.0, "native_success": False},
            {"task_id": "pack_objects_into_box_random", "seed": 0, "native_score_100": 50.0, "native_success": False},
            {"task_id": "cover_blocks", "seed": 0, "native_score_100": 100.0, "native_success": True},
        ]
    )
    assert agg["scope"] == "local_evaluation_not_official_leaderboard"
    assert agg["per_task"]["pack_objects_into_box"]["mean_score_100"] == 70.0
    assert agg["per_task"]["pack_objects_into_box"]["std_score_100"] == 10.0
    # Generalization = mean(GenStd=70, GenRand=50) = 60.0; Memory = 100.0; avg(60, 100) = 80.0
    assert agg["populated_dimensions"]["Generalization"]["mean_score_100"] == 60.0
    assert agg["populated_dimensions"]["Memory"]["mean_score_100"] == 100.0
    assert agg["populated_avg_wo_open_score_100"] == 80.0

    host, _ = _build_host(tmp_path / "panel_host", published_panel_mode=False)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _quick_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        # Verify episode-local isolation: neither task_id nor seed leaks into observation JSON
        obs_tail = prompt.split("## Current Episode Observation (JSON)")[-1]
        assert "sweep_blocks" not in obs_tail
        assert "pack_objects_into_box" not in obs_tail
        code = "def run_policy(mcp, params):\n    mcp.go_home()\n    return {'done': True, 'summary': 'done', 'working_memory': {}, 'next_focus': ''}\n"
        return {"raw_output": f"```python\n{code}```"}

    rep = run_panel(
        client=client,
        cases=[("pack_objects_into_box", 11), ("sweep_blocks", 10)],
        output_dir=tmp_path / "panel_out",
        config=SeparateAgentConfig(max_turns=3, auto_finalize=True),
        environment_meta={"label": "fixture_unit_test"},
        llm_fn=_quick_llm,
    )
    assert rep["aggregate"]["total_episodes"] == 2
    assert rep["aggregate"]["episode_mean_score_100"] == 100.0
    assert (tmp_path / "panel_out" / "panel_report.json").is_file()


def test_v14_pinned_init_overlay_attachment_and_failed_hotspot_ledger(tmp_path: Path) -> None:
    host, rpcs = _build_host(tmp_path / "run_v14", published_panel_mode=True)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    seen_img_counts: list[int] = []
    seen_hotspots_t2: list[bool] = []
    turns = {"n": 0}

    def _stub_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        turns["n"] += 1
        seen_img_counts.append(len(images))
        obs_json = prompt.split("## Current Episode Observation (JSON)")[-1]
        if turns["n"] == 1:
            # Trigger an ROI zoom overlay + an unreachable grasp_object refusal (0 steps) to populate overlay + hotspot!
            code = "\n".join(
                [
                    "def run_policy(mcp, params):",
                    "    ov = mcp.observe_roi(camera='cam_high', bbox_px=[160, 140, 320, 260], zoom=2.5)",
                    "    g = mcp.grasp_object(arm='left', x=0.45, y=0.20, z=0.80, in_jaw_yaw_rad=0.0, grip_guard='thin_object')",
                    "    return {'done': False, 'summary': f\"ov={ov.get('status')} g={g.get('status')}\", 'working_memory': {'k': 1}, 'next_focus': 'inspect overlay'}",
                ]
            )
            return {"raw_output": f"```python\n{code}```"}
        # Turn 2 must receive 3 images: (pinned Turn-1, live Turn-2, Turn-1 requested ROI overlay) AND failed_hotspots!
        seen_hotspots_t2.append('"failed_hotspots"' in obs_json)
        assert len(images) == 3 and all(p.is_file() for p in images)
        code = "def run_policy(mcp, params):\n    mcp.go_home()\n    return {'done': True, 'summary': 'done', 'working_memory': params.get('working_memory', {}), 'next_focus': ''}\n"
        return {"raw_output": f"```python\n{code}```"}

    summary = run_separate_episode(
        client=client,
        out_dir=tmp_path / "ep_v14",
        config=SeparateAgentConfig(max_turns=4, auto_finalize=True),
        llm_fn=_stub_llm,
    )
    assert summary["turns_executed"] == 2
    assert seen_img_counts == [1, 3]
    assert seen_hotspots_t2 == [True]


def test_v15_auto_attaches_evidencescene_4_summary_and_preserves_compact_diagnostics(tmp_path: Path) -> None:
    from benchmarks.robodojo.sira_agent_runner import AGENT_VERSION, _compact_receipt_preview

    assert AGENT_VERSION in ("sira-robodojo-separate-v2.2", "sira-robodojo-separate-v2.3")

    # Verify _compact_receipt_preview preserves critical grasp diagnostics without truncating behind bulky joints
    bulky = json.dumps(
        {
            "status": "ok",
            "receipt": "committed",
            "command_id": "grasp-left-99",
            "arms": {
                "left": {
                    "base_xyz_m": [-0.3, -0.45, 0.765],
                    "joints_rad": [0.1234, 1.2345, 1.3456, -0.9876, 0.0012, 0.5678],
                    "fingertip_xyz_m": [0.0, -0.27, 0.785],
                    "finger_width_m": 0.0,
                },
                "right": {
                    "base_xyz_m": [0.3, -0.45, 0.765],
                    "joints_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    "fingertip_xyz_m": [0.3, -0.19, 0.92],
                    "finger_width_m": 0.088,
                },
            },
            "grasp_verified": False,
            "failure_reason": "top_face_blocked_on_descent",
            "top_face_blocked_during_descent": True,
            "closed_finger_width_m": 0.0723,
            "lifted_finger_width_m": 0.0,
            "endpoint_residual_m": {"dx_m": 0.002, "dy_m": -0.001, "dz_m": 0.0183},
        }
    )
    compact = _compact_receipt_preview(bulky, max_chars=1100)
    assert "top_face_blocked_on_descent" in compact
    assert "0.0183" in compact
    assert "lifted_finger_width_m" in compact
    assert "joints_rad" not in compact

    host, _ = _build_host(tmp_path / "run_v15", published_panel_mode=True)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)
    saw_es4: list[bool] = []

    def _check_es4_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        obs_json = prompt.split("## Current Episode Observation (JSON)")[-1]
        saw_es4.append(
            '"evidencescene_4_summary"' in obs_json
            and ('"evidencescene_version": "4.' in obs_json or '"evidencescene_version": "0.13' in obs_json)
        )
        code = (
            "def run_policy(mcp, params):\n"
            "    s = mcp.get_scene_summary(include_delta=True)\n"
            "    mcp.go_home()\n"
            "    return {'done': True, 'summary': str(s.get('evidencescene_version')), 'working_memory': {}, 'next_focus': ''}\n"
        )
        return {"raw_output": f"```python\n{code}```"}

    summary = run_separate_episode(
        client=client,
        out_dir=tmp_path / "ep_v15",
        config=SeparateAgentConfig(max_turns=2, auto_finalize=True),
        llm_fn=_check_es4_llm,
    )
    assert summary["agent_version"] in ("sira-robodojo-separate-v2.2", "sira-robodojo-separate-v2.3")
    assert summary["engine"] == "SiraAgentEngine.run_online_episode"
    assert saw_es4 == [True]


def test_v15_unified_core_engine_persistent_resume_and_single_es_bridge(tmp_path: Path) -> None:
    """Prove RoboDojo runs on unified SiraAgentEngine, core FailedHotspotRegistry, and SiraEvidenceSceneBridge."""
    from benchmarks.robodojo import sira_agent_runner as sar
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    # Zero private hotspot ledger or duplicate ES bridge
    assert not hasattr(sar, "_FailedHotspotLedger")
    host, _ = _build_host(tmp_path / "run_unified", published_panel_mode=True)
    assert isinstance(host.es_bridge, SiraEvidenceSceneBridge)

    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)
    call_log: list[tuple[bool, int]] = []
    turn_ctr = {"n": 0}

    def _persistent_llm(prompt: str, images: tuple[Path, ...], invoke_kwargs: dict[str, Any]) -> dict[str, Any]:
        turn_ctr["n"] += 1
        resumed = bool(invoke_kwargs.get("session_id"))
        call_log.append((resumed, len(images)))
        if turn_ctr["n"] == 1:
            code = "def run_policy(mcp, params):\n    mcp.get_robot_state()\n    return {'done': False, 'summary': 'step1', 'working_memory': {'a': 1}, 'next_focus': 'finish'}\n"
            return {"raw_output": f"```python\n{code}```", "session_id": "codex-thread-xyz"}
        # Turn 2 resumed on persistent thread receives compact delta prompt + 1 live image
        assert "Live Observation Update" in prompt
        code = "def run_policy(mcp, params):\n    mcp.go_home()\n    return {'done': True, 'summary': 'done', 'working_memory': params.get('working_memory', {}), 'next_focus': ''}\n"
        return {"raw_output": f"```python\n{code}```", "session_id": "codex-thread-xyz"}

    summary = run_separate_episode(
        client=client,
        out_dir=tmp_path / "ep_unified",
        config=SeparateAgentConfig(max_turns=3, auto_finalize=True, persistent_session=True),
        llm_fn=_persistent_llm,
    )
    assert summary["engine"] == "SiraAgentEngine.run_online_episode"
    assert summary["persistent_session_enabled"] is True
    assert summary["session_resumed_turns"] == 1
    assert call_log == [(False, 1), (True, 1)]


def test_v17_portable_case_dir_strips_home_path_in_panel_report(tmp_path: Path) -> None:
    """Ensure eval_separate_panel never writes private /home/... paths into panel_report.json (AGENTS.md)."""
    from benchmarks.robodojo.eval_separate_panel import _portable_path_str, run_panel

    home = Path.home()
    assert _portable_path_str(home / ".cache" / "sira-runs" / "case_01") == "~/.cache/sira-runs/case_01"
    assert "/home/" not in _portable_path_str(home / "sub" / "case")

    host, _ = _build_host(tmp_path / "panel_portable", published_panel_mode=False)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    def _quick_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        code = "def run_policy(mcp, params):\n    mcp.go_home()\n    return {'done': True, 'summary': 'done', 'working_memory': {}, 'next_focus': ''}\n"
        return {"raw_output": f"```python\n{code}```"}

    # Write inside a temp dir under home to verify panel_report.json scrubs Path.home()
    out_dir = tmp_path / "panel_out_v17"
    rep = run_panel(
        client=client,
        cases=[("stack_bowls", 0)],
        output_dir=out_dir,
        config=SeparateAgentConfig(max_turns=2, auto_finalize=True),
        environment_meta={"label": "fixture_v17"},
        llm_fn=_quick_llm,
    )
    rep_text = (out_dir / "panel_report.json").read_text(encoding="utf-8")
    assert str(home) not in rep_text
    assert "/home/" not in rep_text
    assert len(rep["episodes"]) == 1
    assert "/home/" not in str(rep["episodes"][0]["case_dir"])


def test_v19_fast_infra_error_abort_and_panel_auto_reconnect_retry(tmp_path: Path) -> None:
    """v1.9 fault-injection:
    1) Fatal remote WS/server loss aborts `run_separate_episode` immediately on the failing turn (0 wasted turns);
    2) `query_command_status` refuses to falsely report `reconciled` when `teacher_observation` is unreachable;
    3) `run_panel(..., infra_retries=1)` automatically reconnects via `reset_task` and completes cleanly;
    4) `run_panel(..., resume=True)` retries prior `infra_error` verdicts.
    """
    from benchmarks.robodojo.eval_separate_panel import run_panel
    from benchmarks.robodojo.mcp_embodiment import (
        BimanualKinematicsPlanner,
        CalibratedVisionOwner,
        RoboDojoBimanualMcpHost,
        RoboDojoEpisodeHandle,
    )
    from tests.test_robodojo_mcp_embodiment import FakeRoboDojoRPC, _write_robodojo_fixture

    class _DroppingRPC(FakeRoboDojoRPC):
        def __init__(self, *args: Any, fail_fatal: bool = False, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.fail_fatal = fail_fatal
            self.dead = False

        def request(self, op: str, **kwargs: Any) -> dict[str, Any]:
            if self.dead:
                raise ConnectionError("robodojo_no_active_server: no active RoboDojo server on Colab")
            if self.fail_fatal and op == "chunk_step":
                self.dead = True
                raise ConnectionError("WebSocketConnectionClosedException: Connection was lost")
            return super().request(op, **kwargs)

    root = _write_robodojo_fixture(tmp_path / "rd_infra")
    kin = BimanualKinematicsPlanner(root)
    vis = CalibratedVisionOwner(root, kin)
    spawned: list[_DroppingRPC] = []

    def _factory(task_id: str, seed: int) -> RoboDojoEpisodeHandle:
        # Episode 1 crashes fatally on first motion; Episode 2 (reconnect retry) succeeds!
        sim_d = tmp_path / f"ep_{len(spawned) + 1}" / "sim"
        ctrl_d = tmp_path / f"ep_{len(spawned) + 1}" / "ctrl"
        rpc = _DroppingRPC(kin, sim_d, task_id=task_id, fail_fatal=(len(spawned) == 0))
        spawned.append(rpc)
        return RoboDojoEpisodeHandle(
            rpc,
            sim_dir=sim_d,
            controller_dir=ctrl_d,
            task_id=task_id,
            layout_seed=seed,
        )

    host = RoboDojoBimanualMcpHost(
        robodojo_root=root,
        episode_factory=_factory,
        vision=vis,
        kinematics=kin,
        default_task_id="cover_blocks",
        default_seed=0,
        published_panel_mode=False,
    )
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    # First verify direct fast-abort (no 12-turn stall) & query_command_status refusal on dead server
    llm_calls_ep1 = {"n": 0}

    def _move_then_done_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        llm_calls_ep1["n"] += 1
        code = (
            "def run_policy(mcp, params):\n"
            "    st = mcp.get_robot_state()\n"
            "    mv = mcp.move_eef(arm='left', x=-0.22, y=-0.10, z=st['table_z_m'] + 0.08)\n"
            "    return {'done': mv.get('status') == 'ok', 'summary': str(mv.get('status')), 'working_memory': {}, 'next_focus': ''}\n"
        )
        return {"raw_output": f"```python\n{code}```"}

    # With infra_retries=1, Episode 1 aborts immediately on Turn 1 (1 LLM call, NOT 12!), then Episode 2 succeeds!
    rep = run_panel(
        client=client,
        cases=[("cover_blocks", 0)],
        output_dir=tmp_path / "panel_infra_retry",
        config=SeparateAgentConfig(max_turns=12, auto_finalize=True),
        environment_meta={"label": "fixture_v19_infra"},
        llm_fn=_move_then_done_llm,
        infra_retries=1,
    )
    assert len(spawned) == 2
    assert llm_calls_ep1["n"] == 2  # Exactly 1 turn on crashed ep1 + 1 turn on recovered ep2!
    assert rep["episodes"][0]["native_success"] is True
    assert rep["episodes"][0]["native_score_100"] == 100.0

    # Verify query_command_status on an active dead server reports `infra_error` (never falsely `reconciled`)
    host.reset_task(task_id="cover_blocks", seed=0)
    spawned[-1].dead = True
    q_dead = host.query_command_status("cmd-any")
    assert q_dead["status"] == "infra_error" and q_dead["infra_error"] is True and q_dead["server_reachable"] is False

    # Verify `--resume` retries a saved `infra_error` verdict cleanly
    resume_dir = tmp_path / "panel_resume_infra"
    case_d = resume_dir / "01_cover_blocks_s0"
    case_d.mkdir(parents=True, exist_ok=True)
    (case_d / "native_verdict.json").write_text(
        json.dumps({"index": 1, "task_id": "cover_blocks", "seed": 0, "native_status": "infra_error", "native_score_100": 0.0, "native_success": False}),
        encoding="utf-8",
    )
    rep_res = run_panel(
        client=client,
        cases=[("cover_blocks", 0)],
        output_dir=resume_dir,
        config=SeparateAgentConfig(max_turns=3, auto_finalize=True),
        llm_fn=_move_then_done_llm,
        resume=True,
        infra_retries=0,
    )
    assert rep_res["episodes"][0]["native_success"] is True


def test_v19_workspace_completeness_done_gate_blocks_premature_done_once(tmp_path: Path) -> None:
    """v1.9 task-neutral completeness gate: blocks premature `done=True` ONCE when non-destination Turn-1
    tabletop foreground objects remain untouched with ample steps left, then allows completion once confirmed.
    """
    host, _ = _build_host(tmp_path / "run_v19_gate", published_panel_mode=True)
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    seen_prompts: list[str] = []
    turns = {"n": 0}

    def _premature_done_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        turns["n"] += 1
        seen_prompts.append(prompt)
        if turns["n"] == 1:
            # Perform one grasp/place near right tray, leaving left yellow bar untouched at its Turn-1 position, then try done=True!
            code = (
                "def run_policy(mcp, params):\n"
                "    st = mcp.get_robot_state()\n"
                "    mcp.grasp_object(arm='right', x=0.18, y=-0.10, z=st['table_z_m'] + 0.02, in_jaw_yaw_rad=0.0, use_wrist_cam_servo=False, grip_guard='none')\n"
                "    mcp.place_held_object(arm='right', target_center_xy_m=[0.18, -0.10], release_z=st['table_z_m'] + 0.03, retreat_to_home_xy=True)\n"
                "    return {'done': True, 'summary': 'finished part 1', 'working_memory': {}, 'next_focus': ''}\n"
            )
            return {"raw_output": f"```python\n{code}```"}
        # Turn 2 must receive the workspace_completeness_check warning in digest/history; confirming done=True passes cleanly!
        assert "workspace_completeness_check" in prompt
        code = "def run_policy(mcp, params):\n    mcp.go_home()\n    return {'done': True, 'summary': 'verified workspace complete', 'working_memory': {'workspace_completeness_checked': True}, 'next_focus': ''}\n"
        return {"raw_output": f"```python\n{code}```"}

    summary = run_separate_episode(
        client=client,
        out_dir=tmp_path / "ep_v19_gate",
        config=SeparateAgentConfig(max_turns=5, auto_finalize=True, enforce_completeness_done_gate=True),
        llm_fn=_premature_done_llm,
    )
    assert summary["turns_executed"] == 2
    assert summary["turns"][0]["done_allowed"] is False
    assert "workspace_completeness_check" in str(summary["turns"][0]["governance_note"])
    assert summary["turns"][1]["done_allowed"] is True
    assert summary["actor_done"] is True


def test_v20_completeness_gate_ignores_out_of_workspace_camera_mount_and_wall(tmp_path: Path) -> None:
    """v2.0 completeness bounds filter: camera mount posts (y<-0.35 / bottom frame), robot bases,
    and back-wall bands (y>0.25 / top strip) must NEVER trigger false workspace_completeness_check blocks,
    while legitimate tabletop objects (including tall rear-table objects) remain protected.
    """
    from benchmarks.robodojo.sira_agent_runner import _is_reachable_tabletop_fg_2d

    # Direct filter unit verification
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [0.01, -0.426], "bbox_px": [217.0, 417.0, 299.0, 480.0]}) is False
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [-0.30, -0.396], "bbox_px": [120.0, 405.0, 190.0, 476.0]}) is False
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [-0.05, 0.379], "bbox_px": [85.0, 70.0, 363.0, 99.0]}) is False
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [-0.60, -0.08], "bbox_px": [20.0, 200.0, 90.0, 300.0]}) is False
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [0.05, -0.30], "bbox_px": [217.0, 417.0, 299.0, 475.0]}) is False
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [0.05, 0.20], "bbox_px": [85.0, 70.0, 363.0, 110.0]}) is False
    # Legitimate reachable tabletop objects MUST pass (including tall objects near rear edge whose base is below y=125)
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [-0.18, -0.10], "bbox_px": [180.0, 210.0, 240.0, 260.0]}) is True
    assert _is_reachable_tabletop_fg_2d({"approx_table_xy_m": [0.12, 0.20], "bbox_px": [340.0, 75.0, 390.0, 220.0]}) is True

    # End-to-end episode check: when ONLY out-of-workspace fixtures appear in monocular_foreground_2d,
    # done=True succeeds immediately on Turn 1 without any false workspace_completeness_check warning!
    host, _ = _build_host(tmp_path / "run_v20_bounds", published_panel_mode=True)
    orig_summary = host.get_scene_summary

    def _summary_with_only_fixtures(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_summary(*args, **kwargs)
        out["monocular_foreground_2d"] = [
            {"component_id": "fg_cam_post", "area_px": 5100, "bbox_px": [217.0, 417.0, 299.0, 480.0], "approx_table_xy_m": [0.01, -0.426]},
            {"component_id": "fg_base", "area_px": 4200, "bbox_px": [120.0, 405.0, 190.0, 476.0], "approx_table_xy_m": [-0.30, -0.396]},
            {"component_id": "fg_back_wall", "area_px": 8000, "bbox_px": [85.0, 70.0, 363.0, 99.0], "approx_table_xy_m": [-0.05, 0.379]},
        ]
        out["monocular_foreground_2d_count"] = 3
        return out

    host.get_scene_summary = _summary_with_only_fixtures  # type: ignore[method-assign]
    srv = host.create_mcp_server()
    client = McpClient(transport="local", local_server=srv)

    seen_prompts: list[str] = []

    def _done_t1_llm(prompt: str, images: tuple[Path, ...]) -> dict[str, Any]:
        seen_prompts.append(prompt)
        code = (
            "def run_policy(mcp, params):\n"
            "    st = mcp.get_robot_state()\n"
            "    mcp.grasp_object(arm='right', x=0.18, y=-0.10, z=st['table_z_m'] + 0.02, in_jaw_yaw_rad=0.0, use_wrist_cam_servo=False, grip_guard='none')\n"
            "    mcp.place_held_object(arm='right', target_center_xy_m=[0.18, -0.10], release_z=st['table_z_m'] + 0.03, retreat_to_home_xy=True)\n"
            "    return {'done': True, 'summary': 'completed cleanly', 'working_memory': {}, 'next_focus': ''}\n"
        )
        return {"raw_output": f"```python\n{code}```"}

    summary = run_separate_episode(
        client=client,
        out_dir=tmp_path / "ep_v20_bounds",
        config=SeparateAgentConfig(max_turns=4, auto_finalize=True, enforce_completeness_done_gate=True),
        llm_fn=_done_t1_llm,
    )
    assert summary["turns_executed"] == 1
    assert summary["turns"][0]["done_allowed"] is True
    assert "workspace_completeness_check" not in str(summary["turns"][0].get("governance_note") or "")
    assert summary["actor_done"] is True
    # Prompt ES summary also filters out all 3 fixtures cleanly
    assert '"monocular_foreground_2d_count": 0' in seen_prompts[0]







