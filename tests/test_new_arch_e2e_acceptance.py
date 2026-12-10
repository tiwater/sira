"""Four-plane contract and two-phase release acceptance, using CPU fixtures only.

Stage 1 uses a deterministic model double. Git promotion, MCP discovery,
sandbox execution, independent verification and receipt publication are real.
All workspace, publication and Git writes stay in pytest's temporary directory.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import pytest

from benchmarks.drivers.ladder_robolab_driver import LadderRoboLabDriver
from benchmarks.drivers.ladder_robotarena_driver import LadderRobotArenaDriver
from benchmarks.drivers.ladder_simpler_driver import LadderSimplerDriver
from benchmarks.drivers.robocoliseum_driver import RoboColiseumDriver
from sira.agent_engine import SiraAgentEngine
from sira.canonical_mcp_host import (
    ALLOWED_EVIDENCESCENE_TOOLS,
    ALLOWED_ROBOT_PRIMITIVE_TOOLS,
    SiraCanonicalMcpHost,
)
from sira.knowledge_base import ExecutableKnowledgeBase
from sira.mcp_protocol import McpClient, compute_mcp_tools_sha256
from sira.robo_std import ROBO_SANDBOX_NAMESPACE
from sira.robot_driver import (
    ActuatorReceipt,
    EmbodimentSpec,
    RawSensorBundle,
    RobotDriver,
)
from tools import check_arch, record_benchmark_run
from tools import run_cap_workspace as runner

DRIVERS = [
    LadderSimplerDriver,
    LadderRobotArenaDriver,
    LadderRoboLabDriver,
    RoboColiseumDriver,
]


def _discovery(server):
    client = McpClient(transport="local", local_server=server)
    _, reply, _ = client.rpc("tools/list", {})
    return reply["result"]["tools"]


def _manifest_only_simpler(monkeypatch, tmp_path):
    # Exercise the manufacturer's actual manifest construction without loading a GPU
    # simulator. None of these placeholders can provide sensor data or execute motion.
    modules = {
        "gymnasium": [],
        "ladder.components.inference.api.client.plugin.system": ["observation_dict"],
        "ladder.components.inference.api.core.action": [
            "ManipulatorAction",
            "EndEffectorPoseAction",
        ],
        "ladder.components.inference.robots.simpler": ["env_builder"],
        "ladder.components.inference.robots.simpler.simpler_env": [
            "SimplerEnv",
            "SimplerEnvConfig",
        ],
        "mani_skill.utils.structs.types": ["SimConfig"],
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        for attribute in attributes:
            setattr(module, attribute, object)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(LadderSimplerDriver, "_SINGLE_ENV_CLS", object)
    monkeypatch.setattr(LadderSimplerDriver, "reset", lambda self, task, seed: "")
    return LadderSimplerDriver(ladder_repo_root=tmp_path)


@pytest.mark.parametrize("cls", DRIVERS, ids=lambda cls: cls.__name__)
def test_driver_implementation_and_two_phase_wire_contract(cls, tmp_path, monkeypatch):
    # Include the inherited implementation in the LOC and forbidden-symbol checks.
    count = 0
    for path in {
        Path(inspect.getfile(base)) for base in cls.__mro__ if base is not object
    }:
        source = path.read_text()
        count += len(source.splitlines())
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                symbols = [alias.name.split(".")[-1] for alias in node.names]
                assert not {"McpServer", "McpToolSpec"}.intersection(symbols), path
            if isinstance(node, (ast.Name, ast.Attribute)):
                name = node.id if isinstance(node, ast.Name) else node.attr
                assert name not in {"McpServer", "McpToolSpec", "SYSTEM_INSTRUCTIONS"}
                assert not name.endswith("SYSTEM_PROMPT")
            if isinstance(node, ast.FunctionDef):
                assert not check_arch._is_forbidden_mcp_tool_name(
                    node.name.lstrip("_")
                ), node.name
    assert count <= 800
    signatures = {
        "get_embodiment_spec": ((), {}),
        "reset": ((), {"task_id": "sample", "seed": 0}),
        "read_raw_sensors": ((), {}),
        "step_actuators": ((object(),), {}),
        "verify_episode": ((), {}),
    }
    for name, (args, kwargs) in signatures.items():
        inspect.signature(getattr(cls, name)).bind(None, *args, **kwargs)
    driver = (
        _manifest_only_simpler(monkeypatch, tmp_path)
        if cls is LadderSimplerDriver
        else cls()
    )
    assert isinstance(driver, RobotDriver)
    # Discovery requires a mounted perception owner but never calls it.
    bridge = object()
    train, online = [
        _discovery(
            SiraCanonicalMcpHost(
                driver, es_bridge=bridge, include_harness_tools=harness
            ).build_mcp_server()
        )
        for harness in (True, False)
    ]
    expected = set(ALLOWED_ROBOT_PRIMITIVE_TOOLS) | set(ALLOWED_EVIDENCESCENE_TOOLS)
    spec = driver.get_embodiment_spec()
    if not spec.has_mobile_base:
        expected.remove("move_base")
    if not (spec.has_torso or spec.has_head):
        expected.remove("set_body")
    assert {t["name"] for t in online} == expected
    assert {t["name"] for t in train} == expected | {"reset_task", "verify_task"}
    for tool in train + online:
        if tool["name"] in ALLOWED_EVIDENCESCENE_TOOLS:
            assert tool["annotations"]["readOnlyHint"] is True
        schema = tool.get("outputSchema") or {}
        assert schema.get("type") == "object" and isinstance(
            schema.get("properties"), dict
        ), tool["name"]
        assert schema.get("additionalProperties") is False, tool["name"]
    assert compute_mcp_tools_sha256(train) == compute_mcp_tools_sha256(online)


class FixtureClockDriver:
    """A step counter with independent target verification; no robot model or scene."""

    def __init__(self):
        self.spec = EmbodimentSpec(
            embodiment_id="fixture_clock", evidence_source="fixture"
        )
        self.reset("initial", 0)

    def get_embodiment_spec(self):
        return self.spec

    def get_episode_identity(self):
        return self._confirmed_episode

    def reset(self, task_id, seed=0):
        self.task, self.seed, self.step = task_id, seed, 0
        self._confirmed_episode = (str(task_id), int(seed))
        self.target = 1 + seed % 2
        self.instruction = f"Hold for ticks {self.target}"
        return self.instruction

    def read_raw_sensors(self):
        return RawSensorBundle(self.instruction, self.step, 10 - self.step)

    def step_actuators(self, cmd):
        if cmd.kind != "hold":
            return ActuatorReceipt(False, "error", cmd.command_id)
        n = cmd.payload["steps"]
        self.step += n
        return ActuatorReceipt(True, "done", cmd.command_id, physical_steps=n)

    def verify_episode(self):
        return {
            "passed": self.step == self.target,
            "evidence_source": "fixture",
            "metrics": {"ticks": self.step, "target": self.target},
        }


PROBE = 'def run_probe(mcp):\n    return mcp.get_robot_state()["instruction"]\n'
FIRST = 'def run_policy(mcp, params):\n    mcp.hold(steps=1)\n    return {"status": "completed"}\n'
REPAIRED = """def run_policy(mcp, params):
    st = mcp.get_robot_state()
    n = int(st["instruction"].split()[-1])
    mcp.hold(steps=n)
    return {"status": "completed"}
"""


# Deliberately unique coordinates from the test harness, never supplied by a sensor.
_PRIVATE_RESET_VIEWPOINT = [0.623974183, -0.284731956, 0.947521863]


@pytest.fixture
def promoted(tmp_path, monkeypatch):
    """Run the production evolution loop; only its external model is substituted."""
    _, ws = runner.WorkspaceRegistry(tmp_path / "workspaces").create(
        "fixture-clock",
        project_group="Acceptance",
        evidence_tier="fixture",
        embodiment_id="fixture_clock",
    )
    calls = []
    prompts = []
    engines = []

    def model(prompt):
        if "def run_probe(" in prompt and "def run_policy(" not in prompt:
            code = PROBE
        elif FIRST not in calls:
            code = FIRST
        else:
            code = REPAIRED
        calls.append(code)
        prompts.append(prompt)
        return {"source": code, "model": "fixture", "raw_output": code, "wall_s": 0.0}

    class FixtureEngine(SiraAgentEngine):
        def __init__(self, **kwargs):
            super().__init__(llm_fn=model, **kwargs)
            engines.append(self)

    monkeypatch.setattr(runner, "SiraAgentEngine", FixtureEngine)
    driver = FixtureClockDriver()
    from sira.embodied_world import EmbodiedWorld

    original_reset = EmbodiedWorld.reset_episode
    def reset_with_private_viewpoint(world, *args, **kwargs):
        receipt = original_reset(world, *args, **kwargs)
        driver.private_reset_viewpoint = list(_PRIVATE_RESET_VIEWPOINT)
        return {**receipt, "recommended_viewpoint_xyz_m": driver.private_reset_viewpoint}

    monkeypatch.setattr(EmbodiedWorld, "reset_episode", reset_with_private_viewpoint)
    summary = runner.run_stage1_evolve(
        ws_dir=ws,
        driver=driver,
        bridge=None,
        dev_task="clock",
        dev_seed=0,
        verify_seeds=[0, 1],
        regression_tasks=[("regression", 2)],
        explore_rounds=1,
        max_iters=2,
        model_profile=None,
    )
    assert summary["converged"], summary
    from sira_console.handlers.audit_mcp_api import recent_offline_runs, offline_receipt
    entry, = recent_offline_runs(ws)
    assert entry["run_id"] == summary["resource_usage"]["evolve_run_id"]
    assert entry["phase"] == summary["phase"] and entry["promotion"] is True
    assert offline_receipt(ws, entry["receipt"])["task_passed"] is True
    assert recent_offline_runs(ws / "other_workspace") == []
    assert offline_receipt(ws, "../recordings/" + entry["receipt"]) is None
    first, repaired = engines[0].get_state()["iterations"]
    assert first["promotion"]["stage"] == "blocked_regression"
    assert repaired["promotion"]["promoted"]
    (skill,) = engines[0].kb.list_skills()
    assert skill["verified_seeds"] == [0, 1]
    assert skill["regression_summary"]["all_passed"]
    assert (
        skill["regression_summary"]["total"]
        == skill["regression_summary"]["passed"]
        == 1
    )
    assert summary["policy_version"] == "policy/v0.1.0"
    assert summary["source_origin"].startswith("ekb_main:")
    kb = ws / "knowledge"
    rel = (ws / summary["promoted_skill_path"]).relative_to(kb)
    tagged = subprocess.check_output(
        ["git", "-C", str(kb), "show", f"policy/v0.1.0:{rel.as_posix()}"]
    )
    assert hashlib.sha256(tagged).hexdigest() == summary["policy_sha256"]
    assert tagged.decode() == summary["policy_source"]
    records = (ws / "traces" / "llm_calls.jsonl").read_text().splitlines()
    assert len(records) == len(calls) == summary["llm_calls_count"]
    lineage = [json.loads(line) for line in records]
    assert [row["prompt"] for row in lineage] == prompts
    assert [row["raw_response"] for row in lineage] == calls

    # Make any Stage-2 attempt to resolve a model fail immediately.
    def reject_model(*args, **kwargs):
        pytest.fail("Stage 2 attempted to acquire a language model")

    monkeypatch.setattr(SiraAgentEngine, "_get_llm", reject_model)
    return ws, driver, summary


def test_runner_frozen_evaluation_and_repeatable_publication(
    promoted, tmp_path, monkeypatch
):
    ws, driver, summary = promoted
    log = ws / "traces" / "llm_calls.jsonl"
    before = log.read_bytes()
    dispatched = []
    original = SiraAgentEngine.execute_compiled_policy

    def observe_compiled_call(**kwargs):
        result = original(**kwargs)
        dispatched.append((kwargs["source"], result))
        return result

    monkeypatch.setattr(SiraAgentEngine, "execute_compiled_policy", staticmethod(observe_compiled_call))
    receipt = runner.run_stage2_eval(
        ws_dir=ws,
        driver=driver,
        bridge=None,
        policy_source=summary["policy_source"],
        policy_origin=summary["source_origin"],
        policy_version=summary["policy_version"],
        eval_tasks=[("held_out", 4), ("held_out", 5)],
        split_kind="unseen_blind",
    )
    assert len(dispatched) == len(receipt["episodes"]) == 2
    for (source, evidence), row in zip(dispatched, receipt["episodes"]):
        assert hashlib.sha256(source.encode()).hexdigest() == evidence.skill_sha256 == summary["policy_sha256"]
        assert row["policy_sha256"] == evidence.skill_sha256
        recording = ws / "recordings" / f"sira-evidence-{row['evidence_id']}.json"
        assert json.loads(recording.read_text())["skill_sha256"] == summary["policy_sha256"]
        assert sum(row["action"] == "hold" for row in evidence.mcp_trace) == 1
    assert log.read_bytes() == before
    assert (
        receipt["online_llm_calls"] == 0 and receipt["passed"] == receipt["total"] == 2
    )
    assert receipt["policy_sha256"] == summary["policy_sha256"]
    assert receipt["mcp_tools_sha256"] == summary["mcp_tools_sha256"]
    assert [
        (e["seed"], e["verify"]["metrics"]["ticks"]) for e in receipt["episodes"]
    ] == [(4, 1), (5, 2)]
    assert all(
        e["online_llm_calls"] == 0 and e["runtime_error"] is None
        for e in receipt["episodes"]
    )
    repo = tmp_path / "publish"
    dest = repo / "benchmarks" / "receipts"
    dest.mkdir(parents=True)
    ledger = dest / "test-runs.jsonl"
    manifest = dest / "leaderboard-progress.json"
    monkeypatch.setattr(record_benchmark_run, "DEFAULT_LEDGER", ledger)
    monkeypatch.setattr(runner, "REPO_ROOT", repo)

    # Retry the same recorded run after the publication clock has advanced.
    class Clock(datetime):
        second = 0

        @classmethod
        def now(cls, tz=None):
            return datetime(
                2026, 1, 1, second=cls.second, tzinfo=timezone.utc
            ).astimezone(tz)

    monkeypatch.setattr(runner, "datetime", Clock)
    (repo / "tools").mkdir()
    renderer = Path(inspect.getfile(runner)).with_name(
        "render_leaderboard_benchmark_page.py"
    )
    shutil.copy(renderer, repo / "tools" / renderer.name)
    (repo / "docs").mkdir()
    (repo / "docs" / "index.html").touch()
    for asset in ["assets/favicon.svg", "assets/css/style.css"]:
        target = repo / "docs" / asset
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(renderer.parents[1] / "docs" / asset, target)
    axis = {
        "axis_id": "clock",
        "label_top": "Clock",
        "label_sub": "fixture",
        "leader_value": 0,
        "secondary_value": 0,
        "metric_label": "fixture",
        "leader_name": "fixture",
        "hardware": "CPU",
    }
    manifest.write_text(
        json.dumps(
            {
                "as_of": "fixture",
                "axes": [axis],
                "evidence_notice": "fixture",
                "leaderboards_summary": [],
                "verified_full_suite_bars": [],
                "shared_core": {
                    "planes": [],
                    "sira_version": "fixture",
                    "evidencescene_version": "fixture",
                    "evidencescene_commit": "fixture",
                },
            }
        )
    )
    args = {
        "axis_id": "clock",
        "suite": "fixture",
        "track": "fixture",
        "policy_version": summary["policy_version"],
    }
    # Plant synthetic paths inside a nested field to exercise actual scrubbing,
    # independently of removal of the runner's top-level receipt_path.
    receipt["episodes"][0]["verify"]["metrics"]["diagnostic"] = [
        str(tmp_path / "private"),
        "/Users/example-fixture/run",
    ]
    path = runner.publish_receipt_to_local_leaderboard(receipt, **args)
    rows = record_benchmark_run.load_ledger(ledger)
    assert len(rows) == 1
    run_id = rows[0]["run_id"]
    rows[0]["score"] = -1
    record_benchmark_run.save_ledger(
        [*rows, {"run_id": "unrelated", "score": 42}], ledger
    )
    Clock.second += 1
    assert runner.publish_receipt_to_local_leaderboard(receipt, **args) == path
    clean = path.read_text()
    assert str(tmp_path) not in clean and "/Users/example-fixture" not in clean
    assert "receipt_path" not in json.loads(clean)
    assert json.loads(clean)["evidence_source"] == "fixture"
    rows = {r["run_id"]: r for r in record_benchmark_run.load_ledger(ledger)}
    assert len(ledger.read_text().splitlines()) == len(rows) == 2
    row = rows[run_id]
    assert row["score"] == 100 and rows["unrelated"]["score"] == 42
    assert row["evidence_source"] == "fixture" and row["official_submission"] is False
    (updated,) = json.loads(manifest.read_text())["axes"]
    assert updated["axis_id"] == "clock" and updated["sira_value"] == row["score"]
    assert (
        updated["receipt_path"]
        == row["receipt_path"]
        == path.relative_to(repo).as_posix()
    )
    assert updated["scope"] == row["scope"] == "partial_unseen"
    assert (repo / "docs" / "benchmarks.html").is_file()


def test_skill_invocation_rejects_changed_mounted_contract(promoted):
    ws, driver, summary = promoted
    kb = ExecutableKnowledgeBase(ws)
    policy = 'def run_policy(mcp, params):\n    return skills.invoke("clock", params)\n'
    for changed in (False, True):
        driver.spec = replace(driver.spec, has_mobile_base=changed)
        driver.reset("held_out", 1)
        server = SiraCanonicalMcpHost(driver).build_mcp_server()
        sha = compute_mcp_tools_sha256(_discovery(server))
        assert (sha != summary["mcp_tools_sha256"]) == changed
        (skill,) = kb.list_skills(current_tools_sha=sha)
        assert skill["status"] == ("stale_contract" if changed else "active")
        result = SiraAgentEngine.execute_compiled_policy(
            source=policy,
            server=server,
            journal_path=ws / "runtime" / "drift.sqlite",
            workspace_dir=ws,
            run_tag=f"drift-{changed}",
        )
        if changed:
            assert "non-active EKB skill" in result["runtime_error"]
            assert driver.step == 0
        else:
            assert result["runtime_error"] is None
            assert driver.verify_episode()["passed"]


def test_robo_helpers_run_without_io_or_state_mutation(tmp_path):
    driver = FixtureClockDriver()
    server = SiraCanonicalMcpHost(driver).build_mcp_server()
    policy = """def run_policy(mcp, params):
    point = [1.0, 2.0, 3.0]
    other = [2.0, 2.0, 3.0]
    return [robo.se3.vec3_dist(point, other), point, other]
"""
    for i in range(2):
        result = SiraAgentEngine.execute_compiled_policy(
            source=policy,
            server=server,
            journal_path=tmp_path / "math.sqlite",
            run_tag=f"math-{i}",
        )
        assert result["runtime_error"] is None and result["trace"] == []
        assert result["return_value"] == [1.0, [1.0, 2.0, 3.0], [2.0, 2.0, 3.0]]
    assert driver.step == 0
    with pytest.raises(TypeError):
        ROBO_SANDBOX_NAMESPACE.se3.vec3_dist = None


def test_cli_eval_loads_the_frozen_fixture_policy(promoted, monkeypatch):
    ws, _, summary = promoted
    frozen_file = ws / summary["promoted_skill_path"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_cap_workspace.py",
            "--workspace-id",
            ws.name,
            "--workspaces-root",
            str(ws.parent),
            "--driver",
            f"{__name__}:FixtureClockDriver",
            "--stage",
            "eval",
            "--no-evidencescene",
            "--policy-file",
            str(frozen_file),
            "--eval-tasks",
            "held_out:11",
            "--split-kind",
            "unseen_blind",
        ],
    )
    assert runner.main() == 0
    (recording,) = (ws / "recordings").glob("cap_eval_unseen_blind_*.json")
    receipt = json.loads(recording.read_text())
    assert receipt["policy_sha256"] == summary["policy_sha256"]
    assert receipt["passed"] == 1 and receipt["online_llm_calls"] == 0
    assert receipt["evidence_source"] == "fixture"


def test_spatial_read_uses_frame_cursor_without_actuating():
    import numpy as np

    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge

    driver = FixtureClockDriver()
    bundle = driver.read_raw_sensors()
    bridge = SiraEvidenceSceneBridge()
    server = SiraCanonicalMcpHost(driver, es_bridge=bridge).build_mcp_server()
    client = McpClient(transport="local", local_server=server)

    def summary():
        _, response, _ = client.rpc(
            "tools/call", {"name": "es_get_scene_summary", "arguments": {}}
        )
        return response["result"]["structuredContent"]

    try:
        assert summary()["status"] == "unavailable"
        frame = CalibratedRGBDFrame(
            camera_id="fixture",
            rgb_u8=np.zeros((48, 64, 3), np.uint8),
            depth_m=np.ones((48, 64), np.float32),
            intrinsics_3x3=np.array(
                [[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]
            ),
            world_from_camera_4x4=np.diag([1.0, -1.0, -1.0, 1.0]),
        )
        driver.read_raw_sensors = lambda: replace(bundle, frames=(frame,))
        cursor = summary()["cursor"]
        assert cursor and summary()["cursor"] == cursor
        assert driver.step == 0
    finally:
        bridge.close()


def test_provenance_gate_blocks_ghostwritten_or_tampered_policies(promoted, tmp_path):
    ws, driver, summary = promoted
    assert "instruction_override" not in inspect.signature(runner.run_stage1_evolve).parameters

    # 1. External handwritten script outside workspace EKB is rejected
    ghost_file = tmp_path / "ghostwritten_policy.py"
    ghost_file.write_text(
        'def run_policy(mcp, params):\n    mcp.hold(steps=1, command_id="ghost")\n    return {"status": "completed", "summary": "ghost"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside workspace EKB"):
        runner.run_stage2_eval(
            ws_dir=ws,
            driver=driver,
            bridge=None,
            policy_source=ghost_file.read_text(encoding="utf-8"),
            policy_origin=f"ekb_file:{ghost_file}",
            policy_file=ghost_file,
            eval_tasks=[("held_out", 1)],
            split_kind="unseen_blind",
        )

    # 2. Uncommitted manual edit to promoted skill.py inside workspace/knowledge is rejected
    skill_path = ws / summary["promoted_skill_path"]
    original_bytes = skill_path.read_bytes()
    tampered_src = (
        'def run_policy(mcp, params):\n'
        '    mcp.hold(steps=1, command_id="tampered-manual")\n'
        '    return {"status": "completed", "summary": "tampered"}\n'
    )
    try:
        skill_path.write_text(tampered_src, encoding="utf-8")
        with pytest.raises(ValueError, match="uncommitted manual edits"):
            runner.verify_sira_policy_provenance(
                ws_dir=ws,
                policy_source=tampered_src,
                policy_file=skill_path,
            )

        # 3a. Manual git commit without matching promoted skill SHA on main is rejected
        kb_dir = ws / "knowledge"
        subprocess.run(["git", "-C", str(kb_dir), "add", str(skill_path.relative_to(kb_dir))], check=True)
        subprocess.run(["git", "-C", str(kb_dir), "commit", "-m", "manual ghostwrite"], check=True)
        with pytest.raises(ValueError, match="does not match any clean main-branch promoted skill"):
            runner.verify_sira_policy_provenance(
                ws_dir=ws,
                policy_source=tampered_src,
                policy_file=skill_path,
            )

        # 3b. Even if the promoted Git tag on main is force-moved to tampered code, missing traces/llm_calls.jsonl AST lineage is rejected
        subprocess.run(["git", "-C", str(kb_dir), "tag", "-f", "policy/v0.1.0", "HEAD"], check=True)
        with pytest.raises(ValueError, match="no LLM synthesis lineage"):
            runner.verify_sira_policy_provenance(
                ws_dir=ws,
                policy_source=tampered_src,
                policy_file=skill_path,
            )
    finally:
        subprocess.run(["git", "-C", str(ws / "knowledge"), "reset", "--hard", "HEAD~1"], check=False)
        subprocess.run(["git", "-C", str(ws / "knowledge"), "tag", "-f", "policy/v0.1.0", "HEAD"], check=False)
        skill_path.write_bytes(original_bytes)

    # 4. Split quarantine rejects unseen_blind evaluations that overlap Stage-1 exposed (task_id, seed) pairs
    frozen_file = ws / summary["promoted_skill_path"]
    with pytest.raises(ValueError, match="Split quarantine violation"):
        runner.run_stage2_eval(
            ws_dir=ws,
            driver=driver,
            bridge=None,
            policy_source=frozen_file.read_text(encoding="utf-8"),
            policy_origin=f"ekb_file:{frozen_file}",
            policy_file=frozen_file,
            eval_tasks=[("clock", 0)],
            split_kind="unseen_blind",
        )


def test_spatial_queries_do_not_clear_pending_unknown_reconciliation(tmp_path):
    from sira.evidencescene_bridge import SiraEvidenceSceneBridge

    driver = FixtureClockDriver()
    bridge = SiraEvidenceSceneBridge()
    server = SiraCanonicalMcpHost(driver, es_bridge=bridge).build_mcp_server()
    orig_step = driver.step_actuators
    calls = {"n": 0}

    def flaky_step(cmd):
        calls["n"] += 1
        if calls["n"] == 1:
            return ActuatorReceipt(False, "unknown", cmd.command_id)
        return orig_step(cmd)

    driver.step_actuators = flaky_step  # type: ignore[method-assign]

    try:
        # Spatial `es_query_*` read MUST NOT clear pending_unknown, so subsequent actuation is refused at the hypervisor boundary
        bad_policy = """
def run_policy(mcp, params):
    assert "task_id" not in params and "seed" not in params
    first = mcp.hold(steps=1, command_id="cmd-1")
    mcp.es_query_affordances(entity_id="x")
    second = mcp.hold(steps=1, command_id="cmd-2")
    return {"status": "completed", "first": first, "second": second}
"""
        res_bad = SiraAgentEngine.execute_compiled_policy(
            source=bad_policy,
            server=server,
            params={"instruction": "advance clock"},
            journal_path=tmp_path / "bad_reconcile.sqlite",
            run_tag="bad-reconcile",
        )
        assert res_bad["pending_unknown"] is True
        assert calls["n"] == 1
        assert res_bad["return_value"]["second"]["status"] == "reconciliation_required"
        assert res_bad["return_value"]["second"]["receipt"] == "refused_pending_unknown"

        # Explicit `query_command_status` with matching command_id reconciles when driver ledger is terminal
        driver.query_command_status = lambda command_id: {  # type: ignore[method-assign]
            "found": True,
            "command_id": command_id,
            "status": "settled",
            "receipt": "done",
        }
        good_policy = """
def run_policy(mcp, params):
    mcp.hold(steps=1, command_id="cmd-1")
    mcp.query_command_status(command_id="cmd-1")
    mcp.hold(steps=1, command_id="cmd-2")
    return {"status": "completed"}
"""
        calls["n"] = 0
        res_good = SiraAgentEngine.execute_compiled_policy(
            source=good_policy,
            server=server,
            params={"instruction": "advance clock"},
            journal_path=tmp_path / "good_reconcile.sqlite",
            run_tag="good-reconcile",
        )
        assert res_good["runtime_error"] is None
        assert res_good["pending_unknown"] is False
    finally:
        bridge.close()


def test_arch_review_round2_isolation_and_wal_invariants(promoted, tmp_path):
    from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast

    ws, driver, _summary = promoted

    # 1 & 4. Stage-1 LLM prompts NEVER expose harness tools (`reset_task`, `verify_task`) or manipulation coaching
    llm_rows = [
        json.loads(ln)
        for ln in (ws / "traces" / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert llm_rows
    assert driver.private_reset_viewpoint == _PRIVATE_RESET_VIEWPOINT
    assert any("recommended_viewpoint_xyz_m" in row["prompt"] for row in llm_rows)
    for row in llm_rows:
        p_txt = row["prompt"]
        assert "reset_task" not in p_txt
        assert "verify_task" not in p_txt
        assert all(str(coordinate) not in p_txt for coordinate in _PRIVATE_RESET_VIEWPOINT)
        assert "grasp retention" not in p_txt.lower()
        assert "drop slots" not in p_txt.lower()

    # 3. Manual console edits (`manual_edit`) are isolated at promotion and rejected by EKB `promote_verified_skill_to_main`
    kb = ExecutableKnowledgeBase(ws)
    with pytest.raises(ValueError, match="manual console edit"):
        kb.promote_verified_skill_to_main(
            embodiment_id="fixture_clock",
            evidence_source="fixture",
            mcp_tools_sha256="1234567890abcdef",
            task_id="clock",
            task_instruction="Hold for ticks 1",
            policy_source='def run_policy(mcp, params):\n    return {"status": "completed"}\n',
            verify_result={"passed": True},
            author_origin="manual_edit",
        )

    # 5. WAL claim ID is injected into outgoing actuation args when omitted and reconciles via driver authority after cache wipe
    seen_cmd_ids: list[str] = []
    orig_step = driver.step_actuators

    def capture_step(cmd):
        seen_cmd_ids.append(cmd.command_id)
        return orig_step(cmd)

    driver.step_actuators = capture_step  # type: ignore[method-assign]
    host = SiraCanonicalMcpHost(driver, es_bridge=None, include_harness_tools=True)
    server = host.build_mcp_server()
    client = McpClient(transport="local", local_server=server)
    from sira.mcp_protocol import filter_policy_visible_tools

    _, t_resp, _ = client.rpc("tools/list", {})
    policy_tools = filter_policy_visible_tools((t_resp.get("result") or {}).get("tools") or [])
    policy_names = [t["name"] for t in policy_tools]
    assert "reset_task" not in policy_names and "verify_task" not in policy_names
    bad_ast = check_mcp_policy_ast(
        'def run_policy(mcp, params):\n    mcp.verify_task()\n    return {"status": "completed"}\n',
        allowed_tools=policy_names,
        tools=policy_tools,
    )
    assert not bad_ast["compliant"]

    orig_rpc = client.rpc

    def rpc_drop_gripper_reply(method, params=None):
        res = orig_rpc(method, params)
        if method == "tools/call" and isinstance(params, dict) and params.get("name") == "set_gripper":
            raise TimeoutError("simulated transport lost reply after host execution")
        return res

    client.rpc = rpc_drop_gripper_reply  # type: ignore[method-assign]
    proxy = GovernedMcpProxy(
        client,
        policy_tools,
        journal_path=tmp_path / "wal_bind.sqlite",
        run_tag="wal-bind",
        block_actuation_on_pending_unknown=True,
    )
    with pytest.raises(TimeoutError):
        proxy.set_gripper(preset="close")
    assert seen_cmd_ids and seen_cmd_ids[-1] == proxy.pending_unknown_command_id
    dispatched_cid = seen_cmd_ids[-1]

    # Simulate host cache loss (process restart) + driver persistent authority reconciliation
    host._command_ledger.clear()
    driver.query_command_status = lambda cid: (  # type: ignore[method-assign]
        {"found": True, "command_id": cid, "status": "settled", "receipt": "done"}
        if cid == dispatched_cid
        else {"found": False, "command_id": cid, "status": "not_found"}
    )
    rec_status = proxy.query_command_status(command_id=dispatched_cid)
    assert rec_status["status"] == "settled"
    assert proxy.pending_unknown is False

    # 6 & 7. Scoped FACTS/FORBIDDEN isolation across tiers/contracts + scoped BENCHMARK_LOG staging
    iso_ws = tmp_path / "iso_ws"
    iso_kb = ExecutableKnowledgeBase(iso_ws)
    iso_kb.record_discovery_and_probe(
        embodiment_id="arm_a",
        evidence_source="simulator",
        mcp_tools_sha256="aaaa1111bbbb2222cccc",
        tools=[],
        task_id="sim_probe",
        round_idx=1,
        probe_source="def run_probe(mcp):\n    s = mcp.get_robot_state()\n    return {'sim_only_marker': s['step_id']}\n",
        finding={"methods_called": ["get_robot_state"], "wall_s": 0.1, "return_value": {"sim_only_marker": 42}},
        obs_snapshot={},
        mcp_trace=[{"step": 1, "action": "get_robot_state", "state": "done", "probe_payload": {"step_id": 42}}],
    )
    iso_kb.record_discovery_and_probe(
        embodiment_id="arm_a",
        evidence_source="physical_robot",
        mcp_tools_sha256="dddd3333eeee4444ffff",
        tools=[],
        task_id="phys_probe",
        round_idx=1,
        probe_source="def run_probe(mcp):\n    s = mcp.get_robot_state()\n    return {'phys_marker': s['step_id']}\n",
        finding={"methods_called": ["get_robot_state"], "wall_s": 0.1, "return_value": {"phys_marker": 99}},
        obs_snapshot={},
        mcp_trace=[{"step": 1, "action": "get_robot_state", "state": "done", "probe_payload": {"step_id": 99}}],
    )
    phys_block = iso_kb.render_prompt_knowledge_block(
        embodiment_id="arm_a",
        mcp_tools_sha256="dddd3333eeee4444ffff",
        evidence_source="physical_robot",
    )
    assert "phys_marker" in phys_block
    assert "sim_only_marker" not in phys_block

    stray = iso_kb.repo_dir / "UNRELATED_SCRATCH.txt"
    stray.write_text("do not stage during eval", encoding="utf-8")
    iso_kb.record_blind_eval_receipt(
        policy_version="policy/v0.1.0",
        policy_sha256="deadbeef" * 8,
        mcp_tools_sha256="dddd3333eeee4444ffff",
        split_kind="unseen_blind",
        passed=1,
        total=1,
    )
    tracked = subprocess.check_output(
        ["git", "-C", str(iso_kb.repo_dir), "ls-files", "--", "UNRELATED_SCRATCH.txt"],
        text=True,
    ).strip()
    assert tracked == ""

    # 2. Gate-2 reset failure raises BackendResetError and never silently credits previous scene
    err_engine = SiraAgentEngine(
        workspace_dir=tmp_path / "gate2_ws",
        resolve_mcp_client=lambda: (client, "local:test"),
        llm_fn=lambda _p: {"source": 'def run_policy(mcp, params):\n    return {"status": "completed"}\n', "model": "m"},
    )
    from sira.agent_engine import BackendResetError

    def broken_reset(task_id, seed=0):
        raise RuntimeError("sim reset crashed")

    driver.reset = broken_reset  # type: ignore[method-assign]
    _, all_tools_resp, _ = client.rpc("tools/list", {})
    all_tools = (all_tools_resp.get("result") or {}).get("tools") or []
    with pytest.raises(BackendResetError):
        err_engine._reset_backend_if_supported(client, all_tools, "clock", 99, strict=True)
    # Missing reset_task capability is also rejected when independent episode identity is required
    with pytest.raises(BackendResetError, match="no reset_task capability"):
        err_engine._reset_backend_if_supported(client, policy_tools, "clock", 99, strict=True, require_episode_identity=True)


def test_arch_review_round3_four_release_gates(promoted, tmp_path):
    from sira.mcp_protocol import filter_policy_visible_tools
    from sira.sandbox import GovernedMcpProxy

    ws, driver, summary = promoted

    # 1. Explicit terminal allowlist & returned command_id validation on reconciliation
    host = SiraCanonicalMcpHost(driver, es_bridge=None, include_harness_tools=False)
    server = host.build_mcp_server()
    client = McpClient(transport="local", local_server=server)
    _, t_resp, _ = client.rpc("tools/list", {})
    policy_tools = filter_policy_visible_tools((t_resp.get("result") or {}).get("tools") or [])

    orig_step = driver.step_actuators
    driver.step_actuators = lambda cmd: ActuatorReceipt(False, "unknown", cmd.command_id)  # type: ignore[method-assign]
    proxy = GovernedMcpProxy(
        client,
        policy_tools,
        journal_path=tmp_path / "strict_reconcile.sqlite",
        run_tag="strict-rec",
        block_actuation_on_pending_unknown=True,
    )
    proxy.set_gripper(preset="close", command_id="cmd-strict-1")
    assert proxy.pending_unknown is True

    # Nonterminal status ("in_flight") MUST keep pending_unknown == True
    driver.query_command_status = lambda cid: {"found": True, "command_id": cid, "status": "in_flight"}  # type: ignore[method-assign]
    proxy.query_command_status(command_id="cmd-strict-1")
    assert proxy.pending_unknown is True

    # Mismatched returned command_id MUST NOT overwrite ID or clear pending_unknown
    driver.query_command_status = lambda _cid: {"found": True, "command_id": "wrong-id", "status": "settled"}  # type: ignore[method-assign]
    mis_res = proxy.query_command_status(command_id="cmd-strict-1")
    assert mis_res["status"] == "id_mismatch"
    assert proxy.pending_unknown is True

    # Matching returned command_id + explicit terminal status ("settled") reconciles cleanly
    driver.query_command_status = lambda cid: {"found": True, "command_id": cid, "status": "settled"}  # type: ignore[method-assign]
    ok_res = proxy.query_command_status(command_id="cmd-strict-1")
    assert ok_res["status"] == "settled"
    assert proxy.pending_unknown is False
    driver.step_actuators = orig_step  # type: ignore[method-assign]

    # 2. Nested `verify_episode()["metrics"]["pbw"]` / `["e2e"]` (RoboColiseumDriver shape) populates mean_pbw & e2e_rate
    orig_verify = driver.verify_episode
    driver.verify_episode = lambda: {  # type: ignore[method-assign]
        "passed": True,
        "evidence_source": "fixture",
        "metrics": {"pbw": 0.625, "e2e": 1.0, "ticks": driver.step},
    }
    try:
        pbw_receipt = runner.run_stage2_eval(
            ws_dir=ws,
            driver=driver,
            bridge=None,
            policy_source=summary["policy_source"],
            policy_origin=summary["source_origin"],
            policy_version=summary["policy_version"],
            eval_tasks=[("held_out_pbw", 11)],
            split_kind="unseen_blind",
        )
        assert pbw_receipt["mean_pbw"] == pytest.approx(0.625)
        assert pbw_receipt["e2e_rate"] == pytest.approx(1.0)
    finally:
        driver.verify_episode = orig_verify  # type: ignore[method-assign]

    # 3. Stage-2 URDF kinematics drift gate (`stale_kinematics`) rejects drifted URDF even when MCP tool schema is identical
    orig_spec = driver.spec
    driver.spec = replace(orig_spec, urdf_xml="<robot name='drifted_kinematics'/>")
    try:
        with pytest.raises(ValueError, match="stale_kinematics"):
            runner.run_stage2_eval(
                ws_dir=ws,
                driver=driver,
                bridge=None,
                policy_source=summary["policy_source"],
                policy_origin=summary["source_origin"],
                policy_version=summary["policy_version"],
                eval_tasks=[("held_out_kin", 13)],
                split_kind="unseen_blind",
            )
    finally:
        driver.spec = orig_spec

    # 4. Exposure reconstruction on missing manifest, corrupt manifest rejection, and official suite completeness gate
    exp_file = ws / "runtime" / "stage1_exposure.json"
    saved_exp = exp_file.read_bytes()
    try:
        exp_file.unlink()
        # Reconstructs verified_seeds [0, 1] for `clock` from EKB meta.json & recordings and blocks overlap
        with pytest.raises(ValueError, match="Split quarantine violation"):
            runner.run_stage2_eval(
                ws_dir=ws,
                driver=driver,
                bridge=None,
                policy_source=summary["policy_source"],
                policy_origin=summary["source_origin"],
                policy_version=summary["policy_version"],
                eval_tasks=[("clock", 1)],
                split_kind="unseen_blind",
            )
        # Corrupt exposure manifest fails closed instead of falling back to empty set
        exp_file.write_text("{corrupt json", encoding="utf-8")
        with pytest.raises(ValueError, match="Unreadable Stage-1 exposure manifest"):
            runner.run_stage2_eval(
                ws_dir=ws,
                driver=driver,
                bridge=None,
                policy_source=summary["policy_source"],
                policy_origin=summary["source_origin"],
                policy_version=summary["policy_version"],
                eval_tasks=[("held_out_ok", 17)],
                split_kind="unseen_blind",
            )
    finally:
        exp_file.write_bytes(saved_exp)

    # Full official frozen publication rejects incomplete episode count vs `benchmarks/official_suite_manifests.json`
    partial_as_full = {**pbw_receipt, "split_kind": "full_official_frozen"}
    with pytest.raises(ValueError, match="official manifest requires 48"):
        runner.publish_receipt_to_local_leaderboard(
            partial_as_full,
            axis_id="ladder_se_lite",
            suite="LADDER",
            track="SimplerEnv-Long Lite",
            policy_version=summary["policy_version"],
        )


def test_sira_891_robot_state_merge_ephemeral_restore_and_whole_arm_forwarding():
    import numpy as np
    from evidencescene import HoldEntity
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge

    frame = CalibratedRGBDFrame(
        camera_id="cam_head",
        rgb_u8=np.full((48, 64, 3), 120, dtype=np.uint8),
        depth_m=np.full((48, 64), 0.75, dtype=np.float32),
        intrinsics_3x3=np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]),
        world_from_camera_4x4=np.diag([1.0, -1.0, -1.0, 1.0]),
    )
    cap_a = [{"p0_xyz_m": [0.10, 0.0, 0.10], "p1_xyz_m": [0.25, 0.0, 0.25], "radius_m": 0.04}]
    with SiraEvidenceSceneBridge(scene_id="sira_891_cell") as bridge:
        assert bridge.available is True
        # 1. Pose+capsule ingest followed by pose-only ingest MUST preserve stored capsules (link_capsules_world=None)
        bridge.ingest_bundle(
            [frame],
            turn=1,
            stride=1,
            effector_poses_world={"hand": [0.30, 0.0, 0.20]},
            robot_link_capsules_world=cap_a,
            run_tracking=False,
        )
        # Bind held item directly on ES writer (absent from bridge._held_entity_by_effector shadow dict)
        bridge.scene.writer.update_entity("cup_0", HoldEntity(effector_id="hand"))
        snap1 = bridge.scene.queries.snapshot().to_dict()
        rs1 = snap1["robot_states"]["default"]
        assert len(rs1["link_capsules_world"]) == 1
        assert rs1["effectors"]["hand"]["held_entity_id"] == "cup_0"

        # Pose-only ingest (`robot_link_capsules_world=None`) MUST preserve both stored capsules AND held_entity_id (UNSET)!
        bridge.ingest_bundle(
            [frame],
            turn=2,
            stride=1,
            effector_poses_world={"hand": [0.32, 0.01, 0.22]},
            robot_link_capsules_world=None,
            run_tracking=False,
        )
        snap2 = bridge.scene.queries.snapshot().to_dict()
        rs2 = snap2["robot_states"]["default"]
        assert len(rs2["link_capsules_world"]) == 1
        assert rs2["effectors"]["hand"]["held_entity_id"] == "cup_0"

        # 2. Fresh scene with 0 baseline capsules: ephemeral capsule query MUST clear back to 0 (not leak!)
        bridge.reset(reason="ephemeral_clear_check")
        bridge.ingest_bundle([frame], turn=1, stride=1, run_tracking=False)
        bridge.register_receptacle(
            "zone_a",
            mode="surface",
            center_world_xyz_m=[0.0, 0.0, -0.75],
            half_extents_xy_m=[0.15, 0.15],
            floor_z_m=-0.75,
            rim_z_m=-0.73,
        )
        bridge.verify_receptacle_stability(
            "zone_a",
            robot_link_capsules_world=[{"p0_xyz_m": [0.0, -0.1, -0.5], "p1_xyz_m": [0.0, 0.1, -0.5], "radius_m": 0.08}],
        )
        snap_after = bridge.scene.queries.snapshot().to_dict()
        rs_after = (snap_after.get("robot_states") or {}).get("default") or {}
        assert len(rs_after.get("link_capsules_world") or ()) == 0

        # 3. check_whole_arm_clearance forwards ES v0.13 WholeArmTrajectoryQuery fields (effector_poses_world, max_link_rotation_rad)
        wa_res = bridge.check_whole_arm_clearance(
            [cap_a, cap_a],
            effector_poses_world=[[0.30, 0.0, 0.20], [0.31, 0.0, 0.21]],
            max_link_rotation_rad=0.50,
            step_m=0.02,
        )
        assert wa_res["status"] in ("clear", "unknown", "blocked")


def test_sira_5wq_5z7_05o_lle_mcp_enums_summary_dedup_perception_attribution_and_pin_bounds(tmp_path):
    from dataclasses import replace
    import numpy as np

    from sira.attribution import classify_mcp_execution
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec, format_mcp_tool_signatures
    from sira.sandbox import GovernedMcpProxy

    # --- 1. sira-5wq: enum & safety optional kwargs prioritized under max_optional + fail-closed enum validation ---
    srv_enum = McpServer("enum_test")
    srv_enum.register_tool(
        McpToolSpec(
            name="move_eef",
            description="Test actuation signature rendering.",
            input_schema={
                "type": "object",
                "required": ["xyz"],
                "properties": {
                    "xyz": {"type": "array"},
                    "by_world_xyz": {"type": "array"},
                    "frame": {"type": "string"},
                    "pitch_deg": {"type": "number"},
                    "yaw_deg": {"type": "number"},
                    "roll_deg": {"type": "number"},
                    "speed": {"type": "number"},
                    "grip": {"type": "string", "enum": ["hold", "open", "close"]},
                    "dry_run": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            read_only=False,
            idempotent=False,
        ),
        lambda args: {"status": "ok", "grip": args.get("grip", "hold")},
    )
    sig = format_mcp_tool_signatures(srv_enum.list_tools_dicts(), max_optional=3)
    assert 'grip=<"hold"|"open"|"close">' in sig
    assert "dry_run=?" in sig
    cli_enum = McpClient(transport="local", local_server=srv_enum)
    _, bad_resp, _ = cli_enum.rpc("tools/call", {"name": "move_eef", "arguments": {"xyz": [0, 0, 0], "grip": "keep"}})
    assert "error" in bad_resp and bad_resp["error"]["code"] == -32602
    assert "allowed: ['hold', 'open', 'close']" in bad_resp["error"]["message"]

    # --- 2. sira-5z7: es_get_scene_summary concept_segmenter_available warning + no duplicate `entities` bloat ---
    driver = FixtureClockDriver()
    bundle0 = driver.read_raw_sensors()
    frame = CalibratedRGBDFrame(
        camera_id="fixture",
        rgb_u8=np.full((48, 64, 3), 128, dtype=np.uint8),
        depth_m=np.full((48, 64), 0.80, dtype=np.float32),
        intrinsics_3x3=np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]),
        world_from_camera_4x4=np.diag([1.0, -1.0, -1.0, 1.0]),
    )
    driver.read_raw_sensors = lambda: replace(bundle0, frames=(frame,))
    with SiraEvidenceSceneBridge(scene_id="sira_5z7_lle_cell", max_pinned_cursors=4) as bridge:
        host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
        server = host.build_mcp_server()
        client = McpClient(transport="local", local_server=server)

        _, sum_resp, _ = client.rpc(
            "tools/call",
            {"name": "es_get_scene_summary", "arguments": {"concepts": ["purple five-pointed star block"]}},
        )
        sc_sum = sum_resp["result"]["structuredContent"]
        assert sc_sum["concept_segmenter_available"] is False
        assert sc_sum["reason"] == "concept_segmenter_unavailable"
        assert any("concept_segmenter_unavailable" in w for w in sc_sum["warnings"])
        assert "entities" not in sc_sum and "entity_states_3d" in sc_sum

        # --- 3. sira-05o: Plane-2 es_* JSON-RPC -32000 backend crash attributes to layer="perception" ---
        def _crash_precision(_args):
            raise IndexError("index 1280 is out of bounds for axis 1 with size 1280")

        spec_pf, orig_pf = server._tools["es_query_precision_feature"]
        server._tools["es_query_precision_feature"] = (spec_pf, _crash_precision)
        proxy = GovernedMcpProxy(
            client,
            server.list_tools_dicts(),
            journal_path=tmp_path / "proxy.sqlite",
            run_tag="t-05o",
        )
        err_msg = None
        try:
            proxy.es_query_precision_feature(roi_center_xyz_m=[0.35, 0.0, 0.93], radius_m=0.45)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
        server._tools["es_query_precision_feature"] = (spec_pf, orig_pf)
        assert err_msg is not None and proxy.last_rpc_error is not None
        assert proxy.last_rpc_error["code"] == -32000
        attr = classify_mcp_execution(
            ast_check={"compliant": True, "violations": []},
            proxy=proxy,
            verify_result=None,
            runtime_error=err_msg,
        )
        assert attr["layer"] == "perception"
        assert attr["code"] == "perception_backend_error"
        assert attr["recommended_owner"] == "perception_owner"
        assert attr["auto_repair_eligible"] is False

        # --- 4. sira-lle: >max_pinned_cursors combined pins never overflow, release unpins grasp, 3D wps inherit R_eef ---
        bridge.reset(reason="pin_and_rot_test")
        rot_90_y = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        for t_idx in range(1, 10):
            d_img = np.full((48, 64), 0.70 + 0.005 * t_idx, dtype=np.float32)
            d_img[18:30, 24:40] = 0.52  # foreground object
            fr_t = replace(frame, depth_m=d_img)
            ingested = bridge.ingest_bundle(
                [fr_t],
                turn=t_idx,
                stride=1,
                effector_poses_world={"right": {"xyz_m": [0.25, -0.10, -0.52], "rot_3x3": rot_90_y}},
                run_tracking=False,
            )
            lbl = "episode_baseline" if t_idx == 1 else f"user_pin_{t_idx}"
            pin_out = bridge.pin_cursor(label=lbl)
            assert pin_out["status"] == "ok", pin_out
            assert ingested["reference_poses_xyz_m"]["right"] == pytest.approx([0.25, -0.10, -0.52])
            receipt = bridge.scene.pinned_cursors()
            assert 0 < len(getattr(receipt, "pinned_cursors", receipt)) <= 4

        eids = list((bridge.get_entity_states().get("entity_states_3d") or {}).keys())
        target_eid = eids[0] if eids else "obj_0"
        held_eid = bridge.mark_effector_held("right", entity_id=target_eid)
        assert held_eid == target_eid
        assert target_eid in bridge._grasp_pin_by_entity
        grasp_rev = bridge._grasp_pin_by_entity[target_eid]["revision"]

        # Spy on SweptPathQuery waypoints passed to scene.queries.check_clearance: 3D waypoints MUST carry rot_90_y!
        captured_wps: list[Any] = []
        orig_cc = bridge.scene.queries.check_clearance

        def _spy_cc(spec_q, **kw):
            captured_wps.extend(spec_q.waypoints)
            return orig_cc(spec_q, **kw)

        bridge.scene.queries.check_clearance = _spy_cc
        try:
            bridge.check_swept_clearance([[0.25, -0.10, -0.52], [0.30, -0.10, -0.45]], effector_id="right")
        finally:
            bridge.scene.queries.check_clearance = orig_cc
        assert len(captured_wps) == 2
        R_wp0 = np.asarray(captured_wps[0], dtype=np.float64)[:3, :3]
        assert np.allclose(R_wp0, np.asarray(rot_90_y, dtype=np.float64), atol=1e-6)

        # Releasing the effector automatically unpins grasp_<eid>
        bridge.mark_effector_released("right")
        assert target_eid not in bridge._grasp_pin_by_entity
        # Only remains if explicitly caller-pinned; auto grasp pin is removed from _auto_pinned_cursors
        assert all(c.get("revision") != grasp_rev for c in bridge._auto_pinned_cursors)


def test_sira_v1n_and_7gq_generic_trace_compaction_digest_ordering_and_pure_urdf_preview_ik(tmp_path):
    import json
    import numpy as np

    from benchmarks.drivers._ladder_arm import solve_urdf_chain_ik
    from benchmarks.drivers.ladder_robotarena_driver import (
        _ARM_CHAIN,
        _WIDOWX_FLANGE_IN_GRIPPER,
        _WIDOWX_LIMITS,
    )
    from benchmarks.drivers.ladder_robolab_driver import LadderRoboLabDriver
    from sira.mcp_protocol import McpClient, McpServer, McpToolSpec
    from sira.robot_driver import ActuatorCommand
    from sira.sandbox import GovernedMcpProxy
    from sira.self_audit import build_causal_episode_digest, compact_json_preview
    from tests.test_m2_ladder_ra_rl_drivers import LabBus

    # --- 1. sira-v1n: structure-aware JSON compaction + priority digest key ordering ---
    big_payload = {
        "records": {
            f"item_{i}": {
                "coords": [0.1 * i, -0.05 * i, 0.3 + 0.01 * i],
                "notes": "x" * 180,
                "nested": {"a": 1, "b": 2, "c": [10, 20, 30, 40, 50, 60, 70, 80, 90]},
            }
            for i in range(20)
        },
        "status": "ok",
        "ok": False,
        "count": 20,
        "reason": "late_envelope_field_must_survive",
    }
    preview = compact_json_preview(big_payload, max_chars=960)
    assert len(preview) <= 960
    parsed_prev = json.loads(preview)
    assert parsed_prev["status"] == "ok"
    assert parsed_prev["ok"] is False
    assert parsed_prev["count"] == 20
    assert parsed_prev["reason"] == "late_envelope_field_must_survive"
    assert "records" in parsed_prev and "__more_keys__" in parsed_prev["records"]

    srv = McpServer("v1n_test")
    srv.register_tool(
        McpToolSpec(name="bulk_read", description="Bulk read.", input_schema={"type": "object"}, read_only=True),
        lambda _a: big_payload,
    )
    srv.register_tool(
        McpToolSpec(name="act_step", description="Act step.", input_schema={"type": "object"}, read_only=False, idempotent=False),
        lambda _a: {"status": "ok", "ok": True, "physical_steps": 4, "remaining_steps": 100},
    )
    cli = McpClient(transport="local", local_server=srv)
    proxy = GovernedMcpProxy(cli, srv.list_tools_dicts(), journal_path=tmp_path / "v1n.sqlite", run_tag="v1n", max_calls=80)
    for _ in range(25):
        proxy.bulk_read()
        proxy.act_step()
    digest = build_causal_episode_digest(
        proxy.trace,
        return_value={"final_phase": "deposited", "items_placed": 3},
        verify_result={"passed": False, "metrics": {"stationary_ticks": 5}},
    )
    keys = list(digest.keys())
    assert keys.index("return_summary") < keys.index("anomalous_and_negative_calls")
    assert keys.index("tail_calls") < keys.index("anomalous_and_negative_calls")
    assert keys.index("tail_calls") < keys.index("actuation_timeline")
    clipped_12k = json.dumps(digest, ensure_ascii=False)[:12000]
    assert '"return_summary"' in clipped_12k and '"deposited"' in clipped_12k
    assert '"tail_calls"' in clipped_12k
    assert len(digest["anomalous_and_negative_calls"]) >= 1  # ok=False envelope detected generically!

    # --- 2. sira-7gq: pure-URDF 6-DoF kinematic reachability check in preview_motion & move_arms ---
    lab_drv = LadderRoboLabDriver(process_factory=LabBus)
    lab_drv.reset("pick_cube", seed=0)
    ok_prev = lab_drv.step_actuators(
        ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [[0.35, 0.10, 0.22, 0.3]]})
    )
    assert ok_prev.ok is True and ok_prev.physical_steps == 0
    assert "urdf_ik" in ok_prev.telemetry["checks"]

    # Exact sira-7gq outer-upper AABB corner [0.667, 0.002, 0.546] (inside AABB [-0.10..0.78, -0.50..0.50, 0.038..0.90]
    # yet 0.744 m > 0.719 m Franka Panda shoulder-to-wrist reach) MUST return limit_refusal with 0 physical steps!
    corner_panda = [0.667, 0.002, 0.546]
    bad_prev = lab_drv.step_actuators(
        ActuatorCommand(kind="preview_motion", payload={"waypoints_xyz_m": [corner_panda]})
    )
    assert bad_prev.ok is False and bad_prev.status == "limit_refusal" and bad_prev.physical_steps == 0
    assert "urdf_" in (bad_prev.violated_limit or "")
    bad_move = lab_drv.step_actuators(
        ActuatorCommand(kind="move_arms", command_id="7gq-refuse", payload={"waypoints_by_arm": {"arm": [[0.30, 0.0, 0.20], corner_panda]}})
    )
    assert bad_move.ok is False and bad_move.status == "limit_refusal" and bad_move.physical_steps == 0

    # Also verify 6-DoF WidowX 250S URDF chain rejects outer AABB corner [0.52, 0.32, 0.38] while accepting [0.28, 0.05, 0.16]
    fl_ok = np.diag([1.0, -1.0, -1.0, 1.0])
    fl_ok[:3, 3] = [0.28, 0.05, 0.17]
    wx_ok, _, _, _ = solve_urdf_chain_ik(fl_ok, _ARM_CHAIN, _WIDOWX_LIMITS, _WIDOWX_FLANGE_IN_GRIPPER)
    assert wx_ok is True
    fl_bad = np.diag([1.0, -1.0, -1.0, 1.0])
    fl_bad[:3, 3] = [0.52, 0.32, 0.39]
    wx_bad, _, wx_reason, _ = solve_urdf_chain_ik(fl_bad, _ARM_CHAIN, _WIDOWX_LIMITS, _WIDOWX_FLANGE_IN_GRIPPER)
    assert wx_bad is False and wx_reason is not None and "urdf_" in wx_reason


def test_sira_c3c_fw7_dl8_prompt_schema_alignment_repair_ranking_and_fixed_cam_clearance(tmp_path):
    from dataclasses import replace
    import numpy as np

    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
    from sira.mcp_protocol import McpClient
    from sira.self_audit import rank_offline_repair_candidate, summarize_failed_iteration_regression

    # --- 1. sira-fw7: principled candidate ranking + reverted-attempt regression summary ---
    iter_0_stub = {
        "iter_index": 0,
        "source": "def run_policy(mcp, params):\n    return {'status': 'blocked'}\n",
        "ast_check": {"compliant": True},
        "attribution": {"layer": "policy", "code": "premature_exit_with_budget"},
        "execution": {
            "task_passed": False,
            "queried_after_unknown": True,
            "schema_key_misses": [],
            "limit_refusals": [],
            "mcp_trace": [
                {"step": 1, "action": "obs_a", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
                {"step": 2, "action": "obs_b", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
            ],
            "return_value": {"status": "blocked", "reason": "no_target"},
            "verify_result": {"passed": False, "metrics": {"native_score_100": 0.0}},
        },
    }
    iter_2_active = {
        "iter_index": 2,
        "source": "def run_policy(mcp, params):\n    mcp.set_gripper(preset='open')\n    return {'status': 'unknown_hover'}\n",
        "ast_check": {"compliant": True},
        "attribution": {"layer": "policy", "code": "schema_key_miss"},
        "execution": {
            "task_passed": False,
            "queried_after_unknown": True,
            "schema_key_misses": [{"step": 5, "tool": "preview_motion", "missing_key": "decision"}],
            "limit_refusals": [],
            "mcp_trace": [
                {"step": 1, "action": "obs_a", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
                {"step": 2, "action": "obs_b", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
                {"step": 3, "action": "act_grip", "read_only": False, "state": "done", "telemetry": {"phys_steps": 4}, "result_preview": '{"ok":true,"status":"done"}'},
                {"step": 4, "action": "obs_c", "read_only": True, "state": "ok", "result_preview": '{"status":"ok"}'},
            ],
            "return_value": {"status": "unknown_hover", "hover_z": 0.104},
            "verify_result": {"passed": False, "metrics": {"native_score_100": 0.0}},
        },
    }
    iter_3_early_exit = replace_dict = {
        **iter_0_stub,
        "iter_index": 3,
        "execution": {
            **iter_0_stub["execution"],
            "mcp_trace": [
                {"step": 1, "action": "obs_a", "read_only": True, "state": "unknown", "result_preview": '{"ok":false,"reason":"aborted_early"}'}
            ],
            "return_value": {"status": "failed", "reason": "aborted_before_grasp"},
        },
    }
    # Active candidate with non-read-only progress MUST outrank both 0-actuation early-exit stubs!
    assert rank_offline_repair_candidate(iter_2_active) > rank_offline_repair_candidate(iter_0_stub)
    assert rank_offline_repair_candidate(iter_2_active) > rank_offline_repair_candidate(iter_3_early_exit)
    reg_txt = summarize_failed_iteration_regression(iter_3_early_exit)
    assert "iter_3:" in reg_txt and "aborted_before_grasp" in reg_txt and "aborted_early" in reg_txt

    # --- 2. sira-c3c: compile & repair prompts never instruct reading undeclared `valid == False` ---
    driver = FixtureClockDriver()
    driver._spec = replace(driver.get_embodiment_spec(), max_jaw_width_m=0.075, cameras=("main",), has_mobile_base=False, has_head=False)
    host = SiraCanonicalMcpHost(driver)
    server = host.build_mcp_server()
    engine = SiraAgentEngine(
        workspace_dir=tmp_path / "c3c_ws",
        resolve_mcp_client=lambda: (McpClient(transport="local", local_server=server), "local:test"),
    )
    tools = server.list_tools_dicts()
    _, compile_p = engine._build_compile_prompt(tools=tools, obs={"step_id": 0}, prev_iter=None, negative_history=[])
    _, repair_p = engine._build_compile_prompt(
        tools=tools,
        obs={"step_id": 0},
        prev_iter=iter_2_active,
        negative_history=[reg_txt],
        reverted_regressions=[reg_txt],
    )
    assert "valid == False" not in compile_p and "valid == False" not in repair_p
    assert "Reverted Newer Attempt(s)" in repair_p and "aborted_before_grasp" in repair_p

    # --- 3. sira-dl8: embodiment-scaled TCP capsule + out_of_camera_fov & fixed_only camera hint ---
    t_len, t_rad = driver.get_embodiment_spec().effective_tool_capsule_dims()
    assert 0.030 <= t_len <= 0.042 and t_rad <= 0.022  # 0.036 m for 75mm WidowX jaw, NOT 0.085 m!
    # Camera looking horizontally along +X from [0, 0, 0.10] (vertical FOV covers z in ~[-0.15, +0.35] at x=0.50; z=0.65 is above FOV!)
    T_wc = np.array(
        [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.10], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    frame = CalibratedRGBDFrame(
        camera_id="main",
        rgb_u8=np.full((48, 64, 3), 120, dtype=np.uint8),
        depth_m=np.full((48, 64), 0.90, dtype=np.float32),
        intrinsics_3x3=np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]),
        world_from_camera_4x4=T_wc,
    )
    bundle0 = driver.read_raw_sensors()
    driver.read_raw_sensors = lambda: replace(bundle0, frames=(frame,))
    with SiraEvidenceSceneBridge(scene_id="sira_dl8_cell") as bridge:
        host_es = SiraCanonicalMcpHost(driver, es_bridge=bridge)
        srv_es = host_es.build_mcp_server()
        cli_es = McpClient(transport="local", local_server=srv_es)
        cli_es.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})

        # In-FOV trajectory [0.45, 0.0, 0.10] -> [0.45, 0.0, 0.14] stays inside frustum with 0.036 m capsule -> clear!
        _, in_fov_resp, _ = cli_es.rpc(
            "tools/call",
            {"name": "es_check_swept_clearance", "arguments": {"waypoints": [[0.45, 0.0, 0.10], [0.45, 0.0, 0.14]]}},
        )
        sc_in = in_fov_resp["result"]["structuredContent"]
        assert sc_in["decision"] == "clear", sc_in

        # Above-FOV trajectory [0.45, 0.0, 0.55] -> [0.45, 0.0, 0.65] honestly abstains as out_of_camera_fov + fixed_only!
        _, out_fov_resp, _ = cli_es.rpc(
            "tools/call",
            {"name": "es_check_swept_clearance", "arguments": {"waypoints": [[0.45, 0.0, 0.55], [0.45, 0.0, 0.65]]}},
        )
        sc_out = out_fov_resp["result"]["structuredContent"]
        assert sc_out["decision"] == "unknown"
        assert sc_out["unknown_cause"] == "out_of_camera_fov"
        if isinstance(sc_out.get("reobservation_hint"), dict):
            assert sc_out["reobservation_hint"].get("recommended_camera_role") != "mobile"
            if sc_out["reobservation_hint"].get("recommended_camera_role") == "fixed_only":
                assert sc_out["reobservation_hint"].get("camera_repositioning_supported") is False


def test_sensor_capture_clock_controls_4d_velocity(monkeypatch):
    """The same synchronized RGB-D captures must yield the same velocity at any ingestion rate."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    from evidencescene import PlaneHint
    from evidencescene.volumetric.graph_types import EntityMaskHint2D
    from sira import evidencescene_bridge
    from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge

    class MovingBlock(FixtureClockDriver):
        def read_raw_sensors(self):
            mask = np.zeros((96, 96), dtype=bool)
            left = 34 + 4 * self.step
            mask[35:52, left:left + 17] = True
            depth = np.ones(mask.shape, dtype=np.float32)
            depth[mask] = 0.93
            rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
            rgb[mask, 0] = 220
            pose = np.diag([1., -1., -1., 1.])
            pose[2, 3] = 1.
            frame = CalibratedRGBDFrame("cam", rgb, depth, np.array([[150., 0, 48], [0, 150., 48], [0, 0, 1]]), pose)
            return replace(super().read_raw_sensors(), frames=(frame,),
                           sensor_timestamp_ns=self.step * 200_000_000, sensor_clock_id="fixture_capture")

    class MaskedBridge(SiraEvidenceSceneBridge):
        def ingest_bundle(self, frames, **kwargs):
            mask = EntityMaskHint2D(camera_id="cam", entity_id_hint="block", mask_bool_hw=frames[0].rgb_u8[:, :, 0] > 0)
            return super().ingest_bundle(frames, mask_hints=[mask], plane_hint=PlaneHint.horizontal(0.), stride=1, **kwargs)

    clock = Mock()
    monkeypatch.setattr(evidencescene_bridge, "time", SimpleNamespace(monotonic_ns=clock))
    for host_interval_ns in (100_000_000, 900_000_000):
        driver = MovingBlock()
        bridge = MaskedBridge()
        try:
            host = SiraCanonicalMcpHost(driver, es_bridge=bridge)
            for step in range(3):
                clock.return_value = 10**15 + step * host_interval_ns
                driver.step = step
                host._refresh_sensors_and_scene()
            samples = bridge.get_entity_track("block")["samples"]
            assert [s["observation_ns"] for s in samples] == [0, 200_000_000, 400_000_000]
            assert all(s["sensor_clock_id"] == "fixture_capture" for s in samples)
            # Four pixels at 0.93 m and fx=150 span 0.0248 m in 0.2 s.
            assert samples[-1]["velocity_xyz_mps"] == pytest.approx([0.124, 0., 0.], abs=1e-4)
        finally:
            bridge.close()

    legacy = FixtureClockDriver().read_raw_sensors()
    assert legacy.sensor_timestamp_ns is None and legacy.sensor_clock_id is None
    for pair in ((None, "capture"), (0, None), (-1, "capture"), (True, "capture")):
        with pytest.raises(ValueError):
            replace(legacy, sensor_timestamp_ns=pair[0], sensor_clock_id=pair[1])


def test_cli_max_calls_reaches_both_stage_objectives(promoted, monkeypatch):
    ws, _, summary = promoted

    class ObjectiveBuilt(Exception):
        pass

    for stage, limit in (("evolve", 37), ("eval", 997)):
        def capture_objective(*, slos, **kwargs):
            assert slos.max_mcp_calls_per_episode == limit
            raise ObjectiveBuilt

        monkeypatch.setattr(runner, "Objective", capture_objective)
        monkeypatch.setattr(sys, "argv", [
            "run_cap_workspace.py", "--stage", stage, "--max-calls", str(limit),
            "--workspace-id", ws.name, "--workspaces-root", str(ws.parent),
            "--driver", f"{__name__}:FixtureClockDriver", "--no-evidencescene",
            "--dev-task", "clock", "--policy-file", str(ws / summary["promoted_skill_path"]),
            "--eval-tasks", "held_out:11",
        ])
        with pytest.raises(ObjectiveBuilt):
            runner.main()


def test_failed_checkpoint_is_admitted_only_for_offline_resume(promoted):
    ws, driver, summary = promoted
    contract = runner.EmbodiedWorld(driver=driver, include_harness_tools=True).discover_contract()
    skill_path = (ws / summary["promoted_skill_path"]).relative_to(ws / "knowledge")
    skill_ref = f"{summary['policy_version']}:{skill_path.as_posix()}"
    assert runner._read_stage1_checkpoint(ws, skill_ref, "clock", contract) == summary["policy_source"]
    commit = subprocess.check_output(
        ["git", "-C", str(ws / "knowledge"), "log", "--all", "--format=%H", "--grep=policy(clock/it0)", "-1"],
        text=True,
    ).strip()
    ref = f"{commit}:policies/clock.py"
    source = runner._read_stage1_checkpoint(ws, ref, "clock", contract)
    with pytest.raises(ValueError, match="promoted skill"):
        runner.verify_sira_policy_provenance(ws_dir=ws, policy_source=source)
    with pytest.raises(ValueError, match="task"):
        runner._read_stage1_checkpoint(ws, ref, "other-task", contract)
    with pytest.raises(ValueError, match="metadata"):
        runner._read_stage1_checkpoint(ws, ref, "clock", replace(contract, evidence_source="physical_robot"))
    with pytest.raises(ValueError, match="receipt"):
        runner._read_stage1_checkpoint(ws, ref, "clock", replace(contract, urdf_sha256="changed"))
    policy_path = ws / "knowledge" / "policies" / "clock.py"
    working_copy = policy_path.read_bytes() if policy_path.exists() else None
    policy_path.parent.mkdir(exist_ok=True)
    policy_path.write_bytes(b"# fixture local edit\n")
    with pytest.raises(ValueError, match="dirty"):
        runner._read_stage1_checkpoint(ws, ref, "clock", contract)
    if working_copy is None:
        policy_path.unlink()
    else:
        policy_path.write_bytes(working_copy)
    recording = next((ws / "recordings").glob("sira-evidence-s1-clock-it0-*.json"))
    original = json.loads(recording.read_text())
    assert runner._sha256_text(source) == original["skill_sha256"]
    # A splice can produce an already newline-terminated source with the same Git representation.
    terminated = source.rstrip("\n") + "\n"
    recording.write_text(json.dumps({**original, "skill_sha256": runner._sha256_text(terminated)}))
    if terminated != source:
        with pytest.raises(ValueError, match="receipt"):
            runner._read_stage1_checkpoint(ws, ref, "clock", contract)
    for overrides in ({"split_kind": "unseen_blind"}, {"skill_sha256": "tampered"}):
        recording.write_text(json.dumps({**original, **overrides}))
        with pytest.raises(ValueError, match="receipt"):
            runner._read_stage1_checkpoint(ws, ref, "clock", contract)


def test_split_quarantine_spans_workspaces_and_frozen_skill_history(tmp_path):
    registry = runner.WorkspaceRegistry(tmp_path)
    scope = {"driver": "robot:Arm", "embodiment_id": "test-arm", "evidence_tier": "simulator"}

    def workspace(name, *, driver, seed, tier="simulator"):
        _, path = registry.create(name, project_group=name, embodiment_id="test-arm", evidence_tier=tier)
        domain = {**scope, "driver": driver, "evidence_tier": tier} if driver else None
        runner._record_stage1_exposure(path, dev_task="reach", dev_seed=seed, verify_seeds=[], regression_tasks=[],
                                       exposure_domain=domain)
        return path

    live = workspace("current", driver="robot:Arm", seed=0)
    workspace("legacy", driver=None, seed=2)
    workspace("sibling", driver="robot:Arm", seed=9)
    workspace("other-driver", driver="other:Arm", seed=4)
    workspace("fixture", driver=None, seed=4, tier="fixture")

    def check(seed, split="unseen_blind"):
        return runner._verify_split_quarantine(
            live, eval_tasks=[("reach", seed)], split_kind=split, exposure_domain=scope,
            frozen_skill={"skill_name": "reach", "frozen_verified_seeds": [7]},
        )

    for seed in (0, 2, 7, 9):
        with pytest.raises(ValueError, match="overlaps Stage-1"):
            check(seed)
    assert set(check(4)["checked_workspaces"]) == {"current", "legacy", "sibling"}
    assert check(2, "seen_dev")["checked_workspaces"] == ["current"]


def test_direct_engine_exposure_is_checked_without_workspace_metadata(tmp_path):
    from sira.workspace_registry import record_stage1_exposure

    scope = {"driver": "test:Arm", "embodiment_id": "arm", "evidence_tier": "fixture"}
    trained, legacy, evaluation = (tmp_path / name for name in ("trained", "legacy", "evaluation"))
    assert record_stage1_exposure(trained, task_seeds=[("reach", 7)], exposure_domain=scope)["exposure_domain"] == scope
    record_stage1_exposure(legacy, task_seeds=[("reach", 8)])
    with pytest.raises(ValueError, match="different driver"):
        record_stage1_exposure(trained, task_seeds=[("reach", 9)], exposure_domain={**scope, "driver": "other:Arm"})
    for seed in (7, 8):
        with pytest.raises(ValueError, match="overlaps Stage-1"):
            runner._verify_split_quarantine(evaluation, eval_tasks=[("reach", seed)], split_kind="unseen_blind",
                                            exposure_domain=scope)
    result = runner._verify_split_quarantine(evaluation, eval_tasks=[("reach", 9)], split_kind="unseen_blind",
                                             exposure_domain=scope)
    assert set(result["checked_workspaces"]) == {"evaluation", "trained", "legacy"}


def test_ui_resume_consumes_only_attested_workspace_bytes(promoted):
    import time

    ws, driver, _ = promoted
    world = runner.EmbodiedWorld(driver=driver, include_harness_tools=True)
    engine = SiraAgentEngine(workspace_dir=ws, resolve_mcp_client=lambda: (world.mcp_client, "fixture"),
                             llm_fn=lambda prompt: pytest.fail("Single-iteration checkpoint replay requested generation"))
    ref = subprocess.check_output(["git", "-C", str(ws/"knowledge"), "log", "--all", "--format=%H",
                                   "--grep=policy(clock/it0)", "-1"], text=True).strip() + ":policies/clock.py"
    options = {"task_id": "clock", "seed": 0, "max_iters": 1, "explore_rounds": 0}
    assert engine.start_closed_loop_async({**options, "resume_policy_source": FIRST})["status"] == "declined"
    admitted = runner._read_stage1_checkpoint(ws, ref, "clock", world.discover_contract())
    assert engine.start_closed_loop_async({**options, "resume_git_rev": ref})["status"] == "started"
    deadline = time.monotonic() + 8
    while engine.busy and time.monotonic() < deadline:
        time.sleep(.02)
    assert not engine.busy
    row, = engine.get_state()["iterations"]
    assert row["origin"] == "llm_resume"
    assert runner._sha256_text(row["source"]) == runner._sha256_text(admitted)


def test_legacy_checkpoint_rejects_conflicting_newline_receipts(promoted, tmp_path):
    """Historic EKB writers normalized trailing whitespace. Two distinct attested hashes are ambiguous."""
    import os

    ws, driver, _ = promoted
    contract = runner.EmbodiedWorld(driver=driver, include_harness_tools=True).discover_contract()
    kb = ws / "knowledge"
    env = {**os.environ, "GIT_INDEX_FILE": str(tmp_path / "test-index")}
    def git(*args, content=None):
        return subprocess.check_output(["git", "-C", str(kb), *args], input=content, text=True, env=env).strip()
    commit = git("log", "--all", "--format=%H", "--grep=policy(clock/it0)", "-1")
    msg = git("show", "-s", "--format=%B", commit)
    msg = "\n".join(line for line in msg.splitlines() if not line.startswith("TRAX-Source-SHA256:"))
    path = "policies/clock.py"
    raw = git("show", f"{commit}:{path}")
    blob = git("hash-object", "-w", "--stdin", content=raw + "\n")
    git("read-tree", commit)
    git("update-index", "--cacheinfo", f"100644,{blob},{path}")
    legacy = git("commit-tree", git("write-tree"), "-p", commit, content=msg + "\n")
    branch = git("for-each-ref", "--contains", commit, "--format=%(refname)", "refs/heads/session/").splitlines()[0]
    git("update-ref", branch + "-legacy", legacy)
    ref = f"{legacy}:{path}"
    source = runner._read_stage1_checkpoint(ws, ref, "clock", contract)
    receipt_path = next((ws / "recordings").glob("sira-evidence-s1-clock-it0-*.json"))
    doc = json.loads(receipt_path.read_text())
    other = raw if source == raw + "\n" else raw + "\n"
    doc["skill_sha256"] = runner._sha256_text(other)
    receipt_path.with_name(receipt_path.name.rsplit("-",1)[0] + "-123.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Ambiguous legacy"):
        runner._read_stage1_checkpoint(ws, ref, "clock", contract)


def test_ui_history_separates_run_outcomes_and_quarantines_historical_receipts(tmp_path):
    from sira.knowledge_base import AuditTraceStore
    from sira_console.handlers.audit_mcp_api import recent_offline_runs, offline_receipt

    ws = tmp_path / "workspace"
    traces = AuditTraceStore(ws)
    names = []
    runs = ["evolve-" + str(i) * 32 for i in range(1, 5)]
    for stamp, (run, split) in enumerate(zip(runs, ["seen_dev", "seen_dev", "seen_dev", "unseen_blind"]), 1):
        eid = f"s1-demo-it0-s0--{run}-{stamp}"
        path = traces.recordings_dir / f"sira-evidence-{eid}.json"
        path.write_text(json.dumps(dict(split_kind=split, task_passed=False, evidence_id=eid)))
        names.append(path)
    traces.save_recording("stage1-outcome", {"phase": "stopped_unresolved_uncertainty", "policy_version": None},
                          evolve_run_id=runs[0])
    external = tmp_path / "outside.json"
    names[2].rename(external)
    names[2].symlink_to(external)
    assert offline_receipt(ws, names[2].name) is None
    assert offline_receipt(ws, names[3].name) is None
    newest, older = recent_offline_runs(ws)
    assert (newest["run_id"], newest["promotion"], newest["phase"]) == (runs[1], None, None)
    assert (older["run_id"], older["promotion"], older["phase"]) == (runs[0], False, "stopped_unresolved_uncertainty")


def test_preflight_receipt_build_and_sequential_command_result_types(tmp_path):
    import os
    import sys
    from sira.embodied_world import EmbodiedWorld
    from sira.governed_runtime import GovernedRuntime

    runtime = GovernedRuntime(EmbodiedWorld(driver=FixtureClockDriver(), include_harness_tools=True),
                              journal_path=tmp_path / "wal.sqlite", recordings_dir=tmp_path)
    # The first result is an actuator receipt. A later assignment changes its type only from that line onward.
    before = """def run_policy(mcp, params):
    def inspect(tool):
        result = tool(command_id='fixture')
        flag = result.get('requires_reconciliation')
        result = mcp.query_command_status(command_id='fixture')
        return result.get('found')
    return inspect(mcp.hold)
"""
    initial = runtime.preflight(before)
    assert initial["compliant"], initial["violations"]
    after = before.replace("return result.get('found')", "return result.get('requires_reconciliation')")
    rejected = runtime.execute_episode(after, task_id="clock", seed=0)
    accepted = runtime.execute_episode("def run_policy(mcp, params):\n    return {}\n", task_id="clock", seed=0)
    assert not rejected.ast_compliant and rejected.total_calls == 0
    assert "query_command_status" in rejected.ast_violations[0]
    assert accepted.ast_compliant
    for ev in (rejected, accepted):
        doc = json.loads((tmp_path / f"sira-evidence-{ev.evidence_id}.json").read_text())
        assert doc["ast_checker_build"] == initial["ast_checker_build"]
    script = "import json; from sira.sandbox import AST_CHECKER_BUILD; print(json.dumps(AST_CHECKER_BUILD))"
    for seed in ("1", "2"):
        build = subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed})
        assert json.loads(build) == initial["ast_checker_build"]
