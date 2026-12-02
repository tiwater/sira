"""Tests for offline VLA-free EEF trace-to-skill revision and paired regression gate.

Covers happy paths, failure/interruption handling, unknown outcomes, identity drift,
VLA provenance rejection, handback-undo detection, leakage guards, and CLI entry points.
"""
from __future__ import annotations

import pytest
pytest.importorskip("PIL")
pytest.importorskip("cv2")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import json
from pathlib import Path
import pytest

from benchmarks.robodojo_trax.eef_correction import bind
from benchmarks.robodojo_trax.eef_development import collect
from benchmarks.robodojo_trax.eef_replay import FrozenSkill
from benchmarks.robodojo_trax.eef_revise import (
    _cli,
    compare_paired,
    detect_handback_undos,
    load_trace,
    revise_skill,
    run_paired_gate,
    skill_sha256,
    validate_candidate_skill,
)


BASELINE_SKILL = """
def run_policy(sdk, params):
    left = params["current_eef"]["left"]
    x = left["position"][0]
    if params["step_id"] == 0 and x > 0.05:
        return {"abstain": True, "reason": "Left hand is offset positive-x from tool"}
    if params["step_id"] == 0:
        return {
            "arm": "left",
            "delta_m": [0.0, 0.0, 0.03],
            "grip": "closed",
            "reason": "Lift aligned tool",
            "verify": "Confirm tool lifted off table",
        }
    return {
        "arm": "left",
        "delta_m": [0.04, 0.0, 0.0],
        "grip": "open",
        "reason": "Move back right",
        "verify": "Check alignment",
    }
""".strip() + "\n"

REVISED_SKILL = """
def run_policy(sdk, params):
    left = params["current_eef"]["left"]
    x = left["position"][0]
    if x > 0.05:
        return {
            "arm": "left",
            "delta_m": [-0.04, 0.0, 0.0],
            "rotation_rad": [0.0, 0.0, 0.1],
            "grip": "open",
            "reason": "Realign left gripper negative-x toward handle",
            "verify": "Confirm gripper centered above handle before closing",
        }
    return {
        "arm": "left",
        "delta_m": [0.0, 0.0, 0.03],
        "grip": "closed",
        "reason": "Grasp and lift aligned tool",
        "verify": "Confirm tool rises cleanly",
    }
""".strip() + "\n"

REGRESSING_SKILL = """
def run_policy(sdk, params):
    left = params["current_eef"]["left"]
    x = left["position"][0]
    if x > 0.05:
        return {
            "arm": "left",
            "delta_m": [-0.04, 0.0, 0.0],
            "grip": "open",
            "reason": "Realign left gripper",
            "verify": "Confirm alignment",
        }
    return {"abstain": True, "reason": "Broken on already aligned case"}
""".strip() + "\n"


def _pose(x: float = 0.02, grip: float = 1.0) -> dict:
    return {
        "position": [x, -0.15, 0.95],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "gripper_opening_command": grip,
        "frame": "environment_origin",
        "link": "link6",
    }


class FixtureEEFHost:
    """Deterministic fixture host implementing `GPTOnlyTools` start/act/finish/close."""

    def __init__(
        self,
        *,
        episode_id: str,
        initial_left_x: float,
        timeout_on_call: int | None = None,
        zero_progress_on_call: int | None = None,
        corrupt_tick_on_call: int | None = None,
    ):
        self.episode_id = episode_id
        self.left_x = initial_left_x
        self.left_z = 0.95
        self.left_grip = 1.0
        self.tick = 0
        self.calls = 0
        self.timeout_on_call = timeout_on_call
        self.zero_progress_on_call = zero_progress_on_call
        self.corrupt_tick_on_call = corrupt_tick_on_call
        self.closed = False

    def next_call(self) -> dict:
        return {"task": "sweep_blocks"}

    def _packet(self, *, finished: bool = False, prev_result: dict | None = None, result: dict | None = None) -> dict:
        req = f"{self.episode_id}-req-{self.tick}"
        pkt = {
            "episode_id": self.episode_id,
            "step_id": self.tick,
            "request_id": req,
            "rollout_finished": finished,
            "evaluation_method": "gpt_only",
            "instruction": "Pick up the broom and sweep the blocks.",
            "current_eef": {
                "left": {**_pose(self.left_x, self.left_grip), "position": [self.left_x, -0.15, self.left_z]},
                "right": _pose(0.30, 1.0),
            },
            "next_call": {"tool": "robodojo_act", "observation_path": "fixture"},
        }
        if prev_result is not None:
            pkt["previous_result"] = prev_result
        if result is not None:
            pkt["result"] = result
        return pkt

    def start(self, **kwargs) -> dict:
        return self._packet()

    def act(self, **kwargs) -> dict:
        self.calls += 1
        if self.timeout_on_call == self.calls:
            raise TimeoutError("simulated transport timeout after dispatch")
        before = self.tick
        target_left = kwargs["response"]["target"]["left"]
        if self.zero_progress_on_call == self.calls:
            receipt = {"start_tick": before, "end_tick": before, "correction_result": {"status": "ik_refused"}}
            return self._packet(finished=False, prev_result=receipt)

        self.left_x = float(target_left["position"][0])
        self.left_z = float(target_left["position"][2])
        self.left_grip = 0.0 if target_left["gripper_closed"] else 1.0
        self.tick += 5
        end_tick = before + 99 if self.corrupt_tick_on_call == self.calls else self.tick
        receipt = {
            "start_tick": before,
            "end_tick": end_tick,
            "correction_result": {"status": "targets_reached_not_grasp_verified"},
        }
        succeeded = self.left_x <= 0.05 and self.left_z >= 0.975 and self.left_grip <= 0.05
        if succeeded:
            return self._packet(
                finished=True,
                prev_result=receipt,
                result={"reason": "terminal", "success": True, "score": 1.0},
            )
        return self._packet(finished=False, prev_result=receipt)

    def finish(self, disposition: str) -> dict:
        partial_score = 0.4 if self.left_x <= 0.05 else 0.0
        return {"reason": disposition, "success": False, "score": partial_score}

    def close(self) -> None:
        self.closed = True


def _recovery_left_realign(packet, *, previous=None, head_axes=None):
    draft = {
        "arm": "left",
        "delta_m": [-0.04, 0.0, 0.0],
        "grip": "open",
        "reason": "Visible handle lies to negative-x of left gripper",
        "verify": "Verify handle between open fingers",
    }
    if previous is not None:
        draft["observed_result"] = "met"
        draft["result_evidence"] = "Gripper moved closer to handle"
    return {"request_id": packet["request_id"], "draft": draft, "response": bind(packet, draft)}


def _case_spec(cid: str, layout_id: int, initial_x: float, *, native_valid: bool = True) -> dict:
    return {
        "case_id": cid,
        "task": "sweep_blocks",
        "split": "standard",
        "layout_id": layout_id,
        "layout_sha256": f"layout-sha-{layout_id}",
        "reset_seed": layout_id,
        "step_budget": 1000,
        "host_contract_sha256": "contract-v1",
        "native_valid": native_valid,
        "initial_left_x": initial_x,
    }


def _make_host(case: dict, arm: str) -> FixtureEEFHost:
    return FixtureEEFHost(episode_id=f"{arm}-{case['case_id']}", initial_left_x=case["initial_left_x"])


def test_load_trace_verifies_segments_and_detects_handback_undo(tmp_path):
    # Baseline abstains at x=0.08 -> bounded recovery shifts -0.04 (to 0.04) ->
    # baseline resumes at step 5 and moves +0.04 right (opposing translation undo!).
    host = FixtureEEFHost(episode_id="ep-dev-10", initial_left_x=0.08)
    frozen = FrozenSkill(BASELINE_SKILL, recovery_calls=1, recovery=_recovery_left_realign)
    trace_dir = tmp_path / "dev10" / "trax"
    collect(host, trace_dir, limit=2, reviewer=frozen)

    parsed = load_trace(trace_dir, evidence_source="fixture")
    assert parsed["episode_id"] == "ep-dev-10"
    assert parsed["native_success"] is False
    assert parsed["native_score_100"] == pytest.approx(0.0)
    assert parsed["recovery_calls_used"] == 1
    assert parsed["model_calls_used"] == 1
    assert len(parsed["handback_undos"]) == 1
    undo = parsed["handback_undos"][0]
    assert undo["recovery_decision"] == 0 and undo["handback_decision"] == 1
    assert undo["arm"] == "left"
    assert any("opposing_translation" in r for r in undo["reasons"])


def test_detect_handback_undos_rotation_gripper_and_no_false_alarm():
    steps = [
        {
            "index": 0,
            "step_id": 0,
            "origin": "bounded_recovery",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [0.0, 0.0, 0.0], "rotation_rad": [0.0, 0.0, 0.2], "grip": "open"},
        },
        {
            "index": 1,
            "step_id": 5,
            "origin": "frozen_skill",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [0.0, 0.0, 0.0], "rotation_rad": [0.0, 0.0, -0.2], "grip": "closed"},
        },
        {
            "index": 2,
            "step_id": 10,
            "origin": "bounded_recovery",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [-0.03, 0.0, 0.0], "grip": "open"},
        },
        {
            "index": 3,
            "step_id": 15,
            "origin": "frozen_skill",
            "dispatched": True,
            "draft": {"arm": "right", "delta_m": [0.03, 0.0, 0.0], "grip": "open"},
        },
        {
            "index": 4,
            "step_id": 20,
            "origin": "bounded_recovery",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [-0.03, 0.0, 0.0], "grip": "open"},
        },
        {
            "index": 5,
            "step_id": 25,
            "origin": "frozen_skill",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [-0.02, 0.0, 0.01], "grip": "open"},
        },
    ]
    undos = detect_handback_undos(steps)
    assert len(undos) == 1
    assert undos[0]["recovery_decision"] == 0 and undos[0]["handback_decision"] == 1
    assert any("opposing_rotation" in r for r in undos[0]["reasons"])
    assert any("gripper_reversed(open->closed)" in r for r in undos[0]["reasons"])

    # Dual-arm target-only handback (WaypointSkill style: no arm/delta_m in nxt draft)
    waypoint_steps = [
        {
            "index": 0,
            "step_id": 0,
            "origin": "bounded_recovery",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [-0.04, 0.0, 0.0], "grip": "open"},
            "response_target": {
                "left": {"position": [0.04, -0.15, 0.95], "gripper_closed": False},
                "right": {"position": [0.30, -0.35, 0.92], "gripper_closed": False},
            },
        },
        {
            "index": 1,
            "step_id": 5,
            "origin": "frozen_skill",
            "dispatched": True,
            "draft": {"reason": "Track waypoint 0", "verify": "Compare both arms"},
            "response_target": {
                "left": {"position": [0.08, -0.15, 0.95], "gripper_closed": False},
                "right": {"position": [0.30, -0.35, 0.92], "gripper_closed": False},
            },
        },
        # No false alarm when WaypointSkill keeps recovered arm stationary and moves right arm
        {
            "index": 2,
            "step_id": 10,
            "origin": "bounded_recovery",
            "dispatched": True,
            "draft": {"arm": "left", "delta_m": [-0.04, 0.0, 0.0], "grip": "open"},
            "response_target": {
                "left": {"position": [0.04, -0.15, 0.95], "gripper_closed": False},
                "right": {"position": [0.30, -0.35, 0.92], "gripper_closed": False},
            },
        },
        {
            "index": 3,
            "step_id": 15,
            "origin": "frozen_skill",
            "dispatched": True,
            "draft": {"reason": "Track waypoint 1", "verify": "Compare both arms"},
            "response_target": {
                "left": {"position": [0.04, -0.15, 0.95], "gripper_closed": False},
                "right": {"position": [0.26, -0.35, 0.92], "gripper_closed": True},
            },
        },
    ]
    wp_undos = detect_handback_undos(waypoint_steps)
    assert len(wp_undos) == 1
    assert wp_undos[0]["recovery_decision"] == 0 and wp_undos[0]["handback_decision"] == 1
    assert any("opposing_translation" in r for r in wp_undos[0]["reasons"])


def test_load_trace_zero_progress_failed_verified_segment_and_tick_regression(tmp_path):
    # 1. Zero-progress trace is recorded honestly without being treated as verified
    zp_dir = tmp_path / "zero_progress"
    collect(
        FixtureEEFHost(episode_id="ep-zp", initial_left_x=0.02, zero_progress_on_call=1),
        zp_dir,
        limit=2,
        reviewer=FrozenSkill(BASELINE_SKILL, recovery_calls=0),
    )
    zp = load_trace(zp_dir, evidence_source="fixture")
    assert zp["disposition"] == "zero_progress"
    assert zp["zero_progress_count"] == 1
    assert zp["verified_segments"] == []
    assert len(zp["failed_or_stalled_segments"]) == 1

    # 2. Observed step correction ('met') in a failed episode stays episode_succeeded=False
    fail_dir = tmp_path / "failed_with_met"
    collect(
        FixtureEEFHost(episode_id="ep-fail-met", initial_left_x=0.08),
        fail_dir,
        limit=2,
        reviewer=_recovery_left_realign,
    )
    fm = load_trace(fail_dir, evidence_source="fixture")
    assert fm["native_success"] is False
    assert len(fm["verified_segments"]) == 1
    assert fm["verified_segments"][0]["verification_source"] == "visual_review_draft"
    assert fm["verified_segments"][0]["episode_succeeded"] is False

    # 3. Receipt end_tick ahead of next decision's step_id fails closed as tick regression
    reg_dir = tmp_path / "tick_reg"
    collect(
        FixtureEEFHost(episode_id="ep-treg", initial_left_x=0.08),
        reg_dir,
        limit=2,
        reviewer=_recovery_left_realign,
    )
    rec0_path = reg_dir / "decision-000-receipt.json"
    rec0 = json.loads(rec0_path.read_text())
    rec0["end_tick"] = 10  # decision-001 has step_id=5 < 10
    rec0_path.write_text(json.dumps(rec0))
    with pytest.raises(ValueError, match="regressing step_id"):
        load_trace(reg_dir, evidence_source="fixture")

    # 4. Out-of-range native score fails closed
    bad_score_dir = tmp_path / "bad_score"
    collect(FixtureEEFHost(episode_id="ep-bs", initial_left_x=0.02), bad_score_dir, limit=2, reviewer=FrozenSkill(BASELINE_SKILL, recovery_calls=0))
    sp = bad_score_dir / "summary.json"
    s = json.loads(sp.read_text())
    s["result"]["score"] = 2.5  # invalid for score_scale=100.0 (expects [0, 1])
    sp.write_text(json.dumps(s))
    with pytest.raises(ValueError, match="out of expected range"):
        load_trace(bad_score_dir, evidence_source="fixture", score_scale=100.0)


def test_load_trace_fails_closed_on_missing_receipt_vla_mode_and_drift(tmp_path):
    # 1. Interrupted trace (missing summary.json and missing receipt)
    host = FixtureEEFHost(episode_id="ep-timeout", initial_left_x=0.02, timeout_on_call=1)
    frozen = FrozenSkill(BASELINE_SKILL, recovery_calls=0)
    interrupted = tmp_path / "interrupted"
    with pytest.raises(TimeoutError):
        collect(host, interrupted, limit=2, reviewer=frozen)
    with pytest.raises(ValueError, match="missing summary.json"):
        load_trace(interrupted, evidence_source="fixture")

    # Even if summary.json is forged, missing receipt for dispatched decision fails closed.
    (interrupted / "summary.json").write_text(
        json.dumps({"episode_id": "ep-timeout", "reviews": 1, "disposition": "aborted", "result": {"success": False}})
    )
    with pytest.raises(ValueError, match="missing receipt"):
        load_trace(interrupted, evidence_source="fixture")

    # 2. Spurious receipt on abstention
    abstain_dir = tmp_path / "abstain"
    collect(FixtureEEFHost(episode_id="ep-ab", initial_left_x=0.08), abstain_dir, limit=1, reviewer=frozen)
    (abstain_dir / "decision-000-receipt.json").write_text(json.dumps({"start_tick": 0, "end_tick": 1}))
    with pytest.raises(ValueError, match="Unexpected receipt"):
        load_trace(abstain_dir, evidence_source="fixture")

    # 3. Stray extra decision file
    ok_dir = tmp_path / "extra"
    collect(FixtureEEFHost(episode_id="ep-ok", initial_left_x=0.02), ok_dir, limit=2, reviewer=frozen)
    (ok_dir / "decision-001.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected extra decision files"):
        load_trace(ok_dir, evidence_source="fixture")

    # 4. Forbidden VLA/non-EEF mode in response
    vla_dir = tmp_path / "vla_mode"
    collect(FixtureEEFHost(episode_id="ep-vla", initial_left_x=0.02), vla_dir, limit=2, reviewer=frozen)
    dec_path = vla_dir / "decision-000.json"
    dec = json.loads(dec_path.read_text())
    dec["response"]["mode"] = "pi05_chunk"
    dec_path.write_text(json.dumps(dec))
    with pytest.raises(ValueError, match="non-EEF"):
        load_trace(vla_dir, evidence_source="fixture")

    # 5. Forbidden student provenance in controller.json
    ctrl_root = tmp_path / "vla_ctrl"
    ctrl_root.mkdir()
    collect(FixtureEEFHost(episode_id="ep-ctrl", initial_left_x=0.02), ctrl_root / "trax", limit=2, reviewer=frozen)
    (ctrl_root / "controller.json").write_text(
        json.dumps({"task": "sweep_blocks", "layout": 10, "mode": "frozen_replay", "student": "pi05", "native_client": "GPTOnlyTools"})
    )
    with pytest.raises(ValueError, match="VLA/student"):
        load_trace(ctrl_root, evidence_source="fixture")

    # 6. Skill digest drift between controller.json and decision
    drift_root = tmp_path / "skill_drift"
    drift_root.mkdir()
    collect(FixtureEEFHost(episode_id="ep-drift", initial_left_x=0.02), drift_root / "trax", limit=2, reviewer=frozen)
    (drift_root / "controller.json").write_text(
        json.dumps({
            "task": "sweep_blocks",
            "layout": 10,
            "mode": "frozen_replay",
            "student": None,
            "native_client": "GPTOnlyTools",
            "skill_sha256": "0" * 64,
        })
    )
    with pytest.raises(ValueError, match="skill_sha256 drift"):
        load_trace(drift_root, evidence_source="fixture")


def test_validate_candidate_skill_blocks_ast_bounds_and_mutation():
    # Forbidden import
    bad_ast = validate_candidate_skill("import os\ndef run_policy(sdk, params):\n    return {'abstain': True, 'reason': 'x'}\n")
    assert bad_ast["valid"] is False and bad_ast["stage"] == "ast"

    # Translation bound > 0.05 m rejected by eef_correction.bind
    bad_bound = validate_candidate_skill(
        "def run_policy(sdk, params):\n"
        "    return {'arm': 'left', 'delta_m': [0.09, 0.0, 0.0], 'grip': 'open', 'reason': 'too far', 'verify': 'check'}\n"
    )
    assert bad_bound["valid"] is False and bad_bound["stage"] == "bind"

    # Rotation bound > 0.35 rad rejected by eef_correction.bind
    bad_rot = validate_candidate_skill(
        "def run_policy(sdk, params):\n"
        "    return {'arm': 'left', 'delta_m': [0.0, 0.0, 0.0], 'rotation_rad': [0.0, 0.0, 0.5], 'grip': 'open', 'reason': 'spin', 'verify': 'check'}\n"
    )
    assert bad_rot["valid"] is False and bad_rot["stage"] == "bind"

    # Non-dict return fails contract stage
    bad_ret = validate_candidate_skill("def run_policy(sdk, params):\n    return ['not', 'a', 'dict']\n")
    assert bad_ret["valid"] is False and bad_ret["stage"] == "contract"

    # Candidate mutating params in-place cannot corrupt caller probe_packets or bind
    mutating = (
        "def run_policy(sdk, params):\n"
        "    params['current_eef']['left']['position'][0] = 999.0\n"
        "    return {'arm': 'left', 'delta_m': [0.01, 0.0, 0.0], 'grip': 'open', 'reason': 'ok', 'verify': 'ok'}\n"
    )
    probes = [
        {
            "request_id": "p0",
            "instruction": "test",
            "step_id": 0,
            "current_eef": {"left": _pose(0.02, 1.0), "right": _pose(0.30, 1.0)},
            "previous_result": None,
        }
    ]
    mut_check = validate_candidate_skill(mutating, probe_packets=probes)
    assert mut_check["valid"] is True
    assert probes[0]["current_eef"]["left"]["position"][0] == pytest.approx(0.02)

    # Valid revised skill passes static AST + determinism + bind dry-run
    ok = validate_candidate_skill(REVISED_SKILL)
    assert ok["valid"] is True and ok["probes_passed"] == 3 and ok["skill_sha256"] == skill_sha256(REVISED_SKILL)


def test_revise_skill_retries_static_validation_and_rejects_bad_drafts(tmp_path):
    dev_root = tmp_path / "dev-trace"
    dev_root.mkdir()
    (dev_root / "controller.json").write_text(
        json.dumps({
            "task": "sweep_blocks",
            "layout": 10,
            "mode": "frozen_replay",
            "skill_sha256": skill_sha256(BASELINE_SKILL),
            "student": None,
            "native_client": "GPTOnlyTools",
            "recovery_calls": 1,
            "review_budget": 2,
        })
    )
    collect(
        FixtureEEFHost(episode_id="ep-rev-10", initial_left_x=0.08),
        dev_root / "trax",
        limit=2,
        reviewer=FrozenSkill(BASELINE_SKILL, recovery_calls=1, recovery=_recovery_left_realign),
    )

    calls = []

    def worker(backend, prompt, timeout, **kwargs):
        assert backend == "codex_cli" and kwargs["model"] == "gpt-6-astra"
        calls.append(prompt)
        if len(calls) == 1:
            # First draft violates translation bound -> static feedback loop retries once.
            return {
                "raw_output": json.dumps({
                    "diagnosis": "Abstained on positive-x offset.",
                    "hypothesis": "Move left.",
                    "expected_recovery": "Realigns handle.",
                    "uncertainty": "Needs paired replay.",
                    "source": "def run_policy(sdk, params):\n    return {'arm':'left','delta_m':[-0.12,0,0],'grip':'open','reason':'move','verify':'check'}\n",
                }),
                "model": "gpt-6-astra",
                "reasoning_effort": "medium",
                "generator": "fixture-worker",
            }
        assert "Invalid translation" in prompt
        return {
            "raw_output": json.dumps({
                "diagnosis": "Baseline abstained at positive-x and undid recovery on handback.",
                "hypothesis": "Shift -0.04 m when left x > 0.05 before grasping and lifting.",
                "expected_recovery": "Completes offset layouts with 0 recovery calls.",
                "uncertainty": "Untested on unseen layouts until paired replay.",
                "source": REVISED_SKILL.rstrip(),  # omit trailing newline to test digest consistency
            }),
            "model": "gpt-6-astra",
            "reasoning_effort": "medium",
            "generator": "fixture-worker",
        }

    rev_dir = tmp_path / "revision-ok"
    rev = revise_skill(
        BASELINE_SKILL,
        [dev_root],
        rev_dir,
        evidence_source="fixture",
        max_drafts=2,
        worker=worker,
    )
    assert rev["status"] == "unverified_draft_awaiting_paired_eval"
    assert rev["changed"] is True
    assert rev["draft_attempts"] == 2
    assert (rev_dir / "candidate.py").is_file()
    assert rev["candidate_sha256"] == skill_sha256((rev_dir / "candidate.py").read_text())
    assert rev["candidate_sha256"] == rev["validation"]["skill_sha256"]
    assert rev["exposed_cases"][0]["layout"] == 10

    # Refuses reusing the same output directory
    with pytest.raises(FileExistsError):
        revise_skill(BASELINE_SKILL, [dev_root], rev_dir, evidence_source="fixture", worker=worker)

    # All drafts failing produces draft_rejected and no candidate.py
    def bad_worker(backend, prompt, timeout, **kwargs):
        return {"raw_output": "not json"}

    rej_dir = tmp_path / "revision-rejected"
    rej = revise_skill(BASELINE_SKILL, [dev_root], rej_dir, evidence_source="fixture", max_drafts=1, worker=bad_worker)
    assert rej["status"] == "draft_rejected" and rej["candidate_path"] is None
    assert not (rej_dir / "candidate.py").exists()


def test_paired_gate_accepts_improvement_and_blocks_regressions_leakage_and_unknowns(tmp_path):
    cases = [
        _case_spec("sweep_blocks__standard__10", 10, initial_x=0.02),  # baseline already passes
        _case_spec("sweep_blocks__standard__11", 11, initial_x=0.08),  # baseline abstains; revised fixes
        _case_spec("sweep_blocks__standard__12", 12, initial_x=0.09),  # baseline abstains; revised fixes
        _case_spec("sweep_blocks__standard__99", 99, initial_x=0.02, native_valid=False),  # matched exclusion
    ]

    # 1. Clean paired gain with zero regressions + Mechanism-1 assisted comparison arm
    report = run_paired_gate(
        cases,
        _make_host,
        BASELINE_SKILL,
        REVISED_SKILL,
        tmp_path / "gate-pass",
        evidence_source="fixture",
        review_budget=3,
        assisted_recovery_calls=1,
        recovery_reviewer=_recovery_left_realign,
    )
    assert report["accepted"] is True
    assert report["rejection_reasons"] == []
    assert report["scored_cases"] == 3
    assert report["excluded_native_invalid_cases"] == ["sweep_blocks__standard__99"]
    assert report["baseline_successes"] == 1 and report["revised_successes"] == 3
    assert report["failures_recovered"] == ["sweep_blocks__standard__11", "sweep_blocks__standard__12"]
    assert report["baseline_successes_lost"] == []
    assert report["baseline_model_calls"] == 0 and report["revised_model_calls"] == 0
    assert report["assisted_comparison"]["recovery_calls_used"] == 2
    assert report["assisted_comparison"]["corrections_undone_after_handback"] == 2

    # 2. Regression blocks promotion and keeps baseline as frozen winner
    reg_report = run_paired_gate(
        cases[:3],
        _make_host,
        BASELINE_SKILL,
        REGRESSING_SKILL,
        tmp_path / "gate-regression",
        evidence_source="fixture",
        review_budget=3,
    )
    assert reg_report["accepted"] is False
    assert any("baseline_successes_lost" in r for r in reg_report["rejection_reasons"])
    assert reg_report["baseline_successes_lost"] == ["sweep_blocks__standard__10"]
    assert reg_report["frozen_winner_sha256"] == skill_sha256(BASELINE_SKILL)

    # 3. Leakage into held-out evaluation blocks promotion when forbid_exposed_cases=True
    leak_report = run_paired_gate(
        cases[:3],
        _make_host,
        BASELINE_SKILL,
        REVISED_SKILL,
        tmp_path / "gate-leak",
        evidence_source="fixture",
        review_budget=3,
        exposed_cases=[{"task": "sweep_blocks", "layout": 11}],
        forbid_exposed_cases=True,
    )
    assert leak_report["accepted"] is False
    assert leak_report["exposed_case_ids"] == ["sweep_blocks__standard__11"]
    assert any("exposed_development_case_in_eval" in r for r in leak_report["rejection_reasons"])

    # 4. Unknown outcome (host timeout during revised replay) -> NO retry, fails closed
    hosts_seen = []

    def flaky_host(case: dict, arm: str) -> FixtureEEFHost:
        timeout = 1 if (arm == "revised_frozen" and case["layout_id"] == 11) else None
        h = FixtureEEFHost(episode_id=f"{arm}-{case['case_id']}", initial_left_x=case["initial_left_x"], timeout_on_call=timeout)
        hosts_seen.append((arm, case["layout_id"], h))
        return h

    timeout_report = run_paired_gate(
        cases[:2],
        flaky_host,
        BASELINE_SKILL,
        REVISED_SKILL,
        tmp_path / "gate-timeout",
        evidence_source="fixture",
        review_budget=3,
    )
    assert timeout_report["accepted"] is False
    assert any("incomplete_or_unknown_outcomes" in r for r in timeout_report["rejection_reasons"])
    flaky_revised = [h for arm, lid, h in hosts_seen if arm == "revised_frozen" and lid == 11]
    assert len(flaky_revised) == 1 and flaky_revised[0].calls == 1 and flaky_revised[0].closed is True


def test_compare_paired_rejects_identity_drift_evidence_mixing_and_smuggled_assistance(tmp_path):
    base_dir = tmp_path / "b"
    rev_dir = tmp_path / "r"
    assist_dir = tmp_path / "a"
    collect(FixtureEEFHost(episode_id="b0", initial_left_x=0.02), base_dir, limit=2, reviewer=FrozenSkill(BASELINE_SKILL, recovery_calls=0))
    collect(FixtureEEFHost(episode_id="r0", initial_left_x=0.02), rev_dir, limit=2, reviewer=FrozenSkill(REVISED_SKILL, recovery_calls=0))
    collect(FixtureEEFHost(episode_id="a0", initial_left_x=0.08), assist_dir, limit=2, reviewer=FrozenSkill(BASELINE_SKILL, recovery_calls=1, recovery=_recovery_left_realign))

    b_case = {
        "case_id": "c0",
        "task": "sweep_blocks",
        "split": "standard",
        "layout_id": 10,
        "layout_sha256": "sha-10",
        "reset_seed": 0,
        "step_budget": 1000,
        "host_contract_sha256": "hc-1",
        "evidence_source": "fixture",
        "skill_sha256": skill_sha256(BASELINE_SKILL),
        "trace_path": str(base_dir),
    }
    r_case = {**b_case, "skill_sha256": skill_sha256(REVISED_SKILL), "trace_path": str(rev_dir)}

    # Identity drift (layout_sha256 changed)
    with pytest.raises(ValueError, match="identity/contract drift"):
        compare_paired([b_case], [{**r_case, "layout_sha256": "sha-OTHER"}], evidence_source="fixture")

    # Evidence-tier mixing
    with pytest.raises(ValueError, match="identity/contract drift|evidence_source"):
        compare_paired([b_case], [{**r_case, "evidence_source": "simulator"}], evidence_source="fixture")

    # Smuggled assisted trace into unassisted revised arm
    with pytest.raises(ValueError, match="assistance must be disabled"):
        compare_paired([b_case], [{**r_case, "skill_sha256": skill_sha256(BASELINE_SKILL), "trace_path": str(assist_dir)}], evidence_source="fixture")

    # Manifest native_success disagreeing with trace native_success fails closed
    with pytest.raises(ValueError, match="disagrees with trace"):
        compare_paired([b_case], [{**r_case, "native_success": False}], evidence_source="fixture")

    # Assisted arm interruption marks assisted_comparison incomplete with sr_pct=None
    interrupted_assist = [{**b_case, "interrupted_error": "TimeoutError: assisted host dropped"}]
    paired_with_bad_assist = compare_paired(
        [b_case],
        [r_case],
        assisted_cases=interrupted_assist,
        evidence_source="fixture",
        require_success_gain=False,
    )
    assert paired_with_bad_assist["accepted"] is True
    assert paired_with_bad_assist["assisted_comparison"]["sr_pct"] is None
    assert len(paired_with_bad_assist["assisted_comparison"]["incomplete_cases"]) == 1


def test_cli_inspect_revise_and_gate_subcommands(tmp_path, capsys, monkeypatch):
    import benchmarks.robodojo_trax.eef_revise as mod

    base_dir = tmp_path / "base"
    rev_dir = tmp_path / "rev"
    collect(FixtureEEFHost(episode_id="b11", initial_left_x=0.08), base_dir, limit=3, reviewer=FrozenSkill(BASELINE_SKILL, recovery_calls=0))
    collect(FixtureEEFHost(episode_id="r11", initial_left_x=0.08), rev_dir, limit=3, reviewer=FrozenSkill(REVISED_SKILL, recovery_calls=0))

    assert _cli(["inspect-traces", str(base_dir), str(rev_dir), "--evidence-source", "fixture"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert len(inspected) == 2 and inspected[0]["disposition"] == "abstained"
    assert inspected[1]["timeline"][0]["target_eef"]["left"]["position"][0] == pytest.approx(0.04)

    # CLI revise subcommand (mocked worker)
    base_skill_path = tmp_path / "baseline.py"
    base_skill_path.write_text(BASELINE_SKILL, encoding="utf-8")

    def fake_worker(backend, prompt, timeout, **kwargs):
        return {
            "raw_output": json.dumps({
                "diagnosis": "Abstained at positive-x.",
                "hypothesis": "Shift left before lift.",
                "expected_recovery": "Recovers positive-x offsets.",
                "uncertainty": "Needs paired evaluation.",
                "source": REVISED_SKILL,
            }),
            "model": kwargs.get("model"),
            "reasoning_effort": kwargs.get("reasoning_effort"),
            "generator": "fixture-cli",
        }

    monkeypatch.setattr(mod, "invoke_backend", fake_worker)
    rev_out_dir = tmp_path / "cli-revision"
    rev_rc = _cli([
        "revise",
        "--baseline", str(base_skill_path),
        "--traces", str(base_dir),
        "--output", str(rev_out_dir),
        "--evidence-source", "fixture",
    ])
    assert rev_rc == 0
    rev_stdout = json.loads(capsys.readouterr().out)
    assert rev_stdout["status"] == "unverified_draft_awaiting_paired_eval"
    assert (rev_out_dir / "candidate.py").is_file()

    b_manifest = tmp_path / "b.json"
    r_manifest = tmp_path / "r.json"
    common = {
        "case_id": "sweep_blocks__standard__11",
        "task": "sweep_blocks",
        "split": "standard",
        "layout_id": 11,
        "layout_sha256": "sha-11",
        "reset_seed": 11,
        "step_budget": 1000,
        "host_contract_sha256": "hc-1",
        "evidence_source": "fixture",
    }
    b_manifest.write_text(json.dumps([{**common, "skill_sha256": skill_sha256(BASELINE_SKILL), "trace_path": str(base_dir)}]))
    r_manifest.write_text(json.dumps([{**common, "skill_sha256": skill_sha256(REVISED_SKILL), "trace_path": str(rev_dir)}]))

    gate_out = tmp_path / "gate-cli.json"
    rc = _cli([
        "gate",
        "--baseline-manifest", str(b_manifest),
        "--revised-manifest", str(r_manifest),
        "--output", str(gate_out),
        "--evidence-source", "fixture",
    ])
    assert rc == 0
    out = json.loads(gate_out.read_text())
    assert out["accepted"] is True and out["failures_recovered"] == ["sweep_blocks__standard__11"]


def test_swapped_receipt_payload_rejected_even_when_ticks_match(tmp_path):
    host = FixtureEEFHost(episode_id="receipt-check", initial_left_x=0.02)
    collect(host, tmp_path/"trax", limit=1, reviewer=FrozenSkill(BASELINE_SKILL))
    path = tmp_path/"trax/decision-000-receipt.json"
    receipt = json.loads(path.read_text())
    receipt["response"] = {"request_id": "another-dispatch", "mode": "eef"}
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="different command"):
        load_trace(tmp_path/"trax", evidence_source="fixture")


def test_load_trace_reads_and_validates_native_evaluator_json(tmp_path):
    # 1. Valid completed native-evaluator.json supplies authoritative native_success and score_100
    root = tmp_path / "sim-complete"
    root.mkdir()
    (root / "controller.json").write_text(json.dumps({
        "task": "sweep_blocks",
        "layout": 10,
        "mode": "frozen_replay",
        "skill_sha256": skill_sha256(BASELINE_SKILL),
        "native_client": "GPTOnlyTools",
        "student": None,
        "recovery_calls": 0,
        "review_budget": 2,
    }))
    trax_dir = root / "trax"
    collect(FixtureEEFHost(episode_id="ep-sim-1", initial_left_x=0.02), trax_dir, limit=2, reviewer=FrozenSkill(BASELINE_SKILL))
    # Align summary.json result with RoboDojo GPTOnlyTools finish schema
    summary_path = trax_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["result"] = {
        "episode_id": "ep-sim-1",
        "step_id": 5,
        "terminated": True,
        "truncated": False,
        "success": True,
        "evaluation_case": "sweep_blocks_10",
        "reason": "terminal",
    }
    summary_path.write_text(json.dumps(summary))

    # Without native-evaluator.json, simulator GPTOnlyTools trace keeps native outcome null (honest fail-closed)
    no_eval = load_trace(root, evidence_source="simulator")
    assert no_eval["native_success"] is None and no_eval["native_score_100"] is None

    # With valid native-evaluator.json, authoritative native verdict and score are loaded
    server_summary = {
        "episode_id": "ep-sim-1",
        "step_id": 5,
        "terminated": True,
        "truncated": False,
        "complete": True,
        "success": True,
        "evaluation_case": "sweep_blocks_10",
        "reason": "terminal",
    }
    eval_outcome = {
        "evaluation_case": "sweep_blocks_10",
        "complete": True,
        "valid_for_success_rate": True,
        "native_success": True,
        "native_score": 0.75,
        "status": "native_completed",
        "reason": "terminal",
        "native_control_steps": 5,
    }
    (trax_dir / "native-evaluator.json").write_text(
        json.dumps({"server_summary": server_summary, "evaluation_outcome": eval_outcome})
    )
    with_eval = load_trace(root, evidence_source="simulator")
    assert with_eval["native_success"] is True
    assert with_eval["raw_native_score"] == pytest.approx(0.75)
    assert with_eval["native_score_100"] == pytest.approx(75.0)

    # 2. Tampered native-evaluator.json (episode_id or score/success mismatch) fails closed
    bad_eval = dict(eval_outcome, native_success=False)
    (trax_dir / "native-evaluator.json").write_text(
        json.dumps({"server_summary": server_summary, "evaluation_outcome": bad_eval})
    )
    with pytest.raises(ValueError, match="Invalid completed native verdict"):
        load_trace(root, evidence_source="simulator")
