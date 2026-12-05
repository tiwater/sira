"""Offline VLA-free EEF trace-to-skill revision and paired unassisted regression gate.

Implements Step 2 of `docs/robodojo-esi-acceptance.md` ("VLA-free iteration and
production acceptance") strictly inside TRAX's ownership boundaries:

1. **Trace ingestion (`load_trace`)**: validates `eef_development.collect()`
   artifacts, requires matched dispatch receipts (unknown physical/simulator
   outcomes fail closed), rejects VLA/non-EEF action modes, separates episode
   native success from step-level visual draft assessments, and detects
   corrections undone immediately after handback to a frozen skill.
2. **Offline skill revision (`revise_skill`)**: sends baseline skill source plus
   summarized public development traces to TRAX's Codex CLI backend
   (`gpt-6-astra`, `medium`), validates candidate syntax through TRAX's AST
   sandbox, and dry-runs `run_policy(sdk, params)` through `eef_correction.bind`
   for determinism and schema compliance with zero host actuation. Model output
   remains an unverified draft until paired evaluation passes.
3. **Paired unassisted regression gate (`compare_paired`, `run_paired_gate`)**:
   compares the frozen original skill against the frozen revised skill with
   assistance disabled (`recovery_calls=0`) on matched `(task, split, layout_id,
   layout_sha256, reset_seed, step_budget, host_contract_sha256, evidence_source)`
   cases. Counts failures recovered, baseline successes lost, incomplete/unknown
   outcomes, and corrections undone after handback, and blocks promotion on any
   regression, identity drift, evidence-tier mixing, or development leakage.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sira.acceptance import certification_disclaimer_for
from sira.backends import invoke_backend
from sira.config import VALID_EVIDENCE_SOURCES
from sira.contracts import digest
from sira.sandbox import check_sandbox_ast_compliance, execute_sandboxed_python

from .eef_correction import ARMS, bind
from .eef_development import collect
from .eef_replay import FrozenSkill

DEFAULT_MODEL = "gpt-6-astra"
DEFAULT_REASONING_EFFORT = "medium"
MAX_TRANSLATION_M = 0.05
MAX_ROTATION_RAD = 0.35
_OPPOSING_COSINE = -0.5
_MIN_TRANSLATION_UNDO_M = 0.005
_MIN_ROTATION_UNDO_RAD = 0.05

_REQUIRED_DRAFT_FIELDS = (
    "diagnosis",
    "hypothesis",
    "expected_recovery",
    "uncertainty",
    "source",
)


def save_new(path: Path, value: Any) -> None:
    """Write JSON exclusively to a new file so interrupted directories are never reused."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def skill_sha256(source: str) -> str:
    """Match `FrozenSkill.digest` in `eef_replay.py`."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _validate_evidence_source(evidence_source: str) -> str:
    if evidence_source not in VALID_EVIDENCE_SOURCES:
        raise ValueError(
            f"evidence_source must be one of {sorted(VALID_EVIDENCE_SOURCES)}, got {evidence_source!r}"
        )
    return evidence_source


def _vec_norm(vec: Sequence[float]) -> float:
    return math.hypot(*vec)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float | None:
    na, nb = _vec_norm(a), _vec_norm(b)
    if na == 0.0 or nb == 0.0:
        return None
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def extract_native_outcome(
    result: Mapping[str, Any] | None,
    *,
    score_scale: float = 100.0,
) -> dict[str, Any]:
    """Read native success and score honestly without inventing defaults for missing fields."""
    if not isinstance(result, Mapping):
        return {"native_success": None, "raw_native_score": None, "native_score_100": None}
    if score_scale not in (1.0, 100.0):
        raise ValueError("score_scale must be 100.0 (for 0..1 native scores) or 1.0 (for 0..100 scores)")

    raw_success = result.get("native_success") if "native_success" in result else result.get("success")
    native_success = raw_success if isinstance(raw_success, bool) else None

    raw_score_val = result.get("native_score") if "native_score" in result else result.get("score")
    raw_score: float | None = None
    score_100: float | None = None
    if type(raw_score_val) in (int, float) and math.isfinite(raw_score_val):
        raw_score = float(raw_score_val)
        upper = 1.0 if score_scale == 100.0 else 100.0
        if raw_score < 0.0 or raw_score > upper + 1e-9:
            raise ValueError(
                f"Native score {raw_score} out of expected range [0, {upper}] for score_scale={score_scale}"
            )
        score_100 = raw_score * score_scale
    return {
        "native_success": native_success,
        "raw_native_score": raw_score,
        "native_score_100": score_100,
    }


def detect_handback_undos(steps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Detect kinematic/gripper reversals on the step immediately following bounded recovery handback.

    Deterministic command-level heuristic over recorded drafts (not contact ground truth).
    """
    undos: list[dict[str, Any]] = []
    for idx in range(len(steps) - 1):
        rec = steps[idx]
        nxt = steps[idx + 1]
        if rec.get("origin") != "bounded_recovery" or nxt.get("origin") != "frozen_skill":
            continue
        if not rec.get("dispatched") or not nxt.get("dispatched"):
            continue
        rec_draft = rec.get("draft") or {}
        nxt_draft = nxt.get("draft") or {}
        arm = rec_draft.get("arm")
        if arm not in ARMS:
            continue

        reasons: list[str] = []
        d1 = rec_draft.get("delta_m") or [0.0, 0.0, 0.0]
        r1 = rec_draft.get("rotation_rad") or [0.0, 0.0, 0.0]
        g1 = rec_draft.get("grip")

        if "arm" in nxt_draft or "delta_m" in nxt_draft:
            if nxt_draft.get("arm") != arm:
                continue
            d2 = nxt_draft.get("delta_m") or [0.0, 0.0, 0.0]
            r2 = nxt_draft.get("rotation_rad") or [0.0, 0.0, 0.0]
            g2 = nxt_draft.get("grip")
        else:
            # Dual-arm target-only handback (e.g., WaypointSkill) carries targets
            # in response.target rather than single-arm delta_m drafts.
            rec_targets = rec.get("response_target")
            nxt_targets = nxt.get("response_target")
            if (
                not isinstance(rec_targets, Mapping)
                or not isinstance(nxt_targets, Mapping)
                or arm not in rec_targets
                or arm not in nxt_targets
            ):
                continue
            p1 = rec_targets[arm].get("position")
            p2 = nxt_targets[arm].get("position")
            if not (isinstance(p1, list) and isinstance(p2, list) and len(p1) == 3 and len(p2) == 3):
                continue
            d2 = [float(b) - float(a) for a, b in zip(p1, p2)]
            r2 = [0.0, 0.0, 0.0]
            gc = nxt_targets[arm].get("gripper_closed")
            g2 = ("closed" if gc else "open") if isinstance(gc, bool) else None

        if _vec_norm(d1) >= _MIN_TRANSLATION_UNDO_M and _vec_norm(d2) >= _MIN_TRANSLATION_UNDO_M:
            cos_t = _cosine(d1, d2)
            if cos_t is not None and cos_t <= _OPPOSING_COSINE:
                reasons.append(f"opposing_translation(cos={cos_t:.3f})")

        if _vec_norm(r1) >= _MIN_ROTATION_UNDO_RAD and _vec_norm(r2) >= _MIN_ROTATION_UNDO_RAD:
            cos_r = _cosine(r1, r2)
            if cos_r is not None and cos_r <= _OPPOSING_COSINE:
                reasons.append(f"opposing_rotation(cos={cos_r:.3f})")

        if g1 in ("open", "closed") and g2 in ("open", "closed") and g1 != g2 and _vec_norm(d2) < _MIN_TRANSLATION_UNDO_M:
            reasons.append(f"gripper_reversed({g1}->{g2})")

        if reasons:
            undos.append(
                {
                    "recovery_decision": rec["index"],
                    "handback_decision": nxt["index"],
                    "arm": arm,
                    "reasons": reasons,
                    "recovery_step_id": rec["step_id"],
                    "handback_step_id": nxt["step_id"],
                    "recovery_draft": rec_draft,
                    "handback_draft": nxt_draft,
                }
            )
    return undos


def load_trace(
    path: Path,
    *,
    evidence_source: str | None = None,
    score_scale: float = 100.0,
) -> dict[str, Any]:
    """Load and validate an `eef_development.collect()` directory (root or trax subdir).

    Fails closed on missing `summary.json`, missing receipts for dispatched
    commands, unexpected receipts on abstentions, tick regressions, identity
    drift, or VLA/non-EEF action modes.
    """
    if evidence_source is not None:
        _validate_evidence_source(evidence_source)
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"Trace directory does not exist: {root}")

    controller: dict[str, Any] | None = None
    if (root / "trax").is_dir() and (root / "controller.json").is_file():
        loaded_ctrl = json.loads((root / "controller.json").read_text(encoding="utf-8"))
        if not isinstance(loaded_ctrl, Mapping):
            raise ValueError(f"Invalid controller.json: expected JSON object in {root}")
        controller = dict(loaded_ctrl)
        trax_dir = root / "trax"
    else:
        trax_dir = root

    if controller is not None:
        if controller.get("student") is not None:
            raise ValueError(
                f"VLA/student provenance ({controller.get('student')!r}) is excluded from VLA-free EEF traces"
            )
        if controller.get("native_client") not in (None, "GPTOnlyTools"):
            raise ValueError(f"Unexpected native_client in controller.json: {controller.get('native_client')!r}")

    summary_path = trax_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Incomplete or interrupted trace (missing summary.json): {trax_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, Mapping):
        raise ValueError(f"Invalid summary.json: expected JSON object in {trax_dir}")
    episode_id = summary.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("Invalid summary.json: missing episode_id")
    reviews = summary.get("reviews")
    if type(reviews) is not int or reviews < 0:
        raise ValueError("Invalid summary.json: reviews must be a non-negative integer")
    disposition = summary.get("disposition")
    if not isinstance(disposition, str) or not disposition.strip():
        raise ValueError("Invalid summary.json: missing disposition")

    expected_decision_files = {f"decision-{i:03d}.json" for i in range(reviews)}
    actual_decision_files = {
        p.name for p in trax_dir.glob("decision-*.json") if not p.name.endswith("-receipt.json")
    }
    extra_decisions = sorted(actual_decision_files - expected_decision_files)
    if extra_decisions:
        raise ValueError(f"Unexpected extra decision files in {trax_dir}: {extra_decisions}")

    expected_receipt_files: set[str] = set()
    raw_decisions: list[dict[str, Any]] = []
    raw_receipts: list[dict[str, Any] | None] = []
    prev_step_id = -1
    prev_end_tick = -1
    controller_skill_sha = controller.get("skill_sha256") if controller else None
    observed_skill_shas: set[str] = set()

    for i in range(reviews):
        dec_path = trax_dir / f"decision-{i:03d}.json"
        if not dec_path.is_file():
            raise ValueError(f"Missing decision file: {dec_path}")
        dec = json.loads(dec_path.read_text(encoding="utf-8"))
        if not isinstance(dec, Mapping):
            raise ValueError(f"{dec_path.name}: expected JSON object")
        if dec.get("episode_id") != episode_id:
            raise ValueError(f"{dec_path.name}: episode_id mismatch ({dec.get('episode_id')!r} != {episode_id!r})")
        step_id = dec.get("step_id")
        if type(step_id) is not int or step_id < 0 or step_id < prev_step_id or step_id < prev_end_tick:
            raise ValueError(
                f"{dec_path.name}: invalid or regressing step_id ({step_id!r} < max({prev_step_id}, {prev_end_tick}))"
            )
        prev_step_id = step_id

        req_id = dec.get("request_id")
        if not isinstance(req_id, str) or not req_id.strip():
            raise ValueError(f"{dec_path.name}: missing request_id")

        dec_skill_sha = dec.get("skill_sha256")
        if dec_skill_sha is not None:
            observed_skill_shas.add(str(dec_skill_sha))
            if controller_skill_sha is not None and dec_skill_sha != controller_skill_sha:
                raise ValueError(
                    f"{dec_path.name}: skill_sha256 drift ({dec_skill_sha} != controller {controller_skill_sha})"
                )

        response = dec.get("response")
        rec_path = trax_dir / f"decision-{i:03d}-receipt.json"
        receipt: dict[str, Any] | None = None
        if response is not None:
            if not isinstance(response, Mapping):
                raise ValueError(f"{dec_path.name}: response must be a mapping or null")
            if response.get("request_id") != req_id:
                raise ValueError(f"{dec_path.name}: response.request_id does not match decision request_id")
            mode = response.get("mode")
            if mode is not None and mode != "eef":
                raise ValueError(f"{dec_path.name}: forbidden non-EEF action mode {mode!r}")
            if not rec_path.is_file():
                raise ValueError(
                    f"Unknown outcome: missing receipt {rec_path.name} for dispatched decision {i}"
                )
            expected_receipt_files.add(rec_path.name)
            receipt = json.loads(rec_path.read_text(encoding="utf-8"))
            if not isinstance(receipt, Mapping):
                raise ValueError(f"{rec_path.name}: expected JSON object")
            start_tick = receipt.get("start_tick")
            end_tick = receipt.get("end_tick")
            if type(start_tick) is not int or type(end_tick) is not int:
                raise ValueError(f"{rec_path.name}: missing integer start_tick/end_tick")
            if start_tick != step_id or end_tick < start_tick:
                raise ValueError(
                    f"{rec_path.name}: tick interval [{start_tick}, {end_tick}] inconsistent with step_id={step_id}"
                )
            if "decision" in receipt and receipt["decision"] != i:
                raise ValueError(f"{rec_path.name}: receipt is for a different decision")
            if "executed_steps" in receipt and receipt["executed_steps"] != end_tick - start_tick:
                raise ValueError(f"{rec_path.name}: executed step count differs from receipt interval")
            if "response" in receipt:
                acknowledged = receipt["response"]
                if not isinstance(acknowledged, Mapping) or any(
                    acknowledged.get(key) != response.get(key) for key in ("request_id", "mode", "target", "steps")
                ):
                    raise ValueError(f"{rec_path.name}: receipt acknowledges a different command")
            prev_end_tick = end_tick
        else:
            if rec_path.is_file():
                raise ValueError(f"Unexpected receipt {rec_path.name} on abstained decision {i}")

        raw_decisions.append(dec)
        raw_receipts.append(receipt)

    actual_receipt_files = {p.name for p in trax_dir.glob("decision-*-receipt.json")}
    extra_receipts = sorted(actual_receipt_files - expected_receipt_files)
    if extra_receipts:
        raise ValueError(f"Unexpected stray receipt files in {trax_dir}: {extra_receipts}")

    if len(observed_skill_shas) > 1:
        raise ValueError(f"Skill digest drifted mid-episode: {sorted(observed_skill_shas)}")

    evaluator_path = trax_dir / "native-evaluator.json"
    evaluator = None
    if evaluator_path.is_file():
        from .native_outcome import validated_outcome
        evaluator = json.loads(evaluator_path.read_bytes())
        outcome = validated_outcome(summary, evaluator["server_summary"], evaluator["evaluation_outcome"])
    elif evidence_source == "simulator" and controller and controller.get("native_client") == "GPTOnlyTools":
        # An unscored finish RPC can report success=False on an early handoff.
        outcome = extract_native_outcome(None)
    else:
        outcome = extract_native_outcome(summary.get("result"), score_scale=score_scale)
    episode_succeeded = outcome["native_success"] is True

    steps: list[dict[str, Any]] = []
    verified_segments: list[dict[str, Any]] = []
    failed_or_stalled_segments: list[dict[str, Any]] = []
    control_ticks = 0
    recovery_calls_used = 0
    model_calls_used = 0
    carry_calls_used = 0
    abstentions = 0
    zero_progress_count = 0

    for i, (dec, receipt) in enumerate(zip(raw_decisions, raw_receipts)):
        origin = dec.get("origin") or (
            controller.get("mode") if controller and controller.get("mode") else "development_collection"
        )
        if origin == "bounded_recovery":
            recovery_calls_used += 1
            model_calls_used += 1
        elif origin == "development_collection":
            model_calls_used += 1
        carry_calls = len(dec.get("carry_reviews", []))
        model_calls_used += carry_calls
        carry_calls_used += carry_calls

        dispatched = dec.get("response") is not None
        if not dispatched:
            abstentions += 1
        progress_ticks = int(receipt["end_tick"] - receipt["start_tick"]) if receipt else 0
        control_ticks += progress_ticks
        if dispatched and progress_ticks == 0:
            zero_progress_count += 1

        motion_status = None
        if receipt and isinstance(receipt.get("correction_result"), Mapping):
            motion_status = receipt["correction_result"].get("status")

        next_draft = (raw_decisions[i + 1].get("draft") or {}) if i + 1 < reviews else {}
        observed_result = next_draft.get("observed_result")
        result_evidence = next_draft.get("result_evidence")

        # Pose arrival alone never verifies a grasp or task effect.
        verified = False
        verification_source: str | None = None
        if dispatched and progress_ticks > 0:
            if observed_result == "met":
                verified = True
                verification_source = "visual_review_draft"
            elif i == reviews - 1 and disposition == "native_terminal" and episode_succeeded:
                verified = True
                verification_source = "native_terminal"

        draft = dec.get("draft") if isinstance(dec.get("draft"), Mapping) else {}
        resp = dec.get("response")
        response_target = resp.get("target") if isinstance(resp, Mapping) and isinstance(resp.get("target"), Mapping) else None
        step_rec = {
            "index": i,
            "step_id": dec["step_id"],
            "request_id": dec["request_id"],
            "origin": origin,
            "dispatched": dispatched,
            "draft": dict(draft),
            "response_target": response_target,
            "progress_ticks": progress_ticks,
            "motion_status": motion_status,
            "observed_result": observed_result,
            "result_evidence": result_evidence,
            "verified": verified,
            "verification_source": verification_source,
            "episode_succeeded": episode_succeeded,
            "nominal_abstention": dec.get("nominal_abstention"),
        }
        steps.append(step_rec)
        if verified:
            verified_segments.append(step_rec)
        elif (
            not dispatched
            or progress_ticks == 0
            or observed_result == "unmet"
            or (i == reviews - 1 and not episode_succeeded)
        ):
            failed_or_stalled_segments.append(step_rec)

    handback_undos = detect_handback_undos(steps)
    resolved_skill_sha = controller_skill_sha or (next(iter(observed_skill_shas)) if observed_skill_shas else None)
    trace_digest = digest(
        {
            "controller": controller,
            "summary": summary,
            **({"native_evaluator": evaluator} if evaluator is not None else {}),
            "decisions": raw_decisions,
            "receipts": raw_receipts,
        }
    )

    return {
        "trace_path": str(root),
        "trace_sha256": trace_digest,
        "evidence_source": evidence_source,
        "episode_id": episode_id,
        "disposition": disposition,
        "reviews": reviews,
        "controller": controller,
        "task": controller.get("task") if controller else None,
        "layout": controller.get("layout") if controller else None,
        "skill_sha256": resolved_skill_sha,
        "native_success": outcome["native_success"],
        "raw_native_score": outcome["raw_native_score"],
        "native_score_100": outcome["native_score_100"],
        "native_result": summary.get("result"),
        "control_ticks": control_ticks,
        "recovery_calls_used": recovery_calls_used,
        "model_calls_used": model_calls_used,
        "carry_calls_used": carry_calls_used,
        "settling_checks_used": sum(d.get("settling_check") is True for d in raw_decisions),
        "abstentions": abstentions,
        "zero_progress_count": zero_progress_count,
        "handback_undos": handback_undos,
        "steps": steps,
        "verified_segments": verified_segments,
        "failed_or_stalled_segments": failed_or_stalled_segments,
    }


def default_probe_packets(instruction: str = "Complete the tabletop manipulation task.") -> list[dict[str, Any]]:
    """Build deterministic public-state packets for zero-actuation candidate contract verification."""
    unit_pose_left = {
        "position": [0.10, -0.15, 0.95],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "gripper_opening_command": 1.0,
        "frame": "environment_origin",
        "link": "link6",
    }
    unit_pose_right = {
        "position": [0.30, -0.35, 0.92],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "gripper_opening_command": 1.0,
        "frame": "environment_origin",
        "link": "link6",
    }
    closed_left = {**unit_pose_left, "position": [0.06, -0.15, 0.92], "gripper_opening_command": 0.0}
    partial_right = {**unit_pose_right, "gripper_opening_command": 0.45}
    return [
        {
            "request_id": "probe-initial",
            "instruction": instruction,
            "step_id": 0,
            "current_eef": {"left": dict(unit_pose_left), "right": dict(unit_pose_right)},
            "previous_result": None,
        },
        {
            "request_id": "probe-post-motion",
            "instruction": instruction,
            "step_id": 5,
            "current_eef": {"left": dict(closed_left), "right": dict(unit_pose_right)},
            "previous_result": {"correction_result": {"status": "targets_reached_not_grasp_verified"}},
        },
        {
            "request_id": "probe-partial-stationary-grip",
            "instruction": instruction,
            "step_id": 9,
            "current_eef": {"left": dict(unit_pose_left), "right": dict(partial_right)},
            "previous_result": {"correction_result": {"status": "partial_progress"}},
        },
    ]


def validate_candidate_skill(
    source: str,
    *,
    probe_packets: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify AST sandbox compliance, determinism, and `eef_correction.bind` contract with zero actuation."""
    if not isinstance(source, str) or not source.strip():
        return {"valid": False, "stage": "source", "issues": ["Candidate source is empty"]}

    ast_check = check_sandbox_ast_compliance(source)
    if not ast_check["compliant"]:
        return {"valid": False, "stage": "ast", "issues": list(ast_check["issues"]), "ast_check": ast_check}

    try:
        frozen = FrozenSkill(source, recovery_calls=0)
    except Exception as exc:  # noqa: BLE001
        return {"valid": False, "stage": "frozen_skill_init", "issues": [str(exc)], "ast_check": ast_check}

    packets = list(probe_packets) if probe_packets is not None else default_probe_packets()
    samples: list[dict[str, Any]] = []
    for pkt in packets:
        result = pkt.get("previous_result") or {}
        motion = result.get("correction_result") or {}
        public = {
            "instruction": pkt["instruction"],
            "step_id": pkt["step_id"],
            "current_eef": pkt["current_eef"],
            "previous_motion": motion.get("status"),
        }
        first_draft, err1 = execute_sandboxed_python(
            source, None, entry_fn="run_policy", params=copy.deepcopy(public)
        )
        if err1:
            return {
                "valid": False,
                "stage": "runtime",
                "issues": [f"probe {pkt['request_id']}: {err1}"],
                "ast_check": ast_check,
            }
        second_draft, err2 = execute_sandboxed_python(
            source, None, entry_fn="run_policy", params=copy.deepcopy(public)
        )
        if err2:
            return {
                "valid": False,
                "stage": "runtime",
                "issues": [f"probe {pkt['request_id']} repeat: {err2}"],
                "ast_check": ast_check,
            }
        if first_draft != second_draft:
            return {
                "valid": False,
                "stage": "determinism",
                "issues": [f"probe {pkt['request_id']}: run_policy output is non-deterministic"],
                "ast_check": ast_check,
            }
        if not isinstance(first_draft, Mapping):
            return {
                "valid": False,
                "stage": "contract",
                "issues": [f"probe {pkt['request_id']}: run_policy must return a dict, got {type(first_draft).__name__}"],
                "ast_check": ast_check,
            }
        try:
            bound = bind(copy.deepcopy(pkt), first_draft)
        except Exception as exc:  # noqa: BLE001
            return {
                "valid": False,
                "stage": "bind",
                "issues": [f"probe {pkt['request_id']}: eef_correction.bind rejected draft: {exc}"],
                "ast_check": ast_check,
            }
        samples.append(
            {
                "probe_id": pkt["request_id"],
                "abstained": bound is None,
                "arm": first_draft.get("arm"),
                "grip": first_draft.get("grip"),
            }
        )

    return {
        "valid": True,
        "stage": "ok",
        "issues": [],
        "skill_sha256": frozen.digest,
        "ast_check": ast_check,
        "probes_passed": len(samples),
        "samples": samples,
    }


def _extract_json_object(raw_output: str) -> dict[str, Any]:
    text = raw_output.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Worker response must be a JSON object")
    for field in _REQUIRED_DRAFT_FIELDS:
        val = parsed.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Worker response missing non-empty string field {field!r}")
    return parsed


def _summarize_trace_for_prompt(trace: Mapping[str, Any]) -> dict[str, Any]:
    def compact_step(step: Mapping[str, Any]) -> dict[str, Any]:
        d = step["draft"]
        target_eef = None
        raw_target = step.get("response_target")
        if isinstance(raw_target, Mapping):
            target_eef = {}
            for side in ARMS:
                side_t = raw_target.get(side)
                if isinstance(side_t, Mapping) and isinstance(side_t.get("position"), list):
                    target_eef[side] = {
                        "position": [round(float(v), 4) for v in side_t["position"][:3]],
                        "gripper_closed": side_t.get("gripper_closed"),
                    }
        return {
            "i": step["index"],
            "step_id": step["step_id"],
            "origin": step["origin"],
            "dispatched": step["dispatched"],
            "arm": d.get("arm"),
            "delta_m": d.get("delta_m"),
            "rotation_rad": d.get("rotation_rad"),
            "grip": d.get("grip"),
            "target_eef": target_eef,
            "abstain": d.get("abstain", False),
            "reason": d.get("reason"),
            "verify": d.get("verify"),
            "progress_ticks": step["progress_ticks"],
            "motion_status": step["motion_status"],
            "observed_result": step["observed_result"],
            "result_evidence": step["result_evidence"],
            "verified": step["verified"],
            "verification_source": step["verification_source"],
        }

    return {
        "episode_id": trace["episode_id"],
        "task": trace["task"],
        "layout": trace["layout"],
        "disposition": trace["disposition"],
        "native_success": trace["native_success"],
        "native_score_100": trace["native_score_100"],
        "control_ticks": trace["control_ticks"],
        "recovery_calls_used": trace["recovery_calls_used"],
        "abstentions": trace["abstentions"],
        "zero_progress_count": trace["zero_progress_count"],
        "verified_segments": [compact_step(s) for s in trace["verified_segments"]],
        "failed_or_stalled_segments": [compact_step(s) for s in trace["failed_or_stalled_segments"]],
        "handback_undos": [
            {
                "recovery_decision": u["recovery_decision"],
                "handback_decision": u["handback_decision"],
                "arm": u["arm"],
                "reasons": u["reasons"],
            }
            for u in trace["handback_undos"]
        ],
        "timeline": [compact_step(s) for s in trace["steps"]],
    }


def _build_revision_prompt(
    baseline_source: str,
    traces: Sequence[Mapping[str, Any]],
    *,
    head_axes: Mapping[str, Any] | None = None,
    feedback: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "baseline_sha256": skill_sha256(baseline_source),
        "baseline_source": baseline_source,
        "development_traces": [_summarize_trace_for_prompt(t) for t in traces],
    }
    if head_axes is not None:
        payload["nominal_head_axes"] = dict(head_axes)

    instructions = (
        "You are revising a frozen, deterministic, VLA-free TRAX EEF skill from development "
        "correction and continuation traces. Return ONLY a JSON object with non-empty string fields: "
        "diagnosis, hypothesis, expected_recovery, uncertainty, source.\n"
        "Contract for `source`:\n"
        "- Must define `def run_policy(sdk, params):` with NO imports, NO classes, NO lambdas, NO `with`, "
        "NO `async`, and NO identifiers or attributes starting with `_`. `math` is available in builtins.\n"
        "- `sdk` is None at replay time. Do not call methods on `sdk`.\n"
        "- `params` has keys: `instruction` (str), `step_id` (int), `current_eef` (`left`/`right` dicts with "
        "`position` [x,y,z], `quaternion_wxyz` [w,x,y,z], `gripper_opening_command` float in [0,1], "
        "`frame`='environment_origin', `link`='link6'), and `previous_motion` (str or None).\n"
        "- Return EITHER an honest abstention `{\"abstain\": True, \"reason\": \"...\"}` OR a bounded "
        "action dict: `{\"arm\": \"left\"|\"right\", \"delta_m\": [dx,dy,dz], \"grip\": \"open\"|\"closed\", "
        "\"reason\": \"...\", \"verify\": \"...\"}`, optionally with `\"rotation_rad\": [rx,ry,rz]`.\n"
        f"- Bounds enforced by host adapter: hypot(delta_m) <= {MAX_TRANSLATION_M} m, "
        f"hypot(rotation_rad) <= {MAX_ROTATION_RAD} rad, all finite.\n"
        "- Preserve already working transitions, incorporate verified correction-to-continuation "
        "segments, and avoid undoing recovery motions after handback. Pose arrival does NOT verify "
        "object grasp. Do not assume unmeasured object coordinates; abstain cleanly when state cannot "
        "ground the next move.\n"
    )
    if feedback:
        instructions += f"Previous draft failed static/contract validation: {feedback}\nFix this without weakening safety or bounds.\n"
    return instructions + "Evidence:\n" + json.dumps(payload, allow_nan=False)


def revise_skill(
    baseline_source: str,
    trace_paths: Sequence[Path],
    output: Path,
    *,
    evidence_source: str,
    head_axes: Mapping[str, Any] | None = None,
    max_drafts: int = 2,
    score_scale: float = 100.0,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_s: float = 240.0,
    worker: Callable[..., dict[str, Any]] | None = None,
    probe_packets: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize a candidate frozen EEF skill from development traces via TRAX's Codex CLI backend."""
    worker_fn = invoke_backend if worker is None else worker
    _validate_evidence_source(evidence_source)
    if type(max_drafts) is not int or max_drafts < 1:
        raise ValueError("max_drafts must be a positive integer")
    if not trace_paths:
        raise ValueError("At least one development trace directory is required")

    baseline_check = check_sandbox_ast_compliance(baseline_source)
    if not baseline_check["compliant"]:
        raise ValueError(f"Baseline skill failed sandbox AST compliance: {baseline_check['issues']}")
    base_sha = skill_sha256(baseline_source)

    traces = [load_trace(Path(p), evidence_source=evidence_source, score_scale=score_scale) for p in trace_paths]
    tasks = {t["task"] for t in traces if t["task"] is not None}
    if len(tasks) > 1:
        raise ValueError(f"Cannot mix tasks in one skill revision: {sorted(tasks)}")

    out_dir = Path(output).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    drafts_dir = out_dir / "drafts"
    drafts_dir.mkdir()

    exposed_cases = [
        {
            "episode_id": t["episode_id"],
            "task": t["task"],
            "layout": t["layout"],
            "trace_sha256": t["trace_sha256"],
        }
        for t in traces
    ]

    attempts: list[dict[str, Any]] = []
    feedback: str | None = None
    accepted_draft: dict[str, Any] | None = None
    accepted_validation: dict[str, Any] | None = None

    for idx in range(max_drafts):
        prompt = _build_revision_prompt(baseline_source, traces, head_axes=head_axes, feedback=feedback)
        prompt_sha = digest(prompt)
        reply = worker_fn(
            "codex_cli",
            prompt,
            timeout_s,
            model=model,
            reasoning_effort=reasoning_effort,
        )
        raw_output = str(reply.get("raw_output") or "")
        attempt_record: dict[str, Any] = {
            "attempt": idx,
            "prompt_sha256": prompt_sha,
            "model": reply.get("model", model),
            "reasoning_effort": reply.get("reasoning_effort", reasoning_effort),
            "generator": reply.get("generator"),
            "raw_output": raw_output,
        }
        try:
            parsed = _extract_json_object(raw_output)
        except Exception as exc:  # noqa: BLE001
            feedback = f"JSON schema error: {exc}"
            attempt_record["validation"] = {"valid": False, "stage": "json", "issues": [feedback]}
            save_new(drafts_dir / f"draft-{idx:02d}.json", attempt_record)
            attempts.append(attempt_record)
            continue

        normalized_source = parsed["source"].rstrip() + "\n"
        validation = validate_candidate_skill(normalized_source, probe_packets=probe_packets)
        attempt_record["parsed"] = {k: parsed[k] for k in _REQUIRED_DRAFT_FIELDS if k != "source"}
        attempt_record["validation"] = validation
        save_new(drafts_dir / f"draft-{idx:02d}.json", attempt_record)
        attempts.append(attempt_record)

        if validation["valid"]:
            accepted_draft = {**parsed, "source": normalized_source}
            accepted_validation = validation
            break
        feedback = f"{validation['stage']}: {'; '.join(validation['issues'])}"

    candidate_sha: str | None = None
    candidate_path: Path | None = None
    if accepted_draft is not None and accepted_validation is not None:
        candidate_source = accepted_draft["source"]
        candidate_sha = skill_sha256(candidate_source)
        candidate_path = out_dir / "candidate.py"
        with candidate_path.open("x", encoding="utf-8") as stream:
            stream.write(candidate_source)
        status = "unverified_draft_awaiting_paired_eval"
    else:
        status = "draft_rejected"

    revision = {
        "status": status,
        "evidence_source": evidence_source,
        "task": next(iter(tasks)) if tasks else None,
        "baseline_sha256": base_sha,
        "candidate_sha256": candidate_sha,
        "candidate_path": str(candidate_path) if candidate_path else None,
        "changed": bool(candidate_sha is not None and candidate_sha != base_sha),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "draft_attempts": len(attempts),
        "trace_count": len(traces),
        "trace_sha256s": [t["trace_sha256"] for t in traces],
        "exposed_cases": exposed_cases,
        "diagnosis": accepted_draft["diagnosis"] if accepted_draft else None,
        "hypothesis": accepted_draft["hypothesis"] if accepted_draft else None,
        "expected_recovery": accepted_draft["expected_recovery"] if accepted_draft else None,
        "uncertainty": accepted_draft["uncertainty"] if accepted_draft else None,
        "validation": accepted_validation,
        "disclaimer": (
            "Model output is an unverified draft. Static AST and contract dry-run checks "
            "are neither simulator acceptance nor hardware safety approval."
        ),
    }
    save_new(out_dir / "revision.json", revision)
    return revision


def _resolve_case_trace(case: Mapping[str, Any], *, evidence_source: str, score_scale: float) -> dict[str, Any]:
    if "trace" in case and isinstance(case["trace"], Mapping):
        return dict(case["trace"])
    if "trace_path" in case and case["trace_path"] is not None:
        return load_trace(Path(case["trace_path"]), evidence_source=evidence_source, score_scale=score_scale)
    raise ValueError(f"Case {case.get('case_id')!r} requires either 'trace' or 'trace_path'")


def _assert_unassisted(arm_name: str, case_id: str, trace: Mapping[str, Any], expected_skill_sha: str) -> None:
    if trace.get("settling_checks_used", 0) != 0:
        raise ValueError(f"{arm_name} case {case_id}: unassisted replay dispatched a settling check")
    if trace.get("recovery_calls_used", 0) != 0:
        raise ValueError(
            f"{arm_name} case {case_id}: assistance must be disabled, found {trace['recovery_calls_used']} recovery calls"
        )
    if trace.get("model_calls_used", 0) != 0:
        raise ValueError(
            f"{arm_name} case {case_id}: unassisted replay must make 0 model calls, found {trace['model_calls_used']}"
        )
    ctrl = trace.get("controller")
    if ctrl is not None:
        if ctrl.get("student") is not None:
            raise ValueError(f"{arm_name} case {case_id}: VLA/student must be None")
        if ctrl.get("mode") != "frozen_replay":
            raise ValueError(f"{arm_name} case {case_id}: expected controller mode 'frozen_replay', got {ctrl.get('mode')!r}")
        if ctrl.get("recovery_calls") != 0:
            raise ValueError(f"{arm_name} case {case_id}: controller recovery_calls must be 0")
        if ctrl.get("carry_review_budget", 0) != 0:
            raise ValueError(f"{arm_name} case {case_id}: unassisted replay requires carry reviews disabled")
        if ctrl.get("settling_check_budget", 0) != 0:
            raise ValueError(f"{arm_name} case {case_id}: unassisted replay requires settling checks disabled")
        if ctrl.get("reviewer_model") is not None:
            raise ValueError(f"{arm_name} case {case_id}: unassisted replay cannot set reviewer_model")
        if ctrl.get("skill_sha256") != expected_skill_sha:
            raise ValueError(
                f"{arm_name} case {case_id}: controller skill_sha256 mismatch "
                f"({ctrl.get('skill_sha256')} != {expected_skill_sha})"
            )
    if trace.get("skill_sha256") is not None and trace["skill_sha256"] != expected_skill_sha:
        raise ValueError(
            f"{arm_name} case {case_id}: trace skill_sha256 mismatch ({trace['skill_sha256']} != {expected_skill_sha})"
        )


def _case_identity_tuple(case: Mapping[str, Any]) -> tuple[Any, ...]:
    required = (
        "task",
        "split",
        "layout_id",
        "layout_sha256",
        "reset_seed",
        "step_budget",
        "host_contract_sha256",
        "evidence_source",
    )
    missing = [k for k in required if k not in case or case[k] is None]
    if missing:
        raise ValueError(f"Case {case.get('case_id')!r} missing required identity fields: {missing}")
    return tuple(case[k] for k in required) + (bool(case.get("native_valid", True)),)


def _is_exposed(case: Mapping[str, Any], exposed_cases: Sequence[Mapping[str, Any]]) -> bool:
    for exp in exposed_cases:
        if exp.get("case_id") and exp["case_id"] == case["case_id"]:
            return True
        if exp.get("layout_sha256") and exp["layout_sha256"] == case["layout_sha256"]:
            return True
        if (
            exp.get("task") is not None
            and exp.get("layout") is not None
            and exp["task"] == case["task"]
            and exp["layout"] == case["layout_id"]
        ):
            return True
    return False


def compare_paired(
    baseline_cases: Sequence[Mapping[str, Any]],
    revised_cases: Sequence[Mapping[str, Any]],
    *,
    evidence_source: str,
    assisted_cases: Sequence[Mapping[str, Any]] | None = None,
    exposed_cases: Sequence[Mapping[str, Any]] = (),
    forbid_exposed_cases: bool = False,
    require_zero_regressions: bool = True,
    require_success_gain: bool = True,
    allow_score_only_gain: bool = False,
    score_scale: float = 100.0,
) -> dict[str, Any]:
    """Compare frozen baseline vs frozen revised skill on paired cases with assistance disabled."""
    _validate_evidence_source(evidence_source)
    if not baseline_cases or not revised_cases:
        raise ValueError("baseline_cases and revised_cases must be non-empty")

    def index_arm(arm_name: str, items: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
        indexed: dict[str, Mapping[str, Any]] = {}
        for item in items:
            cid = item.get("case_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"{arm_name}: every case must have a non-empty case_id")
            if cid in indexed:
                raise ValueError(f"{arm_name}: duplicate case_id {cid!r}")
            indexed[cid] = item
        return indexed

    base_map = index_arm("baseline", baseline_cases)
    rev_map = index_arm("revised", revised_cases)
    if set(base_map) != set(rev_map):
        raise ValueError(
            f"Paired case set mismatch: only_in_baseline={sorted(set(base_map) - set(rev_map))}, "
            f"only_in_revised={sorted(set(rev_map) - set(base_map))}"
        )
    assist_map: dict[str, Mapping[str, Any]] | None = None
    if assisted_cases is not None:
        assist_map = index_arm("assisted", assisted_cases)
        if set(assist_map) != set(base_map):
            raise ValueError("Assisted case set does not match baseline/revised paired case set")

    base_shas = {c.get("skill_sha256") for c in baseline_cases}
    rev_shas = {c.get("skill_sha256") for c in revised_cases}
    if len(base_shas) != 1 or None in base_shas:
        raise ValueError(f"Baseline arm must share one frozen skill_sha256, got {sorted(map(str, base_shas))}")
    if len(rev_shas) != 1 or None in rev_shas:
        raise ValueError(f"Revised arm must share one frozen skill_sha256, got {sorted(map(str, rev_shas))}")
    baseline_skill_sha = str(next(iter(base_shas)))
    revised_skill_sha = str(next(iter(rev_shas)))

    per_case: list[dict[str, Any]] = []
    exposed_ids: list[str] = []
    excluded_invalid_ids: list[str] = []
    incomplete_cases: list[dict[str, Any]] = []
    failures_recovered: list[str] = []
    baseline_successes_lost: list[str] = []
    both_succeeded: list[str] = []
    both_failed: list[str] = []

    base_scores: list[float] = []
    rev_scores: list[float] = []
    base_ticks = 0
    rev_ticks = 0
    base_undos = 0
    rev_undos = 0
    base_abstentions = 0
    rev_abstentions = 0
    base_zero_progress = 0
    rev_zero_progress = 0

    assisted_recovered: list[str] = []
    assisted_lost: list[str] = []
    assisted_incomplete: list[dict[str, Any]] = []
    assisted_scores: list[float] = []
    assisted_successes = 0
    assisted_recovery_calls = 0
    assisted_undos = 0

    for cid in sorted(base_map):
        b_case = base_map[cid]
        r_case = rev_map[cid]
        b_id = _case_identity_tuple(b_case)
        r_id = _case_identity_tuple(r_case)
        if b_id != r_id:
            raise ValueError(f"Case {cid}: identity/contract drift between baseline {b_id} and revised {r_id}")
        if b_case["evidence_source"] != evidence_source:
            raise ValueError(
                f"Case {cid}: evidence_source {b_case['evidence_source']!r} != declared {evidence_source!r}"
            )

        exposed = _is_exposed(b_case, exposed_cases)
        if exposed:
            exposed_ids.append(cid)

        native_valid = bool(b_case.get("native_valid", True))
        if not native_valid:
            excluded_invalid_ids.append(cid)
            per_case.append({"case_id": cid, "native_valid": False, "exposed_in_revision": exposed})
            continue

        # Handle explicitly recorded interrupted / unknown outcomes without crashing comparison.
        b_err = b_case.get("interrupted_error")
        r_err = r_case.get("interrupted_error")
        if b_err or r_err:
            incomplete_cases.append({"case_id": cid, "baseline_error": b_err, "revised_error": r_err})
            per_case.append(
                {
                    "case_id": cid,
                    "native_valid": True,
                    "exposed_in_revision": exposed,
                    "status": "incomplete_or_unknown",
                    "baseline_error": b_err,
                    "revised_error": r_err,
                }
            )
            continue

        b_trace = _resolve_case_trace(b_case, evidence_source=evidence_source, score_scale=score_scale)
        r_trace = _resolve_case_trace(r_case, evidence_source=evidence_source, score_scale=score_scale)
        _assert_unassisted("baseline", cid, b_trace, baseline_skill_sha)
        _assert_unassisted("revised", cid, r_trace, revised_skill_sha)

        b_ctrl = b_trace.get("controller")
        r_ctrl = r_trace.get("controller")
        if b_ctrl and r_ctrl:
            for field in ("task", "layout", "review_budget", "correction_adapter_sha256",
                          "carry_intent_contract", "carry_intent_adapter_sha256"):
                if b_ctrl.get(field) != r_ctrl.get(field):
                    raise ValueError(
                        f"Case {cid}: controller {field} drift ({b_ctrl.get(field)!r} != {r_ctrl.get(field)!r})"
                    )

        def resolve_verdict(arm_name: str, case_obj: Mapping[str, Any], trace_obj: Mapping[str, Any]) -> tuple[bool | None, float | None]:
            c_ok = case_obj.get("native_success")
            t_ok = trace_obj["native_success"]
            if c_ok is not None and not isinstance(c_ok, bool):
                raise ValueError(f"{arm_name} case {cid}: native_success must be a bool or null")
            if isinstance(c_ok, bool) and isinstance(t_ok, bool) and c_ok != t_ok:
                raise ValueError(
                    f"{arm_name} case {cid}: manifest native_success ({c_ok}) disagrees with trace ({t_ok})"
                )
            needs_native = (evidence_source == "simulator" and trace_obj.get("controller")
                            and trace_obj["controller"].get("native_client") == "GPTOnlyTools")
            if needs_native and t_ok is None:
                return None, None
            ok = t_ok if isinstance(t_ok, bool) else c_ok

            c_sc_raw = case_obj.get("native_score_100")
            t_sc = trace_obj["native_score_100"]
            c_sc: float | None = None
            if c_sc_raw is not None:
                if type(c_sc_raw) not in (int, float) or not math.isfinite(c_sc_raw) or not (0.0 <= float(c_sc_raw) <= 100.0 + 1e-9):
                    raise ValueError(f"{arm_name} case {cid}: invalid manifest native_score_100 ({c_sc_raw!r})")
                c_sc = float(c_sc_raw)
            if c_sc is not None and t_sc is not None and abs(c_sc - t_sc) > 1e-6:
                raise ValueError(
                    f"{arm_name} case {cid}: manifest native_score_100 ({c_sc}) disagrees with trace ({t_sc})"
                )
            return ok, (t_sc if t_sc is not None else c_sc)

        b_ok, b_sc = resolve_verdict("baseline", b_case, b_trace)
        r_ok, r_sc = resolve_verdict("revised", r_case, r_trace)
        if b_ok is None or r_ok is None:
            incomplete_cases.append(
                {"case_id": cid, "baseline_native_success": b_ok, "revised_native_success": r_ok}
            )
            per_case.append(
                {
                    "case_id": cid,
                    "native_valid": True,
                    "exposed_in_revision": exposed,
                    "status": "missing_native_verdict",
                    "baseline_success": b_ok,
                    "revised_success": r_ok,
                }
            )
            continue

        if b_sc is not None:
            base_scores.append(b_sc)
        if r_sc is not None:
            rev_scores.append(r_sc)

        base_ticks += b_trace["control_ticks"]
        rev_ticks += r_trace["control_ticks"]
        base_undos += len(b_trace["handback_undos"])
        rev_undos += len(r_trace["handback_undos"])
        base_abstentions += b_trace["abstentions"]
        rev_abstentions += r_trace["abstentions"]
        base_zero_progress += b_trace["zero_progress_count"]
        rev_zero_progress += r_trace["zero_progress_count"]

        if not b_ok and r_ok:
            failures_recovered.append(cid)
        elif b_ok and not r_ok:
            baseline_successes_lost.append(cid)
        elif b_ok and r_ok:
            both_succeeded.append(cid)
        else:
            both_failed.append(cid)

        row: dict[str, Any] = {
            "case_id": cid,
            "task": b_case["task"],
            "split": b_case["split"],
            "layout_id": b_case["layout_id"],
            "layout_sha256": b_case["layout_sha256"],
            "reset_seed": b_case["reset_seed"],
            "native_valid": True,
            "exposed_in_revision": exposed,
            "baseline_success": b_ok,
            "revised_success": r_ok,
            "baseline_score_100": b_sc,
            "revised_score_100": r_sc,
            "baseline_disposition": b_trace["disposition"],
            "revised_disposition": r_trace["disposition"],
            "baseline_ticks": b_trace["control_ticks"],
            "revised_ticks": r_trace["control_ticks"],
            "baseline_trace_sha256": b_trace["trace_sha256"],
            "revised_trace_sha256": r_trace["trace_sha256"],
        }

        if assist_map is not None:
            a_case = assist_map[cid]
            if _case_identity_tuple(a_case) != b_id:
                raise ValueError(f"Case {cid}: identity/contract drift on assisted arm")
            if a_case.get("interrupted_error"):
                assisted_incomplete.append({"case_id": cid, "error": a_case["interrupted_error"]})
                row["assisted"] = {"status": "incomplete_or_unknown", "error": a_case["interrupted_error"]}
            else:
                a_trace = _resolve_case_trace(a_case, evidence_source=evidence_source, score_scale=score_scale)
                a_ctrl = a_trace.get("controller")
                if a_ctrl is not None and a_ctrl.get("student") is not None:
                    raise ValueError(f"Case {cid}: VLA/student provenance forbidden on assisted arm")
                a_ok, a_sc = resolve_verdict("assisted", a_case, a_trace)
                if a_ok is None:
                    assisted_incomplete.append({"case_id": cid, "error": "missing_native_verdict"})
                elif a_ok is True:
                    assisted_successes += 1
                if a_ok is True and not b_ok:
                    assisted_recovered.append(cid)
                elif a_ok is False and b_ok:
                    assisted_lost.append(cid)
                if a_sc is not None:
                    assisted_scores.append(a_sc)
                assisted_recovery_calls += a_trace["recovery_calls_used"]
                assisted_undos += len(a_trace["handback_undos"])
                row["assisted"] = {
                    "success": a_ok,
                    "score_100": a_sc,
                    "recovery_calls_used": a_trace["recovery_calls_used"],
                    "corrections_undone_after_handback": len(a_trace["handback_undos"]),
                    "trace_sha256": a_trace["trace_sha256"],
                }

        per_case.append(row)

    scored_cases = len(both_succeeded) + len(both_failed) + len(failures_recovered) + len(baseline_successes_lost)
    base_successes = len(both_succeeded) + len(baseline_successes_lost)
    rev_successes = len(both_succeeded) + len(failures_recovered)
    base_sr_pct = (100.0 * base_successes / scored_cases) if scored_cases else None
    rev_sr_pct = (100.0 * rev_successes / scored_cases) if scored_cases else None
    sr_delta_pct = (rev_sr_pct - base_sr_pct) if (base_sr_pct is not None and rev_sr_pct is not None) else None

    base_mean_score = (sum(base_scores) / len(base_scores)) if len(base_scores) == scored_cases and scored_cases else None
    rev_mean_score = (sum(rev_scores) / len(rev_scores)) if len(rev_scores) == scored_cases and scored_cases else None
    score_delta = (
        (rev_mean_score - base_mean_score)
        if (base_mean_score is not None and rev_mean_score is not None)
        else None
    )

    rejection_reasons: list[str] = []
    if scored_cases == 0:
        rejection_reasons.append("no_scored_cases")
    if incomplete_cases:
        rejection_reasons.append(f"incomplete_or_unknown_outcomes({len(incomplete_cases)})")
    if forbid_exposed_cases and exposed_ids:
        rejection_reasons.append(f"exposed_development_case_in_eval({len(exposed_ids)})")
    if revised_skill_sha == baseline_skill_sha:
        rejection_reasons.append("no_policy_change")
    if require_zero_regressions and baseline_successes_lost:
        rejection_reasons.append(f"baseline_successes_lost({len(baseline_successes_lost)})")
    if require_success_gain:
        improved_success = len(failures_recovered) > len(baseline_successes_lost)
        improved_score_only = allow_score_only_gain and score_delta is not None and score_delta > 0.0
        if not improved_success and not improved_score_only:
            rejection_reasons.append("no_verified_improvement")

    accepted = len(rejection_reasons) == 0

    summary: dict[str, Any] = {
        "evidence_source": evidence_source,
        "assistance_disabled": True,
        "baseline_skill_sha256": baseline_skill_sha,
        "revised_skill_sha256": revised_skill_sha,
        "total_cases": len(base_map),
        "excluded_native_invalid_cases": excluded_invalid_ids,
        "scored_cases": scored_cases,
        "incomplete_cases": incomplete_cases,
        "exposed_case_ids": exposed_ids,
        "baseline_successes": base_successes,
        "revised_successes": rev_successes,
        "baseline_sr_pct": base_sr_pct,
        "revised_sr_pct": rev_sr_pct,
        "sr_delta_pct": sr_delta_pct,
        "baseline_mean_score_100": base_mean_score,
        "revised_mean_score_100": rev_mean_score,
        "score_delta_100": score_delta,
        "failures_recovered": failures_recovered,
        "baseline_successes_lost": baseline_successes_lost,
        "both_succeeded": both_succeeded,
        "both_failed": both_failed,
        "baseline_corrections_undone_after_handback": base_undos,
        "revised_corrections_undone_after_handback": rev_undos,
        "baseline_control_ticks": base_ticks,
        "revised_control_ticks": rev_ticks,
        "baseline_abstentions": base_abstentions,
        "revised_abstentions": rev_abstentions,
        "baseline_zero_progress": base_zero_progress,
        "revised_zero_progress": rev_zero_progress,
        "baseline_model_calls": 0,
        "revised_model_calls": 0,
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "frozen_winner_sha256": revised_skill_sha if accepted else baseline_skill_sha,
        "certification_disclaimer": certification_disclaimer_for(evidence_source),
        "cases": per_case,
    }
    if assist_map is not None:
        assisted_complete = len(assisted_incomplete) == 0 and scored_cases > 0
        summary["assisted_comparison"] = {
            "successes": assisted_successes,
            "incomplete_cases": assisted_incomplete,
            "sr_pct": (100.0 * assisted_successes / scored_cases) if assisted_complete else None,
            "mean_score_100": (
                sum(assisted_scores) / len(assisted_scores)
                if assisted_complete and len(assisted_scores) == scored_cases
                else None
            ),
            "failures_recovered_vs_baseline": assisted_recovered,
            "baseline_successes_lost_vs_baseline": assisted_lost,
            "recovery_calls_used": assisted_recovery_calls,
            "corrections_undone_after_handback": assisted_undos,
        }
    return summary


def run_paired_gate(
    cases: Sequence[Mapping[str, Any]],
    host_factory: Callable[[Mapping[str, Any], str], Any],
    baseline_source: str,
    revised_source: str,
    output: Path,
    *,
    evidence_source: str,
    review_budget: int,
    head_axes: Mapping[str, Any] | None = None,
    exposed_cases: Sequence[Mapping[str, Any]] = (),
    forbid_exposed_cases: bool = False,
    assisted_recovery_calls: int = 0,
    recovery_reviewer: Callable[..., dict[str, Any]] | None = None,
    require_zero_regressions: bool = True,
    require_success_gain: bool = True,
    allow_score_only_gain: bool = False,
    score_scale: float = 100.0,
    simulator_output: Callable[[Mapping[str, Any], str], Path] | None = None,
) -> dict[str, Any]:
    """Execute frozen baseline and revised skills via `eef_development.collect` and gate promotion.

    Never retries a host dispatch exception (unknown physical/simulator outcome);
    marks the case incomplete and fails closed at the regression gate.
    """
    _validate_evidence_source(evidence_source)
    if type(review_budget) is not int or review_budget < 1:
        raise ValueError("review_budget must be a positive integer")
    if assisted_recovery_calls < 0:
        raise ValueError("assisted_recovery_calls must be non-negative")
    if assisted_recovery_calls > 0 and recovery_reviewer is None:
        raise ValueError("assisted_recovery_calls > 0 requires recovery_reviewer")

    base_frozen = FrozenSkill(baseline_source, recovery_calls=0)
    rev_frozen = FrozenSkill(revised_source, recovery_calls=0)

    out_dir = Path(output).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    def run_arm(
        arm_name: str,
        source: str,
        skill_sha: str,
        *,
        recovery_calls: int = 0,
    ) -> list[dict[str, Any]]:
        arm_dir = out_dir / arm_name
        arm_dir.mkdir()
        records: list[dict[str, Any]] = []
        for case in cases:
            cid = str(case["case_id"])
            base_meta = {
                "case_id": cid,
                "task": case["task"],
                "split": case["split"],
                "layout_id": case["layout_id"],
                "layout_sha256": case["layout_sha256"],
                "reset_seed": case["reset_seed"],
                "step_budget": case["step_budget"],
                "host_contract_sha256": case["host_contract_sha256"],
                "evidence_source": evidence_source,
                "native_valid": bool(case.get("native_valid", True)),
                "skill_sha256": skill_sha,
            }
            if not base_meta["native_valid"]:
                records.append(base_meta)
                continue

            case_root = arm_dir / cid
            case_root.mkdir()
            save_new(
                case_root / "controller.json",
                {
                    "task": case["task"],
                    "layout": case["layout_id"],
                    "mode": "frozen_replay",
                    "skill_sha256": skill_sha,
                    "correction_adapter_sha256": hashlib.sha256(
                        Path(__file__).with_name("eef_correction.py").read_bytes()
                    ).hexdigest(),
                    "native_client": "GPTOnlyTools",
                    "student": None,
                    "recovery_calls": recovery_calls,
                    "review_budget": review_budget,
                    "nominal_head_axes": dict(head_axes) if head_axes is not None else None,
                    "reviewer_model": DEFAULT_MODEL if recovery_calls > 0 else None,
                    "reviewer_reasoning_effort": DEFAULT_REASONING_EFFORT if recovery_calls > 0 else None,
                },
            )
            reviewer = FrozenSkill(
                source,
                recovery_calls=recovery_calls,
                **({"recovery": recovery_reviewer} if recovery_calls > 0 else {}),
            )
            host = host_factory(case, arm_name)
            try:
                collect(host, case_root / "trax", review_budget, head_axes=head_axes, reviewer=reviewer)
                if simulator_output is not None:
                    from .native_outcome import archive
                    archive(case_root, simulator_output(case, arm_name))
            except Exception as exc:  # noqa: BLE001
                records.append({**base_meta, "trace_path": str(case_root), "interrupted_error": f"{type(exc).__name__}: {exc}"})
                continue
            finally:
                close_fn = getattr(host, "close", None)
                if callable(close_fn):
                    close_fn()
            records.append({**base_meta, "trace_path": str(case_root)})
        return records

    base_records = run_arm("baseline_frozen", baseline_source, base_frozen.digest, recovery_calls=0)
    rev_records = run_arm("revised_frozen", revised_source, rev_frozen.digest, recovery_calls=0)
    assist_records = (
        run_arm("baseline_assisted", baseline_source, base_frozen.digest, recovery_calls=assisted_recovery_calls)
        if assisted_recovery_calls > 0
        else None
    )

    report = compare_paired(
        base_records,
        rev_records,
        evidence_source=evidence_source,
        assisted_cases=assist_records,
        exposed_cases=exposed_cases,
        forbid_exposed_cases=forbid_exposed_cases,
        require_zero_regressions=require_zero_regressions,
        require_success_gain=require_success_gain,
        allow_score_only_gain=allow_score_only_gain,
        score_scale=score_scale,
    )
    save_new(out_dir / "paired_gate.json", report)
    return report


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-traces", help="Validate and summarize development trace directories")
    p_inspect.add_argument("traces", nargs="+", type=Path)
    p_inspect.add_argument("--evidence-source", choices=sorted(VALID_EVIDENCE_SOURCES), default="simulator")
    p_inspect.add_argument("--score-scale", type=float, default=100.0)

    p_rev = sub.add_parser("revise", help="Revise a frozen EEF skill from development traces via Codex CLI")
    p_rev.add_argument("--baseline", required=True, type=Path)
    p_rev.add_argument("--traces", required=True, nargs="+", type=Path)
    p_rev.add_argument("--output", required=True, type=Path)
    p_rev.add_argument("--evidence-source", required=True, choices=sorted(VALID_EVIDENCE_SOURCES))
    p_rev.add_argument("--head-axes", type=Path)
    p_rev.add_argument("--max-drafts", type=int, default=2)
    p_rev.add_argument("--model", default=DEFAULT_MODEL)
    p_rev.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    p_rev.add_argument("--score-scale", type=float, default=100.0)

    p_gate = sub.add_parser("gate", help="Run paired unassisted regression gate on pre-collected case manifests")
    p_gate.add_argument("--baseline-manifest", required=True, type=Path)
    p_gate.add_argument("--revised-manifest", required=True, type=Path)
    p_gate.add_argument("--assisted-manifest", type=Path)
    p_gate.add_argument("--revision", type=Path, help="Optional revision.json to check exposed development cases")
    p_gate.add_argument("--output", required=True, type=Path)
    p_gate.add_argument("--evidence-source", required=True, choices=sorted(VALID_EVIDENCE_SOURCES))
    p_gate.add_argument("--forbid-exposed-cases", action="store_true")
    p_gate.add_argument("--allow-score-only-gain", action="store_true")
    p_gate.add_argument("--score-scale", type=float, default=100.0)

    args = parser.parse_args(argv)
    if args.command == "inspect-traces":
        summaries = [
            _summarize_trace_for_prompt(
                load_trace(p, evidence_source=args.evidence_source, score_scale=args.score_scale)
            )
            for p in args.traces
        ]
        print(json.dumps(summaries, indent=2, allow_nan=False))
        return 0

    if args.command == "revise":
        axes = json.loads(args.head_axes.read_text(encoding="utf-8")) if args.head_axes else None
        result = revise_skill(
            args.baseline.read_text(encoding="utf-8"),
            args.traces,
            args.output,
            evidence_source=args.evidence_source,
            head_axes=axes,
            max_drafts=args.max_drafts,
            score_scale=args.score_scale,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
        print(json.dumps({k: result[k] for k in ("status", "baseline_sha256", "candidate_sha256", "changed", "draft_attempts")}, indent=2))
        return 0 if result["status"] == "unverified_draft_awaiting_paired_eval" else 1

    if args.command == "gate":
        base_cases = json.loads(args.baseline_manifest.read_text(encoding="utf-8"))
        rev_cases = json.loads(args.revised_manifest.read_text(encoding="utf-8"))
        assist_cases = (
            json.loads(args.assisted_manifest.read_text(encoding="utf-8"))
            if args.assisted_manifest
            else None
        )
        exposed = (
            json.loads(args.revision.read_text(encoding="utf-8")).get("exposed_cases", [])
            if args.revision
            else []
        )
        report = compare_paired(
            base_cases,
            rev_cases,
            evidence_source=args.evidence_source,
            assisted_cases=assist_cases,
            exposed_cases=exposed,
            forbid_exposed_cases=args.forbid_exposed_cases,
            allow_score_only_gain=args.allow_score_only_gain,
            score_scale=args.score_scale,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_new(args.output, report)
        print(
            json.dumps(
                {
                    "accepted": report["accepted"],
                    "rejection_reasons": report["rejection_reasons"],
                    "baseline_sr_pct": report["baseline_sr_pct"],
                    "revised_sr_pct": report["revised_sr_pct"],
                    "failures_recovered": report["failures_recovered"],
                    "baseline_successes_lost": report["baseline_successes_lost"],
                },
                indent=2,
            )
        )
        return 0 if report["accepted"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
