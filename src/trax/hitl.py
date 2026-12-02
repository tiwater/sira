"""Governed Human-in-the-Loop (HITL) takeover, handback, and correction distillation.

Preserves TRAX's three-owner separation during live execution interventions:
1. Perception Owner owns observed entities, appearances, and scene revisions (`step_seq`);
   operator clicks highlight observed entities without fabricating hidden scene truth.
2. Host Actuation Owner owns exclusive control arbitration (`control_owner` in
   `{"policy", "operator"}`), physical stop/hold confirmation (`request_takeover`),
   bounded target pick / manual teleop primitives, and `return_control` receipt checks.
   Local cancellation or thread suspension alone never claims the robot has stopped.
3. TRAX Governance owns pre-dispatch pause gates, SQLite WAL intent journaling across
   policy and operator actions, atomic `CorrectionRecord` capture, three-way semantic
   disposition (`skill_defect`, `order_override`, `clarification_needed`), and zero-
   intervention regression gating (`requires_unassisted_replay=True`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from .attribution import classify_mcp_execution
from .contracts import digest
from .journal import Journal
from .mcp_protocol import MCPClient
from .probing import analyze_policy_subroutines
from .regression import RegressionSuite
from .sandbox import (
    CancellationToken,
    ExecutionAbortedError,
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)
from .self_audit import profile_mcp_trace
from .teaching import ClarificationRequest

DISPOSITION_SKILL_DEFECT = "skill_defect"
DISPOSITION_ORDER_OVERRIDE = "order_override"
DISPOSITION_CLARIFICATION_NEEDED = "clarification_needed"
VALID_DISPOSITIONS = (
    DISPOSITION_SKILL_DEFECT,
    DISPOSITION_ORDER_OVERRIDE,
    DISPOSITION_CLARIFICATION_NEEDED,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class _HandbackSupersedeError(ExecutionAbortedError):
    """Internal control-flow signal terminating a superseded policy prefix on handback."""

    def __init__(self, mode: str, destination_zone: str | None = None) -> None:
        super().__init__(mode)
        self.mode = mode
        self.destination_zone = destination_zone


def extract_object_xy(obj: Mapping[str, Any]) -> tuple[float, float] | None:
    """Extract 2D world XY coordinates in meters from a host or MCP scene object."""
    for key in ("world_m", "center_world_m", "world", "center_xy_m"):
        val = obj.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) >= 2:
            try:
                return (float(val[0]), float(val[1]))
            except (TypeError, ValueError):
                continue
    return None


def extract_object_xyz(obj: Mapping[str, Any], default_z: float = 1.035) -> list[float] | None:
    """Extract 3D world XYZ coordinates in meters from a host or MCP scene object."""
    for key in ("world_m", "center_world_m", "world"):
        val = obj.get(key)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) >= 3:
            try:
                return [round(float(val[0]), 4), round(float(val[1]), 4), round(float(val[2]), 4)]
            except (TypeError, ValueError):
                continue
    xy = extract_object_xy(obj)
    if xy is not None:
        return [round(xy[0], 4), round(xy[1], 4), round(float(default_z), 4)]
    return None


def infer_proposed_target_object(
    call_args: Mapping[str, Any],
    scene: Mapping[str, Any] | None,
    *,
    max_xy_radius_m: float = 0.085,
) -> str | None:
    """Identify which observed object a proposed MCP actuation call is targeting, if any."""
    for key in ("object_id", "entity_id", "target_id", "cup_id"):
        explicit = call_args.get(key)
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()

    if not isinstance(scene, Mapping):
        return None
    objs = scene.get("objects")
    if not isinstance(objs, Sequence) or isinstance(objs, (str, bytes)):
        return None

    tx = call_args.get("x")
    ty = call_args.get("y")
    if tx is None or ty is None:
        tw = call_args.get("target_world") or call_args.get("target_xyz_m")
        if isinstance(tw, Sequence) and not isinstance(tw, (str, bytes)) and len(tw) >= 2:
            tx, ty = tw[0], tw[1]
    if tx is None or ty is None:
        return None
    try:
        fx, fy = float(tx), float(ty)
    except (TypeError, ValueError):
        return None

    best_id: str | None = None
    best_dist = float(max_xy_radius_m)
    for raw in objs:
        if not isinstance(raw, Mapping):
            continue
        oid = str(raw.get("id") or raw.get("object_id") or "").strip()
        xy = extract_object_xy(raw)
        if not oid or xy is None:
            continue
        dist = math.hypot(fx - xy[0], fy - xy[1])
        if dist <= best_dist:
            best_dist = dist
            best_id = oid
    return best_id


def detect_unobservable_distinction(
    scene: Mapping[str, Any] | None,
    candidate_ids: Sequence[str] | None = None,
) -> bool:
    """Return True when multiple candidate objects share identical observable features."""
    if not isinstance(scene, Mapping):
        return False
    if bool(scene.get("ambiguous_targets")):
        return True
    raw_objs = scene.get("objects")
    if not isinstance(raw_objs, Sequence) or isinstance(raw_objs, (str, bytes)):
        return False
    allowed = {str(cid) for cid in candidate_ids} if candidate_ids else None
    appearances: list[str] = []
    for obj in raw_objs:
        if not isinstance(obj, Mapping):
            continue
        oid = str(obj.get("id") or obj.get("object_id") or "").strip()
        if not oid or (allowed is not None and oid not in allowed):
            continue
        if bool(obj.get("observable_ambiguous")):
            return True
        # Observable descriptor excludes internal physics IDs when appearance/semantic_class is present
        obs_sig = str(
            obj.get("observable_class")
            or obj.get("appearance")
            or obj.get("semantic_class")
            or obj.get("label")
            or oid
        ).strip().lower()
        appearances.append(obs_sig)
    return len(appearances) >= 2 and len(set(appearances)) == 1


def infer_expected_target_from_instruction(
    task_instruction: str,
    task_id: str,
    scene: Mapping[str, Any] | None,
) -> str | None:
    """Match a unique observed object referenced by `task_instruction` or `task_id`."""
    if not isinstance(scene, Mapping):
        return None
    raw_objs = scene.get("objects")
    if not isinstance(raw_objs, Sequence) or isinstance(raw_objs, (str, bytes)):
        return None
    haystack = f"{task_id} {task_instruction}".lower()
    matched: list[str] = []
    for obj in raw_objs:
        if not isinstance(obj, Mapping):
            continue
        oid = str(obj.get("id") or obj.get("object_id") or "").strip()
        if not oid:
            continue
        oid_low = oid.lower()
        if oid_low in haystack:
            matched.append(oid)
            continue
        tokens = [t for t in re.split(r"[^a-z0-9]+", oid_low) if len(t) >= 3 and t not in ("obj", "object", "cylinder", "item")]
        if tokens and any(re.search(rf"\b{re.escape(tok)}\b", haystack) for tok in tokens):
            matched.append(oid)
    unique = list(dict.fromkeys(matched))
    return unique[0] if len(unique) == 1 else None


def infer_destination_zone(
    task_instruction: str,
    task_id: str,
    scene: Mapping[str, Any] | None,
) -> str | None:
    """Infer target placement zone name from instruction/task_id against observed `scene['zones']`."""
    if not isinstance(scene, Mapping):
        return None
    zones = scene.get("zones")
    if not isinstance(zones, Mapping) or not zones:
        return None
    haystack = f"{task_id} {task_instruction}".lower()
    if "lift" in haystack and "place" not in haystack and "zone" not in haystack and "pad" not in haystack:
        return None
    for z_name in zones:
        if str(z_name).lower() in haystack:
            return str(z_name)
    if "place" in haystack or "zone" in haystack:
        if "target_zone_a" in zones:
            return "target_zone_a"
        return str(next(iter(zones.keys())))
    return None


@dataclass(frozen=True)
class CorrectionRecord:
    """Durable record linking pre-intervention observation, policy proposal, operator change, and verified outcome."""

    correction_id: str
    captured_at_utc: str
    embodiment_id: str
    evidence_source: str
    task_id: str
    task_instruction: str
    expected_target_id: str | None
    policy_id: str
    policy_sha256: str
    policy_source: str
    pre_intervention: Mapping[str, Any]
    intervention: Mapping[str, Any]
    post_intervention: Mapping[str, Any]
    disposition: str
    clarification_request: Mapping[str, Any] | None = None
    regression_case_id: str | None = None
    resolved: bool = False
    resolved_by_sha256: str | None = None
    resolved_at_utc: str | None = None
    verification_summary: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "correction_id": self.correction_id,
            "captured_at_utc": self.captured_at_utc,
            "embodiment_id": self.embodiment_id,
            "evidence_source": self.evidence_source,
            "task_id": self.task_id,
            "task_instruction": self.task_instruction,
            "expected_target_id": self.expected_target_id,
            "policy_id": self.policy_id,
            "policy_sha256": self.policy_sha256,
            "policy_source": self.policy_source,
            "pre_intervention": dict(self.pre_intervention),
            "intervention": dict(self.intervention),
            "post_intervention": dict(self.post_intervention),
            "disposition": self.disposition,
            "clarification_request": dict(self.clarification_request) if self.clarification_request else None,
            "regression_case_id": self.regression_case_id,
            "resolved": bool(self.resolved),
            "resolved_by_sha256": self.resolved_by_sha256,
            "resolved_at_utc": self.resolved_at_utc,
            "verification_summary": dict(self.verification_summary) if self.verification_summary else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CorrectionRecord:
        return cls(
            correction_id=str(data["correction_id"]),
            captured_at_utc=str(data["captured_at_utc"]),
            embodiment_id=str(data.get("embodiment_id", "unknown")),
            evidence_source=str(data.get("evidence_source", "unknown")),
            task_id=str(data.get("task_id", "default")),
            task_instruction=str(data.get("task_instruction", "")),
            expected_target_id=str(data["expected_target_id"]) if data.get("expected_target_id") else None,
            policy_id=str(data.get("policy_id", "policy")),
            policy_sha256=str(data.get("policy_sha256", "")),
            policy_source=str(data.get("policy_source", "")),
            pre_intervention=dict(data.get("pre_intervention") or {}),
            intervention=dict(data.get("intervention") or {}),
            post_intervention=dict(data.get("post_intervention") or {}),
            disposition=str(data.get("disposition", DISPOSITION_SKILL_DEFECT)),
            clarification_request=dict(data["clarification_request"]) if data.get("clarification_request") else None,
            regression_case_id=str(data["regression_case_id"]) if data.get("regression_case_id") else None,
            resolved=bool(data.get("resolved", False)),
            resolved_by_sha256=str(data["resolved_by_sha256"]) if data.get("resolved_by_sha256") else None,
            resolved_at_utc=str(data["resolved_at_utc"]) if data.get("resolved_at_utc") else None,
            verification_summary=dict(data["verification_summary"]) if data.get("verification_summary") else None,
        )


class CorrectionStore:
    """Atomic JSON store for captured HITL `CorrectionRecord` artifacts."""

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.dir = self.workspace_dir / "recordings" / "corrections"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path_for(self, correction_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(correction_id).strip())
        return self.dir / f"{safe}.json"

    def save(self, record: CorrectionRecord) -> CorrectionRecord:
        with self._lock:
            _write_json_atomic(self._path_for(record.correction_id), record.to_dict())
        return record

    def get(self, correction_id: str) -> CorrectionRecord | None:
        path = self._path_for(correction_id)
        if not path.is_file():
            return None
        try:
            return CorrectionRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            return None

    def list_records(
        self,
        *,
        embodiment_id: str | None = None,
        task_id: str | None = None,
        unresolved_only: bool = False,
        limit: int = 50,
    ) -> list[CorrectionRecord]:
        with self._lock:
            if not self.dir.is_dir():
                return []
            items: list[CorrectionRecord] = []
            for path in sorted(self.dir.glob("*.json")):
                try:
                    rec = CorrectionRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError, KeyError):
                    continue
                if embodiment_id and rec.embodiment_id != embodiment_id:
                    continue
                if task_id and rec.task_id != task_id:
                    continue
                if unresolved_only and rec.resolved:
                    continue
                items.append(rec)
            items.sort(key=lambda r: r.captured_at_utc, reverse=True)
            return items[:limit]

    def update_disposition(
        self,
        correction_id: str,
        disposition: str,
        *,
        operator_note: str | None = None,
        regression_suite: RegressionSuite | None = None,
    ) -> CorrectionRecord:
        if disposition not in VALID_DISPOSITIONS:
            raise ValueError(f"Unsupported disposition {disposition!r}; expected one of {VALID_DISPOSITIONS}")
        with self._lock:
            rec = self.get(correction_id)
            if rec is None:
                raise KeyError(f"Unknown correction_id: {correction_id}")
            interv = dict(rec.intervention)
            if operator_note is not None:
                interv["operator_note"] = str(operator_note).strip()
            clar_dict = dict(rec.clarification_request) if rec.clarification_request else None
            reg_id = rec.regression_case_id

            if disposition == DISPOSITION_CLARIFICATION_NEEDED and clar_dict is None:
                objs = ((rec.pre_intervention.get("scene_before") or {}).get("objects") or [])
                opts = tuple(str(o.get("id") or o.get("object_id")) for o in objs if isinstance(o, Mapping) and (o.get("id") or o.get("object_id")))
                clar = ClarificationRequest(
                    request_id=f"clar-{uuid4().hex[:8]}",
                    reason="unobservable_target_distinction",
                    question=f"Multiple objects match task '{rec.task_id}' without observable distinction; which object should be selected?",
                    required_kind="object_binding",
                    blocking=True,
                )
                clar_dict = {**clar.to_dict(), "options": list(opts or ("abort_and_escalate",)), "authoritative_scene_state": False}
            elif disposition == DISPOSITION_ORDER_OVERRIDE:
                # Order-scoped preference changes do NOT create skill regression defects.
                reg_id = None
            elif disposition == DISPOSITION_SKILL_DEFECT and regression_suite is not None and not reg_id:
                reg_case = mint_regression_from_correction(rec, regression_suite)
                if reg_case is not None:
                    reg_id = reg_case.case_id

            updated = CorrectionRecord(
                correction_id=rec.correction_id,
                captured_at_utc=rec.captured_at_utc,
                embodiment_id=rec.embodiment_id,
                evidence_source=rec.evidence_source,
                task_id=rec.task_id,
                task_instruction=rec.task_instruction,
                expected_target_id=rec.expected_target_id,
                policy_id=rec.policy_id,
                policy_sha256=rec.policy_sha256,
                policy_source=rec.policy_source,
                pre_intervention=rec.pre_intervention,
                intervention=interv,
                post_intervention=rec.post_intervention,
                disposition=disposition,
                clarification_request=clar_dict,
                regression_case_id=reg_id,
                resolved=False if disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_CLARIFICATION_NEEDED) else True,
                resolved_by_sha256=None,
                resolved_at_utc=_utc_now() if disposition == DISPOSITION_ORDER_OVERRIDE else None,
                verification_summary=rec.verification_summary,
            )
            return self.save(updated)

    def mark_resolved(
        self,
        correction_id: str,
        *,
        resolved_by_sha256: str,
        verification_summary: Mapping[str, Any],
    ) -> CorrectionRecord | None:
        with self._lock:
            rec = self.get(correction_id)
            if rec is None:
                return None
            updated = CorrectionRecord(
                correction_id=rec.correction_id,
                captured_at_utc=rec.captured_at_utc,
                embodiment_id=rec.embodiment_id,
                evidence_source=rec.evidence_source,
                task_id=rec.task_id,
                task_instruction=rec.task_instruction,
                expected_target_id=rec.expected_target_id,
                policy_id=rec.policy_id,
                policy_sha256=rec.policy_sha256,
                policy_source=rec.policy_source,
                pre_intervention=rec.pre_intervention,
                intervention=rec.intervention,
                post_intervention=rec.post_intervention,
                disposition=rec.disposition,
                clarification_request=rec.clarification_request,
                regression_case_id=rec.regression_case_id,
                resolved=True,
                resolved_by_sha256=str(resolved_by_sha256),
                resolved_at_utc=_utc_now(),
                verification_summary=dict(verification_summary),
            )
            return self.save(updated)

    def render_prompt_corrections_block(
        self,
        *,
        embodiment_id: str,
        task_id: str | None = None,
        max_records: int = 5,
    ) -> str:
        """Render unresolved skill-defect and clarification HITL records for offline compilation."""
        records = [
            r
            for r in self.list_records(embodiment_id=embodiment_id, unresolved_only=True, limit=25)
            if r.disposition in (DISPOSITION_SKILL_DEFECT, DISPOSITION_CLARIFICATION_NEEDED)
            and (task_id is None or r.task_id == task_id or r.disposition == DISPOSITION_SKILL_DEFECT)
        ][:max_records]
        if not records:
            return ""
        lines = [
            "HUMAN-IN-THE-LOOP OPERATOR CORRECTIONS (MUST BE SATISFIED UNAIDED WITH 0 INTERVENTIONS):",
        ]
        for idx, rec in enumerate(records, start=1):
            prop = rec.pre_intervention.get("proposed_call") or {}
            scene_objs = ((rec.pre_intervention.get("scene_before") or {}).get("objects") or [])
            interv = rec.intervention
            post = rec.post_intervention
            lines.append(
                f"{idx}. [{rec.correction_id}] task_id=`{rec.task_id}` | disposition=`{rec.disposition}` | "
                f"instruction={json.dumps(rec.task_instruction, ensure_ascii=False)}"
            )
            lines.append(f"   - Pre-intervention scene objects: {json.dumps(scene_objs, ensure_ascii=False)}")
            lines.append(
                f"   - Defective policy proposed: tool=`{prop.get('tool')}` args={json.dumps(prop.get('arguments') or {}, ensure_ascii=False)} "
                f"(inferred_target=`{prop.get('inferred_target_id')}`)"
            )
            if rec.disposition == DISPOSITION_CLARIFICATION_NEEDED:
                lines.append(
                    "   - Required learned behavior: Candidate objects have NO observable distinction in the scene. "
                    "Do NOT guess; check whether candidate objects are observably distinguishable and return "
                    "`{'status': 'clarification_required', 'reason': 'unobservable_target_distinction', 'candidates': [...]}` "
                    "(or invoke `request_operator_confirmation` if available in `tools/list`)."
                )
            else:
                lines.append(
                    f"   - Operator intervention ({interv.get('mode')}): selected/grasped `{interv.get('selected_target_id') or interv.get('grasped_object_id')}` "
                    f"(verified_hold={interv.get('verified_hold')}), then completed task verify={json.dumps(post.get('verify_result') or {}, ensure_ascii=False)}."
                )
                lines.append(
                    "   - Generalization rule: Resolve the intended object dynamically by its `id` / observable features from live "
                    "`get_scene_objects()` and `params.get('task_id')` / `params.get('target_object_id')` — NEVER hardcode tabletop "
                    "XY coordinates from the snapshot above because object positions move and swap across runs, and preserve "
                    "previously passing behavior for other `task_id` targets!"
                )
        return "\n".join(lines)


def mint_regression_from_correction(
    record: CorrectionRecord,
    suite: RegressionSuite,
) -> Any:
    """Register a repeatable `skill_defect` correction in `RegressionSuite` requiring 0 interventions."""
    if record.disposition != DISPOSITION_SKILL_DEFECT:
        return None
    scene_before = record.pre_intervention.get("scene_before") or {}
    objs = scene_before.get("objects") or []
    obj_xys: list[tuple[float, float]] = []
    for o in objs:
        if isinstance(o, Mapping):
            xy = extract_object_xy(o)
            if xy is not None:
                obj_xys.append(xy)
    cup_a = obj_xys[0] if len(obj_xys) >= 1 else None
    cup_b = obj_xys[1] if len(obj_xys) >= 2 else None
    trial = {
        "trial_id": record.correction_id,
        "task_passed": bool(record.post_intervention.get("job_passed", True)),
        "human_interventions": 1,
        "evidence_source": record.evidence_source,
    }
    ctx: dict[str, Any] = {
        "preset": "sim_dual_cup" if len(obj_xys) >= 2 else str(record.task_id),
        "label": f"HITL Correction ({record.task_id}: expected {record.intervention.get('selected_target_id') or record.expected_target_id})",
        "expect_status": "completed",
    }
    if cup_a is not None:
        ctx["cup_a_xy"] = list(cup_a)
    if cup_b is not None:
        ctx["cup_b_xy"] = list(cup_b)
    return suite.capture_failure(
        trial,
        scenario_context=ctx,
        notes=f"Operator intervened ({record.intervention.get('mode')}) on {record.task_id}: policy proposed {record.pre_intervention.get('proposed_call', {}).get('inferred_target_id')}, operator selected {record.intervention.get('selected_target_id') or record.intervention.get('grasped_object_id')}.",
    )


class HITLSessionController:
    """Coordinates live governed policy execution, host-confirmed takeover, dual operator controls, and handback."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        driver_getter: Callable[[], Any],
        mcp_client_factory: Callable[[], tuple[MCPClient, str]],
        regression_suite_path: str | Path | None = None,
        on_wire: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self._driver_getter = driver_getter
        self._mcp_client_factory = mcp_client_factory
        self._on_wire = on_wire
        self._journal_path = self.workspace_dir / "runtime" / "agent_journal.sqlite"
        self.corrections = CorrectionStore(self.workspace_dir)
        self.regression_suite = RegressionSuite(
            Path(regression_suite_path)
            if regression_suite_path is not None
            else (self.workspace_dir / "runtime" / "regression_suite.json")
        )

        self._cond = threading.Condition()
        self._worker_thread: threading.Thread | None = None
        self._cancel_token: CancellationToken | None = None

        self._state: str = "idle"
        self._job_id: str | None = None
        self._task_id: str = "pick_green_and_place_zone"
        self._task_instruction: str = ""
        self._seed: int = 0
        self._policy_id: str = ""
        self._policy_source: str = ""
        self._policy_sha256: str = ""
        self._embodiment_id: str = ""
        self._evidence_source: str = "simulator"

        self._step_delay_ms: int = 0
        self._pause_before_actuation: bool = False
        self._takeover_requested: bool = False
        self._takeover_reason: str = ""
        self._takeover_id: str | None = None
        self._host_authority: dict[str, Any] = {"control_owner": "policy", "stopped": False}

        self._pending_proposal: dict[str, Any] | None = None
        self._scene_before_takeover: dict[str, Any] | None = None
        self._robot_before_takeover: dict[str, Any] | None = None
        self._trace_before_takeover: list[dict[str, Any]] = []

        self._selected_target: dict[str, Any] | None = None
        self._operator_actions: list[dict[str, Any]] = []
        self._intervention_mode: str | None = None
        self._verified_hold: bool = False
        self._grasped_object_id: str | None = None
        self._human_interventions: int = 0
        self._pending_disposition: str | None = None
        self._pending_operator_note: str = ""
        self._handback_signal: _HandbackSupersedeError | None = None
        self._resume_policy_in_place: bool = False

        self._live_trace: list[dict[str, Any]] = []
        self._journal_entries: list[dict[str, Any]] = []
        self._last_error: str | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_correction_id: str | None = None

    def _read_live_mcp_scene_and_robot(self, client: MCPClient, tool_names: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        robot: dict[str, Any] = {}
        scene: dict[str, Any] = {}
        if "get_robot_state" in tool_names:
            _, r_resp, _ = client.rpc("tools/call", {"name": "get_robot_state", "arguments": {}})
            sc = (r_resp.get("result") or {}).get("structuredContent")
            if isinstance(sc, Mapping):
                robot = dict(sc)
        if "get_scene_objects" in tool_names:
            _, s_resp, _ = client.rpc("tools/call", {"name": "get_scene_objects", "arguments": {}})
            sc = (s_resp.get("result") or {}).get("structuredContent")
            if isinstance(sc, Mapping):
                scene = dict(sc)
        elif "observe_scene" in tool_names:
            _, o_resp, _ = client.rpc("tools/call", {"name": "observe_scene", "arguments": {}})
            sc = (o_resp.get("result") or {}).get("structuredContent")
            if isinstance(sc, Mapping):
                scene = dict(sc)
        return robot, scene

    def _infer_active_subroutine(self, tool_name: str) -> str:
        sub = analyze_policy_subroutines(self._policy_source, failure_codes=())
        funcs = sub.get("functions") or []
        for fn in funcs:
            if isinstance(fn, Mapping) and tool_name in (fn.get("mcp_calls") or []):
                return str(fn.get("name") or "run_policy")
        return "run_policy"

    def _journal_operator_intent(self, op_name: str, arguments: Mapping[str, Any]) -> tuple[str, float]:
        cmd_id = str(arguments.get("command_id") or f"op-{op_name}-{uuid4().hex[:8]}")
        j_id = f"hitl:{self._job_id or 'live'}:{cmd_id}"
        t0 = time.monotonic()
        with Journal(self._journal_path) as journal:
            journal.claim(j_id, {"origin": "operator_hitl", "tool": op_name, "arguments": dict(arguments)})
        return j_id, t0

    def _journal_operator_receipt(self, j_id: str, t0: float, payload: Mapping[str, Any]) -> None:
        ms = round((time.monotonic() - t0) * 1000.0, 2)
        status = str(payload.get("status") or payload.get("receipt") or ("ok" if payload.get("ok") else "error"))
        with Journal(self._journal_path) as journal:
            journal.record(j_id, {"status": status, "latency_ms": ms})
        self._journal_entries.append(
            {
                "id": j_id,
                "tool": str(payload.get("action") or "operator_action"),
                "command_id": payload.get("command_id"),
                "status": status,
                "latency_ms": ms,
                "non_idempotent": True,
            }
        )

    def start_job(
        self,
        *,
        policy_source: str,
        policy_id: str = "active_policy",
        task_id: str = "pick_green_and_place_zone",
        task_instruction: str = "",
        seed: int = 0,
        step_delay_ms: int = 0,
        pause_before_actuation: bool = False,
        reset_before_run: bool = True,
        params_extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start a governed policy execution that supports live operator `Take over`."""
        with self._cond:
            if self._state in ("running_policy", "awaiting_host_takeover", "operator_control", "handback_reconciling", "resuming_policy"):
                return {"ok": False, "status": "busy", "state": self._state, "detail": "An execution job is already active."}

            drv = self._driver_getter()
            # Ensure host starts in clean policy control mode if left over from an aborted session
            ret_fn = getattr(drv, "return_control", None)
            auth_fn = getattr(drv, "get_control_authority", None)
            if callable(auth_fn) and callable(ret_fn):
                cur_auth = auth_fn()
                if cur_auth.get("control_owner") == "operator" and cur_auth.get("takeover_id"):
                    ret_fn(takeover_id=str(cur_auth["takeover_id"]))

            self._job_id = f"job-{uuid4().hex[:10]}"
            self._task_id = str(task_id or "pick_green_and_place_zone").strip()
            self._task_instruction = str(task_instruction or "").strip()
            self._seed = int(seed)
            self._policy_id = str(policy_id or "active_policy")
            self._policy_source = str(policy_source)
            self._policy_sha256 = digest(self._policy_source)
            self._step_delay_ms = max(0, min(5000, int(step_delay_ms)))
            self._pause_before_actuation = bool(pause_before_actuation)
            self._takeover_requested = False
            self._takeover_reason = ""
            self._takeover_id = None
            self._host_authority = {"control_owner": "policy", "stopped": False}
            self._pending_proposal = None
            self._scene_before_takeover = None
            self._robot_before_takeover = None
            self._trace_before_takeover = []
            self._selected_target = None
            self._operator_actions = []
            self._intervention_mode = None
            self._verified_hold = False
            self._grasped_object_id = None
            self._human_interventions = 0
            self._pending_disposition = None
            self._pending_operator_note = ""
            self._handback_signal = None
            self._resume_policy_in_place = False
            self._live_trace = []
            self._journal_entries = []
            self._last_error = None
            self._last_result = None
            self._last_correction_id = None
            self._cancel_token = CancellationToken()
            self._state = "running_policy"

        extra = dict(params_extra or {})

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                client, ep_label = self._mcp_client_factory()
                _, init_resp, _ = client.rpc("initialize", {"protocolVersion": "2025-03-26"})
                srv_info = (init_resp.get("result") or {}).get("serverInfo") or {}
                _, tools_resp, _ = client.rpc("tools/list", {})
                tools = list(((tools_resp.get("result") or {}).get("tools")) or [])
                tool_names = [str(t["name"]) for t in tools]

                drv_now = self._driver_getter()
                manifest_fn = getattr(drv_now, "embodiment_manifest", None)
                emb_id = str(srv_info.get("name") or getattr(drv_now, "driver_name", "unknown"))
                if callable(manifest_fn):
                    try:
                        emb_id = str(manifest_fn().embodiment_id)
                    except Exception:  # noqa: BLE001
                        pass
                ev_src = str(getattr(drv_now, "evidence_source", srv_info.get("evidence_source", "simulator")))

                if not self._task_instruction:
                    cat_fn = getattr(drv_now, "low_level_task_catalog", None)
                    if callable(cat_fn):
                        cat = cat_fn() or {}
                        if self._task_id in cat:
                            self._task_instruction = str(cat[self._task_id].get("instruction") or "")

                with self._cond:
                    self._embodiment_id = emb_id
                    self._evidence_source = ev_src

                ast_res = check_mcp_policy_ast(self._policy_source, allowed_tools=tool_names, entry_fn="run_policy")
                if not ast_res["compliant"]:
                    with self._cond:
                        self._state = "failed"
                        self._last_error = "; ".join(ast_res["violations"])
                        self._last_result = {
                            "job_id": self._job_id,
                            "task_passed": False,
                            "task_passed_unassisted": False,
                            "human_interventions": 0,
                            "status": "ast_preflight_rejected",
                            "detail": self._last_error,
                        }
                        self._cond.notify_all()
                    return

                if reset_before_run and "reset_task" in tool_names:
                    client.rpc("tools/call", {"name": "reset_task", "arguments": {"task_id": self._task_id, "seed": self._seed}})

                def _before_mcp_call(
                    tool_name: str,
                    call_args: Mapping[str, Any],
                    trace_so_far: list[dict[str, Any]],
                    is_read_only: bool,
                ) -> None:
                    with self._cond:
                        self._live_trace = list(trace_so_far)
                        if self._state == "resuming_policy":
                            return
                    if is_read_only:
                        return
                    robot_now, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
                    inferred_obj = infer_proposed_target_object(call_args, scene_now)
                    proposal = {
                        "step_index": len(trace_so_far) + 1,
                        "subroutine": self._infer_active_subroutine(tool_name),
                        "tool": tool_name,
                        "arguments": dict(call_args),
                        "inferred_target_id": inferred_obj,
                    }
                    with self._cond:
                        self._pending_proposal = proposal
                        if self._pause_before_actuation and not self._takeover_requested and self._human_interventions == 0:
                            self._pause_before_actuation = False
                            self._engage_takeover_locked(
                                reason="Paused before actuation for operator inspection",
                                robot_snap=robot_now,
                                scene_snap=scene_now,
                                trace_snap=list(trace_so_far),
                            )
                        elif self._takeover_requested:
                            self._engage_takeover_locked(
                                reason=self._takeover_reason or "Operator requested takeover",
                                robot_snap=robot_now,
                                scene_snap=scene_now,
                                trace_snap=list(trace_so_far),
                            )

                    # Optional live pacing window so human operator in UI can see proposal and click `Take over`
                    if self._step_delay_ms > 0:
                        deadline = time.monotonic() + (self._step_delay_ms / 1000.0)
                        with self._cond:
                            while not self._takeover_requested and time.monotonic() < deadline:
                                if self._cancel_token and self._cancel_token.is_cancelled:
                                    break
                                rem = max(0.005, deadline - time.monotonic())
                                self._cond.wait(timeout=min(0.05, rem))
                            if self._takeover_requested and self._state == "running_policy":
                                self._engage_takeover_locked(
                                    reason=self._takeover_reason or "Operator requested takeover",
                                    robot_snap=robot_now,
                                    scene_snap=scene_now,
                                    trace_snap=list(trace_so_far),
                                )

                    with self._cond:
                        while self._state in ("awaiting_host_takeover", "takeover_unconfirmed", "operator_control", "handback_reconciling"):
                            if self._cancel_token and self._cancel_token.is_cancelled:
                                raise ExecutionAbortedError("Execution aborted during operator takeover")
                            self._cond.wait(timeout=0.1)
                        if self._handback_signal is not None:
                            sig = self._handback_signal
                            self._handback_signal = None
                            raise sig

                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=self._journal_path,
                    run_tag=self._job_id or "hitl",
                    max_calls=800,
                    cancel_token=self._cancel_token,
                    on_wire=self._on_wire,
                    before_call=_before_mcp_call,
                )

                run_params = {"task_id": self._task_id, "seed": self._seed, **extra}
                resumption_mode = "none"
                resumption_calls: list[dict[str, Any]] = []
                ret_val: Any = None
                runtime_err: str | None = None
                aborted = False

                try:
                    ret_val, runtime_err = execute_sandboxed_python(
                        self._policy_source,
                        proxy,
                        entry_fn="run_policy",
                        params=run_params,
                    )
                except _HandbackSupersedeError as handback_sig:
                    resumption_mode = handback_sig.mode
                    if handback_sig.mode == "resume_from_grasp":
                        resumption_calls = self._complete_placement_after_grasp(
                            proxy,
                            client,
                            tool_names,
                            destination_zone=handback_sig.destination_zone,
                        )
                        ret_val = {
                            "status": "completed_via_handback_resumption",
                            "resumption_mode": resumption_mode,
                            "resumption_calls": len(resumption_calls),
                        }
                    elif handback_sig.mode == "operator_completed_full_task":
                        ret_val = {"status": "completed_by_operator_teleop"}
                except ExecutionAbortedError as exc:
                    aborted = True
                    runtime_err = str(exc)

                robot_end, scene_end = self._read_live_mcp_scene_and_robot(client, tool_names)
                verify_res: dict[str, Any] = {"passed": False, "detail": "unverified", "metrics": {}}
                if not aborted and "verify_task" in tool_names:
                    _, v_resp, _ = client.rpc("tools/call", {"name": "verify_task", "arguments": {"task_id": self._task_id}})
                    v_sc = (v_resp.get("result") or {}).get("structuredContent")
                    if isinstance(v_sc, Mapping):
                        verify_res = dict(v_sc)

                wall_s = round(time.monotonic() - t0, 3)
                attr = classify_mcp_execution(
                    ast_check=ast_res,
                    proxy=proxy,
                    verify_result=verify_res,
                    runtime_error=runtime_err,
                    aborted=aborted,
                )
                job_passed = bool(verify_res.get("passed")) and (attr["layer"] == "none")

                with self._cond:
                    interventions = int(self._human_interventions)
                    unassisted_pass = bool(job_passed and interventions == 0)
                    self._live_trace = list(proxy.trace)
                    merged_journal = list(proxy.journal_entries) + list(self._journal_entries)
                    self._journal_entries = merged_journal

                    correction_rec: CorrectionRecord | None = None
                    if interventions > 0:
                        correction_rec = self._finalize_correction_record_locked(
                            resumption_mode=resumption_mode,
                            resumption_calls=resumption_calls,
                            robot_after=robot_end,
                            scene_after=scene_end,
                            verify_result=verify_res,
                            job_passed=job_passed,
                        )
                        self._last_correction_id = correction_rec.correction_id

                    final_status = (
                        "aborted"
                        if aborted
                        else (
                            "completed_with_order_override"
                            if (correction_rec and correction_rec.disposition == DISPOSITION_ORDER_OVERRIDE and job_passed)
                            else ("completed_assisted" if (job_passed and interventions > 0) else ("completed" if unassisted_pass else "failed"))
                        )
                    )
                    self._state = (
                        "aborted"
                        if aborted
                        else ("completed_assisted" if (job_passed and interventions > 0) else ("completed_unassisted" if unassisted_pass else "failed"))
                    )
                    self._pending_proposal = None
                    self._last_result = {
                        "job_id": self._job_id,
                        "embodiment_id": self._embodiment_id,
                        "evidence_source": self._evidence_source,
                        "task_id": self._task_id,
                        "seed": self._seed,
                        "policy_id": self._policy_id,
                        "policy_sha256": self._policy_sha256,
                        "status": final_status,
                        "task_passed": job_passed,
                        "task_passed_unassisted": unassisted_pass,
                        "human_interventions": interventions,
                        "wall_s": wall_s,
                        "verify_result": verify_res,
                        "attribution": attr if unassisted_pass else (
                            {
                                "layer": "policy",
                                "code": "unexpected_human_intervention",
                                "summary": "Job completed only with human operator takeover; unassisted skill replay required.",
                            }
                            if (job_passed and interventions > 0 and (not correction_rec or correction_rec.disposition == DISPOSITION_SKILL_DEFECT))
                            else attr
                        ),
                        "return_value": ret_val,
                        "runtime_error": runtime_err,
                        "methods": list(proxy.methods),
                        "mcp_trace": list(proxy.trace),
                        "profile": profile_mcp_trace(proxy.trace),
                        "journal_entries": merged_journal,
                        "correction_id": correction_rec.correction_id if correction_rec else None,
                        "disposition": correction_rec.disposition if correction_rec else None,
                        "regression_case_id": correction_rec.regression_case_id if correction_rec else None,
                    }
                    self._cond.notify_all()
            except Exception as exc:  # noqa: BLE001
                with self._cond:
                    self._state = "failed"
                    self._last_error = str(exc)
                    self._last_result = {
                        "job_id": self._job_id,
                        "task_passed": False,
                        "task_passed_unassisted": False,
                        "human_interventions": int(self._human_interventions),
                        "status": "error",
                        "detail": str(exc),
                    }
                    self._cond.notify_all()

        t = threading.Thread(target=_worker, daemon=True, name=f"trax-hitl-{self._job_id}")
        self._worker_thread = t
        t.start()
        return {"ok": True, "status": "started", "job_id": self._job_id, "state": self._state}

    def _engage_takeover_locked(
        self,
        *,
        reason: str,
        robot_snap: Mapping[str, Any],
        scene_snap: Mapping[str, Any],
        trace_snap: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Suspend new policy commands and request explicit host control-transfer confirmation."""
        self._takeover_requested = False
        self._state = "awaiting_host_takeover"
        self._takeover_id = f"takeover-{uuid4().hex[:8]}"
        self._scene_before_takeover = dict(scene_snap)
        self._robot_before_takeover = dict(robot_snap)
        self._trace_before_takeover = list(trace_snap)

        drv = self._driver_getter()
        req_fn = getattr(drv, "request_takeover", None)
        if not callable(req_fn):
            self._state = "takeover_unconfirmed"
            self._host_authority = {
                "ok": False,
                "status": "takeover_unsupported_by_host",
                "control_owner": "unknown",
                "stopped": False,
                "detail": "Active host does not implement documented request_takeover capability contract.",
            }
            self._cond.notify_all()
            return dict(self._host_authority)

        try:
            ack = req_fn(takeover_id=self._takeover_id, reason=reason)
        except Exception as exc:  # noqa: BLE001
            ack = {"ok": False, "status": "host_takeover_error", "detail": str(exc), "stopped": False}

        confirmed = (
            isinstance(ack, Mapping)
            and bool(ack.get("ok"))
            and ack.get("control_owner") == "operator"
            and bool(ack.get("stopped"))
        )
        self._host_authority = dict(ack) if isinstance(ack, Mapping) else {"ok": False, "stopped": False}
        if confirmed:
            self._state = "operator_control"
            if isinstance(ack.get("scene"), Mapping):
                self._scene_before_takeover = dict(ack["scene"])
            if isinstance(ack.get("robot"), Mapping):
                self._robot_before_takeover = dict(ack["robot"])
        else:
            # Fail closed: local suspension NEVER claims the physical robot stopped without host confirmation!
            self._state = "takeover_unconfirmed"
        self._cond.notify_all()
        return dict(self._host_authority)

    def request_takeover(self, *, reason: str = "Operator clicked Take over") -> dict[str, Any]:
        """Operator triggers `Take over` on the live job."""
        with self._cond:
            if self._state == "operator_control":
                return {"ok": True, "status": "already_in_operator_control", "state": self._state, "authority": dict(self._host_authority)}
            if self._state == "takeover_unconfirmed":
                return {"ok": False, "status": "takeover_unconfirmed", "state": self._state, "authority": dict(self._host_authority)}
            if self._state == "running_policy":
                self._takeover_requested = True
                self._takeover_reason = str(reason or "Operator clicked Take over")
                self._cond.notify_all()
                deadline = time.monotonic() + 5.0
                while self._state == "running_policy" and time.monotonic() < deadline:
                    self._cond.wait(timeout=0.05)
                if self._state == "operator_control":
                    return {"ok": True, "status": "host_confirmed_takeover", "state": self._state, "takeover_id": self._takeover_id, "authority": dict(self._host_authority)}
                if self._state == "takeover_unconfirmed":
                    return {"ok": False, "status": "takeover_unconfirmed", "state": self._state, "authority": dict(self._host_authority)}
                return {"ok": True, "status": "takeover_pending_current_step", "state": self._state}

            # Allow reactive takeover when no policy worker is actively running
            if self._state in ("failed", "idle", "aborted", "completed_unassisted", "completed_assisted"):
                drv_cur = self._driver_getter()
                active_tid = getattr(drv_cur, "_active_task_id", None)
                if isinstance(active_tid, str) and active_tid.strip():
                    self._task_id = active_tid.strip()
                self._selected_target = None
                self._operator_actions = []
                self._intervention_mode = None
                self._verified_hold = False
                self._grasped_object_id = None
                self._pending_disposition = None
                client, _ = self._mcp_client_factory()
                _, tools_resp, _ = client.rpc("tools/list", {})
                tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
                robot_now, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
                if self._job_id is None:
                    self._job_id = f"job-{uuid4().hex[:10]}"
                ack = self._engage_takeover_locked(
                    reason=str(reason or "Operator reactive takeover"),
                    robot_snap=robot_now,
                    scene_snap=scene_now,
                    trace_snap=list(self._live_trace),
                )
                return {
                    "ok": self._state == "operator_control",
                    "status": "host_confirmed_takeover" if self._state == "operator_control" else "takeover_unconfirmed",
                    "state": self._state,
                    "takeover_id": self._takeover_id,
                    "authority": ack,
                }
            return {"ok": False, "status": "invalid_state", "state": self._state}

    def select_target(self, object_id: str) -> dict[str, Any]:
        """Step 1 of `Select target -> Pick up`: highlight an observed scene object for operator confirmation."""
        oid = str(object_id or "").strip()
        if not oid:
            return {"ok": False, "status": "missing_object_id"}
        with self._cond:
            if self._state != "operator_control":
                return {
                    "ok": False,
                    "status": "takeover_required",
                    "detail": "Host-confirmed takeover is required before selecting an intervention target.",
                }
            client, _ = self._mcp_client_factory()
            _, tools_resp, _ = client.rpc("tools/list", {})
            tool_names = [str(t["name"]) for t in ((tools_resp.get("result") or {}).get("tools") or [])]
            _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
            objs = scene_now.get("objects") or []
            matched = next(
                (o for o in objs if isinstance(o, Mapping) and str(o.get("id") or o.get("object_id")) == oid),
                None,
            )
            if matched is None:
                return {"ok": False, "status": "target_not_observed", "detail": f"Object `{oid}` is not present in the live observation."}
            xyz = extract_object_xyz(matched)
            sel = {
                "object_id": oid,
                "world_m": xyz,
                "step_seq": scene_now.get("step_seq"),
                "highlighted_at_utc": _utc_now(),
            }
            self._selected_target = sel
            return {"ok": True, "status": "target_highlighted", "selected_target": sel}

    def execute_selected_pick(self, *, max_drift_m: float = 0.025) -> dict[str, Any]:
        """Step 2 of `Select target -> Pick up`: verify binding & run host pick skill, then verify hold."""
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "takeover_unconfirmed", "detail": "Control has not been confirmed by the host."}
            if self._selected_target is None:
                return {"ok": False, "status": "no_target_selected", "detail": "Select and confirm an observed object first."}
            sel = dict(self._selected_target)
            takeover_id = self._takeover_id

        drv = self._driver_getter()
        pick_fn = getattr(drv, "operator_pick_object", None)
        if not callable(pick_fn):
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `operator_pick_object`."}

        cmd_id = f"op-pick-{sel['object_id']}-{uuid4().hex[:6]}"
        j_id, t0 = self._journal_operator_intent(
            "operator_pick_object",
            {"takeover_id": takeover_id, "object_id": sel["object_id"], "expected_world_m": sel["world_m"], "command_id": cmd_id},
        )
        res = pick_fn(
            takeover_id=takeover_id,
            object_id=str(sel["object_id"]),
            expected_step_seq=sel.get("step_seq"),
            expected_world_m=sel.get("world_m"),
            max_drift_m=float(max_drift_m),
            command_id=cmd_id,
        )
        self._journal_operator_receipt(j_id, t0, {**dict(res), "action": "operator_pick_object", "command_id": cmd_id})

        with self._cond:
            self._operator_actions.append({"kind": "select_target_pick", "selection": sel, "result": dict(res)})
            if not res.get("ok"):
                if res.get("status") == "target_identity_drift":
                    # Changed or drifted binding returns cleanly to target selection
                    self._selected_target = None
                return dict(res)
            self._intervention_mode = "select_target_pick"
            self._verified_hold = bool(res.get("verified_hold"))
            self._grasped_object_id = str(res.get("grasped_object_id")) if res.get("grasped_object_id") else None
            return dict(res)

    def execute_manual_action(self, *, action: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Execute a governed manual/teleoperation command while host confirms operator control."""
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "takeover_unconfirmed", "detail": "Control has not been confirmed by the host."}
            takeover_id = self._takeover_id

        drv = self._driver_getter()
        man_fn = getattr(drv, "operator_manual_action", None)
        if not callable(man_fn):
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `operator_manual_action`."}

        p_dict = dict(params or {})
        cmd_id = str(p_dict.get("command_id") or f"op-man-{action}-{uuid4().hex[:6]}")
        j_id, t0 = self._journal_operator_intent(
            f"operator_manual:{action}",
            {"takeover_id": takeover_id, "action": action, "params": p_dict, "command_id": cmd_id},
        )
        res = man_fn(takeover_id=takeover_id, action=str(action), params=p_dict, command_id=cmd_id)
        self._journal_operator_receipt(j_id, t0, {**dict(res), "action": f"operator_manual:{action}", "command_id": cmd_id})

        with self._cond:
            self._operator_actions.append({"kind": "manual_drive", "action": action, "params": p_dict, "result": dict(res)})
            if res.get("ok"):
                if self._intervention_mode is None:
                    self._intervention_mode = "manual_drive"
                if "grasped_object_id" in res:
                    self._grasped_object_id = str(res["grasped_object_id"]) if res.get("grasped_object_id") else None
                    self._verified_hold = bool(self._grasped_object_id)
            return dict(res)

    def return_control(
        self,
        *,
        disposition: str | None = None,
        operator_note: str = "",
        destination_zone: str | None = None,
        reconcile_command_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Reconcile outstanding commands, hand control back to TRAX, and resume remaining stages."""
        with self._cond:
            if self._state != "operator_control" or not self._takeover_id:
                return {"ok": False, "status": "not_in_operator_control", "state": self._state}
            if disposition is not None and disposition not in VALID_DISPOSITIONS:
                return {"ok": False, "status": "invalid_disposition", "detail": f"Expected one of {VALID_DISPOSITIONS}"}
            takeover_id = self._takeover_id
            self._state = "handback_reconciling"

        drv = self._driver_getter()
        ret_fn = getattr(drv, "return_control", None)
        if not callable(ret_fn):
            with self._cond:
                self._state = "operator_control"
            return {"ok": False, "status": "unsupported_capability", "detail": "Active host does not support `return_control`."}

        hb = ret_fn(takeover_id=takeover_id, reconcile_command_ids=list(reconcile_command_ids))
        with self._cond:
            if not hb.get("ok"):
                # Remain in operator_control so operator can reconcile or inspect the blocking command
                self._state = "operator_control"
                self._host_authority = dict(hb)
                return dict(hb)

            self._host_authority = dict(hb)
            self._human_interventions += 1
            self._pending_disposition = disposition
            self._pending_operator_note = str(operator_note or "").strip()

            robot_after = dict(hb.get("robot") or {})
            scene_after = dict(hb.get("scene") or {})
            grasped_now = robot_after.get("grasped_object_id")
            if grasped_now:
                self._grasped_object_id = str(grasped_now)
                self._verified_hold = True

            worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()
            target_zone = destination_zone or infer_destination_zone(self._task_instruction, self._task_id, scene_after)

            if worker_alive:
                self._state = "resuming_policy"
                if grasped_now:
                    self._handback_signal = _HandbackSupersedeError("resume_from_grasp", destination_zone=target_zone)
                else:
                    self._handback_signal = _HandbackSupersedeError("operator_completed_full_task")
                self._cond.notify_all()
                return {
                    "ok": True,
                    "status": "control_returned_resuming",
                    "state": self._state,
                    "grasped_object_id": grasped_now,
                    "destination_zone": target_zone,
                }

            # Reactive takeover path (worker had already exited before takeover): finish placement synchronously
            client, _ = self._mcp_client_factory()
            _, tools_resp, _ = client.rpc("tools/list", {})
            tools = list(((tools_resp.get("result") or {}).get("tools")) or [])
            tool_names = [str(t["name"]) for t in tools]
            resumption_calls: list[dict[str, Any]] = []
            resumption_mode = "operator_completed_full_task"
            if grasped_now and target_zone:
                resumption_mode = "resume_from_grasp"
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=self._journal_path,
                    run_tag=f"{self._job_id}-resume",
                    max_calls=50,
                    on_wire=self._on_wire,
                )
                resumption_calls = self._complete_placement_after_grasp(
                    proxy,
                    client,
                    tool_names,
                    destination_zone=target_zone,
                )
                self._live_trace.extend(proxy.trace)
                self._journal_entries.extend(proxy.journal_entries)

            robot_end, scene_end = self._read_live_mcp_scene_and_robot(client, tool_names)
            verify_res: dict[str, Any] = {"passed": False, "detail": "unverified", "metrics": {}}
            if "verify_task" in tool_names:
                _, v_resp, _ = client.rpc("tools/call", {"name": "verify_task", "arguments": {"task_id": self._task_id}})
                v_sc = (v_resp.get("result") or {}).get("structuredContent")
                if isinstance(v_sc, Mapping):
                    verify_res = dict(v_sc)
            job_passed = bool(verify_res.get("passed"))
            rec = self._finalize_correction_record_locked(
                resumption_mode=resumption_mode,
                resumption_calls=resumption_calls,
                robot_after=robot_end,
                scene_after=scene_end,
                verify_result=verify_res,
                job_passed=job_passed,
            )
            self._last_correction_id = rec.correction_id
            self._state = "completed_assisted" if job_passed else "failed"
            self._last_result = {
                "job_id": self._job_id,
                "task_id": self._task_id,
                "status": "completed_assisted" if job_passed else "failed",
                "task_passed": job_passed,
                "task_passed_unassisted": False,
                "human_interventions": int(self._human_interventions),
                "verify_result": verify_res,
                "correction_id": rec.correction_id,
                "disposition": rec.disposition,
                "regression_case_id": rec.regression_case_id,
            }
            return {"ok": True, "status": "completed_assisted" if job_passed else "failed", "correction_id": rec.correction_id, "verify_result": verify_res}

    def _complete_placement_after_grasp(
        self,
        proxy: GovernedMCPProxy,
        client: MCPClient,
        tool_names: Sequence[str],
        *,
        destination_zone: str | None,
    ) -> list[dict[str, Any]]:
        """Execute remaining governed placement & release stage once operator has grasped the intended object."""
        calls: list[dict[str, Any]] = []
        # Check if lift-only task is already satisfied while holding the object
        if destination_zone is None and "verify_task" in tool_names:
            v_now = getattr(proxy, "verify_task")(task_id=self._task_id)
            calls.append({"tool": "verify_task", "result": v_now})
            if isinstance(v_now, Mapping) and v_now.get("passed"):
                return calls

        _, scene_now = self._read_live_mcp_scene_and_robot(client, tool_names)
        zones = scene_now.get("zones") if isinstance(scene_now.get("zones"), Mapping) else {}
        table_z = float(scene_now.get("table_top_z_m") or 1.0)
        z_name = destination_zone or ("target_zone_a" if "target_zone_a" in zones else (next(iter(zones)) if zones else None))
        if z_name and z_name in zones and "move_ee" in tool_names and "set_gripper" in tool_names:
            z_xyz = zones[z_name]
            zx, zy = float(z_xyz[0]), float(z_xyz[1])
            hover_z = round(table_z + 0.16, 4)
            place_z = round(table_z + 0.055, 4)
            r_lift = getattr(proxy, "move_ee")(x=zx, y=zy, z=hover_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "transit_to_zone", "zone": z_name, "result": r_lift})
            r_desc = getattr(proxy, "move_ee")(x=zx, y=zy, z=place_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "descend_to_zone", "zone": z_name, "result": r_desc})
            r_settle = getattr(proxy, "move_ee")(x=zx, y=zy, z=place_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "settle_on_zone", "zone": z_name, "result": r_settle})
            r_open = getattr(proxy, "set_gripper")(open_ratio=1.0)
            calls.append({"tool": "set_gripper", "stage": "release", "result": r_open})
            r_ret = getattr(proxy, "move_ee")(x=zx, y=zy, z=hover_z, steps=80)
            calls.append({"tool": "move_ee", "stage": "retract_above_zone", "result": r_ret})
            if "go_home" in tool_names:
                r_home = getattr(proxy, "go_home")()
                calls.append({"tool": "go_home", "stage": "home", "result": r_home})
        return calls

    def _finalize_correction_record_locked(
        self,
        *,
        resumption_mode: str,
        resumption_calls: Sequence[Mapping[str, Any]],
        robot_after: Mapping[str, Any],
        scene_after: Mapping[str, Any],
        verify_result: Mapping[str, Any],
        job_passed: bool,
    ) -> CorrectionRecord:
        scene_before = dict(self._scene_before_takeover or {})
        expected_id = infer_expected_target_from_instruction(self._task_instruction, self._task_id, scene_before)
        chosen_id = (
            (self._selected_target or {}).get("object_id")
            or self._grasped_object_id
            or robot_after.get("grasped_object_id")
        )
        proposed_id = (self._pending_proposal or {}).get("inferred_target_id")

        # Determine semantic disposition (explicit operator choice wins; otherwise principled 3-way inference)
        disp = self._pending_disposition
        if disp is None:
            if detect_unobservable_distinction(scene_before):
                disp = DISPOSITION_CLARIFICATION_NEEDED
            elif expected_id and proposed_id == expected_id and chosen_id and chosen_id != expected_id:
                # Policy was targeting what the order originally asked for, and operator chose another object this time
                disp = DISPOSITION_ORDER_OVERRIDE
            else:
                disp = DISPOSITION_SKILL_DEFECT

        clar_dict: dict[str, Any] | None = None
        if disp == DISPOSITION_CLARIFICATION_NEEDED:
            objs = scene_before.get("objects") or []
            opts = tuple(str(o.get("id") or o.get("object_id")) for o in objs if isinstance(o, Mapping) and (o.get("id") or o.get("object_id")))
            clar = ClarificationRequest(
                request_id=f"clar-{uuid4().hex[:8]}",
                reason="unobservable_target_distinction",
                question=f"Objects in `{self._task_id}` have no observable distinction; ask operator before selecting.",
                required_kind="object_binding",
                blocking=True,
            )
            clar_dict = {**clar.to_dict(), "options": list(opts or ("abort_and_escalate",)), "authoritative_scene_state": False}

        corr_id = f"corr-{int(time.time())}-{uuid4().hex[:6]}"
        draft = CorrectionRecord(
            correction_id=corr_id,
            captured_at_utc=_utc_now(),
            embodiment_id=self._embodiment_id or "unknown",
            evidence_source=self._evidence_source or "simulator",
            task_id=self._task_id,
            task_instruction=self._task_instruction,
            expected_target_id=expected_id,
            policy_id=self._policy_id,
            policy_sha256=self._policy_sha256,
            policy_source=self._policy_source,
            pre_intervention={
                "step_index": (self._pending_proposal or {}).get("step_index", len(self._trace_before_takeover)),
                "active_subroutine": (self._pending_proposal or {}).get("subroutine", "run_policy"),
                "proposed_call": dict(self._pending_proposal) if self._pending_proposal else None,
                "robot_before": dict(self._robot_before_takeover or {}),
                "scene_before": scene_before,
                "trace_prefix": list(self._trace_before_takeover[-8:]),
            },
            intervention={
                "takeover_id": self._takeover_id,
                "host_confirmed": True,
                "mode": self._intervention_mode or ("select_target_pick" if self._selected_target else "manual_drive"),
                "selected_target_id": str(chosen_id) if chosen_id else None,
                "operator_actions": list(self._operator_actions),
                "verified_hold": bool(self._verified_hold),
                "grasped_object_id": self._grasped_object_id,
                "operator_note": self._pending_operator_note,
            },
            post_intervention={
                "handback_status": "control_returned",
                "resumption_mode": resumption_mode,
                "resumption_calls": [dict(c) for c in resumption_calls],
                "robot_after": dict(robot_after),
                "scene_after": dict(scene_after),
                "verify_result": dict(verify_result),
                "job_passed": bool(job_passed),
            },
            disposition=disp,
            clarification_request=clar_dict,
            regression_case_id=None,
            resolved=(disp == DISPOSITION_ORDER_OVERRIDE),
            resolved_at_utc=_utc_now() if disp == DISPOSITION_ORDER_OVERRIDE else None,
        )
        reg_id: str | None = None
        if disp == DISPOSITION_SKILL_DEFECT:
            reg_case = mint_regression_from_correction(draft, self.regression_suite)
            if reg_case is not None:
                reg_id = reg_case.case_id
                draft = CorrectionRecord(**{**draft.to_dict(), "regression_case_id": reg_id})  # type: ignore[arg-type]
        return self.corrections.save(draft)

    def abort_job(self, reason: str = "Aborted by operator") -> dict[str, Any]:
        with self._cond:
            if self._cancel_token is not None:
                self._cancel_token.cancel(reason)
            drv = self._driver_getter()
            if self._takeover_id and callable(getattr(drv, "return_control", None)):
                try:
                    drv.return_control(takeover_id=self._takeover_id)
                except Exception:  # noqa: BLE001
                    pass
            self._state = "aborted"
            self._cond.notify_all()
            return {"ok": True, "status": "aborted", "reason": reason}

    def wait_for_state(self, target_states: Sequence[str], *, timeout_s: float = 15.0) -> str:
        """Wait until controller enters one of `target_states` (used by deterministic tests)."""
        targets = set(target_states)
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while self._state not in targets and time.monotonic() < deadline:
                self._cond.wait(timeout=0.05)
            return self._state

    def get_state(self) -> dict[str, Any]:
        """Return full live HITL execution, authority, proposal, and correction snapshot for UI."""
        drv = self._driver_getter()
        auth_fn = getattr(drv, "get_control_authority", None)
        live_auth = auth_fn() if callable(auth_fn) else None
        with self._cond:
            records = [r.to_dict() for r in self.corrections.list_records(limit=20)]
            return {
                "state": self._state,
                "job_id": self._job_id,
                "embodiment_id": self._embodiment_id or getattr(drv, "driver_name", "unknown"),
                "evidence_source": self._evidence_source or getattr(drv, "evidence_source", "simulator"),
                "task_id": self._task_id,
                "task_instruction": self._task_instruction,
                "seed": self._seed,
                "policy_id": self._policy_id,
                "policy_sha256": self._policy_sha256,
                "human_interventions": int(self._human_interventions),
                "takeover_id": self._takeover_id,
                "host_authority": live_auth if isinstance(live_auth, Mapping) else dict(self._host_authority),
                "pending_proposal": dict(self._pending_proposal) if self._pending_proposal else None,
                "scene_before_takeover": dict(self._scene_before_takeover) if self._scene_before_takeover else None,
                "selected_target": dict(self._selected_target) if self._selected_target else None,
                "intervention_mode": self._intervention_mode,
                "verified_hold": bool(self._verified_hold),
                "grasped_object_id": self._grasped_object_id,
                "operator_actions": list(self._operator_actions),
                "live_trace": list(self._live_trace[-25:]),
                "journal_entries": list(self._journal_entries[-25:]),
                "last_error": self._last_error,
                "last_result": dict(self._last_result) if self._last_result else None,
                "last_correction_id": self._last_correction_id,
                "corrections": records,
                "unresolved_skill_defects": sum(
                    1 for r in records if not r.get("resolved") and r.get("disposition") in (DISPOSITION_SKILL_DEFECT, DISPOSITION_CLARIFICATION_NEEDED)
                ),
            }
