"""Governed cross-turn episode working state (EpisodeBlackboard) for closed-loop SIRA agents.

Pure Python stdlib (zero third-party imports, zero benchmark-specific concepts).
Replaces stateless per-turn amnesia (`history[-4:]`) with a bounded, serializable,
audit-ready working state shared across turns:

1. `SubgoalLedger`: subgoals CANNOT transition to `verified` without an attached,
   non-stale perception `SceneCursor` (`epoch`, `revision`) and a passing verdict.
2. `VisitedStationMap`: remembers visited mobile-base stations, observed entity IDs
   at each station, and physically blocked directions so mobile agents stop looping
   or blindly re-scanning rooms.
3. Bounded working `vars`: JSON-serializable cross-turn working variables injected
   into governed policy execution (`params["state"]`) and audited after each turn.
4. Full-episode compact turn digest: preserves concise 1-line continuity across
   long-horizon composite tasks (20-100 turns).
"""
from __future__ import annotations

from copy import deepcopy
from .contracts import record_fields
from dataclasses import dataclass, field
import json
import math
from typing import Any, Mapping, Sequence

from .execution_guards import assess_consecutive_stall_escalation, extract_stall_events_from_trace

EPISODE_STATE_CONTRACT_VERSION = "sira.episode_state/v1"

VALID_SUBGOAL_STATUSES = frozenset({"pending", "in_progress", "verified", "failed", "skipped"})
PASSING_PROOF_VERDICTS = frozenset({
    "yes", "verified", "passed", "true", "clear", "open", "closed", "contained",
    "retained", "separated", "changed", "placed", "grasped", "reached", "supported",
})
BLOCKING_PROOF_VERDICTS = frozenset({
    "no", "unchanged", "unknown", "unavailable", "stale", "missing", "failed", "false",
    "blocked", "occluded", "not_contained", "dropped", "empty", "partially_open", "unverified",
})


def _wrap_rad(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _normalize_cursor(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if raw is None or not isinstance(raw, Mapping):
        return None
    if "epoch" not in raw or "revision" not in raw:
        return None
    try:
        epoch = int(raw["epoch"])
        revision = int(raw["revision"])
    except (TypeError, ValueError):
        return None
    if epoch < 0 or revision < 1:
        return None
    out: dict[str, Any] = {"epoch": epoch, "revision": revision}
    if raw.get("scene_id") is not None:
        out["scene_id"] = str(raw["scene_id"])
    return out


def _json_safe_copy(value: Any, *, max_bytes: int = 4096) -> tuple[bool, Any, str | None]:
    try:
        encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        return False, None, f"not_json_serializable: {exc}"
    if len(encoded.encode("utf-8")) > max_bytes:
        return False, None, f"value_exceeds_max_bytes ({max_bytes})"
    return True, json.loads(encoded), None


@dataclass
class SubgoalEntry:
    subgoal_id: str
    description: str
    status: str = "pending"
    target_entity_id: str | None = None
    proof_cursor: dict[str, Any] | None = None
    proof_verdict: str | None = None
    proof_source: str | None = None
    proof_summary: str | None = None
    failure_reason: str | None = None
    created_turn: int = 0
    updated_turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return record_fields(self, __class__,
            proof_cursor=deepcopy(self.proof_cursor),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SubgoalEntry":
        return cls(
            subgoal_id=str(raw["subgoal_id"]), description=str(raw.get("description", "")), status=str(raw.get("status", "pending")),
            target_entity_id=None if raw.get("target_entity_id") is None else str(raw["target_entity_id"]),
            proof_cursor=_normalize_cursor(raw.get("proof_cursor")),
            proof_verdict=None if raw.get("proof_verdict") is None else str(raw["proof_verdict"]),
            proof_source=None if raw.get("proof_source") is None else str(raw["proof_source"]),
            proof_summary=None if raw.get("proof_summary") is None else str(raw["proof_summary"]),
            failure_reason=None if raw.get("failure_reason") is None else str(raw["failure_reason"]),
            created_turn=int(raw.get("created_turn", 0)), updated_turn=int(raw.get("updated_turn", 0)),
        )


@dataclass
class StationRecord:
    station_id: str
    base_world_xy_m: tuple[float, float]
    base_yaw_rad: float
    first_turn: int = 0
    last_turn: int = 0
    visit_count: int = 1
    observed_entity_ids: list[str] = field(default_factory=list)
    blocked_directions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return record_fields(self, __class__,
            base_world_xy_m=[round(self.base_world_xy_m[0], 4), round(self.base_world_xy_m[1], 4)],
            base_yaw_rad=round(self.base_yaw_rad, 4),
            observed_entity_ids=list(self.observed_entity_ids),
            blocked_directions=list(self.blocked_directions),
            notes=list(self.notes[-4:]),
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StationRecord":
        xy = raw["base_world_xy_m"]
        return cls(
            station_id=str(raw["station_id"]), base_world_xy_m=(float(xy[0]), float(xy[1])), base_yaw_rad=float(raw["base_yaw_rad"]),
            first_turn=int(raw.get("first_turn", 0)), last_turn=int(raw.get("last_turn", 0)), visit_count=int(raw.get("visit_count", 1)),
            observed_entity_ids=[str(v) for v in raw.get("observed_entity_ids", [])],
            blocked_directions=[str(v) for v in raw.get("blocked_directions", [])],
            notes=[str(v) for v in raw.get("notes", [])],
        )


@dataclass
class AttentionEntry:
    """Provisional actor attention item (explicitly NOT verified physical world state)."""

    concern: str
    check: str
    when: str
    updated_turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"concern": self.concern, "check": self.check, "when": self.when, "source_kind": "actor_judgment", "updated_turn": self.updated_turn}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AttentionEntry":
        return cls(concern=str(raw.get("concern", "")), check=str(raw.get("check", "")), when=str(raw.get("when", "")), updated_turn=int(raw.get("updated_turn", 0)))


@dataclass
class AttemptHypothesisEntry:
    """Tracks contact/approach attempts so the agent changes hypothesis instead of repeating ineffective patterns."""

    target_key: str
    approach_signature: str
    outcome: str
    next_change: str = ""
    turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"target_key": self.target_key, "approach_signature": self.approach_signature, "outcome": self.outcome, "next_change": self.next_change, "turn": self.turn}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AttemptHypothesisEntry":
        return cls(target_key=str(raw.get("target_key", "")), approach_signature=str(raw.get("approach_signature", "")), outcome=str(raw.get("outcome", "")), next_change=str(raw.get("next_change", "")), turn=int(raw.get("turn", 0)))


@dataclass
class TurnDigestEntry:
    turn: int
    steps_before: int
    steps_after: int
    actions: list[str]
    summary: str
    error: str | None = None
    scene_revision: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "steps": f"{self.steps_before}->{self.steps_after}",
            "actions": list(self.actions[:8]),
            "summary": self.summary[:180],
            "error": None if self.error is None else self.error[:100],
            "scene_revision": self.scene_revision,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TurnDigestEntry":
        steps_s = str(raw.get("steps", "0->0"))
        parts = steps_s.split("->")
        sb = int(parts[0]) if len(parts) == 2 and parts[0].isdigit() else int(raw.get("steps_before", 0))
        sa = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else int(raw.get("steps_after", 0))
        return cls(
            turn=int(raw["turn"]),
            steps_before=sb,
            steps_after=sa,
            actions=[str(a) for a in raw.get("actions", [])],
            summary=str(raw.get("summary", "")),
            error=None if raw.get("error") is None else str(raw["error"]),
            scene_revision=None if raw.get("scene_revision") is None else int(raw["scene_revision"]),
        )


@dataclass
class FailedHotspotEntry:
    """One spatially clustered failed physical attempt (pure stdlib, embodiment-agnostic)."""

    effector_id: str
    action: str
    xyz_m: tuple[float, float, float]
    reason: str
    first_turn: int
    last_turn: int
    fail_count: int = 1
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "effector_id": self.effector_id,
            "action": self.action,
            "xyz_m": [round(float(v), 4) for v in self.xyz_m],
            "reason": self.reason[:120],
            "first_turn": self.first_turn,
            "last_turn": self.last_turn,
            "fail_count": self.fail_count,
        }
        if self.detail:
            out["detail"] = deepcopy(self.detail)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FailedHotspotEntry":
        xyz = raw.get("xyz_m") or [0.0, 0.0, 0.0]
        return cls(
            effector_id=str(raw.get("effector_id") or raw.get("arm") or "default"),
            action=str(raw.get("action") or ""),
            xyz_m=(float(xyz[0]), float(xyz[1]), float(xyz[2]) if len(xyz) > 2 else 0.0),
            reason=str(raw.get("reason") or ""),
            first_turn=int(raw.get("first_turn", raw.get("turn", 0))),
            last_turn=int(raw.get("last_turn", raw.get("turn", 0))),
            fail_count=max(1, int(raw.get("fail_count", 1))),
            detail=dict(raw.get("detail") or {}) if isinstance(raw.get("detail"), Mapping) else {},
        )


class FailedHotspotRegistry:
    """Bounded, spatially-clustered registry of failed physical attempt coordinates.

    Prevents closed-loop agents from repeating the exact same failing grasp, push, or
    placement coordinate without shifting approach geometry or re-observing.
    """

    def __init__(self, *, cluster_radius_m: float = 0.035, max_entries: int = 24) -> None:
        self._cluster_radius_m = max(0.005, float(cluster_radius_m))
        self._max_entries = max(4, int(max_entries))
        self._entries: list[FailedHotspotEntry] = []

    def record_failure(
        self,
        *,
        effector_id: str,
        action: str,
        xyz_m: Sequence[float],
        reason: str,
        turn: int = 0,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff = str(effector_id or "default").strip() or "default"
        act = str(action or "").strip()
        px, py = float(xyz_m[0]), float(xyz_m[1])
        pz = float(xyz_m[2]) if len(xyz_m) > 2 else 0.0
        clean_detail: dict[str, Any] = {}
        if isinstance(detail, Mapping):
            ok, safe, _ = _json_safe_copy(dict(detail), max_bytes=1024)
            if ok and isinstance(safe, dict):
                clean_detail = safe

        for entry in self._entries:
            if entry.effector_id == eff and entry.action == act:
                dist = math.sqrt(
                    (px - entry.xyz_m[0]) ** 2 + (py - entry.xyz_m[1]) ** 2 + (pz - entry.xyz_m[2]) ** 2
                )
                if dist <= self._cluster_radius_m:
                    entry.fail_count += 1
                    entry.last_turn = int(turn)
                    entry.reason = str(reason or entry.reason)[:120]
                    if clean_detail:
                        entry.detail.update(clean_detail)
                    return entry.to_dict()

        if len(self._entries) >= self._max_entries:
            self._entries.pop(0)
        created = FailedHotspotEntry(
            effector_id=eff,
            action=act,
            xyz_m=(px, py, pz),
            reason=str(reason or "")[:120],
            first_turn=int(turn),
            last_turn=int(turn),
            fail_count=1,
            detail=clean_detail,
        )
        self._entries.append(created)
        return created.to_dict()

    def clear_on_success(
        self,
        *,
        effector_id: str,
        xy_m: Sequence[float],
        radius_m: float | None = None,
    ) -> int:
        eff = str(effector_id or "default").strip() or "default"
        px, py = float(xy_m[0]), float(xy_m[1])
        rad = float(radius_m) if radius_m is not None else max(0.05, self._cluster_radius_m * 1.5)
        kept: list[FailedHotspotEntry] = []
        removed = 0
        for entry in self._entries:
            if entry.effector_id == eff and math.hypot(px - entry.xyz_m[0], py - entry.xyz_m[1]) <= rad:
                removed += 1
            else:
                kept.append(entry)
        self._entries = kept
        return removed

    def is_near_hotspot(
        self,
        *,
        xyz_m: Sequence[float],
        effector_id: str | None = None,
        action: str | None = None,
        radius_m: float | None = None,
    ) -> dict[str, Any] | None:
        px, py = float(xyz_m[0]), float(xyz_m[1])
        pz = float(xyz_m[2]) if len(xyz_m) > 2 else 0.0
        rad = float(radius_m) if radius_m is not None else self._cluster_radius_m
        for entry in reversed(self._entries):
            if effector_id is not None and entry.effector_id != str(effector_id):
                continue
            if action is not None and entry.action != str(action):
                continue
            dist = math.sqrt((px - entry.xyz_m[0]) ** 2 + (py - entry.xyz_m[1]) ** 2 + (pz - entry.xyz_m[2]) ** 2)
            if dist <= rad:
                return entry.to_dict()
        return None

    def export(self, *, max_items: int = 12) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries[-max(1, int(max_items)) :]]

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries]

    @classmethod
    def from_list(
        cls,
        raw: Sequence[Mapping[str, Any]],
        *,
        cluster_radius_m: float = 0.035,
        max_entries: int = 24,
    ) -> "FailedHotspotRegistry":
        reg = cls(cluster_radius_m=cluster_radius_m, max_entries=max_entries)
        for item in raw:
            if isinstance(item, Mapping):
                reg._entries.append(FailedHotspotEntry.from_dict(item))
        if len(reg._entries) > reg._max_entries:
            reg._entries = reg._entries[-reg._max_entries :]
        return reg


class EpisodeBlackboard:
    """Governed cross-turn working state for long-horizon mobile & tabletop manipulation."""

    def __init__(
        self,
        *,
        max_vars: int = 64,
        max_var_bytes: int = 4096,
        max_stations: int = 32,
        max_digest_entries: int = 120,
        station_merge_dist_m: float = 0.28,
        station_merge_yaw_rad: float = 0.44,
    ) -> None:
        self._max_vars = max(4, int(max_vars))
        self._max_var_bytes = max(256, int(max_var_bytes))
        self._max_stations = max(4, int(max_stations))
        self._max_digest_entries = max(8, int(max_digest_entries))
        self._station_merge_dist_m = float(station_merge_dist_m)
        self._station_merge_yaw_rad = float(station_merge_yaw_rad)

        self._vars: dict[str, Any] = {}
        self._subgoals: dict[str, SubgoalEntry] = {}
        self._subgoal_order: list[str] = []
        self._stations: list[StationRecord] = []
        self._attention: list[AttentionEntry] = []
        self._attempt_hypotheses: list[AttemptHypothesisEntry] = []
        self._hotspots = FailedHotspotRegistry()
        self._turn_digest: list[TurnDigestEntry] = []
        self._latest_scene_cursor: dict[str, Any] | None = None
        self._last_command_id: str | None = None
        self._stall_events: list[dict[str, Any]] = []
        self._current_turn: int = 0

    @property
    def current_turn(self) -> int:
        return self._current_turn

    @property
    def latest_scene_cursor(self) -> dict[str, Any] | None:
        return deepcopy(self._latest_scene_cursor)

    @property
    def last_command_id(self) -> str | None:
        return self._last_command_id

    def record_last_command_id(self, command_id: str | None) -> str | None:
        cid = str(command_id or "").strip()
        if cid:
            self._last_command_id = cid
        return self._last_command_id

    def ingest_trace_stall_events(
        self,
        trace: Sequence[Mapping[str, Any]],
        *,
        turn: int | None = None,
        repeat_threshold: int = 2,
    ) -> list[dict[str, Any]]:
        """Ingest physical call trace entries into cross-turn stall tracking and return active escalations."""
        t = self._current_turn if turn is None else int(turn)
        for ev in extract_stall_events_from_trace(trace):
            rec = dict(ev)
            rec["turn"] = t
            self._stall_events.append(rec)
        if len(self._stall_events) > 64:
            self._stall_events = self._stall_events[-64:]
        return self.active_stall_escalations(repeat_threshold=repeat_threshold)

    def active_stall_escalations(self, *, repeat_threshold: int = 2) -> list[dict[str, Any]]:
        res = assess_consecutive_stall_escalation(self._stall_events, repeat_threshold=repeat_threshold)
        return list(res.get("escalations") or [])

    def advance_turn(self, turn: int, *, scene_cursor: Mapping[str, Any] | None = None) -> None:
        self._current_turn = max(self._current_turn, int(turn))
        if scene_cursor is not None:
            self.record_scene_cursor(scene_cursor)

    def record_scene_cursor(self, cursor: Mapping[str, Any]) -> dict[str, Any] | None:
        norm = _normalize_cursor(cursor)
        if norm is None:
            return None
        prev = self._latest_scene_cursor
        if prev is not None and norm["epoch"] > prev["epoch"]:
            # Epoch reset invalidates prior-epoch verified proofs unless explicitly re-verified.
            for sg in self._subgoals.values():
                if sg.status == "verified" and sg.proof_cursor is not None and sg.proof_cursor["epoch"] < norm["epoch"]:
                    sg.status = "in_progress"
                    sg.proof_summary = f"invalidated_by_epoch_advance ({sg.proof_cursor['epoch']}->{norm['epoch']})"
        self._latest_scene_cursor = norm
        return deepcopy(norm)

    # ------------------------------------------------------------------
    # Bounded cross-turn working variables (`params["state"]`)
    # ------------------------------------------------------------------
    def set_var(self, key: str, value: Any) -> dict[str, Any]:
        k = str(key).strip()
        if not k or k.startswith("_"):
            return {"ok": False, "reason": "invalid_key"}
        if k not in self._vars and len(self._vars) >= self._max_vars:
            return {"ok": False, "reason": "max_vars_capacity_reached", "max_vars": self._max_vars}
        ok, clean, err = _json_safe_copy(value, max_bytes=self._max_var_bytes)
        if not ok:
            return {"ok": False, "reason": err}
        self._vars[k] = clean
        return {"ok": True, "key": k, "var_count": len(self._vars)}

    def get_var(self, key: str, default: Any = None) -> Any:
        return deepcopy(self._vars.get(str(key).strip(), default))

    def delete_var(self, key: str) -> bool:
        return self._vars.pop(str(key).strip(), None) is not None

    def export_vars_copy(self) -> dict[str, Any]:
        return deepcopy(self._vars)

    def sync_vars(self, updated: Mapping[str, Any]) -> dict[str, Any]:
        """Validate & commit a working dict returned/mutated by a sandboxed policy turn."""
        if not isinstance(updated, Mapping):
            return {"ok": False, "reason": "state_must_be_mapping", "rejected_keys": []}
        accepted: dict[str, Any] = {}
        rejected: dict[str, str] = {}
        for raw_k, val in updated.items():
            k = str(raw_k).strip()
            if not k or k.startswith("_"):
                rejected[str(raw_k)] = "invalid_key"
                continue
            if len(accepted) >= self._max_vars:
                rejected[k] = "max_vars_capacity_reached"
                continue
            ok, clean, err = _json_safe_copy(val, max_bytes=self._max_var_bytes)
            if not ok:
                rejected[k] = str(err)
                continue
            accepted[k] = clean
        self._vars = accepted
        return {"ok": len(rejected) == 0, "stored_keys": sorted(self._vars), "rejected": rejected}

    # ------------------------------------------------------------------
    # Evidence-bound Subgoal Ledger
    # ------------------------------------------------------------------
    def declare_subgoal(
        self,
        subgoal_id: str,
        description: str,
        *,
        target_entity_id: str | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        sid = str(subgoal_id).strip()
        if not sid:
            return {"ok": False, "reason": "empty_subgoal_id"}
        t = self._current_turn if turn is None else int(turn)
        if sid in self._subgoals:
            entry = self._subgoals[sid]
            entry.description = str(description).strip() or entry.description
            if target_entity_id is not None:
                entry.target_entity_id = str(target_entity_id)
            entry.updated_turn = t
        else:
            entry = SubgoalEntry(
                subgoal_id=sid,
                description=str(description).strip(),
                status="pending",
                target_entity_id=None if target_entity_id is None else str(target_entity_id),
                created_turn=t,
                updated_turn=t,
            )
            self._subgoals[sid] = entry
            self._subgoal_order.append(sid)
        return {"ok": True, "subgoal": entry.to_dict()}

    def update_subgoal_status(
        self,
        subgoal_id: str,
        status: str,
        *,
        reason: str | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        """Update non-verified status (`pending|in_progress|failed|skipped`).
        To mark a subgoal `verified`, callers MUST use `verify_subgoal` with a valid `SceneCursor` proof!
        """
        sid = str(subgoal_id).strip()
        st = str(status).strip().lower()
        if st == "verified":
            return {
                "ok": False,
                "reason": "verified_requires_cursor_proof",
                "hint": "Call verify_subgoal(subgoal_id, proof_cursor=..., proof_verdict=...) with EvidenceScene proof.",
            }
        if st not in VALID_SUBGOAL_STATUSES:
            return {"ok": False, "reason": f"invalid_status: {st!r}"}
        entry = self._subgoals.get(sid)
        if entry is None:
            return {"ok": False, "reason": f"unknown_subgoal_id: {sid!r}"}
        entry.status = st
        entry.updated_turn = self._current_turn if turn is None else int(turn)
        if st == "failed":
            entry.failure_reason = str(reason or "unspecified")
        elif reason:
            entry.proof_summary = str(reason)
        return {"ok": True, "subgoal": entry.to_dict()}

    def verify_subgoal(
        self,
        subgoal_id: str,
        *,
        proof_cursor: Mapping[str, Any] | None,
        proof_verdict: str,
        proof_source: str = "evidencescene",
        proof_summary: str = "",
        turn: int | None = None,
    ) -> dict[str, Any]:
        """Mark a subgoal `verified` ONLY when backed by a valid, same-epoch SceneCursor and passing verdict."""
        sid = str(subgoal_id).strip()
        entry = self._subgoals.get(sid)
        if entry is None:
            return {"ok": False, "reason": f"unknown_subgoal_id: {sid!r}"}
        norm_cur = _normalize_cursor(proof_cursor)
        if norm_cur is None:
            return {
                "ok": False,
                "reason": "missing_or_invalid_proof_cursor",
                "hint": "Attach a real EvidenceScene cursor dict with integer epoch >= 0 and revision >= 1.",
            }
        if self._latest_scene_cursor is not None and norm_cur["epoch"] != self._latest_scene_cursor["epoch"]:
            return {
                "ok": False,
                "reason": "stale_proof_cursor_epoch",
                "proof_epoch": norm_cur["epoch"],
                "current_epoch": self._latest_scene_cursor["epoch"],
            }
        verdict = str(proof_verdict or "").strip().lower()
        if verdict in BLOCKING_PROOF_VERDICTS or verdict not in PASSING_PROOF_VERDICTS:
            return {
                "ok": False,
                "reason": "proof_verdict_not_passing",
                "proof_verdict": verdict,
                "passing_verdicts": sorted(PASSING_PROOF_VERDICTS),
            }
        entry.status = "verified"
        entry.proof_cursor = norm_cur
        entry.proof_verdict = verdict
        entry.proof_source = str(proof_source or "evidencescene")
        entry.proof_summary = str(proof_summary or "")
        entry.failure_reason = None
        entry.updated_turn = self._current_turn if turn is None else int(turn)
        return {"ok": True, "subgoal": entry.to_dict()}

    def assess_completion_readiness(self) -> dict[str, Any]:
        """Check whether all declared subgoals have valid 3D cursor verification."""
        declared = [self._subgoals[sid] for sid in self._subgoal_order if sid in self._subgoals]
        unverified = [
            {
                "subgoal_id": sg.subgoal_id,
                "description": sg.description,
                "status": sg.status,
                "has_proof_cursor": sg.proof_cursor is not None,
                "failure_reason": sg.failure_reason,
            }
            for sg in declared
            if sg.status not in {"verified", "skipped"}
        ]
        ready = len(unverified) == 0
        all_unverified_explicitly_failed = bool(unverified) and all(
            u["status"] == "failed" and bool((u.get("failure_reason") or "").strip())
            for u in unverified
        )
        return {
            "ready_to_finish": ready,
            "declared_count": len(declared),
            "verified_count": sum(1 for sg in declared if sg.status == "verified"),
            "unverified_subgoals": unverified,
            "all_unverified_explicitly_failed": all_unverified_explicitly_failed,
            "reason": "all_declared_subgoals_verified" if ready else "unverified_subgoals_remaining",
        }

    # ------------------------------------------------------------------
    # Mobile Visited Station Map
    # ------------------------------------------------------------------
    def record_station(
        self,
        *,
        base_world_xy_m: Sequence[float],
        base_yaw_rad: float,
        turn: int | None = None,
        observed_entity_ids: Sequence[str] = (),
        blocked_direction: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        bx, by = float(base_world_xy_m[0]), float(base_world_xy_m[1])
        byaw = _wrap_rad(float(base_yaw_rad))
        t = self._current_turn if turn is None else int(turn)

        matched: StationRecord | None = None
        best_dist = float("inf")
        for rec in self._stations:
            d = math.hypot(bx - rec.base_world_xy_m[0], by - rec.base_world_xy_m[1])
            dyaw = abs(_wrap_rad(byaw - rec.base_yaw_rad))
            if d <= self._station_merge_dist_m and dyaw <= self._station_merge_yaw_rad and d < best_dist:
                best_dist = d
                matched = rec

        if matched is None:
            if len(self._stations) >= self._max_stations:
                self._stations.pop(0)
            sid = f"station_{len(self._stations) + 1}"
            matched = StationRecord(
                station_id=sid,
                base_world_xy_m=(bx, by),
                base_yaw_rad=byaw,
                first_turn=t,
                last_turn=t,
                visit_count=1,
            )
            self._stations.append(matched)
        else:
            matched.base_world_xy_m = (bx, by)
            matched.base_yaw_rad = byaw
            matched.last_turn = max(matched.last_turn, t)
            matched.visit_count += 1

        for eid in observed_entity_ids:
            es = str(eid).strip()
            if es and es not in matched.observed_entity_ids:
                matched.observed_entity_ids.append(es)
        if blocked_direction:
            bd = str(blocked_direction).strip()
            if bd and bd not in matched.blocked_directions:
                matched.blocked_directions.append(bd)
        if note:
            ns = str(note).strip()[:120]
            if ns and (not matched.notes or matched.notes[-1] != ns):
                matched.notes.append(ns)
                if len(matched.notes) > 6:
                    matched.notes = matched.notes[-6:]
        return {"ok": True, "station": matched.to_dict()}

    def find_stations_with_entity(self, entity_id: str) -> list[dict[str, Any]]:
        target = str(entity_id).strip()
        return [rec.to_dict() for rec in self._stations if target in rec.observed_entity_ids]

    # ------------------------------------------------------------------
    # Explicit Actor Attention & Anti-Repeat Hypothesis Ledger
    # ------------------------------------------------------------------
    def set_attention(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        turn: int | None = None,
        max_items: int = 3,
    ) -> dict[str, Any]:
        """Set up to 3 active provisional concerns (`{concern, check, when}`); strictly tagged `actor_judgment`."""
        t = self._current_turn if turn is None else int(turn)
        cleaned: list[AttentionEntry] = []
        for raw in list(items or [])[: max(1, int(max_items))]:
            if not isinstance(raw, Mapping):
                continue
            concern = str(raw.get("concern") or "").strip()[:320]
            check = str(raw.get("check") or "").strip()[:320]
            when = str(raw.get("when") or "").strip()[:160]
            if not concern:
                continue
            cleaned.append(
                AttentionEntry(
                    concern=concern,
                    check=check or "verify against fresh camera and EvidenceScene measurements",
                    when=when or "before dependent physical step",
                    updated_turn=t,
                )
            )
        self._attention = cleaned
        return {
            "ok": True,
            "count": len(self._attention),
            "attention": [a.to_dict() for a in self._attention],
            "note": "Attention entries are provisional actor judgments, never verified world state.",
        }

    def record_attempt_hypothesis(
        self,
        *,
        target_key: str,
        approach_signature: str,
        outcome: str,
        next_change: str = "",
        turn: int | None = None,
    ) -> dict[str, Any]:
        """Record a physical attempt outcome and warn when repeating the same ineffective approach signature."""
        tk = str(target_key).strip()[:80]
        sig = str(approach_signature).strip()[:160]
        out = str(outcome).strip().lower()[:64]
        nxt = str(next_change or "").strip()[:240]
        if not tk or not sig:
            return {"ok": False, "reason": "target_key_and_approach_signature_required"}
        t = self._current_turn if turn is None else int(turn)
        entry = AttemptHypothesisEntry(
            target_key=tk,
            approach_signature=sig,
            outcome=out or "unknown",
            next_change=nxt,
            turn=t,
        )
        self._attempt_hypotheses.append(entry)
        if len(self._attempt_hypotheses) > 32:
            self._attempt_hypotheses = self._attempt_hypotheses[-32:]
        same_non_pass = [
            h
            for h in self._attempt_hypotheses
            if h.target_key == tk and h.approach_signature == sig and h.outcome not in PASSING_PROOF_VERDICTS
        ]
        repeat_warn = len(same_non_pass) >= 2
        return {
            "ok": True,
            "entry": entry.to_dict(),
            "repeat_count_for_signature": len(same_non_pass),
            "repeat_pattern_warning": repeat_warn,
            "advice": (
                f"Repeated ineffective pattern ({len(same_non_pass)}x) on `{tk}` with `{sig}` — change contact axis, tool orientation, base stance, or strategy before retrying."
                if repeat_warn
                else None
            ),
        }

    def _active_repeat_warnings(self) -> list[dict[str, Any]]:
        counts: dict[tuple[str, str], int] = {}
        for h in self._attempt_hypotheses:
            if h.outcome not in PASSING_PROOF_VERDICTS:
                k = (h.target_key, h.approach_signature)
                counts[k] = counts.get(k, 0) + 1
        return [
            {"target_key": tk, "approach_signature": sig, "non_passing_attempts": cnt}
            for (tk, sig), cnt in counts.items()
            if cnt >= 2
        ]

    # ------------------------------------------------------------------
    # Full-Episode Turn Digest & Serialization
    @property
    def hotspots(self) -> FailedHotspotRegistry:
        return self._hotspots

    def record_failed_hotspot(
        self,
        *,
        effector_id: str,
        action: str,
        xyz_m: Sequence[float],
        reason: str,
        turn: int | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._hotspots.record_failure(
            effector_id=effector_id,
            action=action,
            xyz_m=xyz_m,
            reason=reason,
            turn=self._current_turn if turn is None else int(turn),
            detail=detail,
        )

    def clear_failed_hotspot(
        self,
        *,
        effector_id: str,
        xy_m: Sequence[float],
        radius_m: float | None = None,
    ) -> int:
        return self._hotspots.clear_on_success(effector_id=effector_id, xy_m=xy_m, radius_m=radius_m)

    # ------------------------------------------------------------------
    def record_turn_digest(
        self,
        *,
        turn: int,
        steps_before: int,
        steps_after: int,
        actions: Sequence[str],
        summary: str,
        error: str | None = None,
        scene_revision: int | None = None,
    ) -> None:
        entry = TurnDigestEntry(
            turn=int(turn),
            steps_before=int(steps_before),
            steps_after=int(steps_after),
            actions=[str(a) for a in actions],
            summary=str(summary or ""),
            error=None if error is None else str(error),
            scene_revision=scene_revision,
        )
        self._turn_digest.append(entry)
        if len(self._turn_digest) > self._max_digest_entries:
            self._turn_digest = self._turn_digest[-self._max_digest_entries :]

    def prompt_view(self, *, recent_turns_excluded: int = 5) -> dict[str, Any]:
        """Compact JSON view for LLM prompt injection (replaces 4-turn truncation amnesia)."""
        older_digest = self._turn_digest[:-recent_turns_excluded] if recent_turns_excluded > 0 else self._turn_digest
        out: dict[str, Any] = {
            "contract_version": EPISODE_STATE_CONTRACT_VERSION,
            "current_turn": self._current_turn,
            "latest_scene_cursor": deepcopy(self._latest_scene_cursor),
            "subgoals": [self._subgoals[sid].to_dict() for sid in self._subgoal_order if sid in self._subgoals],
            "completion_readiness": self.assess_completion_readiness(),
            "attention": [a.to_dict() for a in self._attention],
            "visited_stations": [rec.to_dict() for rec in self._stations],
            "working_vars": deepcopy(self._vars),
            "earlier_turns_digest": [e.to_dict() for e in older_digest],
        }
        repeat_warns = self._active_repeat_warnings()
        if repeat_warns:
            out["repeat_pattern_warnings"] = repeat_warns
        failed_hotspots = self._hotspots.export()
        if failed_hotspots:
            out["failed_hotspots"] = failed_hotspots
        if self._last_command_id:
            out["last_command_id"] = self._last_command_id
        stall_hints = self.active_stall_escalations()
        if stall_hints:
            out["stall_escalation_hints"] = stall_hints
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": EPISODE_STATE_CONTRACT_VERSION,
            "current_turn": self._current_turn,
            "latest_scene_cursor": deepcopy(self._latest_scene_cursor),
            "last_command_id": self._last_command_id,
            "vars": deepcopy(self._vars),
            "subgoals": [self._subgoals[sid].to_dict() for sid in self._subgoal_order if sid in self._subgoals],
            "attention": [a.to_dict() for a in self._attention],
            "attempt_hypotheses": [h.to_dict() for h in self._attempt_hypotheses],
            "failed_hotspots": self._hotspots.to_list(),
            "stall_events": deepcopy(self._stall_events),
            "stations": [rec.to_dict() for rec in self._stations],
            "turn_digest": [e.to_dict() for e in self._turn_digest],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EpisodeBlackboard":
        bb = cls()
        bb._current_turn = int(raw.get("current_turn", 0))
        bb._latest_scene_cursor = _normalize_cursor(raw.get("latest_scene_cursor"))
        if raw.get("last_command_id"):
            bb._last_command_id = str(raw["last_command_id"])
        if isinstance(raw.get("vars"), Mapping):
            bb.sync_vars(raw["vars"])
        for sg_raw in raw.get("subgoals", []):
            sg = SubgoalEntry.from_dict(sg_raw)
            bb._subgoals[sg.subgoal_id] = sg
            bb._subgoal_order.append(sg.subgoal_id)
        for att_raw in raw.get("attention", []):
            bb._attention.append(AttentionEntry.from_dict(att_raw))
        for hyp_raw in raw.get("attempt_hypotheses", []):
            bb._attempt_hypotheses.append(AttemptHypothesisEntry.from_dict(hyp_raw))
        if isinstance(raw.get("failed_hotspots"), Sequence) and not isinstance(raw.get("failed_hotspots"), (str, bytes)):
            bb._hotspots = FailedHotspotRegistry.from_list(raw["failed_hotspots"])
        if isinstance(raw.get("stall_events"), Sequence) and not isinstance(raw.get("stall_events"), (str, bytes)):
            bb._stall_events = [dict(ev) for ev in raw["stall_events"] if isinstance(ev, Mapping)][-64:]
        for st_raw in raw.get("stations", []):
            bb._stations.append(StationRecord.from_dict(st_raw))
        for td_raw in raw.get("turn_digest", []):
            bb._turn_digest.append(TurnDigestEntry.from_dict(td_raw))
        return bb
