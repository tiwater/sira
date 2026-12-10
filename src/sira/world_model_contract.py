"""Transport- and embodiment-agnostic Latent World-Model Gate Contract v1 (`EvidenceScene <-> SIRA`).

Pure Python stdlib (zero third-party dependencies).

Producer & State Ownership Boundaries (`AGENTS.md` invariants):
1. **Perception Owner (`EvidenceScene` / `spatial_contract.py`)**:
   - Owns calibrated camera frames, `SceneCursor(scene_id, epoch, revision)`, `ClockTimestamp(clock_id, ns)`,
     3D occupancy/occlusion geometry, and workspace ROI coordinates.
2. **Latent World-Model Gate (`LatentWorldModelGatePlugin`, this module)**:
   - Consumes cursor-bound keyframe observations before and after discrete actions (`z_t -> z_{t+1}`)
     and scores candidate continuous/discrete action vectors in latent space (`< 2 ms` on GPU).
   - **Advisory & Screening Role Only (`authoritative_completion = False`)**:
     World-model outputs NEVER fabricate scene entities, NEVER override physical/sensor completion checks,
     and NEVER trigger automatic retries of non-idempotent host actions.
3. **SIRA Policy Execution (`sandbox.py` / `GovernedMcpProxy`)**:
   - Owns control-flow branching (re-centering, operator handoff, reconciliation) and SQLite intent journaling.
4. **Host Actuation**:
   - Owns high-rate (`100-200 Hz`) joint/impedance control and hardware safety limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

from .contracts import digest
from .spatial_contract import ClockTimestamp, SceneCursor

if TYPE_CHECKING:
    from .mcp_protocol import McpServer


WORLD_MODEL_CONTRACT_VERSION = "sira.world_model_gate.v1"

VALID_EVIDENCE_SOURCES = frozenset({"fixture", "simulator", "recorded_data", "physical_robot"})
VALID_SURPRISE_STATUSES = frozenset(
    {
        "nominal",
        "surprise_alert",
        "stale_or_discontinuous_cursor",
        "cross_clock_or_inverted_time",
        "unknown_uncalibrated",
        "unavailable",
    }
)
VALID_SCREENING_STATUSES = frozenset({"ok", "unknown_uncalibrated", "unavailable"})


@dataclass(frozen=True)
class StationROISpec:
    """Normalized `[x1, y1, x2, y2]` (`0..1`) functional crop bound to a named camera stream."""

    roi_id: str
    camera_id: str
    norm_box_xyxy: tuple[float, float, float, float]
    patch_grid_hw: tuple[int, int] = (2, 2)

    def __post_init__(self) -> None:
        if not isinstance(self.roi_id, str) or not self.roi_id.strip():
            raise ValueError("StationROISpec.roi_id must be non-empty")
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("StationROISpec.camera_id must be non-empty")
        if len(self.norm_box_xyxy) != 4:
            raise ValueError("norm_box_xyxy must have 4 floats (x1, y1, x2, y2)")
        x1, y1, x2, y2 = (float(v) for v in self.norm_box_xyxy)
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(f"Invalid normalized ROI box {self.norm_box_xyxy!r}; expected 0 <= x1 < x2 <= 1")
        gh, gw = int(self.patch_grid_hw[0]), int(self.patch_grid_hw[1])
        if gh < 1 or gw < 1 or gh > 16 or gw > 16:
            raise ValueError(f"Invalid patch_grid_hw {self.patch_grid_hw!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "roi_id": self.roi_id,
            "camera_id": self.camera_id,
            "norm_box_xyxy": [round(float(v), 6) for v in self.norm_box_xyxy],
            "patch_grid_hw": [int(self.patch_grid_hw[0]), int(self.patch_grid_hw[1])],
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "StationROISpec":
        box = raw.get("norm_box_xyxy") or (0.0, 0.0, 1.0, 1.0)
        grid = raw.get("patch_grid_hw") or (2, 2)
        return cls(
            roi_id=str(raw["roi_id"]),
            camera_id=str(raw["camera_id"]),
            norm_box_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            patch_grid_hw=(int(grid[0]), int(grid[1])),
        )


@dataclass(frozen=True)
class LatentKeyframeState:
    """Cursor- and clock-bound latent keyframe snapshot (`z_t`) owned by the perception/WM boundary."""

    keyframe_id: str
    cursor: SceneCursor
    observation_time: ClockTimestamp
    evidence_source: str
    roi_ids: tuple[str, ...]
    latent_dim: int
    latent_sha256: str
    encode_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.keyframe_id.strip():
            raise ValueError("keyframe_id must be non-empty")
        if self.evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source {self.evidence_source!r}")
        if self.latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if self.encode_latency_ms < 0.0 or not math.isfinite(self.encode_latency_ms):
            raise ValueError("encode_latency_ms must be finite and nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "keyframe_id": self.keyframe_id,
            "cursor": self.cursor.to_dict(),
            "observation_time": self.observation_time.to_dict(),
            "evidence_source": self.evidence_source,
            "roi_ids": list(self.roi_ids),
            "latent_dim": int(self.latent_dim),
            "latent_sha256": self.latent_sha256,
            "encode_latency_ms": round(float(self.encode_latency_ms), 3),
        }


@dataclass(frozen=True)
class TransitionSurpriseAssessment:
    """Advisory post-action latent transition residual (`||z_{t+1}^obs - T_theta(z_t, a_t)||_2`).

    Invariants:
    - `authoritative_completion` is ALWAYS `False` (never overrides sensor/host verification).
    - `auto_retry_permitted` is `False` whenever `action_idempotent` is `False` (unknown physical outcomes
      on non-idempotent actions require SIRA reconciliation, never blind retry).
    """

    status: str  # nominal | surprise_alert | stale_or_discontinuous_cursor | cross_clock_or_inverted_time | unknown_uncalibrated | unavailable
    action_name: str
    action_idempotent: bool
    surprise_l2: float | None
    calibrated_threshold: float | None
    roi_surprises: Mapping[str, float] = field(default_factory=dict)
    before_cursor: SceneCursor | None = None
    after_cursor: SceneCursor | None = None
    evidence_source: str = "simulator"
    infer_latency_ms: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_SURPRISE_STATUSES:
            raise ValueError(f"Invalid surprise assessment status: {self.status!r}")
        if self.evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source: {self.evidence_source!r}")
        if self.surprise_l2 is not None and (not math.isfinite(self.surprise_l2) or self.surprise_l2 < 0.0):
            raise ValueError("surprise_l2 must be finite and nonnegative")

    @property
    def authoritative_completion(self) -> bool:
        return False

    @property
    def anomaly_detected(self) -> bool:
        return self.status == "surprise_alert"

    @property
    def requires_reconciliation_or_handoff(self) -> bool:
        if self.status in ("stale_or_discontinuous_cursor", "cross_clock_or_inverted_time", "unavailable"):
            return True
        if self.status == "surprise_alert" and not self.action_idempotent:
            return True
        return False

    @property
    def auto_recovery_permitted(self) -> bool:
        return self.status == "surprise_alert" and bool(self.action_idempotent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": WORLD_MODEL_CONTRACT_VERSION,
            "status": self.status,
            "anomaly_detected": self.anomaly_detected,
            "authoritative_completion": False,
            "action_name": self.action_name,
            "action_idempotent": bool(self.action_idempotent),
            "auto_recovery_permitted": self.auto_recovery_permitted,
            "requires_reconciliation_or_handoff": self.requires_reconciliation_or_handoff,
            "surprise_l2": round(float(self.surprise_l2), 5) if self.surprise_l2 is not None else None,
            "calibrated_threshold": (
                round(float(self.calibrated_threshold), 5) if self.calibrated_threshold is not None else None
            ),
            "roi_surprises": {str(k): round(float(v), 5) for k, v in self.roi_surprises.items()},
            "before_cursor": self.before_cursor.to_dict() if self.before_cursor else None,
            "after_cursor": self.after_cursor.to_dict() if self.after_cursor else None,
            "evidence_source": self.evidence_source,
            "infer_latency_ms": round(float(self.infer_latency_ms), 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CounterfactualScreeningResult:
    """Pre-action latent rollout screening over candidate action parameterizations."""

    status: str  # ok | unknown_uncalibrated | unavailable
    action_name: str
    keyframe_id: str
    recommended_index: int | None
    recommended_action: Mapping[str, Any] | None
    candidate_risks: tuple[float, ...]
    safe_threshold: float = 0.35
    all_candidates_unsafe: bool = False
    evidence_source: str = "simulator"
    infer_latency_ms: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_SCREENING_STATUSES:
            raise ValueError(f"Invalid screening status: {self.status!r}")
        if self.evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid evidence_source: {self.evidence_source!r}")
        for r in self.candidate_risks:
            if not math.isfinite(r) or r < 0.0 or r > 1.0:
                raise ValueError(f"Candidate risk {r!r} must be a finite probability in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": WORLD_MODEL_CONTRACT_VERSION,
            "status": self.status,
            "authoritative_completion": False,
            "action_name": self.action_name,
            "keyframe_id": self.keyframe_id,
            "recommended_index": self.recommended_index,
            "recommended_action": dict(self.recommended_action) if self.recommended_action is not None else None,
            "candidate_risks": [round(float(r), 5) for r in self.candidate_risks],
            "safe_threshold": round(float(self.safe_threshold), 4),
            "all_candidates_unsafe": bool(self.all_candidates_unsafe),
            "evidence_source": self.evidence_source,
            "infer_latency_ms": round(float(self.infer_latency_ms), 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class WorldModelCheckpointManifest:
    """Provenance-explicit metadata for a self-supervised latent world-model checkpoint."""

    model_id: str
    backbone_id: str
    training_evidence_source: str
    hardware_approval: bool
    roi_specs: tuple[StationROISpec, ...]
    action_names: tuple[str, ...]
    action_dim: int
    latent_dim: int
    nominal_train_episodes: int
    nominal_calib_episodes: int
    anomaly_labels_used: int
    calibrated_thresholds: Mapping[str, float]
    weights_sha256: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.training_evidence_source not in VALID_EVIDENCE_SOURCES:
            raise ValueError(f"Invalid training_evidence_source: {self.training_evidence_source!r}")
        if self.anomaly_labels_used != 0:
            raise ValueError("Self-supervised nominal world model manifest must have anomaly_labels_used == 0")
        if self.action_dim <= 0 or self.latent_dim <= 0:
            raise ValueError("action_dim and latent_dim must be positive")

    def roi_layout_sha256(self) -> str:
        return digest([r.to_dict() for r in self.roi_specs])

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": WORLD_MODEL_CONTRACT_VERSION,
            "model_id": self.model_id,
            "backbone_id": self.backbone_id,
            "training_evidence_source": self.training_evidence_source,
            "hardware_approval": bool(self.hardware_approval),
            "roi_layout_sha256": self.roi_layout_sha256(),
            "roi_specs": [r.to_dict() for r in self.roi_specs],
            "action_names": list(self.action_names),
            "action_dim": int(self.action_dim),
            "latent_dim": int(self.latent_dim),
            "nominal_train_episodes": int(self.nominal_train_episodes),
            "nominal_calib_episodes": int(self.nominal_calib_episodes),
            "anomaly_labels_used": int(self.anomaly_labels_used),
            "calibrated_thresholds": {str(k): round(float(v), 5) for k, v in self.calibrated_thresholds.items()},
            "weights_sha256": self.weights_sha256,
            "notes": self.notes,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "WorldModelCheckpointManifest":
        return cls(
            model_id=str(raw["model_id"]),
            backbone_id=str(raw["backbone_id"]),
            training_evidence_source=str(raw["training_evidence_source"]),
            hardware_approval=bool(raw.get("hardware_approval", False)),
            roi_specs=tuple(StationROISpec.from_mapping(r) for r in (raw.get("roi_specs") or ())),
            action_names=tuple(str(a) for a in (raw.get("action_names") or ())),
            action_dim=int(raw["action_dim"]),
            latent_dim=int(raw["latent_dim"]),
            nominal_train_episodes=int(raw.get("nominal_train_episodes", 0)),
            nominal_calib_episodes=int(raw.get("nominal_calib_episodes", 0)),
            anomaly_labels_used=int(raw.get("anomaly_labels_used", 0)),
            calibrated_thresholds={
                str(k): float(v) for k, v in dict(raw.get("calibrated_thresholds") or {}).items()
            },
            weights_sha256=str(raw["weights_sha256"]),
            notes=str(raw.get("notes") or ""),
        )


def validate_keyframe_transition_pair(
    before: LatentKeyframeState,
    after: LatentKeyframeState,
) -> tuple[bool, str, str]:
    """Validate cursor continuity & same-clock temporal monotonicity across `(before -> after)`.

    Prevents identity drift, scene resets, or cached stale frames from masquerading as valid
    post-action observations.
    """
    if before.cursor.scene_id != after.cursor.scene_id:
        return False, "stale_or_discontinuous_cursor", "scene_id_changed_across_transition"
    if before.cursor.epoch != after.cursor.epoch:
        return False, "stale_or_discontinuous_cursor", "epoch_reset_across_transition"
    if after.cursor.revision <= before.cursor.revision:
        return False, "stale_or_discontinuous_cursor", "after_revision_not_strictly_newer"
    if before.observation_time.clock_id != after.observation_time.clock_id:
        return False, "cross_clock_or_inverted_time", "cross_clock_domain_comparison_invalid"
    if after.observation_time.ns <= before.observation_time.ns:
        return False, "cross_clock_or_inverted_time", "after_observation_ns_not_strictly_newer"
    if before.roi_ids != after.roi_ids or before.latent_dim != after.latent_dim:
        return False, "unavailable", "roi_layout_or_latent_dim_mismatch"
    return True, "ok", ""


def calibrate_conformal_surprise_threshold(
    clean_residuals: Sequence[float],
    *,
    quantile: float = 0.99,
    safety_margin_scale: float = 1.25,
    min_additive_pad: float = 0.015,
) -> float:
    """Compute finite-sample conformal upper surprise bound from clean nominal calibration runs (`0` fault labels)."""
    vals = sorted(float(v) for v in clean_residuals if math.isfinite(v) and v >= 0.0)
    if not vals:
        raise ValueError("clean_residuals must contain at least one finite nonnegative residual")
    q = max(0.50, min(1.0, float(quantile)))
    n = len(vals)
    # Finite-sample conformal rank ceil((n + 1) * q) - 1, clamped to [0, n - 1]
    idx = min(n - 1, max(0, math.ceil((n + 1) * q) - 1))
    base = vals[idx]
    return round(base * float(safety_margin_scale) + float(min_additive_pad), 5)


@runtime_checkable
class LatentWorldModelGatePlugin(Protocol):
    """Standard plugin interface bridging `EvidenceScene` observations and `SIRA` governed policies."""

    evidence_source: str

    def manifest(self) -> WorldModelCheckpointManifest | None: ...

    def capture_keyframe_from_host(self) -> LatentKeyframeState: ...

    def assess_transition(
        self,
        *,
        before_keyframe_id: str,
        after_keyframe_id: str,
        action_name: str,
        action_vec: Sequence[float],
        action_idempotent: bool = True,
        focus_roi_ids: Sequence[str] | None = None,
    ) -> TransitionSurpriseAssessment: ...

    def screen_candidate_actions(
        self,
        *,
        keyframe_id: str,
        action_name: str,
        candidates: Sequence[Mapping[str, Any]],
        action_vecs: Sequence[Sequence[float]],
        tie_break_costs: Sequence[float] | None = None,
    ) -> CounterfactualScreeningResult: ...


def register_world_model_mcp_tools(
    server: McpServer,
    gate: LatentWorldModelGatePlugin,
    *,
    lock: threading.RLock | None = None,
    tool_prefix: str = "wm",
) -> tuple[str, ...]:
    """Register read-only, idempotent world-model keyframe & screening tools onto an `McpServer`.

    Registered tools (`read_only=True, idempotent=True`):
    - `<prefix>_capture_keyframe`: Capture & cache a cursor-bound latent keyframe (`~1.2 ms` GPU).
    - `<prefix>_assess_transition`: Evaluate post-action transition surprise residual (`< 0.3 ms` GPU).
    - `<prefix>_screen_actions`: Score counterfactual action parameterizations before execution (`< 0.5 ms` GPU).
    """
    from .mcp_protocol import McpToolSpec

    pfx = (tool_prefix or "wm").strip().rstrip("_")
    guard = lock or threading.RLock()

    t_cap = f"{pfx}_capture_keyframe"
    t_ass = f"{pfx}_assess_transition"
    t_scr = f"{pfx}_screen_actions"

    def _handle_capture(_args: Mapping[str, Any]) -> dict[str, Any]:
        with guard:
            kf = gate.capture_keyframe_from_host()
            return {"status": "ok", **kf.to_dict()}

    def _handle_assess(args: Mapping[str, Any]) -> dict[str, Any]:
        with guard:
            res = gate.assess_transition(
                before_keyframe_id=str(args["before_keyframe_id"]),
                after_keyframe_id=str(args["after_keyframe_id"]),
                action_name=str(args["action_name"]),
                action_vec=[float(x) for x in (args.get("action_vec") or ())],
                action_idempotent=bool(args.get("action_idempotent", True)),
                focus_roi_ids=[str(r) for r in args["focus_roi_ids"]] if args.get("focus_roi_ids") else None,
            )
            return res.to_dict()

    def _handle_screen(args: Mapping[str, Any]) -> dict[str, Any]:
        with guard:
            cands = [dict(c) for c in (args.get("candidates") or ())]
            avecs = [[float(x) for x in row] for row in (args.get("action_vecs") or ())]
            tcosts = [float(c) for c in args["tie_break_costs"]] if args.get("tie_break_costs") else None
            res = gate.screen_candidate_actions(
                keyframe_id=str(args["keyframe_id"]),
                action_name=str(args["action_name"]),
                candidates=cands,
                action_vecs=avecs,
                tie_break_costs=tcosts,
            )
            return res.to_dict()

    server.register_tool(
        McpToolSpec(
            name=t_cap,
            description="Capture cursor-bound DINOv2 latent keyframe from active EvidenceScene camera streams.",
            input_schema={"type": "object", "properties": {}},
            read_only=True,
            idempotent=True,
        ),
        _handle_capture,
    )
    server.register_tool(
        McpToolSpec(
            name=t_ass,
            description="Advisory post-action latent transition surprise check (never overrides completion truth).",
            input_schema={
                "type": "object",
                "properties": {
                    "before_keyframe_id": {"type": "string"},
                    "after_keyframe_id": {"type": "string"},
                    "action_name": {"type": "string"},
                    "action_vec": {"type": "array", "items": {"type": "number"}},
                    "action_idempotent": {"type": "boolean", "default": True},
                    "focus_roi_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["before_keyframe_id", "after_keyframe_id", "action_name", "action_vec"],
            },
            read_only=True,
            idempotent=True,
        ),
        _handle_assess,
    )
    server.register_tool(
        McpToolSpec(
            name=t_scr,
            description="Batch-screen candidate action parameterizations in latent space before execution.",
            input_schema={
                "type": "object",
                "properties": {
                    "keyframe_id": {"type": "string"},
                    "action_name": {"type": "string"},
                    "candidates": {"type": "array", "items": {"type": "object"}},
                    "action_vecs": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "tie_break_costs": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["keyframe_id", "action_name", "candidates", "action_vecs"],
            },
            read_only=True,
            idempotent=True,
        ),
        _handle_screen,
    )
    return (t_cap, t_ass, t_scr)


def plan_oriented_receptacle_slots(
    *,
    receptacle_center_xy_m: Sequence[float],
    receptacle_bbox_xy_m: Sequence[float],
    object_extent_major_m: float,
    object_extent_minor_m: float,
    target_yaw_rad: float,
    receptacle_yaw_rad: float | None = None,
    receptacle_extent_major_m: float | None = None,
    receptacle_extent_minor_m: float | None = None,
    occupied_footprints: Sequence[Mapping[str, Any]] = (),
    wall_margin_ratio: float = 0.19,
    min_clearance_m: float = 0.008,
    top_k: int = 4,
) -> dict[str, Any]:
    """Category-agnostic 2D oriented-footprint receptacle slot planner (pure Python stdlib).

    Works identically across beverage cup carriers (2x2 circular cups), pastry trays, plates,
    soft towels, and arbitrarily rotated cartons/caddies without object-category lookup tables:
    1. Solves packing inside the receptacle's own local oriented frame `(e_u, e_v)` when
       `receptacle_yaw_rad` / `receptacle_extent_*` are supplied (falling back cleanly to
       axis-aligned `receptacle_bbox_xy_m` when omitted), preventing corner spills on angled trays/boxes.
    2. Projects `(object_extent_major_m, object_extent_minor_m)` rotated by `yaw_rel` onto local
       receptacle axes `(half_u, half_v)` and reports `recommended_yaw_rad` aligned with the
       receptacle's major axis when an unaligned heading would clip interior walls.
    3. Applies corner/wall-first bin-packing bias and minimizes Minimum-Translation-Vector (MTV)
       bounding-box penetration against all `occupied_footprints` already inside the receptacle.
    """
    if len(receptacle_center_xy_m) != 2 or len(receptacle_bbox_xy_m) != 4:
        raise ValueError("Expected receptacle_center_xy_m=[cx, cy] and receptacle_bbox_xy_m=[x0, y0, x1, y1]")
    cx, cy = float(receptacle_center_xy_m[0]), float(receptacle_center_xy_m[1])
    x0, y0, x1, y1 = (float(v) for v in receptacle_bbox_xy_m)

    rec_yaw = float(receptacle_yaw_rad) if receptacle_yaw_rad is not None else 0.0
    cr, sr = math.cos(rec_yaw), math.sin(rec_yaw)
    if receptacle_extent_major_m is not None and receptacle_extent_minor_m is not None:
        span_u = max(0.030, float(receptacle_extent_major_m))
        span_v = max(0.030, float(receptacle_extent_minor_m))
    elif receptacle_yaw_rad is not None and abs(rec_yaw) > 1e-6:
        # Conservative inscribed spans when only AABB + yaw are provided
        aabb_x = max(0.030, abs(x1 - x0))
        aabb_y = max(0.030, abs(y1 - y0))
        span_u = max(0.030, abs(cr) * aabb_x + abs(sr) * aabb_y) * 0.82
        span_v = max(0.030, abs(sr) * aabb_x + abs(cr) * aabb_y) * 0.82
    else:
        span_u = max(0.030, abs(x1 - x0))
        span_v = max(0.030, abs(y1 - y0))

    obj_l = max(0.008, float(object_extent_major_m))
    obj_w = max(0.008, float(object_extent_minor_m))
    yaw = float(target_yaw_rad)

    margin = min(0.38, max(0.05, float(wall_margin_ratio)))
    usable_hu = max(0.015, 0.5 * (1.0 - 2.0 * margin) * span_u)
    usable_hv = max(0.015, 0.5 * (1.0 - 2.0 * margin) * span_v)

    def _wrap_pi(a: float) -> float:
        return math.atan2(math.sin(a), math.cos(a))

    yaw_rel = _wrap_pi(yaw - rec_yaw)
    c_rel, s_rel = abs(math.cos(yaw_rel)), abs(math.sin(yaw_rel))
    hu = 0.5 * (c_rel * obj_l + s_rel * obj_w)
    hv = 0.5 * (s_rel * obj_l + c_rel * obj_w)

    # Recommend the receptacle-aligned heading closest to target_yaw_rad (0 or pi along major axis,
    # or +-pi/2 if span_v > span_u) so elongated items fit comfortably inside rotated containers
    long_axis_yaw = rec_yaw if span_u >= span_v else _wrap_pi(rec_yaw + 0.5 * math.pi)
    cand_yaws = (_wrap_pi(long_axis_yaw), _wrap_pi(long_axis_yaw + math.pi))
    rec_target_yaw = min(cand_yaws, key=lambda y_opt: abs(_wrap_pi(y_opt - yaw)))

    slack_u = max(0.010, min(0.86 * usable_hu, usable_hu - 0.65 * hu))
    slack_v = max(0.010, min(0.86 * usable_hv, usable_hv - 0.65 * hv))
    clear_req = max(0.0, float(min_clearance_m))

    occ_parsed: list[tuple[float, float, float, float]] = []
    for item in occupied_footprints:
        c_raw = item.get("center_xy_m")
        if not c_raw or len(c_raw) < 2:
            continue
        ox_w, oy_w = float(c_raw[0]) - cx, float(c_raw[1]) - cy
        ou = cr * ox_w + sr * oy_w
        ov_loc = -sr * ox_w + cr * oy_w
        ol = max(0.008, float(item.get("extent_major_m", obj_l)))
        ow = max(0.008, float(item.get("extent_minor_m", obj_w)))
        oyaw_rel = _wrap_pi(float(item.get("yaw_rad", yaw)) - rec_yaw)
        oc, os_ = abs(math.cos(oyaw_rel)), abs(math.sin(oyaw_rel))
        ohu = 0.5 * (oc * ol + os_ * ow)
        ohv = 0.5 * (os_ * ol + oc * ow)
        occ_parsed.append((ou, ov_loc, ohu, ohv))

    u_grid = (-1.0, -0.5, 0.0, 0.5, 1.0)
    v_grid = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
    scored: list[tuple[float, float, float, float, float, float]] = []
    for u_frac in u_grid:
        du = u_frac * slack_u
        for v_frac in v_grid:
            dv = v_frac * slack_v
            overlap_pen = 0.0
            min_center_dist = 0.25
            for ou, ov_loc, ohu, ohv in occ_parsed:
                ddu, ddv = abs(du - ou), abs(dv - ov_loc)
                cdist = math.hypot(ddu, ddv)
                if cdist < min_center_dist:
                    min_center_dist = cdist
                clear_u = ddu - (hu + ohu)
                clear_v = ddv - (hv + ohv)
                if clear_u < clear_req and clear_v < clear_req:
                    mtv = min(clear_req - clear_u, clear_req - clear_v)
                    overlap_pen += 8.0 * mtv
                if cdist < 0.042:
                    overlap_pen += 4.0 * (0.042 - cdist)

            wall_tuck_bonus = 0.04 * (
                (abs(dv) / max(0.010, slack_v)) + 0.5 * (abs(du) / max(0.010, slack_u))
            )
            sep_bonus = 0.12 * min(0.08, min_center_dist) if occ_parsed else 0.0
            cost = overlap_pen - sep_bonus - wall_tuck_bonus
            sx = cx + cr * du - sr * dv
            sy = cy + sr * du + cr * dv
            scored.append((cost, sx, sy, overlap_pen, abs(du), abs(dv)))

    scored.sort(key=lambda entry: (entry[0], entry[4], -entry[5]))
    k_lim = max(1, int(top_k))
    selected: list[dict[str, Any]] = []
    for cost, sx, sy, ov, _, _ in scored:
        if any(math.hypot(sx - prev["xy_m"][0], sy - prev["xy_m"][1]) < 0.022 for prev in selected):
            continue
        selected.append(
            {
                "xy_m": [round(sx, 4), round(sy, 4)],
                "cost": round(cost, 5),
                "collision_free": ov <= 1e-6,
            }
        )
        if len(selected) >= k_lim:
            break
    if not selected and scored:
        cost, sx, sy, ov, _, _ = scored[0]
        selected.append({"xy_m": [round(sx, 4), round(sy, 4)], "cost": round(cost, 5), "collision_free": ov <= 1e-6})

    c_w, s_w = abs(math.cos(yaw)), abs(math.sin(yaw))
    hx_w = 0.5 * (c_w * obj_l + s_w * obj_w)
    hy_w = 0.5 * (s_w * obj_l + c_w * obj_w)
    return {
        "status": "ok",
        "authoritative_completion": False,
        "unit_heading_vec": [round(math.cos(yaw), 6), round(math.sin(yaw), 6)],
        "recommended_yaw_rad": round(rec_target_yaw, 4),
        "projected_object_half_xy_m": [round(hx_w, 4), round(hy_w, 4)],
        "usable_interior_half_xy_m": [round(usable_hu, 4), round(usable_hv, 4)],
        "slack_xy_m": [round(slack_u, 4), round(slack_v, 4)],
        "slots": selected,
    }
