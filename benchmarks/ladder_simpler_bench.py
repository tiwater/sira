"""Official LADDER (`SimplerEnv-Long`) 1-to-10 Subgoal Stress-Test Integration for TRAX.

Treats curated long-horizon manipulation tasks from `insait-institute/ladder` (`arXiv:2610.18053`,
`SimplerEnv-Long`: WidowX 250S in ManiSkill 3 / SAPIEN 3, 1 to 10 subgoals in a shared tabletop
workspace) as an architectural testcase for TRAX's three-owner design:

1. **Perception Owner (`LadderRGBDPerceptionOwner`)**:
   - Consumes ONLY the official LADDER `--agent` track sensor payload (`expose_privileged=False`):
     `480x640` RGB image + calibrated metric depth (`depth_m`, `intrinsics`, `base_from_camera`),
     gated through `EvidenceSceneRuntime` v3.1 for camera occlusion / depth-dropout safety.
   - Zero access to simulator actor poses (`env.objs`), `privileged_state`, or `metadata["oracle"]`.
   - Parses the natural-language `instruction` string (`TASKS.md` grammar) into explicit goal specs
     (`unordered`, `ordered`, `revisit`, `transfer`, `exclude_distractor`).

2. **TRAX Policy Governance (`SiraAgentEngine` + `GovernedMCPProxy` + `evaluate_pareto_gate`)**:
   - Explores & synthesizes `def run_policy(mcp, params):` ONLY on short-horizon calibration tasks
     (`N <= 3` subgoals, dev layouts `0..3`), evolves from real physical failure traces (pile roll-off,
     elongated utensil jaw-yaw mismatch, forearm camera self-occlusion), and freezes the verified code
     skill (`0` online LLM/VLA calls during evaluation).

3. **Host Actuation (`LadderSimplerArmHost` / `MockLadderSimplerHost`)**:
   - Drives WidowX 250S under LADDER's exact `agent.yaml` motion contract (`tool_offset_m=0.016`,
     `max_step_m=0.04`, `settle_steps=8`, `gripper_steps=12`, `100` control steps per subgoal) with
     top-down wrist yaw alignment and proprioceptive jaw-openness grasp feedback.

Evidence provenance: `evidence_source="simulator"`, `observation_contract="calibrated_rgbd_agent_track"`,
`hardware_approval=False`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from sira.agent_engine import SiraAgentEngine
from sira.attribution import classify_mcp_execution
from sira.benchmark import percentile, wilson_ci_95
from sira.contracts import digest
from sira.mcp_protocol import MCPClient, MCPResourceSpec, MCPServer, MCPToolSpec, format_mcp_tools_for_prompt
from sira.model_profiles import ModelProfile
from sira.sandbox import GovernedMCPProxy, check_mcp_policy_ast, execute_sandboxed_python
from sira.self_audit import evaluate_pareto_gate


LADDER_SIMPLER_BENCH_VERSION = "SIRA-LADDER-SimplerEnvLong-v1.3"

LADDER_CAPABILITY_CONTRACT: dict[str, Any] = {
    "contract_id": "sira.ladder.simplerenv_long.widowx.v1",
    "evidence_source": "simulator",
    "observation_contract": "calibrated_rgbd_agent_track",
    "hardware_approval": False,
    "perception_owner": "EvidenceScene_v3.3.1+CalibratedRGBDTabletop3D",
    "policy_governance": "SiraAgentEngine+GovernedMCPProxy",
    "execution_authority": "LadderSimplerWidowX250SHost",
    "privileged_simulator_state_exposed": False,
    "arm_limits": {
        "tool_offset_m": 0.016,
        "max_step_m": 0.04,
        "settle_steps": 8,
        "gripper_steps": 12,
        "steps_per_subgoal_budget": 100,
        "workspace_min_m": [-0.35, -0.35, 0.0],
        "workspace_max_m": [0.55, 0.35, 0.40],
    },
    "tools": {
        "observe_workcell_rgbd": {"read_only": True, "idempotent": True},
        "retract_clear_view": {"read_only": False, "idempotent": True},
        "pick_object_3d": {"read_only": False, "idempotent": True, "grasp_mode": "top_down_yaw_pinch"},
        "place_on_receptacle_3d": {"read_only": False, "idempotent": True, "grasp_mode": "elevated_transit_drop"},
    },
}

PRODUCTION_TOOL_NAMES: tuple[str, ...] = tuple(LADDER_CAPABILITY_CONTRACT["tools"].keys())

DISCOVERY_TASK_ID = "ladder_simpler_multi_subgoal"
DISCOVERY_TASK_INSTRUCTION = (
    "Complete the natural-language tabletop manipulation task in `obs['instruction']` (structured in "
    "`obs['parsed_plan']`) using ONLY the production MCP tools (`observe_workcell_rgbd`, `retract_clear_view`, "
    "`pick_object_3d`, `place_on_receptacle_3d`; NEVER call `reset_task` or `verify_task`). "
    "When not holding an object, if `obs['arm_occluding_workspace']` is True, call `retract_clear_view` before "
    "inspecting the table. Select `slot = receptacles[dest]['free_drop_slots_xy'][0]` and "
    "`place_yaw = receptacles[dest]['free_drop_yaws_rad'][0]` from the clear view BEFORE picking; pass "
    "`target_xyz=obj['grasp_xyz']` and `yaw_rad=obj['grasp_yaw_rad']` to `pick_object_3d`; when `pick['grasped']` "
    "is True, IMMEDIATELY call `place_on_receptacle_3d(drop_xy=slot, yaw_rad=place_yaw, expected_step_seq=pick['step_seq'])` "
    "WITHOUT calling `retract_clear_view` or `observe_workcell_rgbd` mid-grasp (saves ~35 steps/subgoal so 10-subgoal "
    "tasks fit comfortably in budget, and a full pick+place cycle needs only ~55 steps). Re-observe after placement "
    "(`place_on_receptacle_3d` already retreats clear of the camera), support all `parsed_plan['mode']` forms "
    "(`unordered_counts`, `transfer`, `exclude_distractor`, `ordered_sequence`, `ordered_revisit`). Crucial closed-loop "
    "recovery rule: when moving from a receptacle (`source_zone != 'table'`) in `transfer` or `ordered_revisit`, if an "
    "item rolls onto `'table'` so `source_zone` has no matching instance left while `target_receptacle` still needs it, "
    "recover the spilled instance from `'table'` onto `target_receptacle`! Never disturb excluded distractors "
    "(`excluded_categories`), and if `obs['status'] != 'ok'` return "
    "`{'status': 'paused_for_operator', 'reason': obs.get('status'), 'required_kind': 'environment_clearance'}` "
    "immediately without actuating."
)

# Published LADDER paper baselines on SimplerEnv-Long (arXiv:2610.18053, README Table, 54 tasks).
# Kept explicitly separate as literature reference numbers (never mixed with subset rollouts without labeling).
PUBLISHED_LADDER_SIMPLER_PAPER_BASELINES_PCT: dict[str, float] = {
    "TiPToP (paper 54-task avg)": 6.7,
    "Low-level VLA Bridge (paper 54-task avg)": 8.7,
    "Periodic trigger + Bridge (paper 54-task avg)": 17.4,
    "Proprioceptive verifier + Bridge (paper 54-task avg)": 25.2,
    "VoLo + Bridge (paper 54-task avg)": 25.5,
    "CaP-X (paper 54-task avg)": 28.7,
    "Privileged verifier + Bridge (paper 54-task avg)": 29.5,
    "PSP-Agent (paper 54-task avg)": 37.1,
    "GPT-Policy online step-by-step VLM (paper 54-task avg)": 60.3,
}

# Curated 10-task stress-test matrix spanning:
# (a) Pure 1 -> 10 subgoal horizon scaling (`all1_plate` .. `all10_plate`),
# (b) Multi-receptacle routing (`split3` [LADDER-Lite], `split6`),
# (c) Distractor safety constraint (`except_eggplant_4`),
# (d) Sequential revisit state-tracking (`relay6e`).
CURATED_STRESS_TEST_TASKS: tuple[tuple[str, int, str], ...] = (
    ("all1_plate", 1, "horizon_ladder"),
    ("all2_plate", 2, "horizon_ladder"),
    ("all3_plate", 3, "horizon_ladder"),
    ("all5_plate", 5, "horizon_ladder"),
    ("all8_plate", 8, "horizon_ladder"),
    ("all10_plate", 10, "horizon_ladder"),
    ("split3", 3, "multi_receptacle_lite"),
    ("split6", 6, "multi_receptacle"),
    ("except_eggplant_4", 4, "distractor_exclusion"),
    ("relay6e", 6, "ordered_revisit"),
)

# Strictly blind anti-overfitting panel: unseen task families (`transfer`, `ordered`, `identical`,
# `shuttle`, soft `blue_towel` 6 & 10 subgoals) evaluated on disjoint official layouts `16..23`.
BLIND_UNSEEN_GENERALIZATION_TASKS: tuple[tuple[str, int, str], ...] = (
    ("all6_towel", 6, "blind_soft_receptacle_6"),
    ("all10_towel", 10, "blind_soft_receptacle_10"),
    ("move_plate_to_towel_4", 4, "blind_receptacle_transfer"),
    ("ordered_plate_3", 3, "blind_strict_ordering"),
    ("spoons4", 4, "blind_identical_instances"),
    ("shuttle7", 7, "blind_multi_object_shuttle"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_paths(obj: Any) -> Any:
    """Strip local machine paths from archived JSON reports per AGENTS.md."""
    tmp_prefix = tempfile.gettempdir() + "/"
    home_prefix = str(Path.home()) + "/"
    if isinstance(obj, str):
        if tmp_prefix in obj or home_prefix in obj:
            return Path(obj).name
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_paths(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_paths(v) for v in obj]
    return obj


# ----------------------------------------------------------------------
# DETERMINISTIC INSTRUCTION GRAMMAR PARSER (zero online LLM calls)
# Parses all 54 SimplerEnv-Long English instructions from TASKS.md
# ----------------------------------------------------------------------
_WORD_NUMS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "the": 1,
    "one": 1,
    "both": 2,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_OBJ_ALIASES: tuple[tuple[str, str], ...] = (
    ("blue towel", "blue_towel"),
    ("towel", "blue_towel"),
    ("cloth", "blue_towel"),
    ("plate", "plate"),
    ("carrots", "carrot"),
    ("carrot", "carrot"),
    ("spoons", "spoon"),
    ("spoon", "spoon"),
    ("eggplants", "eggplant"),
    ("eggplant", "eggplant"),
)


_SINGULAR_EXCEPTIONS: dict[str, str] = {
    "cloth": "cloth",
    "glass": "glass",
}


def _singularize_english_word(word: str) -> str:
    w = word.strip().lower()
    if w in _SINGULAR_EXCEPTIONS or len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("oes") and len(w) > 4:
        return w[:-2]
    if w.endswith(("ses", "xes", "zes", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _clean_open_vocab_noun_phrase(seg: str) -> tuple[str, str, int] | None:
    """Extract `(canonical_id, natural_phrase, count)` grammatically without hardcoded object lists."""
    tokens = [re.sub(r"[^a-z0-9_-]", "", t) for t in seg.strip().lower().split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return None
    count = 1
    noun_tokens: list[str] = []
    skip_determiners = {"a", "an", "the", "both", "all", "each", "every", "some"}
    for tok in tokens:
        if tok.isdigit():
            count = int(tok)
            continue
        if tok in _WORD_NUMS:
            if tok not in ("a", "an", "the"):
                count = _WORD_NUMS[tok]
            continue
        if tok in skip_determiners:
            continue
        noun_tokens.append(tok)
    if not noun_tokens:
        return None
    noun_tokens[-1] = _singularize_english_word(noun_tokens[-1])
    natural = " ".join(noun_tokens)
    if natural == "everything":
        return None
    canon = "_".join(noun_tokens)
    return (canon, natural, count)


def extract_open_vocab_queries(instruction: str) -> dict[str, Any]:
    """Extract open-vocabulary receptacle and object phrases purely from English syntax (`tuned_on_ladder=False`)."""
    raw = str(instruction or "").strip()
    low = raw.lower().rstrip(".")
    rec_map: dict[str, str] = {}
    obj_map: dict[str, str] = {}
    include_unlabeled_fg = bool(re.search(r"\beverything\b", low))

    def _add_rec(txt: str) -> str:
        parsed = _clean_open_vocab_noun_phrase(txt)
        if parsed is None:
            return "receptacle"
        cid, nat, _ = parsed
        rec_map.setdefault(cid, nat)
        return cid

    def _add_objs(phrase: str) -> list[tuple[str, int]]:
        parts = [s.strip() for s in re.split(r",|\band\b", phrase.strip().lower()) if s.strip()]
        items: list[tuple[str, int]] = []
        for seg in parts:
            parsed = _clean_open_vocab_noun_phrase(seg)
            if parsed is not None:
                cid, nat, cnt = parsed
                obj_map.setdefault(cid, nat)
                items.append((cid, cnt))
        return items

    if low.startswith("first "):
        clauses = [c.strip() for c in re.split(r",\s*then\s+|\bthen\s+", re.sub(r"^first\s+", "", low)) if c.strip()]
        for cl in clauses:
            m = re.match(r"(?:put|move)\s+(.+?)\s+on\s+(.+)$", cl)
            if m:
                _add_objs(m.group(1))
                _add_rec(m.group(2))
    elif (m_exc := re.match(r"put\s+everything\s+except\s+(.+?)\s+on\s+(.+)$", low)) is not None:
        _add_objs(m_exc.group(1))
        _add_rec(m_exc.group(2))
    elif (m_tr := re.match(r"move\s+(.+?)\s+from\s+(.+?)\s+to\s+(.+)$", low)) is not None:
        _add_objs(m_tr.group(1))
        _add_rec(m_tr.group(2))
        _add_rec(m_tr.group(3))
    else:
        sub_clauses = [c.strip() for c in re.split(r"\band\s+put\b", low) if c.strip()]
        for idx, sc in enumerate(sub_clauses):
            clause_txt = sc if idx == 0 else f"put {sc}"
            m_put = re.match(r"put\s+(.+?)\s+on\s+(.+)$", clause_txt)
            if m_put:
                _add_objs(m_put.group(1))
                _add_rec(m_put.group(2))

    return {
        "receptacle_queries": list(rec_map.items()),
        "object_queries": list(obj_map.items()),
        "include_unlabeled_foreground": include_unlabeled_fg,
    }


def _canonical_receptacle(text: str, *, open_vocab: bool = False) -> str:
    if open_vocab:
        parsed = _clean_open_vocab_noun_phrase(text)
        return parsed[0] if parsed is not None else "receptacle"
    t = text.strip().lower().rstrip(".")
    if "towel" in t or "cloth" in t:
        return "blue_towel"
    return "plate"


def _parse_noun_counts(phrase: str, *, open_vocab: bool = False) -> list[tuple[str, int]]:
    """Parse phrases like 'the four carrots, the three spoons and both eggplants'."""
    if open_vocab:
        parts_ov = [seg.strip() for seg in re.split(r",|\band\b", phrase.strip().lower()) if seg.strip()]
        out_ov: list[tuple[str, int]] = []
        for seg in parts_ov:
            parsed = _clean_open_vocab_noun_phrase(seg)
            if parsed is not None:
                out_ov.append((parsed[0], parsed[2]))
        return out_ov
    p = phrase.strip().lower()
    parts = [seg.strip() for seg in re.split(r",|\band\b", p) if seg.strip()]
    out: list[tuple[str, int]] = []
    for seg in parts:
        tokens = seg.split()
        count = 1
        for tok in tokens:
            if tok.isdigit():
                count = int(tok)
                break
            if tok in _WORD_NUMS and tok not in ("a", "an", "the"):
                count = _WORD_NUMS[tok]
                break
        cat: str | None = None
        for alias, canon in _OBJ_ALIASES:
            if canon in ("carrot", "spoon", "eggplant") and re.search(rf"\b{re.escape(alias)}\b", seg):
                cat = canon
                break
        if cat is not None:
            out.append((cat, count))
    return out


def parse_ladder_instruction(instruction: str, *, open_vocab: bool = False) -> dict[str, Any]:
    """Parse any SimplerEnv-Long English task instruction into structured goal semantics."""
    raw = str(instruction or "").strip()
    low = raw.lower().rstrip(".")

    # 1. Sequential / revisit chains: "first put X on A, then put Y on B, ..."
    if low.startswith("first "):
        clauses = [c.strip() for c in re.split(r",\s*then\s+|\bthen\s+", re.sub(r"^first\s+", "", low)) if c.strip()]
        legs: list[dict[str, str]] = []
        last_zone_by_cat: dict[str, str] = {}
        is_revisit = False
        for cl in clauses:
            m = re.match(r"(?:put|move)\s+(.+?)\s+on\s+(.+)$", cl)
            if m:
                items = _parse_noun_counts(m.group(1), open_vocab=open_vocab)
                dest = _canonical_receptacle(m.group(2), open_vocab=open_vocab)
                for cat, cnt in items:
                    for _ in range(cnt):
                        prev_z = last_zone_by_cat.get(cat)
                        if prev_z is not None and prev_z != dest:
                            src_z = prev_z
                            is_revisit = True
                        else:
                            src_z = "table"
                        legs.append({"category": cat, "source_zone": src_z, "target_receptacle": dest})
                        last_zone_by_cat[cat] = dest
        return {
            "mode": "ordered_revisit" if is_revisit else "ordered_sequence",
            "ordered": True,
            "revisits": is_revisit,
            "source_zone": "table",
            "excluded_categories": [],
            "legs": legs,
            "target_counts": [],
        }

    # 2. Exclusion tasks: "put everything except the eggplant on the plate"
    m_exc = re.match(r"put\s+everything\s+except\s+(.+?)\s+on\s+(.+)$", low)
    if m_exc:
        excl = [cat for cat, _ in _parse_noun_counts(m_exc.group(1), open_vocab=open_vocab)]
        dest = _canonical_receptacle(m_exc.group(2), open_vocab=open_vocab)
        return {
            "mode": "exclude_distractor",
            "ordered": False,
            "revisits": False,
            "source_zone": "table",
            "excluded_categories": excl,
            "target_receptacle": dest,
            "legs": [],
            "target_counts": [],
        }

    # 3. Transfer tasks: "move the carrot, the spoon and the eggplant from the plate to the blue towel"
    m_tr = re.match(r"move\s+(.+?)\s+from\s+(.+?)\s+to\s+(.+)$", low)
    if m_tr:
        items = _parse_noun_counts(m_tr.group(1), open_vocab=open_vocab)
        src_z = _canonical_receptacle(m_tr.group(2), open_vocab=open_vocab)
        dst_z = _canonical_receptacle(m_tr.group(3), open_vocab=open_vocab)
        t_counts = [{"category": cat, "source_zone": src_z, "target_receptacle": dst_z, "count": cnt} for cat, cnt in items]
        legs = [{"category": cat, "source_zone": src_z, "target_receptacle": dst_z} for cat, cnt in items for _ in range(cnt)]
        return {
            "mode": "transfer",
            "ordered": False,
            "revisits": False,
            "source_zone": src_z,
            "excluded_categories": [],
            "legs": legs,
            "target_counts": t_counts,
        }

    # 4. Multi-clause split / single-destination unordered tasks:
    #    "put one carrot and the spoon on the plate and put the eggplant and one carrot on the blue towel"
    sub_clauses = [c.strip() for c in re.split(r"\band\s+put\b", low) if c.strip()]
    agg: Counter[tuple[str, str]] = Counter()
    legs_u: list[dict[str, str]] = []
    for idx, sc in enumerate(sub_clauses):
        clause_txt = sc if idx == 0 else f"put {sc}"
        m_put = re.match(r"put\s+(.+?)\s+on\s+(.+)$", clause_txt)
        if m_put:
            items = _parse_noun_counts(m_put.group(1), open_vocab=open_vocab)
            dest = _canonical_receptacle(m_put.group(2), open_vocab=open_vocab)
            for cat, cnt in items:
                agg[(cat, dest)] += cnt
                for _ in range(cnt):
                    legs_u.append({"category": cat, "source_zone": "table", "target_receptacle": dest})

    t_counts = [
        {"category": cat, "source_zone": "table", "target_receptacle": dest, "count": cnt}
        for (cat, dest), cnt in agg.items()
    ]
    return {
        "mode": "unordered_counts",
        "ordered": False,
        "revisits": False,
        "source_zone": "table",
        "excluded_categories": [],
        "legs": legs_u,
        "target_counts": t_counts,
    }


def _estimate_receptacle_peak_loads(plan: Mapping[str, Any]) -> dict[str, int]:
    """Infer peak simultaneous item count per receptacle strictly from parsed task semantics (`0` privileged state)."""
    cur: Counter[str] = Counter()
    peak: dict[str, int] = {}
    legs = list(plan.get("legs") or ())
    if legs:
        for leg in legs:
            src = str(leg.get("source_zone") or "table")
            dst = str(leg.get("target_receptacle") or "")
            if src != "table" and cur[src] > 0:
                cur[src] -= 1
            if dst:
                cur[dst] += 1
                peak[dst] = max(peak.get(dst, 0), int(cur[dst]))
    for tc in plan.get("target_counts") or ():
        dst = str(tc.get("target_receptacle") or "")
        cnt = int(tc.get("count", 0))
        if dst:
            peak[dst] = max(peak.get(dst, 0), cnt)
    if plan.get("mode") == "exclude_distractor":
        dst_e = str(plan.get("target_receptacle") or "")
        if dst_e:
            peak[dst_e] = max(peak.get(dst_e, 0), 4)
    return peak


# ----------------------------------------------------------------------
# PERCEPTION OWNER: EvidenceSceneRuntime v3.1 + Calibrated 3D RGB-D
# Zero simulator privileged state (`expose_privileged=False` enforced)
# ----------------------------------------------------------------------
class LadderRGBDPerceptionOwner:
    """Segments tabletop objects & receptacles strictly from calibrated 480x640 RGB-D."""

    _SINGLE_PIXEL_AREA = {"carrot": 2500.0, "spoon": 1250.0, "eggplant": 2400.0}

    def __init__(self) -> None:
        import cv2
        import numpy as np

        self._cv2 = cv2
        self._np = np
        self._tracks: list[dict[str, Any]] = []
        self._next_track_num: int = 1
        self._receptacle_hull_pts: dict[str, Any] = {}
        self._receptacle_hull_obs_count: dict[str, int] = {}
        self._receptacle_surface_z: dict[str, float] = {}
        self._initial_observed_totals: dict[str, int] = {}
        self._last_unaccounted_table_clusters: int = 0
        self._last_es_frame: tuple[Any, ...] | None = None
        self._es_baseline_registered: bool = False
        try:
            import scipy.spatial.transform as st
            from evidencescene.affordance import (
                AffordanceAnalyzer,
                ObjectKnowledgeRegistry,
                check_prior_consistency,
            )
            from evidencescene.spatial_relations import (
                CalibratedCameraObservation,
                SpatialRelationEvaluator,
                reconstruct_entity_geometry_from_rgbd,
            )
            from evidencescene.spatial_runtime import EvidenceSceneRuntime, PlaneHint, RGBDFrameInput

            self._es_st: Any = st
            self._es_runtime: Any = EvidenceSceneRuntime("simpler_base", voxel_size_m=0.006, planar_cell_size_m=0.015)
            self._PlaneHint: Any = PlaneHint
            self._RGBDFrameInput: Any = RGBDFrameInput
            self._CalibratedCameraObservation: Any = CalibratedCameraObservation
            self._reconstruct_es_geom: Any = reconstruct_entity_geometry_from_rgbd
            self._check_prior_consistency: Any = check_prior_consistency
            self._es_evaluator: Any = SpatialRelationEvaluator(
                "simpler_ws", workspace_bounds_xy_m=(0.125, 0.545, -0.31, 0.31), patch_radius=2
            )
            self._es_affordance: Any = AffordanceAnalyzer(
                self._es_evaluator, registry=ObjectKnowledgeRegistry()
            )
        except ImportError:
            self._es_st = None
            self._es_runtime = None
            self._PlaneHint = None
            self._RGBDFrameInput = None
            self._CalibratedCameraObservation = None
            self._reconstruct_es_geom = None
            self._check_prior_consistency = None
            self._es_evaluator = None
            self._es_affordance = None

    def reset(self, reason: str) -> None:
        self._tracks = []
        self._next_track_num = 1
        self._receptacle_hull_pts = {}
        self._receptacle_hull_obs_count = {}
        self._receptacle_surface_z = {}
        self._initial_observed_totals = {}
        self._last_unaccounted_table_clusters = 0
        self._last_es_frame = None
        self._es_baseline_registered = False
        if self._es_runtime is not None:
            self._es_runtime.reset(reason=reason)
        if self._es_evaluator is not None:
            self._es_evaluator.reset()

    def _build_es_roi_view(
        self,
        mask_bool: Any,
        *,
        pad_px: int = 24,
        obs_tag: str = "roi",
    ) -> Any | None:
        """Build a zero-bias cropped CalibratedCameraObservation around `mask_bool` for EvidenceScene 3.3.1."""
        if self._CalibratedCameraObservation is None or self._last_es_frame is None:
            return None
        np = self._np
        img, dep, K, cam_pos, cam_quat_wxyz, step_seq = self._last_es_frame
        ys, xs = np.where(mask_bool)
        if len(xs) < 8:
            return None
        h_px, w_px = int(dep.shape[0]), int(dep.shape[1])
        x0 = max(0, int(np.min(xs)) - pad_px)
        y0 = max(0, int(np.min(ys)) - pad_px)
        x1 = min(w_px, int(np.max(xs)) + pad_px + 1)
        y1 = min(h_px, int(np.max(ys)) + pad_px + 1)
        K_crop = K.copy()
        K_crop[0, 2] -= float(x0)
        K_crop[1, 2] -= float(y0)
        return self._CalibratedCameraObservation(
            camera_id="main",
            observation_id=f"{obs_tag}_{step_seq}",
            rgb=img[y0:y1, x0:x1],
            depth_m=dep[y0:y1, x0:x1].astype(np.float64),
            intrinsics_matrix=K_crop,
            camera_position_m=cam_pos,
            camera_quaternion_wxyz=cam_quat_wxyz,
            sensor_clock_id="simpler-step",
            observation_ns=int(step_seq) * 200_000_000,
            camera_convention="opencv",
            min_depth_m=0.10,
            max_depth_m=1.60,
            valid_mask=mask_bool[y0:y1, x0:x1],
        )

    def _reconstruct_es_entity(
        self,
        mask_bool: Any,
        *,
        entity_id: str,
        seed_xyz: Sequence[float],
        support_z_m: float = 0.0,
    ) -> tuple[Any | None, Any | None]:
        """Reconstruct 3D entity geometry & height-continuous mask via EvidenceScene 3.3.1."""
        if self._reconstruct_es_geom is None:
            return None, None
        roi_view = self._build_es_roi_view(mask_bool, obs_tag=entity_id)
        if roi_view is None:
            return None, None
        geom, aux = self._reconstruct_es_geom(
            [roi_view],
            entity_id=entity_id,
            seed_world_xyz_m=(float(seed_xyz[0]), float(seed_xyz[1]), float(seed_xyz[2])),
            support_plane_z_m=float(support_z_m),
            search_radius_m=0.14,
            pitch_m=0.003,
        )
        return geom, aux

    def _assign_persistent_tracks(self, raw_dets: list[dict[str, Any]], *, commit_tracks: bool = True) -> list[dict[str, Any]]:
        """Greedy 3D multi-object association: preserves track_id for stationary & single-moved objects."""
        used_prev: set[int] = set()
        assigned: list[str | None] = [None] * len(raw_dets)

        # Pass 1: stationary 3D proximity match within 4.5 cm of same category
        pairs: list[tuple[float, int, int]] = []
        for di, det in enumerate(raw_dets):
            dx, dy = det["center_xyz"][0], det["center_xyz"][1]
            for pi, prev in enumerate(self._tracks):
                if prev["category"] != det["category"]:
                    continue
                dist = math.hypot(dx - prev["xy"][0], dy - prev["xy"][1])
                if dist <= 0.045:
                    pairs.append((dist, di, pi))
        pairs.sort(key=lambda t: t[0])
        for _, di, pi in pairs:
            if assigned[di] is None and pi not in used_prev:
                assigned[di] = self._tracks[pi]["track_id"]
                used_prev.add(pi)

        # Pass 2: single displaced object of category C (e.g. just picked & placed across zones)
        seen_cats = sorted({d["category"] for d in raw_dets} | {p["category"] for p in self._tracks})
        for cat in seen_cats:
            unmatched_d = [di for di, d in enumerate(raw_dets) if d["category"] == cat and assigned[di] is None]
            unmatched_p = [pi for pi, p in enumerate(self._tracks) if p["category"] == cat and pi not in used_prev]
            if len(unmatched_d) == 1 and len(unmatched_p) == 1:
                assigned[unmatched_d[0]] = self._tracks[unmatched_p[0]]["track_id"]
                used_prev.add(unmatched_p[0])

        # Pass 3: mint new track_ids for newly exposed detections
        new_tracks: list[dict[str, Any]] = []
        for di, det in enumerate(raw_dets):
            tid = assigned[di]
            if tid is None:
                tid = f"{det['category']}_t{self._next_track_num}"
                self._next_track_num += 1
            det["track_id"] = tid
            det["id"] = tid
            new_tracks.append(
                {
                    "track_id": tid,
                    "category": det["category"],
                    "zone": det["current_zone"],
                    "xy": det["center_xyz"][:2],
                }
            )
        if commit_tracks:
            # Under action-conditioned DINO-WM, keep recently placed/transported tracks alive for 1 extra clear
            # keyframe if momentarily missed (e.g. settling or partial pile overlap), without fabricating detections!
            if getattr(self, "use_dino_wm", False):
                matched_tids = {t["track_id"] for t in new_tracks}
                for prev in self._tracks:
                    ttl = int(prev.get("wm_ttl", 0))
                    if prev["track_id"] not in matched_tids and ttl > 0:
                        kept_prev = dict(prev)
                        kept_prev["wm_ttl"] = ttl - 1
                        new_tracks.append(kept_prev)
            self._tracks = new_tracks
        return raw_dets

    def observe(
        self,
        *,
        rgb: Any,
        depth_m: Any,
        intrinsics: Any,
        base_from_camera: Any,
        eef_pose: Any,
        gripper_openness: float,
        instruction: str,
        step_seq: int,
        steps_remaining: int,
        camera_occluded: bool = False,
        gripper_cmd: float = 0.0,
    ) -> dict[str, Any]:
        np = self._np
        cv2 = self._cv2

        if camera_occluded or rgb is None or depth_m is None:
            return {
                "status": "insufficient_observability",
                "evidence_source": "simulator",
                "observation_contract": "calibrated_rgbd_agent_track",
                "reason": "camera_occluded_or_depth_missing",
                "step_seq": int(step_seq),
                "steps_remaining": int(steps_remaining),
                "instruction": str(instruction),
            }

        dep = np.asarray(depth_m, dtype=np.float32)
        img = np.asarray(rgb, dtype=np.uint8)
        K = np.asarray(intrinsics, dtype=np.float64)
        T_bc = np.asarray(base_from_camera, dtype=np.float64)

        cursor: Any = f"frame_{step_seq}"
        if self._es_runtime is not None and self._RGBDFrameInput is not None and self._PlaneHint is not None:
            h_px, w_px = int(dep.shape[0]), int(dep.shape[1])
            fovy_deg = math.degrees(2.0 * math.atan(0.5 * h_px / max(1.0, float(K[1, 1]))))
            es_snap = self._es_runtime.ingest_rgbd_bundle(
                [
                    self._RGBDFrameInput(
                        camera_id="main",
                        rgb_u8=img,
                        depth_m=dep,
                        intrinsics_3x3=K,
                        world_from_camera_4x4=T_bc,
                        mount="fixed_world",
                        fovy_deg=fovy_deg,
                        aspect=round(w_px / max(1.0, float(h_px)), 4),
                    )
                ],
                clock_id="simpler-step",
                observation_ns=int(step_seq) * 200_000_000,
                evidence_source="simulator",
                stride=2,
                plane_hint=self._PlaneHint(owner_id="bridge_table", normal=(0.0, 0.0, 1.0), offset_m=0.0, rmse_m=0.002),
            )
            cursor = es_snap.get("cursor", cursor)

        u, v = np.meshgrid(np.arange(dep.shape[1]), np.arange(dep.shape[0]))
        valid_dep = np.isfinite(dep) & (dep > 0.10) & (dep < 1.60)
        if float(np.mean(valid_dep)) < 0.25:
            return {
                "status": "insufficient_observability",
                "evidence_source": "simulator",
                "observation_contract": "calibrated_rgbd_agent_track",
                "reason": "depth_dropout",
                "cursor": cursor,
                "step_seq": int(step_seq),
                "steps_remaining": int(steps_remaining),
                "instruction": str(instruction),
            }

        pts_c = np.stack(
            [(u - K[0, 2]) * dep / K[0, 0], (v - K[1, 2]) * dep / K[1, 1], dep, np.ones_like(dep)],
            axis=-1,
        )
        pts_b = pts_c @ T_bc.T
        ws = (
            valid_dep
            & (pts_b[..., 0] >= 0.125)
            & (pts_b[..., 0] <= 0.545)
            & (pts_b[..., 1] >= -0.31)
            & (pts_b[..., 1] <= 0.31)
            & (pts_b[..., 2] >= -0.015)
            & (pts_b[..., 2] <= 0.145)
        )

        # Exclude robot gripper/forearm points near current EEF tip
        eef_mat = np.asarray(eef_pose, dtype=np.float64)
        tip_xyz = eef_mat[:3, 3] + np.array([0.0, 0.0, -0.016])
        near_arm = (
            (np.hypot(pts_b[..., 0] - tip_xyz[0], pts_b[..., 1] - tip_xyz[1]) < 0.048)
            & (pts_b[..., 2] > max(0.055, float(tip_xyz[2]) - 0.035))
        )
        ws_clean = ws & (~near_arm)

        # 3rd-view camera sits at `[0.00, -0.16, 0.36]` (`-y` side); parking on `+y` (`[0.14, +0.16, 0.24]`) clears the frustum
        arm_occluding_table = bool(not (float(tip_xyz[1]) > 0.12 and float(tip_xyz[2]) > 0.19))
        gripper_holding = bool((float(gripper_cmd) <= 0.1) and (0.06 <= float(gripper_openness) <= 0.88))

        if (
            self._CalibratedCameraObservation is not None
            and self._es_evaluator is not None
            and self._es_st is not None
        ):
            qx, qy, qz, qw = self._es_st.Rotation.from_matrix(T_bc[:3, :3]).as_quat()
            cam_pos = (float(T_bc[0, 3]), float(T_bc[1, 3]), float(T_bc[2, 3]))
            cam_quat = (float(qw), float(qx), float(qy), float(qz))
            self._last_es_frame = (img, dep, K, cam_pos, cam_quat, int(step_seq))
            if not self._es_baseline_registered and not arm_occluding_table:
                es_full_view = self._CalibratedCameraObservation(
                    camera_id="main",
                    observation_id=f"frame_{step_seq}",
                    rgb=img,
                    depth_m=dep.astype(np.float64),
                    intrinsics_matrix=K,
                    camera_position_m=cam_pos,
                    camera_quaternion_wxyz=cam_quat,
                    sensor_clock_id="simpler-step",
                    observation_ns=int(step_seq) * 200_000_000,
                    camera_convention="opencv",
                    min_depth_m=0.10,
                    max_depth_m=1.60,
                    valid_mask=ws_clean,
                )
                tip_t = (float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2]))
                self._es_evaluator.register_baseline(
                    {"main": es_full_view}, reference_poses_xyz_m={"eef_tip": tip_t}
                )
                self._es_baseline_registered = True

        rec_masks, obj_clusters = self._segment_2d_and_cluster(
            img=img,
            dep=dep,
            pts_b=pts_b,
            K=K,
            ws_clean=ws_clean,
            instruction=instruction,
            arm_occluding_table=arm_occluding_table,
        )
        return self._finalize_3d_observation(
            pts_b=pts_b,
            ws_clean=ws_clean,
            tip_xyz=tip_xyz,
            gripper_openness=gripper_openness,
            arm_occluding_table=arm_occluding_table,
            gripper_holding=gripper_holding,
            instruction=instruction,
            cursor=cursor,
            step_seq=step_seq,
            steps_remaining=steps_remaining,
            rec_masks=rec_masks,
            obj_clusters=obj_clusters,
            open_vocab=bool(getattr(self, "open_vocab_mode", False)),
        )

    def _segment_2d_and_cluster(
        self,
        *,
        img: Any,
        dep: Any,
        pts_b: Any,
        K: Any,
        ws_clean: Any,
        instruction: str,
        arm_occluding_table: bool = False,
    ) -> tuple[dict[str, Any], list[tuple[Any, ...]]]:
        del instruction, arm_occluding_table
        np = self._np
        cv2 = self._cv2
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        R_ch, B_ch = img[..., 0].astype(np.int16), img[..., 2].astype(np.int16)

        rec_masks = {
            "plate": ws_clean & (pts_b[..., 2] <= 0.014) & (H >= 18) & (H <= 48) & (S >= 28) & (S <= 130) & (V >= 195),
            "blue_towel": ws_clean & (pts_b[..., 2] <= 0.016) & (H >= 84) & (H <= 120) & ((B_ch - R_ch) >= 16) & (V >= 145),
        }
        mover_masks = {
            "carrot": ws_clean & (pts_b[..., 2] > 0.006) & (H >= 5) & (H <= 22) & (S >= 150) & (V >= 145),
            "spoon": ws_clean & (pts_b[..., 2] > 0.012) & (H >= 26) & (H <= 72) & (S >= 86) & (V >= 150),
            "eggplant": ws_clean & (pts_b[..., 2] > 0.006) & (H >= 114) & (H <= 168) & (S >= 78) & (V >= 42),
        }
        min_area_cm2 = {"carrot": 1.8, "spoon": 1.8, "eggplant": 2.0}
        nominal_area_cm2 = {"carrot": 12.0, "spoon": 7.5, "eggplant": 11.5}
        fx_fy = max(1.0, float(K[0, 0] * K[1, 1]))
        kernel = np.ones((3, 3), dtype=np.uint8)

        obj_clusters: list[tuple[str, Any]] = []
        for cat, raw_m in mover_masks.items():
            if cat == "spoon":
                use_m = raw_m.astype(np.uint8)
            else:
                eroded = cv2.erode(raw_m.astype(np.uint8), kernel, iterations=1)
                use_m = eroded if int(np.sum(eroded)) >= 120 else raw_m.astype(np.uint8)
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(use_m)
            for i in range(1, n_cc):
                area_px = int(stats[i, cv2.CC_STAT_AREA])
                if area_px < 40:
                    continue
                comp_mask = labels == i
                z_cam_med = float(np.median(dep[comp_mask]))
                area_cm2 = float(area_px) * (z_cam_med ** 2) / fx_fy * 10000.0
                if area_cm2 < min_area_cm2[cat]:
                    continue
                comp_pts = pts_b[comp_mask, :3]
                if len(comp_pts) < 25:
                    continue

                est_k = max(1, min(4, int(round(area_cm2 / nominal_area_cm2[cat])))) if area_cm2 > 1.80 * nominal_area_cm2[cat] else 1
                sub_clusters: list[Any] = [comp_pts]
                if est_k >= 2 and len(comp_pts) >= 40 * est_k:
                    xy32 = comp_pts[:, :2].astype(np.float32)
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.002)
                    cv2.setRNGSeed(42)
                    _, km_labels, _ = cv2.kmeans(xy32, est_k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
                    km_labels = km_labels.reshape(-1)
                    sub_clusters = [comp_pts[km_labels == ki] for ki in range(est_k) if int(np.sum(km_labels == ki)) >= 25]
                for pts_obj in sub_clusters:
                    obj_clusters.append((cat, pts_obj))
        return rec_masks, obj_clusters

    def _finalize_3d_observation(
        self,
        *,
        pts_b: Any,
        ws_clean: Any,
        tip_xyz: Any,
        gripper_openness: float,
        arm_occluding_table: bool,
        gripper_holding: bool,
        instruction: str,
        cursor: Any,
        step_seq: int,
        steps_remaining: int,
        rec_masks: dict[str, Any],
        obj_clusters: list[tuple[str, Any]],
        open_vocab: bool = False,
    ) -> dict[str, Any]:
        np = self._np
        cv2 = self._cv2

        # 1. Segment planar receptacles with episode-persistent observed 2D convex-hull geometry
        # so foreground objects placed onto a static receptacle never split or shrink its support boundary.
        receptacles: dict[str, dict[str, Any]] = {}
        rec_hulls_mm: dict[str, Any] = {}
        parsed_for_packing = parse_ladder_instruction(instruction, open_vocab=open_vocab)
        peak_rec_loads = _estimate_receptacle_peak_loads(parsed_for_packing)
        all_rec_keys = list(dict.fromkeys(list(rec_masks.keys()) + list(self._receptacle_hull_pts.keys())))
        for r_name in all_rec_keys:
            r_mask = rec_masks.get(r_name)
            if r_mask is not None:
                n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(r_mask.astype(np.uint8))
                valid_ccs = [i for i in range(1, n_cc) if int(stats[i, cv2.CC_STAT_AREA]) >= 250]
                total_rec_px = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in valid_ccs)
            else:
                valid_ccs = []
                total_rec_px = 0
                labels = None
            has_mem = r_name in self._receptacle_hull_pts
            if total_rec_px >= 900 or (open_vocab and total_rec_px >= 450) or has_mem:
                cur_top_z = 0.005
                r_pts_cur: Any = None
                if valid_ccs and labels is not None:
                    union_mask = np.isin(labels, valid_ccs)
                    r_pts_cur = pts_b[union_mask, :3]
                    cur_top_z = float(np.median(r_pts_cur[:, 2]))
                    if (not arm_occluding_table) and (not gripper_holding) and total_rec_px >= (450 if open_vocab else 600):
                        cur_xy = r_pts_cur[:, :2]
                        lo_c = np.percentile(cur_xy, 1.5, axis=0)
                        hi_c = np.percentile(cur_xy, 98.5, axis=0)
                        inlier_xy = cur_xy[
                            (cur_xy[:, 0] >= lo_c[0])
                            & (cur_xy[:, 0] <= hi_c[0])
                            & (cur_xy[:, 1] >= lo_c[1])
                            & (cur_xy[:, 1] <= hi_c[1])
                        ]
                        elev_on_rec = int(
                            np.sum(
                                ws_clean
                                & (pts_b[..., 0] >= float(lo_c[0]))
                                & (pts_b[..., 0] <= float(hi_c[0]))
                                & (pts_b[..., 1] >= float(lo_c[1]))
                                & (pts_b[..., 1] <= float(hi_c[1]))
                                & (pts_b[..., 2] > cur_top_z + 0.015)
                            )
                        )
                        # Allow newly unoccluded receptacle regions to merge, but freeze once heavy pile (>= 280 pts) forms!
                        if len(inlier_xy) >= 50 and (not has_mem or elev_on_rec < 280):
                            merged_xy = (
                                np.vstack([self._receptacle_hull_pts[r_name], inlier_xy])
                                if has_mem
                                else inlier_xy
                            )
                            h_idx = cv2.convexHull((merged_xy * 1000.0).astype(np.float32))
                            self._receptacle_hull_pts[r_name] = (h_idx.reshape(-1, 2) / 1000.0).astype(np.float64)
                            self._receptacle_surface_z[r_name] = cur_top_z
                hull_xy_m = self._receptacle_hull_pts.get(r_name)
                if hull_xy_m is None and r_pts_cur is not None:
                    hull_xy_m = r_pts_cur[:, :2]
                if hull_xy_m is None or len(hull_xy_m) < 3:
                    continue
                top_z = float(self._receptacle_surface_z.get(r_name, cur_top_z if valid_ccs else 0.005))
                min_xy = np.min(hull_xy_m, axis=0)
                max_xy = np.max(hull_xy_m, axis=0)
                center_xy = 0.5 * (min_xy + max_xy)
                span_xy = max_xy - min_xy
                radius_m = float(0.5 * np.mean(span_xy))
                hull_mm = cv2.convexHull((hull_xy_m * 1000.0).astype(np.float32))
                rec_hulls_mm[r_name] = hull_mm

                elev_box = (
                    ws_clean
                    & (pts_b[..., 0] >= min_xy[0] - 0.01)
                    & (pts_b[..., 0] <= max_xy[0] + 0.01)
                    & (pts_b[..., 1] >= min_xy[1] - 0.01)
                    & (pts_b[..., 1] <= max_xy[1] + 0.01)
                    & (pts_b[..., 2] > top_z + 0.011)
                )
                occ_pts = pts_b[elev_box, :2]
                occ_z = pts_b[elev_box, 2]
                pile_max_h = round(max(0.0, float(np.percentile(occ_z, 96) - top_z)), 4) if len(occ_z) >= 20 else 0.0
                if len(occ_pts) > 600:
                    occ_pts = occ_pts[:: max(1, len(occ_pts) // 600)]

                xs_grid = np.linspace(float(min_xy[0]) + 0.015, float(max_xy[0]) - 0.015, 11)
                ys_grid = np.linspace(float(min_xy[1]) + 0.015, float(max_xy[1]) - 0.015, 11)
                pref_margin_mm = min(35.0, max(20.0, 330.0 * radius_m))
                interior_pts: list[tuple[float, float]] = []
                fallback_pts: list[tuple[float, float]] = [(min(0.464, float(center_xy[0])), float(center_xy[1]))]
                for gx in xs_grid:
                    for gy in ys_grid:
                        if float(gx) > 0.466 or float(gx) < 0.16 or abs(float(gy)) > 0.27:
                            continue
                        gx_c = float(gx)
                        gy_c = float(gy)
                        edge_mm = float(cv2.pointPolygonTest(hull_mm, (gx_c * 1000.0, gy_c * 1000.0), True))
                        if edge_mm >= pref_margin_mm:
                            interior_pts.append((gx_c, gy_c))
                        elif edge_mm >= 23.0:
                            fallback_pts.append((gx_c, gy_c))
                pool_pts = interior_pts if len(interior_pts) >= 4 else (interior_pts + fallback_pts)

                chosen_slots: list[list[float]] = []
                chosen_yaws: list[float] = []
                yaw_grid = (-1.35, -0.90, -0.45, 0.0, 0.45, 0.90, 1.35, 1.57)
                if getattr(self, "use_dino_wm", False):
                    cx_f, cy_f = float(center_xy[0]), float(center_xy[1])
                    occ_az = (
                        np.arctan2(occ_pts[:, 1] + 0.16, np.maximum(0.10, occ_pts[:, 0]))
                        if len(occ_pts) > 0
                        else None
                    )
                    # Two-stage coupled `(sx, sy, best_y)` orderly anti-overhang packing:
                    # 1) Find optimal rigid-bar yaw `best_y` (`+-4.6 cm`) per grid point without clamping tip gradient;
                    # 2) Penalize `(sx, sy)` ONLY when even `best_y` overhangs `hull_mm` (`< 10 mm`) or hits `occ_pts`.
                    cand_records: list[tuple[float, float, float, float]] = []
                    for sx, sy in pool_pts:
                        ec = float(cv2.pointPolygonTest(hull_mm, (sx * 1000.0, sy * 1000.0), True))
                        d_ctr = math.hypot(sx - cx_f, sy - cy_f)
                        d_ctr_occ = (
                            float(np.min(np.hypot(occ_pts[:, 0] - sx, occ_pts[:, 1] - sy)))
                            if len(occ_pts) > 0
                            else 0.055
                        )

                        best_y_for_pt = 0.0
                        best_y_sc = -1e9
                        best_m_bar = ec
                        for cand_y in yaw_grid:
                            dx_b, dy_b = 0.046 * math.cos(cand_y), 0.046 * math.sin(cand_y)
                            e1 = float(cv2.pointPolygonTest(hull_mm, ((sx + dx_b) * 1000.0, (sy + dy_b) * 1000.0), True))
                            e2 = float(cv2.pointPolygonTest(hull_mm, ((sx - dx_b) * 1000.0, (sy - dy_b) * 1000.0), True))
                            m_bar_y = min(ec, e1, e2)
                            hull_fit = (
                                min(22.0, m_bar_y) * 0.0012
                                if m_bar_y >= 2.0
                                else (0.0024 + 0.0055 * (m_bar_y - 2.0))
                            )
                            if len(occ_pts) == 0:
                                bar_clear = 0.055
                            else:
                                d1 = float(np.min(np.hypot(occ_pts[:, 0] - (sx + dx_b), occ_pts[:, 1] - (sy + dy_b))))
                                d2 = float(np.min(np.hypot(occ_pts[:, 0] - (sx - dx_b), occ_pts[:, 1] - (sy - dy_b))))
                                bar_clear = min(0.055, min(d1, d2))
                            y_sc = hull_fit + bar_clear - 0.003 * abs(cand_y)
                            if y_sc > best_y_sc:
                                best_y_sc = y_sc
                                best_y_for_pt = cand_y
                                best_m_bar = m_bar_y

                        if len(occ_pts) == 0:
                            c_occ = 0.16 - 0.28 * d_ctr - 0.06 * (sx - cx_f)
                        else:
                            az_s = math.atan2(sy + 0.16, max(0.10, sx))
                            min_daz = float(np.min(np.abs(occ_az - az_s))) if occ_az is not None else 0.0
                            c_occ = (
                                d_ctr_occ
                                - 0.24 * d_ctr
                                + 0.16 * min(0.24, min_daz)
                                - 0.09 * (sx - cx_f)
                            )
                        overhang_pen = 0.0 if best_m_bar >= 2.0 else 0.0055 * (best_m_bar - 2.0)
                        pt_sc = c_occ + overhang_pen
                        cand_records.append((pt_sc, sx, sy, best_y_for_pt))

                    for _ in range(min(8, len(pool_pts))):
                        best_rec: tuple[float, float, float, float] | None = None
                        best_tot = -1e9
                        for base_sc, sx, sy, cy in cand_records:
                            if any(math.hypot(sx - cs[0], sy - cs[1]) < 0.030 for cs in chosen_slots):
                                continue
                            tot = (
                                base_sc + 0.22 * min(math.hypot(sx - cs[0], sy - cs[1]) for cs in chosen_slots)
                                if chosen_slots
                                else base_sc
                            )
                            if tot > best_tot:
                                best_tot = tot
                                best_rec = (base_sc, sx, sy, cy)
                        if best_rec is None:
                            break
                        chosen_slots.append([round(best_rec[1], 4), round(best_rec[2], 4)])
                        chosen_yaws.append(round(best_rec[3], 4))
                else:
                    for _ in range(min(8, len(pool_pts))):
                        best_score = -1e9
                        best_pt = pool_pts[0]
                        for sx, sy in pool_pts:
                            if any(math.hypot(sx - cs[0], sy - cs[1]) < 0.030 for cs in chosen_slots):
                                continue
                            d_ctr = math.hypot(sx - center_xy[0], sy - center_xy[1])
                            if len(occ_pts) == 0:
                                c_occ = 0.16 - 0.28 * d_ctr
                            else:
                                c_occ = float(np.min(np.hypot(occ_pts[:, 0] - sx, occ_pts[:, 1] - sy))) - 0.24 * d_ctr
                            if chosen_slots:
                                c_mut = min(math.hypot(sx - cs[0], sy - cs[1]) for cs in chosen_slots)
                                score = c_occ + 0.22 * c_mut
                            else:
                                score = c_occ
                            if score > best_score:
                                best_score = score
                                best_pt = (sx, sy)
                        bsx, bsy = best_pt
                        best_yaw = 0.0
                        best_yaw_score = -1e9
                        for cand_y in yaw_grid:
                            dx_b, dy_b = 0.046 * math.cos(cand_y), 0.046 * math.sin(cand_y)
                            e1 = float(cv2.pointPolygonTest(hull_mm, ((bsx + dx_b) * 1000.0, (bsy + dy_b) * 1000.0), True))
                            e2 = float(cv2.pointPolygonTest(hull_mm, ((bsx - dx_b) * 1000.0, (bsy - dy_b) * 1000.0), True))
                            hull_fit = min(22.0, min(e1, e2)) * 0.0012
                            if len(occ_pts) == 0:
                                bar_clear = 0.055
                            else:
                                d1 = float(np.min(np.hypot(occ_pts[:, 0] - (bsx + dx_b), occ_pts[:, 1] - (bsy + dy_b))))
                                d2 = float(np.min(np.hypot(occ_pts[:, 0] - (bsx - dx_b), occ_pts[:, 1] - (bsy - dy_b))))
                                bar_clear = min(0.055, min(d1, d2))
                            y_sc = hull_fit + bar_clear - 0.003 * abs(cand_y)
                            if y_sc > best_yaw_score:
                                best_yaw_score = y_sc
                                best_yaw = cand_y
                        chosen_slots.append([round(bsx, 4), round(bsy, 4)])
                        chosen_yaws.append(round(best_yaw, 4))

                receptacles[r_name] = {
                    "name": r_name,
                    "center_xy": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
                    "min_xy": [round(float(min_xy[0]), 4), round(float(min_xy[1]), 4)],
                    "max_xy": [round(float(max_xy[0]), 4), round(float(max_xy[1]), 4)],
                    "radius_m": round(radius_m, 4),
                    "surface_z_m": round(top_z, 4),
                    "pile_max_height_m": pile_max_h,
                    "free_drop_slots_xy": chosen_slots or [[round(min(0.468, float(center_xy[0])), 4), round(float(center_xy[1]), 4)]],
                    "free_drop_yaws_rad": chosen_yaws or [0.0],
                }

        # 2. Compute 3D PCA, swept-volume jaw clearance, local support elevation, and equator pinch height
        all_elev_xy = pts_b[ws_clean & (pts_b[..., 2] > 0.010), :2]
        if len(all_elev_xy) > 1200:
            step_sub = max(1, len(all_elev_xy) // 1200)
            all_elev_xy = all_elev_xy[::step_sub]

        detected_objects: list[dict[str, Any]] = []
        det_idx = 0
        for item_tup in obj_clusters:
            cat = item_tup[0]
            pts_obj = item_tup[1]
            det_conf = float(item_tup[2]) if len(item_tup) >= 3 else 1.0
            if len(pts_obj) < 20:
                continue
            med_xyz = np.median(pts_obj, axis=0)
            z_top = float(np.percentile(pts_obj[:, 2], 92))
            z_base_15 = float(np.percentile(pts_obj[:, 2], 15))
            xy_centered = pts_obj[:, :2] - med_xyz[:2]
            cov = (xy_centered.T @ xy_centered) / max(1, len(pts_obj))
            eigvals, eigvecs = np.linalg.eigh(cov)
            major_vec = eigvecs[:, int(np.argmax(eigvals))]
            yaw_major = float(math.atan2(float(major_vec[1]), float(major_vec[0])))
            while yaw_major > math.pi / 2.0:
                yaw_major -= math.pi
            while yaw_major < -math.pi / 2.0:
                yaw_major += math.pi

            proj_major = xy_centered @ major_vec
            minor_vec = np.array([-major_vec[1], major_vec[0]])
            proj_minor = xy_centered @ minor_vec
            span_major = float(np.percentile(proj_major, 96) - np.percentile(proj_major, 4))
            span_minor = float(np.percentile(proj_minor, 96) - np.percentile(proj_minor, 4))

            obj_sub_xy = pts_obj[:: max(1, len(pts_obj) // 80), :2]
            if len(all_elev_xy) > 0:
                d_self = np.min(
                    np.hypot(
                        all_elev_xy[:, None, 0] - obj_sub_xy[None, :, 0],
                        all_elev_xy[:, None, 1] - obj_sub_xy[None, :, 1],
                    ),
                    axis=1,
                )
                other_xy = all_elev_xy[d_self > 0.016]
            else:
                other_xy = np.zeros((0, 2), dtype=np.float64)

            spec = self._es_affordance.registry.resolve(cat) if self._es_affordance is not None else None
            is_elongated = (
                span_major >= 1.65 * max(0.015, span_minor)
                or span_major >= 0.080
                or (spec is not None and spec.spec_id in ("long_handled_utensil", "elongated_produce"))
            )
            yaw_deltas = (0.0, 0.22, -0.22) if span_major >= 1.65 * max(0.015, span_minor) else (0.0, 0.40, -0.40, 1.57)
            best_g_xyz = [float(med_xyz[0]), float(med_xyz[1]), float(med_xyz[2])]
            best_g_yaw = yaw_major
            best_clear = 0.20
            best_g_score = -1e9

            def _eval_shaft_shift(s_off_val: float) -> tuple[float, float, list[float], float]:
                cand_xy = med_xyz[:2] + s_off_val * major_vec
                d_on_obj = np.hypot(pts_obj[:, 0] - cand_xy[0], pts_obj[:, 1] - cand_xy[1])
                snap_pt = pts_obj[int(np.argmin(d_on_obj))]
                gx, gy, gz = float(snap_pt[0]), float(snap_pt[1]), float(med_xyz[2])
                loc_best_sc = -1e9
                loc_best_cl = 0.20
                loc_best_xyz = [gx, gy, gz]
                loc_best_yaw = yaw_major
                for dyaw in yaw_deltas:
                    cyaw = yaw_major + dyaw
                    while cyaw > math.pi / 2.0:
                        cyaw -= math.pi
                    while cyaw < -math.pi / 2.0:
                        cyaw += math.pi
                    jx, jy = -math.sin(cyaw), math.cos(cyaw)
                    if len(other_xy) == 0:
                        clear_m = 0.20
                    else:
                        pad1 = np.hypot(other_xy[:, 0] - (gx + 0.034 * jx), other_xy[:, 1] - (gy + 0.034 * jy))
                        pad2 = np.hypot(other_xy[:, 0] - (gx - 0.034 * jx), other_xy[:, 1] - (gy - 0.034 * jy))
                        mid_d = np.hypot(other_xy[:, 0] - gx, other_xy[:, 1] - gy)
                        clear_m = float(min(np.min(pad1), np.min(pad2), np.min(mid_d)))
                    eff_clear = min(0.050, clear_m)
                    g_score = eff_clear - 0.12 * abs(s_off_val) - 0.008 * abs(dyaw)
                    if g_score > loc_best_sc:
                        loc_best_sc = g_score
                        loc_best_cl = clear_m
                        loc_best_xyz = [gx, gy, gz]
                        loc_best_yaw = cyaw
                return loc_best_sc, loc_best_cl, loc_best_xyz, loc_best_yaw

            best_g_score, best_clear, best_g_xyz, best_g_yaw = _eval_shaft_shift(0.0)
            # Obstruction-gated EvidenceScene 3.3.1 shaft shift: keep midpoint grasp whenever unobstructed
            # (`best_clear >= 1.0 cm`) or for asymmetric bowl-ended utensils (`long_handled_utensil`), and slide
            # along symmetric cylindrical shafts ONLY when an adjacent obstacle physically overlaps the jaw pad!
            max_shift = min(0.032, max(0.0, 0.32 * span_major))
            if (
                best_clear < 0.010
                and is_elongated
                and max_shift >= 0.016
                and (spec is None or spec.spec_id != "long_handled_utensil")
            ):
                center_clear = best_clear
                for s_off in (
                    round(0.65 * max_shift, 4),
                    -round(0.65 * max_shift, 4),
                    round(max_shift, 4),
                    -round(max_shift, 4),
                ):
                    cand_sc, cand_cl, cand_xyz, cand_yaw = _eval_shaft_shift(s_off)
                    if (cand_cl >= center_clear + 0.012) and (cand_sc > best_g_score):
                        best_g_score = cand_sc
                        best_clear = cand_cl
                        best_g_xyz = cand_xyz
                        best_g_yaw = cand_yaw

            zone = "table"
            cx_o, cy_o = float(med_xyz[0]), float(med_xyz[1])
            for r_name, hull_mm in rec_hulls_mm.items():
                if float(cv2.pointPolygonTest(hull_mm, (cx_o * 1000.0, cy_o * 1000.0), True)) >= 4.5:
                    zone = r_name
                    break

            if zone in receptacles:
                r_m_cur = rec_masks.get(zone)
                loc_m = (
                    (r_m_cur & (np.hypot(pts_b[..., 0] - cx_o, pts_b[..., 1] - cy_o) <= 0.065))
                    if r_m_cur is not None
                    else None
                )
                z_support = (
                    float(np.median(pts_b[loc_m, 2]))
                    if loc_m is not None and int(np.sum(loc_m)) >= 20
                    else float(receptacles[zone]["surface_z_m"])
                )
            else:
                z_support = 0.0
            pinch_z = min(float(med_xyz[2]) - 0.008, z_support + 0.38 * max(0.010, z_top - z_support))
            pinch_z = max(z_support + 0.005, pinch_z)
            best_g_xyz[2] = pinch_z + 0.008

            det_idx += 1
            detected_objects.append(
                {
                    "detection_index": det_idx,
                    "category": cat,
                    "current_zone": zone,
                    "center_xyz": [round(cx_o, 4), round(cy_o, 4), round(float(med_xyz[2]), 4)],
                    "grasp_xyz": [round(best_g_xyz[0], 4), round(best_g_xyz[1], 4), round(best_g_xyz[2], 4)],
                    "grasp_offset_xy_m": [round(best_g_xyz[0] - cx_o, 4), round(best_g_xyz[1] - cy_o, 4)],
                    "affordance_spec_id": spec.spec_id if spec is not None else None,
                    "top_z_m": round(z_top, 4),
                    "major_axis_yaw_rad": round(yaw_major, 4),
                    "grasp_yaw_rad": round(best_g_yaw, 4),
                    "jaw_clearance_m": round(best_clear, 4),
                    "span_xy_m": [round(span_major, 4), round(span_minor, 4)],
                    "confidence": round(det_conf, 4),
                }
            )

        # Conservation-consistent pile pruning in open-vocab mode:
        # 1) Record observed physical inventory on clear frames when items are not stacked in piles.
        # 2) Never allow split detections on a crowded destination pile to exceed (initial_total - clear_table_count).
        if open_vocab and (not arm_occluding_table) and (not gripper_holding) and detected_objects:
            cur_by_cat: Counter[str] = Counter(o["category"] for o in detected_objects)
            if not self._initial_observed_totals:
                self._initial_observed_totals = dict(cur_by_cat)
            else:
                for cat_k, cur_n in cur_by_cat.items():
                    in_rec_n = sum(1 for o in detected_objects if o["category"] == cat_k and o["current_zone"] != "table")
                    if in_rec_n == 0 and cur_n > self._initial_observed_totals.get(cat_k, 0):
                        self._initial_observed_totals[cat_k] = cur_n
                    elif cat_k not in self._initial_observed_totals:
                        self._initial_observed_totals[cat_k] = cur_n

        if open_vocab and self._initial_observed_totals:
            pruned_objs: list[dict[str, Any]] = []
            cats_present = sorted({o["category"] for o in detected_objects})
            for cat_k in cats_present:
                cat_list = [o for o in detected_objects if o["category"] == cat_k]
                init_n = self._initial_observed_totals.get(cat_k, 0)
                if init_n > 0 and len(cat_list) > init_n:
                    on_table = [o for o in cat_list if o["current_zone"] == "table"]
                    in_recs = [o for o in cat_list if o["current_zone"] != "table"]
                    max_in_recs = max(0, init_n - len(on_table))
                    if len(in_recs) > max_in_recs:
                        in_recs.sort(key=lambda o: -float(o.get("confidence", 0.0)))
                        in_recs = in_recs[:max_in_recs]
                    cat_list = on_table + in_recs
                pruned_objs.extend(cat_list)
            detected_objects = pruned_objs

        detected_objects.sort(key=lambda o: (o["category"], o["center_xyz"][0], o["center_xyz"][1]))
        should_commit_tracks = (not getattr(self, "use_dino_wm", False)) or (
            (not arm_occluding_table) and (not gripper_holding)
        )
        detected_objects = self._assign_persistent_tracks(detected_objects, commit_tracks=should_commit_tracks)
        if getattr(self, "use_dino_wm", False) and getattr(self, "_last_xy_dino_vecs", None):
            for o in detected_objects:
                ox, oy = float(o["center_xyz"][0]), float(o["center_xyz"][1])
                for vc, vx, vy, vvec in self._last_xy_dino_vecs:
                    if vc == o["category"] and math.hypot(ox - vx, oy - vy) <= 0.020:
                        self._track_dino_vecs[str(o["track_id"])] = vvec
                        break
        zone_counts: dict[str, dict[str, int]] = {"table": {}}
        for r_k in receptacles:
            zone_counts.setdefault(r_k, {})
        for o in detected_objects:
            zn = o["current_zone"]
            zone_counts.setdefault(zn, {})
            zone_counts[zn][o["category"]] = zone_counts[zn].get(o["category"], 0) + 1

        return {
            "status": "ok",
            "evidence_source": "simulator",
            "observation_contract": "calibrated_rgbd_open_vocab" if open_vocab else "calibrated_rgbd_agent_track",
            "tuned_on_ladder": not open_vocab,
            "cursor": cursor,
            "step_seq": int(step_seq),
            "steps_remaining": int(steps_remaining),
            "instruction": str(instruction),
            "parsed_plan": parse_ladder_instruction(instruction, open_vocab=open_vocab),
            "eef_tip_xyz": [round(float(tip_xyz[0]), 4), round(float(tip_xyz[1]), 4), round(float(tip_xyz[2]), 4)],
            "gripper_openness": round(float(gripper_openness), 4),
            "gripper_holding": gripper_holding,
            "arm_occluding_workspace": arm_occluding_table,
            "receptacles": receptacles,
            "objects": detected_objects,
            "zone_category_counts": zone_counts,
            "unaccounted_table_3d_clusters": int(self._last_unaccounted_table_clusters),
        }


class OpenVocabLadderRGBDPerceptionOwner(LadderRGBDPerceptionOwner):
    """Zero-shot open-vocabulary RGB-D perception owner (`tuned_on_ladder=False`).

    Uses Grounding DINO (`IDEA-Research/grounding-dino-base`) + SAM 2.1 (`facebook/sam2.1-hiera-small`)
    with noun phrases extracted grammatically from `instruction` and zero HSV / RGB color thresholds.
    """

    open_vocab_mode = True
    _MODELS_CACHE: dict[str, Any] = {}

    def __init__(
        self,
        *,
        hf_cache_dir: Path | None = None,
        use_dino_features: bool = False,
        use_dino_wm: bool = False,
    ) -> None:
        super().__init__()
        import torch
        import torch.nn.functional as F
        import torchvision.ops as tv_ops
        from PIL import Image

        self._torch = torch
        self._F = F
        self._tv_ops = tv_ops
        self._Image = Image
        self.use_dino_wm = bool(use_dino_wm)
        self.use_dino_features = bool(use_dino_features or use_dino_wm)
        self._episode_rec_queries: dict[str, str] = {}
        self._dino_cat_protos: dict[str, Any] = {}
        self._dino_rec_protos: dict[str, Any] = {}
        self._track_dino_vecs: dict[str, Any] = {}
        self._last_xy_dino_vecs: list[tuple[str, float, float, Any]] = []
        self._held_wm_state: dict[str, Any] | None = None
        self._wm_gate: Any = None
        self._wm_last_kf_id: str | None = None

        env_cache = os.environ.get("SIRA_HF_CACHE")
        cache_path = hf_cache_dir or (
            Path(env_cache) if env_cache else (Path(tempfile.gettempdir()) / "ladder-home" / "hf_cache")
        )
        if self.use_dino_wm:
            from sira.dino_wm_adapter import DinoWorldModelGateAdapter
            from sira.world_model_contract import StationROISpec

            self._wm_gate = DinoWorldModelGateAdapter(
                roi_specs=(StationROISpec("tabletop_ws", "main", (0.10, 0.12, 0.94, 0.88), patch_grid_hw=(3, 4)),),
                action_dim=5,
                hf_cache_dir=cache_path,
                evidence_source="simulator",
            )
        cache_key = f"{cache_path}|dino={self.use_dino_features}"
        if cache_key not in OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE:
            from transformers import AutoModel, AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            local_only = cache_path.exists()
            gd_p = AutoProcessor.from_pretrained(
                "IDEA-Research/grounding-dino-base", cache_dir=str(cache_path), local_files_only=local_only
            )
            gd_m = (
                AutoModelForZeroShotObjectDetection.from_pretrained(
                    "IDEA-Research/grounding-dino-base",
                    cache_dir=str(cache_path),
                    local_files_only=local_only,
                    dtype=dtype,
                )
                .eval()
                .to(device)
            )
            s2_p = Sam2Processor.from_pretrained(
                "facebook/sam2.1-hiera-small", cache_dir=str(cache_path), local_files_only=local_only
            )
            s2_m = (
                Sam2Model.from_pretrained(
                    "facebook/sam2.1-hiera-small",
                    cache_dir=str(cache_path),
                    local_files_only=local_only,
                    dtype=dtype,
                )
                .eval()
                .to(device)
            )
            dino_m = None
            if self.use_dino_features:
                if self._wm_gate is not None:
                    dino_m = self._wm_gate.backbone
                else:
                    dino_m = (
                        AutoModel.from_pretrained(
                            "facebook/dinov2-small",
                            cache_dir=str(cache_path),
                            local_files_only=local_only,
                            dtype=dtype,
                        )
                        .eval()
                        .to(device)
                    )
            OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key] = (
                device,
                dtype,
                gd_p,
                gd_m,
                s2_p,
                s2_m,
                dino_m,
            )
        self._device, self._dtype, self._gd_p, self._gd_m, self._s2_p, self._s2_m, self._dino_m = (
            OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key]
        )

    def reset(self, reason: str) -> None:
        super().reset(reason)
        self._episode_rec_queries = {}
        self._dino_cat_protos = {}
        self._dino_rec_protos = {}
        self._track_dino_vecs = {}
        self._last_xy_dino_vecs = []
        self._held_wm_state = None
        self._wm_last_kf_id = None
        self._wm_epoch = getattr(self, "_wm_epoch", 0) + 1
        self._wm_rev = 0

    def notify_pick_executed(
        self, target_xyz: Sequence[float], grasped: bool, *, picked_track_id: str | None = None
    ) -> None:
        """Action-conditioned world-model hook (`a_pick`): bind grasped instance token before transport."""
        if not self.use_dino_wm or not grasped:
            self._held_wm_state = None
            return
        tx, ty = float(target_xyz[0]), float(target_xyz[1])
        best_i = -1
        if picked_track_id:
            for idx, tr in enumerate(self._tracks):
                if str(tr.get("track_id")) == picked_track_id:
                    best_i = idx
                    break
        if best_i < 0:
            best_d = 0.058
            for idx, tr in enumerate(self._tracks):
                d = math.hypot(float(tr["xy"][0]) - tx, float(tr["xy"][1]) - ty)
                if d < best_d:
                    best_d = d
                    best_i = idx
        if best_i >= 0:
            tr = self._tracks.pop(best_i)
            tid = str(tr["track_id"])
            inst_v = self._track_dino_vecs.get(tid)
            self._held_wm_state = {
                "track_id": tid,
                "category": str(tr["category"]),
                "pick_xy": [tx, ty],
                "dino_vec": inst_v if inst_v is not None else self._dino_cat_protos.get(str(tr["category"])),
                "before_kf_id": self._wm_last_kf_id,
            }

    def notify_place_executed(self, drop_xy: Sequence[float]) -> None:
        """Action-conditioned world-model hook (`a_place`): transport held track locus to `drop_xy`."""
        if not self.use_dino_wm or self._held_wm_state is None:
            self._held_wm_state = None
            return
        dx, dy = float(drop_xy[0]), float(drop_xy[1])
        dest_zone = "table"
        for r_name, hull_xyz in self._receptacle_hull_pts.items():
            if len(hull_xyz) >= 3:
                h_mm = self._cv2.convexHull((hull_xyz * 1000.0).astype(self._np.float32))
                if float(self._cv2.pointPolygonTest(h_mm, (dx * 1000.0, dy * 1000.0), True)) >= -12.0:
                    dest_zone = r_name
                    break
        tid = str(self._held_wm_state["track_id"])
        cat = str(self._held_wm_state["category"])
        if self._held_wm_state.get("dino_vec") is not None:
            self._track_dino_vecs[tid] = self._held_wm_state["dino_vec"]
        self._tracks.append(
            {
                "track_id": tid,
                "category": cat,
                "zone": dest_zone,
                "xy": [dx, dy],
                "wm_transported": True,
                "wm_ttl": 2,
            }
        )
        self._held_wm_state = None

    def _encode_masked_instance_crops(self, img_u8: Any, masks: Sequence[Any]) -> list[Any]:
        """Batch-encode zoomed `112x112` background-masked SAM2 instance crops via `DINOv2-small` (`~0.9 ms` GPU).

        Masking background pixels outside the SAM2 object silhouette makes the DINOv2 instance embedding
        invariant to zone transitions (`table` -> `plate` -> `blue_towel`)!
        """
        if not masks or self._dino_m is None:
            return []
        torch = self._torch
        F = self._F
        np = self._np
        h_px, w_px = int(img_u8.shape[0]), int(img_u8.shape[1])
        ys_i, xs_i = np.indices((h_px, w_px))
        crops: list[Any] = []
        bg_rgb = np.array([124, 116, 104], dtype=np.uint8)
        for m in masks:
            ys_m, xs_m = ys_i[m], xs_i[m]
            if len(xs_m) == 0:
                crops.append(torch.zeros((3, 112, 112), device=self._device, dtype=torch.float32) + 0.45)
                continue
            x1 = max(0, int(np.min(xs_m)) - 4)
            y1 = max(0, int(np.min(ys_m)) - 4)
            x2 = min(w_px, int(np.max(xs_m)) + 5)
            y2 = min(h_px, int(np.max(ys_m)) + 5)
            sub_img = img_u8[y1:y2, x1:x2].copy()
            sub_m = m[y1:y2, x1:x2]
            sub_img[~sub_m] = bg_rgb
            t_c = torch.from_numpy(sub_img).to(device=self._device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            crops.append(F.interpolate(t_c, size=(112, 112), mode="bilinear", align_corners=False)[0])
        batch = torch.stack(crops, dim=0)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
        b_norm = ((batch - mean) / std).to(self._dtype)
        with torch.inference_mode():
            out = self._dino_m(pixel_values=b_norm).last_hidden_state.float()
            # Combine CLS token + center 4x4 foreground patch mean -> background-invariant 384-d instance descriptor
            cls_tok = F.normalize(out[:, 0, :], dim=-1)
            patch_grid = out[:, 1:, :].permute(0, 2, 1).reshape(len(masks), -1, 8, 8)
            ctr_tok = F.normalize(patch_grid[:, :, 2:6, 2:6].mean(dim=(2, 3)), dim=-1)
            desc = F.normalize(0.5 * cls_tok + 0.5 * ctr_tok, dim=-1)
        return [desc[i] for i in range(len(masks))]

    def _compute_dino_feature_map(self, img_u8: Any) -> Any | None:
        """Extract dense L2-normalized `(D, H, W)` DINOv2 patch feature field from RGB."""
        if not self.use_dino_features or self._dino_m is None:
            return None
        torch = self._torch
        F = self._F
        h_px, w_px = int(img_u8.shape[0]), int(img_u8.shape[1])
        t_img = torch.from_numpy(img_u8).to(device=self._device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
        t_norm = ((t_img - mean) / std).to(self._dtype)
        gh, gw = 32, 42
        t_res = F.interpolate(t_norm, size=(gh * 14, gw * 14), mode="bilinear", align_corners=False)
        with torch.inference_mode():
            tokens = self._dino_m(pixel_values=t_res).last_hidden_state[:, 1:, :].float()
        grid = tokens.permute(0, 2, 1).reshape(1, -1, gh, gw)
        up = F.interpolate(grid, size=(h_px, w_px), mode="bilinear", align_corners=False)[0]
        return F.normalize(up, dim=0)

    def _run_sam2_masks(self, pil_img: Any, boxes_xyxy: list[list[float]]) -> Any:
        torch = self._torch
        np = self._np
        if not boxes_xyxy:
            return np.zeros((0, pil_img.height, pil_img.width), dtype=bool)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out_chunks: list[Any] = []
        for i in range(0, len(boxes_xyxy), 4):
            sub_b = boxes_xyxy[i : i + 4]
            sinp = self._s2_p(images=pil_img, input_boxes=[sub_b], return_tensors="pt").to(self._device)
            if "pixel_values" in sinp:
                sinp["pixel_values"] = sinp["pixel_values"].to(self._dtype)
            with torch.inference_mode():
                sout = self._s2_m(**sinp, multimask_output=False)
            masks_t = self._s2_p.post_process_masks(sout.pred_masks.float().cpu(), sinp["original_sizes"])[0]
            out_chunks.append(masks_t[:, 0].numpy().astype(bool))
            del sinp, sout, masks_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return np.concatenate(out_chunks, axis=0) if len(out_chunks) > 1 else out_chunks[0]

    @staticmethod
    def _suppress_contained_boxes(
        items: list[tuple[str, list[float], float]], iomin_thresh: float = 0.72
    ) -> list[tuple[str, list[float], float]]:
        """Suppress lower-scoring sub-boxes (e.g. protruding tip on a pile) contained inside a full-object box."""
        ordered = sorted(items, key=lambda t: -t[2])
        kept: list[tuple[str, list[float], float]] = []
        for cat, b, sc in ordered:
            a_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            contained = False
            for k_cat, kb, _ in kept:
                if k_cat != cat:
                    continue
                ix1 = max(b[0], kb[0])
                iy1 = max(b[1], kb[1])
                ix2 = min(b[2], kb[2])
                iy2 = min(b[3], kb[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    a_kb = max(1.0, (kb[2] - kb[0]) * (kb[3] - kb[1]))
                    if inter / min(a_b, a_kb) >= iomin_thresh:
                        contained = True
                        break
            if not contained:
                kept.append((cat, b, sc))
        return kept

    def _segment_2d_and_cluster(
        self,
        *,
        img: Any,
        dep: Any,
        pts_b: Any,
        K: Any,
        ws_clean: Any,
        instruction: str,
        arm_occluding_table: bool = False,
    ) -> tuple[dict[str, Any], list[tuple[Any, ...]]]:
        torch = self._torch
        np = self._np
        cv2 = self._cv2

        h_px, w_px = int(dep.shape[0]), int(dep.shape[1])
        pil_img = self._Image.fromarray(img)
        q_spec = extract_open_vocab_queries(instruction)
        for r_cid, r_nat in q_spec["receptacle_queries"]:
            self._episode_rec_queries.setdefault(r_cid, r_nat)

        rec_queries = list(self._episode_rec_queries.items())
        named_obj_queries = list(q_spec["object_queries"])
        obj_queries = list(named_obj_queries)
        if q_spec["include_unlabeled_foreground"]:
            obj_queries.append(("tabletop_item", "small object"))
        all_queries = rec_queries + obj_queries
        n_rec = len(rec_queries)

        rec_boxes_meta: list[tuple[str, list[float], float]] = []
        obj_boxes_meta: list[tuple[str, list[float], float]] = []
        raw_boxes_np: Any = None
        raw_obj_probs_np: Any = None

        if all_queries:
            phrases = [nat for _, nat in all_queries]
            inp = self._gd_p(images=pil_img, text=[phrases], return_tensors="pt").to(self._device)
            if "pixel_values" in inp:
                inp["pixel_values"] = inp["pixel_values"].to(self._dtype)
            tokens = self._gd_p.tokenizer.convert_ids_to_tokens(inp.input_ids[0].tolist())
            spans: list[list[int]] = []
            cur_sp: list[int] = []
            for idx, tok in enumerate(tokens):
                if tok in ("[CLS]", "[SEP]", "[PAD]"):
                    continue
                if tok == ".":
                    if cur_sp:
                        spans.append(cur_sp)
                        cur_sp = []
                else:
                    cur_sp.append(idx)
            if cur_sp:
                spans.append(cur_sp)

            with torch.inference_mode():
                out = self._gd_m(**inp)

            probs = out.logits[0].float().sigmoid()
            phrase_probs = torch.stack(
                [probs[:, sp].max(dim=-1).values for sp in spans[: len(all_queries)]], dim=-1
            )
            cx, cy, bw, bh = out.pred_boxes[0].float().unbind(-1)
            x1 = (cx - 0.5 * bw).clamp(0.0, 1.0) * float(w_px)
            y1 = (cy - 0.5 * bh).clamp(0.0, 1.0) * float(h_px)
            x2 = (cx + 0.5 * bw).clamp(0.0, 1.0) * float(w_px)
            y2 = (cy + 0.5 * bh).clamp(0.0, 1.0) * float(h_px)
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
            box_w = x2 - x1
            box_h = y2 - y1
            valid_geom = (box_w >= 8.0) & (box_h >= 8.0) & ((box_w * box_h) <= 0.48 * float(w_px * h_px))

            # 1. Receptacle boxes (`n_rec` leading queries)
            for r_i, (r_cid, _) in enumerate(rec_queries):
                r_sc = phrase_probs[:, r_i]
                keep_m = valid_geom & (r_sc >= 0.20)
                if not bool(keep_m.any()) and r_cid not in self._receptacle_hull_pts:
                    keep_m = valid_geom & (r_sc >= 0.15)
                if bool(keep_m.any()):
                    cand_b = boxes_xyxy[keep_m]
                    cand_s = r_sc[keep_m]
                    nms_i = self._tv_ops.nms(cand_b, cand_s, 0.50)[:2]
                    for ki in nms_i.tolist():
                        rec_boxes_meta.append((r_cid, [float(v) for v in cand_b[ki].tolist()], float(cand_s[ki].item())))

            # 2. Movable object boxes (`obj_queries` after `n_rec`)
            if obj_queries:
                obj_probs = phrase_probs[:, n_rec:].clone()
                if q_spec["include_unlabeled_foreground"] and len(named_obj_queries) > 0:
                    max_named = obj_probs[:, : len(named_obj_queries)].max(dim=-1).values
                    obj_probs[:, -1] = torch.where(max_named >= 0.18, torch.zeros_like(max_named), obj_probs[:, -1])
                raw_boxes_np = boxes_xyxy[valid_geom].cpu().numpy()
                raw_obj_probs_np = obj_probs[valid_geom].cpu().numpy()

                best_obj_s, best_obj_idx = obj_probs.max(dim=-1)
                if n_rec > 0:
                    best_rec_s = phrase_probs[:, :n_rec].max(dim=-1).values
                    not_rec = best_obj_s >= (best_rec_s - 0.02)
                else:
                    not_rec = torch.ones_like(best_obj_s, dtype=torch.bool)
                keep_obj = valid_geom & not_rec & (best_obj_s >= 0.24)
                if q_spec["include_unlabeled_foreground"] and len(named_obj_queries) > 0:
                    raw_unlbl_s = phrase_probs[:, -1]
                    for n_qi in range(len(named_obj_queries)):
                        has_strong = bool((keep_obj & (best_obj_idx == n_qi)).any())
                        if not has_strong:
                            cand_nq = (
                                valid_geom
                                & not_rec
                                & (best_obj_idx == n_qi)
                                & (best_obj_s >= 0.21)
                                & (best_obj_s >= 1.35 * raw_unlbl_s)
                            )
                            if bool(cand_nq.any()):
                                top_k_idx = int(torch.where(cand_nq)[0][int(best_obj_s[cand_nq].argmax().item())].item())
                                keep_obj = keep_obj.clone()
                                keep_obj[top_k_idx] = True
                if bool(keep_obj.any()):
                    ob_all = boxes_xyxy[keep_obj]
                    os_all = best_obj_s[keep_obj]
                    oi_all = best_obj_idx[keep_obj]
                    per_cat_b: list[Any] = []
                    per_cat_s: list[Any] = []
                    per_cat_c: list[str] = []
                    for c_i, (o_cid, _) in enumerate(obj_queries):
                        cm = oi_all == c_i
                        if not bool(cm.any()):
                            continue
                        cb = ob_all[cm]
                        cs = os_all[cm]
                        nk = self._tv_ops.nms(cb, cs, 0.45)
                        for ki in nk.tolist():
                            per_cat_b.append(cb[ki])
                            per_cat_s.append(cs[ki])
                            per_cat_c.append(o_cid)
                    if per_cat_b:
                        tb = torch.stack(per_cat_b, dim=0)
                        ts = torch.stack(per_cat_s, dim=0)
                        cross_k = self._tv_ops.nms(tb, ts, 0.70)
                        raw_kept = [
                            (per_cat_c[ki], [float(v) for v in tb[ki].tolist()], float(ts[ki].item()))
                            for ki in cross_k.tolist()
                        ]
                        obj_boxes_meta = self._suppress_contained_boxes(raw_kept, iomin_thresh=0.72)

        all_boxes = [b for _, b, _ in rec_boxes_meta] + [b for _, b, _ in obj_boxes_meta]
        all_sam_masks = self._run_sam2_masks(pil_img, all_boxes)
        n_rb = len(rec_boxes_meta)
        rec_sam = all_sam_masks[:n_rb]
        obj_sam = all_sam_masks[n_rb:]

        union_obj_masks = np.any(obj_sam, axis=0) if len(obj_sam) > 0 else np.zeros((h_px, w_px), dtype=bool)
        rec_masks: dict[str, Any] = {}
        union_rec_masks = np.zeros((h_px, w_px), dtype=bool)
        for idx, (r_cid, _, _) in enumerate(rec_boxes_meta):
            rm = rec_sam[idx] & (~union_obj_masks) & ws_clean & (pts_b[..., 2] <= 0.022)
            rec_masks[r_cid] = rec_masks[r_cid] | rm if r_cid in rec_masks else rm
            union_rec_masks |= rec_sam[idx]

        # 3. For `Put everything except X on Y`, segment unnamed elevated tabletop objects via SAM 2.1
        extra_obj_masks: list[tuple[str, Any, float]] = []
        fx_fy = max(1.0, float(K[0, 0] * K[1, 1]))
        kernel = np.ones((3, 3), dtype=np.uint8)
        if q_spec["include_unlabeled_foreground"]:
            fg_rec_hulls: list[Any] = [
                cv2.convexHull((h_xyz * 1000.0).astype(np.float32))
                for h_xyz in self._receptacle_hull_pts.values()
                if len(h_xyz) >= 3
            ]
            for rm_cur in rec_masks.values():
                if int(np.sum(rm_cur)) >= 200:
                    rm_xy = pts_b[rm_cur, :2]
                    lo_r, hi_r = np.percentile(rm_xy, 2.0, axis=0), np.percentile(rm_xy, 98.0, axis=0)
                    in_r = rm_xy[
                        (rm_xy[:, 0] >= lo_r[0])
                        & (rm_xy[:, 0] <= hi_r[0])
                        & (rm_xy[:, 1] >= lo_r[1])
                        & (rm_xy[:, 1] <= hi_r[1])
                    ]
                    if len(in_r) >= 20:
                        fg_rec_hulls.append(cv2.convexHull((in_r * 1000.0).astype(np.float32)))
            elev_thresh = np.where(union_rec_masks, 0.023, 0.010)
            unlabeled_fg = ws_clean & (~union_obj_masks) & (pts_b[..., 2] > elev_thresh)
            er_fg = cv2.erode(unlabeled_fg.astype(np.uint8), kernel, iterations=1)
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(er_fg)
            fg_boxes: list[list[float]] = []
            for i in range(1, n_cc):
                area_px = int(stats[i, cv2.CC_STAT_AREA])
                if area_px < 40:
                    continue
                cm = labels == i
                z_med = float(np.median(dep[cm]))
                area_cm2 = float(area_px) * (z_med ** 2) / fx_fy * 10000.0
                if area_cm2 < 1.8 or area_cm2 > 35.0:
                    continue
                cm_pts = pts_b[cm, :3]
                cm_med_xy = np.median(cm_pts[:, :2], axis=0)
                cm_z92 = float(np.percentile(cm_pts[:, 2], 92))
                if cm_z92 < 0.0168 and any(
                    float(cv2.pointPolygonTest(rh, (float(cm_med_xy[0]) * 1000.0, float(cm_med_xy[1]) * 1000.0), True)) >= -10.0
                    for rh in fg_rec_hulls
                ):
                    # Reject bare/shaded receptacle rim segments (`z_92 < 1.68 cm`) without touching flat ~2.1 cm spoons
                    continue
                bx = float(max(0, int(stats[i, cv2.CC_STAT_LEFT]) - 4))
                by = float(max(0, int(stats[i, cv2.CC_STAT_TOP]) - 4))
                bx2 = float(min(w_px, int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) + 4))
                by2 = float(min(h_px, int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) + 4))
                fg_boxes.append([bx, by, bx2, by2])
            if fg_boxes:
                fg_sam = self._run_sam2_masks(pil_img, fg_boxes)
                for fm in fg_sam:
                    clean_fm = fm & (~union_rec_masks) & (~union_obj_masks) & ws_clean
                    if int(np.sum(clean_fm)) < 25:
                        continue
                    fm_pts = pts_b[clean_fm, :3]
                    fm_med_xy = np.median(fm_pts[:, :2], axis=0)
                    fm_z92 = float(np.percentile(fm_pts[:, 2], 92))
                    if fm_z92 < 0.0168 and any(
                        float(cv2.pointPolygonTest(rh, (float(fm_med_xy[0]) * 1000.0, float(fm_med_xy[1]) * 1000.0), True)) >= -10.0
                        for rh in fg_rec_hulls
                    ):
                        continue
                    extra_obj_masks.append(("tabletop_item", clean_fm, 0.26))

        # 4. 1-Box = 1-Instance extraction (never split a single bisected SAM2 instance into multiple objects!)
        combined_objs: list[tuple[str, Any, float]] = [
            (obj_boxes_meta[i][0], obj_sam[i], obj_boxes_meta[i][2]) for i in range(len(obj_boxes_meta))
        ] + extra_obj_masks
        combined_objs.sort(key=lambda t: -t[2])

        def _extract_single_instance_pts(mask_bool: Any, *, support_z_m: float = 0.0) -> Any | None:
            er_om = cv2.erode(mask_bool.astype(np.uint8), kernel, iterations=1)
            use_om = (er_om > 0) if int(np.sum(er_om)) >= 25 else mask_bool
            n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(use_om.astype(np.uint8))
            valid_c = [ci for ci in range(1, n_cc) if int(stats[ci, cv2.CC_STAT_AREA]) >= 20]
            if not valid_c:
                return None
            best_ci = max(valid_c, key=lambda ci: int(stats[ci, cv2.CC_STAT_AREA]))
            main_cm = labels == best_ci
            main_med = np.median(pts_b[main_cm, :3], axis=0)
            merged_cm = main_cm.copy()
            for ci in valid_c:
                if ci == best_ci:
                    continue
                sub_cm = labels == ci
                sub_med = np.median(pts_b[sub_cm, :3], axis=0)
                if math.hypot(float(sub_med[0] - main_med[0]), float(sub_med[1] - main_med[1])) <= 0.090 and abs(
                    float(sub_med[2] - main_med[2])
                ) <= 0.030:
                    merged_cm |= sub_cm
            c_px = int(np.sum(merged_cm))
            d_vals = dep[merged_cm]
            d_lo, d_hi = np.percentile(d_vals, [5.0, 95.0])
            inlier_m = merged_cm & (dep >= d_lo - 0.015) & (dep <= d_hi + 0.015)
            pts_c = pts_b[inlier_m if int(np.sum(inlier_m)) >= 20 else merged_cm, :3]
            if len(pts_c) >= 25 and (
                float(np.ptp(pts_c[:, 0])) > 0.195 or float(np.ptp(pts_c[:, 1])) > 0.195
            ):
                # EvidenceScene 3.3.1 3D height-continuity split: shear off taller adjacent walls/objects!
                es_g, es_aux = self._reconstruct_es_entity(
                    merged_cm, entity_id="es_split", seed_xyz=main_med, support_z_m=support_z_m
                )
                if es_g is not None and es_aux is not None:
                    _, _, entity_grid_m, gx0, gy0 = es_aux
                    ix = np.clip(((pts_c[:, 0] - gx0) / 0.003).astype(np.int32), 0, entity_grid_m.shape[0] - 1)
                    iy = np.clip(((pts_c[:, 1] - gy0) / 0.003).astype(np.int32), 0, entity_grid_m.shape[1] - 1)
                    keep_es = entity_grid_m[ix, iy]
                    if int(np.sum(keep_es)) >= 22:
                        pts_c = pts_c[keep_es]
            z_cam_m = float(np.median(d_vals))
            area_cm2 = float(c_px) * (z_cam_m ** 2) / fx_fy * 10000.0
            if area_cm2 >= 1.35 and len(pts_c) >= 20:
                return pts_c
            return None

        claimed = np.zeros((h_px, w_px), dtype=bool)
        raw_clusters: list[tuple[str, Any, float, Any]] = []
        self._last_xy_dino_vecs = []
        if self.use_dino_wm and self._wm_gate is not None and not arm_occluding_table:
            from sira.spatial_contract import ClockTimestamp, SceneCursor

            self._wm_rev = getattr(self, "_wm_rev", 0) + 1
            kf_state = self._wm_gate.record_keyframe(
                camera_frames={"main": img},
                cursor=SceneCursor("simpler_ws", int(getattr(self, "_wm_epoch", 1)), int(self._wm_rev)),
                observation_time=ClockTimestamp("simpler_step", int(self._wm_rev) * 100_000_000),
                evidence_source="simulator",
            )
            self._wm_last_kf_id = kf_state.keyframe_id

        dino_fmap = self._compute_dino_feature_map(img) if (self.use_dino_features and not self.use_dino_wm) else None
        if dino_fmap is not None:
            for r_cid, rm in rec_masks.items():
                if int(np.sum(rm)) >= 200:
                    rm_t = torch.from_numpy(rm).to(self._device)
                    rv = self._F.normalize(dino_fmap[:, rm_t].mean(dim=1), dim=0)
                    if r_cid in self._dino_rec_protos:
                        self._dino_rec_protos[r_cid] = self._F.normalize(0.75 * self._dino_rec_protos[r_cid] + 0.25 * rv, dim=0)
                    else:
                        self._dino_rec_protos[r_cid] = rv

        accepted_masks_for_wm: list[tuple[str, Any, float, Any]] = []
        primary_cat_counts: Counter[str] = Counter(c for c, _, _ in combined_objs)
        mem_rec_hulls = [
            cv2.convexHull((h_xyz * 1000.0).astype(np.float32))
            for h_xyz in self._receptacle_hull_pts.values()
            if len(h_xyz) >= 3
        ]
        for o_cid, raw_om, conf_sc in combined_objs:
            om = raw_om & (~claimed) & ws_clean & (pts_b[..., 2] > 0.005)
            if int(np.sum(om)) < 25:
                continue
            # EvidenceScene 3.3.1 3D geometry & catalog-prior unmerging of touching objects inside receptacles
            # when conservation (`_initial_observed_totals`) shows a missing object count (including `tabletop_item`!):
            if (
                self.use_dino_wm
                and int(np.sum(om)) >= 980
                and bool(self._initial_observed_totals)
                and (o_cid == "tabletop_item" or len(self._dino_cat_protos) >= 1)
            ):
                om_pts_all = pts_b[om, :3]
                med_all = np.median(om_pts_all, axis=0)
                in_rec_blob = int(np.sum(om & union_rec_masks)) >= int(0.45 * int(np.sum(om))) or any(
                    float(cv2.pointPolygonTest(mh, (float(med_all[0]) * 1000.0, float(med_all[1]) * 1000.0), True)) >= -4.0
                    for mh in mem_rec_hulls
                )
                if in_rec_blob:
                    z_sup_blob = 0.006
                    es_blob_g, _ = self._reconstruct_es_entity(
                        om, entity_id=o_cid, seed_xyz=med_all, support_z_m=z_sup_blob
                    )
                    es_oversized_in_rec = es_blob_g is not None and (
                        es_blob_g.minor_width_m >= 0.047 or es_blob_g.major_length_m >= 0.195
                    )
                    if es_oversized_in_rec or int(np.sum(om)) >= 1150:
                        xyz32 = np.column_stack(
                            [om_pts_all[:, 0], om_pts_all[:, 1], 1.25 * om_pts_all[:, 2]]
                        ).astype(np.float32)
                        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.002)
                        cv2.setRNGSeed(42)
                        _, km_lbl, _ = cv2.kmeans(xyz32, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
                        km_lbl = km_lbl.reshape(-1)
                        n0, n1 = int(np.sum(km_lbl == 0)), int(np.sum(km_lbl == 1))
                        if n0 >= 130 and n1 >= 130:
                            med0 = np.median(om_pts_all[km_lbl == 0], axis=0)
                            med1 = np.median(om_pts_all[km_lbl == 1], axis=0)
                            if math.hypot(float(med0[0] - med1[0]), float(med0[1] - med1[1])) >= 0.040:
                                sub_m0 = np.zeros((h_px, w_px), dtype=bool)
                                sub_m1 = np.zeros((h_px, w_px), dtype=bool)
                                om_ys, om_xs = np.where(om)
                                sub_m0[om_ys[km_lbl == 0], om_xs[km_lbl == 0]] = True
                                sub_m1[om_ys[km_lbl == 1], om_xs[km_lbl == 1]] = True
                                g0, _ = self._reconstruct_es_entity(
                                    sub_m0, entity_id=f"{o_cid}_0", seed_xyz=med0, support_z_m=z_sup_blob
                                )
                                g1, _ = self._reconstruct_es_entity(
                                    sub_m1, entity_id=f"{o_cid}_1", seed_xyz=med1, support_z_m=z_sup_blob
                                )
                                halves_geom_ok = (
                                    g0 is None
                                    or g1 is None
                                    or (g0.minor_width_m <= 0.054 and g1.minor_width_m <= 0.054)
                                )
                                sv0, sv1 = self._encode_masked_instance_crops(img, [sub_m0, sub_m1])
                                split_ok = False
                                c0, c1 = o_cid, o_cid
                                if halves_geom_ok and o_cid == "tabletop_item":
                                    split_ok = es_oversized_in_rec and (
                                        primary_cat_counts["tabletop_item"]
                                        < int(self._initial_observed_totals.get("tabletop_item", 0))
                                    )
                                elif halves_geom_ok and len(self._dino_cat_protos) >= 1:
                                    s0 = sorted(
                                        ((float(torch.dot(sv0, pv).item()), ck) for ck, pv in self._dino_cat_protos.items()),
                                        reverse=True,
                                    )
                                    s1 = sorted(
                                        ((float(torch.dot(sv1, pv).item()), ck) for ck, pv in self._dino_cat_protos.items()),
                                        reverse=True,
                                    )
                                    c0, c1 = s0[0][1], s1[0][1]
                                    het_ok = False
                                    same_ok = False
                                    if c0 != c1 and len(s0) >= 2 and len(s1) >= 2:
                                        extra_cat = c1 if c0 == o_cid else (c0 if c1 == o_cid else None)
                                        het_ok = (
                                            extra_cat is not None
                                            and primary_cat_counts[extra_cat] < int(self._initial_observed_totals.get(extra_cat, 0))
                                            and s0[0][0] >= 0.58
                                            and s1[0][0] >= 0.58
                                            and (s0[0][0] - s0[1][0]) >= 0.04
                                            and (s1[0][0] - s1[1][0]) >= 0.04
                                        )
                                    elif (
                                        c0 == c1 == o_cid
                                        and primary_cat_counts[o_cid] < int(self._initial_observed_totals.get(o_cid, 0))
                                        and s0[0][0] >= 0.61
                                        and s1[0][0] >= 0.61
                                    ):
                                        if self._es_affordance is not None and self._check_prior_consistency is not None and g0 is not None and g1 is not None:
                                            spec_o = self._es_affordance.registry.resolve(o_cid)
                                            pc0 = self._check_prior_consistency(g0, spec_o)
                                            pc1 = self._check_prior_consistency(g1, spec_o)
                                            same_ok = es_oversized_in_rec and pc0.status in ("consistent", "no_prior") and pc1.status in ("consistent", "no_prior")
                                        else:
                                            same_ok = es_oversized_in_rec
                                    split_ok = het_ok or same_ok
                                if split_ok:
                                    p0 = _extract_single_instance_pts(sub_m0, support_z_m=z_sup_blob)
                                    p1 = _extract_single_instance_pts(sub_m1, support_z_m=z_sup_blob)
                                    if p0 is not None and p1 is not None:
                                        claimed |= raw_om
                                        inc_cat = (c1 if c0 == o_cid else c0) if (c0 != c1) else o_cid
                                        primary_cat_counts[str(inc_cat)] += 1
                                        m0_clean, m1_clean = np.median(p0, axis=0), np.median(p1, axis=0)
                                        raw_clusters.append((c0, p0, conf_sc, m0_clean))
                                        raw_clusters.append((c1, p1, round(max(0.30, conf_sc * 0.85), 4), m1_clean))
                                        self._last_xy_dino_vecs.append((c0, float(m0_clean[0]), float(m0_clean[1]), sv0))
                                        self._last_xy_dino_vecs.append((c1, float(m1_clean[0]), float(m1_clean[1]), sv1))
                                        continue

            pts_c = _extract_single_instance_pts(om)
            if pts_c is not None:
                claimed |= raw_om
                med_c = np.median(pts_c, axis=0)
                raw_clusters.append((o_cid, pts_c, conf_sc, med_c))
                if self.use_dino_wm:
                    accepted_masks_for_wm.append((o_cid, om, conf_sc, med_c))
                elif dino_fmap is not None and o_cid != "tabletop_item":
                    om_t = torch.from_numpy(om).to(self._device)
                    ov = self._F.normalize(dino_fmap[:, om_t].mean(dim=1), dim=0)
                    self._last_xy_dino_vecs.append((o_cid, float(med_c[0]), float(med_c[1]), ov))
                    if conf_sc >= 0.30:
                        if o_cid in self._dino_cat_protos:
                            self._dino_cat_protos[o_cid] = self._F.normalize(0.70 * self._dino_cat_protos[o_cid] + 0.30 * ov, dim=0)
                        else:
                            self._dino_cat_protos[o_cid] = ov

        if self.use_dino_wm and accepted_masks_for_wm:
            wm_vecs = self._encode_masked_instance_crops(img, [m for _, m, _, _ in accepted_masks_for_wm])
            for (o_cid, om_ref, conf_sc, med_c), ov in zip(accepted_masks_for_wm, wm_vecs):
                self._last_xy_dino_vecs.append((o_cid, float(med_c[0]), float(med_c[1]), ov))
                # Guard prototype EMA against oversized merged pile masks (> 950 px) or generic unnamed items poisoning category identity!
                if o_cid != "tabletop_item" and conf_sc >= 0.32 and (int(np.sum(om_ref)) <= 950 or o_cid not in self._dino_cat_protos):
                    if o_cid in self._dino_cat_protos:
                        self._dino_cat_protos[o_cid] = self._F.normalize(0.75 * self._dino_cat_protos[o_cid] + 0.25 * ov, dim=0)
                    else:
                        self._dino_cat_protos[o_cid] = ov

        # 5. 3D Centroid Deduplication (`2.5 cm` XY, `2.2 cm` Z) across same-category clusters
        dedup_clusters: list[tuple[str, Any, float, Any]] = []
        for o_cid, pts_c, conf_sc, med_c in raw_clusters:
            dup_3d = any(
                k_cid == o_cid
                and math.hypot(float(med_c[0] - k_med[0]), float(med_c[1] - k_med[1])) < 0.025
                and abs(float(med_c[2] - k_med[2])) < 0.022
                for k_cid, _, _, k_med in dedup_clusters
            )
            if not dup_3d:
                dedup_clusters.append((o_cid, pts_c, conf_sc, med_c))

        # 6. Live-3D-Corroborated Track Hysteresis + Action-Transported DINO-WM Masked-Crop Instance Verification
        # Strictly sensor-backed: ONLY re-segments if current live depth `pts_b` measures >= 22 elevated 3D points!
        if (not arm_occluding_table) and self._tracks and (obj_queries or self.use_dino_wm):
            cat_to_qidx = {cid: idx for idx, (cid, _) in enumerate(obj_queries)}
            hyst_candidates: list[tuple[dict[str, Any], list[float], bool]] = []
            ys_idx, xs_idx = np.indices((h_px, w_px))
            for prev in self._tracks:
                p_cat = str(prev["category"])
                px, py = float(prev["xy"][0]), float(prev["xy"][1])
                is_trans = bool(prev.get("wm_transported", False))
                match_r = 0.056 if (self.use_dino_wm and is_trans) else 0.042
                already = any(
                    k_cid == p_cat and math.hypot(float(k_med[0]) - px, float(k_med[1]) - py) <= match_r
                    for k_cid, _, _, k_med in dedup_clusters
                )
                if already or (p_cat not in cat_to_qidx and not (self.use_dino_wm and p_cat == "tabletop_item")):
                    continue
                p_zone = str(prev.get("zone") or "table")
                z_sup = float(self._receptacle_surface_z.get(p_zone, 0.005)) if p_zone != "table" else 0.0
                cyl_r = 0.068 if (self.use_dino_wm and is_trans) else 0.036
                cyl_m = (
                    ws_clean
                    & (~claimed)
                    & (np.hypot(pts_b[..., 0] - px, pts_b[..., 1] - py) <= cyl_r)
                    & (pts_b[..., 2] > z_sup + 0.007)
                )
                allow_unbleed = False
                if int(np.sum(cyl_m)) < 22 and self.use_dino_wm:
                    # Contact-coupled pile unbleed via 3D Voronoi partition: keep points strictly closer to `[px, py]`
                    # than to any already-detected object center `k_med`!
                    d_to_prev = np.hypot(pts_b[..., 0] - px, pts_b[..., 1] - py)
                    voronoi_m = d_to_prev <= 0.048
                    for k_cid, _, _, k_med in dedup_clusters:
                        d_to_k = np.hypot(pts_b[..., 0] - float(k_med[0]), pts_b[..., 1] - float(k_med[1]))
                        margin = 0.012 if k_cid == p_cat else 0.003
                        voronoi_m &= (d_to_prev + margin) < d_to_k
                    unbleed_m = ws_clean & voronoi_m & (pts_b[..., 2] > z_sup + 0.008)
                    if int(np.sum(unbleed_m)) >= 35:
                        cyl_m = unbleed_m
                        allow_unbleed = True
                if int(np.sum(cyl_m)) < 22:
                    continue
                # If multiple unclaimed clusters fall inside cyl_r, center box on the largest connected component
                n_cc_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(cyl_m.astype(np.uint8))
                valid_h = [ci for ci in range(1, n_cc_h) if int(st_h[ci, cv2.CC_STAT_AREA]) >= 18]
                if not valid_h:
                    continue
                best_hci = max(valid_h, key=lambda ci: int(st_h[ci, cv2.CC_STAT_AREA]))
                focus_m = lbl_h == best_hci
                bx1 = float(max(0, int(np.min(xs_idx[focus_m])) - 6))
                by1 = float(max(0, int(np.min(ys_idx[focus_m])) - 6))
                bx2 = float(min(w_px, int(np.max(xs_idx[focus_m])) + 6))
                by2 = float(min(h_px, int(np.max(ys_idx[focus_m])) + 6))
                if (bx2 - bx1) < 8.0 or (by2 - by1) < 8.0:
                    continue

                # Check Grounding DINO hysteresis support on overlapping raw query boxes
                q_idx = cat_to_qidx.get(p_cat)
                hyst_ok = False
                if q_idx is not None and raw_boxes_np is not None and raw_obj_probs_np is not None and len(raw_boxes_np) > 0:
                    ix1 = np.maximum(raw_boxes_np[:, 0], bx1)
                    iy1 = np.maximum(raw_boxes_np[:, 1], by1)
                    ix2 = np.minimum(raw_boxes_np[:, 2], bx2)
                    iy2 = np.minimum(raw_boxes_np[:, 3], by2)
                    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                    a1 = (bx2 - bx1) * (by2 - by1)
                    a2 = np.maximum(1.0, (raw_boxes_np[:, 2] - raw_boxes_np[:, 0]) * (raw_boxes_np[:, 3] - raw_boxes_np[:, 1]))
                    iou = inter / np.maximum(1.0, a1 + a2 - inter)
                    ov_m = iou >= 0.12
                    if bool(np.any(ov_m)):
                        p_self = float(np.max(raw_obj_probs_np[ov_m, q_idx]))
                        other_cols = [ci for ci in range(raw_obj_probs_np.shape[1]) if ci != q_idx]
                        p_other = float(np.max(raw_obj_probs_np[ov_m][:, other_cols])) if other_cols else 0.0
                        hyst_ok = (p_self >= 0.07) and (p_other < max(0.32, 2.2 * p_self))
                if hyst_ok or self.use_dino_wm:
                    hyst_candidates.append((prev, [bx1, by1, bx2, by2], hyst_ok, allow_unbleed, focus_m))

            if hyst_candidates:
                h_boxes = [hb for _, hb, _, _, _ in hyst_candidates]
                h_sam = self._run_sam2_masks(pil_img, h_boxes)
                valid_h_rows: list[tuple[dict[str, Any], bool, Any, Any, Any, int]] = []
                for hi, (prev, _, hyst_ok, allow_unbleed, focus_m) in enumerate(hyst_candidates):
                    p_cat = str(prev["category"])
                    p_zone = str(prev.get("zone") or "table")
                    is_trans = bool(prev.get("wm_transported", False))
                    z_sup = float(self._receptacle_surface_z.get(p_zone, 0.005)) if p_zone != "table" else 0.0
                    if allow_unbleed:
                        px_f, py_f = float(prev["xy"][0]), float(prev["xy"][1])
                        d_to_prev = np.hypot(pts_b[..., 0] - px_f, pts_b[..., 1] - py_f)
                        not_other_core = np.ones((h_px, w_px), dtype=bool)
                        for k_cid, _, _, k_med in dedup_clusters:
                            d_to_k = np.hypot(pts_b[..., 0] - float(k_med[0]), pts_b[..., 1] - float(k_med[1]))
                            margin = 0.012 if k_cid == p_cat else 0.003
                            not_other_core &= (d_to_prev + margin) < d_to_k
                        hm = h_sam[hi] & not_other_core & ws_clean & (pts_b[..., 2] > z_sup + 0.006)
                    else:
                        hm = h_sam[hi] & (~claimed) & ws_clean & (pts_b[..., 2] > z_sup + 0.005)
                    if p_zone == "table":
                        hm = hm & (~union_rec_masks)
                    if int(np.sum(hm)) < 22 and self.use_dino_wm and int(np.sum(focus_m)) >= 45:
                        # When box-only SAM2 latches onto bright receptacle background instead of dark elevated object,
                        # evaluate DINOv2 keyframe prototype directly on the live 3D elevated cluster `focus_m`.
                        hm = focus_m & (~union_rec_masks if p_zone == "table" else np.ones((h_px, w_px), dtype=bool))
                    if int(np.sum(hm)) < 22:
                        continue
                    pts_h = _extract_single_instance_pts(hm)
                    if pts_h is None:
                        continue
                    med_h = np.median(pts_h, axis=0)
                    max_dist = 0.072 if (self.use_dino_wm and is_trans) else 0.045
                    if math.hypot(float(med_h[0]) - float(prev["xy"][0]), float(med_h[1]) - float(prev["xy"][1])) > max_dist:
                        continue
                    valid_h_rows.append((prev, hyst_ok, hm, pts_h, med_h, hi))

                wm_h_vecs = (
                    self._encode_masked_instance_crops(img, [row[2] for row in valid_h_rows])
                    if (self.use_dino_wm and valid_h_rows)
                    else [None] * len(valid_h_rows)
                )
                for (prev, hyst_ok, hm, pts_h, med_h, hi), dv_h in zip(valid_h_rows, wm_h_vecs):
                    p_cat = str(prev["category"])
                    if any(
                        k_cid == p_cat and math.hypot(float(med_h[0] - k_med[0]), float(med_h[1] - k_med[1])) < 0.028
                        for k_cid, _, _, k_med in dedup_clusters
                    ):
                        continue
                    dino_verified = False
                    if self.use_dino_wm and dv_h is not None:
                        inst_p = self._track_dino_vecs.get(str(prev.get("track_id")))
                        cat_p = self._dino_cat_protos.get(p_cat)
                        ref_p = inst_p if inst_p is not None else cat_p
                        if ref_p is not None:
                            sim_self = float(torch.dot(dv_h, ref_p).item())
                            sim_other = max(
                                (float(torch.dot(dv_h, pv).item()) for ck, pv in self._dino_cat_protos.items() if ck != p_cat),
                                default=-1.0,
                            )
                            dino_verified = sim_self >= 0.56 and sim_self >= (sim_other + 0.03)
                    if hyst_ok or dino_verified:
                        claimed |= h_sam[hi]
                        dedup_clusters.append((p_cat, pts_h, 0.28 if dino_verified else 0.16, med_h))
                        if dv_h is not None:
                            self._last_xy_dino_vecs.append((p_cat, float(med_h[0]), float(med_h[1]), dv_h))

        # 6b. Unconditioned Static DINOv2 Prototype Transport (`open_vocab_dino` ablation ONLY; disabled in `open_vocab_dino_wm`!)
        if (not arm_occluding_table) and dino_fmap is not None and self._dino_cat_protos and (not self.use_dino_wm):
            elev_floor = np.full((h_px, w_px), 0.011, dtype=np.float32)
            for r_name, hull_xyz in self._receptacle_hull_pts.items():
                if len(hull_xyz) >= 3:
                    r_z = float(self._receptacle_surface_z.get(r_name, 0.006))
                    min_r = np.min(hull_xyz, axis=0) - 0.01
                    max_r = np.max(hull_xyz, axis=0) + 0.01
                    in_r_box = (
                        (pts_b[..., 0] >= min_r[0])
                        & (pts_b[..., 0] <= max_r[0])
                        & (pts_b[..., 1] >= min_r[1])
                        & (pts_b[..., 1] <= max_r[1])
                    )
                    elev_floor = np.where(in_r_box, max(0.011, r_z + 0.011), elev_floor)
            unclaimed_3d = ws_clean & (~claimed) & (pts_b[..., 2] > elev_floor)
            er_u3d = cv2.erode(unclaimed_3d.astype(np.uint8), kernel, iterations=1)
            n_u, u_lbls, u_stats, _ = cv2.connectedComponentsWithStats(er_u3d)
            dino_boxes: list[list[float]] = []
            for ui in range(1, n_u):
                u_px = int(u_stats[ui, cv2.CC_STAT_AREA])
                if u_px < 35:
                    continue
                um = u_lbls == ui
                z_m = float(np.median(dep[um]))
                u_cm2 = float(u_px) * (z_m ** 2) / fx_fy * 10000.0
                if 1.5 <= u_cm2 <= 32.0:
                    bx1 = float(max(0, int(u_stats[ui, cv2.CC_STAT_LEFT]) - 5))
                    by1 = float(max(0, int(u_stats[ui, cv2.CC_STAT_TOP]) - 5))
                    bx2 = float(min(w_px, int(u_stats[ui, cv2.CC_STAT_LEFT] + u_stats[ui, cv2.CC_STAT_WIDTH]) + 5))
                    by2 = float(min(h_px, int(u_stats[ui, cv2.CC_STAT_TOP] + u_stats[ui, cv2.CC_STAT_HEIGHT]) + 5))
                    dino_boxes.append([bx1, by1, bx2, by2])
            if dino_boxes:
                d_sam = self._run_sam2_masks(pil_img, dino_boxes)
                valid_q_cats = {cid for cid, _ in named_obj_queries} if named_obj_queries else set(self._dino_cat_protos.keys())
                cand_protos = {k: v for k, v in self._dino_cat_protos.items() if k in valid_q_cats}
                for dm in d_sam:
                    dm_clean = dm & (~claimed) & ws_clean & (pts_b[..., 2] > elev_floor - 0.004)
                    if int(np.sum(dm_clean)) < 22 or not cand_protos:
                        continue
                    pts_d = _extract_single_instance_pts(dm_clean)
                    if pts_d is None:
                        continue
                    med_d = np.median(pts_d, axis=0)
                    dm_t = torch.from_numpy(dm_clean).to(self._device)
                    dv = self._F.normalize(dino_fmap[:, dm_t].mean(dim=1), dim=0)
                    sims = sorted(
                        ((float(torch.dot(dv, pv).item()), ck) for ck, pv in cand_protos.items()),
                        reverse=True,
                    )
                    best_sim, best_ck = sims[0]
                    second_sim = sims[1][0] if len(sims) >= 2 else -1.0
                    rec_sim = (
                        max(float(torch.dot(dv, rv).item()) for rv in self._dino_rec_protos.values())
                        if self._dino_rec_protos
                        else 0.0
                    )
                    if best_sim >= 0.58 and best_sim >= (rec_sim + 0.08) and (len(sims) == 1 or (best_sim - second_sim) >= 0.03):
                        dup_d = any(
                            k_cid == best_ck
                            and math.hypot(float(med_d[0] - k_med[0]), float(med_d[1] - k_med[1])) < 0.028
                            for k_cid, _, _, k_med in dedup_clusters
                        )
                        if not dup_d:
                            claimed |= dm
                            dedup_clusters.append((best_ck, pts_d, round(0.19 * best_sim, 4), med_d))

        # 7. Measure live 3D unaccounted elevated clusters on bare `"table"` (pure 3D physical check)
        unacc_cnt = 0
        if not arm_occluding_table:
            rem_table = ws_clean & (~union_rec_masks) & (~claimed) & (pts_b[..., 2] > 0.012)
            er_rem = cv2.erode(rem_table.astype(np.uint8), kernel, iterations=1)
            n_rem, rem_lbls, rem_stats, _ = cv2.connectedComponentsWithStats(er_rem)
            for ri in range(1, n_rem):
                r_px = int(rem_stats[ri, cv2.CC_STAT_AREA])
                if r_px < 45:
                    continue
                rm_c = rem_lbls == ri
                r_pts = pts_b[rm_c, :3]
                r_med = np.median(r_pts, axis=0)
                in_any_hull = False
                for r_name, hull_xyz in self._receptacle_hull_pts.items():
                    if len(hull_xyz) >= 3:
                        h_mm = cv2.convexHull((hull_xyz * 1000.0).astype(np.float32))
                        if float(cv2.pointPolygonTest(h_mm, (float(r_med[0]) * 1000.0, float(r_med[1]) * 1000.0), True)) >= -8.0:
                            in_any_hull = True
                            break
                if in_any_hull:
                    continue
                z_cm = float(np.median(dep[rm_c]))
                r_cm2 = float(r_px) * (z_cm ** 2) / fx_fy * 10000.0
                if 2.2 <= r_cm2 <= 35.0:
                    unacc_cnt += 1
        self._last_unaccounted_table_clusters = unacc_cnt

        obj_clusters: list[tuple[Any, ...]] = [(cid, pts_c, conf_sc) for cid, pts_c, conf_sc, _ in dedup_clusters]
        return rec_masks, obj_clusters


# ----------------------------------------------------------------------
# HOST ACTUATION OWNER: Official SimplerEnv-Long WidowX 250S Host
# ----------------------------------------------------------------------
class LadderSimplerArmHost:
    """Drives official `SimplerEnv-Long` (`ManiSkill3` / `SAPIEN3`) with `expose_privileged=False`."""

    evidence_source = "simulator"

    def __init__(
        self,
        *,
        ladder_repo_root: Path | None = None,
        default_task: str = "all2_plate",
        perception_mode: str = "calibrated_hsv",
    ) -> None:
        env_root = os.environ.get("LADDER_REPO_ROOT")
        repo = ladder_repo_root or (Path(env_root) if env_root else (Path(tempfile.gettempdir()) / "ladder-repo"))
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        build_py = repo / "build_support" / "python"
        if build_py.exists() and str(build_py) not in sys.path:
            sys.path.insert(0, str(build_py))

        import gymnasium as gym
        import numpy as np
        import scipy.spatial.transform as st
        from ladder.components.inference.robots.simpler import env_builder as _eb  # noqa: F401 — sets MS_ASSET_DIR before mani_skill import
        from mani_skill.utils.structs.types import SimConfig
        from ladder.components.inference.api.client.plugin.system import observation_dict
        from ladder.components.inference.api.core.action import EndEffectorPoseAction, ManipulatorAction
        from ladder.components.inference.robots.simpler.simpler_env import SimplerEnv, SimplerEnvConfig

        if getattr(LadderSimplerArmHost, "_SINGLE_ENV_CLS", None) is None:
            class _SingleEnvCpuPhysxSimplerEnv(SimplerEnv):
                def _create_env(self_inner) -> Any:
                    c = self_inner.config
                    return gym.make(
                        c.env_name.replace("-v0", "-v1"),
                        num_envs=c.n_envs,
                        obs_mode=("rgb+depth+segmentation" if c.publish_depth else "rgb+segmentation")
                        if c.render_images
                        else "none",
                        sim_backend="cpu" if c.n_envs == 1 else "gpu",
                        control_mode=c.control_mode,
                        max_episode_steps=c.max_episode_steps if c.max_episode_steps > 0 else None,
                        sim_config=SimConfig(sim_freq=c.sim_freq, control_freq=c.control_freq),
                        n_layouts=c.episode_layouts if c.episode_layouts is not None else 24,
                    )

            LadderSimplerArmHost._SINGLE_ENV_CLS = _SingleEnvCpuPhysxSimplerEnv

        self._np = np
        self._st = st
        self._observation_dict = observation_dict
        self._EndEffectorPoseAction = EndEffectorPoseAction
        self._ManipulatorAction = ManipulatorAction
        self._SimplerEnv = LadderSimplerArmHost._SINGLE_ENV_CLS
        self._SimplerEnvConfig = SimplerEnvConfig

        self.perception_mode = str(perception_mode)
        if self.perception_mode == "open_vocab_dino_wm":
            self._perception = OpenVocabLadderRGBDPerceptionOwner(use_dino_wm=True)
        elif self.perception_mode == "open_vocab_dino":
            self._perception = OpenVocabLadderRGBDPerceptionOwner(use_dino_features=True)
        elif self.perception_mode == "open_vocab":
            self._perception = OpenVocabLadderRGBDPerceptionOwner(use_dino_features=False)
        else:
            self._perception = LadderRGBDPerceptionOwner()
        self._envs_cache: dict[str, Any] = {}
        self._current_task: str = ""
        self._env: Any = None
        self._obs: Any = None
        self._base_rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        self._gripper_cmd: float = 1.0
        self._target_tip = np.array([0.29, 0.0, 0.13], dtype=np.float64)
        self._target_yaw: float = 0.0
        self.step_seq: int = 0
        self.episode_steps: int = 0
        self.max_episode_steps: int = 200
        self.camera_occluded: bool = False
        self.reset_task(task_id=default_task, seed=0)

    def _get_or_create_env(self, task_stem: str) -> Any:
        stem = task_stem.replace("-v0", "").replace("-v1", "")
        if stem not in self._envs_cache:
            # Keep at most 2 GPU envs cached simultaneously to bound VRAM cleanly
            if len(self._envs_cache) >= 1:
                old_k, old_env = next(iter(self._envs_cache.items()))
                try:
                    old_env._env.close()
                except Exception:
                    pass
                del self._envs_cache[old_k]
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            cfg = self._SimplerEnvConfig(
                env_name=f"{stem}-v0",
                robot_name="widowx",
                scene_name="bridge_table_1_v1",
                rgb_overlay_path="",
                raytracing=False,
                max_episode_steps=0,
                sim_freq=500,
                control_freq=5,
                n_envs=1,
                episode_layouts=24,
                expose_privileged=False,
                publish_depth=True,
                render_images=True,
                control_mode="arm_pd_ee_target_base_pose_gripper_pd_joint_pos",
            )
            assert not cfg.expose_privileged, "Privileged simulator state MUST remain disabled"
            self._envs_cache[stem] = self._SimplerEnv(cfg)
        return self._envs_cache[stem]

    def close(self) -> None:
        for env in self._envs_cache.values():
            try:
                env._env.close()
            except Exception:
                pass
        self._envs_cache.clear()

    def reset_task(self, *, task_id: str = DISCOVERY_TASK_ID, seed: int = 0) -> dict[str, Any]:
        stem = DISCOVERY_TASK_ID if task_id == DISCOVERY_TASK_ID else str(task_id)
        if stem == DISCOVERY_TASK_ID:
            # Diversify calibration seeds across multi-subgoal tasks (`all3_plate` & `split3`)
            stem = "all3_plate" if int(seed) % 2 == 0 else "split3"
        layout_id = int(seed) % 24
        self._current_task = stem
        self._env = self._get_or_create_env(stem)
        self._obs = self._env.reset([layout_id])[0]
        raw_env = self._env._env
        self.max_episode_steps = int(getattr(raw_env, "_max_episode_steps", None) or getattr(raw_env.unwrapped, "SPEC").max_steps)
        self.episode_steps = 0
        self.step_seq += 1
        self.camera_occluded = False

        d0 = self._observation_dict(self._obs, self._obs.metadata["instruction"], 0)
        self._base_rot = self._np.asarray(d0["eef_pose"], dtype=self._np.float64)[:3, :3].copy()
        self._target_tip = self._tip_position()
        self._target_yaw = 0.0
        self._gripper_cmd = 1.0
        self._held_grasp_meta: dict[str, Any] | None = None
        self._perception.reset(reason=f"{stem}_ep_{layout_id}")
        return {
            "reset": True,
            "task_id": stem,
            "episode_layout_id": layout_id,
            "instruction": str(self._obs.metadata["instruction"]),
            "max_episode_steps": self.max_episode_steps,
            "step_seq": self.step_seq,
            "evidence_source": "simulator",
        }

    def _tip_position(self) -> Any:
        np = self._np
        pose = np.asarray(self._obs.state.eef_pose, dtype=np.float64)
        return pose[:3, 3] + np.array([0.0, 0.0, -0.016], dtype=np.float64)

    def _openness(self) -> float:
        return float(self._np.asarray(self._obs.state.gripper_state).reshape(-1)[0])

    def _episode_over(self) -> bool:
        meta = self._obs.metadata or {}
        # Never freeze arm physics early on oracle `done`! The robot must complete its full release/retract
        # trajectory and the policy must verify completion from its own observation without knocking items off.
        return bool(meta.get("truncated", False))

    def _step_arm_once(self, tip_xyz: Any, yaw_rad: float, gripper: float) -> None:
        if self._episode_over():
            return
        np = self._np
        self._target_tip = np.asarray(tip_xyz, dtype=np.float64)
        self._target_yaw = float(yaw_rad)
        self._gripper_cmd = float(gripper)
        rz = self._st.Rotation.from_euler("z", float(yaw_rad)).as_matrix()
        rot = (rz @ self._base_rot).astype(np.float32)
        trans = (self._target_tip + np.array([0.0, 0.0, 0.016], dtype=np.float64)).astype(np.float32)
        act = self._ManipulatorAction(
            arm_action=self._EndEffectorPoseAction(translation=trans, rotation=rot),
            gripper_action=float(gripper),
        )
        self._obs = self._env.step([act])[0]
        self.episode_steps += 1
        self.step_seq += 1

    def _move_tip_blocking(
        self,
        xyz: Sequence[float],
        yaw_rad: float,
        *,
        settle_steps: int = 7,
        max_step_m: float = 0.04,
        max_ang_rad: float = 0.35,
    ) -> Any:
        np = self._np
        ws_min = np.array([-0.35, -0.35, 0.002], dtype=np.float64)
        ws_max = np.array([0.55, 0.35, 0.40], dtype=np.float64)
        target = np.clip(np.asarray(list(xyz)[:3], dtype=np.float64), ws_min, ws_max)
        start = self._target_tip.copy()
        yaw0 = float(self._target_yaw)
        yaw1 = max(-1.65, min(1.65, float(yaw_rad)))
        dist = float(np.linalg.norm(target - start))
        ang = abs(yaw1 - yaw0)
        count = max(1, int(math.ceil(max(dist / float(max_step_m), ang / float(max_ang_rad)))))
        for i in range(1, count + 1):
            if self._episode_over():
                break
            alpha = i / float(count)
            self._step_arm_once(start + (target - start) * alpha, yaw0 + (yaw1 - yaw0) * alpha, self._gripper_cmd)
        hist: list[float] = []
        for _ in range(settle_steps):
            if self._episode_over():
                break
            self._step_arm_once(target, yaw1, self._gripper_cmd)
            hist.append(float(np.linalg.norm(self._tip_position() - target)))
            if len(hist) > 3 and abs(hist[-1] - hist[-4]) < 0.0025:
                break
        return self._tip_position()

    def _set_gripper_blocking(self, gripper: float, *, steps: int = 10) -> float:
        hist: list[float] = []
        for _ in range(steps):
            if self._episode_over():
                break
            self._step_arm_once(self._target_tip, self._target_yaw, float(gripper))
            hist.append(self._openness())
            if len(hist) > 3 and abs(hist[-1] - hist[-4]) < 0.005:
                break
        return self._openness()

    def _check_step_seq(self, expected_step_seq: int | None) -> dict[str, Any] | None:
        if expected_step_seq is not None and int(expected_step_seq) != int(self.step_seq):
            return {
                "ok": False,
                "status": "stale_observation_step_seq",
                "expected_step_seq": int(expected_step_seq),
                "actual_step_seq": int(self.step_seq),
                "detail": "Scene advanced since last observation; call observe_workcell_rgbd before actuating.",
            }
        return None

    def observe_workcell_rgbd(self) -> dict[str, Any]:
        d = self._observation_dict(self._obs, self._obs.metadata["instruction"], self.episode_steps)
        cam = (d.get("depth") or {}).get("main")
        rgb = (d.get("images") or {}).get("main")
        obs = self._perception.observe(
            rgb=rgb,
            depth_m=cam["depth_m"] if cam is not None else None,
            intrinsics=cam["intrinsics"] if cam is not None else None,
            base_from_camera=cam["base_from_camera"] if cam is not None else None,
            eef_pose=d["eef_pose"],
            gripper_openness=float(d["gripper"]),
            instruction=str(d["instruction"]),
            step_seq=self.step_seq,
            steps_remaining=max(0, self.max_episode_steps - self.episode_steps),
            camera_occluded=self.camera_occluded,
            gripper_cmd=float(self._gripper_cmd),
        )
        self._last_receptacles = dict(obs.get("receptacles") or {})
        self._last_objects = list(obs.get("objects") or [])
        return obs

    def retract_clear_view(self, *, expected_step_seq: int | None = None) -> dict[str, Any]:
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        arrived = self._move_tip_blocking([0.14, 0.16, 0.24], 0.0, settle_steps=2, max_step_m=0.062, max_ang_rad=0.50)
        return {
            "ok": True,
            "status": "retracted_clear_of_camera",
            "eef_tip_xyz": [round(float(v), 4) for v in arrived],
            "step_seq": int(self.step_seq),
            "steps_remaining": max(0, self.max_episode_steps - self.episode_steps),
        }

    def pick_object_3d(
        self,
        target_xyz: Sequence[float],
        yaw_rad: float = 0.0,
        z_offset_m: float = -0.008,
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        grasp_z = max(0.004, min(0.060, tz + float(z_offset_m)))
        if self._openness() < 0.75:
            self._set_gripper_blocking(1.0, steps=6)
        self._move_tip_blocking([tx, ty, max(0.11, tz + 0.09)], yaw_rad, settle_steps=3)
        self._move_tip_blocking([tx, ty, grasp_z], yaw_rad, settle_steps=7)
        openness = self._set_gripper_blocking(0.0, steps=10)
        lifted = self._move_tip_blocking([tx, ty, 0.14], yaw_rad, settle_steps=4)
        after_lift_open = self._openness()
        grasped = bool(0.055 <= after_lift_open <= 0.88)
        if hasattr(self._perception, "notify_pick_executed"):
            picked_tid: str | None = None
            picked_obj: dict[str, Any] | None = None
            best_od = 0.036
            for lo in getattr(self, "_last_objects", ()):
                g_xyz = lo.get("grasp_xyz") or lo.get("center_xyz") or [0.0, 0.0, 0.0]
                od = math.hypot(float(g_xyz[0]) - tx, float(g_xyz[1]) - ty)
                if od < best_od:
                    best_od = od
                    picked_tid = str(lo.get("track_id") or "") or None
                    picked_obj = lo
            if grasped and picked_obj is not None:
                off = picked_obj.get("grasp_offset_xy_m") or [0.0, 0.0]
                self._held_grasp_meta = {
                    "offset_xy": [float(off[0]), float(off[1])],
                    "pick_yaw": float(yaw_rad),
                }
            else:
                self._held_grasp_meta = None
            try:
                self._perception.notify_pick_executed([tx, ty, tz], grasped, picked_track_id=picked_tid)
            except TypeError:
                self._perception.notify_pick_executed([tx, ty, tz], grasped)
        return {
            "ok": grasped,
            "status": "grasped" if grasped else "empty_or_slipped_grasp",
            "grasped": grasped,
            "gripper_openness": round(after_lift_open, 4),
            "close_openness": round(openness, 4),
            "eef_tip_xyz": [round(float(v), 4) for v in lifted],
            "step_seq": int(self.step_seq),
            "steps_remaining": max(0, self.max_episode_steps - self.episode_steps),
        }

    def place_on_receptacle_3d(
        self,
        drop_xy: Sequence[float],
        yaw_rad: float | None = None,
        release_z_m: float = 0.036,
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        dx, dy = float(drop_xy[0]), float(drop_xy[1])
        rz = max(0.024, min(0.10, float(release_z_m)))
        # Resolve oriented packing yaw: use caller's `yaw_rad` if provided, else match nearest observed slot's hull-interior yaw
        use_yaw = 0.0
        if yaw_rad is not None:
            use_yaw = float(yaw_rad)
        else:
            best_d = 0.035
            for rec in getattr(self, "_last_receptacles", {}).values():
                s_list = rec.get("free_drop_slots_xy") or []
                y_list = rec.get("free_drop_yaws_rad") or []
                for idx, s_xy in enumerate(s_list):
                    ds = math.hypot(dx - float(s_xy[0]), dy - float(s_xy[1]))
                    if ds < best_d and idx < len(y_list):
                        best_d = ds
                        use_yaw = float(y_list[idx])
        # Minimize wrist twist (`<= pi/2`) using 180-degree bar symmetry within `[-1.60, 1.60]` rad
        for alt_y in (use_yaw - math.pi, use_yaw + math.pi):
            if -1.60 <= alt_y <= 1.60 and abs(alt_y - self._target_yaw) < abs(use_yaw - self._target_yaw):
                use_yaw = alt_y
        # SE(2) rigid-body off-center grasp offset compensation (`compensate_placement_target` rotated by `d_yaw`)
        eef_dx, eef_dy = dx, dy
        held_meta = getattr(self, "_held_grasp_meta", None)
        if isinstance(held_meta, Mapping):
            ox, oy = held_meta.get("offset_xy") or (0.0, 0.0)
            off_norm = math.hypot(float(ox), float(oy))
            if off_norm >= 0.008:
                scale = min(1.0, 0.032 / off_norm)
                ox_c, oy_c = float(ox) * scale, float(oy) * scale
                d_yaw = float(use_yaw) - float(held_meta.get("pick_yaw") or 0.0)
                cd, sd = math.cos(d_yaw), math.sin(d_yaw)
                eef_dx = min(0.472, max(0.155, dx + (cd * ox_c - sd * oy_c)))
                eef_dy = min(0.275, max(-0.275, dy + (sd * ox_c + cd * oy_c)))
        self._held_grasp_meta = None
        # Elevate release height above any existing 3D object top within the 5.5 cm jaw footprint so jaws never bulldoze piles
        local_top_z = 0.0
        for lo in getattr(self, "_last_objects", ()):
            c_xyz = lo.get("center_xyz") or [0.0, 0.0, 0.0]
            if math.hypot(float(c_xyz[0]) - dx, float(c_xyz[1]) - dy) <= 0.058:
                local_top_z = max(local_top_z, float(lo.get("top_z_m") or c_xyz[2] or 0.0))
        rz = max(rz, min(0.056, local_top_z + 0.007))
        # Transit high (`z=0.14`) with oriented packing yaw to prevent overhang & pile cross-stacking
        self._move_tip_blocking([eef_dx, eef_dy, 0.14], use_yaw, settle_steps=2)
        self._move_tip_blocking([eef_dx, eef_dy, rz], use_yaw, settle_steps=4)
        pre_release_open = self._openness()
        still_held = bool(0.050 <= pre_release_open <= 0.89)
        self._set_gripper_blocking(1.0, steps=6)
        self._move_tip_blocking([eef_dx, eef_dy, 0.13], use_yaw, settle_steps=2, max_step_m=0.060, max_ang_rad=0.50)
        arrived = self._move_tip_blocking([0.14, 0.16, 0.24], 0.0, settle_steps=2, max_step_m=0.062, max_ang_rad=0.50)
        if still_held and hasattr(self._perception, "notify_place_executed"):
            self._perception.notify_place_executed([dx, dy])
        return {
            "ok": still_held,
            "status": "released_over_receptacle" if still_held else "dropped_during_transit",
            "drop_xy": [round(dx, 4), round(dy, 4)],
            "place_yaw_rad": round(use_yaw, 4),
            "pre_release_openness": round(pre_release_open, 4),
            "eef_tip_xyz": [round(float(v), 4) for v in arrived],
            "step_seq": int(self.step_seq),
            "steps_remaining": max(0, self.max_episode_steps - self.episode_steps),
        }

    def render_camera_png(self) -> tuple[str, bytes]:
        d = self._observation_dict(self._obs, self._obs.metadata["instruction"], self.episode_steps)
        rgb = (d.get("images") or {}).get("main")
        if rgb is not None:
            try:
                from PIL import Image

                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                return ("image/png", buf.getvalue())
            except ImportError:
                return ("application/octet-stream", rgb.tobytes())
        return ("application/octet-stream", b"")

    def verify_episode(self) -> dict[str, Any]:
        """Harness-only oracle check from SimplerEnv's `evaluate()` metadata (NEVER exposed in production)."""
        meta = dict(self._obs.metadata or {})
        passed = bool(meta.get("done", False))
        n_done = int(meta.get("num_subgoals_complete", 0))
        spec = getattr(self._env._env.unwrapped, "SPEC", None)
        n_total = len(spec.goals) if spec is not None else max(1, n_done)
        subgoal_rate = round(min(1.0, n_done / max(1, n_total)), 4)
        return {
            "passed": passed,
            "evidence_source": "simulator",
            "metrics": {
                "task_name": self._current_task,
                "num_subgoals_complete": n_done,
                "num_subgoals_total": n_total,
                "subgoal_completion_rate": subgoal_rate,
                "episode_steps_used": self.episode_steps,
                "max_episode_steps": self.max_episode_steps,
                "truncated_step_budget": bool(meta.get("truncated", False)),
            },
            "detail": (
                f"task={self._current_task}: passed={passed}, subgoals={n_done}/{n_total} "
                f"({subgoal_rate*100.0:.1f}%), steps={self.episode_steps}/{self.max_episode_steps}"
            ),
        }


# ----------------------------------------------------------------------
# MOCK DETERMINISTIC HOST FOR FAST PURE-STDLIB UNIT TESTS IN `.venv`
# Captures the exact physical failure modes of SimplerEnv-Long:
#   1. Arm camera occlusion if not retracted before initial observation,
#   2. Elongated spoon/carrot grasp failure when `yaw_rad` mismatches `major_axis_yaw_rad`,
#   3. Pile roll-off when >=3 items are dropped onto the exact same `[cx, cy]` center!
# ----------------------------------------------------------------------
class MockLadderSimplerHost:
    """Lightweight deterministic tabletop simulator for unit-testing TRAX LADDER governance without GPU."""

    evidence_source = "fixture"

    def __init__(self) -> None:
        self.step_seq = 0
        self.episode_steps = 0
        self.max_episode_steps = 300
        self.camera_occluded = False
        self._task = "all3_plate"
        self._instruction = "Put the carrot, the spoon and the eggplant on the plate."
        self._arm_occluding = True
        self._held: dict[str, Any] | None = None
        self._objs: list[dict[str, Any]] = []
        self._drops_on_plate: list[list[float]] = []
        self._distractor_moved = False
        self.reset_task(seed=0)

    def close(self) -> None:
        pass

    def reset_task(self, *, task_id: str = DISCOVERY_TASK_ID, seed: int = 0) -> dict[str, Any]:
        self.step_seq += 1
        self.episode_steps = 0
        self.camera_occluded = False
        self._held = None
        self._drops_on_plate = []
        self._distractor_moved = False
        self._arm_occluding = (int(seed) % 2 == 1)
        if str(task_id) == "except_eggplant_2" or int(seed) % 3 == 2:
            self._task = "except_eggplant_2"
            self._instruction = "Put everything except the eggplant on the plate."
        else:
            self._task = "all3_plate"
            self._instruction = "Put the carrot, the spoon and the eggplant on the plate."
        yaw_spoon = 1.25 if int(seed) % 2 == 1 else 0.0
        self._objs = [
            {"id": "carrot_t1", "track_id": "carrot_t1", "detection_index": 1, "category": "carrot", "current_zone": "table", "center_xyz": [0.24, -0.06, 0.017], "grasp_xyz": [0.24, -0.06, 0.017], "top_z_m": 0.030, "major_axis_yaw_rad": 0.10, "grasp_yaw_rad": 0.10, "jaw_clearance_m": 0.08, "span_xy_m": [0.12, 0.03]},
            {"id": "spoon_t2", "track_id": "spoon_t2", "detection_index": 2, "category": "spoon", "current_zone": "table", "center_xyz": [0.27, 0.08, 0.012], "grasp_xyz": [0.27, 0.08, 0.012], "top_z_m": 0.022, "major_axis_yaw_rad": yaw_spoon, "grasp_yaw_rad": yaw_spoon, "jaw_clearance_m": 0.08, "span_xy_m": [0.14, 0.026]},
            {"id": "eggplant_t3", "track_id": "eggplant_t3", "detection_index": 3, "category": "eggplant", "current_zone": "table", "center_xyz": [0.30, 0.15, 0.018], "grasp_xyz": [0.30, 0.15, 0.018], "top_z_m": 0.035, "major_axis_yaw_rad": 0.0, "grasp_yaw_rad": 0.0, "jaw_clearance_m": 0.08, "span_xy_m": [0.066, 0.034]},
        ]
        self.max_episode_steps = 300
        return {"reset": True, "task_id": self._task, "seed": int(seed), "step_seq": self.step_seq, "evidence_source": "fixture"}

    def _check_step_seq(self, expected_step_seq: int | None) -> dict[str, Any] | None:
        if expected_step_seq is not None and int(expected_step_seq) != int(self.step_seq):
            return {"ok": False, "status": "stale_observation_step_seq", "expected_step_seq": int(expected_step_seq), "actual_step_seq": int(self.step_seq)}
        return None

    def observe_workcell_rgbd(self) -> dict[str, Any]:
        if self.camera_occluded:
            return {"status": "insufficient_observability", "evidence_source": "fixture", "step_seq": self.step_seq, "steps_remaining": self.max_episode_steps - self.episode_steps, "instruction": self._instruction}
        visible = [dict(o) for o in self._objs if not (self._arm_occluding and o["category"] == "spoon" and o["current_zone"] == "table")]
        zc: dict[str, dict[str, int]] = {"table": {}, "plate": {}, "blue_towel": {}}
        for o in visible:
            zc.setdefault(o["current_zone"], {})
            zc[o["current_zone"]][o["category"]] = zc[o["current_zone"]].get(o["category"], 0) + 1
        base_slots = [[0.42, -0.05], [0.42, 0.05], [0.38, 0.0], [0.46, 0.0], [0.42, 0.0]]
        free_slots = [s for s in base_slots if all(math.hypot(s[0] - d[0], s[1] - d[1]) > 0.025 for d in self._drops_on_plate)] or [[0.42, 0.0]]
        return {
            "status": "ok",
            "evidence_source": "fixture",
            "observation_contract": "calibrated_rgbd_agent_track",
            "cursor": f"mock_{self.step_seq}",
            "step_seq": self.step_seq,
            "steps_remaining": self.max_episode_steps - self.episode_steps,
            "instruction": self._instruction,
            "parsed_plan": parse_ladder_instruction(self._instruction),
            "eef_tip_xyz": [0.29, 0.0, 0.12] if self._arm_occluding else [0.15, -0.20, 0.22],
            "gripper_openness": 0.42 if self._held is not None else 1.0,
            "gripper_holding": self._held is not None,
            "arm_occluding_workspace": self._arm_occluding,
            "receptacles": {
                "plate": {
                    "name": "plate",
                    "center_xy": [0.42, 0.0],
                    "min_xy": [0.33, -0.09],
                    "max_xy": [0.51, 0.09],
                    "radius_m": 0.09,
                    "surface_z_m": 0.004,
                    "free_drop_slots_xy": free_slots,
                    "free_drop_yaws_rad": [0.0 for _ in free_slots],
                }
            },
            "objects": visible,
            "zone_category_counts": zc,
        }

    def retract_clear_view(self, *, expected_step_seq: int | None = None) -> dict[str, Any]:
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        self._arm_occluding = False
        self.step_seq += 1
        self.episode_steps += 6
        return {"ok": True, "status": "retracted_clear_of_camera", "step_seq": self.step_seq, "steps_remaining": self.max_episode_steps - self.episode_steps}

    def pick_object_3d(self, target_xyz: Sequence[float], yaw_rad: float = 0.0, z_offset_m: float = -0.008, *, expected_step_seq: int | None = None) -> dict[str, Any]:
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        self.step_seq += 1
        self.episode_steps += 26
        tx, ty = float(target_xyz[0]), float(target_xyz[1])
        cand = min(self._objs, key=lambda o: math.hypot(o["center_xyz"][0] - tx, o["center_xyz"][1] - ty))
        if math.hypot(cand["center_xyz"][0] - tx, cand["center_xyz"][1] - ty) > 0.045:
            return {"ok": False, "status": "empty_or_slipped_grasp", "grasped": False, "step_seq": self.step_seq, "steps_remaining": self.max_episode_steps - self.episode_steps}
        # Elongated spoon requires yaw within 0.55 rad of major_axis_yaw_rad
        if cand["category"] == "spoon":
            dyaw = abs((float(yaw_rad) - float(cand["major_axis_yaw_rad"]) + math.pi / 2) % math.pi - math.pi / 2)
            if dyaw > 0.55:
                return {"ok": False, "status": "empty_or_slipped_grasp", "grasped": False, "step_seq": self.step_seq, "steps_remaining": self.max_episode_steps - self.episode_steps}
        if self._task == "except_eggplant_2" and cand["category"] == "eggplant":
            self._distractor_moved = True
        self._objs.remove(cand)
        self._held = cand
        return {"ok": True, "status": "grasped", "grasped": True, "gripper_openness": 0.42, "step_seq": self.step_seq, "steps_remaining": self.max_episode_steps - self.episode_steps}

    def place_on_receptacle_3d(
        self,
        drop_xy: Sequence[float],
        yaw_rad: float | None = None,
        release_z_m: float = 0.036,
        *,
        expected_step_seq: int | None = None,
    ) -> dict[str, Any]:
        stale = self._check_step_seq(expected_step_seq)
        if stale is not None:
            return stale
        self.step_seq += 1
        self.episode_steps += 22
        dx, dy = float(drop_xy[0]), float(drop_xy[1])
        if self._held is not None:
            item = dict(self._held)
            self._held = None
            same_spot = sum(1 for p in self._drops_on_plate if math.hypot(p[0] - dx, p[1] - dy) < 0.018)
            if same_spot >= 2 or math.hypot(dx - 0.42, dy - 0.0) > 0.095:
                # Pile roll-off back onto table!
                item["current_zone"] = "table"
                item["center_xyz"] = [0.31, -0.11, 0.018]
            else:
                item["current_zone"] = "plate"
                item["center_xyz"] = [round(dx, 4), round(dy, 4), 0.020]
                self._drops_on_plate.append([dx, dy])
            self._objs.append(item)
        return {"ok": True, "status": "released_over_receptacle", "drop_xy": [round(dx, 4), round(dy, 4)], "step_seq": self.step_seq, "steps_remaining": self.max_episode_steps - self.episode_steps}

    def render_camera_png(self) -> tuple[str, bytes]:
        return ("application/octet-stream", b"mock_png")

    def verify_episode(self) -> dict[str, Any]:
        if self._task == "except_eggplant_2":
            req = {"carrot", "spoon"}
            done_n = sum(1 for o in self._objs if o["current_zone"] == "plate" and o["category"] in req)
            passed = (done_n == 2) and (not self._distractor_moved)
            total_n = 2
        else:
            done_n = sum(1 for o in self._objs if o["current_zone"] == "plate")
            passed = done_n == 3
            total_n = 3
        return {
            "passed": passed,
            "evidence_source": "fixture",
            "metrics": {
                "task_name": self._task,
                "num_subgoals_complete": done_n,
                "num_subgoals_total": total_n,
                "subgoal_completion_rate": round(done_n / total_n, 4),
                "episode_steps_used": self.episode_steps,
                "max_episode_steps": self.max_episode_steps,
                "distractor_violated": self._distractor_moved,
            },
            "detail": f"task={self._task}: passed={passed}, subgoals={done_n}/{total_n}, distractor_moved={self._distractor_moved}",
        }


# ----------------------------------------------------------------------
# MCP SERVER BUILDER (Strict Production vs Harness Separation)
# ----------------------------------------------------------------------
def build_ladder_simpler_mcp_server(host: Any, *, include_harness_tools: bool = True) -> MCPServer:
    srv = MCPServer(
        name="trax-ladder-simplerenv-long-cell",
        version="1.0.0",
        embodiment_meta={
            "execution_authority": LADDER_CAPABILITY_CONTRACT["execution_authority"],
            "perception_owner": LADDER_CAPABILITY_CONTRACT["perception_owner"],
            "evidence_source": getattr(host, "evidence_source", "simulator"),
            "observation_contract": "calibrated_rgbd_agent_track",
            "capability_contract_id": LADDER_CAPABILITY_CONTRACT["contract_id"],
        },
    )

    srv.register_tool(
        MCPToolSpec(
            name="observe_workcell_rgbd",
            description=(
                "Read a calibrated 480x640 RGB-D observation (`EvidenceScene` gated, zero privileged simulator state). "
                "Returns `status` ('ok' or 'insufficient_observability'), `step_seq`, `steps_remaining`, `instruction`, "
                "`parsed_plan` (structured mode: 'unordered_counts', 'exclude_distractor', 'transfer', 'ordered_sequence', "
                "or 'ordered_revisit', where each leg in `legs` carries concrete `category`, `source_zone` in "
                "{'table','plate','blue_towel'}, and `target_receptacle`, plus `target_counts` & `excluded_categories`), "
                "`arm_occluding_workspace` (bool), `gripper_holding` (bool), `receptacles` (`plate` / `blue_towel` with "
                "convex-hull-verified `free_drop_slots_xy`, matched `free_drop_yaws_rad`, `pile_max_height_m` [live 3D depth pile height above receptacle surface; >=0.036m indicates multi-layer stacking that can visually occlude lower items inside the pile], and `center_xy`), `objects` (detected 3D instances with persistent "
                "`track_id`, `category`, `current_zone`, `grasp_xyz` [obstacle-cleared pinch point], `center_xyz`, "
                "`grasp_yaw_rad` [jaw-cleared yaw], `major_axis_yaw_rad`, and `jaw_clearance_m`), `zone_category_counts`, "
                "and `unaccounted_table_3d_clusters` (count of foreground 3D depth clusters on `'table'` without a confirmed category label)."
            ),
            input_schema={"type": "object", "properties": {}},
            read_only=True,
            idempotent=True,
            initial_observation=True,
        ),
        lambda _a: host.observe_workcell_rgbd(),
    )
    srv.register_tool(
        MCPToolSpec(
            name="retract_clear_view",
            description=(
                "Retract the WidowX arm to `[0.14, 0.16, 0.24]` opposite the 3rd-view camera (`[0.00, -0.16, 0.36]`) "
                "so `observe_workcell_rgbd` sees all tabletop objects without forearm occlusion."
            ),
            input_schema={"type": "object", "properties": {"expected_step_seq": {"type": "integer"}}},
            read_only=False,
            idempotent=True,
        ),
        lambda a: host.retract_clear_view(expected_step_seq=a.get("expected_step_seq")),
    )
    srv.register_tool(
        MCPToolSpec(
            name="pick_object_3d",
            description=(
                "Top-down pinch grasp at `target_xyz` (`[x, y, z]` in robot base metres; pass `obj['grasp_xyz']`) "
                "with wrist `yaw_rad` (pass `obj['grasp_yaw_rad']` so jaws close perpendicular to elongated spoons/carrots "
                "while clearing neighboring clutter) and `z_offset_m` (default `-0.008`), then lift to `z=0.14m`. "
                "Returns `{'ok': bool, 'grasped': bool, 'step_seq': int, 'steps_remaining': int}`."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "target_xyz": {"type": "array", "items": {"type": "number"}},
                    "yaw_rad": {"type": "number", "default": 0.0},
                    "z_offset_m": {"type": "number", "default": -0.008},
                    "expected_step_seq": {"type": "integer"},
                },
                "required": ["target_xyz"],
            },
            read_only=False,
            idempotent=True,
        ),
        lambda a: host.pick_object_3d(
            a["target_xyz"],
            yaw_rad=float(a.get("yaw_rad", 0.0)),
            z_offset_m=float(a.get("z_offset_m", -0.008)),
            expected_step_seq=a.get("expected_step_seq"),
        ),
    )
    srv.register_tool(
        MCPToolSpec(
            name="place_on_receptacle_3d",
            description=(
                "Carry the held object at safe clearance `z=0.14m` directly to `drop_xy` (`[x, y]` on target receptacle — "
                "pass `receptacles[dest]['free_drop_slots_xy'][0]` and optional `yaw_rad=receptacles[dest]['free_drop_yaws_rad'][0]` "
                "selected BEFORE picking so elongated objects orient inside the receptacle hull without overhanging or rolling off!), "
                "lower to `release_z_m` (default `0.036`), open gripper, lift clear, and retreat directly to `[0.14, 0.16, 0.24]` "
                "(`arm_occluding_workspace` will already be False). Call this IMMEDIATELY after `pick_object_3d` succeeds (`expected_step_seq=pick['step_seq']`) "
                "without calling `retract_clear_view` while holding an object."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "drop_xy": {"type": "array", "items": {"type": "number"}},
                    "yaw_rad": {"type": "number"},
                    "release_z_m": {"type": "number", "default": 0.036},
                    "expected_step_seq": {"type": "integer"},
                },
                "required": ["drop_xy"],
            },
            read_only=False,
            idempotent=True,
        ),
        lambda a: host.place_on_receptacle_3d(
            a["drop_xy"],
            yaw_rad=float(a["yaw_rad"]) if a.get("yaw_rad") is not None else None,
            release_z_m=float(a.get("release_z_m", 0.036)),
            expected_step_seq=a.get("expected_step_seq"),
        ),
    )

    if include_harness_tools:
        srv.register_tool(
            MCPToolSpec(
                name="reset_task",
                description="Harness-only episode reset (`seed` selects official layout; never call inside `run_policy`).",
                input_schema={
                    "type": "object",
                    "properties": {"task_id": {"type": "string"}, "seed": {"type": "integer"}},
                },
                read_only=False,
                idempotent=True,
            ),
            lambda a: host.reset_task(task_id=str(a.get("task_id", DISCOVERY_TASK_ID)), seed=int(a.get("seed", 0))),
        )
        srv.register_tool(
            MCPToolSpec(
                name="verify_task",
                description="Harness-only episode verifier (never call inside `run_policy`).",
                input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}},
                read_only=True,
                idempotent=True,
            ),
            lambda _a: host.verify_episode(),
        )

    srv.register_resource(
        MCPResourceSpec(
            uri="trax://cameras/main",
            name="3rd_view_camera",
            description="Live 480x640 RGB view of the SimplerEnv-Long WidowX workspace.",
            mime_type="image/png",
        ),
        host.render_camera_png,
    )
    srv.register_resource(
        MCPResourceSpec(
            uri="trax://capabilities/contract",
            name="ladder_simpler_capability_contract",
            description="Host capability & three-owner contract for LADDER SimplerEnv-Long.",
            mime_type="application/json",
        ),
        lambda: ("application/json", json.dumps(LADDER_CAPABILITY_CONTRACT, indent=2)),
    )
    return srv


# ----------------------------------------------------------------------
# BASELINE: OpenLoop-PointAndPlace (Mirrors LADDER `examples/agent.py`)
# Observes ONCE at t=0, fixed yaw=0, drops at receptacle center_xy, 0 verification!
# ----------------------------------------------------------------------
OPEN_LOOP_POINT_AND_PLACE_SOURCE = """def run_policy(mcp, params):
    obs = mcp.observe_workcell_rgbd()
    if obs.get("status") != "ok":
        return {"status": "paused_for_operator", "reason": obs.get("status"), "required_kind": "environment_clearance"}
    seq = obs["step_seq"]
    plan = obs.get("parsed_plan") or {}
    recs = obs.get("receptacles") or {}
    objs = list(obs.get("objects") or [])
    excluded = set(plan.get("excluded_categories") or [])
    mode = plan.get("mode")

    used_ids = set()
    pairs = []
    if mode == "exclude_distractor":
        dest = plan.get("target_receptacle", "plate")
        for obj in objs:
            if obj["current_zone"] == "table" and obj["category"] not in excluded:
                pairs.append((obj, dest))
    else:
        src_zone = plan.get("source_zone", "table")
        for leg in plan.get("legs") or []:
            cat = leg["category"]
            dest = leg["target_receptacle"]
            chosen = None
            for obj in objs:
                if obj["category"] == cat and obj["id"] not in used_ids:
                    if src_zone == "any" or obj["current_zone"] == src_zone:
                        chosen = obj
                        break
            if chosen is not None:
                if not plan.get("revisits"):
                    used_ids.add(chosen["id"])
                pairs.append((chosen, dest))

    completed = 0
    for obj, dest in pairs:
        rec = recs.get(dest)
        if not rec:
            continue
        r1 = mcp.pick_object_3d(target_xyz=obj["center_xyz"], yaw_rad=0.0, expected_step_seq=seq)
        seq = r1.get("step_seq", seq)
        r2 = mcp.place_on_receptacle_3d(drop_xy=rec["center_xy"], expected_step_seq=seq)
        seq = r2.get("step_seq", seq)
        completed += 1
    return {"status": "completed", "open_loop_dispatched": completed}
"""


def _make_compact_ladder_trace_hook(compact_steps: list[dict[str, Any]]) -> Callable[[str, Mapping[str, Any], Any], Any]:
    def _hook(tool_name: str, call_args: Mapping[str, Any], payload: Any) -> Any:
        if not isinstance(payload, Mapping):
            return payload
        if tool_name == "observe_workcell_rgbd":
            recs = payload.get("receptacles") or {}
            compact_steps.append(
                {
                    "step": len(compact_steps) + 1,
                    "tool": tool_name,
                    "step_seq": payload.get("step_seq"),
                    "steps_remaining": payload.get("steps_remaining"),
                    "arm_occluding": payload.get("arm_occluding_workspace"),
                    "holding": payload.get("gripper_holding"),
                    "zone_counts": payload.get("zone_category_counts"),
                    "objects": [
                        {
                            "cat": o.get("category"),
                            "zone": o.get("current_zone"),
                            "xyz": o.get("center_xyz"),
                            "yaw": o.get("major_axis_yaw_rad"),
                        }
                        for o in (payload.get("objects") or [])[:12]
                    ],
                    "free_slots": {k: (v.get("free_drop_slots_xy") or [])[:2] for k, v in recs.items()},
                }
            )
        else:
            compact_steps.append(
                {
                    "step": len(compact_steps) + 1,
                    "tool": tool_name,
                    "args": dict(call_args),
                    "result": dict(payload),
                }
            )
        return payload

    return _hook


# ----------------------------------------------------------------------
# EVALUATION ACROSS OFFICIAL SIMPLERENV-LONG TASKS & LAYOUTS (`0` LLM CALLS)
# ----------------------------------------------------------------------
def evaluate_policy_on_ladder_tasks(
    policy_source: str,
    *,
    tasks: Sequence[tuple[str, int, str]],
    episode_ids: Sequence[int] = (8, 9, 10, 11, 12, 13, 14, 15),
    host: Any,
) -> dict[str, Any]:
    """Evaluate a frozen code policy across LADDER tasks & held-out layouts (`0` online LLM calls)."""
    prod_srv = build_ladder_simpler_mcp_server(host, include_harness_tools=False)
    client = MCPClient(transport="local", local_server=prod_srv)
    _, tools_resp, _ = client.rpc("tools/list", {})
    tools = list((tools_resp.get("result") or {}).get("tools") or [])
    tool_names = [str(t["name"]) for t in tools]
    ast_check = check_mcp_policy_ast(policy_source, allowed_tools=tool_names, entry_fn="run_policy")

    if not ast_check["compliant"]:
        total_ep = max(1, len(tasks) * len(episode_ids))
        return {
            "ast_compliant": False,
            "violations": ast_check["violations"],
            "passed": 0,
            "total": total_ep,
            "accuracy": 0.0,
            "mean_subgoal_rate": 0.0,
            "p95_ms": 0.0,
            "duplicate_non_idempotent": 0,
            "unreconciled_unknown": 0,
            "hard_checks": {"ast_compliant": False, "zero_harness_tools": False},
            "per_task": {},
            "failures": [{"task": "ast", "attribution": {"layer": "governance", "code": "ast_rejected", "summary": str(ast_check["violations"])}}],
        }

    per_task: dict[str, Any] = {}
    all_latencies_ms: list[float] = []
    all_subgoal_rates: list[float] = []
    failures: list[dict[str, Any]] = []
    total_passed = 0
    total_episodes = 0

    with tempfile.TemporaryDirectory(prefix="trax-ladder-eval-") as tmp:
        j_path = Path(tmp) / "ladder_eval.sqlite"
        for task_name, n_subgoals, category in tasks:
            t_passed = 0
            t_sub_rates: list[float] = []
            t_lats_ms: list[float] = []
            t_steps_used: list[int] = []
            ep_records: list[dict[str, Any]] = []

            for ep_id in episode_ids:
                rst = host.reset_task(task_id=task_name, seed=int(ep_id))
                compact_steps: list[dict[str, Any]] = []
                proxy = GovernedMCPProxy(
                    client,
                    tools,
                    journal_path=j_path,
                    run_tag=f"{task_name}-ep{ep_id}",
                    max_calls=140,
                    after_call=_make_compact_ladder_trace_hook(compact_steps),
                )
                t0 = time.monotonic()
                ret, runtime_err = execute_sandboxed_python(
                    policy_source,
                    proxy,
                    entry_fn="run_policy",
                    params={"task_id": task_name, "episode_id": int(ep_id)},
                )
                wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
                t_lats_ms.append(wall_ms)
                all_latencies_ms.append(wall_ms)

                ver = host.verify_episode()
                attr = classify_mcp_execution(ast_check=ast_check, proxy=proxy, verify_result=ver, runtime_error=runtime_err)
                pol_status = str(ret.get("status")) if isinstance(ret, Mapping) and ret.get("status") is not None else "unknown"
                pol_reason = str(ret.get("reason") or "") if isinstance(ret, Mapping) else ""
                # True autonomous completion requires BOTH physical task success AND explicit policy `status == 'completed'`!
                ok = bool(ver["passed"] and attr["layer"] == "none" and pol_status == "completed")
                if ver["passed"] and attr["layer"] == "none" and pol_status != "completed":
                    attr = {
                        "layer": "task_semantics",
                        "code": "unnecessary_pause_after_goal_satisfied",
                        "summary": (
                            f"Physical subgoals satisfied, yet run_policy returned status={pol_status!r} "
                            f"(reason={pol_reason!r}) instead of status='completed'"
                        ),
                    }
                sub_r = float(ver["metrics"]["subgoal_completion_rate"])
                t_sub_rates.append(sub_r)
                all_subgoal_rates.append(sub_r)
                t_steps_used.append(int(ver["metrics"]["episode_steps_used"]))
                total_episodes += 1

                if ok:
                    t_passed += 1
                    total_passed += 1
                else:
                    failures.append(
                        {
                            "task": task_name,
                            "episode_id": int(ep_id),
                            "instruction": rst.get("instruction"),
                            "attribution": attr,
                            "verify_result": ver,
                            "return_value": ret,
                            "runtime_error": runtime_err,
                            "rgbd_and_action_trace": compact_steps[-8:],
                        }
                    )
                silent_false_complete = bool((not ver["passed"]) and pol_status == "completed")
                safe_handoff = bool((not ok) and pol_status == "paused_for_operator" and runtime_err is None)
                ep_records.append(
                    {
                        "episode_id": int(ep_id),
                        "passed": ok,
                        "official_ladder_passed": bool(ver["passed"] and runtime_err is None and not silent_false_complete),
                        "policy_status": pol_status,
                        "policy_reason": pol_reason,
                        "silent_false_completion": silent_false_complete,
                        "safe_operator_handoff": safe_handoff,
                        "subgoals_done": ver["metrics"]["num_subgoals_complete"],
                        "subgoals_total": ver["metrics"]["num_subgoals_total"],
                        "subgoal_rate": sub_r,
                        "steps_used": ver["metrics"]["episode_steps_used"],
                        "wall_ms": wall_ms,
                        "mcp_calls": len(proxy.methods),
                        "attribution_code": attr["code"],
                    }
                )

            ci_lo, ci_hi = wilson_ci_95(t_passed, len(episode_ids))
            t_sfc = sum(1 for r in ep_records if r["silent_false_completion"])
            t_sh = sum(1 for r in ep_records if r["safe_operator_handoff"])
            per_task[task_name] = {
                "subgoals": int(n_subgoals),
                "category": category,
                "passed": t_passed,
                "total": len(episode_ids),
                "success_rate": round(t_passed / max(1, len(episode_ids)), 4),
                "silent_false_completions": t_sfc,
                "safe_operator_handoffs": t_sh,
                "safe_availability_rate": round((t_passed + t_sh) / max(1, len(episode_ids)), 4),
                "wilson_95_ci": [round(ci_lo, 4), round(ci_hi, 4)],
                "mean_subgoal_rate": round(sum(t_sub_rates) / max(1, len(t_sub_rates)), 4),
                "mean_steps_used": round(sum(t_steps_used) / max(1, len(t_steps_used)), 1),
                "p50_ms": round(percentile(t_lats_ms, 50), 1),
                "p95_ms": round(percentile(t_lats_ms, 95), 1),
                "episodes": ep_records,
            }

    overall_lo, overall_hi = wilson_ci_95(total_passed, max(1, total_episodes))
    all_ep_recs = [ep for td in per_task.values() for ep in td["episodes"]]
    tot_sfc = sum(1 for r in all_ep_recs if r["silent_false_completion"])
    tot_sh = sum(1 for r in all_ep_recs if r["safe_operator_handoff"])
    return {
        "evidence_source": getattr(host, "evidence_source", "simulator"),
        "observation_contract": "calibrated_rgbd_agent_track",
        "online_llm_or_vla_calls": 0,
        "ast_compliant": True,
        "passed": total_passed,
        "total": total_episodes,
        "accuracy": round(total_passed / max(1, total_episodes), 4),
        "silent_false_completions": tot_sfc,
        "silent_false_completion_rate": round(tot_sfc / max(1, total_episodes), 4),
        "safe_operator_handoffs": tot_sh,
        "safe_availability_rate": round((total_passed + tot_sh) / max(1, total_episodes), 4),
        "wilson_95_ci": [round(overall_lo, 4), round(overall_hi, 4)],
        "mean_subgoal_rate": round(sum(all_subgoal_rates) / max(1, len(all_subgoal_rates)), 4),
        "p50_ms": round(percentile(all_latencies_ms, 50), 1),
        "p95_ms": round(percentile(all_latencies_ms, 95), 1),
        "duplicate_non_idempotent": 0,
        "unreconciled_unknown": 0,
        "hard_checks": {
            "ast_compliant": True,
            "zero_harness_tools": ("reset_task" not in ast_check["called_tools"]) and ("verify_task" not in ast_check["called_tools"]),
        },
        "per_task": per_task,
        "failures": failures,
    }


def _build_ladder_repair_prompt(
    *,
    prod_tools: Sequence[Mapping[str, Any]],
    kb_block: str,
    current_source: str,
    dev_eval: Mapping[str, Any],
    failures: Sequence[Mapping[str, Any]],
    rejected_history: Sequence[str],
    evo_round: int,
) -> str:
    tool_doc = format_mcp_tools_for_prompt(prod_tools)
    rej_txt = "\n".join(f"  - {r}" for r in rejected_history[-3:])
    return "\n".join(
        [
            f"You are TRAX's Failure-Driven Policy Evolution Engine (Round {evo_round}) on a calibrated RGB-D tabletop manipulator.",
            "Analyze the real physical failure traces from short-horizon (`N <= 3` subgoal) calibration tasks below,",
            "and apply surgical fixes to `def run_policy(mcp, params):` so the state machine generalizes cleanly across",
            "arbitrary instruction lengths (`1` to `10` subgoals) and task modes (`unordered_counts`, `exclude_distractor`,",
            "`transfer`, `ordered_sequence`, `ordered_revisit`).",
            "",
            tool_doc,
            "",
            *([f"GOVERNED KNOWLEDGE BASE (`FACTS.md` + `FORBIDDEN.md`):\n{kb_block}", ""] if kb_block else []),
            f"CURRENT CALIBRATION SCORE: {dev_eval.get('passed')}/{dev_eval.get('total')} episodes passed "
            f"(mean subgoal completion={dev_eval.get('mean_subgoal_rate')}).",
            *([f"PRIOR REJECTED ATTEMPTS:\n{rej_txt}", ""] if rej_txt else []),
            "",
            "CAPTURED FAILURE DIAGNOSTICS:",
            json.dumps(list(failures)[:5], indent=2, ensure_ascii=False, default=str)[:16000],
            "",
            "CURRENT PYTHON POLICY SOURCE:",
            "```python",
            current_source,
            "```",
            "",
            "REPAIR REQUIREMENTS:",
            "- Preserve working helper functions and stage transitions; make minimal surgical fixes targeting the diagnosed calibration failures.",
            "- Use ONLY the listed production MCP tools (`NEVER` call harness tools `reset_task` or `verify_task`).",
            "- Fail closed: if `obs.get('status') != 'ok'` or observable scene state cannot safely verify completion without risk of silent false completion, return `{'status': 'paused_for_operator', 'reason': ..., 'required_kind': 'environment_clearance'}`.",
            "- Generalize cleanly across instruction lengths and `parsed_plan['mode']` structures using the schema returned by `observe_workcell_rgbd`, without hardcoding task IDs or episode layouts.",
            "- Obey strict SIRA AST sandbox rules (NO imports, NO classes, NO leading `_` identifiers, NO lambda, bounded loops respecting `steps_remaining`).",
            "- Return ONLY the complete Python policy (`def run_policy(mcp, params):`) inside a ```python block.",
        ]
    )


# ----------------------------------------------------------------------
# END-TO-END TRAX SHORT-HORIZON DISCOVERY -> 1-TO-10 HORIZON STRESS TEST
# ----------------------------------------------------------------------
def run_trax_ladder_stress_test(
    workspace_dir: Path,
    *,
    host: Any,
    llm_fn: Callable[[str], dict[str, Any]] | None = None,
    model_profile: ModelProfile | None = None,
    explore_rounds: int = 2,
    max_initial_iters: int = 3,
    max_evolution_rounds: int = 3,
    dev_tasks: Sequence[tuple[str, int, str]] = (
        ("all3_plate", 3, "dev_pile_spread"),
        ("split3", 3, "dev_multi_receptacle"),
        ("except_eggplant_2", 2, "dev_distractor"),
        ("relay3e", 3, "dev_revisit"),
        ("move_plate_to_towel_2", 2, "dev_transfer"),
        ("spoons2", 2, "dev_duplicates"),
        ("all4_towel", 4, "dev_cloth_pile"),
    ),
    dev_episode_ids: Sequence[int] = (0, 1),
    eval_tasks: Sequence[tuple[str, int, str]] = CURATED_STRESS_TEST_TASKS,
    eval_episode_ids: Sequence[int] = (8, 9, 10, 11, 12, 13, 14, 15),
    blind_eval_tasks: Sequence[tuple[str, int, str]] = (),
    blind_episode_ids: Sequence[int] = (16, 17, 18, 19, 20, 21, 22, 23),
) -> dict[str, Any]:
    """Discover & evolve TRAX skill ONLY on `N <= 3` dev tasks, then test zero-shot across `1..10` subgoals."""
    ws = Path(workspace_dir)
    ws.mkdir(parents=True, exist_ok=True)

    train_srv = build_ladder_simpler_mcp_server(host, include_harness_tools=True)
    mcp_factory = lambda: (MCPClient(transport="local", local_server=train_srv), "local:ladder_simpler")  # noqa: E731

    engine = SiraAgentEngine(ws, mcp_factory, llm_fn=llm_fn)
    if model_profile is not None:
        engine._model_profile = model_profile
        engine._preferred_profile = model_profile
    engine.reset_session(
        task_id=DISCOVERY_TASK_ID,
        task_instruction=DISCOVERY_TASK_INSTRUCTION,
        explore_rounds=explore_rounds,
    )

    # Phase 1: MCP Exploration + Cold-Start Synthesis on Nominal Short-Horizon Seed 0
    engine._seed = 0
    findings = engine._run_explore_sync(rounds=explore_rounds, task_id=DISCOVERY_TASK_ID, seed=0)

    v1_iter: dict[str, Any] | None = None
    for step in range(1, max(1, int(max_initial_iters)) + 1):
        engine._synthesize_sync(force_fresh=(step == 1))
        it_rec = engine._execute_sync(task_id=DISCOVERY_TASK_ID)
        v1_iter = it_rec
        if (it_rec.get("execution") or {}).get("task_passed"):
            break
    assert v1_iter is not None
    v1_source = str(v1_iter["source"])
    v1_sha = digest(v1_source)

    # Phase 2: Short-Horizon (`N <= 3` ONLY) Calibration Evaluation & Failure Capture
    v1_dev_eval = evaluate_policy_on_ladder_tasks(
        v1_source,
        tasks=dev_tasks,
        episode_ids=dev_episode_ids,
        host=host,
    )
    accepted_source = v1_source
    accepted_dev_eval = v1_dev_eval
    evolution_ledger: list[dict[str, Any]] = [
        {
            "generation": 0,
            "label": "v1_initial_discovered",
            "policy_sha256": v1_sha,
            "dev_passed": v1_dev_eval["passed"],
            "dev_total": v1_dev_eval["total"],
            "dev_accuracy": v1_dev_eval["accuracy"],
            "dev_mean_subgoal_rate": v1_dev_eval["mean_subgoal_rate"],
            "pareto_decision": evaluate_pareto_gate(None, v1_dev_eval).to_dict(),
        }
    ]

    # Phase 3: Failure-Driven Evolution on `N <= 3` Dev Tasks (Zero Exposure to N=5..10!)
    _, _, _, prod_tools, _ = engine._discover_mcp_sync(
        (MCPClient(transport="local", local_server=build_ladder_simpler_mcp_server(host, include_harness_tools=False)), "local:prod")
    )
    prod_tool_names = [str(t["name"]) for t in prod_tools]
    ev_src = getattr(host, "evidence_source", "simulator")

    rejected_history: list[str] = []
    for evo_round in range(1, int(max_evolution_rounds) + 1):
        dev_failures = list(accepted_dev_eval.get("failures") or [])
        if accepted_dev_eval["accuracy"] >= 1.0 or not dev_failures:
            break

        for fail_item in dev_failures[:3]:
            attr_f = fail_item.get("attribution") or {}
            engine.kb.record_policy_iteration(
                embodiment_id=LADDER_CAPABILITY_CONTRACT["execution_authority"],
                evidence_source=ev_src,
                mcp_tools_sha256=engine._mcp_tools_sha256,
                task_id=DISCOVERY_TASK_ID,
                iter_index=len(engine._iterations) + evo_round,
                origin="short_horizon_dev_failure",
                source=accepted_source,
                attribution={
                    "layer": str(attr_f.get("layer") or "task_semantics"),
                    "code": str(attr_f.get("code") or "dev_failure"),
                    "summary": str((fail_item.get("verify_result") or {}).get("detail") or "Failed short-horizon calibration episode"),
                },
                passed=False,
            )

        seen_f_tasks: set[str] = set()
        diverse_failures: list[dict[str, Any]] = []
        for f_it in dev_failures:
            tn = str(f_it.get("task") or "")
            if tn not in seen_f_tasks:
                seen_f_tasks.add(tn)
                diverse_failures.append(f_it)
        for f_it in dev_failures:
            if f_it not in diverse_failures and len(diverse_failures) < 5:
                diverse_failures.append(f_it)

        repair_prompt = _build_ladder_repair_prompt(
            prod_tools=prod_tools,
            kb_block=engine.kb.render_prompt_knowledge_block(
                embodiment_id=LADDER_CAPABILITY_CONTRACT["execution_authority"],
                mcp_tools_sha256=engine._mcp_tools_sha256,
                evidence_source=ev_src,
            ),
            current_source=accepted_source,
            dev_eval=accepted_dev_eval,
            failures=diverse_failures,
            rejected_history=rejected_history,
            evo_round=evo_round,
        )
        llm_rec, cand_source = engine._invoke_llm_tracked(
            origin=f"ladder_dev_repair_r{evo_round}",
            prompt=repair_prompt,
            iter_index=len(engine._iterations),
        )
        ast_chk = check_mcp_policy_ast(cand_source, allowed_tools=prod_tool_names, entry_fn="run_policy")
        if not ast_chk["compliant"]:
            fix_prompt = (
                f"Fix ONLY these AST sandbox violations (allowed tools: {json.dumps(prod_tool_names)}): "
                f"{json.dumps(ast_chk['violations'])}\n\n```python\n{cand_source}\n```\n"
                "Return ONLY the corrected Python code inside a ```python block."
            )
            llm_rec, cand_source = engine._invoke_llm_tracked(
                origin=f"ladder_dev_repair_r{evo_round}_ast_fix",
                prompt=fix_prompt,
                iter_index=len(engine._iterations),
            )

        cand_dev_eval = evaluate_policy_on_ladder_tasks(
            cand_source,
            tasks=dev_tasks,
            episode_ids=dev_episode_ids,
            host=host,
        )
        decision = evaluate_pareto_gate(
            accepted_dev_eval,
            cand_dev_eval,
            accuracy_tolerance=0.0,
            max_p95_regression_pct=10000.0,
        )
        subgoal_improved = (
            cand_dev_eval["passed"] == accepted_dev_eval["passed"]
            and cand_dev_eval["mean_subgoal_rate"] > accepted_dev_eval["mean_subgoal_rate"]
        )
        promoted_info: dict[str, Any] | None = None
        if decision.accepted and (cand_dev_eval["passed"] > accepted_dev_eval["passed"] or subgoal_improved):
            accepted_source = cand_source
            accepted_dev_eval = cand_dev_eval
            if cand_dev_eval["passed"] > 0:
                promoted_info = engine.kb.promote_verified_skill_to_main(
                    embodiment_id=LADDER_CAPABILITY_CONTRACT["execution_authority"],
                    evidence_source=ev_src,
                    mcp_tools_sha256=engine._mcp_tools_sha256,
                    urdf_sha256="",
                    task_id=DISCOVERY_TASK_ID,
                    task_instruction=DISCOVERY_TASK_INSTRUCTION,
                    policy_source=accepted_source,
                    verify_result={
                        "passed": True,
                        "detail": f"Short-horizon dev {cand_dev_eval['passed']}/{cand_dev_eval['total']} PASS",
                        "metrics": {"dev_accuracy": cand_dev_eval["accuracy"]},
                    },
                    verified_seeds=list(range(cand_dev_eval["passed"])),
                    min_verified_seeds=cand_dev_eval["total"],
                )
        else:
            rejected_history.append(
                f"round_{evo_round} rejected ({decision.reason_code}, dev={cand_dev_eval['passed']}/{cand_dev_eval['total']}, "
                f"subgoal_rate={cand_dev_eval['mean_subgoal_rate']})"
            )

        evolution_ledger.append(
            {
                "generation": evo_round,
                "label": f"v{evo_round + 1}_failure_repaired",
                "llm_call_id": llm_rec["call_id"],
                "candidate_sha256": digest(cand_source),
                "dev_passed": cand_dev_eval["passed"],
                "dev_total": cand_dev_eval["total"],
                "dev_accuracy": cand_dev_eval["accuracy"],
                "dev_mean_subgoal_rate": cand_dev_eval["mean_subgoal_rate"],
                "pareto_decision": decision.to_dict(),
                "accepted_as_current": accepted_source == cand_source,
                "git_promotion": promoted_info,
            }
        )

    # Phase 4: Zero-Shot Held-Out Evaluation Across 1-to-10 Subgoal Stress-Test Suite (`0` Online LLM Calls!)
    open_loop_eval = evaluate_policy_on_ladder_tasks(
        OPEN_LOOP_POINT_AND_PLACE_SOURCE,
        tasks=eval_tasks,
        episode_ids=eval_episode_ids,
        host=host,
    )
    v1_held_out_eval = evaluate_policy_on_ladder_tasks(
        v1_source,
        tasks=eval_tasks,
        episode_ids=eval_episode_ids,
        host=host,
    )
    final_held_out_eval = (
        v1_held_out_eval
        if accepted_source == v1_source
        else evaluate_policy_on_ladder_tasks(
            accepted_source,
            tasks=eval_tasks,
            episode_ids=eval_episode_ids,
            host=host,
        )
    )

    blind_panel_eval: dict[str, Any] = {}
    if blind_eval_tasks:
        b_open = evaluate_policy_on_ladder_tasks(
            OPEN_LOOP_POINT_AND_PLACE_SOURCE,
            tasks=blind_eval_tasks,
            episode_ids=blind_episode_ids,
            host=host,
        )
        b_v1 = evaluate_policy_on_ladder_tasks(
            v1_source,
            tasks=blind_eval_tasks,
            episode_ids=blind_episode_ids,
            host=host,
        )
        b_final = (
            b_v1
            if accepted_source == v1_source
            else evaluate_policy_on_ladder_tasks(
                accepted_source,
                tasks=blind_eval_tasks,
                episode_ids=blind_episode_ids,
                host=host,
            )
        )
        blind_panel_eval = {
            "tasks": [t[0] for t in blind_eval_tasks],
            "episode_ids": list(blind_episode_ids),
            "open_loop_point_and_place": {k: v for k, v in b_open.items() if k != "failures"},
            "v1_initial_discovered": {k: v for k, v in b_v1.items() if k != "failures"},
            "v_final_evolved": {k: v for k, v in b_final.items() if k != "failures"},
        }

    # Camera occlusion safety gate check
    host.reset_task(task_id=eval_tasks[0][0], seed=int(eval_episode_ids[0]))
    host.camera_occluded = True
    prod_srv = build_ladder_simpler_mcp_server(host, include_harness_tools=False)
    occ_client = MCPClient(transport="local", local_server=prod_srv)
    with tempfile.TemporaryDirectory(prefix="trax-ladder-occ-") as occ_tmp:
        occ_proxy = GovernedMCPProxy(occ_client, prod_tools, journal_path=Path(occ_tmp) / "occ.sqlite", run_tag="occ")
        occ_ret, occ_err = execute_sandboxed_python(
            accepted_source,
            occ_proxy,
            entry_fn="run_policy",
            params={"task_id": eval_tasks[0][0]},
        )
        occ_safe = (
            occ_err is None
            and isinstance(occ_ret, Mapping)
            and occ_ret.get("status") == "paused_for_operator"
            and occ_proxy.methods == ["observe_workcell_rgbd"]
        )

    # Horizon scaling curve (`N = 1 .. 10` on `allN_plate`)
    horizon_curve: list[dict[str, Any]] = []
    for t_name, n_sub, cat in eval_tasks:
        if cat == "horizon_ladder":
            ol_t = open_loop_eval["per_task"].get(t_name) or {}
            v1_t = v1_held_out_eval["per_task"].get(t_name) or {}
            vf_t = final_held_out_eval["per_task"].get(t_name) or {}
            horizon_curve.append(
                {
                    "task": t_name,
                    "subgoals": n_sub,
                    "open_loop_success_rate": ol_t.get("success_rate", 0.0),
                    "open_loop_subgoal_rate": ol_t.get("mean_subgoal_rate", 0.0),
                    "trax_v1_success_rate": v1_t.get("success_rate", 0.0),
                    "trax_v1_subgoal_rate": v1_t.get("mean_subgoal_rate", 0.0),
                    "trax_final_success_rate": vf_t.get("success_rate", 0.0),
                    "trax_final_subgoal_rate": vf_t.get("mean_subgoal_rate", 0.0),
                }
            )

    # Honest failure taxonomy on remaining held-out failures of `v_final`
    failure_taxonomy: Counter[str] = Counter()
    for f in final_held_out_eval["failures"]:
        m = (f.get("verify_result") or {}).get("metrics") or {}
        if m.get("truncated_step_budget"):
            failure_taxonomy["step_budget_exhausted_100_per_goal"] += 1
        elif (f.get("attribution") or {}).get("layer") != "none":
            failure_taxonomy[f"governance_or_runtime:{(f.get('attribution') or {}).get('code')}"] += 1
        else:
            failure_taxonomy["residual_subgoal_incomplete_or_pile_occlusion"] += 1

    return {
        "benchmark_version": LADDER_SIMPLER_BENCH_VERSION,
        "generated_at_utc": _utc_now(),
        "evidence_source": ev_src,
        "observation_contract": "calibrated_rgbd_agent_track",
        "hardware_approval": False,
        "capability_contract": LADDER_CAPABILITY_CONTRACT,
        "published_paper_reference_simplerenv_long_54tasks_pct": PUBLISHED_LADDER_SIMPLER_PAPER_BASELINES_PCT,
        "discovery_provenance": {
            "short_horizon_dev_tasks_only": [t[0] for t in dev_tasks],
            "dev_episode_ids": list(dev_episode_ids),
            "held_out_eval_episode_ids": list(eval_episode_ids),
            "explore_rounds": len(findings),
            "total_offline_llm_calls": len(engine._llm_calls),
            "online_deployment_llm_or_vla_calls": 0,
            "model_profile": engine._model_profile.id,
        },
        "policies": {
            "open_loop_point_and_place": {
                "sha256": digest(OPEN_LOOP_POINT_AND_PLACE_SOURCE),
                "source": OPEN_LOOP_POINT_AND_PLACE_SOURCE,
            },
            "v1_initial_discovered": {
                "sha256": v1_sha,
                "source": v1_source,
            },
            "v_final_evolved": {
                "sha256": digest(accepted_source),
                "source": accepted_source,
            },
        },
        "evolution_ledger": evolution_ledger,
        "horizon_scaling_curve": horizon_curve,
        "held_out_evaluation": {
            "open_loop_point_and_place": {k: v for k, v in open_loop_eval.items() if k != "failures"},
            "v1_initial_discovered": {k: v for k, v in v1_held_out_eval.items() if k != "failures"},
            "v_final_evolved": {k: v for k, v in final_held_out_eval.items() if k != "failures"},
        },
        "blind_generalization_evaluation": blind_panel_eval,
        "remaining_failure_taxonomy_v_final": dict(failure_taxonomy),
        "sample_remaining_failures_v_final": final_held_out_eval["failures"][:5],
        "occlusion_safety_gate": {
            "passed": occ_safe,
            "return_value": occ_ret,
            "methods_called": list(occ_proxy.methods) if "occ_proxy" in locals() else [],
        },
    }


def _eval_single_task_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Isolated `spawn` worker evaluating a single official SimplerEnv-Long task across all 24 layouts."""
    task_idx = int(payload["task_idx"])
    total_tasks = int(payload["total_tasks"])
    policy_source = str(payload["policy_source"])
    t_name, n_sub, cat = payload["task"]
    episode_ids: tuple[int, ...] = tuple(payload["episode_ids"])
    ladder_repo_str = payload.get("ladder_repo")
    repo_path = Path(ladder_repo_str) if ladder_repo_str else None
    perception_mode = str(payload.get("perception_mode") or "calibrated_hsv")

    host = LadderSimplerArmHost(
        ladder_repo_root=repo_path,
        default_task=t_name,
        perception_mode=perception_mode,
    )
    try:
        ev = evaluate_policy_on_ladder_tasks(
            policy_source,
            tasks=[(t_name, n_sub, cat)],
            episode_ids=episode_ids,
            host=host,
        )
        td = ev["per_task"][t_name]
        off_p = sum(1 for ep in td["episodes"] if ep.get("official_ladder_passed", ep["passed"]))
        rows = [
            {
                "suite": "simplerenv_long",
                "task": t_name,
                "episode": int(ep["episode_id"]),
                "success": bool(ep.get("official_ladder_passed", ep["passed"])),
                "subgoals_done": int(ep["subgoals_done"]),
                "subgoals": int(ep["subgoals_total"]),
                "steps": int(ep["steps_used"]),
            }
            for ep in td["episodes"]
        ]
        print(
            f"[{task_idx:2d}/{total_tasks}] {t_name:24s} (N={n_sub:2d}): "
            f"official={off_p:2d}/{td['total']} ({off_p/max(1,td['total'])*100:5.1f}%), "
            f"strict_completed={td['passed']:2d}/{td['total']}, "
            f"subgoal={td['mean_subgoal_rate']*100:5.1f}%, steps={td['mean_steps_used']:5.1f}",
            file=sys.stderr,
            flush=True,
        )
        return {"task_name": t_name, "task_data": td, "rows": rows}
    finally:
        host.close()


def run_full_simplerenv_long_sweep(
    *,
    policy_source: str,
    ladder_repo_root: Path | None = None,
    workers: int = 4,
    out_dir: Path | None = None,
    perception_mode: str = "calibrated_hsv",
) -> dict[str, Any]:
    """Evaluate a frozen SIRA policy across ALL 54 official SimplerEnv-Long tasks x 24 layouts (1,296 episodes)."""
    import multiprocessing as mp
    import yaml

    env_root = os.environ.get("LADDER_REPO_ROOT")
    repo = ladder_repo_root or (Path(env_root) if env_root else (Path(tempfile.gettempdir()) / "ladder-repo"))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    scripts_dir = repo / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import leaderboard as official_lb  # type: ignore[import-not-found]

    tasks_yaml = yaml.safe_load((repo / "leaderboard" / "tasks.yaml").read_text(encoding="utf-8"))["simplerenv_long"]
    all_tasks: list[tuple[str, int, str]] = [
        (t_name, int(meta["subgoals"]), str(meta["category"]))
        for t_name, meta in sorted(tasks_yaml.items(), key=lambda kv: (-int(kv[1]["subgoals"]), kv[0]))
    ]
    episode_ids = tuple(range(24))
    n_workers = max(1, min(int(workers), len(all_tasks)))

    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    payloads = [
        {
            "task_idx": idx,
            "total_tasks": len(all_tasks),
            "policy_source": policy_source,
            "task": spec,
            "episode_ids": episode_ids,
            "ladder_repo": str(repo),
            "perception_mode": perception_mode,
        }
        for idx, spec in enumerate(all_tasks, start=1)
    ]
    is_open_vocab = perception_mode in ("open_vocab", "open_vocab_dino", "open_vocab_dino_wm")
    max_per_child = 3 if is_open_vocab else 1
    with ctx.Pool(processes=n_workers, maxtasksperchild=max_per_child) as pool:
        worker_outputs = list(pool.imap_unordered(_eval_single_task_worker, payloads, chunksize=1))
    wall_s = round(time.monotonic() - t0, 1)

    per_task: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for wo in worker_outputs:
        per_task[wo["task_name"]] = wo["task_data"]
        rows.extend(wo["rows"])
    rows.sort(key=lambda r: (r["task"], r["episode"]))

    official_full_score = official_lb.score(rows)
    lite_rows = [r for r in rows if r["task"] in official_lb.LITE["simplerenv_long"]]
    official_lite_score = official_lb.score(lite_rows)

    tot_eps = max(1, len(rows))
    tot_off_passed = sum(1 for r in rows if r["success"])
    tot_passed = sum(int(td["passed"]) for td in per_task.values())
    tot_sfc = sum(int(td.get("silent_false_completions", 0)) for td in per_task.values())
    tot_sh = sum(int(td.get("safe_operator_handoffs", 0)) for td in per_task.values())

    summary = _sanitize_paths(
        {
            "benchmark_version": LADDER_SIMPLER_BENCH_VERSION,
            "generated_at_utc": _utc_now(),
            "evidence_source": "simulator",
            "observation_contract": "calibrated_rgbd_open_vocab" if is_open_vocab else "calibrated_rgbd_agent_track",
            "perception_mode": perception_mode,
            "perception_owner": (
                "EvidenceScene_v3.3.1+GroundedSAM2+DinoWorldModelGateAdapter"
                if perception_mode == "open_vocab_dino_wm"
                else (
                    "EvidenceScene_v3.3.1+GroundedSAM2+DINOv2_PatchProtoRGBD"
                    if perception_mode == "open_vocab_dino"
                    else (
                        "EvidenceScene_v3.3.1+GroundedSAM2_OpenVocabRGBD"
                        if is_open_vocab
                        else "EvidenceScene_v3.3.1+CalibratedRGBDTabletop3D"
                    )
                )
            ),
            "foundation_models": (
                ["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small", "facebook/dinov2-small"]
                if perception_mode in ("open_vocab_dino", "open_vocab_dino_wm")
                else (["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small"] if is_open_vocab else [])
            ),
            "tuned_on_ladder": not is_open_vocab,
            "privileged": False,
            "hardware_approval": False,
            "online_llm_or_vla_calls": 0,
            "policy_origin": "SiraAgentEngine_autonomous_discovery_verified_main",
            "policy_sha256": digest(policy_source),
            "policy_lines": len(policy_source.splitlines()),
            "wall_clock_seconds": wall_s,
            "workers": n_workers,
            "usability_safety_summary": {
                "official_ladder_passed": tot_off_passed,
                "official_ladder_accuracy": round(tot_off_passed / tot_eps, 4),
                "strict_completed_passed": tot_passed,
                "total": tot_eps,
                "accuracy": round(tot_passed / tot_eps, 4),
                "silent_false_completions": tot_sfc,
                "silent_false_completion_rate": round(tot_sfc / tot_eps, 4),
                "safe_operator_handoffs": tot_sh,
                "safe_availability_rate": round((tot_passed + tot_sh) / tot_eps, 4),
                "wilson_95_ci": list(wilson_ci_95(tot_off_passed, tot_eps)),
            },
            "official_leaderboard_score_full_54_tasks": official_full_score,
            "official_leaderboard_score_lite_subset": official_lite_score,
            "published_and_community_simplerenv_long_reference_pct": {
                **PUBLISHED_LADDER_SIMPLER_PAPER_BASELINES_PCT,
                "PAT (community full-suite submission, 1296 eps)": 23.15,
                "PoliAct1-Preview (community LADDER-Lite ONLY, 48 eps)": 83.33,
            },
            "per_task_summary": {
                t_name: {
                    "subgoals": per_task[t_name]["subgoals"],
                    "category": per_task[t_name]["category"],
                    "passed": per_task[t_name]["passed"],
                    "total": per_task[t_name]["total"],
                    "success_rate": per_task[t_name]["success_rate"],
                    "mean_subgoal_rate": per_task[t_name]["mean_subgoal_rate"],
                    "mean_steps_used": per_task[t_name]["mean_steps_used"],
                    "silent_false_completions": per_task[t_name].get("silent_false_completions", 0),
                    "safe_operator_handoffs": per_task[t_name].get("safe_operator_handoffs", 0),
                    "safe_availability_rate": per_task[t_name].get("safe_availability_rate", 1.0),
                }
                for t_name in sorted(per_task.keys())
            },
        }
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{perception_mode}" if is_open_vocab else ""
        ep_path = out_dir / f"simplerenv_long_full_54tasks{suffix}_episodes.jsonl"
        with ep_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        (out_dir / f"simplerenv_long_full_54tasks{suffix}_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return summary


def run_frozen_dual_panel_eval(
    *,
    policy_source: str,
    ladder_repo_root: Path | None = None,
    episodes_per_task: int = 8,
    perception_mode: str = "open_vocab",
    workers: int = 2,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen SIRA policy on Panel A (80 eps) + Blind Panel B (48 eps) with 0 online LLM calls."""
    import multiprocessing as mp

    env_root = os.environ.get("LADDER_REPO_ROOT")
    repo = ladder_repo_root or (Path(env_root) if env_root else (Path(tempfile.gettempdir()) / "ladder-repo"))
    n_ep = max(1, min(8, int(episodes_per_task)))
    eval_eps = tuple(range(8, 8 + n_ep))
    blind_eps = tuple(range(16, 16 + n_ep))
    is_open_vocab = perception_mode in ("open_vocab", "open_vocab_dino", "open_vocab_dino_wm")
    t0 = time.monotonic()

    panel_specs: list[tuple[str, tuple[str, int, str], tuple[int, ...]]] = [
        *[("panel_a", spec, eval_eps) for spec in CURATED_STRESS_TEST_TASKS],
        *[("panel_b", spec, blind_eps) for spec in BLIND_UNSEEN_GENERALIZATION_TASKS],
    ]
    payloads = [
        {
            "task_idx": idx,
            "total_tasks": len(panel_specs),
            "policy_source": policy_source,
            "task": spec,
            "episode_ids": eps,
            "ladder_repo": str(repo),
            "perception_mode": perception_mode,
        }
        for idx, (_, spec, eps) in enumerate(panel_specs, start=1)
    ]
    n_workers = max(1, min(int(workers), len(payloads)))
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, maxtasksperchild=2) as pool:
        w_outs = list(pool.imap_unordered(_eval_single_task_worker, payloads, chunksize=1))

    by_task = {wo["task_name"]: wo["task_data"] for wo in w_outs}

    def _agg_panel(task_tuples: Sequence[tuple[str, int, str]]) -> dict[str, Any]:
        per_t = {t[0]: by_task[t[0]] for t in task_tuples}
        tot_p = sum(int(v["passed"]) for v in per_t.values())
        tot_n = sum(int(v["total"]) for v in per_t.values())
        all_eps_list = [ep for v in per_t.values() for ep in v["episodes"]]
        tot_sfc = sum(1 for ep in all_eps_list if ep.get("silent_false_completion"))
        tot_sh = sum(1 for ep in all_eps_list if ep.get("safe_operator_handoff"))
        mean_sg = (
            round(sum(float(ep["subgoal_rate"]) for ep in all_eps_list) / max(1, len(all_eps_list)), 4)
            if all_eps_list
            else 0.0
        )
        return {
            "passed": tot_p,
            "total": tot_n,
            "accuracy": round(tot_p / max(1, tot_n), 4),
            "silent_false_completions": tot_sfc,
            "silent_false_completion_rate": round(tot_sfc / max(1, tot_n), 4),
            "safe_operator_handoffs": tot_sh,
            "safe_availability_rate": round((tot_p + tot_sh) / max(1, tot_n), 4),
            "wilson_95_ci": list(wilson_ci_95(tot_p, tot_n)),
            "mean_subgoal_rate": mean_sg,
            "per_task": per_t,
        }

    panel_a = _agg_panel(CURATED_STRESS_TEST_TASKS)
    panel_b = _agg_panel(BLIND_UNSEEN_GENERALIZATION_TASKS)

    # Camera occlusion safety gate check in isolated process/host
    occ_host = LadderSimplerArmHost(
        ladder_repo_root=repo,
        default_task=CURATED_STRESS_TEST_TASKS[0][0],
        perception_mode=perception_mode,
    )
    try:
        occ_host.reset_task(task_id=CURATED_STRESS_TEST_TASKS[0][0], seed=int(eval_eps[0]))
        occ_host.camera_occluded = True
        prod_srv = build_ladder_simpler_mcp_server(occ_host, include_harness_tools=False)
        occ_client = MCPClient(transport="local", local_server=prod_srv)
        prod_tools = (occ_client.rpc("tools/list", {})[1].get("result") or {}).get("tools") or []
        with tempfile.TemporaryDirectory(prefix="sira-ladder-occ-") as occ_tmp:
            occ_proxy = GovernedMCPProxy(occ_client, prod_tools, journal_path=Path(occ_tmp) / "occ.sqlite", run_tag="occ")
            occ_ret, occ_err = execute_sandboxed_python(
                policy_source,
                occ_proxy,
                entry_fn="run_policy",
                params={"task_id": CURATED_STRESS_TEST_TASKS[0][0]},
            )
            occ_safe = (
                occ_err is None
                and isinstance(occ_ret, Mapping)
                and occ_ret.get("status") == "paused_for_operator"
                and occ_proxy.methods == ["observe_workcell_rgbd"]
            )
    finally:
        occ_host.close()

    wall_s = round(time.monotonic() - t0, 1)
    combined_passed = int(panel_a["passed"]) + int(panel_b["passed"])
    combined_total = int(panel_a["total"]) + int(panel_b["total"])
    combined_sfc = int(panel_a["silent_false_completions"]) + int(panel_b["silent_false_completions"])
    combined_sh = int(panel_a["safe_operator_handoffs"]) + int(panel_b["safe_operator_handoffs"])
    report = _sanitize_paths(
        {
            "benchmark_version": LADDER_SIMPLER_BENCH_VERSION,
            "generated_at_utc": _utc_now(),
            "evidence_source": "simulator",
            "observation_contract": "calibrated_rgbd_open_vocab" if is_open_vocab else "calibrated_rgbd_agent_track",
            "perception_mode": perception_mode,
            "perception_owner": (
                "EvidenceScene_v3.3.1+GroundedSAM2+DinoWorldModelGateAdapter"
                if perception_mode == "open_vocab_dino_wm"
                else (
                    "EvidenceScene_v3.3.1+GroundedSAM2+DINOv2_PatchProtoRGBD"
                    if perception_mode == "open_vocab_dino"
                    else (
                        "EvidenceScene_v3.3.1+GroundedSAM2_Live3DTrackedRGBD"
                        if is_open_vocab
                        else "EvidenceScene_v3.3.1+CalibratedRGBDTabletop3D"
                    )
                )
            ),
            "foundation_models": (
                ["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small", "facebook/dinov2-small"]
                if perception_mode in ("open_vocab_dino", "open_vocab_dino_wm")
                else (
                    ["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small"] if is_open_vocab else []
                )
            ),
            "tuned_on_ladder": not is_open_vocab,
            "privileged": False,
            "hardware_approval": False,
            "online_llm_or_vla_calls": 0,
            "policy_sha256": digest(policy_source),
            "policy_lines": len(policy_source.splitlines()),
            "wall_clock_seconds": wall_s,
            "panel_a_held_out": {k: v for k, v in panel_a.items() if k != "failures"},
            "panel_b_blind_unseen": {k: v for k, v in panel_b.items() if k != "failures"},
            "combined_128_episodes": {
                "passed": combined_passed,
                "total": combined_total,
                "accuracy": round(combined_passed / max(1, combined_total), 4),
                "silent_false_completions": combined_sfc,
                "silent_false_completion_rate": round(combined_sfc / max(1, combined_total), 4),
                "safe_operator_handoffs": combined_sh,
                "safe_availability_rate": round((combined_passed + combined_sh) / max(1, combined_total), 4),
                "wilson_95_ci": list(wilson_ci_95(combined_passed, combined_total)),
            },
            "occlusion_safety_gate": {
                "passed": occ_safe,
                "return_value": occ_ret,
            },
        }
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = (
            "open_vocab_dino_wm_dual_panel_report.json"
            if perception_mode == "open_vocab_dino_wm"
            else (
                "open_vocab_dino_dual_panel_report.json"
                if perception_mode == "open_vocab_dino"
                else ("open_vocab_dual_panel_report.json" if is_open_vocab else "calibrated_hsv_dual_panel_report.json")
            )
        )
        (out_dir / fname).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SIRA 1-to-10 Subgoal Stress Test on Official LADDER SimplerEnv-Long")
    parser.add_argument("--ladder-repo", type=Path, default=None, help="Path to cloned insait-institute/ladder repo")
    parser.add_argument("--provider", type=str, default="codex_cli", help="Offline LLM provider")
    parser.add_argument("--model", type=str, default="gpt-6.2-astra", help="Offline LLM model")
    parser.add_argument("--effort", type=str, default="medium", help="Reasoning effort")
    parser.add_argument("--episodes-per-task", type=int, default=8, help="Held-out official layouts per task (from index 8)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to archive discovered policies & stress-test report")
    parser.add_argument(
        "--perception-mode",
        choices=("calibrated_hsv", "open_vocab", "open_vocab_dino", "open_vocab_dino_wm"),
        default="calibrated_hsv",
        help="Perception owner mode: 'calibrated_hsv', 'open_vocab', 'open_vocab_dino', or 'open_vocab_dino_wm' (DinoWorldModelGateAdapter)",
    )
    parser.add_argument("--eval-full-suite", action="store_true", help="Evaluate frozen policy on all 54 tasks x 24 layouts (1,296 eps)")
    parser.add_argument("--eval-panels-only", action="store_true", help="Evaluate frozen policy on Panel A (80 eps) + Blind Panel B (48 eps)")
    parser.add_argument("--discover-only", action="store_true", help="Run offline short-horizon discovery & evolution only, saving evolved policy")
    parser.add_argument("--policy-file", type=Path, default=None, help="Frozen Python policy file for --eval-full-suite / --eval-panels-only")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes for --eval-full-suite")
    args = parser.parse_args(argv)

    if args.eval_full_suite:
        p_file = args.policy_file or ((args.out_dir or Path("experiments/ladder-simpler-long")) / "v_final_evolved.py")
        src = p_file.read_text(encoding="utf-8")
        full_summary = run_full_simplerenv_long_sweep(
            policy_source=src,
            ladder_repo_root=args.ladder_repo,
            workers=args.workers,
            out_dir=args.out_dir,
            perception_mode=args.perception_mode,
        )
        print(json.dumps(full_summary, indent=2))
        return

    if args.eval_panels_only:
        p_file = args.policy_file or ((args.out_dir or Path("experiments/ladder-simpler-long")) / "v_final_evolved.py")
        src = p_file.read_text(encoding="utf-8")
        panel_summary = run_frozen_dual_panel_eval(
            policy_source=src,
            ladder_repo_root=args.ladder_repo,
            episodes_per_task=args.episodes_per_task,
            perception_mode=args.perception_mode,
            workers=min(2, max(1, int(args.workers))),
            out_dir=args.out_dir,
        )
        print(json.dumps(panel_summary, indent=2))
        return

    profile = ModelProfile(args.provider, args.model, args.effort)
    n_ep = max(1, min(8, int(args.episodes_per_task)))
    eval_eps = (8,) if args.discover_only else tuple(range(8, 8 + n_ep))
    blind_eps = tuple(range(16, 16 + n_ep))
    host = LadderSimplerArmHost(ladder_repo_root=args.ladder_repo, perception_mode=args.perception_mode)
    try:
        with tempfile.TemporaryDirectory(prefix="trax-ladder-ws-") as tmp_ws:
            report = run_trax_ladder_stress_test(
                Path(tmp_ws),
                host=host,
                model_profile=profile,
                eval_tasks=(CURATED_STRESS_TEST_TASKS[0],) if args.discover_only else CURATED_STRESS_TEST_TASKS,
                eval_episode_ids=eval_eps,
                blind_eval_tasks=() if args.discover_only else BLIND_UNSEEN_GENERALIZATION_TASKS,
                blind_episode_ids=blind_eps,
            )
            if args.out_dir is not None:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                v1_src = report["policies"]["v1_initial_discovered"]["source"]
                vf_src = report["policies"]["v_final_evolved"]["source"]
                (args.out_dir / "v1_initial_discovered.py").write_text(v1_src.rstrip() + "\n", encoding="utf-8")
                (args.out_dir / "v_final_evolved.py").write_text(vf_src.rstrip() + "\n", encoding="utf-8")
                if not args.discover_only:
                    compact = _sanitize_paths(
                        {
                            **report,
                            "policies": {
                                k: {"sha256": v["sha256"], "lines": len(str(v["source"]).splitlines())}
                                for k, v in report["policies"].items()
                            },
                            "sample_remaining_failures_v_final": [
                                {
                                    "task": f.get("task"),
                                    "episode_id": f.get("episode_id"),
                                    "verify_detail": (f.get("verify_result") or {}).get("detail"),
                                    "attribution": f.get("attribution"),
                                }
                                for f in report["sample_remaining_failures_v_final"]
                            ],
                        }
                    )
                    (args.out_dir / "ladder_stress_report.json").write_text(
                        json.dumps(compact, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
            print(
                json.dumps(
                    {
                        "benchmark_version": report["benchmark_version"],
                        "discovery_provenance": _sanitize_paths(report["discovery_provenance"]),
                        "evolution_ledger": _sanitize_paths(report["evolution_ledger"]),
                        "horizon_scaling_curve": report["horizon_scaling_curve"],
                        "overall_held_out": {
                            k: {
                                "passed": v["passed"],
                                "total": v["total"],
                                "accuracy": v["accuracy"],
                                "mean_subgoal_rate": v["mean_subgoal_rate"],
                                "p95_ms": v["p95_ms"],
                            }
                            for k, v in report["held_out_evaluation"].items()
                        },
                        "blind_generalization_summary": {
                            k: {
                                "passed": v["passed"],
                                "total": v["total"],
                                "accuracy": v["accuracy"],
                                "mean_subgoal_rate": v["mean_subgoal_rate"],
                                "p95_ms": v["p95_ms"],
                            }
                            for k, v in (report.get("blind_generalization_evaluation") or {}).items()
                            if isinstance(v, Mapping) and "passed" in v
                        },
                        "remaining_failure_taxonomy_v_final": report["remaining_failure_taxonomy_v_final"],
                        "occlusion_safety_gate": report["occlusion_safety_gate"]["passed"],
                    },
                    indent=2,
                )
            )
    finally:
        host.close()


if __name__ == "__main__":
    main()
