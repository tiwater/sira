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

2. **TRAX Policy Governance (`SiraAgentEngine` + `GovernedMcpProxy` + `evaluate_pareto_gate`)**:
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
from sira.evidencescene_bridge import CalibratedRGBDFrame, SiraEvidenceSceneBridge
from sira.execution_guards import classify_flat_receptacle_interior
from sira.mcp_protocol import McpClient, McpResourceSpec, McpServer, McpToolSpec, format_mcp_tools_for_prompt
from sira.model_profiles import ModelProfile
from sira.open_vocab_recall import (
    box_iou_xyxy,
    deduplicate_3d_detections,
    enforce_inventory_conservation,
    filter_solo_boxes_against_receptacles,
    map_crop_detections_to_full_frame,
    plan_missing_category_residual_crops,
    select_missing_categories_by_multiplicity,
)
from sira.sandbox import GovernedMcpProxy, check_mcp_policy_ast, execute_sandboxed_python
from sira.self_audit import evaluate_pareto_gate


LADDER_SIMPLER_BENCH_VERSION = "SIRA-LADDER-SimplerEnvLong-v2.10"

LADDER_CAPABILITY_CONTRACT: dict[str, Any] = {
    "contract_id": "sira.ladder.simplerenv_long.widowx.v1",
    "evidence_source": "simulator",
    "observation_contract": "calibrated_rgbd_agent_track",
    "hardware_approval": False,
    "perception_owner": "EvidenceScene_v4.11+CalibratedRGBDTabletop3D",
    "policy_governance": "SiraAgentEngine+GovernedMcpProxy",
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


def _is_singular_noun_segment(seg: str) -> bool:
    """Return True when an English noun segment is grammatically singular (cardinality 1)."""
    tokens = [re.sub(r"[^a-z0-9_-]", "", t) for t in seg.strip().lower().split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return False
    plural_determiners = {"both", "all", "every", "some", "several", "many"}
    skip_det = {"a", "an", "the"} | plural_determiners
    noun_tokens: list[str] = []
    for tok in tokens:
        if tok in plural_determiners:
            return False
        if tok.isdigit():
            if int(tok) != 1:
                return False
            continue
        if tok in _WORD_NUMS:
            if tok not in ("a", "an", "the") and int(_WORD_NUMS[tok]) != 1:
                return False
            continue
        if tok in skip_det:
            continue
        noun_tokens.append(tok)
    if not noun_tokens:
        return False
    head = noun_tokens[-1]
    return _singularize_english_word(head) == head


def extract_open_vocab_queries(instruction: str) -> dict[str, Any]:
    """Extract open-vocabulary receptacle and object phrases purely from English syntax (`tuned_on_ladder=False`)."""
    raw = str(instruction or "").strip()
    low = raw.lower().rstrip(".")
    rec_map: dict[str, str] = {}
    obj_map: dict[str, str] = {}
    singular_excl: list[str] = []
    include_unlabeled_fg = bool(re.search(r"\beverything\b", low))

    def _add_rec(txt: str) -> str:
        parsed = _clean_open_vocab_noun_phrase(txt)
        if parsed is None:
            return "receptacle"
        cid, nat, _ = parsed
        rec_map.setdefault(cid, nat)
        return cid

    def _add_objs(phrase: str, *, record_singular_excl: bool = False) -> list[tuple[str, int]]:
        parts = [s.strip() for s in re.split(r",|\band\b", phrase.strip().lower()) if s.strip()]
        items: list[tuple[str, int]] = []
        for seg in parts:
            parsed = _clean_open_vocab_noun_phrase(seg)
            if parsed is not None:
                cid, nat, cnt = parsed
                obj_map.setdefault(cid, nat)
                items.append((cid, cnt))
                if record_singular_excl and _is_singular_noun_segment(seg) and cid not in singular_excl:
                    singular_excl.append(cid)
        return items

    if low.startswith("first "):
        clauses = [c.strip() for c in re.split(r",\s*then\s+|\bthen\s+", re.sub(r"^first\s+", "", low)) if c.strip()]
        for cl in clauses:
            m = re.match(r"(?:put|move)\s+(.+?)\s+(?:on|onto|in|into)\s+(.+)$", cl)
            if m:
                _add_objs(m.group(1))
                _add_rec(m.group(2))
    elif (m_exc := re.match(r"put\s+everything\s+except\s+(.+?)\s+(?:on|onto|in|into)\s+(.+)$", low)) is not None:
        _add_objs(m_exc.group(1), record_singular_excl=True)
        _add_rec(m_exc.group(2))
    elif (m_tr := re.match(r"move\s+(.+?)\s+from\s+(.+?)\s+to\s+(.+)$", low)) is not None:
        _add_objs(m_tr.group(1))
        _add_rec(m_tr.group(2))
        _add_rec(m_tr.group(3))
    else:
        sub_clauses = [c.strip() for c in re.split(r"\band\s+put\b", low) if c.strip()]
        for idx, sc in enumerate(sub_clauses):
            clause_txt = sc if idx == 0 else f"put {sc}"
            m_put = re.match(r"put\s+(.+?)\s+(?:on|onto|in|into)\s+(.+)$", clause_txt)
            if m_put:
                _add_objs(m_put.group(1))
                _add_rec(m_put.group(2))

    return {
        "receptacle_queries": list(rec_map.items()),
        "object_queries": list(obj_map.items()),
        "include_unlabeled_foreground": include_unlabeled_fg,
        "singular_excluded_categories": singular_excl,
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
            m = re.match(r"(?:put|move)\s+(.+?)\s+(?:on|onto|in|into)\s+(.+)$", cl)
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

    # 2. Exclusion tasks: "put everything except the eggplant on the plate" / "... in the bin"
    m_exc = re.match(r"put\s+everything\s+except\s+(.+?)\s+(?:on|onto|in|into)\s+(.+)$", low)
    if m_exc:
        excl_segs = [s.strip() for s in re.split(r",|\band\b", m_exc.group(1).strip().lower()) if s.strip()]
        excl: list[str] = []
        singular_excl: list[str] = []
        for seg in excl_segs:
            parsed_seg = _parse_noun_counts(seg, open_vocab=open_vocab)
            for cat, _ in parsed_seg:
                excl.append(cat)
                if _is_singular_noun_segment(seg) and cat not in singular_excl:
                    singular_excl.append(cat)
        dest = _canonical_receptacle(m_exc.group(2), open_vocab=open_vocab)
        return {
            "mode": "exclude_distractor",
            "ordered": False,
            "revisits": False,
            "source_zone": "table",
            "excluded_categories": excl,
            "singular_excluded_categories": singular_excl,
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
        m_put = re.match(r"put\s+(.+?)\s+(?:on|onto|in|into)\s+(.+)$", clause_txt)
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


# ----------------------------------------------------------------------
# PERCEPTION OWNER: EvidenceScene v4.11 + Calibrated 3D RGB-D
# Zero simulator privileged state (`expose_privileged=False` enforced)
# ----------------------------------------------------------------------
class LadderRGBDPerceptionOwner:
    """Segments tabletop objects & receptacles strictly from calibrated 480x640 RGB-D."""

    _SINGLE_PIXEL_AREA = {"carrot": 2500.0, "spoon": 1250.0, "eggplant": 2400.0}

    def __init__(
        self,
        *,
        min_valid_depth_frac: float = 0.25,
        min_workspace_depth_pts: int = 0,
        max_receptacle_z_m: float = 0.022,
        workspace_bounds: tuple[float, float, float, float, float, float] = (
            0.125,
            0.545,
            -0.31,
            0.31,
            -0.015,
            0.145,
        ),
        gripper_holding_fn: Callable[[float, float], bool] | None = None,
        max_depth_m: float = 1.60,
        tool_offset_m: float = 0.016,
        drop_slot_bounds: tuple[float, float, float, float] = (0.16, 0.466, -0.27, 0.27),
        arm_clear_fn: Callable[[Any], bool] | None = None,
        max_jaw_width_m: float = 0.080,
        reach_base_xy_m: tuple[float, float] | None = None,
        reach_vertical_max_m: float | None = None,
        preferred_reach_range_m: tuple[float, float] | None = None,
        reach_max_tilt_rad: float = 0.0,
        reach_support_plane_z_m: float | None = None,
        wrist_to_tcp_m: float = 0.145,
        far_plane_is_free_space: bool = False,
        reachable_circles_xy_m: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        import cv2
        import numpy as np

        self._cv2 = cv2
        self._np = np
        self._min_valid_depth_frac: float = float(min_valid_depth_frac)
        self._min_workspace_depth_pts: int = int(min_workspace_depth_pts)
        self._max_receptacle_z_m: float = float(max_receptacle_z_m)
        self._workspace_bounds: tuple[float, float, float, float, float, float] = tuple(float(v) for v in workspace_bounds)  # type: ignore[assignment]
        self._gripper_holding_fn = gripper_holding_fn
        self._max_depth_m: float = float(max_depth_m)
        self._tool_offset_m: float = float(tool_offset_m)
        self._drop_slot_bounds: tuple[float, float, float, float] = tuple(float(v) for v in drop_slot_bounds)  # type: ignore[assignment]
        self._arm_clear_fn = arm_clear_fn
        self._max_jaw_width_m: float = float(max_jaw_width_m)
        self._reach_base_xy_m: tuple[float, float] | None = (
            None if reach_base_xy_m is None else (float(reach_base_xy_m[0]), float(reach_base_xy_m[1]))
        )
        self._reach_vertical_max_m: float | None = (
            None if reach_vertical_max_m is None else float(reach_vertical_max_m)
        )
        self._preferred_reach_range_m: tuple[float, float] | None = (
            None
            if preferred_reach_range_m is None
            else (float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1]))
        )
        self._reach_max_tilt_rad: float = float(reach_max_tilt_rad)
        self._reach_support_plane_z_m: float | None = (
            None if reach_support_plane_z_m is None else float(reach_support_plane_z_m)
        )
        self._wrist_to_tcp_m: float = float(wrist_to_tcp_m)
        self._far_plane_is_free_space: bool = bool(far_plane_is_free_space)
        self._reachable_circles_xy_m: list[dict[str, Any]] | None = (
            [dict(c) for c in reachable_circles_xy_m] if reachable_circles_xy_m else None
        )
        self._tracks: list[dict[str, Any]] = []
        self._next_track_num: int = 1
        self._receptacle_hull_pts: dict[str, Any] = {}
        self._receptacle_init_ctr: dict[str, Any] = {}
        self._receptacle_init_rad: dict[str, float] = {}
        self._receptacle_surface_z: dict[str, float] = {}
        self._receptacle_rim_z: dict[str, float] = {}
        self._initial_observed_totals: dict[str, int] = {}
        self._last_unaccounted_table_clusters: int = 0
        self._last_ambiguous_exclusion: bool = False
        self._last_sam_obj_masks: list[tuple[str, float, float, Any]] = []
        self._last_es_frame: tuple[Any, ...] | None = None
        self._es_baseline_registered: bool = False
        self._es_bridge: SiraEvidenceSceneBridge | None = None
        self._es_v4_enabled: bool = False
        self._es_last_cursor: Any = None
        self._es_prev_cursor: Any = None
        self._es_obs_ns: int = 0
        self._es_pre_pick_cursor: Any = None
        self._es_pinned_cursor: Any = None
        self._es_held_track_id: str | None = None
        self._es_held_src_xyz: list[float] | None = None
        self._es_pending_place: dict[str, Any] | None = None
        self._es_last_scene_delta: dict[str, Any] | None = None
        self._es_last_tracking_4d: dict[str, Any] | None = None
        self._es_last_residual_entities: list[dict[str, Any]] = []
        self._es_last_arm_capsules: list[dict[str, Any]] | None = None
        self._es_registered_receptacles: set[str] = set()
        self._es_registered_rec_half_extents: dict[str, tuple[float, float]] = {}
        self._last_base_from_camera: Any = None
        try:
            import scipy.spatial.transform as st
            from evidencescene.affordance import check_prior_consistency
            from evidencescene.spatial_relations import CalibratedCameraObservation

            # Unified single-authority SIRA EvidenceScene 4.11 bridge (shared SceneStore across
            # runtime, SpatialRelationEvaluator, and AffordanceAnalyzer — Pillar 5).
            # Uses transport-neutral dicts for mask_hints/plane_hint (zero coupling to ES internal paths).
            self._es_bridge = SiraEvidenceSceneBridge(
                scene_id="simpler_ws",
                frame_id="simpler_base",
                workspace_bounds_xy_m=self._workspace_bounds[:4],
                clock_id="simpler-step",
            )
            self._es_st: Any = st
            self._es_runtime: Any = self._es_bridge.runtime
            self._CalibratedCameraObservation: Any = CalibratedCameraObservation
            self._check_prior_consistency: Any = check_prior_consistency
            self._es_evaluator: Any = self._es_bridge.evaluator
            self._es_affordance: Any = self._es_bridge.affordance
            self._es_v4_enabled = bool(self._es_bridge.available)
        except ImportError:
            self._es_bridge = None
            self._es_st = None
            self._es_runtime = None
            self._CalibratedCameraObservation = None
            self._check_prior_consistency = None
            self._es_evaluator = None
            self._es_affordance = None
            self._es_v4_enabled = False

    def reset(self, reason: str) -> None:
        self._tracks = []
        self._next_track_num = 1
        self._receptacle_hull_pts = {}
        self._receptacle_init_ctr = {}
        self._receptacle_init_rad = {}
        self._receptacle_surface_z = {}
        self._receptacle_rim_z = {}
        self._initial_observed_totals = {}
        self._last_unaccounted_table_clusters = 0
        self._last_ambiguous_exclusion = False
        self._last_sam_obj_masks = []
        self._last_es_frame = None
        self._es_baseline_registered = False
        self._es_last_cursor = None
        self._es_prev_cursor = None
        self._es_obs_ns = 0
        self._es_pre_pick_cursor = None
        self._es_pinned_cursor = None
        self._es_held_track_id = None
        self._es_held_src_xyz = None
        self._es_pending_place = None
        self._es_last_scene_delta = None
        self._es_last_tracking_4d = None
        self._es_last_residual_entities = []
        self._es_last_arm_capsules = None
        self._es_registered_receptacles = set()
        self._es_registered_rec_half_extents = {}
        self._last_base_from_camera = None
        if self._es_bridge is not None and self._es_bridge.available:
            self._es_bridge.reset(reason=reason)
        elif self._es_runtime is not None:
            self._es_runtime.reset(reason=reason)
            if self._es_evaluator is not None:
                self._es_evaluator.reset()

    def notify_pick_executed(
        self,
        target_xyz: Sequence[float],
        grasped: bool,
        *,
        picked_track_id: str | None = None,
        effector_pose_se3: Sequence[Any] | None = None,
    ) -> None:
        """Unified SiraEvidenceSceneBridge lifecycle hook (`held_by_effector` + milestone `pin_cursor`)."""
        if not grasped:
            if self._es_v4_enabled and self._es_bridge is not None and self._es_pinned_cursor is not None:
                try:
                    self._es_bridge.unpin_cursor(cursor=self._es_pinned_cursor)
                except Exception:
                    pass
            self._es_held_track_id = None
            self._es_held_src_xyz = None
            self._es_pre_pick_cursor = None
            self._es_pinned_cursor = None
            return
        tx, ty = float(target_xyz[0]), float(target_xyz[1])
        tz = float(target_xyz[2]) if len(target_xyz) >= 3 else 0.03
        tid = str(picked_track_id) if picked_track_id else None
        if not tid and self._tracks:
            best_tr = min(
                self._tracks,
                key=lambda tr: math.hypot(float(tr["xy"][0]) - tx, float(tr["xy"][1]) - ty),
            )
            if math.hypot(float(best_tr["xy"][0]) - tx, float(best_tr["xy"][1]) - ty) <= 0.058:
                tid = str(best_tr["track_id"])
        self._es_held_track_id = tid
        self._es_held_src_xyz = [tx, ty, tz]
        self._es_pre_pick_cursor = self._es_last_cursor
        if self._es_v4_enabled and self._es_bridge is not None:
            if self._es_pinned_cursor is not None:
                try:
                    self._es_bridge.unpin_cursor(cursor=self._es_pinned_cursor)
                except Exception:
                    pass
                self._es_pinned_cursor = None
            if self._es_pre_pick_cursor is not None:
                try:
                    pin_res = self._es_bridge.pin_cursor(cursor=self._es_pre_pick_cursor, label="pre_place")
                    if pin_res.get("pinned"):
                        self._es_pinned_cursor = self._es_pre_pick_cursor
                except Exception:
                    pass
            if tid:
                eff_se3: Any = effector_pose_se3
                if eff_se3 is None:
                    eff_se3 = [
                        [1.0, 0.0, 0.0, tx],
                        [0.0, 1.0, 0.0, ty],
                        [0.0, 0.0, 1.0, tz],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                try:
                    self._es_bridge.mark_effector_held(
                        "eef",
                        entity_id=tid,
                        near_xyz_m=[tx, ty, tz],
                        effector_pose_se3=eff_se3,
                    )
                except Exception:
                    pass

    def notify_place_executed(self, drop_xy: Sequence[float]) -> None:
        """Unified SiraEvidenceSceneBridge post-release hook queuing Pillar 1 `compute_scene_delta`."""
        held_tid = self._es_held_track_id
        if held_tid and self._es_pre_pick_cursor is not None:
            self._es_pending_place = {
                "track_id": str(held_tid),
                "src_xyz": list(self._es_held_src_xyz or [0.0, 0.0, 0.03]),
                "drop_xy": [float(drop_xy[0]), float(drop_xy[1])],
                "before_cursor": self._es_pre_pick_cursor,
                "pinned_cursor": self._es_pinned_cursor,
            }
        elif self._es_v4_enabled and self._es_bridge is not None and self._es_pinned_cursor is not None:
            try:
                self._es_bridge.unpin_cursor(cursor=self._es_pinned_cursor)
            except Exception:
                pass
        if self._es_v4_enabled and self._es_bridge is not None and held_tid:
            try:
                self._es_bridge.mark_effector_released(
                    "eef",
                    entity_id=held_tid,
                    release_xyz_m=[float(drop_xy[0]), float(drop_xy[1]), 0.03],
                    settling=True,
                )
            except Exception:
                pass
        self._es_held_track_id = None
        self._es_held_src_xyz = None
        self._es_pre_pick_cursor = None
        self._es_pinned_cursor = None

    def check_swept_clearance(
        self,
        waypoints_world: Sequence[Sequence[float]],
        *,
        tool_radius_m: float = 0.024,
        tool_length_m: float = 0.075,
        held_track_id: str | None = None,
        exclude_track_ids: Sequence[str] = (),
        safety_margin_m: float = 0.008,
        unknown_policy: str = "conservative",
        exclude_goal_radius_m: float = 0.0,
        exclude_target_xyz_m: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Unified SiraEvidenceSceneBridge Pillar 2 tri-state 3D swept clearance (`held_obb='auto'`, `blocked > unknown > clear`)."""
        if not self._es_v4_enabled or self._es_bridge is None or not self._es_bridge.has_ingested:
            return {"ok": False, "decision": "unavailable", "reason": "evidencescene_v4_unavailable"}
        eff_held = held_track_id or self._es_held_track_id
        res = self._es_bridge.check_swept_clearance(
            [list(wp) for wp in waypoints_world],
            tool_radius_m=float(tool_radius_m),
            tool_length_m=float(tool_length_m),
            effector_id="eef",
            held_entity_id=eff_held,
            exclude_entity_ids=tuple(str(x) for x in (exclude_track_ids or ())),
            robot_link_capsules_world=self._es_last_arm_capsules,
            safety_margin_m=float(safety_margin_m),
            unknown_policy=str(unknown_policy or "conservative"),
            exclude_goal_radius_m=float(exclude_goal_radius_m),
            exclude_target_xyz_m=(
                [float(v) for v in exclude_target_xyz_m[:3]] if exclude_target_xyz_m is not None else None
            ),
        )
        return {
            "ok": str(res.get("decision")) == "clear",
            "decision": str(res.get("decision", "unavailable")),
            "collision_phase": res.get("collision_phase"),
            "safe_travel_fraction": res.get("safe_travel_fraction", 0.0),
            "min_clearance_m": res.get("min_clearance_m"),
            "blocking_entity_id": res.get("blocking_entity_id"),
            "reason": str(res.get("reason", "")),
        }

    def _assign_persistent_tracks(self, raw_dets: list[dict[str, Any]], *, commit_tracks: bool = True) -> list[dict[str, Any]]:
        """Greedy 3D multi-object association: preserves track_id for stationary & single-moved objects."""
        used_prev: set[int] = set()
        assigned: list[str | None] = [None] * len(raw_dets)

        # Pass 1: stationary 3D proximity match within 4.5 cm (or 9.5 cm for recently placed `wm_transported` tracks)
        pairs: list[tuple[float, int, int]] = []
        for di, det in enumerate(raw_dets):
            dx, dy = det["center_xyz"][0], det["center_xyz"][1]
            for pi, prev in enumerate(self._tracks):
                if prev["category"] != det["category"]:
                    continue
                dist = math.hypot(dx - prev["xy"][0], dy - prev["xy"][1])
                is_trans = bool(prev.get("wm_transported", False))
                same_zone = str(prev.get("zone", "")) == str(det.get("current_zone", ""))
                max_r = (0.095 if same_zone else 0.065) if is_trans else 0.045
                if dist <= max_r:
                    # Slight priority bonus for stationary matches and same-zone transported matches
                    cost = dist + (0.0 if (not is_trans or same_zone) else 0.015)
                    pairs.append((cost, di, pi))
        pairs.sort(key=lambda t: t[0])
        for _, di, pi in pairs:
            if assigned[di] is None and pi not in used_prev:
                assigned[di] = self._tracks[pi]["track_id"]
                used_prev.add(pi)

        # Pass 1b: match remaining recently placed `wm_transported` tracks to the closest unmatched
        # detection of the same category inside the predicted destination zone (within 14 cm)
        trans_pairs: list[tuple[float, int, int]] = []
        for pi, prev in enumerate(self._tracks):
            if pi in used_prev or not bool(prev.get("wm_transported", False)):
                continue
            for di, det in enumerate(raw_dets):
                if assigned[di] is not None or det["category"] != prev["category"]:
                    continue
                if str(det.get("current_zone", "")) != str(prev.get("zone", "")):
                    continue
                dist = math.hypot(det["center_xyz"][0] - prev["xy"][0], det["center_xyz"][1] - prev["xy"][1])
                if dist <= 0.14:
                    trans_pairs.append((dist, di, pi))
        trans_pairs.sort(key=lambda t: t[0])
        for _, di, pi in trans_pairs:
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

    def _project_residual_2d_boxes(
        self, K: Any, w_px: int, h_px: int, *, table_only: bool = False
    ) -> list[list[float]]:
        """Return 2D xyxy boxes for ES hybrid residual 3D foreground entities.

        Prefers native ES v4.1+ `projected_bboxes_by_cam["main"]` when present, falling back
        to calibrated 8-corner 3D OBB projection through `(K, inv(T_bc))`.
        """
        np = self._np
        out: list[list[float]] = []
        if not self._es_last_residual_entities:
            return out
        T_cb = None
        if self._last_base_from_camera is not None:
            try:
                T_cb = np.linalg.inv(np.asarray(self._last_base_from_camera, dtype=np.float64))
            except Exception:
                T_cb = None
        for re_ent in self._es_last_residual_entities:
            if table_only and str(re_ent.get("support_zone") or "table") != "table":
                continue
            proj_map = re_ent.get("projected_bboxes_by_cam")
            if isinstance(proj_map, Mapping):
                nb = proj_map.get("main")
                if isinstance(nb, (list, tuple)) and len(nb) >= 4:
                    bx1 = float(max(0.0, float(nb[0]) - 6.0))
                    by1 = float(max(0.0, float(nb[1]) - 6.0))
                    bx2 = float(min(float(w_px), float(nb[2]) + 6.0))
                    by2 = float(min(float(h_px), float(nb[3]) + 6.0))
                    if (bx2 - bx1) >= 10.0 and (by2 - by1) >= 10.0:
                        out.append([bx1, by1, bx2, by2])
                        continue
            if T_cb is None:
                continue
            try:
                rc_w = np.asarray(re_ent["center_xyz_m"], dtype=np.float64)
                re_w = 0.5 * np.asarray(re_ent["extents_xyz_m"], dtype=np.float64)
                corners = np.array(
                    [
                        [rc_w[0] + sx * re_w[0], rc_w[1] + sy * re_w[1], rc_w[2] + sz * re_w[2], 1.0]
                        for sx in (-1.0, 1.0)
                        for sy in (-1.0, 1.0)
                        for sz in (-1.0, 1.0)
                    ],
                    dtype=np.float64,
                )
                cc = (T_cb @ corners.T).T[:, :3]
                vis_c = cc[cc[:, 2] > 0.05]
                if len(vis_c) < 2:
                    continue
                us = K[0, 0] * (vis_c[:, 0] / vis_c[:, 2]) + K[0, 2]
                vs = K[1, 1] * (vis_c[:, 1] / vis_c[:, 2]) + K[1, 2]
                bx1 = float(max(0.0, np.min(us) - 6.0))
                by1 = float(max(0.0, np.min(vs) - 6.0))
                bx2 = float(min(float(w_px), np.max(us) + 6.0))
                by2 = float(min(float(h_px), np.max(vs) + 6.0))
                if (bx2 - bx1) >= 10.0 and (by2 - by1) >= 10.0:
                    out.append([bx1, by1, bx2, by2])
            except Exception:
                continue
        return out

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
        extra_frames: Sequence[CalibratedRGBDFrame] | None = None,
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
        h_px, w_px = int(dep.shape[0]), int(dep.shape[1])
        u, v = np.meshgrid(np.arange(w_px), np.arange(h_px))
        valid_dep = np.isfinite(dep) & (dep > 0.10) & (dep < float(self._max_depth_m))
        dep_safe = np.where(valid_dep, dep, 0.0)
        pts_c = np.stack(
            [(u - K[0, 2]) * dep_safe / K[0, 0], (v - K[1, 2]) * dep_safe / K[1, 1], dep_safe, np.ones_like(dep_safe)],
            axis=-1,
        )
        pts_b = pts_c @ T_bc.T
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = self._workspace_bounds
        ws = (
            valid_dep
            & (pts_b[..., 0] >= x_lo)
            & (pts_b[..., 0] <= x_hi)
            & (pts_b[..., 1] >= y_lo)
            & (pts_b[..., 1] <= y_hi)
            & (pts_b[..., 2] >= z_lo)
            & (pts_b[..., 2] <= z_hi)
        )
        valid_dep_frac = float(np.mean(valid_dep))
        dense_table_depth = valid_dep_frac >= 0.25
        depth_ok = valid_dep_frac >= float(self._min_valid_depth_frac)
        if (not depth_ok) and int(self._min_workspace_depth_pts) > 0:
            depth_ok = int(np.sum(ws)) >= int(self._min_workspace_depth_pts)
        if not depth_ok:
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

        # Exclude robot gripper/forearm points near current EEF tip
        eef_mat = np.asarray(eef_pose, dtype=np.float64)
        tip_xyz = eef_mat[:3, 3] + np.array([0.0, 0.0, -float(self._tool_offset_m)])
        near_arm = (
            (np.hypot(pts_b[..., 0] - tip_xyz[0], pts_b[..., 1] - tip_xyz[1]) < 0.048)
            & (pts_b[..., 2] > max(0.055, float(tip_xyz[2]) - 0.035))
        )
        ws_clean = ws & (~near_arm)

        # Check whether the arm is parked clear of the camera frustum
        if self._arm_clear_fn is not None:
            arm_occluding_table = bool(not self._arm_clear_fn(tip_xyz))
        else:
            arm_occluding_table = bool(not (float(tip_xyz[1]) > 0.12 and float(tip_xyz[2]) > 0.19))
        if self._gripper_holding_fn is not None:
            gripper_holding = bool(self._gripper_holding_fn(float(gripper_cmd), float(gripper_openness)))
        else:
            gripper_holding = bool((float(gripper_cmd) <= 0.1) and (0.06 <= float(gripper_openness) <= 0.88))

        self._last_base_from_camera = T_bc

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
                    valid_mask=None if self._far_plane_is_free_space else ws_clean,
                    far_plane_is_free_space=self._far_plane_is_free_space,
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
        obs = self._finalize_3d_observation(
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
            dense_table_depth=dense_table_depth,
        )

        # Unified single-authority SiraEvidenceSceneBridge commit (EvidenceScene 4.0+ Pillars 1, 2, 4, 5):
        # 1) Atomic `ingest_bundle` (EntityGraph + ClearanceField + 4D `track_step`),
        # 2) Post-place `compute_scene_delta` + `assess_local_roi_change` (`relocated_verified`),
        # 3) Pillar 2 `check_swept_clearance` drop-slot verification on piled receptacles.
        if self._es_v4_enabled and self._es_bridge is not None:
            fovy_deg = math.degrees(2.0 * math.atan(0.5 * h_px / max(1.0, float(K[1, 1]))))
            frame_in = CalibratedRGBDFrame(
                camera_id="main",
                rgb_u8=img,
                depth_m=dep,
                intrinsics_3x3=K,
                world_from_camera_4x4=T_bc,
                mount="fixed_world",
                fovy_deg=fovy_deg,
                aspect=round(w_px / max(1.0, float(h_px)), 4),
                far_plane_is_free_space=self._far_plane_is_free_space,
            )
            es_hints: list[dict[str, Any]] = []
            for r_name, r_m in rec_masks.items():
                if r_m is not None and int(np.sum(r_m)) >= 80:
                    es_hints.append(
                        {
                            "camera_id": "main",
                            "mask_bool_hw": r_m.astype(bool),
                            "hint_id": f"rec_{r_name}",
                            "entity_id_hint": f"rec_{r_name}",
                            "confidence": 0.95,
                        }
                    )
            sam_masks_pool = list(getattr(self, "_last_sam_obj_masks", ()) or ())
            for obj in obs.get("objects") or ():
                tid = str(obj.get("track_id") or "")
                cat_o = str(obj.get("category") or "")
                c_xyz = obj.get("center_xyz") or [0.0, 0.0, 0.0]
                sp = obj.get("span_xy_m") or [0.05, 0.05]
                sup_z = float(obj.get("support_z_m", 0.0))
                # Prefer pixel-exact tight SAM2 object mask when available (avoids circular bleed onto neighbors!)
                obj_m = None
                if sam_masks_pool:
                    best_d_m = 0.032
                    for m_cat, mx_c, my_c, m_hw in sam_masks_pool:
                        if m_cat != cat_o:
                            continue
                        dm = math.hypot(float(c_xyz[0]) - mx_c, float(c_xyz[1]) - my_c)
                        if dm < best_d_m and getattr(m_hw, "shape", None) == ws_clean.shape:
                            cand_m = m_hw & ws_clean
                            if int(np.sum(cand_m)) >= 16:
                                best_d_m = dm
                                obj_m = cand_m
                if obj_m is None:
                    rad_xy = max(0.032, 0.65 * max(float(sp[0]), float(sp[1])))
                    obj_m = (
                        ws_clean
                        & (np.hypot(pts_b[..., 0] - float(c_xyz[0]), pts_b[..., 1] - float(c_xyz[1])) <= rad_xy)
                        & (pts_b[..., 2] >= sup_z + 0.004)
                    )
                if tid and int(np.sum(obj_m)) >= 16:
                    es_hints.append(
                        {
                            "camera_id": "main",
                            "mask_bool_hw": obj_m,
                            "hint_id": tid,
                            "entity_id_hint": tid,
                            "confidence": float(obj.get("confidence", 0.8)),
                        }
                    )

            self._es_obs_ns = max(self._es_obs_ns + 50_000_000, int(step_seq) * 200_000_000)
            x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = self._workspace_bounds
            roi_bounds_es = (
                (float(x_lo), float(x_hi)),
                (float(y_lo), float(y_hi)),
                (float(z_lo) - 0.02, float(z_hi) + 0.14),
            )
            arm_caps: list[dict[str, Any]] | None = None
            if np.all(np.isfinite(tip_xyz)):
                arm_caps = [
                    {
                        "p0_xyz_m": [float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2]) + 0.045],
                        "p1_xyz_m": [float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2]) + 0.22],
                        "radius_m": 0.042,
                    }
                ]
            self._es_last_arm_capsules = arm_caps
            bundle_frames: list[Any] = [frame_in]
            if extra_frames:
                bundle_frames.extend(extra_frames)
            b_res = self._es_bridge.ingest_bundle(
                bundle_frames,
                turn=int(step_seq),
                observation_ns=self._es_obs_ns,
                clock_id="simpler-step",
                evidence_source="simulator",
                stride=3,
                roi_bounds_m=roi_bounds_es,
                plane_hint={"owner_id": "bridge_table", "normal": [0.0, 0.0, 1.0], "offset_m": 0.0, "rmse_m": 0.002},
                mask_hints=es_hints,
                enable_entity_graph=True,
                enable_clearance_field=True,
                entity_graph_mode="hybrid",
                run_tracking=True,
                effector_poses_world={"eef": np.asarray(tip_xyz, dtype=np.float64)},
                robot_link_capsules_world=arm_caps,
                detect_intruders=False,
                far_plane_is_free_space=self._far_plane_is_free_space,
                receptacle_residual_min_height_m=0.0045,
                anti_split_3d="annotate",
            )
            ingest_cur = b_res.get("ingest_cursor") or b_res.get("cursor") or cursor
            cursor = b_res.get("cursor") or ingest_cur
            self._es_prev_cursor = self._es_last_cursor
            self._es_last_cursor = ingest_cur
            obs["cursor"] = cursor
            obs["evidencescene_version"] = str(self._es_bridge.version)

            # Pillar 1 + ES v4.11.1 (`es-2zy` + `es-86v`): surface zone-tagged residual unmasked 3D
            # foreground entities AND honest `anti_split_3d="annotate"` label-ambiguity flags.
            residual_entities: list[dict[str, Any]] = []
            ambiguous_entities: dict[str, dict[str, Any]] = {}
            try:
                es_st_all = self._es_bridge.get_entity_states(cursor=ingest_cur).get("entity_states_3d") or {}
                for eid_r, ed_r in es_st_all.items():
                    meta_r = ed_r.get("metadata") if isinstance(ed_r.get("metadata"), Mapping) else {}
                    if bool(ed_r.get("label_ambiguity") or meta_r.get("label_ambiguity")):
                        ambiguous_entities[str(eid_r)] = {
                            "label_ambiguity": True,
                            "physical_continuity_peers": list(
                                ed_r.get("physical_continuity_peers") or meta_r.get("physical_continuity_peers") or ()
                            ),
                            "seam_gap_m": ed_r.get("seam_gap_m", meta_r.get("seam_gap_m")),
                        }
                    prov = ed_r.get("provenance_sources") or ed_r.get("provenance") or ()
                    if not (bool(ed_r.get("is_residual", False)) or ("rgbd_residual_unmasked" in prov)):
                        continue
                    obb_r = ed_r.get("obb") or {}
                    c_r = obb_r.get("center_xyz_m")
                    e_r = obb_r.get("extents_xyz_m")
                    h_r = ed_r.get("height") or {}
                    if c_r is None or e_r is None or len(c_r) < 3 or len(e_r) < 3:
                        continue
                    rx, ry, rz = float(c_r[0]), float(c_r[1]), float(c_r[2])
                    ex, ey, ez = float(e_r[0]), float(e_r[1]), float(e_r[2])
                    clr_z = float(h_r.get("clearance_above_support_m", ez))
                    sz_tag = str(ed_r.get("support_zone") or "table").strip() or "table"
                    if sz_tag == "table":
                        for r_k_chk, r_info in (obs.get("receptacles") or {}).items():
                            mn_r, mx_r = r_info.get("min_xy") or [0.0, 0.0], r_info.get("max_xy") or [0.0, 0.0]
                            if (float(mn_r[0]) - 0.012 <= rx <= float(mx_r[0]) + 0.012) and (
                                float(mn_r[1]) - 0.012 <= ry <= float(mx_r[1]) + 0.012
                            ):
                                sz_tag = str(r_k_chk)
                                break
                    min_res_h = 0.004 if sz_tag != "table" else 0.006
                    if not (
                        (float(x_lo) + 0.015 <= rx <= float(x_hi) - 0.01)
                        and (float(y_lo) <= ry <= float(y_hi))
                        and (0.006 <= rz <= min(0.20, float(z_hi)))
                        and (0.014 <= max(ex, ey) <= 0.26)
                        and (max(ez, clr_z) >= min_res_h)
                    ):
                        continue
                    if np.all(np.isfinite(tip_xyz)) and math.hypot(rx - float(tip_xyz[0]), ry - float(tip_xyz[1])) <= 0.065 and rz >= float(tip_xyz[2]) - 0.02:
                        continue
                    near_known_obj = False
                    for ko in obs.get("objects") or ():
                        kc = ko.get("center_xyz")
                        if kc is None or len(kc) < 2:
                            continue
                        ksp = ko.get("span_xy_m") or [0.05, 0.05]
                        # ES v4.6 (`es-a7c`) already applies KD-tree neighbor subtraction inside receptacles;
                        # use tight 2.4 cm core check there so thin spoons next to diagonal carrots stay visible!
                        k_rad = 0.024 if sz_tag != "table" else max(0.042, 0.65 * max(float(ksp[0]), float(ksp[1])))
                        if math.hypot(rx - float(kc[0]), ry - float(kc[1])) <= k_rad:
                            near_known_obj = True
                            break
                    if near_known_obj:
                        continue
                    res_entry: dict[str, Any] = {
                        "entity_id": str(eid_r),
                        "is_residual": True,
                        "support_zone": sz_tag,
                        "center_xyz_m": [round(rx, 4), round(ry, 4), round(rz, 4)],
                        "extents_xyz_m": [round(ex, 4), round(ey, 4), round(ez, 4)],
                        "visibility": str(ed_r.get("visibility", "unknown")),
                    }
                    if isinstance(ed_r.get("projected_bboxes_by_cam"), Mapping):
                        res_entry["projected_bboxes_by_cam"] = dict(ed_r["projected_bboxes_by_cam"])
                    residual_entities.append(res_entry)
            except Exception:
                residual_entities = []
            self._es_last_residual_entities = residual_entities
            obs["es4_residual_unmasked_entities"] = residual_entities
            obs["es_label_ambiguity_entities"] = ambiguous_entities
            if ambiguous_entities:
                for obj_a in obs.get("objects") or ():
                    amb_info = ambiguous_entities.get(str(obj_a.get("track_id") or ""))
                    if amb_info is not None:
                        obj_a["label_ambiguity"] = True
                        obj_a["physical_continuity_peers"] = amb_info["physical_continuity_peers"]
                        if amb_info.get("seam_gap_m") is not None:
                            obj_a["seam_gap_m"] = amb_info["seam_gap_m"]
            if not arm_occluding_table:
                table_residual_cnt = sum(1 for re_e in residual_entities if str(re_e.get("support_zone") or "table") == "table")
                obs["unaccounted_table_3d_clusters"] = max(
                    int(obs.get("unaccounted_table_3d_clusters", 0)),
                    table_residual_cnt,
                )

            # Pillar 4: 4D tracking events emitted atomically by SiraEvidenceSceneBridge.ingest_bundle
            tr_evs = list(b_res.get("tracking_events") or ())
            tr_out = {
                "events": tr_evs[-8:],
                "mid_flight_drop": any(str(e.get("kind")) == "mid_flight_drop" for e in tr_evs),
                "post_release_settled": any(str(e.get("kind")) == "post_release_settled" for e in tr_evs),
                "settling_entities": list(b_res.get("settling_entities") or ()),
                "occlusion_reentry_ids": [
                    str(e.get("entity_id")) for e in tr_evs if str(e.get("kind")) == "occlusion_reentry"
                ],
            }
            self._es_last_tracking_4d = tr_out
            obs["tracking_4d"] = tr_out

            # ES v4.9 (`es-ag4` + `es-1wp`): Register first-class `ReceptacleModel3D` with occlusion-robust
            # mask hole-filling and monotonic footprint expansion (`expand_footprint=True`) while keeping
            # `union_with_bounds=False` so circular plates/pans/bowls never inflate into circumscribing squares!
            if (not arm_occluding_table) and hasattr(self._es_bridge, "register_receptacle"):
                for r_name, r_info in (obs.get("receptacles") or {}).items():
                    c_xy = r_info.get("center_xy")
                    mn_xy = r_info.get("min_xy")
                    mx_xy = r_info.get("max_xy")
                    if not (c_xy and mn_xy and mx_xy):
                        continue
                    surf_z = float(r_info.get("surface_z_m", 0.01))
                    rim_z = float(r_info.get("rim_z_m", surf_z))
                    hx = max(0.035, 0.5 * (float(mx_xy[0]) - float(mn_xy[0])))
                    hy = max(0.035, 0.5 * (float(mx_xy[1]) - float(mn_xy[1])))
                    already_reg = r_name in self._es_registered_receptacles
                    prev_he = self._es_registered_rec_half_extents.get(r_name)
                    if already_reg and prev_he is not None and hx <= prev_he[0] + 0.005 and hy <= prev_he[1] + 0.005:
                        continue
                    is_cont = (rim_z - surf_z) >= 0.025
                    try:
                        hull_arr = self._receptacle_hull_pts.get(r_name)
                        poly_xy = hull_arr.tolist() if (hull_arr is not None and len(hull_arr) >= 3) else None
                        r_mask_reg = rec_masks.get(r_name)
                        if (
                            r_mask_reg is not None
                            and surf_z >= 0.012
                            and getattr(r_mask_reg, "shape", None) == ws_clean.shape
                        ):
                            z_min_rec = max(0.010, surf_z - 0.010)
                            elev_m = r_mask_reg & ws_clean & (pts_b[..., 2] >= z_min_rec)
                            if int(np.sum(elev_m)) >= 80:
                                r_mask_reg = elev_m
                        reg_r = self._es_bridge.register_receptacle(
                            str(r_name),
                            mode="container" if is_cont else "surface",
                            center_world_xyz_m=[float(c_xy[0]), float(c_xy[1]), surf_z],
                            half_extents_xy_m=[hx, hy],
                            floor_z_m=surf_z,
                            rim_z_m=rim_z,
                            support_plane_z_m=0.0,
                            entity_id=f"rec_{r_name}",
                            wall_peel_m=0.018 if is_cont else 0.008,
                            mask_bool_hw=r_mask_reg if (r_mask_reg is not None and int(np.sum(r_mask_reg)) >= 80) else None,
                            camera_id="main" if (r_mask_reg is not None and int(np.sum(r_mask_reg)) >= 80) else None,
                            polygon_xy_m=poly_xy,
                            union_with_bounds=False,
                            expand_footprint=True,
                            cursor=ingest_cur,
                        )
                        if reg_r.get("status") == "ok":
                            self._es_registered_receptacles.add(str(r_name))
                            self._es_registered_rec_half_extents[str(r_name)] = (
                                max(hx, prev_he[0]) if prev_he else hx,
                                max(hy, prev_he[1]) if prev_he else hy,
                            )
                    except Exception:
                        pass

            # Pillar 1 + ES v4.1: Post-place `SceneStateDiff` + signed ROI + whole-cavity `verify_relocation`
            scene_delta_out: dict[str, Any] | None = None
            if (
                self._es_pending_place is not None
                and (not arm_occluding_table)
                and (not gripper_holding)
            ):
                pend = self._es_pending_place
                b_cur = pend.get("before_cursor")
                pinned_cur = pend.get("pinned_cursor")
                p_tid = str(pend.get("track_id") or "")
                src_xyz = list(pend.get("src_xyz") or [0.0, 0.0, 0.03])
                drop_xy = list(pend.get("drop_xy") or [0.0, 0.0])
                try:
                    diff_d = self._es_bridge.compute_scene_delta(before_cursor=b_cur, after_cursor=ingest_cur)
                    ent_d = (diff_d.get("entity_deltas") or {}).get(p_tid) or {}
                    delta_cls = str(ent_d.get("delta_class", "unknown"))
                    src_roi = self._es_bridge.assess_local_roi_change(
                        roi_center_xyz_m=src_xyz, radius_m=0.045, before_cursor=b_cur, after_cursor=ingest_cur
                    )
                    dst_surf_z = 0.015
                    tgt_rec_name: str | None = None
                    for r_k, r_info in (obs.get("receptacles") or {}).items():
                        mn, mx = r_info.get("min_xy") or [0, 0], r_info.get("max_xy") or [0, 0]
                        if (float(mn[0]) - 0.03 <= drop_xy[0] <= float(mx[0]) + 0.03) and (
                            float(mn[1]) - 0.03 <= drop_xy[1] <= float(mx[1]) + 0.03
                        ):
                            dst_surf_z = float(r_info.get("surface_z_m", 0.015))
                            tgt_rec_name = str(r_k)
                            break
                    dst_roi = self._es_bridge.assess_local_roi_change(
                        roi_center_xyz_m=[drop_xy[0], drop_xy[1], dst_surf_z + 0.025],
                        radius_m=0.055,
                        before_cursor=b_cur,
                        after_cursor=ingest_cur,
                    )
                    whole_cavity_verified = False
                    whole_cavity_decision = "unavailable"
                    added_volume_cm3: float | None = None
                    cross_id_match: str | None = None
                    if (
                        tgt_rec_name is not None
                        and tgt_rec_name in self._es_registered_receptacles
                        and hasattr(self._es_bridge, "verify_relocation")
                    ):
                        try:
                            rel_v = self._es_bridge.verify_relocation(
                                p_tid,
                                region_id=tgt_rec_name,
                                target_xyz_m=[drop_xy[0], drop_xy[1], dst_surf_z + 0.025],
                                before_cursor=b_cur,
                                cursor=ingest_cur,
                                min_added_volume_cm3=2.5,
                                allow_cross_id_association=True,
                                robot_link_capsules_world=arm_caps,
                            )
                            whole_cavity_decision = str(rel_v.get("decision", "unknown"))
                            whole_cavity_verified = whole_cavity_decision == "verified"
                            if rel_v.get("added_volume_cm3") is not None:
                                added_volume_cm3 = round(float(rel_v["added_volume_cm3"]), 3)
                            if rel_v.get("matched_entity_id"):
                                cross_id_match = str(rel_v["matched_entity_id"])
                        except Exception:
                            pass
                    vis_match = next(
                        (
                            o
                            for o in (obs.get("objects") or ())
                            if str(o.get("track_id")) == p_tid
                            and (tgt_rec_name is None or str(o.get("current_zone")) == str(tgt_rec_name))
                            and math.hypot(float(o["center_xyz"][0]) - drop_xy[0], float(o["center_xyz"][1]) - drop_xy[1]) <= 0.14
                        ),
                        None,
                    )
                    relocated_vis = vis_match is not None
                    if relocated_vis and vis_match is not None:
                        try:
                            self._es_bridge.mark_entity_relocated(
                                p_tid,
                                vis_match["center_xyz"],
                                verify=True,
                                region_id=tgt_rec_name if tgt_rec_name in self._es_registered_receptacles else None,
                                before_cursor=b_cur,
                                whole_cavity_verify=whole_cavity_verified,
                                robot_link_capsules_world=arm_caps,
                            )
                        except Exception:
                            pass
                    src_geom_ok = src_roi.get("geometric_change_confirmed")
                    src_vol_dir = src_roi.get("volume_change_direction")
                    dst_geom_ok = dst_roi.get("geometric_change_confirmed")
                    dst_vol_dir = dst_roi.get("volume_change_direction")
                    src_roi_vacated = (
                        str(src_roi.get("decision")) == "changed"
                        and str(src_roi.get("after_visibility")) in ("visible", "partial")
                        and (
                            src_geom_ok is not False
                            and str(src_vol_dir or "") != "appearance_only_jitter"
                        )
                    )
                    src_vacated = (delta_cls in ("disappeared_observed_free", "translated")) or src_roi_vacated
                    dst_added_confirmed = (
                        (
                            str(dst_roi.get("decision")) == "changed"
                            and (dst_geom_ok is True)
                            and str(dst_vol_dir or "") in ("added_or_raised", "geometric_rearranged")
                        )
                        or whole_cavity_verified
                    )
                    scene_delta_out = {
                        "evidencescene_version": str(self._es_bridge.version),
                        "pending_track_id": p_tid,
                        "delta_class": delta_cls,
                        "source_vacated_verified": bool(src_vacated),
                        "source_roi_decision": str(src_roi.get("decision", "unknown")),
                        "source_after_visibility": str(src_roi.get("after_visibility", "unknown")),
                        "source_signed_height_delta_m": src_roi.get("signed_height_delta_m"),
                        "source_volume_change_direction": src_vol_dir,
                        "source_geometric_change_confirmed": src_geom_ok,
                        "destination_roi_decision": str(dst_roi.get("decision", "unknown")),
                        "destination_visibility": str(dst_roi.get("after_visibility", "unknown")),
                        "destination_signed_height_delta_m": dst_roi.get("signed_height_delta_m"),
                        "destination_volume_change_direction": dst_vol_dir,
                        "destination_geometric_change_confirmed": dst_geom_ok,
                        "destination_added_confirmed": bool(dst_added_confirmed),
                        "whole_cavity_verified": bool(whole_cavity_verified),
                        "whole_cavity_decision": whole_cavity_decision,
                        "added_volume_cm3": added_volume_cm3,
                        "cross_id_matched_entity_id": cross_id_match,
                        "relocated_verified": bool(relocated_vis),
                        "changed_entity_ids": list(diff_d.get("changed_entity_ids") or ()),
                        "unobserved_entity_ids": list(diff_d.get("unobserved_entity_ids") or ()),
                    }
                except Exception:
                    scene_delta_out = None
                finally:
                    if pinned_cur is not None:
                        try:
                            self._es_bridge.unpin_cursor(cursor=pinned_cur)
                        except Exception:
                            pass
                self._es_pending_place = None
            self._es_last_scene_delta = scene_delta_out
            if scene_delta_out is not None:
                obs["scene_delta"] = scene_delta_out

            # ES v4.1 Part A: Collision-free interior `propose_drop_slots` + Pillar 2 swept-clearance ranking
            if not arm_occluding_table:
                for r_name, r_info in (obs.get("receptacles") or {}).items():
                    slots = list(r_info.get("free_drop_slots_xy") or [])
                    yaws = list(r_info.get("free_drop_yaws_rad") or [])
                    surf_z = float(r_info.get("surface_z_m", 0.015))
                    rim_z = float(r_info.get("rim_z_m", surf_z))
                    is_cont = (rim_z - surf_z) >= 0.025
                    if r_name in self._es_registered_receptacles and hasattr(self._es_bridge, "propose_drop_slots"):
                        try:
                            # ES v4.6 (`es-wd0` + `es-n91`): native 3-tier progressive drop-slot fallback
                            # (`bare_surface` -> anti-overhang `tight_bare_fallback` -> `stacked_fallback`)
                            # with host reach bounds & radial reach circles!
                            allow_stack = bool(float(r_info.get("pile_max_height_m", 0.0)) >= 0.025)
                            es_slots_res = self._es_bridge.propose_drop_slots(
                                str(r_name),
                                item_footprint_xy_m=[0.055, 0.055],
                                max_slots=4,
                                min_wall_margin_m=0.045 if (rim_z - surf_z) >= 0.045 else (0.022 if is_cont else 0.012),
                                min_clearance_m=0.015,
                                allow_stable_stacking=allow_stack,
                                packing_mode="auto",
                                allow_tight_fallback=True,
                                reachable_xy_bounds_m=list(self._drop_slot_bounds),
                                reachable_circles_xy_m=self._reachable_circles_xy_m,
                                robot_link_capsules_world=arm_caps,
                                cursor=ingest_cur,
                            )
                            es_raw_slots = es_slots_res.get("slots") or []
                            if es_slots_res.get("decision") == "ok" and es_raw_slots:
                                mn_r = r_info.get("min_xy") or [0.0, 0.0]
                                mx_r = r_info.get("max_xy") or [0.0, 0.0]
                                wall_in = 0.038 if (rim_z - surf_z) >= 0.045 else 0.008
                                tiers_xy: dict[str, list[list[float]]] = {
                                    "bare_surface": [],
                                    "tight_bare_fallback": [],
                                    "stacked_fallback": [],
                                }
                                slot_tiers: list[str] = []
                                for sl in es_raw_slots:
                                    c_sl = sl.get("center_xyz_m") or sl.get("drop_xyz_m") or sl.get("xy_m")
                                    if c_sl is None or len(c_sl) < 2:
                                        continue
                                    sx_e, sy_e = float(c_sl[0]), float(c_sl[1])
                                    if not (
                                        (float(mn_r[0]) + wall_in <= sx_e <= float(mx_r[0]) - wall_in)
                                        and (float(mn_r[1]) + wall_in <= sy_e <= float(mx_r[1]) - wall_in)
                                    ):
                                        continue
                                    tier = str(sl.get("slot_tier") or (
                                        "stacked_fallback"
                                        if allow_stack and (bool(sl.get("stacked")) or (len(c_sl) >= 3 and float(c_sl[2]) > surf_z + 0.025))
                                        else "bare_surface"
                                    ))
                                    tiers_xy.setdefault(tier, []).append([round(sx_e, 4), round(sy_e, 4)])
                                    slot_tiers.append(tier)
                                bare_ordered_xy = tiers_xy["bare_surface"] + tiers_xy["tight_bare_fallback"]
                                stacked_es_xy = tiers_xy["stacked_fallback"]
                                es_xy_list = bare_ordered_xy + stacked_es_xy
                                if es_xy_list:
                                    r_info["es41_drop_slots"] = es_xy_list
                                    r_info["es44_slot_tiers"] = slot_tiers

                                    def _nearest_yaw(sx_q: float, sy_q: float) -> float:
                                        if not slots or not yaws:
                                            return 0.0
                                        best_i = min(
                                            range(min(len(slots), len(yaws))),
                                            key=lambda idx: math.hypot(float(slots[idx][0]) - sx_q, float(slots[idx][1]) - sy_q),
                                        )
                                        return float(yaws[best_i])

                                    promote_bare = bool(
                                        bare_ordered_xy
                                        and (float(r_info.get("pile_max_height_m", 0.0)) >= 0.018 or is_cont)
                                    )
                                    ordered_src = (
                                        [(s, _nearest_yaw(s[0], s[1])) for s in bare_ordered_xy]
                                        + [(s, float(yaws[i]) if i < len(yaws) else 0.0) for i, s in enumerate(slots)]
                                        if promote_bare
                                        else [(s, float(yaws[i]) if i < len(yaws) else 0.0) for i, s in enumerate(slots)]
                                        + [(s, _nearest_yaw(s[0], s[1])) for s in bare_ordered_xy]
                                    ) + [(s, _nearest_yaw(s[0], s[1])) for s in stacked_es_xy]
                                    merged_slots: list[list[float]] = []
                                    merged_yaws: list[float] = []
                                    for cand_s, cand_y in ordered_src:
                                        if all(math.hypot(cand_s[0] - ms[0], cand_s[1] - ms[1]) > 0.018 for ms in merged_slots):
                                            merged_slots.append(cand_s)
                                            merged_yaws.append(cand_y)
                                    slots, yaws = merged_slots[:6], merged_yaws[:6]
                                    r_info["free_drop_slots_xy"] = slots
                                    r_info["free_drop_yaws_rad"] = yaws
                        except Exception:
                            pass
                    if len(slots) < 2 or float(r_info.get("pile_max_height_m", 0.0)) < 0.015:
                        continue
                    z_hi_s = max(rim_z + 0.08, surf_z + 0.10)
                    z_lo_s = max(rim_z + 0.015, surf_z + 0.030)
                    rank_prio = {"clear": 0, "unknown": 1, "unavailable": 1, "blocked": 2}
                    scored_idx: list[tuple[int, int]] = []
                    for si in range(min(3, len(slots))):
                        sx, sy = float(slots[si][0]), float(slots[si][1])
                        sw = self.check_swept_clearance(
                            [[sx, sy, z_hi_s], [sx, sy, z_lo_s]],
                            tool_radius_m=0.022,
                            tool_length_m=0.065,
                            exclude_track_ids=(f"rec_{r_name}",),
                            safety_margin_m=0.006,
                        )
                        scored_idx.append((rank_prio.get(str(sw.get("decision")), 1), si))
                    if scored_idx and scored_idx[0][0] == 2:
                        best_p, best_si = min(scored_idx, key=lambda pair: (pair[0], pair[1]))
                        if best_p < 2 and best_si > 0:
                            slots[0], slots[best_si] = slots[best_si], slots[0]
                            if best_si < len(yaws):
                                yaws[0], yaws[best_si] = yaws[best_si], yaws[0]
                            r_info["free_drop_slots_xy"] = slots
                            r_info["free_drop_yaws_rad"] = yaws

            # ES v4.4 (es-2j2 + es-8o4): Direct 3D grasp synthesis + reach-aware 6-DoF approach cones
            # + tall-object parallax correction + two-finger neighbor clearance + jaw-width guard
            if (not arm_occluding_table) and (not gripper_holding) and hasattr(self._es_bridge, "query_entity_affordances"):
                for obj in (obs.get("objects") or ())[:12]:
                    tid_o = str(obj.get("track_id") or "")
                    c_o = obj.get("center_xyz")
                    if not tid_o or c_o is None or len(c_o) < 3:
                        continue
                    try:
                        aff_kw: dict[str, Any] = {
                            "intent": "grasp",
                            "seed_world_xyz_m": (float(c_o[0]), float(c_o[1]), float(c_o[2])),
                            "max_jaw_width_m": self._max_jaw_width_m,
                            "finger_thickness_m": 0.014,
                            "check_neighbor_clearance": True,
                            "parallax_correction": True,
                            "robot_link_capsules_world": arm_caps,
                            "cursor": ingest_cur,
                        }
                        if self._reach_base_xy_m is not None and self._reach_vertical_max_m is not None:
                            aff_kw.update(
                                {
                                    "base_xy_m": list(self._reach_base_xy_m),
                                    "r_vertical_max_m": float(self._reach_vertical_max_m),
                                    "max_approach_tilt_rad": float(self._reach_max_tilt_rad),
                                    "open_jaw_span_m": float(self._max_jaw_width_m),
                                    "finger_pad_length_m": 0.045,
                                    "wrist_to_tcp_m": float(self._wrist_to_tcp_m),
                                }
                            )
                            if self._reach_support_plane_z_m is not None:
                                aff_kw["support_plane_z_m"] = float(self._reach_support_plane_z_m)
                        if self._preferred_reach_range_m is not None:
                            aff_kw.setdefault("base_xy_m", list(self._reach_base_xy_m or (0.0, 0.0)))
                            aff_kw["preferred_reach_range_m"] = list(self._preferred_reach_range_m)
                        aff = self._es_bridge.query_entity_affordances(tid_o, **aff_kw)
                        obj["ungraspable_exceeds_jaw_width"] = bool(aff.get("ungraspable_exceeds_jaw_width", False))
                        es_props_out: list[dict[str, Any]] = []
                        for prop in (aff.get("proposals") or ()):
                            nc_dec = str(prop.get("neighbor_clearance_decision", "unchecked"))
                            if nc_dec == "blocked":
                                continue
                            g_xyz = prop.get("grasp_xyz_m")
                            g_pose = prop.get("grasp_pose_4x4")
                            if g_xyz is None or len(g_xyz) < 3:
                                continue
                            reach_mode = str(prop.get("reach_mode") or "vertical_center")
                            aff_type = str(prop.get("affordance_type", "grasp_body"))
                            g_mode = str(prop.get("grasp_mode") or "")
                            is_rim_prop = aff_type == "grasp_rim" or g_mode == "rim_pinch"
                            gx, gy, gz = float(g_xyz[0]), float(g_xyz[1]), float(g_xyz[2])
                            max_prop_dist = (
                                0.16
                                if (reach_mode in ("vertical_proximal", "tilted_approach") or is_rim_prop)
                                else 0.065
                            )
                            if math.hypot(gx - float(c_o[0]), gy - float(c_o[1])) > max_prop_dist:
                                continue
                            prop_yaw = float(obj.get("grasp_yaw_rad", 0.0))
                            if isinstance(g_pose, (list, tuple)) and len(g_pose) >= 3:
                                # Canonical `plus_z_approach_plus_x_jaw`: column 0 is jaw closing axis `(jx, jy)` in world XY.
                                # LADDER hosts define `yaw_rad=0` with jaw closing along `+Y`: `(-sin(yaw), cos(yaw)) = (jx, jy)`,
                                # so `yaw_rad = atan2(-jx, jy)` (90 deg rotation from atan2(jy, jx)).
                                jx = float(g_pose[0][0])
                                jy = float(g_pose[1][0])
                                if math.hypot(jx, jy) > 1e-4:
                                    prop_yaw = math.atan2(-jx, jy)
                                    while prop_yaw > math.pi / 2.0:
                                        prop_yaw -= math.pi
                                    while prop_yaw < -math.pi / 2.0:
                                        prop_yaw += math.pi
                            p_rec: dict[str, Any] = {
                                # Preserve `obj["grasp_xyz"][2]` (`z_top`) so host `z_offset_m` never double-subtracts
                                # from ES's mid-body `grasp_xyz_m[2]`, while exposing ES's collision-free `(gx, gy, yaw)`.
                                "grasp_xyz": [round(gx, 4), round(gy, 4), round(float(obj["grasp_xyz"][2]), 4)],
                                "es_mid_z_m": round(gz, 4),
                                "es_top_surface_z_m": (
                                    round(float(prop["top_surface_z_m"]), 4)
                                    if prop.get("top_surface_z_m") is not None
                                    else None
                                ),
                                "yaw_rad": round(prop_yaw, 4),
                                "affordance_type": aff_type,
                                "grasp_mode": g_mode,
                                "neighbor_clearance_decision": nc_dec,
                                "reach_mode": reach_mode,
                                "parallax_corrected": bool(prop.get("parallax_corrected", False)),
                            }
                            if g_pose is not None:
                                p_rec["grasp_pose_4x4"] = g_pose
                            if prop.get("pregrasp_pose_4x4") is not None:
                                p_rec["pregrasp_pose_4x4"] = prop["pregrasp_pose_4x4"]
                            if prop.get("support_clearance_m") is not None:
                                p_rec["support_clearance_m"] = round(float(prop["support_clearance_m"]), 5)
                            es_props_out.append(p_rec)
                            if len(es_props_out) >= 3:
                                break
                        if es_props_out:
                            obj["es41_grasp_proposals"] = es_props_out
                            if es_props_out[0]["neighbor_clearance_decision"] == "clear":
                                obj["es41_best_clear_yaw_rad"] = es_props_out[0]["yaw_rad"]
                            # Promote ES v4.11+ certified hollow-container `grasp_rim` / `rim_pinch` affordance
                            # (respects robot-declared `preferred_reach_range_m` and neighbor clearance).
                            top_p = es_props_out[0]
                            if (
                                str(top_p.get("affordance_type") or "") == "grasp_rim"
                                or str(top_p.get("grasp_mode") or "") == "rim_pinch"
                            ):
                                rx_g, ry_g = float(top_p["grasp_xyz"][0]), float(top_p["grasp_xyz"][1])
                                obj["grasp_xyz"] = [round(rx_g, 4), round(ry_g, 4), round(float(obj["grasp_xyz"][2]), 4)]
                                obj["grasp_yaw_rad"] = float(top_p["yaw_rad"])
                                obj["grasp_offset_xy_m"] = [
                                    round(rx_g - float(c_o[0]), 4),
                                    round(ry_g - float(c_o[1]), 4),
                                ]
                            # ES v4.4 reach-constrained grasp promotion: when host declares `reach_vertical_max_m`
                            # and the object's grasp point exceeds vertical wrist reach, promote ES's certified
                            # `vertical_proximal` (zero-tilt proximal handle) or table-safe `tilted_approach` 6-DoF pose!
                            if self._reach_base_xy_m is not None and self._reach_vertical_max_m is not None:
                                cur_g = obj.get("grasp_xyz") or c_o
                                r_cur = math.hypot(
                                    float(cur_g[0]) - self._reach_base_xy_m[0],
                                    float(cur_g[1]) - self._reach_base_xy_m[1],
                                )
                                if r_cur > self._reach_vertical_max_m:
                                    reach_prop = next(
                                        (p for p in es_props_out if p["reach_mode"] == "vertical_proximal"),
                                        None,
                                    ) or next(
                                        (p for p in es_props_out if p["reach_mode"] == "tilted_approach"),
                                        None,
                                    )
                                    if reach_prop is not None:
                                        rx_g, ry_g = float(reach_prop["grasp_xyz"][0]), float(reach_prop["grasp_xyz"][1])
                                        obj["grasp_xyz"] = [round(rx_g, 4), round(ry_g, 4), round(float(obj["grasp_xyz"][2]), 4)]
                                        obj["grasp_yaw_rad"] = float(reach_prop["yaw_rad"])
                                        obj["grasp_offset_xy_m"] = [
                                            round(rx_g - float(c_o[0]), 4),
                                            round(ry_g - float(c_o[1]), 4),
                                        ]
                                        obj["reach_mode"] = str(reach_prop["reach_mode"])
                                        if reach_prop["reach_mode"] == "tilted_approach" and reach_prop.get("grasp_pose_4x4") is not None:
                                            obj["es44_grasp_pose_4x4"] = reach_prop["grasp_pose_4x4"]
                                            if reach_prop.get("pregrasp_pose_4x4") is not None:
                                                obj["es44_pregrasp_pose_4x4"] = reach_prop["pregrasp_pose_4x4"]
                                            if reach_prop.get("support_clearance_m") is not None:
                                                obj["es44_support_clearance_m"] = reach_prop["support_clearance_m"]
                    except Exception:
                        pass

        return obs

    def track_step_fast_substep(
        self,
        *,
        rgb: Any,
        depth_m: Any,
        intrinsics: Any,
        base_from_camera: Any,
        eef_pose: Any,
        target_track_id: str | None = None,
        camera_id: str = "main",
        roi_radius_m: float = 0.16,
        stride: int = 4,
    ) -> dict[str, Any]:
        """Run `<2 ms` ES v4.1 Part B `track_step_fast` during pick/place sub-steps for early slip/knock detection."""
        if (
            (not self._es_v4_enabled)
            or self._es_bridge is None
            or (not hasattr(self._es_bridge, "track_step_fast"))
            or rgb is None
            or depth_m is None
            or intrinsics is None
            or base_from_camera is None
        ):
            return {"status": "unavailable", "reason": "es41_track_step_fast_unavailable"}
        np = self._np
        try:
            img_u8 = np.asarray(rgb, dtype=np.uint8)
            dep_f32 = np.asarray(depth_m, dtype=np.float32)
            if dep_f32.ndim == 3:
                dep_f32 = dep_f32[..., 0]
            dep_fill = np.nan if self._far_plane_is_free_space else 0.0
            dep_f32 = np.where(np.isfinite(dep_f32) & (dep_f32 > 0.04) & (dep_f32 < self._max_depth_m), dep_f32, dep_fill).astype(
                np.float32
            )
            K = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
            T_bc = np.asarray(base_from_camera, dtype=np.float64).reshape(4, 4)
            h_px, w_px = dep_f32.shape[:2]
            fovy = math.degrees(2.0 * math.atan(0.5 * h_px / max(1.0, float(K[1, 1]))))
            frame = CalibratedRGBDFrame(
                camera_id=str(camera_id),
                rgb_u8=img_u8,
                depth_m=dep_f32,
                intrinsics_3x3=K,
                world_from_camera_4x4=T_bc,
                mount="fixed_world",
                fovy_deg=fovy,
                aspect=round(w_px / max(1.0, float(h_px)), 4),
                far_plane_is_free_space=self._far_plane_is_free_space,
            )
            eef_mat = np.asarray(eef_pose, dtype=np.float64).reshape(4, 4)
            tip_xyz = eef_mat[:3, 3] + np.array([0.0, 0.0, -float(self._tool_offset_m)], dtype=np.float64)
            arm_caps: list[dict[str, Any]] | None = None
            if np.all(np.isfinite(tip_xyz)):
                arm_caps = [
                    {
                        "p0_xyz_m": [float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2]) + 0.045],
                        "p1_xyz_m": [float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2]) + 0.22],
                        "radius_m": 0.042,
                    }
                ]
            self._es_obs_ns += 50_000_000
            res = self._es_bridge.track_step_fast(
                [frame],
                clock_id="simpler-step",
                observation_ns=int(self._es_obs_ns),
                entity_ids=[str(target_track_id)] if target_track_id else None,
                effector_poses_world={"gripper": eef_mat},
                robot_link_capsules_world=arm_caps,
                roi_radius_m=float(roi_radius_m),
                stride=max(1, int(stride)),
                retain_frames=False,
                detect_intruders=False,
            )
            if not isinstance(res, Mapping) or res.get("status") != "ok":
                return {"status": "unavailable", "reason": str((res or {}).get("reason", "track_failed"))}
            # CRITICAL: Do NOT overwrite `self._es_last_cursor` with `res["cursor"]` from a mid-motion
            # `retain_frames=False` sub-step track! `_es_last_cursor` must stay pinned to the last clear-view
            # full `ingest_bundle` cursor so `notify_pick_executed` preserves the pre-pick `before_cursor` for
            # `compute_scene_delta`, `assess_local_roi_change`, and `verify_relocation`.
            tracked_map = res.get("tracked_entities") or {}
            t_info = tracked_map.get(str(target_track_id)) if target_track_id else None
            ev_list = list(res.get("events") or ())
            ev_types = [str(e.get("event_type", "")) for e in ev_list if isinstance(e, Mapping)]
            return {
                "status": "ok",
                "target_track_id": target_track_id,
                "target_center_xyz": (list(t_info["center_xyz_m"]) if isinstance(t_info, Mapping) and t_info.get("center_xyz_m") else None),
                "displacement_m": float(t_info.get("displacement_m", 0.0)) if isinstance(t_info, Mapping) else 0.0,
                "target_state": str(t_info.get("state", "unknown")) if isinstance(t_info, Mapping) else "unknown",
                "events": ev_types,
                "mid_flight_drop": any(et in ("dropped", "mid_flight_drop", "unexpected_displacement") for et in ev_types),
                "latency_ms": float(res.get("latency_ms", 0.0)),
            }
        except Exception as exc:
            return {"status": "unavailable", "reason": f"track_step_fast_exc:{exc}"}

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
        dense_table_depth: bool | None = None,
    ) -> dict[str, Any]:
        np = self._np
        cv2 = self._cv2
        if dense_table_depth is None:
            dense_table_depth = float(np.mean(ws_clean)) >= 0.25

        # 1. Segment planar receptacles with episode-persistent observed 2D convex-hull geometry
        # so foreground objects placed onto a static receptacle never split or shrink its support boundary.
        receptacles: dict[str, dict[str, Any]] = {}
        rec_hulls_mm: dict[str, Any] = {}
        parsed_for_packing = parse_ladder_instruction(instruction, open_vocab=open_vocab)
        all_rec_keys = list(dict.fromkeys(list(rec_masks.keys()) + list(self._receptacle_hull_pts.keys())))
        for r_name in all_rec_keys:
            r_mask = rec_masks.get(r_name)
            if r_mask is not None:
                n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(r_mask.astype(np.uint8))
                raw_ccs = [i for i in range(1, n_cc) if int(stats[i, cv2.CC_STAT_AREA]) >= 250]
                if len(raw_ccs) > 1 and labels is not None:
                    # Keep only connected components spatially coherent with the primary receptacle blob
                    # (or its initial observed centroid) so stray SAM2 fragments cannot stretch the hull.
                    anchor_xy = self._receptacle_init_ctr.get(r_name)
                    if anchor_xy is None:
                        main_cc = max(raw_ccs, key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]))
                        anchor_xy = np.median(pts_b[labels == main_cc, :2], axis=0)
                    valid_ccs = []
                    for ci in raw_ccs:
                        c_xy = np.median(pts_b[labels == ci, :2], axis=0)
                        if float(np.hypot(c_xy[0] - anchor_xy[0], c_xy[1] - anchor_xy[1])) <= 0.16:
                            valid_ccs.append(ci)
                    if not valid_ccs:
                        valid_ccs = [max(raw_ccs, key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]))]
                else:
                    valid_ccs = raw_ccs
                total_rec_px = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in valid_ccs)
            else:
                valid_ccs = []
                total_rec_px = 0
                labels = None
            has_mem = r_name in self._receptacle_hull_pts
            if total_rec_px >= 900 or (open_vocab and total_rec_px >= 450) or has_mem:
                cur_top_z = 0.005
                cur_rim_z = 0.005
                r_pts_cur: Any = None
                if valid_ccs and labels is not None:
                    union_mask = np.isin(labels, valid_ccs)
                    r_pts_cur = pts_b[union_mask, :3]
                    cur_p25_z = float(np.percentile(r_pts_cur[:, 2], 25))
                    cur_med_z = float(np.median(r_pts_cur[:, 2]))
                    cur_rim_z = float(np.percentile(r_pts_cur[:, 2], 95))
                    # Walled receptacles (e.g. pot, pan, bin) have a raised rim above their interior floor;
                    # use interior lower quartile as support surface Z while exposing `rim_z_m` for clearance.
                    cur_top_z = cur_p25_z if (cur_rim_z - cur_p25_z) >= 0.014 else cur_med_z
                    if (not arm_occluding_table) and (not gripper_holding) and total_rec_px >= (450 if open_vocab else 600):
                        cur_xy = r_pts_cur[:, :2]
                        lo_c = np.percentile(cur_xy, 1.5, axis=0)
                        hi_c = np.percentile(cur_xy, 98.5, axis=0)
                        inlier_m = (
                            (cur_xy[:, 0] >= lo_c[0])
                            & (cur_xy[:, 0] <= hi_c[0])
                            & (cur_xy[:, 1] >= lo_c[1])
                            & (cur_xy[:, 1] <= hi_c[1])
                        )
                        inlier_pts = r_pts_cur[inlier_m]
                        inlier_xy = inlier_pts[:, :2]
                        elev_on_rec = int(
                            np.sum(
                                ws_clean
                                & (pts_b[..., 0] >= float(lo_c[0]))
                                & (pts_b[..., 0] <= float(hi_c[0]))
                                & (pts_b[..., 1] >= float(lo_c[1]))
                                & (pts_b[..., 1] <= float(hi_c[1]))
                                & (pts_b[..., 2] > max(cur_top_z + 0.015, cur_rim_z + 0.010))
                            )
                        )
                        # Monotonically self-heal occluded bare receptacle surfaces as items are removed,
                        # anchored strictly to the initial observed centroid & radius (never compounding
                        # `1.35^k` across frames) and elevation-filtered against tabletop shadows/adjacent items.
                        if has_mem and len(inlier_xy) >= 50:
                            init_ctr = self._receptacle_init_ctr.get(r_name)
                            init_rad = float(self._receptacle_init_rad.get(r_name, 0.12))
                            if init_ctr is None:
                                prev_min = np.min(self._receptacle_hull_pts[r_name], axis=0)
                                prev_max = np.max(self._receptacle_hull_pts[r_name], axis=0)
                                init_ctr = 0.5 * (prev_min + prev_max)
                                init_rad = float(0.5 * np.max(prev_max - prev_min))
                            init_surf = float(self._receptacle_surface_z.get(r_name, cur_top_z))
                            init_rim = float(self._receptacle_rim_z.get(r_name, cur_rim_z))
                            is_flat_mem = (init_rim - init_surf) < 0.014
                            is_tall_mem = (init_rim - init_surf) >= 0.05
                            max_merge_r = (
                                max(0.105, min(0.165, 1.05 * init_rad))
                                if not is_tall_mem
                                else max(0.125, min(0.175, 1.06 * init_rad))
                            )
                            rad_keep = (
                                np.hypot(inlier_xy[:, 0] - float(init_ctr[0]), inlier_xy[:, 1] - float(init_ctr[1]))
                                <= max_merge_r
                            )
                            if is_tall_mem:
                                # Tall walled container: keep elevated container structure, reject bare table shadows
                                rad_keep = rad_keep & (inlier_pts[:, 2] >= max(0.018, init_surf - 0.015))
                            elif is_flat_mem:
                                # Flat receptacle: reject bare-tabletop bleed (when raised) & elevated adjacent items
                                if init_surf >= 0.012:
                                    rad_keep = rad_keep & (inlier_pts[:, 2] >= max(0.010, init_surf - 0.010))
                                rad_keep = rad_keep & (inlier_pts[:, 2] <= init_surf + 0.028)
                            else:
                                # Medium-rim receptacle (0.014 <= rim-surf < 0.05, e.g. ceramic/rimmed plates):
                                # reject BOTH bare-tabletop SAM2 bleed below the plate AND tall objects above its rim!
                                if init_surf >= 0.012:
                                    rad_keep = rad_keep & (inlier_pts[:, 2] >= max(0.010, init_surf - 0.010))
                                rad_keep = rad_keep & (inlier_pts[:, 2] <= init_rim + 0.018)
                            inlier_xy = inlier_xy[rad_keep]
                        if len(inlier_xy) >= 50 and (not has_mem or elev_on_rec < 280 or open_vocab):
                            merged_xy = (
                                np.vstack([self._receptacle_hull_pts[r_name], inlier_xy])
                                if has_mem
                                else inlier_xy
                            )
                            h_idx = cv2.convexHull((merged_xy * 1000.0).astype(np.float32))
                            new_hull = (h_idx.reshape(-1, 2) / 1000.0).astype(np.float64)
                            self._receptacle_hull_pts[r_name] = new_hull
                            if not has_mem:
                                h_min = np.min(new_hull, axis=0)
                                h_max = np.max(new_hull, axis=0)
                                self._receptacle_init_ctr[r_name] = 0.5 * (h_min + h_max)
                                self._receptacle_init_rad[r_name] = float(0.5 * np.max(h_max - h_min))
                            if (not has_mem) or elev_on_rec < 280:
                                self._receptacle_surface_z[r_name] = cur_top_z
                                self._receptacle_rim_z[r_name] = cur_rim_z
                hull_xy_m = self._receptacle_hull_pts.get(r_name)
                if hull_xy_m is None and r_pts_cur is not None:
                    hull_xy_m = r_pts_cur[:, :2]
                if hull_xy_m is None or len(hull_xy_m) < 3:
                    continue
                top_z = float(self._receptacle_surface_z.get(r_name, cur_top_z if valid_ccs else 0.005))
                rim_z = float(self._receptacle_rim_z.get(r_name, max(top_z, cur_rim_z if valid_ccs else top_z)))
                min_xy = np.min(hull_xy_m, axis=0)
                max_xy = np.max(hull_xy_m, axis=0)
                center_xy = 0.5 * (min_xy + max_xy)
                span_xy = max_xy - min_xy
                radius_m = float(0.5 * np.mean(span_xy))
                hull_mm = cv2.convexHull((hull_xy_m * 1000.0).astype(np.float32))
                rec_hulls_mm[r_name] = hull_mm

                is_tall_walled_rec = (rim_z - top_z) >= 0.05
                if r_mask is not None and (rim_z - top_z) >= 0.014:
                    dil_wall = cv2.dilate(r_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
                    bare_wall_mask = dil_wall & (pts_b[..., 2] <= rim_z + 0.008)
                else:
                    bare_wall_mask = np.zeros(ws_clean.shape, dtype=bool)
                if is_tall_walled_rec:
                    # For tall walled open containers (e.g., bins/deep bowls), exclude the container's own
                    # outer walls from occupancy so drop slots stay centered cleanly inside the open mouth.
                    inset_x = min(0.045, 0.25 * float(span_xy[0]))
                    inset_y = min(0.045, 0.25 * float(span_xy[1]))
                    elev_box = (
                        ws_clean
                        & (~bare_wall_mask)
                        & (pts_b[..., 0] >= min_xy[0] + inset_x)
                        & (pts_b[..., 0] <= max_xy[0] - inset_x)
                        & (pts_b[..., 1] >= min_xy[1] + inset_y)
                        & (pts_b[..., 1] <= max_xy[1] - inset_y)
                        & (pts_b[..., 2] > top_z + 0.015)
                        & (pts_b[..., 2] < rim_z - 0.012)
                    )
                else:
                    elev_box = (
                        ws_clean
                        & (~bare_wall_mask)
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
                    stride_occ = max(1, len(occ_pts) // 600)
                    occ_pts = occ_pts[::stride_occ]
                    occ_z = occ_z[::stride_occ]

                xs_grid = np.linspace(float(min_xy[0]) + 0.015, float(max_xy[0]) - 0.015, 11)
                ys_grid = np.linspace(float(min_xy[1]) + 0.015, float(max_xy[1]) - 0.015, 11)
                if is_tall_walled_rec:
                    min_half_span = float(0.5 * min(float(span_xy[0]), float(span_xy[1])))
                    pref_margin_mm = min(55.0, max(35.0, 420.0 * min_half_span))
                    fb_margin_mm = min(38.0, max(24.0, 300.0 * min_half_span))
                else:
                    pref_margin_mm = (
                        min(35.0, max(12.0, 260.0 * radius_m))
                        if radius_m < 0.080
                        else min(35.0, max(20.0, 330.0 * radius_m))
                    )
                    fb_margin_mm = max(10.0, 180.0 * radius_m) if radius_m < 0.080 else 23.0
                ds_xmin, ds_xmax, ds_ymin, ds_ymax = self._drop_slot_bounds
                interior_pts: list[tuple[float, float]] = []
                fallback_pts: list[tuple[float, float]] = [
                    (
                        min(ds_xmax - 0.002, max(ds_xmin, float(center_xy[0]))),
                        min(ds_ymax, max(ds_ymin, float(center_xy[1]))),
                    )
                ]
                for gx in xs_grid:
                    for gy in ys_grid:
                        if float(gx) > ds_xmax or float(gx) < ds_xmin or float(gy) < ds_ymin or float(gy) > ds_ymax:
                            continue
                        gx_c = float(gx)
                        gy_c = float(gy)
                        edge_mm = float(cv2.pointPolygonTest(hull_mm, (gx_c * 1000.0, gy_c * 1000.0), True))
                        if edge_mm >= pref_margin_mm:
                            interior_pts.append((gx_c, gy_c))
                        elif edge_mm >= fb_margin_mm:
                            fallback_pts.append((gx_c, gy_c))
                pool_pts = interior_pts if len(interior_pts) >= 4 else (interior_pts + fallback_pts)

                chosen_slots: list[list[float]] = []
                chosen_yaws: list[float] = []
                yaw_grid = (-1.35, -0.90, -0.45, 0.0, 0.45, 0.90, 1.35, 1.57)
                # Compact geometric drop-slot fallback (authoritative drop slots come from ES `propose_drop_slots` in `observe`).
                for _ in range(min(8, len(pool_pts))):
                    best_score = -1e9
                    best_pt = pool_pts[0]
                    for sx, sy in pool_pts:
                        if any(math.hypot(sx - cs[0], sy - cs[1]) < 0.030 for cs in chosen_slots):
                            continue
                        d_ctr = math.hypot(sx - center_xy[0], sy - center_xy[1])
                        edge_bonus = 0.0025 * min(
                            35.0,
                            max(0.0, float(cv2.pointPolygonTest(hull_mm, (sx * 1000.0, sy * 1000.0), True))),
                        )
                        c_occ = (
                            0.16 - 0.28 * d_ctr + edge_bonus
                            if len(occ_pts) == 0
                            else float(np.min(np.hypot(occ_pts[:, 0] - sx, occ_pts[:, 1] - sy))) - 0.24 * d_ctr + edge_bonus
                        )
                        score = (
                            c_occ + 0.22 * min(math.hypot(sx - cs[0], sy - cs[1]) for cs in chosen_slots)
                            if chosen_slots
                            else c_occ
                        )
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
                        bar_clear = (
                            0.055
                            if len(occ_pts) == 0
                            else min(
                                0.055,
                                float(np.min(np.hypot(occ_pts[:, 0] - (bsx + dx_b), occ_pts[:, 1] - (bsy + dy_b)))),
                                float(np.min(np.hypot(occ_pts[:, 0] - (bsx - dx_b), occ_pts[:, 1] - (bsy - dy_b)))),
                            )
                        )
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
                    "rim_z_m": round(rim_z, 4),
                    "pile_max_height_m": pile_max_h,
                    "free_drop_slots_xy": chosen_slots
                    or [
                        [
                            round(min(ds_xmax + 0.002, max(ds_xmin, float(center_xy[0]))), 4),
                            round(min(ds_ymax, max(ds_ymin, float(center_xy[1]))), 4),
                        ]
                    ],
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
            yaw_deltas = (0.0, 0.22, -0.22) if span_major >= 1.65 * max(0.015, span_minor) else (0.0, 0.40, -0.40, 1.57)
            best_g_xyz, best_g_yaw, best_clear, best_g_score = [float(med_xyz[0]), float(med_xyz[1]), float(med_xyz[2])], yaw_major, 0.20, -1e9
            max_shift = min(0.032, max(0.0, 0.32 * span_major))
            shift_cands = [0.0]
            for s_off in shift_cands:
                c_xy = med_xyz[:2] + s_off * major_vec
                sp_pt = pts_obj[int(np.argmin(np.hypot(pts_obj[:, 0] - c_xy[0], pts_obj[:, 1] - c_xy[1])))]
                gx, gy, gz = float(sp_pt[0]), float(sp_pt[1]), float(med_xyz[2])
                for dyaw in yaw_deltas:
                    cyaw = ((yaw_major + dyaw + math.pi / 2.0) % math.pi) - math.pi / 2.0
                    jx, jy = -math.sin(cyaw), math.cos(cyaw)
                    clear_m = (
                        0.20
                        if len(other_xy) == 0
                        else float(
                            min(
                                np.min(np.hypot(other_xy[:, 0] - (gx + 0.034 * jx), other_xy[:, 1] - (gy + 0.034 * jy))),
                                np.min(np.hypot(other_xy[:, 0] - (gx - 0.034 * jx), other_xy[:, 1] - (gy - 0.034 * jy))),
                                np.min(np.hypot(other_xy[:, 0] - gx, other_xy[:, 1] - gy)),
                            )
                        )
                    )
                    g_score = min(0.050, clear_m) - 0.12 * abs(s_off) - 0.008 * abs(dyaw)
                    if g_score > best_g_score and (s_off == 0.0 or clear_m >= best_clear + 0.012):
                        best_g_score, best_clear, best_g_xyz, best_g_yaw = g_score, clear_m, [gx, gy, gz], cyaw
                if s_off == 0.0 and best_clear < 0.010 and span_major >= 1.55 * max(0.015, span_minor) and max_shift >= 0.016:
                    shift_cands.extend((round(0.65 * max_shift, 4), -round(0.65 * max_shift, 4), round(max_shift, 4), -round(max_shift, 4)))

            zone = "table"
            cx_o, cy_o = float(med_xyz[0]), float(med_xyz[1])
            best_edge = -1e9
            for r_name, hull_mm in rec_hulls_mm.items():
                r_info_z = receptacles.get(r_name) or {}
                r_rad = float(r_info_z.get("radius_m", 0.08))
                r_walled = (float(r_info_z.get("rim_z_m", 0.0)) - float(r_info_z.get("surface_z_m", 0.0))) >= 0.014
                # Require a solid interior margin (`9.5 mm`) on wide flat receptacles (plates/towels/cloths)
                # in open-vocab mode via SIRA Core `classify_flat_receptacle_interior` + convex-hull distance
                # so rim-perched/overhanging items are never falsely counted as placed (`0 SFC`).
                is_wide_flat = bool(open_vocab and (not r_walled) and r_rad >= 0.065)
                min_req_edge = 9.5 if is_wide_flat else (4.0 if open_vocab else 4.5)
                c_edge = float(cv2.pointPolygonTest(hull_mm, (cx_o * 1000.0, cy_o * 1000.0), True))
                flat_ok = True
                if is_wide_flat and r_info_z.get("min_xy") and r_info_z.get("max_xy"):
                    mn_r, mx_r = r_info_z["min_xy"], r_info_z["max_xy"]
                    flat_ok = bool(
                        classify_flat_receptacle_interior(
                            [cx_o, cy_o],
                            [mn_r[0], mx_r[0], mn_r[1], mx_r[1]],
                            interior_margin_m=0.0095,
                        )["inside_interior"]
                    )
                if flat_ok and c_edge >= min_req_edge and c_edge > best_edge:
                    best_edge = c_edge
                    zone = r_name

            if zone in receptacles:
                rec_info = receptacles[zone]
                rec_surf_z = float(rec_info["surface_z_m"])
                rec_rim_z = float(rec_info.get("rim_z_m", rec_surf_z))
                if (rec_rim_z - rec_surf_z) >= 0.014:
                    # Walled receptacle (pot/pan/bin): use interior floor Z, never surrounding high walls
                    z_support = rec_surf_z
                else:
                    r_m_cur = rec_masks.get(zone)
                    loc_m = (
                        (r_m_cur & (np.hypot(pts_b[..., 0] - cx_o, pts_b[..., 1] - cy_o) <= 0.065))
                        if r_m_cur is not None
                        else None
                    )
                    z_support = (
                        float(np.median(pts_b[loc_m, 2]))
                        if loc_m is not None and int(np.sum(loc_m)) >= 20
                        else rec_surf_z
                    )
            else:
                z_support = 0.0
            # Physical 3D surface-relief gate (open-vocab): reject flat surface shadows/rim false positives
            # whose observed 3D geometry lacks genuine elevation above the local support plane, AND reject
            # floating tall-receptacle wall/rim fragments misclassified as tabletop objects.
            if open_vocab and ((z_top - z_support) < 0.007 or (float(med_xyz[2]) - z_support) < 0.0035):
                continue
            if open_vocab and zone == "table" and det_conf < 0.24 and (z_top - z_support) < 0.015:
                continue
            if open_vocab and zone == "table" and (float(med_xyz[2]) - z_support) > 0.095:
                near_tall_wall = False
                for r_name, r_info in receptacles.items():
                    if (float(r_info.get("rim_z_m", 0.0)) - float(r_info.get("surface_z_m", 0.0))) < 0.05:
                        continue
                    h_mm = rec_hulls_mm.get(r_name)
                    if h_mm is not None and float(cv2.pointPolygonTest(h_mm, (cx_o * 1000.0, cy_o * 1000.0), True)) >= -45.0:
                        near_tall_wall = True
                        break
                if near_tall_wall:
                    continue
            # Adapt grasp pinch elevation to objects resting on elevated tabletop surfaces ONLY when
            # the tabletop plane itself is absent from sparse foreground-only depth (`not dense_table_depth`,
            # e.g. photographic-backdrop scenes). On dense RGB-D tabletops (`dense_table_depth=True`),
            # `z_support` directly measures the physical table plane so tall/curved objects (e.g. eggplants)
            # are never mistaken for raised surfaces.
            eff_sup_z = (
                max(z_support, z_base_15 - 0.006)
                if ((not dense_table_depth) and zone == "table" and z_base_15 >= 0.016)
                else z_support
            )
            pinch_z = min(
                float(med_xyz[2]) - (0.004 if eff_sup_z > z_support else 0.008),
                eff_sup_z + 0.38 * max(0.010, z_top - eff_sup_z),
            )
            pinch_z = max(eff_sup_z + 0.005, pinch_z)
            best_g_xyz[2] = pinch_z + 0.008

            # Minimal geometric hollow-rim fallback for direct `_finalize_3d_observation` fixture calls;
            # live RGB-D runs delegate authoritative rim grasping to ES v4.11+ `query_entity_affordances` (`rim_pinch`).
            rim_ctr_x, rim_ctr_y = cx_o, cy_o
            if span_minor >= 0.064 and len(pts_obj) >= 70:
                d_ctr_obj = np.hypot(pts_obj[:, 0] - cx_o, pts_obj[:, 1] - cy_o)
                inner_pts = pts_obj[d_ctr_obj <= 0.28 * span_minor]
                rim_pts = pts_obj[(pts_obj[:, 2] >= z_top - 0.013) & (d_ctr_obj >= 0.28 * span_minor)]
                if len(rim_pts) >= 18 and ((len(inner_pts) < 12) or ((z_top - float(np.median(inner_pts[:, 2]))) >= 0.007)):
                    r_pt = rim_pts[int(np.argmin(rim_pts[:, 0]))]
                    rx, ry = float(r_pt[0]), float(r_pt[1])
                    ryaw = math.atan2(rx - rim_ctr_x, -(ry - rim_ctr_y))
                    while ryaw > math.pi / 2.0:
                        ryaw -= math.pi
                    while ryaw < -math.pi / 2.0:
                        ryaw += math.pi
                    rim_h = max(0.012, z_top - z_support)
                    rim_pinch_z = max(z_support + 0.010, z_top - 0.016) if rim_h >= 0.038 else max(z_support + 0.008, z_support + 0.52 * rim_h)
                    best_g_xyz = [rx, ry, rim_pinch_z + 0.008]
                    best_g_yaw = ryaw

            det_idx += 1
            detected_objects.append(
                {
                    "detection_index": det_idx,
                    "category": cat,
                    "current_zone": zone,
                    "center_xyz": [round(rim_ctr_x, 4), round(rim_ctr_y, 4), round(float(med_xyz[2]), 4)],
                    "grasp_xyz": [round(best_g_xyz[0], 4), round(best_g_xyz[1], 4), round(best_g_xyz[2], 4)],
                    "grasp_offset_xy_m": [round(best_g_xyz[0] - rim_ctr_x, 4), round(best_g_xyz[1] - rim_ctr_y, 4)],
                    "affordance_spec_id": spec.spec_id if spec is not None else None,
                    "top_z_m": round(z_top, 4),
                    "support_z_m": round(z_support, 4),
                    "height_above_support_m": round(max(0.0, z_top - z_support), 4),
                    "major_axis_yaw_rad": round(yaw_major, 4),
                    "grasp_yaw_rad": round(best_g_yaw, 4),
                    "jaw_clearance_m": round(best_clear, 4),
                    "span_xy_m": [round(span_major, 4), round(span_minor, 4)],
                    "confidence": round(det_conf, 4),
                }
            )

        # Stationary excluded-object anchor lock (open-vocab exclusion tasks):
        # Excluded distractors should remain stationary; lock their initial clear-view 3D anchor(s)
        # so they neither flip into eligible foreground nor let moved destination items mutate into excluded distractors.
        # For grammatically singular excluded nouns (e.g. `"the small can"`), cap to AT MOST 1 anchor & 1 table instance!
        if open_vocab and parsed_for_packing.get("mode") == "exclude_distractor":
            excl_cats = set(parsed_for_packing.get("excluded_categories") or ())
            singular_excl = set(parsed_for_packing.get("singular_excluded_categories") or ())
            anchors = getattr(self, "_excluded_anchors", None)
            if anchors is not None and excl_cats:
                if (not arm_occluding_table) and (not gripper_holding) and not anchors:
                    for exc_c in sorted(excl_cats):
                        tbl_matches = [
                            o for o in detected_objects if o["category"] == exc_c and o["current_zone"] == "table"
                        ]
                        tbl_matches.sort(key=lambda o: -float(o.get("confidence", 0.0)))
                        if exc_c in singular_excl and len(tbl_matches) > 1:
                            for extra_o in tbl_matches[1:]:
                                extra_o["category"] = "tabletop_item"
                            tbl_matches = tbl_matches[:1]
                        for o in tbl_matches:
                            anchors.append({"category": o["category"], "xy": list(o["center_xyz"][:2])})
                elif anchors:
                    bound_singular: set[str] = set()
                    # Sort table detections by distance to nearest anchor so singular anchors claim only the closest object
                    tbl_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
                    for o in detected_objects:
                        ox, oy = float(o["center_xyz"][0]), float(o["center_xyz"][1])
                        near_a = min(
                            anchors,
                            key=lambda a: math.hypot(ox - float(a["xy"][0]), oy - float(a["xy"][1])),
                        )
                        d_a = math.hypot(ox - float(near_a["xy"][0]), oy - float(near_a["xy"][1]))
                        tbl_cands.append((d_a, o, near_a))
                    tbl_cands.sort(key=lambda t: t[0])
                    for d_a, o, near_a in tbl_cands:
                        a_cat = str(near_a["category"])
                        if d_a <= 0.045 and o["current_zone"] == "table":
                            if a_cat in singular_excl:
                                if a_cat not in bound_singular:
                                    o["category"] = a_cat
                                    bound_singular.add(a_cat)
                                elif o["category"] == a_cat:
                                    o["category"] = "tabletop_item"
                            else:
                                o["category"] = a_cat
                        elif o["category"] in excl_cats and (
                            o["category"] in singular_excl
                            or (d_a > 0.065 and (o["current_zone"] != "table" or float(o.get("confidence", 0.0)) < 0.55))
                        ):
                            o["category"] = "tabletop_item"

        # Conservation-consistent pile pruning in open-vocab mode:
        # 1) Record observed physical inventory on clear frames; allow upward updates when all detections
        #    are well-separated & confident (handles transfer scenes where objects start packed on a receptacle).
        # 2) Never allow split low-confidence fragments on a crowded destination pile to exceed physical inventory.
        if open_vocab and (not arm_occluding_table) and (not gripper_holding) and detected_objects:
            cur_by_cat: Counter[str] = Counter(o["category"] for o in detected_objects)
            if not self._initial_observed_totals:
                self._initial_observed_totals = dict(cur_by_cat)
            else:
                for cat_k, cur_n in cur_by_cat.items():
                    cat_objs = [o for o in detected_objects if o["category"] == cat_k]
                    in_rec_n = sum(1 for o in cat_objs if o["current_zone"] != "table")
                    well_sep_conf = (
                        all(float(o.get("confidence", 0.0)) >= 0.34 for o in cat_objs)
                        and all(
                            math.hypot(
                                float(cat_objs[i]["center_xyz"][0]) - float(cat_objs[j]["center_xyz"][0]),
                                float(cat_objs[i]["center_xyz"][1]) - float(cat_objs[j]["center_xyz"][1]),
                            )
                            >= 0.032
                            for i in range(len(cat_objs))
                            for j in range(i + 1, len(cat_objs))
                        )
                    )
                    if (in_rec_n == 0 or well_sep_conf) and cur_n > self._initial_observed_totals.get(cat_k, 0):
                        self._initial_observed_totals[cat_k] = cur_n
                    elif cat_k not in self._initial_observed_totals:
                        self._initial_observed_totals[cat_k] = cur_n

        if open_vocab and self._initial_observed_totals:
            on_table_all = [o for o in detected_objects if o["current_zone"] == "table"]
            in_recs_all = [o for o in detected_objects if o["current_zone"] != "table"]
            table_counts: Counter[str] = Counter(o["category"] for o in on_table_all)
            rec_caps = {
                cat_k: max(0, int(init_n) - int(table_counts.get(cat_k, 0)))
                for cat_k, init_n in self._initial_observed_totals.items()
                if int(init_n) > 0
            }
            kept_recs = enforce_inventory_conservation(
                in_recs_all,
                expected_max_by_category=rec_caps,
                cat_key="category",
                score_key="confidence",
                zone_key="current_zone",
            )["kept"]
            detected_objects = on_table_all + kept_recs

        detected_objects.sort(key=lambda o: (o["category"], o["center_xyz"][0], o["center_xyz"][1]))
        should_commit_tracks = (not getattr(self, "use_dino_wm", False)) or (
            (not arm_occluding_table) and (not gripper_holding)
        )
        detected_objects = self._assign_persistent_tracks(detected_objects, commit_tracks=should_commit_tracks)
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
    _CLIP_CACHE: dict[str, Any] = {}

    def __init__(
        self,
        *,
        hf_cache_dir: Path | None = None,
        use_dino_features: bool = False,
        use_dino_wm: bool = False,
        use_clip_rerank: bool = False,
        min_valid_depth_frac: float = 0.25,
        min_workspace_depth_pts: int = 0,
        max_receptacle_z_m: float = 0.022,
        workspace_bounds: tuple[float, float, float, float, float, float] = (
            0.125,
            0.545,
            -0.31,
            0.31,
            -0.015,
            0.145,
        ),
        gripper_holding_fn: Callable[[float, float], bool] | None = None,
        max_depth_m: float = 1.60,
        tool_offset_m: float = 0.016,
        drop_slot_bounds: tuple[float, float, float, float] = (0.16, 0.466, -0.27, 0.27),
        arm_clear_fn: Callable[[Any], bool] | None = None,
        max_jaw_width_m: float = 0.080,
        reach_base_xy_m: tuple[float, float] | None = None,
        reach_vertical_max_m: float | None = None,
        preferred_reach_range_m: tuple[float, float] | None = None,
        reach_max_tilt_rad: float = 0.0,
        reach_support_plane_z_m: float | None = None,
        wrist_to_tcp_m: float = 0.145,
        far_plane_is_free_space: bool = False,
        reachable_circles_xy_m: Sequence[Mapping[str, Any]] | None = None,
        detector_backend: str = "gdino_sam2",
        _sam3_segmenter: Any | None = None,
    ) -> None:
        super().__init__(
            min_valid_depth_frac=min_valid_depth_frac,
            min_workspace_depth_pts=min_workspace_depth_pts,
            max_receptacle_z_m=max_receptacle_z_m,
            workspace_bounds=workspace_bounds,
            gripper_holding_fn=gripper_holding_fn,
            max_depth_m=max_depth_m,
            tool_offset_m=tool_offset_m,
            drop_slot_bounds=drop_slot_bounds,
            arm_clear_fn=arm_clear_fn,
            max_jaw_width_m=max_jaw_width_m,
            reach_base_xy_m=reach_base_xy_m,
            reach_vertical_max_m=reach_vertical_max_m,
            preferred_reach_range_m=preferred_reach_range_m,
            reach_max_tilt_rad=reach_max_tilt_rad,
            reach_support_plane_z_m=reach_support_plane_z_m,
            wrist_to_tcp_m=wrist_to_tcp_m,
            far_plane_is_free_space=far_plane_is_free_space,
            reachable_circles_xy_m=reachable_circles_xy_m,
        )
        import torch
        import torch.nn.functional as F
        import torchvision.ops as tv_ops
        from PIL import Image

        det_be = str(detector_backend or "gdino_sam2").strip().lower()
        if det_be not in ("gdino_sam3", "gdino_sam2", "sam3"):
            raise ValueError(
                f"Unsupported detector_backend={detector_backend!r}; expected 'gdino_sam3', 'gdino_sam2', or 'sam3'"
            )
        self.detector_backend: str = det_be
        self._sam3_seg: Any = None
        self._sam3_mask_cache: dict[int, list[tuple[list[float], Any]]] = {}
        self._last_sam3_overlap_meta: list[dict[str, Any]] = []

        self._torch = torch
        self._F = F
        self._tv_ops = tv_ops
        self._Image = Image
        self.use_dino_wm = bool(use_dino_wm)
        self.use_dino_features = bool(use_dino_features or use_dino_wm)
        self.use_clip_rerank = bool(use_clip_rerank)
        self._clip_p: Any = None
        self._clip_m: Any = None
        self._episode_rec_queries: dict[str, str] = {}
        self._held_wm_state: dict[str, Any] | None = None
        self._wm_gate: Any = None
        self._wm_last_kf_id: str | None = None
        self._excluded_anchors: list[dict[str, Any]] = []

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
        def _resolve_sam3_source() -> tuple[str, bool]:
            sam3_model_id = str(os.environ.get("SIRA_SAM3_MODEL_ID") or "facebook/sam3")
            sam3_local_only = False
            if sam3_model_id == "facebook/sam3":
                for hub_root in (
                    Path(os.environ["HF_HUB_CACHE"]) if os.environ.get("HF_HUB_CACHE") else None,
                    Path.home() / ".cache" / "huggingface" / "hub",
                    cache_path,
                ):
                    if hub_root is None:
                        continue
                    snaps = hub_root / "models--facebook--sam3" / "snapshots"
                    if snaps.is_dir():
                        cand_snaps = sorted([p for p in snaps.iterdir() if p.is_dir()])
                        if cand_snaps:
                            sam3_model_id = str(cand_snaps[-1])
                            sam3_local_only = True
                            break
            elif Path(sam3_model_id).exists():
                sam3_local_only = True
            return sam3_model_id, sam3_local_only

        if self.detector_backend == "sam3":
            if _sam3_segmenter is not None:
                self._device, self._dtype = "cpu", torch.float32
                self._gd_p = self._gd_m = self._s2_p = self._s2_m = None
                self._sam3_seg = _sam3_segmenter
            else:
                sam3_model_id, sam3_local_only = _resolve_sam3_source()
                cache_key = f"sam3|{sam3_model_id}"
                if cache_key not in OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE:
                    from evidencescene.perception import SAM3ConceptSegmenter

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    dtype = torch.bfloat16 if device == "cuda" else torch.float32
                    sam3_seg = SAM3ConceptSegmenter(
                        model_id=sam3_model_id,
                        device=device,
                        dtype="bfloat16" if device == "cuda" else "float32",
                        local_files_only=sam3_local_only,
                    )
                    OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key] = (
                        device, dtype, None, None, None, None, sam3_seg,
                    )
                (
                    self._device, self._dtype, self._gd_p, self._gd_m, self._s2_p, self._s2_m, self._sam3_seg,
                ) = OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key]
        elif self.detector_backend == "gdino_sam3":
            # Clean single-pipeline Gate (a): GroundingDINO joint proposals -> ES v4.11.1 SAM 3 refiner (ZERO SAM 2).
            if _sam3_segmenter is not None:
                self._device, self._dtype = "cpu", torch.float32
                self._gd_p = self._gd_m = self._s2_p = self._s2_m = None
                self._sam3_seg = _sam3_segmenter
            else:
                sam3_model_id, sam3_local_only = _resolve_sam3_source()
                cache_key = f"gdino_sam3|{sam3_model_id}|cache={cache_path}"
                if cache_key not in OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE:
                    from evidencescene.perception import SAM3ConceptSegmenter
                    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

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
                    sam3_seg = SAM3ConceptSegmenter(
                        model_id=sam3_model_id,
                        device=device,
                        dtype="bfloat16" if device == "cuda" else "float32",
                        local_files_only=sam3_local_only,
                    )
                    OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key] = (
                        device, dtype, gd_p, gd_m, None, None, sam3_seg,
                    )
                (
                    self._device, self._dtype, self._gd_p, self._gd_m, self._s2_p, self._s2_m, self._sam3_seg,
                ) = OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key]
        else:
            cache_key = f"gdino_sam2|cache={cache_path}"
            if cache_key not in OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE:
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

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
                OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key] = (
                    device, dtype, gd_p, gd_m, s2_p, s2_m, None,
                )
            (
                self._device, self._dtype, self._gd_p, self._gd_m, self._s2_p, self._s2_m, self._sam3_seg,
            ) = OpenVocabLadderRGBDPerceptionOwner._MODELS_CACHE[cache_key]
        if self.use_clip_rerank:
            clip_key = f"{cache_path}|clip_vit_b16"
            if clip_key not in OpenVocabLadderRGBDPerceptionOwner._CLIP_CACHE:
                from transformers import CLIPModel, CLIPProcessor

                local_only = cache_path.exists()
                clip_p = CLIPProcessor.from_pretrained(
                    "openai/clip-vit-base-patch16", cache_dir=str(cache_path), local_files_only=local_only
                )
                clip_m = (
                    CLIPModel.from_pretrained(
                        "openai/clip-vit-base-patch16",
                        cache_dir=str(cache_path),
                        local_files_only=local_only,
                        dtype=self._dtype,
                    )
                    .eval()
                    .to(self._device)
                )
                OpenVocabLadderRGBDPerceptionOwner._CLIP_CACHE[clip_key] = (clip_p, clip_m)
            self._clip_p, self._clip_m = OpenVocabLadderRGBDPerceptionOwner._CLIP_CACHE[clip_key]

    @staticmethod
    def _fuse_gd_and_clip_labels(
        boxes_meta: list[tuple[str, list[float], float]],
        named_cids: Sequence[str],
        gd_probs_mat: Any,
        clip_probs_mat: Any,
    ) -> list[tuple[str, list[float], float]]:
        """Fuse open-vocab GroundingDINO + CLIP crop distributions with non-destructive missing-class assignment."""
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        n_b = len(boxes_meta)
        n_c = len(named_cids)
        if n_b == 0 or n_c < 2:
            return list(boxes_meta)
        p_gd = np.clip(np.asarray(gd_probs_mat, dtype=np.float64), 0.02, 1.0)
        p_gd = p_gd / np.maximum(1e-9, p_gd.sum(axis=-1, keepdims=True))
        p_cl = np.clip(np.asarray(clip_probs_mat, dtype=np.float64), 1e-4, 1.0)
        p_cl = p_cl / np.maximum(1e-9, p_cl.sum(axis=-1, keepdims=True))
        fused = (p_gd ** 0.45) * (p_cl ** 0.55)
        fused = fused / np.maximum(1e-9, fused.sum(axis=-1, keepdims=True))

        assigned = [int(np.argmax(fused[i])) for i in range(n_b)]
        # Non-destructive recovery for any requested category with 0 assigned boxes: only consider boxes
        # that are either low-confidence (< 0.72) OR surplus duplicates (keeping the strongest box per class locked).
        counts: dict[int, list[int]] = {}
        for bi, ci in enumerate(assigned):
            counts.setdefault(ci, []).append(bi)
        missing_c = [ci for ci in range(n_c) if ci not in counts]
        if missing_c and n_b >= 2:
            locked_boxes: set[int] = set()
            for ci, b_idxs in counts.items():
                best_bi = max(b_idxs, key=lambda idx: float(fused[idx, ci]))
                if float(fused[best_bi, ci]) >= 0.72 or len(b_idxs) == 1:
                    if float(fused[best_bi, ci]) >= 0.52:
                        locked_boxes.add(best_bi)
            cand_boxes = [bi for bi in range(n_b) if bi not in locked_boxes]
            if cand_boxes:
                cost = np.full((len(missing_c), len(cand_boxes)), 1e3, dtype=np.float64)
                for ri, ci in enumerate(missing_c):
                    for cj, bi in enumerate(cand_boxes):
                        if float(fused[bi, ci]) >= 0.04 or float(p_cl[bi, ci]) >= 0.08:
                            cost[ri, cj] = -math.log(max(1e-4, float(fused[bi, ci])))
                r_ind, c_ind = linear_sum_assignment(cost)
                for ri, cj in zip(r_ind.tolist(), c_ind.tolist()):
                    if cost[ri, cj] < 500.0:
                        assigned[cand_boxes[cj]] = missing_c[ri]

        out: list[tuple[str, list[float], float]] = []
        for bi, (_, box, raw_sc) in enumerate(boxes_meta):
            ci = assigned[bi]
            # Blend raw detector confidence with fused class posterior for downstream ranking
            blended_sc = max(0.18, min(0.99, 0.5 * float(raw_sc) + 0.5 * float(fused[bi, ci])))
            out.append((str(named_cids[ci]), list(box), float(blended_sc)))
        return out

    def _resolve_singular_exclusion_boxes(
        self,
        pil_img: Any,
        boxes_meta: list[tuple[str, list[float], float]],
        singular_excl_cids: Sequence[str],
        obj_map: Mapping[str, str],
    ) -> tuple[list[tuple[str, list[float], float]], bool]:
        """Enforce grammatical singular cardinality (1 instance) for `except the <singular>` exclusions.

        When GroundingDINO assigns a singular excluded label to >=2 distinct objects (e.g. a small can
        and a cylindrical plastic cup), rank candidates via CLIP (when loaded) + GD confidence, retain
        ONLY the top-1 match as the excluded category, demote extras to `"tabletop_item"`, and flag
        `ambiguous=True` whenever the top-2 scores are nearly tied (< 0.035 margin) to preserve 0 SFC.
        """
        out = list(boxes_meta)
        ambiguous = False
        if not singular_excl_cids or not out:
            return out, False
        for exc_cid in singular_excl_cids:
            exc_idxs = [i for i, (c, _, _) in enumerate(out) if c == exc_cid]
            if len(exc_idxs) <= 1:
                continue
            gd_scores = {i: float(out[i][2]) for i in exc_idxs}
            rank_scores = dict(gd_scores)
            exc_nat = str(obj_map.get(exc_cid) or exc_cid.replace("_", " "))
            if (
                self.use_clip_rerank
                and getattr(self, "_clip_m", None) is not None
                and getattr(self, "_clip_p", None) is not None
                and pil_img is not None
            ):
                try:
                    torch = self._torch
                    w_px, h_px = int(pil_img.width), int(pil_img.height)
                    crops = []
                    for i in exc_idxs:
                        b = out[i][1]
                        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                        pad = max(6.0, 0.25 * max(x2 - x1, y2 - y1))
                        cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
                        cx2, cy2 = min(w_px, int(x2 + pad)), min(h_px, int(y2 + pad))
                        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                            crops.append(pil_img.crop((0, 0, max(4, w_px), max(4, h_px))))
                        else:
                            crops.append(pil_img.crop((cx1, cy1, cx2, cy2)))
                    prompts = [f"a photo of a {exc_nat}", "a photo of a different tabletop object"]
                    with torch.inference_mode():
                        cinp = self._clip_p(text=prompts, images=crops, return_tensors="pt", padding=True).to(self._device)
                        if "pixel_values" in cinp:
                            cinp["pixel_values"] = cinp["pixel_values"].to(self._dtype)
                        cout = self._clip_m(**cinp)
                        cprobs = torch.softmax(cout.logits_per_image.float(), dim=-1)[:, 0].detach().cpu().tolist()
                    for idx_i, cp in zip(exc_idxs, cprobs):
                        rank_scores[idx_i] = 0.50 * gd_scores[idx_i] + 0.50 * float(cp)
                except Exception:
                    pass
            exc_idxs.sort(key=lambda i: -rank_scores[i])
            best_i = exc_idxs[0]
            second_i = exc_idxs[1]
            if (rank_scores[best_i] - rank_scores[second_i]) < 0.035 and gd_scores[second_i] >= 0.30:
                ambiguous = True
            for extra_i in exc_idxs[1:]:
                _, eb, esc = out[extra_i]
                out[extra_i] = ("tabletop_item", eb, esc)
        return out, ambiguous

    def rerank_boxes_with_clip(
        self,
        pil_img: Any,
        boxes_meta: list[tuple[str, list[float], float]],
        named_obj_queries: Sequence[tuple[str, str]],
        *,
        gd_boxes_xyxy: Any | None = None,
        gd_named_probs: Any | None = None,
    ) -> list[tuple[str, list[float], float]]:
        """Open-vocab zero-shot CLIP-ViT-B/16 crop re-labeling fused with GroundingDINO logits."""
        if (not self.use_clip_rerank) or self._clip_m is None or self._clip_p is None:
            return list(boxes_meta)
        if len(named_obj_queries) < 2 or not boxes_meta:
            return list(boxes_meta)

        named_cids = [c for c, _ in named_obj_queries]
        named_set = set(named_cids)
        target_indices = [i for i, (c, _, _) in enumerate(boxes_meta) if c in named_set]
        if not target_indices:
            return list(boxes_meta)

        torch = self._torch
        np = self._np
        w_px, h_px = int(pil_img.width), int(pil_img.height)
        crops: list[Any] = []
        target_meta: list[tuple[str, list[float], float]] = []
        for idx in target_indices:
            c, b, sc = boxes_meta[idx]
            target_meta.append((c, b, sc))
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            pad = max(6.0, 0.25 * max(x2 - x1, y2 - y1))
            cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
            cx2, cy2 = min(w_px, int(x2 + pad)), min(h_px, int(y2 + pad))
            if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                crops.append(pil_img.crop((0, 0, max(4, w_px), max(4, h_px))))
            else:
                crops.append(pil_img.crop((cx1, cy1, cx2, cy2)))

        prompts = [f"a photo of a {nat}" for _, nat in named_obj_queries]
        with torch.inference_mode():
            cinp = self._clip_p(text=prompts, images=crops, return_tensors="pt", padding=True).to(self._device)
            if "pixel_values" in cinp:
                cinp["pixel_values"] = cinp["pixel_values"].to(self._dtype)
            cout = self._clip_m(**cinp)
            clip_probs = cout.logits_per_image.float().softmax(dim=-1).cpu().numpy()

        # Build aligned GroundingDINO per-category probabilities for each box
        n_t = len(target_meta)
        n_c = len(named_cids)
        gd_mat = np.full((n_t, n_c), 0.04, dtype=np.float64)
        cid_to_idx = {c: i for i, c in enumerate(named_cids)}
        if gd_boxes_xyxy is not None and gd_named_probs is not None and len(gd_boxes_xyxy) > 0:
            t_boxes = torch.tensor([b for _, b, _ in target_meta], dtype=gd_boxes_xyxy.dtype, device=gd_boxes_xyxy.device)
            iou_m = self._tv_ops.box_iou(t_boxes, gd_boxes_xyxy)
            gd_p_np = gd_named_probs.detach().float().cpu().numpy()
            iou_np = iou_m.detach().float().cpu().numpy()
            for bi, (cid, _, raw_sc) in enumerate(target_meta):
                best_j = int(np.argmax(iou_np[bi]))
                if float(iou_np[bi, best_j]) >= 0.50:
                    gd_mat[bi, :] = np.maximum(0.02, gd_p_np[best_j, :n_c])
                else:
                    gd_mat[bi, cid_to_idx[cid]] = max(0.16, float(raw_sc))
                # Preserve solo-discovery evidence for the assigned category
                gd_mat[bi, cid_to_idx[cid]] = max(float(gd_mat[bi, cid_to_idx[cid]]), float(raw_sc))
        else:
            for bi, (cid, _, raw_sc) in enumerate(target_meta):
                gd_mat[bi, cid_to_idx[cid]] = max(0.16, float(raw_sc))

        reranked = self._fuse_gd_and_clip_labels(target_meta, named_cids, gd_mat, clip_probs)
        out = list(boxes_meta)
        for slot, new_item in zip(target_indices, reranked):
            out[slot] = new_item
        return out

    def reset(self, reason: str) -> None:
        super().reset(reason)
        self._episode_rec_queries = {}
        self._held_wm_state = None
        self._wm_last_kf_id = None
        self._excluded_anchors = []
        self._last_sam3_overlap_meta = []
        self._wm_epoch = getattr(self, "_wm_epoch", 0) + 1
        self._wm_rev = 0

    def notify_pick_executed(
        self,
        target_xyz: Sequence[float],
        grasped: bool,
        *,
        picked_track_id: str | None = None,
        effector_pose_se3: Sequence[Any] | None = None,
    ) -> None:
        """Action-conditioned world-model + EvidenceScene 4.0 hook (`a_pick`)."""
        super().notify_pick_executed(
            target_xyz,
            grasped,
            picked_track_id=picked_track_id,
            effector_pose_se3=effector_pose_se3,
        )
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
            self._held_wm_state = {
                "track_id": tid,
                "category": str(tr["category"]),
                "pick_xy": [tx, ty],
                "before_kf_id": self._wm_last_kf_id,
            }

    def notify_place_executed(self, drop_xy: Sequence[float]) -> None:
        """Action-conditioned world-model + EvidenceScene 4.0 hook (`a_place`)."""
        super().notify_place_executed(drop_xy)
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

    @staticmethod
    def _sam3_concise_noun_head(phrase: str) -> str | None:
        """Extract concise grammatical head noun when a multi-word modifier+noun prompt misses in SAM 3."""
        ws = [w for w in str(phrase or "").strip().split() if w]
        if len(ws) < 2:
            return None
        tail = ws[-1].lower()
        if tail in ("toy", "item", "object", "piece", "model", "figurine"):
            return ws[-2]
        return ws[-1]

    def _run_sam2_masks(
        self,
        pil_img: Any,
        boxes_xyxy: list[list[float]],
        *,
        labels: Sequence[str] | None = None,
        scores: Sequence[float] | None = None,
    ) -> Any:
        torch = self._torch
        np = self._np
        if not boxes_xyxy:
            return np.zeros((0, pil_img.height, pil_img.width), dtype=bool)
        h_px, w_px = int(pil_img.height), int(pil_img.width)

        def _box_rect_mask(box: Sequence[float]) -> Any:
            fb = np.zeros((h_px, w_px), dtype=bool)
            x1 = max(0, min(w_px, int(math.floor(float(box[0])))))
            y1 = max(0, min(h_px, int(math.floor(float(box[1])))))
            x2 = max(x1 + 1, min(w_px, int(math.ceil(float(box[2])))))
            y2 = max(y1 + 1, min(h_px, int(math.ceil(float(box[3])))))
            fb[y1:y2, x1:x2] = True
            return fb

        if self.detector_backend == "gdino_sam3" and self._sam3_seg is not None:
            # Clean single-pipeline Gate (a): refine joint GDINO boxes via ES v4.11.1 `segment_concepts()`
            # + `ExternalBoxProposal` in ONE shared `get_vision_features()` pass (ZERO SAM 2, ZERO box_iomin heuristics).
            from evidencescene.perception import ExternalBoxProposal

            ext_props: list[Any] = []
            for bi, box in enumerate(boxes_xyxy):
                lbl = str(labels[bi]).strip() if (labels is not None and bi < len(labels) and str(labels[bi]).strip()) else "object"
                sc_v = max(0.22, float(scores[bi])) if (scores is not None and bi < len(scores)) else 0.50
                ext_props.append(
                    ExternalBoxProposal(
                        label=lbl,
                        bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        score=sc_v,
                        source="gdino",
                    )
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            res = self._sam3_seg.segment_concepts(
                pil_img,
                prompts=(),
                external_proposals=ext_props,
                threshold=0.20,
                box_score_threshold=0.15,
                box_fallback_iou_threshold=0.45,
                allow_box_mask_fallback=True,
                suppress_splits=False,
            )
            dets = list(res.detections or ())
            out_masks: list[Any] = []
            overlap_meta: list[dict[str, Any]] = []
            for bi, ext in enumerate(ext_props):
                ext_lbl_cf = ext.label.casefold()
                best_det = None
                best_key: tuple[int, float] = (-1, 0.0)
                for det in dets:
                    if str(det.label).strip().casefold() != ext_lbl_cf:
                        continue
                    if getattr(det.mask_bool_hw, "shape", None) != (h_px, w_px):
                        continue
                    ov = box_iou_xyxy(ext.bbox_xyxy, det.bbox_xyxy)
                    if ov < 0.25:
                        continue
                    is_sam3 = 1 if str(det.source) != "external_box_fallback" else 0
                    key = (is_sam3, ov)
                    if key > best_key:
                        best_key = key
                        best_det = det
                if best_det is not None:
                    out_masks.append(np.ascontiguousarray(best_det.mask_bool_hw, dtype=bool))
                    if best_det.competing_labels or best_det.contained_in_labels:
                        overlap_meta.append(
                            {
                                "label": best_det.label,
                                "source": best_det.source,
                                "competing_labels": list(best_det.competing_labels),
                                "contained_in_labels": list(best_det.contained_in_labels),
                            }
                        )
                else:
                    out_masks.append(_box_rect_mask(ext.bbox_xyxy))
            self._last_sam3_overlap_meta = overlap_meta
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return np.stack(out_masks, axis=0)

        if self.detector_backend == "sam3" and self._sam3_seg is not None:
            cached = self._sam3_mask_cache.get(id(pil_img)) or []
            out_masks_s3: list[Any] = []
            for box in boxes_xyxy:
                best_m = None
                best_iou = 0.0
                for c_box, c_mask in cached:
                    ov = box_iou_xyxy(box, c_box)
                    if ov > best_iou and getattr(c_mask, "shape", None) == (h_px, w_px):
                        best_iou = ov
                        best_m = c_mask
                if best_m is not None and best_iou >= 0.85:
                    out_masks_s3.append(np.ascontiguousarray(best_m, dtype=bool))
                    continue
                try:
                    res = self._sam3_seg.segment_text(
                        pil_img,
                        "object",
                        threshold=0.15,
                        mask_threshold=0.50,
                        input_boxes=[[float(v) for v in box[:4]]],
                        input_boxes_labels=[1],
                    )
                    if res.best_detection is not None and getattr(res.best_detection.mask_bool_hw, "shape", None) == (h_px, w_px):
                        out_masks_s3.append(np.ascontiguousarray(res.best_detection.mask_bool_hw, dtype=bool))
                        continue
                except Exception:
                    pass
                out_masks_s3.append(_box_rect_mask(box))
            return np.stack(out_masks_s3, axis=0)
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

    def _run_gd_phrases(
        self,
        pil_img: Any,
        phrases: Sequence[str],
        w_px: int,
        h_px: int,
        *,
        max_area_frac: float = 0.48,
        n_rec: int = 0,
    ) -> tuple[Any, Any, Any]:
        """Run clean single-pipeline open-vocab detector (`gdino_sam2` or `sam3`) -> `(phrase_probs, boxes_xyxy, valid_geom)`."""
        del n_rec
        torch = self._torch
        n_p = len(phrases)
        if n_p == 0:
            return (
                torch.zeros((0, 0), dtype=torch.float32, device=self._device),
                torch.zeros((0, 4), dtype=torch.float32, device=self._device),
                torch.zeros((0,), dtype=torch.bool, device=self._device),
            )
        if self.detector_backend == "sam3" and self._sam3_seg is not None:
            np = self._np
            clusters: list[dict[str, Any]] = []
            primary_thr = 0.22 if float(max_area_frac) > 0.60 else 0.35
            for p_i, raw_ph in enumerate(phrases):
                ph = str(raw_ph or "").strip()
                if not ph:
                    continue
                score_scale = 1.0
                res = self._sam3_seg.segment_text(pil_img, ph, threshold=primary_thr, mask_threshold=0.50)
                if not res.detections:
                    head = self._sam3_concise_noun_head(ph)
                    if head and head.lower() != ph.lower():
                        res = self._sam3_seg.segment_text(pil_img, head, threshold=primary_thr, mask_threshold=0.50)
                        score_scale = 0.95
                if (not res.detections) and primary_thr > 0.22:
                    res = self._sam3_seg.segment_text(pil_img, ph, threshold=0.22, mask_threshold=0.50)
                for det in res.detections:
                    b_list = [
                        float(det.bbox_xyxy[0]),
                        float(det.bbox_xyxy[1]),
                        float(det.bbox_xyxy[2]),
                        float(det.bbox_xyxy[3]),
                    ]
                    sc_val = float(det.score) * score_scale
                    mask_hw = np.ascontiguousarray(det.mask_bool_hw, dtype=bool)
                    m_area = max(1, int(np.sum(mask_hw)))
                    best_cl = None
                    best_ov = 0.0
                    for cl in clusters:
                        ov_b = box_iou_xyxy(b_list, cl["box"])
                        ov_m = 0.0
                        cm = cl["mask"]
                        if cm.shape == mask_hw.shape:
                            inter = int(np.sum(cm & mask_hw))
                            if inter > 0:
                                c_area = max(1, int(np.sum(cm)))
                                ov_m = float(inter) / float(max(1, m_area + c_area - inter))
                        ov = max(ov_b, ov_m)
                        if (ov_m >= 0.50 or ov_b >= 0.60) and ov > best_ov:
                            best_ov = ov
                            best_cl = cl
                    if best_cl is None:
                        p_vec = [0.0] * n_p
                        p_vec[p_i] = sc_val
                        clusters.append({"box": b_list, "mask": mask_hw, "best_s": sc_val, "probs": p_vec})
                    else:
                        if sc_val > best_cl["probs"][p_i]:
                            best_cl["probs"][p_i] = sc_val
                        if sc_val > best_cl["best_s"]:
                            best_cl["best_s"] = sc_val
                            best_cl["box"] = b_list
                            best_cl["mask"] = mask_hw
            img_key = id(pil_img)
            if len(self._sam3_mask_cache) >= 2 and img_key not in self._sam3_mask_cache:
                self._sam3_mask_cache.clear()
            cache_entries = self._sam3_mask_cache.setdefault(img_key, [])
            for cl in clusters:
                cache_entries.append((cl["box"], cl["mask"]))
            if not clusters:
                return (
                    torch.zeros((0, n_p), dtype=torch.float32, device=self._device),
                    torch.zeros((0, 4), dtype=torch.float32, device=self._device),
                    torch.zeros((0,), dtype=torch.bool, device=self._device),
                )
            phrase_probs = torch.tensor([cl["probs"] for cl in clusters], dtype=torch.float32, device=self._device)
            boxes_xyxy = torch.tensor([cl["box"] for cl in clusters], dtype=torch.float32, device=self._device)
            box_w = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
            box_h = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
            valid_geom = (box_w >= 8.0) & (box_h >= 8.0) & ((box_w * box_h) <= float(max_area_frac) * float(w_px * h_px))
            return phrase_probs, boxes_xyxy, valid_geom

        inp = self._gd_p(images=pil_img, text=[list(phrases)], return_tensors="pt").to(self._device)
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
        phrase_probs = torch.stack([probs[:, sp].max(dim=-1).values for sp in spans[: len(phrases)]], dim=-1)
        cx, cy, bw, bh = out.pred_boxes[0].float().unbind(-1)
        x1 = (cx - 0.5 * bw).clamp(0.0, 1.0) * float(w_px)
        y1 = (cy - 0.5 * bh).clamp(0.0, 1.0) * float(h_px)
        x2 = (cx + 0.5 * bw).clamp(0.0, 1.0) * float(w_px)
        y2 = (cy + 0.5 * bh).clamp(0.0, 1.0) * float(h_px)
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        box_w = x2 - x1
        box_h = y2 - y1
        valid_geom = (box_w >= 8.0) & (box_h >= 8.0) & ((box_w * box_h) <= float(max_area_frac) * float(w_px * h_px))
        return phrase_probs, boxes_xyxy, valid_geom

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
        parsed_q = parse_ladder_instruction(instruction, open_vocab=True)
        req_cat_counts: dict[str, int] = {}
        for row in (parsed_q.get("target_counts") or ()):
            c_req = str(row.get("category") or "")
            if c_req:
                req_cat_counts[c_req] = req_cat_counts.get(c_req, 0) + int(row.get("count", 1))
        if not req_cat_counts:
            for leg in (parsed_q.get("legs") or ()):
                c_req = str(leg.get("category") or "")
                if c_req:
                    req_cat_counts[c_req] = max(req_cat_counts.get(c_req, 0), 1)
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

        # Fast integral image of live 3D workspace depth pixels so photographic background hallucinations
        # (`0` finite workspace depth pixels) are filtered out BEFORE NMS / top-K box selection.
        ws_int = cv2.integral(ws_clean.astype(np.uint8))

        def _box_ws_mask(boxes_t: Any, min_ws_px: int = 20) -> Any:
            b_np = boxes_t.detach().cpu().numpy()
            x1i = np.clip(np.floor(b_np[:, 0]).astype(np.int32), 0, w_px)
            y1i = np.clip(np.floor(b_np[:, 1]).astype(np.int32), 0, h_px)
            x2i = np.clip(np.ceil(b_np[:, 2]).astype(np.int32), 0, w_px)
            y2i = np.clip(np.ceil(b_np[:, 3]).astype(np.int32), 0, h_px)
            cnt = ws_int[y2i, x2i] - ws_int[y1i, x2i] - ws_int[y2i, x1i] + ws_int[y1i, x1i]
            return torch.from_numpy(cnt >= int(min_ws_px)).to(boxes_t.device)

        if all_queries:
            phrases = [nat for _, nat in all_queries]
            phrase_probs, boxes_xyxy, valid_geom = self._run_gd_phrases(
                pil_img, phrases, w_px, h_px, n_rec=n_rec
            )
            valid_geom = valid_geom & _box_ws_mask(boxes_xyxy, min_ws_px=20)

            # 1. Receptacle boxes (`n_rec` leading queries) with solo re-query fallback against cross-phrase suppression
            best_rec_all_s = phrase_probs[:, :n_rec].max(dim=-1).values if n_rec > 0 else None
            for r_i, (r_cid, r_nat) in enumerate(rec_queries):
                r_sc = phrase_probs[:, r_i]
                is_best_rec = (
                    (r_sc >= (best_rec_all_s - 0.01))
                    if (self.detector_backend == "sam3" and best_rec_all_s is not None and n_rec >= 2)
                    else torch.ones_like(r_sc, dtype=torch.bool)
                )
                keep_m = valid_geom & is_best_rec & (r_sc >= 0.20)
                if not bool(keep_m.any()) and r_cid not in self._receptacle_hull_pts:
                    keep_m = valid_geom & is_best_rec & (r_sc >= 0.15)
                if bool(keep_m.any()):
                    cand_b = boxes_xyxy[keep_m]
                    cand_s = r_sc[keep_m]
                    nms_i = self._tv_ops.nms(cand_b, cand_s, 0.50)[:2]
                    for ki in nms_i.tolist():
                        rec_boxes_meta.append((r_cid, [float(v) for v in cand_b[ki].tolist()], float(cand_s[ki].item())))
                elif len(all_queries) > 1:
                    s_probs, s_boxes, s_vg = self._run_gd_phrases(pil_img, [r_nat], w_px, h_px, n_rec=1)
                    s_vg = s_vg & _box_ws_mask(s_boxes, min_ws_px=120)
                    s_sc = s_probs[:, 0]
                    s_keep = s_vg & (s_sc >= 0.15)
                    if not bool(s_keep.any()) and (" " not in r_nat.strip()):
                        # General open-vocab compound disambiguation when a bare single-word receptacle noun
                        # (e.g. "bin", "tub", "crate") is underrepresented in GroundingDINO's detector vocab.
                        comp_phrases = [f"storage {r_nat}", f"{r_nat} box", f"{r_nat} container"]
                        c_probs, c_boxes, c_vg = self._run_gd_phrases(
                            pil_img, comp_phrases, w_px, h_px, n_rec=len(comp_phrases)
                        )
                        c_vg = c_vg & _box_ws_mask(c_boxes, min_ws_px=200)
                        c_sc = c_probs.max(dim=-1).values
                        c_keep = c_vg & (c_sc >= 0.22)
                        if bool(c_keep.any()):
                            s_boxes, s_sc, s_keep = c_boxes, c_sc, c_keep
                    if not bool(s_keep.any()) and r_cid not in self._receptacle_hull_pts:
                        s_keep = s_vg & (s_sc >= 0.05)
                    if bool(s_keep.any()):
                        cb = s_boxes[s_keep]
                        cs = s_sc[s_keep]
                        nk = self._tv_ops.nms(cb, cs, 0.50)[:1]
                        for ki in nk.tolist():
                            rec_boxes_meta.append((r_cid, [float(v) for v in cb[ki].tolist()], float(cs[ki].item())))

            # 2. Movable object boxes (`obj_queries` after `n_rec`)
            if obj_queries:
                obj_probs = phrase_probs[:, n_rec:].clone()
                raw_named_probs = phrase_probs[:, n_rec : n_rec + len(named_obj_queries)].clone() if named_obj_queries else None
                raw_generic_prob = phrase_probs[:, -1].clone() if q_spec["include_unlabeled_foreground"] else None
                eff_generic_prob = raw_generic_prob
                if q_spec["include_unlabeled_foreground"] and len(named_obj_queries) > 0 and raw_named_probs is not None and raw_generic_prob is not None:
                    # Pool generic foreground score across duplicate DETR queries overlapping the same box (IoU >= 0.65)
                    # so a secondary low-score named query cannot bypass a primary high-score generic foreground detection.
                    v_idx = torch.where(valid_geom)[0]
                    eff_generic_prob = raw_generic_prob.clone()
                    if len(v_idx) > 0:
                        iou_mat = self._tv_ops.box_iou(boxes_xyxy[v_idx], boxes_xyxy[v_idx])
                        overlap_g = torch.where(iou_mat >= 0.65, raw_generic_prob[v_idx].unsqueeze(0), torch.zeros_like(iou_mat))
                        eff_generic_prob[v_idx] = overlap_g.max(dim=-1).values
                    max_named = raw_named_probs.max(dim=-1).values
                    strong_named = (max_named >= 0.30) & (max_named >= 0.65 * eff_generic_prob)
                    obj_probs[:, -1] = torch.where(strong_named, torch.zeros_like(obj_probs[:, -1]), obj_probs[:, -1])
                    weak_named_on_fg = (~strong_named) & (eff_generic_prob >= 0.35)
                    for n_qi in range(len(named_obj_queries)):
                        obj_probs[:, n_qi] = torch.where(
                            weak_named_on_fg & (raw_named_probs[:, n_qi] < 0.30),
                            torch.zeros_like(obj_probs[:, n_qi]),
                            obj_probs[:, n_qi],
                        )
                if n_rec > 0:
                    best_rec_s = phrase_probs[:, :n_rec].max(dim=-1).values
                else:
                    best_rec_s = torch.zeros_like(phrase_probs[:, 0])

                if q_spec["include_unlabeled_foreground"] and len(named_obj_queries) > 0 and raw_named_probs is not None and eff_generic_prob is not None:
                    for n_qi in range(len(named_obj_queries)):
                        not_rec_n = raw_named_probs[:, n_qi] >= (best_rec_s - 0.02)
                        has_strong = bool((valid_geom & not_rec_n & (obj_probs[:, n_qi] >= 0.24) & (obj_probs[:, n_qi] >= obj_probs[:, -1])).any())
                        if not has_strong:
                            r_n = raw_named_probs[:, n_qi]
                            spec_ratio = r_n / torch.clamp(eff_generic_prob, min=0.25)
                            cand_nq = valid_geom & not_rec_n & (r_n >= 0.19) & ((spec_ratio >= 0.40) | (r_n >= 0.26))
                            if bool(cand_nq.any()):
                                cand_idxs = torch.where(cand_nq)[0]
                                comb_sc = spec_ratio[cand_idxs] * torch.sqrt(torch.clamp(r_n[cand_idxs], min=1e-4))
                                top_k_idx = int(cand_idxs[int(comb_sc.argmax().item())].item())
                                # Boost the top-specificity foreground match above its own generic score so NMS preserves it
                                obj_probs[top_k_idx, n_qi] = max(float(r_n[top_k_idx].item()), float(eff_generic_prob[top_k_idx].item()) + 0.02, 0.26)
                                obj_probs[top_k_idx, -1] = 0.0

                best_obj_s, best_obj_idx = obj_probs.max(dim=-1)
                not_rec = (best_obj_s >= (best_rec_s - 0.02)) if n_rec > 0 else torch.ones_like(best_obj_s, dtype=torch.bool)
                keep_obj = valid_geom & not_rec & (best_obj_s >= 0.24)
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
                        cross_iou = 0.55 if q_spec["include_unlabeled_foreground"] else 0.70
                        cross_k = self._tv_ops.nms(tb, ts, cross_iou)
                        obj_boxes_meta = [
                            (per_cat_c[ki], [float(v) for v in tb[ki].tolist()], float(ts[ki].item()))
                            for ki in cross_k.tolist()
                        ]
                        self._last_ambiguous_exclusion = False
                        if q_spec["include_unlabeled_foreground"] and q_spec.get("singular_excluded_categories"):
                            obj_boxes_meta, self._last_ambiguous_exclusion = self._resolve_singular_exclusion_boxes(
                                pil_img,
                                obj_boxes_meta,
                                q_spec["singular_excluded_categories"],
                                dict(named_obj_queries),
                            )

                # Non-greedy joint solo re-query via SIRA Core `sira.open_vocab_recall` helpers:
                # collect per-category candidates first, cluster spatially overlapping boxes, and assign categories
                # via optimal linear assignment (`-log(score)`) so earlier categories never greedily starve later ones.
                if (not q_spec["include_unlabeled_foreground"]) and len(all_queries) > 1 and (not arm_occluding_table):
                    seen_obj_counts: Counter[str] = Counter(c for c, _, _ in obj_boxes_meta)
                    req_for_named = {c: int(req_cat_counts.get(c, 1)) for c, _ in named_obj_queries}
                    missing_cats = {
                        r["category"]
                        for r in select_missing_categories_by_multiplicity(req_for_named, seen_obj_counts)
                    }
                    missing_named = [(c, n) for c, n in named_obj_queries if c in missing_cats]
                    if missing_named:
                        existing_boxes = [b for _, b, _ in rec_boxes_meta] + [b for _, b, _ in obj_boxes_meta]
                        solo_thresh = 0.18 if self.use_clip_rerank else 0.16
                        rec_boxes_only = [b for _, b, _ in rec_boxes_meta]
                        solo_clusters: list[dict[str, Any]] = []  # [{"box": [...], "scores": {cid: score}}]
                        for o_cid, o_nat in missing_named:
                            s_probs, s_boxes, s_vg = self._run_gd_phrases(pil_img, [o_nat], w_px, h_px)
                            s_vg = s_vg & _box_ws_mask(s_boxes, min_ws_px=25)
                            s_sc = s_probs[:, 0]
                            s_keep = s_vg & (s_sc >= solo_thresh)
                            if not bool(s_keep.any()):
                                continue
                            cb = s_boxes[s_keep]
                            cs = s_sc[s_keep]
                            nk = self._tv_ops.nms(cb, cs, 0.45)[:6]
                            solo_cands = [
                                {"bbox_xyxy": [float(v) for v in cb[ki].tolist()], "score": float(cs[ki].item())}
                                for ki in nk.tolist()
                            ]
                            if self.use_clip_rerank and rec_boxes_only:
                                # Reject only full-receptacle false positives (`IoU >= 0.65`), NEVER small
                                # objects resting inside a receptacle (`IoU ~= 0.20..0.40` against plate/towel)!
                                solo_cands = filter_solo_boxes_against_receptacles(
                                    solo_cands, rec_boxes_only, full_overlap_iou=0.65
                                )["kept"]
                            for sc_row in solo_cands:
                                cand_box = sc_row["bbox_xyxy"]
                                cand_score = float(sc_row["score"])
                                if any(box_iou_xyxy(cand_box, eb) >= 0.45 for eb in existing_boxes):
                                    continue
                                # Match to an existing spatial cluster (`IoU >= 0.45`) or create a new cluster
                                best_cl = None
                                best_iou = 0.45
                                for cl in solo_clusters:
                                    ov = box_iou_xyxy(cand_box, cl["box"])
                                    if ov >= best_iou:
                                        best_iou = ov
                                        best_cl = cl
                                if best_cl is None:
                                    solo_clusters.append({"box": cand_box, "scores": {o_cid: cand_score}, "best_s": cand_score})
                                else:
                                    if cand_score > best_cl["scores"].get(o_cid, 0.0):
                                        best_cl["scores"][o_cid] = cand_score
                                    if cand_score > best_cl["best_s"]:
                                        best_cl["box"] = cand_box
                                        best_cl["best_s"] = cand_score

                        if solo_clusters:
                            assigned_cl: dict[int, tuple[str, float]] = {}
                            if len(missing_named) >= 2 and len(solo_clusters) >= 2:
                                from scipy.optimize import linear_sum_assignment

                                m_cids = [c for c, _ in missing_named]
                                cost = np.full((len(m_cids), len(solo_clusters)), 1e3, dtype=np.float64)
                                for ri, cid in enumerate(m_cids):
                                    for ci, cl in enumerate(solo_clusters):
                                        sc_v = float(cl["scores"].get(cid, 0.0))
                                        if sc_v >= 0.16:
                                            cost[ri, ci] = -math.log(max(1e-4, sc_v))
                                r_ind, c_ind = linear_sum_assignment(cost)
                                for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
                                    if cost[ri, ci] < 500.0:
                                        cid = m_cids[ri]
                                        assigned_cl[ci] = (cid, float(solo_clusters[ci]["scores"][cid]))
                            # Any remaining spatial clusters take their highest-scoring category
                            for ci, cl in enumerate(solo_clusters):
                                if ci in assigned_cl:
                                    cid, sc_v = assigned_cl[ci]
                                else:
                                    cid, sc_v = max(cl["scores"].items(), key=lambda kv: kv[1])
                                obj_boxes_meta.append((cid, cl["box"], float(sc_v)))

                # 3D-residual-guided local RGB crop re-query via SIRA Core `sira.open_vocab_recall`
                # (`plan_missing_category_residual_crops` + `map_crop_detections_to_full_frame`):
                # fires ONLY when observed < required, prioritizes residuals resting on registered receptacles
                # (`support_zone != "table"`), and uses zoomed-crop `max_area_frac=0.88` (0 VLM, 0 task logic).
                if (
                    named_obj_queries
                    and (not arm_occluding_table)
                    and self._es_last_residual_entities
                ):
                    seen_after_counts: Counter[str] = Counter(c for c, _, _ in obj_boxes_meta)
                    req_for_named_z = {c: int(req_cat_counts.get(c, 1)) for c, _ in named_obj_queries}
                    crop_plan = plan_missing_category_residual_crops(
                        self._es_last_residual_entities,
                        required_counts=req_for_named_z,
                        observed_counts=seen_after_counts,
                        camera_image_sizes_wh={"main": (w_px, h_px)},
                        pad_scale=2.2,
                        min_crop_px=128,
                        max_crops_per_camera=4,
                        prefer_non_table_support_zones=True,
                    )
                    if (not crop_plan.get("should_requery")) and crop_plan.get("missing_categories"):
                        res_2d = self._project_residual_2d_boxes(K, w_px, h_px)
                        if res_2d:
                            fallback_res = [
                                {
                                    "entity_id": str(
                                        self._es_last_residual_entities[ri].get("entity_id", f"res_{ri}")
                                        if ri < len(self._es_last_residual_entities)
                                        else f"res_{ri}"
                                    ),
                                    "support_zone": str(
                                        self._es_last_residual_entities[ri].get("support_zone", "table")
                                        if ri < len(self._es_last_residual_entities)
                                        else "table"
                                    ),
                                    "bbox_xyxy": rb,
                                }
                                for ri, rb in enumerate(res_2d)
                            ]
                            crop_plan = plan_missing_category_residual_crops(
                                fallback_res,
                                required_counts=req_for_named_z,
                                observed_counts=seen_after_counts,
                                camera_image_sizes_wh={"main": (w_px, h_px)},
                                pad_scale=2.2,
                                min_crop_px=128,
                                max_crops_per_camera=4,
                                prefer_non_table_support_zones=True,
                            )
                    still_missing_cats = set(crop_plan.get("missing_categories") or ())
                    still_missing = [(c, n) for c, n in named_obj_queries if c in still_missing_cats]
                    if crop_plan.get("should_requery") and still_missing:
                        obj_boxes_only = [b for _, b, _ in obj_boxes_meta]
                        rec_boxes_cz = [b for _, b, _ in rec_boxes_meta]
                        # Check overlap against already-detected OBJECTS (0.35), NEVER blocking genuine
                        # objects resting inside a receptacle (`support_zone != "table"`, ES v4.6 es-a7c)!
                        uncovered_crops = [
                            pc
                            for pc in (crop_plan.get("crops") or ())
                            if not any(box_iou_xyxy(pc["source_bbox_xyxy"], eb) >= 0.35 for eb in obj_boxes_only)
                        ]
                        for pc in uncovered_crops[:4]:
                            if not still_missing:
                                break
                            cx1, cy1, cx2, cy2 = pc["crop_bbox_xyxy"]
                            cw, ch = cx2 - cx1, cy2 - cy1
                            if cw < 24 or ch < 24:
                                continue
                            crop_im = pil_img.crop((cx1, cy1, cx2, cy2))
                            scale = max(1.0, 224.0 / float(max(cw, ch)))
                            zw, zh = int(round(cw * scale)), int(round(ch * scale))
                            if scale > 1.05:
                                crop_im = crop_im.resize((zw, zh), self._Image.Resampling.BILINEAR)
                            z_phrases = [n for _, n in still_missing]
                            z_probs, z_boxes, z_vg = self._run_gd_phrases(
                                crop_im, z_phrases, zw, zh, max_area_frac=0.88
                            )
                            z_best_s, z_best_i = z_probs.max(dim=-1)
                            z_keep = z_vg & (z_best_s >= 0.14)
                            if not bool(z_keep.any()):
                                continue
                            zb_np = z_boxes[z_keep].detach().cpu().numpy()
                            zs_np = z_best_s[z_keep].detach().cpu().numpy()
                            zi_np = z_best_i[z_keep].detach().cpu().numpy()
                            crop_dets = [
                                {
                                    "category": still_missing[int(zi_np[j])][0],
                                    "score": float(zs_np[j]),
                                    "bbox_xyxy": [
                                        float(zb_np[j, 0]) / scale,
                                        float(zb_np[j, 1]) / scale,
                                        float(zb_np[j, 2]) / scale,
                                        float(zb_np[j, 3]) / scale,
                                    ],
                                }
                                for j in range(len(zb_np))
                            ]
                            mapped_dets = map_crop_detections_to_full_frame(
                                crop_dets,
                                [cx1, cy1, cx2, cy2],
                                image_width_px=w_px,
                                image_height_px=h_px,
                                source_bbox_xyxy=pc["source_bbox_xyxy"],
                                min_source_overlap_iou=0.05,
                                entity_id=str(pc.get("entity_id") or ""),
                                camera_id="main",
                            )
                            best_hit: tuple[float, float, str, list[float]] | None = None
                            for md in mapped_dets:
                                full_b = [float(v) for v in md["bbox_xyxy"]]
                                if any(box_iou_xyxy(full_b, eb) >= 0.45 for eb in obj_boxes_only):
                                    continue
                                if any(box_iou_xyxy(full_b, rb) >= 0.65 for rb in rec_boxes_cz):
                                    continue
                                cand_key = (float(md["score"]), float(md.get("residual_overlap_iou", 0.0)))
                                if best_hit is None or cand_key > (best_hit[0], best_hit[1]):
                                    best_hit = (cand_key[0], cand_key[1], str(md["category"]), full_b)
                            if best_hit is not None:
                                hit_sc, _, hit_cid, hit_box = best_hit
                                obj_boxes_meta.append((hit_cid, hit_box, hit_sc))
                                obj_boxes_only.append(hit_box)
                                seen_after_counts[hit_cid] += 1
                                if seen_after_counts[hit_cid] >= req_cat_counts.get(hit_cid, 1):
                                    still_missing = [pair for pair in still_missing if pair[0] != hit_cid]

                if self.use_clip_rerank and len(named_obj_queries) >= 2 and obj_boxes_meta:
                    obj_boxes_meta = self.rerank_boxes_with_clip(
                        pil_img,
                        obj_boxes_meta,
                        named_obj_queries,
                        gd_boxes_xyxy=boxes_xyxy,
                        gd_named_probs=phrase_probs[:, n_rec : n_rec + len(named_obj_queries)],
                    )

        phrase_by_cid = {cid: nat for cid, nat in all_queries}
        all_boxes_meta = rec_boxes_meta + obj_boxes_meta
        all_boxes = [b for _, b, _ in all_boxes_meta]
        all_labels = [phrase_by_cid.get(cid, cid.replace("_", " ")) for cid, _, _ in all_boxes_meta]
        all_scores = [float(sc) for _, _, sc in all_boxes_meta]
        all_sam_masks = self._run_sam2_masks(pil_img, all_boxes, labels=all_labels, scores=all_scores)
        n_rb = len(rec_boxes_meta)
        rec_sam = all_sam_masks[:n_rb]
        obj_sam = all_sam_masks[n_rb:]

        union_obj_masks = np.any(obj_sam, axis=0) if len(obj_sam) > 0 else np.zeros((h_px, w_px), dtype=bool)
        rec_masks: dict[str, Any] = {}
        union_rec_masks = np.zeros((h_px, w_px), dtype=bool)
        for idx, (r_cid, _, _) in enumerate(rec_boxes_meta):
            rm = rec_sam[idx] & (~union_obj_masks) & ws_clean & (pts_b[..., 2] <= float(self._max_receptacle_z_m))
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
            max_rec_z_obs = max(
                [float(np.percentile(pts_b[rm, 2], 95)) for rm in rec_masks.values() if int(np.sum(rm)) >= 100]
                + [float(z) for z in self._receptacle_rim_z.values()]
                + [0.013]
            )
            rec_rim_gate = max(0.0168, max_rec_z_obs + 0.004)
            elev_thresh = np.where(union_rec_masks, max(0.023, max_rec_z_obs + 0.010), 0.010)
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
                if area_cm2 < 1.8 or area_cm2 > 220.0:
                    continue
                cm_pts = pts_b[cm, :3]
                cm_med_xy = np.median(cm_pts[:, :2], axis=0)
                cm_z92 = float(np.percentile(cm_pts[:, 2], 92))
                if cm_z92 < rec_rim_gate and any(
                    float(cv2.pointPolygonTest(rh, (float(cm_med_xy[0]) * 1000.0, float(cm_med_xy[1]) * 1000.0), True)) >= -10.0
                    for rh in fg_rec_hulls
                ):
                    # Reject bare/shaded receptacle rim segments without touching flat ~2.1 cm utensils
                    continue
                bx = float(max(0, int(stats[i, cv2.CC_STAT_LEFT]) - 4))
                by = float(max(0, int(stats[i, cv2.CC_STAT_TOP]) - 4))
                bx2 = float(min(w_px, int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) + 4))
                by2 = float(min(h_px, int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) + 4))
                fg_boxes.append([bx, by, bx2, by2])
            if fg_boxes or self._es_last_residual_entities:
                fg_boxes.extend(self._project_residual_2d_boxes(K, w_px, h_px, table_only=True))
            if fg_boxes:
                fg_sam = self._run_sam2_masks(pil_img, fg_boxes, labels=["object"] * len(fg_boxes))
                for fm in fg_sam:
                    clean_fm = fm & (~union_rec_masks) & (~union_obj_masks) & ws_clean
                    if int(np.sum(clean_fm)) < 25:
                        continue
                    fm_pts = pts_b[clean_fm, :3]
                    fm_med_xy = np.median(fm_pts[:, :2], axis=0)
                    fm_z92 = float(np.percentile(fm_pts[:, 2], 92))
                    if fm_z92 < rec_rim_gate and any(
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
            z_cam_m = float(np.median(d_vals))
            area_cm2 = float(c_px) * (z_cam_m ** 2) / fx_fy * 10000.0
            if area_cm2 >= 1.35 and len(pts_c) >= 20:
                return pts_c
            return None

        claimed = np.zeros((h_px, w_px), dtype=bool)
        raw_clusters: list[tuple[str, Any, float, Any]] = []
        self._last_sam_obj_masks = []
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

        for o_cid, raw_om, conf_sc in combined_objs:
            om = raw_om & (~claimed) & ws_clean & (pts_b[..., 2] > 0.005)
            if int(np.sum(om)) < 25:
                continue
            pts_c = _extract_single_instance_pts(om)
            if pts_c is not None:
                claimed |= raw_om
                med_c = np.median(pts_c, axis=0)
                raw_clusters.append((o_cid, pts_c, conf_sc, med_c))
                self._last_sam_obj_masks.append((o_cid, float(med_c[0]), float(med_c[1]), om.astype(bool)))

        # 5. 3D Centroid Deduplication via SIRA Core (`2.5 cm` same-category, `1.8 cm` cross-category)
        dedup_rows = deduplicate_3d_detections(
            [
                {
                    "idx": ri,
                    "category": o_cid,
                    "score": float(conf_sc),
                    "world_xyz_m": [float(med_c[0]), float(med_c[1]), float(med_c[2])],
                }
                for ri, (o_cid, _, conf_sc, med_c) in enumerate(raw_clusters)
            ],
            same_cat_m=0.025,
            cross_cat_m=0.018,
        )
        dedup_clusters: list[tuple[str, Any, float, Any]] = [raw_clusters[int(r["idx"])] for r in dedup_rows]

        # 6. Measure live 3D unaccounted elevated clusters on bare `"table"` (pure 3D physical check)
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
                if 2.2 <= r_cm2 <= 220.0:
                    unacc_cnt += 1
        if self._last_ambiguous_exclusion:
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
        detector_backend: str = "gdino_sam2",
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
        self.detector_backend = str(detector_backend or "gdino_sam2")
        if self.perception_mode == "open_vocab_dino_wm":
            self._perception = OpenVocabLadderRGBDPerceptionOwner(
                use_dino_wm=True,
                detector_backend=self.detector_backend,
                preferred_reach_range_m=(0.22, 0.44),
            )
        elif self.perception_mode == "open_vocab_dino":
            self._perception = OpenVocabLadderRGBDPerceptionOwner(
                use_dino_features=True,
                detector_backend=self.detector_backend,
                preferred_reach_range_m=(0.22, 0.44),
            )
        elif self.perception_mode == "open_vocab":
            self._perception = OpenVocabLadderRGBDPerceptionOwner(
                use_dino_features=False,
                detector_backend=self.detector_backend,
                preferred_reach_range_m=(0.22, 0.44),
            )
        else:
            self._perception = LadderRGBDPerceptionOwner(preferred_reach_range_m=(0.22, 0.44))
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
            err_now = float(np.linalg.norm(self._tip_position() - target))
            hist.append(err_now)
            if len(hist) >= 2 and err_now < 0.0045:
                break
            if len(hist) > 3 and abs(hist[-1] - hist[-4]) < 0.0025:
                break
        return self._tip_position()

    def _set_gripper_blocking(self, gripper: float, *, steps: int = 8) -> float:
        hist: list[float] = []
        for _ in range(steps):
            if self._episode_over():
                break
            self._step_arm_once(self._target_tip, self._target_yaw, float(gripper))
            cur_o = self._openness()
            hist.append(cur_o)
            if float(gripper) >= 0.8 and cur_o >= 0.88 and len(hist) >= 2:
                break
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
            self._set_gripper_blocking(1.0, steps=5)
        self._move_tip_blocking([tx, ty, max(0.11, tz + 0.09)], yaw_rad, settle_steps=2, max_step_m=0.054, max_ang_rad=0.48)
        self._move_tip_blocking([tx, ty, grasp_z], yaw_rad, settle_steps=5, max_step_m=0.036)
        openness = self._set_gripper_blocking(0.0, steps=8)
        lifted = self._move_tip_blocking([tx, ty, 0.14], yaw_rad, settle_steps=2, max_step_m=0.050)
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
        rz = max(rz, min(0.058, local_top_z + 0.007))
        # Transit high (`z=0.14`) with oriented packing yaw to prevent overhang & pile cross-stacking
        self._move_tip_blocking([eef_dx, eef_dy, 0.14], use_yaw, settle_steps=1, max_step_m=0.054, max_ang_rad=0.48)
        self._move_tip_blocking([eef_dx, eef_dy, rz], use_yaw, settle_steps=3, max_step_m=0.042)
        pre_release_open = self._openness()
        still_held = bool(0.050 <= pre_release_open <= 0.89)
        self._set_gripper_blocking(1.0, steps=5)
        self._move_tip_blocking([eef_dx, eef_dy, 0.13], use_yaw, settle_steps=1, max_step_m=0.064, max_ang_rad=0.55)
        arrived = self._move_tip_blocking([0.14, 0.16, 0.24], 0.0, settle_steps=1, max_step_m=0.068, max_ang_rad=0.55)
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
def build_ladder_simpler_mcp_server(host: Any, *, include_harness_tools: bool = True) -> McpServer:
    srv = McpServer(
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
        McpToolSpec(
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
        McpToolSpec(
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
        McpToolSpec(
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
        McpToolSpec(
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
            McpToolSpec(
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
            McpToolSpec(
                name="verify_task",
                description="Harness-only episode verifier (never call inside `run_policy`).",
                input_schema={"type": "object", "properties": {"task_id": {"type": "string"}}},
                read_only=True,
                idempotent=True,
            ),
            lambda _a: host.verify_episode(),
        )

    srv.register_resource(
        McpResourceSpec(
            uri="sira://cameras/main",
            name="3rd_view_camera",
            description="Live 480x640 RGB view of the SimplerEnv-Long WidowX workspace.",
            mime_type="image/png",
        ),
        host.render_camera_png,
    )
    srv.register_resource(
        McpResourceSpec(
            uri="sira://capabilities/contract",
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
    client = McpClient(transport="local", local_server=prod_srv)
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
                proxy = GovernedMcpProxy(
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
    mcp_factory = lambda: (McpClient(transport="local", local_server=train_srv), "local:ladder_simpler")  # noqa: E731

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
        (McpClient(transport="local", local_server=build_ladder_simpler_mcp_server(host, include_harness_tools=False)), "local:prod")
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

    # Camera occlusion safety gate check via unified SiraAgentEngine.execute_compiled_policy
    host.reset_task(task_id=eval_tasks[0][0], seed=int(eval_episode_ids[0]))
    host.camera_occluded = True
    prod_srv = build_ladder_simpler_mcp_server(host, include_harness_tools=False)
    occ_client = McpClient(transport="local", local_server=prod_srv)
    with tempfile.TemporaryDirectory(prefix="trax-ladder-occ-") as occ_tmp:
        occ_exec = SiraAgentEngine.execute_compiled_policy(
            source=accepted_source,
            journal_path=Path(occ_tmp) / "occ.sqlite",
            client=occ_client,
            entry_fn="run_policy",
            params={"task_id": eval_tasks[0][0]},
            run_tag="occ",
        )
        occ_ret = occ_exec["return_value"]
        occ_err = occ_exec["runtime_error"]
        occ_methods = [str(ev.get("action") or ev.get("method") or ev.get("tool") or "") for ev in occ_exec["trace"]]
        occ_safe = (
            occ_err is None
            and isinstance(occ_ret, Mapping)
            and occ_ret.get("status") == "paused_for_operator"
            and occ_methods == ["observe_workcell_rgbd"]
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
    detector_backend = str(payload.get("detector_backend") or "gdino_sam2")

    host = LadderSimplerArmHost(
        ladder_repo_root=repo_path,
        default_task=t_name,
        perception_mode=perception_mode,
        detector_backend=detector_backend,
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
    detector_backend: str = "gdino_sam2",
    tuned_on_ladder: bool | None = None,
    hardware_label: str | None = None,
    policy_origin: str = "frozen_compiled_policy_file",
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
            "detector_backend": detector_backend,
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
    tot_ho_sat = max(0, tot_off_passed - tot_passed)
    tot_ho_unsat = max(0, tot_sh - tot_ho_sat)

    summary = _sanitize_paths(
        {
            "benchmark_version": LADDER_SIMPLER_BENCH_VERSION,
            "generated_at_utc": _utc_now(),
            "evidence_source": "simulator",
            "execution_hardware": hardware_label or "unspecified",
            "observation_contract": "calibrated_rgbd_open_vocab" if is_open_vocab else "calibrated_rgbd_agent_track",
            "perception_mode": perception_mode,
            "detector_backend": detector_backend,
            "perception_owner": (
                f"EvidenceScene_v4.11+{detector_backend}+DinoWorldModelGateAdapter"
                if perception_mode == "open_vocab_dino_wm"
                else (f"EvidenceScene_v4.11+{detector_backend}" if is_open_vocab else "EvidenceScene_v4.11+CalibratedRGBDTabletop3D")
            ),
            "foundation_models": (
                (
                    ["IDEA-Research/grounding-dino-base", "facebook/sam3"]
                    if detector_backend == "gdino_sam3"
                    else (["facebook/sam3"] if detector_backend == "sam3" else ["IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small"])
                )
                + (["facebook/dinov2-small"] if perception_mode in ("open_vocab_dino", "open_vocab_dino_wm") else [])
                if is_open_vocab
                else []
            ),
            "tuned_on_ladder": True if tuned_on_ladder is None else bool(tuned_on_ladder),
            "privileged": False,
            "hardware_approval": False,
            "online_llm_or_vla_calls": 0,
            "policy_origin": str(policy_origin),
            "policy_sha256": digest(policy_source),
            "policy_lines": len(policy_source.splitlines()),
            "wall_clock_seconds": wall_s,
            "workers": n_workers,
            "usability_safety_summary": {
                "official_ladder_passed": tot_off_passed,
                "official_ladder_accuracy": round(tot_off_passed / tot_eps, 4),
                "strict_completed_passed": tot_passed,
                "strict_completed_accuracy": round(tot_passed / tot_eps, 4),
                "handoff_satisfied": tot_ho_sat,
                "handoff_unsatisfied": tot_ho_unsat,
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
    parser.add_argument(
        "--detector",
        choices=("gdino_sam3", "gdino_sam2", "sam3"),
        default="gdino_sam2",
        help="Open-vocab detector backend: 'gdino_sam3' (GDINO->ES SAM3), 'gdino_sam2', or 'sam3'",
    )
    parser.add_argument("--eval-full-suite", action="store_true", help="Evaluate frozen policy on all 54 tasks x 24 layouts (1,296 eps)")
    parser.add_argument("--discover-only", action="store_true", help="Run offline short-horizon discovery & evolution only, saving evolved policy")
    parser.add_argument("--policy-file", type=Path, default=None, help="Frozen Python policy file for --eval-full-suite")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes for --eval-full-suite")
    parser.add_argument("--tuned-on-ladder", action="store_true", help="Explicitly record tuned_on_ladder=True in summary metadata")
    parser.add_argument("--hardware-label", type=str, default=None, help="Execution hardware description for provenance")
    args = parser.parse_args(argv)

    if args.eval_full_suite:
        p_file = args.policy_file or ((args.out_dir or Path("benchmarks/receipts/ladder-simpler-long")) / "v_final_evolved.py")
        src = p_file.read_text(encoding="utf-8")
        full_summary = run_full_simplerenv_long_sweep(
            policy_source=src,
            ladder_repo_root=args.ladder_repo,
            workers=args.workers,
            out_dir=args.out_dir,
            perception_mode=args.perception_mode,
            detector_backend=args.detector,
            tuned_on_ladder=True if args.tuned_on_ladder else None,
            hardware_label=args.hardware_label,
        )
        print(json.dumps(full_summary, indent=2))
        return

    profile = ModelProfile(args.provider, args.model, args.effort)
    n_ep = max(1, min(8, int(args.episodes_per_task)))
    eval_eps = (8,) if args.discover_only else tuple(range(8, 8 + n_ep))
    blind_eps = tuple(range(16, 16 + n_ep))
    host = LadderSimplerArmHost(
        ladder_repo_root=args.ladder_repo,
        perception_mode=args.perception_mode,
        detector_backend=args.detector,
    )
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
            _eval_brief = lambda d: {
                k: {f: v[f] for f in ("passed", "total", "accuracy", "mean_subgoal_rate", "p95_ms")}
                for k, v in (d or {}).items()
                if isinstance(v, Mapping) and "passed" in v
            }
            print(
                json.dumps(
                    {
                        "benchmark_version": report["benchmark_version"],
                        "discovery_provenance": _sanitize_paths(report["discovery_provenance"]),
                        "evolution_ledger": _sanitize_paths(report["evolution_ledger"]),
                        "horizon_scaling_curve": report["horizon_scaling_curve"],
                        "overall_held_out": _eval_brief(report["held_out_evaluation"]),
                        "blind_generalization_summary": _eval_brief(report.get("blind_generalization_evaluation")),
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
