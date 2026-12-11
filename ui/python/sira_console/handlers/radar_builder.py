"""Dynamic receipt-backed builder for Overall Total Radar and 4 Per-Leaderboard Sub-Dimension Radars.

Strictly honors `scope == "unrun"` and empty `receipt_path` without falling back to legacy pre-reset receipts or
hardcoded historical scores.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping

from ..journal_reader import read_optional_json


def _priority_rank(priority: str) -> int:
    m = re.search(r"\bP(\d)\b", str(priority or ""), re.IGNORECASE)
    return int(m.group(1)) if m else 9


def _priority_tag(priority: str) -> str:
    m = re.search(r"\b(P\d)\b", str(priority or ""), re.IGNORECASE)
    return m.group(1).upper() if m else "P-"


def _is_unrun(axis: Mapping[str, Any] | None) -> bool:
    if not axis:
        return True
    return str(axis.get("scope") or "").strip().lower() == "unrun"


def _axis_sira_value(axis: Mapping[str, Any] | None) -> float:
    if not axis or _is_unrun(axis):
        return 0.0
    raw = axis.get("sira_value")
    if isinstance(raw, (int, float)):
        return round(float(raw), 1)
    try:
        return round(float(raw), 1) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _axis_receipt_path(axis: Mapping[str, Any] | None) -> str:
    if not axis or _is_unrun(axis):
        return ""
    return str(axis.get("receipt_path") or "").strip()


def _read_receipt(root: Path, rel_path: str | None) -> dict[str, Any]:
    if not rel_path:
        return {}
    rel = str(rel_path).strip().removeprefix("benchmarks/receipts/").lstrip("/")
    if not rel or ".." in Path(rel).parts:
        return {}
    cand = (root / rel).resolve()
    try:
        cand.relative_to(root.resolve())
    except ValueError:
        return {}
    return read_optional_json(cand) or {}


def _aggregate_scope(axes: list[Mapping[str, Any]], default_label: str = "v0.1 Pending") -> tuple[str, str]:
    if not axes or all(_is_unrun(a) for a in axes):
        first_lbl = str((axes[0] if axes else {}).get("scope_label") or "").strip()
        return "unrun", first_lbl or default_label
    if all(str(a.get("scope") or "") == "full_frozen" for a in axes):
        return "full_frozen", "Full Suite Frozen"
    if any(str(a.get("scope") or "") in ("full_frozen", "partial_unseen") for a in axes):
        return "partial_unseen", "Partial / Unseen"
    return "diagnostic", "Diagnostic"


def build_multi_radar_views(root: Path, progress: Mapping[str, Any]) -> dict[str, Any]:
    """Derive 1 Overall 4-Leaderboard Total Radar + 4 Per-Leaderboard Sub-Item Radars from active receipts only."""
    raw_cards = [c for c in (progress.get("leaderboards_summary") or []) if isinstance(c, Mapping)]
    cards = sorted(raw_cards, key=lambda c: _priority_rank(str(c.get("priority") or "")))
    card_by_id = {str(c.get("id")): c for c in cards}
    axes_list = [a for a in (progress.get("axes") or []) if isinstance(a, Mapping)]
    axes_by_id = {str(a.get("axis_id")): a for a in axes_list}

    def _board_pri(bid: str, default: str) -> str:
        c = card_by_id.get(bid)
        return _priority_tag(str(c.get("priority") or "")) if c else default

    def _board_version(bid: str, fallback_axis: Mapping[str, Any] | None = None) -> str:
        c = card_by_id.get(bid)
        if c and c.get("frozen_version"):
            return str(c["frozen_version"])
        if fallback_axis and fallback_axis.get("sira_version"):
            return str(fallback_axis["sira_version"])
        return "v0.1 (pending)"

    # ---- 1. LADDER (P0) Sub-Dimension Radar & Overall Mean ----
    se_full_ax = axes_by_id.get("ladder_se_full")
    se_lite_ax = axes_by_id.get("ladder_se_lite")
    ra_full_ax = axes_by_id.get("ladder_ra_full")
    ra_lite_ax = axes_by_id.get("ladder_ra_lite")
    rl_full_ax = axes_by_id.get("ladder_rl_full")

    se_full = _axis_sira_value(se_full_ax)
    se_lite = _axis_sira_value(se_lite_ax)
    ra_full = _axis_sira_value(ra_full_ax)
    rl_val = _axis_sira_value(rl_full_ax)

    ladder_axes: list[dict[str, Any]] = []
    if se_full_ax:
        ladder_axes.append({**dict(se_full_ax), "sira_value": se_full, "receipt_path": _axis_receipt_path(se_full_ax), "label_top": "SimplerEnv", "label_sub": "Full (54×24)"})
    if se_lite_ax:
        ladder_axes.append({**dict(se_lite_ax), "sira_value": se_lite, "receipt_path": _axis_receipt_path(se_lite_ax), "label_top": "SimplerEnv", "label_sub": "Lite"})
    if ra_full_ax:
        ladder_axes.append({**dict(ra_full_ax), "sira_value": ra_full, "receipt_path": _axis_receipt_path(ra_full_ax), "label_top": "RobotArena", "label_sub": "Full (47×8)"})
    if ra_lite_ax:
        ra_lite_val = _axis_sira_value(ra_lite_ax)
        ladder_axes.append({**dict(ra_lite_ax), "sira_value": ra_lite_val, "receipt_path": _axis_receipt_path(ra_lite_ax), "label_top": "RobotArena", "label_sub": "Lite (4×8)"})
    if rl_full_ax:
        ladder_axes.append({**dict(rl_full_ax), "sira_value": rl_val, "receipt_path": _axis_receipt_path(rl_full_ax), "label_top": "RoboLab", "label_sub": "Lite (4×8)"})

    ladder_3suite_mean = round((se_full + ra_full + rl_val) / 3.0, 1)
    ladder_scope, ladder_scope_lbl = _aggregate_scope(
        [a for a in (se_full_ax, se_lite_ax, ra_full_ax, rl_full_ax) if a is not None]
    )
    ladder_primary_receipt = (
        _axis_receipt_path(se_full_ax)
        or _axis_receipt_path(ra_full_ax)
        or _axis_receipt_path(rl_full_ax)
        or _axis_receipt_path(se_lite_ax)
    )

    # ---- 2. RoboColiseum (P1) 4 Sub-Boards Radar & Overall 4-Board PBW ----
    rc_other_axis = axes_by_id.get("robocoliseum_other") or {}
    rc_fine_axis = axes_by_id.get("robocoliseum_finemanip") or {}
    rc_fine_path = _axis_receipt_path(rc_fine_axis)
    rc_panel_path = _axis_receipt_path(rc_other_axis)
    rc_rec = _read_receipt(root, rc_panel_path) if rc_panel_path else {}
    per_bd = rc_rec.get("per_board_pbw") if isinstance(rc_rec.get("per_board_pbw"), Mapping) else {}

    rc_fine_val = (
        _axis_sira_value(rc_fine_axis)
        if not _is_unrun(rc_fine_axis)
        else (round(float(per_bd["finemanip"]) * 100.0, 1) if isinstance(per_bd.get("finemanip"), (int, float)) else 0.0)
    )
    rc_wbc_val = round(float(per_bd["wbc"]) * 100.0, 1) if isinstance(per_bd.get("wbc"), (int, float)) else 0.0
    rc_crsemb_val = round(float(per_bd["crsemb"]) * 100.0, 1) if isinstance(per_bd.get("crsemb"), (int, float)) else 0.0
    rc_dex_val = round(float(per_bd["dexmanip"]) * 100.0, 1) if isinstance(per_bd.get("dexmanip"), (int, float)) else 0.0

    if isinstance(rc_rec.get("four_board_equal_weighted_pbw"), (int, float)):
        rc_overall_pbw = round(float(rc_rec["four_board_equal_weighted_pbw"]) * 100.0, 1)
    elif not _is_unrun(rc_other_axis) or not _is_unrun(rc_fine_axis):
        rc_overall_pbw = round((rc_fine_val + rc_wbc_val + rc_crsemb_val + rc_dex_val) / 4.0, 1)
    else:
        rc_overall_pbw = 0.0

    rc_fine_scope = "unrun" if (_is_unrun(rc_fine_axis) and not rc_rec) else str(rc_fine_axis.get("scope") or "partial_unseen")
    rc_other_scope = "unrun" if (_is_unrun(rc_other_axis) and not rc_rec) else str(rc_other_axis.get("scope") or "diagnostic")
    rc_fine_scope_lbl = str(rc_fine_axis.get("scope_label") or ("v0.1 Pending" if rc_fine_scope == "unrun" else "Unseen Panel"))
    rc_other_scope_lbl = str(rc_other_axis.get("scope_label") or ("v0.1 Pending" if rc_other_scope == "unrun" else "Sub-Board Panel"))
    rc_ver = str(rc_other_axis.get("sira_version") or rc_fine_axis.get("sira_version") or "v0.1 (pending)")
    rc_sample = str(rc_other_axis.get("sample_text") or "Pending v0.1 CaP")

    rc_axes = [
        {
            "axis_id": "rc_sub_fine",
            "group": "RoboColiseum",
            "label_top": "FineManip",
            "label_sub": "Fine Manipulation",
            "metric_label": "PBW × 100",
            "scale": 100.0,
            "sira_value": rc_fine_val,
            "scope": rc_fine_scope,
            "scope_label": rc_fine_scope_lbl,
            "sira_version": str(rc_fine_axis.get("sira_version") or rc_ver),
            "sample_text": str(rc_fine_axis.get("sample_text") or rc_sample),
            "leader_name": "Auriga (FineManip #1)",
            "leader_value": 60.7,
            "secondary_name": "GPT-6.2 Astra (#3)",
            "secondary_value": 27.4,
            "receipt_path": rc_fine_path,
        },
        {
            "axis_id": "rc_sub_wbc",
            "group": "RoboColiseum",
            "label_top": "WBC",
            "label_sub": "Whole-Body Ctrl",
            "metric_label": "PBW × 100",
            "scale": 100.0,
            "sira_value": rc_wbc_val,
            "scope": rc_other_scope,
            "scope_label": rc_other_scope_lbl,
            "sira_version": rc_ver,
            "sample_text": rc_sample,
            "leader_name": "Auriga (WBC #1)",
            "leader_value": 51.5,
            "secondary_name": "GPT-6.2 Astra (#3)",
            "secondary_value": 27.4,
            "receipt_path": rc_panel_path,
        },
        {
            "axis_id": "rc_sub_crsemb",
            "group": "RoboColiseum",
            "label_top": "CrSemb",
            "label_sub": "Cross-Embodiment",
            "metric_label": "PBW × 100",
            "scale": 100.0,
            "sira_value": rc_crsemb_val,
            "scope": rc_other_scope,
            "scope_label": rc_other_scope_lbl,
            "sira_version": rc_ver,
            "sample_text": rc_sample,
            "leader_name": "Auriga (CrSemb #1)",
            "leader_value": 37.1,
            "secondary_name": "GPT-6.2 Astra (#3)",
            "secondary_value": 27.4,
            "receipt_path": rc_panel_path,
        },
        {
            "axis_id": "rc_sub_dex",
            "group": "RoboColiseum",
            "label_top": "DexManip",
            "label_sub": "Dexterous Hand",
            "metric_label": "PBW × 100",
            "scale": 100.0,
            "sira_value": rc_dex_val,
            "scope": rc_other_scope,
            "scope_label": rc_other_scope_lbl,
            "sira_version": rc_ver,
            "sample_text": rc_sample,
            "leader_name": "Auriga (Dex #1)",
            "leader_value": 20.1,
            "secondary_name": "GPT-6.2 Astra (#3)",
            "secondary_value": 20.1,
            "receipt_path": rc_panel_path,
        },
    ]
    rc_board_scope, rc_board_scope_lbl = _aggregate_scope([rc_fine_axis, rc_other_axis])

    # ---- 3. RoboDojo (P2) 4 Non-Open Dimensions Radar ----
    rd_axis = axes_by_id.get("robodojo_separate") or {}
    rd_path = _axis_receipt_path(rd_axis)
    rd_rec = _read_receipt(root, rd_path) if rd_path else {}
    rd_agg = rd_rec.get("aggregate") if isinstance(rd_rec.get("aggregate"), Mapping) else {}
    rd_dims = rd_agg.get("populated_dimensions") if isinstance(rd_agg.get("populated_dimensions"), Mapping) else {}
    rd_leader_avg = float(rd_axis.get("leader_value") or 45.9)
    rd_sec_avg = float(rd_axis.get("secondary_value") or 27.6)

    def _rd_dim_val(name: str) -> float:
        if _is_unrun(rd_axis) or not rd_dims:
            return 0.0
        d = rd_dims.get(name)
        if isinstance(d, Mapping) and isinstance(d.get("mean_score_100"), (int, float)):
            return round(float(d["mean_score_100"]), 1)
        return 0.0

    rd_vals = [_rd_dim_val("Generalization"), _rd_dim_val("Long-Horizon"), _rd_dim_val("Memory"), _rd_dim_val("Precision")]
    if _is_unrun(rd_axis):
        rd_overall = 0.0
        rd_scope = "unrun"
        rd_scope_lbl = str(rd_axis.get("scope_label") or "Paused")
    else:
        rd_overall = _axis_sira_value(rd_axis) if rd_axis.get("sira_value") is not None else round(sum(rd_vals) / 4.0, 1)
        rd_scope = str(rd_axis.get("scope") or "diagnostic")
        rd_scope_lbl = str(rd_axis.get("scope_label") or "Separate Track")
    rd_ver = str(rd_axis.get("sira_version") or "v0.1 (paused)")
    rd_sample = str(rd_axis.get("sample_text") or "Pending v0.1 CaP")

    rd_axes = [
        {
            "axis_id": f"rd_dim_{key.lower()}",
            "group": "RoboDojo",
            "label_top": key,
            "label_sub": sub_lbl,
            "metric_label": "Score / 100",
            "scale": 100.0,
            "sira_value": val,
            "scope": rd_scope,
            "scope_label": rd_scope_lbl,
            "sira_version": rd_ver,
            "sample_text": rd_sample,
            "leader_name": "WorldScape-R²SI (4-Dim Avg)",
            "leader_value": rd_leader_avg,
            "secondary_name": "GPT-6-Astra (4-Dim Avg)",
            "secondary_value": rd_sec_avg,
            "receipt_path": rd_path,
        }
        for (key, sub_lbl, val) in (
            ("Generalization", "Unseen Variants", rd_vals[0]),
            ("Long-Horizon", "Multi-Stage Tasks", rd_vals[1]),
            ("Memory", "History-Dependent", rd_vals[2]),
            ("Precision", "Fine Alignment", rd_vals[3]),
        )
    ]

    # ---- 4. RoboCasa365 (P3) Target50 Splits Radar ----
    rc365_at = axes_by_id.get("robocasa_atomic") or {}
    rc365_cs = axes_by_id.get("robocasa_comp_seen") or {}
    rc365_cu = axes_by_id.get("robocasa_comp_unseen") or {}
    v_at = _axis_sira_value(rc365_at)
    v_cs = _axis_sira_value(rc365_cs)
    v_cu = _axis_sira_value(rc365_cu)
    rc365_scope, rc365_scope_lbl = _aggregate_scope([rc365_at, rc365_cs, rc365_cu], default_label="Paused")
    rc365_weighted = 0.0 if rc365_scope == "unrun" else round((18.0 * v_at + 16.0 * v_cs + 16.0 * v_cu) / 50.0, 1)
    rc365_receipt = _axis_receipt_path(rc365_cu) or _axis_receipt_path(rc365_cs) or _axis_receipt_path(rc365_at)
    rc365_ver = str(rc365_at.get("sira_version") or "v0.1 (paused)")

    rc365_axes: list[dict[str, Any]] = [
        {
            "axis_id": "rc365_weighted",
            "group": "RoboCasa365",
            "label_top": "Target50 Weighted",
            "label_sub": "18 / 16 / 16 Split",
            "metric_label": "Official SR (%)",
            "scale": 100.0,
            "sira_value": rc365_weighted,
            "scope": rc365_scope,
            "scope_label": rc365_scope_lbl,
            "sira_version": rc365_ver,
            "sample_text": str(rc365_at.get("sample_text") or "18/16/16 weights"),
            "leader_name": "HexaShell (#1)",
            "leader_value": 79.5,
            "secondary_name": "HexaShell (0-skill)",
            "secondary_value": 59.3,
            "receipt_path": rc365_receipt,
        },
    ]
    if rc365_at:
        rc365_axes.append({**dict(rc365_at), "sira_value": v_at, "receipt_path": _axis_receipt_path(rc365_at), "label_top": "Atomic-Seen", "label_sub": "Weight 18/50"})
    if rc365_cs:
        rc365_axes.append({**dict(rc365_cs), "sira_value": v_cs, "receipt_path": _axis_receipt_path(rc365_cs), "label_top": "Composite-Seen", "label_sub": "Weight 16/50"})
    if rc365_cu:
        rc365_axes.append({**dict(rc365_cu), "sira_value": v_cu, "receipt_path": _axis_receipt_path(rc365_cu), "label_top": "Composite-Unseen", "label_sub": "Weight 16/50"})

    # ---- Overall 4-Leaderboard Total Score Radar (ordered strictly by Priority P0 -> P1 -> P2 -> P3) ----
    overall_by_board: dict[str, dict[str, Any]] = {
        "LADDER": {
            "axis_id": "overall_ladder",
            "group": "LADDER",
            "label_top": f"{_board_pri('LADDER', 'P0')} · LADDER",
            "label_sub": "3-Suite Mean (SE / RA / RL)",
            "metric_label": "Mean SR (%)",
            "scale": 100.0,
            "sira_value": ladder_3suite_mean,
            "scope": ladder_scope,
            "scope_label": ladder_scope_lbl,
            "sira_version": _board_version("LADDER", se_full_ax),
            "sample_text": "SE + RA + RL",
            "leader_name": "GPT-6 Astra (Full #1)",
            "leader_value": 63.3,
            "secondary_name": "PSP-Agent / Base",
            "secondary_value": 53.0,
            "receipt_path": ladder_primary_receipt,
        },
        "RoboColiseum": {
            "axis_id": "overall_robocoliseum",
            "group": "RoboColiseum",
            "label_top": f"{_board_pri('RoboColiseum', 'P1')} · RoboColiseum",
            "label_sub": "4-Board Equal PBW×100",
            "metric_label": "PBW × 100",
            "scale": 100.0,
            "sira_value": rc_overall_pbw,
            "scope": rc_board_scope,
            "scope_label": rc_board_scope_lbl,
            "sira_version": _board_version("RoboColiseum", rc_other_axis),
            "sample_text": "4 sub-boards",
            "leader_name": "Auriga (Overall #1)",
            "leader_value": 42.3,
            "secondary_name": "GPT-6.2 Astra (#3)",
            "secondary_value": 27.4,
            "receipt_path": rc_panel_path or rc_fine_path,
        },
        "RoboDojo": {
            "axis_id": "overall_robodojo",
            "group": "RoboDojo",
            "label_top": f"{_board_pri('RoboDojo', 'P2')} · RoboDojo",
            "label_sub": "4-Dim Avg (w/o Open)",
            "metric_label": "Avg Score / 100",
            "scale": 100.0,
            "sira_value": rd_overall,
            "scope": rd_scope,
            "scope_label": rd_scope_lbl,
            "sira_version": _board_version("RoboDojo", rd_axis),
            "sample_text": "4 non-Open dims",
            "leader_name": "WorldScape-R²SI (#1)",
            "leader_value": 45.9,
            "secondary_name": "GPT-6-Astra (Pure)",
            "secondary_value": 27.6,
            "receipt_path": rd_path,
        },
        "RoboCasa365": {
            "axis_id": "overall_robocasa365",
            "group": "RoboCasa365",
            "label_top": f"{_board_pri('RoboCasa365', 'P3')} · RoboCasa365",
            "label_sub": "18/16/16 Weighted SR%",
            "metric_label": "Official SR (%)",
            "scale": 100.0,
            "sira_value": rc365_weighted,
            "scope": rc365_scope,
            "scope_label": rc365_scope_lbl,
            "sira_version": _board_version("RoboCasa365", rc365_at),
            "sample_text": "Target50 splits",
            "leader_name": "HexaShell (#1)",
            "leader_value": 79.5,
            "secondary_name": "HexaShell (0-skill)",
            "secondary_value": 59.3,
            "receipt_path": rc365_receipt,
        },
    }

    board_specs: dict[str, dict[str, Any]] = {
        "LADDER": {
            "board_id": "LADDER",
            "priority": _board_pri("LADDER", "P0"),
            "title": "LADDER",
            "subtitle": (
                f"v0.1 pending · #1 63.3%"
                if ladder_scope == "unrun"
                else f"3-suite {ladder_3suite_mean:.1f}% · SE-Lite {se_lite:.1f}%"
            ),
            "metric_unit": "%",
            "headline_sira": ladder_3suite_mean,
            "headline_leader": 63.3,
            "axes": ladder_axes,
        },
        "RoboColiseum": {
            "board_id": "RoboColiseum",
            "priority": _board_pri("RoboColiseum", "P1"),
            "title": "RoboColiseum",
            "subtitle": (
                "v0.1 pending · vs Auriga 42.3"
                if rc_board_scope == "unrun"
                else f"4-board PBW {rc_overall_pbw:.1f} vs Auriga 42.3"
            ),
            "metric_unit": "",
            "headline_sira": rc_overall_pbw,
            "headline_leader": 42.3,
            "axes": rc_axes,
        },
        "RoboDojo": {
            "board_id": "RoboDojo",
            "priority": _board_pri("RoboDojo", "P2"),
            "title": "RoboDojo",
            "subtitle": (
                f"{rd_scope_lbl.lower()} · vs #1 avg 45.9"
                if rd_scope == "unrun"
                else f"4-dim {rd_overall:.1f} vs #1 avg 45.9"
            ),
            "metric_unit": "",
            "headline_sira": rd_overall,
            "headline_leader": 45.9,
            "axes": rd_axes,
        },
        "RoboCasa365": {
            "board_id": "RoboCasa365",
            "priority": _board_pri("RoboCasa365", "P3"),
            "title": "RoboCasa365",
            "subtitle": (
                f"{rc365_scope_lbl.lower()} · vs HexaShell 79.5%"
                if rc365_scope == "unrun"
                else f"Target50 {rc365_weighted:.1f}% vs HexaShell 79.5%"
            ),
            "metric_unit": "%",
            "headline_sira": rc365_weighted,
            "headline_leader": 79.5,
            "axes": rc365_axes,
        },
    }

    ordered_ids = [str(c.get("id")) for c in cards if str(c.get("id")) in overall_by_board]
    for fallback_id in ("LADDER", "RoboColiseum", "RoboDojo", "RoboCasa365"):
        if fallback_id not in ordered_ids:
            ordered_ids.append(fallback_id)

    return {
        "overall_radar": {
            "title": "Overall Standing",
            "subtitle": "0–100 normalized · clean v0.1 Two-Phase CaP slate",
            "axes": [overall_by_board[bid] for bid in ordered_ids if len(overall_by_board[bid]) > 0],
        },
        "board_radars": [
            board_specs[bid] for bid in ordered_ids if bid in board_specs and len(board_specs[bid]["axes"]) >= 3
        ],
    }
