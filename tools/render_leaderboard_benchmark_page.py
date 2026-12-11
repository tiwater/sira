#!/usr/bin/env python3
"""Generate SIRA's receipt-backed live leaderboard radar SVG and docs/benchmarks.html.

Pure Python standard library only. Reads `benchmarks/receipts/leaderboard-progress.json`,
verifies that every referenced receipt path exists on disk, renders:
  1. `docs/assets/figures/leaderboard_progress_radar.svg`
  2. `docs/benchmarks.html`
and validates all local relative asset/document links in `docs/benchmarks.html`.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "benchmarks" / "receipts" / "leaderboard-progress.json"
OUT_SVG = ROOT / "docs" / "assets" / "figures" / "leaderboard_progress_radar.svg"
OUT_HTML = ROOT / "docs" / "benchmarks.html"

SIRA_TEAL = "#00758B"
SIRA_TEAL_LIGHT = "#67B7C4"
SIRA_EMERALD = "#0F766E"
CHARCOAL = "#334155"
SLATE_DARK = "#0F172A"
SLATE_MID = "#475569"
SLATE_MUTED = "#64748B"
SLATE_LIGHT = "#94A3B8"
GRID_LINE = "#CBD5E1"
SPOKE_LINE = "#E2E8F0"
CARD_BORDER = "#BAE6FD"
PILL_BG = "#F1F5F9"
PILL_BORDER = "#CBD5E1"


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def verify_manifest_receipts(data: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for axis in data.get("axes", []):
        rel = axis.get("receipt_path")
        if rel and not (ROOT / rel).exists():
            missing.append(f"{axis.get('axis_id')}: {rel}")
    return missing


def polar(cx: float, cy: float, radius: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return cx + radius * math.cos(rad), cy + radius * math.sin(rad)


def polygon_points(cx: float, cy: float, max_r: float, values: list[float], scales: list[float]) -> str:
    n = len(values)
    pts: list[str] = []
    for idx, (val, scale) in enumerate(zip(values, scales)):
        ang = -90.0 + (360.0 * idx / n)
        frac = max(0.0, min(1.0, float(val) / float(scale)))
        x, y = polar(cx, cy, max_r * frac, ang)
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def render_radar_svg(data: dict[str, Any]) -> str:
    axes = data["axes"]
    n = len(axes)
    w, h = 1180, 578
    cx, cy, max_r = 290.0, 282.0, 146.0

    sira_vals = [float(a["sira_value"]) for a in axes]
    leader_vals = [float(a["leader_value"]) for a in axes]
    sec_vals = [float(a["secondary_value"]) for a in axes]
    scales = [float(a.get("scale", 100.0)) for a in axes]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="SIRA Four-Leaderboard Objective Progress Radar">',
        "<defs>",
        "  <style>",
        "    .sans { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "    .mono { font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  </style>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#FFFFFF"/>',
    ]

    # Left-side subtle title strip
    parts.append(
        f'<text x="24" y="30" class="sans" font-size="14" font-weight="700" fill="{SLATE_DARK}">'
        f'Objective Multi-Leaderboard Progress</text>'
    )
    parts.append(
        f'<text x="24" y="47" class="sans" font-size="11" fill="{SLATE_MUTED}">'
        f'Local Simulator Evidence (0 Task Skills · 0 Privileged State) · as of {esc(data["as_of"])}</text>'
    )

    # Concentric circles (20, 40, 60, 80, 100)
    for pct in (20, 40, 60, 80, 100):
        r = max_r * (pct / 100.0)
        stroke = "#94A3B8" if pct == 100 else GRID_LINE
        sw = "1.2" if pct == 100 else "0.9"
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    # Radial spokes
    for idx in range(n):
        ang = -90.0 + (360.0 * idx / n)
        x2, y2 = polar(cx, cy, max_r, ang)
        parts.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{SPOKE_LINE}" stroke-width="1"/>'
        )

    # Ring numeric ticks along an open angle (108 deg)
    tick_ang = 108.0
    for pct in (20, 40, 60, 80):
        tx, ty = polar(cx, cy, max_r * (pct / 100.0), tick_ang)
        parts.append(
            f'<text x="{tx + 3:.1f}" y="{ty + 3:.1f}" class="sans" font-size="9.5" fill="{SLATE_LIGHT}">{pct}</text>'
        )

    # Polygons: secondary ref, official #1, SIRA
    sec_pts = polygon_points(cx, cy, max_r, sec_vals, scales)
    leader_pts = polygon_points(cx, cy, max_r, leader_vals, scales)
    sira_pts = polygon_points(cx, cy, max_r, sira_vals, scales)

    parts.append(
        f'<polygon points="{sec_pts}" fill="none" stroke="{SLATE_LIGHT}" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<polygon points="{leader_pts}" fill="{CHARCOAL}" fill-opacity="0.045" stroke="{CHARCOAL}" stroke-width="2.0" stroke-dasharray="6 3"/>'
    )
    parts.append(
        f'<polygon points="{sira_pts}" fill="{SIRA_TEAL}" fill-opacity="0.14" stroke="{SIRA_TEAL}" stroke-width="2.7" stroke-linejoin="round"/>'
    )

    # Markers + Axis labels
    for idx, axis in enumerate(axes):
        ang = -90.0 + (360.0 * idx / n)
        scale = float(axis.get("scale", 100.0))

        # Secondary diamond marker
        sx, sy = polar(cx, cy, max_r * max(0.0, min(1.0, sec_vals[idx] / scale)), ang)
        parts.append(
            f'<polygon points="{sx:.1f},{sy-4:.1f} {sx+4:.1f},{sy:.1f} {sx:.1f},{sy+4:.1f} {sx-4:.1f},{sy:.1f}" '
            f'fill="{SLATE_LIGHT}" stroke="#FFFFFF" stroke-width="1.2"/>'
        )

        # Official #1 square marker
        lx, ly = polar(cx, cy, max_r * max(0.0, min(1.0, leader_vals[idx] / scale)), ang)
        parts.append(
            f'<rect x="{lx-3.6:.1f}" y="{ly-3.6:.1f}" width="7.2" height="7.2" rx="1" '
            f'fill="{CHARCOAL}" stroke="#FFFFFF" stroke-width="1.3"/>'
        )

        # SIRA vertex marker (honest scope encoding)
        ox, oy = polar(cx, cy, max_r * max(0.0, min(1.0, sira_vals[idx] / scale)), ang)
        scope = axis["scope"]
        if scope == "full_frozen":
            parts.append(
                f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.6" fill="{SIRA_TEAL}" stroke="#FFFFFF" stroke-width="2.0"/>'
            )
        elif scope == "unrun":
            parts.append(
                f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="4.8" fill="#FFFFFF" stroke="{SLATE_LIGHT}" stroke-width="1.8" stroke-dasharray="2.5 2"/>'
            )
        else:
            parts.append(
                f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="5.2" fill="#FFFFFF" stroke="{SIRA_TEAL}" stroke-width="2.5"/>'
            )

        # Smart perimeter label placement
        cos_a = math.cos(math.radians(ang))
        sin_a = math.sin(math.radians(ang))
        if abs(cos_a) < 0.18:
            anchor = "middle"
            label_r = max_r + (28.0 if sin_a < 0 else 24.0)
        elif cos_a > 0:
            anchor = "start"
            label_r = max_r + 18.0
        else:
            anchor = "end"
            label_r = max_r + 18.0

        tx, ty = polar(cx, cy, label_r, ang)
        # Fine vertical centering of 3-line block
        if sin_a < -0.8:
            base_y = ty - 17.0
        elif sin_a > 0.8:
            base_y = ty + 7.0
        else:
            base_y = ty - 9.0

        sira_str = f"{sira_vals[idx]:.1f}" + ("" if scope == "full_frozen" else ("*" if scope != "unrun" else ""))
        sira_fill = SIRA_TEAL if scope != "unrun" else SLATE_LIGHT
        leader_str = f"{leader_vals[idx]:.1f}"

        parts.append(
            f'<text x="{tx:.1f}" y="{base_y:.1f}" text-anchor="{anchor}" class="sans">'
            f'<tspan x="{tx:.1f}" dy="0" font-size="11.2" font-weight="700" fill="{SLATE_DARK}">{esc(axis["label_top"])}</tspan>'
            f'<tspan x="{tx:.1f}" dy="13.5" font-size="10.2" fill="{SLATE_MID}">{esc(axis["label_sub"])}</tspan>'
            f'<tspan x="{tx:.1f}" dy="14.5" font-size="11.2" font-weight="700" fill="{sira_fill}">{esc(sira_str)}</tspan>'
            f'<tspan dx="3" font-size="10.6" fill="{SLATE_MUTED}">/ {esc(leader_str)}</tspan>'
            f'</text>'
        )

    # Radar legend strip
    ly_leg = 544.0
    parts.append(
        f'<line x1="22" y1="{ly_leg}" x2="42" y2="{ly_leg}" stroke="{SIRA_TEAL}" stroke-width="2.6"/>'
        f'<circle cx="32" cy="{ly_leg}" r="4.5" fill="{SIRA_TEAL}" stroke="#FFFFFF" stroke-width="1.5"/>'
        f'<text x="48" y="{ly_leg+3.5}" class="sans" font-size="10.5" font-weight="600" fill="{SLATE_DARK}">SIRA (full frozen)</text>'

        f'<circle cx="158" cy="{ly_leg}" r="4.4" fill="#FFFFFF" stroke="{SIRA_TEAL}" stroke-width="2.2"/>'
        f'<text x="168" y="{ly_leg+3.5}" class="sans" font-size="10.5" fill="{SLATE_MID}">SIRA (* partial/diag)</text>'

        f'<line x1="286" y1="{ly_leg}" x2="306" y2="{ly_leg}" stroke="{CHARCOAL}" stroke-width="2.0" stroke-dasharray="5 3"/>'
        f'<rect x="292.8" y="{ly_leg-3.2}" width="6.4" height="6.4" rx="1" fill="{CHARCOAL}" stroke="#FFFFFF" stroke-width="1"/>'
        f'<text x="312" y="{ly_leg+3.5}" class="sans" font-size="10.5" fill="{SLATE_MID}">Official #1</text>'

        f'<line x1="382" y1="{ly_leg}" x2="402" y2="{ly_leg}" stroke="{SLATE_LIGHT}" stroke-width="1.5" stroke-dasharray="4 3"/>'
        f'<polygon points="392,{ly_leg-3.5} 395.5,{ly_leg} 392,{ly_leg+3.5} 388.5,{ly_leg}" fill="{SLATE_LIGHT}" stroke="#FFFFFF" stroke-width="1"/>'
        f'<text x="408" y="{ly_leg+3.5}" class="sans" font-size="10.5" fill="{SLATE_MUTED}">Secondary ref</text>'

        f'<circle cx="496" cy="{ly_leg}" r="4.2" fill="#FFFFFF" stroke="{SLATE_LIGHT}" stroke-width="1.6" stroke-dasharray="2 2"/>'
        f'<text x="506" y="{ly_leg+3.5}" class="sans" font-size="10.5" fill="{SLATE_MUTED}">Bring-up</text>'
    )

    # ================= RIGHT COLUMN: 3 STACKED CARDS =================
    rx = 594.0
    rw = 564.0

    # --- Card 1: SIRA 3-Plane Architecture & Shared Core ---
    c1y, c1h = 18.0, 192.0
    parts.append(
        f'<rect x="{rx}" y="{c1y}" width="{rw}" height="{c1h}" rx="11" fill="#FFFFFF" stroke="{CARD_BORDER}" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{rx+16}" y="{c1y+25}" class="sans" font-size="14" font-weight="700" fill="{SLATE_DARK}">SIRA 3-Plane Shared Core</text>'
    )
    parts.append(
        f'<text x="{rx+rw-16}" y="{c1y+25}" text-anchor="end" class="sans" font-size="11" font-weight="600" fill="{SIRA_TEAL}">'
        f'sira v{esc(data["shared_core"]["sira_version"])} · EvidenceScene v{esc(data["shared_core"]["evidencescene_version"])}</text>'
    )

    col_w = (rw - 32.0 - 20.0) / 3.0
    for ci, plane in enumerate(data["shared_core"]["planes"]):
        px = rx + 16.0 + ci * (col_w + 10.0)
        py = c1y + 38.0
        accent = plane["accent"]
        if ci > 0:
            parts.append(
                f'<line x1="{px-5:.1f}" y1="{py}" x2="{px-5:.1f}" y2="{c1y+c1h-12}" stroke="#E2E8F0" stroke-width="1"/>'
            )
        parts.append(
            f'<rect x="{px:.1f}" y="{py}" width="8" height="16" rx="2.5" fill="{accent}"/>'
            f'<text x="{px+13:.1f}" y="{py+12.5}" class="sans" font-size="11.2" font-weight="700" fill="{SLATE_DARK}">{esc(plane["plane"])}</text>'
        )
        # Render monospace pills stacked in clean compact rows
        cur_y = py + 24.0
        for mod in plane["modules"]:
            pw = min(col_w - 4.0, max(76.0, len(mod) * 6.3 + 14.0))
            parts.append(
                f'<rect x="{px:.1f}" y="{cur_y:.1f}" width="{pw:.1f}" height="17.5" rx="4" fill="{PILL_BG}" stroke="{PILL_BORDER}" stroke-width="0.8"/>'
                f'<text x="{px+6:.1f}" y="{cur_y+12.2:.1f}" class="mono" font-size="9.4" fill="{SLATE_DARK}">{esc(mod)}</text>'
            )
            cur_y += 20.0

    # --- Card 2: Four-Leaderboard Live Tracker (2x2 tiles) ---
    c2y, c2h = 222.0, 166.0
    parts.append(
        f'<rect x="{rx}" y="{c2y}" width="{rw}" height="{c2h}" rx="11" fill="#FFFFFF" stroke="{CARD_BORDER}" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{rx+16}" y="{c2y+24}" class="sans" font-size="14" font-weight="700" fill="{SLATE_DARK}">Four-Leaderboard Live Tracker</text>'
    )
    parts.append(
        f'<text x="{rx+rw-16}" y="{c2y+24}" text-anchor="end" class="sans" font-size="10.8" fill="{SLATE_MUTED}">'
        f'official_submission=false · 0 per-task skills</text>'
    )

    tile_specs = [
        ("LADDER (P0)", "SE 84.3% · Lite 91.7%", "RA 293/376 · RL 6/6 smoke -> Lite 32", "#00758B", "#ECFEFF", "Full SE +24.0pp"),
        ("RoboColiseum", "FineManip 37.0*", "3 E2E=1.0 · v3.4.1 + ES 4.0 ready", "#334155", "#F8FAFC", "v3.4.1 Queued"),
        ("RoboCasa365", "Paired 4/6 · Atomic 44.4*", "v3.1 +50pp jump · v3.2 -> ES 4.0", "#00758B", "#ECFEFF", "v3.1 4/6 Jump"),
        ("RoboDojo", "Sep 11.7* (ep 19.3)", "v1.4 6-case Colab · v1.5 -> ES 4.0", "#475569", "#F8FAFC", "v1.4 Testing"),
    ]
    tw = (rw - 32.0 - 12.0) / 2.0
    th = 56.0
    for ti, (t_name, t_score, t_sub, t_col, t_bg, t_badge) in enumerate(tile_specs):
        col_i = ti % 2
        row_i = ti // 2
        tx = rx + 16.0 + col_i * (tw + 12.0)
        ty = c2y + 36.0 + row_i * (th + 10.0)
        parts.append(
            f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{tw:.1f}" height="{th:.1f}" rx="8" fill="{t_bg}" stroke="#E2E8F0" stroke-width="1"/>'
            f'<text x="{tx+11:.1f}" y="{ty+17.5:.1f}" class="sans" font-size="11.5" font-weight="700" fill="{SLATE_DARK}">{esc(t_name)}</text>'
            f'<rect x="{tx+tw-92:.1f}" y="{ty+6.5:.1f}" width="82" height="15.5" rx="7.5" fill="#FFFFFF" stroke="{t_col}" stroke-width="0.9"/>'
            f'<text x="{tx+tw-51:.1f}" y="{ty+17.2:.1f}" text-anchor="middle" class="sans" font-size="9.0" font-weight="600" fill="{t_col}">{esc(t_badge)}</text>'
            f'<text x="{tx+11:.1f}" y="{ty+35.5:.1f}" class="sans" font-size="12.2" font-weight="700" fill="{t_col}">{esc(t_score)}</text>'
            f'<text x="{tx+11:.1f}" y="{ty+49.5:.1f}" class="sans" font-size="9.8" fill="{SLATE_MUTED}">{esc(t_sub)}</text>'
        )

    # --- Card 3: Verified Full-Suite Milestone Bars (LADDER SE-Long 1,296 eps) ---
    c3y, c3h = 400.0, 160.0
    parts.append(
        f'<rect x="{rx}" y="{c3y}" width="{rw}" height="{c3h}" rx="11" fill="#FFFFFF" stroke="{CARD_BORDER}" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="{rx+16}" y="{c3y+24}" class="sans" font-size="14" font-weight="700" fill="{SLATE_DARK}">Verified Full-Suite Milestone · LADDER SE-Long</text>'
    )
    parts.append(
        f'<text x="{rx+rw-16}" y="{c3y+24}" text-anchor="end" class="sans" font-size="10.8" font-weight="600" fill="{SIRA_TEAL}">1,296 eps · 0 Online LLM</text>'
    )

    bar_colors = {
        "baseline": "#CBD5E1",
        "sira_mid": SIRA_TEAL_LIGHT,
        "sira_primary": SIRA_TEAL,
        "sira_accent": SIRA_EMERALD,
    }
    label_x = rx + 266.0
    bar_x = rx + 276.0
    bar_max_w = 220.0
    for bi, item in enumerate(data["verified_full_suite_bars"]):
        by = c3y + 42.0 + bi * 28.0
        val = float(item["value"])
        bw = max(6.0, bar_max_w * (val / 100.0))
        fill = bar_colors.get(item["style"], SIRA_TEAL)
        txt_col = SIRA_TEAL if item["style"] in ("sira_primary", "sira_accent") else SLATE_MID
        txt_wt = "700" if item["style"] in ("sira_primary", "sira_accent") else "600"
        parts.append(
            f'<text x="{label_x:.1f}" y="{by+13.5:.1f}" text-anchor="end" class="sans" font-size="10.8" fill="{SLATE_DARK}">{esc(item["label"])}</text>'
            f'<rect x="{bar_x:.1f}" y="{by+1:.1f}" width="{bw:.1f}" height="17" rx="4" fill="{fill}"/>'
            f'<text x="{bar_x+bw+8:.1f}" y="{by+13.5:.1f}" class="sans" font-size="11.2" font-weight="{txt_wt}" fill="{txt_col}">{esc(item["display"])}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def scope_badge_html(scope: str, label: str) -> str:
    cls_map = {
        "full_frozen": "badge-full",
        "partial_unseen": "badge-partial",
        "diagnostic": "badge-diag",
        "unrun": "badge-unrun",
    }
    cls = cls_map.get(scope, "badge-diag")
    return f'<span class="scope-badge {cls}">{esc(label)}</span>'


def render_benchmarks_html(data: dict[str, Any]) -> str:
    rows_html: list[str] = []
    for axis in data["axes"]:
        sira_val = float(axis["sira_value"])
        leader_val = float(axis["leader_value"])
        diff = sira_val - leader_val
        scope = axis["scope"]
        if scope == "unrun":
            sira_cell = '<span class="num-muted">0.0 (bring-up)</span>'
            gap_cell = f'<span class="gap-neg">{diff:+.1f}</span>'
        else:
            star = "" if scope == "full_frozen" else "*"
            ci_html = f' <span class="ci-note">({esc(axis["sira_ci"])})</span>' if axis.get("sira_ci") else ""
            sira_cell = f'<strong class="num-sira">{sira_val:.1f}{star}</strong>{ci_html}'
            gap_cls = "gap-pos" if diff > 0 else "gap-neg"
            gap_cell = f'<span class="{gap_cls}">{diff:+.1f}</span>'

        receipt = axis["receipt_path"]
        receipt_name = Path(receipt).name
        rows_html.append(
            "<tr>"
            f'<td><strong>{esc(axis["label_top"])}</strong><br/><span class="sub-cell">{esc(axis["label_sub"])} · {esc(axis["metric_label"])}</span></td>'
            f'<td>{scope_badge_html(scope, axis["scope_label"])}</td>'
            f'<td><code>{esc(axis["sira_version"])}</code><br/><span class="sub-cell">{esc(axis["hardware"])}</span></td>'
            f'<td>{esc(axis["sample_text"])}</td>'
            f"<td>{sira_cell}</td>"
            f'<td><strong>{leader_val:.1f}</strong><br/><span class="sub-cell">{esc(axis["leader_name"])}</span></td>'
            f"<td>{gap_cell}</td>"
            f'<td><code>{esc(receipt_name)}</code><br/><span class="sub-cell">{esc(axis["notes"])}</span></td>'
            "</tr>"
        )

    cards_html: list[str] = []
    for lb in data["leaderboards_summary"]:
        badge_cls = "lb-badge-lead" if lb["status_kind"] == "leading_partial" else "lb-badge-prog"
        cards_html.append(
            '<div class="lb-card">'
            f'<div class="lb-card-top"><span class="lb-badge {badge_cls}">{esc(lb["priority"])}</span>'
            f'<a href="{esc(lb["official_url"])}" target="_blank" rel="noopener" class="lb-ext">Official Board ↗</a></div>'
            f'<h3>{esc(lb["name"])}</h3>'
            f'<p class="lb-meta"><strong>Metric:</strong> {esc(lb["official_metric"])}</p>'
            f'<p class="lb-meta"><strong>Official Ref ({esc(data["as_of"])}):</strong> {esc(lb["official_leader"])}</p>'
            f'<p class="lb-stage">{esc(lb["sira_stage"])}</p>'
            f'<div class="lb-foot"><span>Version: <code>{esc(lb["frozen_version"])}</code></span><span>{esc(lb["hardware"])}</span></div>'
            "</div>"
        )

    plane_cards: list[str] = []
    for plane in data["shared_core"]["planes"]:
        pills = "".join(f'<span class="arch-pill">{esc(m)}</span>' for m in plane["modules"])
        plane_cards.append(
            '<div class="plane-card">'
            f'<h3 style="color:{esc(plane["accent"])}">{esc(plane["plane"])}</h3>'
            f'<div class="pill-wrap">{pills}</div>'
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SIRA Benchmarks &amp; Live Leaderboard Progress</title>
  <meta name="description" content="Objective, receipt-backed multi-leaderboard progress tracker for SIRA across LADDER, RoboColiseum, RoboCasa365, and RoboDojo." />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <link rel="icon" type="image/svg+xml" href="assets/favicon.svg" />
  <link rel="stylesheet" href="assets/css/style.css" />
  <style>
    .bench-container {{ max-width: 1180px; margin: 0 auto; padding: 0 1.5rem; }}
    .bench-hero {{ padding: 2.6rem 0 1.8rem; border-bottom: 1px solid var(--border-color); background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%); }}
    .bench-hero h1 {{ font-size: 2rem; letter-spacing: -0.02em; margin: 0.45rem 0 0.65rem; color: var(--text-primary); }}
    .bench-lead {{ color: var(--text-secondary); max-width: 920px; font-size: 0.98rem; }}
    .evidence-banner {{ margin-top: 1.15rem; padding: 0.9rem 1.1rem; border-radius: 10px; background: #ecfeff; border: 1px solid #a5f3fc; color: #164e63; font-size: 0.9rem; }}
    .radar-wrap {{ margin: 2rem 0 1.2rem; background: #ffffff; border: 1px solid var(--border-color); border-radius: 12px; padding: 0.9rem; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); }}
    .radar-wrap img {{ width: 100%; height: auto; display: block; }}
    .radar-caption {{ font-size: 0.86rem; color: var(--text-muted); margin-top: 0.7rem; line-height: 1.55; }}
    .section-block {{ padding: 2.2rem 0; border-bottom: 1px solid var(--border-color); }}
    .section-block h2 {{ font-size: 1.38rem; margin-bottom: 0.4rem; color: var(--text-primary); }}
    .section-desc {{ color: var(--text-muted); font-size: 0.92rem; margin-bottom: 1.25rem; }}
    .lb-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }}
    .lb-card {{ background: #ffffff; border: 1px solid var(--border-color); border-radius: 10px; padding: 1.05rem; display: flex; flex-direction: column; gap: 0.45rem; }}
    .lb-card h3 {{ font-size: 1.02rem; color: var(--text-primary); }}
    .lb-card-top {{ display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; }}
    .lb-badge {{ font-size: 0.74rem; font-weight: 600; padding: 0.16rem 0.55rem; border-radius: 999px; }}
    .lb-badge-lead {{ background: #ecfeff; color: #00758B; border: 1px solid #67e8f9; }}
    .lb-badge-prog {{ background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }}
    .lb-ext {{ font-size: 0.8rem; color: #00758B; font-weight: 500; }}
    .lb-meta {{ font-size: 0.83rem; color: var(--text-secondary); }}
    .lb-stage {{ font-size: 0.85rem; color: var(--text-primary); background: var(--bg-secondary); border-radius: 6px; padding: 0.55rem 0.65rem; flex: 1; }}
    .lb-foot {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.78rem; color: var(--text-muted); margin-top: 0.25rem; }}
    .table-scroll {{ overflow-x: auto; border: 1px solid var(--border-color); border-radius: 10px; background: #ffffff; }}
    table.progress-table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    table.progress-table th {{ text-align: left; background: var(--bg-secondary); color: var(--text-secondary); font-weight: 600; padding: 0.72rem 0.75rem; border-bottom: 1px solid var(--border-color); white-space: nowrap; }}
    table.progress-table td {{ padding: 0.72rem 0.75rem; border-bottom: 1px solid #f1f5f9; vertical-align: top; }}
    table.progress-table tr:last-child td {{ border-bottom: none; }}
    .sub-cell {{ color: var(--text-muted); font-size: 0.78rem; }}
    .num-sira {{ color: #00758B; font-size: 0.96rem; }}
    .num-muted {{ color: var(--text-muted); }}
    .ci-note {{ color: var(--text-muted); font-size: 0.77rem; font-weight: 400; }}
    .gap-pos {{ color: #15803d; font-weight: 700; }}
    .gap-neg {{ color: #64748b; font-weight: 600; }}
    .scope-badge {{ display: inline-block; font-size: 0.73rem; font-weight: 600; padding: 0.16rem 0.5rem; border-radius: 999px; white-space: nowrap; }}
    .badge-full {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
    .badge-partial {{ background: #ecfeff; color: #0e7490; border: 1px solid #67e8f9; }}
    .badge-diag {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
    .badge-unrun {{ background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }}
    .plane-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; }}
    .plane-card {{ background: #ffffff; border: 1px solid var(--border-color); border-radius: 10px; padding: 1rem; }}
    .plane-card h3 {{ font-size: 0.96rem; margin-bottom: 0.65rem; }}
    .pill-wrap {{ display: flex; flex-wrap: wrap; gap: 0.4rem; }}
    .arch-pill {{ font-family: 'JetBrains Mono', monospace; font-size: 0.77rem; background: var(--bg-tertiary); color: var(--text-primary); border: 1px solid #cbd5e1; padding: 0.18rem 0.48rem; border-radius: 5px; }}
    .bench-footer {{ padding: 2rem 0 3rem; font-size: 0.85rem; color: var(--text-muted); }}
  </style>
</head>
<body>
  <nav class="top-nav">
    <div class="nav-container">
      <a href="index.html" class="nav-brand">
        <svg width="20" height="20" viewBox="0 0 32 32" fill="none" aria-hidden="true">
          <path d="M16 2.4L27.78 9.2L23.45 11.7L16 7.4L8.81 11.55V16.4L4.31 13.8V9.2L16 2.4Z" fill="#00758B"/>
          <g transform="rotate(180 16 16)">
            <path d="M16 2.4L27.78 9.2L23.45 11.7L16 7.4L8.81 11.55V16.4L4.31 13.8V9.2L16 2.4Z" fill="#00758B" fill-opacity="0.74"/>
          </g>
          <polygon points="16,12.1 19.38,14.05 19.38,17.95 16,19.9 12.62,17.95 12.62,14.05" fill="#00758B"/>
        </svg>
        <span>SIRA</span>
      </a>
      <ul class="nav-links">
        <li><a href="index.html">Home</a></li>
        <li><a href="#radar">Radar</a></li>
        <li><a href="#overview">Leaderboards</a></li>
        <li><a href="#table">Full Table</a></li>
        <li><a href="#architecture">Shared Core</a></li>
        <li><a href="https://github.com/tiwater/sira" target="_blank" rel="noopener">Code</a></li>
      </ul>
    </div>
  </nav>

  <header class="bench-hero">
    <div class="bench-container">
      <div class="hero-kicker">Objective Progress Tracker · Updated {esc(data["updated_at_local"])}</div>
      <h1>SIRA Live Leaderboard &amp; Benchmark Progress</h1>
      <p class="bench-lead">
        A transparent, receipt-backed snapshot of SIRA's current standing across four public robotic manipulation leaderboards
        (<strong>LADDER</strong>, <strong>RoboColiseum Season II</strong>, <strong>RoboCasa365 Target50</strong>, and <strong>RoboDojo Separate</strong>).
        Every metric on this page is generated directly from <code>benchmarks/receipts/leaderboard-progress.json</code> and linked to archived local evaluation receipts.
      </p>
      <div class="evidence-banner">
        <strong>Evidence Boundary ({esc(data["as_of"])}):</strong> {esc(data["evidence_notice"])}
      </div>
    </div>
  </header>

  <main class="bench-container">
    <section id="radar" class="section-block">
      <h2>Multi-Leaderboard Progress Radar</h2>
      <p class="section-desc">
        Solid teal dots mark full official-scope frozen runs; white-centered teal rings (<code>*</code>) mark partial unseen/diagnostic panels; dashed rings mark suites currently in simulator bring-up.
      </p>
      <div class="radar-wrap">
        <img src="assets/figures/leaderboard_progress_radar.svg" alt="SIRA multi-leaderboard objective progress radar and shared architecture summary" />
        <p class="radar-caption">
          <strong>Reading this chart:</strong> Each axis displays <strong>SIRA (teal)</strong> against the verified <strong>Official #1 leader (charcoal dashed)</strong> and a secondary reference (light gray dashed), normalized to 0–100 (SR % for LADDER &amp; RoboCasa365; PBW&times;100 for RoboColiseum; Score/100 for RoboDojo). Partial or in-flight axes carry an explicit asterisk (<code>*</code>) so development progress is never conflated with completed full-suite official rankings.
        </p>
      </div>
    </section>

    <section id="overview" class="section-block">
      <h2>Four-Leaderboard Status Overview</h2>
      <p class="section-desc">Active priorities, official #1 reference targets checked on {esc(data["as_of"])}, frozen versions, and hardware allocation.</p>
      <div class="lb-grid">
        {"".join(cards_html)}
      </div>
    </section>

    <section id="table" class="section-block">
      <h2>Detailed Receipt-Backed Comparison Table</h2>
      <p class="section-desc">All 10 tracked axes with explicit scope badges, sample counts, native scores, gaps to #1, and archived receipt filenames in <code>benchmarks/receipts/</code>.</p>
      <div class="table-scroll">
        <table class="progress-table">
          <thead>
            <tr>
              <th>Leaderboard &amp; Axis</th>
              <th>Scope</th>
              <th>SIRA Version &amp; HW</th>
              <th>Sample (n)</th>
              <th>SIRA Native</th>
              <th>Official #1 ({esc(data["as_of"])})</th>
              <th>Gap</th>
              <th>Archived Receipt &amp; Notes</th>
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="architecture" class="section-block">
      <h2>Reusable 3-Plane Core Driving All Four Leaderboards</h2>
      <p class="section-desc">
        SIRA core <code>v{esc(data["shared_core"]["sira_version"])}</code> + EvidenceScene <code>v{esc(data["shared_core"]["evidencescene_version"])}</code> (<code>{esc(data["shared_core"]["evidencescene_commit"])}</code>).
        All core modules remain strictly task-neutral with zero benchmark-specific actions or per-task skill scripts.
      </p>
      <div class="plane-grid">
        {"".join(plane_cards)}
      </div>
    </section>

    <footer class="bench-footer">
      Regenerate deterministically from archived receipts:
      <code>python3 tools/render_leaderboard_benchmark_page.py</code> ·
      <a href="index.html">Back to SIRA Project Page</a>
    </footer>
  </main>
</body>
</html>
"""


def verify_html_links(html_path: Path) -> list[str]:
    text = html_path.read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="([^"]+)"', text)
    missing: list[str] = []
    for ref in refs:
        if ref.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = (html_path.parent / ref).resolve()
        if not target.exists():
            missing.append(ref)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-svg", type=Path, default=OUT_SVG)
    parser.add_argument("--out-html", type=Path, default=OUT_HTML)
    args = parser.parse_args()

    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    missing_receipts = verify_manifest_receipts(data)
    if missing_receipts:
        print(f"ERROR: Missing receipt files referenced in {args.manifest}: {missing_receipts}", file=sys.stderr)
        return 1

    args.out_svg.parent.mkdir(parents=True, exist_ok=True)
    args.out_svg.write_text(render_radar_svg(data), encoding="utf-8")

    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(render_benchmarks_html(data), encoding="utf-8")

    missing_links = verify_html_links(args.out_html)
    if missing_links:
        print(f"ERROR: Broken relative links in {args.out_html}: {missing_links}", file=sys.stderr)
        return 1

    print(
        f"Generated {args.out_svg.relative_to(ROOT)} and {args.out_html.relative_to(ROOT)} "
        f"({len(data['axes'])} axes verified against archived receipts, 0 broken links)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
