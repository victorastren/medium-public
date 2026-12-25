#!/usr/bin/env python3
"""Generate revised Figure 3 as two independently zoomable PNG images (300 dpi):

  1. images/fig03_ab_spatial_coverage.png
     Title: "Observational Coverage of Galactic Tracers"
       A — Spatial distribution of tracers (all 1,202: 219 masers +
           789 recalculated DR4 Cepheids + 194 Skowron 2025 Cepheids in light gray)
       B — Coverage by Galactic quadrant (3 bars: Masers 219, Skowron 2025 983
           in muted orange matching Panel C, Gaia DR4 matched 789 in teal)

  2. images/fig03_cd_catalog_comparison.png
     Title: "Revising Cepheid Distances with Gaia DR4"
       C — Distribution of Cepheid distances (2 kpc bins, identical N = 789 sample,
           y ticks 0, 50, 100, 150, 200, 250, compact callout)
       D — Distance differences versus reddening (all 789 stars, E down to -0.2,
           upward triangles for the 10 measurements > +82%, binned medians & 16-84%)

Uses mobile-first Medium typography matching Figure 2's hierarchy on LOG_W = 10.0
(all primary labels ~13-15 pt logical; PNG only at 300 dpi).
"""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from milky_way_spiral_structure.catalogs import load_skowron2025_cepheids
from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC

OUT_AB = BASE_DIR / "images" / "fig03_ab_spatial_coverage.png"
OUT_CD = BASE_DIR / "images" / "fig03_cd_catalog_comparison.png"

# Use 10 x 7.2 / 10 x 7.0 inch canvas (1:1 pt scale) so ~14 pt really renders at ~14 pt!
# Export at 240 dpi -> EXACT 2400 px wide crisp PNG matching Medium layout.
FIG_W, FIG_H_AB, FIG_H_CD = 10.0, 7.25, 7.05
DPI = 240  # 10.0 * 240 = 2400 px wide exact!

# Palette consistent with Figures 2 and 4
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CIRCLE = "#D4DCE6"
GRID_CARD = "#E2E8F0"
SPINE_COLOR = "#343A40"

GOLD = "#F5B700"
AMBER = "#D97706"
MUTED_ORANGE = "#E08E45"    # Skowron (2025) bars in BOTH Panel B and Panel C!
TEAL = "#0F766E"            # Gaia DR4 recalculated / matched Cepheids
MASER_CRIMSON = "#BE123C"   # Masers (219)
GRAY_CEP = "#94A3B8"        # Remaining 194 Skowron Cepheids (Panel A)


def draw_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    hbar_h: float,
    badge: str,
    title: str,
    subtitle: str,
    header_bg: str,
    header_edge: str,
    badge_color: str,
) -> None:
    fw, fh = fig.get_size_inches()
    fig.add_artist(patches.FancyBboxPatch(
        (x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.013",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.05, zorder=0,
    ))
    fig.add_artist(patches.FancyBboxPatch(
        (x0, y0 + h - hbar_h), w, hbar_h, boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=fig.transFigure, facecolor=header_bg, edgecolor=header_edge, lw=0.95, zorder=1,
    ))
    rx = 0.0165
    ry = rx * (fw / fh)
    cx = x0 + 0.029
    ty = y0 + h - 0.036
    sy = y0 + h - 0.080
    fig.add_artist(patches.Ellipse((cx, ty), 2 * rx, 2 * ry, transform=fig.transFigure, facecolor=badge_color, edgecolor="none", zorder=3))
    fig.text(cx, ty - 0.001, badge, color="white", fontsize=14.0, fontweight="bold", ha="center", va="center", zorder=4)
    fig.text(cx + rx + 0.009, ty, title, color=NAVY, fontsize=15.0, fontweight="bold", ha="left", va="center", zorder=4)
    fig.text(x0 + 0.015, sy, subtitle, color=SLATE, fontsize=14.4, style="italic", ha="left", va="center", zorder=4)


def build_fig03_ab(
    df_masers: pd.DataFrame,
    df_s25_young: pd.DataFrame,
    df_disp: pd.DataFrame,
    solar_r: float,
) -> None:
    """Figure 3 (A-B): Observational Coverage of Galactic Tracers."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_AB), dpi=DPI, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.952,
        "Observational Coverage of Galactic Tracers",
        fontsize=20.0, fontweight="bold", color=NAVY, ha="center", va="center",
    )

    mx, gx = 0.016, 0.016
    cw = (1.0 - 2 * mx - gx) / 2.0
    leg_y, leg_h = 0.018, 0.128
    card_y, card_h = leg_y + leg_h + 0.018, 0.742
    hbar_h = 0.112

    # --- Panel A: All 1,202 tracers (gray first, teal second, red last) ---
    draw_card(
        fig, mx, card_y, cw, card_h, hbar_h,
        "A", "Spatial distribution of tracers", "Masers and young classical Cepheids",
        "#FEF3C7", "#F5D08A", AMBER,
    )
    ax_w = cw - 0.095 - 0.018
    ax_h = ax_w * (FIG_W / FIG_H_AB)
    ax_a = fig.add_axes([mx + 0.095, card_y + 0.088, ax_w, ax_h])
    ax_a.set_facecolor("#FFFFFF")
    ax_a.set_xlim(-26.0, 26.0)
    ax_a.set_ylim(-23.0, 29.0)
    ax_a.set_aspect("equal", adjustable="box")

    for rad in (5.0, 10.0, 15.0, 20.0, 25.0):
        ax_a.add_patch(patches.Circle((0.0, 0.0), rad, fill=False, edgecolor=GRID_CIRCLE, lw=0.8, ls=":", zorder=1))
    ax_a.axhline(solar_r, color="#94A3B8", lw=0.9, ls="--", alpha=0.80, zorder=1.5)
    ax_a.axvline(0.0, color="#94A3B8", lw=0.9, ls="--", alpha=0.80, zorder=1.5)

    # Larger mobile-friendly Q1-Q4 labels (13.5 pt)
    ax_a.text(24.5, solar_r + 1.4, "Q2", fontsize=13.5, fontweight="bold", color=MUTED_SLATE, ha="right", va="bottom", zorder=7)
    ax_a.text(24.5, solar_r - 1.4, "Q1", fontsize=13.5, fontweight="bold", color=MUTED_SLATE, ha="right", va="top", zorder=7)
    ax_a.text(-24.5, solar_r + 1.4, "Q3", fontsize=13.5, fontweight="bold", color=MUTED_SLATE, ha="left", va="bottom", zorder=7)
    ax_a.text(-24.5, solar_r - 1.4, "Q4", fontsize=13.5, fontweight="bold", color=MUTED_SLATE, ha="left", va="top", zorder=7)

    paired_ids = set(df_disp["ID"])
    rem_cep = df_s25_young[~df_s25_young["ID"].isin(paired_ids)]
    assert len(rem_cep) + len(df_disp) + len(df_masers) == 1202

    ax_a.scatter(rem_cep["x_kpc"], rem_cep["y_kpc"], s=14.0, color=GRAY_CEP, alpha=0.72, edgecolor="none", zorder=3)
    ax_a.scatter(df_disp["x_dr4_kpc"], df_disp["y_dr4_kpc"], s=17.0, color=TEAL, alpha=0.76, edgecolor="white", lw=0.25, zorder=4)
    ax_a.scatter(df_masers["x_kpc"], df_masers["y_kpc"], s=21.0, color=MASER_CRIMSON, alpha=0.92, edgecolor="white", lw=0.35, zorder=5)
    ax_a.scatter([0.0], [0.0], s=80, marker="+", color=NAVY, lw=2.0, zorder=9)
    ax_a.scatter([0.0], [solar_r], s=42, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=1.0, zorder=10)

    ticks = [-20, -10, 0, 10, 20]
    lbls = ["−20", "−10", "0", "10", "20"]
    ax_a.set_xticks(ticks)
    ax_a.set_yticks(ticks)
    ax_a.set_xticklabels(lbls, fontsize=12.6, color=NAVY)
    ax_a.set_yticklabels(lbls, fontsize=12.6, color=NAVY)
    ax_a.set_xlabel("X (kpc)", fontsize=14.0, fontweight="bold", color=SLATE, labelpad=5.0)
    ax_a.set_ylabel("Y (kpc)", fontsize=14.0, fontweight="bold", color=SLATE, labelpad=3.0)
    ax_a.tick_params(axis="both", length=4.0, width=1.0, pad=3.5)
    for sp in ax_a.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(1.05)

    # --- Panel B: Grouped bar chart by Galactic quadrant (muted orange matches Panel C!) ---
    xb = mx + cw + gx
    draw_card(
        fig, xb, card_y, cw, card_h, hbar_h,
        "B", "Coverage by Galactic quadrant", "Masers and young classical Cepheids",
        "#E6F6F4", "#7FD8CF", TEAL,
    )
    ax_b = fig.add_axes([xb + 0.100, card_y + 0.088, cw - 0.118, card_h - hbar_h - 0.130])
    ax_b.set_facecolor("#FFFFFF")
    qs = [1, 2, 3, 4]
    c_m = [int((df_masers["quadrant"] == q).sum()) for q in qs]
    c_s = [int((df_s25_young["quadrant"] == q).sum()) for q in qs]
    c_p = [int((df_disp["quadrant"] == q).sum()) for q in qs]
    xp = np.arange(4)
    bw = 0.285
    for off, vals, col in [(-bw, c_m, MASER_CRIMSON), (0.0, c_s, MUTED_ORANGE), (bw, c_p, TEAL)]:
        bars = ax_b.bar(xp + off, vals, width=bw * 0.86, color=col, edgecolor=NAVY, lw=0.60, zorder=3)
        for rect, v in zip(bars, vals):
            ax_b.text(rect.get_x() + rect.get_width() / 2.0, v + 10, str(v), ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=NAVY)
    ax_b.grid(axis="y", linestyle=":", color=GRID_CARD, lw=0.9, zorder=0)
    ax_b.set_xlim(-0.56, 3.56)
    ax_b.set_xticks(xp)
    ax_b.set_xticklabels([f"Q{q}" for q in qs], fontsize=13.5, fontweight="bold", color=NAVY)
    ax_b.set_yticks([0, 150, 300, 450, 600])
    ax_b.set_yticklabels(["0", "150", "300", "450", "600"], fontsize=12.6, color=NAVY)
    ax_b.set_ylim(0, 560)
    ax_b.set_xlabel("Galactic quadrant", fontsize=14.0, fontweight="bold", color=SLATE, labelpad=5.0)
    ax_b.set_ylabel("Number of sources", fontsize=14.0, fontweight="bold", color=SLATE, labelpad=4.0)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(1.05)

    # --- Shared bottom legend card (exact requested wording!) ---
    fig.add_artist(patches.FancyBboxPatch(
        (mx, leg_y), 1.0 - 2 * mx, leg_h, boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.05, zorder=0,
    ))
    r1 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="white", markersize=8.2, label="Cepheids: recalculated DR4 distances (789)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY_CEP, markeredgecolor="none", markersize=7.8, label="Cepheids: retained Skowron distances (194)"),
    ]
    r2 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=MASER_CRIMSON, markeredgecolor="white", markersize=8.5, label="Masers (219)"),
        patches.Patch(facecolor=MUTED_ORANGE, edgecolor=NAVY, lw=0.65, label="Panel B: Skowron 2025 (983)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY, markeredgewidth=1.0, markersize=8.2, label="Sun"),
        Line2D([0], [0], marker="+", color="none", markeredgecolor=NAVY, markeredgewidth=2.0, markersize=9.2, label="Galactic center"),
    ]
    fig.legend(handles=r1, loc="center", bbox_to_anchor=(0.5, leg_y + 0.088), ncol=2, frameon=False, prop={"size": 12.2, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.55, handletextpad=0.40)
    fig.legend(handles=r2, loc="center", bbox_to_anchor=(0.5, leg_y + 0.038), ncol=4, frameon=False, prop={"size": 12.2, "weight": "bold"}, labelcolor=SLATE, columnspacing=1.55, handletextpad=0.40)

    OUT_AB.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_AB, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUT_AB} ({int(FIG_W * DPI)} x {int(FIG_H_AB * DPI)} px @ {DPI} dpi)")


def build_fig03_cd(df_disp: pd.DataFrame) -> None:
    """Figure 3 (C-D): Revising Cepheid Distances with Gaia DR4."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_CD), dpi=DPI, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.950,
        "Revising Cepheid Distances with Gaia DR4",
        fontsize=20.0, fontweight="bold", color=NAVY, ha="center", va="center",
    )

    mx, gx = 0.016, 0.018
    cw = (1.0 - 2 * mx - gx) / 2.0
    leg_y, leg_h = 0.016, 0.172
    card_y, card_h = leg_y + leg_h + 0.016, 0.702
    hbar_h = 0.114

    d_s25 = df_disp["dist_kpc"].to_numpy(dtype=float)
    d_dr4 = df_disp["d_dr4_kpc"].to_numpy(dtype=float)
    e_val = df_disp["color_excess_mag"].to_numpy(dtype=float)
    pct = 100.0 * (d_dr4 - d_s25) / d_s25

    # --- Panel C: Heliocentric distance distributions (0, 50, 100, 150, 200, 250!) ---
    draw_card(
        fig, mx, card_y, cw, card_h, hbar_h,
        "C", "Distribution of Cepheid distances", "Identical sample of 789 classical Cepheids",
        "#E6F6F4", "#7FD8CF", TEAL,
    )
    ax_c = fig.add_axes([mx + 0.088, card_y + 0.118, cw - 0.100, card_h - hbar_h - 0.150])
    ax_c.set_facecolor("#FFFFFF")

    bin_edges = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, np.inf]
    bin_labels = ["0–2", "2–4", "4–6", "6–8", "8–10", "10–12", "12–14", "14–16", "16–18", "18–20", "≥20"]
    h_s25, _ = np.histogram(d_s25, bins=bin_edges)
    h_dr4, _ = np.histogram(d_dr4, bins=bin_edges)
    assert h_s25.sum() == 789 and h_dr4.sum() == 789

    xb = np.arange(len(bin_labels))
    bw = 0.39
    ax_c.bar(xb - bw / 2, h_s25, width=bw * 0.92, color=MUTED_ORANGE, edgecolor=NAVY, lw=0.50, zorder=3)
    ax_c.bar(xb + bw / 2, h_dr4, width=bw * 0.92, color=TEAL, edgecolor=NAVY, lw=0.50, zorder=3)

    med_s25 = float(np.median(d_s25))
    med_dr4 = float(np.median(d_dr4))
    gt10_s25 = int(np.sum(d_s25 > 10.0))
    gt10_dr4 = int(np.sum(d_dr4 > 10.0))
    # Compact 3-column summary table matching requested mockup, sized for mobile readability
    HEADER_ORANGE = "#C46B1E"
    DIVIDER = "#DCE4EC"
    bx0, by0, bw_box, bh_box = 0.362, 0.402, 0.622, 0.568
    ax_c.add_patch(patches.FancyBboxPatch(
        (bx0, by0), bw_box, bh_box,
        boxstyle="round,pad=0.0,rounding_size=0.026",
        transform=ax_c.transAxes, facecolor="#FFFFFF", edgecolor=CARD_BORDER,
        lw=1.0, alpha=0.97, zorder=5,
    ))
    c1_x = bx0 + 0.022
    c2_x = bx0 + 0.355
    c3_x = bx0 + 0.532
    t_cx = bx0 + bw_box / 2.0

    ax_c.text(t_cx, by0 + 0.514, "Distance from Sun", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=12.8, fontweight="bold", color=NAVY, zorder=6)

    ax_c.text(c2_x, by0 + 0.415, "Skowron\n(2025)", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=11.0, fontweight="bold", color=HEADER_ORANGE, linespacing=1.08, zorder=6)
    ax_c.text(c3_x, by0 + 0.415, "Gaia\nDR4", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=11.0, fontweight="bold", color=TEAL, linespacing=1.08, zorder=6)

    ax_c.plot([bx0 + 0.018, bx0 + bw_box - 0.018], [by0 + 0.340, by0 + 0.340],
              transform=ax_c.transAxes, color=DIVIDER, lw=0.95, zorder=6)

    ax_c.text(c1_x, by0 + 0.278, "Median\n(kpc)", transform=ax_c.transAxes,
              ha="left", va="center", fontsize=13.0, color=NAVY, linespacing=1.04, zorder=6)
    ax_c.text(c2_x, by0 + 0.278, f"{med_s25:.2f}", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=12.6, fontweight="bold", color=NAVY, zorder=6)
    ax_c.text(c3_x, by0 + 0.278, f"{med_dr4:.2f}", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=12.6, fontweight="bold", color=NAVY, zorder=6)

    ax_c.plot([bx0 + 0.018, bx0 + bw_box - 0.018], [by0 + 0.214, by0 + 0.214],
              transform=ax_c.transAxes, color=DIVIDER, lw=0.95, zorder=6)

    ax_c.text(c1_x, by0 + 0.106, "Cepheids\nbeyond\n10 kpc", transform=ax_c.transAxes,
              ha="left", va="center", fontsize=12.8, color=NAVY, linespacing=1.04, zorder=6)
    ax_c.text(c2_x, by0 + 0.132, f"{gt10_s25}", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=12.6, fontweight="bold", color=NAVY, zorder=6)
    ax_c.text(c2_x, by0 + 0.066, f"({100*gt10_s25/len(d_s25):.1f}%)", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=10.8, color=SLATE, zorder=6)
    ax_c.text(c3_x, by0 + 0.132, f"{gt10_dr4}", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=12.6, fontweight="bold", color=NAVY, zorder=6)
    ax_c.text(c3_x, by0 + 0.066, f"({100*gt10_dr4/len(d_dr4):.1f}%)", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=10.8, color=SLATE, zorder=6)

    ax_c.grid(axis="y", linestyle=":", color=GRID_CARD, lw=0.9, zorder=0)
    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(bin_labels, fontsize=10.6, rotation=38, ha="right", color=NAVY, fontweight="bold")
    ax_c.set_yticks([0, 50, 100, 150, 200, 250])
    ax_c.set_yticklabels(["0", "50", "100", "150", "200", "250"], fontsize=12.6, color=NAVY)
    ax_c.set_ylim(0, 286)
    ax_c.set_xlabel("Distance from the Sun (kpc)", fontsize=13.8, fontweight="bold", color=SLATE, labelpad=4.0)
    ax_c.set_ylabel("Number of Cepheids", fontsize=14.0, fontweight="bold", color=SLATE, labelpad=4.0)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(1.05)

    # --- Panel D: Distance discrepancies versus reddening ---
    x2 = mx + cw + gx
    draw_card(
        fig, x2, card_y, cw, card_h, hbar_h,
        "D", "Discrepancies vs. reddening", "Gaia DR4 relative to Skowron (N = 789)",
        "#EEF2F6", "#CBD5E1", NAVY,
    )
    ax_d = fig.add_axes([x2 + 0.098, card_y + 0.118, cw - 0.116, card_h - hbar_h - 0.150])
    ax_d.set_facecolor("#FFFFFF")

    overall_med = float(np.median(pct))
    y_lo, y_hi = -35.0, 82.0
    in_range = pct <= y_hi
    above = pct > y_hi
    n_above = int(above.sum())

    ax_d.axhline(0.0, color=NAVY, lw=1.25, ls="--", zorder=2)
    ax_d.axhline(overall_med, color=MASER_CRIMSON, lw=1.35, ls=":", alpha=0.90, zorder=2)

    ax_d.scatter(e_val[in_range], pct[in_range], s=11.0, color=TEAL, alpha=0.28, edgecolor="none", zorder=3)
    ax_d.scatter(e_val[above], np.full(n_above, y_hi - 1.5), marker="^", s=30, color=TEAL, edgecolor=NAVY, lw=0.55, alpha=0.90, zorder=7)

    edges = [-1.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0]
    bx, bm, blo, bhi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (e_val > a) & (e_val <= b)
        if m.sum() >= 5:
            bx.append(float(np.median(e_val[m])))
            med_i = float(np.median(pct[m]))
            bm.append(med_i)
            blo.append(med_i - float(np.percentile(pct[m], 16.0)))
            bhi.append(float(np.percentile(pct[m], 84.0)) - med_i)

    ax_d.plot(bx, bm, color=NAVY, lw=2.3, zorder=5)
    ax_d.errorbar(
        bx, bm, yerr=[blo, bhi], fmt="o", color=NAVY, markeredgecolor="#FFFFFF",
        markeredgewidth=0.9, markersize=7.0, ecolor=NAVY, elinewidth=1.45, capsize=3.5, capthick=1.35, zorder=6,
    )

    ax_d.grid(True, linestyle=":", color=GRID_CARD, lw=0.9, zorder=0)
    ax_d.set_xlim(-0.22, 5.80)
    ax_d.set_ylim(y_lo, y_hi + 2.2)
    ax_d.set_xticks([0, 1, 2, 3, 4, 5])
    ax_d.set_xticklabels(["0", "1", "2", "3", "4", "5"], fontsize=12.6, color=NAVY)
    ax_d.set_yticks([-20, 0, 20, 40, 60, 80])
    ax_d.set_yticklabels(["−20", "0", "20", "40", "60", "80"], fontsize=12.6, color=NAVY)
    ax_d.set_xlabel("Gaia color excess (mag)", fontsize=13.8, fontweight="bold", color=SLATE, labelpad=4.0)
    ax_d.set_ylabel("Relative distance difference (%)", fontsize=13.4, fontweight="bold", color=SLATE, labelpad=3.0)
    for sp in ax_d.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(1.05)

    # --- Shared bottom legend card (4 clean rows, zero color collision with Panel C) ---
    fig.add_artist(patches.FancyBboxPatch(
        (mx, leg_y), 1.0 - 2 * mx, leg_h, boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.05, zorder=0,
    ))
    r1 = [
        patches.Patch(facecolor=MUTED_ORANGE, edgecolor=NAVY, lw=0.6, label="Panel C: Skowron (2025)"),
        patches.Patch(facecolor=TEAL, edgecolor=NAVY, lw=0.6, label="Gaia DR4 recalculation"),
    ]
    r2 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, alpha=0.55, markersize=7.4, label="Panel D: Individual Cepheids"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=TEAL, markeredgecolor=NAVY, markersize=7.4, label=f"{n_above} stars above +82%"),
    ]
    r3 = [
        Line2D([0], [0], marker="o", color=NAVY, markerfacecolor=NAVY, markeredgecolor="#FFFFFF",
               markeredgewidth=0.75, lw=2.2, markersize=8.0, label="Binned median and 16th–84th percentiles"),
    ]
    r4 = [
        Line2D([0], [0], color=NAVY, lw=1.45, ls="--", label="Skowron reference (0%)"),
        Line2D([0], [0], color=MASER_CRIMSON, lw=1.7, ls=":", label=f"Overall median: {overall_med:+.1f}%"),
    ]
    fig.legend(handles=r1, loc="center", bbox_to_anchor=(0.5, leg_y + 0.141), ncol=2, frameon=False, prop={"size": 12.6, "weight": "bold"}, labelcolor=NAVY, columnspacing=2.6)
    fig.legend(handles=r2, loc="center", bbox_to_anchor=(0.5, leg_y + 0.101), ncol=2, frameon=False, prop={"size": 12.4, "weight": "bold"}, labelcolor=SLATE, columnspacing=2.8)
    fig.legend(handles=r3, loc="center", bbox_to_anchor=(0.5, leg_y + 0.062), ncol=1, frameon=False, prop={"size": 12.4, "weight": "bold"}, labelcolor=NAVY)
    fig.legend(handles=r4, loc="center", bbox_to_anchor=(0.5, leg_y + 0.025), ncol=2, frameon=False, prop={"size": 12.4, "weight": "bold"}, labelcolor=SLATE, columnspacing=2.6)

    OUT_CD.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_CD, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUT_CD} ({int(FIG_W * DPI)} x {int(FIG_H_CD * DPI)} px @ {DPI} dpi)")


def main() -> None:
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    df_masers = pd.read_csv(BASE_DIR / "outputs" / "experiment_b5" / "lin_2026_masers_galactocentric.csv")
    df_s25 = load_skowron2025_cepheids(BASE_DIR / "data" / "catalogs" / "skowron2025_cepheids.tsv", solar_radius_kpc=solar_r)
    df_s25_young = df_s25[df_s25["is_disk_valid"] & df_s25["is_age_lt100"] & df_s25["is_quality_q5"]].copy()
    df_disp = pd.read_csv(BASE_DIR / "outputs" / "experiment_b6" / "tables" / "spatial_displacements.csv")

    assert len(df_masers) == 219
    assert len(df_s25_young) == 983
    assert len(df_disp) == 789

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    build_fig03_ab(df_masers, df_s25_young, df_disp, solar_r)
    build_fig03_cd(df_disp)


if __name__ == "__main__":
    main()
