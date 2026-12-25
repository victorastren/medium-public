#!/usr/bin/env python3
"""Generate Figure 5 as two publication-grade PNG images:

  1. images/fig05_ab_outer_disk_geometry.png
     Title: "Competing Interpretations of the Outer Galaxy"
       A — More open spiral geometry: Drimmel et al. (2025)  [N = 53 outer-disk Cepheids]
       B — More tightly wound spiral geometry: Hou & Han (2014) — combined tracers  [same 53 Cepheids]

  2. images/fig05_cd_model_distance_comparison.png
     Title: "Impact of Gaia DR4 on Model Agreement"
       C — Changes in outer-disk model agreement  [N = 53, forest plot of median paired Delta r & 95% bootstrap CI]
       D — Comparing the Reid and Xu models  [N = 515, dumbbell chart of median nearest-arm distances]

Reads strictly from validated Experiment A / B6 / B7 outputs (zero modifications to existing
experiments). Preserves the exact palette, card chrome, badge styling, and typography scaling
hierarchy of Figures 3 and 4 (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80, 300 dpi).
Generates PNG only per workspace output rules.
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

from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.extended_spiral_models import (
    build_all_b7_models,
    select_segments_by_scope,
)
from milky_way_spiral_structure.models import CANONICAL_ARM_COLORS

OUTPUT_AB_PNG = BASE_DIR / "images" / "fig05_ab_outer_disk_geometry.png"
OUTPUT_CD_PNG = BASE_DIR / "images" / "fig05_cd_model_distance_comparison.png"

B6_DISP_CSV = BASE_DIR / "outputs" / "experiment_b6" / "tables" / "spatial_displacements.csv"
B7_RES_CSV = BASE_DIR / "outputs" / "experiment_b7" / "tables" / "cepheid_model_residuals.csv"
B7_OUTER_CSV = BASE_DIR / "outputs" / "experiment_b7" / "tables" / "outer_disk_comparison.csv"
B7_COMP_CSV = BASE_DIR / "outputs" / "experiment_b7" / "tables" / "model_comparison_summary.csv"

# Unified Figures 3 & 4 neutral and semantic palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CIRCLE = "#CBD5E1"
GRID_LINE = "#E2E8F0"
SPINE_COLOR = "#343A40"
GOLD = "#F5B700"
MUTED_ORANGE = "#E08E45"   # Skowron (2025) — exact Figure 3 match
TEAL = "#0F766E"           # Gaia DR4 recalculation — exact Figure 3 match
PAIR_LINE = "#94A3B8"
OSC_COLOR = "#78350F"      # Outer+1 / OSC — exact Figure 4 match

# Panel C model-family colors — matched to Panels A & B headers (and Figure 4G/H)
DRIMMEL_FOREST_COLOR = "#0369A1"  # Blue — matches Panel A header accent
HH_HII_FOREST_COLOR = "#7C3AED"   # Violet — matches Figure 4G header accent
HH_MULTI_FOREST_COLOR = "#4338CA" # Indigo — matches Panel B & Figure 4H header accent

FIG5_ARM_COLORS = {
    **CANONICAL_ARM_COLORS,
    "Outer+1 / OSC": OSC_COLOR,
}

# Figure 3 & 4 exact scaling parity (FIG_W = 8.0 in, LOG_W = 10.0 -> FS = 0.80)
FIG_W = 8.0
LOG_W = 10.0
FS = FIG_W / LOG_W  # 0.80

FIG_H_AB = 6.55     # Exact match to Figure 4 (2400 x 1965 px @ 300 dpi)
FIG_H_CD = 7.45     # Tall vertically stacked layout for mobile-first legibility (2400 x 2235 px @ 300 dpi)


def fs(pt: float) -> float:
    return pt * FS


def lw(w: float) -> float:
    return w * FS


# Unified typography hierarchy (matching Figure 4)
QUAD_PT = 12.2
LEG_HDR_PT = 12.2
LEG_ITEM_PT = 11.8
TICK_PT = 11.6
AXIS_LABEL_PT = 12.8
ARM_LABEL_PT = 11.4

PANEL_THEMES = {
    "A": ("#0369A1", "#EDF6FC", "#A8D0EA"),
    "B": ("#4338CA", "#EFF0FE", "#B8BDF3"),
    "C": ("#0F766E", "#ECF7F5", "#9CD4CB"),
    "D": (NAVY, "#EEF2F6", "#CBD5E1"),
}

# Shared Figure 5 (A-B) layout geometry (exact Figure 4 card & square-map parity)
MARGIN_X = 0.016
GAP_X = 0.016
CARD_W = (1.0 - 2.0 * MARGIN_X - GAP_X) / 2.0  # 0.476
LEG_Y_AB, LEG_H_AB = 0.016, 0.246
CARD_Y_AB, CARD_H_AB = 0.280, 0.634
HBAR_H_AB = 0.092
PANEL_AX_W = CARD_W - 0.088 - 0.016            # 0.372 -> 2.976 in
PANEL_AX_H = PANEL_AX_W * (FIG_W / FIG_H_AB)   # exact 2.976 in square
AX_PAD_B_AB = 0.072


def load_fig5_data() -> dict:
    """Load and cross-validate the exact 53-star and 515-star samples from B6 & B7 outputs."""
    df_res = pd.read_csv(B7_RES_CSV)
    df_disp = pd.read_csv(B6_DISP_CSV).set_index("ID")
    df_outer = pd.read_csv(B7_OUTER_CSV)
    df_comp = pd.read_csv(B7_COMP_CSV)

    def _by_model(mid: str) -> pd.DataFrame:
        return df_res[df_res["model_id"] == mid].set_index("ID")

    d25 = _by_model("D25")
    hh_hii = _by_model("HH14_HII")
    hh_multi = _by_model("HH14_MULTI")
    r19 = _by_model("R19")
    x23 = _by_model("X23")

    # 1. Fixed outer-disk selection: R_GC(Skowron) in [10, 20] kpc AND joint domain of D25, HH14_HII, HH14_MULTI
    mask_53 = (
        (d25["r_gc_s25_kpc"] >= 10.0)
        & (d25["r_gc_s25_kpc"] <= 20.0)
        & d25["eligible_joint"]
        & hh_hii["eligible_joint"]
        & hh_multi["eligible_joint"]
    )
    ids_53 = d25.index[mask_53]
    assert len(ids_53) == 53, f"Expected 53 outer-disk Cepheids, got {len(ids_53)}"
    q_counts = d25.loc[ids_53, "quadrant"].value_counts().to_dict()
    assert q_counts.get(3, 0) == 32 and q_counts.get(4, 0) == 21, f"Unexpected quadrant counts: {q_counts}"

    stars_53 = df_disp.loc[ids_53, ["x_s25_kpc", "y_s25_kpc", "x_dr4_kpc", "y_dr4_kpc", "quadrant"]].copy()

    # 2. Outer-disk forest plot statistics directly from B7 outer_disk_comparison.csv
    outer_rows = df_outer[df_outer["region"] == "outer_10_20_D25_HH14_common"].set_index("model_id")
    for mid in ("D25", "HH14_HII", "HH14_MULTI"):
        assert int(outer_rows.loc[mid, "n_eligible"]) == 53, f"Expected n=53 for {mid}"

    # Verify per-star medians match summary table
    for mid, tbl in (("D25", d25), ("HH14_HII", hh_hii), ("HH14_MULTI", hh_multi)):
        emp_med = tbl.loc[ids_53, "delta_r_kpc"].median()
        csv_med = float(outer_rows.loc[mid, "median_paired_delta_r_kpc"])
        assert abs(emp_med - csv_med) < 1e-5, f"Mismatch for {mid}: {emp_med} vs {csv_med}"

    # 3. Reid-Xu common supported domain (N = 515) directly from B7 outputs
    mask_515 = r19["eligible_joint"] & x23["eligible_joint"]
    ids_515 = r19.index[mask_515]
    assert len(ids_515) == 515, f"Expected 515 common R19/X23 Cepheids, got {len(ids_515)}"

    comp_rows = df_comp[df_comp["domain_type"] == "model_specific_supported"].set_index("model_id")
    r19_stats = {
        "s25_pc": float(r19.loc[ids_515, "r_arm_s25_kpc"].median()) * 1000.0,
        "dr4_pc": float(r19.loc[ids_515, "r_arm_dr4_kpc"].median()) * 1000.0,
    }
    x23_stats = {
        "s25_pc": float(x23.loc[ids_515, "r_arm_s25_kpc"].median()) * 1000.0,
        "dr4_pc": float(x23.loc[ids_515, "r_arm_dr4_kpc"].median()) * 1000.0,
    }
    # Cross-check against R19's model-specific summary row (which equals R19 ∩ X23 = 515)
    assert abs(r19_stats["s25_pc"] - float(comp_rows.loc["R19", "s25_median_kpc"]) * 1000.0) < 0.05
    assert abs(r19_stats["dr4_pc"] - float(comp_rows.loc["R19", "dr4_median_kpc"]) * 1000.0) < 0.05

    return {
        "stars_53": stars_53,
        "outer_rows": outer_rows,
        "n_outer": len(ids_53),
        "q_counts": q_counts,
        "n_r19_x23": len(ids_515),
        "r19_stats": r19_stats,
        "x23_stats": x23_stats,
    }


def draw_panel_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    hbar_h: float,
    fig_h: float,
    badge: str,
    title: str,
    subtitle: str,
    header_bg: str,
    header_edge: str,
    badge_color: str,
    title_pt: float = 15.0,
    sub_pt: float = 14.4,
    badge_r_x: float = 0.0155,
    title_y_off: float = 0.032,
    sub_y_off: float = 0.070,
) -> None:
    """Draw Figure 3/4 rounded panel card with tinted header strip, circular badge, title, and italic subtitle."""
    card = patches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.15), zorder=0,
    )
    fig.add_artist(card)
    header = patches.FancyBboxPatch(
        (x0, y0 + h - hbar_h), w, hbar_h,
        boxstyle="round,pad=0.0,rounding_size=0.011",
        transform=fig.transFigure,
        facecolor=header_bg, edgecolor=header_edge, linewidth=lw(1.05), zorder=1,
    )
    fig.add_artist(header)

    r_y = badge_r_x * (FIG_W / fig_h)
    cx = x0 + badge_r_x + 0.013
    title_y = y0 + h - title_y_off
    sub_y = y0 + h - sub_y_off

    badge_el = patches.Ellipse(
        (cx, title_y), 2 * badge_r_x, 2 * r_y,
        transform=fig.transFigure, facecolor=badge_color, edgecolor="none", zorder=3,
    )
    fig.add_artist(badge_el)
    fig.text(
        cx, title_y - 0.001, badge,
        color="white", fontsize=fs(12.8), fontweight="bold", ha="center", va="center", zorder=4,
    )
    tx = cx + badge_r_x + 0.010
    fig.text(
        tx, title_y, title,
        color=NAVY, fontsize=fs(title_pt), fontweight="bold", ha="left", va="center", zorder=4,
    )
    fig.text(
        x0 + 0.015, sub_y, subtitle,
        color=SLATE, fontsize=fs(sub_pt), style="italic", ha="left", va="center", zorder=4,
    )


def _plot_b7_segments(ax: plt.Axes, segments: list, highlight_arm: str | None = None) -> None:
    """Plot harmonized B7 segments (no extrapolations) using canonical arm colors and line styles."""
    for seg in segments:
        if seg.constraint_status in {"explicit_extrapolation", "published_extension"}:
            continue
        x, y = seg.xy("harmonized")
        if len(x) < 2:
            continue
        color = FIG5_ARM_COLORS.get(seg.arm_id_canonical, NAVY)
        if seg.constraint_status == "weakly_constrained_fit":
            ls_str, width, alpha, z = ":", 1.65, 0.78, 2.3
        else:
            is_hi = highlight_arm is not None and seg.arm_id_canonical == highlight_arm
            ls_str = "-"
            width = 3.25 if is_hi else 2.25
            alpha = 0.98 if is_hi else (0.76 if highlight_arm is not None else 0.92)
            z = 3.2 if is_hi else 2.6
        ax.plot(x, y, color=color, linestyle=ls_str, linewidth=lw(width), alpha=alpha, solid_capstyle="round", zorder=z)


def draw_outer_disk_frame(ax: plt.Axes, solar_r: float, show_ylabel: bool) -> None:
    """Draw zoomed outer-disk Galactic plane X in [-25, 5], Y in [-7, 23] kpc (exact 30x30 kpc square)."""
    x_min, x_max = -25.0, 5.0
    y_min, y_max = -7.0, 23.0
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")

    # Very light gray outer-disk selection annulus (R_GC = 10 to 20 kpc)
    ax.add_patch(
        patches.Wedge(
            (0.0, 0.0), 20.0, 0.0, 360.0, width=10.0,
            facecolor="#E2E8F0", edgecolor="none", alpha=0.45, zorder=0.5,
        )
    )
    # Reference Galactocentric circles
    for rad in (5.0, 10.0, 15.0, 20.0):
        edge_c = "#94A3B8" if rad in (10.0, 20.0) else GRID_CIRCLE
        alpha_c = 0.65 if rad in (10.0, 20.0) else 0.80
        ax.add_patch(
            patches.Circle(
                (0.0, 0.0), rad, fill=False,
                edgecolor=edge_c, linewidth=lw(0.90 if rad in (10.0, 20.0) else 0.80),
                linestyle=":" if rad in (5.0, 15.0) else "--",
                alpha=alpha_c, zorder=1.0,
            )
        )

    # Radius labels along the 20 kpc & 10 kpc boundaries (identical in A & B, star-free)
    ax.text(-10.8, 17.15, "20 kpc", fontsize=fs(10.6), color="#526071", fontweight="bold",
            ha="center", va="bottom", rotation=33, zorder=1.6)
    ax.text(-9.9, -3.1, "10 kpc", fontsize=fs(10.6), color="#526071", fontweight="bold",
            ha="right", va="center", rotation=-70, zorder=1.6)

    # Quadrant axes passing through the Sun
    ax.axhline(solar_r, color="#94A3B8", linewidth=lw(0.90), linestyle="--", alpha=0.78, zorder=1.5)
    ax.axvline(0.0, color="#94A3B8", linewidth=lw(0.90), linestyle="--", alpha=0.78, zorder=1.5)

    # Quadrant labels (32 in Q3, 21 in Q4)
    ax.text(x_min + 1.0, y_max - 1.0, "Q3", fontsize=fs(QUAD_PT), fontweight="bold",
            color=MUTED_SLATE, ha="left", va="top", zorder=7)
    ax.text(x_min + 1.0, y_max - 3.9, "32 Cepheids", fontsize=fs(11.4),
            color=MUTED_SLATE, ha="left", va="top", zorder=7)
    ax.text(x_min + 1.0, y_min + 3.9, "Q4", fontsize=fs(QUAD_PT), fontweight="bold",
            color=MUTED_SLATE, ha="left", va="bottom", zorder=7)
    ax.text(x_min + 1.0, y_min + 1.1, "21 Cepheids", fontsize=fs(11.4),
            color=MUTED_SLATE, ha="left", va="bottom", zorder=7)

    # Galactic center and Sun
    ax.scatter([0.0], [0.0], s=68, marker="+", color=NAVY, linewidths=lw(1.9), zorder=10)
    ax.scatter([0.0], [solar_r], s=32, marker="o", facecolor=GOLD, edgecolor=NAVY, linewidth=lw(1.0), zorder=11)

    xticks = [-25, -20, -15, -10, -5, 0, 5]
    xtick_lbls = ["−25", "−20", "−15", "−10", "−5", "0", "5"]
    yticks = [-5, 0, 5, 10, 15, 20]
    ytick_lbls = ["−5", "0", "5", "10", "15", "20"]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels(xtick_lbls, fontsize=fs(TICK_PT - 0.8), color=NAVY)
    ax.set_yticklabels(ytick_lbls if show_ylabel else [], fontsize=fs(TICK_PT - 0.4), color=NAVY)
    ax.set_xlabel("X (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=3.5)
    if show_ylabel:
        ax.set_ylabel("Y (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=2.5)
    ax.tick_params(axis="both", length=3.6 * FS, width=lw(1.0), pad=3.0 * FS)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(lw(1.05))


def draw_paired_cepheids(ax: plt.Axes, stars_53: pd.DataFrame) -> None:
    """Plot the identical 53 outer-disk Cepheids at Skowron (open orange) and DR4 (filled teal) positions."""
    xs, ys = stars_53["x_s25_kpc"].to_numpy(), stars_53["y_s25_kpc"].to_numpy()
    xd, yd = stars_53["x_dr4_kpc"].to_numpy(), stars_53["y_dr4_kpc"].to_numpy()

    for x0, y0, x1, y1 in zip(xs, ys, xd, yd):
        ax.plot([x0, x1], [y0, y1], color=PAIR_LINE, linewidth=lw(0.85), alpha=0.68, zorder=4.0)

    ax.scatter(
        xs, ys, s=26.0, facecolors="none", edgecolors=MUTED_ORANGE,
        linewidths=lw(1.30), zorder=5.0,
    )
    ax.scatter(
        xd, yd, s=22.0, facecolors=TEAL, edgecolors="#FFFFFF",
        linewidths=lw(0.40), alpha=0.94, zorder=6.0,
    )


def build_fig05_ab(data: dict, b7_models: dict, solar_r: float) -> None:
    """Export Figure 5 (A-B): Competing Interpretations of the Outer Galaxy."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_AB), dpi=300, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.955,
        "Competing Interpretations of the Outer Galaxy",
        fontsize=fs(18.4), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    specs = [
        ("A", "More open spiral geometry", "Drimmel et al. (2025)", MARGIN_X, True),
        ("B", "More tightly wound arms", "Hou & Han (2014) — combined tracers", MARGIN_X + CARD_W + GAP_X, False),
    ]
    for badge, title, subtitle, px, show_yl in specs:
        accent, tint, border = PANEL_THEMES[badge]
        draw_panel_card(
            fig, px, CARD_Y_AB, CARD_W, CARD_H_AB, HBAR_H_AB, FIG_H_AB,
            badge, title, subtitle, tint, border, accent,
            title_pt=15.0, sub_pt=14.4,
        )
        ax_pad_l = 0.088 if show_yl else 0.5 * (CARD_W - PANEL_AX_W)
        ax = fig.add_axes([px + ax_pad_l, CARD_Y_AB + AX_PAD_B_AB, PANEL_AX_W, PANEL_AX_H])
        draw_outer_disk_frame(ax, solar_r=solar_r, show_ylabel=show_yl)

        if badge == "A":
            segs = select_segments_by_scope(b7_models["D25"], "published_full")
            _plot_b7_segments(ax, segs, highlight_arm="Perseus")
            # Call out the open Perseus segment cleanly beside the curve
            ax.text(
                -16.5, 2.0, "Perseus",
                fontsize=fs(ARM_LABEL_PT), fontweight="bold", color=FIG5_ARM_COLORS["Perseus"],
                ha="right", va="center", rotation=56,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
                zorder=8,
            )
        else:
            segs = select_segments_by_scope(b7_models["HH14_MULTI"], "published_full")
            _plot_b7_segments(ax, segs, highlight_arm=None)
            # Call out Outer and Perseus arcs in open, star-free space with short subtle pointers
            ax.annotate(
                "Outer",
                xy=(-7.9, 10.8), xytext=(-11.6, 13.4),
                fontsize=fs(ARM_LABEL_PT), fontweight="bold", color="#B84096",
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color="#B84096", lw=lw(1.1), alpha=0.85, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                zorder=8,
            )
            ax.annotate(
                "Perseus",
                xy=(-8.8, 7.2), xytext=(-10.8, 6.15),
                fontsize=fs(ARM_LABEL_PT), fontweight="bold", color=FIG5_ARM_COLORS["Perseus"],
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=FIG5_ARM_COLORS["Perseus"], lw=lw(1.1), alpha=0.85, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.90),
                zorder=8,
            )

        draw_paired_cepheids(ax, data["stars_53"])

    # Bottom shared legend card (3 compact horizontal bands matching Figure 4)
    leg_box = patches.FancyBboxPatch(
        (MARGIN_X, LEG_Y_AB), 1.0 - 2.0 * MARGIN_X, LEG_H_AB,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.10), zorder=0,
    )
    fig.add_artist(leg_box)

    # Band 1: Canonical spiral-arm colors
    fig.text(
        0.5, LEG_Y_AB + 0.220,
        "Spiral-arm color conventions",
        fontsize=fs(LEG_HDR_PT), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )
    arm_items = [
        ("Norma", "Norma"),
        ("Scutum-Centaurus", "Scutum–Centaurus"),
        ("Sagittarius-Carina", "Sagittarius–Carina"),
        ("Local", "Local"),
        ("Perseus", "Perseus"),
        ("Outer", "Outer"),
    ]
    fig.legend(
        handles=[Line2D([0], [0], color=FIG5_ARM_COLORS[k], lw=lw(3.0), label=lbl) for k, lbl in arm_items],
        loc="center", bbox_to_anchor=(0.5, LEG_Y_AB + 0.172),
        ncol=3, frameon=False, prop={"size": fs(LEG_ITEM_PT - 0.3), "weight": "bold"},
        labelcolor=NAVY, columnspacing=1.8, handlelength=1.40, handletextpad=0.30,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [LEG_Y_AB + 0.130, LEG_Y_AB + 0.130],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 2: Paired Cepheids & selection region
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=MUTED_ORANGE,
                   markeredgewidth=lw(1.5), markersize=7.4, label="Skowron (2025)"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="#FFFFFF",
                   markeredgewidth=lw(0.4), markersize=7.6, label="Gaia DR4 recalculation"),
            Line2D([0], [0], color=PAIR_LINE, lw=lw(1.2), label="Position shift"),
            patches.Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", lw=lw(0.7), alpha=0.85, label="10–20 kpc (Skowron)"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y_AB + 0.088),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT - 0.3), "weight": "bold"},
        labelcolor=NAVY, columnspacing=2.1, handlelength=1.55, handletextpad=0.38,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [LEG_Y_AB + 0.047, LEG_Y_AB + 0.047],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 3: Line styles and reference symbols
    fig.legend(
        handles=[
            Line2D([0], [0], color=NAVY, lw=lw(2.5), ls="-", label="Published fits"),
            Line2D([0], [0], color=NAVY, lw=lw(1.7), ls=":", label="Uncertain far side"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY,
                   markeredgewidth=lw(1.0), markersize=7.4, label="Sun"),
            Line2D([0], [0], marker="+", color="none", markeredgecolor=NAVY,
                   markeredgewidth=lw(2.0), markersize=8.4, label="Galactic center"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y_AB + 0.023),
        ncol=4, frameon=False, prop={"size": fs(LEG_ITEM_PT - 0.6), "weight": "bold"},
        labelcolor=SLATE, columnspacing=1.15, handlelength=1.35, handletextpad=0.30,
    )

    OUTPUT_AB_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_AB_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_AB_PNG} ({int(FIG_W * 300)} x {int(FIG_H_AB * 300)} px @ 300 dpi)")


def build_fig05_cd(data: dict) -> None:
    """Export Figure 5 (C-D): Vertically stacked quantitative comparisons for mobile readability."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_CD), dpi=300, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.962,
        "Impact of Gaia DR4 on Model Agreement",
        fontsize=fs(18.8), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    card_x = 0.020
    card_w = 1.0 - 2.0 * card_x  # 0.960 full width

    # --- Panel C (top card): Forest plot of median paired Δr (N = 53) ---
    cy_c, ch_c = 0.455, 0.470
    hbar_c = 0.088
    accent_c, tint_c, border_c = PANEL_THEMES["C"]
    draw_panel_card(
        fig, card_x, cy_c, card_w, ch_c, hbar_c, FIG_H_CD,
        "C", "Changes in outer-disk model agreement",
        "Same 53 classical Cepheids · 95% paired bootstrap confidence intervals",
        tint_c, border_c, accent_c,
        title_pt=15.0, sub_pt=14.4, badge_r_x=0.0155,
        title_y_off=0.030, sub_y_off=0.066,
    )

    ax_c = fig.add_axes([0.305, cy_c + 0.102, 0.635, ch_c - hbar_c - 0.125])
    ax_c.set_facecolor("#FFFFFF")

    outer = data["outer_rows"]
    rows_c = [
        ("D25", "Drimmel (2025)", "", DRIMMEL_FOREST_COLOR, 2.0),
        ("HH14_HII", "Hou & Han (2014)", "H II regions", HH_HII_FOREST_COLOR, 1.0),
        ("HH14_MULTI", "Hou & Han (2014)", "Combined tracers", HH_MULTI_FOREST_COLOR, 0.0),
    ]

    # Reference vertical grid & zero line
    ax_c.set_xlim(-150.0, 750.0)
    ax_c.set_ylim(-0.58, 2.68)
    xticks_c = [-100, 0, 100, 200, 300, 400, 500, 600, 700]
    for xv in xticks_c:
        if xv == 0:
            ax_c.axvline(0.0, color="#475569", linewidth=lw(1.45), linestyle="--", zorder=1.5)
        else:
            ax_c.axvline(xv, color=GRID_LINE, linewidth=lw(0.90), linestyle=":", zorder=1.0)

    # Subtle row separator between open-arm and tighter multi-arm families
    ax_c.axhline(1.5, color="#E2E8F0", linewidth=lw(0.95), linestyle="-", zorder=0.8)

    for mid, main_lbl, sub_lbl, col, yv in rows_c:
        med_pc = float(outer.loc[mid, "median_paired_delta_r_kpc"]) * 1000.0
        lo_pc = float(outer.loc[mid, "med_delta_r_ci_lo"]) * 1000.0
        hi_pc = float(outer.loc[mid, "med_delta_r_ci_hi"]) * 1000.0
        err_lo = med_pc - lo_pc
        err_hi = hi_pc - med_pc

        ax_c.errorbar(
            [med_pc], [yv],
            xerr=[[err_lo], [err_hi]],
            fmt="o", color=col, ecolor=col,
            elinewidth=lw(2.6), capsize=5.5, capthick=lw(2.2),
            markersize=9.5, markeredgecolor="#FFFFFF", markeredgewidth=lw(0.9),
            zorder=4,
        )
        # Round median to nearest parsec (no CI endpoints numerically annotated per spec)
        sign_str = "−" if round(med_pc) < 0 else "+"
        val_txt = f"{sign_str}{abs(round(med_pc))} pc"
        # Offset slightly above marker so zero line never cuts across label
        txt_x = med_pc + (34.0 if mid == "D25" else 0.0)
        txt_ha = "left" if mid == "D25" else "center"
        ax_c.text(
            txt_x, yv + 0.27, val_txt,
            fontsize=fs(12.2), fontweight="bold", color=NAVY,
            ha=txt_ha, va="bottom",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=5,
        )

        # Crisp two-line left-margin model labels
        if sub_lbl:
            ax_c.text(-172.0, yv + 0.16, main_lbl, fontsize=fs(12.6), fontweight="bold",
                      color=NAVY, ha="right", va="center", clip_on=False)
            ax_c.text(-172.0, yv - 0.19, sub_lbl, fontsize=fs(12.2), style="italic",
                      color=MUTED_SLATE, ha="right", va="center", clip_on=False)
        else:
            ax_c.text(-172.0, yv, main_lbl, fontsize=fs(12.6), fontweight="bold",
                      color=NAVY, ha="right", va="center", clip_on=False)

    ax_c.set_xticks(xticks_c)
    ax_c.set_xticklabels(["−100", "0", "100", "200", "300", "400", "500", "600", "700"],
                         fontsize=fs(TICK_PT), color=NAVY)
    ax_c.set_yticks([])
    ax_c.set_xlabel("Median change in nearest-arm distance (pc)", fontsize=fs(AXIS_LABEL_PT),
                    fontweight="bold", color=SLATE, labelpad=4.5)
    ax_c.tick_params(axis="x", length=3.8 * FS, width=lw(1.0), pad=3.2 * FS)
    for name, sp in ax_c.spines.items():
        if name in ("top", "right", "left"):
            sp.set_visible(False)
        else:
            sp.set_edgecolor(SPINE_COLOR)
            sp.set_linewidth(lw(1.15))

    # Directional labels outside the plotting area (below x-axis)
    dir_y = cy_c + 0.020
    fig.text(0.305, dir_y, "← Closer to fitted arms", fontsize=fs(12.2),
             color=MUTED_SLATE, fontweight="bold", ha="left", va="center")
    fig.text(0.940, dir_y, "Farther from fitted arms →", fontsize=fs(12.2),
             color=MUTED_SLATE, fontweight="bold", ha="right", va="center")

    # --- Panel D (bottom card): Horizontal dumbbell chart for R19 vs X23 (N = 515) ---
    cy_d, ch_d = 0.024, 0.405
    hbar_d = 0.088
    accent_d, tint_d, border_d = PANEL_THEMES["D"]
    draw_panel_card(
        fig, card_x, cy_d, card_w, ch_d, hbar_d, FIG_H_CD,
        "D", "Comparing the Reid and Xu models",
        "Same 515 classical Cepheids within both models' fitting domains",
        tint_d, border_d, accent_d,
        title_pt=15.0, sub_pt=14.4, badge_r_x=0.0155,
        title_y_off=0.030, sub_y_off=0.066,
    )

    # Compact centered inline legend directly below Panel D header strip
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=MUTED_ORANGE,
                   markeredgecolor="#FFFFFF", markeredgewidth=lw(0.7), markersize=8.4, label="Skowron (2025)"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL,
                   markeredgecolor="#FFFFFF", markeredgewidth=lw(0.7), markersize=8.4, label="Gaia DR4 recalculation"),
        ],
        loc="center", bbox_to_anchor=(0.622, cy_d + ch_d - hbar_d - 0.024),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=2.2, handletextpad=0.35,
    )

    ax_d = fig.add_axes([0.305, cy_d + 0.072, 0.635, ch_d - hbar_d - 0.120])
    ax_d.set_facecolor("#FFFFFF")
    ax_d.set_xlim(0.0, 700.0)
    ax_d.set_ylim(-0.55, 1.55)

    xticks_d = [0, 100, 200, 300, 400, 500, 600, 700]
    for xv in xticks_d:
        ax_d.axvline(xv, color=GRID_LINE, linewidth=lw(0.95), linestyle=":", zorder=1.0)

    rows_d = [
        ("Reid et al. (2019)", data["r19_stats"], 1.0),
        ("Xu et al. (2023)", data["x23_stats"], 0.0),
    ]
    for lbl, st, yv in rows_d:
        s25_pc = st["s25_pc"]
        dr4_pc = st["dr4_pc"]

        # Connecting dumbbell bar
        ax_d.plot([s25_pc, dr4_pc], [yv, yv], color="#94A3B8", linewidth=lw(4.0),
                  solid_capstyle="round", zorder=2.5)
        ax_d.scatter([s25_pc], [yv], s=115, facecolor=MUTED_ORANGE, edgecolor="#FFFFFF",
                     linewidth=lw(1.1), zorder=4.0)
        ax_d.scatter([dr4_pc], [yv], s=115, facecolor=TEAL, edgecolor="#FFFFFF",
                     linewidth=lw(1.1), zorder=4.2)

        # Clean left/right non-overlapping value labels rounded to nearest pc
        ax_d.text(s25_pc - 18.0, yv, f"{round(s25_pc)} pc",
                  fontsize=fs(12.2), fontweight="bold", color=NAVY,
                  ha="right", va="center",
                  bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                  zorder=5)
        ax_d.text(dr4_pc + 18.0, yv, f"{round(dr4_pc)} pc",
                  fontsize=fs(12.2), fontweight="bold", color=NAVY,
                  ha="left", va="center",
                  bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
                  zorder=5)

        ax_d.text(-19.0, yv, lbl, fontsize=fs(12.6), fontweight="bold",
                  color=NAVY, ha="right", va="center", clip_on=False)

    ax_d.set_xticks(xticks_d)
    ax_d.set_xticklabels([str(v) for v in xticks_d], fontsize=fs(TICK_PT), color=NAVY)
    ax_d.set_yticks([])
    ax_d.set_xlabel("Median distance to nearest fitted arm (pc)", fontsize=fs(AXIS_LABEL_PT),
                    fontweight="bold", color=SLATE, labelpad=4.5)
    ax_d.tick_params(axis="x", length=3.8 * FS, width=lw(1.0), pad=3.2 * FS)
    for name, sp in ax_d.spines.items():
        if name in ("top", "right", "left"):
            sp.set_visible(False)
        else:
            sp.set_edgecolor(SPINE_COLOR)
            sp.set_linewidth(lw(1.15))

    OUTPUT_CD_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_CD_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_CD_PNG} ({int(FIG_W * 300)} x {int(FIG_H_CD * 300)} px @ 300 dpi)")


def main() -> None:
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC  # 8.122 kpc
    data = load_fig5_data()
    b7_models = build_all_b7_models(BASE_DIR, max_step_kpc=0.008)

    o = data["outer_rows"]
    print(
        f"[VALIDATED] N_outer={data['n_outer']} (Q3={data['q_counts'][3]}, Q4={data['q_counts'][4]}) | "
        f"D25 med(dr)={o.loc['D25', 'median_paired_delta_r_kpc']*1000:+.1f} pc "
        f"[{o.loc['D25', 'med_delta_r_ci_lo']*1000:+.1f}, {o.loc['D25', 'med_delta_r_ci_hi']*1000:+.1f}] | "
        f"HH14_HII med(dr)={o.loc['HH14_HII', 'median_paired_delta_r_kpc']*1000:+.1f} pc "
        f"[{o.loc['HH14_HII', 'med_delta_r_ci_lo']*1000:+.1f}, {o.loc['HH14_HII', 'med_delta_r_ci_hi']*1000:+.1f}] | "
        f"HH14_MULTI med(dr)={o.loc['HH14_MULTI', 'median_paired_delta_r_kpc']*1000:+.1f} pc "
        f"[{o.loc['HH14_MULTI', 'med_delta_r_ci_lo']*1000:+.1f}, {o.loc['HH14_MULTI', 'med_delta_r_ci_hi']*1000:+.1f}]"
    )
    print(
        f"[VALIDATED] N_R19_X23={data['n_r19_x23']} | "
        f"R19: {data['r19_stats']['s25_pc']:.1f} -> {data['r19_stats']['dr4_pc']:.1f} pc | "
        f"X23: {data['x23_stats']['s25_pc']:.1f} -> {data['x23_stats']['dr4_pc']:.1f} pc"
    )

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    build_fig05_ab(data, b7_models, solar_r)
    build_fig05_cd(data)


if __name__ == "__main__":
    main()
