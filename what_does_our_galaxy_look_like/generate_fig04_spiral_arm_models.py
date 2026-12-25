#!/usr/bin/env python3
"""Generate Figure 4 as four independently zoomable side-by-side PNG images:

  1. images/fig04_ab_spiral_arm_networks.png
     Title: "Proposed Galactic Spiral-Arm Networks"
       A — Reid et al. (2019): Proposed four-arm network
       B — Xu et al. (2023): Inner two-arm symmetry & branches

  2. images/fig04_cd_spiral_arm_comparison.png
     Title: "Cepheid Constraints and Model Comparison"
       C — Drimmel et al. (2025): Classical Cepheids (fitted segments)
       D — Reid, Xu and Drimmel: Published primary fitted segments

  3. images/fig04_ef_gas_spiral_arm_models.png
     Title: "Spiral Structure Traced by Galactic Gas"
       E — Levine et al. (2006): Neutral atomic hydrogen (H I)
       F — Sun et al. (2024): Molecular gas (CO)

  4. images/fig04_gh_multi_tracer_spiral_arm_models.png
     Title: "H II Regions and Multiple-Tracer Models"
       G — Hou & Han (2014): H II regions
       H — Hou & Han (2014): H II regions, molecular clouds and masers

Uses validated Experiment A primary fits, Experiment A7 reconstructed global networks,
and Experiment B7 harmonized prescriptions in src/milky_way_spiral_structure/ (no
existing experiment files modified), preserving the exact typography, card chrome,
bullet-point annotations, and scaling hierarchy of Figures 2, 3, and 4
(FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80, 300 dpi).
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
import pandas as pd

from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.extended_spiral_models import (
    build_all_b7_models,
    select_segments_by_scope,
)
from milky_way_spiral_structure.geometry import sample_segment_curve
from milky_way_spiral_structure.global_network_plotting import draw_galactic_bar
from milky_way_spiral_structure.global_networks import build_global_networks
from milky_way_spiral_structure.models import (
    CANONICAL_ARM_COLORS,
    MODEL_COLORS,
    load_all_models,
)

OUTPUT_AB_PNG = BASE_DIR / "images" / "fig04_ab_spiral_arm_networks.png"
OUTPUT_CD_PNG = BASE_DIR / "images" / "fig04_cd_spiral_arm_comparison.png"
OUTPUT_EF_PNG = BASE_DIR / "images" / "fig04_ef_gas_spiral_arm_models.png"
OUTPUT_GH_PNG = BASE_DIR / "images" / "fig04_gh_multi_tracer_spiral_arm_models.png"

OSC_COLOR = "#78350F"  # Warm dark brown for Outer+1 / OSC (distinct from 3-kpc)
LEVINE_NEUTRAL = "#0F766E"  # Single neutral color for Levine (2006) H I arms 1-4

FIG4_ARM_COLORS = {
    **CANONICAL_ARM_COLORS,
    "Outer+1 / OSC": OSC_COLOR,
    "Unassigned (H I)": LEVINE_NEUTRAL,
}

# Exact Figure 2 & 3 scaling parity (FIG_W = 8.0 in, LOG_W = 10.0 -> FS = 0.80)
# Slightly taller canvas (6.55 in) gives the unified larger bottom legend generous breathing room.
FIG_W, FIG_H = 8.0, 6.55
LOG_W = 10.0
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    return pt * FS


def lw(w: float) -> float:
    return w * FS


# Unified font hierarchy applied IDENTICALLY across ALL 8 panels (A-H)
QUAD_PT = 12.2          # Q1, Q2, Q3, Q4 quadrant labels inside plot frames
BULLET_PT = 11.4        # In-plot bullet annotations (Panels A-D, F-H)
LEG_HDR_PT = 12.2       # Bottom legend italic section headers
LEG_ITEM_PT = 12.0      # ALL legend items (arm colors, line styles, Sun/GC/Bar)
TICK_PT = 11.6          # Axis tick labels
AXIS_LABEL_PT = 12.8    # X (kpc) / Y (kpc) labels


# Unified Figures 2 & 3 neutral palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CIRCLE = "#D4DCE6"
SPINE_COLOR = "#343A40"
GOLD = "#F5B700"
BAR_FACE = "#CBD5E1"
BAR_EDGE = "#94A3B8"

PANEL_THEMES = {
    "A": (MODEL_COLORS["R19"], "#EDF5FC", "#A8CEEE"),
    "B": (MODEL_COLORS["X23"], "#FDF0F9", "#E8B4D9"),
    "C": (MODEL_COLORS["D25"], "#FDF5ED", "#F0CAA2"),
    "D": (NAVY, "#EEF2F6", "#CBD5E1"),
    "E": (LEVINE_NEUTRAL, "#ECF7F5", "#9CD4CB"),
    "F": ("#B45309", "#FEF6EC", "#F0CE9F"),
    "G": ("#7C3AED", "#F4F0FE", "#CBB8F5"),
    "H": ("#4338CA", "#EFF0FE", "#B8BDF3"),
}

ARM_LEGEND_AB = [
    ("Norma", "Norma"),
    ("Scutum-Centaurus", "Scutum / Centaurus"),
    ("Sagittarius-Carina", "Sagittarius / Carina"),
    ("Local", "Local / Orion"),
    ("Perseus", "Perseus"),
    ("Outer", "Outer"),
    ("3-kpc", "3-kpc arm"),
]

ARM_LEGEND_C = [
    ("Scutum-Centaurus", "Scutum"),
    ("Sagittarius-Carina", "Sagittarius–Carina"),
    ("Local", "Local / Orion"),
    ("Perseus", "Perseus"),
]

# Shared layout geometry (identical 2.976 x 2.976 in square maps across ALL 8 panels)
MARGIN_X = 0.016
GAP_X = 0.016
CARD_W = (1.0 - 2.0 * MARGIN_X - GAP_X) / 2.0  # 0.476
LEG_Y, LEG_H = 0.014, 0.252                    # 0.014 .. 0.266 (1.65 in generous legend)
CARD_Y, CARD_H = 0.282, 0.634                  # 0.282 .. 0.916 (4.15 in cards)
HBAR_H = 0.092                                 # header strip: 0.824 .. 0.916
PANEL_AX_W = CARD_W - 0.088 - 0.016            # 0.372 -> 2.976 in
PANEL_AX_H = PANEL_AX_W * (FIG_W / FIG_H)      # exact 2.976 in square
AX_PAD_B = 0.070                               # X ticks + X (kpc) label


def draw_panel_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    badge: str,
    title: str,
    subtitle: str,
    header_bg: str,
    header_edge: str,
    badge_color: str,
) -> None:
    """Draw Figure 2/3 rounded panel card with tinted header strip, circular badge, title, and italic subtitle."""
    card = patches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.15), zorder=0,
    )
    fig.add_artist(card)
    header = patches.FancyBboxPatch(
        (x0, y0 + h - HBAR_H), w, HBAR_H,
        boxstyle="round,pad=0.0,rounding_size=0.011",
        transform=fig.transFigure,
        facecolor=header_bg, edgecolor=header_edge, linewidth=lw(1.05), zorder=1,
    )
    fig.add_artist(header)

    r_x = 0.0155
    r_y = r_x * (FIG_W / FIG_H)
    cx = x0 + 0.028
    title_y = y0 + h - 0.032
    sub_y = y0 + h - 0.071

    badge_el = patches.Ellipse(
        (cx, title_y), 2 * r_x, 2 * r_y,
        transform=fig.transFigure, facecolor=badge_color, edgecolor="none", zorder=3,
    )
    fig.add_artist(badge_el)
    fig.text(
        cx, title_y - 0.001, badge,
        color="white", fontsize=fs(12.8), fontweight="bold", ha="center", va="center", zorder=4,
    )
    tx = cx + r_x + 0.010
    fig.text(
        tx, title_y, title,
        color=NAVY, fontsize=fs(15.0), fontweight="bold", ha="left", va="center", zorder=4,
    )
    fig.text(
        x0 + 0.014, sub_y, subtitle,
        color=SLATE, fontsize=fs(14.4), style="italic", ha="left", va="center", zorder=4,
    )


def draw_galactic_frame(ax: plt.Axes, solar_r: float, show_ylabel: bool) -> None:
    """Draw harmonized face-on Galactic plane [-25, 25] kpc (Sun & GC labeled in legend)."""
    lim = 25.0
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")

    for rad in (5.0, 10.0, 15.0, 20.0):
        ax.add_patch(
            patches.Circle(
                (0.0, 0.0), rad, fill=False,
                edgecolor=GRID_CIRCLE, linewidth=lw(0.85), linestyle=":", zorder=1,
            )
        )

    ax.axhline(solar_r, color="#94A3B8", linewidth=lw(0.90), linestyle="--", alpha=0.78, zorder=1.5)
    ax.axvline(0.0, color="#94A3B8", linewidth=lw(0.90), linestyle="--", alpha=0.78, zorder=1.5)

    ax.text(lim - 1.2, solar_r + 1.1, "Q2", fontsize=fs(QUAD_PT), fontweight="bold", color=MUTED_SLATE, ha="right", va="bottom", zorder=7)
    ax.text(lim - 1.2, solar_r - 1.1, "Q1", fontsize=fs(QUAD_PT), fontweight="bold", color=MUTED_SLATE, ha="right", va="top", zorder=7)
    ax.text(-lim + 1.2, solar_r + 1.1, "Q3", fontsize=fs(QUAD_PT), fontweight="bold", color=MUTED_SLATE, ha="left", va="bottom", zorder=7)
    ax.text(-lim + 1.2, solar_r - 1.1, "Q4", fontsize=fs(QUAD_PT), fontweight="bold", color=MUTED_SLATE, ha="left", va="top", zorder=7)

    ax.scatter([0.0], [0.0], s=68, marker="+", color=NAVY, linewidths=lw(1.9), zorder=10)
    ax.scatter([0.0], [solar_r], s=30, marker="o", facecolor=GOLD, edgecolor=NAVY, linewidth=lw(1.0), zorder=11)

    ticks = [-20, -10, 0, 10, 20]
    tick_lbls = ["−20", "−10", "0", "10", "20"]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(tick_lbls, fontsize=fs(TICK_PT), color=NAVY)
    ax.set_yticklabels(tick_lbls if show_ylabel else [], fontsize=fs(TICK_PT), color=NAVY)
    ax.set_xlabel("X (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=3.5)
    if show_ylabel:
        ax.set_ylabel("Y (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=2.5)
    ax.tick_params(axis="both", length=3.6 * FS, width=lw(1.0), pad=3.2 * FS)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(lw(1.05))


def add_panel_bullets(
    ax: plt.Axes,
    items: list[tuple[str | None, str]],
    accent_color: str,
    y_rows: list[float] | None = None,
) -> None:
    """Draw aligned, unboxed Medium-readable bullets across the lower plot area."""
    x_marker = -23.0
    x_text = -20.8
    if y_rows is None:
        y_rows = [-14.0, -17.9, -21.8]
    for (badge, text), y in zip(items, y_rows):
        if badge is None:
            ax.plot(
                [x_marker], [y],
                marker="o", markersize=4.0, color=accent_color,
                linestyle="none", zorder=13,
            )
        else:
            ax.text(
                x_marker, y, badge,
                fontsize=fs(8.6), fontweight="bold", color="#FFFFFF",
                ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.22", facecolor=SLATE, edgecolor="none"),
                zorder=14,
            )
        ax.text(
            x_text, y, text,
            fontsize=fs(BULLET_PT), fontweight="bold", color=NAVY,
            ha="left", va="center", linespacing=1.18,
            zorder=13,
        )


def add_connection_pointer(
    ax: plt.Axes,
    badge: str,
    xy: tuple[float, float],
    xytext: tuple[float, float],
) -> None:
    """Add a minimal numbered arrow pointing to a specific arm connection (no redundant text box)."""
    ax.annotate(
        badge,
        xy=xy,
        xytext=xytext,
        fontsize=fs(8.2), fontweight="bold", color="#FFFFFF",
        ha="center", va="center",
        bbox=dict(boxstyle="circle,pad=0.24", facecolor=SLATE, edgecolor="#FFFFFF", linewidth=lw(0.8)),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.40,head_width=0.24",
            color=SLATE,
            lw=lw(1.05),
            shrinkA=2.5,
            shrinkB=2.0,
        ),
        zorder=14,
    )


def plot_global_network(ax: plt.Axes, df_pts: pd.DataFrame, df_meta: pd.DataFrame, model_id: str) -> None:
    meta_m = df_meta[df_meta["model_id"] == model_id]
    draw_order = {
        "hypothetical_connection": 0,
        "proposed_extension": 1,
        "additional_observational_constraint": 2,
        "supplementary_fit": 3,
        "primary_fit": 4,
    }
    sorted_meta = meta_m.assign(_ord=meta_m["constraint_status"].map(draw_order).fillna(1)).sort_values("_ord")
    for _, mrow in sorted_meta.iterrows():
        g = df_pts[df_pts["segment_id"] == mrow["segment_id"]].sort_values("point_index")
        if g.empty:
            continue
        arm_col = CANONICAL_ARM_COLORS.get(mrow["canonical_arm"], "#555555")
        st = mrow["constraint_status"]
        if st == "primary_fit":
            ls, width, alpha, z = "-", 2.55, 0.96, 6
        elif st in {"supplementary_fit", "additional_observational_constraint"}:
            ls, width, alpha, z = "-.", 1.50, 0.82, 4.5
        else:
            ls, width, alpha, z = "--", 1.45, 0.74, 4.0
        ax.plot(
            g["x_harmonized_kpc"], g["y_harmonized_kpc"],
            color=arm_col, linestyle=ls, linewidth=lw(width), alpha=alpha, zorder=z,
        )


def draw_legend_card(fig: plt.Figure) -> None:
    leg_box = patches.FancyBboxPatch(
        (MARGIN_X, LEG_Y), 1.0 - 2.0 * MARGIN_X, LEG_H,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.10), zorder=0,
    )
    fig.add_artist(leg_box)


def build_fig04_ab(
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    solar_r: float,
) -> None:
    """Export Figure 4 (A–B): Proposed Galactic Spiral-Arm Networks."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.955,
        "Proposed Galactic Spiral-Arm Networks",
        fontsize=fs(18.6), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    specs = [
        ("A", "Reid et al. (2019)", "Proposed four-arm network", MARGIN_X, True),
        ("B", "Xu et al. (2023)", "Inner two-arm symmetry & branches", MARGIN_X + CARD_W + GAP_X, False),
    ]
    for badge, title, subtitle, px, show_yl in specs:
        accent, tint, border = PANEL_THEMES[badge]
        draw_panel_card(fig, px, CARD_Y, CARD_W, CARD_H, badge, title, subtitle, tint, border, accent)
        ax_pad_l = 0.088 if show_yl else 0.5 * (CARD_W - PANEL_AX_W)
        ax = fig.add_axes([px + ax_pad_l, CARD_Y + AX_PAD_B, PANEL_AX_W, PANEL_AX_H])
        draw_galactic_frame(ax, solar_r=solar_r, show_ylabel=show_yl)

        if badge == "A":
            draw_galactic_bar(ax, "R19", solar_r=solar_r, facecolor=BAR_FACE, edgecolor=BAR_EDGE, alpha=0.45, zorder=2.0)
            plot_global_network(ax, df_r19, df_meta, model_id="R19")
            add_connection_pointer(ax, "1", xy=(0.0, -7.02), xytext=(6.2, -10.8))
            add_connection_pointer(ax, "2", xy=(-9.6, -2.5), xytext=(-16.2, -3.5))
            add_panel_bullets(ax, [
                (None, "Four major spiral arms"),
                ("1", "Norma–Outer continuity"),
                ("2", "Sagittarius–Carina continuity"),
            ], accent_color=accent)
        else:
            draw_galactic_bar(ax, "X23", solar_r=solar_r, facecolor=BAR_FACE, edgecolor=BAR_EDGE, alpha=0.45, zorder=2.0)
            plot_global_network(ax, df_x23, df_meta, model_id="X23")
            add_connection_pointer(ax, "1", xy=(2.24, -5.49), xytext=(8.8, -8.8))
            add_connection_pointer(ax, "2", xy=(-4.8, 3.7), xytext=(-13.8, 2.0))
            add_panel_bullets(ax, [
                (None, "Two dominant inner arms"),
                ("1", "Perseus–Sagittarius branch"),
                ("2", "Norma–Centaurus branch"),
            ], accent_color=accent)

    draw_legend_card(fig)

    # Band 1: 7 canonical spiral-arm colors
    fig.text(
        0.5, LEG_Y + 0.224,
        "Spiral-arm color conventions",
        fontsize=fs(LEG_HDR_PT), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )
    arm_handles = [
        Line2D([0], [0], color=CANONICAL_ARM_COLORS[key], lw=lw(3.1), label=label)
        for key, label in ARM_LEGEND_AB
    ]
    fig.legend(
        handles=arm_handles, loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.171),
        ncol=4, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=0.85, handlelength=1.25, handletextpad=0.28,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [LEG_Y + 0.126, LEG_Y + 0.126],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 2: Line conventions (2 balanced lines)
    fig.legend(
        handles=[
            Line2D([0], [0], color=NAVY, lw=lw(2.7), ls="-", label="Primary published fits"),
            Line2D([0], [0], color=NAVY, lw=lw(1.7), ls="--", alpha=0.82, label="Proposed extensions / bar connections"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.100),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=SLATE, columnspacing=1.9, handlelength=2.0, handletextpad=0.42,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=NAVY, lw=lw(1.75), ls="-.", label="Additional constraints / Young massive star fits"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.068),
        ncol=1, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=SLATE, handlelength=2.0, handletextpad=0.42,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [LEG_Y + 0.045, LEG_Y + 0.045],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 3: Reference symbols
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY,
                   markeredgewidth=lw(1.0), markersize=7.6, label="Sun"),
            Line2D([0], [0], marker="+", color="none", markeredgecolor=NAVY,
                   markeredgewidth=lw(2.0), markersize=8.6, label="Galactic center"),
            patches.Patch(facecolor=BAR_FACE, edgecolor=BAR_EDGE, lw=lw(0.9), alpha=0.65, label="Galactic bar"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.022),
        ncol=3, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=2.2, handlelength=1.7, handletextpad=0.40,
    )

    OUTPUT_AB_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_AB_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_AB_PNG} ({int(FIG_W * 300)} x {int(FIG_H * 300)} px @ 300 dpi)")


def build_fig04_cd(models: dict, solar_r: float) -> None:
    """Export Figure 4 (C–D): Cepheid Constraints and Model Comparison."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.955,
        "Cepheid Constraints and Model Comparison",
        fontsize=fs(18.6), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    specs = [
        ("C", "Drimmel et al. (2025)", "Classical Cepheids (fitted segments)", MARGIN_X, True),
        ("D", "Reid, Xu and Drimmel", "Published primary fitted segments", MARGIN_X + CARD_W + GAP_X, False),
    ]
    for badge, title, subtitle, px, show_yl in specs:
        accent, tint, border = PANEL_THEMES[badge]
        draw_panel_card(fig, px, CARD_Y, CARD_W, CARD_H, badge, title, subtitle, tint, border, accent)
        ax_pad_l = 0.088 if show_yl else 0.5 * (CARD_W - PANEL_AX_W)
        ax = fig.add_axes([px + ax_pad_l, CARD_Y + AX_PAD_B, PANEL_AX_W, PANEL_AX_H])
        draw_galactic_frame(ax, solar_r=solar_r, show_ylabel=show_yl)

        if badge == "C":
            for seg in models["D25_fitted"]:
                arm_col = CANONICAL_ARM_COLORS.get(seg.canonical_arm, "#444444")
                c_fit = sample_segment_curve(
                    seg, step_deg=0.1, max_spacing_kpc=0.05,
                    frame_mode="harmonized", target_solar_radius_kpc=solar_r,
                )
                ax.plot(c_fit["x_kpc"], c_fit["y_kpc"], color=arm_col, linewidth=lw(2.55), linestyle="-", alpha=0.96, zorder=6)
            add_panel_bullets(ax, [
                (None, "Cepheid-constrained segments"),
                (None, "Predominantly Q3–Q4 coverage"),
                (None, "No prescribed global connections"),
            ], accent_color=accent)
        else:
            panel_d_colors = {
                "R19_fitted": "#374151",  # Charcoal gray
                "X23_maser": "#BE123C",   # Crimson
                "D25_fitted": "#D97706",  # Orange
            }
            for key, lw_m in [
                ("R19_fitted", 1.85),
                ("X23_maser", 1.65),
                ("D25_fitted", 1.95),
            ]:
                for seg in models[key]:
                    c_fit = sample_segment_curve(
                        seg, step_deg=0.1, max_spacing_kpc=0.05,
                        frame_mode="harmonized", target_solar_radius_kpc=solar_r,
                    )
                    ax.plot(c_fit["x_kpc"], c_fit["y_kpc"], color=panel_d_colors[key], linewidth=lw(lw_m), linestyle="-", alpha=0.92, zorder=6)
            add_panel_bullets(ax, [
                (None, "Similar Reid and Xu fits"),
                (None, "Complementary Cepheid coverage"),
                (None, "Differences in fitted arm positions"),
            ], accent_color=accent)

    draw_legend_card(fig)

    # Band 1: Panel C spiral-arm colors (only the 4 arms present in Drimmel et al. 2025)
    fig.text(
        0.5, LEG_Y + 0.222,
        "Panel C — Colors identify spiral arms",
        fontsize=fs(LEG_HDR_PT), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=CANONICAL_ARM_COLORS[key], lw=lw(3.1), label=label)
            for key, label in ARM_LEGEND_C
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.178),
        ncol=4, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=1.05, handlelength=1.55, handletextpad=0.35,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [LEG_Y + 0.142, LEG_Y + 0.142],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 2: Panel D primary fitted segment colors
    fig.text(
        0.5, LEG_Y + 0.114,
        "Panel D — Colors identify models",
        fontsize=fs(LEG_HDR_PT), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color="#374151", lw=lw(3.0), label="Reid et al. (2019)"),
            Line2D([0], [0], color="#BE123C", lw=lw(3.0), label="Xu et al. (2023) — masers"),
            Line2D([0], [0], color="#D97706", lw=lw(3.0), label="Drimmel et al. (2025)"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.074),
        ncol=3, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=1.35, handlelength=1.70, handletextpad=0.38,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [LEG_Y + 0.045, LEG_Y + 0.045],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 3: Reference symbols (no Galactic bar in C–D)
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY,
                   markeredgewidth=lw(1.0), markersize=7.6, label="Sun"),
            Line2D([0], [0], marker="+", color="none", markeredgecolor=NAVY,
                   markeredgewidth=lw(2.0), markersize=8.6, label="Galactic center"),
        ],
        loc="center", bbox_to_anchor=(0.5, LEG_Y + 0.022),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=2.6, handlelength=1.7, handletextpad=0.40,
    )

    OUTPUT_CD_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_CD_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_CD_PNG} ({int(FIG_W * 300)} x {int(FIG_H * 300)} px @ 300 dpi)")


def _plot_b7_segments(
    ax: plt.Axes,
    segments: list,
    color_override: str | None = None,
    lw_primary: float = 2.45,
    lw_weak: float = 1.65,
) -> None:
    """Plot B7 harmonized segments (no explicit extrapolations) using Fig. 4 line styles."""
    for seg in segments:
        if seg.constraint_status in {"explicit_extrapolation", "published_extension"}:
            continue
        x, y = seg.xy("harmonized")
        if len(x) < 2:
            continue
        col = color_override if color_override is not None else FIG4_ARM_COLORS.get(seg.arm_id_canonical, "#555555")
        if seg.constraint_status == "primary_fit":
            ax.plot(x, y, color=col, lw=lw(lw_primary), ls="-", alpha=0.96, zorder=6)
        elif seg.constraint_status == "supplementary_fit":
            ax.plot(x, y, color=col, lw=lw(1.65), ls="-.", alpha=0.88, zorder=5)
        elif seg.constraint_status == "weakly_constrained_fit":
            ax.plot(x, y, color=col, lw=lw(lw_weak), ls=":", alpha=0.82, zorder=4.5)


def build_fig04_ef(b7_models: dict, solar_r: float) -> None:
    """Export Figure 4 (E–F): Spiral Structure Traced by Galactic Gas (L06 & S24)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.955,
        "Spiral Structure Traced by Galactic Gas",
        fontsize=fs(18.6), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    specs = [
        ("E", "Levine et al. (2006)", "Neutral atomic hydrogen (H I)", MARGIN_X, True),
        ("F", "Sun et al. (2024)", "Molecular gas (CO)", MARGIN_X + CARD_W + GAP_X, False),
    ]
    for badge, title, subtitle, px, show_yl in specs:
        accent, tint, border = PANEL_THEMES[badge]
        draw_panel_card(fig, px, CARD_Y, CARD_W, CARD_H, badge, title, subtitle, tint, border, accent)
        ax_pad_l = 0.088 if show_yl else 0.5 * (CARD_W - PANEL_AX_W)
        ax = fig.add_axes([px + ax_pad_l, CARD_Y + AX_PAD_B, PANEL_AX_W, PANEL_AX_H])
        draw_galactic_frame(ax, solar_r=solar_r, show_ylabel=show_yl)

        if badge == "E":
            # Subtle shading of excluded ±15° Sun-GC wedges (Levine et al. 2006 Sect. 2)
            for ang0 in (75.0, 255.0):
                ax.add_patch(
                    patches.Wedge(
                        (0.0, solar_r), 36.0, ang0, ang0 + 30.0,
                        facecolor="#E2E8F0", edgecolor="none", alpha=0.42, zorder=0.5,
                    )
                )
            # Inner limit of the harmonized L06 spiral fit (native R_0 = 8.5 kpc circle,
            # shifted rigidly by delta_y = solar_r - 8.5 = -0.378 kpc to preserve heliocentric
            # coordinates; note proportional scaling of the 8.6 kpc H I map inner edge would
            # instead give 8.6 * 8.122 / 8.5 = 8.218 kpc centered on GC).
            delta_y_l06 = solar_r - 8.5
            ax.add_patch(
                patches.Circle(
                    (0.0, delta_y_l06), 8.5, facecolor="#F1F5F9", edgecolor="#CBD5E1",
                    lw=lw(0.75), ls=":", alpha=0.45, zorder=0.6,
                )
            )
            l06_segs = select_segments_by_scope(b7_models["L06"], "published_full")
            # Preserve gaps in excluded wedges (plot primary solid segments only; dotted indicates weakly constrained wedge)
            _plot_b7_segments(ax, l06_segs, color_override=LEVINE_NEUTRAL, lw_primary=2.40, lw_weak=1.45)

            # Native Levine Table 1 arm identifiers (1-4; placed cleanly beside each outer curve)
            arm_badges = [
                ("1", (10.6, 16.5)),
                ("2", (-9.5, 15.2)),
                ("3", (-15.0, -14.8)),
                ("4", (12.8, -19.2)),
            ]
            for num, (bx, by) in arm_badges:
                ax.text(
                    bx, by, num,
                    fontsize=fs(8.6), fontweight="bold", color="#FFFFFF",
                    ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.22", facecolor=LEVINE_NEUTRAL, edgecolor="#FFFFFF", lw=lw(0.75)),
                    zorder=12,
                )
        else:
            s24_segs = select_segments_by_scope(b7_models["S24"], "published_full")
            _plot_b7_segments(ax, s24_segs, lw_primary=2.50, lw_weak=1.70)
            add_panel_bullets(ax, [
                (None, "Three outer CO arms (Model 2b)"),
                (None, "Pitch angles 3.5°–12.3°"),
                (None, "Anticenter gap preserved"),
            ], accent_color=accent)

    # Compact legend card tailored to E-F content (eliminates excess blank space,
    # keeping exact 2400x1965 canvas & unchanged typography).
    ef_leg_y = LEG_Y - 0.004
    ef_leg_h = 0.252
    ef_box = patches.FancyBboxPatch(
        (MARGIN_X, ef_leg_y), 1.0 - 2.0 * MARGIN_X, ef_leg_h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.10), zorder=0,
    )
    fig.add_artist(ef_box)

    # Band 1: Header + Panel E/F arm colors + explicit 1-4 numbered badge legend
    fig.text(
        0.5, ef_leg_y + 0.232,
        "Spiral-arm colors and identifiers",
        fontsize=fs(LEG_HDR_PT), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=LEVINE_NEUTRAL, lw=lw(3.0), label="H I spiral-arm fits"),
            Line2D([0], [0], color=FIG4_ARM_COLORS["Perseus"], lw=lw(3.0), label="Perseus"),
            Line2D([0], [0], color=FIG4_ARM_COLORS["Outer"], lw=lw(3.0), label="Outer"),
            Line2D([0], [0], color=OSC_COLOR, lw=lw(3.0), label="Outer Scutum–Centaurus (OSC)"),
        ],
        loc="center", bbox_to_anchor=(0.5, ef_leg_y + 0.187),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=1.8, handlelength=1.7, handletextpad=0.40,
    )

    # Explicit legend row for numbered teal badges (1)-(4) from Levine et al. (2006) Table 1 / Fig. 4A
    id_row_y = ef_leg_y + 0.137
    badge_xs = [0.275, 0.303, 0.331, 0.359]
    for num, bx in zip(("1", "2", "3", "4"), badge_xs):
        fig.text(
            bx, id_row_y, num,
            fontsize=fs(8.4), fontweight="bold", color="#FFFFFF",
            ha="center", va="center", transform=fig.transFigure,
            bbox=dict(boxstyle="circle,pad=0.20", facecolor=LEVINE_NEUTRAL, edgecolor="none"),
            zorder=5,
        )
    fig.text(
        0.380, id_row_y,
        "Original arm IDs (Levine et al., 2006)",
        fontsize=fs(LEG_ITEM_PT), fontweight="bold", color=NAVY,
        ha="left", va="center", transform=fig.transFigure, zorder=5,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [ef_leg_y + 0.114, ef_leg_y + 0.114],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 2: Line styles & shaded exclusions (2 clean rows to avoid horizontal crowding)
    fig.legend(
        handles=[
            Line2D([0], [0], color=NAVY, lw=lw(2.6), ls="-", label="Published spiral-arm fits"),
            Line2D([0], [0], color=NAVY, lw=lw(1.8), ls=":", label="Weakly constrained or excluded segments"),
        ],
        loc="center", bbox_to_anchor=(0.5, ef_leg_y + 0.091),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT - 0.4), "weight": "bold"},
        labelcolor=SLATE, columnspacing=1.35, handlelength=1.55, handletextpad=0.35,
    )
    fig.legend(
        handles=[
            patches.Patch(facecolor="#E2E8F0", edgecolor="#CBD5E1", lw=lw(0.7), alpha=0.8, label="Regions excluded from the H I analysis"),
        ],
        loc="center", bbox_to_anchor=(0.5, ef_leg_y + 0.060),
        ncol=1, frameon=False, prop={"size": fs(LEG_ITEM_PT - 0.4), "weight": "bold"},
        labelcolor=SLATE, handlelength=1.55, handletextpad=0.35,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [ef_leg_y + 0.039, ef_leg_y + 0.039],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 3: Reference symbols
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY,
                   markeredgewidth=lw(1.0), markersize=7.6, label="Sun"),
            Line2D([0], [0], marker="+", color="none", markeredgecolor=NAVY,
                   markeredgewidth=lw(2.0), markersize=8.6, label="Galactic center"),
        ],
        loc="center", bbox_to_anchor=(0.5, ef_leg_y + 0.019),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=2.6, handlelength=1.7, handletextpad=0.40,
    )

    OUTPUT_EF_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_EF_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_EF_PNG} ({int(FIG_W * 300)} x {int(FIG_H * 300)} px @ 300 dpi)")


def build_fig04_gh(b7_models: dict, solar_r: float) -> None:
    """Export Figure 4 (G–H): Models Based on H II Regions and Multiple Tracers (Hou & Han 2014).

    Coordinate note: Both panels plot B7 harmonized coordinates (`seg.xy("harmonized")`),
    which apply a heliocentric-preserving rigid translation along the Sun–GC axis
    (X_c = X_m, Y_c = Y_m + (8.122 - 8.3) kpc) from the native Hou & Han (2014) Table 4
    frame (R_sun = 8.3 kpc) onto the common article frame (R_sun = 8.122 kpc), preserving
    native arm geometry without radial rescaling.
    """
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)
    fig.text(
        0.5, 0.955,
        "H II Regions and Multiple-Tracer Models",
        fontsize=fs(18.6), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    specs = [
        ("G", "Hou & Han (2014)", "H II regions", MARGIN_X, True),
        ("H", "Hou & Han (2014)", "H II, molecular clouds & masers", MARGIN_X + CARD_W + GAP_X, False),
    ]
    for badge, title, subtitle, px, show_yl in specs:
        accent, tint, border = PANEL_THEMES[badge]
        draw_panel_card(fig, px, CARD_Y, CARD_W, CARD_H, badge, title, subtitle, tint, border, accent)
        ax_pad_l = 0.088 if show_yl else 0.5 * (CARD_W - PANEL_AX_W)
        ax = fig.add_axes([px + ax_pad_l, CARD_Y + AX_PAD_B, PANEL_AX_W, PANEL_AX_H])
        draw_galactic_frame(ax, solar_r=solar_r, show_ylabel=show_yl)

        if badge == "G":
            segs_g = select_segments_by_scope(b7_models["HH14_HII"], "published_full")
            _plot_b7_segments(ax, segs_g, lw_primary=2.35, lw_weak=1.60)
            add_panel_bullets(ax, [
                (None, "Six polynomial-logarithmic arms"),
                (None, "Logarithmic Local Arm"),
                (None, "Variable pitch angles"),
            ], accent_color=accent, y_rows=[-13.2, -17.6, -22.0])
        else:
            segs_h = select_segments_by_scope(b7_models["HH14_MULTI"], "published_full")
            _plot_b7_segments(ax, segs_h, lw_primary=2.35, lw_weak=1.60)
            add_panel_bullets(ax, [
                (None, "Six polynomial-logarithmic arms"),
                (None, "Logarithmic Local Arm"),
                (None, "Different Outer and Outer+1\narm positions"),
            ], accent_color=accent, y_rows=[-12.0, -16.4, -21.2])

    # Legend card for G-H including single explicit solar-distance convention line
    gh_leg_y = LEG_Y + 0.016
    gh_leg_h = 0.228
    gh_box = patches.FancyBboxPatch(
        (MARGIN_X, gh_leg_y), 1.0 - 2.0 * MARGIN_X, gh_leg_h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.10), zorder=0,
    )
    fig.add_artist(gh_box)

    # Band 1: Canonical arm colors (matching Fig. 4 A-B + Outer+1)
    fig.text(
        0.5, gh_leg_y + 0.205,
        "Spiral-arm color conventions",
        fontsize=fs(LEG_HDR_PT), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )
    gh_arms = [
        ("Norma", "Norma"),
        ("Scutum-Centaurus", "Scutum–Centaurus"),
        ("Sagittarius-Carina", "Sagittarius–Carina"),
        ("Local", "Local"),
        ("Perseus", "Perseus"),
        ("Outer", "Outer"),
        ("Outer+1 / OSC", "Outer+1"),
    ]
    fig.legend(
        handles=[Line2D([0], [0], color=FIG4_ARM_COLORS[k], lw=lw(3.1), label=lbl) for k, lbl in gh_arms],
        loc="center", bbox_to_anchor=(0.5, gh_leg_y + 0.158),
        ncol=4, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=0.80, handlelength=1.20, handletextpad=0.28,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [gh_leg_y + 0.118, gh_leg_y + 0.118],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 2: Line conventions (signed Galactic longitude notation |ℓ| ≤ 20°)
    fig.legend(
        handles=[
            Line2D([0], [0], color=NAVY, lw=lw(2.6), ls="-", label="Primary published fits (solid)"),
            Line2D([0], [0], color=NAVY, lw=lw(1.8), ls=":", label="Uncertain far side (|ℓ| ≤ 20°)"),
        ],
        loc="center", bbox_to_anchor=(0.5, gh_leg_y + 0.095),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=SLATE, columnspacing=1.8, handlelength=1.9, handletextpad=0.38,
    )

    fig.lines.append(
        Line2D([MARGIN_X + 0.03, 1.0 - MARGIN_X - 0.03], [gh_leg_y + 0.072, gh_leg_y + 0.072],
               transform=fig.transFigure, color="#DCE4EC", lw=lw(0.9))
    )

    # Band 3: Reference symbols
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY,
                   markeredgewidth=lw(1.0), markersize=7.6, label="Sun"),
            Line2D([0], [0], marker="+", color="none", markeredgecolor=NAVY,
                   markeredgewidth=lw(2.0), markersize=8.6, label="Galactic center"),
        ],
        loc="center", bbox_to_anchor=(0.5, gh_leg_y + 0.050),
        ncol=2, frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, columnspacing=2.6, handlelength=1.7, handletextpad=0.40,
    )

    # Band 4: Single coordinate-reference note distinguishing native vs. plotting solar distance
    fig.text(
        0.5, gh_leg_y + 0.018,
        r"Native model: $R_\odot = 8.3$ kpc  ·  Common plotting frame: $R_\odot = 8.122$ kpc",
        fontsize=fs(LEG_ITEM_PT - 0.5), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="center", transform=fig.transFigure,
    )

    OUTPUT_GH_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_GH_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_GH_PNG} ({int(FIG_W * 300)} x {int(FIG_H * 300)} px @ 300 dpi)")


def main() -> None:
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC  # 8.122 kpc
    models = load_all_models()
    assert len(models["R19_fitted"]) == 7, f"Expected 7 R19 segments, got {len(models['R19_fitted'])}"
    assert len(models["D25_fitted"]) == 4, f"Expected 4 D25 segments, got {len(models['D25_fitted'])}"

    gdir = BASE_DIR / "data" / "global_networks"
    if (gdir / "reid_2019_global.csv").is_file() and (gdir / "xu_2023_global.csv").is_file():
        df_r19 = pd.read_csv(gdir / "reid_2019_global.csv")
        df_x23 = pd.read_csv(gdir / "xu_2023_global.csv")
        df_meta = pd.read_csv(gdir / "global_network_segments.csv")
    else:
        df_r19, df_x23, df_meta, _ = build_global_networks(BASE_DIR, target_rsun_kpc=solar_r)

    b7_models = build_all_b7_models(BASE_DIR, max_step_kpc=0.008)

    print(
        f"[VALIDATED] R_sun = {solar_r:.3f} kpc | "
        f"R19_global={df_meta[df_meta['model_id']=='R19'].shape[0]} segs, "
        f"X23_global={df_meta[df_meta['model_id']=='X23'].shape[0]} segs, "
        f"D25_fitted={len(models['D25_fitted'])} segs | "
        f"B7: L06={len(b7_models['L06'])}, S24={len(b7_models['S24'])}, "
        f"HH14_HII={len(b7_models['HH14_HII'])}, HH14_MULTI={len(b7_models['HH14_MULTI'])}"
    )

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    build_fig04_ab(df_r19, df_x23, df_meta, solar_r)
    build_fig04_cd(models, solar_r)
    build_fig04_ef(b7_models, solar_r)
    build_fig04_gh(b7_models, solar_r)


if __name__ == "__main__":
    main()
