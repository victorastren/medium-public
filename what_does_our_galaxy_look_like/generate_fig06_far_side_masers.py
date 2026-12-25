#!/usr/bin/env python3
"""Generate Figure 6: Testing the Perseus–Sagittarius Connection.

Produces:
  images/fig06_a_far_side_maser_geometry.png (2400 x 1950 px @ 300 dpi)

Reads strictly from validated Experiment A7 / B5 outputs (zero modifications to existing
experiments). Reuses the exact palette, card chrome, badge styling, and typography scaling
hierarchy of Figures 3–5 (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80, 300 dpi).
Generates PNG only per workspace output rules.
"""

from __future__ import annotations

import json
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
from milky_way_spiral_structure.far_side_plotting import _los_segment_xy
from milky_way_spiral_structure.models import CANONICAL_ARM_COLORS

OUTPUT_A_PNG = BASE_DIR / "images" / "fig06_a_far_side_maser_geometry.png"

XU_GLOBAL_CSV = BASE_DIR / "data" / "global_networks" / "xu_2023_global.csv"
XU_MODELS_CSV = BASE_DIR / "data" / "models" / "xu_2023_maser.csv"
B5_MASERS_CSV = BASE_DIR / "outputs" / "experiment_b5" / "lin_2026_masers_galactocentric.csv"
B5_COVERAGE_CSV = BASE_DIR / "outputs" / "experiment_b5" / "junction_coverage_comparison.csv"
B5_DIST_CSV = BASE_DIR / "outputs" / "experiment_b5" / "junction_distance_by_source.csv"
B5_PROVENANCE_JSON = BASE_DIR / "outputs" / "experiment_b5" / "provenance.json"

# Unified Figures 3–5 neutral palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_LINE = "#E2E8F0"
SPINE_COLOR = "#343A40"
GOLD = "#F5B700"

# Canonical arm colors from Figure 4
PERSEUS_BLUE = CANONICAL_ARM_COLORS["Perseus"]                   # #1f77b4
SAGITTARIUS_PURPLE = CANONICAL_ARM_COLORS["Sagittarius-Carina"]  # #9467bd

# Figure 6 semantic colors
CRIMSON_DARK = "#BE123C"   # New far-side masers / expanded catalog (219)
CRIMSON_LIGHT = "#F07C95"  # Xu + Lin (2026b) (212)
XU_GRAY = "#94A3B8"        # Baseline Xu (2023) (204) & retained circles
SUPP_GRAY = "#334155"      # Supplementary Table B1 open triangles
ERR_GRAY = "#64748B"       # Uncertainty bars for Table B1 within 3 kpc

# Figure 3–5 exact scaling parity (FIG_W = 8.0 in, LOG_W = 10.0 -> FS = 0.80)
FIG_W = 8.0
FIG_H_A = 1950 / 300        # 6.50 in -> 2400 x 1950 px @ 300 dpi
LOG_W = 10.0
FS = FIG_W / LOG_W          # 0.80
DPI = 300


def fs(pt: float) -> float:
    return pt * FS


def lw(w: float) -> float:
    return w * FS


# Typography matching Figures 3–4 (enhanced for mobile legibility)
TICK_PT = 12.0
AXIS_LABEL_PT = 12.8
INPLOT_LABEL_PT = 12.6
RADIUS_LABEL_PT = 12.0
LEG_HDR_PT = 13.0
LEG_ITEM_PT = 12.4

PANEL_THEMES = {
    "A": (CRIMSON_DARK, "#FDF2F4", "#F2BAC7"),
}


def load_and_validate_data() -> dict:
    """Load and cross-validate all B5/A7 inputs without modifying any source files."""
    prov = json.loads(B5_PROVENANCE_JSON.read_text())
    solar_r = float(prov["harmonized_solar_radius_kpc"])
    assert abs(solar_r - DEFAULT_COMPARISON_SOLAR_RADIUS_KPC) < 1e-6

    jinfo = prov["xu2023_nominal_junction"]
    xj = float(jinfo["x_harmonized_kpc"])
    yj = float(jinfo["y_harmonized_kpc"])
    beta_j = float(jinfo["beta_deg"])

    df_x23_global = pd.read_csv(XU_GLOBAL_CSV)
    df_x23_models = pd.read_csv(XU_MODELS_CSV).set_index("segment_id")
    df_masers = pd.read_csv(B5_MASERS_CSV)
    df_cov = pd.read_csv(B5_COVERAGE_CSV).set_index("sample")
    _ = pd.read_csv(B5_DIST_CSV)

    # Validate nominal junction distance for every source
    df_masers["sep_j_kpc"] = np.hypot(df_masers["x_kpc"] - xj, df_masers["y_kpc"] - yj)

    new_far = df_masers[(df_masers["origin"] == "Lin2026_Table1") & (df_masers["is_far_side"])].copy()
    assert len(new_far) == 7, f"Expected 7 new far-side masers, got {len(new_far)}"
    in_frame_new = new_far[
        (new_far["x_kpc"] >= -2.2) & (new_far["x_kpc"] <= 8.3)
        & (new_far["y_kpc"] >= -9.35) & (new_far["y_kpc"] <= 1.15)
    ]
    assert len(in_frame_new) == 7, f"Expected all 7 new far-side masers in Panel A, got {len(in_frame_new)}"

    # Cross-check exact Panel B cumulative counts
    xu_counts = [int(df_cov.loc["Xu2023_baseline_204", c]) for c in ("r_1.0_kpc", "r_2.0_kpc", "r_3.0_kpc")]
    upd_counts = [int(df_cov.loc["Updated_Xu_plus_Lin", c]) for c in ("r_1.0_kpc", "r_2.0_kpc", "r_3.0_kpc")]
    exp_counts = [int(df_cov.loc["Expanded_plus_TableB1", c]) for c in ("r_1.0_kpc", "r_2.0_kpc", "r_3.0_kpc")]
    assert xu_counts == [0, 0, 1], f"Unexpected Xu2023 counts: {xu_counts}"
    assert upd_counts == [0, 2, 6], f"Unexpected Updated counts: {upd_counts}"
    assert exp_counts == [0, 2, 9], f"Unexpected Expanded counts: {exp_counts}"

    # Verify expanded 219-source counts directly from galactocentric coordinates
    for r_lim, expected in zip((1.0, 2.0, 3.0), exp_counts):
        got = int((df_masers["sep_j_kpc"] <= r_lim).sum())
        assert got == expected, f"Direct count mismatch at {r_lim} kpc: {got} vs {expected}"

    # Compute exact Sagittarius extrapolation from published limit (150°) to nominal junction (beta_j)
    sag = df_x23_models.loc["X23_maser_Sagittarius"]
    beta_max_pub = float(sag["azimuth_max_deg"])
    native_rsun = float(sag["native_solar_radius_kpc"])
    betas_ext = np.linspace(beta_max_pub, beta_j, 80)
    r_ext = float(sag["reference_radius_kpc"]) * np.exp(
        -np.deg2rad(betas_ext - float(sag["reference_azimuth_deg"]))
        * np.tan(np.deg2rad(float(sag["pitch_low_deg"])))
    )
    x_ext = r_ext * np.sin(np.deg2rad(betas_ext))
    y_ext = r_ext * np.cos(np.deg2rad(betas_ext)) + (solar_r - native_rsun)
    assert np.hypot(x_ext[-1] - xj, y_ext[-1] - yj) < 1e-4, "Sagittarius extrapolation missed junction"

    return {
        "solar_r": solar_r,
        "xj": xj,
        "yj": yj,
        "beta_j": beta_j,
        "df_x23_global": df_x23_global,
        "sag_ext_xy": (x_ext, y_ext),
        "df_masers": df_masers,
        "xu_counts": xu_counts,
        "upd_counts": upd_counts,
        "exp_counts": exp_counts,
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
    show_badge: bool = True,
) -> None:
    """Draw Figure 3–5 rounded panel card with physically consistent header geometry."""
    # Convert physical inch offsets to figure fractions so standalone & combined cards look identical
    title_y = y0 + h - (0.23 / fig_h)
    sub_y = y0 + h - (0.50 / fig_h)
    round_outer = 0.11 / fig_h
    round_inner = 0.10 / fig_h

    fig.add_artist(patches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={min(round_outer, 0.022):.4f}",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.15), zorder=0,
    ))
    fig.add_artist(patches.FancyBboxPatch(
        (x0, y0 + h - hbar_h), w, hbar_h,
        boxstyle=f"round,pad=0.0,rounding_size={min(round_inner, 0.020):.4f}",
        transform=fig.transFigure,
        facecolor=header_bg, edgecolor=header_edge, linewidth=lw(1.05), zorder=1,
    ))

    if show_badge and badge:
        r_x = 0.0155
        r_y = r_x * (FIG_W / fig_h)
        cx = x0 + r_x + 0.013

        fig.add_artist(patches.Ellipse(
            (cx, title_y), 2 * r_x, 2 * r_y,
            transform=fig.transFigure, facecolor=badge_color, edgecolor="none", zorder=3,
        ))
        fig.text(
            cx, title_y - 0.0005, badge,
            color="white", fontsize=fs(12.8), fontweight="bold", ha="center", va="center", zorder=4,
        )
        tx = cx + r_x + 0.010
    else:
        tx = x0 + 0.016
    fig.text(
        tx, title_y, title,
        color=NAVY, fontsize=fs(15.0), fontweight="bold", ha="left", va="center", zorder=4,
    )
    fig.text(
        x0 + 0.016, sub_y, subtitle,
        color=SLATE, fontsize=fs(14.4), style="italic", ha="left", va="center", zorder=4,
    )


def draw_panel_a(
    fig: plt.Figure,
    data: dict,
    fig_h: float,
    card_y: float,
    card_h: float,
    title: str,
    show_badge: bool = True,
) -> None:
    """Panel A: Zoomed face-on map of the proposed Perseus–Sagittarius junction + right-side legend."""
    card_x, card_w = 0.020, 0.960
    hbar_h = 0.68 / fig_h  # exact 0.68 in header strip on both combined & standalone canvases
    accent, tint, border = PANEL_THEMES["A"]
    draw_panel_card(
        fig, card_x, card_y, card_w, card_h, hbar_h, fig_h,
        "A", title,
        "Far-side maser measurements and the Xu (2023) spiral-arm model",
        tint, border, accent,
        show_badge=show_badge,
    )

    # Exact 1:1 square map (4.34 in x 4.34 in) identical across combined & standalone versions
    ax_size_in = 4.34
    ax_w = ax_size_in / FIG_W           # 0.5425
    ax_h = ax_size_in / fig_h
    ax_x = 0.084
    # Center map vertically inside the card body below the header strip
    body_bot_in = card_y * fig_h + 0.68
    body_top_in = (card_y + card_h) * fig_h - 0.68 - 0.16
    ax_y_in = body_bot_in + max(0.0, 0.5 * (body_top_in - body_bot_in - ax_size_in))
    ax_y = ax_y_in / fig_h

    ax = fig.add_axes([ax_x, ax_y, ax_w, ax_h])
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-2.2, 8.3)
    ax.set_ylim(-9.35, 1.15)
    ax.set_aspect("equal", adjustable="box")

    for v in (-2, 0, 2, 4, 6, 8):
        ax.axvline(v, color="#F1F5F9", linewidth=lw(0.85), zorder=0.4)
    for v in (-8, -6, -4, -2, 0):
        ax.axhline(v, color="#F1F5F9", linewidth=lw(0.85), zorder=0.4)

    xj, yj = data["xj"], data["yj"]
    solar_r = data["solar_r"]

    # Concentric spatial search radii (1, 2, 3 kpc) centered on proposed junction
    for rad, ls_str, ec, lbl_ang in (
        (1.0, ":", "#94A3B8", -142.0),
        (2.0, "--", "#94A3B8", -98.0),
        (3.0, "--", "#64748B", -98.0),
    ):
        ax.add_patch(patches.Circle(
            (xj, yj), rad, fill=False,
            edgecolor=ec, linewidth=lw(1.10), linestyle=ls_str, alpha=0.84, zorder=1.6,
        ))
        lx = xj + rad * np.cos(np.deg2rad(lbl_ang))
        ly = yj + rad * np.sin(np.deg2rad(lbl_ang))
        ax.text(
            lx, ly, f"{int(rad)} kpc",
            fontsize=fs(RADIUS_LABEL_PT), fontweight="bold", color="#526071",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=2.4,
        )

    # Published Xu (2023) Perseus and Sagittarius fits (solid)
    df_g = data["df_x23_global"]
    for sid, col in (
        ("X23_maser_Perseus", PERSEUS_BLUE),
        ("X23_maser_Sagittarius", SAGITTARIUS_PURPLE),
    ):
        seg = df_g[df_g["segment_id"] == sid].sort_values("point_index")
        ax.plot(
            seg["x_harmonized_kpc"], seg["y_harmonized_kpc"],
            color=col, linestyle="-", linewidth=lw(3.0), alpha=0.96,
            solid_capstyle="round", zorder=3.0,
        )

    # Dashed extrapolation of Sagittarius from published limit (150°) to nominal junction (157.76°)
    x_ext, y_ext = data["sag_ext_xy"]
    ax.plot(
        x_ext, y_ext,
        color=SAGITTARIUS_PURPLE, linestyle=(0, (2.2, 1.6)), linewidth=lw(2.7),
        alpha=0.98, zorder=3.3,
    )

    # Distance uncertainty segments along exact lines of sight
    df_m = data["df_masers"]
    supp_near3 = df_m[(df_m["origin"] == "Lin2026_TableB1") & (df_m["sep_j_kpc"] <= 3.0)]
    for _, row in supp_near3.iterrows():
        d_lo = max(0.1, float(row["dist_kpc"]) - float(row["dist_error_used_kpc"]))
        d_hi = float(row["dist_kpc"]) + float(row["dist_error_used_kpc"])
        xs, ys = _los_segment_xy(float(row["l_deg"]), float(row["b_deg"]), d_lo, d_hi, solar_r=solar_r)
        ax.plot(xs, ys, color=ERR_GRAY, linewidth=lw(1.15), alpha=0.58, solid_capstyle="round", zorder=3.6)

    new_far = df_m[(df_m["origin"] == "Lin2026_Table1") & (df_m["is_far_side"])]
    for _, row in new_far.iterrows():
        d_lo = max(0.1, float(row["dist_kpc"]) - float(row["dist_error_used_kpc"]))
        d_hi = float(row["dist_kpc"]) + float(row["dist_error_used_kpc"])
        xs, ys = _los_segment_xy(float(row["l_deg"]), float(row["b_deg"]), d_lo, d_hi, solar_r=solar_r)
        ax.plot(xs, ys, color=CRIMSON_DARK, linewidth=lw(1.45), alpha=0.62, solid_capstyle="round", zorder=4.0)

    # Maser positions (three distinct categories)
    xu_base = df_m[df_m["origin"] == "Xu2023_baseline"]
    supp = df_m[df_m["origin"] == "Lin2026_TableB1"]

    ax.scatter(
        xu_base["x_kpc"], xu_base["y_kpc"],
        s=34, marker="o", facecolor=XU_GRAY, edgecolor="#FFFFFF",
        linewidths=lw(0.55), alpha=0.92, zorder=5.0,
    )
    ax.scatter(
        supp["x_kpc"], supp["y_kpc"],
        s=48, marker="^", facecolors="none", edgecolors=SUPP_GRAY,
        linewidths=lw(1.25), alpha=0.95, zorder=5.5,
    )
    ax.scatter(
        new_far["x_kpc"], new_far["y_kpc"],
        s=68, marker="o", facecolor=CRIMSON_DARK, edgecolor="#FFFFFF",
        linewidths=lw(0.85), alpha=0.98, zorder=6.5,
    )

    # Galactic center & Nominal proposed junction
    ax.scatter([0.0], [0.0], s=105, marker="+", color=NAVY, linewidths=lw(2.3), zorder=8.0)
    ax.scatter([xj], [yj], s=230, marker="*", facecolor=GOLD, edgecolor=NAVY, linewidths=lw(1.1), zorder=9.0)

    # Essential in-plot annotations only (clean, star-free placement, Fig 3–4 scale)
    ax.text(
        -0.10, -0.45, "Galactic center",
        fontsize=fs(INPLOT_LABEL_PT), fontweight="bold", color=NAVY, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.90),
        zorder=9.5,
    )
    ax.annotate(
        "Proposed junction",
        xy=(xj, yj - 0.16), xytext=(xj - 0.10, -6.58),
        fontsize=fs(INPLOT_LABEL_PT), fontweight="bold", color=NAVY, ha="center", va="top",
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=lw(1.05), shrinkA=2, shrinkB=2),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        zorder=9.5,
    )

    xticks = [-2, 0, 2, 4, 6, 8]
    yticks = [-8, -6, -4, -2, 0]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"−{abs(v)}" if v < 0 else str(v) for v in xticks], fontsize=fs(TICK_PT), color=NAVY)
    ax.set_yticklabels([f"−{abs(v)}" if v < 0 else str(v) for v in yticks], fontsize=fs(TICK_PT), color=NAVY)
    ax.set_xlabel("X (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=4.0)
    ax.set_ylabel("Y (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=3.0)
    ax.tick_params(axis="both", length=3.8 * FS, width=lw(1.0), pad=3.2 * FS)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(lw(1.10))

    # Side legend card positioned in physical inches relative to map height so layout is IDENTICAL on any canvas
    lx0, lw_box = 0.640, 0.326
    ly_bot_in = ax_y_in + 0.02
    lh_in = ax_size_in - 0.04
    ly0, lh_box = ly_bot_in / fig_h, lh_in / fig_h
    ly_top_in = ly_bot_in + lh_in

    fig.add_artist(patches.FancyBboxPatch(
        (lx0, ly0), lw_box, lh_box,
        boxstyle=f"round,pad=0.0,rounding_size={0.10 / fig_h:.4f}",
        transform=fig.transFigure,
        facecolor="#FFFFFF", edgecolor="#DCE4EC", linewidth=lw(1.0), zorder=1.5,
    ))

    tx_l = lx0 + 0.011

    def _sec_hdr(y_in: float, text: str) -> None:
        fig.text(
            tx_l, y_in / fig_h, text,
            fontsize=fs(LEG_HDR_PT - 0.8), fontweight="bold", style="italic", color=MUTED_SLATE,
            ha="left", va="center", transform=fig.transFigure, zorder=4,
        )

    def _sep(y_in: float) -> None:
        yp = y_in / fig_h
        fig.lines.append(Line2D(
            [lx0 + 0.012, lx0 + lw_box - 0.012], [yp, yp],
            transform=fig.transFigure, color="#E2E8F0", lw=lw(0.9), zorder=2,
        ))

    # Section 1: Spiral-arm model
    _sec_hdr(ly_top_in - 0.22, "Xu (2023) model")
    fig.legend(
        handles=[
            Line2D([0], [0], color=PERSEUS_BLUE, lw=lw(3.1), ls="-", label="Perseus (fit)"),
            Line2D([0], [0], color=SAGITTARIUS_PURPLE, lw=lw(3.1), ls="-", label="Sagittarius (fit)"),
            Line2D([0], [0], color=SAGITTARIUS_PURPLE, lw=lw(2.8), ls=(0, (2.2, 1.5)), label="Sagittarius\n(extrapolated)"),
        ],
        loc="upper left", bbox_to_anchor=(lx0 + 0.006, (ly_top_in - 0.39) / fig_h),
        frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=NAVY, handlelength=1.65, handletextpad=0.42, labelspacing=0.58,
    )

    _sep(ly_top_in - 1.45)

    # Section 2: Maser sources & uncertainties
    _sec_hdr(ly_top_in - 1.67, "Expanded maser catalog (219)")
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color=CRIMSON_DARK, lw=lw(1.50),
                   markerfacecolor=CRIMSON_DARK, markeredgecolor="#FFFFFF",
                   markeredgewidth=lw(0.75), markersize=8.8, label="New far-side masers\n(Lin et al., 2026b; 7)"),
            Line2D([0], [0], marker="^", color=ERR_GRAY, lw=lw(1.20),
                   markerfacecolor="none", markeredgecolor=SUPP_GRAY,
                   markeredgewidth=lw(1.30), markersize=8.0, label="Lin (2026b) supp.\ncompilation"),
            Line2D([0], [0], marker="o", color="none",
                   markerfacecolor=XU_GRAY, markeredgecolor="#FFFFFF",
                   markeredgewidth=lw(0.55), markersize=7.4, label="Retained Xu (2023)"),
        ],
        loc="upper left", bbox_to_anchor=(lx0 + 0.006, (ly_top_in - 1.84) / fig_h),
        frameon=False, prop={"size": fs(LEG_ITEM_PT - 0.4), "weight": "bold"},
        labelcolor=NAVY, handlelength=1.65, handletextpad=0.42, labelspacing=0.64,
    )

    _sep(ly_bot_in + 1.22)

    # Section 3: Reference markers
    _sec_hdr(ly_bot_in + 1.00, "Reference markers")
    fig.legend(
        handles=[
            Line2D([0], [0], marker="*", color="none",
                   markerfacecolor=GOLD, markeredgecolor=NAVY,
                   markeredgewidth=lw(0.9), markersize=11.6, label="Proposed junction"),
            Line2D([0], [0], marker="+", color="none",
                   markeredgecolor=NAVY, markeredgewidth=lw(2.2),
                   markersize=9.2, label="Galactic center"),
            Line2D([0], [0], color="#64748B", lw=lw(1.25), ls="--",
                   label="Search radii (1–3 kpc)"),
        ],
        loc="upper left", bbox_to_anchor=(lx0 + 0.006, (ly_bot_in + 0.86) / fig_h),
        frameon=False, prop={"size": fs(LEG_ITEM_PT), "weight": "bold"},
        labelcolor=SLATE, handlelength=1.65, handletextpad=0.42, labelspacing=0.52,
    )


def build_standalone_a(data: dict) -> None:
    """Export standalone Figure 6 (2400 x 1950 px @ 300 dpi, no overarching title or dangling badge)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_A), dpi=DPI, facecolor=BG_WHITE)
    draw_panel_a(fig, data, FIG_H_A, 0.025, 0.950, "Testing the Perseus–Sagittarius Connection", show_badge=False)
    OUTPUT_A_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_A_PNG, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_A_PNG} ({int(round(FIG_W * DPI))} x {int(round(FIG_H_A * DPI))} px @ {DPI} dpi)")


def main() -> None:
    data = load_and_validate_data()
    print(
        f"[VALIDATED] R_sun={data['solar_r']:.3f} kpc | "
        f"Junction=({data['xj']:.3f}, {data['yj']:.3f}) kpc @ beta={data['beta_j']:.2f} deg | "
        f"Counts <=1/2/3 kpc: Xu={data['xu_counts']}, Xu+new={data['upd_counts']}, Expanded={data['exp_counts']}"
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    build_standalone_a(data)


if __name__ == "__main__":
    main()
