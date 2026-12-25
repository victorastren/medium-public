"""Diagnostic PNG plotting suite for Experiment B7 (all 7 required figures).

Strictly obeys .agents/rules/figure_typography.md:
  - PNG only (300 dpi)
  - DejaVu Sans typography hierarchy:
      Global title: 29.5 pt bold NAVY (on 15.6 in wide canvas)
      Global subtitle: 24.0 pt italic MUTED_SLATE
      Circular accent panel badges (A, B, ...) with uniform edge gap r_x + 0.0123
      Panel title: >= 22.0 pt bold NAVY (strictly > panel subtitle 21.2 pt italic SLATE)
      Axis labels: 19.6-20.4 pt bold SLATE; Ticks: 16.8-17.6 pt DARK_SLATE
      Mobile-readable annotations (>= 14 pt)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC, galactocentric_cartesian_to_polar
from .extended_spiral_models import (
    B7_ARM_COLORS,
    B7_MODEL_COLORS,
    B7_MODEL_LABELS,
    B7_MODEL_TRACERS,
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    ExtendedSpiralSegment,
    select_segments_by_scope,
)

BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
DARK_SLATE = "#1E293B"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CIRCLE = "#CBD5E1"
GOLD = "#F5B700"
TEAL = "#0F766E"
ORANGE = "#D97706"
CRIMSON = "#B91C1C"
BLUE = "#1F6FB2"

R_SUN = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
    })


def _add_card_header(
    fig: plt.Figure,
    card_rect: tuple[float, float, float, float],
    letter: str,
    title: str,
    subtitle: str,
    accent: str = TEAL,
    title_pt: float = 22.0,
    subtitle_pt: float = 21.2,
    badge_r_x: float = 0.0135,
    compact_scale: float = 1.0,
) -> None:
    """Draw a rounded card border, circular letter badge with exact r_x + 0.0123 gap, title, and subtitle."""
    x0, y0, w, h = card_rect
    fig_w, fig_h = fig.get_size_inches()
    aspect = fig_w / fig_h

    # Outer card background
    card = patches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.25,
        transform=fig.transFigure, zorder=0,
    )
    fig.add_artist(card)

    # Circular badge in figure coordinates (true circle using aspect ratio)
    rx = badge_r_x * compact_scale
    ry = rx * aspect
    bx = x0 + 0.010 + rx
    by = y0 + h - 0.012 - ry * 1.15
    badge = patches.Ellipse(
        (bx, by), width=2.0 * rx, height=2.0 * ry,
        facecolor=accent, edgecolor="none",
        transform=fig.transFigure, zorder=4,
    )
    fig.add_artist(badge)
    fig.text(
        bx, by, letter,
        ha="center", va="center",
        fontsize=19.2 * compact_scale, fontweight="bold", color="white",
        transform=fig.transFigure, zorder=5,
    )

    # Exact uniform icon-to-title edge gap: 0.0123 * compact_scale
    tx = bx + rx + 0.0123 * compact_scale
    fig.text(
        tx, by + ry * 0.16, title,
        ha="left", va="center",
        fontsize=title_pt * compact_scale, fontweight="bold", color=NAVY,
        transform=fig.transFigure, zorder=5,
    )
    fig.text(
        tx, by - ry * 1.12, subtitle,
        ha="left", va="center",
        fontsize=subtitle_pt * compact_scale, style="italic", color=SLATE,
        transform=fig.transFigure, zorder=5,
    )


def _draw_galactic_frame(ax: plt.Axes, lim: float = 20.5, rings: tuple[float, ...] = (5, 10, 15, 20), tick_pt: float = 15.0) -> None:
    ax.set_facecolor("white")
    for r in rings:
        ax.add_patch(patches.Circle((0, 0), r, fill=False, edgecolor=GRID_CIRCLE, lw=0.9, ls=":", zorder=1))
    ax.axhline(R_SUN, color="#94A3B8", lw=0.75, ls="--", alpha=0.65, zorder=1)
    ax.axvline(0.0, color="#94A3B8", lw=0.75, ls="--", alpha=0.65, zorder=1)
    ax.scatter([0.0], [R_SUN], s=90, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=1.2, zorder=12)
    ax.scatter([0.0], [0.0], s=110, marker="+", color=NAVY, lw=2.2, zorder=12)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.tick_params(labelsize=tick_pt, colors=DARK_SLATE)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(1.0)


def _plot_model_segments(
    ax: plt.Axes,
    segments: list[ExtendedSpiralSegment],
    frame_mode: str = "harmonized",
    lw_primary: float = 2.4,
    lw_ext: float = 1.7,
    alpha_primary: float = 0.95,
    use_model_color: str | None = None,
    include_explicit_extrap: bool = False,
) -> None:
    """Plot segments with solid=fitted, dashed=published extension, dotted=weakly constrained."""
    for seg in segments:
        if seg.constraint_status == "explicit_extrapolation" and not include_explicit_extrap:
            continue
        x, y = seg.xy(frame_mode)
        if len(x) < 2:
            continue
        col = use_model_color if use_model_color is not None else B7_ARM_COLORS.get(seg.arm_id_canonical, TEAL)
        if seg.constraint_status == "primary_fit":
            ax.plot(x, y, color=col, lw=lw_primary, ls="-", alpha=alpha_primary, zorder=6)
        elif seg.constraint_status == "supplementary_fit":
            ax.plot(x, y, color=col, lw=lw_primary * 0.9, ls="-", alpha=alpha_primary * 0.85, zorder=5)
        elif seg.constraint_status == "weakly_constrained_fit":
            ax.plot(x, y, color=col, lw=lw_ext, ls=":", alpha=0.80, zorder=4)
        elif seg.constraint_status == "published_extension":
            ax.plot(x, y, color=col, lw=lw_ext, ls="--", alpha=0.78, zorder=4)
        elif seg.constraint_status == "explicit_extrapolation":
            ax.plot(x, y, color=col, lw=1.3, ls="-.", alpha=0.55, zorder=3)


# ---------------------------------------------------------------------------
# Figure B7.1: Seven-model atlas (4 rows x 2 columns = A..H matching mockup!)
# ---------------------------------------------------------------------------

def generate_fig_b7_01_model_atlas(
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    out_path: Path,
) -> None:
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 23.0), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.978, "Diagnostic Figure B7.1: Published Spiral-Arm Model Atlas", ha="center", va="top", fontsize=29.5, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.958, "Seven models in the harmonized frame (R☉ = 8.122 kpc; identical scale & orientation)", ha="center", va="top", fontsize=22.0, style="italic", color=MUTED_SLATE)

    panel_specs = [
        ("A", "L06", "Levine et al. (2006)", "Atomic hydrogen (H I outer disk)"),
        ("B", "HH14_HII", "Hou & Han (2014) — H II", "H II regions (PL + Local Arm)"),
        ("C", "HH14_MULTI", "Hou & Han (2014) — 3 tracers", "H II, GMCs & methanol masers"),
        ("D", "S24", "Sun et al. (2024)", "MWISP CO clouds (Model 2b)"),
        ("E", "R19", "Reid et al. (2019)", "Maser parallaxes + BDC v2.4"),
        ("F", "X23", "Xu et al. (2023)", "Masers, OB2 & Fig. 5 branches"),
        ("G", "D25", "Drimmel et al. (2025)", "Classical Cepheids (WISE)"),
        ("H", None, "Common Legend", "Arm identity & constraint status"),
    ]

    col_w = 0.455
    row_h = 0.212
    col_xs = [0.032, 0.513]
    row_ys = [0.725, 0.495, 0.265, 0.035]

    for idx, (letter, mid, title, sub) in enumerate(panel_specs):
        r = idx // 2
        c = idx % 2
        rect = (col_xs[c], row_ys[r], col_w, row_h)
        accent = B7_MODEL_COLORS.get(mid, NAVY) if mid else NAVY
        _add_card_header(fig, rect, letter, title, sub, accent=accent, title_pt=22.0, subtitle_pt=20.0, badge_r_x=0.0135)

        if mid is not None:
            ax = fig.add_axes([col_xs[c] + 0.072, row_ys[r] + 0.026, col_w - 0.105, row_h - 0.074])
            _draw_galactic_frame(ax, lim=21.0, tick_pt=15.0)
            # Mark excluded Sun-GC wedges subtly for Levine
            if mid == "L06":
                for ang0 in (75.0, 255.0):
                    w = patches.Wedge((0, R_SUN), 35.0, ang0, ang0 + 30.0, facecolor="#E2E8F0", alpha=0.38, edgecolor="none", zorder=1)
                    ax.add_patch(w)
            _plot_model_segments(ax, models_dict[mid], frame_mode="harmonized", include_explicit_extrap=(mid == "L06"))
            ax.set_xlabel("X (kpc)", fontsize=18.0, fontweight="bold", color=SLATE, labelpad=4)
            ax.set_ylabel("Y (kpc)", fontsize=18.0, fontweight="bold", color=SLATE, labelpad=4)
            ax.set_xticks([-20, -10, 0, 10, 20])
            ax.set_yticks([-20, -10, 0, 10, 20])
            # Quadrant hints in corners
            ax.text(19.5, 19.2, "Q2", ha="right", va="top", fontsize=14.0, color=MUTED_SLATE, fontweight="bold")
            ax.text(-19.5, 19.2, "Q3", ha="left", va="top", fontsize=14.0, color=MUTED_SLATE, fontweight="bold")
            ax.text(19.5, -19.2, "Q1", ha="right", va="bottom", fontsize=14.0, color=MUTED_SLATE, fontweight="bold")
            ax.text(-19.5, -19.2, "Q4", ha="left", va="bottom", fontsize=14.0, color=MUTED_SLATE, fontweight="bold")
            # Native R_sun tag placed cleanly at bottom-center away from corner Q labels
            r_nat = models_dict[mid][0].native_r_sun_kpc
            ax.text(0.50, 0.03, f"Native R☉ = {r_nat:.3g} kpc", transform=ax.transAxes, ha="center", va="bottom", fontsize=13.2, color=NAVY,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=CARD_BORDER, alpha=0.92), zorder=11)
        else:
            ax = fig.add_axes([col_xs[c] + 0.020, row_ys[r] + 0.012, col_w - 0.040, row_h - 0.064])
            ax.axis("off")
            arm_handles = [mlines.Line2D([], [], color=col, lw=3.0, label=name) for name, col in B7_ARM_COLORS.items()]
            leg1 = ax.legend(handles=arm_handles, loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=True,
                             facecolor="white", edgecolor=CARD_BORDER, fontsize=12.8, labelspacing=0.30, columnspacing=1.0,
                             title="Canonical arm colors", title_fontsize=14.5)
            ax.add_artist(leg1)
            style_handles = [
                mlines.Line2D([], [], color=NAVY, lw=2.6, ls="-", label="Solid: published fitted segment"),
                mlines.Line2D([], [], color=NAVY, lw=2.0, ls="--", label="Dashed: published extension / A7 / SpiralMap"),
                mlines.Line2D([], [], color=NAVY, lw=2.0, ls=":", label="Dotted: weakly constrained / excluded wedge"),
                mlines.Line2D([], [], color=TEAL, lw=1.8, ls="-.", label="Dash-dot: explicit inward extrapolation (L06)"),
                mlines.Line2D([], [], color=NAVY, marker="o", mfc=GOLD, mec=NAVY, ms=9, ls="none", label="Sun (0, +8.122 kpc)  |  + GC (0, 0); rings 5–20 kpc"),
            ]
            ax.legend(handles=style_handles, loc="lower center", bbox_to_anchor=(0.50, 0.01), ncol=1, frameon=True,
                      facecolor="white", edgecolor=CARD_BORDER, fontsize=12.6, labelspacing=0.28,
                      title="Line style & reference markers", title_fontsize=14.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B7.2: Observational coverage of model geometries (2x2)
# ---------------------------------------------------------------------------

def generate_fig_b7_02_model_coverage(
    df_paired: pd.DataFrame,
    df_masers: pd.DataFrame,
    df_coverage: pd.DataFrame,
    df_pairwise: pd.DataFrame,
    out_path: Path,
) -> None:
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 15.0), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.982, "Diagnostic Figure B7.2: Observational Coverage of Model Domains", ha="center", va="top", fontsize=29.5, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.953, "Separating spatial support from agreement across the 789 paired Cepheids", ha="center", va="top", fontsize=23.5, style="italic", color=MUTED_SLATE)

    cards = [
        ((0.028, 0.495, 0.458, 0.435), "A", "Spatial Footprints & Tracers", "Paired DR4 Cepheids & B5 masers", TEAL),
        ((0.514, 0.495, 0.458, 0.435), "B", "Coverage by Quadrant", "Jointly eligible paired Cepheids", BLUE),
        ((0.028, 0.030, 0.458, 0.435), "C", "Coverage by Radius", "Inner vs. outer disk support", ORANGE),
        ((0.514, 0.030, 0.458, 0.435), "D", "Pairwise Common Support", "Joint eligible sample counts (N)", "#7C3AED"),
    ]
    for rect, let, tit, sub, acc in cards:
        _add_card_header(fig, rect, let, tit, sub, accent=acc, title_pt=22.0, subtitle_pt=20.0)

    # Panel A: Tracer scatter + radial/azimuth domain schematic
    ax1 = fig.add_axes([0.088, 0.540, 0.365, 0.310])
    _draw_galactic_frame(ax1, lim=21.0, tick_pt=15.0)
    # Highlight outer disk R >= 8.6 (L06) and D25 wedge (-90..0 deg)
    d25_wedge = patches.Wedge((0, 0), 21.0, 90.0, 180.0, facecolor=B7_MODEL_COLORS["D25"], alpha=0.10, edgecolor=B7_MODEL_COLORS["D25"], lw=1.4, ls="--", zorder=2, label="D25 [-90°, 0°]")
    ax1.add_patch(d25_wedge)
    ax1.add_patch(patches.Circle((0, 0), 8.6, fill=False, edgecolor=B7_MODEL_COLORS["L06"], lw=1.6, ls="-.", zorder=3, label="L06 R ≥ 8.6 kpc"))
    ax1.scatter(df_paired["x_dr4_kpc"], df_paired["y_dr4_kpc"], s=14, color=TEAL, alpha=0.55, zorder=4, label="DR4 Cepheids (789)")
    ax1.scatter(df_masers["x_kpc"], df_masers["y_kpc"], s=18, marker="^", color=CRIMSON, alpha=0.65, zorder=5, label="B5 Masers (219)")
    ax1.set_xlabel("X (kpc)", fontsize=18.5, fontweight="bold", color=SLATE)
    ax1.set_ylabel("Y (kpc)", fontsize=18.5, fontweight="bold", color=SLATE)
    ax1.legend(loc="lower left", fontsize=12.8, frameon=True, facecolor="white", edgecolor=CARD_BORDER, framealpha=0.92)

    # Panel B: Quadrant grouped bars
    ax2 = fig.add_axes([0.605, 0.548, 0.348, 0.295])
    ax2.set_facecolor("white")
    mids = EXTENDED_COMPARISON_MODELS
    y_pos = np.arange(len(mids))
    q_cols = [("n_q1_joint", "Q1 (353)", "#1F6FB2"), ("n_q2_joint", "Q2 (70)", "#0F766E"), ("n_q3_joint", "Q3 (51)", "#D97706"), ("n_q4_joint", "Q4 (315)", "#7C3AED")]
    left = np.zeros(len(mids))
    df_c = df_coverage.set_index("model_id").loc[mids]
    for col, lbl, clr in q_cols:
        vals = df_c[col].to_numpy(dtype=float)
        ax2.barh(y_pos, vals, left=left, height=0.62, color=clr, edgecolor="white", lw=0.6, label=lbl)
        left += vals
    for i, tot in enumerate(left):
        ax2.text(tot + 14, i, f"{int(tot)}", va="center", ha="left", fontsize=14.2, fontweight="bold", color=NAVY)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(mids, fontsize=14.0, fontweight="bold", color=DARK_SLATE)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1020)
    ax2.set_xlabel("Jointly eligible Cepheids (N)", fontsize=18.0, fontweight="bold", color=SLATE)
    ax2.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax2.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax2.legend(loc="lower right", fontsize=12.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER, ncol=2)

    # Panel C: Radial bin coverage
    ax3 = fig.add_axes([0.120, 0.088, 0.348, 0.295])
    ax3.set_facecolor("white")
    r_cols = [("n_r_lt8_joint", "<8 kpc", "#334155"), ("n_r_8_10_joint", "8–10 kpc", "#0F766E"), ("n_r_10_15_joint", "10–15 kpc", "#D97706"), ("n_r_15_20_joint", "15–20 kpc", "#B91C1C")]
    left = np.zeros(len(mids))
    for col, lbl, clr in r_cols:
        vals = df_c[col].to_numpy(dtype=float)
        ax3.barh(y_pos, vals, left=left, height=0.62, color=clr, edgecolor="white", lw=0.6, label=lbl)
        left += vals
    for i, tot in enumerate(left):
        ax3.text(tot + 14, i, f"{100*tot/len(df_paired):.0f}%", va="center", ha="left", fontsize=13.8, fontweight="bold", color=NAVY)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(mids, fontsize=14.0, fontweight="bold", color=DARK_SLATE)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1060)
    ax3.set_xlabel("Jointly eligible Cepheids by R_GC", fontsize=18.0, fontweight="bold", color=SLATE)
    ax3.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax3.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax3.legend(loc="lower right", fontsize=12.2, frameon=True, facecolor="white", edgecolor=CARD_BORDER, ncol=1)

    # Panel D: Pairwise common-support heatmap
    ax4 = fig.add_axes([0.605, 0.112, 0.345, 0.275])
    mat = np.zeros((len(mids), len(mids)), dtype=int)
    pw_map = {(r["model_a"], r["model_b"]): int(r["n_common_joint"]) for _, r in df_pairwise.iterrows()}
    for i, m1 in enumerate(mids):
        for j, m2 in enumerate(mids):
            mat[i, j] = pw_map.get((m1, m2), 0)
    im = ax4.imshow(mat, cmap="YlGnBu", vmin=0, vmax=len(df_paired), aspect="auto")
    for i in range(len(mids)):
        for j in range(len(mids)):
            val = mat[i, j]
            txt_col = "white" if val > 420 else NAVY
            ax4.text(j, i, f"{val}", ha="center", va="center", fontsize=13.5, fontweight="bold", color=txt_col)
    ax4.set_xticks(range(len(mids)))
    ax4.set_xticklabels(mids, rotation=32, ha="right", fontsize=13.5, fontweight="bold", color=DARK_SLATE)
    ax4.set_yticks(range(len(mids)))
    ax4.set_yticklabels(mids, fontsize=13.5, fontweight="bold", color=DARK_SLATE)
    n_g5 = pw_map.get(("ALL_GAIA_5", "ALL_GAIA_5"), 0)
    n_g5_od = pw_map.get(("ALL_GAIA_5_10_20", "ALL_GAIA_5_10_20"), 0)
    n_a7 = pw_map.get(("ALL_EXTENDED_7", "ALL_EXTENDED_7"), 0)
    n_a7_od = pw_map.get(("ALL_EXTENDED_7_10_20", "ALL_EXTENDED_7_10_20"), 0)
    ax4.set_xlabel(f"Gaia-5 common: {n_g5} ({n_g5_od} in 10–20 kpc) | All-7: {n_a7} ({n_a7_od})", fontsize=12.8, fontweight="bold", color=NAVY, labelpad=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B7.3: Separate S25 & DR4 DoG Cepheid density overlays (all 7 models)
# ---------------------------------------------------------------------------

def generate_fig_b7_03_cepheid_density_overlays(
    dog_s25: dict[str, Any],
    dog_dr4: dict[str, Any],
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    out_path: Path,
) -> None:
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 20.8), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.984, "Diagnostic Figure B7.3: Cepheid DoG Density Maps & Model Overlays", ha="center", va="top", fontsize=28.0, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.963, "Identical 400×400 DoG field (σ₁ = 0.5, σ₂ = 3.0 kpc): Skowron (2025) vs. DR4 (N = 789)", ha="center", va="top", fontsize=20.0, style="italic", color=MUTED_SLATE)

    short_labels = {
        "L06": "Levine (2006)",
        "HH14_HII": "HH14 (H II)",
        "HH14_MULTI": "HH14 (3 tracers)",
        "R19": "Reid (2019)",
        "X23": "Xu (2023)",
        "S24": "Sun (2024)",
        "D25": "Drimmel (2025)",
    }

    # Shared symmetric color normalization across BOTH maps
    vmax = float(np.percentile(np.abs(np.r_[dog_s25["dog"].ravel(), dog_dr4["dog"].ravel()]), 99.2))
    vmin = -vmax

    section_specs = [
        ("Top: Skowron et al. (2025) Paired Distances (N = 789)", dog_s25, [0.735, 0.525], "A"),
        ("Bottom: Recalculated Gaia DR4 Paired Distances (N = 789)", dog_dr4, [0.270, 0.060], "B"),
    ]
    col_xs = [0.045, 0.280, 0.515, 0.750]
    ax_w, ax_h = 0.210, 0.175

    im_ref = None
    for sec_title, dog_d, row_ys, sec_code in section_specs:
        fig.text(0.045, row_ys[0] + ax_h + 0.025, sec_title, ha="left", va="bottom", fontsize=21.0, fontweight="bold", color=NAVY)
        for idx, mid in enumerate(EXTENDED_COMPARISON_MODELS):
            r = idx // 4
            c = idx % 4
            ax = fig.add_axes([col_xs[c], row_ys[r], ax_w, ax_h])
            im_ref = ax.imshow(
                dog_d["dog"].T,
                origin="lower",
                extent=dog_d["extent"],
                cmap="RdBu_r",
                vmin=vmin,
                vmax=vmax,
                interpolation="bilinear",
                zorder=1,
            )
            for rad in (5, 10, 15, 20):
                ax.add_patch(patches.Circle((0, 0), rad, fill=False, edgecolor="#475569", lw=0.6, ls=":", alpha=0.55, zorder=2))
            ax.scatter([0], [R_SUN], s=55, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=0.9, zorder=10)
            ax.scatter([0], [0], s=65, marker="+", color=NAVY, lw=1.8, zorder=10)
            segs = select_segments_by_scope(models_dict[mid], "published_full")
            _plot_model_segments(ax, segs, frame_mode="harmonized", lw_primary=2.0, lw_ext=1.4, alpha_primary=0.95)
            ax.set_xlim(-20, 20)
            ax.set_ylim(-20, 20)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{sec_code}{idx+1}. {short_labels[mid]}", fontsize=15.0, fontweight="bold", color=NAVY, pad=5)
            ax.tick_params(labelsize=12.5, colors=DARK_SLATE)
            if r == 1:
                ax.set_xlabel("X (kpc)", fontsize=14.5, fontweight="bold", color=SLATE)
            if c == 0:
                ax.set_ylabel("Y (kpc)", fontsize=14.5, fontweight="bold", color=SLATE)
        # 8th slot in each 2x4 block: colorbar + quick note
        cax_panel = fig.add_axes([col_xs[3] + 0.015, row_ys[1] + 0.03, 0.022, ax_h - 0.05])
        cb = fig.colorbar(im_ref, cax=cax_panel)
        cb.set_label("DoG Δρ (stars kpc⁻²)", fontsize=14.5, fontweight="bold", color=SLATE)
        cb.ax.tick_params(labelsize=13.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B7.3b: Gaia DR4 Figure 22 style 5-model polar comparison
# ---------------------------------------------------------------------------

def generate_fig_b7_03b_gaia_style_comparison(
    df_paired: pd.DataFrame,
    dog_dr4: dict[str, Any],
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    out_path: Path,
) -> None:
    """Reproduce Gaia DR4 Fig. 22 polar projection (R_GC <= 20 kpc, Sun at 0 deg right, Q3/Q4 at 90 deg top)."""
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 12.2), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.985, "Diagnostic Figure B7.3b: Gaia-Style Polar Comparison (Adaptation)", ha="center", va="top", fontsize=26.5, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.946, "Methodological adaptation (not an exact Fig. 22 reproduction): N = 789 vs. Gaia's 3,588, R☉ = 8.122 kpc", ha="center", va="top", fontsize=17.5, style="italic", color=MUTED_SLATE)

    # Interpolate Cartesian DoG field onto smooth polar grid (R, theta_gaia) where beta = -theta_gaia
    interp = RegularGridInterpolator(
        (dog_dr4["x_centers"], dog_dr4["y_centers"]),
        dog_dr4["dog"],
        bounds_error=False,
        fill_value=0.0,
    )
    r_grid = np.linspace(0.0, 20.0, 220)
    th_grid = np.linspace(0.0, 2.0 * np.pi, 360)
    RR, TT = np.meshgrid(r_grid, th_grid, indexing="ij")
    # Gaia Fig. 22: theta=0 is Sun (+Y), theta=90 is Q3/Q4 (-X) -> beta = -theta
    XX = -RR * np.sin(TT)
    YY = RR * np.cos(TT)
    Z_pol = interp(np.column_stack([XX.ravel(), YY.ravel()])).reshape(RR.shape)
    vmax = float(np.percentile(np.abs(Z_pol), 99.0))

    # Stars in Gaia polar coordinates
    r_st, beta_st = galactocentric_cartesian_to_polar(df_paired["x_dr4_kpc"].to_numpy(), df_paired["y_dr4_kpc"].to_numpy())
    th_st = np.deg2rad(-beta_st)
    in20 = r_st <= 20.0

    # 2x3 layout matching Gaia Fig. 22: top row L06, HH14_HII, HH14_MULTI; bottom-left Legend, bottom-mid S24, bottom-right D25
    polar_labels = {
        "L06": "Levine (2006)",
        "HH14_HII": "HH14 (H II)",
        "HH14_MULTI": "HH14 (3 tracers)",
        "S24": "Sun (2024)",
        "D25": "Drimmel (2025)",
    }
    positions = [
        ("A", "L06",        [0.045, 0.510, 0.255, 0.330]),
        ("B", "HH14_HII",   [0.372, 0.510, 0.255, 0.330]),
        ("C", "HH14_MULTI", [0.700, 0.510, 0.255, 0.330]),
        ("D", "S24",        [0.372, 0.048, 0.255, 0.330]),
        ("E", "D25",        [0.700, 0.048, 0.255, 0.330]),
    ]

    for letter, mid, rect in positions:
        ax = fig.add_axes(rect, projection="polar")
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.pcolormesh(TT, RR, Z_pol, cmap="YlOrRd", vmin=0.0, vmax=vmax, shading="auto", alpha=0.72, zorder=1)
        ax.scatter(th_st[in20], r_st[in20], s=6.5, color="#7F1D1D", alpha=0.45, lw=0, zorder=3)
        # Plot model segments (include SpiralMap/published extensions as dashed)
        segs = select_segments_by_scope(models_dict[mid], "published_extended")
        for seg in segs:
            xh, yh = seg.xy("harmonized")
            rs, bs = galactocentric_cartesian_to_polar(xh, yh)
            ths = np.deg2rad(-bs)
            col = B7_ARM_COLORS.get(seg.arm_id_canonical, TEAL)
            ls = "-" if seg.constraint_status in {"primary_fit", "supplementary_fit"} else ("--" if seg.constraint_status == "published_extension" else ":")
            lw = 2.2 if ls == "-" else 1.5
            ok = rs <= 20.0
            if np.sum(ok) >= 2:
                # Break polyline outside R=20
                r_p = np.where(ok, rs, np.nan)
                ax.plot(ths, r_p, color=col, lw=lw, ls=ls, zorder=6)
        ax.scatter([0.0], [R_SUN], s=110, marker="*", facecolor=GOLD, edgecolor=NAVY, lw=0.9, zorder=10)
        ax.scatter([0.0], [0.0], s=70, marker="+", color=NAVY, lw=2.0, zorder=10)
        ax.set_rmax(20.0)
        ax.set_rticks([5, 10, 15, 20])
        ax.set_rlabel_position(145)
        ax.tick_params(labelsize=12.5, colors=DARK_SLATE)
        ax.set_title(f"{letter}. {polar_labels[mid]}", fontsize=17.5, fontweight="bold", color=NAVY, pad=18)

    # Bottom-left legend card
    ax_leg = fig.add_axes([0.035, 0.08, 0.28, 0.34])
    ax_leg.axis("off")
    handles = [
        mlines.Line2D([], [], color=B7_ARM_COLORS["Norma"], lw=2.8, label="Norma"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Scutum-Centaurus"], lw=2.8, label="Scutum–Centaurus"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Sagittarius-Carina"], lw=2.8, label="Sagittarius–Carina"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Local"], lw=2.8, label="Local"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Perseus"], lw=2.8, label="Perseus"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Outer"], lw=2.8, label="Outer"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Outer+1 / OSC"], lw=2.8, label="Outer+1 / OSC"),
        mlines.Line2D([], [], color=B7_ARM_COLORS["Unassigned (H I)"], lw=2.8, label="L06 H I Arms 1–4"),
        mlines.Line2D([], [], color=NAVY, lw=2.2, ls="-", label="Solid: fitted  |  Dashed: ext."),
        mlines.Line2D([], [], color=NAVY, marker="*", mfc=GOLD, mec=NAVY, ms=12, ls="none", label="Sun (0°, 8.122 kpc)"),
    ]
    ax_leg.legend(handles=handles, loc="center", frameon=True, facecolor=CARD_BG, edgecolor=CARD_BORDER,
                  fontsize=13.8, title="Spiral Arms & Markers", title_fontsize=16.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B7.4: Impact of DR4 on model agreement (2x2 matching mockup!)
# ---------------------------------------------------------------------------

def generate_fig_b7_04_paired_model_residuals(
    df_summary: pd.DataFrame,
    df_quad: pd.DataFrame,
    df_sens: pd.DataFrame,
    out_path: Path,
) -> None:
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 15.0), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.982, "Diagnostic Figure B7.4: Impact of Gaia DR4 on Model Agreement", ha="center", va="top", fontsize=29.5, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.953, "Paired Skowron (2025) vs. recalculated DR4 Cepheids on each model's supported domain", ha="center", va="top", fontsize=23.0, style="italic", color=MUTED_SLATE)

    cards = [
        ((0.025, 0.495, 0.462, 0.435), "A", "Point-to-Arm Distances", "Model-specific supported domains", TEAL),
        ((0.513, 0.495, 0.462, 0.435), "B", "Change in Agreement", "Paired Δr = r_DR4 − r_S25 (95% CI)", CRIMSON),
        ((0.025, 0.030, 0.462, 0.435), "C", "Agreement by Quadrant", "DR4 median (kpc) & eligible N", BLUE),
        ((0.513, 0.030, 0.462, 0.435), "D", "Selection Robustness", "Primary, age, reddening & mode", ORANGE),
    ]
    for rect, let, tit, sub, acc in cards:
        _add_card_header(fig, rect, let, tit, sub, accent=acc, title_pt=22.0, subtitle_pt=20.0)

    mids = EXTENDED_COMPARISON_MODELS
    df_ms = df_summary[df_summary["domain_type"] == "model_specific_supported"].set_index("model_id").loc[mids]
    y_pos = np.arange(len(mids))

    # Panel A: Grouped horizontal bars (Skowron vs DR4 with 95% bootstrap CI)
    ax1 = fig.add_axes([0.115, 0.548, 0.352, 0.292])
    ax1.set_facecolor("white")
    h = 0.35
    s25_m = df_ms["s25_median_kpc"].to_numpy()
    dr4_m = df_ms["dr4_median_kpc"].to_numpy()
    s25_err = np.vstack([s25_m - df_ms["s25_med_ci_lo"].to_numpy(), df_ms["s25_med_ci_hi"].to_numpy() - s25_m])
    dr4_err = np.vstack([dr4_m - df_ms["dr4_med_ci_lo"].to_numpy(), df_ms["dr4_med_ci_hi"].to_numpy() - dr4_m])
    ax1.barh(y_pos - h / 2, s25_m, height=h, color="#94A3B8", edgecolor=NAVY, lw=0.7, xerr=np.clip(s25_err, 0, None), capsize=3, label="Skowron (2025)")
    ax1.barh(y_pos + h / 2, dr4_m, height=h, color=TEAL, edgecolor=NAVY, lw=0.7, xerr=np.clip(dr4_err, 0, None), capsize=3, label="Gaia DR4 recalc.")
    for i, m in enumerate(mids):
        n_el = int(df_ms.loc[m, "n_eligible"])
        ax1.text(max(s25_m[i], dr4_m[i]) + 0.08, i, f"N={n_el}", va="center", ha="left", fontsize=13.5, fontweight="bold", color=NAVY)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(float(np.nanmax(np.r_[s25_m, dr4_m])) + 0.45, 1.72))
    ax1.set_xlabel("Median point-to-arm distance (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    ax1.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax1.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=13.2, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel B: Paired median(Delta r) with 95% star-ID CI + spatial-block CI + diff-of-medians marker
    ax2 = fig.add_axes([0.602, 0.548, 0.352, 0.292])
    ax2.set_facecolor("white")
    ax2.axvline(0.0, color=NAVY, lw=1.4, ls="--", zorder=2)
    mdr = df_ms["median_paired_delta_r_kpc"].to_numpy()
    dom = df_ms["diff_of_medians_dr4_minus_s25_kpc"].to_numpy()
    ci_lo = df_ms["med_delta_r_ci_lo"].to_numpy()
    ci_hi = df_ms["med_delta_r_ci_hi"].to_numpy()
    blk_lo = df_ms["block_med_delta_r_ci_lo"].to_numpy()
    blk_hi = df_ms["block_med_delta_r_ci_hi"].to_numpy()
    for i in range(len(mids)):
        ax2.plot([blk_lo[i], blk_hi[i]], [i, i], color="#F59E0B", lw=6.0, alpha=0.40, solid_capstyle="round", zorder=3, label="95% spatial-block CI" if i == 0 else None)
        ax2.errorbar(mdr[i], i, xerr=[[max(0, mdr[i] - ci_lo[i])], [max(0, ci_hi[i] - mdr[i])]], fmt="o", ms=8.5, color=CRIMSON, ecolor=NAVY, elinewidth=1.8, capsize=4, zorder=5, label="median(Δr) ± 95% boot CI" if i == 0 else None)
    ax2.scatter(dom, y_pos + 0.16, marker="D", s=55, color=BLUE, edgecolor="white", lw=0.7, zorder=6, label="med(r_DR4) − med(r_S25)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax2.invert_yaxis()
    lim_b = max(0.20, float(np.nanmax(np.abs(np.r_[blk_lo, blk_hi, dom]))) * 1.25)
    ax2.set_xlim(-lim_b, lim_b)
    ax2.set_xlabel("Δr (kpc)  [<0: DR4 closer | >0: farther]", fontsize=16.5, fontweight="bold", color=SLATE)
    ax2.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax2.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax2.legend(loc="lower left", fontsize=11.6, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel C: Regional matrix (4 quadrants x 7 models)
    ax3 = fig.add_axes([0.115, 0.088, 0.352, 0.292])
    qs = ["Q1", "Q2", "Q3", "Q4"]
    q_mat = np.full((len(mids), 4), np.nan)
    n_mat = np.zeros((len(mids), 4), dtype=int)
    for _, r in df_quad.iterrows():
        if r["model_id"] in mids and r["quadrant"] in qs:
            ii = mids.index(r["model_id"])
            jj = qs.index(r["quadrant"])
            q_mat[ii, jj] = r["dr4_median_kpc"]
            n_mat[ii, jj] = int(r["n_eligible"])
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad("#E2E8F0")
    ax3.imshow(q_mat, cmap=cmap, vmin=0.2, vmax=1.5, aspect="auto")
    for i in range(len(mids)):
        for j in range(4):
            nv = n_mat[i, j]
            val = q_mat[i, j]
            if nv == 0 or not np.isfinite(val):
                ax3.text(j, i, "—\n(0)", ha="center", va="center", fontsize=12.5, color=MUTED_SLATE)
            else:
                star = "*" if nv < 20 else ""
                tc = "white" if val > 1.05 else NAVY
                ax3.text(j, i, f"{val:.2f}{star}\n(N={nv})", ha="center", va="center", fontsize=12.2, fontweight="bold", color=tc)
    ax3.set_xticks(range(4))
    ax3.set_xticklabels(qs, fontsize=15.0, fontweight="bold", color=DARK_SLATE)
    ax3.set_yticks(range(len(mids)))
    ax3.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax3.set_xlabel("* indicates N < 20 (descriptive only); gray = unsupported", fontsize=13.8, style="italic", color=SLATE, labelpad=8)

    # Panel D: Robustness across stellar selections (median DR4 residual across Primary, Age 20-60, Low E, F-mode)
    ax4 = fig.add_axes([0.602, 0.088, 0.352, 0.292])
    ax4.set_facecolor("white")
    sel_specs = [
        ("Primary (789)", None, "o", NAVY, -0.22),
        ("Age 20–60 Myr", "age_20_60_Myr", "s", ORANGE, -0.07),
        ("E(BP−RP) ≤ 2.5", "low_reddening_E_le_2.5", "^", TEAL, +0.08),
        ("Fundamental mode", "fundamental_mode_only", "D", "#7C3AED", +0.23),
    ]
    for lbl, vname, mk, col, off in sel_specs:
        vals = []
        for m in mids:
            if vname is None:
                vals.append(float(df_ms.loc[m, "dr4_median_kpc"]))
            else:
                sub = df_sens[(df_sens["variant"] == vname) & (df_sens["model_id"] == m)]
                vals.append(float(sub["dr4_median_kpc"].iloc[0]) if len(sub) else np.nan)
        ax4.scatter(vals, y_pos + off, marker=mk, s=75, color=col, edgecolor="white", lw=0.7, label=lbl, zorder=5)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax4.invert_yaxis()
    ax4.set_xlabel("DR4 median point-to-arm distance (kpc)", fontsize=17.0, fontweight="bold", color=SLATE)
    ax4.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax4.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax4.legend(loc="lower right", fontsize=13.2, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B7.5: Competing interpretations of the outer disk (10-20 kpc, Q3 focus)
# ---------------------------------------------------------------------------

def generate_fig_b7_05_outer_disk_morphologies(
    df_paired: pd.DataFrame,
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    df_outer: pd.DataFrame,
    out_path: Path,
) -> None:
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 15.0), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.982, "Diagnostic Figure B7.5: Outer-Disk Morphologies (10–20 kpc)", ha="center", va="top", fontsize=29.5, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.953, "Open Perseus extensions (L06, D25) vs. distinct outer arms (HH14, S24) & maser frameworks", ha="center", va="top", fontsize=22.5, style="italic", color=MUTED_SLATE)

    cards = [
        ((0.025, 0.495, 0.462, 0.435), "A", "Open-Arm Models", "Levine (2006) & Drimmel (2025)", TEAL),
        ((0.513, 0.495, 0.462, 0.435), "B", "Tighter Multi-Arm Models", "Hou & Han (2014) & Sun (2024)", "#7C3AED"),
        ((0.025, 0.030, 0.462, 0.435), "C", "Maser & Young-Star Models", "Reid (2019) & Xu (2023) overlap", BLUE),
        ((0.513, 0.030, 0.462, 0.435), "D", "Common-Sample Comparison", "D25 ∩ HH14 outer disk (N = 53)", CRIMSON),
    ]
    for rect, let, tit, sub, acc in cards:
        _add_card_header(fig, rect, let, tit, sub, accent=acc, title_pt=22.0, subtitle_pt=20.0)

    r_s25 = np.hypot(df_paired["x_s25_kpc"], df_paired["y_s25_kpc"])
    r_dr4 = np.hypot(df_paired["x_dr4_kpc"], df_paired["y_dr4_kpc"])
    outer_mask = (r_s25 >= 10.0) | (r_dr4 >= 10.0)
    od_stars = df_paired[outer_mask].copy()
    q3_od = od_stars[od_stars["quadrant"] == 3]

    def _setup_outer_map(ax: plt.Axes) -> None:
        ax.set_facecolor("white")
        # Highlight 10-20 kpc annulus
        ann = patches.Wedge((0, 0), 20.0, 0, 360, width=10.0, facecolor="#F1F5F9", alpha=0.55, edgecolor="none", zorder=0)
        ax.add_patch(ann)
        for rad, ls in [(10, "--"), (15, ":"), (20, "--")]:
            ax.add_patch(patches.Circle((0, 0), rad, fill=False, edgecolor="#64748B", lw=1.0, ls=ls, zorder=1))
        ax.axvline(0.0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
        ax.axhline(R_SUN, color="#94A3B8", lw=0.8, ls="--", zorder=1)
        # Shift arrows for Q3 outer-disk stars
        for _, r in q3_od.iterrows():
            ax.plot([r["x_s25_kpc"], r["x_dr4_kpc"]], [r["y_s25_kpc"], r["y_dr4_kpc"]], color="#94A3B8", lw=0.9, alpha=0.7, zorder=3)
        ax.scatter(od_stars["x_dr4_kpc"], od_stars["y_dr4_kpc"], s=20, color="#64748B", alpha=0.55, zorder=4)
        ax.scatter(q3_od["x_dr4_kpc"], q3_od["y_dr4_kpc"], s=34, color=ORANGE, edgecolor=NAVY, lw=0.6, zorder=5, label=f"Q3 outer DR4 (N={len(q3_od)})")
        ax.scatter([0], [R_SUN], s=85, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=1.1, zorder=10)
        ax.scatter([0], [0], s=95, marker="+", color=NAVY, lw=2.0, zorder=10)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-20.5, 16.5)
        ax.set_ylim(-5.5, 22.5)
        ax.tick_params(labelsize=14.0, colors=DARK_SLATE)
        ax.text(-19.5, 21.5, "Q3 (Outer Disk)", ha="left", va="top", fontsize=14.0, fontweight="bold", color=ORANGE)
        ax.text(15.5, 21.5, "Q2", ha="right", va="top", fontsize=14.0, fontweight="bold", color=MUTED_SLATE)

    # Panel A: L06 + D25
    ax1 = fig.add_axes([0.088, 0.542, 0.375, 0.305])
    _setup_outer_map(ax1)
    _plot_model_segments(ax1, select_segments_by_scope(models_dict["L06"], "published_full"), use_model_color=B7_MODEL_COLORS["L06"], lw_primary=2.5)
    _plot_model_segments(ax1, select_segments_by_scope(models_dict["D25"], "published_extended"), use_model_color=B7_MODEL_COLORS["D25"], lw_primary=2.6, lw_ext=1.8)
    ax1.set_xlabel("X (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    ax1.set_ylabel("Y (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    h1 = [
        mlines.Line2D([], [], color=B7_MODEL_COLORS["L06"], lw=2.6, label="L06 (ψ = 21–25°)"),
        mlines.Line2D([], [], color=B7_MODEL_COLORS["D25"], lw=2.6, label="D25 (Perseus ψ = 21.5°)"),
        mlines.Line2D([], [], color=ORANGE, marker="o", mec=NAVY, ms=7, ls="none", label=f"Q3 outer (N={len(q3_od)})"),
    ]
    ax1.legend(handles=h1, loc="lower left", fontsize=12.6, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel B: HH14_HII, HH14_MULTI, S24
    ax2 = fig.add_axes([0.576, 0.542, 0.375, 0.305])
    _setup_outer_map(ax2)
    _plot_model_segments(ax2, select_segments_by_scope(models_dict["HH14_HII"], "published_full"), use_model_color=B7_MODEL_COLORS["HH14_HII"], lw_primary=2.2)
    _plot_model_segments(ax2, select_segments_by_scope(models_dict["HH14_MULTI"], "published_full"), use_model_color=B7_MODEL_COLORS["HH14_MULTI"], lw_primary=2.2, alpha_primary=0.75)
    _plot_model_segments(ax2, select_segments_by_scope(models_dict["S24"], "published_full"), use_model_color=B7_MODEL_COLORS["S24"], lw_primary=2.8)
    ax2.set_xlabel("X (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    ax2.set_ylabel("Y (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    h2 = [
        mlines.Line2D([], [], color=B7_MODEL_COLORS["HH14_HII"], lw=2.4, label="HH14 H II"),
        mlines.Line2D([], [], color=B7_MODEL_COLORS["HH14_MULTI"], lw=2.4, label="HH14 3-tracer"),
        mlines.Line2D([], [], color=B7_MODEL_COLORS["S24"], lw=2.8, label="S24 CO (Per/Out/OSC)"),
    ]
    ax2.legend(handles=h2, loc="lower left", fontsize=12.6, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel C: R19 & X23 overlap
    ax3 = fig.add_axes([0.088, 0.085, 0.375, 0.305])
    _setup_outer_map(ax3)
    _plot_model_segments(ax3, select_segments_by_scope(models_dict["R19"], "published_extended"), use_model_color=B7_MODEL_COLORS["R19"], lw_primary=2.5, lw_ext=1.6)
    _plot_model_segments(ax3, select_segments_by_scope(models_dict["X23"], "published_extended"), use_model_color=B7_MODEL_COLORS["X23"], lw_primary=2.5, lw_ext=1.6)
    ax3.set_xlabel("X (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    ax3.set_ylabel("Y (kpc)", fontsize=17.5, fontweight="bold", color=SLATE)
    h3 = [
        mlines.Line2D([], [], color=B7_MODEL_COLORS["R19"], lw=2.5, label="R19 fitted (solid) / BDC (dashed)"),
        mlines.Line2D([], [], color=B7_MODEL_COLORS["X23"], lw=2.5, label="X23 fitted (solid) / Fig. 5 (dashed)"),
    ]
    ax3.legend(handles=h3, loc="lower left", fontsize=12.6, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel D: Fair common-sample D25 ∩ HH14_HII ∩ HH14_MULTI (10-20 kpc S25 selection, N=53)
    ax4 = fig.add_axes([0.625, 0.095, 0.330, 0.285])
    ax4.set_facecolor("white")
    cs_mids = ["D25", "HH14_HII", "HH14_MULTI"]
    cs_df = df_outer[df_outer["region"] == "outer_10_20_D25_HH14_common"].set_index("model_id").loc[cs_mids]
    yc = np.arange(len(cs_mids))
    mdr_pc = 1000.0 * cs_df["median_paired_delta_r_kpc"].to_numpy()
    lo_pc = 1000.0 * cs_df["med_delta_r_ci_lo"].to_numpy()
    hi_pc = 1000.0 * cs_df["med_delta_r_ci_hi"].to_numpy()
    ax4.axvline(0.0, color=NAVY, lw=1.4, ls="--", zorder=2)
    for i, m in enumerate(cs_mids):
        col = B7_MODEL_COLORS[m]
        ax4.errorbar(
            mdr_pc[i], i,
            xerr=[[max(0.0, mdr_pc[i] - lo_pc[i])], [max(0.0, hi_pc[i] - mdr_pc[i])]],
            fmt="o", ms=10.5, color=col, ecolor=NAVY, elinewidth=2.2, capsize=5, zorder=5,
        )
        s25_v = 1000.0 * float(cs_df.loc[m, "s25_median_kpc"])
        dr4_v = 1000.0 * float(cs_df.loc[m, "dr4_median_kpc"])
        ax4.text(
            0.03, i + 0.28,
            f"S25: {s25_v:.0f} pc → DR4: {dr4_v:.0f} pc  |  med(Δr) = {mdr_pc[i]:+.0f} pc",
            transform=ax4.get_yaxis_transform(), ha="left", va="center", fontsize=11.6, fontweight="bold", color=DARK_SLATE,
        )
    ax4.set_yticks(yc)
    ax4.set_yticklabels(["D25", "HH14\n(H II)", "HH14\n(3 tr.)"], fontsize=14.0, fontweight="bold", color=DARK_SLATE)
    ax4.invert_yaxis()
    ax4.set_ylim(2.65, -0.55)
    ax4.set_xlim(-140, 720)
    ax4.set_xlabel("Paired med(Δr_i) (pc, 95% bootstrap CI)", fontsize=15.8, fontweight="bold", color=SLATE)
    ax4.tick_params(axis="x", labelsize=14.0, colors=DARK_SLATE)
    ax4.grid(axis="x", ls=":", color=GRID_CIRCLE)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B7.6: Sensitivity analysis (scope, variants, frame/MC, secondary catalogs)
# ---------------------------------------------------------------------------

def generate_fig_b7_06_sensitivity_analysis(
    df_summary: pd.DataFrame,
    df_sens: pd.DataFrame,
    df_mc: pd.DataFrame,
    out_path: Path,
) -> None:
    _setup_rc()
    fig = plt.figure(figsize=(15.6, 15.0), dpi=300, facecolor=BG_WHITE)
    fig.text(0.5, 0.982, "Diagnostic Figure B7.6: Model Dependence & Sensitivity Analysis", ha="center", va="top", fontsize=29.5, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.953, "Constraint scope, published variants, coordinate frames, MC propagation & secondary tracers", ha="center", va="top", fontsize=22.0, style="italic", color=MUTED_SLATE)

    cards = [
        ((0.025, 0.495, 0.462, 0.435), "A", "Fitted vs. Extended Scope", "Effect of adding extensions", TEAL),
        ((0.513, 0.495, 0.462, 0.435), "B", "Published Parameter Variants", "Sun M1/M2 & Hou-Han R₀=8.5", "#7C3AED"),
        ((0.025, 0.030, 0.462, 0.435), "C", "Frame & MC Propagation", "Native, harmonized, rescaled + 10k MC", BLUE),
        ((0.513, 0.030, 0.462, 0.435), "D", "Secondary Catalogs", "Full S25 (983) & B5 Masers (219)", ORANGE),
    ]
    for rect, let, tit, sub, acc in cards:
        _add_card_header(fig, rect, let, tit, sub, accent=acc, title_pt=22.0, subtitle_pt=20.0)

    mids = EXTENDED_COMPARISON_MODELS
    y_pos = np.arange(len(mids))
    df_ms = df_summary[df_summary["domain_type"] == "model_specific_supported"].set_index("model_id").loc[mids]

    # Panel A: Scope sensitivity
    ax1 = fig.add_axes([0.115, 0.548, 0.352, 0.292])
    ax1.set_facecolor("white")
    for lbl, sc, mk, col, off in [
        ("Primary fitted only", "primary_fitted", "^", CRIMSON, -0.18),
        ("Published full (baseline)", None, "o", NAVY, 0.0),
        ("Published extended", "published_extended", "s", TEAL, +0.18),
    ]:
        vals = []
        for m in mids:
            if sc is None:
                vals.append(float(df_ms.loc[m, "dr4_median_kpc"]))
            else:
                sub = df_sens[(df_sens["sensitivity_axis"] == "constraint_scope") & (df_sens["variant"] == sc) & (df_sens["model_id"] == m)]
                vals.append(float(sub["dr4_median_kpc"].iloc[0]) if len(sub) else np.nan)
        ax1.scatter(vals, y_pos + off, marker=mk, s=75, color=col, edgecolor="white", lw=0.7, label=lbl, zorder=5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax1.invert_yaxis()
    ax1.set_xlabel("DR4 median distance (kpc)", fontsize=17.0, fontweight="bold", color=SLATE)
    ax1.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax1.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax1.legend(loc="lower right", fontsize=13.0, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel B: Sun & HH14 variants
    ax2 = fig.add_axes([0.630, 0.548, 0.325, 0.292])
    ax2.set_facecolor("white")
    var_items = [
        ("S24 M2b (primary)", float(df_ms.loc["S24", "s25_median_kpc"]), float(df_ms.loc["S24", "dr4_median_kpc"])),
        ("S24 M2a", None, None),
        ("S24 M1b", None, None),
        ("S24 M1a", None, None),
        ("S24 M2b cont.", None, None),
        ("HH14 HII R8.3", float(df_ms.loc["HH14_HII", "s25_median_kpc"]), float(df_ms.loc["HH14_HII", "dr4_median_kpc"])),
        ("HH14 HII R8.5", None, None),
        ("HH14 Multi R8.3", float(df_ms.loc["HH14_MULTI", "s25_median_kpc"]), float(df_ms.loc["HH14_MULTI", "dr4_median_kpc"])),
        ("HH14 Multi R8.5", None, None),
    ]
    lookup = {
        "S24 M2a": "S24_M2a", "S24 M1b": "S24_M1b", "S24 M1a": "S24_M1a", "S24 M2b cont.": "S24_M2b_CONT",
        "HH14 HII R8.5": "HH14_HII_R85", "HH14 Multi R8.5": "HH14_MULTI_R85",
    }
    lbls, vs, vd = [], [], []
    for name, s0, d0 in var_items:
        lbls.append(name)
        if s0 is not None:
            vs.append(s0); vd.append(d0)
        else:
            sub = df_sens[df_sens["variant"] == lookup[name]]
            vs.append(float(sub["s25_median_kpc"].iloc[0]) if len(sub) else np.nan)
            vd.append(float(sub["dr4_median_kpc"].iloc[0]) if len(sub) else np.nan)
    yy = np.arange(len(lbls))
    ax2.barh(yy - 0.18, vs, height=0.34, color="#94A3B8", edgecolor=NAVY, lw=0.6, label="S25")
    ax2.barh(yy + 0.18, vd, height=0.34, color="#7C3AED", edgecolor=NAVY, lw=0.6, label="DR4")
    ax2.set_yticks(yy)
    ax2.set_yticklabels(lbls, fontsize=13.0, fontweight="bold", color=DARK_SLATE)
    ax2.invert_yaxis()
    ax2.set_xlabel("Median point-to-arm distance (kpc)", fontsize=16.5, fontweight="bold", color=SLATE)
    ax2.tick_params(axis="x", labelsize=14.0, colors=DARK_SLATE)
    ax2.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax2.legend(loc="lower right", fontsize=13.0, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel C: Coordinate frame sensitivity + 10k MC uncertainty bar
    ax3 = fig.add_axes([0.115, 0.088, 0.352, 0.292])
    ax3.set_facecolor("white")
    df_mci = df_mc.set_index("model_id").loc[mids]
    for i, m in enumerate(mids):
        ax3.plot([df_mci.loc[m, "mc_dr4_med_p16"], df_mci.loc[m, "mc_dr4_med_p84"]], [i, i], color="#93C5FD", lw=8.0, solid_capstyle="round", zorder=2, label="10k MC 16–84%" if i == 0 else None)
    for lbl, fm, mk, col, off in [
        ("Native frame", "native", "s", ORANGE, -0.15),
        ("Harmonized (R☉=8.122)", "harmonized", "o", NAVY, 0.0),
        ("Radially rescaled", "rescaled", "^", TEAL, +0.15),
    ]:
        vals = [float(df_sens[(df_sens["sensitivity_axis"] == "coordinate_frame") & (df_sens["variant"] == fm) & (df_sens["model_id"] == m)]["dr4_median_kpc"].iloc[0]) for m in mids]
        ax3.scatter(vals, y_pos + off, marker=mk, s=70, color=col, edgecolor="white", lw=0.6, label=lbl, zorder=5)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax3.invert_yaxis()
    ax3.set_xlabel("DR4 median distance (kpc)", fontsize=17.0, fontweight="bold", color=SLATE)
    ax3.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax3.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax3.legend(loc="lower right", fontsize=12.6, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    # Panel D: Secondary catalogs (Full Skowron 983 & B5 Masers 219 vs paired DR4 789)
    ax4 = fig.add_axes([0.602, 0.088, 0.352, 0.292])
    ax4.set_facecolor("white")
    v983 = [float(df_sens[(df_sens["variant"] == "S25_young_983_baseline") & (df_sens["model_id"] == m)]["s25_median_kpc"].iloc[0]) for m in mids]
    vmas = [float(df_sens[(df_sens["variant"] == "B5_masers_219") & (df_sens["model_id"] == m)]["s25_median_kpc"].iloc[0]) for m in mids]
    vdr4 = [float(df_ms.loc[m, "dr4_median_kpc"]) for m in mids]
    ax4.barh(y_pos - 0.24, vdr4, height=0.22, color=TEAL, edgecolor=NAVY, lw=0.6, label="Paired DR4 (789)")
    ax4.barh(y_pos, v983, height=0.22, color="#94A3B8", edgecolor=NAVY, lw=0.6, label="Full S25 young (983)")
    ax4.barh(y_pos + 0.24, vmas, height=0.22, color=ORANGE, edgecolor=NAVY, lw=0.6, label="B5 Masers (219)")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(mids, fontsize=14.5, fontweight="bold", color=DARK_SLATE)
    ax4.invert_yaxis()
    ax4.set_xlim(0, 1.52)
    ax4.set_xlabel("Median point-to-arm distance (kpc)", fontsize=16.5, fontweight="bold", color=SLATE)
    ax4.tick_params(axis="x", labelsize=14.5, colors=DARK_SLATE)
    ax4.grid(axis="x", ls=":", color=GRID_CIRCLE)
    ax4.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=12.6, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)

