"""Experiment B8: Diagnostic figure suite (16 PNGs, 300 dpi, 2400 px wide).

Follows the unified Figures 3-6 visual palette and mobile-first typography hierarchy:
  FIG_W = 8.0 in (2400 px @ 300 dpi), DejaVu Sans, crisp white cards with #CBD5E1 borders,
  circular accent panel badges, muted orange (#E08E45) for Skowron (2025), teal (#0F766E)
  for Gaia DR4 recalculation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .b8_spiral_models import (
    B8_HISTORICAL_BENCHMARKS,
    B8_MODEL_COLORS,
    B8_MODEL_LABELS,
    B8_PRIMARY_MODELS,
    load_gaia_overdensity_map,
)
from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from .extended_spiral_models import ExtendedSpiralSegment
from .models import CANONICAL_ARM_COLORS

# Unified palette matching Figures 3-6
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CIRCLE = "#CBD5E1"
GRID_LINE = "#E2E8F0"
GOLD = "#F5B700"
MUTED_ORANGE = "#E08E45"   # Skowron (2025)
TEAL = "#0F766E"           # Gaia DR4 recalculation
CRIMSON = "#BE123C"        # Lin (2026a) / masers
BLUE = "#1F77B4"
PURPLE = "#7C3AED"
INDIGO = "#4338CA"
OSC_BROWN = "#78350F"

ARM_COLORS = {
    **CANONICAL_ARM_COLORS,
    "Outer+1 / OSC": OSC_BROWN,
    "3-kpc": "#64748B",
    "Unassigned (Cepheid)": "#94A3B8",
}

FIG_W = 8.0
DPI = 300
R_SUN = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "savefig.facecolor": BG_WHITE,
})


def _draw_badge(fig: plt.Figure, x: float, y: float, label: str, color: str, r_in: float = 0.13) -> None:
    fw, fh = fig.get_size_inches()
    rx = r_in / fw
    ry = r_in / fh
    circ = patches.Ellipse((x, y), 2 * rx, 2 * ry, transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=10)
    fig.patches.append(circ)
    fig.text(x, y - 0.001, label, ha="center", va="center", color="white", fontweight="bold", fontsize=11.0, zorder=11)


def _setup_galactic_ax(ax: plt.Axes, lim: float = 20.0, ticks: list[int] | None = None, circles: list[int] | None = None) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=GRID_LINE, linewidth=0.55, zorder=0)
    for r in (circles or [5, 10, 15, 20]):
        if r <= lim * 1.35:
            ax.add_patch(patches.Circle((0, 0), r, fill=False, edgecolor=GRID_CIRCLE, linestyle=":", linewidth=0.85, zorder=1))
    ax.axhline(0, color="#CBD5E1", linewidth=0.7, linestyle="--", zorder=1)
    ax.axvline(0, color="#CBD5E1", linewidth=0.7, linestyle="--", zorder=1)
    ax.scatter([0], [0], marker="+", s=70, color=NAVY, linewidths=1.5, zorder=6)
    ax.scatter([0], [R_SUN], marker="o", s=42, facecolor=GOLD, edgecolor=NAVY, linewidths=0.8, zorder=7)
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    ax.tick_params(labelsize=8.8, colors=SLATE)
    ax.set_xlabel("X (kpc)", fontsize=9.8, fontweight="bold", color=SLATE)
    ax.set_ylabel("Y (kpc)", fontsize=9.8, fontweight="bold", color=SLATE)


def _plot_model_segments(
    ax: plt.Axes,
    segments: list[ExtendedSpiralSegment],
    *,
    color: str | None = None,
    use_arm_colors: bool = True,
    lw: float = 1.7,
    alpha: float = 0.95,
    linestyle: str = "-",
    zorder: int = 4,
    label: str | None = None,
) -> None:
    used = False
    for s in segments:
        x, y = s.xy("harmonized")
        if len(x) < 2:
            continue
        c = color if color is not None else ARM_COLORS.get(s.arm_id_canonical, SLATE)
        ls = linestyle
        if s.constraint_status == "weakly_constrained_fit":
            ls = ":"
        elif s.constraint_status == "supplementary_fit":
            ls = "-."
        elif s.constraint_status in {"proposed_extension", "proposed_connection"}:
            ls = "--"
        ax.plot(x, y, color=c, lw=lw, alpha=alpha, linestyle=ls, zorder=zorder, label=(label if (label and not used) else None))
        used = True


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    path = out_dir / name
    fig.savefig(path, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    return path


def _fig_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.5, 0.962, title, ha="center", va="top", fontsize=14.8, fontweight="bold", color=NAVY)
    fig.text(0.5, 0.916, subtitle, ha="center", va="top", fontsize=10.6, style="italic", color=MUTED_SLATE)


def _panel_triptych(
    models: dict[str, list[ExtendedSpiralSegment]],
    panels: list[tuple[str, str, str, str, str, float]],
    title: str,
    subtitle: str,
    out_dir: Path,
    filename: str,
    footer: str,
) -> Path:
    fig = plt.figure(figsize=(FIG_W, 4.15), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, title, subtitle)
    w = 0.285
    gap = 0.032
    x0 = 0.055
    for i, (badge, mid, ptitle, psub, badge_c, lim) in enumerate(panels):
        left = x0 + i * (w + gap)
        # Card background (drawn behind axes via zorder=-1)
        card = patches.FancyBboxPatch((left - 0.008, 0.14), w + 0.016, 0.72, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=0.9, zorder=-1)
        fig.patches.append(card)
        _draw_badge(fig, left + 0.016, 0.818, badge, badge_c, r_in=0.105)
        fig.text(left + 0.037, 0.824, ptitle, ha="left", va="center", fontsize=10.2, fontweight="bold", color=NAVY)
        fig.text(left + 0.037, 0.785, psub, ha="left", va="center", fontsize=8.3, style="italic", color=MUTED_SLATE)

        ax = fig.add_axes([left + 0.035, 0.225, w - 0.042, 0.50], zorder=5)
        ticks = [-15, -10, -5, 0, 5, 10, 15] if lim <= 18 else [-20, -10, 0, 10, 20]
        _setup_galactic_ax(ax, lim=lim, ticks=ticks, circles=[5, 10, 15])
        if i > 0:
            ax.set_ylabel("")
        _plot_model_segments(ax, models[mid], use_arm_colors=True, lw=1.7)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("X (kpc)", fontsize=8.5, fontweight="bold", color=SLATE)
        if i == 0:
            ax.set_ylabel("Y (kpc)", fontsize=8.5, fontweight="bold", color=SLATE)

    # Shared legend
    handles = [
        Line2D([0], [0], color=ARM_COLORS["Perseus"], lw=2.0, label="Perseus"),
        Line2D([0], [0], color=ARM_COLORS["Local"], lw=2.0, label="Local"),
        Line2D([0], [0], color=ARM_COLORS["Sagittarius-Carina"], lw=2.0, label="Sagittarius–Carina"),
        Line2D([0], [0], color=ARM_COLORS["Scutum-Centaurus"], lw=2.0, label="Scutum–Centaurus"),
        Line2D([0], [0], color=ARM_COLORS["Norma"], lw=2.0, label="Norma / Outer"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY, markersize=6, label="Sun (8.12 kpc)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=6, frameon=False, fontsize=7.9, handlelength=1.4, columnspacing=1.0)
    fig.text(0.5, 0.014, footer, ha="center", va="bottom", fontsize=7.6, style="italic", color=MUTED_SLATE)
    return _save(fig, out_dir, filename)


def generate_all_b8_figures(
    base_dir: Path,
    models: dict[str, list[ExtendedSpiralSegment]],
    comp: dict[str, Any],
) -> list[Path]:
    """Generate all 16 Experiment B8 diagnostic PNG figures and return their paths."""
    out_dir = base_dir / "outputs" / "experiment_b8" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    b6 = comp["b6"]
    xd = b6["x_dr4_kpc"].to_numpy(dtype=float)
    yd = b6["y_dr4_kpc"].to_numpy(dtype=float)
    xs = b6["x_s25_kpc"].to_numpy(dtype=float)
    ys = b6["y_s25_kpc"].to_numpy(dtype=float)
    age = b6["Age"].to_numpy(dtype=float)
    active_segs = comp["active_segs"]

    # 1a. Additional primary models (TC93, CG21, L26_NEW)
    saved.append(_panel_triptych(
        active_segs,
        [
            ("A", "TC93", "Taylor & Cordes (1993)", "H II & electron density (spline)", "#475569", 16.0),
            ("B", "CG21", "Castro-Ginard (2021)", "Gaia EDR3 OCs & HMSFRs", "#0284C7", 16.0),
            ("C", "L26_NEW", "Lin et al. (2026a)", "Updated young Cepheid model", "#BE123C", 16.0),
        ],
        "Additional Primary Spiral-Arm Models (Experiment B8)",
        "Published fitted loci harmonized to R₀ = 8.122 kpc · no extrapolations added",
        out_dir, "fig_b8_01a_additional_spiral_models.png",
        "Note: L26_NEW was calibrated on Skowron (2025) Cepheids (20–60 Myr) and is shown for morphological comparison, not independent validation.",
    ))

    # 1b. Historical benchmarks (V95, D00_NIR 2-arm only, LEM22)
    saved.append(_panel_triptych(
        active_segs,
        [
            ("A", "V95", "Vallée (1995)", "4-arm 12.5° log spiral", "#6D28D9", 16.0),
            ("B", "D00_NIR", "Drimmel (2000)", "COBE NIR 2 main arms only", "#0D9488", 16.0),
            ("C", "LEM22", "Lemasle et al. (2022)", "18 Cepheid (<150 Myr) segments", "#CA8A04", 18.0),
        ],
        "Historical & Supplementary Spiral-Arm Benchmarks",
        "Separate from the 10-model primary comparison · D00_NIR excludes dust interarms",
        out_dir, "fig_b8_01b_historical_spiral_models.png",
        "Note: V95 follows doi:10.1086/176470 (3–13 kpc); LEM22 preserves all 18 native Table 4 group segments without forced arm renaming.",
    ))

    # 2a. Gaia EDR3 overdensity map (Poggio 2021) + R19, CG21, DR4 Cepheids
    p21 = load_gaia_overdensity_map(base_dir, "P21_MAP", solar_r_kpc=R_SUN)
    fig = plt.figure(figsize=(FIG_W, 6.2), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Gaia EDR3 Upper-Main-Sequence Overdensity (Poggio et al. 2021)", "Non-parametric density map vs. R19, CG21, and Gaia DR4 Cepheids")
    ax = fig.add_axes([0.12, 0.16, 0.76, 0.70])
    _setup_galactic_ax(ax, lim=7.5, ticks=[-6, -4, -2, 0, 2, 4, 6], circles=[5, 10])
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(R_SUN - 6.5, R_SUN + 6.5)
    ax.set_yticks([2, 4, 6, 8, 10, 12, 14])
    cf = ax.contourf(p21["x_art"], p21["y_art"], p21["grid_yx"], levels=14, cmap="PuBu", alpha=0.72, zorder=2)
    ax.contour(p21["x_art"], p21["y_art"], p21["grid_yx"], levels=[0.1, 0.25, 0.45], colors="#1E3A5F", linewidths=0.7, alpha=0.7, zorder=3)
    in_box = (np.abs(xd) <= 6.5) & (yd >= R_SUN - 6.5) & (yd <= R_SUN + 6.5)
    ax.scatter(xd[in_box], yd[in_box], s=14, color=TEAL, alpha=0.55, edgecolors="white", linewidths=0.3, zorder=5, label=f"DR4 Cepheids in view (n={int(in_box.sum())})")
    _plot_model_segments(ax, active_segs["R19"], color=BLUE, lw=2.0, linestyle="--", zorder=6, label="Reid et al. (2019)")
    _plot_model_segments(ax, active_segs["CG21"], color=CRIMSON, lw=2.0, linestyle="-", zorder=6, label="Castro-Ginard (2021)")
    cbar = fig.colorbar(cf, ax=ax, shrink=0.82, pad=0.025)
    cbar.set_label("Local UMS overdensity (Poggio 2021)", fontsize=9.0, color=SLATE)
    ax.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER, framealpha=0.92)
    fig.text(0.5, 0.025, "P21_MAP loaded from SpiralMap Poggio_cont_2021 (121×121 grid, heliocentric ±6 kpc). X_ART = y_SM, Y_ART = R₀ − x_SM.", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_02a_gaia_edr3_constraints.png"))

    # 2b. Gaia DR3 overdensity map (Gaia Collab. 2023) + TC93, L06, R19, D25
    g23 = load_gaia_overdensity_map(base_dir, "G23_MAP", solar_r_kpc=R_SUN)
    fig = plt.figure(figsize=(FIG_W, 6.2), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Gaia DR3 OB-Star Overdensity (Gaia Collaboration et al. 2023)", "Models evaluated in the DR3 paper (TC93, L06, R19) plus D25 & DR4 Cepheids")
    ax = fig.add_axes([0.12, 0.16, 0.76, 0.70])
    _setup_galactic_ax(ax, lim=7.5, ticks=[-6, -4, -2, 0, 2, 4, 6], circles=[5, 10])
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(R_SUN - 6.5, R_SUN + 6.5)
    ax.set_yticks([2, 4, 6, 8, 10, 12, 14])
    cf = ax.contourf(g23["x_art"], g23["y_art"], g23["grid_yx"], levels=14, cmap="YlGnBu", alpha=0.72, zorder=2)
    ax.scatter(xd[in_box], yd[in_box], s=14, color=MUTED_ORANGE, alpha=0.65, edgecolors="white", linewidths=0.3, zorder=5, label=f"DR4 Cepheids (n={int(in_box.sum())})")
    _plot_model_segments(ax, active_segs["TC93"], color="#475569", lw=1.9, linestyle=":", zorder=6, label="Taylor & Cordes (1993)")
    _plot_model_segments(ax, active_segs["L06"], color="#0F766E", lw=2.0, linestyle="-.", zorder=6, label="Levine et al. (2006)")
    _plot_model_segments(ax, active_segs["R19"], color=BLUE, lw=1.9, linestyle="--", zorder=6, label="Reid et al. (2019)")
    _plot_model_segments(ax, active_segs["D25"], color=CRIMSON, lw=2.0, linestyle="-", zorder=6, label="Drimmel et al. (2025)")
    cbar = fig.colorbar(cf, ax=ax, shrink=0.82, pad=0.025)
    cbar.set_label("OB-star overdensity (Gaia DR3 2023)", fontsize=9.0, color=SLATE)
    leg = ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", edgecolor=CARD_BORDER, framealpha=0.96)
    leg.set_zorder(25)
    fig.text(0.5, 0.025, "Note: More open Perseus Arm geometry in Q3 was already highlighted in Gaia EDR3/DR3 prior to DR4. Grid: SpiralMap GaiaPVP_cont_2022.", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_02b_gaia_dr3_constraints.png"))

    # 3. Cepheid sample comparison (2x2 grid)
    recon = comp["recon"]
    s_sum = recon["summary"]
    s25_p = recon["s25_parent"]
    fig = plt.figure(figsize=(FIG_W, 6.4), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Cepheid Sample Reconciliation & Gaia DR4 Shifts", "Skowron (2025) parent, Lin (2026a) published count, and B6 DR4 paired sample")
    # A: bar counts
    ax1 = fig.add_axes([0.10, 0.56, 0.36, 0.28])
    cats = ["S25<100\n(no Q)", "S25<100\nd≤25", "Lin '26\n(pub.)", "S25 sel.\n(Q<5)", "B6 DR4\npaired"]
    vals = [
        int(s_sum.loc[s_sum["sample_id"] == "L26_APPROX_LT100_NO_Q", "n_sources"].iloc[0]),
        int(s_sum.loc[s_sum["sample_id"] == "L26_APPROX_LT100_D25", "n_sources"].iloc[0]),
        985,
        int(s_sum.loc[s_sum["sample_id"] == "S25_SELECTED", "n_sources"].iloc[0]),
        int(s_sum.loc[s_sum["sample_id"] == "B6_PAIRED", "n_sources"].iloc[0]),
    ]
    bars = ax1.bar(cats, vals, color=["#94A3B8", "#64748B", CRIMSON, MUTED_ORANGE, TEAL], edgecolor="white", width=0.62)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 18, str(v), ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 1180)
    ax1.set_title("A. Sample sizes", loc="left", fontsize=10.2, fontweight="bold", color=NAVY)
    ax1.tick_params(labelsize=7.7)
    ax1.set_ylabel("Number of Cepheids", fontsize=8.8, color=SLATE)
    ax1.grid(axis="y", color=GRID_LINE, linewidth=0.55)
    # B: spatial footprint
    ax2 = fig.add_axes([0.56, 0.54, 0.37, 0.31])
    _setup_galactic_ax(ax2, lim=20.0, ticks=[-20, -10, 0, 10, 20], circles=[5, 10, 15, 20])
    s983 = s25_p[s25_p["in_s25_selected_983"]]
    ax2.scatter(s983["x_kpc"], s983["y_kpc"], s=7, color=MUTED_ORANGE, alpha=0.45, label="S25 (983)", zorder=3)
    ax2.scatter(xd, yd, s=7, color=TEAL, alpha=0.55, label="DR4 (789)", zorder=4)
    ax2.set_title("B. Galactic distribution", loc="left", fontsize=10.2, fontweight="bold", color=NAVY)
    ax2.tick_params(labelsize=7.5)
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.9)
    # C: age histogram
    ax3 = fig.add_axes([0.10, 0.12, 0.36, 0.29])
    bins = np.linspace(15, 105, 19)
    ax3.hist(s983["Age"].dropna(), bins=bins, color=MUTED_ORANGE, alpha=0.55, label="S25 selected (983)", edgecolor="white")
    ax3.hist(age, bins=bins, color=TEAL, alpha=0.70, label="B6 paired (789)", edgecolor="white")
    ax3.axvline(60.0, color=CRIMSON, linestyle="--", linewidth=1.4, label="Lin split (60 Myr)")
    ax3.set_title("C. Age distribution", loc="left", fontsize=10.2, fontweight="bold", color=NAVY)
    ax3.set_xlabel("Age (Myr)", fontsize=8.8, color=SLATE)
    ax3.set_ylabel("Count", fontsize=8.8, color=SLATE)
    ax3.tick_params(labelsize=7.8)
    ax3.legend(fontsize=7.3, frameon=True, facecolor="white")
    # D: d_S25 vs d_DR4
    ax4 = fig.add_axes([0.56, 0.12, 0.37, 0.29])
    d_s = b6["dist_kpc"].to_numpy(dtype=float)
    d_d = b6["d_dr4_kpc"].to_numpy(dtype=float)
    ax4.scatter(d_s, d_d, s=11, c=b6["color_excess_mag"].fillna(0), cmap="viridis", alpha=0.75, vmin=0, vmax=4)
    lim_d = max(float(np.nanmax(d_s)), float(np.nanmax(d_d))) * 1.04
    ax4.plot([0, lim_d], [0, lim_d], color=NAVY, linestyle="--", lw=1.0, label="1:1 line")
    ax4.set_xlim(0, min(26, lim_d))
    ax4.set_ylim(0, min(28, lim_d))
    ax4.set_title("D. Distance comparison (789 paired)", loc="left", fontsize=10.2, fontweight="bold", color=NAVY)
    ax4.set_xlabel("Skowron (2025) d (kpc)", fontsize=8.8, color=SLATE)
    ax4.set_ylabel("Gaia DR4 d (kpc)", fontsize=8.8, color=SLATE)
    ax4.tick_params(labelsize=7.8)
    ax4.legend(loc="upper left", fontsize=7.6)
    fig.text(0.5, 0.015, "Note: Lin (2026a) Table 2 MRT (985 stars) is unavailable on VizieR/arXiv; Skowron Age<100 Myr proxies (983 & 1000) are labeled explicitly.", ha="center", fontsize=7.5, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_03_cepheid_sample_comparison.png"))

    # 4. Lin et al. (2026a) Table 1 benchmark (3-panel stacked, full-disk extended for R19/X23)
    lb = comp["lin_benchmark"]
    fig, axes = plt.subplots(3, 1, figsize=(FIG_W, 7.9), dpi=DPI, facecolor=BG_WHITE)
    fig.subplots_adjust(left=0.12, right=0.95, top=0.79, bottom=0.09, hspace=0.46)
    _fig_header(fig, "Lin et al. (2026a) Table 1 Benchmark Reproduction", "Published Table 1 (all 985) vs. S25 proxy (983), B6 S25 (789), and B6 DR4 (789)")
    sub_all = lb[(lb["sample_key"] == "all") & (lb["segment_mode"] == "lin_major")]
    sub_ext = lb[(lb["sample_key"] == "all") & (lb["segment_mode"] == "published_extended")]
    m_order = ["R19", "X23", "L26_NEW"]
    x_pos = np.arange(len(m_order))
    bw = 0.20
    metrics = [
        ("d_med_kpc", "pub_d_med_kpc", "Distance d_med (kpc)", "A. Source-to-arm distance d_med"),
        ("f_sup", "pub_f_sup_table1", "f_sup (R≤15, r=0.5)", "B. Supported-arm fraction f_sup"),
        ("score_S", "pub_score_S", "Score S (lower = better)", "C. Combined score S"),
    ]
    series_cfg = [
        ("PUB", "Lin Table 1 (pub.)", "#1E293B"),
        ("S25_SELECTED_983", "S25 proxy (983)", MUTED_ORANGE),
        ("B6_S25_789", "B6 S25 (789)", "#38BDF8"),
        ("B6_DR4_789", "B6 DR4 (789)", TEAL),
    ]
    for ax, (col, pcol, ylab, ptitle) in zip(axes, metrics):
        for j, (skey, slabel, scol) in enumerate(series_cfg):
            vals = []
            for mid in m_order:
                row_ref = sub_all[sub_all["model_id"] == mid]
                if skey == "PUB":
                    vals.append(float(row_ref[pcol].iloc[0]) if len(row_ref) else np.nan)
                else:
                    # Prefer full-disk published_extended for R19/X23 (apples-to-apples w/ Lin Table 1)
                    r2 = sub_ext[(sub_ext["model_id"] == mid) & (sub_ext["sample_label"] == skey)]
                    if len(r2) == 0:
                        r2 = row_ref[row_ref["sample_label"] == skey]
                    vals.append(float(r2[col].iloc[0]) if len(r2) else np.nan)
            offs = (j - 1.5) * bw
            bs = ax.bar(x_pos + offs, vals, width=bw * 0.92, color=scol, label=slabel, edgecolor="white")
            for b, v in zip(bs, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015 * max(0.01, max(vals)), f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
        if col == "f_sup":
            ax.plot([x_pos[0] - 1.5 * bw - 0.08, x_pos[0] - 1.5 * bw + 0.08], [0.44, 0.44], color=CRIMSON, lw=2.2, zorder=6)
            ax.text(x_pos[0] - 1.5 * bw + 0.12, 0.39, "prose: 0.44", fontsize=7.2, color=CRIMSON, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Reid (2019)", "Xu (2023)", "Lin (2026a, New)"], fontsize=9.4, fontweight="bold", color=NAVY)
        ax.set_ylabel(ylab, fontsize=8.8, color=SLATE)
        ax.set_title(ptitle, loc="left", fontsize=10.2, fontweight="bold", color=NAVY)
        ax.grid(axis="y", color=GRID_LINE, linewidth=0.6)
        ax.set_ylim(0, max(0.01, float(ax.get_ylim()[1]) * 1.18))
    fig.legend(
        handles=[patches.Patch(facecolor=c, label=l) for _, l, c in series_cfg],
        loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=4, frameon=False, fontsize=8.4,
    )
    fig.text(0.5, 0.02, "Uses A7 full-disk curves for R19/X23 (matching Lin Table 1 scope). Red tick = Sec 3.1 prose value (0.44 vs. Table 1 0.48).", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_04_lin2026_benchmark.png"))

    # 5a. Extended 10-model dumbbells (model-specific joint domains, visible N)
    es = comp["extended_summary"]
    es_p = es[es["model_id"].isin(B8_PRIMARY_MODELS)].copy().sort_values("dr4_median_kpc", ascending=True)
    fig = plt.figure(figsize=(FIG_W, 6.2), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Nearest-Arm Distances (10 Primary Models)", "Each model evaluated on its own joint S25 ∩ DR4 eligible domain (NOT a global ranking)")
    ax = fig.add_axes([0.30, 0.14, 0.63, 0.71])
    y_pos = np.arange(len(es_p))
    for i, (_, r) in enumerate(es_p.iterrows()):
        s_pc = r["s25_median_kpc"] * 1000.0
        d_pc = r["dr4_median_kpc"] * 1000.0
        ax.plot([s_pc, d_pc], [i, i], color="#64748B", lw=2.2, zorder=2)
        ax.scatter([s_pc], [i], s=75, color=MUTED_ORANGE, edgecolor="white", lw=0.7, zorder=4, label="Skowron (2025)" if i == 0 else None)
        ax.scatter([d_pc], [i], s=75, color=TEAL, edgecolor="white", lw=0.7, zorder=5, label="Gaia DR4 recalc." if i == 0 else None)
        ax.text(max(s_pc, d_pc) + 28, i, f"{d_pc:.0f} pc  (n={int(r['n_eligible'])})", va="center", ha="left", fontsize=8.0, color=NAVY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['model_label']}" for _, r in es_p.iterrows()], fontsize=8.8, fontweight="bold", color=NAVY)
    ax.set_xlim(250, float(es_p[["s25_median_kpc", "dr4_median_kpc"]].to_numpy().max() * 1000.0) + 330)
    ax.set_xlabel("Median distance to nearest fitted spiral arm (pc)", fontsize=9.8, fontweight="bold", color=SLATE)
    ax.grid(axis="x", color=GRID_LINE, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", edgecolor=CARD_BORDER)
    fig.text(0.5, 0.02, "Caution: Spatial domains and total arm lengths differ substantially across models; compare S25 vs. DR4 within each row.", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_05a_extended_model_residuals.png"))

    # 5b. Forest plot of paired median Delta d_i (10 primary models, 10,000 bootstrap draws)
    pc_df = comp["paired_changes"]
    pc_p = pc_df[pc_df["model_id"].isin(B8_PRIMARY_MODELS)].copy().sort_values("median_paired_delta_kpc", ascending=True)
    fig = plt.figure(figsize=(FIG_W, 6.2), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Paired Change in Nearest-Arm Distance After Gaia DR4", "Median of individual Δd = d_DR4 − d_S25 with 95% paired bootstrap CI (10,000 draws)")
    ax = fig.add_axes([0.30, 0.19, 0.63, 0.66])
    ax.axvline(0.0, color=NAVY, linestyle="--", lw=1.2, zorder=1)
    y_pos = np.arange(len(pc_p))
    for i, (_, r) in enumerate(pc_p.iterrows()):
        m_pc = r["median_paired_delta_kpc"] * 1000.0
        lo_pc = r["ci95_lo_kpc"] * 1000.0
        hi_pc = r["ci95_hi_kpc"] * 1000.0
        col = TEAL if hi_pc < 0 else (CRIMSON if lo_pc > 0 else "#475569")
        ax.plot([lo_pc, hi_pc], [i, i], color=col, lw=2.4, zorder=3)
        ax.plot([lo_pc, lo_pc], [i - 0.16, i + 0.16], color=col, lw=2.0, zorder=3)
        ax.plot([hi_pc, hi_pc], [i - 0.16, i + 0.16], color=col, lw=2.0, zorder=3)
        ax.scatter([m_pc], [i], s=70, color=col, edgecolor="white", lw=0.7, zorder=4)
        ax.text(hi_pc + 12, i, f"{m_pc:+.0f} pc (n={int(r['n_eligible'])})", va="center", ha="left", fontsize=7.9, color=NAVY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['model_label']}" for _, r in pc_p.iterrows()], fontsize=8.8, fontweight="bold", color=NAVY)
    xmin = min(-110, float(pc_p["ci95_lo_kpc"].min() * 1000.0) - 30)
    xmax = max(210, float(pc_p["ci95_hi_kpc"].max() * 1000.0) + 120)
    ax.set_xlim(xmin, xmax)
    ax.set_xlabel("Median paired change Δd (pc)", fontsize=9.8, fontweight="bold", color=SLATE)
    ax.grid(axis="x", color=GRID_LINE, linewidth=0.6)
    fig.text(0.30, 0.062, "← Closer to fitted arms", ha="left", fontsize=8.8, color=TEAL, fontweight="bold")
    fig.text(0.93, 0.062, "Farther from fitted arms →", ha="right", fontsize=8.8, color=CRIMSON, fontweight="bold")
    fig.text(0.5, 0.02, "Colored crimson if 95% CI lies wholly > 0, teal if < 0, slate if spanning zero. Note: paired medians differ from difference of medians.", ha="center", fontsize=7.5, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_05b_paired_distance_changes.png"))

    # 6. Agreement vs coverage (d_med vs f_sup, open orange -> filled teal arrows)
    fig = plt.figure(figsize=(FIG_W, 5.8), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Accuracy vs. Arm Coverage (Source-to-Arm and Arm-to-Source)", "Open orange = Skowron (2025) → Filled teal = Gaia DR4 · R_GC ≤ 15 kpc, r_sup = 0.5 kpc")
    ax = fig.add_axes([0.11, 0.14, 0.83, 0.71])
    label_offsets = {
        "D25": (-12, -16, "right"),
        "TC93": (12, 10, "left"),
        "L06": (-12, 10, "right"),
    }
    for _, r in es_p.iterrows():
        ds_pc = r["s25_median_kpc"] * 1000.0
        dd_pc = r["dr4_median_kpc"] * 1000.0
        fs_s = r["f_sup_s25_all789"]
        fs_d = r["f_sup_dr4_all789"]
        ax.annotate("", xy=(dd_pc, fs_d), xytext=(ds_pc, fs_s), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.2), zorder=2)
        ax.scatter([ds_pc], [fs_s], s=85, facecolor="white", edgecolor=MUTED_ORANGE, lw=2.0, zorder=4)
        ax.scatter([dd_pc], [fs_d], s=85, facecolor=TEAL, edgecolor="white", lw=0.7, zorder=5)
        dx_p, dy_p, ha_p = label_offsets.get(r["model_id"], (12, 6, "left"))
        ax.annotate(r["model_id"], xy=(dd_pc, fs_d), xytext=(dx_p, dy_p), textcoords="offset points", ha=ha_p, va="center", fontsize=8.1, fontweight="bold", color=NAVY)
    ax.set_xlim(350, 1380)
    ax.set_xlabel("Median nearest-arm distance d_med (pc)", fontsize=9.8, fontweight="bold", color=SLATE)
    ax.set_ylabel("Supported-arm fraction f_sup", fontsize=9.8, fontweight="bold", color=SLATE)
    ax.grid(True, color=GRID_LINE, linewidth=0.6)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=MUTED_ORANGE, markeredgewidth=2.0, markersize=8, label="Skowron (2025)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="white", markersize=8, label="Gaia DR4 recalc."),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8.8, frameon=True, facecolor="white")
    fig.text(0.5, 0.02, "Upper-left corner = closer Cepheids AND larger fraction of modeled arm length observationally supported (within 0.5 kpc).", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_06_model_agreement_and_coverage.png"))

    # 7a. Young Cepheid geometry (20-60 vs 60-100 Myr + L26_NEW & R19)
    fig = plt.figure(figsize=(FIG_W, 4.4), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Young Classical Cepheid Distribution by Age", "Subsample A (20–60 Myr) vs. Subsample B (60–100 Myr) using Gaia DR4 positions")
    m_a = (age >= 20.0) & (age <= 60.0)
    m_b = (age > 60.0) & (age < 100.0)
    for i, (lab, mask, mid, tit, bc) in enumerate([
        ("A", m_a, "L26_NEW", f"20–60 Myr (n={int(m_a.sum())})", CRIMSON),
        ("B", m_b, "R19", f"60–100 Myr (n={int(m_b.sum())})", BLUE),
    ]):
        left = 0.075 + i * 0.455
        ax = fig.add_axes([left, 0.16, 0.39, 0.66])
        _setup_galactic_ax(ax, lim=16.5, ticks=[-15, -10, -5, 0, 5, 10, 15], circles=[5, 10, 15])
        ax.scatter(xd[mask], yd[mask], s=14, color=TEAL if i == 0 else MUTED_ORANGE, alpha=0.68, edgecolors="white", lw=0.25, zorder=4)
        _plot_model_segments(ax, active_segs[mid], color=bc, lw=1.9, zorder=5, label=B8_MODEL_LABELS[mid])
        ax.set_title(f"{lab}. {tit} vs. {mid}", loc="left", fontsize=9.8, fontweight="bold", color=NAVY)
        if i == 1:
            ax.set_ylabel("")
        ax.tick_params(labelsize=7.8)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")
    fig.text(0.5, 0.02, "Note: L26_NEW is fitted directly to the 20–60 Myr subsample (in-sample calibration, not an independent validation).", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_07a_young_cepheid_geometry.png"))

    # 7b. Age-dependent model comparison
    ag = comp["age_comparison"]
    amods = ["R19", "X23", "L26_NEW", "CG21", "D25", "LEM22"]
    ag_sub = ag[ag["model_id"].isin(amods)]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 4.4), dpi=DPI, facecolor=BG_WHITE)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.20, wspace=0.28)
    _fig_header(fig, "Age-Dependent Agreement (Gaia DR4 Positions)", "Comparing 20–60 Myr (younger) vs. 60–100 Myr (older) B6 Cepheids")
    xp = np.arange(len(amods))
    for k, (col, ylab, ptitle) in enumerate([
        ("dr4_median_kpc", "DR4 median distance (kpc)", "A. Median nearest-arm distance"),
        ("f_sup_dr4", "Supported-arm fraction f_sup", "B. Supported-arm fraction"),
    ]):
        ax = axes[k]
        v_a = [float(ag_sub[(ag_sub["model_id"] == m) & (ag_sub["age_bin"] == "20-60 Myr")][col].iloc[0]) for m in amods]
        v_b = [float(ag_sub[(ag_sub["model_id"] == m) & (ag_sub["age_bin"] == "60-100 Myr")][col].iloc[0]) for m in amods]
        ax.bar(xp - 0.18, v_a, width=0.35, color=TEAL, label="20–60 Myr", edgecolor="white")
        ax.bar(xp + 0.18, v_b, width=0.35, color=MUTED_ORANGE, label="60–100 Myr", edgecolor="white")
        ax.set_xticks(xp)
        ax.set_xticklabels(amods, fontsize=8.3, rotation=20, fontweight="bold", color=NAVY)
        ax.set_ylabel(ylab, fontsize=9.0, color=SLATE)
        ax.set_title(ptitle, loc="left", fontsize=10.0, fontweight="bold", color=NAVY)
        ax.grid(axis="y", color=GRID_LINE, linewidth=0.6)
        ax.legend(fontsize=8.0, frameon=True, facecolor="white")
    fig.text(0.5, 0.025, "Note: L26_NEW and LEM22 share calibration Cepheids with Skowron (2025); smaller in-sample residuals are expected.", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_07b_age_dependent_comparison.png"))

    # 8a. Outer-disk model geometry (L06, S24, D25, HH14_MULTI)
    fig = plt.figure(figsize=(FIG_W, 5.4), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Outer-Disk Spiral Geometry (10–20 kpc Comparison)", "Open outer arms (L06, D25) vs. tightly wound prescriptions (S24, HH14_MULTI)")
    ax = fig.add_axes([0.14, 0.15, 0.72, 0.71])
    _setup_galactic_ax(ax, lim=23.0, ticks=[-20, -10, 0, 10, 20], circles=[10, 15, 20])
    ax.set_xlim(-22.5, 16.5)
    ax.set_ylim(-5.0, 23.0)
    od_m = (np.hypot(xs, ys) >= 10.0) & (np.hypot(xs, ys) <= 20.0)
    ax.scatter(xs[od_m], ys[od_m], s=14, facecolor="none", edgecolor=MUTED_ORANGE, lw=0.9, alpha=0.65, label="S25 (10–20 kpc)", zorder=3)
    ax.scatter(xd[od_m], yd[od_m], s=13, color=TEAL, alpha=0.75, label="DR4 (same stars)", zorder=4)
    for mid, col, ls in [("L06", "#0D9488", "-"), ("S24", "#78350F", "--"), ("D25", CRIMSON, "-"), ("HH14_MULTI", INDIGO, "-.")]:
        _plot_model_segments(ax, active_segs[mid], color=col, lw=2.0, linestyle=ls, zorder=5, label=B8_MODEL_LABELS[mid])
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", ncol=2)
    fig.text(0.5, 0.02, "Shows primary published fitting intervals only (no L06 inward extrapolation or S24 anticenter bridging).", ha="center", fontsize=7.6, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_08a_outer_disk_model_geometry.png"))

    # 8b. Outer-disk common-sample comparison (D25_HH14 n=53, D25_HH14_S24, L06_D25_S24)
    od_df = comp["outer_disk_comparison"]
    sub_od = od_df[od_df["common_set"].isin(["D25_HH14_10_20", "D25_HH14_S24_10_20", "L06_D25_S24_10_20"])].copy()
    fig = plt.figure(figsize=(FIG_W, 5.4), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Outer-Disk Paired Distance Changes on Identical Stars", "Fixed 10–20 kpc selection on Skowron distances · 95% paired bootstrap CI")
    ax = fig.add_axes([0.33, 0.16, 0.60, 0.69])
    ax.axvline(0.0, color=NAVY, linestyle="--", lw=1.2, zorder=1)
    labels_y = []
    for i, (_, r) in enumerate(sub_od.iterrows()):
        m_pc = r["median_paired_delta_r_kpc"] * 1000.0
        lo_pc = r["ci95_lo_kpc"] * 1000.0
        hi_pc = r["ci95_hi_kpc"] * 1000.0
        col = TEAL if hi_pc < 0 else (CRIMSON if lo_pc > 0 else "#475569")
        ax.plot([lo_pc, hi_pc], [i, i], color=col, lw=2.3)
        ax.scatter([m_pc], [i], s=65, color=col, edgecolor="white", lw=0.7, zorder=4)
        ax.text(hi_pc + 14, i, f"{m_pc:+.0f} pc (n={int(r['n_eligible'])})", va="center", fontsize=7.9, color=NAVY)
        short_set = {"D25_HH14_10_20": "Set1", "D25_HH14_S24_10_20": "Set2", "L06_D25_S24_10_20": "Set3"}[r["common_set"]]
        labels_y.append(f"[{short_set}] {r['model_id']}")
    ax.set_yticks(np.arange(len(sub_od)))
    ax.set_yticklabels(labels_y, fontsize=8.6, fontweight="bold", color=NAVY)
    ax.set_xlabel("Median paired change Δd (pc)", fontsize=9.8, fontweight="bold", color=SLATE)
    ax.set_xlim(min(-140, float(sub_od["ci95_lo_kpc"].min() * 1000.0) - 35), float(sub_od["ci95_hi_kpc"].max() * 1000.0) + 280)
    ax.grid(axis="x", color=GRID_LINE, linewidth=0.6)
    fig.text(0.5, 0.02, "Set1: D25∩HH14 (n=53, exact B7 benchmark) · Set2: D25∩HH14∩S24 · Set3: L06∩D25∩S24. Only within-set comparisons use identical stars.", ha="center", fontsize=7.4, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_08b_outer_disk_common_sample.png"))

    # 9. Spiral-arm connectivity (R19, X23, L26_NEW + 219 B5 masers)
    mas_path = base_dir / "outputs" / "experiment_b5" / "lin_2026_masers_galactocentric.csv"
    mas = pd.read_csv(mas_path) if mas_path.is_file() else pd.DataFrame()
    fig = plt.figure(figsize=(FIG_W, 5.8), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Global Spiral-Arm Connectivity & Far-Side Maser Constraints", "Comparing R19, X23, and L26_NEW against the 219-source B5 maser compilation")
    ax = fig.add_axes([0.12, 0.14, 0.76, 0.72])
    _setup_galactic_ax(ax, lim=15.0, ticks=[-15, -10, -5, 0, 5, 10, 15], circles=[5, 10, 15])
    if len(mas) and {"x_kpc", "y_kpc"}.issubset(mas.columns):
        ax.scatter(mas["x_kpc"], mas["y_kpc"], s=12, color="#64748B", alpha=0.45, label=f"B5 masers (n={len(mas)})", zorder=3)
        if {"origin", "is_far_side"}.issubset(mas.columns):
            nf = mas[(mas["origin"] == "Lin2026_Table1") & (mas["is_far_side"].astype(bool))]
            ax.scatter(nf["x_kpc"], nf["y_kpc"], s=52, color=CRIMSON, edgecolor="white", lw=0.7, label=f"7 new far-side masers (Lin 2026b)", zorder=6)
    _plot_model_segments(ax, active_segs["R19"], color=BLUE, lw=1.9, linestyle="--", zorder=4, label="Reid (2019)")
    _plot_model_segments(ax, active_segs["X23"], color=PURPLE, lw=1.9, linestyle="-", zorder=5, label="Xu (2023)")
    _plot_model_segments(ax, active_segs["L26_NEW"], color=CRIMSON, lw=1.6, linestyle="-.", zorder=5, label="Lin (2026a, New)")
    ax.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.92)
    fig.text(0.5, 0.02, "Note: Maser overlap with R19/X23 calibration catalogs precludes independent validation. Kong et al. (2025) uses Hi-GAL/ATLASGAL clumps (not masers).", ha="center", fontsize=7.4, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_09_spiral_arm_connectivity.png"))

    # 10a. Domain coverage heatmap (pairwise common support across 10 primary models)
    pw = comp["pairwise_support"]
    m10 = B8_PRIMARY_MODELS
    mat = np.zeros((len(m10), len(m10)), dtype=int)
    for i, m1 in enumerate(m10):
        for j, m2 in enumerate(m10):
            rr = pw[(pw["model_a"] == m1) & (pw["model_b"] == m2)]
            mat[i, j] = int(rr["n_common_joint"].iloc[0]) if len(rr) else 0
    fig = plt.figure(figsize=(FIG_W, 5.9), dpi=DPI, facecolor=BG_WHITE)
    _fig_header(fig, "Pairwise Common-Support Matrix (10 Primary Models)", "Number of B6 paired Cepheids jointly inside both models' fitting domains (max = 789)")
    ax = fig.add_axes([0.16, 0.16, 0.72, 0.69])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=789)
    for i in range(len(m10)):
        for j in range(len(m10)):
            val = mat[i, j]
            ax.text(j, i, str(val), ha="center", va="center", fontsize=7.5, fontweight="bold", color="white" if val > 420 else NAVY)
    ax.set_xticks(range(len(m10)))
    ax.set_yticks(range(len(m10)))
    ax.set_xticklabels(m10, fontsize=8.0, rotation=32, ha="right", fontweight="bold", color=NAVY)
    ax.set_yticklabels(m10, fontsize=8.0, fontweight="bold", color=NAVY)
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.025)
    cbar.set_label("Joint eligible Cepheids (N)", fontsize=9.0, color=SLATE)
    fig.text(0.5, 0.02, "Sparse off-diagonal cells (e.g., L06/S24 vs. TC93/CG21) show why global 10-model rankings are invalid without common-sample control.", ha="center", fontsize=7.5, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_10a_domain_coverage.png"))

    # 10b. Sensitivity analysis (r_sup sweep, lambda sweep, coord frame diff)
    sens = comp["sensitivity"]
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 4.1), dpi=DPI, facecolor=BG_WHITE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.22, wspace=0.33)
    _fig_header(fig, "Methodological Sensitivity Checks", "Support radius r_sup, score weight λ, and coordinate-frame harmonization")
    # Panel A: f_sup vs r_sup
    ax = axes[0]
    rs_df = sens[sens["test_type"] == "r_sup_kpc"]
    for mid in ["R19", "X23", "L26_NEW", "CG21", "D25", "TC93"]:
        s = rs_df[rs_df["model_id"] == mid]
        xs_r = [float(p.split("=")[1]) for p in s["parameter"]]
        ax.plot(xs_r, s["metric_value"], marker="o", ms=4, lw=1.6, label=mid, color=B8_MODEL_COLORS.get(mid, SLATE))
    ax.set_title("A. f_sup vs. r_sup", loc="left", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xlabel("Support radius r_sup (kpc)", fontsize=8.4, color=SLATE)
    ax.set_ylabel("f_sup (DR4, R≤15)", fontsize=8.4, color=SLATE)
    ax.grid(True, color=GRID_LINE, lw=0.55)
    ax.legend(fontsize=6.8, ncol=2)
    # Panel B: S vs lambda
    ax = axes[1]
    lm_df = sens[sens["test_type"] == "lambda_weight"]
    for mid in ["R19", "X23", "L26_NEW"]:
        s = lm_df[lm_df["model_id"] == mid]
        xs_l = [float(p.split("=")[1]) for p in s["parameter"]]
        ax.plot(xs_l, s["metric_value"], marker="s", ms=4, lw=1.8, label=mid, color=B8_MODEL_COLORS.get(mid, SLATE))
    ax.set_title("B. Score S vs. λ", loc="left", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xlabel("Coverage weight λ", fontsize=8.4, color=SLATE)
    ax.set_ylabel("S = δ_med + λ(1 − f_sup)", fontsize=8.4, color=SLATE)
    ax.grid(True, color=GRID_LINE, lw=0.55)
    ax.legend(fontsize=7.6)
    # Panel C: native vs harmonized median shift (pc)
    ax = axes[2]
    cf_df = sens[sens["test_type"] == "coord_frame"].sort_values("metric_value")
    vals_pc = cf_df["metric_value"].to_numpy(dtype=float) * 1000.0
    ax.barh(cf_df["model_id"], vals_pc, color=[CRIMSON if abs(v) > 40 else "#475569" for v in vals_pc])
    ax.axvline(0, color=NAVY, lw=0.9)
    ax.set_title("C. Native − harmonized", loc="left", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.set_xlabel("Median DR4 shift (pc)", fontsize=8.4, color=SLATE)
    ax.tick_params(axis="y", labelsize=7.4)
    ax.grid(axis="x", color=GRID_LINE, lw=0.55)
    fig.text(0.5, 0.025, "Note: Panel C flags models (e.g. L06) where native vs. harmonized R₀ shifts median distance by > 40 pc.", ha="center", fontsize=7.5, style="italic", color=MUTED_SLATE)
    saved.append(_save(fig, out_dir, "fig_b8_10b_sensitivity_analysis.png"))

    return saved

