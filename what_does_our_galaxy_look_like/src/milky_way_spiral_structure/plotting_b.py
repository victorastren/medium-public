"""Publication-quality Experiment B figures (observational tracers & model comparisons)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from .geometry import find_log_spiral_intersection, sample_segment_curve
from .models import MODEL_COLORS, SpiralSegment
from .plotting import (
    CARD_BORDER,
    DARK_SLATE,
    GRID_COLOR,
    MUTED_SLATE,
    NAVY,
    SLATE,
    _apply_rcparams,
    _draw_card_header,
    _draw_galactic_frame,
)

CEPHEID_COLOR = "#0f766e"
MASER_COLOR = "#be123c"
YOUNG_CEPHEID_COLOR = "#d97706"


def generate_fig_b1_spatial_coverage(
    masers: pd.DataFrame,
    cepheids: pd.DataFrame,
    out_path: Path,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Figure B1: Harmonized face-on distribution of masers and Q<5 young Cepheids + quadrant counts."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Spatial Coverage of Masers and Infrared Cepheids", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, f"Harmonized frame (R☉ = {solar_r:.3f} kpc): Xu+2023 masers and Skowron+2025 Cepheids (Q < 5)", fontsize=21.6, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.140
    card_h = 0.700

    c_disk = cepheids[cepheids["is_disk_valid"]]
    c_yng = c_disk[c_disk["is_age_lt100"] & c_disk["is_quality_q5"]]

    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", "Face-On Tracer Positions", "Complementary northern/southern coverage", badge_color=NAVY, subtitle_pt=20.0)
    ax_a = fig.add_axes([x0_a + 0.068, card_y + 0.088, card_w - 0.105, card_h - hbar_a - 0.112])
    _draw_galactic_frame(ax_a, lim=22.0, solar_r=solar_r)

    ax_a.scatter(c_disk["x_kpc"], c_disk["y_kpc"], s=6, color="#94a3b8", alpha=0.35, zorder=2, rasterized=True)
    ax_a.scatter(c_yng["x_kpc"], c_yng["y_kpc"], s=14, color=CEPHEID_COLOR, alpha=0.68, zorder=4, rasterized=True)
    ax_a.scatter(masers["x_kpc"], masers["y_kpc"], s=28, facecolor=MASER_COLOR, edgecolor="white", linewidth=0.35, alpha=0.92, zorder=6)
    ax_a.set_xlabel("X (kpc)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("Y (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)

    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "Counts by Galactic Quadrant", "Highlighting Q4 maser scarcity", badge_color=CEPHEID_COLOR)
    ax_b = fig.add_axes([x0_b + 0.075, card_y + 0.095, card_w - 0.102, card_h - hbar_b - 0.122])
    ax_b.set_facecolor("white")
    ax_b.grid(True, axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8)

    quads = [1, 2, 3, 4]
    m_cnt = [int((masers["quadrant"] == q).sum()) for q in quads]
    cy_cnt = [int((c_yng["quadrant"] == q).sum()) for q in quads]
    ca_cnt = [int((c_disk["quadrant"] == q).sum()) for q in quads]

    x_pos = np.arange(4)
    bw = 0.26
    ax_b.bar(x_pos - bw, m_cnt, width=bw, color=MASER_COLOR, alpha=0.92, label="Masers (all 204)")
    ax_b.bar(x_pos, cy_cnt, width=bw, color=CEPHEID_COLOR, alpha=0.92, label="Young Cepheids (<100 Myr, Q<5)")
    ax_b.bar(x_pos + bw, ca_cnt, width=bw, color="#64748b", alpha=0.72, label="All Cepheids (d ≤ 25 kpc)")
    for i in range(4):
        ax_b.text(i - bw, m_cnt[i] + 22, f"{m_cnt[i]}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=MASER_COLOR)
        ax_b.text(i, cy_cnt[i] + 22, f"{cy_cnt[i]}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=CEPHEID_COLOR)
        ax_b.text(i + bw, ca_cnt[i] + 22, f"{ca_cnt[i]}", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=DARK_SLATE)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(["Q1\n(0–90°)", "Q2\n(90–180°)", "Q3\n(180–270°)", "Q4\n(270–360°)"], fontsize=14.2, fontweight="bold", color=DARK_SLATE)
    ax_b.set_ylabel("Number of sources", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.set_ylim(0, max(ca_cnt) * 1.18)
    ax_b.tick_params(axis="y", labelsize=17.0)
    ax_b.legend(loc="upper left", fontsize=12.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=MASER_COLOR, markeredgecolor="white", markersize=9.5, label=f"Xu+2023 VLBI masers (N={len(masers)})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CEPHEID_COLOR, markersize=8.5, label=f"Skowron+2025 <100 Myr, Q<5 (N={len(c_yng)})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#94a3b8", markersize=7.5, label=f"All d≤25 kpc (N={len(c_disk)})"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, prop={"size": 13.6, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.2, handletextpad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_b2_uncertainties_and_vertical(
    masers: pd.DataFrame,
    cepheids: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure B2: Fractional distance uncertainties and vertical disk distribution vs distance."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Distance Precision and Vertical Disk Coverage", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Catalog-quoted fractional errors and heliocentric distance versus height Z", fontsize=23.2, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.135
    card_h = 0.705

    c_disk = cepheids[cepheids["is_disk_valid"]]
    c_yng = c_disk[c_disk["is_age_lt100"] & c_disk["is_quality_q5"]]

    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", "Fractional Distance Error", "Quoted catalog errors vs. 6% total", badge_color=MASER_COLOR, subtitle_pt=20.2)
    ax_a = fig.add_axes([x0_a + 0.072, card_y + 0.088, card_w - 0.098, card_h - hbar_a - 0.115])
    ax_a.set_facecolor("white")
    ax_a.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8)

    m_f = np.sort(100.0 * masers["frac_err_plx"].dropna().to_numpy())
    c_f = np.sort(100.0 * c_disk["frac_err_dist"].dropna().to_numpy())
    ax_a.plot(m_f, np.linspace(0, 100, m_f.size), color=MASER_COLOR, lw=3.0, label=f"Masers e_plx/plx (med={np.median(m_f):.1f}%)")
    ax_a.plot(c_f, np.linspace(0, 100, c_f.size), color=CEPHEID_COLOR, lw=3.0, label=f"Cepheids catalog e_d/d (med={np.median(c_f):.1f}%)")
    ax_a.axvline(6.0, color=YOUNG_CEPHEID_COLOR, lw=2.0, ls="--", label="Skowron+25 ~6% total accuracy")
    ax_a.axvline(20.0, color=SLATE, lw=1.6, ls=":", label="20% parallax-inversion threshold")
    ax_a.set_xlim(0, 35)
    ax_a.set_ylim(0, 102)
    ax_a.set_xlabel("Fractional uncertainty (%)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("Cumulative fraction (%)", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.tick_params(labelsize=17.0)
    ax_a.legend(loc="lower right", fontsize=12.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "Vertical Height vs. Distance", "Young Cepheids hug the disk plane", badge_color=CEPHEID_COLOR, subtitle_pt=20.2)
    ax_b = fig.add_axes([x0_b + 0.072, card_y + 0.088, card_w - 0.098, card_h - hbar_b - 0.115])
    ax_b.set_facecolor("white")
    ax_b.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8)

    ax_b.axhline(0.0, color=NAVY, lw=1.0, ls=":", alpha=0.8)
    ax_b.scatter(c_disk["dist_kpc"], c_disk["z_kpc"], s=6, color="#94a3b8", alpha=0.35, label="All Cepheids (d ≤ 25 kpc)", rasterized=True)
    ax_b.scatter(c_yng["dist_kpc"], c_yng["z_kpc"], s=14, color=CEPHEID_COLOR, alpha=0.72, label="Young Cepheids (<100 Myr, Q<5)", rasterized=True)
    ax_b.scatter(masers["dist_kpc"], masers["z_kpc"], s=22, color=MASER_COLOR, alpha=0.85, label="VLBI masers")
    ax_b.set_xlim(0, 25)
    ax_b.set_ylim(-3.2, 3.2)
    ax_b.set_xlabel("Heliocentric distance d (kpc)", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.set_ylabel("Vertical height Z (kpc)", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.tick_params(labelsize=17.0)
    ax_b.legend(loc="lower left", fontsize=12.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    n_beyond = int((~cepheids["is_disk_valid"]).sum())
    fig.text(
        0.5,
        0.042,
        f"Note: {n_beyond} Skowron+2025 Cepheids lie beyond the adopted 25 kpc distance limit (max 180.9 kpc, OGLE-GD-CEP-1755).\n"
        "Catalog-quoted e_Dist/Dist (~4.0% median) excludes systematic calibration terms captured by the ~6% total accuracy estimate.",
        fontsize=13.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_b3_nearest_arm_comparison(
    dists_df: pd.DataFrame,
    quad_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure B3: Matched-domain nearest-arm CDFs (Q1, Q<5) and quadrant medians."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Nearest-Arm Distances: Young Cepheids (<100 Myr, Q < 5)", fontsize=29.0, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Matched Q1 comparison shows no decisive preference between R19 and X23 fitted segments", fontsize=21.2, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.140
    card_h = 0.700

    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", r"Matched Q1 Domain ($N=421$)", "R19 vs. X23 on identical stars", badge_color=MODEL_COLORS["R19"], subtitle_pt=20.2)
    ax_a = fig.add_axes([x0_a + 0.072, card_y + 0.088, card_w - 0.098, card_h - hbar_a - 0.115])
    ax_a.set_facecolor("white")
    ax_a.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8)

    yng_q1 = dists_df[(dists_df["sample"] == "cepheids_age_lt100_q5") & (dists_df["quadrant"] == 1)]
    for col, lbl, color, ls in (
        ("d_R19_kpc", "R19 fitted (Q1, Q<5)", MODEL_COLORS["R19"], "-"),
        ("d_X23_kpc", "X23 maser (Q1, Q<5)", MODEL_COLORS["X23"], "--"),
    ):
        vals = np.sort(yng_q1[col].dropna().to_numpy())
        ax_a.plot(vals, np.linspace(0, 100, vals.size), color=color, lw=3.1, ls=ls, label=f"{lbl} (med={np.median(vals)*1e3:.0f} pc)")
    ax_a.axvline(0.5, color=SLATE, lw=1.4, ls=":", alpha=0.85, label="500 pc threshold (53.7% each)")
    ax_a.set_xlim(0, 2.0)
    ax_a.set_ylim(0, 102)
    ax_a.set_xlabel(r"Nearest-arm distance $d_i$ (kpc)", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("Cumulative fraction (%)", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.tick_params(labelsize=17.0)
    ax_a.legend(loc="lower right", fontsize=12.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "Median Distance by Quadrant", "R19 vs. X23 (Q < 5, N = 983)", badge_color=MODEL_COLORS["X23"], subtitle_pt=20.2)
    ax_b = fig.add_axes([x0_b + 0.072, card_y + 0.095, card_w - 0.098, card_h - hbar_b - 0.122])
    ax_b.set_facecolor("white")
    ax_b.grid(True, axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8)

    sub = quad_df[quad_df["sample"] == "cepheids_age_lt100_q5"].sort_values("quadrant")
    x_pos = np.arange(len(sub))
    bw = 0.34
    ax_b.bar(x_pos - bw / 2, sub["median_d_R19_kpc"], width=bw, color=MODEL_COLORS["R19"], alpha=0.92, label="R19 fitted")
    ax_b.bar(x_pos + bw / 2, sub["median_d_X23_kpc"], width=bw, color=MODEL_COLORS["X23"], alpha=0.90, label="X23 maser")
    for i, (_, row) in enumerate(sub.iterrows()):
        ax_b.text(i - bw / 2, row["median_d_R19_kpc"] + 0.04, f"{row['median_d_R19_kpc']:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=NAVY)
        ax_b.text(i + bw / 2, row["median_d_X23_kpc"] + 0.04, f"{row['median_d_X23_kpc']:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=NAVY)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"Q{int(r.quadrant)}\n(N={int(r.n_stars)})" for _, r in sub.iterrows()], fontsize=13.8, fontweight="bold", color=DARK_SLATE)
    ax_b.set_ylabel("Median distance (kpc)", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.set_ylim(0, max(float(sub[["median_d_R19_kpc", "median_d_X23_kpc"]].to_numpy().max()) * 1.25, 1.0))
    ax_b.tick_params(axis="y", labelsize=17.0)
    ax_b.legend(loc="upper left", fontsize=14.0, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    fig.text(
        0.5,
        0.042,
        "Comparison uses Table 2 fitted segments only (R19 total length 68.1 kpc, X23 76.2 kpc), not extended morphological networks.\n"
        "Large Q4 medians reflect absent R19/X23 fitted coverage; D25 is omitted here because it was fitted on Skowron+2025 Cepheids.",
        fontsize=13.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_b4_discrimination_map(
    models: dict[str, list[SpiralSegment]],
    cepheids: pd.DataFrame,
    out_path: Path,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Figure B4: Observed tracer density (with colorbar) + 1.5 kpc bifurcation gap & LOS error bar."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Where Do Observations Constrain Spiral Morphology?", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Observed young-Cepheid density (<100 Myr, Q < 5) versus 6% line-of-sight uncertainty", fontsize=21.6, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.140
    card_h = 0.700

    c_yng = cepheids[cepheids["is_disk_valid"] & cepheids["is_age_lt100"] & cepheids["is_quality_q5"]]
    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    inter = find_log_spiral_intersection(x23_map["X23_maser_Perseus"], x23_map["X23_maser_Sagittarius"])
    dy_x23 = solar_r - x23_map["X23_maser_Perseus"].native_solar_radius_kpc
    inter_x, inter_y = inter["x_kpc"], inter["y_kpc"] + dy_x23

    # Panel A: Gaussian-smoothed observed tracer density (sigma = 0.5 kpc) in stars kpc^-2
    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", "Observed Tracer Density", "σ = 0.5 kpc kernel (no completeness corr.)", badge_color=CEPHEID_COLOR, subtitle_pt=19.0)
    ax_a = fig.add_axes([x0_a + 0.062, card_y + 0.088, card_w - 0.145, card_h - hbar_a - 0.112])
    _draw_galactic_frame(ax_a, lim=16.0, solar_r=solar_r)

    bin_w = 0.2
    edges = np.linspace(-16.0, 16.0, int(32.0 / bin_w) + 1)
    H, _, _ = np.histogram2d(c_yng["x_kpc"], c_yng["y_kpc"], bins=[edges, edges])
    density_kpc2 = gaussian_filter(H.T / (bin_w ** 2), sigma=0.5 / bin_w)
    im = ax_a.imshow(density_kpc2, extent=[-16, 16, -16, 16], origin="lower", cmap="YlGnBu", alpha=0.88, zorder=0)
    cax = fig.add_axes([x0_a + card_w - 0.072, card_y + 0.118, 0.015, card_h - hbar_a - 0.172])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"stars kpc$^{-2}$", fontsize=12.8, fontweight="bold", color=SLATE)
    cb.ax.tick_params(labelsize=11.5)

    for key, col, ls in (("R19_fitted", MODEL_COLORS["R19"], "-"), ("X23_maser", MODEL_COLORS["X23"], "--"), ("D25_fitted", MODEL_COLORS["D25"], "-")):
        for seg in models[key]:
            c = sample_segment_curve(seg, step_deg=0.15, max_spacing_kpc=0.05, frame_mode="harmonized", target_solar_radius_kpc=solar_r)
            ax_a.plot(c["x_kpc"], c["y_kpc"], color=col, lw=2.3, ls=ls, zorder=5)
    ax_a.add_patch(patches.Circle((inter_x, inter_y), 1.5, fill=False, edgecolor=MODEL_COLORS["X23"], lw=1.6, ls=":", zorder=10))
    ax_a.scatter([inter_x], [inter_y], marker="D", s=85, facecolor="white", edgecolor=MODEL_COLORS["X23"], lw=2.0, zorder=12)
    ax_a.set_xlabel("X (kpc)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("Y (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)

    # Panel B: 6% LOS uncertainty contours + 1.5 kpc circle + explicit LOS error bar
    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "Distance Uncertainty Horizon", r"$\sigma_d = 0.06 \times d$ & 1.5 kpc search zone", badge_color=YOUNG_CEPHEID_COLOR, subtitle_pt=19.6)
    ax_b = fig.add_axes([x0_b + 0.068, card_y + 0.088, card_w - 0.105, card_h - hbar_b - 0.112])
    _draw_galactic_frame(ax_b, lim=16.0, solar_r=solar_r)

    gx, gy = np.meshgrid(np.linspace(-16, 16, 160), np.linspace(-16, 16, 160))
    d_grid = np.hypot(gx, solar_r - gy)
    sig_grid = 0.06 * d_grid
    ax_b.contourf(gx, gy, sig_grid, levels=[0, 0.3, 0.5, 0.8, 1.2, 2.0], cmap="OrRd", alpha=0.55, zorder=0)
    cs = ax_b.contour(gx, gy, sig_grid, levels=[0.3, 0.5, 0.8], colors="#7c2d12", linewidths=1.3, linestyles="--", zorder=2)
    ax_b.clabel(cs, fmt=lambda v: f"±{v:.1f} kpc", fontsize=10.8, inline=True)
    ax_b.scatter(c_yng["x_kpc"], c_yng["y_kpc"], s=7, color=NAVY, alpha=0.35, zorder=3, rasterized=True)

    # 1.5 kpc search circle & explicit LOS +/- 0.83 kpc error bar from Sun
    ax_b.add_patch(patches.Circle((inter_x, inter_y), 1.5, fill=False, edgecolor=MODEL_COLORS["X23"], lw=1.9, ls="--", zorder=9))
    d_los = float(np.hypot(inter_x, solar_r - inter_y))
    ux, uy = inter_x / d_los, (inter_y - solar_r) / d_los
    sig_los = 0.06 * d_los
    ax_b.plot([inter_x - sig_los * ux, inter_x + sig_los * ux], [inter_y - sig_los * uy, inter_y + sig_los * uy], color=MODEL_COLORS["X23"], lw=3.2, zorder=11)
    ax_b.scatter([inter_x], [inter_y], marker="D", s=95, facecolor="white", edgecolor=MODEL_COLORS["X23"], lw=2.2, zorder=12)
    ax_b.annotate(
        f"X23 P–S (0 Q<5 in 1.5 kpc)\nLOS σ_d ≈ ±{sig_los:.2f} kpc",
        xy=(inter_x, inter_y),
        xytext=(inter_x + 2.0, inter_y - 4.0),
        fontsize=11.4,
        fontweight="bold",
        color=MODEL_COLORS["X23"],
        arrowprops=dict(arrowstyle="->", color=MODEL_COLORS["X23"], lw=1.4),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=MODEL_COLORS["X23"], alpha=0.92),
        zorder=13,
    )
    ax_b.set_xlabel("X (kpc)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.set_ylabel("Y (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)

    handles = [
        Line2D([0], [0], color=MODEL_COLORS["R19"], lw=3.0, ls="-", label="R19 fitted"),
        Line2D([0], [0], color=MODEL_COLORS["X23"], lw=3.0, ls="--", label="X23 maser"),
        Line2D([0], [0], color=MODEL_COLORS["D25"], lw=3.0, ls="-", label="D25 Cepheid ridge"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=MODEL_COLORS["X23"], markeredgewidth=2.0, markersize=8.0, label="X23 P–S & 1.5 kpc zone"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=False, prop={"size": 14.4, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_b5_smoothing_sensitivity(
    models: dict[str, list[SpiralSegment]],
    cepheids: pd.DataFrame,
    out_path: Path,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Figure B5: Observed young-Cepheid density ridges across smoothing scales 0.25, 0.5, 1.0 kpc."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Smoothing-Scale Sensitivity of Observed Tracer Density", fontsize=29.0, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Skowron+2025 young Cepheids (<100 Myr, Q < 5, N = 983) — no completeness correction", fontsize=22.2, style="italic", color=MUTED_SLATE, ha="center", va="center")

    c_yng = cepheids[cepheids["is_disk_valid"] & cepheids["is_age_lt100"] & cepheids["is_quality_q5"]]
    n_in_box = int(((c_yng["x_kpc"].abs() <= 16.0) & (c_yng["y_kpc"].abs() <= 16.0)).sum())
    bin_w = 0.2
    edges = np.linspace(-16.0, 16.0, int(32.0 / bin_w) + 1)
    H, _, _ = np.histogram2d(c_yng["x_kpc"], c_yng["y_kpc"], bins=[edges, edges])
    raw_density = H.T / (bin_w ** 2)

    margin_x = 0.025
    gap_x = 0.022
    card_w = (1.0 - 2 * margin_x - 2 * gap_x) / 3.0
    card_y = 0.155
    card_h = 0.685

    for idx, (badge, sigma_kpc, subtitle) in enumerate(
        (("A", 0.25, "Fine"), ("B", 0.50, "Medium"), ("C", 1.00, "Broad"))
    ):
        x0 = margin_x + idx * (card_w + gap_x)
        dens = gaussian_filter(raw_density, sigma=sigma_kpc / bin_w)
        peak = float(np.max(dens))
        panel_sub = f"{subtitle} (max {peak:.1f} kpc⁻²)"
        hbar_h = _draw_card_header(fig, x0, card_y, card_w, card_h, badge, f"σ = {sigma_kpc:.2f} kpc", panel_sub, badge_color=CEPHEID_COLOR, title_pt=22.0, subtitle_pt=17.4)
        ax = fig.add_axes([x0 + 0.042, card_y + 0.088, card_w - 0.056, card_h - hbar_h - 0.112])
        _draw_galactic_frame(ax, lim=16.0, solar_r=solar_r)
        ax.imshow(dens, extent=[-16, 16, -16, 16], origin="lower", cmap="YlGnBu", alpha=0.88, zorder=0)
        for key, col, ls in (("R19_fitted", MODEL_COLORS["R19"], "-"), ("X23_maser", MODEL_COLORS["X23"], "--"), ("D25_fitted", MODEL_COLORS["D25"], "-")):
            for seg in models[key]:
                c = sample_segment_curve(seg, step_deg=0.15, max_spacing_kpc=0.05, frame_mode="harmonized", target_solar_radius_kpc=solar_r)
                ax.plot(c["x_kpc"], c["y_kpc"], color=col, lw=1.9, ls=ls, zorder=5)
        ax.set_xlabel("X (kpc)", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=6)
        if idx == 0:
            ax.set_ylabel("Y (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=4)
        else:
            ax.set_yticklabels([])

    handles = [
        Line2D([0], [0], color=MODEL_COLORS["R19"], lw=3.0, ls="-", label="R19 fitted"),
        Line2D([0], [0], color=MODEL_COLORS["X23"], lw=3.0, ls="--", label="X23 maser"),
        Line2D([0], [0], color=MODEL_COLORS["D25"], lw=3.0, ls="-", label="D25 Cepheid ridge"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.058), ncol=3, frameon=False, prop={"size": 16.0, "weight": "bold"}, labelcolor=NAVY, columnspacing=2.0)
    fig.text(
        0.5,
        0.025,
        f"Independently normalized color scales to aid morphological comparison (stars kpc⁻²); {n_in_box} of {len(c_yng)} selected Cepheids fall inside [−16, +16] kpc.",
        fontsize=13.6,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
