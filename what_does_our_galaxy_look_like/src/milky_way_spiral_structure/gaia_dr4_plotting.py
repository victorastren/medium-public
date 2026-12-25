"""Diagnostic PNG plotting suite for Experiment B6 (all 7 required figures).

Follows the project palette, card chrome, and crisp typography hierarchy.
Generates PNG only per workspace rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from .models import MODEL_COLORS

BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CIRCLE = "#D4DCE6"
GOLD = "#F5B700"
TEAL = "#0F766E"
ORANGE = "#D97706"
CRIMSON = "#B91C1C"
BLUE = MODEL_COLORS["R19"]
MAGENTA = MODEL_COLORS["X23"]


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", color=GRID_CIRCLE, lw=0.75, zorder=0)
    ax.tick_params(labelsize=9.8, colors=NAVY)
    for sp in ax.spines.values():
        sp.set_edgecolor("#343A40")
        sp.set_linewidth(0.95)


def generate_fig_b6_01_crossmatch_coverage(
    df_young: pd.DataFrame,
    df_primary: pd.DataFrame,
    df_sel: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.4), dpi=230, facecolor=BG_WHITE)
    fig.suptitle("Experiment B6.1: Skowron (2025) → Gaia DR4 Cross-Match & Retention", fontsize=15.0, fontweight="bold", color=NAVY, y=0.965)

    # Panel A: Retention bar by quadrant
    qs = [1, 2, 3, 4]
    tot = [int((df_young["quadrant"] == q).sum()) for q in qs]
    kept = [int((df_primary["quadrant"] == q).sum()) for q in qs]
    x = np.arange(4)
    _style_ax(ax1)
    ax1.bar(x - 0.19, tot, width=0.36, color="#CBD5E1", edgecolor=SLATE, lw=0.7, label="Skowron young (N=983)")
    ax1.bar(x + 0.19, kept, width=0.36, color=TEAL, edgecolor=NAVY, lw=0.7, label=f"B6 primary (N={len(df_primary)})")
    for i, (t, k) in enumerate(zip(tot, kept)):
        ax1.text(i + 0.19, k + 8, f"{100*k/t:.0f}%" if t else "—", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Q{q}" for q in qs], fontweight="bold")
    ax1.set_ylabel("Number of Cepheids", fontsize=11.0, fontweight="bold", color=SLATE)
    ax1.set_title("A. Retention by Galactic quadrant", fontsize=11.8, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(frameon=False, fontsize=9.2)

    # Panel B: Face-on map of matched vs unmatched young Cepheids
    _style_ax(ax2)
    matched_ids = set(df_primary["ID"])
    lost = df_young[~df_young["ID"].isin(matched_ids)]
    kept_df = df_young[df_young["ID"].isin(matched_ids)]
    for rad in (5, 10, 15, 20):
        ax2.add_patch(patches.Circle((0, 0), rad, fill=False, edgecolor=GRID_CIRCLE, lw=0.8, ls=":"))
    ax2.axhline(solar_r, color="#94A3B8", lw=0.8, ls="--", alpha=0.7)
    ax2.axvline(0.0, color="#94A3B8", lw=0.8, ls="--", alpha=0.7)
    ax2.scatter(kept_df["x_kpc"], kept_df["y_kpc"], s=14, color=TEAL, alpha=0.70, label=f"Matched (N={len(kept_df)})")
    ax2.scatter(lost["x_kpc"], lost["y_kpc"], s=20, marker="x", color=CRIMSON, lw=1.0, label=f"Excluded/unmatched (N={len(lost)})")
    ax2.scatter([0], [solar_r], s=36, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=0.9, zorder=10)
    ax2.scatter([0], [0], s=48, marker="+", color=NAVY, lw=1.6, zorder=10)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-22, 22)
    ax2.set_ylim(-18, 24)
    ax2.set_xlabel("X (kpc)", fontsize=11.0, fontweight="bold", color=SLATE)
    ax2.set_ylabel("Y (kpc)", fontsize=11.0, fontweight="bold", color=SLATE)
    ax2.set_title("B. Spatial distribution (Skowron coords)", fontsize=11.8, fontweight="bold", color=NAVY, pad=8)
    ax2.legend(frameon=False, fontsize=8.8, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b6_02_distance_comparison(
    df_p: pd.DataFrame,
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    d_s25 = df_p["dist_kpc"].to_numpy(dtype=float)
    d_dr4 = df_p["d_dr4_kpc"].to_numpy(dtype=float)
    pct = 100.0 * (d_dr4 - d_s25) / d_s25
    is_sos = (df_p["feh_flag"] == "sos").to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.3), dpi=230, facecolor=BG_WHITE)
    fig.suptitle(
        f"Experiment B6.2: Gaia DR4 PWZ vs. Skowron (2025) Distances (N = {len(df_p)})",
        fontsize=14.6, fontweight="bold", color=NAVY, y=0.965,
    )

    _style_ax(ax1)
    lim = max(25.0, float(np.nanpercentile(np.r_[d_s25, d_dr4], 99.5)) * 1.05)
    ax1.plot([0, lim], [0, lim], color=NAVY, lw=1.2, ls="--", label="1:1 identity")
    ax1.scatter(d_s25[~is_sos], d_dr4[~is_sos], s=14, color=BLUE, alpha=0.62, label=f"Gradient [Fe/H] (N={(~is_sos).sum()})")
    ax1.scatter(d_s25[is_sos], d_dr4[is_sos], s=16, color=ORANGE, alpha=0.78, label=f"SOS [Fe/H] (N={is_sos.sum()})")
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("Skowron (2025) distance (kpc)", fontsize=10.8, fontweight="bold", color=SLATE)
    ax1.set_ylabel("DR4 recalculated distance (kpc)", fontsize=10.8, fontweight="bold", color=SLATE)
    ax1.set_title("A. Direct distance comparison", fontsize=11.6, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left")

    _style_ax(ax2)
    ax2.hist(np.clip(pct, -45, 45), bins=42, color=TEAL, edgecolor="white", alpha=0.85, lw=0.45)
    ax2.axvline(0.0, color=NAVY, lw=1.2, ls="--")
    ax2.axvline(summary["median_pct_diff"], color=CRIMSON, lw=1.7, label=f"Median: {summary['median_pct_diff']:+.2f}%")
    ax2.axvspan(summary["pct_diff_p16"], summary["pct_diff_p84"], color=ORANGE, alpha=0.18, label=f"16–84%: [{summary['pct_diff_p16']:+.1f}, {summary['pct_diff_p84']:+.1f}]%")
    ax2.set_xlabel("100 × (d_DR4 − d_S25) / d_S25 (%; clipped at ±45%)", fontsize=10.5, fontweight="bold", color=SLATE)
    ax2.set_ylabel("Number of Cepheids", fontsize=10.8, fontweight="bold", color=SLATE)
    ax2.set_title("B. Fractional difference distribution", fontsize=11.6, fontweight="bold", color=NAVY, pad=8)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper left")
    ax2.text(
        0.97, 0.72,
        f"≤5%: {100*summary['frac_within_5pct']:.1f}%\n≤10%: {100*summary['frac_within_10pct']:.1f}%\n≤20%: {100*summary['frac_within_20pct']:.1f}%\nNMAD: {summary['robust_sigma_pct']:.1f}%",
        transform=ax2.transAxes, ha="right", va="top", fontsize=9.0, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.8),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b6_03_distance_systematics(df_p: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    pct = 100.0 * (df_p["d_dr4_kpc"] - df_p["dist_kpc"]) / df_p["dist_kpc"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), dpi=220, facecolor=BG_WHITE)
    fig.suptitle("Experiment B6.3: Fractional Distance Differences vs. Stellar Properties", fontsize=14.8, fontweight="bold", color=NAVY, y=0.968)

    specs = [
        (axes[0, 0], df_p["dist_kpc"], "Skowron distance (kpc)", "A. vs. Heliocentric distance", TEAL),
        (axes[0, 1], df_p["color_excess_mag"], "Color excess E(BP − RP) (mag)", "B. vs. Interstellar extinction", ORANGE),
        (axes[1, 0], np.log10(df_p["p_f_dr4_days"]), "log10(P_F / days)", "C. vs. Fundamentalized period", BLUE),
        (axes[1, 1], df_p["feh_med_dex"], "Adopted [Fe/H] (dex)", "D. vs. Metallicity", MAGENTA),
    ]
    for ax, xv, xl, ttl, col in specs:
        _style_ax(ax)
        xv = np.asarray(xv, dtype=float)
        yv = np.asarray(pct, dtype=float)
        ok = np.isfinite(xv) & np.isfinite(yv)
        ax.axhline(0.0, color=NAVY, lw=1.0, ls="--", zorder=1)
        ax.scatter(xv[ok], np.clip(yv[ok], -45, 45), s=11, color=col, alpha=0.48, zorder=2)
        # Binned medians
        if ok.sum() > 30:
            qs = np.nanpercentile(xv[ok], np.linspace(5, 95, 9))
            bx, by = [], []
            for a, b in zip(qs[:-1], qs[1:]):
                m = ok & (xv >= a) & (xv <= b)
                if m.sum() >= 5:
                    bx.append(float(np.median(xv[m])))
                    by.append(float(np.median(yv[m])))
            if bx:
                ax.plot(bx, by, "-o", color=NAVY, lw=1.8, markersize=4.8, zorder=4, label="Binned median")
        ax.set_ylim(-45, 45)
        ax.set_xlabel(xl, fontsize=10.4, fontweight="bold", color=SLATE)
        ax.set_ylabel("δ_d (%)", fontsize=10.4, fontweight="bold", color=SLATE)
        ax.set_title(ttl, fontsize=11.2, fontweight="bold", color=NAVY, pad=6)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b6_04_parallax_validation(
    df_p: pd.DataFrame,
    plx_val: pd.DataFrame,
    epsilon_mas: float,
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    plx = pd.to_numeric(df_p["parallax"], errors="coerce").to_numpy(dtype=float)
    e_plx = pd.to_numeric(df_p["parallax_error"], errors="coerce").to_numpy(dtype=float)
    bias = pd.to_numeric(df_p["tentative_parallax_bias"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    plx_phot = 1.0 / df_p["d_dr4_kpc"].to_numpy(dtype=float)
    resid_uas = 1000.0 * (plx - bias + epsilon_mas - plx_phot)
    gmag = pd.to_numeric(df_p["int_average_g"], errors="coerce").to_numpy(dtype=float)
    f20 = np.isfinite(plx) & (plx > 0) & (e_plx / plx < 0.20) & np.isfinite(resid_uas)
    f10 = f20 & (e_plx / plx < 0.10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.1), dpi=230, facecolor=BG_WHITE)
    fig.suptitle("Experiment B6.4: Photometric vs. Bias-Corrected DR4 Parallaxes", fontsize=14.6, fontweight="bold", color=NAVY, y=0.965)

    _style_ax(ax1)
    ax1.axhline(0.0, color=NAVY, lw=1.1, ls="--")
    ax1.scatter(gmag[f20], np.clip(resid_uas[f20], -180, 180), s=13, color=BLUE, alpha=0.55, label=f"σϖ/ϖ < 20% (N={f20.sum()})")
    ax1.scatter(gmag[f10], np.clip(resid_uas[f10], -180, 180), s=16, color=ORANGE, alpha=0.75, label=f"σϖ/ϖ < 10% (N={f10.sum()})")
    ax1.set_ylim(-180, 180)
    ax1.set_xlabel("Intensity-averaged G (mag)", fontsize=10.6, fontweight="bold", color=SLATE)
    ax1.set_ylabel("Δϖ = ϖ_DR4 − ϖ_bias + ε − ϖ_phot (μas)", fontsize=10.2, fontweight="bold", color=SLATE)
    ax1.set_title("A. Parallax residual vs. G magnitude", fontsize=11.4, fontweight="bold", color=NAVY, pad=7)
    ax1.legend(frameon=False, fontsize=8.8)

    _style_ax(ax2)
    if f20.sum() > 5:
        ax2.hist(np.clip(resid_uas[f20], -160, 160), bins=36, color=BLUE, alpha=0.45, edgecolor="white", label="σϖ/ϖ < 20%")
    if f10.sum() > 5:
        ax2.hist(np.clip(resid_uas[f10], -160, 160), bins=36, color=ORANGE, alpha=0.72, edgecolor="white", label="σϖ/ϖ < 10%")
    ax2.axvline(0.0, color=NAVY, lw=1.2, ls="--")
    row10 = plx_val[plx_val["subset"] == "plx_err_lt_10pct"]
    if not row10.empty and row10["n"].iloc[0] > 0:
        r = row10.iloc[0]
        ax2.text(
            0.97, 0.92,
            f"σϖ/ϖ < 10%:\nN = {int(r['n'])}\nmed = {r['median_resid_uas']:+.1f} μas\nNMAD = {r['nmad_resid_uas']:.1f} μas",
            transform=ax2.transAxes, ha="right", va="top", fontsize=9.0, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.8),
        )
    ax2.set_xlabel("Δϖ (μas)", fontsize=10.6, fontweight="bold", color=SLATE)
    ax2.set_ylabel("Number of Cepheids", fontsize=10.6, fontweight="bold", color=SLATE)
    ax2.set_title("B. Residual distribution (not fully independent)", fontsize=11.4, fontweight="bold", color=NAVY, pad=7)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b6_05_spatial_displacements(df_disp: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.5), dpi=230, facecolor=BG_WHITE)
    fig.suptitle(f"Experiment B6.5: Face-On Spatial Displacements (N = {len(df_disp)}, R☉ = 8.122 kpc)", fontsize=14.6, fontweight="bold", color=NAVY, y=0.965)

    for ax, ttl in [(ax1, "A. Skowron (S25) → DR4 position shifts"), (ax2, "B. Displacement magnitude ΔR_plane")]:
        _style_ax(ax)
        for rad in (5, 10, 15, 20):
            ax.add_patch(patches.Circle((0, 0), rad, fill=False, edgecolor=GRID_CIRCLE, lw=0.8, ls=":"))
        ax.axhline(solar_r, color="#94A3B8", lw=0.8, ls="--", alpha=0.7)
        ax.axvline(0.0, color="#94A3B8", lw=0.8, ls="--", alpha=0.7)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-22, 22)
        ax.set_ylim(-18, 24)
        ax.set_xlabel("X (kpc)", fontsize=10.8, fontweight="bold", color=SLATE)
        ax.set_title(ttl, fontsize=11.4, fontweight="bold", color=NAVY, pad=7)

    ax1.set_ylabel("Y (kpc)", fontsize=10.8, fontweight="bold", color=SLATE)
    for _, r in df_disp.iterrows():
        col = CRIMSON if r["delta_r_plane_kpc"] > 1.0 else (ORANGE if r["delta_r_plane_kpc"] > 0.5 else "#64748B")
        ax1.plot([r["x_s25_kpc"], r["x_dr4_kpc"]], [r["y_s25_kpc"], r["y_dr4_kpc"]], color=col, lw=0.65, alpha=0.55)
    ax1.scatter(df_disp["x_s25_kpc"], df_disp["y_s25_kpc"], s=8, color=BLUE, alpha=0.65, label="Skowron (2025)")
    ax1.scatter(df_disp["x_dr4_kpc"], df_disp["y_dr4_kpc"], s=8, color=ORANGE, alpha=0.75, label="DR4 recalculated")
    ax1.scatter([0], [solar_r], s=36, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=0.9, zorder=10)
    ax1.scatter([0], [0], s=48, marker="+", color=NAVY, lw=1.6, zorder=10)
    ax1.legend(frameon=False, fontsize=8.8, loc="lower left")

    sc = ax2.scatter(
        df_disp["x_dr4_kpc"], df_disp["y_dr4_kpc"],
        c=np.clip(df_disp["delta_r_plane_kpc"], 0, 2.5), cmap="viridis",
        s=15, alpha=0.85, edgecolor="none", vmin=0.0, vmax=2.5,
    )
    ax2.scatter([0], [solar_r], s=36, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=0.9, zorder=10)
    ax2.scatter([0], [0], s=48, marker="+", color=NAVY, lw=1.6, zorder=10)
    ax2.set_yticklabels([])
    cb = fig.colorbar(sc, ax=ax2, fraction=0.045, pad=0.03)
    cb.set_label("ΔR_plane (kpc)", fontsize=10.0, fontweight="bold", color=SLATE)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b6_06_density_comparison(df_disp: pd.DataFrame, out_path: Path, sigma_kpc: float = 0.5) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    lim = 16.0
    bins = np.linspace(-lim, lim, 129)
    step = bins[1] - bins[0]
    area = step * step
    sig_pix = sigma_kpc / step

    h_s25, _, _ = np.histogram2d(df_disp["x_s25_kpc"], df_disp["y_s25_kpc"], bins=[bins, bins])
    h_dr4, _, _ = np.histogram2d(df_disp["x_dr4_kpc"], df_disp["y_dr4_kpc"], bins=[bins, bins])
    z_s25 = gaussian_filter(h_s25.T / area, sigma=sig_pix)
    z_dr4 = gaussian_filter(h_dr4.T / area, sigma=sig_pix)
    z_diff = z_dr4 - z_s25
    vmax = float(max(z_s25.max(), z_dr4.max()))
    dmax = float(np.max(np.abs(z_diff)))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.9), dpi=220, facecolor=BG_WHITE)
    fig.suptitle(f"Experiment B6.6: Matched-Sample Stellar Density (σ = {sigma_kpc:.2f} kpc, identical grid & scale)", fontsize=14.0, fontweight="bold", color=NAVY, y=0.965)
    ext = [-lim, lim, -lim, lim]
    for ax, arr, ttl, cmap, lo, hi in [
        (axes[0], z_s25, "A. Skowron (2025) density", "magma", 0, vmax),
        (axes[1], z_dr4, "B. DR4 recalculated density", "magma", 0, vmax),
        (axes[2], z_diff, "C. Difference (DR4 − S25)", "RdBu_r", -dmax, dmax),
    ]:
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi, aspect="equal")
        ax.scatter([0], [DEFAULT_COMPARISON_SOLAR_RADIUS_KPC], s=26, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=0.8)
        ax.scatter([0], [0], s=36, marker="+", color="white" if cmap == "magma" else NAVY, lw=1.4)
        ax.set_xlabel("X (kpc)", fontsize=10.2, fontweight="bold", color=SLATE)
        ax.set_title(ttl, fontsize=11.0, fontweight="bold", color=NAVY, pad=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8.5)
    axes[0].set_ylabel("Y (kpc)", fontsize=10.2, fontweight="bold", color=SLATE)
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])

    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b6_07_selection_sensitivity(df_sens: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.2), dpi=230, facecolor=BG_WHITE)
    fig.suptitle("Experiment B6.7: Sensitivity to Quality, Extinction & Age Cuts", fontsize=14.6, fontweight="bold", color=NAVY, y=0.965)

    y = np.arange(len(df_sens))[::-1]
    _style_ax(ax1)
    ax1.axvline(0.0, color=NAVY, lw=1.0, ls="--")
    ax1.errorbar(
        df_sens["median_pct_diff"], y,
        xerr=[
            df_sens["median_pct_diff"] - df_sens["median_pct_diff_ci_lo"],
            df_sens["median_pct_diff_ci_hi"] - df_sens["median_pct_diff"],
        ],
        fmt="o", color=TEAL, ecolor=NAVY, elinewidth=1.4, capsize=3, markersize=6.5,
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(df_sens["sample"], fontsize=9.0, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Median δ_d (%) with 95% bootstrap CI", fontsize=10.4, fontweight="bold", color=SLATE)
    ax1.set_title("A. Median offset across subsets", fontsize=11.4, fontweight="bold", color=NAVY, pad=7)

    _style_ax(ax2)
    ax2.barh(y, df_sens["n"], color="#93C5FD", edgecolor=BLUE, lw=0.7)
    for yi, nv, nmad in zip(y, df_sens["n"], df_sens["robust_sigma_pct"]):
        ax2.text(nv + 12, yi, f"N={int(nv)} (NMAD {nmad:.1f}%)", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, float(df_sens["n"].max()) * 1.58)
    ax2.set_xlabel("Sample size N", fontsize=10.4, fontweight="bold", color=SLATE)
    ax2.set_title("B. Sample size & dispersion", fontsize=11.4, fontweight="bold", color=NAVY, pad=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, facecolor=BG_WHITE)
    plt.close(fig)

