"""Experiment B9: Diagnostic figures (4 PNGs, 2400 px wide, 300 dpi, mobile-first typography).

Generates strictly the four Experiment B9 diagnostic PNG figures under outputs/experiment_b9/figures/:
  1. fig_b9_01_gaia_fig22_geometry_comparison.png — 5 polar panels (Gaia Fig. 22 orientation) + shared legend
  2. fig_b9_02_radial_pitch_discrepancies.png     — Radial differences Delta r(theta) & local pitch psi(theta)
  3. fig_b9_03_fitting_domain_comparison.png      — Published fitting intervals vs. SpiralMap vs. Fig. 22 extents
  4. fig_b9_04_model_geometry_sensitivity.png     — 4-panel (A-D) B7/B8 impact, Panel C forest plot (N=53)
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

from .b9_fig22_digitizer import FIG22_ARM_RGB
from .b9_independent_models import COMMON_R_SUN_KPC, IndependentArmSegment
from .extended_spiral_models import GAIA_COMPARISON_MODELS
from .models import CANONICAL_ARM_COLORS

BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_LINE = "#E2E8F0"
GOLD = "#F5B700"
MUTED_ORANGE = "#E08E45"
TEAL = "#0F766E"
CRIMSON = "#BE123C"
BLUE = "#0369A1"
VIOLET = "#7C3AED"
INDIGO = "#4338CA"
OSC_BROWN = "#78350F"

ARM_COLORS = {
    **CANONICAL_ARM_COLORS,
    "Outer+1 / OSC": OSC_BROWN,
    "OSC": OSC_BROWN,
    "Arm 1": "#0F766E",
    "Arm 2": "#0284C7",
    "Arm 3": "#7C3AED",
    "Arm 4": "#D97706",
}

FIG_W = 8.0
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
    "savefig.facecolor": BG_WHITE,
})


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    p = out_dir / name
    fig.savefig(p, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    return p


def _header(fig: plt.Figure, title: str, subtitle: str, y_t: float = 0.972, y_s: float = 0.935) -> None:
    fig.text(0.5, y_t, title, ha="center", va="top", fontsize=13.8, fontweight="bold", color=NAVY)
    fig.text(0.5, y_s, subtitle, ha="center", va="top", fontsize=9.8, style="italic", color=MUTED_SLATE)


def _draw_badge(fig: plt.Figure, x: float, y: float, label: str, color: str, r_in: float = 0.115) -> None:
    fw, fh = fig.get_size_inches()
    circ = patches.Ellipse((x, y), 2 * r_in / fw, 2 * r_in / fh, transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=12)
    fig.patches.append(circ)
    fig.text(x, y - 0.0008, label, ha="center", va="center", color="white", fontweight="bold", fontsize=10.2, zorder=13)


def _plot_fig_b9_01(
    ind_models: dict[str, list[IndependentArmSegment]],
    sm_models: dict[str, list[IndependentArmSegment]],
    fig22_dig: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Figure B9.1: 5 polar panels matching Gaia Fig. 22 orientation + shared legend in lower-left."""
    fig = plt.figure(figsize=(FIG_W, 6.85), dpi=DPI, facecolor=BG_WHITE)
    _header(
        fig,
        "Direct Geometrical Comparison: Published Models vs. Gaia DR4 Fig. 22",
        "Gaia Fig. 22 polar orientation (Sun right at 0°, R ≤ 20 kpc) · solid = published, dashed = Fig. 22",
        y_t=0.980, y_s=0.942,
    )

    slots = [
        ("L06", "A", "Levine et al. (2006)", "4 outer H I arms vs. 3 Fig. 22", 0, 0, TEAL),
        ("HH14_HII", "B", "Hou & Han (2014) — H II", "Variable PL vs. const-pitch log", 0, 1, VIOLET),
        ("HH14_MULTI", "C", "Hou & Han (2014) — 3 tr.", "Variable PL vs. const-pitch log", 0, 2, INDIGO),
        ("S24", "D", "Sun et al. (2024)", "Kinked/gapped CO vs. 360°", 1, 1, OSC_BROWN),
        ("D25", "E", "Drimmel et al. (2025)", "[-90°, 0°] fit vs. 360° + Scutum", 1, 2, BLUE),
    ]

    fig22_segs = fig22_dig["segments_by_model"]
    col_x = [0.052, 0.378, 0.704]
    row_y = [0.515, 0.075]
    ax_w, ax_h = 0.242, 0.285

    for mid, badge, ptitle, psub, r_i, c_i, bcol in slots:
        left = col_x[c_i]
        bottom = row_y[r_i]
        ax = fig.add_axes([left, bottom, ax_w, ax_h], projection="polar")
        ax.set_facecolor("#FAFCFF")
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ax.set_rlim(0, 20.0)
        ax.set_rticks([5, 10, 15, 20])
        ax.set_yticklabels(["5", "10", "15", "20"], fontsize=6.6, color=MUTED_SLATE)
        ax.set_rlabel_position(155)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["0°", "90°", "180°", "270°"], fontsize=7.6, fontweight="bold", color=SLATE)
        ax.tick_params(axis="x", pad=1.0)
        ax.grid(True, color="#CBD5E1", lw=0.55, ls=":")

        # Mark L06 excluded inner disk R < 8.6 kpc softly
        if mid == "L06":
            th_c = np.linspace(0, 2 * np.pi, 180)
            ax.fill(th_c, np.full_like(th_c, 8.6), color="#E2E8F0", alpha=0.45, zorder=1)

        # SpiralMap pale reference (where available & distinct)
        if mid in sm_models:
            for s in sm_models[mid]:
                r_c = np.hypot(s.x_art_native_kpc, s.y_art_native_kpc)
                th_c = np.deg2rad(s.theta_fig22_deg)
                keep = r_c <= 20.0
                if keep.sum() >= 2:
                    ax.plot(th_c[keep], r_c[keep], color="#94A3B8", lw=2.6, alpha=0.35, ls="-", zorder=2)

        # ORIGINAL_NATIVE (solid, canonical arm colors)
        for s in ind_models[mid]:
            r_c = s.r_native_kpc
            th_c = np.deg2rad(s.theta_fig22_deg)
            keep = r_c <= 20.0
            if keep.sum() >= 2:
                col = ARM_COLORS.get(s.arm_id_canonical, SLATE)
                ax.plot(th_c[keep], r_c[keep], color=col, lw=1.75, ls="-", alpha=0.95, zorder=4)

        # GAIA_FIG22 digitized (dashed, matching arm color or black-dashed outline for clarity)
        for s in fig22_segs[mid]:
            r_c = s.r_native_kpc
            th_c = np.deg2rad(s.theta_fig22_deg)
            keep = r_c <= 20.0
            if keep.sum() >= 2:
                col = ARM_COLORS.get(s.arm_id_canonical, NAVY)
                if mid == "L06":
                    col = "#1E293B" if s.arm_id_canonical == "Local" else ARM_COLORS.get(s.arm_id_canonical, NAVY)
                ax.plot(th_c[keep], r_c[keep], color=col, lw=1.35, ls="--", alpha=0.92, zorder=5)

        # GC (+) and Sun (star)
        ax.scatter([0], [0], marker="+", s=50, color=NAVY, lw=1.4, zorder=8)
        ax.scatter([0], [COMMON_R_SUN_KPC], marker="*", s=65, facecolor=GOLD, edgecolor=NAVY, lw=0.6, zorder=9)

        # Panel header cleanly above 90 deg label
        hy = bottom + ax_h + 0.068
        _draw_badge(fig, left + 0.002, hy - 0.004, badge, bcol, r_in=0.092)
        fig.text(left + 0.022, hy + 0.004, ptitle, ha="left", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
        fig.text(left + 0.022, hy - 0.017, psub, ha="left", va="center", fontsize=6.8, style="italic", color=MUTED_SLATE)

    # Lower-left legend box (matching Gaia Figure 22 layout!)
    leg_card = patches.FancyBboxPatch((0.032, 0.068), 0.295, 0.365, boxstyle="round,pad=0.006,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=0.9, zorder=1)
    fig.patches.append(leg_card)
    fig.text(0.18, 0.412, "Legend & Line Conventions", ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY, zorder=3)

    style_handles = [
        Line2D([0], [0], color=NAVY, lw=1.9, ls="-", label="Published original fit"),
        Line2D([0], [0], color=NAVY, lw=1.5, ls="--", label="Gaia DR4 Fig. 22 (digitized)"),
        Line2D([0], [0], color="#94A3B8", lw=2.8, alpha=0.55, ls="-", label="SpiralMap (3f0c3aa)"),
        patches.Patch(facecolor="#E2E8F0", edgecolor="#CBD5E1", label="L06 inner excluded (<8.6 kpc)"),
        Line2D([0], [0], color=ARM_COLORS["Perseus"], lw=2.0, label="Perseus"),
        Line2D([0], [0], color=ARM_COLORS["Sagittarius-Carina"], lw=2.0, label="Sagittarius–Carina"),
        Line2D([0], [0], color=ARM_COLORS["Scutum-Centaurus"], lw=2.0, label="Scutum–Centaurus"),
        Line2D([0], [0], color=ARM_COLORS["Local"], lw=2.0, label="Local / Orion"),
        Line2D([0], [0], color=ARM_COLORS["Norma"], lw=2.0, label="Norma"),
        Line2D([0], [0], color=ARM_COLORS["Outer"], lw=2.0, label="Outer"),
        Line2D([0], [0], color=OSC_BROWN, lw=2.0, label="Outer+1 / OSC"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY, ms=8, label="Sun (8.122 kpc)  ·  + GC"),
    ]
    fig.legend(handles=style_handles, loc="center", bbox_to_anchor=(0.18, 0.232), ncol=1, frameon=False, fontsize=7.2, handlelength=2.0, labelspacing=0.40)
    fig.text(0.5, 0.015, "Note: Panel A retains Levine Table 1 Arm 1–4 colors (teal/blue/purple/amber); dashed lines are the 3 arms drawn in Gaia Fig. 22.", ha="center", fontsize=7.2, style="italic", color=MUTED_SLATE)
    return _save(fig, out_dir, "fig_b9_01_gaia_fig22_geometry_comparison.png")


def _plot_fig_b9_02(
    gc: dict[str, Any],
    fig22_dig: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Figure B9.2: Radial discrepancies Delta r(theta) (left) and local pitch angle psi(theta) (right) across models."""
    fig, axes = plt.subplots(4, 2, figsize=(FIG_W, 8.8), dpi=DPI, facecolor=BG_WHITE)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.875, bottom=0.075, hspace=0.44, wspace=0.28)
    _header(
        fig,
        "Radial and Local Pitch-Angle Discrepancies vs. Gaia DR4 Fig. 22",
        "Left: Δr(θ) = r_Fig22 − r_orig (±1σ band) · Right: original vs. Fig. 22 local pitch ψ(θ)",
        y_t=0.975, y_s=0.942,
    )

    profiles = gc["profiles"]
    unc_df = fig22_dig["uncertainties_df"]

    row_cfg = [
        ("HH14_HII", "Hou & Han (2014) — H II regions", ["Perseus", "Outer", "Sagittarius-Carina", "Scutum-Centaurus"]),
        ("HH14_MULTI", "Hou & Han (2014) — 3 tracers", ["Perseus", "Outer", "Sagittarius-Carina", "Outer+1 / OSC"]),
        ("S24", "Sun et al. (2024) — CO clouds", ["Perseus", "Outer", "Outer+1 / OSC"]),
        ("D25", "Drimmel et al. (2025) — Cepheids", ["Perseus", "Local", "Sagittarius-Carina", "Scutum-Centaurus"]),
    ]

    for r_i, (mid, rtitle, arms_show) in enumerate(row_cfg):
        ax_dr = axes[r_i, 0]
        ax_psi = axes[r_i, 1]
        ax_dr.axhline(0.0, color=NAVY, lw=0.9, ls="--", zorder=1)
        ax_dr.grid(True, color=GRID_LINE, lw=0.55)
        ax_psi.grid(True, color=GRID_LINE, lw=0.55)

        for arm in arms_show:
            prof = profiles.get((mid, arm))
            if prof is None:
                continue
            col = ARM_COLORS.get(arm, SLATE)
            th_ev = prof["theta_eval"]
            dr = prof["dr_kpc"]
            # Look up digitization uncertainty
            u_m = unc_df[(unc_df["model_id"] == mid) & (unc_df["arm_canonical"] == arm)]
            sig = float(u_m["sigma_total_kpc"].iloc[0]) if len(u_m) else 0.075

            # Plot Delta r with digitization band (break gaps > 5 deg so S24 anticenter gaps show cleanly!)
            order = np.argsort(th_ev)
            t_s, d_s = th_ev[order], dr[order]
            splits = np.where(np.diff(t_s) > 5.0)[0] + 1
            for k_sp, (ts_seg, ds_seg) in enumerate(zip(np.split(t_s, splits), np.split(d_s, splits))):
                ax_dr.plot(ts_seg, ds_seg, color=col, lw=1.6, label=(arm if k_sp == 0 else None))
                ax_dr.fill_between(ts_seg, ds_seg - sig, ds_seg + sig, color=col, alpha=0.14)

            # Pitch angle: solid = ORIGINAL_NATIVE, dashed = GAIA_FIG22 smoothed local pitch
            for o_idx, oseg in enumerate(prof["orig_segs"]):
                # Align original azimuth branch to Fig. 22 unwrapped window
                o_unw = np.rad2deg(np.unwrap(np.deg2rad(oseg.theta_fig22_deg)))
                f_mid = float(np.median(prof["theta_f22"]))
                o_unw += round((f_mid - float(np.median(o_unw))) / 360.0) * 360.0
                ax_psi.plot(o_unw, oseg.pitch_analytic_deg, color=col, lw=1.8, ls="-", label=(arm if o_idx == 0 else None))

            tf = prof["theta_f22"]
            pf = prof["psi_f22"]
            # Break plotted local pitch across any >3 deg digitization gap & filter edge derivative artifacts
            gaps = np.where(np.diff(tf) > 3.0)[0] + 1
            for tf_c, pf_c in zip(np.split(tf, gaps), np.split(pf, gaps)):
                if len(tf_c) > 26:
                    ax_psi.plot(tf_c[10:-10], pf_c[10:-10], color=col, lw=1.35, ls="--", alpha=0.88)
        if mid == "D25":
            ax_psi.set_ylim(4.0, 28.0)

        # Vertical markers for S24 Outer kink (beta=17.8 -> theta_fig22=342.2 deg) and D25 fit bounds (360..450 deg)
        if mid == "S24":
            ax_dr.axvline(360.0 - 17.8, color=CRIMSON, lw=1.1, ls=":", alpha=0.85)
            ax_psi.axvline(360.0 - 17.8, color=CRIMSON, lw=1.1, ls=":", alpha=0.85)
            ax_psi.text(360.0 - 17.8 + 4, 4.0, "Outer kink", fontsize=6.9, color=CRIMSON, fontweight="bold")
        if mid == "D25":
            for bnd in (360.0, 450.0):
                ax_dr.axvline(bnd, color=MUTED_SLATE, lw=0.9, ls=":")
                ax_psi.axvline(bnd, color=MUTED_SLATE, lw=0.9, ls=":")

        ax_dr.set_title(f"{chr(65 + 2*r_i)}. {rtitle} — Δr(θ)", loc="left", fontsize=8.8, fontweight="bold", color=NAVY)
        ax_psi.set_title(f"{chr(66 + 2*r_i)}. Local pitch ψ(θ)", loc="left", fontsize=8.8, fontweight="bold", color=NAVY)
        ax_dr.set_ylabel("Δr (kpc)", fontsize=8.2, color=SLATE)
        ax_psi.set_ylabel("Pitch ψ (°)", fontsize=8.2, color=SLATE)
        ax_dr.tick_params(labelsize=7.5)
        ax_psi.tick_params(labelsize=7.5)
        ax_dr.legend(loc="best", fontsize=6.6, ncol=2, frameon=True, facecolor="white", framealpha=0.85)

    axes[-1, 0].set_xlabel("Unwrapped Fig. 22 azimuth θ (°; 360° = Sun)", fontsize=8.5, fontweight="bold", color=SLATE)
    axes[-1, 1].set_xlabel("Unwrapped Fig. 22 azimuth θ (°; 360° = Sun)", fontsize=8.5, fontweight="bold", color=SLATE)
    fig.text(0.5, 0.015, "Right panels: solid = original published pitch angle, dashed = Gaia Fig. 22 local pitch (nearly flat across all models, confirming constant-pitch log spirals).", ha="center", fontsize=7.3, style="italic", color=MUTED_SLATE)
    return _save(fig, out_dir, "fig_b9_02_radial_pitch_discrepancies.png")


def _plot_fig_b9_03(
    ind_models: dict[str, list[IndependentArmSegment]],
    sm_models: dict[str, list[IndependentArmSegment]],
    fig22_dig: dict[str, Any],
    b6_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Figure B9.3: Horizontal azimuthal domain comparison (Published Fit vs. SpiralMap vs. Gaia Fig. 22) + Cepheid histogram."""
    fig = plt.figure(figsize=(FIG_W, 8.2), dpi=DPI, facecolor=BG_WHITE)
    _header(
        fig,
        "Published Fitting Intervals vs. SpiralMap and Gaia Fig. 22 Extents",
        "Azimuthal coverage in Fig. 22 unwrapped coordinates (180°–540°; 360° = Sun)",
        y_t=0.978, y_s=0.944,
    )

    # Top strip: Cepheid azimuthal distribution (N=789 DR4 positions)
    ax_top = fig.add_axes([0.27, 0.775, 0.68, 0.105])
    xd = b6_df["x_dr4_kpc"].to_numpy(dtype=float)
    yd = b6_df["y_dr4_kpc"].to_numpy(dtype=float)
    th_c = np.rad2deg(np.arctan2(-xd, yd)) % 360.0
    th_u = np.where(th_c < 180.0, th_c + 360.0, th_c)
    ax_top.hist(th_u, bins=np.arange(180, 545, 10), color=TEAL, alpha=0.72, edgecolor="white")
    ax_top.axvline(360.0, color=NAVY, lw=1.0, ls="--")
    ax_top.set_xlim(180, 540)
    ax_top.set_ylabel("Cepheids", fontsize=8.0, color=SLATE)
    ax_top.set_title("A. B6 paired Cepheid azimuthal coverage (N = 789, DR4)", loc="left", fontsize=9.2, fontweight="bold", color=NAVY)
    ax_top.tick_params(labelsize=7.5, labelbottom=False)
    ax_top.grid(axis="x", color=GRID_LINE, lw=0.55)

    # Main interval chart (generous bottom margin above shared legend)
    ax = fig.add_axes([0.27, 0.185, 0.68, 0.545])
    ax.axvline(360.0, color=NAVY, lw=1.0, ls="--", zorder=1)
    fig22_segs = fig22_dig["segments_by_model"]

    y_labels = []
    y_idx = 0
    for mid in ("D25", "S24", "HH14_MULTI", "HH14_HII", "L06"):
        # Group original segments by arm_id_canonical
        o_map: dict[str, list[IndependentArmSegment]] = {}
        for s in ind_models[mid]:
            o_map.setdefault(s.arm_id_canonical, []).append(s)
        sm_map: dict[str, list[IndependentArmSegment]] = {}
        for s in sm_models.get(mid, []):
            sm_map.setdefault(s.arm_id_canonical, []).append(s)
        f_map = {s.arm_id_canonical: s for s in fig22_segs[mid]}

        arm_order = list(o_map.keys())
        for arm in arm_order:
            # 1. Gaia Fig. 22 extent (background pale crimson bar)
            if arm in f_map:
                fs = f_map[arm]
                f0, f1 = float(fs.theta_fig22_deg.min()), float(fs.theta_fig22_deg.max())
                ax.barh(y_idx, f1 - f0, left=f0, height=0.62, color=CRIMSON, alpha=0.22, edgecolor=CRIMSON, lw=0.7, zorder=2)

            # 2. SpiralMap extent (thin slate bar)
            if arm in sm_map:
                for ss in sm_map[arm]:
                    tu = np.where(ss.theta_fig22_deg < 180.0, ss.theta_fig22_deg + 360.0, ss.theta_fig22_deg)
                    # Split wraps
                    splits = np.where(np.abs(np.diff(tu)) > 90.0)[0] + 1
                    for part in np.split(tu, splits):
                        if len(part) >= 2:
                            ax.barh(y_idx + 0.16, float(part.max() - part.min()), left=float(part.min()), height=0.22, color="#64748B", alpha=0.65, zorder=3)

            # 3. Published fitting interval (solid teal bar, preserves S24 gaps!)
            for os in o_map[arm]:
                tu = np.where(os.theta_fig22_deg < 180.0, os.theta_fig22_deg + 360.0, os.theta_fig22_deg)
                splits = np.where(np.abs(np.diff(tu)) > 90.0)[0] + 1
                for part in np.split(tu, splits):
                    if len(part) >= 2:
                        ax.barh(y_idx - 0.12, float(part.max() - part.min()), left=float(part.min()), height=0.30, color=TEAL, alpha=0.92, zorder=4)

            short_a = arm.replace("Sagittarius-Carina", "Sag–Car").replace("Scutum-Centaurus", "Sct–Cen").replace("Outer+1 / OSC", "OSC")
            y_labels.append(f"{mid}: {short_a}")
            y_idx += 1

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=7.4, fontweight="bold", color=NAVY)
    ax.set_xlim(180, 540)
    ax.set_xticks([180, 225, 270, 315, 360, 405, 450, 495, 540])
    ax.set_xticklabels(["180°", "225°", "270°", "315°", "360°\n(Sun)", "405°", "450°", "495°", "540°"], fontsize=7.8)
    ax.set_xlabel("Unwrapped Fig. 22 azimuth θ (°)", fontsize=9.0, fontweight="bold", color=SLATE)
    ax.set_title("B. Azimuthal coverage per arm: published fits vs. extensions", loc="left", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.grid(axis="x", color=GRID_LINE, lw=0.6)

    handles = [
        patches.Patch(facecolor=TEAL, label="Original published fitting interval (gaps preserved)"),
        patches.Patch(facecolor="#64748B", alpha=0.7, label="SpiralMap (3f0c3aa) extent (absent for S24 & HH14_HII Local)"),
        patches.Patch(facecolor=CRIMSON, alpha=0.28, edgecolor=CRIMSON, label="Gaia DR4 Fig. 22 curve extent (360° up to 20 kpc clip)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.015), ncol=1, frameon=False, fontsize=7.6)
    return _save(fig, out_dir, "fig_b9_03_fitting_domain_comparison.png")


def _plot_fig_b9_04(
    imp: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Figure B9.4: 4-panel sensitivity summary (A: abs medians, B: paired Delta s, C: N=53 forest, D: sample size)."""
    fig = plt.figure(figsize=(FIG_W, 8.2), dpi=DPI, facecolor=BG_WHITE)
    _header(
        fig,
        "Impact of Model Representation on Experiments B7 and B8",
        "Published original vs. B7/B8 existing, SpiralMap, and digitized Gaia Fig. 22 (10,000 paired bootstrap draws)",
        y_t=0.976, y_s=0.941,
    )

    b7b = imp["b7_benchmark_comparison"]
    b7_fix = b7b[b7b["domain_mode"] == "fixed_b7_domain"]
    od = imp["outer_disk_sensitivity"]
    m_list = list(GAIA_COMPARISON_MODELS)
    v_show = [("ORIGINAL_NATIVE", "Original pub.", TEAL), ("B7_B8_EXISTING", "B7/B8 existing", BLUE), ("SPIRALMAP", "SpiralMap", "#64748B"), ("GAIA_FIG22", "Gaia Fig. 22", CRIMSON)]

    # Panel A: DR4 absolute median nearest-arm distance (pc) on fixed domains
    ax1 = fig.add_axes([0.095, 0.56, 0.39, 0.31])
    xp = np.arange(len(m_list))
    bw = 0.19
    for j, (vk, vl, vc) in enumerate(v_show):
        vals = []
        for mid in m_list:
            sub = b7_fix[(b7_fix["model_id"] == mid) & (b7_fix["variant"] == vk)]
            vals.append(float(sub["dr4_median_kpc"].iloc[0] * 1000.0) if len(sub) else np.nan)
        ax1.bar(xp + (j - 1.5) * bw, np.nan_to_num(vals, nan=0.0), width=bw * 0.9, color=vc, label=vl, edgecolor="white")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(m_list, fontsize=7.6, rotation=18, fontweight="bold", color=NAVY)
    ax1.set_ylabel("DR4 median distance (pc)", fontsize=8.4, color=SLATE)
    ax1.set_title("A. DR4 median nearest-arm distance", loc="left", fontsize=9.4, fontweight="bold", color=NAVY)
    ax1.grid(axis="y", color=GRID_LINE, lw=0.55)
    ax1.tick_params(labelsize=7.6)
    ax1.legend(fontsize=6.8, ncol=2, loc="upper right", frameon=True, facecolor="white")

    # Panel B: Median paired DR4 - S25 change on fixed domains
    ax2 = fig.add_axes([0.575, 0.56, 0.39, 0.31])
    ax2.axhline(0.0, color=NAVY, lw=0.9, ls="--")
    for j, (vk, vl, vc) in enumerate(v_show):
        vals = []
        for mid in m_list:
            sub = b7_fix[(b7_fix["model_id"] == mid) & (b7_fix["variant"] == vk)]
            vals.append(float(sub["median_paired_delta_kpc"].iloc[0] * 1000.0) if len(sub) else np.nan)
        ax2.bar(xp + (j - 1.5) * bw, np.nan_to_num(vals, nan=0.0), width=bw * 0.9, color=vc, edgecolor="white")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(m_list, fontsize=7.6, rotation=18, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Median paired Δs (pc)", fontsize=8.4, color=SLATE)
    ax2.set_title("B. Paired DR4 − S25 change (fixed domain)", loc="left", fontsize=9.4, fontweight="bold", color=NAVY)
    ax2.grid(axis="y", color=GRID_LINE, lw=0.55)
    ax2.tick_params(labelsize=7.6)

    # Panel C: Outer-disk N=53 forest plot (matching Figure 5C conventions!)
    ax3 = fig.add_axes([0.205, 0.11, 0.34, 0.34])
    ax3.axvline(0.0, color=NAVY, lw=1.1, ls="--", zorder=1)
    od_order = [
        ("D25", "ORIGINAL_NATIVE", "D25 · Original", BLUE),
        ("D25", "SPIRALMAP", "D25 · SpiralMap", "#0284C7"),
        ("D25", "GAIA_FIG22", "D25 · Fig. 22", CRIMSON),
        ("HH14_HII", "ORIGINAL_NATIVE", "HH14 H II · Original", VIOLET),
        ("HH14_HII", "ORIGINAL_R85", "HH14 H II · R₀=8.5", "#9333EA"),
        ("HH14_HII", "GAIA_FIG22", "HH14 H II · Fig. 22", CRIMSON),
        ("HH14_MULTI", "ORIGINAL_NATIVE", "HH14 3-tr · Original", INDIGO),
        ("HH14_MULTI", "SPIRALMAP", "HH14 3-tr · SpiralMap", "#4F46E5"),
        ("HH14_MULTI", "GAIA_FIG22", "HH14 3-tr · Fig. 22", CRIMSON),
    ]
    for i, (mid, vk, lab, col) in enumerate(od_order):
        r = od[(od["model_id"] == mid) & (od["variant"] == vk)].iloc[0]
        m_pc = r["median_paired_delta_kpc"] * 1000.0
        lo_pc = r["ci95_lo_kpc"] * 1000.0
        hi_pc = r["ci95_hi_kpc"] * 1000.0
        ax3.plot([lo_pc, hi_pc], [i, i], color=col, lw=2.1, zorder=3)
        ax3.plot([lo_pc, lo_pc], [i - 0.2, i + 0.2], color=col, lw=1.6, zorder=3)
        ax3.plot([hi_pc, hi_pc], [i - 0.2, i + 0.2], color=col, lw=1.6, zorder=3)
        ax3.scatter([m_pc], [i], s=42, color=col, edgecolor="white", lw=0.6, zorder=4)
        ax3.text(hi_pc + 18, i, f"{m_pc:+.0f}", va="center", ha="left", fontsize=7.1, fontweight="bold", color=col)
    ax3.set_yticks(range(len(od_order)))
    ax3.set_yticklabels([x[2] for x in od_order], fontsize=7.3, fontweight="bold", color=NAVY)
    ax3.set_xlim(-240, 845)
    ax3.set_xlabel("Median paired Δs (pc) · 95% CI", fontsize=8.3, fontweight="bold", color=SLATE)
    ax3.set_title("C. Outer disk (N = 53): Fig. 5C test", loc="left", fontsize=9.4, fontweight="bold", color=NAVY)
    ax3.grid(axis="x", color=GRID_LINE, lw=0.55)
    ax3.tick_params(axis="x", labelsize=7.5)

    # Panel D: Eligible sample size sensitivity (published fitting domain vs. Fig. 22 360-deg extrapolated domain)
    ax4 = fig.add_axes([0.69, 0.11, 0.275, 0.34])
    n_fix = [int(b7_fix[(b7_fix["model_id"] == m) & (b7_fix["variant"] == "ORIGINAL_NATIVE")]["n_eligible"].iloc[0]) for m in m_list]
    b7_rev = b7b[(b7b["domain_mode"] == "revised_variant_domain") & (b7b["variant"] == "GAIA_FIG22")]
    n_rev = [int(b7_rev[b7_rev["model_id"] == m]["n_eligible"].iloc[0]) for m in m_list]
    y_d = np.arange(len(m_list))
    ax4.barh(y_d - 0.18, n_fix, height=0.34, color=TEAL, label="Published fit domain", edgecolor="white")
    ax4.barh(y_d + 0.18, n_rev, height=0.34, color=CRIMSON, alpha=0.72, label="Fig. 22 360° (R≤20)", edgecolor="white")
    for i, (nf, nr) in enumerate(zip(n_fix, n_rev)):
        ax4.text(nf + 12, i - 0.18, str(nf), va="center", fontsize=7.2, fontweight="bold", color=NAVY)
        ax4.text(nr + 12, i + 0.18, str(nr), va="center", fontsize=7.2, color=CRIMSON)
    ax4.set_yticks(y_d)
    ax4.set_yticklabels(m_list, fontsize=7.6, fontweight="bold", color=NAVY)
    ax4.set_xlim(0, 945)
    ax4.set_xlabel("Eligible Cepheids (out of 789)", fontsize=8.3, fontweight="bold", color=SLATE)
    ax4.set_title("D. Eligible sample size sensitivity", loc="left", fontsize=9.4, fontweight="bold", color=NAVY)
    ax4.grid(axis="x", color=GRID_LINE, lw=0.55)
    ax4.tick_params(axis="x", labelsize=7.5)
    ax4.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white")

    fig.text(0.5, 0.015, "Panel C: All published & SpiralMap HH14 variants stay >0 (+81 to +184 pc); Fig. 22's 360° curves reverse sign (−24 to −46 pc).", ha="center", fontsize=7.2, style="italic", color=MUTED_SLATE)
    return _save(fig, out_dir, "fig_b9_04_model_geometry_sensitivity.png")


def generate_all_b9_figures(
    base_dir: Path,
    ind_models: dict[str, list[IndependentArmSegment]],
    sm_models: dict[str, list[IndependentArmSegment]],
    fig22_dig: dict[str, Any],
    gc: dict[str, Any],
    imp: dict[str, Any],
) -> list[Path]:
    out_dir = base_dir / "outputs" / "experiment_b9" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _plot_fig_b9_01(ind_models, sm_models, fig22_dig, out_dir),
        _plot_fig_b9_02(gc, fig22_dig, out_dir),
        _plot_fig_b9_03(ind_models, sm_models, fig22_dig, imp["b6"], out_dir),
        _plot_fig_b9_04(imp, out_dir),
    ]

