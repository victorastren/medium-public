"""Diagnostic PNG plotting functions for Experiment B5 (far-side maser constraints).

Matches the exact visual palette, card chrome, badge styling, and typography
hierarchy of Figures 2-4. Generates PNG only per workspace rules.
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
from matplotlib.lines import Line2D

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from .global_network_plotting import draw_galactic_bar
from .models import CANONICAL_ARM_COLORS, MODEL_COLORS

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


def _draw_card(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    badge: str,
    title: str,
    subtitle: str,
    badge_color: str,
    tint: str = "#EEF2F6",
    edge: str = "#CBD5E1",
    hbar_h: float = 0.100,
) -> None:
    fig.add_artist(patches.FancyBboxPatch(
        (x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.011",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.1, zorder=0,
    ))
    fig.add_artist(patches.FancyBboxPatch(
        (x0, y0 + h - hbar_h), w, hbar_h, boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure, facecolor=tint, edgecolor=edge, lw=1.0, zorder=1,
    ))
    fw, fh = fig.get_size_inches()
    rx = 0.0145
    ry = rx * (fw / fh)
    cx = x0 + 0.025
    ty = y0 + h - 0.033
    sy = y0 + h - 0.072
    fig.add_artist(patches.Ellipse((cx, ty), 2 * rx, 2 * ry, transform=fig.transFigure, facecolor=badge_color, edgecolor="none", zorder=3))
    fig.text(cx, ty - 0.001, badge, color="white", fontsize=11.8, fontweight="bold", ha="center", va="center", zorder=4)
    fig.text(cx + rx + 0.009, ty, title, color=NAVY, fontsize=13.4, fontweight="bold", ha="left", va="center", zorder=4)
    fig.text(x0 + 0.014, sy, subtitle, color=SLATE, fontsize=11.2, style="italic", ha="left", va="center", zorder=4)


def _los_segment_xy(
    l_deg: float,
    b_deg: float,
    d_lo: float,
    d_hi: float,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[np.ndarray, np.ndarray]:
    lr, br = np.deg2rad(l_deg), np.deg2rad(b_deg)
    ds = np.array([d_lo, d_hi], dtype=float)
    dp = ds * np.cos(br)
    return dp * np.sin(lr), solar_r - dp * np.cos(lr)


def _plot_network_curves(ax: plt.Axes, df_pts: pd.DataFrame, df_meta: pd.DataFrame, model_id: str) -> None:
    meta_m = df_meta[df_meta["model_id"] == model_id]
    draw_order = {
        "hypothetical_connection": 0, "proposed_extension": 1,
        "additional_observational_constraint": 2, "supplementary_fit": 3, "primary_fit": 4,
    }
    for _, mrow in meta_m.assign(_o=meta_m["constraint_status"].map(draw_order).fillna(1)).sort_values("_o").iterrows():
        g = df_pts[df_pts["segment_id"] == mrow["segment_id"]].sort_values("point_index")
        if g.empty:
            continue
        col = CANONICAL_ARM_COLORS.get(mrow["canonical_arm"], "#555555")
        st = mrow["constraint_status"]
        if st == "primary_fit":
            ls, lw_v, al, z = "-", 2.3, 0.94, 5
        elif st in {"supplementary_fit", "additional_observational_constraint"}:
            ls, lw_v, al, z = "-.", 1.45, 0.80, 4
        else:
            ls, lw_v, al, z = "--", 1.40, 0.72, 3.5
        ax.plot(g["x_harmonized_kpc"], g["y_harmonized_kpc"], color=col, ls=ls, lw=lw_v, alpha=al, zorder=z)


def _draw_junction_zone(
    ax: plt.Axes,
    junction_xy: tuple[float, float],
    df_x23: pd.DataFrame,
    show_xu_curves: bool = True,
) -> None:
    xj, yj = junction_xy
    if show_xu_curves:
        for sid, col in [("X23_maser_Perseus", CANONICAL_ARM_COLORS["Perseus"]), ("X23_maser_Sagittarius", CANONICAL_ARM_COLORS["Sagittarius-Carina"])]:
            g = df_x23[df_x23["segment_id"] == sid].sort_values("point_index")
            ax.plot(g["x_harmonized_kpc"], g["y_harmonized_kpc"], color=col, lw=2.2, alpha=0.88, zorder=4)
    for rad, ls, alpha in [(1.5, "-", 0.85), (3.0, "--", 0.65)]:
        ax.add_patch(patches.Circle((xj, yj), rad, fill=False, edgecolor=ORANGE if rad == 1.5 else SLATE, lw=1.25, ls=ls, alpha=alpha, zorder=6))
    ax.scatter([xj], [yj], marker="*", s=165, facecolor=GOLD, edgecolor=NAVY, lw=0.95, zorder=10)


def generate_fig_b5_01_coverage(res: dict[str, Any], out_path: Path) -> None:
    """Figure B5.1: Updated far-side observational coverage around the Xu junction."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    xj, yj = res["junction_xy"]
    df_x23 = res["df_x23"]
    df_xu = res["samples"]["baseline"]
    df_exp = res["samples"]["expanded"]
    df_lin7 = res["samples"]["lin_7_far_side"]
    df_b1_only = df_exp[df_exp["origin"] == "Lin2026_TableB1"]
    ceph = res["df_cepheids"]
    ceph_q5 = ceph[ceph["is_disk_valid"] & ceph["is_age_lt100"] & ceph["is_quality_q5"]]

    fig = plt.figure(figsize=(11.6, 6.9), dpi=240, facecolor=BG_WHITE)
    fig.text(0.5, 0.950, "Experiment B5.1: Updated Far-Side Coverage of the Proposed Junction", fontsize=17.2, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.908, "Zoom around Xu et al. (2023) nominal Perseus–Sagittarius intersection (R☉ = 8.122 kpc)", fontsize=12.4, style="italic", color=MUTED_SLATE, ha="center", va="center")

    xlim, ylim = (-2.5, 9.5), (-9.5, 2.5)
    mx, gx, cy, ch = 0.024, 0.022, 0.160, 0.705
    cw = (1.0 - 2 * mx - gx) / 2.0

    panels = [
        ("A", "Before Lin et al. (2026)", "Xu (2023) masers & young Cepheids (Q < 5)", "#1F77B4", "#EDF5FC", "#A8CEEE"),
        ("B", "With Lin (2026) & Table B1", "New VLBI masers & far-side compilation", "#B21873", "#FDF0F9", "#E8B4D9"),
    ]
    for idx, (badge, title, sub, bcol, tint, edge) in enumerate(panels):
        x0 = mx + idx * (cw + gx)
        _draw_card(fig, x0, cy, cw, ch, badge, title, sub, bcol, tint, edge)
        ax = fig.add_axes([x0 + (0.064 if idx == 0 else 0.044), cy + 0.075, cw - 0.095, ch - 0.195])
        ax.set_facecolor("white")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", color=GRID_CIRCLE, lw=0.75, zorder=0)
        _draw_junction_zone(ax, (xj, yj), df_x23, show_xu_curves=True)

        if idx == 0:
            ax.scatter(ceph_q5["x_kpc"], ceph_q5["y_kpc"], s=28, color=TEAL, alpha=0.72, edgecolor="white", lw=0.35, zorder=7)
            ax.scatter(df_xu["x_kpc"], df_xu["y_kpc"], s=42, marker="s", color=MODEL_COLORS["R19"], edgecolor=NAVY, lw=0.55, zorder=8)
            ax.set_ylabel("Y (kpc)", fontsize=11.8, fontweight="bold", color=SLATE)
        else:
            ax.scatter(ceph_q5["x_kpc"], ceph_q5["y_kpc"], s=24, color=TEAL, alpha=0.45, edgecolor="white", lw=0.3, zorder=6)
            # Table B1 previously published masers
            for _, r in df_b1_only.iterrows():
                ex, ey = _los_segment_xy(r["l_deg"], r["b_deg"], max(0.2, r["dist_kpc"] - r["e_dist_kpc"]), r["dist_kpc"] + r["e_dist_kpc"], solar_r)
                ax.plot(ex, ey, color="#64748B", lw=1.0, alpha=0.50, zorder=7)
            ax.scatter(df_b1_only["x_kpc"], df_b1_only["y_kpc"], s=42, marker="^", color="#64748B", edgecolor=NAVY, lw=0.55, zorder=8)
            # New Lin 2026 far-side 7 masers with LOS 1-sigma bars
            for _, r in df_lin7.iterrows():
                ex, ey = _los_segment_xy(r["l_deg"], r["b_deg"], r["dist_kpc"] - r["e_dist_kpc"], r["dist_kpc"] + r["e_dist_kpc"], solar_r)
                is_close = np.hypot(r["x_kpc"] - xj, r["y_kpc"] - yj) <= 2.0
                col_pt = CRIMSON if is_close else ORANGE
                ax.plot(ex, ey, color=col_pt, lw=1.55, alpha=0.80, zorder=9)
                ax.scatter([r["x_kpc"]], [r["y_kpc"]], s=88, marker="o", color=col_pt, edgecolor="white", lw=0.9, zorder=11)
                lbl = r["source_id"].replace("G0", "G").split("-")[0].split("+")[0]
                if r["source_id"] in {"G011.90-00.10", "G015.09+00.19", "G018.74-00.23", "G019.27+00.35"}:
                    offsets = {
                        "G011.90-00.10": (-0.30, 0.25, "right", "bottom"),
                        "G015.09+00.19": (0.36, -0.22, "left", "center"),
                        "G018.74-00.23": (-0.42, 0.18, "right", "center"),
                        "G019.27+00.35": (0.42, -0.28, "left", "center"),
                    }
                    dx, dy, ha, va = offsets[r["source_id"]]
                    ax.text(r["x_kpc"] + dx, r["y_kpc"] + dy, r["source_id"][:7], fontsize=7.6, fontweight="bold", color=NAVY, ha=ha, va=va, zorder=12)
            ax.set_yticklabels([])

        ax.set_xlabel("X (kpc)", fontsize=11.8, fontweight="bold", color=SLATE)
        ax.tick_params(labelsize=10.5)
        ax.text(xj - 0.10, yj - 0.42, "Nominal\njunction", fontsize=7.8, fontweight="bold", color=NAVY, ha="center", va="top", zorder=11)

    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=GOLD, markeredgecolor=NAVY, markersize=10.5, label="Xu nominal junction (1.5 & 3 kpc circles)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="none", markersize=6.8, alpha=0.8, label="Young Cepheids (<100 Myr, Q < 5)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=MODEL_COLORS["R19"], markeredgecolor=NAVY, markersize=6.5, label="Xu (2023) baseline masers"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#64748B", markeredgecolor=NAVY, markersize=6.8, label="Table B1 (Bian 2024 / Hyland 2026)"),
        Line2D([0], [0], marker="o", color=CRIMSON, markerfacecolor=CRIMSON, markeredgecolor="white", markersize=7.8, lw=1.4, label="New Lin (2026) ≤ 2 kpc (±1σ LOS)"),
        Line2D([0], [0], marker="o", color=ORANGE, markerfacecolor=ORANGE, markeredgecolor="white", markersize=7.8, lw=1.4, label="New Lin (2026) > 2 kpc (±1σ LOS)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=3, frameon=False, prop={"size": 9.8, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b5_02_model_comparison(res: dict[str, Any], out_path: Path) -> None:
    """Figure B5.2: Extended Reid & Xu networks overlaid with updated far-side tracers."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    df_r19, df_x23, df_meta = res["df_r19"], res["df_x23"], res["df_meta"]
    df_exp = res["samples"]["expanded"]
    df_lin7 = res["samples"]["lin_7_far_side"]
    df_b1_only = df_exp[df_exp["origin"] == "Lin2026_TableB1"]

    fig = plt.figure(figsize=(11.6, 6.8), dpi=240, facecolor=BG_WHITE)
    fig.text(0.5, 0.950, "Experiment B5.2: Far-Side Masers vs. Extended Spiral-Arm Networks", fontsize=17.0, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.908, "Solid: primary Table 2 fits · Dash-dot: additional constraints · Dashed: proposed extensions (R☉ = 8.122 kpc)", fontsize=11.6, style="italic", color=MUTED_SLATE, ha="center", va="center")

    mx, gx, cy, ch = 0.024, 0.022, 0.145, 0.720
    cw = (1.0 - 2 * mx - gx) / 2.0
    panels = [
        ("A", "Reid et al. (2019)", "Extended BDC v2.4 four-arm network", "R19", df_r19, MODEL_COLORS["R19"], "#EDF5FC", "#A8CEEE"),
        ("B", "Xu et al. (2023)", "Extended Fig. 5 network & branches", "X23", df_x23, MODEL_COLORS["X23"], "#FDF0F9", "#E8B4D9"),
    ]
    for idx, (badge, title, sub, mid, df_pts, bcol, tint, edge) in enumerate(panels):
        x0 = mx + idx * (cw + gx)
        _draw_card(fig, x0, cy, cw, ch, badge, title, sub, bcol, tint, edge)
        ax = fig.add_axes([x0 + (0.064 if idx == 0 else 0.044), cy + 0.072, cw - 0.095, ch - 0.192])
        ax.set_facecolor("white")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-13.5, 16.5)
        ax.set_ylim(-12.5, 17.5)
        for rad in (5, 10, 15):
            ax.add_patch(patches.Circle((0, 0), rad, fill=False, edgecolor=GRID_CIRCLE, lw=0.8, ls=":", zorder=1))
        ax.axhline(solar_r, color="#94A3B8", lw=0.8, ls="--", alpha=0.65, zorder=1.2)
        ax.axvline(0.0, color="#94A3B8", lw=0.8, ls="--", alpha=0.65, zorder=1.2)
        draw_galactic_bar(ax, mid, solar_r=solar_r, alpha=0.38, zorder=2.0)
        _plot_network_curves(ax, df_pts, df_meta, mid)
        ax.scatter(df_b1_only["x_kpc"], df_b1_only["y_kpc"], s=24, marker="^", color="#475569", edgecolor="white", lw=0.35, alpha=0.85, zorder=8)
        ax.scatter(df_lin7["x_kpc"], df_lin7["y_kpc"], s=56, marker="o", color=CRIMSON, edgecolor="white", lw=0.75, zorder=10)
        ax.scatter([0.0], [0.0], s=55, marker="+", color=NAVY, lw=1.7, zorder=11)
        ax.scatter([0.0], [solar_r], s=32, marker="o", facecolor=GOLD, edgecolor=NAVY, lw=0.9, zorder=11)
        ax.set_xlabel("X (kpc)", fontsize=11.8, fontweight="bold", color=SLATE)
        if idx == 0:
            ax.set_ylabel("Y (kpc)", fontsize=11.8, fontweight="bold", color=SLATE)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=10.5)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CRIMSON, markeredgecolor="white", markersize=8.0, label="New Lin (2026) far-side masers (N = 7)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#475569", markeredgecolor="white", markersize=6.8, label="Other Table B1 far-side masers (N = 34)"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Sagittarius-Carina"], lw=2.4, label="Sagittarius / Carina"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Perseus"], lw=2.4, label="Perseus"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Norma"], lw=2.4, label="Norma"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Outer"], lw=2.4, label="Outer"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=3, frameon=False, prop={"size": 9.8, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=BG_WHITE)
    plt.close(fig)


def generate_fig_b5_03_uncertainty(res: dict[str, Any], out_path: Path) -> None:
    """Figure B5.3: Junction separation uncertainty (S1/S2/S3) and arm association probabilities."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    df_s = res["df_src_junction"].sort_values("s1_sep_nominal_kpc", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(11.8, 6.4), dpi=240, facecolor=BG_WHITE)
    fig.text(0.5, 0.946, "Experiment B5.3: Distance Uncertainty & Arm-Association Ambiguity", fontsize=17.0, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.900, "S1: adopted (parallax + 3DKD) · S2: 3DKD only · S3: parallax likelihood (EDSD L = 2 kpc) · Probabilities from Lin et al. (2026) Table 2", fontsize=10.6, style="italic", color=MUTED_SLATE, ha="center", va="center")

    mx, gx, cy, ch = 0.024, 0.024, 0.145, 0.715
    cw = (1.0 - 2 * mx - gx) / 2.0

    # Panel A: Separations from Xu nominal junction
    _draw_card(fig, mx, cy, cw, ch, "A", "Distance to Xu nominal junction", "10,000 MC draws · thick bar 68%, thin 95%", "#0F766E", "#EDF7F6", "#99D5CF", hbar_h=0.105)
    ax1 = fig.add_axes([mx + 0.115, cy + 0.095, cw - 0.138, ch - 0.228])
    ax1.set_facecolor("white")
    y_pos = np.arange(len(df_s))[::-1]
    ax1.axvspan(0, 1.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax1.axvline(1.5, color=ORANGE, ls="-", lw=1.2, zorder=1)
    ax1.axvline(3.0, color=SLATE, ls="--", lw=1.1, zorder=1)

    for yi, (_, r) in zip(y_pos, df_s.iterrows()):
        # S1 (adopted): 95% + 68% + median
        ax1.plot([r["s1_sep_p025_kpc"], r["s1_sep_p975_kpc"]], [yi + 0.14, yi + 0.14], color=CRIMSON, lw=1.1, alpha=0.75, zorder=3)
        ax1.plot([r["s1_sep_p16_kpc"], r["s1_sep_p84_kpc"]], [yi + 0.14, yi + 0.14], color=CRIMSON, lw=3.0, zorder=4)
        ax1.scatter([r["s1_sep_median_kpc"]], [yi + 0.14], s=36, color=CRIMSON, edgecolor="white", lw=0.6, zorder=5)
        # S2 (3DKD)
        ax1.scatter([r["s2_sep_median_kpc"]], [yi], s=26, marker="s", color=MODEL_COLORS["R19"], edgecolor="white", lw=0.5, zorder=5)
        # S3 (parallax-only EDSD)
        ax1.plot([r["s3_edsd2_sep_p16_kpc"], r["s3_edsd2_sep_p84_kpc"]], [yi - 0.16, yi - 0.16], color="#64748B", lw=1.8, ls=":", zorder=3)
        ax1.scatter([r["s3_edsd2_sep_med_kpc"]], [yi - 0.16], s=28, marker="D", color="#64748B", edgecolor="white", lw=0.5, zorder=5)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_s["source_id"], fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, 10.5)
    ax1.set_xlabel("Planar separation from nominal junction (kpc)", fontsize=10.8, fontweight="bold", color=SLATE)
    ax1.grid(axis="x", linestyle=":", color=GRID_CIRCLE, lw=0.8)
    ax1.tick_params(axis="x", labelsize=10.0)

    # Panel B: Sagittarius vs Perseus association probabilities
    x2 = mx + cw + gx
    _draw_card(fig, x2, cy, cw, ch, "B", "Spiral-arm association probabilities", "Reid (2019)-informed priors (Lin Table 2)", "#9467BD", "#F5F0FA", "#D3B9E8", hbar_h=0.105)
    ax2 = fig.add_axes([x2 + 0.055, cy + 0.095, cw - 0.080, ch - 0.228])
    ax2.set_facecolor("white")
    sgr_p = np.where(df_s["preferred_arm"] == "Sagittarius", df_s["preferred_arm_prob"],
                     np.where(df_s["alternative_arm"] == "Sagittarius", df_s["alternative_arm_prob"], 0.0))
    per_p = np.where(df_s["preferred_arm"] == "Perseus", df_s["preferred_arm_prob"],
                     np.where(df_s["alternative_arm"] == "Perseus", df_s["alternative_arm_prob"], 0.0))
    bh = 0.34
    ax2.barh(y_pos + bh / 2, sgr_p, height=bh, color=CANONICAL_ARM_COLORS["Sagittarius-Carina"], edgecolor="white", lw=0.5, label="Sagittarius")
    ax2.barh(y_pos - bh / 2, per_p, height=bh, color=CANONICAL_ARM_COLORS["Perseus"], edgecolor="white", lw=0.5, label="Perseus")
    ax2.axvline(0.5, color=SLATE, ls="--", lw=1.0, alpha=0.75)

    for yi, sp, pp, sid in zip(y_pos, sgr_p, per_p, df_s["source_id"]):
        if sid == "G019.27+00.35":
            ax2.text(0.015, yi + bh / 2, "not top-2 (Outer: 0.28)", va="center", fontsize=7.4, style="italic", color=MUTED_SLATE)
        else:
            ax2.text(sp + 0.015, yi + bh / 2, f"{sp:.2f}", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
        ax2.text(pp + 0.015, yi - bh / 2, f"{pp:.2f}", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
        if sid in {"G011.90-00.10", "G015.09+00.19"}:
            ax2.axhspan(yi - 0.44, yi + 0.44, color="#FEF3C7", alpha=0.42, zorder=0)
            ax2.text(0.985, yi, "ambiguous", ha="right", va="center", fontsize=7.8, style="italic", fontweight="bold", color=ORANGE)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("Published association probability", fontsize=10.8, fontweight="bold", color=SLATE)
    ax2.grid(axis="x", linestyle=":", color=GRID_CIRCLE, lw=0.8)
    ax2.tick_params(axis="x", labelsize=10.0)

    handles = [
        Line2D([0], [0], marker="o", color=CRIMSON, markerfacecolor=CRIMSON, markersize=7.0, lw=2.5, label="S1: Adopted distance (68% & 95% MC)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=MODEL_COLORS["R19"], markersize=6.8, label="S2: 3DKD median"),
        Line2D([0], [0], marker="D", color="#64748B", markerfacecolor="#64748B", ls=":", markersize=6.0, label="S3: Parallax-only (EDSD 2 kpc, 68%)"),
        patches.Patch(facecolor=CANONICAL_ARM_COLORS["Sagittarius-Carina"], label="Sagittarius probability"),
        patches.Patch(facecolor=CANONICAL_ARM_COLORS["Perseus"], label="Perseus probability"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=3, frameon=False, prop={"size": 9.5, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=BG_WHITE)
    plt.close(fig)
