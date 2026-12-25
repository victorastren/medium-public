"""Diagnostic plotting functions for Experiment A7 (global spiral-arm networks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from .global_networks import BAR_SPECS
from .models import CANONICAL_ARM_COLORS, MODEL_COLORS
from .plotting import CARD_BORDER, GRID_COLOR, MUTED_SLATE, NAVY, SLATE, _apply_rcparams, _draw_card_header

PROVENANCE_COLORS = {
    "published_analytic": "#0f766e",
    "published_coordinates": "#1f6fb2",
    "digitized_geometry": "#d97706",
}


def draw_galactic_bar(
    ax: plt.Axes,
    model_id: str,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    native_rsun_kpc: float = 8.150,
    facecolor: str = "#CBD5E1",
    edgecolor: str = "#94A3B8",
    alpha: float = 0.42,
    zorder: float = 2.0,
) -> None:
    """Draw a subtle shaded Galactic bar ellipse translated to the harmonized frame."""
    spec = BAR_SPECS[model_id]
    cx = float(spec["center_x_kpc"])
    cy = float(spec["center_y_kpc"]) + (solar_r - native_rsun_kpc) if model_id in {"R19", "X23"} else 0.0
    # Ellipse width along local x (semi-minor * 2), height along local y (semi-major * 2)
    # Rotating clockwise by angle_from_plus_y_deg points the near end toward Q1 (+X, +Y).
    el = patches.Ellipse(
        (cx, cy),
        width=2.0 * float(spec["semi_minor_kpc"]),
        height=2.0 * float(spec["semi_major_kpc"]),
        angle=-float(spec["angle_from_plus_y_deg"]),
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.85,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(el)


def _draw_plane(ax: plt.Axes, lim: float, solar_r: float) -> None:
    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    for rad in (5, 10, 15, 20):
        if rad <= lim:
            ax.add_patch(patches.Circle((0, 0), rad, fill=False, edgecolor=GRID_COLOR, lw=0.9, ls=":", zorder=1))
    ax.axhline(solar_r, color="#94a3b8", lw=0.85, ls="--", alpha=0.70, zorder=1.5)
    ax.axvline(0.0, color="#94a3b8", lw=0.85, ls="--", alpha=0.70, zorder=1.5)
    ax.scatter([0.0], [0.0], marker="+", s=95, linewidths=2.0, color=NAVY, zorder=10)
    ax.scatter([0.0], [solar_r], marker="o", s=55, facecolor="#f5b700", edgecolor=NAVY, linewidth=1.1, zorder=11)
    ax.text(lim - 1.2, solar_r + 0.9, "Q2", fontsize=12, fontweight="bold", color=MUTED_SLATE, ha="right", va="bottom")
    ax.text(lim - 1.2, solar_r - 0.9, "Q1", fontsize=12, fontweight="bold", color=MUTED_SLATE, ha="right", va="top")
    ax.text(-lim + 1.2, solar_r + 0.9, "Q3", fontsize=12, fontweight="bold", color=MUTED_SLATE, ha="left", va="bottom")
    ax.text(-lim + 1.2, solar_r - 0.9, "Q4", fontsize=12, fontweight="bold", color=MUTED_SLATE, ha="left", va="top")
    ax.set_xticks(np.arange(-20, 21, 10))
    ax.set_yticks(np.arange(-20, 21, 10))
    ax.tick_params(labelsize=14.5)
    ax.set_xlabel("X (kpc)", fontsize=16.5, fontweight="bold", color=SLATE, labelpad=4)
    ax.set_ylabel("Y (kpc)", fontsize=16.5, fontweight="bold", color=SLATE, labelpad=4)


def generate_fig_a7_01_global_networks(
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    out_path: Path,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Diagnostic figure 1: Extended Reid (2019) and Xu (2023) global networks side by side."""
    _apply_rcparams()
    fig = plt.figure(figsize=(14.4, 8.2), dpi=220, facecolor="white")
    fig.text(0.5, 0.945, "Experiment A7: Reconstructed Global Spiral-Arm Networks", fontsize=24, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.896, f"Harmonized frame (R☉ = {solar_r:.3f} kpc): primary fits vs. published continuations & bar connections", fontsize=16.5, style="italic", color=MUTED_SLATE, ha="center", va="center")

    panels = [
        ("A", "Reid et al. (2019)", "BDC v2.4 extended four-arm network", "R19", df_r19, MODEL_COLORS["R19"]),
        ("B", "Xu et al. (2023)", "Masers, OB2 stars & Fig. 5 extensions", "X23", df_x23, MODEL_COLORS["X23"]),
    ]
    margin_x, gap_x, card_y, card_h = 0.030, 0.028, 0.135, 0.715
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0

    for idx, (badge, title, sub, mid, df_pts, bcol) in enumerate(panels):
        x0 = margin_x + idx * (card_w + gap_x)
        hbar = _draw_card_header(fig, x0, card_y, card_w, card_h, badge, title, sub, badge_color=bcol, title_pt=19.0, subtitle_pt=15.5)
        ax = fig.add_axes([x0 + 0.065, card_y + 0.075, card_w - 0.095, card_h - hbar - 0.100])
        _draw_plane(ax, lim=20.0, solar_r=solar_r)
        draw_galactic_bar(ax, mid, solar_r=solar_r, alpha=0.45)

        meta_m = df_meta[df_meta["model_id"] == mid]
        # Draw extensions underneath primary fits
        for _, mrow in meta_m.sort_values(by="constraint_status", key=lambda s: s == "primary_fit").iterrows():
            g = df_pts[df_pts["segment_id"] == mrow["segment_id"]].sort_values("point_index")
            if g.empty:
                continue
            arm_col = CANONICAL_ARM_COLORS.get(mrow["canonical_arm"], "#555555")
            st = mrow["constraint_status"]
            if st == "primary_fit":
                ls, lw_v, alpha = "-", 2.8, 0.96
            elif st == "supplementary_fit":
                ls, lw_v, alpha = "-.", 1.5, 0.80
            elif st == "additional_observational_constraint":
                ls, lw_v, alpha = "--", 1.75, 0.85
            else:
                ls, lw_v, alpha = "--", 1.55, 0.72
            ax.plot(g["x_harmonized_kpc"], g["y_harmonized_kpc"], color=arm_col, ls=ls, lw=lw_v, alpha=alpha, zorder=5 if st == "primary_fit" else 4)

    handles = [
        Line2D([0], [0], color=NAVY, lw=2.8, ls="-", label="Primary fit"),
        Line2D([0], [0], color=NAVY, lw=1.6, ls="-.", label="Supplementary OB2 fit (X23)"),
        Line2D([0], [0], color=NAVY, lw=1.7, ls="--", label="Extended / proposed continuation or bar connection"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=3, frameon=False, prop={"size": 13.5, "weight": "bold"}, labelcolor=NAVY)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def generate_fig_a7_02_geometry_provenance(
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    out_path: Path,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Diagnostic figure 2: Color curves by geometry_origin (analytic, published coords, digitized)."""
    _apply_rcparams()
    fig = plt.figure(figsize=(14.4, 8.2), dpi=220, facecolor="white")
    fig.text(0.5, 0.945, "Experiment A7: Geometry Provenance Map", fontsize=24, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.896, "Distinguishing analytical fits, imported BDC v2.4 loci, and vector-extracted Figure 5 paths", fontsize=16.0, style="italic", color=MUTED_SLATE, ha="center", va="center")

    panels = [
        ("A", "Reid et al. (2019)", "Table 2 analytic + BDC v2.4 coordinates", "R19", df_r19, MODEL_COLORS["R19"]),
        ("B", "Xu et al. (2023)", "Table 2 analytic + Fig. 5 vector paths", "X23", df_x23, MODEL_COLORS["X23"]),
    ]
    margin_x, gap_x, card_y, card_h = 0.030, 0.028, 0.135, 0.715
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0

    for idx, (badge, title, sub, mid, df_pts, bcol) in enumerate(panels):
        x0 = margin_x + idx * (card_w + gap_x)
        hbar = _draw_card_header(fig, x0, card_y, card_w, card_h, badge, title, sub, badge_color=bcol, title_pt=19.0, subtitle_pt=15.0)
        ax = fig.add_axes([x0 + 0.065, card_y + 0.075, card_w - 0.095, card_h - hbar - 0.100])
        _draw_plane(ax, lim=20.0, solar_r=solar_r)
        draw_galactic_bar(ax, mid, solar_r=solar_r, alpha=0.32)

        meta_m = df_meta[df_meta["model_id"] == mid]
        for _, mrow in meta_m.iterrows():
            g = df_pts[df_pts["segment_id"] == mrow["segment_id"]].sort_values("point_index")
            if g.empty:
                continue
            orig = mrow["geometry_origin"]
            col = PROVENANCE_COLORS.get(orig, "#64748b")
            lw_v = 2.8 if orig == "published_analytic" else 1.9
            ls_v = "-" if orig == "published_analytic" else "--"
            z = 6 if orig == "published_analytic" else 4
            ax.plot(g["x_harmonized_kpc"], g["y_harmonized_kpc"], color=col, ls=ls_v, lw=lw_v, alpha=0.88, zorder=z)

    handles = [
        Line2D([0], [0], color=PROVENANCE_COLORS["published_analytic"], lw=2.8, ls="-", label="published_analytic (Table 2 fits)"),
        Line2D([0], [0], color=PROVENANCE_COLORS["published_coordinates"], lw=2.0, ls="--", label="published_coordinates (BDC v2.4 *.2019)"),
        Line2D([0], [0], color=PROVENANCE_COLORS["digitized_geometry"], lw=2.0, ls="--", label="digitized_geometry (Xu+2023 Fig. 5 vector SVG)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=3, frameon=False, prop={"size": 12.6, "weight": "bold"}, labelcolor=NAVY)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def generate_fig_a7_03_global_model_overlay(
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    out_path: Path,
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Diagnostic figure 3: Overlay of R19 and X23 global networks preserving connectivity differences."""
    _apply_rcparams()
    fig = plt.figure(figsize=(10.5, 10.2), dpi=220, facecolor="white")
    fig.text(0.5, 0.952, "Experiment A7: Global Overlay — Reid (2019) vs. Xu (2023)", fontsize=21.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.914, f"Harmonized frame (R☉ = {solar_r:.3f} kpc) · Solid: primary fits · Dashed: extended / proposed paths", fontsize=14.5, style="italic", color=MUTED_SLATE, ha="center", va="center")

    ax = fig.add_axes([0.10, 0.145, 0.84, 0.735])
    _draw_plane(ax, lim=20.0, solar_r=solar_r)
    draw_galactic_bar(ax, "R19", solar_r=solar_r, alpha=0.28)

    for mid, df_pts, mcol in [("R19", df_r19, MODEL_COLORS["R19"]), ("X23", df_x23, MODEL_COLORS["X23"])]:
        meta_m = df_meta[df_meta["model_id"] == mid]
        for _, mrow in meta_m.iterrows():
            if mrow["constraint_status"] == "supplementary_fit":
                continue
            g = df_pts[df_pts["segment_id"] == mrow["segment_id"]].sort_values("point_index")
            if g.empty:
                continue
            is_prim = mrow["constraint_status"] == "primary_fit"
            ax.plot(
                g["x_harmonized_kpc"], g["y_harmonized_kpc"],
                color=mcol,
                ls="-" if is_prim else "--",
                lw=2.5 if is_prim else 1.45,
                alpha=0.92 if is_prim else 0.70,
                zorder=6 if is_prim else 4,
            )

    handles = [
        Line2D([0], [0], color=MODEL_COLORS["R19"], lw=2.8, ls="-", label="R19 primary fit"),
        Line2D([0], [0], color=MODEL_COLORS["R19"], lw=1.6, ls="--", label="R19 BDC v2.4 extended"),
        Line2D([0], [0], color=MODEL_COLORS["X23"], lw=2.8, ls="-", label="X23 primary maser fit"),
        Line2D([0], [0], color=MODEL_COLORS["X23"], lw=1.6, ls="--", label="X23 Fig. 5 proposed / bar"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.014), ncol=2, frameon=False, prop={"size": 13.0, "weight": "bold"}, labelcolor=NAVY, columnspacing=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
