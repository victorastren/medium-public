#!/usr/bin/env python3
"""
generate_extended_observations_figures.py

Generates Publication Figures 9-12 from the precomputed extended-observation
numerical dataset (data/logistic_growth_model_extended_observations.json):
  - images/extended_observations_parameter_identifiability.png
  - images/extended_observations_pairwise_ellipses.png
  - images/extended_observations_forecast_evolution.png
  - images/extended_observations_2026_comparison.png
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import ConnectionPatch, Ellipse
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, LogLocator, NullFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
IMAGES_DIR = PROJECT_DIR / "images"

DETAILED_JSON_PATH = DATA_DIR / "logistic_growth_model_extended_observations.json"
FIG_PUB_9_PATH = IMAGES_DIR / "extended_observations_parameter_identifiability.png"
FIG_PUB_10_PATH = IMAGES_DIR / "extended_observations_pairwise_ellipses.png"
FIG_PUB_11_PATH = IMAGES_DIR / "extended_observations_forecast_evolution.png"
FIG_PUB_12_PATH = IMAGES_DIR / "extended_observations_2026_comparison.png"

Y_ALL = np.array([
    1.1, 1.3, 1.5, 1.6,
    1.8, 1.9, 2.2, 2.5,
    2.9, 3.3, 3.7, 4.2,
    4.8, 5.2, 5.8, 6.6,
    7.4, 8.0, 8.6, 9.5,
    10.3, 10.9, 11.5, 12.2,
], dtype=float)
T_ALL = np.arange(len(Y_ALL), dtype=float)
RELATIVE_HORIZONS = [4, 8, 12, 20]
Z_95 = float(norm.ppf(0.975))


def logistic_theta(t: np.ndarray, K: float, r: float, t0: float) -> np.ndarray:
    """Three-parameter logistic curve N(t; K, r, t0) = K / (1 + exp(-r*(t - t0)))."""
    return K * expit(r * (t - t0))


def jacobian_theta(t: np.ndarray, K: float, r: float, t0: float) -> np.ndarray:
    """Exact n x 3 analytical Jacobian dN / d(K, r, t0)."""
    z = r * (t - t0)
    s = expit(z)
    one_minus_s = expit(-z)
    N = K * s
    dN_dK = s
    dN_dr = (t - t0) * N * one_minus_s
    dN_dt0 = -r * N * one_minus_s
    return np.column_stack([dN_dK, dN_dr, dN_dt0])


BG_WHITE = "#ffffff"
CARD_BG = "#f8fafc"
CARD_BORDER = "#cbd5e1"
NAVY = "#0f172a"
DARK_SLATE = "#1e293b"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#e2e8f0"
GUIDE_GREY = "#64748b"

BLUE = "#2563eb"
BLUE_BG = "#eff6ff"
BLUE_BDR = "#93c5fd"

ORANGE = "#ea580c"
ORANGE_BG = "#fff7ed"
ORANGE_BDR = "#fdba74"

GREEN = "#059669"
GREEN_BG = "#ecfdf5"
GREEN_BDR = "#6ee7b7"

PURPLE = "#7c3aed"
PURPLE_BG = "#f5f3ff"
PURPLE_BDR = "#c4b5fd"

RED_WARN = "#dc2626"
AMBER_SHADE = "#fef3c7"


def setup_rcparams():
    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.2,
    })


def plot_figure_10_pairwise_ellipses(payload: dict, output_path=None):
    """Publication Figure 10: Pairwise 95% Fisher-based confidence ellipses with zoomed insets."""
    exps = payload["experiments"]
    selected_n = [15, 18, 20, 24]
    sel_exps = [next(e for e in exps if e["n_obs"] == nv) for nv in selected_n]
    sel_colors = ["#DC2626", "#9333EA", "#2563EB", "#059669"]

    setup_rcparams()
    fig_w, fig_h = 15.6, 8.775
    fig_e = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    fig_e.text(
        0.50, 0.956,
        "Evolution of Parameter Confidence Regions",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig_e.text(
        0.50, 0.896,
        "Nominal 95% Fisher-based confidence ellipses across extended observation periods",
        fontsize=24.0, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    ax_bg_e = fig_e.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg_e.set_xlim(0.0, 1.0)
    ax_bg_e.set_ylim(0.0, 1.0)
    ax_bg_e.axis("off")

    y_card = 0.130
    h_card = 0.720
    w_card = 0.324
    x_cards = [0.006, 0.338, 0.670]
    hbar_h = 0.164
    top_card = y_card + h_card

    ellipse_cards = [
        ("A", "Saturation vs.\nGrowth Rate",     r"Joint confidence regions in $(K, r)$",    BLUE,   BLUE_BG,   BLUE_BDR),
        ("B", "Saturation vs.\nInflection Time", r"Joint confidence regions in $(K, t_0)$",  ORANGE, ORANGE_BG, ORANGE_BDR),
        ("C", "Growth Rate vs.\nInflection Time", r"Joint confidence regions in $(r, t_0)$", GREEN,  GREEN_BG,  GREEN_BDR),
    ]

    for (letter, title_c, sub_c, acc_col, bg_tint, bdr_col), px in zip(ellipse_cards, x_cards):
        ax_bg_e.add_patch(patches.FancyBboxPatch(
            (px, y_card), w_card, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg_e.add_patch(patches.FancyBboxPatch(
            (px, top_card - hbar_h), w_card, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))
        bx = px + 0.0195
        ty = top_card - 0.055
        rx = 0.0126
        ry = rx * (fig_w / fig_h)
        ax_bg_e.add_patch(patches.Ellipse(
            (bx, ty), width=2.0 * rx, height=2.0 * ry,
            facecolor=acc_col, edgecolor="none", zorder=3,
        ))
        ax_bg_e.text(bx, ty - 0.001, letter, fontsize=19.2, fontweight="bold", color=BG_WHITE, ha="center", va="center", zorder=4)
        ax_bg_e.text(bx + 0.0249, ty, title_c, fontsize=22.0, fontweight="bold", color=NAVY, ha="left", va="center", linespacing=1.10, zorder=4)
        ax_bg_e.text(px + 0.5 * w_card, top_card - 0.137, sub_c, fontsize=21.2, style="italic", color=SLATE, ha="center", va="center", zorder=4)

    plot_y = y_card + 0.112
    plot_h = h_card - hbar_h - 0.140

    # Identical inset dimensions across all three panels
    INSET_W, INSET_H = 0.445, 0.425

    pair_configs = [
        {
            "pname": "K_r",
            "indices": (0, 1),
            "left_pad": 0.084,
            "xlabel": "Saturation level K (millions)",
            "ylabel": r"Growth rate $r$ (per quarter)",
            "bounds": (0.0, 0.0),
            "xlim": (-64.0, 155.0),
            "ylim": (-0.008, 0.166),
            "xticks": [-50, 0, 50, 100, 150],
            "xticklabels": ["−50", "0", "50", "100", "150"],
            "yticks": [0.00, 0.04, 0.08, 0.12, 0.16],
            "yticklabels": ["0.00", "0.04", "0.08", "0.12", "0.16"],
            "zoom_xlim": (15.0, 35.0),
            "zoom_ylim": (0.125, 0.161),
            "zoom_xticks": [15, 25, 35],
            "zoom_yticks": [0.13, 0.145, 0.16],
            "zoom_yticklabels": ["0.13", "0.145", "0.16"],
            "inset_pos": [0.528, 0.140, INSET_W, INSET_H],  # Lower-right corner (above r=0)
            "connectors": [((15.0, 0.125), (0.0, 1.0)), ((35.0, 0.125), (1.0, 1.0))],
        },
        {
            "pname": "K_t0",
            "indices": (0, 2),
            "left_pad": 0.066,
            "xlabel": "Saturation level K (millions)",
            "ylabel": r"Inflection time $t_0$ (quarters)",
            "bounds": (0.0, None),
            "xlim": (-62.0, 155.0),
            "ylim": (6.0, 57.5),
            "xticks": [-50, 0, 50, 100, 150],
            "xticklabels": ["−50", "0", "50", "100", "150"],
            "yticks": [10, 20, 30, 40, 50],
            "yticklabels": ["10", "20", "30", "40", "50"],
            "zoom_xlim": (15.0, 35.0),
            "zoom_ylim": (17.0, 27.0),
            "zoom_xticks": [15, 25, 35],
            "zoom_yticks": [18, 22, 26],
            "zoom_yticklabels": ["18", "22", "26"],
            "inset_pos": [0.104, 0.590, 0.415, 0.395],  # Upper-left corner (clear of left spine, y-ticks & ellipses)
            "connectors": [((15.0, 27.0), (0.0, 0.0)), ((35.0, 27.0), (1.0, 0.0))],
        },
        {
            "pname": "r_t0",
            "indices": (1, 2),
            "left_pad": 0.066,
            "xlabel": r"Growth rate $r$ (per quarter)",
            "ylabel": r"Inflection time $t_0$ (quarters)",
            "bounds": (0.0, None),
            "xlim": (-0.006, 0.163),
            "ylim": (6.0, 57.5),
            "xticks": [0.00, 0.05, 0.10, 0.15],
            "xticklabels": ["0.00", "0.05", "0.10", "0.15"],
            "yticks": [10, 20, 30, 40, 50],
            "yticklabels": ["10", "20", "30", "40", "50"],
            "zoom_xlim": (0.125, 0.161),
            "zoom_ylim": (17.0, 27.0),
            "zoom_xticks": [0.13, 0.145, 0.16],
            "zoom_xticklabels": ["0.13", "0.145", "0.16"],
            "zoom_yticks": [18, 22, 26],
            "zoom_yticklabels": ["18", "22", "26"],
            "inset_pos": [0.165, 0.548, INSET_W, INSET_H],  # Upper-left corner (clear of r=0 boundary)
            "connectors": [((0.125, 17.0), (1.0, 0.0)), ((0.125, 27.0), (1.0, 1.0))],
        },
    ]

    def draw_ellipses_on_axes(target_ax, pname: str, i_idx: int, j_idx: int, marker_size: float, lw_scale: float = 1.0):
        for e_item, col in zip(sel_exps, sel_colors):
            bp = e_item["best_parameters"]
            theta_vec = [bp["K"], bp["r"], bp["t0"]]
            cx_val, cy_val = theta_vec[i_idx], theta_vec[j_idx]
            ell_info = e_item["uncertainty_and_linearization"]["ellipses_orig"][pname]
            a95 = ell_info["level_95"]["major_semiaxis"]
            b95 = ell_info["level_95"]["minor_semiaxis"]
            ang = ell_info["orientation_deg"]

            fill_patch = Ellipse(
                (cx_val, cy_val), width=2.0 * a95, height=2.0 * b95, angle=ang,
                facecolor=col, alpha=0.10, edgecolor="none", clip_on=True, zorder=3,
            )
            edge_patch = Ellipse(
                (cx_val, cy_val), width=2.0 * a95, height=2.0 * b95, angle=ang,
                facecolor="none", edgecolor=col, lw=2.1 * lw_scale, clip_on=True, zorder=4,
            )
            target_ax.add_patch(fill_patch)
            target_ax.add_patch(edge_patch)
            target_ax.scatter(
                [cx_val], [cy_val],
                s=marker_size, facecolor=col, edgecolor=BG_WHITE, lw=1.35 * lw_scale,
                clip_on=True, zorder=5,
            )

    for cfg, px in zip(pair_configs, x_cards):
        lpad = cfg["left_pad"]
        pw = w_card - lpad - 0.010
        ax = fig_e.add_axes([px + lpad, plot_y, pw, plot_h], zorder=2)
        ax.set_facecolor(BG_WHITE)
        ax.grid(True, ls="--", lw=0.85, color=GRID_COLOR, zorder=1)
        ax.set_axisbelow(True)

        b0, b1 = cfg["bounds"]
        if b0 is not None:
            ax.axvline(b0, color=RED_WARN, ls=":", lw=1.65, zorder=2)
        if b1 is not None:
            ax.axhline(b1, color=RED_WARN, ls=":", lw=1.65, zorder=2)

        i_idx, j_idx = cfg["indices"]
        draw_ellipses_on_axes(ax, cfg["pname"], i_idx, j_idx, marker_size=56.0, lw_scale=1.0)

        ax.set_xlim(*cfg["xlim"])
        ax.set_ylim(*cfg["ylim"])
        ax.xaxis.set_major_locator(FixedLocator(cfg["xticks"]))
        ax.xaxis.set_major_formatter(FixedFormatter(cfg["xticklabels"]))
        ax.yaxis.set_major_locator(FixedLocator(cfg["yticks"]))
        ax.yaxis.set_major_formatter(FixedFormatter(cfg["yticklabels"]))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", labelsize=17.0, labelcolor=DARK_SLATE, length=4.8, width=1.15, color="#94a3b8", pad=4)
        xlabel_x = (0.170 - lpad) / pw if cfg["pname"] in ("K_r", "K_t0") else (0.172 - lpad) / pw
        ax.set_xlabel(cfg["xlabel"], x=xlabel_x, fontsize=19.8, fontweight="bold", color=SLATE, labelpad=7)
        ax.set_ylabel(cfg["ylabel"], y=0.465, fontsize=19.6, fontweight="bold", color=SLATE, labelpad=5)

        # Neutral zoom rectangle on main panel
        zx0, zx1 = cfg["zoom_xlim"]
        zy0, zy1 = cfg["zoom_ylim"]
        zoom_rect = patches.Rectangle(
            (zx0, zy0), zx1 - zx0, zy1 - zy0,
            fill=False, edgecolor="#64748b", linestyle="--", linewidth=1.15, alpha=0.90, zorder=6,
        )
        ax.add_patch(zoom_rect)

        # Consistent magnified inset
        ax_in = ax.inset_axes(cfg["inset_pos"], zorder=8)
        ax_in.set_facecolor(BG_WHITE)
        ax_in.grid(True, ls="--", lw=0.70, color=GRID_COLOR, zorder=1)
        ax_in.set_axisbelow(True)
        draw_ellipses_on_axes(ax_in, cfg["pname"], i_idx, j_idx, marker_size=46.0, lw_scale=0.95)

        ax_in.set_xlim(zx0, zx1)
        ax_in.set_ylim(zy0, zy1)
        ax_in.xaxis.set_major_locator(FixedLocator(cfg["zoom_xticks"]))
        if "zoom_xticklabels" in cfg:
            ax_in.xaxis.set_major_formatter(FixedFormatter(cfg["zoom_xticklabels"]))
        ax_in.yaxis.set_major_locator(FixedLocator(cfg["zoom_yticks"]))
        ax_in.yaxis.set_major_formatter(FixedFormatter(cfg["zoom_yticklabels"]))
        ax_in.tick_params(axis="both", which="major", labelsize=14.2, labelcolor=DARK_SLATE, length=3.5, width=1.0, color="#94a3b8", pad=3)
        for sp in ax_in.spines.values():
            sp.set_edgecolor("#64748b")
            sp.set_linewidth(1.15)

        # Thin neutral connectors between zoom box and inset corners
        for xy_data, xy_in_axes in cfg["connectors"]:
            con = ConnectionPatch(
                xyA=xy_data, coordsA=ax.transData,
                xyB=xy_in_axes, coordsB=ax_in.transAxes,
                color="#94a3b8", linewidth=0.95, linestyle="-", alpha=0.85, zorder=7,
            )
            ax.add_artist(con)

    leg_x = x_cards[0]
    leg_w = (x_cards[-1] + w_card) - leg_x
    leg_y = 0.012
    leg_h = y_card - leg_y - 0.014
    ax_bg_e.add_patch(patches.FancyBboxPatch(
        (leg_x, leg_y), leg_w, leg_h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
    ))

    raw_handles = [
        Line2D([0], [0], color=col, lw=3.2, marker="o", ms=9.2, mfc=col, mec=BG_WHITE, mew=1.5, label=f"n = {e_item['n_obs']} ({e_item['last_quarter']})")
        for e_item, col in zip(sel_exps, sel_colors)
    ] + [Line2D([0], [0], color=RED_WARN, lw=2.4, ls=":", label="Boundary (K = 0 or r = 0)")]
    # Column-major order for ncol=3 so row 1 shows n=15, 18, 20 and row 2 shows n=24, Boundary
    leg_handles = [raw_handles[0], raw_handles[3], raw_handles[1], raw_handles[4], raw_handles[2]]
    leg_e = fig_e.legend(
        handles=leg_handles, loc="center",
        bbox_to_anchor=(leg_x + 0.030, leg_y, leg_w - 0.060, leg_h),
        bbox_transform=fig_e.transFigure, mode="expand",
        ncol=3, frameon=False,
        fontsize=19.2, labelspacing=0.34, handlelength=1.9, handletextpad=0.50, borderaxespad=0.0,
    )
    for text in leg_e.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    target_ellipses = Path(output_path) if output_path is not None else FIG_PUB_10_PATH
    target_ellipses.parent.mkdir(parents=True, exist_ok=True)
    fig_e.savefig(target_ellipses, dpi=300, facecolor=BG_WHITE)
    plt.close(fig_e)
    print(f"[OK] Saved {target_ellipses}")


def create_publication_2x2_canvas(
    title: str,
    subtitle: str,
    panels_meta: list[tuple],
    title_fontsize: float = 22.0,
    subtitle_fontsize: float = 21.2,
):
    """
    Create 15.6 x 15.0 in (300 dpi) 2x2 publication canvas matching the exact
    font hierarchy and card header proportions of Figures 2, 3, 7, 8, and 9.
    """
    setup_rcparams()
    fig_w, fig_h = 15.6, 15.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # Global Title & Subtitle (exact 29.5 pt / 24.0 pt hierarchy of Figures 2, 3, 7, 8)
    fig.text(0.50, 0.967, title, fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.50, 0.927, subtitle, fontsize=24.0, style="italic", color=MUTED_SLATE, ha="center", va="center")

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    card_coords = [
        (0.014, 0.464, 0.478, 0.424),
        (0.508, 0.464, 0.478, 0.424),
        (0.014, 0.018, 0.478, 0.424),
        (0.508, 0.018, 0.478, 0.424),
    ]
    hbar_h = 0.094  # Generous header accommodating 1- and 2-line 20.2 pt subtitles cleanly

    axes = []
    for (letter, ptitle, psub, acc, bg_tint, bdr), (cx, cy, cw, ch) in zip(panels_meta, card_coords):
        ax_bg.add_patch(patches.FancyBboxPatch(
            (cx, cy), cw, ch,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg.add_patch(patches.FancyBboxPatch(
            (cx, cy + ch - hbar_h), cw, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=bg_tint, edgecolor=bdr, linewidth=1.25, zorder=2,
        ))
        bx = cx + 0.023
        by = cy + ch - 0.023
        rx = 0.0142
        ry = rx * (fig_w / fig_h)
        ax_bg.add_patch(patches.Ellipse((bx, by), 2.0 * rx, 2.0 * ry, facecolor=acc, edgecolor="none", zorder=3))
        ax_bg.text(bx, by - 0.0005, letter, fontsize=19.8, fontweight="bold", color=BG_WHITE, ha="center", va="center", zorder=4)
        ax_bg.text(bx + 0.0265, by, ptitle, fontsize=title_fontsize, fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)
        ax_bg.text(
            cx + 0.014, cy + ch - 0.045, psub,
            fontsize=subtitle_fontsize, style="italic", color=SLATE,
            ha="left", va="top", linespacing=1.16, zorder=4,
        )

        ax = fig.add_axes([cx + 0.084, cy + 0.068, cw - 0.098, ch - hbar_h - 0.088], zorder=2)
        ax.set_facecolor(BG_WHITE)
        ax.grid(True, linestyle="--", linewidth=0.85, color=GRID_COLOR, zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", labelsize=17.6, labelcolor=DARK_SLATE, length=5.0, width=1.2, color="#94a3b8", pad=5)
        axes.append(ax)

    return fig, axes


def plot_figure_9_parameter_identifiability(payload: dict):
    """Publication Figure 9: Evolution of Parameter Identifiability (A: E1-A, B: E1-C, C: E2-A, D: E2-D)."""
    exps = payload["experiments"]
    n_all = np.array([e["n_obs"] for e in exps], dtype=float)
    is_fin = np.array([e["fit_status"] == "finite_optimum" for e in exps], dtype=bool)
    n_fin = n_all[is_fin]

    K_fin = np.array([e["best_parameters"]["K"] for e in exps if e["fit_status"] == "finite_optimum"])
    t0_fin = np.array([e["best_parameters"]["t0"] for e in exps if e["fit_status"] == "finite_optimum"])
    y_end_all = np.array([e["observed_counts"][-1] for e in exps])

    lam_ref = np.array([e["fisher_fixed_reference"]["eigenvalues"] for e in exps])
    cond_ref = np.array([e["fisher_fixed_reference"]["condition_number"] for e in exps])
    cond_fit = np.array([
        e["fisher_fitted_specific_scaling"]["condition_number"]
        for e in exps if e["fit_status"] == "finite_optimum"
    ])
    cond_com = np.array([
        e["fisher_fitted_common_scaling"]["condition_number"]
        for e in exps if e["fit_status"] == "finite_optimum"
    ])

    fig, (axA, axB, axC, axD) = create_publication_2x2_canvas(
        "Evolution of Parameter Identifiability",
        "Logistic growth model across extended observation periods",
        [
            ("A", "Saturation Level K", "Evolution of the estimated saturation level", BLUE, BLUE_BG, BLUE_BDR),
            ("B", r"Inflection Time $t_0$", "Estimated timing of maximum\nabsolute growth rate", ORANGE, ORANGE_BG, ORANGE_BDR),
            ("C", "Fisher Information Eigenvalues", r"Absolute eigenvalues at the fixed reference $\boldsymbol{\theta}_*$", GREEN, GREEN_BG, GREEN_BDR),
            ("D", r"Spectral Condition Number $\kappa$", "Fixed reference and estimated parameters\nusing common scales", PURPLE, PURPLE_BG, PURPLE_BDR),
        ],
    )

    def shade_exp_limit(ax, label_text: str | None = None, y_top_frac: float = 0.94):
        ax.axvspan(7.5, 14.5, facecolor="#f1f5f9", alpha=0.85, zorder=0)
        ax.axvline(14.5, color="#64748b", linestyle=":", linewidth=1.6, zorder=2)
        if label_text is not None:
            ax.text(
                11.0, y_top_frac, label_text,
                transform=ax.get_xaxis_transform(),
                fontsize=17.2, style="italic", fontweight="bold", color=MUTED_SLATE,
                ha="center", va="top", linespacing=1.16, zorder=5,
            )

    x_ticks_pub = [8, 12, 15, 20, 24]

    # Panel A: Saturation level K (from E1, panel A, without q = 0 reference)
    shade_exp_limit(axA, label_text="No finite optimal\nsaturation level\n(n = 8\u201314)")
    axA.set_yscale("log")
    axA.plot(
        n_fin, K_fin,
        color=BLUE, lw=3.0, marker="o", ms=8.8, mfc=BLUE, mec=BG_WHITE, mew=1.6,
        label=r"Estimated $\boldsymbol{\hat{K}}_{\mathbf{n}}$", zorder=4,
    )
    axA.plot(
        n_all, y_end_all,
        color=GUIDE_GREY, lw=2.2, ls="--",
        label="Last observed\nsubscriber count", zorder=3,
    )
    axA.text(
        11.0, 9.5, r"$\boldsymbol{K \to \infty}$",
        fontsize=22.4, fontweight="bold", color=NAVY, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.36,rounding_size=0.18", facecolor=BG_WHITE, edgecolor=CARD_BORDER, lw=1.25),
        zorder=5,
    )
    axA.set_xlim(7.5, 24.5)
    axA.set_ylim(0.75, 200.0)
    axA.set_xticks(x_ticks_pub)
    axA.set_xlabel("Number of observations n", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axA.set_ylabel("Subscribers (millions)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axA.legend(
        loc="lower right", bbox_to_anchor=(0.955, 0.030), fontsize=17.4,
        borderpad=0.34, labelspacing=0.28, handlelength=1.35, handletextpad=0.36,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    # Panel B: Inflection time t0 (from E1, panel C)
    shade_exp_limit(axB, label_text="No finite\ninflection time\n(n = 8\u201314)")
    axB.plot(
        n_fin, t0_fin,
        color=GREEN, lw=3.0, marker="o", ms=8.8, mfc=GREEN, mec=BG_WHITE, mew=1.6,
        zorder=4, label=r"Estimated $\boldsymbol{\hat{t}}_{\mathbf{0,n}}$",
    )
    axB.plot(
        n_all, n_all - 1.0,
        color=GUIDE_GREY, lw=2.2, ls="--",
        zorder=3, label="End of observation\n" + r"period $\boldsymbol{t}_{\mathbf{n}} = \boldsymbol{n} - \mathbf{1}$",
    )
    axB.text(
        11.0, 17.5, r"$\boldsymbol{t}_{\mathbf{0}} \boldsymbol{\to} \boldsymbol{\infty}$",
        fontsize=22.4, fontweight="bold", color=NAVY, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.36,rounding_size=0.18", facecolor=BG_WHITE, edgecolor=CARD_BORDER, lw=1.25),
        zorder=5,
    )
    axB.set_xlim(7.5, 24.5)
    axB.set_ylim(1.8, 37.5)
    axB.set_xticks(x_ticks_pub)
    axB.set_xlabel("Number of observations n", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axB.set_ylabel("Quarters since Q1 2020", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)
    axB.legend(
        loc="lower right", bbox_to_anchor=(0.955, 0.030), fontsize=17.2,
        borderpad=0.34, labelspacing=0.28, handlelength=1.35, handletextpad=0.36,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    # Panel C: Fisher information eigenvalues at fixed reference (from E2, panel A)
    eig_colors = [BLUE, ORANGE, GREEN]
    eig_labels = [
        r"$\boldsymbol{\lambda}_{\mathbf{1}}$",
        r"$\boldsymbol{\lambda}_{\mathbf{2}}$",
        r"$\boldsymbol{\lambda}_{\mathbf{3}}$",
    ]
    axC.set_yscale("log")
    for j in range(3):
        axC.plot(
            n_all, lam_ref[:, j],
            color=eig_colors[j], lw=3.0, marker="o", ms=8.0, mfc=eig_colors[j], mec=BG_WHITE, mew=1.35,
            label=eig_labels[j], zorder=4,
        )
    axC.set_xlim(7.5, 24.5)
    axC.set_ylim(0.025, 3.0e5)
    axC.yaxis.set_major_locator(FixedLocator([1e0, 1e2, 1e4]))
    axC.yaxis.set_major_formatter(FixedFormatter([r"$10^{0}$", r"$10^{2}$", r"$10^{4}$"]))
    axC.yaxis.set_minor_locator(LogLocator(base=10.0, subs=[1.0]))
    axC.yaxis.set_minor_formatter(NullFormatter())
    axC.tick_params(axis="y", which="minor", length=0)
    axC.set_xticks(x_ticks_pub)
    axC.set_xlabel("Number of observations n", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axC.set_ylabel(r"Eigenvalue $\lambda_j(\widetilde{\mathcal{I}}_{n,*})$", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axC.legend(
        loc="lower right", bbox_to_anchor=(0.965, 0.030), ncol=3, fontsize=21.5,
        columnspacing=0.95, handlelength=1.45, handletextpad=0.38, borderpad=0.38,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    # Panel D: Spectral condition number kappa (common scaling D_* only)
    shade_exp_limit(axD, label_text=None)
    axD.set_yscale("log")
    axD.plot(
        n_all, cond_ref,
        color=SLATE, lw=2.6, ls="--", marker="s", ms=7.4,
        label=r"Fixed reference parameters ($\boldsymbol{\theta}_{\boldsymbol{*}}$)",
        zorder=3,
    )
    axD.plot(
        n_fin, cond_com,
        color=ORANGE, lw=3.0, ls="-", marker="o", ms=8.6, mfc=ORANGE, mec=BG_WHITE, mew=1.5,
        label=r"Estimated parameters ($\boldsymbol{\hat{\theta}}_{\mathbf{n}}$)",
        zorder=4,
    )
    axD.set_xlim(7.5, 24.5)
    axD.set_ylim(10.0, 3.0e7)
    axD.yaxis.set_major_locator(FixedLocator([1e2, 1e4, 1e6]))
    axD.yaxis.set_major_formatter(FixedFormatter([r"$10^{2}$", r"$10^{4}$", r"$10^{6}$"]))
    axD.yaxis.set_minor_locator(LogLocator(base=10.0, subs=[1.0]))
    axD.yaxis.set_minor_formatter(NullFormatter())
    axD.tick_params(axis="y", which="minor", length=0)
    axD.set_xticks(x_ticks_pub)
    axD.set_xlabel("Number of observations n", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axD.set_ylabel(r"Condition number $\kappa$", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axD.legend(
        loc="lower left", bbox_to_anchor=(0.015, 0.022), fontsize=17.8,
        borderpad=0.30, labelspacing=0.26, handlelength=1.25, handletextpad=0.34,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    fig.savefig(FIG_PUB_9_PATH, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {FIG_PUB_9_PATH}")


def plot_figure_11_forecast_evolution(payload: dict):
    """Publication Figure 11: Forecast Evolution and Predictive Uncertainty (A..D)."""
    exps = payload["experiments"]

    fig, (axA, axB, axC, axD) = create_publication_2x2_canvas(
        "Forecast Evolution and Predictive Uncertainty",
        "Effects of extending the observation period on forecast accuracy and uncertainty",
        [
            ("A", "Selected Growth Trajectories", "Fitted curves for selected observation\nperiods vs. 2020-2025 subscriber counts", BLUE, BLUE_BG, BLUE_BDR),
            ("B", "Forecasts for December 2025", "Predicted mean subscriber count and\n95% confidence intervals vs. actual count", ORANGE, ORANGE_BG, ORANGE_BDR),
            ("C", "Relative Forecast Uncertainty", "Delta-method relative standard error\nas a function of forecast horizon h", GREEN, GREEN_BG, GREEN_BDR),
            ("D", "Long-Term Growth Forecast", "Extrapolation through December 2030 with\n95% confidence band (n = 24 observations)", PURPLE, PURPLE_BG, PURPLE_BDR),
        ],
        title_fontsize=22.0,
        subtitle_fontsize=21.2,
    )

    q_ticks = [0, 8, 16, 23, 35, 43]
    q_labels = ["Q1'20", "Q1'22", "Q1'24", "Q4'25", "Q4'28", "Q4'30"]

    # -------------------------------------------------------------------------
    # Panel A: Selected growth trajectories through Q4 2030 (t = 0 .. 43)
    # -------------------------------------------------------------------------
    t_grid = np.linspace(0.0, 43.0, 320)
    sel_specs = [
        (8,  "#64748b", "--", "Q4 2021 (exp. limit)"),
        (15, "#dc2626", "-.", r"Q3 2023 ($\hat{K} = 46.8\text{ M}$)"),
        (18, "#ea580c", ":",  r"Q2 2024 ($\hat{K} = 37.5\text{ M}$)"),
        (20, "#2563eb", "-",  r"Q4 2024 ($\hat{K} = 24.6\text{ M}$)"),
        (24, "#059669", "-",  r"Q4 2025 ($\hat{K} = 19.7\text{ M}$)"),
    ]
    for nv, col, ls, lbl in sel_specs:
        e_item = next(e for e in exps if e["n_obs"] == nv)
        if e_item["fit_status"] == "finite_optimum":
            bp = e_item["best_parameters"]
            y_curve = logistic_theta(t_grid, bp["K"], bp["r"], bp["t0"])
        else:
            ef = e_item["exponential_fit"]
            y_curve = ef["A"] * np.exp(ef["r"] * t_grid)
        axA.plot(t_grid, y_curve, color=col, ls=ls, lw=2.8, label=lbl, zorder=3)

    axA.scatter(T_ALL, Y_ALL, s=54, facecolor=NAVY, edgecolor=BG_WHITE, lw=1.2, zorder=5, label="Observed 2020-2025")
    axA.set_xlim(-1.0, 44.0)
    axA.set_ylim(0.0, 52.0)
    axA.set_xticks(q_ticks)
    axA.set_xticklabels(q_labels, fontsize=15.2)
    axA.set_xlabel("Calendar quarter", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axA.set_ylabel("Subscribers (millions)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axA.legend(
        loc="upper left", bbox_to_anchor=(0.015, 0.975), fontsize=16.6,
        borderpad=0.32, labelspacing=0.28, handlelength=1.45, handletextpad=0.38,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    # -------------------------------------------------------------------------
    # Panel B: Forecasts for December 2025 (Q4 2025) vs. actual 12.2 million
    # -------------------------------------------------------------------------
    axB.axvspan(7.5, 14.5, facecolor="#f1f5f9", alpha=0.85, zorder=0)
    axB.axvline(14.5, color="#64748b", linestyle=":", linewidth=1.6, zorder=2)
    axB.axhline(12.2, color=NAVY, ls="--", lw=2.0, zorder=2)

    for e in exps:
        nv = e["n_obs"]
        fc_row = e["forecasts"]["fixed_calendar"]["Q4 2025"]
        m_val = fc_row["forecast_mean"]
        s_val = fc_row["forecast_std_mean"]
        c_stat = e["forecasts"]["covariance_status"]

        if e["fit_status"] != "finite_optimum":
            axB.scatter([nv], [m_val], s=76, facecolor=BG_WHITE, edgecolor=GUIDE_GREY, lw=2.2, marker="s", zorder=4)
        elif fc_row["is_in_sample"]:
            axB.scatter([nv], [m_val], s=105, facecolor=BLUE, edgecolor=NAVY, lw=1.8, marker="D", zorder=7)
        elif not c_stat.startswith("locally_regular"):
            if s_val is not None:
                ec = RED_WARN if (m_val - Z_95 * s_val <= 0.0) else ORANGE
                axB.errorbar([nv], [m_val], yerr=Z_95 * s_val, fmt="none", ecolor=ec, elinewidth=1.8, capsize=4.0, alpha=0.82, zorder=3)
            axB.scatter([nv], [m_val], s=84, facecolor="#fed7aa", edgecolor=ORANGE, lw=2.2, marker="^", zorder=5)
        else:
            if s_val is not None:
                axB.errorbar([nv], [m_val], yerr=Z_95 * s_val, fmt="none", ecolor=GREEN, elinewidth=2.1, capsize=4.2, zorder=4)
            axB.scatter([nv], [m_val], s=84, facecolor=GREEN, edgecolor=BG_WHITE, lw=1.5, marker="o", zorder=6)

    fin_fc_n = [e["n_obs"] for e in exps if e["fit_status"] == "finite_optimum" and not e["forecasts"]["fixed_calendar"]["Q4 2025"]["is_in_sample"]]
    fin_fc_m = [e["forecasts"]["fixed_calendar"]["Q4 2025"]["forecast_mean"] for e in exps if e["fit_status"] == "finite_optimum" and not e["forecasts"]["fixed_calendar"]["Q4 2025"]["is_in_sample"]]
    axB.plot(fin_fc_n, fin_fc_m, color=SLATE, lw=1.8, alpha=0.75, zorder=3)

    axB.set_xlim(7.5, 24.5)
    axB.set_ylim(8.5, 35.8)
    axB.set_xticks([8, 12, 15, 20, 24])
    axB.set_xlabel("Number of observations n", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axB.set_ylabel("Q4 2025 mean (millions)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axB.legend(
        handles=[
            Line2D([0], [0], color="none", marker="s", ms=8.4, mfc=BG_WHITE, mec=GUIDE_GREY, mew=2.0, label="Exponential limit (no logistic CI)"),
            Line2D([0], [0], color=ORANGE, lw=1.8, marker="^", ms=8.8, mfc="#fed7aa", mec=ORANGE, label="Nominal 95% confidence interval"),
            Line2D([0], [0], color="none", marker="D", ms=9.2, mfc=BLUE, mec=NAVY, mew=1.6, label="In-sample fitted mean (n = 24)"),
            Line2D([0], [0], color=NAVY, ls="--", lw=2.0, label="Actual Q4 2025 (12.2 M)"),
        ],
        loc="upper right", bbox_to_anchor=(0.980, 0.978), fontsize=16.6,
        borderpad=0.32, labelspacing=0.28, handlelength=1.45, handletextpad=0.38,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    # -------------------------------------------------------------------------
    # Panel C: Relative Forecast Uncertainty vs. Forecast Horizon h
    # -------------------------------------------------------------------------
    axC.set_yscale("log")
    horizons = np.array(RELATIVE_HORIZONS, dtype=float)
    rel_specs = [
        (15, "#dc2626", "--", "Q3 2023"),
        (18, "#ea580c", "-.", "Q2 2024"),
        (20, "#2563eb", "-",  "Q4 2024"),
        (24, "#059669", "-",  "Q4 2025"),
    ]
    for nv, col, ls, lbl in rel_specs:
        e_item = next(e for e in exps if e["n_obs"] == nv)
        rel_stds = [
            e_item["forecasts"]["relative_horizons"][f"h_{h}"]["forecast_std_mean"]
            / e_item["forecasts"]["relative_horizons"][f"h_{h}"]["forecast_mean"]
            for h in RELATIVE_HORIZONS
        ]
        axC.plot(
            horizons, rel_stds,
            color=col, ls=ls, lw=3.0, marker="o", ms=8.4, mfc=col, mec=BG_WHITE, mew=1.4,
            label=lbl, zorder=4,
        )

    axC.set_xlim(2.8, 21.2)
    axC.set_ylim(0.0085, 0.72)
    axC.set_xticks(RELATIVE_HORIZONS)
    axC.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.10, 0.20, 0.50]))
    axC.yaxis.set_major_formatter(FixedFormatter(["1%", "2%", "5%", "10%", "20%", "50%"]))
    axC.yaxis.set_minor_locator(LogLocator(base=10.0, subs=[1.0]))
    axC.yaxis.set_minor_formatter(NullFormatter())
    axC.tick_params(axis="y", which="minor", length=0)
    axC.set_xlabel("Forecast horizon h (quarters)", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axC.set_ylabel(r"Relative std error $\sigma_N / \hat{N}$", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axC.legend(
        loc="upper left", bbox_to_anchor=(0.018, 0.975), fontsize=16.8,
        borderpad=0.32, labelspacing=0.28, handlelength=1.55, handletextpad=0.38,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    # -------------------------------------------------------------------------
    # Panel D: Long-Term Subscriber Growth Forecast through Q4 2030 (n = 24)
    # -------------------------------------------------------------------------
    e24 = next(e for e in exps if e["n_obs"] == 24)
    bp24 = e24["best_parameters"]
    K24, r24, t024 = bp24["K"], bp24["r"], bp24["t0"]
    C24 = np.array(e24["uncertainty_and_linearization"]["covariance_matrix"], dtype=float)

    t_est = np.linspace(0.0, 23.0, 140)
    y_est = logistic_theta(t_est, K24, r24, t024)

    t_fc = np.linspace(23.0, 43.0, 140)
    y_fc = logistic_theta(t_fc, K24, r24, t024)
    J_fc = jacobian_theta(t_fc, K24, r24, t024)
    var_fc = np.maximum(0.0, np.einsum("ti,ij,tj->t", J_fc, C24, J_fc))
    std_fc = np.sqrt(var_fc)
    lo_fc = y_fc - Z_95 * std_fc
    hi_fc = y_fc + Z_95 * std_fc

    axD.axvspan(23.0, 44.0, facecolor="#ecfdf5", alpha=0.55, zorder=0)
    axD.axvline(23.0, color="#64748b", ls="--", lw=1.8, zorder=2)
    axD.axhline(K24, color=SLATE, ls=":", lw=1.6, alpha=0.85, zorder=2)

    axD.fill_between(t_fc, lo_fc, hi_fc, facecolor=GREEN, alpha=0.22, edgecolor="none", zorder=2, label="95% pointwise confidence band")
    axD.plot(t_fc, lo_fc, color=GREEN, lw=1.2, alpha=0.65, zorder=3)
    axD.plot(t_fc, hi_fc, color=GREEN, lw=1.2, alpha=0.65, zorder=3)
    axD.plot(t_est, y_est, color=GREEN, lw=3.0, ls="-", zorder=4, label="Fitted curve")
    axD.plot(t_fc, y_fc, color=GREEN, lw=3.0, ls="--", zorder=4, label="Forecast mean (2026-2030)")
    axD.scatter(T_ALL, Y_ALL, s=54, facecolor=NAVY, edgecolor=BG_WHITE, lw=1.2, zorder=6, label="Observed 2020-2025")

    axD.text(
        17.2, 1.1, "Estimation\n(2020-2025)",
        fontsize=15.0, style="italic", fontweight="bold", color=MUTED_SLATE,
        ha="center", va="bottom", linespacing=1.18, zorder=5,
    )
    axD.text(
        33.5, 1.1, "Forecast\n(2026-2030)",
        fontsize=15.0, style="italic", fontweight="bold", color=GREEN,
        ha="center", va="bottom", linespacing=1.18, zorder=5,
    )
    axD.text(
        42.8, 20.65, r"$\hat{K} = 19.7\text{ M}$",
        fontsize=15.2, fontweight="bold", color=SLATE, ha="right", va="bottom", zorder=5,
    )

    axD.set_xlim(-1.0, 44.0)
    axD.set_ylim(0.0, 29.5)
    axD.set_yticks([0, 5, 10, 15, 20, 25])
    axD.set_xticks(q_ticks)
    axD.set_xticklabels(q_labels, fontsize=15.2)
    axD.set_xlabel("Calendar quarter", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=7)
    axD.set_ylabel("Subscribers (millions)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    axD.legend(
        loc="upper left", bbox_to_anchor=(0.015, 0.975), fontsize=16.6,
        borderpad=0.32, labelspacing=0.28, handlelength=1.45, handletextpad=0.38,
        frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER,
    )

    fig.savefig(FIG_PUB_11_PATH, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {FIG_PUB_11_PATH}")


def plot_figure_12_2026_comparison(payload: dict):
    """Publication Figure 12: Single-panel comparison of 2026 forecasts vs. actual observations."""
    setup_rcparams()
    exps = payload["experiments"]
    e24 = next(e for e in exps if e["n_obs"] == 24)
    bp24 = e24["best_parameters"]
    K24, r24, t024 = bp24["K"], bp24["r"], bp24["t0"]
    C24 = np.array(e24["uncertainty_and_linearization"]["covariance_matrix"], dtype=float)
    s2_24 = float(e24["goodness_of_fit_logistic"]["sigma2"])

    t_2026 = np.array([24.0, 25.0, 26.0], dtype=float)
    q_labels = ["Q1 2026", "Q2 2026", "Q3 2026"]
    actuals_2026 = np.array([12.5, 12.7, 13.1], dtype=float)

    means_2026 = logistic_theta(t_2026, K24, r24, t024)
    J_2026 = jacobian_theta(t_2026, K24, r24, t024)
    var_mean_2026 = np.maximum(0.0, np.einsum("ti,ij,tj->t", J_2026, C24, J_2026))
    std_obs_2026 = np.sqrt(var_mean_2026 + s2_24)
    half_pi = Z_95 * std_obs_2026
    pi_lo = means_2026 - half_pi
    pi_hi = means_2026 + half_pi

    fig_w, fig_h = 10.8, 6.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    ax_bg.add_patch(patches.FancyBboxPatch(
        (0.020, 0.028), 0.960, 0.944,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.35, zorder=1,
    ))

    fig.text(
        0.50, 0.918,
        "Forecasts and Actual Subscriber Counts in 2026",
        fontsize=21.6, fontweight="bold", color=NAVY, ha="center", va="center", zorder=3,
    )
    fig.text(
        0.50, 0.840,
        "Mean forecasts from the model fitted through December 2025,\n"
        "compared with observed counts and 95% prediction intervals",
        fontsize=15.8, style="italic", color=MUTED_SLATE,
        ha="center", va="center", linespacing=1.20, zorder=3,
    )

    ax = fig.add_axes([0.118, 0.244, 0.832, 0.512], zorder=2)
    ax.set_facecolor(BG_WHITE)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
    ax.set_axisbelow(True)

    x_idx = np.arange(len(q_labels), dtype=float)

    # Shaded 95% prediction interval boxes + vertical error bars with caps
    for xi, lo_i, hi_i in zip(x_idx, pi_lo, pi_hi):
        ax.add_patch(patches.FancyBboxPatch(
            (xi - 0.135, lo_i), 0.270, hi_i - lo_i,
            boxstyle="round,pad=0.0,rounding_size=0.024",
            facecolor="#dbeafe", edgecolor="#93c5fd", linewidth=0.95, alpha=0.85, zorder=2,
        ))
    ax.errorbar(
        x_idx, means_2026, yerr=half_pi,
        fmt="none", ecolor=BLUE, elinewidth=2.4, capsize=8.5, capthick=2.2, zorder=4,
    )

    # Forecast mean line + circular markers
    ax.plot(x_idx, means_2026, color=BLUE, lw=3.0, zorder=5)
    ax.scatter(x_idx, means_2026, s=118, facecolor=BLUE, edgecolor=BG_WHITE, lw=1.9, zorder=6)

    # Actual observed count dashed line + circular markers
    ax.plot(x_idx, actuals_2026, color=ORANGE, ls="--", lw=2.8, zorder=5)
    ax.scatter(x_idx, actuals_2026, s=118, facecolor=ORANGE, edgecolor=BG_WHITE, lw=1.9, zorder=6)

    # Numeric labels placed cleanly in open space without crossing series lines
    for xi, m_val, a_val in zip(x_idx, means_2026, actuals_2026):
        ax.text(
            xi - 0.160, m_val + 0.02, f"{m_val:.2f}",
            fontsize=14.0, fontweight="bold", color=BLUE,
            ha="right", va="center", zorder=7,
        )
        ax.annotate(
            f"{a_val:.1f}",
            xy=(xi, a_val), xytext=(0, -14), textcoords="offset points",
            fontsize=14.0, fontweight="bold", color=ORANGE,
            ha="center", va="top", zorder=7,
        )

    ax.set_xlim(-0.50, 2.38)
    ax.set_ylim(12.0, 15.05)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(q_labels, fontsize=14.6, fontweight="medium", color=DARK_SLATE)
    y_ticks = np.arange(12.0, 15.01, 0.5)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{v:.1f}" for v in y_ticks], fontsize=14.4, color=DARK_SLATE)
    ax.set_xlabel("Calendar quarter", fontsize=16.0, fontweight="bold", color=SLATE, labelpad=6)
    ax.set_ylabel("Subscribers (millions)", fontsize=16.0, fontweight="bold", color=SLATE, labelpad=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(axis="both", which="major", length=5.0, width=1.15, color="#94a3b8", pad=5)

    leg_handles = [
        Line2D([0], [0], color=BLUE, lw=3.0, marker="o", ms=9.0, mfc=BLUE, mec=BG_WHITE, mew=1.6, label="Forecast mean"),
        Line2D([0], [0], color=ORANGE, ls="--", lw=2.8, marker="o", ms=9.0, mfc=ORANGE, mec=BG_WHITE, mew=1.6, label="Actual count"),
        patches.Patch(facecolor="#dbeafe", edgecolor=BLUE, linewidth=1.4, label="95% prediction interval"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center", bbox_to_anchor=(0.50, 0.040),
        ncol=3, frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER, framealpha=0.98,
        fontsize=14.6, columnspacing=1.8, handlelength=2.0, handletextpad=0.55, borderpad=0.45,
    )
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    fig.savefig(FIG_PUB_12_PATH, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {FIG_PUB_12_PATH}")


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else IMAGES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(DETAILED_JSON_PATH.read_text(encoding="utf-8"))

    global FIG_PUB_9_PATH, FIG_PUB_10_PATH, FIG_PUB_11_PATH, FIG_PUB_12_PATH
    FIG_PUB_9_PATH = out_dir / "extended_observations_parameter_identifiability.png"
    FIG_PUB_10_PATH = out_dir / "extended_observations_pairwise_ellipses.png"
    FIG_PUB_11_PATH = out_dir / "extended_observations_forecast_evolution.png"
    FIG_PUB_12_PATH = out_dir / "extended_observations_2026_comparison.png"

    plot_figure_9_parameter_identifiability(payload)
    plot_figure_10_pairwise_ellipses(payload, FIG_PUB_10_PATH)
    plot_figure_11_forecast_evolution(payload)
    plot_figure_12_2026_comparison(payload)


if __name__ == "__main__":
    main()
