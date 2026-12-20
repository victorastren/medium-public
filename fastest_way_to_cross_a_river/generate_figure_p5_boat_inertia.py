#!/usr/bin/env python3
"""Generate Figure P5: Influence of Boat Inertia on Travel Times.

Produces a landscape PNG (2400 x 1356 px, 300 dpi) comparing
minimum total travel times at section PY13 across three representative discharge
conditions (S3 = 117.9 m³/s, S1 = 220.7 m³/s, S2Bis = 432.8 m³/s) for:
  1. Kinematic model (constant water-relative speed V = 1.5 m/s)
  2. Dynamic model — moving start (starts at equilibrium speed V = 1.5 m/s)
  3. Dynamic model — start from rest (includes initial acceleration)

All results use the E1_linear_bank_zero (PCHIP) empirical velocity profiles and
180-interval collocation solutions validated in e1_dynamic_reoptimized_comparison.csv,
cross-checked against Figure P4.2's empirical_navigation_regimes.csv.

Reuses the exact typography, font-size hierarchy, rounded card styling, and
color palette of Figures 8, 9, 11, P3, and P4 (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "rhone_pyrimont_boat_inertia.png"

E1_DYN_CSV = BASE_DIR / "outputs" / "phase3" / "dynamics_e1" / "e1_dynamic_reoptimized_comparison.csv"
REGIMES_CSV = BASE_DIR / "outputs" / "phase3" / "empirical" / "empirical_navigation_regimes.csv"

RECON_ID = "E1_linear_bank_zero"
SECTION_ID = "PY13"
BOAT_SPEED = 1.5

# Canvas & Figures 6-12 / P3-P4 exact scaling parity (FIG_W = 8.0 in, LOG_W = 10.0 -> FS = 0.80)
FIG_W = 8.0
LOG_W = 10.0
FS = FIG_W / LOG_W  # 0.80

LOG_H = 5.85
FIG_H = LOG_H * FS  # 4.68 in -> 2400 x 1404 px @ 300 dpi (~1.71:1 landscape)


def fs(pt: float) -> float:
    """Scale unified article font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale unified article linewidth to physical canvas."""
    return width * FS


# Unified article palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"

COLOR_KIN = "#438DCB"      # Blue (Kinematic model)
COLOR_KIN_TXT = "#24669E"  # Darker blue for crisp numerical labels
COLOR_DYN_MOV = "#22978B"  # Teal (Dynamic — moving start)
COLOR_DYN_MOV_TXT = "#136E65"
COLOR_DYN_RST = "#9060B4"  # Purple (Dynamic — start from rest)
COLOR_DYN_RST_TXT = "#6B3D8F"

CARD_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=CARD_BG)]

STAGES = [
    {"stage": "S3", "label": "Low discharge", "q_label": "(118 m³/s)"},
    {"stage": "S1", "label": "Intermediate discharge", "q_label": "(221 m³/s)"},
    {"stage": "S2Bis", "label": "High discharge", "q_label": "(433 m³/s)"},
]


def load_and_validate_data() -> pd.DataFrame:
    """Load and validate all 6 E1 dynamic rows against Figure P4.2 kinematic benchmarks."""
    df_dyn = pd.read_csv(E1_DYN_CSV)
    df_reg = pd.read_csv(REGIMES_CSV)

    assert len(df_dyn) == 6, f"Expected 6 rows in {E1_DYN_CSV}, got {len(df_dyn)}"
    assert (df_dyn["reconstruction_id"] == RECON_ID).all(), "All rows must use E1_linear_bank_zero"
    assert (df_dyn["n_collocation_intervals"] == 180).all(), "All rows must use N = 180 intervals"
    assert df_dyn["optimizer_success"].all(), "All dynamic optimizations must succeed"
    assert df_dyn["continuous_trajectory_feasible"].all(), "All dynamic trajectories must be continuously feasible"
    assert (df_dyn["solution_classification"] == "converged_and_continuously_feasible").all()

    reg_sub = df_reg[
        (df_reg["reconstruction_id"] == RECON_ID)
        & (df_reg["section_id"] == SECTION_ID)
        & np.isclose(df_reg["boat_speed_m_s"], BOAT_SPEED)
        & (df_reg["hydraulic_stage"].isin(["S3", "S1", "S2Bis"]))
    ]
    assert len(reg_sub) == 3

    expected_times = {
        ("S3", "cruising_start"): (53.1049, 52.3494, -1.4225),
        ("S3", "cold_start"): (53.1049, 57.0390, 7.4081),
        ("S1", "cruising_start"): (70.3529, 69.6892, -0.9434),
        ("S1", "cold_start"): (70.3529, 74.2745, 5.5741),
        ("S2Bis", "cruising_start"): (92.4081, 91.6634, -0.8060),
        ("S2Bis", "cold_start"): (92.4081, 96.2888, 4.1996),
    }

    for _, row in df_dyn.iterrows():
        stg = str(row["stage_label"])
        sc = str(row["start_condition"])
        r_reg = reg_sub[reg_sub["hydraulic_stage"] == stg].iloc[0]

        t_kin = float(row["kinematic_time_s"])
        t_dyn = float(row["dynamic_time_s"])
        eps_pct = 100.0 * (t_dyn - t_kin) / t_kin

        assert abs(t_kin - float(r_reg["optimal_time_s"])) < 1e-4, f"Kinematic mismatch vs P4.2 on {stg}"
        assert abs(float(row["river_width_m"]) - float(r_reg["navigable_width_m"])) < 1e-4

        exp_k, exp_d, exp_e = expected_times[(stg, sc)]
        assert abs(t_kin - exp_k) < 1e-3, f"Unexpected T_kin on {stg}"
        assert abs(t_dyn - exp_d) < 1e-3, f"Unexpected T_dyn on {stg} {sc}"
        assert abs(eps_pct - exp_e) < 1e-3, f"Unexpected eps_T on {stg} {sc}"

    print("[VALIDATED] All 9 bar heights and 6 relative differences match E1 Phase 3E & Figure P4.2 exactly.")
    return df_dyn


def audit_texts(
    fig: plt.Figure,
    ax_bg: plt.Axes,
    checked: list[tuple[str, plt.Text, float, float, float, float]],
) -> None:
    """Verify zero text overlaps and zero container-boundary violations."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax_bg.transData.inverted()

    bboxes: list[tuple[str, float, float, float, float]] = []
    oob_issues: list[str] = []
    for name, txt, xmin, xmax, ymin, ymax in checked:
        bb = txt.get_window_extent(renderer=renderer)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        bboxes.append((name, x0, y0, x1, y1))
        if x0 < xmin - 0.03 or x1 > xmax + 0.03 or y0 < ymin - 0.03 or y1 > ymax + 0.03:
            oob_issues.append(
                f"OOB {name}: [{x0:.2f},{x1:.2f}]x[{y0:.2f},{y1:.2f}] vs [{xmin:.2f},{xmax:.2f}]x[{ymin:.2f},{ymax:.2f}]"
            )

    ov_issues: list[str] = []
    for i in range(len(bboxes)):
        n1, ax0, ay0, ax1, ay1 = bboxes[i]
        for j in range(i + 1, len(bboxes)):
            n2, bx0, by0, bx1, by1 = bboxes[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > 0.02 and oy > 0.02:
                ov_issues.append(f"OVERLAP {n1} <-> {n2}: ox={ox:.3f}, oy={oy:.3f}")

    print(f"[AUDIT P5] Checked {len(bboxes)} text elements: {len(ov_issues)} overlaps, {len(oob_issues)} out-of-bounds.")
    for msg in ov_issues + oob_issues:
        print("  [WARN]", msg)
    assert not ov_issues and not oob_issues, "Figure P5 failed text layout audit."


def format_signed_pct(val: float) -> str:
    """Format signed percentage using proper Unicode minus sign."""
    if val < 0:
        return f"(−{abs(val):.1f}%)"
    return f"(+{val:.1f}%)"


def create_figure_p5(df_dyn: pd.DataFrame, png_path: Path = OUTPUT_PNG, dpi: int = 300) -> None:
    """Render Figure P5 landscape grouped bar chart."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Main Title & Subtitle (matching Figures 8, 9, 11, P3, P4)
    t_main = ax_bg.text(
        5.0,
        LOG_H - 0.24,
        "Influence of Boat Inertia on Travel Times",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    t_sub = ax_bg.text(
        5.0,
        LOG_H - 0.56,
        "Comparison of kinematic and dynamic models at PY13",
        fontsize=fs(15.2),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    checked_texts.append(("Main title", t_main, 0.15, 9.85, LOG_H - 0.80, LOG_H - 0.02))
    checked_texts.append(("Main sub", t_sub, 0.15, 9.85, LOG_H - 0.80, LOG_H - 0.02))

    # 2. Main Chart Card (single panel, no panel letter)
    margin_x = 0.14
    card_w = LOG_W - 2.0 * margin_x  # 9.72
    leg_y, leg_h = 0.10, 1.28        # 0.10 .. 1.38
    card_y, card_h = 1.48, 3.60      # 1.48 .. 5.08

    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.15),
            zorder=1,
        )
    )

    # 3. Data Axes inside Main Chart Card
    ax_x = margin_x + 0.94
    ax_w = card_w - 1.20   # 8.52
    ax_y = card_y + 0.90   # 2.38 (generous bottom space for 2-line discharge + beta)
    ax_h = card_h - 1.10   # 2.50 -> 2.38 .. 4.88

    ax = fig.add_axes([ax_x / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.15))
    ax.spines["bottom"].set_linewidth(lw(1.15))
    ax.tick_params(axis="y", colors=NAVY, labelsize=fs(13.8), width=lw(1.0), length=4.0 * FS)
    ax.tick_params(axis="x", colors=NAVY, width=lw(1.0), length=4.0 * FS)
    ax.yaxis.grid(True, linestyle="-", linewidth=lw(0.85), color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xlim(0.0, ax_w)
    ax.set_ylim(0.0, 114.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    # 3 groups x 3 bars
    bar_w = 0.72
    bar_gap = 0.14
    group_w = 3.0 * bar_w + 2.0 * bar_gap  # 2.44
    group_gap = 0.50
    total_w = 3.0 * group_w + 2.0 * group_gap  # 8.32
    start_x = 0.5 * (ax_w - total_w)  # 0.14

    group_centers: list[float] = []
    for g_idx, stg_info in enumerate(STAGES):
        gx0 = start_x + g_idx * (group_w + group_gap)
        g_center = gx0 + 0.5 * group_w
        group_centers.append(g_center)

        if g_idx > 0:
            sep_x = gx0 - 0.5 * group_gap
            ax.axvline(sep_x, color=CARD_BORDER, linewidth=lw(1.0), linestyle="-", alpha=0.75, zorder=1.2)

        sub = df_dyn[df_dyn["stage_label"] == stg_info["stage"]]
        r_mov = sub[sub["start_condition"] == "cruising_start"].iloc[0]
        r_rst = sub[sub["start_condition"] == "cold_start"].iloc[0]

        t_kin = float(r_mov["kinematic_time_s"])
        t_mov = float(r_mov["dynamic_time_s"])
        t_rst = float(r_rst["dynamic_time_s"])
        eps_mov = 100.0 * (t_mov - t_kin) / t_kin
        eps_rst = 100.0 * (t_rst - t_kin) / t_kin
        beta_v = float(r_mov["beta"])

        bx0 = gx0
        bx1 = gx0 + bar_w + bar_gap
        bx2 = gx0 + 2.0 * (bar_w + bar_gap)

        # Bars (full unrounded precision)
        bars_spec = [
            (bx0, t_kin, COLOR_KIN, "#2D6FA8", COLOR_KIN_TXT, None, "kin"),
            (bx1, t_mov, COLOR_DYN_MOV, "#17756B", COLOR_DYN_MOV_TXT, eps_mov, "mov"),
            (bx2, t_rst, COLOR_DYN_RST, "#6F4391", COLOR_DYN_RST_TXT, eps_rst, "rst"),
        ]

        for bx, val, fcol, ecol, tcol, pct_val, tag in bars_spec:
            ax.add_patch(
                patches.Rectangle(
                    (bx, 0.0),
                    bar_w,
                    val,
                    facecolor=fcol,
                    edgecolor=ecol,
                    linewidth=lw(1.0),
                    zorder=3.2,
                )
            )
            cx = bx + 0.5 * bar_w
            if pct_val is None:
                t_val = ax.text(
                    cx,
                    val + 2.2,
                    f"{val:.1f}",
                    fontsize=fs(12.8),
                    fontweight="bold",
                    color=tcol,
                    ha="center",
                    va="bottom",
                    path_effects=CARD_HALO,
                    zorder=5.0,
                )
                checked_texts.append((f"{stg_info['stage']}_{tag}_v", t_val, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))
            else:
                t_pct = ax.text(
                    cx,
                    val + 1.8,
                    format_signed_pct(pct_val),
                    fontsize=fs(10.6),
                    fontweight="bold",
                    color=tcol,
                    ha="center",
                    va="bottom",
                    path_effects=CARD_HALO,
                    zorder=5.0,
                )
                t_val = ax.text(
                    cx,
                    val + 9.4,
                    f"{val:.1f}",
                    fontsize=fs(12.8),
                    fontweight="bold",
                    color=tcol,
                    ha="center",
                    va="bottom",
                    path_effects=CARD_HALO,
                    zorder=5.0,
                )
                checked_texts.append((f"{stg_info['stage']}_{tag}_p", t_pct, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))
                checked_texts.append((f"{stg_info['stage']}_{tag}_v", t_val, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))

        # Horizontal group labels: 2-line discharge + beta below
        grp_cx = ax_x + g_center
        g_xmin = ax_x + gx0 - 0.22
        g_xmax = ax_x + gx0 + group_w + 0.22
        t_g1 = ax_bg.text(
            grp_cx,
            ax_y - 0.30,
            f"{stg_info['label']}\n{stg_info['q_label']}",
            fontsize=fs(12.6),
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            linespacing=1.14,
            zorder=5,
        )
        t_g2 = ax_bg.text(
            grp_cx,
            ax_y - 0.72,
            f"β = {beta_v:.3f}",
            fontsize=fs(12.2),
            fontweight="bold",
            color=SLATE,
            ha="center",
            va="center",
            zorder=5,
        )
        checked_texts.append((f"g1_{stg_info['stage']}", t_g1, g_xmin, g_xmax, card_y + 0.02, ax_y))
        checked_texts.append((f"g2_{stg_info['stage']}", t_g2, g_xmin, g_xmax, card_y + 0.02, ax_y))

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["", "", ""])
    yl = ax.set_ylabel("Total travel time T (s)", fontsize=fs(14.8), fontweight="bold", color=NAVY, labelpad=6.0 * FS)
    checked_texts.append(("ylabel", yl, margin_x + 0.04, ax_x, card_y + 0.05, ax_y + ax_h + 0.15))

    # 4. Shared Bottom Legend + Discreet Note + Physical Parameters
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, leg_y),
            card_w,
            leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.05),
            zorder=1,
        )
    )

    row1_y = leg_y + 1.00
    sw_w, sw_h = 0.28, 0.17
    legend_items = [
        (0.75, COLOR_KIN, "#2D6FA8", "Kinematic model"),
        (3.45, COLOR_DYN_MOV, "#17756B", "Dynamic (moving start)"),
        (6.65, COLOR_DYN_RST, "#6F4391", "Dynamic (start from rest)"),
    ]
    for lx, fcol, ecol, label in legend_items:
        ax_bg.add_patch(
            patches.Rectangle(
                (lx, row1_y - 0.5 * sw_h),
                sw_w,
                sw_h,
                facecolor=fcol,
                edgecolor=ecol,
                linewidth=lw(0.95),
                zorder=3,
            )
        )
        tl = ax_bg.text(
            lx + sw_w + 0.12,
            row1_y,
            label,
            fontsize=fs(13.2),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"leg_{label[:6]}", tl, margin_x + 0.05, margin_x + card_w - 0.05, leg_y, leg_y + leg_h))

    # Subtle divider line between legend swatches and notes
    ax_bg.plot([margin_x + 0.30, margin_x + card_w - 0.30], [leg_y + 0.77, leg_y + 0.77], color=GRID_COLOR, linewidth=lw(0.9), zorder=2)

    t_note = ax_bg.text(
        5.0,
        leg_y + 0.54,
        "Percentages indicate differences from the kinematic travel time.",
        fontsize=fs(13.8),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=4,
    )
    t_params = ax_bg.text(
        5.0,
        leg_y + 0.22,
        r"$m_{\mathrm{eff}} = 100\,\mathrm{kg},\quad k_d = 10\,\mathrm{kg/m},\quad F_p = 22.5\,\mathrm{N},\quad V = 1.5\,\mathrm{m/s}$",
        fontsize=fs(13.8),
        color=SLATE,
        ha="center",
        va="center",
        zorder=4,
    )
    checked_texts.append(("Note", t_note, margin_x + 0.05, margin_x + card_w - 0.05, leg_y, leg_y + leg_h))
    checked_texts.append(("Params", t_params, margin_x + 0.05, margin_x + card_w - 0.05, leg_y, leg_y + leg_h))

    audit_texts(fig, ax_bg, checked_texts)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H * dpi)} px @ {dpi} dpi)")


def main() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )
    df_dyn = load_and_validate_data()
    create_figure_p5(df_dyn)


if __name__ == "__main__":
    main()

