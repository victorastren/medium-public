#!/usr/bin/env python3
"""Validation and synthetic vortical-flow exploration for the 2D Zermelo solver (Tasks 1.5 & 1.6)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing import (  # noqa: E402
    DEFAULT_BOAT_SPEED,
    DEFAULT_RIVER_WIDTH,
    ParabolicLongitudinalFlow,
    SingleVortexFlow,
    solve_optimal_longitudinal,
    solve_zermelo_cross_river,
    solve_zermelo_shooting,
)

RESULTS_DIR = ROOT_DIR / "outputs" / "results"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"


def run_zermelo_validation(
    river_width: float = DEFAULT_RIVER_WIDTH,
    boat_speed: float = DEFAULT_BOAT_SPEED,
) -> pd.DataFrame:
    """Compare Zermelo 1D and 2D shooting on parabolic + single-vortex (Model M4) flows."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    # 1. Cross-check against longitudinal scalar multiplier solver on regular parabolic flows
    for beta in (0.0, 0.2, 0.4, 0.5, 2.0 / 3.0, 0.74):
        prof = ParabolicLongitudinalFlow(river_width, beta * boat_speed)
        ref = solve_optimal_longitudinal(prof, river_width, boat_speed, n_samples=501)
        z1 = solve_zermelo_cross_river(prof, river_width, boat_speed, n_samples=501)
        z2 = solve_zermelo_shooting(prof, river_width, boat_speed, n_samples=501)
        rows.append(
            {
                "case": f"parabolic_beta_{beta:.3f}",
                "beta": beta,
                "vortex_amplitude_A": 0.0,
                "tau_reference_longitudinal": ref.normalized_time,
                "tau_zermelo_1d": z1.normalized_time,
                "tau_zermelo_2d": z2.normalized_time,
                "abs_diff_tau_vs_ref": abs(z1.normalized_time - ref.normalized_time),
                "max_pos_diff_m": float(
                    np.max(np.hypot(z1.x - ref.x, z1.y - ref.y))
                ),
                "theta0_deg": math.degrees(float(z1.heading[0])),
                "endpoint_error_m": z1.endpoint_error,
                "num_candidates_found": int(z1.metadata.get("num_candidates", 1)),
            }
        )

    # 2. Single localized vortex (Model M4) with beta = 0.5 and varying amplitude A
    for amp in (-0.12, -0.05, 0.0, 0.05, 0.12):
        flow = SingleVortexFlow(
            beta=0.5,
            amplitude=amp,
            x_center=0.0,
            y_center=0.5,
            length_scale=0.15,
            background="parabolic",
        )
        z1 = solve_zermelo_cross_river(flow, river_width, boat_speed, n_samples=501)
        z2 = solve_zermelo_shooting(flow, river_width, boat_speed, n_samples=501)
        rows.append(
            {
                "case": f"vortex_M4_A_{amp:+.2f}",
                "beta": 0.5,
                "vortex_amplitude_A": amp,
                "tau_reference_longitudinal": math.nan,
                "tau_zermelo_1d": z1.normalized_time,
                "tau_zermelo_2d": z2.normalized_time,
                "abs_diff_tau_vs_ref": abs(z1.normalized_time - z2.normalized_time),
                "max_pos_diff_m": float(np.max(np.hypot(z1.x - z2.x, z1.y - z2.y))),
                "theta0_deg": math.degrees(float(z1.heading[0])),
                "endpoint_error_m": z1.endpoint_error,
                "num_candidates_found": int(z1.metadata.get("num_candidates", 1)),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "zermelo_validation.csv"
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved Zermelo validation summary to {out_csv}")
    print(df.to_string(index=False))
    return df


def generate_zermelo_vortex_figure(
    river_width: float = DEFAULT_RIVER_WIDTH,
    boat_speed: float = DEFAULT_BOAT_SPEED,
) -> Path:
    """Render 3-panel Option A Zermelo figure separating +A and -A velocity fields (Section 5)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "fig_phase1_zermelo_vortex.png"

    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 1.25,
        }
    )

    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GRID_COLOR = "#e2e8f0"

    BLUE_MAIN = "#2563eb"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    TEAL_MAIN = "#0d9488"
    TEAL_BG = "#f0fdfa"
    TEAL_BORDER = "#5eead4"

    fig_w, fig_h = 15.6, 8.775
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    fig.text(
        0.50,
        0.950,
        "Zermelo Optimal Navigation in Synthetic Vortical River Flows",
        fontsize=29.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.888,
        r"Parabolic background current ($\beta = 0.50$) with opposite centered vortices ($A = \pm 0.10$)",
        fontsize=24.0,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    from matplotlib.lines import Line2D

    y_card, h_card = 0.082, 0.758
    x1, x2, x3 = 0.012, 0.342, 0.672
    card_w = 0.316
    hbar_h = 0.140
    badge_y = y_card + h_card - 0.5 * hbar_h
    r_x = 0.0126
    r_y = r_x * (fig_w / fig_h)

    panels_spec = [
        (
            x1,
            "A",
            "Vortex A = +0.10",
            "Flow field and optimal path",
            BLUE_MAIN,
            BLUE_BG,
            BLUE_BORDER,
        ),
        (
            x2,
            "B",
            "Vortex A = -0.10",
            "Reversed eddy and symmetry",
            ORANGE_MAIN,
            ORANGE_BG,
            ORANGE_BORDER,
        ),
        (
            x3,
            "C",
            "Optimal steering",
            "Heading vs. travel time",
            TEAL_MAIN,
            TEAL_BG,
            TEAL_BORDER,
        ),
    ]

    for px, letter, title, subtitle, acc_col, bg_tint, bdr_col in panels_spec:
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card),
                card_w,
                h_card,
                boxstyle="round,pad=0.0,rounding_size=0.015",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card + h_card - hbar_h),
                card_w,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.015",
                facecolor=bg_tint,
                edgecolor=bdr_col,
                linewidth=1.25,
                zorder=2,
            )
        )
        badge_x = px + 0.021
        title_y = badge_y + 0.028
        ax_bg.add_patch(
            patches.Ellipse(
                (badge_x, title_y),
                width=2.0 * r_x,
                height=2.0 * r_y,
                facecolor=acc_col,
                edgecolor="none",
                zorder=3,
            )
        )
        ax_bg.text(
            badge_x,
            title_y - 0.001,
            letter,
            fontsize=19.4,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        # Exact rule: title_x = badge_x + r_x + 0.0123 = badge_x + 0.0249
        ax_bg.text(
            badge_x + r_x + 0.0123,
            title_y,
            title,
            fontsize=22.0,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            px + 0.013,
            badge_y - 0.030,
            subtitle,
            fontsize=21.2,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

    pad_l, pad_r, pad_b, pad_t = 0.072, 0.015, 0.118, 0.038
    pw_ax = card_w - pad_l - pad_r
    ph_ax = h_card - hbar_h - pad_b - pad_t

    flow_0 = SingleVortexFlow(beta=0.5, amplitude=0.0, x_center=0.0, y_center=0.5, length_scale=0.15)
    flow_pos = SingleVortexFlow(beta=0.5, amplitude=0.10, x_center=0.0, y_center=0.5, length_scale=0.15)
    flow_neg = SingleVortexFlow(beta=0.5, amplitude=-0.10, x_center=0.0, y_center=0.5, length_scale=0.15)

    res_0 = solve_zermelo_cross_river(flow_0, river_width, boat_speed, n_samples=501)
    res_pos = solve_zermelo_cross_river(flow_pos, river_width, boat_speed, n_samples=501)
    res_neg = solve_zermelo_cross_river(flow_neg, river_width, boat_speed, n_samples=501)

    Xg, Yg = np.meshgrid(np.linspace(-0.34, 0.34, 11), np.linspace(0.07, 0.93, 11))

    # Panels A & B: each trajectory plotted over its OWN velocity vector field
    spatial_panels = [
        (x1, flow_pos, res_pos, BLUE_MAIN, "#93c5fd", f"A = +0.10 ({res_pos.normalized_time:.3f} T0)"),
        (x2, flow_neg, res_neg, ORANGE_MAIN, "#fdba74", f"A = -0.10 ({res_neg.normalized_time:.3f} T0)"),
    ]

    for idx_p, (px, fl_v, res_v, col_v, arrow_col, lbl_v) in enumerate(spatial_panels):
        ax_p = fig.add_axes([px + pad_l, y_card + pad_b, pw_ax, ph_ax], zorder=2)
        ax_p.set_facecolor("#f1f5f9")
        wx, wy = fl_v.velocity_grid(Xg, Yg)
        ax_p.quiver(
            Xg,
            Yg,
            wx,
            wy,
            color=arrow_col,
            angles="xy",
            scale_units="xy",
            scale=10.5,
            width=0.0062,
            zorder=2,
        )
        ax_p.axhline(0.0, color=NAVY, linewidth=2.3, zorder=4)
        ax_p.axhline(1.0, color=NAVY, linewidth=2.3, zorder=4)
        ax_p.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.3, zorder=3)

        ax_p.plot(
            res_0.x / river_width,
            res_0.y / river_width,
            color="#64748b",
            linestyle="--",
            linewidth=2.3,
            label=f"A = 0 ({res_0.normalized_time:.3f} T0)",
            zorder=5,
        )
        ax_p.plot(
            res_v.x / river_width,
            res_v.y / river_width,
            color=col_v,
            linestyle="-",
            linewidth=3.2,
            label=lbl_v,
            zorder=6,
        )
        ax_p.scatter([0.0, 0.0], [0.0, 1.0], s=80, color=NAVY, zorder=7)
        ax_p.set_xlim(-0.38, 0.38)
        ax_p.set_ylim(-0.04, 1.06)
        ax_p.set_xticks([-0.3, 0.0, 0.3])
        ax_p.set_xlabel("Longitudinal X = x / L", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
        ax_p.set_ylabel("Transverse position Y", fontsize=18.8, fontweight="bold", color=SLATE, labelpad=6)
        ax_p.tick_params(labelsize=17.0, colors=DARK_SLATE)

    # Panel C: optimal heading vs Normalized travel time t / T*
    ax3 = fig.add_axes([x3 + pad_l + 0.008, y_card + pad_b, pw_ax - 0.008, ph_ax], zorder=2)
    ax3.set_facecolor(BG_WHITE)
    ax3.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
    ax3.set_axisbelow(True)

    for res_c, col_c, ls_c, lw_c, lbl_c in (
        (res_0, "#64748b", "--", 2.4, "No vortex (A = 0)"),
        (res_pos, BLUE_MAIN, "-", 3.1, "Vortex A = +0.10"),
        (res_neg, ORANGE_MAIN, "-", 3.1, "Vortex A = -0.10"),
    ):
        t_norm = res_c.time / res_c.crossing_time
        ax3.plot(
            t_norm,
            np.degrees(res_c.heading),
            color=col_c,
            linestyle=ls_c,
            linewidth=lw_c,
            label=lbl_c,
            zorder=4,
        )

    ax3.axhline(90.0, color="#94a3b8", linestyle=":", linewidth=1.5, zorder=2)
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(75.0, 168.0)
    ax3.set_xticks([0.0, 0.5, 1.0])
    ax3.set_xlabel("Normalized travel time", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
    ax3.set_ylabel("Optimal heading (deg)", fontsize=18.8, fontweight="bold", color=SLATE, labelpad=6)
    ax3.tick_params(labelsize=17.0, colors=DARK_SLATE)

    legend_handles = [
        Line2D([0], [0], color="#64748b", linestyle="--", linewidth=2.6, label=f"No vortex A = 0 ({res_0.normalized_time:.3f} T0)"),
        Line2D([0], [0], color=BLUE_MAIN, linestyle="-", linewidth=3.4, label=f"Vortex A = +0.10 ({res_pos.normalized_time:.3f} T0)"),
        Line2D([0], [0], color=ORANGE_MAIN, linestyle="-", linewidth=3.4, label=f"Vortex A = -0.10 ({res_neg.normalized_time:.3f} T0)"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.014),
        ncol=3,
        frameon=False,
        prop={"size": 17.8, "weight": "bold"},
        handlelength=2.1,
        columnspacing=1.4,
    )
    for txt in leg.get_texts():
        txt.set_color(NAVY)

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved Zermelo vortex validation figure to {out_png}")
    return out_png


if __name__ == "__main__":
    run_zermelo_validation()
    generate_zermelo_vortex_figure()

