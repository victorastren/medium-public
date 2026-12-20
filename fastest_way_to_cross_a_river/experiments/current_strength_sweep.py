#!/usr/bin/env python3
"""Systematic current-strength parameter sweep and preliminary 4-panel figure (Section 4)."""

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
from matplotlib.lines import Line2D

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing import (  # noqa: E402
    DEFAULT_BOAT_SPEED,
    DEFAULT_RIVER_WIDTH,
    GeneralizedLongitudinalFlow,
    ParabolicLongitudinalFlow,
    find_parabolic_critical_beta2,
    find_profile_critical_betas,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
    solve_uniform_current,
)

RESULTS_DIR = ROOT_DIR / "outputs" / "results"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"


def build_beta_grid(beta_1: float, beta_2: float, beta_max: float = 2.0) -> np.ndarray:
    """Build 201-point base grid on [0, 2] supplemented densely around critical values."""
    base = np.linspace(0.0, beta_max, 201, dtype=np.float64)
    clusters: list[np.ndarray] = []
    for b_crit in (beta_1, beta_2, 1.0):
        offsets = np.array(
            [-0.02, -0.01, -0.005, -0.002, -0.0005, 0.0, 0.0005, 0.002, 0.005, 0.01, 0.02]
        )
        pts = b_crit + offsets
        pts = pts[(pts >= 0.0) & (pts <= beta_max)]
        clusters.append(pts)
    merged = np.unique(np.round(np.concatenate([base, *clusters]), decimals=10))
    return merged


def run_parameter_sweep(
    river_width: float = DEFAULT_RIVER_WIDTH,
    boat_speed: float = DEFAULT_BOAT_SPEED,
    gen_exponent: float = 0.40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run beta in [0, 2] sweep for uniform, parabolic, and generalized longitudinal profiles."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    parab_crit = find_profile_critical_betas(
        lambda b: ParabolicLongitudinalFlow(river_width=1.0, mean_speed=b)
    )
    gen_crit = find_profile_critical_betas(
        lambda b: GeneralizedLongitudinalFlow(
            river_width=1.0, mean_speed=b, exponent=gen_exponent
        )
    )

    crit_df = pd.DataFrame(
        [
            {"model": "parabolic_p1.00", **parab_crit},
            {"model": f"generalized_p{gen_exponent:.2f}", **gen_crit},
        ]
    )
    crit_csv = RESULTS_DIR / "critical_thresholds.csv"
    crit_df.to_csv(crit_csv, index=False)

    betas = build_beta_grid(
        beta_1=parab_crit["beta_1_straight_limit"],
        beta_2=parab_crit["beta_2_bank_onset"],
        beta_max=2.0,
    )

    rows: list[dict[str, object]] = []
    for beta in betas:
        U = float(beta) * boat_speed
        unif = solve_uniform_current(river_width, boat_speed, U, n_samples=101)

        parab_prof = ParabolicLongitudinalFlow(river_width, U)
        parab_straight = solve_straight_trajectory(
            parab_prof, river_width, boat_speed, n_samples=301
        )
        parab_opt = solve_optimal_longitudinal(
            parab_prof, river_width, boat_speed, n_samples=401
        )

        gen_prof = GeneralizedLongitudinalFlow(river_width, U, exponent=gen_exponent)
        gen_opt = solve_optimal_longitudinal(
            gen_prof, river_width, boat_speed, n_samples=401
        )

        gt_parab = (
            (parab_straight.crossing_time - parab_opt.crossing_time)
            / parab_straight.crossing_time
            if parab_straight.success
            else math.nan
        )

        rows.append(
            {
                "beta": float(beta),
                "mean_current_m_s": U,
                "T_uniform_s": unif.crossing_time if unif.success else math.inf,
                "tau_uniform": unif.normalized_time if unif.success else math.inf,
                "T_parab_straight_s": (
                    parab_straight.crossing_time if parab_straight.success else math.inf
                ),
                "tau_parab_straight": (
                    parab_straight.normalized_time if parab_straight.success else math.inf
                ),
                "T_parab_opt_s": parab_opt.crossing_time,
                "tau_parab_opt": parab_opt.normalized_time,
                "parab_status": parab_opt.status.value,
                "parab_q": parab_opt.multiplier,
                "parab_GT_rel_saved": gt_parab,
                "parab_X_min": float(np.min(parab_opt.x)) / river_width,
                "parab_X_max": float(np.max(parab_opt.x)) / river_width,
                "parab_path_length_m": parab_opt.path_length,
                "parab_S_over_L": parab_opt.path_length / river_width,
                "parab_theta_min_deg": float(np.degrees(np.min(parab_opt.heading))),
                "parab_theta_max_deg": float(np.degrees(np.max(parab_opt.heading))),
                "parab_upstream_tau": float(parab_opt.metadata.get("upstream_bank_tau", 0.0)),
                "parab_optimality_gap": parab_opt.optimality_gap,
                "tau_gen_p040_opt": gen_opt.normalized_time,
                "gen_p040_status": gen_opt.status.value,
                "gen_p040_q": gen_opt.multiplier,
            }
        )

    sweep_df = pd.DataFrame(rows)
    sweep_csv = RESULTS_DIR / "current_strength_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)
    print(f"[OK] Saved critical thresholds to {crit_csv}")
    print(f"[OK] Saved {len(sweep_df)}-point parameter sweep to {sweep_csv}")
    return sweep_df, crit_df


def generate_longitudinal_overview_figure(
    sweep_df: pd.DataFrame,
    river_width: float = DEFAULT_RIVER_WIDTH,
    boat_speed: float = DEFAULT_BOAT_SPEED,
    gen_exponent: float = 0.40,
) -> Path:
    """Render 2x2 publication-standard preliminary overview figure (Panels A, B, C, D)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "fig_phase1_longitudinal_overview.png"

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

    TEAL_MAIN = "#0d9488"
    TEAL_BG = "#f0fdfa"
    TEAL_BORDER = "#5eead4"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    PURPLE_MAIN = "#7c3aed"
    PURPLE_BG = "#f5f3ff"
    PURPLE_BORDER = "#c4b5fd"

    fig_w, fig_h = 15.6, 15.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    fig.text(
        0.50,
        0.965,
        "Optimal Navigation in Nonuniform Longitudinal River Flows",
        fontsize=29.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.927,
        "Velocity profiles, critical current transitions, trajectories, and optimal headings",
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

    x_left, x_right, card_w = 0.014, 0.508, 0.478
    y_top, y_bot, card_h = 0.478, 0.022, 0.418
    hbar_h = 0.082

    panels_spec = [
        (
            x_left,
            y_top,
            "A",
            "Longitudinal velocity profiles",
            "Normalized flow models with equal mean U",
            BLUE_MAIN,
            BLUE_BG,
            BLUE_BORDER,
        ),
        (
            x_right,
            y_top,
            "B",
            "Normalized crossing times",
            "Three critical transitions in parabolic flow",
            TEAL_MAIN,
            TEAL_BG,
            TEAL_BORDER,
        ),
        (
            x_left,
            y_bot,
            "C",
            "Optimal crossing trajectories",
            "Curved S-paths and upstream bank motion",
            ORANGE_MAIN,
            ORANGE_BG,
            ORANGE_BORDER,
        ),
        (
            x_right,
            y_bot,
            "D",
            "Optimal heading profiles",
            "Steering angle across the river width",
            PURPLE_MAIN,
            PURPLE_BG,
            PURPLE_BORDER,
        ),
    ]

    r_x = 0.0135
    r_y = r_x * (fig_w / fig_h)

    for px, py, letter, title, subtitle, acc_col, bg_tint, bdr_col in panels_spec:
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py),
                card_w,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py + card_h - hbar_h),
                card_w,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=bg_tint,
                edgecolor=bdr_col,
                linewidth=1.25,
                zorder=2,
            )
        )
        hbar_mid_y = py + card_h - 0.5 * hbar_h
        badge_x = px + 0.024
        title_y = hbar_mid_y + 0.0165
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
            title_y - 0.0006,
            letter,
            fontsize=19.6,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        # Exact rule: title_x = badge_x + r_x + 0.0123 = badge_x + 0.0258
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
            px + 0.015,
            hbar_mid_y - 0.0185,
            subtitle,
            fontsize=21.2,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

    pad_l, pad_r, pad_b, pad_t = 0.088, 0.020, 0.068, 0.026
    pw_ax = card_w - pad_l - pad_r
    ph_ax = card_h - hbar_h - pad_b - pad_t

    # -------------------------------------------------------------------------
    # PANEL A: Velocity profiles u(y) / U
    # -------------------------------------------------------------------------
    ax_a = fig.add_axes([x_left + pad_l, y_top + pad_b, pw_ax, ph_ax], zorder=2)
    ax_a.set_facecolor(BG_WHITE)
    ax_a.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
    ax_a.set_axisbelow(True)

    Y_grid = np.linspace(0.0, 1.0, 401)
    parab_unit = ParabolicLongitudinalFlow(1.0, 1.0)
    gen_unit = GeneralizedLongitudinalFlow(1.0, 1.0, exponent=gen_exponent)

    ax_a.plot(
        Y_grid,
        np.ones_like(Y_grid),
        linestyle="--",
        linewidth=2.6,
        color="#6366f1",
        label="Uniform (M1)",
        zorder=3,
    )
    ax_a.plot(
        Y_grid,
        parab_unit.velocity(Y_grid),
        linewidth=3.1,
        color=BLUE_MAIN,
        label="Parabolic (M2, p = 1)",
        zorder=4,
    )
    ax_a.plot(
        Y_grid,
        gen_unit.velocity(Y_grid),
        linewidth=3.1,
        color=ORANGE_MAIN,
        label=f"Generalized (M3, p = {gen_exponent:.2f})",
        zorder=5,
    )
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 2.05)
    ax_a.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_xlabel("Transverse position Y = y / L", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
    ax_a.set_ylabel("Normalized velocity u / U", fontsize=18.8, fontweight="bold", color=SLATE, labelpad=8)
    ax_a.tick_params(labelsize=17.0, colors=DARK_SLATE)
    ax_a.legend(loc="upper right", fontsize=15.6, frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER)

    # -------------------------------------------------------------------------
    # PANEL B: Crossing times T / T_0 vs beta
    # -------------------------------------------------------------------------
    ax_b = fig.add_axes([x_right + pad_l, y_top + pad_b, pw_ax, ph_ax], zorder=2)
    ax_b.set_facecolor(BG_WHITE)
    ax_b.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
    ax_b.set_axisbelow(True)

    beta_1 = 2.0 / 3.0
    beta_2 = find_parabolic_critical_beta2()

    ax_b.axvspan(beta_1, beta_2, color="#fef3c7", alpha=0.55, zorder=1)
    ax_b.axvspan(beta_2, 1.5, color="#ccfbf1", alpha=0.45, zorder=1)

    for b_val, col, lbl in (
        (beta_1, ORANGE_MAIN, r"$\beta_1 = 2/3$"),
        (beta_2, TEAL_MAIN, r"$\beta_2 \approx 0.766$"),
        (1.0, BLUE_MAIN, r"$\beta_3 = 1$"),
    ):
        ax_b.axvline(b_val, linestyle="--", linewidth=1.7, color=col, alpha=0.85, zorder=2)

    df_sub = sweep_df[sweep_df["beta"] <= 1.501]
    mask_u = np.isfinite(df_sub["tau_uniform"]) & (df_sub["tau_uniform"] <= 3.5)
    mask_s = np.isfinite(df_sub["tau_parab_straight"]) & (df_sub["tau_parab_straight"] <= 3.5)

    ax_b.plot(
        df_sub.loc[mask_s, "beta"],
        df_sub.loc[mask_s, "tau_parab_straight"],
        linestyle=":",
        linewidth=2.8,
        color=ORANGE_MAIN,
        label="Parabolic straight",
        zorder=3,
    )
    ax_b.plot(
        df_sub.loc[mask_u, "beta"],
        df_sub.loc[mask_u, "tau_uniform"],
        linestyle="--",
        linewidth=2.8,
        color=BLUE_MAIN,
        label="Uniform optimal",
        zorder=4,
    )
    ax_b.plot(
        df_sub["beta"],
        df_sub["tau_parab_opt"],
        linewidth=3.3,
        color=TEAL_MAIN,
        label="Parabolic optimal",
        zorder=5,
    )

    ax_b.text(0.648, 1.05, r"$\beta_1$", fontsize=16.0, fontweight="bold", color=ORANGE_MAIN, ha="right")
    ax_b.text(0.782, 1.05, r"$\beta_2$", fontsize=16.0, fontweight="bold", color=TEAL_MAIN, ha="left")
    ax_b.text(1.018, 1.05, r"$\beta_3 = 1$", fontsize=15.8, fontweight="bold", color=BLUE_MAIN, ha="left")

    ax_b.set_xlim(0.0, 1.5)
    ax_b.set_ylim(0.95, 3.20)
    ax_b.set_xlabel(r"Current-to-propulsion ratio $\beta = U / V$", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
    ax_b.set_ylabel(r"Normalized time $T / T_0$", fontsize=18.8, fontweight="bold", color=SLATE, labelpad=8)
    ax_b.tick_params(labelsize=17.0, colors=DARK_SLATE)
    ax_b.legend(loc="upper left", fontsize=15.6, frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER)

    # -------------------------------------------------------------------------
    # PANEL C: Optimal crossing trajectories in parabolic flow
    # -------------------------------------------------------------------------
    ax_c = fig.add_axes([x_left + pad_l, y_bot + pad_b, pw_ax, ph_ax], zorder=2)
    ax_c.set_facecolor("#f1f5f9")
    ax_c.grid(True, linestyle="--", linewidth=0.9, color="#cbd5e1", zorder=1)
    ax_c.set_axisbelow(True)

    ax_c.axhline(0.0, color=NAVY, linewidth=2.4, zorder=4)
    ax_c.axhline(1.0, color=NAVY, linewidth=2.4, zorder=4)
    ax_c.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.4, zorder=2)

    # Shared beta palette across Panels C and D (Section 5 review)
    shared_beta_specs = [
        (0.30, "#64748b", "--", 2.4, r"$\beta = 0.30$"),
        (0.50, BLUE_MAIN, "-", 2.8, r"$\beta = 0.50$"),
        (2.0 / 3.0, TEAL_MAIN, "-", 2.9, r"$\beta_1 = 2/3$"),
        (beta_2, PURPLE_MAIN, "-", 2.9, r"$\beta_2 \approx 0.766$"),
        (1.00, ORANGE_MAIN, "-", 3.3, r"$\beta = 1.00$"),
    ]
    for b_val, col, ls, lw, lbl in shared_beta_specs:
        prof = ParabolicLongitudinalFlow(river_width, b_val * boat_speed)
        res = solve_optimal_longitudinal(prof, river_width, boat_speed, n_samples=501)
        ax_c.plot(
            res.x / river_width,
            res.y / river_width,
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=lbl,
            zorder=5,
        )

    ax_c.scatter([0.0, 0.0], [0.0, 1.0], s=85, color=NAVY, zorder=6)
    ax_c.set_xlim(-0.55, 0.48)
    ax_c.set_ylim(-0.05, 1.06)
    ax_c.set_xlabel("Longitudinal position X = x / L", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
    ax_c.set_ylabel("Transverse position Y", fontsize=18.8, fontweight="bold", color=SLATE, labelpad=8)
    ax_c.tick_params(labelsize=17.0, colors=DARK_SLATE)
    ax_c.legend(loc="lower right", fontsize=14.6, frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER)

    # -------------------------------------------------------------------------
    # PANEL D: Optimal heading profiles theta*(Y) across river width
    # -------------------------------------------------------------------------
    ax_d = fig.add_axes([x_right + pad_l, y_bot + pad_b, pw_ax, ph_ax], zorder=2)
    ax_d.set_facecolor(BG_WHITE)
    ax_d.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
    ax_d.set_axisbelow(True)

    for b_val, col, ls, lw, lbl in shared_beta_specs:
        prof = ParabolicLongitudinalFlow(river_width, b_val * boat_speed)
        res = solve_optimal_longitudinal(prof, river_width, boat_speed, n_samples=501)
        q_val = float(res.multiplier or 0.0)
        w_vals = 6.0 * b_val * Y_grid * (1.0 - Y_grid)
        th_deg = np.degrees(np.arccos(np.clip(-q_val / (1.0 + q_val * w_vals), -1.0, 1.0)))
        ax_d.plot(Y_grid, th_deg, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)

    ax_d.axhline(90.0, color="#94a3b8", linestyle=":", linewidth=1.5, zorder=2)
    ax_d.set_xlim(0.0, 1.0)
    ax_d.set_ylim(85.0, 188.0)
    ax_d.set_yticks([90, 110, 130, 150, 170])
    ax_d.set_xlabel("Transverse position Y = y / L", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
    ax_d.set_ylabel("Optimal heading angle (deg)", fontsize=18.8, fontweight="bold", color=SLATE, labelpad=8)
    ax_d.tick_params(labelsize=17.0, colors=DARK_SLATE)
    ax_d.legend(loc="upper center", ncol=2, fontsize=14.4, frameon=True, facecolor=BG_WHITE, edgecolor=CARD_BORDER)

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved preliminary 4-panel figure to {out_png}")
    return out_png


if __name__ == "__main__":
    df_sweep, _ = run_parameter_sweep()
    generate_longitudinal_overview_figure(df_sweep)

