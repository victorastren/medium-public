#!/usr/bin/env python3
"""Generate Figure 10: Bank-Assisted Navigation in Strong Currents.

Produces the PNG (2400 x 1956 px, 300 dpi) illustrating:
  A — Bank-assisted time-optimal trajectory in a parabolic current at beta = 1.2
      (L = 80 m, V = 1.5 m/s, U = 1.8 m/s, u_max = 2.7 m/s, q = 1) in exact 1:1
      spatial proportions: upstream bank travel (A -> A', 51.4 m in 34.3 s, orange)
      followed by the curved variable-heading crossing (A' -> B, 68.3 s, teal-green),
      total 102.6 s, with oriented boat symbols, red heading arrows, and parabolic
      blue current arrows.
  B — Total travel time T (s) versus dimensionless current strength beta = U / V
      across [0, 1.5] for straight trajectory (blue dotted), constant heading
      (gray dashed), and time-optimal trajectory (teal-green solid), marking the
      three critical transitions (2/3, 0.7657, 1), shading the bank-assisted
      optimal regime, and highlighting (1.2, 102.6 s).

Directly reuses the validated Phase 1 experimental outputs in outputs/results/
and preserves the exact typography, font-size hierarchy (fs(13.0)-fs(18.2)),
rounded panel cards, boat symbols, and color palette of Figures 8 and 9.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.integrate import quad

# Paths to validated Phase 1 experimental outputs
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "outputs" / "results"
TRAJ_CSV = RESULTS_DIR / "parabolic_sample_trajectories.csv"
SWEEP_CSV = RESULTS_DIR / "current_strength_sweep.csv"
BENCH_CSV = RESULTS_DIR / "parabolic_current_benchmarks.csv"
CRIT_CSV = RESULTS_DIR / "critical_thresholds.csv"

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_bank_assisted_navigation.png"

# Physical reference configuration (Section 4, parabolic profile at beta = 1.2)
RIVER_WIDTH = 80.0     # m
BOAT_SPEED = 1.5       # m/s
BETA_REF = 1.2
MEAN_CURRENT = BETA_REF * BOAT_SPEED  # 1.8 m/s
MAX_CURRENT = 1.5 * MEAN_CURRENT      # 2.7 m/s
T_STILL = RIVER_WIDTH / BOAT_SPEED    # 53.333333... s

# Canvas & Figures 8-9 exact scaling parity (8.0 x 6.46 in @ 300 dpi = 2400 x 1938 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 6.46
LOG_W, LOG_H = 10.0, 8.075
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figures 8-9 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 8-9 linewidth to physical canvas."""
    return width * FS


# Unified Figures 8-9 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_WATER = "#DCE8F2"
GRID_CARD = "#E2E8F0"
SPINE_COLOR = "#343A40"
COLOR_WATER = "#E8F2F8"

# Strategy & feature colors (consistent with Figures 7, 8, 9)
COLOR_BANK_SEG = "#D97706"   # Warm orange: upstream travel along departure bank A -> A'
COLOR_OPT = "#22978B"        # Teal-green: time-optimal crossing & time-optimal curve
COLOR_STRAIGHT = "#438DCB"   # Blue: straight trajectory curve & local current arrows
COLOR_CONST = "#64748B"      # Slate gray: constant-heading curve & straight A-B reference
COLOR_HEADING = "#C93B2B"    # Crimson red: boat heading arrows
COLOR_SHADE_BA = "#D8F3EE"   # Soft mint-teal shading for bank-assisted optimal regime

WATER_HALO = [pe.withStroke(linewidth=lw(3.4), foreground=COLOR_WATER)]
CARD_HALO = [pe.withStroke(linewidth=lw(3.2), foreground=CARD_BG)]
SHADE_HALO = [pe.withStroke(linewidth=lw(3.2), foreground="#ECF9F7")]


def load_and_validate_data() -> dict:
    """Load Phase 1 CSV archives and assert exact parity with all numerical control values."""
    df_crit = pd.read_csv(CRIT_CSV)
    row_c = df_crit.loc[df_crit["model"] == "parabolic_p1.00"].iloc[0]
    beta_1 = float(row_c["beta_1_straight_limit"])
    beta_2 = float(row_c["beta_2_bank_onset"])
    beta_3 = float(row_c["beta_3_uniform_limit"])
    assert abs(beta_1 - 2.0 / 3.0) < 1e-12
    assert abs(beta_2 - 0.7657270254) < 1e-8
    assert abs(beta_3 - 1.0) < 1e-12

    df_bench = pd.read_csv(BENCH_CSV)
    row_12 = df_bench[np.isclose(df_bench["beta"], 1.2)].iloc[0]
    bank_dist_m = float(row_12["upstream_bank_tau"]) * RIVER_WIDTH
    t_bank_s = bank_dist_m / BOAT_SPEED
    t_total_s = float(row_12["crossing_time_opt_s"])
    t_cross_s = t_total_s - t_bank_s
    x_min_m = float(row_12["X_min"]) * RIVER_WIDTH
    x_max_m = float(row_12["X_max"]) * RIVER_WIDTH

    assert abs(bank_dist_m - 51.4408) < 2e-3, f"Bank dist mismatch: {bank_dist_m}"
    assert abs(t_bank_s - 34.2938) < 2e-3, f"Bank time mismatch: {t_bank_s}"
    assert abs(t_cross_s - 68.3138) < 2e-3, f"Cross time mismatch: {t_cross_s}"
    assert abs(t_total_s - 102.6077) < 2e-3, f"Total time mismatch: {t_total_s}"
    assert abs(abs(x_min_m) - 60.3869) < 2e-3, f"X_min mismatch: {x_min_m}"
    assert abs(x_max_m - 8.9461) < 2e-3, f"X_max mismatch: {x_max_m}"

    # Panel A stored trajectory for beta = 1.2 (split cleanly at exact departure point A')
    df_traj = pd.read_csv(TRAJ_CSV)
    sub = df_traj[np.isclose(df_traj["beta"], 1.2)].reset_index(drop=True)
    cross_df = sub[sub["y_m"] > 1e-12].reset_index(drop=True)

    x_a_prime = -bank_dist_m
    x_cross = np.concatenate([[x_a_prime], cross_df["x_m"].to_numpy(dtype=float)])
    y_cross = np.concatenate([[0.0], cross_df["y_m"].to_numpy(dtype=float)])
    th_cross = np.concatenate([[180.0], cross_df["heading_deg"].to_numpy(dtype=float)])

    # Verify five control boat positions & headings on the crossing trajectory
    control_boats = [
        (4.0, -59.41, 48.2),
        (16.0, -56.79, 27.7),
        (40.0, -25.72, 20.9),
        (64.0, +5.35, 27.7),
        (76.0, +7.97, 48.2),
    ]
    crossing_boats = []
    for y_t, x_exp, a_exp in control_boats:
        x_val = float(np.interp(y_t, y_cross, x_cross))
        th_val = float(np.interp(y_t, y_cross, th_cross))
        a_val = th_val - 90.0
        assert abs(x_val - x_exp) < 0.02, f"Boat x mismatch at y={y_t}: {x_val:.3f} vs {x_exp}"
        assert abs(a_val - a_exp) < 0.06, f"Boat alpha mismatch at y={y_t}: {a_val:.2f} vs {a_exp}"
        crossing_boats.append({"y": y_t, "x": x_val, "theta_deg": th_val, "alpha_deg": a_val})

    # Panel B continuous curves from current_strength_sweep.csv
    df_sweep = pd.read_csv(SWEEP_CSV)
    df_sw = df_sweep[df_sweep["beta"] <= 1.5001].copy().reset_index(drop=True)

    # Validate numerical control table against benchmarks/sweep
    expected_controls = [
        (0.4, 59.88, 58.19, 58.16),
        (2.0 / 3.0, math.inf, 71.55, 69.61),
        (beta_2, math.inf, 82.92, 75.84),
        (0.8, math.inf, 88.89, 78.03),
        (1.0, math.inf, math.inf, 90.51),
        (1.2, math.inf, math.inf, 102.61),
        (1.5, math.inf, math.inf, 120.27),
    ]
    for b_c, ts_exp, tc_exp, to_exp in expected_controls:
        # Check against sweep or benchmark row
        m_bench = df_bench[np.isclose(df_bench["beta"], b_c, atol=1e-6)]
        m_sw = df_sw[np.isclose(df_sw["beta"], b_c, atol=1e-6)]
        if not m_bench.empty:
            r = m_bench.iloc[0]
            ts_v = T_STILL * float(r["straight_T_over_T0"])
            tc_v = T_STILL * float(r["uniform_T_over_T0"])
            to_v = float(r["crossing_time_opt_s"])
        else:
            r = m_sw.iloc[0]
            ts_v = float(r["T_parab_straight_s"])
            tc_v = float(r["T_uniform_s"])
            to_v = float(r["T_parab_opt_s"])

        if math.isinf(ts_exp):
            assert math.isinf(ts_v)
        else:
            assert abs(ts_v - ts_exp) < 0.015, f"T_straight mismatch at beta={b_c}: {ts_v} vs {ts_exp}"
        if math.isinf(tc_exp):
            assert math.isinf(tc_v)
        else:
            assert abs(tc_v - tc_exp) < 0.015, f"T_const mismatch at beta={b_c}: {tc_v} vs {tc_exp}"
        assert abs(to_v - to_exp) < 0.015, f"T_opt mismatch at beta={b_c}: {to_v} vs {to_exp}"

    # Build dense smooth curves for Panel B so diverging curves exit cleanly past y = 160 s
    b_opt = df_sw["beta"].to_numpy(dtype=float)
    t_opt = df_sw["T_parab_opt_s"].to_numpy(dtype=float)

    # Straight curve: sweep points + refined tail below beta_1 = 2/3 up to T > 170 s
    b_str_base = df_sw.loc[df_sw["beta"] < beta_1 - 0.005, "beta"].to_numpy(dtype=float)
    t_str_base = df_sw.loc[df_sw["beta"] < beta_1 - 0.005, "T_parab_straight_s"].to_numpy(dtype=float)
    b_str_tail = beta_1 * (1.0 - np.geomspace(1e-2, 5e-5, 45))
    t_str_tail = []
    for bv in b_str_tail:
        def integ(s: float) -> float:
            w = 6.0 * bv * s * (1.0 - s)
            return 1.0 / math.sqrt(1.0 - w * w)
        v1, _ = quad(integ, 0.0, 0.5, epsabs=1e-11, epsrel=1e-10)
        t_str_tail.append(T_STILL * 2.0 * v1)
    b_str = np.concatenate([b_str_base, b_str_tail])
    t_str = np.concatenate([t_str_base, np.array(t_str_tail)])

    # Constant heading curve: exact analytical T_0 / sqrt(1 - beta^2) up to T > 175 s
    b_con = np.concatenate([np.linspace(0.0, 0.90, 91), 1.0 - np.geomspace(0.095, 0.035, 40)])
    t_con = T_STILL / np.sqrt(1.0 - b_con**2)

    print(
        f"[VALIDATED] beta=1.2 parabolic: A'=({x_a_prime:.4f}, 0) m, "
        f"t_bank={t_bank_s:.4f} s, t_cross={t_cross_s:.4f} s, T_total={t_total_s:.4f} s, "
        f"x in [{x_min_m:.4f}, {x_max_m:+.4f}] m"
    )
    print(
        f"[VALIDATED] Critical thresholds: beta_1={beta_1:.4f}, beta_2={beta_2:.4f}, beta_3={beta_3:.4f}; "
        f"all 7 control rows verified against Phase 1 CSVs"
    )

    return {
        "beta_1": beta_1,
        "beta_2": beta_2,
        "beta_3": beta_3,
        "x_a_prime": x_a_prime,
        "bank_dist_m": bank_dist_m,
        "t_bank_s": t_bank_s,
        "t_cross_s": t_cross_s,
        "t_total_s": t_total_s,
        "x_cross": x_cross,
        "y_cross": y_cross,
        "crossing_boats": crossing_boats,
        "b_str": b_str,
        "t_str": t_str,
        "b_con": b_con,
        "t_con": t_con,
        "b_opt": b_opt,
        "t_opt": t_opt,
    }


def draw_boat_and_heading(
    ax: plt.Axes,
    x: float,
    y: float,
    theta_deg: float,
    arrow_color: str = COLOR_HEADING,
    hull_len: float = 6.2,
    hull_w: float = 2.8,
    bow_arrow_len: float = 4.6,
    zorder: float = 7.0,
) -> None:
    """Draw oriented boat hull centered at (x, y) with heading arrow along theta_deg (Figures 7 & 9 style)."""
    rad = math.radians(theta_deg)
    c, s = math.cos(rad), math.sin(rad)

    local_hull = np.array(
        [
            [-0.48 * hull_len, -0.34 * hull_w],
            [-0.12 * hull_len, -0.50 * hull_w],
            [0.24 * hull_len, -0.38 * hull_w],
            [0.54 * hull_len, 0.0],
            [0.24 * hull_len, 0.38 * hull_w],
            [-0.12 * hull_len, 0.50 * hull_w],
            [-0.48 * hull_len, 0.34 * hull_w],
        ]
    )
    rot = np.array([[c, -s], [s, c]])
    hull_xy = local_hull @ rot.T + np.array([x, y])

    ax.add_patch(
        patches.Polygon(
            hull_xy,
            closed=True,
            facecolor=SPINE_COLOR,
            edgecolor="#FFFFFF",
            linewidth=lw(0.85),
            clip_on=False,
            zorder=zorder,
        )
    )
    bow_offset = 0.50 * hull_len
    tip_offset = bow_offset + bow_arrow_len
    ax.add_patch(
        patches.FancyArrowPatch(
            (x + bow_offset * c, y + bow_offset * s),
            (x + tip_offset * c, y + tip_offset * s),
            arrowstyle="-|>,head_length=0.44,head_width=0.28",
            mutation_scale=10.6 * FS,
            linewidth=lw(2.15),
            color=arrow_color,
            path_effects=[pe.withStroke(linewidth=lw(3.3), foreground=COLOR_WATER)],
            shrinkA=0.0,
            shrinkB=0.0,
            clip_on=False,
            zorder=zorder + 0.3,
        )
    )


def draw_panel_card(
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    badge_r: float,
    letter: str,
    title: str,
    subtitle: str,
    accent: str,
    tint: str,
    border: str,
) -> tuple[plt.Text, plt.Text]:
    """Draw rounded panel card + tinted header strip + circular badge (Figures 8-9 style)."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.15),
            zorder=1,
        )
    )
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py + ph - hbar_h),
            pw,
            hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=tint,
            edgecolor=border,
            linewidth=lw(1.05),
            zorder=2,
        )
    )

    title_y = py + ph - 0.245
    sub_y = py + ph - 0.465
    badge_cx = px + 0.22
    ax_bg.add_patch(
        patches.Circle(
            (badge_cx, title_y),
            badge_r,
            facecolor=accent,
            edgecolor="none",
            zorder=3,
        )
    )
    ax_bg.text(
        badge_cx,
        title_y - 0.006,
        letter,
        fontsize=fs(12.8),
        fontweight="bold",
        color=BG_WHITE,
        ha="center",
        va="center",
        zorder=4,
    )
    t_title = ax_bg.text(
        badge_cx + badge_r + 0.085,
        title_y,
        title,
        fontsize=fs(14.8),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    t_sub = ax_bg.text(
        px + 0.11,
        sub_y,
        subtitle,
        fontsize=fs(14.5),
        style="italic",
        color=SLATE,
        ha="left",
        va="top",
        linespacing=1.18,
        zorder=4,
    )
    return t_title, t_sub


def create_figure(png_path: Path = OUTPUT_PNG, dpi: int = 300) -> None:
    """Compose and render side-by-side Figure 10 (bank-assisted trajectory + crossing-time regimes)."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    data = load_and_validate_data()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (exact Figures 8-9 hierarchy: fs(18.2) bold & fs(15.6) italic)
    t_main = ax_bg.text(
        5.0,
        7.82,
        "Bank-Assisted Navigation in a Parabolic Current",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_glob_sub = ax_bg.text(
        5.0,
        7.49,
        "Reaching the destination even when the mean current speed exceeds the boat's speed",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 7.25, LOG_H))
    checked_texts.append(("Main subtitle", t_glob_sub, 0.05, LOG_W - 0.05, 7.25, LOG_H))

    # 2. Side-by-Side Panel Cards (equal visual prominence) + Shared Bottom Legend
    margin_x = 0.14
    gap_cards = 0.12
    card_w_a = 4.92
    card_w_b = LOG_W - 2.0 * margin_x - gap_cards - card_w_a  # 4.68
    px_a = margin_x
    px_b = px_a + card_w_a + gap_cards  # 5.18

    bar_y, bar_h = 0.08, 0.92      # Shared bottom legend container: 0.08 .. 1.00
    card_y, card_h = 1.12, 6.12    # Panel A & B cards: 1.12 .. 7.24
    hbar_h = 0.99                  # Exact Fig. 9 header strip height for fs(14.8) & fs(14.5)
    badge_r = 0.138

    ta_t, ta_s = draw_panel_card(
        ax_bg,
        px_a,
        card_y,
        card_w_a,
        card_h,
        hbar_h,
        badge_r,
        "A",
        "Bank-assisted time-optimal trajectory",
        "L = 80 m, V = 1.5 m/s, U = 1.8 m/s, β = 1.2",
        COLOR_BANK_SEG,
        "#FEF7EC",
        "#F3D19E",
    )
    tb_t, tb_s = draw_panel_card(
        ax_bg,
        px_b,
        card_y,
        card_w_b,
        card_h,
        hbar_h,
        badge_r,
        "B",
        "Travel times and navigation regimes",
        "Three navigation strategies\nin a parabolic current",
        COLOR_OPT,
        "#EDF7F6",
        "#A3D9D3",
    )
    checked_texts.append(("A title", ta_t, px_a, px_a + card_w_a, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("A sub", ta_s, px_a, px_a + card_w_a, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B title", tb_t, px_b, px_b + card_w_b, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B sub", tb_s, px_b, px_b + card_w_b, card_y + card_h - hbar_h, card_y + card_h))

    # Shared vertical plot geometry inside both cards (exact 1:1 scale in Panel A)
    ax_y = 2.22
    ax_h = 3.36  # top = 5.58 (0.67 clean margin below header strip at 6.25)
    x_min_a, x_max_a = -72.0, 26.0
    ax_w_a = ax_h * ((x_max_a - x_min_a) / RIVER_WIDTH)  # 4.116
    ax_x_a = px_a + 0.68  # ends at 4.936 inside 5.06

    # =========================================================================
    # Panel A — Bank-assisted time-optimal trajectory (exact 1:1 river scale)
    # =========================================================================
    ax_a = fig.add_axes([ax_x_a / LOG_W, ax_y / LOG_H, ax_w_a / LOG_W, ax_h / LOG_H], zorder=3)
    ax_a.set_facecolor(COLOR_WATER)
    ax_a.set_xlim(x_min_a, x_max_a)
    ax_a.set_ylim(0.0, RIVER_WIDTH)
    ax_a.set_xticks([-60, -40, -20, 0, 20])
    ax_a.set_yticks([0, 20, 40, 60, 80])

    ax_a.spines["top"].set_visible(True)
    ax_a.spines["bottom"].set_visible(True)
    ax_a.spines["top"].set_color(SPINE_COLOR)
    ax_a.spines["bottom"].set_color(SPINE_COLOR)
    ax_a.spines["top"].set_linewidth(lw(1.85))
    ax_a.spines["bottom"].set_linewidth(lw(1.85))
    ax_a.spines["left"].set_color("#94A3B8")
    ax_a.spines["left"].set_linewidth(lw(1.05))
    ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(
        axis="both",
        which="major",
        labelsize=fs(13.0),
        colors=SLATE,
        width=lw(1.05),
        length=4.0 * FS,
        pad=4.0 * FS,
    )
    ax_a.grid(True, which="major", color=GRID_WATER, linewidth=lw(0.90), zorder=0.5)
    ax_a.set_axisbelow(True)

    xl_a = ax_a.set_xlabel(
        "Longitudinal coordinate, x (m)",
        fontsize=fs(13.6),
        fontweight="bold",
        color=NAVY,
        labelpad=16.0 * FS,
    )
    yl_a = ax_a.set_ylabel(
        "Transverse coordinate, y (m)",
        fontsize=fs(13.6),
        fontweight="bold",
        color=NAVY,
        labelpad=5.5 * FS,
    )
    checked_texts.append(("A xlabel", xl_a, px_a + 0.04, px_a + card_w_a - 0.04, card_y + 0.06, ax_y))
    checked_texts.append(("A ylabel", yl_a, px_a + 0.02, ax_x_a, card_y + 0.20, card_y + card_h - hbar_h))

    # Subtle bank labels
    ax_a.text(-70.0, 76.5, "Left bank", fontsize=fs(12.8), style="italic", color=MUTED_SLATE, ha="left", va="top", path_effects=WATER_HALO, zorder=4)
    ax_a.text(24.5, 2.5, "Right bank", fontsize=fs(12.8), style="italic", color=MUTED_SLATE, ha="right", va="bottom", path_effects=WATER_HALO, zorder=4)

    # Thin dashed vertical reference line A-B
    ax_a.plot([0.0, 0.0], [0.0, RIVER_WIDTH], color=COLOR_CONST, linewidth=lw(1.45), linestyle=(0, (4.5, 3.0)), alpha=0.80, zorder=2.5)

    # Parabolic downstream current velocity arrows (zero at banks, max 2.7 m/s at y = 40 m)
    x_curr_base = 11.5
    curr_scale = 4.9  # u_max = 2.7 m/s -> 11.5 + 13.23 = 24.73 m < 26.0 m
    ax_a.plot([x_curr_base, x_curr_base], [0.0, RIVER_WIDTH], color=COLOR_STRAIGHT, linewidth=lw(0.95), linestyle=":", alpha=0.55, zorder=2.0)
    y_env = np.linspace(0.0, RIVER_WIDTH, 201)
    u_env = 6.0 * MEAN_CURRENT * (y_env / RIVER_WIDTH) * (1.0 - y_env / RIVER_WIDTH)
    ax_a.plot(x_curr_base + curr_scale * u_env, y_env, color=COLOR_STRAIGHT, linewidth=lw(1.05), alpha=0.35, zorder=2.1)
    for y_c in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]:
        u_c = 6.0 * MEAN_CURRENT * (y_c / RIVER_WIDTH) * (1.0 - y_c / RIVER_WIDTH)
        ax_a.add_patch(
            patches.FancyArrowPatch(
                (x_curr_base, y_c),
                (x_curr_base + curr_scale * u_c, y_c),
                arrowstyle="-|>,head_length=0.34,head_width=0.22",
                mutation_scale=9.2 * FS,
                linewidth=lw(1.55),
                color=COLOR_STRAIGHT,
                alpha=0.85,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=2.8,
            )
        )
    ax_a.scatter([x_curr_base, x_curr_base], [0.0, RIVER_WIDTH], s=14.0 * (FS**1.4), facecolor=COLOR_STRAIGHT, edgecolor="none", alpha=0.80, clip_on=False, zorder=3.0)

    # Maximum current speed annotation at midpoint (u_max = 2.7 m/s vs V = 1.5 m/s)
    t_umax = ax_a.text(
        10.2,
        39.5,
        "Max current\n2.7 m/s",
        fontsize=fs(12.6),
        fontweight="bold",
        color=COLOR_STRAIGHT,
        ha="right",
        va="center",
        linespacing=1.08,
        path_effects=WATER_HALO,
        zorder=6.5,
    )
    checked_texts.append(("A umax", t_umax, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))

    # Stage 1: Orange upstream bank segment A (0, 0) -> A' (-51.44, 0)
    x_ap = data["x_a_prime"]
    ax_a.plot(
        [0.0, x_ap],
        [0.0, 0.0],
        color=COLOR_BANK_SEG,
        linewidth=lw(3.4),
        solid_capstyle="round",
        clip_on=False,
        zorder=5.4,
    )

    # Stage 2: Teal-green time-optimal crossing A' (-51.44, 0) -> B (0, 80)
    ax_a.plot(
        data["x_cross"],
        data["y_cross"],
        color=COLOR_OPT,
        linewidth=lw(2.85),
        solid_capstyle="round",
        zorder=5.2,
    )

    # Points A (0, 0), A' (-51.44, 0), and B (0, 80)
    ax_a.scatter([0.0, 0.0], [0.0, RIVER_WIDTH], s=42.0 * (FS**1.4), facecolor=NAVY, edgecolor=BG_WHITE, linewidth=lw(1.25), clip_on=False, zorder=8.8)
    ax_a.scatter([x_ap], [0.0], s=44.0 * (FS**1.4), facecolor=COLOR_BANK_SEG, edgecolor=BG_WHITE, linewidth=lw(1.30), clip_on=False, zorder=8.9)

    t_pt_a = ax_a.text(-2.6, 3.2, "A", fontsize=fs(13.8), fontweight="bold", color=NAVY, ha="right", va="bottom", path_effects=WATER_HALO, zorder=9.0)
    t_pt_ap = ax_a.text(x_ap + 1.5, 4.2, "A′", fontsize=fs(13.8), fontweight="bold", color=COLOR_BANK_SEG, ha="left", va="bottom", path_effects=WATER_HALO, zorder=9.0)
    t_pt_b = ax_a.text(0.0, 83.0, "B", fontsize=fs(13.8), fontweight="bold", color=NAVY, ha="center", va="bottom", clip_on=False, zorder=9.0)
    checked_texts.append(("Pt A", t_pt_a, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Pt A'", t_pt_ap, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Pt B", t_pt_b, ax_x_a, ax_x_a + ax_w_a, ax_y + ax_h, card_y + card_h - hbar_h))

    # Boat 0 along upstream bank segment (pointing directly upstream, theta = 180 deg)
    draw_boat_and_heading(
        ax_a,
        0.5 * x_ap,
        0.0,
        180.0,
        arrow_color=COLOR_HEADING,
        hull_len=6.0,
        hull_w=2.7,
        bow_arrow_len=4.2,
        zorder=7.5,
    )

    # Five boats along the crossing trajectory (oriented along theta(Y), NOT tangent)
    for st in data["crossing_boats"]:
        draw_boat_and_heading(
            ax_a,
            st["x"],
            st["y"],
            st["theta_deg"],
            arrow_color=COLOR_HEADING,
            hull_len=6.0,
            hull_w=2.7,
            bow_arrow_len=4.0,
            zorder=7.2,
        )

    # Prominent physical-message callout in open upper-left water: reachability when U > V
    box_x0, box_y0, box_w, box_h = -70.2, 52.0, 62.5, 19.6
    ax_a.add_patch(
        patches.FancyBboxPatch(
            (box_x0, box_y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.0,rounding_size=2.0",
            facecolor=BG_WHITE,
            edgecolor=COLOR_OPT,
            linewidth=lw(1.55),
            alpha=0.97,
            zorder=8.2,
        )
    )
    t_reach_hdr = ax_a.text(
        box_x0 + 2.4,
        box_y0 + box_h - 4.4,
        "Destination B reached",
        fontsize=fs(13.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=8.6,
    )
    t_reach_body = ax_a.text(
        box_x0 + 2.4,
        box_y0 + 6.6,
        "Mean current speed: 1.8 m/s\nBoat speed: 1.5 m/s",
        fontsize=fs(12.2),
        fontweight="normal",
        color=SLATE,
        ha="left",
        va="center",
        linespacing=1.18,
        zorder=8.6,
    )

    # Three numerical annotations with equal, unboxed visual emphasis
    t_up = ax_a.text(
        -25.5,
        11.8,
        "Upstream travel:\n51.4 m in 34.3 s",
        fontsize=fs(12.4),
        fontweight="bold",
        color="#B45309",
        ha="center",
        va="center",
        linespacing=1.08,
        path_effects=WATER_HALO,
        zorder=8.0,
    )
    t_cr = ax_a.text(
        -70.0,
        43.0,
        "River crossing:\n68.3 s",
        fontsize=fs(12.4),
        fontweight="bold",
        color="#0F766E",
        ha="left",
        va="center",
        linespacing=1.08,
        path_effects=WATER_HALO,
        zorder=8.0,
    )
    t_tot = ax_a.text(
        -22.0,
        25.2,
        "Total travel time:\n102.6 s",
        fontsize=fs(12.4),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        linespacing=1.08,
        path_effects=WATER_HALO,
        zorder=8.0,
    )
    checked_texts.append(("Ann reach_h", t_reach_hdr, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Ann reach_b", t_reach_body, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Ann up", t_up, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Ann cr", t_cr, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Ann tot", t_tot, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))

    # =========================================================================
    # Panel B — Crossing times and navigation regimes (actual times in seconds)
    # =========================================================================
    ax_x_b = px_b + 0.88
    ax_w_b = px_b + card_w_b - 0.18 - ax_x_b  # 3.58

    ax_b = fig.add_axes([ax_x_b / LOG_W, ax_y / LOG_H, ax_w_b / LOG_W, ax_h / LOG_H], zorder=3)
    ax_b.set_facecolor(CARD_BG)
    ax_b.set_xlim(0.0, 1.52)
    ax_b.set_ylim(50.0, 160.0)
    ax_b.set_xticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    ax_b.set_xticklabels(["0.0", "0.3", "0.6", "0.9", "1.2", "1.5"])
    ax_b.set_yticks([60, 80, 100, 120, 140, 160])

    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_b.spines[sp].set_color(SPINE_COLOR)
        ax_b.spines[sp].set_linewidth(lw(1.15))
    ax_b.tick_params(
        axis="both",
        which="major",
        labelsize=fs(13.0),
        colors=SLATE,
        width=lw(1.05),
        length=4.0 * FS,
        pad=4.0 * FS,
    )
    ax_b.grid(True, which="major", color=GRID_CARD, linewidth=lw(0.90), zorder=0)
    ax_b.set_axisbelow(True)

    xl_b = ax_b.set_xlabel(
        "Dimensionless current strength,\n" + r"$\mathbf{\beta} = \mathbfit{U}/\mathbfit{V}$",
        fontsize=fs(13.6),
        fontweight="bold",
        color=NAVY,
        labelpad=6.5 * FS,
        linespacing=1.10,
    )
    yl_b = ax_b.set_ylabel(
        "Total travel time, T (s)",
        fontsize=fs(13.6),
        fontweight="bold",
        color=NAVY,
        labelpad=6.5 * FS,
    )
    checked_texts.append(("B xlabel", xl_b, px_b + 0.04, px_b + card_w_b - 0.04, card_y + 0.04, ax_y))
    checked_texts.append(("B ylabel", yl_b, px_b + 0.02, ax_x_b, card_y + 0.20, card_y + card_h - hbar_h))

    # Light background shading for the bank-assisted optimal regime (beta >= 0.7657)
    ax_b.axvspan(data["beta_2"], 1.52, facecolor=COLOR_SHADE_BA, alpha=0.58, zorder=1.0)
    t_reg = ax_b.text(
        1.21,
        126.0,
        "Bank-assisted\nregime",
        fontsize=fs(12.8),
        style="italic",
        fontweight="bold",
        color="#0F766E",
        ha="center",
        va="center",
        linespacing=1.10,
        path_effects=SHADE_HALO,
        zorder=4.0,
    )
    checked_texts.append(("B regime", t_reg, ax_x_b, ax_x_b + ax_w_b, ax_y, ax_y + ax_h))

    # Three vertical dashed critical current strength lines (all aligned at y = 52.5 s)
    crit_specs = [
        (data["beta_1"], COLOR_STRAIGHT, "2/3", -0.025, "right", 52.5),
        (data["beta_2"], COLOR_BANK_SEG, "0.766", -0.015, "left", 52.5),
        (data["beta_3"], COLOR_CONST, "1", +0.032, "left", 52.5),
    ]
    for bc, col, lbl, dx, ha_v, y_lbl in crit_specs:
        ax_b.axvline(bc, color=col, linewidth=lw(1.45), linestyle=(0, (4.0, 2.6)), alpha=0.78, zorder=2.2)
        t_c = ax_b.text(
            bc + dx,
            y_lbl,
            lbl,
            fontsize=fs(12.6),
            fontweight="bold",
            color=col,
            ha=ha_v,
            va="bottom",
            path_effects=SHADE_HALO if bc >= data["beta_2"] else CARD_HALO,
            zorder=6.0,
        )
        checked_texts.append((f"B crit {lbl}", t_c, ax_x_b, ax_x_b + ax_w_b, ax_y, ax_y + ax_h))

    # Three strategy curves (diverging curves continue naturally past upper limit 160 s)
    ax_b.plot(
        data["b_str"],
        data["t_str"],
        color=COLOR_STRAIGHT,
        linewidth=lw(2.50),
        linestyle=(0, (1.8, 2.0)),
        zorder=4.2,
    )
    ax_b.plot(
        data["b_con"],
        data["t_con"],
        color=COLOR_CONST,
        linewidth=lw(2.35),
        linestyle=(0, (5.2, 2.8)),
        zorder=4.4,
    )
    ax_b.plot(
        data["b_opt"],
        data["t_opt"],
        color=COLOR_OPT,
        linewidth=lw(2.90),
        linestyle="-",
        solid_capstyle="round",
        zorder=4.8,
    )

    # Highlight (beta = 1.2, T = 102.61 s) with a simple, unboxed label
    ax_b.scatter(
        [BETA_REF],
        [data["t_total_s"]],
        s=58.0 * (FS**1.4),
        facecolor=COLOR_BANK_SEG,
        edgecolor=BG_WHITE,
        linewidth=lw(1.5),
        zorder=6.8,
    )
    t_b12 = ax_b.annotate(
        "102.6 s\n(Panel A)",
        xy=(BETA_REF, data["t_total_s"]),
        xytext=(1.25, 79.0),
        fontsize=fs(12.6),
        fontweight="bold",
        color=SLATE,
        ha="center",
        va="center",
        linespacing=1.10,
        path_effects=SHADE_HALO,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.36,head_width=0.20",
            color=COLOR_BANK_SEG,
            lw=lw(1.45),
            shrinkA=4.0,
            shrinkB=5.0,
        ),
        zorder=7.0,
    )
    checked_texts.append(("B beta1.2", t_b12, ax_x_b, ax_x_b + ax_w_b, ax_y, ax_y + ax_h))

    # =========================================================================
    # 3. Compact Shared Bottom Legend Container (Figures 8-9 style)
    # =========================================================================
    card_w_full = LOG_W - 2.0 * margin_x
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, bar_y),
            card_w_full,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=1,
        )
    )
    r1_y = bar_y + 0.66
    r2_y = bar_y + 0.24
    ax_bg.plot([margin_x + 0.28, margin_x + card_w_full - 0.28], [bar_y + 0.45, bar_y + 0.45], color=GRID_CARD, lw=lw(0.95), zorder=2)

    # Row 1: Upstream bank travel | Time-optimal crossing / curve | Optimal boat heading
    c1_x = margin_x + 0.28
    ax_bg.add_line(Line2D([c1_x, c1_x + 0.40], [r1_y, r1_y], color=COLOR_BANK_SEG, lw=lw(3.2), solid_capstyle="round", zorder=4))
    tl1 = ax_bg.text(c1_x + 0.50, r1_y - 0.004, "Upstream bank travel", fontsize=fs(13.4), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    c2_x = margin_x + 3.48
    ax_bg.add_line(Line2D([c2_x, c2_x + 0.40], [r1_y, r1_y], color=COLOR_OPT, lw=lw(2.9), solid_capstyle="round", zorder=4))
    tl2 = ax_bg.text(c2_x + 0.50, r1_y - 0.004, "Time-optimal trajectory", fontsize=fs(13.4), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    c3_x = margin_x + 6.92
    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (c3_x, r1_y),
            (c3_x + 0.42, r1_y),
            arrowstyle="-|>,head_length=0.40,head_width=0.25",
            mutation_scale=10.2 * FS,
            linewidth=lw(2.15),
            color=COLOR_HEADING,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    tl3 = ax_bg.text(c3_x + 0.52, r1_y - 0.004, "Boat heading", fontsize=fs(13.4), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    # Row 2: Straight trajectory (Panel B) | Constant heading (Panel B) | Local current velocity
    ax_bg.add_line(Line2D([c1_x, c1_x + 0.40], [r2_y, r2_y], color=COLOR_STRAIGHT, lw=lw(2.5), linestyle=(0, (1.8, 2.0)), zorder=4))
    tl4 = ax_bg.text(c1_x + 0.50, r2_y - 0.004, "Straight trajectory", fontsize=fs(13.4), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    ax_bg.add_line(Line2D([c2_x, c2_x + 0.40], [r2_y, r2_y], color=COLOR_CONST, lw=lw(2.3), linestyle=(0, (5.2, 2.8)), zorder=4))
    tl5 = ax_bg.text(c2_x + 0.50, r2_y - 0.004, "Constant heading", fontsize=fs(13.4), fontweight="bold", color=SLATE, ha="left", va="center", zorder=4)

    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (c3_x, r2_y),
            (c3_x + 0.42, r2_y),
            arrowstyle="-|>,head_length=0.38,head_width=0.24",
            mutation_scale=10.0 * FS,
            linewidth=lw(1.85),
            color=COLOR_STRAIGHT,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    tl6 = ax_bg.text(c3_x + 0.52, r2_y - 0.004, "Local current", fontsize=fs(13.4), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    checked_texts.extend(
        [
            ("Leg1", tl1, margin_x, c2_x - 0.08, bar_y, bar_y + bar_h),
            ("Leg2", tl2, c2_x, c3_x - 0.08, bar_y, bar_y + bar_h),
            ("Leg3", tl3, c3_x, margin_x + card_w_full, bar_y, bar_y + bar_h),
            ("Leg4", tl4, margin_x, c2_x - 0.08, bar_y, bar_y + bar_h),
            ("Leg5", tl5, c2_x, c3_x - 0.08, bar_y, bar_y + bar_h),
            ("Leg6", tl6, c3_x, margin_x + card_w_full, bar_y, bar_y + bar_h),
        ]
    )

    # Programmatic 2D bounding-box verification
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()
    for name, txt, xmin, xmax, ymin, ymax in checked_texts:
        bb = txt.get_window_extent(renderer=renderer).transformed(inv_t)
        pad_l = bb.x0 - xmin
        pad_r = xmax - bb.x1
        pad_b = bb.y0 - ymin
        pad_t = ymax - bb.y1
        status = "WARN" if min(pad_l, pad_r, pad_b, pad_t) < 0.02 else "FIT "
        print(f"  [{status}] {name:16s}: L={pad_l:+.3f}, R={pad_r:+.3f}, B={pad_b:+.3f}, T={pad_t:+.3f}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
