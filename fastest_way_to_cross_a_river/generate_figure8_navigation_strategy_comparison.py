#!/usr/bin/env python3
"""Generate Figure 8: Comparison of Navigation Strategies as a Function of Current Strength.

Produces the PNG (2400 x 2280 px, 300 dpi) combining:
  A — Grouped bar chart of actual crossing times T (in seconds, for the article's
      reference configuration L = 80 m, V = 1.5 m/s, still-water time T_0 = 53.3 s)
      at three selected dimensionless current strengths:
        * beta = 0.4  (weak current, U = 0.6 m/s)
        * beta = 2/3  (reference current, U = 1.0 m/s)
        * beta = 0.8  (stronger current, U = 1.2 m/s)
      comparing all four velocity profiles (uniform, parabolic, generalized symmetric,
      and asymmetric) under both navigation strategies (straight trajectory with
      variable heading vs. curved trajectory with constant heading), and explicitly
      marking impossible straight crossings (T = inf).
  B — Feasibility intervals of finite-time crossings across continuous current
      strengths beta = U / V, highlighting excluded critical values with open circles
      and four-decimal annotations.

Reuses the exact typography, font-size hierarchy (fs(13.0)-fs(18.2)), rounded panel-card
language, tinted header strips, circular badges, shared bottom legend container, and
color palette of Figures 3, 4, 5, 6, and 7 (8.0 x 7.60 in canvas, LOG_W = 10.0,
LOG_H = 9.50, FS = 0.80).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import beta as beta_fn

# Paths & project solvers / experimental archives
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.flows.asymmetric import AsymmetricBetaLongitudinalFlow
from river_crossing.flows.longitudinal import (
    GeneralizedLongitudinalFlow,
    ParabolicLongitudinalFlow,
    UniformLongitudinalFlow,
)
from river_crossing.solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_straight_trajectory,
)

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_navigation_strategy_comparison.png"
PHASE1_CRIT_CSV = BASE_DIR / "outputs" / "results" / "critical_thresholds.csv"
PHASE3_CRIT_AB_CSV = BASE_DIR / "outputs" / "phase3" / "analytical" / "critical_thresholds_ab.csv"
PHASE3_SWEEP_CSV = BASE_DIR / "outputs" / "phase3" / "analytical" / "current_strength_sweep_asymmetric.csv"

# Physical reference configuration (Sections 2-3, Table 1, and Figure 7)
RIVER_WIDTH = 80.0   # m
BOAT_SPEED = 1.5     # m/s
T_STILL = RIVER_WIDTH / BOAT_SPEED  # 53.333333333333336 s

# Canvas & Figures 3-7 exact scaling parity (8.0 x 7.60 in @ 300 dpi = 2400 x 2280 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 7.60
LOG_W, LOG_H = 10.0, 9.50
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figures 3-7 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 3-7 linewidth to physical canvas."""
    return width * FS


def tint_color(hex_color: str, weight: float = 0.24) -> tuple[float, float, float]:
    """Blend hex_color with white (weight in [0, 1] of original color)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return (1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b)


# Unified Figures 3-7 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"
INFEASIBLE_GRAY = "#CBD5E1"
COLOR_REF = "#64748B"
COLOR_IMPOSSIBLE = "#C93B2B"  # Matches Figure 7A asymptotic-barrier red

# Persistent velocity-profile colors from Figure 6
COLOR_UNIFORM = "#64748B"     # Uniform (a = b = 0) & Constant heading (all profiles)
COLOR_PARABOLIC = "#438DCB"   # Parabolic (a = b = 1)
COLOR_GEN_SYM = "#22978B"     # Generalized symmetric (a = b = 0.4)
COLOR_ASYMMETRIC = "#9060B4"  # Asymmetric (a = 0.5, b = 0.2)

CARD_HALO = [pe.withStroke(linewidth=lw(3.4), foreground=CARD_BG)]
WHITE_HALO = [pe.withStroke(linewidth=lw(3.2), foreground=BG_WHITE)]

BETA_GROUPS = [
    {
        "key": "weak",
        "beta": 0.4,
        "title": "Weak current (β = 0.4)",
        "expected_const_s": 58.2,
    },
    {
        "key": "ref",
        "beta": 2.0 / 3.0,
        "title": "Reference (β = 2/3)",
        "expected_const_s": 71.6,
    },
    {
        "key": "strong",
        "beta": 0.8,
        "title": "Stronger current (β = 0.8)",
        "expected_const_s": 88.9,
    },
]

PROFILES = [
    {
        "key": "uniform",
        "label_a": "Uniform",
        "label_b": "Constant heading\n(all profiles)",
        "a": 0.0,
        "b": 0.0,
        "color": COLOR_UNIFORM,
        "expected_bc_4d": "1.0000",
        "expected_straight_s": {0.4: 58.2, 2.0 / 3.0: 71.6, 0.8: 88.9},
    },
    {
        "key": "parabolic",
        "label_a": "Parabolic",
        "label_b": "Straight (parabolic)",
        "a": 1.0,
        "b": 1.0,
        "color": COLOR_PARABOLIC,
        "expected_bc_4d": "0.6667",
        "expected_straight_s": {0.4: 59.9, 2.0 / 3.0: math.inf, 0.8: math.inf},
    },
    {
        "key": "gen_sym",
        "label_a": "Generalized symmetric",
        "label_b": "Straight (generalized\nsymmetric)",
        "a": 0.4,
        "b": 0.4,
        "color": COLOR_GEN_SYM,
        "expected_bc_4d": "0.8176",
        "expected_straight_s": {0.4: 58.7, 2.0 / 3.0: 76.3, 0.8: 129.6},
    },
    {
        "key": "asymmetric",
        "label_a": "Asymmetric",
        "label_b": "Straight (asymmetric)",
        "a": 0.5,
        "b": 0.2,
        "color": COLOR_ASYMMETRIC,
        "expected_bc_4d": "0.8008",
        "expected_straight_s": {0.4: 58.8, 2.0 / 3.0: 77.6, 0.8: 214.1},
    },
]


def profile_f(y: float | np.ndarray, a: float, b: float) -> float | np.ndarray:
    """Normalized Euler-Beta velocity profile shape function f(Y) from Eq. (13)."""
    if a == 0.0 and b == 0.0:
        return np.ones_like(y, dtype=float) if isinstance(y, np.ndarray) else 1.0
    norm = float(beta_fn(a + 1.0, b + 1.0))
    return (np.asarray(y, dtype=float) ** a) * ((1.0 - np.asarray(y, dtype=float)) ** b) / norm


def analytical_beta_crit(a: float, b: float) -> tuple[float, float]:
    """Exact critical current strength beta_straight = 1 / max f(Y) from Eq. (16) and Y_max."""
    if a == 0.0 and b == 0.0:
        return 1.0, 0.5
    y_max = a / (a + b)
    f_max = float(profile_f(y_max, a, b))
    return 1.0 / f_max, y_max


def normalized_constant_heading_time(beta_val: float) -> float:
    """Normalized constant-heading crossing time T_constant / T_0 from Eq. (18)."""
    if beta_val >= 1.0:
        return math.inf
    return 1.0 / math.sqrt(1.0 - beta_val * beta_val)


def normalized_straight_time(beta_val: float, a: float, b: float) -> float:
    """Normalized straight crossing time T_straight / T_0 from Eq. (15), split at Y_max."""
    if beta_val == 0.0:
        return 1.0
    if a == 0.0 and b == 0.0:
        return normalized_constant_heading_time(beta_val)

    b_crit, y_max = analytical_beta_crit(a, b)
    if beta_val >= b_crit:
        return math.inf

    norm = float(beta_fn(a + 1.0, b + 1.0))

    def integrand(y: float) -> float:
        fy = (y**a) * ((1.0 - y) ** b) / norm
        val = 1.0 - (beta_val * fy) ** 2
        return 1.0 / math.sqrt(val)

    left, _ = quad(integrand, 0.0, y_max, epsabs=1e-12, epsrel=1e-11, limit=250)
    right, _ = quad(integrand, y_max, 1.0, epsabs=1e-12, epsrel=1e-11, limit=250)
    return float(left + right)


def compute_and_validate_data() -> dict:
    """Compute exact crossing times (in seconds) and critical thresholds, verifying all benchmarks."""
    results: dict = {"profiles": {}, "groups": {}}

    for g in BETA_GROUPS:
        b_val = g["beta"]
        t_const_s = T_STILL * normalized_constant_heading_time(b_val)
        assert abs(round(t_const_s, 1) - g["expected_const_s"]) < 1e-9, (
            f"Constant-heading mismatch at beta={b_val}: {t_const_s:.3f} vs {g['expected_const_s']}"
        )
        results["groups"][g["key"]] = {
            "beta": b_val,
            "t_const_s": t_const_s,
            "straight_s": {},
        }

    for spec in PROFILES:
        a, b = spec["a"], spec["b"]
        bc, ym = analytical_beta_crit(a, b)
        assert f"{bc:.4f}" == spec["expected_bc_4d"], (
            f"Critical beta mismatch for {spec['key']}: {bc:.6f} vs {spec['expected_bc_4d']}"
        )
        results["profiles"][spec["key"]] = {"beta_crit": bc, "y_max": ym}

        summary_parts = []
        for g in BETA_GROUPS:
            b_val = g["beta"]
            tau_s = normalized_straight_time(b_val, a, b)
            t_s = T_STILL * tau_s if math.isfinite(tau_s) else math.inf
            exp_s = spec["expected_straight_s"][b_val]
            if math.isinf(exp_s):
                assert math.isinf(t_s), f"Expected inf for {spec['key']} at beta={b_val}, got {t_s}"
                summary_parts.append(f"{b_val:.2f}->inf")
            else:
                assert abs(round(t_s, 1) - exp_s) < 1e-9, (
                    f"Straight time mismatch for {spec['key']} at beta={b_val}: {t_s:.3f} vs {exp_s}"
                )
                t_c = results["groups"][g["key"]]["t_const_s"]
                assert t_c <= t_s + 1e-12, "Jensen inequality violated"
                pct_saved = 100.0 * (1.0 - t_c / t_s)
                summary_parts.append(f"{b_val:.2f}->{t_s:.1f}s (-{pct_saved:.1f}%)")
            results["groups"][g["key"]]["straight_s"][spec["key"]] = t_s

        print(f"[VALIDATED] {spec['label_a']:35s} | beta_c={bc:.4f} | " + ", ".join(summary_parts))

    return results


def cross_check_established_experiments(results: dict) -> None:
    """Cross-check against Phase 1 & Phase 3 CSV outputs and src/river_crossing solvers."""
    if PHASE1_CRIT_CSV.exists():
        df1 = pd.read_csv(PHASE1_CRIT_CSV)
        p_par = float(df1.loc[df1["model"] == "parabolic_p1.00", "beta_1_straight_limit"].iloc[0])
        assert abs(p_par - results["profiles"]["parabolic"]["beta_crit"]) < 1e-13
        p_gen = float(df1.loc[df1["model"] == "generalized_p0.40", "beta_1_straight_limit"].iloc[0])
        assert abs(p_gen - results["profiles"]["gen_sym"]["beta_crit"]) < 1e-13
        print("[ARCHIVE OK] Verified parabolic & generalized symmetric critical_thresholds.csv parity (< 1e-13)")

    if PHASE3_CRIT_AB_CSV.exists():
        df3 = pd.read_csv(PHASE3_CRIT_AB_CSV)
        for key, a, b in [("parabolic", 1.0, 1.0), ("gen_sym", 0.4, 0.4), ("asymmetric", 0.5, 0.2)]:
            row = df3[np.isclose(df3["exponent_a"], a) & np.isclose(df3["exponent_b"], b)]
            assert not row.empty, f"Missing ({a}, {b}) in critical_thresholds_ab.csv"
            bc_arch = float(row["beta_1"].iloc[0])
            assert abs(bc_arch - results["profiles"][key]["beta_crit"]) < 1e-13
        print("[ARCHIVE OK] Verified Phase 3 critical_thresholds_ab.csv parity (< 1e-13)")

    if PHASE3_SWEEP_CSV.exists():
        dfs = pd.read_csv(PHASE3_SWEEP_CSV)
        for g_key, b_val in [("weak", 0.4), ("strong", 0.8)]:
            for p_key, a, b in [("parabolic", 1.0, 1.0), ("asymmetric", 0.5, 0.2)]:
                sub = dfs[
                    np.isclose(dfs["exponent_a"], a)
                    & np.isclose(dfs["exponent_b"], b)
                    & np.isclose(dfs["beta"], b_val)
                ]
                if not sub.empty and sub["straight_status"].iloc[0] == "feasible_straight":
                    t_csv = float(sub["T_straight_s"].iloc[0])
                    assert abs(t_csv - results["groups"][g_key]["straight_s"][p_key]) < 1e-4
        print("[ARCHIVE OK] Cross-validated current_strength_sweep_asymmetric.csv parity (< 1e-4 s)")

    # Cross-check all three selected current strengths against src/river_crossing solvers
    for g in BETA_GROUPS:
        u_mean = g["beta"] * BOAT_SPEED
        flows = {
            "uniform": UniformLongitudinalFlow(RIVER_WIDTH, u_mean),
            "parabolic": ParabolicLongitudinalFlow(RIVER_WIDTH, u_mean),
            "gen_sym": GeneralizedLongitudinalFlow(RIVER_WIDTH, u_mean, 0.4),
            "asymmetric": AsymmetricBetaLongitudinalFlow(RIVER_WIDTH, u_mean, 0.5, 0.2),
        }
        for key, flow in flows.items():
            res_c = solve_constant_heading_longitudinal(flow, RIVER_WIDTH, BOAT_SPEED, n_samples=2001)
            assert res_c.success and abs(res_c.crossing_time - results["groups"][g["key"]]["t_const_s"]) < 1e-7
            res_s = solve_straight_trajectory(flow, RIVER_WIDTH, BOAT_SPEED, n_samples=2001)
            exp_t = results["groups"][g["key"]]["straight_s"][key]
            if math.isinf(exp_t):
                assert not res_s.success and math.isinf(res_s.crossing_time)
            else:
                assert res_s.success and abs(res_s.crossing_time - exp_t) < 5e-2
    print("[SOLVER OK] Verified exact crossing-time parity with src/river_crossing solvers across all 12 cases")


def style_scientific_axes(ax: plt.Axes) -> None:
    """Apply clean Figure 5 & 6 scientific frame and background grid."""
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.15))
    ax.spines["bottom"].set_linewidth(lw(1.15))
    ax.tick_params(
        axis="both",
         colors=SLATE,
        labelsize=fs(13.0),
        length=4.0 * FS,
        width=lw(1.05),
        pad=4.0 * FS,
    )
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.95), zorder=0)
    ax.set_axisbelow(True)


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
    """Draw rounded panel card + tinted header strip + circular letter badge (Figures 5-7 style)."""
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
    sub_y = py + ph - 0.545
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
        va="center",
        zorder=4,
    )
    return t_title, t_sub


def create_figure(png_path: Path = OUTPUT_PNG, dpi: int = 300) -> None:
    """Compose and render vertically stacked Figure 8 (grouped crossing-time bars + feasibility)."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
            "hatch.linewidth": lw(1.05),
        }
    )

    results = compute_and_validate_data()
    cross_check_established_experiments(results)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (exact Figures 5-7 font sizes: fs(18.2) bold & fs(15.6) italic)
    t_main = ax_bg.text(
        5.0,
        9.25,
        "Crossing Times and Feasibility Limits",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_glob_sub = ax_bg.text(
        5.0,
        8.92,
        "Crossing times for selected regimes and feasibility limits across current strengths",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 8.68, LOG_H))
    checked_texts.append(("Main subtitle", t_glob_sub, 0.05, LOG_W - 0.05, 8.68, LOG_H))

    # 2. Vertically Stacked Panel Cards + Compact Bottom Legend Container
    margin_x = 0.14
    card_w = LOG_W - 2.0 * margin_x  # 9.72
    hbar_h = 0.74
    badge_r = 0.138

    bar_y, bar_h = 0.08, 0.54          # Compact single-row Panel B legend container: 0.08 .. 0.62
    card_b_y, card_b_h = 0.74, 3.00    # Panel B card (unchanged layout): 0.74 .. 3.74
    card_a_y, card_a_h = 3.86, 4.82    # Panel A card: 3.86 .. 8.68

    ta_t, ta_s = draw_panel_card(
        ax_bg,
        margin_x,
        card_a_y,
        card_w,
        card_a_h,
        hbar_h,
        badge_r,
        "A",
        "Crossing times for selected current strengths",
        "Straight trajectory with variable heading versus constant heading (L = 80 m, V = 1.5 m/s)",
        COLOR_PARABOLIC,
        "#EDF5FC",
        "#A8CEEE",
    )
    tb_t, tb_s = draw_panel_card(
        ax_bg,
        margin_x,
        card_b_y,
        card_w,
        card_b_h,
        hbar_h,
        badge_r,
        "B",
        "Feasibility of finite-time crossings",
        "Ranges of current strength permitting arrival at destination B",
        COLOR_GEN_SYM,
        "#EDF7F6",
        "#A3D9D3",
    )
    checked_texts.append(("A title", ta_t, margin_x, margin_x + card_w, card_a_y + card_a_h - hbar_h, card_a_y + card_a_h))
    checked_texts.append(("A sub", ta_s, margin_x, margin_x + card_w, card_a_y + card_a_h - hbar_h, card_a_y + card_a_h))
    checked_texts.append(("B title", tb_t, margin_x, margin_x + card_w, card_b_y + card_b_h - hbar_h, card_b_y + card_b_h))
    checked_texts.append(("B sub", tb_s, margin_x, margin_x + card_w, card_b_y + card_b_h - hbar_h, card_b_y + card_b_h))

    # =========================================================================
    # Panel A — Grouped Bar Chart of Actual Crossing Times T (s)
    # =========================================================================
    ax_x_a, ax_w_a = 1.06, 8.62  # ends at 9.68 (same right margin as Panel B)
    ax_y_a, ax_h_a = 4.62, 3.16  # top = 7.78 (0.16 clear below Panel A header strip at 7.94)

    ax_a = fig.add_axes([ax_x_a / LOG_W, ax_y_a / LOG_H, ax_w_a / LOG_W, ax_h_a / LOG_H], zorder=3)
    style_scientific_axes(ax_a)
    ax_a.xaxis.grid(False)

    # Coordinate geometry inside ax_a (matching logical widths 1:1 for isotropic bar spacing)
    ax_a.set_xlim(0.0, ax_w_a)
    y_max_a = 242.0
    ax_a.set_ylim(0.0, y_max_a)
    ax_a.set_yticks([0, 50, 100, 150, 200])

    yl_a = ax_a.set_ylabel(
        "Crossing time, T (s)",
        fontsize=fs(13.8),
        fontweight="bold",
        color=NAVY,
        labelpad=8.5 * FS,
    )
    checked_texts.append(("A ylabel", yl_a, margin_x + 0.03, ax_x_a, card_a_y + 0.10, card_a_y + card_a_h - hbar_h))

    # Still-water baseline T_0 = 53.3 s across Panel A
    ax_a.axhline(
        T_STILL,
        color=COLOR_REF,
        linewidth=lw(1.35),
        linestyle=(0, (3.2, 2.4)),
        alpha=0.80,
        zorder=2.1,
    )

    # Bar cluster layout across ax_w_a = 8.62
    bar_w = 0.245
    inner_gap = 0.028
    pair_w = 2.0 * bar_w + inner_gap  # 0.518
    pair_gap = 0.135
    group_w = 4.0 * pair_w + 3.0 * pair_gap  # 2.477
    group_gap = 0.38
    total_clusters_w = 3.0 * group_w + 2.0 * group_gap  # 8.191
    start_x = 0.5 * (ax_w_a - total_clusters_w)  # 0.2145

    group_centers: list[float] = []
    for g_idx, g in enumerate(BETA_GROUPS):
        gx0 = start_x + g_idx * (group_w + group_gap)
        g_center = gx0 + 0.5 * group_w
        group_centers.append(g_center)

        # Subtle vertical group divider between current-strength regimes
        if g_idx > 0:
            sep_x = gx0 - 0.5 * group_gap
            ax_a.axvline(sep_x, color="#CBD5E1", linewidth=lw(1.0), linestyle="-", alpha=0.75, zorder=1.2)

        g_res = results["groups"][g["key"]]
        t_const = g_res["t_const_s"]

        for p_idx, spec in enumerate(PROFILES):
            px0 = gx0 + p_idx * (pair_w + pair_gap)
            x_straight = px0
            x_const = px0 + bar_w + inner_gap
            col = spec["color"]
            t_str = g_res["straight_s"][spec["key"]]

            # Right bar: Constant heading (solid profile color)
            ax_a.add_patch(
                patches.Rectangle(
                    (x_const, 0.0),
                    bar_w,
                    t_const,
                    facecolor=col,
                    edgecolor=col,
                    linewidth=lw(1.15),
                    zorder=3.6,
                )
            )

            # Left bar: Straight trajectory (tinted + hatched profile color, or explicit Impossible marker)
            if math.isfinite(t_str):
                ax_a.add_patch(
                    patches.Rectangle(
                        (x_straight, 0.0),
                        bar_w,
                        t_str,
                        facecolor=tint_color(col, 0.22),
                        edgecolor=col,
                        linewidth=lw(1.25),
                        hatch="///",
                        zorder=3.5,
                    )
                )

                if spec["key"] == "uniform":
                    # Both bars equal T_const: position over uniform pair with balanced gap to pair 2
                    lbl_x = px0 + 0.40 * pair_w
                    lbl_y = t_str + 3.6
                else:
                    # Straight bar is strictly taller than constant-heading bar
                    lbl_x = x_straight + 0.5 * bar_w
                    lbl_y = t_str + 3.6

                t_val = ax_a.text(
                    lbl_x,
                    lbl_y,
                    f"{t_str:.1f}",
                    fontsize=fs(13.0),
                    fontweight="bold",
                    color=NAVY if spec["key"] == "uniform" else col,
                    ha="center",
                    va="bottom",
                    path_effects=CARD_HALO,
                    zorder=5.0,
                )
                checked_texts.append(
                    (
                        f"Bar {g['key']}-{spec['key']}",
                        t_val,
                        ax_x_a + gx0 - 0.14,
                        ax_x_a + gx0 + group_w + 0.14,
                        ax_y_a,
                        ax_y_a + ax_h_a,
                    )
                )
            else:
                # Explicit compact marker (red cross + infinity) for impossible straight crossing
                cx_imp = x_straight + 0.5 * bar_w
                ax_a.scatter(
                    [cx_imp],
                    [10.0],
                    marker="x",
                    s=54.0 * (FS**1.4),
                    color=COLOR_IMPOSSIBLE,
                    linewidths=lw(2.3),
                    zorder=5.2,
                )
                t_imp = ax_a.text(
                    cx_imp,
                    20.5,
                    "∞",
                    fontsize=fs(15.6),
                    fontweight="bold",
                    color=COLOR_IMPOSSIBLE,
                    ha="center",
                    va="bottom",
                    path_effects=CARD_HALO,
                    zorder=5.3,
                )
                checked_texts.append(
                    (
                        f"Imp {g['key']}-{spec['key']}",
                        t_imp,
                        ax_x_a + x_straight - 0.05,
                        ax_x_a + x_const + 0.02,
                        ax_y_a,
                        ax_y_a + ax_h_a,
                    )
                )

        # Two-line regime label + common constant-heading crossing time beneath each group
        grp_log_cx = ax_x_a + g_center
        t_gt = ax_bg.text(
            grp_log_cx,
            ax_y_a - 0.24,
            g["title"],
            fontsize=fs(13.6),
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            zorder=5,
        )
        t_gs = ax_bg.text(
            grp_log_cx,
            ax_y_a - 0.52,
            f"Constant heading: {t_const:.1f} s",
            fontsize=fs(13.0),
            fontweight="normal",
            color=SLATE,
            ha="center",
            va="center",
            zorder=5,
        )
        g_xmin = ax_x_a + gx0 - 0.18
        g_xmax = ax_x_a + gx0 + group_w + 0.18
        checked_texts.append((f"Grp title {g['key']}", t_gt, g_xmin, g_xmax, card_a_y + 0.04, ax_y_a))
        checked_texts.append((f"Grp const {g['key']}", t_gs, g_xmin, g_xmax, card_a_y + 0.04, ax_y_a))

    ax_a.set_xticks(group_centers)
    ax_a.set_xticklabels(["", "", ""])

    # =========================================================================
    # Panel A Two-Column Legend Card (open upper-left sky above weak & ref groups)
    # =========================================================================
    ax_top = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none", zorder=8)
    ax_top.set_xlim(0.0, LOG_W)
    ax_top.set_ylim(0.0, LOG_H)
    ax_top.axis("off")

    lx, ly = ax_x_a + 0.12, ax_y_a + 1.62
    lw_box, lh_box = 5.33, 1.44
    ax_top.add_patch(
        patches.FancyBboxPatch(
            (lx, ly),
            lw_box,
            lh_box,
            boxstyle="round,pad=0.0,rounding_size=0.065",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.05),
            alpha=0.97,
            zorder=8.0,
        )
    )

    # Vertical divider inside legend box separating Velocity Profiles vs Navigation Strategies
    div_x = lx + 2.85
    ax_top.plot([div_x, div_x], [ly + 0.12, ly + lh_box - 0.12], color=GRID_COLOR, lw=lw(1.0), zorder=8.2)

    # Column 1: Velocity profiles (persistent colors across Panels A and B)
    t_hdr1 = ax_top.text(
        lx + 0.12,
        ly + lh_box - 0.185,
        "Velocity profiles",
        fontsize=fs(13.0),
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        zorder=8.5,
    )
    checked_texts.append(("LegA hdr1", t_hdr1, lx, div_x, ly, ly + lh_box))

    prof_ys = [ly + 0.985, ly + 0.722, ly + 0.458, ly + 0.195]
    for spec, py_r in zip(PROFILES, prof_ys):
        ax_top.add_patch(
            patches.Rectangle(
                (lx + 0.12, py_r - 0.075),
                0.21,
                0.15,
                facecolor=spec["color"],
                edgecolor=spec["color"],
                linewidth=lw(0.9),
                zorder=8.5,
            )
        )
        t_pl = ax_top.text(
            lx + 0.40,
            py_r - 0.004,
            spec["label_a"],
            fontsize=fs(13.0),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=8.5,
        )
        checked_texts.append((f"LegA '{spec['key']}'", t_pl, lx, div_x, ly, ly + lh_box))

    # Column 2: Navigation strategies & baseline
    NEUTRAL_DARK = "#334155"
    sx = div_x + 0.12
    t_hdr2 = ax_top.text(
        sx,
        ly + lh_box - 0.185,
        "Navigation strategies",
        fontsize=fs(13.0),
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        zorder=8.5,
    )
    checked_texts.append(("LegA hdr2", t_hdr2, div_x, lx + lw_box, ly, ly + lh_box))

    # Row 1: Straight trajectory (hatched swatch)
    ax_top.add_patch(
        patches.Rectangle(
            (sx, prof_ys[0] - 0.076),
            0.22,
            0.152,
            facecolor=tint_color(NEUTRAL_DARK, 0.18),
            edgecolor=NEUTRAL_DARK,
            linewidth=lw(1.15),
            hatch="///",
            zorder=8.5,
        )
    )
    t_s1 = ax_top.text(
        sx + 0.30,
        prof_ys[0] - 0.004,
        "Straight trajectory",
        fontsize=fs(13.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=8.5,
    )

    # Row 2: Constant heading (solid swatch)
    ax_top.add_patch(
        patches.Rectangle(
            (sx, prof_ys[1] - 0.076),
            0.22,
            0.152,
            facecolor=NEUTRAL_DARK,
            edgecolor=NEUTRAL_DARK,
            linewidth=lw(1.15),
            zorder=8.5,
        )
    )
    t_s2 = ax_top.text(
        sx + 0.30,
        prof_ys[1] - 0.004,
        "Constant heading",
        fontsize=fs(13.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=8.5,
    )

    # Row 3: Impossible straight crossing (red X)
    ax_top.scatter(
        [sx + 0.11],
        [prof_ys[2]],
        marker="x",
        s=50.0 * (FS**1.4),
        color=COLOR_IMPOSSIBLE,
        linewidths=lw(2.2),
        zorder=8.6,
    )
    t_s3 = ax_top.text(
        sx + 0.30,
        prof_ys[2] - 0.004,
        "Impossible (T = ∞)",
        fontsize=fs(13.0),
        fontweight="bold",
        color=COLOR_IMPOSSIBLE,
        ha="left",
        va="center",
        zorder=8.5,
    )

    # Row 4: Still-water baseline T_0 = 53.3 s
    ax_top.plot(
        [sx, sx + 0.23],
        [prof_ys[3], prof_ys[3]],
        color=COLOR_REF,
        linewidth=lw(1.5),
        linestyle=(0, (3.0, 2.2)),
        zorder=8.5,
    )
    t_s4 = ax_top.text(
        sx + 0.30,
        prof_ys[3] - 0.004,
        "Still water (53.3 s)",
        fontsize=fs(13.0),
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
        zorder=8.5,
    )
    checked_texts.extend(
        [
            ("LegA str1", t_s1, div_x, lx + lw_box, ly, ly + lh_box),
            ("LegA str2", t_s2, div_x, lx + lw_box, ly, ly + lh_box),
            ("LegA str3", t_s3, div_x, lx + lw_box, ly, ly + lh_box),
            ("LegA str4", t_s4, div_x, lx + lw_box, ly, ly + lh_box),
        ]
    )

    # =========================================================================
    # Panel B — Feasibility of finite-time crossings (retained unchanged!)
    # =========================================================================
    ax_x_b, ax_w_b = 2.38, 7.30  # ends at 9.68
    ax_y_b, ax_h_b = 1.39, 1.46  # top = 2.85

    xticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    xtick_labels = ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]

    ax_b = fig.add_axes([ax_x_b / LOG_W, ax_y_b / LOG_H, ax_w_b / LOG_W, ax_h_b / LOG_H], zorder=3)
    style_scientific_axes(ax_b)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlim(0.0, 1.05)
    ax_b.set_ylim(-0.62, 4.02)
    ax_b.set_xticks(xticks)
    ax_b.set_xticklabels(xtick_labels)
    ax_b.set_yticks([])
    ax_b.yaxis.grid(False)

    xl_b = ax_b.set_xlabel(
        r"Dimensionless current strength, $\mathbf{\beta} = \mathbfit{U}/\mathbfit{V}$",
        fontsize=fs(13.8),
        fontweight="bold",
        color=NAVY,
        labelpad=7.0 * FS,
    )
    checked_texts.append(("B xlabel", xl_b, margin_x, margin_x + card_w, card_b_y, ax_y_b))

    y_rows = [3.26, 2.16, 1.04, -0.06]
    open_circle_size = 72.0 * (FS**1.4)
    closed_dot_size = 38.0 * (FS**1.4)

    for spec, y_r in zip(PROFILES, y_rows):
        bc = results["profiles"][spec["key"]]["beta_crit"]
        col = spec["color"]

        ax_b.axvline(
            bc,
            color=col,
            linewidth=lw(1.2),
            linestyle=(0, (3.2, 2.4)),
            alpha=0.40,
            zorder=1.5,
        )

        # Light gray segment for infeasible current strengths [beta_crit, 1.05]
        ax_b.plot(
            [bc, 1.05],
            [y_r, y_r],
            color=INFEASIBLE_GRAY,
            linewidth=lw(5.2),
            solid_capstyle="butt",
            clip_on=False,
            zorder=2.5,
        )

        # Colored segment for feasible current strengths [0, beta_crit)
        ax_b.plot(
            [0.0, bc],
            [y_r, y_r],
            color=col,
            linewidth=lw(5.6),
            solid_capstyle="butt",
            clip_on=False,
            zorder=3.5,
        )

        # Closed endpoint at beta = 0 (0 <= beta)
        ax_b.scatter(
            [0.0],
            [y_r],
            s=closed_dot_size,
            facecolor=col,
            edgecolor="none",
            clip_on=False,
            zorder=4.5,
        )

        # Open circle at excluded critical value beta = beta_crit
        ax_b.scatter(
            [bc],
            [y_r],
            s=open_circle_size,
            facecolor=BG_WHITE,
            edgecolor=col,
            linewidth=lw(2.3),
            clip_on=False,
            zorder=5.5,
        )

        bc_str = f"{bc:.4f}"
        if spec["key"] == "uniform":
            ax_b.text(
                bc - 0.018,
                y_r + 0.22,
                bc_str,
                fontsize=fs(13.2),
                fontweight="bold",
                color=col,
                ha="right",
                va="bottom",
                path_effects=CARD_HALO,
                zorder=6.0,
            )
        else:
            ax_b.text(
                bc + 0.020,
                y_r + 0.02,
                bc_str,
                fontsize=fs(13.2),
                fontweight="bold",
                color=col,
                ha="left",
                va="center",
                path_effects=CARD_HALO,
                zorder=6.0,
            )

        t_lbl = ax_b.text(
            -0.022,
            y_r,
            spec["label_b"],
            transform=ax_b.get_yaxis_transform(),
            fontsize=fs(13.0),
            fontweight="bold" if spec["key"] == "uniform" else "normal",
            color=NAVY if spec["key"] == "uniform" else SLATE,
            ha="right",
            va="center",
            linespacing=1.02,
            zorder=5.0,
        )
        checked_texts.append((f"B row '{spec['key']}'", t_lbl, margin_x + 0.04, ax_x_b, card_b_y + 0.35, card_b_y + card_b_h - hbar_h))

    # =========================================================================
    # 3. Compact Single-Row Bottom Legend Container for Panel B (neutral dark!)
    # =========================================================================
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, bar_y),
            card_w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=1,
        )
    )

    ry_b = bar_y + 0.5 * bar_h
    b1_x = margin_x + 0.48
    ax_bg.plot([b1_x, b1_x + 0.42], [ry_b, ry_b], color=NEUTRAL_DARK, lw=lw(5.2), solid_capstyle="butt", zorder=4)
    t_leg3 = ax_bg.text(
        b1_x + 0.54,
        ry_b - 0.004,
        "Feasible (T < ∞)",
        fontsize=fs(13.5),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    b2_x = margin_x + 3.38
    ax_bg.plot([b2_x, b2_x + 0.42], [ry_b, ry_b], color=INFEASIBLE_GRAY, lw=lw(5.2), solid_capstyle="butt", zorder=4)
    t_leg4 = ax_bg.text(
        b2_x + 0.54,
        ry_b - 0.004,
        "No finite-time crossing",
        fontsize=fs(13.5),
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )

    b3_x = margin_x + 6.94
    ax_bg.scatter(
        [b3_x + 0.15],
        [ry_b],
        s=64.0 * (FS**1.4),
        facecolor=BG_WHITE,
        edgecolor=NEUTRAL_DARK,
        linewidth=lw(2.2),
        zorder=5,
    )
    t_leg5 = ax_bg.text(
        b3_x + 0.42,
        ry_b - 0.004,
        "Excluded critical β",
        fontsize=fs(13.5),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    checked_texts.extend(
        [
            ("Leg feas", t_leg3, margin_x, b2_x - 0.08, bar_y, bar_y + bar_h),
            ("Leg infeas", t_leg4, b2_x, b3_x - 0.08, bar_y, bar_y + bar_h),
            ("Leg excl", t_leg5, b3_x, margin_x + card_w, bar_y, bar_y + bar_h),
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
        print(f"  [{status}] {name:22s}: L={pad_l:+.3f}, R={pad_r:+.3f}, B={pad_b:+.3f}, T={pad_t:+.3f}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
