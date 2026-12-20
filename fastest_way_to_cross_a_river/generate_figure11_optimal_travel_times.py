#!/usr/bin/env python3
"""Generate Figure 11: Minimum Travel Times Across Current Profiles.

Produces the PNG (2400 x 2076 px, 300 dpi) and CSV summarizing
time-optimal longitudinal navigation across the four analytical velocity profiles
(uniform, parabolic, generalized symmetric, and asymmetric) at four dimensionless
mean current strengths (beta = 0.4, 2/3, 0.8, and 1.2), for the article's reference
configuration (L = 80 m, V = 1.5 m/s, T_0 = 53.333... s).

Stacked bars distinguish transverse river crossing (lower solid segment) from
upstream bank travel (upper lighter-shaded segment), alongside the still-water
reference (53.3 s), per-group constant-heading reference lines, and explicit red
cross + infinity markers for impossible crossings.

Reuses the exact typography, font-size hierarchy (fs(12.4)-fs(18.2)), rounded
card design, and velocity-profile color palette of Figures 6-10 (8.0 in canvas,
LOG_W = 10.0, FS = 0.80).
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
from scipy.integrate import IntegrationWarning

# Paths & project solvers / experimental archives
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.flows.asymmetric import AsymmetricBetaLongitudinalFlow
from river_crossing.solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
)

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_optimal_travel_times.png"
OUTPUT_CSV = IMAGES_DIR / "river_crossing_optimal_travel_times.csv"

PHASE1_SWEEP_CSV = BASE_DIR / "outputs" / "results" / "current_strength_sweep.csv"
PHASE1_BENCH_CSV = BASE_DIR / "outputs" / "results" / "parabolic_current_benchmarks.csv"
PHASE3_CRIT_AB_CSV = BASE_DIR / "outputs" / "phase3" / "analytical" / "critical_thresholds_ab.csv"
PHASE3_SWEEP_CSV = BASE_DIR / "outputs" / "phase3" / "analytical" / "current_strength_sweep_asymmetric.csv"

# Physical reference configuration (Sections 2-4)
RIVER_WIDTH = 80.0   # m
BOAT_SPEED = 1.5     # m/s
T_STILL = RIVER_WIDTH / BOAT_SPEED  # 53.333333333333336 s

# Canvas & Figures 6-10 exact scaling parity (8.0 x 6.92 in @ 300 dpi = 2400 x 2076 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 6.92
LOG_W, LOG_H = 10.0, 8.65
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figures 6-10 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 6-10 linewidth to physical canvas."""
    return width * FS


def tint_color(hex_color: str, weight: float = 0.34) -> tuple[float, float, float]:
    """Blend hex_color with white (weight in [0, 1] of original color)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return (1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b)


# Unified Figures 6-10 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"
COLOR_REF = "#64748B"
COLOR_CONST_LINE = "#D97706"  # Distinct solid amber-orange (matches Fig. 10 accent)
COLOR_IMPOSSIBLE = "#C93B2B"

# Persistent velocity-profile colors from Figures 6-8
COLOR_UNIFORM = "#64748B"     # Uniform (a = b = 0)
COLOR_PARABOLIC = "#438DCB"   # Parabolic (a = b = 1)
COLOR_GEN_SYM = "#22978B"     # Generalized symmetric (a = b = 0.4)
COLOR_ASYMMETRIC = "#9060B4"  # Asymmetric (a = 0.5, b = 0.2)

CARD_HALO = [pe.withStroke(linewidth=lw(3.4), foreground=CARD_BG)]
WHITE_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=BG_WHITE)]

BETA_GROUPS = [
    {
        "key": "weak",
        "beta": 0.4,
        "label_top": "Weak current",
        "label_beta": "β = 0.4",
        "expected_const_s": 58.2,
    },
    {
        "key": "ref",
        "beta": 2.0 / 3.0,
        "label_top": "Reference",
        "label_beta": "β = 2/3",
        "expected_const_s": 71.6,
    },
    {
        "key": "stronger",
        "beta": 0.8,
        "label_top": "Stronger current",
        "label_beta": "β = 0.8",
        "expected_const_s": 88.9,
    },
    {
        "key": "strong",
        "beta": 1.2,
        "label_top": "Mean current\n> boat speed",
        "label_beta": "β = 1.2",
        "expected_const_s": math.inf,
    },
]

PROFILES = [
    {
        "key": "uniform",
        "label": "Uniform",
        "a": 0.0,
        "b": 0.0,
        "color": COLOR_UNIFORM,
        "expected_tot": {0.4: 58.2, 2.0 / 3.0: 71.6, 0.8: 88.9, 1.2: math.inf},
        "expected_bank": {0.4: 0.0, 2.0 / 3.0: 0.0, 0.8: 0.0, 1.2: math.inf},
    },
    {
        "key": "parabolic",
        "label": "Parabolic",
        "a": 1.0,
        "b": 1.0,
        "color": COLOR_PARABOLIC,
        "expected_tot": {0.4: 58.2, 2.0 / 3.0: 69.6, 0.8: 78.0, 1.2: 102.6},
        "expected_bank": {0.4: 0.0, 2.0 / 3.0: 0.0, 0.8: 3.0, 1.2: 34.3},
    },
    {
        "key": "gen_sym",
        "label": "Generalized symmetric",
        "a": 0.4,
        "b": 0.4,
        "color": COLOR_GEN_SYM,
        "expected_tot": {0.4: 58.2, 2.0 / 3.0: 70.7, 0.8: 79.4, 1.2: 104.1},
        "expected_bank": {0.4: 0.0, 2.0 / 3.0: 2.5, 0.8: 13.9, 1.2: 43.2},
    },
    {
        "key": "asymmetric",
        "label": "Asymmetric",
        "a": 0.5,
        "b": 0.2,
        "color": COLOR_ASYMMETRIC,
        "expected_tot": {0.4: 58.2, 2.0 / 3.0: 70.6, 0.8: 79.3, 1.2: 103.9},
        "expected_bank": {0.4: 0.0, 2.0 / 3.0: 1.6, 0.8: 13.1, 1.2: 42.5},
    },
]


def compute_and_validate_data() -> pd.DataFrame:
    """Compute all 16 profile-beta optimal travel times and validate all acceptance criteria."""
    rows: list[dict[str, object]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for g in BETA_GROUPS:
            b_val = g["beta"]
            u_mean = b_val * BOAT_SPEED

            for spec in PROFILES:
                flow = AsymmetricBetaLongitudinalFlow(RIVER_WIDTH, u_mean, spec["a"], spec["b"])
                res_opt = solve_optimal_longitudinal(
                    flow,
                    RIVER_WIDTH,
                    BOAT_SPEED,
                    allow_bank_navigation=True,
                    scalar_only=True,
                )
                res_const = solve_constant_heading_longitudinal(
                    flow,
                    RIVER_WIDTH,
                    BOAT_SPEED,
                    n_samples=201,
                )

                t_const = float(res_const.crossing_time) if res_const.success else math.inf
                exp_const = g["expected_const_s"]
                if math.isinf(exp_const):
                    assert math.isinf(t_const), f"Expected inf const heading at beta={b_val}"
                else:
                    assert abs(round(t_const, 1) - exp_const) < 1e-9, (
                        f"Const heading mismatch at beta={b_val}: {t_const:.3f} vs {exp_const}"
                    )

                exp_tot = spec["expected_tot"][b_val]
                exp_bank = spec["expected_bank"][b_val]

                if res_opt.success:
                    t_tot = float(res_opt.crossing_time)
                    bank_tau = float(res_opt.metadata.get("upstream_bank_tau", 0.0))
                    t_bank = bank_tau * T_STILL
                    t_cross = t_tot - t_bank

                    assert math.isfinite(exp_tot), f"Unexpected finite time for {spec['key']} at beta={b_val}"
                    assert abs(round(t_tot, 1) - exp_tot) < 1e-9, (
                        f"Total time mismatch for {spec['key']} at beta={b_val}: {t_tot:.3f} vs {exp_tot}"
                    )
                    assert abs(round(t_bank, 1) - exp_bank) < 1e-9, (
                        f"Bank time mismatch for {spec['key']} at beta={b_val}: {t_bank:.3f} vs {exp_bank}"
                    )
                    assert abs((t_cross + t_bank) - t_tot) < 1e-12
                    assert t_tot >= T_STILL - 1e-9, "Travel time below still-water lower bound"
                    if math.isfinite(t_const):
                        assert t_tot <= t_const + 1e-9, "Optimal time exceeds constant-heading time"
                    if spec["key"] == "uniform":
                        assert t_bank == 0.0, "Uniform profile must have no upstream bank segment"

                    feasible = True
                    bank_assisted = t_bank > 1e-6
                else:
                    assert math.isinf(exp_tot), f"Expected finite time for {spec['key']} at beta={b_val}"
                    t_tot = math.inf
                    t_cross = math.inf
                    t_bank = math.inf
                    feasible = False
                    bank_assisted = False

                rows.append(
                    {
                        "group_key": g["key"],
                        "beta": b_val,
                        "beta_label": g["label_beta"],
                        "profile_key": spec["key"],
                        "profile_label": spec["label"],
                        "a": spec["a"],
                        "b": spec["b"],
                        "feasible": feasible,
                        "bank_assisted": bank_assisted,
                        "T_total_s": t_tot,
                        "T_crossing_s": t_cross,
                        "T_bank_s": t_bank,
                        "T_constant_heading_s": t_const,
                        "T_still_water_s": T_STILL,
                    }
                )

    df = pd.DataFrame(rows)
    print("[VALIDATED] All 16 profile-beta benchmarks match Table 1 and solver decomposition exactly.")
    return df


def cross_check_archives(df: pd.DataFrame) -> None:
    """Cross-check against Phase 1 & Phase 3 experiment archives."""
    if PHASE1_BENCH_CSV.exists():
        df_b = pd.read_csv(PHASE1_BENCH_CSV)
        for b_val in [0.4, 2.0 / 3.0, 0.8, 1.2]:
            sub = df_b[np.isclose(df_b["beta"], b_val, atol=1e-4)]
            if not sub.empty and "T_optimal_s" in sub.columns:
                t_arch = float(sub["T_optimal_s"].iloc[0])
                t_calc = float(
                    df[(df["profile_key"] == "parabolic") & np.isclose(df["beta"], b_val)]["T_total_s"].iloc[0]
                )
                assert abs(t_arch - t_calc) < 1e-3, f"Parabolic archive mismatch at beta={b_val}: {t_arch} vs {t_calc}"
        print("[ARCHIVE OK] Cross-checked parabolic_current_benchmarks.csv (< 1e-3 s)")

    if PHASE3_CRIT_AB_CSV.exists():
        df_c = pd.read_csv(PHASE3_CRIT_AB_CSV)
        for key, a, b in [("parabolic", 1.0, 1.0), ("gen_sym", 0.4, 0.4), ("asymmetric", 0.5, 0.2)]:
            row = df_c[np.isclose(df_c["exponent_a"], a) & np.isclose(df_c["exponent_b"], b)]
            if not row.empty and "beta_bank_onset" in row.columns:
                b_onset = float(row["beta_bank_onset"].iloc[0])
                for _, r in df[df["profile_key"] == key].iterrows():
                    if r["feasible"]:
                        assert bool(r["bank_assisted"]) == (float(r["beta"]) > b_onset), (
                            f"Bank onset mismatch for {key} at beta={r['beta']} (onset={b_onset})"
                        )
        print("[ARCHIVE OK] Verified bank-assisted onset thresholds against critical_thresholds_ab.csv")


def style_scientific_axes(ax: plt.Axes) -> None:
    """Apply clean Figures 6-10 scientific frame and horizontal grid."""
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
    ax.grid(True, axis="y", which="major", color=GRID_COLOR, linewidth=lw(0.95), zorder=0)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)


def create_figure(
    png_path: Path = OUTPUT_PNG,
    csv_path: Path = OUTPUT_CSV,
    dpi: int = 300,
) -> None:
    """Compose and render Figure 11 (grouped & stacked time-optimal travel time bar chart)."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    df = compute_and_validate_data()
    cross_check_archives(df)

    # Export underlying numerical data
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"[SAVED] {csv_path}")

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (exact Figures 6-10 hierarchy: fs(18.2) bold & fs(15.6) italic)
    t_main = ax_bg.text(
        5.0,
        8.39,
        "Minimum Travel Times Across Current Profiles",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub = ax_bg.text(
        5.0,
        8.05,
        "Time-optimal navigation with and without upstream bank travel",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 7.80, LOG_H))
    checked_texts.append(("Main subtitle", t_sub, 0.05, LOG_W - 0.05, 7.80, LOG_H))

    # 2. Main Chart Card & Bottom Legend Card
    margin_x = 0.14
    card_w = LOG_W - 2.0 * margin_x  # 9.72

    leg_y, leg_h = 0.10, 1.48       # 0.10 .. 1.58 (spacious 2-category legend)
    card_y, card_h = 1.70, 6.10     # 1.70 .. 7.80

    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.15),
            zorder=1,
        )
    )

    # 3. Main Plotting Axes inside Card
    ax_x, ax_w = 0.98, 8.72   # ends at 9.70
    ax_y, ax_h = 3.05, 4.48   # top = 7.53 (0.27 clear inside card top)

    ax = fig.add_axes([ax_x / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
    style_scientific_axes(ax)
    ax.set_xlim(0.0, ax_w)
    ax.set_ylim(0.0, 114.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    yl = ax.set_ylabel(
        "Total travel time, T (s)",
        fontsize=fs(13.8),
        fontweight="bold",
        color=NAVY,
        labelpad=8.0 * FS,
    )
    checked_texts.append(("Y label", yl, margin_x + 0.02, ax_x, card_y + 0.10, card_y + card_h))

    # Still-water horizontal dashed line across full plotting area
    ax.axhline(
        T_STILL,
        color=COLOR_REF,
        linewidth=lw(1.45),
        linestyle=(0, (6.0, 3.5)),
        alpha=0.80,
        zorder=2.2,
    )

    # Grouped bar geometry (4 groups x 4 bars)
    bar_w = 0.43
    bar_gap = 0.085
    group_w = 4.0 * bar_w + 3.0 * bar_gap  # 1.975
    group_gap = 0.21
    total_w = 4.0 * group_w + 3.0 * group_gap  # 8.53
    start_x = 0.5 * (ax_w - total_w)  # 0.095

    group_centers: list[float] = []
    for g_idx, g in enumerate(BETA_GROUPS):
        gx0 = start_x + g_idx * (group_w + group_gap)
        g_center = gx0 + 0.5 * group_w
        group_centers.append(g_center)

        # Subtle vertical divider between adjacent groups
        if g_idx > 0:
            sep_x = gx0 - 0.5 * group_gap
            ax.axvline(sep_x, color=CARD_BORDER, linewidth=lw(1.0), linestyle="-", alpha=0.80, zorder=1.3)

        g_df = df[df["group_key"] == g["key"]]
        t_const = float(g_df["T_constant_heading_s"].iloc[0])

        # Constant-heading reference line across the 4 bars when beta < 1 (solid amber with crisp end-caps)
        if math.isfinite(t_const):
            x_l, x_r = gx0 - 0.05, gx0 + group_w + 0.05
            ax.plot(
                [x_l, x_r],
                [t_const, t_const],
                color=COLOR_CONST_LINE,
                linewidth=lw(2.35),
                linestyle="-",
                solid_capstyle="butt",
                zorder=4.8,
            )
            ax.plot(
                [x_l, x_l],
                [t_const - 1.6, t_const + 1.6],
                color=COLOR_CONST_LINE,
                linewidth=lw(1.85),
                zorder=4.8,
            )
            ax.plot(
                [x_r, x_r],
                [t_const - 1.6, t_const + 1.6],
                color=COLOR_CONST_LINE,
                linewidth=lw(1.85),
                zorder=4.8,
            )

        for p_idx, spec in enumerate(PROFILES):
            row = g_df[g_df["profile_key"] == spec["key"]].iloc[0]
            bx = gx0 + p_idx * (bar_w + bar_gap)
            bc = bx + 0.5 * bar_w
            col = spec["color"]

            if bool(row["feasible"]):
                t_tot = float(row["T_total_s"])
                t_cross = float(row["T_crossing_s"])
                t_bank = float(row["T_bank_s"])
                bank_assisted = bool(row["bank_assisted"])

                # Lower segment: river crossing (solid profile color)
                ax.add_patch(
                    patches.Rectangle(
                        (bx, 0.0),
                        bar_w,
                        t_cross,
                        facecolor=col,
                        edgecolor=col,
                        linewidth=lw(1.05),
                        zorder=3.5,
                    )
                )

                # Upper segment: upstream bank travel (lighter tint of profile color)
                if bank_assisted:
                    ax.add_patch(
                        patches.Rectangle(
                            (bx, t_cross),
                            bar_w,
                            t_bank,
                            facecolor=tint_color(col, 0.34),
                            edgecolor=col,
                            linewidth=lw(1.10),
                            zorder=3.6,
                        )
                    )
                    # Crisp horizontal separator between stacked components
                    ax.plot(
                        [bx + 0.01, bx + bar_w - 0.01],
                        [t_cross, t_cross],
                        color=BG_WHITE,
                        linewidth=lw(1.25),
                        zorder=3.8,
                    )

                # Primary numerical label above bar (1 decimal place, bold, profile color)
                lbl_offset = 2.8 if (g["key"] == "ref" and spec["key"] != "uniform") else 2.2
                t_val = ax.text(
                    bc,
                    t_tot + lbl_offset,
                    f"{t_tot:.1f}",
                    fontsize=fs(11.0),
                    fontweight="bold",
                    color=NAVY if spec["key"] == "uniform" else col,
                    ha="center",
                    va="bottom",
                    path_effects=CARD_HALO,
                    zorder=5.2,
                )
                checked_texts.append(
                    (
                        f"Bar {g['key']}-{spec['key']}",
                        t_val,
                        ax_x + gx0 - 0.10,
                        ax_x + gx0 + group_w + 0.10,
                        ax_y,
                        ax_y + ax_h,
                    )
                )

                # Component labels inside the bars for beta = 1.2 (legible segments)
                if g["key"] == "strong" and bank_assisted:
                    t_in_c = ax.text(
                        bc,
                        0.5 * t_cross,
                        f"{t_cross:.1f}",
                        fontsize=fs(11.2),
                        fontweight="bold",
                        color=BG_WHITE,
                        ha="center",
                        va="center",
                        zorder=5.0,
                    )
                    t_in_b = ax.text(
                        bc,
                        t_cross + 0.5 * t_bank,
                        f"{t_bank:.1f}",
                        fontsize=fs(11.2),
                        fontweight="bold",
                        color=NAVY,
                        ha="center",
                        va="center",
                        zorder=5.0,
                    )
                    checked_texts.append((f"InCross {spec['key']}", t_in_c, ax_x + bx, ax_x + bx + bar_w, ax_y, ax_y + ax_h))
                    checked_texts.append((f"InBank {spec['key']}", t_in_b, ax_x + bx, ax_x + bx + bar_w, ax_y, ax_y + ax_h))
            else:
                # Impossible crossing marker (red cross + infinity, matching Figure 8)
                ax.scatter(
                    [bc],
                    [7.5],
                    marker="x",
                    s=58.0 * (FS**1.4),
                    color=COLOR_IMPOSSIBLE,
                    linewidths=lw(2.3),
                    zorder=5.2,
                )
                t_imp = ax.text(
                    bc,
                    14.5,
                    "∞",
                    fontsize=fs(16.0),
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
                        ax_x + bx - 0.04,
                        ax_x + bx + bar_w + 0.04,
                        ax_y,
                        ax_y + ax_h,
                    )
                )

        # Group labels beneath the horizontal axis (generous spacing & larger constant-heading text)
        grp_cx = ax_x + g_center
        g_xmin = ax_x + gx0 - 0.14
        g_xmax = ax_x + gx0 + group_w + 0.14

        t_g1 = ax_bg.text(
            grp_cx,
            ax_y - 0.30,
            g["label_top"],
            fontsize=fs(13.0),
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            linespacing=1.08,
            zorder=5,
        )
        t_g2 = ax_bg.text(
            grp_cx,
            ax_y - 0.67,
            g["label_beta"],
            fontsize=fs(12.8),
            fontweight="bold",
            color=SLATE,
            ha="center",
            va="center",
            zorder=5,
        )
        ref_val = f"{t_const:.1f} s" if math.isfinite(t_const) else "∞"
        t_g3 = ax_bg.text(
            grp_cx,
            ax_y - 1.07,
            f"Constant heading:\n{ref_val}",
            fontsize=fs(12.4),
            fontweight="normal",
            color="#B45309" if math.isfinite(t_const) else MUTED_SLATE,
            ha="center",
            va="center",
            linespacing=1.15,
            zorder=5,
        )
        checked_texts.append((f"Grp1 {g['key']}", t_g1, g_xmin, g_xmax, card_y + 0.04, ax_y))
        checked_texts.append((f"Grp2 {g['key']}", t_g2, g_xmin, g_xmax, card_y + 0.04, ax_y))
        checked_texts.append((f"Grp3 {g['key']}", t_g3, g_xmin, g_xmax, card_y + 0.04, ax_y))

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["", "", "", ""])

    # 4. Shared Bottom Legend Card (two organized categories: Velocity profiles | Components & references)
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, leg_y),
            card_w,
            leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=2,
        )
    )

    div_x = margin_x + 4.54  # 4.68
    ax_bg.plot(
        [div_x, div_x],
        [leg_y + 0.14, leg_y + leg_h - 0.14],
        color=GRID_COLOR,
        linewidth=lw(1.15),
        zorder=3,
    )

    hdr_y = leg_y + leg_h - 0.21
    r1_y = leg_y + 0.90
    r2_y = leg_y + 0.56
    r3_y = leg_y + 0.22

    # Category 1: Velocity profiles (2x2 grid vertically centered in left block)
    t_lh1 = ax_bg.text(
        margin_x + 0.18,
        hdr_y,
        "Velocity profiles",
        fontsize=fs(12.6),
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        zorder=4,
    )
    checked_texts.append(("Leg hdr1", t_lh1, margin_x, div_x, leg_y, leg_y + leg_h))

    prof_positions = [
        (PROFILES[0], margin_x + 0.18, leg_y + 0.78),
        (PROFILES[2], margin_x + 0.18, leg_y + 0.34),
        (PROFILES[1], margin_x + 2.86, leg_y + 0.78),
        (PROFILES[3], margin_x + 2.86, leg_y + 0.34),
    ]
    sw_w, sw_h = 0.22, 0.16
    for spec, px_s, py_s in prof_positions:
        ax_bg.add_patch(
            patches.Rectangle(
                (px_s, py_s - 0.5 * sw_h),
                sw_w,
                sw_h,
                facecolor=spec["color"],
                edgecolor=spec["color"],
                linewidth=lw(0.95),
                zorder=4,
            )
        )
        t_pl = ax_bg.text(
            px_s + sw_w + 0.09,
            py_s,
            spec["label"],
            fontsize=fs(12.2),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"Leg prof {spec['key']}", t_pl, margin_x, div_x - 0.05, leg_y, leg_y + leg_h))

    # Category 2: Travel time components and references (clean 2-column x 3-row layout)
    c2_x = div_x + 0.20   # 4.88
    c2_col2 = div_x + 2.54  # 7.22
    t_lh2 = ax_bg.text(
        c2_x,
        hdr_y,
        "Travel time components and reference values",
        fontsize=fs(12.6),
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        zorder=4,
    )
    checked_texts.append(("Leg hdr2", t_lh2, div_x, margin_x + card_w, leg_y, leg_y + leg_h))

    # Row 1: River crossing (solid) | Upstream bank travel (lighter tint)
    ax_bg.add_patch(
        patches.Rectangle(
            (c2_x, r1_y - 0.5 * sw_h),
            sw_w,
            sw_h,
            facecolor=SLATE,
            edgecolor=SLATE,
            linewidth=lw(0.95),
            zorder=4,
        )
    )
    t_rc = ax_bg.text(
        c2_x + sw_w + 0.09,
        r1_y,
        "River crossing",
        fontsize=fs(12.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    ax_bg.add_patch(
        patches.Rectangle(
            (c2_col2, r1_y - 0.5 * sw_h),
            sw_w,
            sw_h,
            facecolor=tint_color(SLATE, 0.34),
            edgecolor=SLATE,
            linewidth=lw(1.05),
            zorder=4,
        )
    )
    t_ub = ax_bg.text(
        c2_col2 + sw_w + 0.09,
        r1_y,
        "Upstream bank travel",
        fontsize=fs(12.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    # Row 2: Constant-heading reference (solid amber with end-caps) | Still water (53.3 s) (long-dashed gray)
    ax_bg.plot(
        [c2_x, c2_x + 0.30],
        [r2_y, r2_y],
        color=COLOR_CONST_LINE,
        linewidth=lw(2.35),
        linestyle="-",
        solid_capstyle="butt",
        zorder=4,
    )
    ax_bg.plot(
        [c2_x, c2_x],
        [r2_y - 0.055, r2_y + 0.055],
        color=COLOR_CONST_LINE,
        linewidth=lw(1.85),
        zorder=4,
    )
    ax_bg.plot(
        [c2_x + 0.30, c2_x + 0.30],
        [r2_y - 0.055, r2_y + 0.055],
        color=COLOR_CONST_LINE,
        linewidth=lw(1.85),
        zorder=4,
    )
    t_ch = ax_bg.text(
        c2_x + 0.38,
        r2_y,
        "Constant heading",
        fontsize=fs(12.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    ax_bg.plot(
        [c2_col2, c2_col2 + 0.30],
        [r2_y, r2_y],
        color=COLOR_REF,
        linewidth=lw(1.6),
        linestyle=(0, (6.0, 3.5)),
        zorder=4,
    )
    t_sw = ax_bg.text(
        c2_col2 + 0.38,
        r2_y,
        "Still water (53.3 s)",
        fontsize=fs(12.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    # Row 3: Impossible crossing (red cross + infinity)
    ax_bg.scatter(
        [c2_x + 0.06],
        [r3_y],
        marker="x",
        s=36.0 * (FS**1.4),
        color=COLOR_IMPOSSIBLE,
        linewidths=lw(1.9),
        zorder=4.5,
    )
    ax_bg.text(
        c2_x + 0.23,
        r3_y - 0.005,
        "∞",
        fontsize=fs(13.8),
        fontweight="bold",
        color=COLOR_IMPOSSIBLE,
        ha="center",
        va="center",
        zorder=4.5,
    )
    t_im = ax_bg.text(
        c2_x + 0.38,
        r3_y,
        "Impossible crossing",
        fontsize=fs(12.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    for lbl_name, txt_obj in [
        ("Leg rc", t_rc),
        ("Leg ub", t_ub),
        ("Leg im", t_im),
        ("Leg ch", t_ch),
        ("Leg sw", t_sw),
    ]:
        checked_texts.append((lbl_name, txt_obj, div_x, margin_x + card_w - 0.06, leg_y, leg_y + leg_h))

    # 5. Automated Bounding-Box & Overlap Audit
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax_bg.transData.inverted()

    overlaps = 0
    out_of_bounds = 0
    boxes: list[tuple[str, float, float, float, float]] = []
    for name, txt_obj, xmin, xmax, ymin, ymax in checked_texts:
        bb = txt_obj.get_window_extent(renderer=renderer)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        boxes.append((name, x0, y0, x1, y1))
        if x0 < xmin - 0.02 or x1 > xmax + 0.02 or y0 < ymin - 0.02 or y1 > ymax + 0.02:
            print(f"[BOUNDS WARN] {name}: ({x0:.2f},{y0:.2f})-({x1:.2f},{y1:.2f}) vs [{xmin:.2f},{xmax:.2f}]x[{ymin:.2f},{ymax:.2f}]")
            out_of_bounds += 1

    for i in range(len(boxes)):
        n1, a0, b0, a1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, c0, d0, c1, d1 = boxes[j]
            if a0 < c1 - 0.01 and a1 > c0 + 0.01 and b0 < d1 - 0.01 and b1 > d0 + 0.01:
                print(f"[OVERLAP WARN] {n1} overlaps {n2}")
                overlaps += 1

    print(f"[AUDIT] Checked {len(boxes)} text elements: {overlaps} overlaps, {out_of_bounds} out-of-bounds.")

    # 6. Export PNG
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({int(FIG_W * dpi)}x{int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
