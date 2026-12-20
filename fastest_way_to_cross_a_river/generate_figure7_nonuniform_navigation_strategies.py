#!/usr/bin/env python3
"""Generate Figure 7: Comparing Navigation Strategies in Nonuniform Currents.

Produces the PNG (2400 x 2454 px, 300 dpi)
comparing straight-trajectory navigation (variable heading) against constant-heading
navigation (curved trajectory, T = 71.6 s) in the reference configuration
(L = 80 m, V = 1.5 m/s, U = 1.0 m/s, beta = 2/3) across the three nonuniform velocity
profiles introduced in Figure 6:
  A — Parabolic             (a = b = 1)
  B — Generalized symmetric (a = b = 0.4)
  C — Asymmetric            (a = 0.5, b = 0.2)

Reuses the validated Phase 1/3 longitudinal flow and navigation solvers in
src/river_crossing/ and cross-checks against the exact regularized incomplete beta
solution Eq. (19) prior to rendering. Preserves an exact 1:1 spatial aspect ratio
(1 m horizontal == 1 m vertical) and the exact typography and font-size hierarchy of
Figures 3–6 (8.0 x 8.18 in canvas, LOG_W = 10.0, FS = 0.80).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
import numpy as np
from scipy.special import betainc

# Paths
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.flows.asymmetric import AsymmetricBetaLongitudinalFlow
from river_crossing.flows.longitudinal import (
    GeneralizedLongitudinalFlow,
    ParabolicLongitudinalFlow,
)
from river_crossing.solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_straight_trajectory,
)

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_nonuniform_navigation_strategies.png"

# Physical reference parameters (exact match to Section 2–3 and Table 1)
RIVER_WIDTH = 80.0   # m
BOAT_SPEED = 1.5     # m/s
MEAN_CURRENT = 1.0   # m/s
BETA = MEAN_CURRENT / BOAT_SPEED  # 2/3
THETA_CONST_RAD = math.acos(-BETA)
THETA_CONST_DEG = math.degrees(THETA_CONST_RAD)  # 131.810315... deg
T_STILL = RIVER_WIDTH / BOAT_SPEED               # 53.333333... s
T_CONST_EXACT = T_STILL / math.sqrt(1.0 - BETA**2)  # 71.55417528... s

# Canvas & Figure 6 exact scaling parity (8.0 x 8.18 in @ 300 dpi = 2400 x 2454 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 8.18
LOG_W, LOG_H = 10.0, 10.225
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figures 3–6 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 3–6 linewidth to physical canvas."""
    return width * FS


# Unified Figures 3–6 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#DCE8F2"
SPINE_COLOR = "#343A40"
COLOR_WATER = "#E8F2F8"

# Profile header accents (exact match to Figure 6 curve colors)
ACCENT_PARABOLIC = "#438DCB"
TINT_PARABOLIC = "#EDF5FC"
BORDER_PARABOLIC = "#A8CEEE"

ACCENT_GEN_SYM = "#22978B"
TINT_GEN_SYM = "#EDF7F6"
BORDER_GEN_SYM = "#A3D9D3"

ACCENT_ASYM = "#9060B4"
TINT_ASYM = "#F5EFFA"
BORDER_ASYM = "#D3BCE8"

# Strategy & physical feature colors
COLOR_STRAIGHT = "#64748B"       # Dashed straight trajectory
COLOR_CONST_HDG = "#22978B"      # Solid constant-heading trajectory
COLOR_HEADING_VAR = "#C93B2B"    # Variable boat heading vector (straight trajectory) & asymptotic limit
COLOR_HEADING_CONST = "#0B6B63"  # Constant boat heading vector (curved trajectory, dark teal)
COLOR_CURRENT = "#438DCB"        # Background local current arrows

DASH_STRAIGHT = (0, (5.2, 2.6))

WATER_HALO = [pe.withStroke(linewidth=lw(3.2), foreground=COLOR_WATER)]
CARD_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=CARD_BG)]


def compute_and_validate_profiles() -> list[dict]:
    """Run existing navigation solvers and assert all Section 9 numerical validation checks."""
    configs = [
        {
            "letter": "A",
            "title": "Parabolic",
            "subtitle": "a = b = 1",
            "a": 1.0,
            "b": 1.0,
            "flow": ParabolicLongitudinalFlow(RIVER_WIDTH, MEAN_CURRENT),
            "accent": ACCENT_PARABOLIC,
            "tint": TINT_PARABOLIC,
            "border": BORDER_PARABOLIC,
            "expected_t_straight": math.inf,
            "straight_boats_y": [8.5, 22.0],
            "const_boats_y": [14.5, 46.5, 69.5],
        },
        {
            "letter": "B",
            "title": "Generalized symmetric",
            "subtitle": "a = b = 0.4",
            "a": 0.4,
            "b": 0.4,
            "flow": GeneralizedLongitudinalFlow(RIVER_WIDTH, MEAN_CURRENT, 0.4),
            "accent": ACCENT_GEN_SYM,
            "tint": TINT_GEN_SYM,
            "border": BORDER_GEN_SYM,
            "expected_t_straight": 76.33154247,
            "straight_boats_y": [7.5, 29.5, 62.5],
            "const_boats_y": [18.0, 50.5, 72.5],
        },
        {
            "letter": "C",
            "title": "Asymmetric",
            "subtitle": "a = 0.5, b = 0.2",
            "a": 0.5,
            "b": 0.2,
            "flow": AsymmetricBetaLongitudinalFlow(RIVER_WIDTH, MEAN_CURRENT, 0.5, 0.2),
            "accent": ACCENT_ASYM,
            "tint": TINT_ASYM,
            "border": BORDER_ASYM,
            "expected_t_straight": 77.60285765,
            "straight_boats_y": [10.0, 29.0, 48.0],
            "const_boats_y": [18.5, 38.5, 58.5],
        },
    ]

    results = []
    for cfg in configs:
        flow = cfg["flow"]
        a, b = cfg["a"], cfg["b"]

        # 1. Mean current velocity check
        u_mean = float(flow.mean_velocity())
        assert abs(u_mean - 1.0) < 1e-9, f"Mean current mismatch for {cfg['title']}: {u_mean}"

        # 2. Solve straight and constant-heading strategies via project solvers
        res_s = solve_straight_trajectory(flow, RIVER_WIDTH, BOAT_SPEED, n_samples=2001)
        res_c = solve_constant_heading_longitudinal(flow, RIVER_WIDTH, BOAT_SPEED, n_samples=2001)

        # 3. Validate constant heading angle, crossing time, and endpoint error
        hdg_deg = np.degrees(res_c.heading)
        assert np.max(np.abs(hdg_deg - THETA_CONST_DEG)) < 1e-6, f"Heading mismatch: {hdg_deg[0]}"
        assert abs(res_c.crossing_time - 71.55417528) < 1e-7, f"T_const mismatch: {res_c.crossing_time}"
        assert res_c.endpoint_error < 1e-6, f"Endpoint error too large: {res_c.endpoint_error}"

        # 4. Validate straight crossing time
        if math.isinf(cfg["expected_t_straight"]):
            assert not res_s.success and math.isinf(res_s.crossing_time), "Parabolic straight should be inf"
        else:
            assert abs(res_s.crossing_time - cfg["expected_t_straight"]) < 1e-6, (
                f"T_straight mismatch for {cfg['title']}: {res_s.crossing_time}"
            )

        # 5. Validate numerical constant-heading trajectory against exact incomplete beta Eq. (19)
        y_norm = np.clip(res_c.y / RIVER_WIDTH, 0.0, 1.0)
        x_exact = RIVER_WIDTH * (BETA / math.sqrt(1.0 - BETA**2)) * (
            betainc(a + 1.0, b + 1.0, y_norm) - y_norm
        )
        max_pos_err = float(np.max(np.abs(res_c.x - x_exact)))
        assert max_pos_err < 1e-6, f"Trajectory discrepancy too large for {cfg['title']}: {max_pos_err}"

        x_mid = float(np.interp(40.0, res_c.y, res_c.x))
        print(
            f"[VALIDATED] Panel {cfg['letter']} ({cfg['title']:21s}): "
            f"U={u_mean:.4f} m/s, T_straight={res_s.crossing_time:.4f} s, "
            f"T_const={res_c.crossing_time:.8f} s, theta={hdg_deg[0]:.4f} deg, "
            f"x in [{res_c.x.min():+.2f}, {res_c.x.max():+.2f}] m, x(40)={x_mid:+.2f} m, "
            f"max|x_num - x_exact|={max_pos_err:.2e} m"
        )

        cfg_out = dict(cfg)
        cfg_out["res_straight"] = res_s
        cfg_out["res_const"] = res_c
        results.append(cfg_out)

    return results


def draw_mini_boat_and_heading(
    ax: plt.Axes,
    x: float,
    y: float,
    theta_deg: float,
    arrow_color: str,
    bow_arrow_len: float = 4.0,
    hull_len: float = 4.35,
    hull_w: float = 1.88,
    zorder: float = 7.0,
) -> None:
    """Draw a compact oriented boat hull centered at (x, y) with a strategy-colored heading arrow from its bow."""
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
            linewidth=lw(0.80),
            zorder=zorder,
        )
    )
    bow_offset = 0.50 * hull_len
    tip_offset = bow_offset + bow_arrow_len
    arrow = patches.FancyArrowPatch(
        (x + bow_offset * c, y + bow_offset * s),
        (x + tip_offset * c, y + tip_offset * s),
        arrowstyle="-|>,head_length=0.44,head_width=0.28",
        mutation_scale=10.4 * FS,
        linewidth=lw(2.15),
        color=arrow_color,
        path_effects=[pe.withStroke(linewidth=lw(3.4), foreground=COLOR_WATER)],
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder + 0.3,
    )
    ax.add_patch(arrow)


def style_river_axes(ax: plt.Axes, show_ylabel: bool) -> None:
    """Style equal-aspect river coordinate plot [-20, 20] x [0, 80] m."""
    ax.set_facecolor(COLOR_WATER)
    ax.spines["top"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["top"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["top"].set_linewidth(lw(1.85))
    ax.spines["bottom"].set_linewidth(lw(1.85))

    ax.spines["left"].set_color("#94A3B8")
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(lw(1.05))

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fs(12.2),
        colors=SLATE,
        width=lw(1.10),
        length=4.0 * FS,
        pad=3.8 * FS,
    )
    if not show_ylabel:
        ax.tick_params(axis="y", labelleft=True)
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.85), linestyle="-", zorder=0.5)
    ax.set_axisbelow(True)


def create_figure(
    png_path: Path = OUTPUT_PNG,
    dpi: int = 300,
) -> None:
    """Compose and render 1x3 Figure 7 to PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    panels_data = compute_and_validate_profiles()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list = []

    # 1. Global Header (exact Figure 6 title & subtitle hierarchy)
    t_main = ax_bg.text(
        5.0,
        9.98,
        "Comparing Navigation Strategies in Nonuniform Currents",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_glob_sub = ax_bg.text(
        5.0,
        9.64,
        "Straight trajectories versus constant heading · L = 80 m · V = 1.5 m/s · β = 2/3",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 9.41, LOG_H))
    checked_texts.append(("Main subtitle", t_glob_sub, 0.05, LOG_W - 0.05, 9.41, LOG_H))

    # 2. Three Side-by-Side Panel Cards with Exact 1:1 Equal Spatial Aspect Ratio
    # Plot domain is [-20, 20] m (40 m wide) x [0, 80] m (80 m tall) -> exact 1:2.000 width:height!
    margin_x = 0.11
    gap_x = 0.12
    card_w_a = 3.24
    card_w_bc = (LOG_W - 2.0 * margin_x - 2.0 * gap_x - card_w_a) / 2.0  # 3.15

    bar_y = 0.08
    bar_h = 1.62  # top = 1.70

    card_y = 1.84
    card_h = 7.55  # top = 9.39
    hbar_h = 0.76
    badge_r = 0.138

    # Exact 1:2.000 physical dimensions for 40 m x 80 m -> 1 m horizontal == 1 m vertical!
    ax_w = 2.34
    ax_h = 4.68
    ax_y = card_y + 1.79  # leaves 1.02 summary pill + generous 0.65 x-axis zone below, 0.30 above for B label

    x_positions = [
        (margin_x, card_w_a, 0.68, True),
        (margin_x + card_w_a + gap_x, card_w_bc, 0.505, False),
        (margin_x + card_w_a + gap_x + card_w_bc + gap_x, card_w_bc, 0.505, False),
    ]

    # Common current-arrow visual scale across all 3 panels: 1.0 m/s -> 6.2 m length
    y_curr_samples = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0])
    x_curr_base = 8.4
    curr_scale = 6.2  # max u_x = 1.5 m/s -> 8.4 + 9.3 = 17.7 m < 20 m

    for spec, (px, pw, ax_x_off, show_ylabel) in zip(panels_data, x_positions):
        flow = spec["flow"]
        res_s = spec["res_straight"]
        res_c = spec["res_const"]

        # Card body
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, card_y),
                pw,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=lw(1.15),
                zorder=1,
            )
        )
        # Tinted header strip matching profile color from Figure 6
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, card_y + card_h - hbar_h),
                pw,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=spec["tint"],
                edgecolor=spec["border"],
                linewidth=lw(1.05),
                zorder=2,
            )
        )

        y_top = card_y + card_h
        badge_cx = px + 0.22
        title_y = y_top - 0.225
        sub_y = y_top - 0.540

        ax_bg.add_patch(
            patches.Circle(
                (badge_cx, title_y),
                radius=badge_r,
                facecolor=spec["accent"],
                edgecolor="none",
                zorder=3,
            )
        )
        ax_bg.text(
            badge_cx,
            title_y - 0.006,
            spec["letter"],
            fontsize=fs(12.8),
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        t_title = ax_bg.text(
            badge_cx + badge_r + 0.08,
            title_y,
            spec["title"],
            fontsize=fs(14.0),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        t_sub = ax_bg.text(
            px + 0.11,
            sub_y,
            spec["subtitle"],
            fontsize=fs(14.6),
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"{spec['letter']} title", t_title, px, px + pw, y_top - hbar_h, y_top))
        checked_texts.append((f"{spec['letter']} subtitle", t_sub, px, px + pw, y_top - hbar_h, y_top))

        # Equal-aspect river axes
        ax = fig.add_axes(
            [(px + ax_x_off) / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H],
            zorder=3,
        )
        style_river_axes(ax, show_ylabel=show_ylabel)
        ax.set_xlim(-20.0, 20.0)
        ax.set_ylim(0.0, 80.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xticklabels(["−20", "−10", "0", "10", "20"])
        ax.set_yticks([0, 20, 40, 60, 80])

        # Verify equal aspect ratio numerically
        fig.canvas.draw()
        bb_ax = ax.get_window_extent()
        px_per_m_x = bb_ax.width / 40.0
        px_per_m_y = bb_ax.height / 80.0
        assert abs(px_per_m_x - px_per_m_y) / px_per_m_x < 1e-3, (
            f"Aspect ratio distortion in Panel {spec['letter']}: {px_per_m_x} vs {px_per_m_y}"
        )

        if show_ylabel:
            yl = ax.set_ylabel(
                r"Transverse coordinate, $\mathbfit{y}$ (m)",
                fontsize=fs(13.2),
                fontweight="bold",
                color=NAVY,
                labelpad=4.8 * FS,
            )
            checked_texts.append(("A ylabel", yl, px, px + ax_x_off, card_y + 1.0, y_top - hbar_h - 0.02))

            # Discreet 2-line bank labels once on Panel A (consistent with Figures 3, 4 & 6)
            ax.text(
                -18.8,
                78.0,
                "Left\nbank",
                fontsize=fs(13.4),
                style="italic",
                color=MUTED_SLATE,
                ha="left",
                va="top",
                linespacing=1.06,
                path_effects=WATER_HALO,
                zorder=5,
            )
            ax.text(
                -18.8,
                2.0,
                "Right\nbank",
                fontsize=fs(13.4),
                style="italic",
                color=MUTED_SLATE,
                ha="left",
                va="bottom",
                linespacing=1.06,
                path_effects=WATER_HALO,
                zorder=5,
            )

        xlabel_axes_x = (0.5 * pw - ax_x_off) / ax_w
        xl = ax.set_xlabel(
            r"Longitudinal coordinate, $\mathbfit{x}$ (m)",
            fontsize=fs(12.2),
            fontweight="bold",
            color=NAVY,
            labelpad=5.5 * FS,
            x=xlabel_axes_x,
        )
        checked_texts.append((f"{spec['letter']} xlabel", xl, px, px + pw, card_y + 1.14, ax_y))

        # Background local current velocity arrows proportional to u_x(y)
        ax.plot([x_curr_base, x_curr_base], [4.0, 76.0], color=COLOR_CURRENT, lw=lw(0.75), ls=":", alpha=0.42, zorder=1.5)
        u_samples = np.asarray(flow.velocity(y_curr_samples), dtype=float)
        for yy, uu in zip(y_curr_samples, u_samples):
            dx_arr = curr_scale * uu
            arr_patch = patches.FancyArrowPatch(
                (x_curr_base, yy),
                (x_curr_base + dx_arr, yy),
                arrowstyle="-|>,head_length=0.38,head_width=0.24",
                mutation_scale=8.8 * FS,
                linewidth=lw(1.45),
                color=COLOR_CURRENT,
                alpha=0.58,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=2.0,
            )
            ax.add_patch(arr_patch)

        # Straight trajectory & boat headings
        if spec["letter"] == "A":
            # Feasible lower branch approaching (0, 40 m) asymptotically
            ax.plot(
                [0.0, 0.0],
                [0.0, 38.6],
                color=COLOR_STRAIGHT,
                linewidth=lw(2.5),
                linestyle=DASH_STRAIGHT,
                zorder=3.5,
            )
            # Faint dotted geometrical continuation above y = 40 m (not a feasible trajectory)
            ax.plot(
                [0.0, 0.0],
                [41.4, 80.0],
                color="#94A3B8",
                linewidth=lw(1.3),
                linestyle=":",
                zorder=2.8,
            )
            # Open red circle marking asymptotic limit at (0, 40 m)
            ax.scatter(
                [0.0],
                [40.0],
                s=(7.2 * FS) ** 2,
                facecolor=COLOR_WATER,
                edgecolor=COLOR_HEADING_VAR,
                linewidth=lw(2.2),
                zorder=9.0,
            )
            # Clean annotation in completely empty upper-left quadrant of Panel A (left of x = 0)
            ax.annotate(
                "Asymptotic\nlimit\n(w = 1)",
                xy=(-0.8, 40.8),
                xytext=(-18.8, 59.0),
                fontsize=fs(12.6),
                fontweight="bold",
                color=COLOR_HEADING_VAR,
                ha="left",
                va="center",
                linespacing=1.10,
                path_effects=WATER_HALO,
                arrowprops=dict(
                    arrowstyle="-",
                    color=COLOR_HEADING_VAR,
                    lw=lw(1.20),
                    shrinkA=2.0,
                    shrinkB=1.5,
                ),
                zorder=9.2,
            )
        else:
            ax.plot(
                [0.0, 0.0],
                [0.0, 80.0],
                color=COLOR_STRAIGHT,
                linewidth=lw(2.5),
                linestyle=DASH_STRAIGHT,
                zorder=3.5,
            )

        # Oriented boats + variable red heading arrows along straight trajectory (Eq. 14)
        for yb in spec["straight_boats_y"]:
            w_loc = float(flow.velocity(yb)) / BOAT_SPEED
            theta_s_deg = math.degrees(math.acos(-w_loc))
            draw_mini_boat_and_heading(ax, 0.0, yb, theta_s_deg, COLOR_HEADING_VAR, zorder=6.2)

        # Constant-heading trajectory (solid teal) + staggered dark-teal constant-heading boats
        ax.plot(
            res_c.x,
            res_c.y,
            color=COLOR_CONST_HDG,
            linewidth=lw(2.8),
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4.5,
        )
        for yb in spec["const_boats_y"]:
            xb = float(np.interp(yb, res_c.y, res_c.x))
            draw_mini_boat_and_heading(ax, xb, yb, THETA_CONST_DEG, COLOR_HEADING_CONST, zorder=7.2)

        # Departure A (0, 0) and Destination B (0, 80) markers
        ax.scatter(
            [0.0, 0.0],
            [0.0, 80.0],
            s=(5.8 * FS) ** 2,
            facecolor=SPINE_COLOR,
            edgecolor="#FFFFFF",
            linewidth=lw(1.0),
            clip_on=False,
            zorder=9.5,
        )
        ax.text(
            2.1,
            1.4,
            "A",
            fontsize=fs(13.0),
            fontweight="bold",
            color=SPINE_COLOR,
            ha="left",
            va="bottom",
            path_effects=WATER_HALO,
            zorder=9.6,
        )
        ax.text(
            0.0,
            81.8,
            "B",
            fontsize=fs(13.0),
            fontweight="bold",
            color=SPINE_COLOR,
            ha="center",
            va="bottom",
            clip_on=False,
            zorder=9.6,
        )

        # Quantitative summary box beneath plot inside each card (Figures 3–4 visual language)
        box_pad_x = 0.08
        box_x = px + box_pad_x
        box_w = pw - 2.0 * box_pad_x
        box_y = card_y + 0.12
        box_h = 1.04
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (box_x, box_y),
                box_w,
                box_h,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor=spec["tint"],
                edgecolor=spec["border"],
                linewidth=lw(1.0),
                zorder=2,
            )
        )
        cx = px + 0.5 * pw
        if spec["letter"] == "A":
            s_line2 = "Constant heading:  71.6 s"
            s_line3 = "Straight crossing impossible"
            c_line1 = COLOR_HEADING_VAR

            # Measure prefix + enlarged infinity glyph so the pair is centered at cx
            fig.canvas.draw()
            renderer_tmp = fig.canvas.get_renderer()
            inv_tmp = ax_bg.transData.inverted()
            t_pref_tmp = ax_bg.text(0, 0, "Straight trajectory:  ", fontsize=fs(12.8), fontweight="bold")
            t_inf_tmp = ax_bg.text(0, 0, "∞", fontsize=fs(18.6), fontweight="bold")
            fig.canvas.draw()
            w_pref = t_pref_tmp.get_window_extent(renderer=renderer_tmp).transformed(inv_tmp).width
            w_inf = t_inf_tmp.get_window_extent(renderer=renderer_tmp).transformed(inv_tmp).width
            t_pref_tmp.remove()
            t_inf_tmp.remove()

            x_start_a = cx - 0.5 * (w_pref + w_inf)
            t_s1 = ax_bg.text(
                x_start_a,
                box_y + 0.82,
                "Straight trajectory:  ",
                fontsize=fs(12.8),
                fontweight="bold",
                color=c_line1,
                ha="left",
                va="center",
                zorder=4,
            )
            t_s1_inf = ax_bg.text(
                x_start_a + w_pref,
                box_y + 0.815,
                "∞",
                fontsize=fs(18.6),
                fontweight="bold",
                color=c_line1,
                ha="left",
                va="center",
                zorder=4,
            )
            checked_texts.append(("A sum1 inf", t_s1_inf, box_x, box_x + box_w, box_y, box_y + box_h))
        else:
            t_str = res_s.crossing_time
            red_pct = 100.0 * (t_str - res_c.crossing_time) / t_str
            s_line1 = f"Straight trajectory:  {t_str:.1f} s"
            s_line2 = "Constant heading:  71.6 s"
            s_line3 = f"{red_pct:.1f}% reduction in crossing time"
            c_line1 = SLATE
            t_s1 = ax_bg.text(
                cx,
                box_y + 0.82,
                s_line1,
                fontsize=fs(12.8),
                fontweight="bold",
                color=c_line1,
                ha="center",
                va="center",
                zorder=4,
            )

        t_s2 = ax_bg.text(
            cx,
            box_y + 0.51,
            s_line2,
            fontsize=fs(13.2),
            fontweight="bold",
            color=COLOR_CONST_HDG,
            ha="center",
            va="center",
            zorder=4,
        )
        t_s3 = ax_bg.text(
            cx,
            box_y + 0.20,
            s_line3,
            fontsize=fs(13.1),
            style="italic",
            color=SLATE,
            ha="center",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"{spec['letter']} sum1", t_s1, box_x, box_x + box_w, box_y, box_y + box_h))
        checked_texts.append((f"{spec['letter']} sum2", t_s2, box_x, box_x + box_w, box_y, box_y + box_h))
        checked_texts.append((f"{spec['letter']} sum3", t_s3, box_x, box_x + box_w, box_y, box_y + box_h))

    # 3. Shared Bottom Rounded Legend Container (5 entries: 2 paired strategy columns + centered flow row)
    full_w = LOG_W - 2.0 * margin_x  # 9.72
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, bar_y),
            full_w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=1,
        )
    )

    col1_x = margin_x + 0.44
    col2_x = margin_x + 4.86
    row1_y = bar_y + 1.30
    row2_y = bar_y + 0.88
    div_y = bar_y + 0.57
    row3_y = bar_y + 0.28
    sw_len = 0.56

    # Entry 1 (Col 1, Row 1): Dashed gray line -> Straight trajectory
    ax_bg.add_line(
        Line2D(
            [col1_x, col1_x + sw_len],
            [row1_y, row1_y],
            color=COLOR_STRAIGHT,
            lw=lw(2.7),
            linestyle=DASH_STRAIGHT,
            dash_capstyle="butt",
            zorder=4,
        )
    )
    t_l1 = ax_bg.text(
        col1_x + sw_len + 0.16,
        row1_y - 0.005,
        "Straight trajectory",
        fontsize=fs(14.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    # Entry 2 (Col 2, Row 1): Solid teal curve -> Constant-heading trajectory
    ax_bg.add_line(
        Line2D(
            [col2_x, col2_x + sw_len],
            [row1_y, row1_y],
            color=COLOR_CONST_HDG,
            lw=lw(3.0),
            solid_capstyle="round",
            zorder=4,
        )
    )
    t_l2 = ax_bg.text(
        col2_x + sw_len + 0.16,
        row1_y - 0.005,
        "Constant-heading trajectory",
        fontsize=fs(14.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    # Entry 3 (Col 1, Row 2): Red arrow -> Variable boat heading
    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (col1_x + 0.03, row2_y),
            (col1_x + sw_len - 0.02, row2_y),
            arrowstyle="-|>,head_length=0.45,head_width=0.28",
            mutation_scale=11.0 * FS,
            linewidth=lw(2.3),
            color=COLOR_HEADING_VAR,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    t_l3 = ax_bg.text(
        col1_x + sw_len + 0.16,
        row2_y - 0.005,
        "Variable boat heading",
        fontsize=fs(14.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    # Entry 4 (Col 2, Row 2): Dark teal arrow -> Constant boat heading (θ = 131.8°)
    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (col2_x + 0.03, row2_y),
            (col2_x + sw_len - 0.02, row2_y),
            arrowstyle="-|>,head_length=0.45,head_width=0.28",
            mutation_scale=11.0 * FS,
            linewidth=lw(2.3),
            color=COLOR_HEADING_CONST,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    t_l4 = ax_bg.text(
        col2_x + sw_len + 0.16,
        row2_y - 0.005,
        "Constant boat heading (θ = 131.8°)",
        fontsize=fs(14.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    # Subtle horizontal divider inside legend container (consistent with Figure 6)
    ax_bg.plot(
        [margin_x + 0.35, margin_x + full_w - 0.35],
        [div_y, div_y],
        color="#E2E8F0",
        lw=lw(0.95),
        zorder=2,
    )

    # Entry 5 (Centered Row 3): Blue arrow -> Local current velocity
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()
    curr_label = "Local current velocity"
    t_curr_tmp = ax_bg.text(0, 0, curr_label, fontsize=fs(14.0), fontweight="bold")
    fig.canvas.draw()
    w_curr = t_curr_tmp.get_window_extent(renderer=renderer).transformed(inv_t).width
    t_curr_tmp.remove()

    total_curr_w = sw_len + 0.16 + w_curr
    cx_curr = 5.0 - 0.5 * total_curr_w
    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (cx_curr + 0.03, row3_y),
            (cx_curr + sw_len - 0.02, row3_y),
            arrowstyle="-|>,head_length=0.45,head_width=0.28",
            mutation_scale=11.0 * FS,
            linewidth=lw(2.1),
            color=COLOR_CURRENT,
            alpha=0.80,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    t_l5 = ax_bg.text(
        cx_curr + sw_len + 0.16,
        row3_y - 0.005,
        curr_label,
        fontsize=fs(14.0),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )

    checked_texts.extend(
        [
            ("Leg straight", t_l1, margin_x, col2_x - 0.10, bar_y, bar_y + bar_h),
            ("Leg const traj", t_l2, col2_x, margin_x + full_w, bar_y, bar_y + bar_h),
            ("Leg var hdg", t_l3, margin_x, col2_x - 0.10, bar_y, bar_y + bar_h),
            ("Leg const hdg", t_l4, col2_x, margin_x + full_w, bar_y, bar_y + bar_h),
            ("Leg current", t_l5, margin_x, margin_x + full_w, bar_y, bar_y + bar_h),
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
        if min(pad_l, pad_r, pad_b, pad_t) < 0.03:
            print(
                f"  [WARN] Tight fit for {name}: L={pad_l:.3f}, R={pad_r:.3f}, B={pad_b:.3f}, T={pad_t:.3f}"
            )
        else:
            print(
                f"  [FIT] {name:20s}: L={pad_l:.3f}, R={pad_r:.3f}, B={pad_b:.3f}, T={pad_t:.3f}"
            )

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
