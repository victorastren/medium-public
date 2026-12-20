#!/usr/bin/env python3
"""Generate Figure 9: Physical Interpretation of the Optimal Heading.

Produces the PNG (2400 x 2232 px, 300 dpi) illustrating the
physical meaning of Eq. (24) for the parabolic reference configuration
(L = 80 m, V = 1.5 m/s, U = 1.0 m/s, beta = 2/3, a = b = 1, q = 0.927623):
  A — Time-optimal S-shaped trajectory in exact 1:1 spatial proportions with
      parabolic downstream current arrows, five oriented boat symbols and
      heading arrows at Y = 0.05, 0.2, 0.5, 0.8, 0.95, and three concise
      physical stage annotations (no crossing time printed inside the figure).
  B — Horizontally aligned transverse profiles across y in [0, 80] m:
      (B1) Dimensional longitudinal current velocity u_x(y) = 6 U Y (1 - Y)
           with mean current reference U = 1 m/s.
      (B2) Optimal heading inclination upstream from the perpendicular,
           alpha(Y) = theta(Y) - 90 deg, highlighting the inverse relationship
           with local current velocity.

Reuses the exact typography, font-size hierarchy (fs(13.0)-fs(18.2)), rounded
panel-card language, tinted header strips, circular badges, boat hull geometry,
and color palette of Figures 3-8 (8.0 x 7.44 in canvas, LOG_W = 10.0,
LOG_H = 9.30, FS = 0.80).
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
from scipy.integrate import quad
from scipy.optimize import brentq

# Project solvers
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.flows.longitudinal import ParabolicLongitudinalFlow
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_optimal_heading.png"

# Physical reference configuration (Section 4, parabolic profile at beta = 2/3)
RIVER_WIDTH = 80.0   # m
BOAT_SPEED = 1.5     # m/s
MEAN_CURRENT = 1.0   # m/s
BETA = MEAN_CURRENT / BOAT_SPEED  # 2/3
T_STILL = RIVER_WIDTH / BOAT_SPEED  # 53.333333... s

BOAT_STATIONS_Y_NORM = [0.05, 0.20, 0.50, 0.80, 0.95]

# Canvas & Figures 3-8 exact scaling parity (8.0 x 7.64 in @ 300 dpi = 2400 x 2292 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 7.64
LOG_W, LOG_H = 10.0, 9.55
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figures 3-8 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 3-8 linewidth to physical canvas."""
    return width * FS


# Unified Figures 3-8 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#DCE8F2"
GRID_CARD = "#E2E8F0"
SPINE_COLOR = "#343A40"
COLOR_WATER = "#E8F2F8"

# Persistent physical-feature colors from Figures 3, 4, 6, 7
COLOR_TRAJ = "#22978B"     # Time-optimal trajectory (teal)
COLOR_CURRENT = "#438DCB"  # Local current velocity arrows & u_x(y) curve (blue)
COLOR_HEADING = "#C93B2B"  # Optimal boat heading arrows & alpha(y) curve (crimson)
COLOR_REF = "#64748B"      # Straight A-B geometric reference & mean current line (slate)

WATER_HALO = [pe.withStroke(linewidth=lw(3.4), foreground=COLOR_WATER)]
CARD_HALO = [pe.withStroke(linewidth=lw(3.2), foreground=CARD_BG)]


def parabolic_w(y_norm: float | np.ndarray) -> float | np.ndarray:
    """Dimensionless parabolic current velocity w(Y) = 6 * beta * Y * (1 - Y)."""
    return 6.0 * BETA * y_norm * (1.0 - y_norm)


def solve_and_validate() -> dict:
    """Solve Eqs. (22) & (24) independently and cross-validate against project solver."""
    # 1. Independent root finding for Lagrange multiplier q via Eq. (22)
    def dx_residual(q_val: float) -> float:
        def integrand(s: float) -> float:
            w = float(parabolic_w(s))
            cos_th = -q_val / (1.0 + q_val * w)
            sin_th = math.sqrt(1.0 - cos_th * cos_th)
            return (w + cos_th) / sin_th

        val, _ = quad(integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
        return val

    # Regular interior multiplier satisfies 1 + q * w_min > q => q < 1 since w_min = 0
    q_opt = float(brentq(dx_residual, 0.05, 0.999, xtol=1e-13, rtol=1e-13))
    assert abs(q_opt - 0.927623) < 1e-6, f"Lagrange multiplier mismatch: {q_opt:.8f}"

    # Independent crossing time Eq. (21)
    def time_integrand(s: float) -> float:
        w = float(parabolic_w(s))
        cos_th = -q_opt / (1.0 + q_opt * w)
        return 1.0 / math.sqrt(1.0 - cos_th * cos_th)

    tau_opt, _ = quad(time_integrand, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=200)
    t_opt_s = T_STILL * tau_opt
    assert abs(t_opt_s - 69.61) < 0.01, f"Crossing time mismatch: {t_opt_s:.4f}"

    # 2. Cross-validate against src/river_crossing solver
    flow = ParabolicLongitudinalFlow(RIVER_WIDTH, MEAN_CURRENT)
    res_solver = solve_optimal_longitudinal(flow, RIVER_WIDTH, BOAT_SPEED, n_samples=2001)
    assert res_solver.success
    assert abs(res_solver.crossing_time - t_opt_s) < 1e-6, (
        f"Solver time mismatch: {res_solver.crossing_time} vs {t_opt_s}"
    )
    assert res_solver.endpoint_error < 1e-10

    # High-resolution analytical quadrature trajectory x(Y) on [0, 1]
    n_pts = 801
    y_norm_grid = np.linspace(0.0, 1.0, n_pts)
    y_m = y_norm_grid * RIVER_WIDTH
    u_m_s = 6.0 * MEAN_CURRENT * y_norm_grid * (1.0 - y_norm_grid)
    w_grid = parabolic_w(y_norm_grid)
    cos_th_grid = -q_opt / (1.0 + q_opt * w_grid)
    sin_th_grid = np.sqrt(1.0 - cos_th_grid**2)
    theta_deg = np.degrees(np.arccos(cos_th_grid))
    alpha_deg = theta_deg - 90.0

    # Cumulative integral x(Y) = L * int_0^Y (w + cos theta) / sin theta ds
    x_m = np.zeros_like(y_m)
    for i in range(1, n_pts):
        def seg_int(s: float) -> float:
            w = float(parabolic_w(s))
            c = -q_opt / (1.0 + q_opt * w)
            return (w + c) / math.sqrt(1.0 - c * c)

        seg, _ = quad(seg_int, float(y_norm_grid[i - 1]), float(y_norm_grid[i]), epsabs=1e-13, epsrel=1e-12)
        x_m[i] = x_m[i - 1] + RIVER_WIDTH * seg

    # Verify exact parity with project solver trajectory
    x_solver_interp = np.interp(y_m, res_solver.y, res_solver.x)
    max_traj_diff = float(np.max(np.abs(x_m - x_solver_interp)))
    assert max_traj_diff < 1e-4, f"Trajectory solver discrepancy: {max_traj_diff}"
    assert abs(x_m[-1]) < 1e-10
    assert abs(abs(x_m.min()) - 10.257) < 0.01 and abs(x_m.max() - 10.257) < 0.01

    # Verify representative alpha(Y) table values
    expected_table = {
        0.00: (0.00, 68.1),
        0.05: (0.29, 52.1),
        0.20: (0.96, 35.6),
        0.50: (1.50, 28.8),
        0.80: (0.96, 35.6),
        0.95: (0.29, 52.1),
        1.00: (0.00, 68.1),
    }
    for y_n, (u_exp, a_exp) in expected_table.items():
        u_val = float(np.interp(y_n * RIVER_WIDTH, y_m, u_m_s))
        a_val = float(np.interp(y_n * RIVER_WIDTH, y_m, alpha_deg))
        assert abs(u_val - u_exp) <= 0.0051, f"u mismatch at Y={y_n}: {u_val:.4f} vs {u_exp}"
        assert abs(a_val - a_exp) <= 0.051, f"alpha mismatch at Y={y_n}: {a_val:.2f} vs {a_exp}"

    stations = []
    for y_n in BOAT_STATIONS_Y_NORM:
        y_val = y_n * RIVER_WIDTH
        stations.append(
            {
                "y_norm": y_n,
                "y": y_val,
                "x": float(np.interp(y_val, y_m, x_m)),
                "u": float(np.interp(y_val, y_m, u_m_s)),
                "theta_deg": float(np.interp(y_val, y_m, theta_deg)),
                "alpha_deg": float(np.interp(y_val, y_m, alpha_deg)),
            }
        )

    print(
        f"[VALIDATED] Parabolic optimal (beta = 2/3): q = {q_opt:.6f}, "
        f"T_opt = {t_opt_s:.4f} s, max|x| = {x_m.max():.3f} m, "
        f"alpha in [{alpha_deg.min():.2f}, {alpha_deg.max():.2f}] deg, "
        f"solver parity = {max_traj_diff:.2e} m"
    )
    return {
        "q": q_opt,
        "t_opt_s": t_opt_s,
        "y_m": y_m,
        "x_m": x_m,
        "u_m_s": u_m_s,
        "theta_deg": theta_deg,
        "alpha_deg": alpha_deg,
        "stations": stations,
    }


def draw_boat_and_heading(
    ax: plt.Axes,
    x: float,
    y: float,
    theta_deg: float,
    arrow_color: str = COLOR_HEADING,
    hull_len: float = 4.65,
    hull_w: float = 2.05,
    bow_arrow_len: float = 4.0,
    zorder: float = 7.0,
) -> None:
    """Draw oriented boat hull centered at (x, y) with heading arrow along theta_deg (Figure 7 style)."""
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
            zorder=zorder,
        )
    )
    bow_offset = 0.50 * hull_len
    tip_offset = bow_offset + bow_arrow_len
    ax.add_patch(
        patches.FancyArrowPatch(
            (x + bow_offset * c, y + bow_offset * s),
            (x + tip_offset * c, y + tip_offset * s),
            arrowstyle="-|>,head_length=0.46,head_width=0.30",
            mutation_scale=11.0 * FS,
            linewidth=lw(2.25),
            color=arrow_color,
            path_effects=[pe.withStroke(linewidth=lw(3.5), foreground=COLOR_WATER)],
            shrinkA=0.0,
            shrinkB=0.0,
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
    """Draw rounded panel card + tinted header strip + circular badge (Figures 5-8 style)."""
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
    """Compose and render side-by-side Figure 9 with aligned transverse coordinates."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    data = solve_and_validate()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (exact Figures 3-8 hierarchy: fs(18.2) bold & fs(15.6) italic)
    t_main = ax_bg.text(
        5.0,
        9.29,
        "Optimal Navigation in a Nonuniform (Parabolic) Current",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_glob_sub = ax_bg.text(
        5.0,
        8.96,
        "Adapting the boat's heading to the local current velocity",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 8.71, LOG_H))
    checked_texts.append(("Main subtitle", t_glob_sub, 0.05, LOG_W - 0.05, 8.71, LOG_H))

    # 2. Side-by-Side Panel Cards + Compact Shared Bottom Legend Container
    margin_x = 0.14
    gap_cards = 0.12
    card_w_a = 4.47
    card_w_b = LOG_W - 2.0 * margin_x - gap_cards - card_w_a  # 5.13
    px_a = margin_x
    px_b = px_a + card_w_a + gap_cards  # 4.73

    bar_y, bar_h = 0.08, 0.88      # Bottom legend container: 0.08 .. 0.96
    card_y, card_h = 1.08, 7.63    # Panel A & B cards: 1.08 .. 8.71
    hbar_h = 0.99                  # Accommodates exact fs(14.5) 2-line subtitles matching Fig. 8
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
        "Time-optimal trajectory",
        "L = 80 m, V = 1.5 m/s, β = 2/3",
        COLOR_TRAJ,
        "#EDF7F6",
        "#A3D9D3",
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
        "Current velocity and optimal heading",
        "Smaller upstream heading inclination\nin stronger currents",
        COLOR_CURRENT,
        "#EDF5FC",
        "#A8CEEE",
    )
    checked_texts.append(("A title", ta_t, px_a, px_a + card_w_a, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("A sub", ta_s, px_a, px_a + card_w_a, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B title", tb_t, px_b, px_b + card_w_b, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B sub", tb_s, px_b, px_b + card_w_b, card_y + card_h - hbar_h, card_y + card_h))

    # Shared vertical span for exact transverse y in [0, 80] m alignment across A, B1, B2
    ax_y = 2.20
    ax_h = 5.00  # top = 7.20 (0.52 clear below header strip at 7.72; 1.12 below for 3-line B2 xlabel)

    # Exact 1:1 spatial proportion for Panel A: [-26.0, 26.0] m (52 m) x [0, 80] m (80 m)
    x_lim_a = 26.0
    ax_w_a = ax_h * ((2.0 * x_lim_a) / RIVER_WIDTH)  # 3.250
    ax_x_a = px_a + 0.92  # centered cleanly inside card_w_a = 4.47

    # =========================================================================
    # Panel A — Time-optimal trajectory in exact 1:1 river geometry
    # =========================================================================
    ax_a = fig.add_axes([ax_x_a / LOG_W, ax_y / LOG_H, ax_w_a / LOG_W, ax_h / LOG_H], zorder=3)
    ax_a.set_facecolor(COLOR_WATER)
    ax_a.set_xlim(-x_lim_a, x_lim_a)
    ax_a.set_ylim(0.0, RIVER_WIDTH)
    ax_a.set_xticks([-20, -10, 0, 10, 20])
    ax_a.set_yticks([0, 20, 40, 60, 80])

    # Bank lines (exact Figure 7 convention)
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
    ax_a.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.90), zorder=0.5)
    ax_a.set_axisbelow(True)

    xl_a = ax_a.set_xlabel(
        "Longitudinal coordinate, x (m)",
        fontsize=fs(13.4),
        fontweight="bold",
        color=NAVY,
        labelpad=7.5 * FS,
    )
    yl_a = ax_a.set_ylabel(
        "Transverse coordinate, y (m)",
        fontsize=fs(13.4),
        fontweight="bold",
        color=NAVY,
        labelpad=6.5 * FS,
    )
    checked_texts.append(("A xlabel", xl_a, px_a + 0.04, px_a + card_w_a - 0.04, card_y + 0.04, ax_y))
    checked_texts.append(("A ylabel", yl_a, px_a + 0.02, ax_x_a, card_y + 0.20, card_y + card_h - hbar_h))

    # Subtle bank labels (consistent with Figure 7)
    ax_a.text(-24.0, 76.2, "Left bank", fontsize=fs(12.8), style="italic", color=MUTED_SLATE, ha="left", va="top", path_effects=WATER_HALO, zorder=4)
    ax_a.text(-24.0, 1.3, "Right bank", fontsize=fs(12.8), style="italic", color=MUTED_SLATE, ha="left", va="bottom", path_effects=WATER_HALO, zorder=4)

    # Thin dashed straight geometrical reference line A-B
    ax_a.plot([0.0, 0.0], [0.0, RIVER_WIDTH], color=COLOR_REF, linewidth=lw(1.45), linestyle=(0, (4.5, 3.0)), alpha=0.80, zorder=2.5)

    # Parabolic downstream current velocity arrows (zero at banks, symmetric, max 1.5 m/s at y = 40 m)
    x_curr_base = 17.2
    curr_scale = 4.9  # u_max = 1.5 m/s -> 17.2 + 7.35 = 24.55 m < 25.5 m
    ax_a.plot([x_curr_base, x_curr_base], [0.0, RIVER_WIDTH], color=COLOR_CURRENT, linewidth=lw(0.95), linestyle=":", alpha=0.55, zorder=2.0)
    # Subtle parabolic envelope highlighting symmetric distribution from 0 at banks to 1.5 m/s at center
    ax_a.plot(
        x_curr_base + curr_scale * data["u_m_s"],
        data["y_m"],
        color=COLOR_CURRENT,
        linewidth=lw(1.05),
        alpha=0.35,
        zorder=2.1,
    )
    for y_c in [8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0]:
        u_c = 6.0 * MEAN_CURRENT * (y_c / RIVER_WIDTH) * (1.0 - y_c / RIVER_WIDTH)
        ax_a.add_patch(
            patches.FancyArrowPatch(
                (x_curr_base, y_c),
                (x_curr_base + curr_scale * u_c, y_c),
                arrowstyle="-|>,head_length=0.34,head_width=0.22",
                mutation_scale=9.4 * FS,
                linewidth=lw(1.55),
                color=COLOR_CURRENT,
                alpha=0.84,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=2.8,
            )
        )
    # Zero-current dots at both banks
    ax_a.scatter([x_curr_base, x_curr_base], [0.0, RIVER_WIDTH], s=14.0 * (FS**1.4), facecolor=COLOR_CURRENT, edgecolor="none", alpha=0.80, clip_on=False, zorder=3.0)

    # Time-optimal S-shaped trajectory
    ax_a.plot(
        data["x_m"],
        data["y_m"],
        color=COLOR_TRAJ,
        linewidth=lw(2.85),
        solid_capstyle="round",
        zorder=5.0,
    )

    # Departure A (0, 0) and Destination B (0, 80) markers + labels
    ax_a.scatter([0.0, 0.0], [0.0, RIVER_WIDTH], s=42.0 * (FS**1.4), facecolor=NAVY, edgecolor=BG_WHITE, linewidth=lw(1.25), clip_on=False, zorder=8.5)
    t_pt_a = ax_a.text(2.6, 2.2, "A", fontsize=fs(13.8), fontweight="bold", color=NAVY, ha="left", va="bottom", path_effects=WATER_HALO, zorder=8.8)
    t_pt_b = ax_a.text(0.0, 82.4, "B", fontsize=fs(13.8), fontweight="bold", color=NAVY, ha="center", va="bottom", clip_on=False, zorder=8.8)
    checked_texts.append(("Pt A", t_pt_a, ax_x_a, ax_x_a + ax_w_a, ax_y, ax_y + ax_h))
    checked_texts.append(("Pt B", t_pt_b, ax_x_a, ax_x_a + ax_w_a, ax_y + ax_h, card_y + card_h - hbar_h))

    # Five boat symbols oriented along their calculated heading theta(Y), NOT trajectory tangent
    for st in data["stations"]:
        draw_boat_and_heading(
            ax_a,
            st["x"],
            st["y"],
            st["theta_deg"],
            arrow_color=COLOR_HEADING,
            hull_len=4.60,
            hull_w=2.05,
            bow_arrow_len=3.80,
            zorder=7.2,
        )

    # Three concise stage annotations cleanly placed in unobstructed river zones (zero overlap)
    ann_specs = [
        ("Ann gain", "Gain\nupstream\ndistance", 1.1, 14.5, "left", "center"),
        ("Ann cross", "Increase\ntransverse\nspeed", -24.0, 40.0, "left", "center"),
        ("Ann recover", "Return\nupstream\ntoward B", -24.0, 63.5, "left", "center"),
    ]
    for name, txt_str, ax_tx, ax_ty, ha_v, va_v in ann_specs:
        t_ann = ax_a.text(
            ax_tx,
            ax_ty,
            txt_str,
            fontsize=fs(12.8),
            fontweight="bold",
            color=NAVY,
            ha=ha_v,
            va=va_v,
            linespacing=1.10,
            path_effects=WATER_HALO,
            zorder=8.0,
        )
        checked_texts.append((name, t_ann, ax_x_a + 0.04, ax_x_a + ax_w_a - 0.04, ax_y + 0.08, ax_y + ax_h - 0.08))

    # =========================================================================
    # Panel B1 & B2 — Horizontally aligned transverse profiles across y in [0, 80] m
    # =========================================================================
    ax_w_b1 = 1.94
    ax_w_b2 = 2.18
    gap_b12 = 0.28
    ax_x_b1 = px_b + 0.52
    ax_x_b2 = ax_x_b1 + ax_w_b1 + gap_b12  # right edge = 9.65 inside 9.86

    # Sub-panel titles sitting cleanly inside Card B above y = 80 m (aligned with B marker level)
    sub_hdr_y = ax_y + ax_h + 0.24
    t_b1h = ax_bg.text(ax_x_b1 + 0.5 * ax_w_b1, sub_hdr_y, "Current velocity", fontsize=fs(13.6), fontweight="bold", color=COLOR_CURRENT, ha="center", va="center", zorder=5)
    t_b2h = ax_bg.text(ax_x_b2 + 0.5 * ax_w_b2, sub_hdr_y, "Optimal heading", fontsize=fs(13.6), fontweight="bold", color=COLOR_HEADING, ha="center", va="center", zorder=5)
    checked_texts.append(("B1 hdr", t_b1h, px_b, ax_x_b1 + ax_w_b1 + 0.25, ax_y + ax_h, card_y + card_h - hbar_h))
    checked_texts.append(("B2 hdr", t_b2h, ax_x_b2 - 0.25, px_b + card_w_b, ax_y + ax_h, card_y + card_h - hbar_h))

    # ---- B1: Dimensional longitudinal current velocity u_x(y) ----
    ax_b1 = fig.add_axes([ax_x_b1 / LOG_W, ax_y / LOG_H, ax_w_b1 / LOG_W, ax_h / LOG_H], zorder=3)
    ax_b1.set_facecolor(CARD_BG)
    ax_b1.set_xlim(0.0, 1.68)
    ax_b1.set_ylim(0.0, RIVER_WIDTH)
    ax_b1.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_b1.set_xticklabels(["0.0", "0.5", "1.0", "1.5"])
    ax_b1.set_yticks([0, 20, 40, 60, 80])
    for sp in ("top", "right"):
        ax_b1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_b1.spines[sp].set_color(SPINE_COLOR)
        ax_b1.spines[sp].set_linewidth(lw(1.15))
    ax_b1.tick_params(axis="both", labelsize=fs(13.0), colors=SLATE, width=lw(1.05), length=4.0 * FS, pad=4.0 * FS)
    ax_b1.grid(True, which="major", color=GRID_CARD, linewidth=lw(0.90), zorder=0)
    ax_b1.set_axisbelow(True)

    xl_b1 = ax_b1.set_xlabel(
        "Current velocity,\n" + r"$\mathbfit{u}_x$ (m/s)",
        fontsize=fs(13.0),
        fontweight="bold",
        color=NAVY,
        labelpad=6.5 * FS,
        linespacing=1.10,
    )
    checked_texts.append(("B1 xlabel", xl_b1, px_b + 0.04, ax_x_b2 - 0.08, card_y + 0.04, ax_y))

    # Mean current velocity U = 1 m/s dashed reference line
    ax_b1.axvline(MEAN_CURRENT, color=COLOR_REF, linewidth=lw(1.50), linestyle=(0, (4.2, 2.8)), alpha=0.85, zorder=2.5)
    t_mean = ax_b1.text(
        1.04,
        72.0,
        "Mean\n1 m/s",
        fontsize=fs(12.8),
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        linespacing=1.08,
        path_effects=CARD_HALO,
        zorder=6.0,
    )
    checked_texts.append(("B1 mean", t_mean, ax_x_b1, ax_x_b1 + ax_w_b1, ax_y, ax_y + ax_h))

    # Parabolic velocity profile u_x(y)
    ax_b1.fill_betweenx(data["y_m"], 0.0, data["u_m_s"], color=COLOR_CURRENT, alpha=0.13, zorder=2.0)
    ax_b1.plot(data["u_m_s"], data["y_m"], color=COLOR_CURRENT, linewidth=lw(2.8), solid_capstyle="round", zorder=4.5)

    # Boat station dots on u_x(y)
    st_u = [st["u"] for st in data["stations"]]
    st_y = [st["y"] for st in data["stations"]]
    ax_b1.scatter(st_u, st_y, s=36.0 * (FS**1.4), facecolor=COLOR_CURRENT, edgecolor=BG_WHITE, linewidth=lw(1.1), zorder=6.2)

    # Midpoint peak annotation (1.5 m/s at y = 40 m) tucked cleanly between U = 1 m/s and peak 1.5 m/s
    ax_b1.axhline(40.0, color="#94A3B8", linewidth=lw(1.0), linestyle=":", alpha=0.75, zorder=1.8)
    t_umax = ax_b1.text(
        1.24,
        40.0,
        "1.5\nm/s",
        fontsize=fs(12.6),
        fontweight="bold",
        color=COLOR_CURRENT,
        ha="center",
        va="center",
        linespacing=1.02,
        path_effects=CARD_HALO,
        zorder=6.5,
    )
    checked_texts.append(("B1 peak", t_umax, ax_x_b1, ax_x_b1 + ax_w_b1, ax_y, ax_y + ax_h))

    # ---- B2: Optimal heading inclination alpha(Y) = theta(Y) - 90 deg ----
    ax_b2 = fig.add_axes([ax_x_b2 / LOG_W, ax_y / LOG_H, ax_w_b2 / LOG_W, ax_h / LOG_H], zorder=3)
    ax_b2.set_facecolor(CARD_BG)
    ax_b2.set_xlim(0.0, 94.0)
    ax_b2.set_ylim(0.0, RIVER_WIDTH)
    ax_b2.set_xticks([0, 20, 40, 60, 80])
    ax_b2.set_xticklabels(["0°", "20°", "40°", "60°", "80°"])
    ax_b2.set_yticks([0, 20, 40, 60, 80])
    ax_b2.set_yticklabels([])
    for sp in ("top", "right"):
        ax_b2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_b2.spines[sp].set_color(SPINE_COLOR)
        ax_b2.spines[sp].set_linewidth(lw(1.15))
    ax_b2.tick_params(axis="both", labelsize=fs(13.0), colors=SLATE, width=lw(1.05), length=4.0 * FS, pad=4.0 * FS)
    ax_b2.grid(True, which="major", color=GRID_CARD, linewidth=lw(0.90), zorder=0)
    ax_b2.set_axisbelow(True)

    # Exact required label on three compact centered lines inside B2 width
    xl_b2 = ax_b2.set_xlabel(
        "Heading inclination\nupstream from the\nperpendicular (°)",
        fontsize=fs(12.8),
        fontweight="bold",
        color=NAVY,
        labelpad=6.5 * FS,
        linespacing=1.08,
    )
    checked_texts.append(("B2 xlabel", xl_b2, ax_x_b1 + ax_w_b1 + 0.08, px_b + card_w_b - 0.03, card_y + 0.04, ax_y))

    # Optimal heading curve alpha(y)
    ax_b2.axhline(40.0, color="#94A3B8", linewidth=lw(1.0), linestyle=":", alpha=0.75, zorder=1.8)
    ax_b2.fill_betweenx(data["y_m"], 0.0, data["alpha_deg"], color=COLOR_HEADING, alpha=0.10, zorder=2.0)
    ax_b2.plot(data["alpha_deg"], data["y_m"], color=COLOR_HEADING, linewidth=lw(2.8), solid_capstyle="round", zorder=4.5)

    # Boat station dots on alpha(y)
    st_a = [st["alpha_deg"] for st in data["stations"]]
    ax_b2.scatter(st_a, st_y, s=36.0 * (FS**1.4), facecolor=COLOR_HEADING, edgecolor=BG_WHITE, linewidth=lw(1.1), zorder=6.2)

    # Key value annotations illustrating the progressive change across the upper half:
    # - 68.1 deg strictly to the right of the upper bank endpoint (68.1 deg, 80 m)
    # - 52.1 deg strictly to the left of the upper boat station dot (52.1 deg, 76 m)
    # - 35.6 deg strictly to the right of the y = 64 m boat station dot (35.6 deg, 64 m)
    # - 28.8 deg strictly to the right of the midpoint boat station dot (28.8 deg, 40 m)
    t_amin = ax_b2.text(
        34.5,
        40.0,
        "28.8°",
        fontsize=fs(12.8),
        fontweight="bold",
        color=COLOR_HEADING,
        ha="left",
        va="center",
        path_effects=CARD_HALO,
        zorder=6.5,
    )
    t_a64 = ax_b2.text(
        41.2,
        64.0,
        "35.6°",
        fontsize=fs(12.8),
        fontweight="bold",
        color=COLOR_HEADING,
        ha="left",
        va="center",
        path_effects=CARD_HALO,
        zorder=6.5,
    )
    t_a76 = ax_b2.text(
        46.5,
        75.8,
        "52.1°",
        fontsize=fs(12.8),
        fontweight="bold",
        color=COLOR_HEADING,
        ha="right",
        va="center",
        path_effects=CARD_HALO,
        zorder=6.5,
    )
    t_amax = ax_b2.text(
        71.2,
        79.8,
        "68.1°",
        fontsize=fs(12.8),
        fontweight="bold",
        color=COLOR_HEADING,
        ha="left",
        va="center",
        clip_on=False,
        path_effects=CARD_HALO,
        zorder=6.5,
    )
    checked_texts.append(("B2 min", t_amin, ax_x_b2, ax_x_b2 + ax_w_b2, ax_y, ax_y + ax_h))
    checked_texts.append(("B2 y64", t_a64, ax_x_b2, ax_x_b2 + ax_w_b2, ax_y, ax_y + ax_h))
    checked_texts.append(("B2 y76", t_a76, ax_x_b2, ax_x_b2 + ax_w_b2, ax_y, ax_y + ax_h))
    checked_texts.append(("B2 max", t_amax, ax_x_b2, px_b + card_w_b - 0.04, ax_y, card_y + card_h - hbar_h))

    # =========================================================================
    # 3. Compact Shared Bottom Legend Container (Figures 7-8 style)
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
    r1_y = bar_y + 0.65
    r2_y = bar_y + 0.23
    ax_bg.plot([margin_x + 0.28, margin_x + card_w_full - 0.28], [bar_y + 0.44, bar_y + 0.44], color=GRID_CARD, lw=lw(0.95), zorder=2)

    # Row 1: Time-optimal trajectory | Optimal boat heading | Straight reference (A-B)
    x1 = margin_x + 0.34
    ax_bg.add_line(Line2D([x1, x1 + 0.42], [r1_y, r1_y], color=COLOR_TRAJ, lw=lw(2.8), solid_capstyle="round", zorder=4))
    tl1 = ax_bg.text(x1 + 0.52, r1_y - 0.004, "Time-optimal trajectory", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x2 = margin_x + 3.68
    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (x2, r1_y),
            (x2 + 0.44, r1_y),
            arrowstyle="-|>,head_length=0.42,head_width=0.26",
            mutation_scale=10.5 * FS,
            linewidth=lw(2.2),
            color=COLOR_HEADING,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    tl2 = ax_bg.text(x2 + 0.54, r1_y - 0.004, "Optimal boat heading", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x3 = margin_x + 6.84
    ax_bg.add_line(Line2D([x3, x3 + 0.40], [r1_y, r1_y], color=COLOR_REF, lw=lw(1.6), linestyle=(0, (4.2, 2.8)), zorder=4))
    tl3 = ax_bg.text(x3 + 0.50, r1_y - 0.004, "Straight A–B line", fontsize=fs(13.2), fontweight="bold", color=SLATE, ha="left", va="center", zorder=4)

    # Row 2: Local current velocity | Mean current (1 m/s) | Boat sample positions
    y1 = margin_x + 0.34
    ax_bg.add_patch(
        patches.FancyArrowPatch(
            (y1, r2_y),
            (y1 + 0.44, r2_y),
            arrowstyle="-|>,head_length=0.40,head_width=0.25",
            mutation_scale=10.2 * FS,
            linewidth=lw(1.85),
            color=COLOR_CURRENT,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=4,
        )
    )
    tl4 = ax_bg.text(y1 + 0.54, r2_y - 0.004, "Local current velocity", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    y2 = margin_x + 3.68
    ax_bg.add_line(Line2D([y2, y2 + 0.42], [r2_y, r2_y], color=COLOR_REF, lw=lw(1.6), linestyle=(0, (4.2, 2.8)), zorder=4))
    tl5 = ax_bg.text(y2 + 0.52, r2_y - 0.004, "Mean current (1 m/s)", fontsize=fs(13.2), fontweight="bold", color=SLATE, ha="left", va="center", zorder=4)

    y3 = margin_x + 6.84
    ax_bg.scatter([y3 + 0.14], [r2_y], s=42.0 * (FS**1.4), facecolor=COLOR_CURRENT, edgecolor=BG_WHITE, linewidth=lw(1.0), zorder=5)
    ax_bg.scatter([y3 + 0.32], [r2_y], s=42.0 * (FS**1.4), facecolor=COLOR_HEADING, edgecolor=BG_WHITE, linewidth=lw(1.0), zorder=5)
    tl6 = ax_bg.text(y3 + 0.50, r2_y - 0.004, "Boat stations", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    checked_texts.extend(
        [
            ("Leg1", tl1, margin_x, x2 - 0.08, bar_y, bar_y + bar_h),
            ("Leg2", tl2, x2, x3 - 0.08, bar_y, bar_y + bar_h),
            ("Leg3", tl3, x3, margin_x + card_w_full, bar_y, bar_y + bar_h),
            ("Leg4", tl4, margin_x, y2 - 0.08, bar_y, bar_y + bar_h),
            ("Leg5", tl5, y2, y3 - 0.08, bar_y, bar_y + bar_h),
            ("Leg6", tl6, y3, margin_x + card_w_full, bar_y, bar_y + bar_h),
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
