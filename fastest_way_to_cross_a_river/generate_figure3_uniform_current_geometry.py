#!/usr/bin/env python3
"""Generate Figure 3 and Figure 4 from the split four-panel uniform-current geometry.

Figure 3 (images/river_crossing_uniform_current_geometry.png / .svg, 3000 x 1770 px @ 300 dpi):
  A — Still water (U = 0 m/s, theta = 90 deg, T = 53.3 s)
  B — No heading correction (U = 1 m/s, theta = 90 deg, T = 53.3 s, dx = 53.3 m)

Figure 4 (images/river_crossing_navigation_strategies.png / .svg, 3000 x 1770 px @ 300 dpi):
  A — Constant upstream heading (U = 1 m/s, theta = 131.8 deg, T = 71.6 s)
  B — Variable heading (U = 1 m/s, AP at theta1 = 90 deg, PB at theta2 = 143.1 deg,
      P = (13.33 m, 20 m), T = 80.0 s)

Both figures preserve identical panel geometry, typography, colors, scales, and legend.
"""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D

# Paths
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
FIG3_PNG = IMAGES_DIR / "river_crossing_uniform_current_geometry.png"
FIG3_SVG = IMAGES_DIR / "river_crossing_uniform_current_geometry.svg"
FIG4_PNG = IMAGES_DIR / "river_crossing_navigation_strategies.png"
FIG4_SVG = IMAGES_DIR / "river_crossing_navigation_strategies.svg"

# Physical model parameters
RIVER_WIDTH = 80.0  # m
BOAT_SPEED = 1.5    # m/s
CURRENT_SPEED = 1.0 # m/s

T_STILL = RIVER_WIDTH / BOAT_SPEED  # 53.333... s
DX_UNCORRECTED = CURRENT_SPEED * T_STILL  # 53.333... m

THETA_COMP_RAD = math.acos(-CURRENT_SPEED / BOAT_SPEED)
THETA_COMP_DEG = math.degrees(THETA_COMP_RAD)  # 131.810... deg
VY_COMP = math.sqrt(BOAT_SPEED**2 - CURRENT_SPEED**2)  # 1.11803... m/s
T_COMP = RIVER_WIDTH / VY_COMP  # 71.554... s

# Variable-heading trajectory parameters
T_VAR = 80.0        # s
T_SEG1 = 40.0 / 3.0 # 13.333... s
P_X = CURRENT_SPEED * T_SEG1  # 13.333... m
P_Y = BOAT_SPEED * T_SEG1     # 20.0 m
VX_REL2 = -1.2                # m/s relative to water
VY_REL2 = 0.9                 # m/s relative to water (hypot(-1.2, 0.9) = 1.5 m/s)
THETA2_RAD = math.atan2(VY_REL2, VX_REL2)
THETA2_DEG = math.degrees(THETA2_RAD)  # 143.130... deg

# Exact Figure 3/4 color palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"

COLOR_WATER = "#E8F2F8"
COLOR_CURRENT = "#438DCB"   # u and background flow arrows
COLOR_BOAT_V = "#C93B2B"    # V relative to water (high-contrast red)
COLOR_RESULT_V = "#22978B"  # v resulting velocity
COLOR_INK = "#343A40"       # trajectories, boat hull, banks, axes
COLOR_INTENDED = "#94A3B8"  # intended straight reference line

WHITE_HALO = [pe.withStroke(linewidth=3.2, foreground="#FFFFFF")]
WATER_HALO = [pe.withStroke(linewidth=3.4, foreground=COLOR_WATER)]

# Shared equal-scale river limits and velocity scale
XLIM = (-74.0, 118.0)  # 192.0 m
YLIM = (-10.5, 97.5)   # 108.0 m -> 192 / 108 = 1.7778
V_SCALE = 24.0         # m per (m/s): V=1.5 -> 36 m, U=1.0 -> 24 m


def draw_boat(
    ax: plt.Axes,
    x: float,
    y: float,
    theta_deg: float,
    length: float = 13.5,
    width: float = 5.6,
) -> None:
    """Draw a schematic top-down boat hull centered at (x, y) pointing along theta_deg."""
    rad = math.radians(theta_deg)
    c, s = math.cos(rad), math.sin(rad)

    local_hull = np.array(
        [
            [-0.48 * length, -0.34 * width],
            [-0.12 * length, -0.50 * width],
            [0.24 * length, -0.38 * width],
            [0.54 * length, 0.0],
            [0.24 * length, 0.38 * width],
            [-0.12 * length, 0.50 * width],
            [-0.48 * length, 0.34 * width],
        ]
    )
    local_cockpit = np.array(
        [
            [-0.32 * length, -0.18 * width],
            [0.10 * length, -0.22 * width],
            [0.26 * length, 0.0],
            [0.10 * length, 0.22 * width],
            [-0.32 * length, 0.18 * width],
        ]
    )

    rot = np.array([[c, -s], [s, c]])
    hull_xy = local_hull @ rot.T + np.array([x, y])
    cockpit_xy = local_cockpit @ rot.T + np.array([x, y])

    ax.add_patch(
        patches.Polygon(
            hull_xy,
            closed=True,
            facecolor=COLOR_INK,
            edgecolor="#1E293B",
            linewidth=0.9,
            zorder=6,
        )
    )
    ax.add_patch(
        patches.Polygon(
            cockpit_xy,
            closed=True,
            facecolor="#CBD5E1",
            edgecolor="none",
            alpha=0.88,
            zorder=6.2,
        )
    )


def draw_vector(
    ax: plt.Axes,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    color: str,
    lw: float = 2.6,
    mutation_scale: float = 14.0,
    zorder: float = 7.0,
) -> None:
    """Draw a vector arrow whose exact tip sits at (x0 + dx, y0 + dy)."""
    arrow = patches.FancyArrowPatch(
        (x0, y0),
        (x0 + dx, y0 + dy),
        arrowstyle="-|>,head_length=0.55,head_width=0.34",
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        capstyle="round",
        joinstyle="miter",
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_river_base(ax: plt.Axes, xlim: tuple[float, float]) -> None:
    """Render shared water shading and parallel riverbanks."""
    x_min, x_max = xlim
    ax.add_patch(
        patches.Rectangle(
            (x_min, 0.0),
            x_max - x_min,
            RIVER_WIDTH,
            facecolor=COLOR_WATER,
            edgecolor="none",
            zorder=1,
        )
    )
    for bank_y in (0.0, RIVER_WIDTH):
        ax.plot(
            [x_min, x_max],
            [bank_y, bank_y],
            color=COLOR_INK,
            linewidth=1.85,
            solid_capstyle="butt",
            zorder=4,
        )


def draw_current_arrows(ax: plt.Axes) -> None:
    """Render identical background horizontal current arrows."""
    rows_y = [12.5, 32.0, 51.5, 69.5]
    cols_x = [(-68.0, -50.0), (92.0, 110.0)]
    for y in rows_y:
        for x0, x1 in cols_x:
            arrow = patches.FancyArrowPatch(
                (x0, y),
                (x1, y),
                arrowstyle="-|>,head_length=0.45,head_width=0.28",
                mutation_scale=10.5,
                linewidth=1.55,
                color=COLOR_CURRENT,
                alpha=0.46,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=2,
            )
            ax.add_patch(arrow)


def draw_point_marker(
    ax: plt.Axes,
    x: float,
    y: float,
    color: str = COLOR_INK,
    size: float = 48.0,
) -> None:
    """Draw endpoint or waypoint marker."""
    ax.scatter(
        [x],
        [y],
        s=size,
        facecolor=color,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        zorder=9,
    )


def draw_bank_labels(ax: plt.Axes) -> None:
    """Place discreet 'Left bank' (upper) and 'Right bank' (lower) labels near the left margin."""
    x_lbl = XLIM[0] + 2.0
    ax.text(
        x_lbl,
        RIVER_WIDTH + 2.6,
        "Left bank",
        fontsize=11.8,
        style="italic",
        color=MUTED_SLATE,
        ha="left",
        va="bottom",
        clip_on=False,
        zorder=5,
    )
    ax.text(
        x_lbl,
        -3.2,
        "Right bank",
        fontsize=11.8,
        style="italic",
        color=MUTED_SLATE,
        ha="left",
        va="top",
        clip_on=False,
        zorder=5,
    )


def draw_panel_still_water(ax_a: plt.Axes) -> None:
    """Render Still water panel content (Figure 3A)."""
    draw_bank_labels(ax_a)
    ax_a.plot([0.0, 0.0], [0.0, RIVER_WIDTH], color=COLOR_INK, lw=2.1, ls="--", zorder=3)
    draw_point_marker(ax_a, 0.0, 0.0)
    draw_point_marker(ax_a, 0.0, RIVER_WIDTH)
    ax_a.text(0.0, -3.2, "A", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="top")
    ax_a.text(0.0, 82.6, "B", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="bottom")

    dim_x = -26.0
    ax_a.plot([dim_x, dim_x], [1.8, RIVER_WIDTH - 1.8], color="#64748B", lw=1.25, zorder=3)
    ax_a.plot([dim_x - 3.2, dim_x + 3.2], [1.8, 1.8], color="#64748B", lw=1.25, zorder=3)
    ax_a.plot([dim_x - 3.2, dim_x + 3.2], [RIVER_WIDTH - 1.8, RIVER_WIDTH - 1.8], color="#64748B", lw=1.25, zorder=3)
    ax_a.text(
        dim_x - 4.5,
        RIVER_WIDTH / 2.0,
        "L = 80 m",
        fontsize=12.8,
        fontweight="bold",
        color=SLATE,
        ha="right",
        va="center",
        rotation=90,
        path_effects=WATER_HALO,
        zorder=5,
    )

    ox, oy = 62.0, 12.0
    ax_a.add_patch(
        patches.FancyArrowPatch(
            (ox, oy), (ox + 26.0, oy),
            arrowstyle="-|>,head_length=0.48,head_width=0.30",
            mutation_scale=11.0, lw=1.45, color=COLOR_INK, shrinkA=0, shrinkB=0, zorder=5,
        )
    )
    ax_a.add_patch(
        patches.FancyArrowPatch(
            (ox, oy), (ox, oy + 26.0),
            arrowstyle="-|>,head_length=0.48,head_width=0.30",
            mutation_scale=11.0, lw=1.45, color=COLOR_INK, shrinkA=0, shrinkB=0, zorder=5,
        )
    )
    ax_a.text(ox + 28.5, oy, "x", fontsize=12.0, style="italic", fontweight="bold", color=COLOR_INK, ha="left", va="center", path_effects=WATER_HALO, zorder=6)
    ax_a.text(ox, oy + 28.5, "y", fontsize=12.0, style="italic", fontweight="bold", color=COLOR_INK, ha="center", va="bottom", path_effects=WATER_HALO, zorder=6)

    bx_a, by_a = 0.0, 27.0
    draw_boat(ax_a, bx_a, by_a, theta_deg=90.0)
    v_len_a = BOAT_SPEED * V_SCALE  # 36.0 m
    draw_vector(ax_a, bx_a, by_a, 0.0, v_len_a, color=COLOR_RESULT_V)
    ax_a.scatter([bx_a], [by_a], s=18, facecolor="#FFFFFF", edgecolor=COLOR_INK, lw=0.9, zorder=8)

    ax_a.plot([bx_a, bx_a + 18.0], [by_a, by_a], color="#64748B", lw=1.05, ls=":", zorder=4)
    ax_a.plot([bx_a + 6.5, bx_a + 6.5, bx_a], [by_a, by_a + 6.5, by_a + 6.5], color=COLOR_BOAT_V, lw=1.15, zorder=5)
    ax_a.text(bx_a + 8.5, by_a + 7.5, "θ = 90°", fontsize=12.4, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="bottom", path_effects=WATER_HALO, zorder=8)
    ax_a.text(bx_a + 5.8, by_a + v_len_a - 8.5, "v = V", fontsize=12.5, fontweight="bold", color=COLOR_RESULT_V, ha="left", va="center", path_effects=WATER_HALO, zorder=8)


def draw_panel_no_correction(ax_b: plt.Axes) -> None:
    """Render No heading correction panel content (Figure 3B)."""
    draw_current_arrows(ax_b)

    ax_b.plot([0.0, 0.0], [0.0, RIVER_WIDTH], color=COLOR_INTENDED, lw=1.3, ls="--", zorder=2.5)
    ax_b.plot([0.0, DX_UNCORRECTED], [0.0, RIVER_WIDTH], color=COLOR_INK, lw=2.1, ls="--", zorder=3.5)

    draw_point_marker(ax_b, 0.0, 0.0, color=COLOR_INK)
    draw_point_marker(ax_b, 0.0, RIVER_WIDTH, color=COLOR_INK)
    draw_point_marker(ax_b, DX_UNCORRECTED, RIVER_WIDTH, color=COLOR_BOAT_V)

    ax_b.text(0.0, -3.2, "A", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="top")
    ax_b.text(-3.8, 82.4, "B", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="right", va="bottom")
    ax_b.text(DX_UNCORRECTED + 3.8, 82.4, "C", fontsize=12.5, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="bottom")

    dim_y_b = 85.4
    ax_b.plot([0.0, DX_UNCORRECTED], [dim_y_b, dim_y_b], color="#64748B", lw=1.25, zorder=3)
    ax_b.plot([0.0, 0.0], [dim_y_b - 2.1, dim_y_b + 2.1], color="#64748B", lw=1.25, zorder=3)
    ax_b.plot([DX_UNCORRECTED, DX_UNCORRECTED], [dim_y_b - 2.1, dim_y_b + 2.1], color="#64748B", lw=1.25, zorder=3)
    ax_b.text(
        DX_UNCORRECTED / 2.0,
        dim_y_b + 2.3,
        "Δx = 53.3 m",
        fontsize=13.0,
        fontweight="bold",
        color=SLATE,
        ha="center",
        va="bottom",
        path_effects=WHITE_HALO,
        zorder=5,
    )

    t_pos_b = 18.0
    bx_b = CURRENT_SPEED * t_pos_b
    by_b = BOAT_SPEED * t_pos_b
    draw_boat(ax_b, bx_b, by_b, theta_deg=90.0)

    ux_b = CURRENT_SPEED * V_SCALE  # 24.0 m
    vy_b = BOAT_SPEED * V_SCALE     # 36.0 m

    ax_b.plot([bx_b, bx_b + ux_b], [by_b + vy_b, by_b + vy_b], color="#94A3B8", lw=1.15, ls=":", zorder=4)
    ax_b.plot([bx_b + ux_b, bx_b + ux_b], [by_b, by_b + vy_b], color="#94A3B8", lw=1.15, ls=":", zorder=4)

    draw_vector(ax_b, bx_b, by_b, ux_b, 0.0, color=COLOR_CURRENT)
    draw_vector(ax_b, bx_b, by_b, 0.0, vy_b, color=COLOR_BOAT_V)
    draw_vector(ax_b, bx_b, by_b, ux_b, vy_b, color=COLOR_RESULT_V)
    ax_b.scatter([bx_b], [by_b], s=18, facecolor="#FFFFFF", edgecolor=COLOR_INK, lw=0.9, zorder=8)

    ax_b.text(bx_b - 4.2, by_b + vy_b - 7.5, "V", fontsize=12.5, fontweight="bold", color=COLOR_BOAT_V, ha="right", va="center", path_effects=WATER_HALO, zorder=8)
    ax_b.text(bx_b + ux_b * 0.72, by_b - 3.8, "u", fontsize=12.5, fontweight="bold", color=COLOR_CURRENT, ha="center", va="top", path_effects=WATER_HALO, zorder=8)
    ax_b.text(bx_b + ux_b + 3.6, by_b + vy_b - 10.5, "v", fontsize=12.5, fontweight="bold", color=COLOR_RESULT_V, ha="left", va="center", path_effects=WATER_HALO, zorder=8)

    ax_b.plot([bx_b + 6.2, bx_b + 6.2, bx_b], [by_b, by_b + 6.2, by_b + 6.2], color=COLOR_BOAT_V, lw=1.15, zorder=5)
    ax_b.plot([bx_b + 3.5, bx_b + 6.5], [by_b, by_b - 11.5], color=COLOR_BOAT_V, lw=1.0, ls=":", zorder=5)
    ax_b.text(bx_b + 4.5, by_b - 15.5, "θ = 90°", fontsize=12.4, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="center", path_effects=WATER_HALO, zorder=8)


def draw_panel_constant_upstream(ax_c: plt.Axes) -> None:
    """Render Constant upstream heading panel content (Figure 4A)."""
    draw_bank_labels(ax_c)
    draw_current_arrows(ax_c)

    ax_c.plot([0.0, 0.0], [0.0, RIVER_WIDTH], color=COLOR_INK, lw=2.1, ls="--", zorder=3.5)
    draw_point_marker(ax_c, 0.0, 0.0)
    draw_point_marker(ax_c, 0.0, RIVER_WIDTH)
    ax_c.text(0.0, -3.2, "A", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="top")
    ax_c.text(0.0, 82.6, "B", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="bottom")

    bx_c, by_c = 0.0, 27.0
    draw_boat(ax_c, bx_c, by_c, theta_deg=THETA_COMP_DEG)

    ux_c = CURRENT_SPEED * V_SCALE        # +24.0 m
    vx_boat_c = -CURRENT_SPEED * V_SCALE  # -24.0 m
    vy_res_c = VY_COMP * V_SCALE          # +26.833 m

    ax_c.plot([bx_c + vx_boat_c, bx_c], [by_c + vy_res_c, by_c + vy_res_c], color="#94A3B8", lw=1.15, ls=":", zorder=4)
    ax_c.plot([bx_c + vx_boat_c, bx_c + vx_boat_c], [by_c, by_c + vy_res_c], color="#94A3B8", lw=1.15, ls=":", zorder=4)
    ax_c.plot([bx_c + vx_boat_c, bx_c], [by_c, by_c], color="#94A3B8", lw=1.05, ls=":", zorder=4)

    draw_vector(ax_c, bx_c, by_c, ux_c, 0.0, color=COLOR_CURRENT)
    draw_vector(ax_c, bx_c, by_c, vx_boat_c, vy_res_c, color=COLOR_BOAT_V)
    draw_vector(ax_c, bx_c, by_c, 0.0, vy_res_c, color=COLOR_RESULT_V)
    ax_c.scatter([bx_c], [by_c], s=18, facecolor="#FFFFFF", edgecolor=COLOR_INK, lw=0.9, zorder=8)

    arc_r = 12.2
    arc_angles = np.linspace(0.0, THETA_COMP_RAD, 80)
    arc_x = bx_c + arc_r * np.cos(arc_angles)
    arc_y = by_c + arc_r * np.sin(arc_angles)
    ax_c.plot(arc_x[:-3], arc_y[:-3], color=COLOR_BOAT_V, lw=1.55, zorder=7.2)
    ax_c.add_patch(
        patches.FancyArrowPatch(
            (arc_x[-6], arc_y[-6]),
            (arc_x[-1], arc_y[-1]),
            arrowstyle="-|>,head_length=0.38,head_width=0.24",
            mutation_scale=9.5,
            lw=1.4,
            color=COLOR_BOAT_V,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=7.3,
        )
    )
    ax_c.text(bx_c + 14.5, by_c + 11.5, "θ = 131.8°", fontsize=12.4, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="bottom", path_effects=WATER_HALO, zorder=8.5)

    ax_c.text(bx_c + ux_c / 2.0 + 1.5, by_c - 4.5, "u", fontsize=12.5, fontweight="bold", color=COLOR_CURRENT, ha="center", va="top", path_effects=WATER_HALO, zorder=8)
    ax_c.text(bx_c + vx_boat_c - 1.5, by_c + vy_res_c + 3.2, "V", fontsize=12.5, fontweight="bold", color=COLOR_BOAT_V, ha="right", va="bottom", path_effects=WATER_HALO, zorder=8)
    ax_c.text(bx_c + 4.2, by_c + vy_res_c + 3.2, "v", fontsize=12.5, fontweight="bold", color=COLOR_RESULT_V, ha="left", va="bottom", path_effects=WATER_HALO, zorder=8)


def draw_panel_variable_heading(ax_d: plt.Axes) -> None:
    """Render Variable heading panel content (Figure 4B)."""
    draw_current_arrows(ax_d)

    ax_d.plot([0.0, 0.0], [0.0, RIVER_WIDTH], color=COLOR_INTENDED, lw=1.3, ls="--", zorder=2.5)
    ax_d.plot([0.0, P_X, 0.0], [0.0, P_Y, RIVER_WIDTH], color=COLOR_INK, lw=2.1, ls="--", solid_joinstyle="round", zorder=3.5)

    draw_point_marker(ax_d, 0.0, 0.0, color=COLOR_INK)
    draw_point_marker(ax_d, 0.0, RIVER_WIDTH, color=COLOR_INK)
    draw_point_marker(ax_d, P_X, P_Y, color=COLOR_BOAT_V, size=56.0)

    ax_d.text(0.0, -3.2, "A", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="top")
    ax_d.text(0.0, 82.6, "B", fontsize=12.5, fontweight="bold", color=COLOR_INK, ha="center", va="bottom")
    ax_d.text(P_X + 5.5, P_Y, "P", fontsize=12.5, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="center", path_effects=WATER_HALO, zorder=9)

    b1x, b1y = P_X * 0.5, P_Y * 0.5
    draw_boat(ax_d, b1x, b1y, theta_deg=90.0)
    ax_d.plot([b1x, b1x + 12.0], [b1y, b1y], color="#64748B", lw=0.95, ls=":", zorder=4)
    ax_d.plot([b1x + 5.0, b1x + 5.0, b1x], [b1y, b1y + 5.0, b1y + 5.0], color=COLOR_BOAT_V, lw=1.05, zorder=5)
    ax_d.text(b1x + 14.5, b1y - 1.0, "θ₁ = 90°", fontsize=11.8, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="center", path_effects=WATER_HALO, zorder=8)

    dt2 = 28.0
    b2x = P_X + (CURRENT_SPEED + VX_REL2) * dt2  # 7.733 m
    b2y = P_Y + VY_REL2 * dt2                    # 45.2 m
    draw_boat(ax_d, b2x, b2y, theta_deg=THETA2_DEG)

    ux_d = CURRENT_SPEED * V_SCALE  # +24.0 m
    vx_boat_d = VX_REL2 * V_SCALE   # -28.8 m
    vy_res_d = VY_REL2 * V_SCALE    # +21.6 m
    vx_res_d = ux_d + vx_boat_d     # -4.8 m

    ax_d.plot([b2x + vx_boat_d, b2x + vx_res_d], [b2y + vy_res_d, b2y + vy_res_d], color="#94A3B8", lw=1.15, ls=":", zorder=4)
    ax_d.plot([b2x + ux_d, b2x + vx_res_d], [b2y, b2y + vy_res_d], color="#94A3B8", lw=1.15, ls=":", zorder=4)

    draw_vector(ax_d, b2x, b2y, ux_d, 0.0, color=COLOR_CURRENT)
    draw_vector(ax_d, b2x, b2y, vx_boat_d, vy_res_d, color=COLOR_BOAT_V)
    draw_vector(ax_d, b2x, b2y, vx_res_d, vy_res_d, color=COLOR_RESULT_V)
    ax_d.scatter([b2x], [b2y], s=18, facecolor="#FFFFFF", edgecolor=COLOR_INK, lw=0.9, zorder=8)

    arc2_r = 11.2
    arc2_angles = np.linspace(0.0, THETA2_RAD, 80)
    arc2_x = b2x + arc2_r * np.cos(arc2_angles)
    arc2_y = b2y + arc2_r * np.sin(arc2_angles)
    ax_d.plot(arc2_x[:-3], arc2_y[:-3], color=COLOR_BOAT_V, lw=1.50, zorder=7.2)
    ax_d.add_patch(
        patches.FancyArrowPatch(
            (arc2_x[-6], arc2_y[-6]),
            (arc2_x[-1], arc2_y[-1]),
            arrowstyle="-|>,head_length=0.38,head_width=0.24",
            mutation_scale=9.5,
            lw=1.35,
            color=COLOR_BOAT_V,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=7.3,
        )
    )
    ax_d.text(b2x + 14.5, b2y + 10.5, "θ₂ = 143.1°", fontsize=11.8, fontweight="bold", color=COLOR_BOAT_V, ha="left", va="bottom", path_effects=WATER_HALO, zorder=8.5)

    ax_d.text(b2x + ux_d / 2.0 + 1.5, b2y - 4.2, "u", fontsize=12.5, fontweight="bold", color=COLOR_CURRENT, ha="center", va="top", path_effects=WATER_HALO, zorder=8)
    ax_d.text(b2x + vx_boat_d - 2.0, b2y + vy_res_d + 2.6, "V", fontsize=12.5, fontweight="bold", color=COLOR_BOAT_V, ha="right", va="bottom", path_effects=WATER_HALO, zorder=8)
    ax_d.text(b2x + vx_res_d + 2.8, b2y + vy_res_d + 2.6, "v", fontsize=12.5, fontweight="bold", color=COLOR_RESULT_V, ha="left", va="bottom", path_effects=WATER_HALO, zorder=8)


def render_two_panel_figure(
    main_title: str,
    main_subtitle: str,
    panels_spec: list[dict],
    png_path: Path,
    svg_path: Path,
    dpi: int = 300,
) -> None:
    """Compose and render a 2-panel side-by-side figure with identical card geometry & legend."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    fig_w, fig_h = 10.0, 6.10
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, fig_w)
    ax_bg.set_ylim(0.0, fig_h)
    ax_bg.axis("off")

    # Global Header
    t_main = ax_bg.text(
        5.0,
        5.84,
        main_title,
        fontsize=18.2,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub = ax_bg.text(
        5.0,
        5.52,
        main_subtitle,
        fontsize=15.6,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )

    # 1 x 2 Card Layout Geometry (wider vertical gap between river plot and summary pill)
    margin_x = 0.14
    gap_x = 0.16
    card_w = (fig_w - 2.0 * margin_x - gap_x) / 2.0  # 4.78 in

    leg_y = 0.08
    leg_h = 0.64
    card_y = 0.84
    card_h = 4.44  # top = 5.28 in
    hbar_h = 0.76
    badge_r = 0.140

    ax_h = 2.40
    ax_w = 4.267  # 4.267 / 2.40 = 1.7779 = 192 / 108

    checked_texts: list[tuple[str, plt.Text, float, float]] = [
        ("Main title", t_main, 0.0, fig_w),
    ]

    for col_idx, spec in enumerate(panels_spec):
        px = margin_x + col_idx * (card_w + gap_x)
        py = card_y

        # Card body
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py),
                card_w,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.15,
                zorder=1,
            )
        )
        # Card header strip
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py + card_h - hbar_h),
                card_w,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=spec["tint"],
                edgecolor=spec["border"],
                linewidth=1.05,
                zorder=2,
            )
        )

        # Circular badge + bold title + italic subtitle
        y_top = py + card_h
        badge_cx = px + 0.23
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
            fontsize=12.8,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        t_title = ax_bg.text(
            badge_cx + badge_r + 0.085,
            title_y,
            spec["title"],
            fontsize=14.2,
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
            fontsize=14.8,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"{spec['letter']} title", t_title, px, px + card_w))
        checked_texts.append((f"{spec['letter']} subtitle", t_sub, px, px + card_w))

        # River axes (shifted up cleanly to leave breathing room above the summary pill)
        ax_x = px + (card_w - ax_w) / 2.0
        ax_y = py + 1.24
        ax = fig.add_axes(
            [ax_x / fig_w, ax_y / fig_h, ax_w / fig_w, ax_h / fig_h],
            zorder=3,
        )
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        draw_river_base(ax, XLIM)
        spec["draw_fn"](ax)

        # Quantitative summary pill at bottom of card
        box_w = 4.60
        box_h = 0.98
        box_x = px + (card_w - box_w) / 2.0
        box_y = py + 0.08
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (box_x, box_y),
                box_w,
                box_h,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor=spec["tint"],
                edgecolor=spec["border"],
                linewidth=1.0,
                zorder=2,
            )
        )
        cx = px + card_w / 2.0
        ax_bg.text(
            cx,
            box_y + 0.765,
            spec["time"],
            fontsize=15.4,
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            zorder=4,
        )
        t_out = ax_bg.text(
            cx,
            box_y + 0.455,
            spec["outcome"],
            fontsize=14.2,
            fontweight="bold",
            color=spec["outcome_color"],
            ha="center",
            va="center",
            zorder=4,
        )
        t_det = ax_bg.text(
            cx,
            box_y + 0.170,
            spec["detail"],
            fontsize=13.4,
            style="italic",
            color=SLATE,
            ha="center",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"{spec['letter']} outcome", t_out, box_x, box_x + box_w))
        checked_texts.append((f"{spec['letter']} detail", t_det, box_x, box_x + box_w))

    # Shared Bottom Legend Bar (identical to previous Figure 3)
    leg_x = margin_x
    leg_w = fig_w - 2.0 * margin_x
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (leg_x, leg_y),
            leg_w,
            leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.05,
            zorder=1,
        )
    )

    row1_ly = leg_y + 0.455
    row2_ly = leg_y + 0.185
    col1_x = 1.65
    col2_x = 5.45

    legend_items = [
        ("arrow", COLOR_CURRENT, "Current velocity (u)", col1_x, row1_ly),
        ("arrow", COLOR_BOAT_V, "Velocity relative to water (V)", col2_x, row1_ly),
        ("arrow", COLOR_RESULT_V, "Resulting velocity (v)", col1_x, row2_ly),
        ("dashed", COLOR_INK, "Trajectory", col2_x, row2_ly),
    ]
    for kind, col, label, anchor_x, ly in legend_items:
        sx0 = anchor_x
        sx1 = anchor_x + 0.42
        if kind == "arrow":
            ax_bg.add_patch(
                patches.FancyArrowPatch(
                    (sx0, ly),
                    (sx1, ly),
                    arrowstyle="-|>,head_length=0.50,head_width=0.30",
                    mutation_scale=12.5,
                    lw=2.5,
                    color=col,
                    shrinkA=0.0,
                    shrinkB=0.0,
                    zorder=4,
                )
            )
        else:
            ax_bg.add_line(
                Line2D(
                    [sx0, sx1],
                    [ly, ly],
                    color=col,
                    lw=2.3,
                    ls="--",
                    zorder=4,
                )
            )
        ax_bg.text(
            sx1 + 0.12,
            ly - 0.005,
            label,
            fontsize=12.4,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )

    # Programmatic horizontal fit verification
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_bg = ax_bg.transData.inverted()
    print(f"=== {png_path.name} ===")
    for name, txt, box_left, box_right in checked_texts:
        bb = txt.get_window_extent(renderer=renderer)
        (x0, _), (x1, _) = inv_bg.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        pad_l = x0 - box_left
        pad_r = box_right - x1
        print(f"  [FIT] {name:12s}: left_pad={pad_l:.3f} in, right_pad={pad_r:.3f} in")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(fig_w * dpi)} x {int(fig_h * dpi)} px @ {dpi} dpi)")


def create_all() -> None:
    """Render both split figures: Figure 3 (panels A & B) and Figure 4 (panels A & B)."""
    fig3_panels = [
        {
            "letter": "A",
            "title": "Still water",
            "subtitle": "No current (U = 0 m/s)",
            "accent": COLOR_RESULT_V,
            "tint": "#EDF7F6",
            "border": "#A3D9D3",
            "time": "53.3 s",
            "outcome": "Reaches destination B",
            "detail": "Reference crossing time",
            "outcome_color": COLOR_RESULT_V,
            "draw_fn": draw_panel_still_water,
        },
        {
            "letter": "B",
            "title": "No heading correction",
            "subtitle": "Uniform current (U = 1 m/s)",
            "accent": COLOR_BOAT_V,
            "tint": "#FDF3F2",
            "border": "#F0B9B3",
            "time": "53.3 s",
            "outcome": "Misses destination B",
            "detail": "53.3 m downstream of B",
            "outcome_color": COLOR_BOAT_V,
            "draw_fn": draw_panel_no_correction,
        },
    ]
    render_two_panel_figure(
        main_title="Crossing in Still Water and in a Uniform Longitudinal Current",
        main_subtitle="L = 80 m   ·   V = 1.5 m/s   ·   Uniform current U = 1 m/s (Panel B)",
        panels_spec=fig3_panels,
        png_path=FIG3_PNG,
        svg_path=FIG3_SVG,
    )

    fig4_panels = [
        {
            "letter": "A",
            "title": "Constant upstream heading",
            "subtitle": "Uniform current (U = 1 m/s)",
            "accent": COLOR_CURRENT,
            "tint": "#EDF5FC",
            "border": "#A8CEEE",
            "time": "71.6 s",
            "outcome": "Reaches destination B",
            "detail": "34% longer than in still water",
            "outcome_color": COLOR_RESULT_V,
            "draw_fn": draw_panel_constant_upstream,
        },
        {
            "letter": "B",
            "title": "Variable heading",
            "subtitle": "Uniform current (U = 1 m/s)",
            "accent": COLOR_BOAT_V,
            "tint": "#FDF3F2",
            "border": "#F0B9B3",
            "time": "80.0 s",
            "outcome": "Reaches destination B",
            "detail": "11.8% longer than in panel A",
            "outcome_color": COLOR_RESULT_V,
            "draw_fn": draw_panel_variable_heading,
        },
    ]
    render_two_panel_figure(
        main_title="Comparing Navigation Strategies in a Uniform Longitudinal Current",
        main_subtitle="L = 80 m   ·   V = 1.5 m/s   ·   Uniform current U = 1 m/s",
        panels_spec=fig4_panels,
        png_path=FIG4_PNG,
        svg_path=FIG4_SVG,
    )


if __name__ == "__main__":
    create_all()
