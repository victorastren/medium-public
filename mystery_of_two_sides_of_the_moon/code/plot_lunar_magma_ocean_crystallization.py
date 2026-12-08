#!/usr/bin/env python3
"""
plot_lunar_magma_ocean_crystallization.py

Generates Figure 3 ("Lunar Magma Ocean Crystallization") for the section
"The early evolution of the Moon":
  - Panels A-D (2 x 2 grid of identical-diameter schematic lunar cross sections):
      A. Lunar magma ocean: Initial molten silicate state (~4.5 Ga) with small
         iron-rich metallic core and convective circulation.
      B. Mantle formation: Early sequential crystallization and gravitational
         settling of dense olivine and orthopyroxene crystals
         (rho_crystals > rho_magma).
      C. Crust formation: Flotation of buoyant calcium-rich plagioclase
         crystals after ~70-80% crystallization (rho_plagioclase < rho_magma)
         forming the primordial anorthositic crust.
      D. Late-stage differentiation: Predominantly solidified mantle and late
         cumulates, anorthositic crust, and sub-crustal KREEP-rich residual
         melt (~99% crystallization, ~4.43 Ga; Dauphas et al., 2025).
  - Panel E (quantitative enrichment curve):
      Idealized incompatible-element enrichment C_liquid / C_0 = 1 / (1 - f)
      on a logarithmic vertical scale (2x at 50%, 4x at 75%, 10x at 90%,
      100x at 99% solidified).
  - Companion composition key & KREEP explanatory card.

Matches the 15.6 in publication typography and visual hierarchy of Figures 1
and 2, with landscape aspect ratio (15.6 x 12.5 in, W/H = 1.25) for Medium
click-to-zoom compatibility.

Output:
  - images/fig03_lunar_magma_ocean_crystallization.png (250 dpi)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("code", "scripts") else SCRIPT_DIR
OUTPUT_FIG03_PNG = PROJECT_DIR / "images" / "fig03_lunar_magma_ocean_crystallization.png"

# Editorial & typography color tokens matching Figures 1 & 2
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
DARK_SLATE = "#1E293B"
SLATE = "#334155"
MUTED_SLATE = "#475569"
LIMB_COLOR = "#334155"
GRID_COLOR = "#E2E8F0"

# Scientific material composition palette (material state/composition, not temperature)
COL_CORE = "#374151"          # Iron-rich metallic core (charcoal slate)
COL_MAGMA = "#EFA34F"         # Molten silicates (lunar magma ocean)
COL_MANTLE = "#98C1AB"        # Solidified olivine + pyroxene mantle (light celadon sage)
COL_DENSE_XTAL = "#15803D"    # Settling dense crystals (vivid emerald/peridot green)
COL_CRUST = "#E9E5D6"         # Anorthositic plagioclase crust
COL_KREEP = "#AE5279"         # KREEP-rich residual melt


# =============================================================================
# Quantitative Enrichment Model
# =============================================================================


def ideal_incompatible_enrichment(f_crystallized: np.ndarray | float) -> np.ndarray | float:
    """
    Idealized mass-conservation enrichment factor C_liquid / C_0 = 1 / (1 - f)
    for a perfectly incompatible trace element (partition coefficient D = 0)
    as a function of crystallized mass fraction f in [0, 1).
    """
    f_arr = np.asarray(f_crystallized, dtype=np.float64)
    if np.any((f_arr < 0.0) | (f_arr >= 1.0)):
        raise ValueError("Crystallized mass fraction f must satisfy 0 <= f < 1.")
    res = 1.0 / (1.0 - f_arr)
    return float(res) if np.ndim(f_crystallized) == 0 else res


# =============================================================================
# Schematic Drawing Primitives
# =============================================================================


def add_cross_section_leader(
    ax: plt.Axes,
    xy_anchor: tuple[float, float],
    xy_text: tuple[float, float],
    text: str,
    ha: str,
    va: str = "center",
    elbow: tuple[float, float] | None = None,
    fontsize: float = 19.6,
    show_dot: bool = True,
) -> None:
    """Draw a delicate two-tone leader line to an outside-limb schematic label."""
    x0, y0 = xy_anchor
    xt, yt = xy_text

    if show_dot:
        ax.plot(
            [x0],
            [y0],
            marker="o",
            markersize=3.8,
            markerfacecolor=NAVY,
            markeredgecolor=BG_WHITE,
            markeredgewidth=0.95,
            clip_on=False,
            zorder=10,
        )

    if elbow is not None:
        xs = [x0, elbow[0], xt]
        ys = [y0, elbow[1], yt]
    else:
        xs = [x0, xt]
        ys = [y0, yt]

    line = ax.plot(
        xs,
        ys,
        color=DARK_SLATE,
        linewidth=1.25,
        solid_capstyle="round",
        clip_on=False,
        zorder=9,
    )[0]
    line.set_path_effects(
        [pe.withStroke(linewidth=2.6, foreground=BG_WHITE, alpha=0.86)]
    )

    pad_x = 0.046 if ha == "left" else -0.046
    ax.text(
        xt + pad_x,
        yt,
        text,
        fontsize=fontsize,
        fontweight="bold",
        color=DARK_SLATE,
        ha=ha,
        va=va,
        linespacing=1.14,
        clip_on=False,
        zorder=11,
    )


def draw_euhedral_crystal(
    ax: plt.Axes,
    cx: float,
    cy: float,
    angle_rad: float,
    size: float,
    facecolor: str,
    edgecolor: str,
    shape: str = "diamond",
    zorder: int = 6,
) -> None:
    """Draw an angular mineral crystal oriented along radial angle_rad."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    if shape == "diamond":
        # Elongated euhedral olivine/orthopyroxene diamond
        pts = np.array(
            [
                [1.15 * size, 0.0],
                [0.0, 0.78 * size],
                [-1.15 * size, 0.0],
                [0.0, -0.78 * size],
            ]
        )
    else:
        # Tabular plagioclase lath/rhomb tangential to shell
        pts = np.array(
            [
                [0.62 * size, -1.05 * size],
                [0.62 * size, 1.05 * size],
                [-0.62 * size, 0.85 * size],
                [-0.62 * size, -0.85 * size],
            ]
        )

    world = pts @ rot.T + np.array([cx, cy])
    poly = patches.Polygon(
        world,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.05,
        zorder=zorder,
    )
    ax.add_patch(poly)


def draw_radial_motion_arrow(
    ax: plt.Axes,
    angle_deg: float,
    r_start: float,
    r_end: float,
    color: str = DARK_SLATE,
    zorder: int = 7,
) -> None:
    """Draw a clean radial motion arrow (inward for settling, outward for flotation)."""
    ang = math.radians(angle_deg)
    x0, y0 = r_start * math.cos(ang), r_start * math.sin(ang)
    x1, y1 = r_end * math.cos(ang), r_end * math.sin(ang)
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="->,head_width=4.6,head_length=5.2",
        color=color,
        linewidth=1.85,
        zorder=zorder,
    )
    arr.set_path_effects([pe.withStroke(linewidth=3.0, foreground=BG_WHITE, alpha=0.78)])
    ax.add_patch(arr)


def add_stage_pill(
    ax_bg: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    line1: str,
    line2: str | None = None,
    bg_color: str = BG_WHITE,
    border_color: str = "#CBD5E1",
    line1_color: str = NAVY,
    line2_color: str = DARK_SLATE,
    line1_fs: float = 22.6,
    line2_fs: float = 21.4,
) -> None:
    """Add a spacious rounded physical/chronological badge inside a stage card."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (cx - w / 2.0, cy - h / 2.0),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor=bg_color,
            edgecolor=border_color,
            linewidth=1.35,
            zorder=4,
        )
    )
    if line2 is None:
        ax_bg.text(
            cx,
            cy,
            line1,
            fontsize=line1_fs,
            fontweight="bold",
            color=line1_color,
            ha="center",
            va="center",
            zorder=5,
        )
    else:
        ax_bg.text(
            cx,
            cy + h * 0.275,
            line1,
            fontsize=line1_fs,
            fontweight="bold",
            color=line1_color,
            ha="center",
            va="center",
            zorder=5,
        )
        ax_bg.text(
            cx,
            cy - h * 0.265,
            line2,
            fontsize=line2_fs,
            style="italic",
            color=line2_color,
            ha="center",
            va="center",
            zorder=5,
        )


# =============================================================================
# Main Figure Builder
# =============================================================================


def create_figure(
    png_path: Path = OUTPUT_FIG03_PNG,
    dpi: int = 250,
) -> None:
    """Compose and render Figure 3 to PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 1.25,
        }
    )

    fig_w, fig_h = 17.6, 14.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # 1. Global Title & Subtitle scaled proportionally for 17.2 in canvas
    fig.text(
        0.50,
        0.969,
        "Lunar Magma Ocean Crystallization",
        fontsize=31.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.931,
        "Formation of the lunar mantle, crust, and KREEP-rich residual material",
        fontsize=25.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    # Canonical badge geometry matching Figure 4
    r_x = 0.0145
    r_y = r_x * (fig_w / fig_h)

    def draw_card_frame(
        px: float,
        py: float,
        pw: float,
        ph: float,
        hbar_h: float,
        letter: str | None,
        title: str,
        subtitle: str | None,
        acc_col: str,
        bg_tint: str,
        bdr_col: str,
    ) -> None:
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py),
                pw,
                ph,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py + ph - hbar_h),
                pw,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                facecolor=bg_tint,
                edgecolor=bdr_col,
                linewidth=1.25,
                zorder=2,
            )
        )

        y_top = py + ph
        badge_mid_y = y_top - hbar_h / 2.0

        if letter is not None and subtitle is not None:
            badge_x = px + 0.024
            title_y = badge_mid_y + 0.0185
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
                title_y - 0.0005,
                letter,
                fontsize=21.4,
                fontweight="bold",
                color=BG_WHITE,
                ha="center",
                va="center",
                zorder=4,
            )
            ax_bg.text(
                badge_x + r_x + 0.0115,
                title_y,
                title,
                fontsize=24.8,
                fontweight="bold",
                color=NAVY,
                ha="left",
                va="center",
                zorder=4,
            )
            ax_bg.text(
                px + 0.015,
                badge_mid_y - 0.0205,
                subtitle,
                fontsize=24.2,
                style="italic",
                color=SLATE,
                ha="left",
                va="center",
                zorder=4,
            )
        else:
            ax_bg.text(
                px + 0.016,
                badge_mid_y,
                title,
                fontsize=23.6,
                fontweight="bold",
                color=NAVY,
                ha="left",
                va="center",
                zorder=4,
            )

    # =========================================================================
    # 2 x 2 Grid of Lunar Cross Sections (Panels A, B, C, D)
    # =========================================================================
    x_col1, x_col2 = 0.016, 0.516
    w_col = 0.468
    h_stage = 0.278
    hbar_stage = 0.075
    y_row1 = 0.628  # [0.628, 0.906]
    y_row2 = 0.338  # [0.338, 0.616]

    stage_specs = [
        (
            "A",
            x_col1,
            y_row1,
            "Lunar magma ocean",
            "Initial molten silicate state",
            "#B45309",
            "#FFFBEB",
            "#FDE68A",
        ),
        (
            "B",
            x_col2,
            y_row1,
            "Mantle formation",
            "Settling of olivine and pyroxene",
            COL_DENSE_XTAL,
            "#ECFDF5",
            "#A7F3D0",
        ),
        (
            "C",
            x_col1,
            y_row2,
            "Crust formation",
            "Onset of plagioclase flotation",
            "#0369A1",
            "#F0F9FF",
            "#BAE6FD",
        ),
        (
            "D",
            x_col2,
            y_row2,
            "Late-stage differentiation",
            "Incompatible-element enrichment",
            COL_KREEP,
            "#FDF2F8",
            "#FBCFE8",
        ),
    ]

    # Exact identical diameter for all 4 lunar cross-sections,
    # centered cleanly between taller 0.075 header bar and bottom stage pill
    extent_lim = 1.05
    ax_half_h = 0.061
    ax_half_w = ax_half_h * (fig_h / fig_w)
    r_core = 0.20

    stage_axes: dict[str, plt.Axes] = {}
    stage_centers: dict[str, tuple[float, float]] = {}

    for letter, px, py, title, subtitle, acc_col, bg_tint, bdr_col in stage_specs:
        draw_card_frame(
            px, py, w_col, h_stage, hbar_stage, letter, title, subtitle, acc_col, bg_tint, bdr_col
        )
        cx = px + w_col * 0.500
        cy = py + 0.136
        stage_centers[letter] = (cx, cy)

        ax_s = fig.add_axes(
            [cx - ax_half_w, cy - ax_half_h, 2.0 * ax_half_w, 2.0 * ax_half_h],
            zorder=3,
        )
        ax_s.set_xlim(-extent_lim, extent_lim)
        ax_s.set_ylim(-extent_lim, extent_lim)
        ax_s.set_aspect("equal")
        ax_s.axis("off")
        stage_axes[letter] = ax_s

    # Subtle stage progression arrows between A -> B and C -> D
    for y_row in (y_row1, y_row2):
        y_arr = y_row + 0.136
        arr = patches.FancyArrowPatch(
            (x_col1 + w_col + 0.004, y_arr),
            (x_col2 - 0.004, y_arr),
            arrowstyle="->,head_width=5.5,head_length=6.0",
            color="#64748B",
            linewidth=2.2,
            zorder=5,
        )
        ax_bg.add_patch(arr)

    # -------------------------------------------------------------------------
    # PANEL A: Lunar magma ocean (Initial molten state, ~4.5 Ga)
    # -------------------------------------------------------------------------
    ax_a = stage_axes["A"]
    ax_a.add_patch(
        patches.Circle((0, 0), 1.0, facecolor=COL_MAGMA, edgecolor=LIMB_COLOR, linewidth=1.6, zorder=2)
    )
    # Subtle curved convection streamlines inside the molten silicate ocean
    for ang_start, ang_end, rad_loop in [
        (32.0, 148.0, 0.62),
        (212.0, 328.0, 0.62),
    ]:
        thetas = np.radians(np.linspace(ang_start, ang_end, 80))
        r_wave = rad_loop + 0.055 * np.sin(3.0 * (thetas - thetas[0]))
        xs_c = r_wave * np.cos(thetas)
        ys_c = r_wave * np.sin(thetas)
        ax_a.plot(xs_c, ys_c, color="#9A3412", linewidth=1.55, alpha=0.72, zorder=4)
        # Arrowhead at end of convective arc
        ax_a.add_patch(
            patches.FancyArrowPatch(
                (xs_c[-4], ys_c[-4]),
                (xs_c[-1], ys_c[-1]),
                arrowstyle="->,head_width=3.6,head_length=4.2",
                color="#9A3412",
                linewidth=1.55,
                zorder=5,
            )
        )
    ax_a.add_patch(
        patches.Circle((0, 0), r_core, facecolor=COL_CORE, edgecolor="#1F2937", linewidth=1.2, zorder=6)
    )

    add_cross_section_leader(
        ax_a, (-0.70, 0.40), (-1.12, 0.52), "Molten\nsilicates", ha="right"
    )
    add_cross_section_leader(
        ax_a, (-0.52, -0.38), (-1.12, -0.46), "Convective\nmagma ocean", ha="right"
    )
    add_cross_section_leader(
        ax_a, (0.14, 0.08), (1.14, 0.20), "Metallic\ncore", ha="left", elbow=(0.68, 0.20)
    )
    add_stage_pill(
        ax_bg,
        cx=x_col1 + w_col * 0.500,
        cy=y_row1 + 0.036,
        w=0.270,
        h=0.058,
        line1="~4.5 Ga",
        line2="Initial state",
        bg_color="#FFFBEB",
        border_color="#FCD34D",
        line1_color="#92400E",
        line1_fs=22.8,
        line2_fs=21.4,
    )

    # -------------------------------------------------------------------------
    # PANEL B: Mantle formation (Olivine & orthopyroxene settling)
    # -------------------------------------------------------------------------
    ax_b = stage_axes["B"]
    r_mantle_b = 0.58
    ax_b.add_patch(
        patches.Circle((0, 0), 1.0, facecolor=COL_MAGMA, edgecolor=LIMB_COLOR, linewidth=1.6, zorder=2)
    )
    ax_b.add_patch(
        patches.Circle(
            (0, 0), r_mantle_b, facecolor=COL_MANTLE, edgecolor="#476659", linewidth=1.25, zorder=3
        )
    )
    ax_b.add_patch(
        patches.Circle((0, 0), r_core, facecolor=COL_CORE, edgecolor="#1F2937", linewidth=1.2, zorder=6)
    )

    # Settling angular olivine & orthopyroxene crystals + dedicated unobstructed arrow at 202 deg;
    # keep 48 deg open orange magma completely crystal-free for the "Residual magma" pointer!
    xtal_angles_b = [12.0, 92.0, 146.0, 238.0, 282.0, 326.0]
    for ang_d in xtal_angles_b:
        ang_r = math.radians(ang_d)
        rx = 0.875 * math.cos(ang_r)
        ry = 0.875 * math.sin(ang_r)
        draw_euhedral_crystal(
            ax_b, rx, ry, ang_r, size=0.082, facecolor=COL_DENSE_XTAL, edgecolor="#064E3B", shape="diamond"
        )
        draw_radial_motion_arrow(ax_b, ang_d, r_start=0.785, r_end=0.600, color=NAVY)
    draw_radial_motion_arrow(ax_b, 202.0, r_start=0.880, r_end=0.600, color=NAVY)

    # Touch outer vertex of the 146 deg emerald crystal (show_dot=False so green interior is 100% visible!)
    add_cross_section_leader(
        ax_b,
        (0.955 * math.cos(math.radians(146.0)), 0.955 * math.sin(math.radians(146.0))),
        (-1.12, 0.58),
        "Olivine &\northopyroxene",
        ha="right",
        show_dot=False,
    )
    add_cross_section_leader(
        ax_b,
        (0.745 * math.cos(math.radians(202.0)), 0.745 * math.sin(math.radians(202.0))),
        (-1.12, -0.46),
        "Gravitational\nsettling",
        ha="right",
        show_dot=False,
    )
    # Anchor squarely in crystal-free orange magma at 54 deg, r=0.80
    add_cross_section_leader(
        ax_b,
        (0.80 * math.cos(math.radians(54.0)), 0.80 * math.sin(math.radians(54.0))),
        (1.12, 0.58),
        "Residual\nmagma",
        ha="left",
        show_dot=True,
    )
    add_cross_section_leader(
        ax_b, (0.40, -0.22), (1.12, -0.44), "Growing\nmantle", ha="left", show_dot=True
    )
    add_stage_pill(
        ax_bg,
        cx=x_col2 + w_col * 0.500,
        cy=y_row1 + 0.036,
        w=0.310,
        h=0.058,
        line1=r"$\mathbf{\rho_{crystals} > \rho_{magma}}$",
        line2="Early crystallization",
        bg_color="#ECFDF5",
        border_color="#6EE7B7",
        line1_color="#064E3B",
        line1_fs=22.2,
        line2_fs=21.4,
    )

    # -------------------------------------------------------------------------
    # PANEL C: Crust formation (Onset of plagioclase flotation)
    # -------------------------------------------------------------------------
    ax_c = stage_axes["C"]
    r_crust_in_c = 0.920
    r_mantle_c = 0.69
    ax_c.add_patch(
        patches.Circle((0, 0), 1.0, facecolor=COL_CRUST, edgecolor=LIMB_COLOR, linewidth=1.6, zorder=2)
    )
    ax_c.add_patch(
        patches.Circle(
            (0, 0), r_crust_in_c, facecolor=COL_MAGMA, edgecolor="#94A3B8", linewidth=1.05, zorder=3
        )
    )
    ax_c.add_patch(
        patches.Circle(
            (0, 0), r_mantle_c, facecolor=COL_MANTLE, edgecolor="#476659", linewidth=1.25, zorder=4
        )
    )
    ax_c.add_patch(
        patches.Circle((0, 0), r_core, facecolor=COL_CORE, edgecolor="#1F2937", linewidth=1.2, zorder=6)
    )

    # Keep -45 deg to +36 deg wide open so "Residual magma" anchors in unobstructed orange melt
    xtal_angles_c = [38.0, 90.0, 146.0, 238.0, 276.0, 314.0]
    for ang_d in xtal_angles_c:
        ang_r = math.radians(ang_d)
        rx = 0.750 * math.cos(ang_r)
        ry = 0.750 * math.sin(ang_r)
        draw_euhedral_crystal(
            ax_c, rx, ry, ang_r, size=0.062, facecolor=COL_CRUST, edgecolor="#334155", shape="lath"
        )
        draw_radial_motion_arrow(ax_c, ang_d, r_start=0.795, r_end=0.918, color=NAVY)
    draw_radial_motion_arrow(ax_c, 202.0, r_start=0.725, r_end=0.918, color=NAVY)

    add_cross_section_leader(
        ax_c,
        (0.790 * math.cos(math.radians(146.0)), 0.790 * math.sin(math.radians(146.0))),
        (-1.12, 0.58),
        "Plagioclase\ncrystals",
        ha="right",
        show_dot=False,
    )
    add_cross_section_leader(
        ax_c,
        (0.825 * math.cos(math.radians(202.0)), 0.825 * math.sin(math.radians(202.0))),
        (-1.12, -0.46),
        "Crystal\nflotation",
        ha="right",
        show_dot=False,
    )
    # Exact radial midpoint of anorthositic crust (r = 0.960) at 60 deg
    add_cross_section_leader(
        ax_c,
        (0.960 * math.cos(math.radians(58.0)), 0.960 * math.sin(math.radians(58.0))),
        (1.12, 0.58),
        "Anorthositic\ncrust",
        ha="left",
        show_dot=True,
    )
    # Exact radial midpoint of orange residual magma (r = 0.805) in crystal-free sector (-16 deg)
    add_cross_section_leader(
        ax_c,
        (0.805 * math.cos(math.radians(-16.0)), 0.805 * math.sin(math.radians(-16.0))),
        (1.12, -0.44),
        "Residual\nmagma",
        ha="left",
        show_dot=True,
    )
    add_stage_pill(
        ax_bg,
        cx=x_col1 + w_col * 0.500,
        cy=y_row2 + 0.036,
        w=0.310,
        h=0.058,
        line1=r"$\mathbf{\rho_{plag} < \rho_{magma}}$",
        line2="~70–80% solidified",
        bg_color="#F0F9FF",
        border_color="#7DD3FC",
        line1_color="#0C4A6E",
        line1_fs=22.2,
        line2_fs=21.4,
    )

    # -------------------------------------------------------------------------
    # PANEL D: Late-stage differentiation (KREEP-rich residual melt, 99%)
    # -------------------------------------------------------------------------
    ax_d = stage_axes["D"]
    r_crust_in_d = 0.895
    r_kreep_in_d = 0.805

    ax_d.add_patch(
        patches.Circle((0, 0), 1.0, facecolor=COL_CRUST, edgecolor=LIMB_COLOR, linewidth=1.6, zorder=2)
    )
    ax_d.add_patch(
        patches.Circle(
            (0, 0), r_crust_in_d, facecolor=COL_KREEP, edgecolor="#702459", linewidth=1.05, zorder=3
        )
    )
    dot_angles = np.radians(np.linspace(15.0, 345.0, 12))
    r_mid_kreep = 0.5 * (r_crust_in_d + r_kreep_in_d)
    ax_d.scatter(
        r_mid_kreep * np.cos(dot_angles),
        r_mid_kreep * np.sin(dot_angles),
        s=13,
        facecolor="#FDF2F8",
        edgecolor="none",
        alpha=0.88,
        zorder=4,
    )
    ax_d.add_patch(
        patches.Circle(
            (0, 0), r_kreep_in_d, facecolor=COL_MANTLE, edgecolor="#476659", linewidth=1.15, zorder=5
        )
    )
    ax_d.add_patch(
        patches.Circle((0, 0), r_core, facecolor=COL_CORE, edgecolor="#1F2937", linewidth=1.2, zorder=6)
    )

    add_cross_section_leader(
        ax_d, (-0.80, 0.54), (-1.12, 0.58), "Anorthositic\ncrust", ha="right"
    )
    add_cross_section_leader(
        ax_d, (-0.76, -0.37), (-1.12, -0.46), "KREEP-rich\nresidual melt", ha="right"
    )
    add_cross_section_leader(
        ax_d, (0.50, 0.42), (1.12, 0.58), "Solidified\nmantle", ha="left"
    )
    add_cross_section_leader(
        ax_d, (0.12, -0.10), (1.12, -0.44), "Metallic\ncore", ha="left", elbow=(0.68, -0.44)
    )
    add_stage_pill(
        ax_bg,
        cx=x_col2 + w_col * 0.500,
        cy=y_row2 + 0.036,
        w=0.356,
        h=0.058,
        line1="99% solidified",
        line2="~4.43 Ga (isotopic estimate)",
        bg_color="#FDF2F8",
        border_color="#F9A8D4",
        line1_color="#831843",
        line1_fs=22.6,
        line2_fs=21.4,
    )

    # =========================================================================
    # BOTTOM ROW: Panel E (Enrichment Graph) + Composition & KREEP Card
    # =========================================================================
    y_bot = 0.014
    h_bot = 0.312
    hbar_bot = 0.075

    # ---- Left: Panel E Quantitative Enrichment Curve ----
    x_e, w_e = x_col1, w_col
    draw_card_frame(
        x_e,
        y_bot,
        w_e,
        h_bot,
        hbar_bot,
        "E",
        "Incompatible-element enrichment",
        "Idealized enrichment factor, 1 / (1 − f)",
        COL_KREEP,
        "#FDF2F8",
        "#FBCFE8",
    )

    ax_e = fig.add_axes([x_e + 0.104, y_bot + 0.062, w_e - 0.124, h_bot - hbar_bot - 0.078], zorder=3)
    ax_e.set_facecolor(BG_WHITE)
    ax_e.set_yscale("log")
    ax_e.grid(True, which="major", linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax_e.set_axisbelow(True)

    # Subtle shaded band for ~70-80% plagioclase crystallization onset
    ax_e.axvspan(70.0, 80.0, facecolor="#E0F2FE", alpha=0.65, zorder=1)
    ax_e.text(
        65.5,
        66.0,
        "Crust onset\n(70–80%)",
        fontsize=19.8,
        fontweight="bold",
        color="#0369A1",
        ha="center",
        va="center",
        linespacing=1.15,
        zorder=3,
    )

    f_grid = np.linspace(0.0, 0.99, 500)
    enr_grid = ideal_incompatible_enrichment(f_grid)
    ax_e.plot(
        100.0 * f_grid,
        enr_grid,
        color=COL_KREEP,
        linewidth=3.6,
        solid_capstyle="round",
        zorder=4,
    )

    # Highlighted benchmark points: 50% (2x), 75% (4x), 90% (10x), 99% (100x)
    benchmarks = [
        (50.0, 2.0, (-6.0, 13.0), "right"),
        (75.0, 4.0, (-6.0, 13.0), "right"),
        (90.0, 10.0, (-8.0, 12.0), "right"),
        (99.0, 100.0, (-3.0, 14.0), "center"),
    ]
    for f_pct, mult, offset_pts, ha_lbl in benchmarks:
        ax_e.scatter(
            [f_pct],
            [mult],
            s=110,
            facecolor=COL_KREEP,
            edgecolor=BG_WHITE,
            linewidth=2.0,
            clip_on=False,
            zorder=6,
        )
        ax_e.annotate(
            f"{int(mult)}×",
            xy=(f_pct, mult),
            xytext=offset_pts,
            textcoords="offset points",
            fontsize=19.4,
            fontweight="bold",
            color="#831843",
            ha=ha_lbl,
            va="center",
            zorder=7,
        )

    ax_e.set_xlim(0.0, 102.0)
    ax_e.set_ylim(0.85, 310.0)
    ax_e.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax_e.xaxis.set_major_formatter(FixedFormatter(["0%", "25%", "50%", "75%", "100%"]))
    ax_e.yaxis.set_major_locator(FixedLocator([1.0, 10.0, 100.0]))
    ax_e.yaxis.set_major_formatter(FixedFormatter(["1×", "10×", "100×"]))
    ax_e.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=10))
    ax_e.yaxis.set_minor_formatter(NullFormatter())

    ax_e.tick_params(axis="both", which="major", labelsize=18.8, labelcolor=DARK_SLATE, length=5.5, width=1.2, color="#94A3B8")
    ax_e.tick_params(axis="y", which="minor", length=3.2, width=0.9, color="#CBD5E1")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.spines["left"].set_color("#94A3B8")
    ax_e.spines["bottom"].set_color("#94A3B8")

    ax_e.set_xlabel(
        "Crystallized mass fraction, f",
        fontsize=20.8,
        fontweight="bold",
        color=SLATE,
        labelpad=8,
    )
    ax_e.set_ylabel(
        "Enrichment factor\n(log scale)",
        fontsize=19.8,
        fontweight="bold",
        color=SLATE,
        labelpad=6,
        linespacing=1.08,
        y=0.48,
    )

    # ---- Right: Materials & KREEP Reservoir Key ----
    x_k, w_k = x_col2, w_col
    draw_card_frame(
        x_k,
        y_bot,
        w_k,
        h_bot,
        0.054,
        None,
        "Materials & KREEP",
        None,
        "#334155",
        "#F1F5F9",
        "#CBD5E1",
    )
    ax_bg.text(
        x_k + w_k - 0.016,
        y_bot + h_bot - 0.027,
        "Panels A–D not to scale",
        fontsize=20.2,
        fontweight="bold",
        style="italic",
        color=DARK_SLATE,
        ha="right",
        va="center",
        zorder=4,
    )

    # 2x3 spacious material color swatches matching Figure 4 20.0 pt bold key
    swatches = [
        (COL_MAGMA, "Molten silicates"),
        (COL_MANTLE, "Solidified mantle"),
        (COL_DENSE_XTAL, "Dense crystals"),
        (COL_CRUST, "Anorthositic crust"),
        (COL_KREEP, "KREEP-rich melt"),
        (COL_CORE, "Metallic core"),
    ]
    sw_w, sw_h = 0.019, 0.020
    for idx, (scol, slbl) in enumerate(swatches):
        col_i = idx % 2
        row_i = idx // 2
        sx = x_k + 0.014 + col_i * 0.228
        sy = y_bot + 0.238 - row_i * 0.031
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (sx, sy - sw_h / 2.0),
                sw_w,
                sw_h,
                boxstyle="round,pad=0.0,rounding_size=0.004",
                facecolor=scol,
                edgecolor="#334155",
                linewidth=1.05,
                zorder=3,
            )
        )
        ax_bg.text(
            sx + sw_w + 0.008,
            sy,
            slbl,
            fontsize=19.8,
            fontweight="bold",
            color=DARK_SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

    # KREEP explanatory sub-box with enlarged 21.2-21.6 pt typography
    kb_x = x_k + 0.010
    kb_y = y_bot + 0.010
    kb_w = w_k - 0.020
    kb_h = 0.146
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (kb_x, kb_y),
            kb_w,
            kb_h,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor=BG_WHITE,
            edgecolor="#FBCFE8",
            linewidth=1.35,
            zorder=3,
        )
    )
    ax_bg.text(
        kb_x + 0.011,
        kb_y + kb_h * 0.855,
        "K: Potassium   ·   P: Phosphorus",
        fontsize=21.2,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    ax_bg.text(
        kb_x + 0.011,
        kb_y + kb_h * 0.615,
        "REE: Rare-earth elements",
        fontsize=21.2,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    ax_bg.text(
        kb_x + 0.011,
        kb_y + kb_h * 0.375,
        "Enriched in uranium (U) and thorium (Th)",
        fontsize=21.0,
        fontweight="bold",
        color="#9D174D",
        ha="left",
        va="center",
        zorder=4,
    )
    ax_bg.text(
        kb_x + 0.011,
        kb_y + kb_h * 0.135,
        "Radioactive decay of ⁴⁰K, U, and Th heats the interior.",
        fontsize=20.2,
        style="italic",
        color=DARK_SLATE,
        ha="left",
        va="center",
        zorder=4,
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(fig_w * dpi)} x {int(fig_h * dpi)} px, W/H = {fig_w/fig_h:.2f})")


if __name__ == "__main__":
    create_figure()
