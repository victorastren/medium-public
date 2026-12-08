#!/usr/bin/env python3
"""
plot_asymmetric_lunar_volcanism.py

Generates Figure 4 ("Physical Mechanisms of Asymmetric Lunar Volcanism") for
the section "Why volcanism favored the near side":
  - Panel A (Crustal thickness and magma ascent):
      Side-by-side schematic vertical cross sections of the near side
      (Oceanus Procellarum, ~30 km crust) and far side (highlands, ~70 km
      crust), illustrating negative buoyancy (rho_magma > rho_crust) and the
      buoyancy excess-pressure criterion Delta P_b ~ (rho_magma - rho_crust) g h.
  - Panel B (Radiogenic heating and partial melting):
      Two qualitative temperature diagrams at fixed pressure illustrating
      radiogenic heating (temperature increase across a fixed solidus) and
      chemical melting-point depression (solidus shifted left by KREEP),
      summarized by the partial-melting condition T > T_solidus.
  - Panel C (Impact-induced mantle redistribution):
      Three evolutionary lunar cross sections (C1: South Pole-Aitken impact;
      C2: Impact-induced solid-state mantle convection; C3: Preferential
      near-side enrichment) showing a proposed scenario based on numerical
      simulations (Jones et al., 2022) with diffuse thermal perturbation and
      gradual near-side KREEP accumulation over a few hundred million years.

Reuses the exact color palette, card framing, and typography hierarchy of
Figure 3 (17.6 x 14.6 in landscape, W/H = 1.21, 250 dpi PNG) for Medium
click-to-zoom compatibility.

Output:
  - images/fig04_asymmetric_lunar_volcanism.png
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
from matplotlib.path import Path as MplPath

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("code", "scripts") else SCRIPT_DIR
OUTPUT_FIG04_PNG = PROJECT_DIR / "images" / "fig04_asymmetric_lunar_volcanism.png"

# Editorial & typography color tokens identical to Figures 1-3
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
DARK_SLATE = "#1E293B"
SLATE = "#334155"
MUTED_SLATE = "#475569"
LIMB_COLOR = "#334155"

# Exact Figure 3 material composition palette + basaltic mare lava
COL_CORE = "#374151"          # Iron-rich metallic core
COL_MAGMA = "#EFA34F"         # Molten magma / thermal perturbation
COL_MANTLE = "#98C1AB"        # Solidified silicate mantle
COL_CRUST = "#E9E5D6"         # Anorthositic crust
COL_KREEP = "#AE5279"         # KREEP-rich material / solidus shift
COL_BASALT = "#854D27"        # Solidified mare basalt (warm volcanic brown, distinct from core)


# =============================================================================
# Physics Helpers (Quantitative Constants & Buoyancy Pressure Model)
# =============================================================================


def buoyancy_pressure_deficit_mpa(
    thickness_km: float | np.ndarray,
    delta_rho_kg_m3: float = 200.0,
    gravity_m_s2: float = 1.62,
) -> float | np.ndarray:
    """
    Estimate simplified hydrostatic negative-buoyancy pressure deficit (MPa):
        Delta P_b = (rho_magma - rho_crust) * g * h
    for constant densities and lunar gravity g = 1.62 m/s^2.
    """
    h_arr = np.asarray(thickness_km, dtype=np.float64)
    if np.any(h_arr < 0.0):
        raise ValueError("Crustal thickness must be non-negative.")
    dp_mpa = delta_rho_kg_m3 * gravity_m_s2 * (h_arr * 1.0e3) / 1.0e6
    return float(dp_mpa) if np.ndim(thickness_km) == 0 else dp_mpa


# =============================================================================
# Shared Card, Gradient & Leader-Line Helpers
# =============================================================================


def draw_panel_card(
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    letter: str,
    title: str,
    subtitle: str,
    acc_col: str,
    bg_tint: str,
    bdr_col: str,
    r_x: float,
    r_y: float,
) -> None:
    """Draw a rounded Figure 3-style panel card with identical badge and header typography."""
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

    badge_mid_y = py + ph - hbar_h / 2.0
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


def add_leader_label(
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
    """Draw a delicate two-tone leader line to an unobstructed schematic label."""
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
            zorder=12,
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
        zorder=11,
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
        zorder=13,
    )


def add_diffuse_thermal_glow(
    ax: plt.Axes,
    center: tuple[float, float],
    radius: float,
    clip_circle: patches.Circle,
    max_alpha: float = 0.72,
    n_px: int = 240,
    zorder: int = 4,
) -> None:
    """Render a smooth radial thermal-anomaly glow clipped inside clip_circle."""
    cx, cy = center
    xs = np.linspace(cx - radius, cx + radius, n_px)
    ys = np.linspace(cy - radius, cy + radius, n_px)
    xg, yg = np.meshgrid(xs, ys)
    r_norm = np.sqrt((xg - cx) ** 2 + (yg - cy) ** 2) / radius
    falloff = np.exp(-2.6 * r_norm ** 2) * np.clip(1.0 - r_norm ** 3, 0.0, 1.0)

    rgba = np.zeros((n_px, n_px, 4), dtype=np.float32)
    # RGB from COL_MAGMA (#EFA34F = 239, 163, 79) blended hotter at core
    rgba[..., 0] = 0.94
    rgba[..., 1] = 0.64 - 0.14 * falloff
    rgba[..., 2] = 0.31 - 0.12 * falloff
    rgba[..., 3] = (max_alpha * falloff).astype(np.float32)

    im = ax.imshow(
        rgba,
        extent=[cx - radius, cx + radius, cy - radius, cy + radius],
        origin="lower",
        interpolation="bilinear",
        zorder=zorder,
    )
    im.set_clip_path(clip_circle)


# =============================================================================
# Panel Builders
# =============================================================================


def build_panel_a(
    fig: plt.Figure,
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    r_x: float,
    r_y: float,
) -> None:
    """Build Panel A: Crustal thickness and magma ascent."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "A",
        "Crustal thickness and magma ascent",
        "Negative buoyancy of basaltic magma",
        SLATE,
        "#F1F5F9",
        "#CBD5E1",
        r_x,
        r_y,
    )

    body_top = py + ph - hbar_h

    # Two side-by-side vertical crustal columns shifted slightly left so "~70 km" clears the right border
    col_w = 0.178
    col_h = 0.145
    col_y = py + 0.138
    rock_center_frac = 0.39  # rock column [0.04, 0.74] is centered at x = 0.39 inside axes
    x_left_center = px + pw * 0.230
    x_right_center = px + pw * 0.672
    x_left_col = x_left_center - rock_center_frac * col_w
    x_right_col = x_right_center - rock_center_frac * col_w

    cols_cfg = [
        (
            "near",
            x_left_col,
            x_left_center,
            px + pw * 0.250,
            "Near side",
            "(Oceanus Procellarum)",
            "~30 km",
            0.56,  # crust bottom y (surface at 0.76 -> crust thickness 0.20)
            True,
            "Mare basalt",
            "Eruption favored",
            "Lower pressure deficit",
            "#F0F9FF",
            "#7DD3FC",
            "#0C4A6E",
        ),
        (
            "far",
            x_right_col,
            x_right_center,
            px + pw * 0.750,
            "Far side",
            "(parts of the highlands)",
            "~70 km",
            0.30,  # thicker crust down to y=0.30 (crust thickness 0.46 ~ 2.3x)
            False,
            "Subsurface\nintrusion",
            "Ascent inhibited",
            "Higher pressure deficit",
            "#FEF2F2",
            "#FCA5A5",
            "#7F1D1D",
        ),
    ]

    for (
        _side_key,
        cx_ax,
        col_cx,
        pill_cx,
        head_main,
        head_sub,
        km_lbl,
        y_moho,
        erupts,
        feat_lbl,
        pill_l1,
        pill_l2,
        pill_bg,
        pill_bdr,
        pill_col,
    ) in cols_cfg:
        # Column header matching Figures 1-3 hierarchy (enlarged regional subtitles)
        head_cx = px + pw * 0.242 if erupts else px + pw * 0.738
        ax_bg.text(
            head_cx,
            body_top - 0.018,
            head_main,
            fontsize=22.4,
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            head_cx,
            body_top - 0.045,
            head_sub,
            fontsize=22.2,
            style="italic",
            color=SLATE,
            ha="center",
            va="center",
            zorder=4,
        )

        ax = fig.add_axes([cx_ax, col_y, col_w, col_h], zorder=3)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.08)
        ax.axis("off")

        y_surf = 0.76
        x_dike = 0.47

        # Mantle layer [0.02, y_moho]
        ax.add_patch(
            patches.Rectangle(
                (0.04, 0.02),
                0.70,
                y_moho - 0.02,
                facecolor=COL_MANTLE,
                edgecolor="none",
                zorder=1,
            )
        )
        # Anorthositic crust [y_moho, y_surf]
        ax.add_patch(
            patches.Rectangle(
                (0.04, y_moho),
                0.70,
                y_surf - y_moho,
                facecolor=COL_CRUST,
                edgecolor="none",
                zorder=2,
            )
        )
        ax.plot([0.04, 0.74], [y_moho, y_moho], color=SLATE, linewidth=1.25, zorder=3)
        ax.add_patch(
            patches.Rectangle(
                (0.04, 0.02),
                0.70,
                y_surf - 0.02,
                fill=False,
                edgecolor=LIMB_COLOR,
                linewidth=1.55,
                zorder=6,
            )
        )

        # Right-hand crustal thickness bracket & label (~30 km vs ~70 km)
        bx = 0.785
        ax.plot(
            [bx, bx + 0.028, bx + 0.028, bx],
            [y_surf, y_surf, y_moho, y_moho],
            color=DARK_SLATE,
            linewidth=1.45,
            zorder=5,
        )
        ax.text(
            bx + 0.046,
            0.5 * (y_surf + y_moho),
            km_lbl,
            fontsize=20.0,
            fontweight="bold",
            color=DARK_SLATE,
            ha="left",
            va="center",
            clip_on=False,
            zorder=6,
        )

        # Partial melt reservoir at base of mantle column
        ax.add_patch(
            patches.Ellipse(
                (x_dike, 0.12),
                width=0.36,
                height=0.12,
                facecolor=COL_MAGMA,
                edgecolor="#B45309",
                linewidth=1.25,
                zorder=4,
            )
        )

        if erupts:
            ax.add_patch(
                patches.Rectangle(
                    (x_dike - 0.03, 0.16),
                    0.06,
                    y_surf - 0.16,
                    facecolor=COL_MAGMA,
                    edgecolor="#B45309",
                    linewidth=1.1,
                    zorder=5,
                )
            )
            theta_dome = np.linspace(0.0, math.pi, 60)
            xd = x_dike + 0.22 * np.cos(theta_dome)
            yd = y_surf + 0.072 * np.sin(theta_dome)
            ax.fill(xd, yd, facecolor=COL_BASALT, edgecolor="#451A03", linewidth=1.3, zorder=7)

            ax.add_patch(
                patches.FancyArrowPatch(
                    (x_dike, 0.24),
                    (x_dike, 0.52),
                    arrowstyle="->,head_width=4.2,head_length=5.2",
                    color="#7C2D12",
                    linewidth=1.7,
                    zorder=6,
                )
            )
            ax.text(
                x_dike,
                y_surf + 0.092,
                feat_lbl,
                fontsize=19.8,
                fontweight="bold",
                color=DARK_SLATE,
                ha="center",
                va="bottom",
                clip_on=False,
                zorder=8,
            )
            ax.text(
                0.07,
                0.5 * (y_surf + y_moho),
                "Crust",
                fontsize=19.2,
                fontweight="bold",
                color=SLATE,
                ha="left",
                va="center",
                zorder=5,
            )
            ax.text(
                0.07,
                0.35,
                "Mantle",
                fontsize=19.2,
                fontweight="bold",
                color="#1E3A2F",
                ha="left",
                va="center",
                zorder=5,
            )
        else:
            y_stall = 0.40
            ax.add_patch(
                patches.Rectangle(
                    (x_dike - 0.03, 0.16),
                    0.06,
                    y_stall - 0.16,
                    facecolor=COL_MAGMA,
                    edgecolor="#B45309",
                    linewidth=1.1,
                    zorder=5,
                )
            )
            ax.add_patch(
                patches.Ellipse(
                    (x_dike, y_stall),
                    width=0.29,
                    height=0.066,
                    facecolor=COL_MAGMA,
                    edgecolor="#B45309",
                    linewidth=1.2,
                    zorder=6,
                )
            )
            ax.text(
                0.39,
                0.610,
                feat_lbl,
                fontsize=19.2,
                fontweight="bold",
                color=DARK_SLATE,
                ha="center",
                va="center",
                linespacing=1.05,
                zorder=7,
            )

        # Prominent outcome pill with explicit, enlarged "Lower/Higher pressure deficit" and generous gap above equation box
        pill_cy = py + 0.101
        pill_w = 0.226
        pill_h = 0.066
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (pill_cx - pill_w / 2.0, pill_cy - pill_h / 2.0),
                pill_w,
                pill_h,
                boxstyle="round,pad=0.0,rounding_size=0.010",
                facecolor=pill_bg,
                edgecolor=pill_bdr,
                linewidth=1.4,
                zorder=4,
            )
        )
        ax_bg.text(
            pill_cx,
            pill_cy + pill_h * 0.26,
            pill_l1,
            fontsize=23.0,
            fontweight="bold",
            color=pill_col,
            ha="center",
            va="center",
            zorder=5,
        )
        ax_bg.text(
            pill_cx,
            pill_cy - pill_h * 0.25,
            pill_l2,
            fontsize=22.8,
            style="italic",
            color=DARK_SLATE,
            ha="center",
            va="center",
            zorder=5,
        )

    # Bottom shared physical criterion box inside Panel A
    eq_w = pw - 0.022
    eq_h = 0.042
    eq_x = px + 0.011
    eq_y = py + 0.008
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (eq_x, eq_y),
            eq_w,
            eq_h,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=1.3,
            zorder=3,
        )
    )
    ax_bg.text(
        px + pw / 2.0,
        eq_y + eq_h / 2.0,
        r"$\mathbf{\rho_{magma} > \rho_{crust}}$   ·   $\mathbf{\Delta P_b \simeq (\rho_{magma} - \rho_{crust})\,g\,h}$",
        fontsize=21.8,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=4,
    )


def build_panel_b(
    fig: plt.Figure,
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    r_x: float,
    r_y: float,
) -> None:
    """Build Panel B: Radiogenic heating and partial melting."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "B",
        "Radiogenic heating & partial melting",
        "Two mechanisms at fixed pressure",
        "#B45309",
        "#FFFBEB",
        "#FDE68A",
        r_x,
        r_y,
    )

    # Qualitative temperature subpanels with generous empty gap above the bottom melting-condition box
    ax_b = fig.add_axes([px + 0.018, py + 0.068, pw - 0.036, ph - hbar_h - 0.074], zorder=3)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    # Shared horizontal reference coordinates across BOTH diagrams:
    #   x_sol_ref : vertically aligned reference solidus (upper "Solidus" & lower "Original solidus")
    #   x_t_ref   : vertically aligned reference temperature (upper "Lower T" & lower "Unchanged T")
    x_sol_ref = 0.68
    x_sol_low = 0.24
    x_t_ref = 0.46
    x_t_high = 0.85

    # ---- Upper Subpanel: Radiogenic heating ----
    y1_bot, y1_top = 0.580, 0.778
    ax_b.text(
        0.01,
        0.946,
        "1. Radiogenic heating",
        fontsize=21.4,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=5,
    )
    ax_b.text(
        0.99,
        0.928,
        "Maintains higher\nmantle temperatures",
        fontsize=19.2,
        style="italic",
        color=MUTED_SLATE,
        ha="right",
        va="center",
        linespacing=1.06,
        zorder=5,
    )

    ax_b.add_patch(
        patches.Rectangle((0.02, y1_bot), x_sol_ref - 0.02, y1_top - y1_bot, facecolor="#EEF2F6", edgecolor="none", zorder=1)
    )
    ax_b.add_patch(
        patches.Rectangle((x_sol_ref, y1_bot), 0.98 - x_sol_ref, y1_top - y1_bot, facecolor="#FFEDD5", edgecolor="none", zorder=1)
    )
    ax_b.plot([x_sol_ref, x_sol_ref], [y1_bot, y1_top], color=NAVY, linestyle="--", linewidth=2.2, zorder=3)
    ax_b.text(
        x_sol_ref,
        0.818,
        "Solidus",
        fontsize=20.0,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )

    # Lower T (aligned with lower Unchanged T) -> Higher T
    y_mid1 = 0.5 * (y1_bot + y1_top)
    ax_b.scatter([x_t_ref], [y_mid1], s=160, facecolor="#64748B", edgecolor=BG_WHITE, linewidth=2.0, zorder=6)
    ax_b.scatter([x_t_high], [y_mid1], s=160, facecolor=COL_MAGMA, edgecolor="#9A3412", linewidth=2.0, zorder=6)
    ax_b.add_patch(
        patches.FancyArrowPatch(
            (x_t_ref + 0.028, y_mid1),
            (x_t_high - 0.030, y_mid1),
            arrowstyle="->,head_width=5.5,head_length=7.0",
            color="#D97706",
            linewidth=3.2,
            zorder=5,
        )
    )
    ax_b.text(x_t_ref, y_mid1 + 0.062, "Lower T", fontsize=20.4, fontweight="bold", color=SLATE, ha="center", va="center", zorder=6)
    ax_b.text(x_t_high, y_mid1 + 0.062, "Higher T", fontsize=20.4, fontweight="bold", color="#B45309", ha="center", va="center", zorder=6)
    ax_b.text(x_t_ref, y1_bot + 0.038, "Solid", fontsize=21.2, style="italic", color=MUTED_SLATE, ha="center", va="center", zorder=5)
    ax_b.text(x_t_high, y1_bot + 0.038, "Partial melt", fontsize=21.2, style="italic", color="#9A3412", ha="center", va="center", zorder=5)

    # ---- Lower Subpanel: Melting-point depression ----
    y2_bot, y2_top = 0.160, 0.362
    ax_b.text(
        0.01,
        0.514,
        "2. Solidus depression",
        fontsize=21.4,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=5,
    )
    ax_b.text(
        0.99,
        0.514,
        "KREEP chemical effect",
        fontsize=19.8,
        style="italic",
        color="#9D174D",
        ha="right",
        va="center",
        zorder=5,
    )

    ax_b.add_patch(
        patches.Rectangle((0.02, y2_bot), x_sol_low - 0.02, y2_top - y2_bot, facecolor="#EEF2F6", edgecolor="none", zorder=1)
    )
    ax_b.add_patch(
        patches.Rectangle((x_sol_low, y2_bot), 0.98 - x_sol_low, y2_top - y2_bot, facecolor="#FFEDD5", edgecolor="none", zorder=1)
    )
    ax_b.plot([x_sol_ref, x_sol_ref], [y2_bot, y2_top], color="#64748B", linestyle="--", linewidth=2.2, zorder=3)
    ax_b.plot([x_sol_low, x_sol_low], [y2_bot, y2_top], color=COL_KREEP, linestyle="--", linewidth=2.5, zorder=4)

    ax_b.text(
        x_sol_ref,
        0.420,
        "Original solidus",
        fontsize=19.8,
        fontweight="bold",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    ax_b.text(
        x_sol_low,
        0.420,
        "Lowered solidus",
        fontsize=20.0,
        fontweight="bold",
        color="#9D174D",
        ha="center",
        va="center",
        zorder=5,
    )

    # Solidus shift arrow pointing left + fixed temperature marker aligned vertically with upper Lower T
    y_shift = y2_top - 0.052
    ax_b.add_patch(
        patches.FancyArrowPatch(
            (x_sol_ref - 0.024, y_shift),
            (x_sol_low + 0.024, y_shift),
            arrowstyle="->,head_width=5.5,head_length=7.0",
            color=COL_KREEP,
            linewidth=3.0,
            zorder=5,
        )
    )
    y_t_fixed = y2_bot + 0.095
    ax_b.scatter([x_t_ref], [y_t_fixed], s=160, facecolor=COL_MAGMA, edgecolor="#9A3412", linewidth=2.0, zorder=6)
    ax_b.text(
        x_t_ref,
        y2_bot + 0.036,
        "Unchanged T",
        fontsize=19.8,
        fontweight="bold",
        color=DARK_SLATE,
        ha="center",
        va="center",
        zorder=6,
    )

    # Bottom qualitative Temperature axis arrow
    ax_b.add_patch(
        patches.FancyArrowPatch(
            (0.02, 0.096),
            (0.98, 0.096),
            arrowstyle="->,head_width=4.8,head_length=6.2",
            color=DARK_SLATE,
            linewidth=2.0,
            zorder=5,
        )
    )
    ax_b.text(
        0.50,
        0.028,
        "Temperature at fixed pressure (qualitative)",
        fontsize=20.8,
        fontweight="bold",
        color=SLATE,
        ha="center",
        va="center",
        zorder=6,
    )

    # Bottom physical melting-onset box inside Panel B (enlarged & bolded with clean side padding)
    crit_w = pw - 0.022
    crit_h = 0.042
    crit_x = px + 0.011
    crit_y = py + 0.008
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (crit_x, crit_y),
            crit_w,
            crit_h,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=1.3,
            zorder=3,
        )
    )
    ax_bg.text(
        px + pw / 2.0,
        crit_y + crit_h / 2.0,
        r"Melting condition: $\mathbf{T > T_{solidus}(P,\,composition)}$",
        fontsize=21.2,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=4,
    )


def build_panel_c(
    fig: plt.Figure,
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    r_x: float,
    r_y: float,
    fig_w: float,
    fig_h: float,
) -> None:
    """Build Panel C: Proposed scenario of impact-induced mantle redistribution."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "C",
        "Impact-induced mantle redistribution",
        "Proposed scenario based on numerical simulations",
        COL_KREEP,
        "#FDF2F8",
        "#FBCFE8",
        r_x,
        r_y,
    )

    # Three identical circular cross sections shifted slightly right to give left 20.2 pt leader labels ample room
    cxs = [px + pw * 0.214, px + pw * 0.538, px + pw * 0.858]
    cy_disk = py + 0.204
    ax_half_h = 0.073
    ax_half_w = ax_half_h * (fig_h / fig_w)
    extent_lim = 1.10
    r_core = 0.20
    r_crust_in = 0.89
    r_kreep_in = 0.79

    # Progression arrows placed cleanly between C1 -> C2 and C2 -> C3
    arrow_spans = [
        (cxs[0] + ax_half_w + 0.022, cxs[1] - ax_half_w - 0.132),
        (cxs[1] + ax_half_w + 0.018, cxs[2] - ax_half_w - 0.132),
    ]
    for x_start, x_end in arrow_spans:
        ax_bg.add_patch(
            patches.FancyArrowPatch(
                (x_start, cy_disk),
                (x_end, cy_disk),
                arrowstyle="->,head_width=6.0,head_length=7.0",
                color="#64748B",
                linewidth=2.4,
                zorder=5,
            )
        )

    stage_titles = [
        ("C1. South Pole–Aitken impact", "Initially distributed cumulates"),
        ("C2. Mantle convection", "Lateral KREEP transport"),
        ("C3. Near-side enrichment", "Asymmetric KREEP reservoir"),
    ]

    for idx, (cx, (st_title, st_sub)) in enumerate(zip(cxs, stage_titles)):
        # "Near" and "Far" hemisphere orientation labels above each Moon
        ax_bg.text(
            cx - ax_half_w * 0.58,
            cy_disk + ax_half_h + 0.015,
            "Near",
            fontsize=20.4,
            fontweight="bold",
            color=MUTED_SLATE,
            ha="center",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            cx + ax_half_w * 0.58,
            cy_disk + ax_half_h + 0.015,
            "Far",
            fontsize=20.4,
            fontweight="bold",
            color=MUTED_SLATE,
            ha="center",
            va="center",
            zorder=4,
        )

        # Stage heading (23.0 pt bold) and enlarged subtitle (22.8 pt italic) beneath disk
        title_cx = cx - 0.016 if idx == 0 else cx - 0.020
        ax_bg.text(
            title_cx,
            cy_disk - ax_half_h - 0.020,
            st_title,
            fontsize=23.0,
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            title_cx,
            cy_disk - ax_half_h - 0.050,
            st_sub,
            fontsize=22.8,
            style="italic",
            color=SLATE,
            ha="center",
            va="center",
            zorder=4,
        )

        ax_s = fig.add_axes(
            [cx - ax_half_w, cy_disk - ax_half_h, 2.0 * ax_half_w, 2.0 * ax_half_h],
            zorder=3,
        )
        ax_s.set_xlim(-extent_lim, extent_lim)
        ax_s.set_ylim(-extent_lim, extent_lim)
        ax_s.set_aspect("equal")
        ax_s.axis("off")

        # Base layers common to C1, C2, C3: crust + solid mantle + clip circle
        outer_clip = patches.Circle((0, 0), 1.0, transform=ax_s.transData)
        ax_s.add_patch(
            patches.Circle((0, 0), 1.0, facecolor=COL_CRUST, edgecolor=LIMB_COLOR, linewidth=1.6, zorder=1)
        )
        mantle_circle = patches.Circle(
            (0, 0), r_crust_in, facecolor=COL_MANTLE, edgecolor="#476659", linewidth=1.1, zorder=2
        )
        ax_s.add_patch(mantle_circle)

        if idx == 0:
            # C1: Continuous subcrustal KREEP ring + SPA impactor from lower-right far side + diffuse thermal glow
            ax_s.add_patch(
                patches.Wedge(
                    (0, 0),
                    r_crust_in,
                    0.0,
                    360.0,
                    width=(r_crust_in - r_kreep_in),
                    facecolor=COL_KREEP,
                    edgecolor="#702459",
                    linewidth=0.8,
                    zorder=3,
                )
            )
            add_diffuse_thermal_glow(
                ax_s, center=(0.60, -0.56), radius=0.46, clip_circle=mantle_circle, max_alpha=0.82, zorder=4
            )
            # Impactor body & incoming arrow at lower-right far side (-42 deg)
            ang_imp = math.radians(-42.0)
            ax_s.scatter(
                [1.16 * math.cos(ang_imp)],
                [1.16 * math.sin(ang_imp)],
                s=195,
                facecolor=SLATE,
                edgecolor=NAVY,
                linewidth=1.3,
                clip_on=False,
                zorder=9,
            )
            ax_s.add_patch(
                patches.FancyArrowPatch(
                    (1.12 * math.cos(ang_imp), 1.12 * math.sin(ang_imp)),
                    (0.84 * math.cos(ang_imp), 0.84 * math.sin(ang_imp)),
                    arrowstyle="->,head_width=5.0,head_length=6.0",
                    color="#B45309",
                    linewidth=2.4,
                    zorder=10,
                )
            )
            add_leader_label(
                ax_s,
                (-0.84 * math.cos(math.radians(28.0)), 0.84 * math.sin(math.radians(28.0))),
                (-1.04, 0.56),
                "Subcrustal\ncumulates",
                ha="right",
                fontsize=20.2,
            )
            add_leader_label(
                ax_s,
                (0.58, -0.52),
                (-1.04, -0.54),
                "Impact\nheating",
                ha="right",
                elbow=(-0.30, -0.54),
                fontsize=20.2,
                show_dot=False,
            )

        elif idx == 1:
            # C2: Asymmetric tapering KREEP cumulate wedge swept from far side -> near side
            # Draw crescent/tapered subcrustal band (thick on left near side ~180 deg, tapering out at +45/-65 far side)
            thetas = np.linspace(math.radians(52.0), math.radians(295.0), 180)
            # Smooth taper factor 0 at ends -> 1 at left (180 deg)
            cos_term = 0.5 * (1.0 - np.cos(thetas))
            width_theta = 0.145 * np.power(np.clip(cos_term, 0.05, 1.0), 0.7)
            r_in_curve = r_crust_in - width_theta
            verts_outer = np.column_stack([r_crust_in * np.cos(thetas), r_crust_in * np.sin(thetas)])
            verts_inner = np.column_stack([r_in_curve[::-1] * np.cos(thetas[::-1]), r_in_curve[::-1] * np.sin(thetas[::-1])])
            verts = np.vstack([verts_outer, verts_inner, verts_outer[:1]])
            codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(verts) - 2) + [MplPath.CLOSEPOLY]
            ax_s.add_patch(
                patches.PathPatch(
                    MplPath(verts, codes),
                    facecolor=COL_KREEP,
                    edgecolor="#702459",
                    linewidth=0.75,
                    zorder=3,
                )
            )
            # Faint remnant pockets on far side
            for ang_rem in (-25.0, 20.0):
                ar = math.radians(ang_rem)
                ax_s.add_patch(
                    patches.Circle((0.855 * math.cos(ar), 0.855 * math.sin(ar)), 0.025, facecolor=COL_KREEP, alpha=0.55, zorder=3)
                )

            # Diffuse thermal anomaly spreading upward/inward from SPA impact site
            add_diffuse_thermal_glow(
                ax_s, center=(0.45, -0.40), radius=0.58, clip_circle=mantle_circle, max_alpha=0.68, zorder=4
            )

            # Curved solid-state mantle convection flow arrows sweeping toward Near side
            flow_specs = [
                ((0.55, -0.35), (-0.42, 0.60), 0.48),
                ((0.52, -0.52), (-0.54, -0.48), -0.34),
            ]
            for p0, p1, rad_val in flow_specs:
                arr_f = patches.FancyArrowPatch(
                    p0,
                    p1,
                    connectionstyle=f"arc3,rad={rad_val}",
                    arrowstyle="->,head_width=5.2,head_length=6.5",
                    color=BG_WHITE,
                    linewidth=2.6,
                    zorder=8,
                )
                arr_f.set_path_effects([pe.withStroke(linewidth=4.2, foreground=DARK_SLATE, alpha=0.80)])
                ax_s.add_patch(arr_f)

            add_leader_label(
                ax_s,
                (-0.42, 0.60),
                (-1.04, 0.58),
                "Solid-state\nmantle flow",
                ha="right",
                fontsize=20.2,
                show_dot=False,
            )
            add_leader_label(
                ax_s,
                (-0.82, -0.05),
                (-1.04, -0.54),
                "Lateral\ntransport",
                ha="right",
                fontsize=20.2,
                show_dot=True,
            )

        else:
            # C3: Diffuse, graduated near-side KREEP enrichment (no razor-sharp vertical boundary)
            xs_g = np.linspace(-1.0, 1.0, 260)
            ys_g = np.linspace(-1.0, 1.0, 260)
            xg, yg = np.meshgrid(xs_g, ys_g)
            rg = np.sqrt(xg ** 2 + yg ** 2)
            # Subcrustal bulge centered around angle 185 deg (near side) plus modest inward downward entrainment
            ang_g = np.arctan2(yg, xg)
            # Distance from (-0.64, -0.05) + subcrustal near-side preference (x < 0.05 smoothly faded)
            near_weight = 0.5 * (1.0 - np.tanh((xg - 0.02) / 0.24))
            subcrust_band = np.exp(-((rg - 0.79) / 0.14) ** 2) * near_weight
            mantle_plume = 0.72 * np.exp(-((xg + 0.52) / 0.22) ** 2 - ((yg + 0.05) / 0.34) ** 2)
            kreep_alpha = np.clip(0.88 * np.maximum(subcrust_band, mantle_plume), 0.0, 0.90)
            kreep_alpha *= (rg <= r_crust_in) & (rg >= r_core + 0.03)

            rgba_k = np.zeros((260, 260, 4), dtype=np.float32)
            rgba_k[..., 0] = 0.682  # #AE5279
            rgba_k[..., 1] = 0.322
            rgba_k[..., 2] = 0.475
            rgba_k[..., 3] = kreep_alpha.astype(np.float32)
            im_k = ax_s.imshow(
                rgba_k,
                extent=[-1.0, 1.0, -1.0, 1.0],
                origin="lower",
                interpolation="bilinear",
                zorder=3,
            )
            im_k.set_clip_path(mantle_circle)

            add_leader_label(
                ax_s,
                (-0.78, 0.12),
                (-1.04, 0.56),
                "KREEP\nenrichment",
                ha="right",
                fontsize=19.8,
                show_dot=True,
            )
            add_leader_label(
                ax_s,
                (-0.56, -0.22),
                (-1.04, -0.50),
                "Enhanced\nradiogenic\nheating",
                ha="right",
                fontsize=19.6,
                show_dot=True,
            )

        # Metallic core always on top of interior layers
        ax_s.add_patch(
            patches.Circle((0, 0), r_core, facecolor=COL_CORE, edgecolor="#1F2937", linewidth=1.2, zorder=7)
        )
        # Re-draw crisp outer limb circle
        ax_s.add_patch(
            patches.Circle((0, 0), 1.0, fill=False, edgecolor=LIMB_COLOR, linewidth=1.6, zorder=8)
        )

    # Horizontal timescale bracket spanning beneath C1, C2, C3
    br_x0 = cxs[0] - ax_half_w * 1.15
    br_x1 = cxs[2] + ax_half_w * 0.85
    br_y = py + 0.045
    br_tick = 0.009
    ax_bg.plot(
        [br_x0, br_x0, br_x1, br_x1],
        [br_y + br_tick, br_y, br_y, br_y + br_tick],
        color=MUTED_SLATE,
        linewidth=1.6,
        zorder=4,
    )
    ax_bg.text(
        0.50,
        py + 0.022,
        "Redistribution over a few hundred million years (model estimate)",
        fontsize=21.2,
        fontweight="bold",
        color=DARK_SLATE,
        ha="center",
        va="center",
        zorder=4,
    )


# =============================================================================
# Main Figure Entry Point
# =============================================================================


def create_figure(
    png_path: Path = OUTPUT_FIG04_PNG,
    dpi: int = 250,
) -> None:
    """Compose and render Figure 4 to PNG."""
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

    # 1. Global Title & Subtitle (matching Figure 3 hierarchy identically)
    fig.text(
        0.50,
        0.969,
        "Physical Mechanisms of Asymmetric Lunar Volcanism",
        fontsize=31.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.931,
        "Magma ascent, partial melting, and redistribution of heat-producing elements",
        fontsize=25.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    r_x = 0.0145
    r_y = r_x * (fig_w / fig_h)

    # 2. Row 1: Panels A & B side by side (extra height for generous gap above bottom equation boxes)
    y_row1 = 0.490
    h_row1 = 0.416
    hbar_h = 0.075
    build_panel_a(fig, ax_bg, 0.016, y_row1, 0.476, h_row1, hbar_h, r_x, r_y)
    build_panel_b(fig, ax_bg, 0.508, y_row1, 0.476, h_row1, hbar_h, r_x, r_y)

    # 3. Row 2: Panel C spanning full width
    y_row2 = 0.091
    h_row2 = 0.387
    build_panel_c(fig, ax_bg, 0.016, y_row2, 0.968, h_row2, hbar_h, r_x, r_y, fig_w, fig_h)

    # 4. Shared Bottom Materials Key Card
    leg_y, leg_h = 0.011, 0.071
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (0.016, leg_y),
            0.968,
            leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.4,
            zorder=1,
        )
    )
    leg_items = [
        # (col_x, row_idx, color, label)
        (0.028, 0, COL_CRUST, "Anorthositic crust"),
        (0.028, 1, COL_MANTLE, "Solid silicate mantle"),
        (0.302, 0, COL_MAGMA, "Magma / heating"),
        (0.302, 1, COL_KREEP, "KREEP-rich material"),
        (0.566, 0, COL_BASALT, "Mare basalt"),
        (0.566, 1, COL_CORE, "Metallic core"),
    ]
    sw_w, sw_h = 0.020, 0.021
    row_ys = [leg_y + leg_h * 0.69, leg_y + leg_h * 0.31]
    for sx, r_i, scol, slbl in leg_items:
        sy = row_ys[r_i]
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (sx, sy - sw_h / 2.0),
                sw_w,
                sw_h,
                boxstyle="round,pad=0.0,rounding_size=0.004",
                facecolor=scol,
                edgecolor="#334155",
                linewidth=1.05,
                zorder=2,
            )
        )
        ax_bg.text(
            sx + sw_w + 0.008,
            sy,
            slbl,
            fontsize=20.0,
            fontweight="bold",
            color=DARK_SLATE,
            ha="left",
            va="center",
            zorder=3,
        )

    ax_bg.text(
        0.968,
        leg_y + leg_h * 0.50,
        "Schematics not to scale",
        fontsize=20.4,
        fontweight="bold",
        style="italic",
        color=DARK_SLATE,
        ha="right",
        va="center",
        zorder=3,
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(fig_w * dpi)} x {int(fig_h * dpi)} px, W/H = {fig_w/fig_h:.2f})")


if __name__ == "__main__":
    create_figure()
