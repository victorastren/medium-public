#!/usr/bin/env python3
"""
plot_subcrustal_radioactive_enrichment.py

Generates Figure 6 ("Evidence for Subcrustal Radioactive Enrichment") for the
section "A hidden reservoir of radioactive elements":
  - Panel A (Heat-budget model, ~42% upper-left width):
      Simplified vertical heat-budget schematic explicitly distinguishing three
      contributions to the observed surface heat flux:
        1. Crustal radiogenic heating (q_crust)
        2. Possible subcrustal enrichment (q_excess, translucent warm orange
           with dashed boundaries and crisp black bold text)
        3. Background mantle heat flux (q_baseline, cool slate gray)
      Includes stacked pedagogical heat-budget equations (25-28 pt) linking
      Equation (2) to the inferred residual q_excess = q - q_crust - q_baseline.
  - Panel B (Expected vs. observed heat fluxes, ~58% upper-right width):
      Horizontal stacked bar comparison for Mare Crisium (Blue Ghost) and
      Mare Serenitatis (Apollo 17) using midpoints of published model ranges
      from Nagihara et al. (2026), with enlarged headers, metadata sub-lines,
      bar values, single-column legend (22.2-22.4 pt), and 2-line note (21.4 pt).
  - Panel C (Proposed subsurface radioactive enrichment, full-width lower row):
      Conceptual West-to-East cross section from Oceanus Procellarum and
      Mare Imbrium past Apollo 15, Mare Serenitatis (Apollo 17), and
      Mare Crisium (Blue Ghost), contrasting the surface-defined PKT with
      discontinuous, laterally variable subcrustal KREEP-rich enrichment near
      the crust-mantle transition.

Canvas: 17.6 x 16.0 in (4400 x 4000 px at 250 dpi, W/H = 1.10, landscape),
preserving identical global/card header geometry and typography scale to
Figures 3, 4, and 5 while giving generous vertical room for large 20.4-28.0 pt
in-panel typography and mathematical variables.

Output:
  - images/fig06_subcrustal_radioactive_enrichment.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("code", "scripts") else SCRIPT_DIR
OUTPUT_FIG06_PNG = PROJECT_DIR / "images" / "fig06_subcrustal_radioactive_enrichment.png"

# Editorial & typography color tokens identical to Figures 1-5
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
DARK_SLATE = "#1E293B"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"

# Consistent scientific color palette across Panels A, B, and C
COL_BASELINE = "#8D97A5"       # Background mantle heat flux (cool slate gray)
COL_BASELINE_ARROW = "#BCC6D4" # Upward background mantle heat-flux arrows inside dark mantle
COL_CRUST = "#CEBEAA"          # Lunar crust / basin fill (warm tan)
COL_CRUST_DARK = "#B8A48C"     # Subtle crust border / radiogenic accent
COL_CRUST_BAR = "#C4B199"      # Crustal radiogenic bar segment
COL_CRUST_DOT = "#A67C46"      # Subtle crustal U/Th/K radiogenic dots
COL_BASALT = "#7E6755"         # Thin dark mare basalt pond fill in Panel C
COL_MANTLE = "#6A5F57"         # Upper lunar mantle (warm dark gray-brown)
COL_EXCESS = "#DC7D2C"         # Consistent scientific orange across A, B, C
COL_EXCESS_DARK = "#9A3412"    # Deep burnt orange for borders & callout text
COL_EXCESS_LIGHT = "#FFF7ED"   # Soft orange box tint
COL_BLUE_GHOST = "#0EA5E9"     # Blue Ghost marker color (matches Figure 5A)
COL_APOLLO = "#F8FAFC"         # Apollo 15 & 17 marker fill (matches Figure 5A)

# =============================================================================
# Verified Heat-Budget Specifications (Nagihara et al., 2026)
# =============================================================================

HEAT_BUDGET_SITES = {
    "Mare Crisium": {
        "mission": "Blue Ghost",
        "surface_th_ppm": (1.0, 1.8),
        "basin_fill_km": 8.0,
        "baseline_range": (4.0, 7.0),
        "crustal_range": (1.0, 2.0),
        "observed_mw_m2": 14.0,
        "observed_err_mw_m2": 2.0,
    },
    "Mare Serenitatis": {
        "mission": "Apollo 17",
        "surface_th_ppm": (1.5, 2.0),
        "basin_fill_km": 10.0,
        "baseline_range": (4.0, 7.0),
        "crustal_range": (2.0, 3.0),
        "observed_mw_m2": 16.0,
        "observed_err_mw_m2": 2.0,
    },
}


def compute_site_heat_budget(site_name: str) -> dict[str, float | tuple[float, float] | None]:
    """
    Compute expected reference heat flux (without deeper radiogenic sources)
    and inferred excess heat flux for a lunar heat-flow site.
    """
    if site_name not in HEAT_BUDGET_SITES:
        raise KeyError(f"Unknown heat-budget site: {site_name}")

    spec = HEAT_BUDGET_SITES[site_name]
    b_lo, b_hi = spec["baseline_range"]
    c_lo, c_hi = spec["crustal_range"]
    q_obs = float(spec["observed_mw_m2"])
    q_err = spec["observed_err_mw_m2"]

    if b_lo < 0 or c_lo < 0 or b_hi < b_lo or c_hi < c_lo:
        raise ValueError(f"Invalid heat-flux ranges for {site_name}")

    b_mid = 0.5 * (b_lo + b_hi)
    c_mid = 0.5 * (c_lo + c_hi)
    exp_lo = b_lo + c_lo
    exp_hi = b_hi + c_hi
    exp_mid = b_mid + c_mid

    exc_lo = q_obs - exp_hi
    exc_hi = q_obs - exp_lo
    exc_mid = q_obs - exp_mid

    return {
        "baseline_mid": b_mid,
        "crustal_mid": c_mid,
        "expected_range": (exp_lo, exp_hi),
        "expected_mid": exp_mid,
        "observed": q_obs,
        "observed_err": q_err,
        "excess_range": (exc_lo, exc_hi),
        "excess_mid": exc_mid,
    }


# =============================================================================
# Shared Card & Visual Helpers (Exact Physical Proportions of Figures 3-5)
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
    fig_h: float,
) -> None:
    """Draw a clean rounded publication panel card with badge, title, and subtitle."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.011",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=1.55,
            zorder=1,
        )
    )
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py + ph - hbar_h),
            pw,
            hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.011",
            facecolor=bg_tint,
            edgecolor=bdr_col,
            linewidth=1.25,
            zorder=2,
        )
    )

    # Preserve exact physical vertical offsets (in inches) from Figures 3-5
    scale_y = 14.6 / fig_h
    badge_mid_y = py + ph - hbar_h / 2.0
    badge_x = px + 0.024
    title_y = badge_mid_y + 0.0185 * scale_y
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
        title_y - 0.0005 * scale_y,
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
        px + 0.012,
        badge_mid_y - 0.0205 * scale_y,
        subtitle,
        fontsize=24.2,
        style="italic",
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )


def draw_clean_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str,
    lw: float = 3.4,
    head_w: float = 0.46,
    head_l: float = 0.54,
    zorder: int = 5,
    alpha: float = 1.0,
) -> None:
    """Draw a crisp vertical/directed arrow using FancyArrowPatch."""
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=f"-|>,head_width={head_w},head_length={head_l}",
        mutation_scale=16.5,
        linewidth=lw,
        facecolor=color,
        edgecolor=color,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(arr)


# =============================================================================
# Panel A: Simplified Heat-Budget Model (~42% upper-left)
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
    fig_h: float,
) -> None:
    """Build Panel A: Three-contribution lunar heat-budget schematic and stacked equations."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "A",
        "Heat-budget model",
        "Three contributions to surface heat flux",
        "#475569",
        "#F1F5F9",
        "#CBD5E1",
        r_x,
        r_y,
        fig_h,
    )

    body_top = py + ph - hbar_h
    pad_x = 0.008
    pad_b = 0.006
    pad_t = 0.004

    ax = fig.add_axes(
        [px + pad_x, py + pad_b, pw - 2.0 * pad_x, body_top - py - pad_b - pad_t],
        zorder=3,
    )
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    # Top heading: Observed surface heat flux (q)
    ax.text(
        5.0,
        9.70,
        "Observed surface heat flux ($q$)",
        fontsize=23.2,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=6,
    )

    col_x0, col_x1 = 0.14, 9.86
    col_w = col_x1 - col_x0

    y_surf = 8.74
    y_crust_bot = 6.72
    y_enrich_bot = 5.36
    y_mantle_bot = 3.24

    # 5 upward surface heat-flux arrows emerging cleanly above surface
    for ax_x in np.linspace(1.25, 8.75, 5):
        draw_clean_arrow(
            ax,
            ax_x,
            y_surf + 0.04,
            ax_x,
            9.38,
            color=COL_EXCESS,
            lw=3.4,
            head_w=0.42,
            head_l=0.46,
            zorder=5,
        )

    # Layer 1: Crust / basin fill
    ax.add_patch(
        patches.Rectangle(
            (col_x0, y_crust_bot),
            col_w,
            y_surf - y_crust_bot,
            facecolor=COL_CRUST,
            edgecolor="none",
            zorder=2,
        )
    )
    ax.plot([col_x0, col_x1], [y_surf, y_surf], color="#786B5E", lw=3.0, zorder=4)

    for dx, dy in [(0.48, 8.26), (0.76, 7.46), (9.52, 8.24), (9.24, 7.44)]:
        ax.add_patch(
            patches.Circle(
                (dx, dy),
                radius=0.11,
                facecolor=COL_CRUST_DOT,
                edgecolor="#7C5A2D",
                linewidth=0.8,
                alpha=0.85,
                zorder=3,
            )
        )

    # Tall wide label pill for Crust / basin fill (23.4 / 22.4 pt — big q_crust!)
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.94, 6.88),
            8.12,
            1.68,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor="#ECE3D5",
            edgecolor=COL_CRUST_DARK,
            linewidth=1.15,
            alpha=0.96,
            zorder=5,
        )
    )
    ax.text(
        5.0,
        8.22,
        "Crust / basin fill",
        fontsize=23.4,
        fontweight="bold",
        color="#2B2118",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        5.0,
        7.38,
        "1. Crustal radiogenic\n" + r"heating ($q_{\mathrm{crust}}$)",
        fontsize=22.4,
        color="#1F1812",
        ha="center",
        va="center",
        linespacing=1.06,
        zorder=6,
    )

    # Layer 2: Possible subcrustal enrichment — light semi-transparent orange with pure black bold text
    ax.add_patch(
        patches.Rectangle(
            (col_x0, y_enrich_bot),
            col_w,
            y_crust_bot - y_enrich_bot,
            facecolor="#EFE5D8",
            edgecolor="none",
            zorder=2,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (col_x0, y_enrich_bot),
            col_w,
            y_crust_bot - y_enrich_bot,
            facecolor=COL_EXCESS,
            edgecolor="none",
            alpha=0.35,
            zorder=3,
        )
    )
    for cx_pod, w_pod in [(1.9, 2.7), (5.0, 3.2), (8.1, 2.7)]:
        ax.add_patch(
            patches.Ellipse(
                (cx_pod, 0.5 * (y_crust_bot + y_enrich_bot)),
                width=w_pod,
                height=0.88,
                facecolor=COL_EXCESS,
                edgecolor="none",
                alpha=0.20,
                zorder=3,
            )
        )
    ax.plot(
        [col_x0, col_x1],
        [y_crust_bot, y_crust_bot],
        color=COL_EXCESS_DARK,
        lw=1.9,
        ls=(0, (6, 4)),
        alpha=0.85,
        zorder=4,
    )
    ax.plot(
        [col_x0, col_x1],
        [y_enrich_bot, y_enrich_bot],
        color=COL_EXCESS_DARK,
        lw=1.9,
        ls=(0, (6, 4)),
        alpha=0.85,
        zorder=4,
    )

    for ax_x in (0.56, 9.44):
        draw_clean_arrow(
            ax,
            ax_x,
            y_enrich_bot + 0.14,
            ax_x,
            y_crust_bot + 0.52,
            color=COL_EXCESS_DARK,
            lw=3.1,
            head_w=0.40,
            head_l=0.46,
            zorder=5,
        )

    ax.text(
        5.0,
        0.5 * (y_crust_bot + y_enrich_bot) + 0.01,
        "2. Possible subcrustal\n" + r"enrichment ($q_{\mathrm{excess}}$)",
        fontsize=22.8,
        fontweight="bold",
        color="#0F172A",
        ha="center",
        va="center",
        linespacing=1.06,
        zorder=6,
    )

    # Layer 3: Mantle (background mantle heat flux)
    ax.add_patch(
        patches.Rectangle(
            (col_x0, y_mantle_bot),
            col_w,
            y_enrich_bot - y_mantle_bot,
            facecolor=COL_MANTLE,
            edgecolor="none",
            zorder=2,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (col_x0, y_mantle_bot),
            col_w,
            y_surf - y_mantle_bot,
            facecolor="none",
            edgecolor="#574E47",
            linewidth=1.35,
            zorder=4,
        )
    )

    for ax_x in (0.56, 9.44):
        draw_clean_arrow(
            ax,
            ax_x,
            y_mantle_bot + 0.16,
            ax_x,
            y_enrich_bot - 0.08,
            color=COL_BASELINE_ARROW,
            lw=3.2,
            head_w=0.40,
            head_l=0.46,
            zorder=4,
        )

    # Tall wide label pill for Mantle (23.4 / 22.2 pt — big q_baseline!)
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.94, 3.40),
            8.12,
            1.78,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor="#554B44",
            edgecolor="#8B7E74",
            linewidth=1.15,
            alpha=0.96,
            zorder=5,
        )
    )
    ax.text(
        5.0,
        4.82,
        "Mantle",
        fontsize=23.4,
        fontweight="bold",
        color=BG_WHITE,
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        5.0,
        3.94,
        "3. Background mantle\n" + r"heat flux ($q_{\mathrm{baseline}}$)",
        fontsize=22.2,
        color="#F8FAFC",
        ha="center",
        va="center",
        linespacing=1.06,
        zorder=6,
    )

    # Generous stacked equation card: 24.8 pt + 24.8 pt + 27.6 pt boxed + 22.0 pt note!
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.14, 0.08),
            9.72,
            2.98,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.35,
            zorder=3,
        )
    )
    ax.text(
        5.0,
        2.74,
        r"$q = q_{\mathrm{crust}} + q_m$",
        fontsize=24.8,
        color=DARK_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    ax.text(
        5.0,
        2.16,
        r"$q_m = q_{\mathrm{baseline}} + q_{\mathrm{excess}}$",
        fontsize=24.8,
        color=DARK_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.42, 0.90),
            9.16,
            0.74,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=COL_EXCESS_LIGHT,
            edgecolor="#FDBA74",
            linewidth=1.85,
            zorder=4,
        )
    )
    ax.text(
        5.0,
        1.27,
        r"$q_{\mathrm{excess}} = q - q_{\mathrm{crust}} - q_{\mathrm{baseline}}$",
        fontsize=27.6,
        fontweight="bold",
        color=COL_EXCESS_DARK,
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        5.0,
        0.44,
        "Inferred residual (not directly measured)",
        fontsize=23.0,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )


# =============================================================================
# Panel B: Expected vs. Observed Surface Heat Fluxes (~58% upper-right)
# =============================================================================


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
    fig_h: float,
) -> None:
    """Build Panel B: Horizontal stacked bar comparison for Mare Crisium & Mare Serenitatis."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "B",
        "Reference model vs. observed heat fluxes",
        "Reference model without additional radiogenic heating",
        "#C2410C",
        "#FFF7ED",
        "#FED7AA",
        r_x,
        r_y,
        fig_h,
    )

    body_top = py + ph - hbar_h

    # Spacious plot axes + tall bottom zone for 22.4 pt legend & 21.4 pt 2-line note
    ax_left = px + 0.118
    ax_right = px + pw - 0.012
    ax_bot = py + 0.226
    ax_top = body_top - 0.008

    ax = fig.add_axes(
        [ax_left, ax_bot, ax_right - ax_left, ax_top - ax_bot],
        zorder=3,
    )
    ax.set_facecolor(BG_WHITE)

    mc = compute_site_heat_budget("Mare Crisium")
    ms = compute_site_heat_budget("Mare Serenitatis")

    # Vertical positions giving generous room for 2-line site headers + 20.4 pt metadata
    y_mc_exp = 3.58
    y_mc_obs = 2.74
    y_ms_exp = 1.16
    y_ms_obs = 0.32
    bar_h = 0.58

    ax.set_xlim(0.0, 28.0)
    ax.set_ylim(-0.20, 4.78)
    ax.set_xticks(np.arange(0, 22, 2))
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=1.15, zorder=0)
    ax.set_axisbelow(True)

    ax.axhline(2.24, color="#E2E8F0", linewidth=1.25, linestyle="--", zorder=1)

    def draw_site_group(
        y_exp: float,
        y_obs: float,
        site_title: str,
        meta_note: str,
        budget: dict,
    ) -> None:
        b_mid = float(budget["baseline_mid"])
        c_mid = float(budget["crustal_mid"])
        exp_lo, exp_hi = budget["expected_range"]
        exp_mid = float(budget["expected_mid"])
        q_obs = float(budget["observed"])
        q_err = budget["observed_err"]
        exc_mid = float(budget["excess_mid"])

        # Bold site title + large 20.2 pt italic metadata on its own clean sub-line!
        ax.text(
            0.25,
            y_exp + 0.80,
            site_title,
            fontsize=22.0,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="bottom",
            zorder=6,
        )
        ax.text(
            0.25,
            y_exp + 0.40,
            meta_note,
            fontsize=19.2,
            style="italic",
            color=MUTED_SLATE,
            ha="left",
            va="bottom",
            zorder=6,
        )

        # --- Expected bar ---
        ax.barh(
            y_exp, b_mid, height=bar_h, left=0.0,
            color=COL_BASELINE, edgecolor=BG_WHITE, linewidth=0.9, zorder=3,
        )
        ax.barh(
            y_exp, c_mid, height=bar_h, left=b_mid,
            color=COL_CRUST_BAR, edgecolor=BG_WHITE, linewidth=0.9, zorder=3,
        )
        cap_h = 0.16
        for lw_b, col_b, zo in [(4.8, BG_WHITE, 4), (2.8, DARK_SLATE, 5)]:
            ax.plot([exp_lo, exp_hi], [y_exp, y_exp], color=col_b, lw=lw_b, zorder=zo)
            ax.plot([exp_lo, exp_lo], [y_exp - cap_h, y_exp + cap_h], color=col_b, lw=lw_b, zorder=zo)
            ax.plot([exp_hi, exp_hi], [y_exp - cap_h, y_exp + cap_h], color=col_b, lw=lw_b, zorder=zo)

        ax.text(
            exp_hi + 0.45,
            y_exp,
            f"{int(exp_lo)}–{int(exp_hi)} mW/m²",
            fontsize=21.6,
            fontweight="bold",
            color=DARK_SLATE,
            ha="left",
            va="center",
            zorder=6,
        )

        # --- Observed bar ---
        ax.barh(
            y_obs, b_mid, height=bar_h, left=0.0,
            color=COL_BASELINE, edgecolor=BG_WHITE, linewidth=0.9, zorder=3,
        )
        ax.barh(
            y_obs, c_mid, height=bar_h, left=b_mid,
            color=COL_CRUST_BAR, edgecolor=BG_WHITE, linewidth=0.9, zorder=3,
        )
        ax.barh(
            y_obs, exc_mid, height=bar_h, left=exp_mid,
            color=COL_EXCESS, edgecolor=BG_WHITE, linewidth=0.9, zorder=3,
        )

        if q_err is not None:
            obs_lo = q_obs - q_err
            obs_hi = q_obs + q_err
            ax.text(
                0.5 * (exp_mid + obs_lo) - 0.12,
                y_obs,
                "Excess",
                fontsize=20.8,
                fontweight="bold",
                color=BG_WHITE,
                ha="center",
                va="center",
                path_effects=[pe.withStroke(linewidth=2.3, foreground="#8A3B0E")],
                zorder=6,
            )
            for lw_e, col_e, zo in [(5.0, BG_WHITE, 4), (2.9, NAVY, 5)]:
                ax.plot([obs_lo, obs_hi], [y_obs, y_obs], color=col_e, lw=lw_e, zorder=zo)
                ax.plot([obs_lo, obs_lo], [y_obs - cap_h, y_obs + cap_h], color=col_e, lw=lw_e, zorder=zo)
                ax.plot([obs_hi, obs_hi], [y_obs - cap_h, y_obs + cap_h], color=col_e, lw=lw_e, zorder=zo)
            ax.text(
                obs_hi + 0.45,
                y_obs,
                f"{int(q_obs)} ± {int(q_err)} mW/m²",
                fontsize=21.8,
                fontweight="bold",
                color=NAVY,
                ha="left",
                va="center",
                zorder=6,
            )
        else:
            ax.text(
                exp_mid + 0.5 * exc_mid,
                y_obs,
                "Excess",
                fontsize=21.2,
                fontweight="bold",
                color=BG_WHITE,
                ha="center",
                va="center",
                path_effects=[pe.withStroke(linewidth=2.3, foreground="#8A3B0E")],
                zorder=6,
            )
            ax.plot(
                [q_obs, q_obs],
                [y_obs - cap_h, y_obs + cap_h],
                color=NAVY,
                lw=3.1,
                zorder=5,
            )
            ax.text(
                q_obs + 0.45,
                y_obs,
                f"{int(q_obs)} mW/m²",
                fontsize=21.8,
                fontweight="bold",
                color=NAVY,
                ha="left",
                va="center",
                zorder=6,
            )

    draw_site_group(
        y_mc_exp,
        y_mc_obs,
        "Mare Crisium (Blue Ghost)",
        "Surface Th: 1.0–1.8 ppm · Basin fill: ~8 km",
        mc,
    )
    draw_site_group(
        y_ms_exp,
        y_ms_obs,
        "Mare Serenitatis margin (Apollo 17)",
        "Surface Th: 1.5–2.0 ppm · Regional basin fill: ~10 km",
        ms,
    )

    ax.set_yticks([y_ms_obs, y_ms_exp, y_mc_obs, y_mc_exp])
    ax.set_yticklabels(["Observed", "Reference\nmodel", "Observed", "Reference\nmodel"])
    ax.tick_params(axis="y", length=0, pad=8, labelsize=20.6, colors=DARK_SLATE)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() == "Observed":
            lbl.set_fontweight("bold")
            lbl.set_color(NAVY)
        else:
            lbl.set_color(SLATE)

    ax.tick_params(axis="x", labelsize=20.2, colors=DARK_SLATE, length=5, width=1.3)
    ax.set_xlabel("Heat flux (mW/m²)", fontsize=22.2, fontweight="bold", color=SLATE, labelpad=4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(DARK_SLATE)
    ax.spines["left"].set_linewidth(1.6)
    ax.spines["bottom"].set_color(DARK_SLATE)
    ax.spines["bottom"].set_linewidth(1.6)

    # Large single-column stacked legend (22.4 / 22.2 pt) + crisp 2-line italic note (22.6 pt)
    sw_w = 0.017
    sw_h = 0.0145
    lx = px + 0.024
    leg_ys = [py + 0.152, py + 0.125, py + 0.098, py + 0.071]

    legend_rows = [
        (COL_BASELINE, "Background mantle flux (4–7 mW/m²)", DARK_SLATE, "bold", 22.4),
        (COL_CRUST_BAR, "Crustal radiogenic (1–2 / 2–3 mW/m²)", DARK_SLATE, "bold", 22.4),
        (COL_EXCESS, "Inferred excess heat flux", COL_EXCESS_DARK, "bold", 22.4),
    ]
    for ly, (col_sw, label_txt, col_txt, wt_txt, fs_txt) in zip(leg_ys[:3], legend_rows):
        ax_bg.add_patch(
            patches.Rectangle((lx, ly - sw_h / 2.0), sw_w, sw_h, facecolor=col_sw, edgecolor="none", zorder=4)
        )
        ax_bg.text(
            lx + sw_w + 0.008,
            ly,
            label_txt,
            fontsize=fs_txt,
            fontweight=wt_txt,
            color=col_txt,
            ha="left",
            va="center",
            zorder=4,
        )

    ly4 = leg_ys[3]
    bx0 = lx + 0.001
    bx1 = lx + sw_w - 0.001
    ax_bg.plot([bx0, bx1], [ly4, ly4], color=DARK_SLATE, lw=2.9, zorder=4)
    ax_bg.plot([bx0, bx0], [ly4 - 0.006, ly4 + 0.006], color=DARK_SLATE, lw=2.9, zorder=4)
    ax_bg.plot([bx1, bx1], [ly4 - 0.006, ly4 + 0.006], color=DARK_SLATE, lw=2.9, zorder=4)
    ax_bg.text(
        lx + sw_w + 0.008,
        ly4,
        "Model range / observational uncertainty",
        fontsize=22.2,
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )

    # Spacious 2-line methodological note at 22.6 pt italic
    ax_bg.text(
        px + pw / 2.0,
        py + 0.028,
        "Midpoint bars; model ranges are not\nstatistical confidence intervals.",
        fontsize=22.6,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        linespacing=1.14,
        zorder=4,
    )


# =============================================================================
# Panel C: Proposed Subsurface Distribution (Full-width lower row)
# =============================================================================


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
    fig_h: float,
) -> None:
    """Build Panel C: Conceptual regional cross section from Oceanus Procellarum to Mare Crisium."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "C",
        "Proposed subsurface radioactive enrichment",
        "Surface thorium abundance (PKT) vs. inferred subcrustal KREEP-rich distribution",
        "#B45309",
        "#FFFBEB",
        "#FDE68A",
        r_x,
        r_y,
        fig_h,
    )

    body_top = py + ph - hbar_h
    pad_x = 0.012
    pad_b = 0.005
    pad_t = 0.003

    ax = fig.add_axes(
        [px + pad_x, py + pad_b, pw - 2.0 * pad_x, body_top - py - pad_b - pad_t],
        zorder=3,
    )
    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(-0.34, 7.74)
    ax.axis("off")

    x_left, x_right = 0.35, 19.65
    xs = np.linspace(x_left, x_right, 450)

    # Schematic lunar surface profile (West -> East)
    y_surf_base = np.full_like(xs, 5.14)
    ridge_proc_imb = 0.30 * np.exp(-((xs - 3.65) / 0.36) ** 2)
    ridge_apennines = 0.44 * np.exp(-((xs - 7.15) / 0.45) ** 2)
    ridge_ser_cris = 0.48 * np.exp(-((xs - 14.35) / 0.56) ** 2)
    crisium_dip = -0.12 * np.exp(-((xs - 17.25) / 1.45) ** 2)
    y_surf = y_surf_base + ridge_proc_imb + ridge_apennines + ridge_ser_cris + crisium_dip

    y_moho = (
        3.36
        + 0.18 * np.sin((xs - 1.5) * 0.50)
        - 0.16 * np.exp(-((xs - 7.15) / 0.85) ** 2)
        - 0.20 * np.exp(-((xs - 14.35) / 0.90) ** 2)
    )
    y_bot = 1.78

    # Upper Mantle polygon
    ax.fill(
        np.concatenate([xs, xs[::-1]]),
        np.concatenate([y_moho, np.full_like(xs, y_bot)]),
        facecolor=COL_MANTLE,
        edgecolor="none",
        zorder=2,
    )
    # Crust polygon
    ax.fill(
        np.concatenate([xs, xs[::-1]]),
        np.concatenate([y_surf, y_moho[::-1]]),
        facecolor=COL_CRUST,
        edgecolor="none",
        zorder=2,
    )

    def draw_mare_pond(x_a: float, x_b: float, depth: float) -> None:
        m_mask = (xs >= x_a) & (xs <= x_b)
        xm = xs[m_mask]
        ys_top = y_surf[m_mask]
        taper = np.sin(np.pi * (xm - x_a) / (x_b - x_a)) ** 0.7
        ys_bot = ys_top - depth * taper
        ax.fill(
            np.concatenate([xm, xm[::-1]]),
            np.concatenate([ys_top, ys_bot[::-1]]),
            facecolor=COL_BASALT,
            edgecolor="none",
            alpha=0.82,
            zorder=3,
        )

    draw_mare_pond(x_left, 3.25, 0.20)
    draw_mare_pond(4.05, 6.75, 0.20)
    draw_mare_pond(9.00, 12.60, 0.20)
    draw_mare_pond(15.35, 19.20, 0.20)

    # Highlight surface-defined PKT along top surface (Oceanus Procellarum + Mare Imbrium to A15)
    pkt_end = 7.95
    pkt_mask = xs <= pkt_end
    ax.plot(
        xs[pkt_mask],
        y_surf[pkt_mask] + 0.04,
        color=COL_EXCESS,
        linewidth=7.4,
        solid_capstyle="butt",
        zorder=4,
    )
    ax.plot(xs, y_surf, color="#6B5E52", linewidth=1.6, zorder=5)
    ax.plot([x_left, x_left], [y_bot, y_surf[0]], color="#574E47", lw=1.35, zorder=5)
    ax.plot([x_right, x_right], [y_bot, y_surf[-1]], color="#574E47", lw=1.35, zorder=5)
    ax.plot([x_left, x_right], [y_bot, y_bot], color="#574E47", lw=1.35, zorder=5)
    ax.plot(xs, y_moho, color="#574C44", linewidth=1.2, linestyle=":", alpha=0.75, zorder=3)

    # Discontinuous, laterally variable KREEP-rich enrichment lenses along crust-mantle transition
    pod_specs = [
        (0.58, 3.00, 0.24, 0.88),
        (3.45, 5.88, 0.26, 0.90),
        (6.32, 8.75, 0.23, 0.86),
        (9.20, 11.50, 0.21, 0.84),
        (11.98, 14.32, 0.24, 0.86),
        (14.80, 17.05, 0.21, 0.84),
        (17.48, 19.42, 0.20, 0.82),
    ]
    for x0, x1, half_t, alpha_p in pod_specs:
        pmask = (xs >= x0) & (xs <= x1)
        xp = xs[pmask]
        yc = y_moho[pmask] - 0.06
        s = (xp - x0) / (x1 - x0)
        profile = np.sin(np.pi * s) ** 0.42
        y_hi = yc + half_t * profile
        y_lo = yc - half_t * profile
        poly_x = np.concatenate([xp, xp[::-1]])
        poly_y = np.concatenate([y_hi, y_lo[::-1]])

        ax.fill(poly_x, poly_y, facecolor=COL_EXCESS, edgecolor="none", alpha=alpha_p, zorder=4)
        ax.plot(xp, y_hi, color=COL_EXCESS_DARK, lw=1.4, ls=(0, (4, 3)), zorder=5)
        ax.plot(xp, y_lo, color=COL_EXCESS_DARK, lw=1.4, ls=(0, (4, 3)), zorder=5)

    # Geographic basin labels directly inside the schematic crust (20.8-22.2 pt)
    ax.text(
        1.85,
        4.35,
        "Oceanus\nProcellarum",
        fontsize=20.8,
        fontweight="bold",
        color="#3D3127",
        ha="center",
        va="center",
        linespacing=1.04,
        zorder=6,
    )
    ax.text(
        5.35,
        4.35,
        "Mare\nImbrium",
        fontsize=20.8,
        fontweight="bold",
        color="#3D3127",
        ha="center",
        va="center",
        linespacing=1.04,
        zorder=6,
    )
    ax.text(
        10.75,
        4.37,
        "Mare Serenitatis",
        fontsize=21.0,
        fontweight="bold",
        color="#3D3127",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        14.15,
        4.68,
        "Crust",
        fontsize=22.4,
        fontweight="bold",
        color="#2B2118",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        17.30,
        4.48,
        "Mare Crisium",
        fontsize=21.0,
        fontweight="bold",
        color="#3D3127",
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        17.30,
        3.98,
        "Thin fill (~8 km)",
        fontsize=20.2,
        style="italic",
        color="#473A2E",
        ha="center",
        va="center",
        zorder=6,
    )

    # Subcrustal enrichment & mantle labels (22.2-22.8 pt)
    ax.text(
        10.0,
        2.78,
        "Hypothesized subcrustal radioactive enrichment",
        fontsize=22.2,
        fontweight="bold",
        color="#FFEDD5",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.18",
            facecolor="#5A3012",
            edgecolor=COL_EXCESS,
            linewidth=1.45,
            alpha=0.94,
        ),
        zorder=7,
    )
    ax.text(
        10.0,
        2.08,
        "Upper mantle",
        fontsize=22.6,
        fontweight="bold",
        color=BG_WHITE,
        ha="center",
        va="center",
        zorder=6,
    )

    # Surface-defined PKT bracket + enlarged 23.0 / 21.8 pt labels
    br_y = 5.96
    ax.plot([x_left, pkt_end], [br_y, br_y], color=COL_EXCESS_DARK, lw=2.8, zorder=6)
    ax.plot([x_left, x_left], [br_y - 0.22, br_y], color=COL_EXCESS_DARK, lw=2.8, zorder=6)
    ax.plot([pkt_end, pkt_end], [br_y - 0.22, br_y], color=COL_EXCESS_DARK, lw=2.8, zorder=6)
    ax.text(
        3.15,
        7.24,
        "Surface-defined PKT",
        fontsize=23.0,
        fontweight="bold",
        color=COL_EXCESS_DARK,
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        3.15,
        6.54,
        "(high surface Th)",
        fontsize=21.8,
        style="italic",
        color=COL_EXCESS_DARK,
        ha="center",
        va="center",
        zorder=6,
    )

    # Three heat-flow landing sites (23.0 / 21.4 pt, matching Figure 5A uncertainties!)
    sites_c = [
        {
            "x": 7.95,
            "name": "Apollo 15",
            "flux": "21 ± 3 mW/m² (PKT margin)",
            "color": COL_APOLLO,
            "edge": NAVY,
            "label_x": 8.15,
        },
        {
            "x": 12.60,
            "name": "Apollo 17",
            "flux": "16 ± 2 mW/m²",
            "color": COL_APOLLO,
            "edge": NAVY,
            "label_x": 12.80,
        },
        {
            "x": 17.30,
            "name": "Blue Ghost",
            "flux": "14 ± 2 mW/m²",
            "color": COL_BLUE_GHOST,
            "edge": NAVY,
            "label_x": 17.30,
        },
    ]

    for site in sites_c:
        sx = site["x"]
        sy = float(np.interp(sx, xs, y_surf))
        lx = site["label_x"]

        ax.plot([sx, sx], [sy + 0.14, 6.10], color=DARK_SLATE, lw=1.9, ls=(0, (4, 3)), zorder=5)

        ax.scatter(
            [sx],
            [sy + 0.02],
            s=235,
            facecolor=site["color"],
            edgecolor=site["edge"],
            linewidth=2.6,
            zorder=7,
        )

        ax.text(
            lx,
            7.24,
            site["name"],
            fontsize=23.0,
            fontweight="bold",
            color=NAVY if site["name"] != "Blue Ghost" else "#0369A1",
            ha="center",
            va="center",
            zorder=7,
        )
        ax.text(
            lx,
            6.56,
            site["flux"],
            fontsize=21.6,
            fontweight="bold" if site["name"] == "Blue Ghost" else "normal",
            color=DARK_SLATE,
            ha="center",
            va="center",
            zorder=7,
        )

    # Bottom dashed orange bracket + 23.0 pt bold extent label with generous vertical gaps
    bbr_y = 1.48
    ax.plot([x_left, x_right], [bbr_y, bbr_y], color=COL_EXCESS_DARK, lw=2.8, ls=(0, (6, 4)), zorder=6)
    ax.plot([x_left, x_left], [bbr_y, bbr_y + 0.20], color=COL_EXCESS_DARK, lw=2.8, zorder=6)
    ax.plot([x_right, x_right], [bbr_y, bbr_y + 0.20], color=COL_EXCESS_DARK, lw=2.8, zorder=6)

    ax.text(
        10.0,
        0.84,
        "Proposed extent of subcrustal enrichment (beyond surface-defined PKT)",
        fontsize=23.0,
        fontweight="bold",
        color=COL_EXCESS_DARK,
        ha="center",
        va="center",
        zorder=6,
    )

    # Bottom orientation & schematic note row at 22.8 pt with generous gap below red extent label
    ax.text(
        x_left,
        0.02,
        "← West",
        fontsize=22.8,
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        zorder=6,
    )
    ax.text(
        10.0,
        0.02,
        "Conceptual cross section (not to scale)",
        fontsize=22.8,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=6,
    )
    ax.text(
        x_right,
        0.02,
        "East →",
        fontsize=22.8,
        fontweight="bold",
        color=MUTED_SLATE,
        ha="right",
        va="center",
        zorder=6,
    )


# =============================================================================
# Main Figure Entry Point
# =============================================================================


def create_figure(
    png_path: Path = OUTPUT_FIG06_PNG,
    dpi: int = 250,
) -> None:
    """Compose and render Figure 6 to PNG."""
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

    # Taller landscape canvas (17.6 x 16.2 in, W/H = 1.09) giving generous vertical space
    # while keeping exact global/card typography proportions of Figures 3, 4, and 5
    fig_w, fig_h = 17.6, 16.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # 1. Global Title & Subtitle (identical physical sizing & spacing to Figures 3-5)
    fig.text(
        0.50,
        0.972,
        "Evidence for Subcrustal Radioactive Enrichment",
        fontsize=31.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.938,
        "Lunar heat-budget model, reference vs. observed fluxes, and proposed KREEP distribution",
        fontsize=25.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    r_x = 0.0145
    r_y = r_x * (fig_w / fig_h)
    hbar_h = 0.075 * (14.6 / fig_h)

    # 2. Upper Row: Panel A (~42%) and Panel B (~58%) — spacious 8.43 in tall!
    y_row1 = 0.396
    h_row1 = 0.520
    build_panel_a(fig, ax_bg, 0.012, y_row1, 0.408, h_row1, hbar_h, r_x, r_y, fig_h)
    build_panel_b(fig, ax_bg, 0.430, y_row1, 0.558, h_row1, hbar_h, r_x, r_y, fig_h)

    # 3. Lower Row: Full-width Panel C — 6.10 in tall!
    y_row2 = 0.010
    h_row2 = 0.376
    build_panel_c(fig, ax_bg, 0.012, y_row2, 0.976, h_row2, hbar_h, r_x, r_y, fig_h)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(fig_w * dpi)} x {int(fig_h * dpi)} px, W/H = {fig_w/fig_h:.2f})")


if __name__ == "__main__":
    create_figure()
