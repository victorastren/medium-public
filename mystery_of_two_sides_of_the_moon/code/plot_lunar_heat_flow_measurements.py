#!/usr/bin/env python3
"""
plot_lunar_heat_flow_measurements.py

Generates Figure 5 ("Measuring the Moon's Internal Heat") for the section
"Measuring the Moon's internal heat":
  - Panel A (Heat flow measurement sites):
      Near-side orthographic Lunar Prospector thorium map (identical colormap,
      0-12 ppm normalization, and projection to Figure 2B) with approximate
      PKT extent contour (Th = 3.5 ppm, contiguous main PKT region) and the
      three lunar heat-flow landing sites: Apollo 15 (21 mW/m^2), Apollo 17
      (16 mW/m^2), and Blue Ghost at Mare Crisium (14 +/- 2 mW/m^2).
  - Panel B (Subsurface measurement principle):
      Cross-sectional schematic of the Blue Ghost lander and LISTER pneumatic
      probe showing sequential excavation/measurement phases, incident solar
      radiation, depth-attenuated solar thermal waves, upward internal heat
      flux, and Fourier's law of thermal conduction q = k dT/dz.
  - Panel C (Subsurface thermal measurements at Mare Crisium):
      Two side-by-side depth profiles sharing an inverted 0-105 cm depth axis
      plotting the complete Nagihara et al. (2026) Table 1 dataset:
        - Left:  Equilibrium regolith temperature (deg C) vs. depth
        - Right: In situ LISTER conductivity vs. model-derived conductivity
                 (mW m^-1 K^-1), preserving all missing entries as NaN.

Reuses the exact canvas dimensions (17.6 x 14.6 in, 4400 x 3650 px at 250 dpi,
W/H = 1.21) and publication typography hierarchy of Figures 3 and 4.

Output:
  - images/fig05_lunar_heat_flow_measurements.png
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, label as ndimage_label
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.colorbar import ColorbarBase
from matplotlib.ticker import FixedFormatter, FixedLocator
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("code", "scripts") else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_lunar_hemispheric_dichotomy import (
    THORIUM_DAT,
    orthographic_latlon_grid,
    project_feature_xy,
    render_rgba_disk,
    sample_thorium_nearest,
)

OUTPUT_FIG05_PNG = PROJECT_DIR / "images" / "fig05_lunar_heat_flow_measurements.png"

# Editorial & typography color tokens identical to Figures 1-4
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
DARK_SLATE = "#1E293B"
SLATE = "#334155"
MUTED_SLATE = "#475569"
LIMB_COLOR = "#334155"
GRID_COLOR = "#E2E8F0"

# Functional palette for Figure 5 (harmonized with Figures 1-4)
COL_HEAT_FLUX = "#EA580C"     # Upward internal heat flux & model curve (warm orange)
COL_SOLAR = "#EAB308"         # Incident solar radiation (gold/yellow)
COL_SOLAR_WAVE = "#CA8A04"    # Solar-induced thermal wave (deep gold)
COL_DATA_BLUE = "#1D4ED8"     # Measured thermal data (crisp blue)
COL_REGOLITH = "#D6CEC2"      # Muted gray-brown regolith
COL_REGOLITH_DEEP = "#C5BCB0" # Deeper compacted regolith tone
COL_TUBE = "#64748B"          # Metallic deployment tube
COL_NEEDLE = "#C2410C"        # Heated thermal needle
COL_BLUE_GHOST = "#0EA5E9"    # Blue Ghost highlight marker (vivid sky blue, distinct from inferno)
COL_APOLLO = "#F8FAFC"        # Apollo 15 & 17 neutral high-contrast markers

# =============================================================================
# Verified Landing Site Coordinates & Nagihara et al. (2026) Table 1 Dataset
# =============================================================================

LANDING_SITES = {
    "Apollo 15": {
        "site": "Hadley–Apennine",
        "year": 1971,
        "lat_deg": 26.13,
        "lon_deg": 3.63,
        "flux_mw_m2": 21.0,
        "flux_err_mw_m2": 3.0,
        "flux_label": "21 ± 3 mW/m²",
    },
    "Apollo 17": {
        "site": "Taurus–Littrow",
        "year": 1972,
        "lat_deg": 20.19,
        "lon_deg": 30.77,
        "flux_mw_m2": 16.0,
        "flux_err_mw_m2": 2.0,
        "flux_label": "16 ± 2 mW/m²",
    },
    "Blue Ghost": {
        "site": "Mare Crisium",
        "year": 2025,
        "lat_deg": 18.5623,
        "lon_deg": 61.8103,
        "flux_mw_m2": 14.0,
        "flux_err_mw_m2": 2.0,
        "flux_label": "14 ± 2 mW/m²",
    },
}

# Complete numerical dataset from Nagihara et al. (2026), Table 1 (NaN = missing)
LISTER_TABLE1 = {
    "depth_cm": np.array(
        [28.8, 32.9, 39.5, 60.0, 78.3, 83.1, 94.7, 95.4, 96.7], dtype=np.float64
    ),
    "temp_c": np.array(
        [-15.567, -15.598, -15.969, -16.341, -16.147, -16.096, np.nan, -15.976, np.nan],
        dtype=np.float64,
    ),
    # Observations included vs. excluded from the Nagihara et al. (2026) heat-flow fit
    "temp_in_fit": np.array(
        [False, True, True, True, True, True, False, False, False], dtype=bool
    ),
    "k_insitu_mw_m_k": np.array(
        [10.0, 28.0, 30.0, 14.0, 9.0, np.nan, 17.0, np.nan, 14.0], dtype=np.float64
    ),
    "k_model_mw_m_k": np.array(
        [10.0, 11.0, 11.0, 13.0, 13.0, 13.0, 14.0, 14.0, 14.0], dtype=np.float64
    ),
}


# =============================================================================
# Physics & Data Processing Helpers
# =============================================================================


def fourier_conductive_heat_flux_mw_m2(
    k_mw_m_k: float | np.ndarray,
    dT_dz_k_m: float | np.ndarray,
) -> float | np.ndarray:
    """
    Compute upward conductive heat flux q = k * (dT/dz) in mW/m^2, where
    k is thermal conductivity in mW m^-1 K^-1 and dT/dz is vertical
    temperature gradient in K/m (with depth z positive downward).
    """
    k_arr = np.asarray(k_mw_m_k, dtype=np.float64)
    if np.any(k_arr < 0.0):
        raise ValueError("Thermal conductivity k must be non-negative.")
    q = k_arr * np.asarray(dT_dz_k_m, dtype=np.float64)
    return float(q) if (np.ndim(k_mw_m_k) == 0 and np.ndim(dT_dz_k_m) == 0) else q


def load_thorium_grid() -> np.ndarray:
    """Load the native 0.5 deg x 0.5 deg Lunar Prospector thorium grid (ppm)."""
    if not THORIUM_DAT.exists():
        raise FileNotFoundError(f"Missing Lunar Prospector thorium dataset: {THORIUM_DAT}")
    return np.fromfile(THORIUM_DAT, dtype=">i2").reshape(360, 720).astype(np.float32) / 10.0


def extract_main_pkt_field(
    th_disk: np.ndarray,
    inside_mask: np.ndarray,
    threshold_ppm: float = 3.5,
    smooth_sigma_px: float = 5.0,
) -> np.ndarray:
    """
    Return a smooth scalar field equal to smoothed Th inside the largest
    contiguous region where Th >= threshold_ppm (excluding isolated pockets
    outside the Procellarum KREEP Terrane) for clean contour plotting.
    """
    th_filled = np.where(inside_mask, th_disk, 0.0).astype(np.float64)
    th_smooth = gaussian_filter(th_filled, sigma=smooth_sigma_px)
    above = (th_smooth >= threshold_ppm) & inside_mask
    labeled, n_comp = ndimage_label(above)
    if n_comp == 0:
        return np.zeros_like(th_smooth)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    largest_id = int(np.argmax(sizes))
    # Retain only the contiguous main PKT region (smoothly clamped outside)
    pkt_mask = labeled == largest_id
    return np.where(pkt_mask, th_smooth, np.minimum(th_smooth, threshold_ppm - 0.15))


# =============================================================================
# Shared Card Header Helper (Exact Figures 3 & 4 Hierarchy)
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
    """Draw a rounded Figure 3/4-style panel card with identical badge and typography."""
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


def draw_orthographic_graticule(ax: plt.Axes) -> None:
    """Draw a delicate 30-degree orthographic graticule inside the unit disk."""
    lons_line = np.radians(np.linspace(-90.0, 90.0, 181))
    for lat_d in (-60.0, -30.0, 0.0, 30.0, 60.0):
        lat_r = math.radians(lat_d)
        xs = math.cos(lat_r) * np.sin(lons_line)
        ys = np.full_like(xs, math.sin(lat_r))
        ax.plot(xs, ys, color="#FFFFFF", linewidth=0.75, alpha=0.22, zorder=3)

    lats_line = np.radians(np.linspace(-90.0, 90.0, 181))
    for lon_d in (-60.0, -30.0, 0.0, 30.0, 60.0):
        lon_r = math.radians(lon_d)
        xs = np.cos(lats_line) * math.sin(lon_r)
        ys = np.sin(lats_line)
        ax.plot(xs, ys, color="#FFFFFF", linewidth=0.75, alpha=0.22, zorder=3)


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
    fig_w: float,
    fig_h: float,
    n_disk_px: int = 800,
) -> None:
    """Build Panel A: Near-side thorium map, PKT contour, and heat-flow sites."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "A",
        "Heat-flow measurement sites",
        "Near-side thorium abundance and landing sites",
        "#C2410C",
        "#FFFBEB",
        "#FDE68A",
        r_x,
        r_y,
    )

    body_top = py + ph - hbar_h
    thorium_ppm = load_thorium_grid()

    extent_lim = 1.02
    near_lat, near_lon, near_inside, near_alpha = orthographic_latlon_grid(
        lon0_deg=0.0, n_px=n_disk_px, extent_lim=extent_lim
    )
    th_disk = sample_thorium_nearest(thorium_ppm, near_lat, near_lon)

    cmap_th = matplotlib.colormaps["inferno"]
    norm_th = mcolors.Normalize(vmin=0.0, vmax=12.0)
    rgba_th = render_rgba_disk(th_disk, near_alpha, cmap=cmap_th, norm=norm_th)

    # Larger Moon disk on left half of Panel A, leaving right column open for 3 mission callouts
    ax_half_h = 0.131
    ax_half_w = ax_half_h * (fig_h / fig_w)
    cx_disk = px + 0.130
    cy_disk = py + 0.234

    ax_map = fig.add_axes(
        [cx_disk - ax_half_w, cy_disk - ax_half_h, 2.0 * ax_half_w, 2.0 * ax_half_h],
        zorder=3,
    )
    ax_map.imshow(
        rgba_th,
        extent=[-extent_lim, extent_lim, -extent_lim, extent_lim],
        origin="upper",
        interpolation="bilinear",
        zorder=2,
    )
    draw_orthographic_graticule(ax_map)

    # Contiguous main PKT approximate boundary (Th = 3.5 ppm)
    pkt_field = extract_main_pkt_field(th_disk, near_inside, threshold_ppm=3.5, smooth_sigma_px=5.5)
    xs_g = np.linspace(-extent_lim, extent_lim, n_disk_px)
    ys_g = np.linspace(extent_lim, -extent_lim, n_disk_px)
    cs = ax_map.contour(
        xs_g,
        ys_g,
        pkt_field,
        levels=[3.5],
        colors=["#FFFFFF"],
        linestyles=["--"],
        linewidths=[2.3],
        zorder=5,
    )
    for col in cs.collections if hasattr(cs, "collections") else []:
        col.set_path_effects([pe.withStroke(linewidth=3.8, foreground="#0F172A", alpha=0.80)])

    ax_map.add_patch(
        patches.Circle((0.0, 0.0), radius=1.0, fill=False, edgecolor=LIMB_COLOR, linewidth=1.7, zorder=6)
    )
    ax_map.set_xlim(-extent_lim, extent_lim)
    ax_map.set_ylim(-extent_lim, extent_lim)
    ax_map.set_aspect("equal")
    ax_map.axis("off")

    # Enlarged geographical region labels on larger Moon disk (4 requested basins; Mare Crisium named in Blue Ghost callout)
    geo_style = dict(
        fontsize=16.8,
        style="italic",
        fontweight="bold",
        color="#F8FAFC",
        ha="center",
        va="center",
        zorder=7,
        path_effects=[pe.withStroke(linewidth=3.0, foreground="#0F172A", alpha=0.88)],
    )
    x_op, y_op = project_feature_xy(7.0, -54.0, 0.0)
    ax_map.text(x_op, y_op, "Oceanus\nProcellarum", linespacing=1.04, **geo_style)
    x_mi, y_mi = project_feature_xy(36.0, -30.0, 0.0)
    ax_map.text(x_mi, y_mi, "Mare\nImbrium", linespacing=1.04, **geo_style)
    x_ms, y_ms = project_feature_xy(43.0, 15.0, 0.0)
    ax_map.text(
        x_ms,
        y_ms,
        "Mare\nSerenitatis",
        fontsize=15.0,
        style="italic",
        fontweight="bold",
        color="#E2E8F0",
        ha="center",
        va="center",
        linespacing=1.00,
        zorder=7,
        path_effects=[pe.withStroke(linewidth=2.6, foreground="#0F172A", alpha=0.88)],
    )

    # Plot the 3 verified landing sites with IDENTICAL marker sizes; highlight Blue Ghost via color
    marker_size = 165
    for m_name, m_face in [
        ("Apollo 15", COL_APOLLO),
        ("Apollo 17", COL_APOLLO),
        ("Blue Ghost", COL_BLUE_GHOST),
    ]:
        info = LANDING_SITES[m_name]
        mx, my = project_feature_xy(info["lat_deg"], info["lon_deg"], 0.0)
        ax_map.scatter([mx], [my], s=marker_size + 56, facecolor=BG_WHITE, edgecolor="none", zorder=9)
        ax_map.scatter([mx], [my], s=marker_size, facecolor=m_face, edgecolor=NAVY, linewidth=1.8, zorder=10)

    # Convert figure (ax_bg) coords -> ax_map data coords so straight leaders sit ON TOP of the Moon disk (zorder=8)
    def fig_to_disk(fx: float, fy: float) -> tuple[float, float]:
        return (
            ((fx - cx_disk) / ax_half_w) * extent_lim,
            ((fy - cy_disk) / ax_half_h) * extent_lim,
        )

    def add_right_mission_callout(
        m_name: str,
        box_x: float,
        box_y: float,
        label_text: str,
        text_color: str,
        pill_bg: str,
        pill_edge: str,
    ) -> None:
        info = LANDING_SITES[m_name]
        mx, my = project_feature_xy(info["lat_deg"], info["lon_deg"], 0.0)
        bx_d, by_d = fig_to_disk(box_x, box_y)
        line = ax_map.plot(
            [mx, bx_d],
            [my, by_d],
            color=DARK_SLATE,
            linewidth=1.65,
            solid_capstyle="round",
            clip_on=False,
            zorder=8,
        )[0]
        line.set_path_effects([pe.withStroke(linewidth=3.4, foreground=BG_WHITE, alpha=0.92)])
        ax_map.text(
            bx_d + 0.04,
            by_d,
            label_text,
            fontsize=19.2,
            fontweight="bold",
            color=text_color,
            ha="left",
            va="center",
            linespacing=1.16,
            clip_on=False,
            bbox=dict(
                boxstyle="round,pad=0.28,rounding_size=0.18",
                facecolor=pill_bg,
                edgecolor=pill_edge,
                linewidth=1.4,
            ),
            zorder=11,
        )

    col_x = px + 0.270
    # Three strictly non-crossing straight leaders ordered Apollo 15 (top) -> Apollo 17 (mid, clear above Blue Ghost) -> Blue Ghost (bottom)
    add_right_mission_callout(
        "Apollo 15",
        col_x,
        py + 0.344,
        label_text=f"Apollo 15 (1971)\n{LANDING_SITES['Apollo 15']['flux_label']}",
        text_color=NAVY,
        pill_bg=BG_WHITE,
        pill_edge="#94A3B8",
    )
    add_right_mission_callout(
        "Apollo 17",
        col_x,
        py + 0.278,
        label_text=f"Apollo 17 (1972)\n{LANDING_SITES['Apollo 17']['flux_label']}",
        text_color=NAVY,
        pill_bg=BG_WHITE,
        pill_edge="#94A3B8",
    )
    add_right_mission_callout(
        "Blue Ghost",
        col_x,
        py + 0.170,
        label_text="Blue Ghost (2025)\nMare Crisium\n14 ± 2 mW/m²",
        text_color="#0C4A6E",
        pill_bg="#F0F9FF",
        pill_edge=COL_BLUE_GHOST,
    )

    # Horizontal Thorium colorbar beneath the disk (identical inferno 0-12 ppm normalization to Figure 2B)
    cbar_x = px + 0.032
    cbar_w = 0.264
    cbar_y = py + 0.076
    cbar_h = 0.015
    cax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h], zorder=4)
    cb = ColorbarBase(cax, cmap=cmap_th, norm=norm_th, orientation="horizontal", extend="max", extendfrac=0.06)
    cb.outline.set_edgecolor("#64748B")
    cb.outline.set_linewidth(1.15)
    cax.xaxis.set_major_locator(FixedLocator([0, 3, 6, 9, 12]))
    cax.xaxis.set_major_formatter(FixedFormatter(["0", "3", "6", "9", "12"]))
    cax.tick_params(
        axis="x",
        which="major",
        labelsize=18.6,
        labelcolor=DARK_SLATE,
        length=4.5,
        width=1.2,
        color="#64748B",
        pad=3.0,
    )
    ax_bg.text(
        cbar_x + cbar_w + 0.024,
        cbar_y + cbar_h / 2.0,
        "Surface Th\n(ppm)",
        fontsize=19.0,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
        linespacing=1.08,
        zorder=4,
    )

    # Bottom key strip inside Panel A explaining the 3.5 ppm PKT contour (enlarged to 20.6 pt bold)
    key_y = py + 0.009
    key_h = 0.038
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px + 0.012, key_y),
            pw - 0.024,
            key_h,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=1.25,
            zorder=3,
        )
    )
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px + 0.022, key_y + 0.009),
            0.040,
            0.020,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor="#4A1D6B",
            edgecolor=SLATE,
            linewidth=0.85,
            zorder=4,
        )
    )
    ax_bg.plot(
        [px + 0.026, px + 0.058],
        [key_y + key_h / 2.0, key_y + key_h / 2.0],
        color=BG_WHITE,
        linestyle="--",
        linewidth=2.2,
        zorder=5,
    )
    ax_bg.text(
        px + 0.072,
        key_y + key_h / 2.0,
        "Th = 3.5 ppm (approximate PKT extent)",
        fontsize=20.6,
        fontweight="bold",
        color=DARK_SLATE,
        ha="left",
        va="center",
        zorder=5,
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
    """Build Panel B: Cross-sectional schematic of LISTER measurement & heat fluxes."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "B",
        "Subsurface measurement principle",
        "LISTER probe and competing heat fluxes",
        SLATE,
        "#F1F5F9",
        "#CBD5E1",
        r_x,
        r_y,
    )

    # Main schematic axes above the taller, enlarged bottom Fourier's law box
    ax_b = fig.add_axes([px + 0.012, py + 0.084, pw - 0.024, ph - hbar_h - 0.092], zorder=3)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    y_surf = 0.65
    x_col0, x_col1 = 0.165, 0.988
    x_probe = 0.510

    # 1. Subsurface regolith layer (muted gray-brown with subtle vertical compaction tint & fine stippling)
    ax_b.add_patch(
        patches.Rectangle((x_col0, 0.02), x_col1 - x_col0, y_surf - 0.02, facecolor=COL_REGOLITH, edgecolor="none", zorder=1)
    )
    ax_b.add_patch(
        patches.Rectangle((x_col0, 0.02), x_col1 - x_col0, 0.22, facecolor=COL_REGOLITH_DEEP, edgecolor="none", alpha=0.55, zorder=1)
    )
    rng = np.random.default_rng(42)
    gx = rng.uniform(x_col0 + 0.015, x_col1 - 0.015, 220)
    gy = rng.uniform(0.04, y_surf - 0.02, 220)
    keep = np.abs(gx - x_probe) > 0.036
    ax_b.scatter(gx[keep], gy[keep], s=rng.uniform(4.0, 14.0, int(keep.sum())), color="#8C8070", alpha=0.35, edgecolors="none", zorder=2)

    # Surface horizon line & regolith frame
    ax_b.plot([x_col0, x_col1], [y_surf, y_surf], color="#57534E", linewidth=2.2, zorder=4)
    ax_b.add_patch(
        patches.Rectangle((x_col0, 0.02), x_col1 - x_col0, y_surf - 0.02, fill=False, edgecolor="#78716C", linewidth=1.2, zorder=4)
    )

    # 2. Left depth axis (z downward from 0 to ~1 m; upright "Depth z" label cleanly above 0)
    ax_b.add_patch(
        patches.FancyArrowPatch(
            (0.130, y_surf + 0.01),
            (0.130, 0.03),
            arrowstyle="->,head_width=4.6,head_length=6.0",
            color=DARK_SLATE,
            linewidth=2.0,
            zorder=5,
        )
    )
    for y_tk, lbl_tk in [(y_surf, "0"), (0.385, "0.5 m"), (0.120, "~1 m")]:
        ax_b.plot([0.115, 0.145], [y_tk, y_tk], color=DARK_SLATE, linewidth=1.45, zorder=5)
        ax_b.text(0.106, y_tk, lbl_tk, fontsize=17.8, fontweight="bold", color=DARK_SLATE, ha="right", va="center", zorder=6)
    ax_b.text(0.080, y_surf + 0.085, "Depth z", fontsize=18.2, fontweight="bold", color=NAVY, ha="center", va="center", zorder=6)

    # 3. Simplified Blue Ghost Lander silhouette resting on surface at x = x_probe
    ax_b.plot([x_probe - 0.072, x_probe - 0.120], [y_surf + 0.105, y_surf], color=SLATE, linewidth=3.2, zorder=5)
    ax_b.plot([x_probe + 0.072, x_probe + 0.120], [y_surf + 0.105, y_surf], color=SLATE, linewidth=3.2, zorder=5)
    for x_pad in (x_probe - 0.120, x_probe + 0.120):
        ax_b.plot([x_pad - 0.020, x_pad + 0.020], [y_surf + 0.005, y_surf + 0.005], color=NAVY, linewidth=3.6, zorder=6)
    ax_b.add_patch(
        patches.FancyBboxPatch(
            (x_probe - 0.082, y_surf + 0.082),
            0.164,
            0.110,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor="#D4A017",
            edgecolor="#78350F",
            linewidth=1.5,
            zorder=6,
        )
    )
    ax_b.add_patch(
        patches.Rectangle(
            (x_probe - 0.029, y_surf + 0.034),
            0.058,
            0.050,
            facecolor="#475569",
            edgecolor=NAVY,
            linewidth=1.2,
            zorder=7,
        )
    )
    ax_b.text(x_probe - 0.010, y_surf + 0.255, "Blue Ghost\nlander", fontsize=18.2, fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.06, zorder=8)

    # 4. Excavated borehole, metallic deployment tube, gas nozzle, and enlarged thermal needle
    y_hole_bot = 0.235
    y_needle_bot = 0.125
    ax_b.add_patch(
        patches.Rectangle(
            (x_probe - 0.022, y_hole_bot),
            0.044,
            y_surf - y_hole_bot,
            facecolor="#F8FAFC",
            edgecolor="#78716C",
            linewidth=1.1,
            zorder=4,
        )
    )
    ax_b.add_patch(
        patches.Rectangle(
            (x_probe - 0.011, y_hole_bot + 0.012),
            0.022,
            (y_surf + 0.036) - (y_hole_bot + 0.012),
            facecolor=COL_TUBE,
            edgecolor=NAVY,
            linewidth=1.15,
            zorder=6,
        )
    )
    ax_b.add_patch(
        patches.Polygon(
            [
                [x_probe - 0.016, y_hole_bot + 0.036],
                [x_probe + 0.016, y_hole_bot + 0.036],
                [x_probe + 0.010, y_hole_bot + 0.005],
                [x_probe - 0.010, y_hole_bot + 0.005],
            ],
            closed=True,
            facecolor="#334155",
            edgecolor=NAVY,
            linewidth=1.0,
            zorder=7,
        )
    )
    ax_b.add_patch(
        patches.Polygon(
            [
                [x_probe - 0.009, y_hole_bot + 0.006],
                [x_probe + 0.009, y_hole_bot + 0.006],
                [x_probe + 0.007, y_needle_bot + 0.025],
                [x_probe, y_needle_bot],
                [x_probe - 0.007, y_needle_bot + 0.025],
            ],
            closed=True,
            facecolor=COL_NEEDLE,
            edgecolor="#431407",
            linewidth=1.25,
            zorder=8,
        )
    )

    # 5. Incident solar radiation arrows shifted right, well clear of "Depth z" axis label
    for dx_sun in (-0.046, 0.0, 0.046):
        x_s0 = 0.272 + dx_sun
        ax_b.add_patch(
            patches.FancyArrowPatch(
                (x_s0 - 0.026, 0.88),
                (x_s0 + 0.014, y_surf + 0.022),
                arrowstyle="->,head_width=5.0,head_length=6.4",
                color=COL_SOLAR,
                linewidth=2.9,
                zorder=6,
            )
        )
    ax_b.text(0.205, 0.945, "Solar radiation", fontsize=19.6, fontweight="bold", color="#A16207", ha="center", va="center", zorder=8)

    # 6. Downward decaying solar-induced thermal waves (wavy dashed gold line fully visible at x=0.215, label beside it)
    y_wave = np.linspace(y_surf - 0.022, 0.285, 160)
    depth_frac = (y_surf - y_wave) / (y_surf - 0.285)
    amp = 0.027 * np.exp(-1.50 * depth_frac)
    x_wave = 0.215 + amp * np.sin(3.5 * 2.0 * math.pi * depth_frac)
    ax_b.plot(x_wave, y_wave, color=COL_SOLAR_WAVE, linestyle="--", linewidth=2.6, zorder=5)
    ax_b.add_patch(
        patches.FancyArrowPatch(
            (x_wave[-6], y_wave[-6]),
            (x_wave[-1], y_wave[-1] - 0.028),
            arrowstyle="->,head_width=5.0,head_length=6.0",
            color=COL_SOLAR_WAVE,
            linewidth=2.6,
            zorder=6,
        )
    )
    ax_b.text(
        0.362,
        0.465,
        "Solar thermal\nwaves\n(decay with\ndepth)",
        fontsize=16.6,
        fontweight="bold",
        color="#854D0E",
        ha="center",
        va="center",
        linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEFCE8", edgecolor="#FDE047", alpha=0.92, linewidth=1.0),
        zorder=7,
    )

    # 7. Upward internal heat flux arrows rising cleanly ABOVE the "Internal heat flux (q)" label
    for x_q in (0.215, 0.315, 0.415):
        ax_b.add_patch(
            patches.FancyArrowPatch(
                (x_q, 0.135),
                (x_q, 0.252),
                arrowstyle="->,head_width=5.2,head_length=6.5",
                color=COL_HEAT_FLUX,
                linewidth=2.9,
                zorder=6,
            )
        )
    ax_b.text(
        0.198,
        0.076,
        "Internal heat flux (q)",
        fontsize=17.4,
        fontweight="bold",
        color="#9A3412",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF7ED", edgecolor="#FDBA74", alpha=0.94, linewidth=1.1),
        zorder=8,
    )

    # 8. Clean right-side labels pointing to deployment tube, gas nozzle, and thermal needle
    def label_probe(anchor_xy: tuple[float, float], text_xy: tuple[float, float], txt: str, col: str = DARK_SLATE) -> None:
        line = ax_b.plot([anchor_xy[0], text_xy[0] - 0.012], [anchor_xy[1], text_xy[1]], color=DARK_SLATE, linewidth=1.35, zorder=8)[0]
        line.set_path_effects([pe.withStroke(linewidth=2.6, foreground=BG_WHITE, alpha=0.88)])
        ax_b.text(text_xy[0], text_xy[1], txt, fontsize=17.2, fontweight="bold", color=col, ha="left", va="center", linespacing=1.08, zorder=9)

    label_probe((x_probe + 0.015, 0.53), (0.605, 0.54), "Deployment tube\n& borehole")
    label_probe((x_probe + 0.016, y_hole_bot + 0.022), (0.605, 0.35), "N₂ gas nozzle\n(excavation)")
    label_probe((x_probe + 0.010, 0.175), (0.605, 0.15), "Thermal needle\nin unexcavated\nregolith (98.3 cm)", col="#9A3412")

    # Enlarged 3-step sequential cycle callout at upper right above the surface (18.2 / 17.6 pt bold!)
    ax_b.add_patch(
        patches.FancyBboxPatch(
            (0.635, 0.700),
            0.354,
            0.278,
            boxstyle="round,pad=0.0,rounding_size=0.018",
            facecolor=BG_WHITE,
            edgecolor="#CBD5E1",
            linewidth=1.3,
            zorder=7,
        )
    )
    ax_b.text(0.812, 0.935, "Sequential cycle:", fontsize=18.2, fontweight="bold", color=NAVY, ha="center", va="center", zorder=8)
    ax_b.text(0.655, 0.862, "1. N₂ excavation", fontsize=17.6, fontweight="bold", color=SLATE, ha="left", va="center", zorder=8)
    ax_b.text(0.655, 0.798, "2. Equilibrate T", fontsize=17.6, fontweight="bold", color=COL_DATA_BLUE, ha="left", va="center", zorder=8)
    ax_b.text(0.655, 0.734, "3. Heat for k", fontsize=17.6, fontweight="bold", color=COL_HEAT_FLUX, ha="left", va="center", zorder=8)

    # 9. Bottom Fourier's law box inside Panel B with significantly enlarged 22.8 pt symbol legend
    eq_w = pw - 0.020
    eq_h = 0.066
    eq_x = px + 0.010
    eq_y = py + 0.008
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (eq_x, eq_y),
            eq_w,
            eq_h,
            boxstyle="round,pad=0.0,rounding_size=0.009",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=1.35,
            zorder=3,
        )
    )
    ax_bg.text(
        eq_x + 0.010,
        eq_y + eq_h / 2.0,
        r"$\mathbf{q = k\,\frac{dT}{dz}}$",
        fontsize=24.0,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    ax_bg.text(
        eq_x + 0.120,
        eq_y + eq_h / 2.0,
        "z: depth · T: temperature\nk: conductivity · q: heat flux",
        fontsize=22.4,
        style="italic",
        color=DARK_SLATE,
        ha="left",
        va="center",
        linespacing=1.18,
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
) -> None:
    """Build Panel C: Mare Crisium LISTER temperature & thermal conductivity profiles."""
    draw_panel_card(
        ax_bg,
        px,
        py,
        pw,
        ph,
        hbar_h,
        "C",
        "Subsurface thermal measurements at Mare Crisium",
        "LISTER equilibrium temperature, conductivity, and thermal model (Nagihara et al., 2026)",
        COL_DATA_BLUE,
        "#EFF6FF",
        "#BFDBFE",
        r_x,
        r_y,
    )

    depth = LISTER_TABLE1["depth_cm"]
    temp_c = LISTER_TABLE1["temp_c"]
    k_insitu = LISTER_TABLE1["k_insitu_mw_m_k"]
    k_model = LISTER_TABLE1["k_model_mw_m_k"]

    # Two taller side-by-side plots sharing the same inverted vertical depth axis (0 to 111 cm)
    plot_y = py + 0.064
    plot_h = ph - hbar_h - 0.106
    w_plot = 0.408
    ax_t = fig.add_axes([px + 0.072, plot_y, w_plot, plot_h], zorder=3)
    ax_k = fig.add_axes([px + 0.530, plot_y, w_plot, plot_h], sharey=ax_t, zorder=3)

    for ax_p, sub_title in [
        (ax_t, "Equilibrium regolith temperature"),
        (ax_k, "Thermal conductivity"),
    ]:
        ax_p.set_facecolor(BG_WHITE)
        ax_p.grid(True, linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
        ax_p.set_axisbelow(True)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)
        ax_p.spines["left"].set_color("#94A3B8")
        ax_p.spines["bottom"].set_color("#94A3B8")
        ax_p.tick_params(
            axis="both",
            which="major",
            labelsize=18.6,
            labelcolor=DARK_SLATE,
            length=5.5,
            width=1.2,
            color="#94A3B8",
        )
        ax_p.set_title(sub_title, fontsize=21.2, fontweight="bold", color=NAVY, pad=10)

    # Shared inverted depth axis (0 to 110 cm so 18.4 pt "Max needle penetration (98.3 cm)" fits cleanly underneath)
    ax_t.set_ylim(111.0, 0.0)
    ax_t.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
    ax_t.set_ylabel("Depth below surface (cm)", fontsize=20.4, fontweight="bold", color=SLATE, labelpad=10)
    plt.setp(ax_k.get_yticklabels(), visible=False)

    # ---- Left Plot: Equilibrium Regolith Temperature ----
    valid_t = np.isfinite(temp_c)
    in_fit = LISTER_TABLE1["temp_in_fit"] & valid_t
    excl_fit = (~LISTER_TABLE1["temp_in_fit"]) & valid_t
    # Subtle solar-wave vs internal-gradient depth shading
    ax_t.axhspan(0.0, 60.0, facecolor="#FEF3C7", alpha=0.38, zorder=1)
    ax_t.axhline(60.0, color="#D97706", linestyle=":", linewidth=1.6, alpha=0.80, zorder=2)
    ax_t.axhline(98.3, color="#64748B", linestyle="-.", linewidth=1.4, alpha=0.78, zorder=2)

    ax_t.plot(
        temp_c[valid_t],
        depth[valid_t],
        color=COL_DATA_BLUE,
        linestyle="--",
        linewidth=2.0,
        alpha=0.55,
        zorder=4,
    )
    ax_t.scatter(
        temp_c[in_fit],
        depth[in_fit],
        s=155,
        facecolor=COL_DATA_BLUE,
        edgecolor=BG_WHITE,
        linewidth=1.8,
        label="Used in heat-flow fit",
        zorder=6,
    )
    ax_t.scatter(
        temp_c[excl_fit],
        depth[excl_fit],
        s=155,
        facecolor=BG_WHITE,
        edgecolor=COL_DATA_BLUE,
        linewidth=2.6,
        label="Excluded from fit",
        zorder=7,
    )

    ax_t.set_xlim(-16.58, -15.32)
    ax_t.xaxis.set_major_locator(FixedLocator([-16.5, -16.25, -16.0, -15.75, -15.5]))
    ax_t.xaxis.set_major_formatter(FixedFormatter(["−16.5", "−16.25", "−16.0", "−15.75", "−15.5"]))
    ax_t.set_xlabel("Equilibrium temperature (°C)", fontsize=20.4, fontweight="bold", color=SLATE, labelpad=8)

    leg_t = ax_t.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=CARD_BORDER,
        framealpha=0.96,
        fontsize=18.2,
        handletextpad=0.40,
        borderpad=0.38,
    )
    for txt in leg_t.get_texts():
        txt.set_fontweight("bold")
        txt.set_color(DARK_SLATE)

    ax_t.text(
        -15.35,
        14.0,
        "Solar thermal wave\nreverses gradient",
        fontsize=18.6,
        fontweight="bold",
        style="italic",
        color="#92400E",
        ha="right",
        va="center",
        linespacing=1.14,
        zorder=5,
    )
    ax_t.annotate(
        "dT/dz > 0 below 60 cm\n(internal heat signature)",
        xy=(-16.08, 84.0),
        xytext=(-15.86, 77.0),
        fontsize=18.0,
        fontweight="bold",
        color="#1E3A8A",
        ha="left",
        va="center",
        linespacing=1.12,
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#1E3A8A", lw=1.7),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.1),
        zorder=7,
    )
    ax_t.text(
        -16.54,
        105.0,
        "Max needle penetration (98.3 cm)",
        fontsize=18.2,
        style="italic",
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="center",
        zorder=5,
    )

    # ---- Right Plot: In Situ vs. Model-Derived Thermal Conductivity ----
    valid_k = np.isfinite(k_insitu)
    ax_k.axhline(98.3, color="#64748B", linestyle="-.", linewidth=1.35, alpha=0.75, zorder=2)

    ax_k.plot(
        k_model,
        depth,
        color=COL_HEAT_FLUX,
        linewidth=3.4,
        marker="D",
        markersize=8.5,
        markerfacecolor="#FFF7ED",
        markeredgecolor=COL_HEAT_FLUX,
        markeredgewidth=2.0,
        label="Thermal model (Nagihara et al., 2026)",
        zorder=5,
    )
    ax_k.scatter(
        k_insitu[valid_k],
        depth[valid_k],
        s=155,
        facecolor=COL_DATA_BLUE,
        edgecolor=BG_WHITE,
        linewidth=2.0,
        label="Measured in situ (LISTER)",
        zorder=6,
    )

    ax_k.set_xlim(0.0, 38.5)
    ax_k.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20, 25, 30, 35]))
    ax_k.set_xlabel("Thermal conductivity (mW m⁻¹ K⁻¹)", fontsize=20.4, fontweight="bold", color=SLATE, labelpad=8)

    # Annotate local high-k anomaly at 32.9-39.5 cm — kept strictly inside the plot boundaries
    ax_k.annotate(
        "Local high-k anomaly\n(regolith heterogeneity)",
        xy=(29.5, 40.5),
        xytext=(18.2, 54.0),
        fontsize=17.4,
        fontweight="bold",
        color=DARK_SLATE,
        ha="left",
        va="center",
        linespacing=1.10,
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color=DARK_SLATE, lw=1.6),
        bbox=dict(boxstyle="round,pad=0.20", facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.1),
        zorder=7,
    )

    # Legend cleanly in the 0-24 cm data-free top band (zero touch with 28.8 cm or 32.9 cm points!)
    leg = ax_k.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 1.00),
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=CARD_BORDER,
        framealpha=0.96,
        fontsize=17.0,
        handletextpad=0.45,
        borderpad=0.30,
        labelspacing=0.25,
    )
    for txt in leg.get_texts():
        txt.set_fontweight("bold")
        txt.set_color(DARK_SLATE)

    # Highlighted Mare Crisium inferred heat-flux box strictly inside [19..37] and ABOVE the 98.3 cm line
    ax_k.text(
        28.2,
        80.5,
        "Inferred internal\nheat flux\n14 ± 2 mW/m²",
        fontsize=18.2,
        fontweight="bold",
        color="#9A3412",
        ha="center",
        va="center",
        linespacing=1.14,
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.20",
            facecolor="#FFF7ED",
            edgecolor="#FDBA74",
            linewidth=1.5,
        ),
        zorder=7,
    )


# =============================================================================
# Main Figure Entry Point
# =============================================================================


def create_figure(
    png_path: Path = OUTPUT_FIG05_PNG,
    dpi: int = 250,
) -> None:
    """Compose and render Figure 5 to PNG."""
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

    # 1. Global Title & Subtitle (identical hierarchy to Figures 3 & 4)
    fig.text(
        0.50,
        0.969,
        "Measuring the Moon’s Internal Heat",
        fontsize=31.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.931,
        "Heat-flow measurement sites, subsurface LISTER probe, and Mare Crisium data",
        fontsize=25.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    r_x = 0.0145
    r_y = r_x * (fig_w / fig_h)
    hbar_h = 0.075

    # 2. Row 1: Panel A (large Moon map) & Panel B side by side
    y_row1 = 0.458
    h_row1 = 0.448
    build_panel_a(fig, ax_bg, 0.016, y_row1, 0.494, h_row1, hbar_h, r_x, r_y, fig_w, fig_h)
    build_panel_b(fig, ax_bg, 0.526, y_row1, 0.458, h_row1, hbar_h, r_x, r_y)

    # 3. Row 2: Taller Panel C spanning full width for spacious depth profiles
    y_row2 = 0.012
    h_row2 = 0.434
    build_panel_c(fig, ax_bg, 0.016, y_row2, 0.968, h_row2, hbar_h, r_x, r_y)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(fig_w * dpi)} x {int(fig_h * dpi)} px, W/H = {fig_w/fig_h:.2f})")


if __name__ == "__main__":
    create_figure()
