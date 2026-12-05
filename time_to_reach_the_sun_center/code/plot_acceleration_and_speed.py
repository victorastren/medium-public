#!/usr/bin/env python3
"""
plot_acceleration_and_speed.py

Generates Figure 3 ("Gravitational Acceleration and Speed Inside the Sun") for the
subsection "Physical interpretation of the differences":
  - Panel A: Normalized gravitational acceleration g(r)/g_sun vs. radial distance
    r/R_sun on [0, 1] with linear vertical range [0, 10], highlighting the BS2005-OP
    interior maximum of 8.6 g_sun at r/R_sun = 0.166 and the clipped point-mass
    divergence above 10 g_sun (r/R_sun ≈ 0.316).
  - Panel B: Free-fall speed (km s^-1) vs. radial distance r/R_sun on [0, 1] with
    linear vertical range [0, 1600], highlighting the three finite center speeds
    (1,239 km/s, 618 km/s, and 437 km/s) and the clipped point-mass divergence
    above 1,600 km/s (r/R_sun ≈ 0.130).

Reads radial profiles programmatically from outputs/radial_profiles.csv and summary
metrics from outputs/model_comparison.csv, performing strict boundary-value and
horizontal-tangent consistency checks before rendering.

Follows the exact visual identity, typography, and font-size hierarchy of Figure 1
(images/fig01_solar_mass_distribution.png).

Output:
  - images/fig03_acceleration_and_speed.png (300 dpi)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedFormatter, FixedLocator

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
PROFILES_CSV = PROJECT_DIR / "outputs" / "radial_profiles.csv"
COMPARISON_CSV = PROJECT_DIR / "outputs" / "model_comparison.csv"
OUTPUT_PNG = PROJECT_DIR / "images" / "fig03_acceleration_and_speed.png"


def load_and_validate_data(
    profiles_path: Path = PROFILES_CSV,
    comparison_path: Path = COMPARISON_CSV,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, float | str]]]:
    """Load radial profiles and summary metrics and verify physical boundary values."""
    if not profiles_path.exists():
        raise FileNotFoundError(
            f"Radial profiles file not found at {profiles_path}. Run `python3 main.py` first."
        )
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Model comparison file not found at {comparison_path}. Run `python3 main.py` first."
        )

    df_prof = pd.read_csv(profiles_path)
    df_comp = pd.read_csv(comparison_path)

    required_models = ("constant", "point_mass", "homogeneous", "solar_bs2005")
    summary: dict[str, dict[str, float | str]] = {}
    for _, row in df_comp.iterrows():
        key = str(row["model_key"])
        summary[key] = {
            "label": str(row["model_label"]),
            "max_accel_gamma": float(row["max_accel_gamma"]),
            "max_accel_m_s2": float(row["max_accel_m_s2"]),
            "x_at_max_accel": float(row["x_at_max_accel"]) if pd.notna(row["x_at_max_accel"]) else np.nan,
            "speed_center_km_s": float(row["speed_center_km_s"]),
        }

    profiles: dict[str, pd.DataFrame] = {}
    for key in required_models:
        if key not in summary:
            raise ValueError(f"Missing model '{key}' in {comparison_path}.")
        sub = df_prof[df_prof["model_key"] == key].copy()
        if sub.empty:
            raise ValueError(f"Missing radial profile rows for '{key}' in {profiles_path}.")

        x_arr = sub["x_radius"].to_numpy(dtype=float)
        g_arr = sub["gamma"].to_numpy(dtype=float)
        v_arr = sub["speed_km_s"].to_numpy(dtype=float)

        if not (np.isclose(x_arr[0], 0.0, atol=1e-12) and np.isclose(x_arr[-1], 1.0, atol=1e-12)):
            raise ValueError(f"Profile '{key}' radial grid must span [0, 1].")
        if not np.isclose(g_arr[-1], 1.0, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Profile '{key}' surface gravity gamma(1) must equal 1; got {g_arr[-1]}.")
        if not np.isclose(v_arr[-1], 0.0, atol=1e-10):
            raise ValueError(f"Profile '{key}' surface speed v(1) must equal 0; got {v_arr[-1]}.")

        profiles[key] = sub

    # Center boundary checks across all four models
    if not (
        np.isclose(profiles["constant"]["gamma"].iloc[0], 1.0, atol=1e-12)
        and round(float(profiles["constant"]["speed_km_s"].iloc[0])) == 618
    ):
        raise ValueError("Constant-gravity center boundary check failed.")

    if not (
        np.isinf(profiles["point_mass"]["gamma"].iloc[0])
        and np.isinf(profiles["point_mass"]["speed_km_s"].iloc[0])
    ):
        raise ValueError("Point-mass center divergence check failed (expected inf at x=0).")

    if not (
        np.isclose(profiles["homogeneous"]["gamma"].iloc[0], 0.0, atol=1e-12)
        and round(float(profiles["homogeneous"]["speed_km_s"].iloc[0])) == 437
    ):
        raise ValueError("Homogeneous-sphere center boundary check failed.")

    bs = profiles["solar_bs2005"]
    if not (
        np.isclose(bs["gamma"].iloc[0], 0.0, atol=1e-12)
        and round(float(bs["speed_km_s"].iloc[0])) == 1239
    ):
        raise ValueError("BS2005-OP center boundary check failed.")

    # Verify horizontal tangent of BS2005-OP speed profile at the solar center
    dx0 = float(bs["x_radius"].iloc[1] - bs["x_radius"].iloc[0])
    dv0 = float(bs["speed_km_s"].iloc[1] - bs["speed_km_s"].iloc[0])
    slope0 = abs(dv0 / dx0)
    if slope0 > 5.0:  # < 5 km/s per unit R_sun at x = 1e-4 (~0 vs ~1500 km/s scale)
        raise ValueError(f"BS2005-OP speed curve lacks horizontal tangent near x=0: |dv/dx|={slope0}.")

    return profiles, summary


def create_figure(png_path: Path = OUTPUT_PNG) -> None:
    """Render Figure 3 to PNG (300 dpi)."""
    profiles, summary = load_and_validate_data()

    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 1.25,
        }
    )

    # Editorial light surface & typography ink hierarchy (matching Figures 1 & 2)
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"

    # Panel headers & model palette (identical to Figures 1 & 2)
    SOLAR_AMBER = "#d97706"
    SOLAR_AMBER_DARK = "#b45309"
    SOLAR_AMBER_BG = "#fffbeb"
    SOLAR_AMBER_BORDER = "#fcd34d"
    SOLAR_EMPH_BORDER = "#f59e0b"

    TEAL_ACCENT = "#0f766e"
    TEAL_BG = "#f0fdfa"
    TEAL_BORDER = "#5eead4"

    HOM_SLATE = "#475569"
    POINT_BLUE = "#2563eb"
    POINT_BLUE_DARK = "#1d4ed8"
    CONST_GREEN = "#059669"
    CONST_GREEN_DARK = "#047857"

    # Standard 15.6 x 9.6 in canvas at 300 dpi (4680 x 2880 px, matching Figures 1 & 2)
    fig_w, fig_h = 15.6, 9.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # 1. Global Figure Title (29.5 pt bold) & Subtitle (24.0 pt italic)
    fig.text(
        0.50,
        0.955,
        "Gravitational Acceleration and Speed Inside the Sun",
        fontsize=29.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.898,
        "Comparison of analytical approximations and a realistic solar model",
        fontsize=24.0,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    # Full-canvas background axes for rounded panel cards and headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    y_card = 0.140
    h_card = 0.716
    x1, w1 = 0.014, 0.478
    x2, w2 = 0.508, 0.478
    hbar_h = 0.126
    badge_y = y_card + h_card - hbar_h / 2.0

    panels_spec = [
        (
            x1,
            w1,
            "A",
            "Gravitational acceleration",
            "Relative to solar surface gravity",
            SOLAR_AMBER,
            SOLAR_AMBER_BG,
            SOLAR_AMBER_BORDER,
        ),
        (
            x2,
            w2,
            "B",
            "Speed of the probe",
            "Speed as a function of radial distance",
            TEAL_ACCENT,
            TEAL_BG,
            TEAL_BORDER,
        ),
    ]

    # Exact canonical icon-to-title edge gap: title_x = badge_x + r_x + 0.0123
    r_x = 0.0142
    r_y = r_x * (fig_w / fig_h)

    for px, pw, letter, title, subtitle, acc_col, bg_tint, bdr_col in panels_spec:
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card),
                pw,
                h_card,
                boxstyle="round,pad=0.0,rounding_size=0.016",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card + h_card - hbar_h),
                pw,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.016",
                facecolor=bg_tint,
                edgecolor=bdr_col,
                linewidth=1.25,
                zorder=2,
            )
        )

        badge_x = px + 0.023
        title_y = badge_y + 0.026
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
            title_y - 0.0008,
            letter,
            fontsize=19.8,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        # Panel Card Title: 22.5 pt bold (identical to Figure 1)
        ax_bg.text(
            badge_x + r_x + 0.0123,
            title_y,
            title,
            fontsize=22.5,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        # Panel Card Subtitle: 21.2 pt italic (identical to Figure 1)
        ax_bg.text(
            px + 0.014,
            badge_y - 0.028,
            subtitle,
            fontsize=21.2,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

    # Identical plot area dimensions in both cards
    plot_y = y_card + 0.112
    plot_h = h_card - hbar_h - 0.152
    plot_left_pad = 0.118
    plot_right_pad = 0.024
    plot_w = w1 - plot_left_pad - plot_right_pad

    style_map = {
        "homogeneous": {
            "color": HOM_SLATE,
            "linestyle": (0, (5.2, 2.6)),
            "linewidth": 2.8,
            "zorder": 3,
            "legend_label": str(summary["homogeneous"]["label"]),
        },
        "constant": {
            "color": CONST_GREEN,
            "linestyle": (0, (1.2, 2.2)),
            "linewidth": 2.9,
            "zorder": 4,
            "legend_label": str(summary["constant"]["label"]),
        },
        "point_mass": {
            "color": POINT_BLUE,
            "linestyle": (0, (5.2, 2.2, 1.2, 2.2)),
            "linewidth": 2.8,
            "zorder": 5,
            "legend_label": str(summary["point_mass"]["label"]),
        },
        "solar_bs2005": {
            "color": SOLAR_AMBER,
            "linestyle": "-",
            "linewidth": 3.5,
            "zorder": 6,
            "legend_label": f"{summary['solar_bs2005']['label']} solar model",
        },
    }

    x_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    x_tick_labels = ["0", "0.2", "0.4", "0.6", "0.8", "1"]

    # =========================================================================
    # PANEL A: Normalized gravitational acceleration g(r) / g_sun
    # =========================================================================
    ax1 = fig.add_axes([x1 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax1.set_facecolor(BG_WHITE)
    ax1.grid(True, which="major", linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax1.set_axisbelow(True)

    g_max = float(summary["solar_bs2005"]["max_accel_gamma"])
    x_gmax = float(summary["solar_bs2005"]["x_at_max_accel"])

    # Vertical dotted guide connecting BS2005-OP maximum gravity to horizontal axis
    ax1.plot(
        [x_gmax, x_gmax],
        [0.0, g_max],
        color=GUIDE_GREY,
        linestyle=":",
        linewidth=1.8,
        zorder=2,
    )

    for key in ("homogeneous", "constant", "point_mass", "solar_bs2005"):
        sub = profiles[key]
        st = style_map[key]
        xr = sub["x_radius"].to_numpy(dtype=float)
        gm = sub["gamma"].to_numpy(dtype=float)
        finite = np.isfinite(gm)

        kw = dict(
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            zorder=st["zorder"],
        )
        if st["linestyle"] == "-":
            kw["solid_capstyle"] = "round"
        else:
            kw["dash_capstyle"] = "round"
        ax1.plot(xr[finite], gm[finite], **kw)

    # Small blue upward continuation arrow at upper boundary y = 10 (x = 1/sqrt(10) ≈ 0.3162)
    x_exit_a = 1.0 / np.sqrt(10.0)
    x_below_a = 1.0 / np.sqrt(9.35)
    ax1.annotate(
        "",
        xy=(x_exit_a - 0.005, 10.30),
        xytext=(x_below_a, 9.35),
        annotation_clip=False,
        arrowprops=dict(
            arrowstyle="->,head_width=0.34,head_length=0.46",
            color=POINT_BLUE,
            lw=2.6,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=7,
    )
    ax1.text(
        x_exit_a + 0.032,
        9.34,
        "Diverges as r → 0",
        fontsize=18.4,
        fontweight="bold",
        color=POINT_BLUE_DARK,
        ha="left",
        va="center",
        zorder=7,
    )

    # Marker at BS2005-OP maximum gravity and common surface value (1, 1)
    ax1.scatter(
        [x_gmax],
        [g_max],
        s=150,
        facecolor=SOLAR_AMBER,
        edgecolor=BG_WHITE,
        linewidth=2.2,
        zorder=8,
    )
    ax1.scatter(
        [1.0],
        [1.0],
        s=105,
        facecolor=BG_WHITE,
        edgecolor=DARK_SLATE,
        linewidth=2.1,
        clip_on=False,
        zorder=8,
    )

    # Principal emphasized annotation for BS2005-OP maximum gravity
    max_grav_label = (
        rf"Maximum: $\mathbf{{{g_max:.1f}\,g_\odot}}$"
        "\n"
        rf"at $\mathbf{{r / R_\odot = {x_gmax:.3f}}}$"
    )
    ax1.annotate(
        max_grav_label,
        xy=(x_gmax + 0.018, g_max - 0.02),
        xytext=(0.425, 7.45),
        fontsize=18.6,
        fontweight="bold",
        color=SOLAR_AMBER_DARK,
        ha="left",
        va="center",
        linespacing=1.28,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor=SOLAR_AMBER_BG,
            edgecolor=SOLAR_EMPH_BORDER,
            linewidth=1.40,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=SOLAR_AMBER_DARK,
            lw=1.65,
            connectionstyle="arc3,rad=0.10",
            path_effects=[pe.Stroke(linewidth=5.0, foreground=BG_WHITE), pe.Normal()],
        ),
        zorder=8,
    )

    y_ticks_a = [0, 2, 4, 6, 8, 10]
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 10.0)
    ax1.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax1.xaxis.set_major_formatter(FixedFormatter(x_tick_labels))
    ax1.yaxis.set_major_locator(FixedLocator(y_ticks_a))
    ax1.yaxis.set_major_formatter(FixedFormatter([str(v) for v in y_ticks_a]))
    ax1.tick_params(axis="both", which="major", labelsize=17.4, labelcolor=DARK_SLATE)
    ax1.set_xlabel(
        r"Radial distance, $\mathbf{r / R_\odot}$",
        fontsize=20.0,
        fontweight="bold",
        color=SLATE,
        labelpad=10,
    )
    ax1.set_ylabel(
        r"Acceleration, $\mathbf{g / g_\odot}$",
        fontsize=19.4,
        fontweight="bold",
        color=SLATE,
        labelpad=8,
    )

    # =========================================================================
    # PANEL B: Speed of the probe (km s^-1)
    # =========================================================================
    ax2 = fig.add_axes([x2 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax2.set_facecolor(BG_WHITE)
    ax2.grid(True, which="major", linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax2.set_axisbelow(True)

    for key in ("homogeneous", "constant", "point_mass", "solar_bs2005"):
        sub = profiles[key]
        st = style_map[key]
        xr = sub["x_radius"].to_numpy(dtype=float)
        sp = sub["speed_km_s"].to_numpy(dtype=float)
        finite = np.isfinite(sp)

        kw = dict(
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            zorder=st["zorder"],
        )
        if st["linestyle"] == "-":
            kw["solid_capstyle"] = "round"
        else:
            kw["dash_capstyle"] = "round"
        ax2.plot(xr[finite], sp[finite], **kw)

    # Exact radial coordinate where point-mass speed leaves 1,600 km/s
    pm_sub = profiles["point_mass"]
    pm_finite = np.isfinite(pm_sub["speed_km_s"].to_numpy(dtype=float))
    pm_x = pm_sub["x_radius"].to_numpy(dtype=float)[pm_finite]
    pm_v = pm_sub["speed_km_s"].to_numpy(dtype=float)[pm_finite]
    x_exit_b = float(np.interp(1600.0, pm_v[::-1], pm_x[::-1]))
    x_below_b = float(np.interp(1500.0, pm_v[::-1], pm_x[::-1]))

    ax2.annotate(
        "",
        xy=(x_exit_b - 0.006, 1648.0),
        xytext=(x_below_b, 1500.0),
        annotation_clip=False,
        arrowprops=dict(
            arrowstyle="->,head_width=0.34,head_length=0.46",
            color=POINT_BLUE,
            lw=2.6,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=7,
    )
    ax2.text(
        x_exit_b + 0.034,
        1492.0,
        "Diverges as r → 0",
        fontsize=18.4,
        fontweight="bold",
        color=POINT_BLUE_DARK,
        ha="left",
        va="center",
        zorder=7,
    )

    # Center speed markers at x = 0 and common release-from-rest marker at (1, 0)
    v_bs = float(summary["solar_bs2005"]["speed_center_km_s"])
    v_cg = float(summary["constant"]["speed_center_km_s"])
    v_hs = float(summary["homogeneous"]["speed_center_km_s"])

    for val, col, sz, z_ord in (
        (v_hs, HOM_SLATE, 135, 7),
        (v_cg, CONST_GREEN, 135, 7),
        (v_bs, SOLAR_AMBER, 155, 8),
    ):
        ax2.scatter(
            [0.0],
            [val],
            s=sz,
            facecolor=col,
            edgecolor=BG_WHITE,
            linewidth=2.2,
            clip_on=False,
            zorder=z_ord,
        )

    ax2.scatter(
        [1.0],
        [0.0],
        s=105,
        facecolor=BG_WHITE,
        edgecolor=DARK_SLATE,
        linewidth=2.1,
        clip_on=False,
        zorder=8,
    )

    # 1. BS2005-OP center speed (1,239 km s^-1) - emphasized warm amber box
    ax2.annotate(
        f"{v_bs:,.0f} km s⁻¹",
        xy=(0.016, v_bs),
        xytext=(0.245, 1265.0),
        fontsize=19.6,
        fontweight="bold",
        color=SOLAR_AMBER_DARK,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor=SOLAR_AMBER_BG,
            edgecolor=SOLAR_EMPH_BORDER,
            linewidth=1.40,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=SOLAR_AMBER_DARK,
            lw=1.65,
            connectionstyle="arc3,rad=0.05",
            path_effects=[pe.Stroke(linewidth=5.0, foreground=BG_WHITE), pe.Normal()],
        ),
        zorder=8,
    )

    # 2. Constant gravity center speed (618 km s^-1) - clean pocket between curves
    ax2.annotate(
        f"{v_cg:,.0f} km s⁻¹",
        xy=(0.015, v_cg + 2.0),
        xytext=(0.064, 684.0),
        fontsize=18.2,
        fontweight="bold",
        color=CONST_GREEN_DARK,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.23",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.28,head_length=0.40",
            color=CONST_GREEN_DARK,
            lw=1.50,
            relpos=(0.0, 0.22),
            connectionstyle="arc3,rad=-0.08",
        ),
        zorder=8,
    )

    # 3. Homogeneous sphere center speed (437 km s^-1) - open lower-left space
    ax2.annotate(
        f"{v_hs:,.0f} km s⁻¹",
        xy=(0.015, v_hs - 6.0),
        xytext=(0.105, 220.0),
        fontsize=18.4,
        fontweight="bold",
        color=HOM_SLATE,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.28,head_length=0.40",
            color=HOM_SLATE,
            lw=1.50,
            connectionstyle="arc3,rad=-0.14",
        ),
        zorder=8,
    )

    y_ticks_b = [0, 400, 800, 1200, 1600]
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1600.0)
    ax2.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax2.xaxis.set_major_formatter(FixedFormatter(x_tick_labels))
    ax2.yaxis.set_major_locator(FixedLocator(y_ticks_b))
    ax2.yaxis.set_major_formatter(FixedFormatter([f"{v:,}" for v in y_ticks_b]))
    ax2.tick_params(axis="both", which="major", labelsize=17.4, labelcolor=DARK_SLATE)
    ax2.set_xlabel(
        r"Radial distance, $\mathbf{r / R_\odot}$",
        fontsize=20.0,
        fontweight="bold",
        color=SLATE,
        labelpad=10,
    )
    ax2.set_ylabel(
        "Speed (km s⁻¹)",
        fontsize=19.4,
        fontweight="bold",
        color=SLATE,
        labelpad=6,
    )

    # Clean top/right spine removal across both panels
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", length=6, width=1.25, color="#94a3b8", pad=6)

    # Shared Bottom Legend (19.2 pt bold NAVY, identical arrangement to Figure 2)
    legend_order = ("solar_bs2005", "constant", "point_mass", "homogeneous")
    legend_handles = []
    for key in legend_order:
        st = style_map[key]
        kw = dict(
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=3.6 if key == "solar_bs2005" else 3.0,
            label=st["legend_label"],
        )
        if st["linestyle"] == "-":
            kw["solid_capstyle"] = "round"
        else:
            kw["dash_capstyle"] = "round"
        legend_handles.append(Line2D([0], [0], **kw))

    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.012),
        ncol=2,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=19.2,
        columnspacing=3.2,
        handlelength=2.8,
        handletextpad=0.65,
        labelspacing=0.42,
        borderpad=0.50,
    )
    leg.get_frame().set_linewidth(1.3)
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)

    print(
        f"[OK] Saved {png_path} | "
        f"g_max = {g_max:.2f} g_sun at x = {x_gmax:.4f} (exit_A = {x_exit_a:.3f}); "
        f"v_center: BS2005-OP = {v_bs:,.0f} km/s, Constant = {v_cg:,.0f} km/s, "
        f"Homogeneous = {v_hs:,.0f} km/s (exit_B = {x_exit_b:.3f})"
    )


if __name__ == "__main__":
    create_figure()
