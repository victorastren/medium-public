#!/usr/bin/env python3
"""
plot_solar_mass_distribution.py

Generates Figure 1 ("The Internal Mass Distribution of the Sun") for the
subsection "The internal mass distribution of the Sun":
  - Panel A: Radial density profile rho(r/R_sun) on a logarithmic scale for
    the 1,268 tabulated zones of BS2005-OP vs. the uniform mean solar density
    bar_rho_sun ≈ 1.41 g cm^-3.
  - Panel B: Cumulative enclosed mass percentage 100 * M(r)/M_sun for
    BS2005-OP (with boundary values m(0)=0, m(1)=1) vs. m_hom(x) = x^3,
    highlighting the 89% vs. 12.5% contrast at r = 0.5 R_sun.

Uses a consistent publication figure typography and layout hierarchy with a
solar-amber and slate-teal color palette.

Output:
  - images/fig01_solar_mass_distribution.png (300 dpi)
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as patches
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.constants import RHO_MEAN_SUN_IAU  # noqa: E402

SOLAR_CSV = PROJECT_DIR / "outputs" / "solar_model.csv"
OUTPUT_PNG = PROJECT_DIR / "images" / "fig01_solar_mass_distribution.png"


def create_figure(
    png_path: Path = OUTPUT_PNG,
) -> None:
    """Render Figure 1 to PNG (300 dpi)."""
    if not SOLAR_CSV.exists():
        raise FileNotFoundError(
            f"Processed solar dataset not found at {SOLAR_CSV}. Run `python3 main.py` first."
        )

    df = pd.read_csv(SOLAR_CSV)
    x_tab = df["x_radius"].to_numpy(dtype=float)
    rho_cgs = df["density_g_cm3"].to_numpy(dtype=float)
    m_tab = df["m_fraction"].to_numpy(dtype=float)

    # Mean solar density in g cm^-3 (IAU nominal constants + CODATA G)
    rho_mean_cgs = RHO_MEAN_SUN_IAU / 1.0e3  # ~1.4098 g cm^-3

    # Augmented enclosed mass profile with exact physical boundaries m(0)=0, m(1)=1
    x_mass = np.concatenate(([0.0], x_tab, [1.0]))
    m_mass = np.concatenate(([0.0], m_tab, [1.0]))
    m_interp = PchipInterpolator(x_mass, m_mass, extrapolate=False)

    x_half = 0.5
    m_solar_half_pct = 100.0 * float(m_interp(x_half))  # ~89.09%
    m_hom_half_pct = 100.0 * (x_half ** 3)  # 12.5%

    x_hom = np.linspace(0.0, 1.0, 600)
    m_hom_pct = 100.0 * (x_hom ** 3)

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

    # Editorial light surface & typography ink hierarchy
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"

    # Palette variant: Solar Amber-Gold (#d97706 / #b45309) & Deep Slate-Teal (#0f766e / #475569)
    SOLAR_AMBER = "#d97706"
    SOLAR_AMBER_DARK = "#b45309"
    SOLAR_AMBER_BG = "#fffbeb"
    SOLAR_AMBER_BORDER = "#fcd34d"

    HOM_SLATE = "#475569"
    TEAL_ACCENT = "#0f766e"
    TEAL_BG = "#f0fdfa"
    TEAL_BORDER = "#5eead4"

    # Standard 15.6 in width at 300 dpi (4680 x 2880 px)
    fig_w, fig_h = 15.6, 9.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # 1. Global Figure Title (29.5 pt bold) & Subtitle (24.0 pt italic)
    fig.text(
        0.50,
        0.955,
        "The Internal Mass Distribution of the Sun",
        fontsize=29.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.898,
        "BS2005-OP standard solar model compared with a homogeneous sphere",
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

    y_card = 0.104
    h_card = 0.752
    x1, w1 = 0.014, 0.478
    x2, w2 = 0.508, 0.478
    hbar_h = 0.126
    badge_y = y_card + h_card - hbar_h / 2.0

    panels_spec = [
        (
            x1,
            w1,
            "A",
            "Solar density",
            "Radial density profile on a logarithmic scale",
            SOLAR_AMBER,
            SOLAR_AMBER_BG,
            SOLAR_AMBER_BORDER,
        ),
        (
            x2,
            w2,
            "B",
            "Enclosed mass fraction",
            "Fraction of solar mass enclosed within radius r",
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
        # Panel Card Title: 22.5 pt bold (> 21.2 pt subtitle)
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
        # Panel Card Subtitle: 21.2 pt italic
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
    plot_y = y_card + 0.114
    plot_h = h_card - hbar_h - 0.154
    plot_left_pad = 0.116
    plot_right_pad = 0.024
    plot_w = w1 - plot_left_pad - plot_right_pad

    x_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    x_tick_labels = ["0", "0.2", "0.4", "0.6", "0.8", "1"]

    # =========================================================================
    # PANEL A: Solar density (logarithmic vertical axis)
    # =========================================================================
    ax1 = fig.add_axes([x1 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax1.set_facecolor(BG_WHITE)
    ax1.set_yscale("log")

    ax1.grid(True, which="major", linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax1.set_axisbelow(True)

    # Homogeneous-sphere constant density line
    ax1.plot(
        [0.0, 1.0],
        [rho_mean_cgs, rho_mean_cgs],
        color=HOM_SLATE,
        linestyle="--",
        linewidth=2.8,
        dash_capstyle="round",
        zorder=3,
    )

    # BS2005-OP tabulated density curve (terminates at last tabulated x = 0.98338)
    ax1.plot(
        x_tab,
        rho_cgs,
        color=SOLAR_AMBER,
        linestyle="-",
        linewidth=3.5,
        solid_capstyle="round",
        zorder=4,
    )

    # Marker at innermost tabulated zone (x = 0.00160, rho = 152.9 g cm^-3)
    ax1.scatter(
        [x_tab[0]],
        [rho_cgs[0]],
        s=125,
        facecolor=SOLAR_AMBER,
        edgecolor=BG_WHITE,
        linewidth=2.0,
        clip_on=False,
        zorder=5,
    )

    # Annotation: Density near the solar center (≈153 g cm^-3)
    ax1.annotate(
        "≈ 153 g cm⁻³",
        xy=(x_tab[0] + 0.012, rho_cgs[0]),
        xytext=(0.18, 135.0),
        fontsize=18.2,
        fontweight="bold",
        color=SOLAR_AMBER_DARK,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=SOLAR_AMBER_BG,
            edgecolor=SOLAR_AMBER_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=SOLAR_AMBER_DARK,
            lw=1.5,
            connectionstyle="arc3,rad=-0.08",
        ),
        zorder=6,
    )

    # Annotation: Mean solar density (≈1.41 g cm^-3) placed cleanly in lower-left space
    ax1.annotate(
        "≈ 1.41 g cm⁻³",
        xy=(0.24, rho_mean_cgs),
        xytext=(0.08, 0.095),
        fontsize=18.2,
        fontweight="bold",
        color=HOM_SLATE,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=HOM_SLATE,
            lw=1.5,
            connectionstyle="arc3,rad=-0.14",
        ),
        zorder=6,
    )

    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(5.0e-4, 350.0)
    ax1.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax1.xaxis.set_major_formatter(FixedFormatter(x_tick_labels))
    ax1.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    ax1.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=10))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.tick_params(axis="both", which="major", labelsize=17.4, labelcolor=DARK_SLATE)
    ax1.tick_params(axis="y", which="minor", length=3.5, width=0.9, color="#cbd5e1")
    ax1.set_xlabel(
        r"Radial distance, $\mathbf{r / R_\odot}$",
        fontsize=20.0,
        fontweight="bold",
        color=SLATE,
        labelpad=10,
    )
    ax1.set_ylabel(
        "Density, ρ (g cm⁻³)",
        fontsize=19.4,
        fontweight="bold",
        color=SLATE,
        labelpad=8,
    )

    # =========================================================================
    # PANEL B: Enclosed mass fraction (%)
    # =========================================================================
    ax2 = fig.add_axes([x2 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax2.set_facecolor(BG_WHITE)

    ax2.grid(True, which="major", linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax2.set_axisbelow(True)

    # Vertical dotted guide at x = 0.5
    ax2.axvline(
        x_half,
        color=GUIDE_GREY,
        linestyle=":",
        linewidth=1.8,
        zorder=2,
    )

    # Homogeneous-sphere curve m(x) = x^3 (%)
    ax2.plot(
        x_hom,
        m_hom_pct,
        color=HOM_SLATE,
        linestyle="--",
        linewidth=2.8,
        dash_capstyle="round",
        zorder=3,
    )

    # BS2005-OP enclosed mass curve (%) with m(0)=0 and m(1)=1
    ax2.plot(
        x_mass,
        100.0 * m_mass,
        color=SOLAR_AMBER,
        linestyle="-",
        linewidth=3.5,
        solid_capstyle="round",
        zorder=4,
    )

    # Intersection markers at x = 0.5
    ax2.scatter(
        [x_half],
        [m_solar_half_pct],
        s=140,
        facecolor=SOLAR_AMBER,
        edgecolor=BG_WHITE,
        linewidth=2.2,
        zorder=6,
    )
    ax2.scatter(
        [x_half],
        [m_hom_half_pct],
        s=140,
        facecolor=HOM_SLATE,
        edgecolor=BG_WHITE,
        linewidth=2.2,
        zorder=6,
    )

    # Label 89% at BS2005-OP (x = 0.5)
    ax2.annotate(
        "89%",
        xy=(x_half + 0.012, m_solar_half_pct - 0.6),
        xytext=(0.64, 77.5),
        fontsize=18.6,
        fontweight="bold",
        color=SOLAR_AMBER_DARK,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=SOLAR_AMBER_BG,
            edgecolor=SOLAR_AMBER_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=SOLAR_AMBER_DARK,
            lw=1.5,
            connectionstyle="arc3,rad=0.14",
        ),
        zorder=6,
    )

    # Label 12.5% at Homogeneous sphere (x = 0.5) in open pocket between curves
    ax2.annotate(
        "12.5%",
        xy=(x_half - 0.014, m_hom_half_pct + 1.0),
        xytext=(0.26, 24.0),
        fontsize=18.6,
        fontweight="bold",
        color=HOM_SLATE,
        ha="left",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=HOM_SLATE,
            lw=1.5,
            connectionstyle="arc3,rad=0.14",
        ),
        zorder=6,
    )

    x_ticks_b = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    x_tick_labels_b = ["0", "0.2", "0.4", "0.5", "0.6", "0.8", "1"]
    y_ticks_b = [0, 20, 40, 60, 80, 100]
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 104.0)
    ax2.xaxis.set_major_locator(FixedLocator(x_ticks_b))
    ax2.xaxis.set_major_formatter(FixedFormatter(x_tick_labels_b))
    ax2.yaxis.set_major_locator(FixedLocator(y_ticks_b))
    ax2.yaxis.set_major_formatter(FixedFormatter([f"{v}%" for v in y_ticks_b]))
    ax2.tick_params(axis="both", which="major", labelsize=17.4, labelcolor=DARK_SLATE)
    ax2.set_xlabel(
        r"Radial distance, $\mathbf{r / R_\odot}$",
        fontsize=20.0,
        fontweight="bold",
        color=SLATE,
        labelpad=10,
    )
    ax2.set_ylabel(
        "Enclosed mass (%)",
        fontsize=19.4,
        fontweight="bold",
        color=SLATE,
        labelpad=8,
    )

    # Clean top/right spine removal across both panels
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", length=6, width=1.25, color="#94a3b8", pad=6)

    # 9. Shared Bottom Legend: 19.2 pt bold NAVY
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=SOLAR_AMBER,
            linestyle="-",
            linewidth=3.6,
            solid_capstyle="round",
            label="BS2005-OP solar model",
        ),
        Line2D(
            [0],
            [0],
            color=HOM_SLATE,
            linestyle="--",
            linewidth=3.0,
            dash_capstyle="round",
            label="Homogeneous sphere",
        ),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.015),
        ncol=2,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=19.2,
        columnspacing=2.8,
        handlelength=2.6,
        handletextpad=0.65,
        borderpad=0.52,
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
        f"m_BS05(0.5) = {m_solar_half_pct:.2f}%, m_hom(0.5) = {m_hom_half_pct:.1f}%"
    )


if __name__ == "__main__":
    create_figure()
