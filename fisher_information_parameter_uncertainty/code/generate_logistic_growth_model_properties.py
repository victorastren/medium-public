#!/usr/bin/env python3
"""
generate_logistic_growth_model_properties.py

Generates Figure 2 ("Mathematical Properties of the Logistic Growth Model")
for Section 1.2 ("The logistic growth model") of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Two-panel schematic illustration (independent of real subscriber data):
  - Panel A: Logistic growth curve N(t) = K / (1 + exp(-r(t - t0)))
    showing asymptote K, midpoint K/2, inflection point (t0, K/2),
    early approximately exponential growth, and upper saturation plateau.
  - Panel B: Absolute growth rate dN/dt = r N (1 - N/K)
    showing bell-shaped curve peaking at (t0, rK/4), aligned vertically
    with t0 in Panel A, with accelerating and decelerating regimes.

Output:
  images/logistic_growth_model_properties.png
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "logistic_growth_model_properties.png"


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.25,
    })

    # Palette matching the light editorial scientific visual system
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"

    # Panel A (blue) & Panel B (warm orange) restrained functional colors
    BLUE_MAIN = "#2563eb"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    # Landscape two-panel layout (2496 x 1344 px at 160 dpi)
    # Font sizes are scaled by ~15.6/10.6 = 1.47x relative to subscriber_growth_2020_2021.png
    # so that both figures share an identical apparent font-size hierarchy at 680px Medium width.
    fig_w, fig_h = 15.6, 8.4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=160, facecolor=BG_WHITE)

    # Global Title & Subtitle
    fig.text(
        0.50, 0.952,
        "Mathematical Properties of the Logistic Growth Model",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig.text(
        0.50, 0.886,
        "Sigmoid growth trajectory and its corresponding absolute growth rate",
        fontsize=24.0, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    # Full-canvas background axes for rounded panel cards and headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    y_card = 0.028
    h_card = 0.808
    x1, w1 = 0.008, 0.486
    x2, w2 = 0.506, 0.486
    hbar_h = 0.140
    badge_y = y_card + h_card - hbar_h / 2.0

    panels_spec = [
        (
            x1, w1, "A", "Logistic growth curve",
            "Approaches saturation level K with inflection at t₀",
            BLUE_MAIN, BLUE_BG, BLUE_BORDER,
        ),
        (
            x2, w2, "B", "Absolute growth rate",
            "Reaches maximum value rK/4 at inflection time t₀",
            ORANGE_MAIN, ORANGE_BG, ORANGE_BORDER,
        ),
    ]

    for px, pw, letter, title, subtitle, acc_col, bg_tint, bdr_col in panels_spec:
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card), pw, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card + h_card - hbar_h), pw, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))

        badge_x = px + 0.025
        title_y = badge_y + 0.028
        r_x = 0.0145
        r_y = r_x * (fig_w / fig_h)
        ax_bg.add_patch(patches.Ellipse(
            (badge_x, title_y), width=2.0 * r_x, height=2.0 * r_y,
            facecolor=acc_col, edgecolor="none", zorder=3,
        ))
        ax_bg.text(
            badge_x, title_y - 0.001, letter,
            fontsize=20.0, fontweight="bold", color=BG_WHITE,
            ha="center", va="center", zorder=4,
        )

        ax_bg.text(
            badge_x + 0.0268, title_y, title,
            fontsize=23.5, fontweight="bold", color=NAVY,
            ha="left", va="center", zorder=4,
        )
        ax_bg.text(
            px + 0.010, badge_y - 0.030, subtitle,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )

    # Schematic logistic model parameters
    K = 1.0
    r = 1.0
    t0 = 0.0
    t = np.linspace(-6.0, 6.0, 600)
    N = K / (1.0 + np.exp(-r * (t - t0)))
    dN_dt = r * N * (1.0 - N / K)
    max_rate = r * K / 4.0

    # Identical horizontal margins inside both cards so t = t0 aligns identically
    plot_y = y_card + 0.125
    plot_h = h_card - hbar_h - 0.165
    plot_left_pad = 0.104
    plot_right_pad = 0.020
    plot_w = w1 - plot_left_pad - plot_right_pad

    # =========================================================================
    # PANEL A: Logistic function N(t)
    # =========================================================================
    ax1 = fig.add_axes([x1 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax1.set_facecolor(BG_WHITE)

    # Subtle background guide lines (clean crosshairs meeting at inflection point)
    ax1.axhline(K, color=GUIDE_GREY, linestyle="--", linewidth=1.55, zorder=2)
    ax1.plot([t[0], t0], [K / 2.0, K / 2.0], color=GUIDE_GREY, linestyle="--", linewidth=1.45, zorder=2)
    ax1.plot([t0, t0], [0.0, K / 2.0], color=GUIDE_GREY, linestyle="--", linewidth=1.45, zorder=2)

    # Subtle tangent segment at inflection point illustrating maximal slope
    t_tan = np.linspace(-1.25, 1.25, 50)
    N_tan = K / 2.0 + (r * K / 4.0) * (t_tan - t0)
    ax1.plot(t_tan, N_tan, color="#94a3b8", linestyle="-", linewidth=2.1, alpha=0.90, zorder=3)

    # Logistic curve
    ax1.plot(t, N, color=BLUE_MAIN, linewidth=3.4, solid_capstyle="round", zorder=4)

    # Inflection point marker
    ax1.scatter(
        [t0], [K / 2.0],
        s=135, facecolor=BLUE_MAIN, edgecolor=BG_WHITE, linewidth=2.3, zorder=5,
    )

    # Curve label N(t) in clean open whitespace left of the upper rising curve
    ax1.text(
        0.35, 0.820, r"$\boldsymbol{N(t)}$",
        fontsize=24.0, color=BLUE_MAIN,
        ha="right", va="center", zorder=5,
    )

    # Asymptote label
    ax1.text(
        -5.70, K + 0.036, "Saturation level",
        fontsize=19.8, fontweight="bold", color=MUTED_SLATE,
        ha="left", va="bottom", zorder=5,
    )

    # Inflection point & tangent slope annotation (open lower-right space)
    ax1.annotate(
        "Inflection point\n" + r"Slope = $\boldsymbol{rK/4}$",
        xy=(t0 + 0.16, K / 2.0 - 0.025),
        xytext=(0.65, 0.26),
        fontsize=19.5, fontweight="bold", color=NAVY,
        ha="left", va="center",
        linespacing=1.28,
        arrowprops=dict(
            arrowstyle="->,head_width=0.34,head_length=0.46",
            color=SLATE, lw=1.5, connectionstyle="arc3,rad=-0.12",
        ),
        zorder=5,
    )

    # Early exponential phase annotation (left space above early curve, 3 short lines for ample clearance)
    ax1.annotate(
        "Approximately\nexponential\ngrowth",
        xy=(-2.35, K / (1.0 + np.exp(2.35)) + 0.02),
        xytext=(-5.75, 0.31),
        fontsize=19.5, color=DARK_SLATE,
        ha="left", va="center",
        linespacing=1.18,
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.44",
            color=MUTED_SLATE, lw=1.4, connectionstyle="arc3,rad=0.14",
        ),
        zorder=5,
    )

    # Upper saturation annotation (right space below upper plateau)
    ax1.annotate(
        "Approaches\nsaturation",
        xy=(3.55, K / (1.0 + np.exp(-3.55)) - 0.02),
        xytext=(3.50, 0.68),
        fontsize=19.5, color=DARK_SLATE,
        ha="center", va="center",
        linespacing=1.18,
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.44",
            color=MUTED_SLATE, lw=1.4, connectionstyle="arc3,rad=-0.10",
        ),
        zorder=5,
    )

    ax1.set_xlim(-6.0, 6.0)
    ax1.set_ylim(0.0, 1.19)
    ax1.set_xticks([t0])
    ax1.set_xticklabels([r"$t_0$"], fontsize=21.2, color=NAVY)
    ax1.set_yticks([0.0, K / 2.0, K])
    ax1.set_yticklabels([r"$0$", r"$K/2$", r"$K$"], fontsize=21.2, color=NAVY)
    ax1.set_xlabel(r"$\boldsymbol{t}$", fontsize=23.2, color=SLATE, labelpad=6)
    ax1.set_ylabel(r"$\boldsymbol{N(t)}$", fontsize=23.2, color=SLATE, labelpad=10)

    # =========================================================================
    # PANEL B: Absolute growth rate dN/dt
    # =========================================================================
    ax2 = fig.add_axes([x2 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax2.set_facecolor(BG_WHITE)

    # Subtle background guide lines (clean crosshair meeting at peak, aligned with Panel A's t0)
    ax2.plot([t0, t0], [0.0, max_rate], color=GUIDE_GREY, linestyle="--", linewidth=1.45, zorder=2)
    ax2.plot([t[0], t0], [max_rate, max_rate], color=GUIDE_GREY, linestyle="--", linewidth=1.45, zorder=2)

    # Bell-shaped growth rate curve
    ax2.plot(t, dN_dt, color=ORANGE_MAIN, linewidth=3.4, solid_capstyle="round", zorder=4)
    # Very subtle soft fill under the curve to emphasize bell shape cleanly
    ax2.fill_between(t, 0.0, dN_dt, color=ORANGE_MAIN, alpha=0.07, zorder=1)

    # Maximum growth rate marker
    ax2.scatter(
        [t0], [max_rate],
        s=135, facecolor=ORANGE_MAIN, edgecolor=BG_WHITE, linewidth=2.3, zorder=5,
    )

    # Curve label dN/dt
    ax2.text(
        1.45, 0.232, r"$\boldsymbol{dN/dt}$",
        fontsize=24.0, color=ORANGE_MAIN,
        ha="left", va="center", zorder=5,
    )

    # Maximum growth rate annotation cleanly centered above peak
    ax2.annotate(
        "Maximum growth rate",
        xy=(t0, max_rate + 0.009),
        xytext=(t0, max_rate + 0.058),
        fontsize=20.0, fontweight="bold", color=NAVY,
        ha="center", va="bottom",
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.44",
            color=SLATE, lw=1.45,
        ),
        zorder=5,
    )

    # Rising side: Growth accelerates
    t_rise = -2.10
    y_rise = (K / (1.0 + np.exp(-t_rise))) * (1.0 - 1.0 / (1.0 + np.exp(-t_rise)))
    ax2.annotate(
        "Growth\naccelerates",
        xy=(t_rise - 0.12, y_rise + 0.004),
        xytext=(-4.00, 0.180),
        fontsize=19.5, color=DARK_SLATE,
        ha="center", va="center",
        linespacing=1.18,
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.44",
            color=MUTED_SLATE, lw=1.4, connectionstyle="arc3,rad=-0.12",
        ),
        zorder=5,
    )

    # Falling side: Growth decelerates
    t_fall = 2.15
    y_fall = (K / (1.0 + np.exp(-t_fall))) * (1.0 - 1.0 / (1.0 + np.exp(-t_fall)))
    ax2.annotate(
        "Growth\ndecelerates",
        xy=(t_fall + 0.12, y_fall + 0.004),
        xytext=(4.10, 0.155),
        fontsize=19.5, color=DARK_SLATE,
        ha="center", va="center",
        linespacing=1.18,
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.44",
            color=MUTED_SLATE, lw=1.4, connectionstyle="arc3,rad=0.14",
        ),
        zorder=5,
    )

    ax2.set_xlim(-6.0, 6.0)
    ax2.set_ylim(0.0, 0.355)
    ax2.set_xticks([t0])
    ax2.set_xticklabels([r"$t_0$"], fontsize=21.2, color=NAVY)
    ax2.set_yticks([0.0, max_rate])
    ax2.set_yticklabels([r"$0$", r"$rK/4$"], fontsize=21.2, color=NAVY)
    ax2.set_xlabel(r"$\boldsymbol{t}$", fontsize=23.2, color=SLATE, labelpad=6)
    ax2.set_ylabel(r"$\boldsymbol{dN/dt}$", fontsize=23.2, color=SLATE, labelpad=10)

    # Shared clean spine & tick styling
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", length=6, width=1.25, color="#94a3b8", pad=7)

    fig.savefig(output_path, dpi=160, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()
