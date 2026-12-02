#!/usr/bin/env python3
"""
generate_subscriber_growth_data.py

Generates the opening observational dataset figure for the article:
"Fisher information and parameter uncertainty in nonlinear models"

Plots the eight quarterly paid-subscriber observations (Q1 2020 to Q4 2021)
independently of any modeling assumptions (discrete observations only, no
fitted curve), with exact reported values annotated above each point.

Output:
  images/subscriber_growth_2020_2021.png
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "subscriber_growth_2020_2021.png"

QUARTERS = [
    "Q1 2020", "Q2 2020", "Q3 2020", "Q4 2020",
    "Q1 2021", "Q2 2021", "Q3 2021", "Q4 2021",
]
SUBSCRIBERS_MILLIONS = np.array([1.1, 1.3, 1.5, 1.6, 1.8, 1.9, 2.2, 2.5], dtype=float)


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matplotlib.rcParams.update({
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.15,
    })

    # Color palette matching the light editorial scientific style
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GRID_COLOR = "#e2e8f0"
    STEM_COLOR = "#cbd5e1"
    BLUE_MAIN = "#2563eb"
    BLUE_DARK = "#1d4ed8"

    fig_w, fig_h = 10.6, 6.2
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=BG_WHITE)

    # Background canvas for subtle editorial card framing
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # Outer subtle rounded card
    card = patches.FancyBboxPatch(
        (0.022, 0.032), 0.956, 0.936,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.3, zorder=1,
    )
    ax_bg.add_patch(card)

    # Title and subtitle
    fig.text(
        0.50, 0.908,
        "Quarterly Paid Subscribers (2020–2021)",
        fontsize=20.0, fontweight="bold", color=NAVY,
        ha="center", va="center", zorder=3,
    )
    fig.text(
        0.50, 0.842,
        "Observation period used for initial parameter estimation",
        fontsize=15.5, style="italic", color=MUTED_SLATE,
        ha="center", va="center", zorder=3,
    )

    # Main plot axes
    ax = fig.add_axes([0.125, 0.175, 0.815, 0.595], zorder=2)
    ax.set_facecolor(BG_WHITE)

    x = np.arange(len(QUARTERS), dtype=float)
    y = SUBSCRIBERS_MILLIONS

    # Subtle horizontal gridlines
    ax.yaxis.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
    ax.set_axisbelow(True)

    # Subtle vertical divider between 2020 and 2021
    ax.axvline(3.5, color="#cbd5e1", linestyle=":", linewidth=1.1, zorder=1)
    ax.text(
        1.5, 2.86, "2020",
        fontsize=13.5, fontweight="bold", color="#64748b",
        ha="center", va="center", zorder=2,
    )
    ax.text(
        5.5, 2.86, "2021",
        fontsize=13.5, fontweight="bold", color="#64748b",
        ha="center", va="center", zorder=2,
    )

    # Delicate vertical drop guides from each observation to the horizontal axis
    ax.vlines(x, 0.0, y, colors=STEM_COLOR, linestyles="-", linewidth=1.2, alpha=0.75, zorder=2)

    # Discrete observation markers (no fitted curve or connecting line)
    ax.scatter(
        x, y,
        s=115, facecolor=BLUE_MAIN, edgecolor=BG_WHITE, linewidth=2.0,
        zorder=4, label="Observed quarterly count (n = 8)",
    )
    # Crisp outer ring for sharpness at 680px downscale
    ax.scatter(
        x, y,
        s=132, facecolor="none", edgecolor=BLUE_DARK, linewidth=0.9, alpha=0.55,
        zorder=3,
    )

    # Exact reported values annotated cleanly above each point
    for xi, yi in zip(x, y):
        ax.annotate(
            f"{yi:.1f}",
            xy=(xi, yi),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13.2,
            fontweight="bold",
            color=NAVY,
            zorder=5,
        )

    # Axes limits, ticks, and labels
    ax.set_xlim(-0.55, len(QUARTERS) - 0.45)
    ax.set_ylim(0.0, 3.05)

    ax.set_xticks(x)
    ax.set_xticklabels(QUARTERS, fontsize=12.2, color=DARK_SLATE)
    ax.set_yticks(np.arange(0.0, 3.01, 0.5))
    ax.set_yticklabels([f"{val:.1f}" for val in np.arange(0.0, 3.01, 0.5)], fontsize=13.2, color=DARK_SLATE)

    ax.set_xlabel("Quarter", fontsize=14.8, fontweight="bold", color=SLATE, labelpad=10)
    ax.set_ylabel("Paid subscribers (millions)", fontsize=14.8, fontweight="bold", color=SLATE, labelpad=11)

    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(axis="both", which="major", length=5, width=1.1, color="#94a3b8", pad=6)

    # Clean legend in upper left (spacious empty region)
    leg = ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.87),
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.95,
        fontsize=13.2,
        borderpad=0.55,
        handletextpad=0.45,
    )
    for text in leg.get_texts():
        text.set_color(DARK_SLATE)

    fig.savefig(output_path, dpi=200, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()

