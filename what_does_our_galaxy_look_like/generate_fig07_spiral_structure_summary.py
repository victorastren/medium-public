#!/usr/bin/env python3
"""Generate Figure 7: Galactic Spiral Structure: What the Observations Support.

Exports a compact 5-row x 2-column graphical summary table (Currently favored vs.
Still uncertain) matching the visual style, palette, and mobile-first typography
of Figures 3–6 (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80, 300 dpi -> 2400 px wide).
PNG only per workspace rules.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PNG = BASE_DIR / "images" / "fig07_spiral_structure_summary.png"

# Unified Figures 3–6 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"

TEAL = "#0F766E"
TEAL_TINT = "#E6F6F4"
TEAL_BORDER = "#99DDD6"

AMBER = "#B45309"
AMBER_TINT = "#FEF3C7"
AMBER_BORDER = "#F3D08A"

FIG_W = 8.0
FIG_H = 5.35      # 2400 x 1605 px @ 300 dpi
LOG_W = 10.0
FS = FIG_W / LOG_W
DPI = 300


def fs(pt: float) -> float:
    return pt * FS


def lw(w: float) -> float:
    return w * FS


ROWS = [
    (
        "Number of\narms",
        "Older stars: two dominant arms;\ngas & dust: four-arm picture.",
        "No definitive global arm count\nacross all Galactic tracers.",
    ),
    (
        "Arm\npositions",
        "Agreement in well-sampled areas,\nnotably inner Sagittarius–Carina.",
        "Poorly constrained in distant\nand dust-obscured regions.",
    ),
    (
        "Arm\ngeometry",
        "More open Perseus arm in the\nthird Galactic quadrant (Q3).",
        "Geometry of the outer arms and\ntheir identification as distinct arms\nor extensions of other arms.",
    ),
    (
        "Arm\nconnectivity",
        "Recent maser measurements suggest\npossible Perseus–Sagittarius convergence.",
        "Proposed junction and global\nconnections remain unconfirmed.",
    ),
    (
        "Model\nagreement",
        "Cepheid comparisons favor Drimmel’s\nfitted segments over those of\nHou & Han in the sampled outer disk.",
        "Neither the Reid nor the Xu global\nspiral-arm network is decisively favored.",
    ),
]


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_WHITE)

    # Overall title
    fig.text(
        0.5, 0.928,
        "Galactic Spiral Structure: What the Observations Support",
        fontsize=fs(18.0), fontweight="bold", color=NAVY, ha="center", va="center",
    )

    # Layout geometry (figure fractions)
    mx = 0.016
    gap_c = 0.009
    w_q = 0.144
    w_col = (1.0 - 2 * mx - w_q - 2 * gap_c) / 2.0  # ~0.403 each

    x_q = mx
    x_fav = x_q + w_q + gap_c
    x_unc = x_fav + w_col + gap_c

    # Outer table card backdrop
    outer_y0, outer_h = 0.042, 0.822
    fig.add_artist(patches.FancyBboxPatch(
        (mx - 0.008, outer_y0 - 0.010), 1.0 - 2 * mx + 0.016, outer_h + 0.020,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER,
        linewidth=lw(1.15), zorder=0,
    ))

    # Column header pills
    hdr_h = 0.095
    hdr_y = outer_y0 + outer_h - hdr_h
    round_hdr = 0.015

    # Question header
    fig.add_artist(patches.FancyBboxPatch(
        (x_q, hdr_y), w_q, hdr_h,
        boxstyle=f"round,pad=0.0,rounding_size={round_hdr}",
        transform=fig.transFigure, facecolor="#E2E8F0", edgecolor=CARD_BORDER,
        linewidth=lw(0.9), zorder=1,
    ))
    fig.text(
        x_q + w_q / 2.0, hdr_y + hdr_h / 2.0,
        "Property",
        fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="center", va="center", zorder=3,
    )

    # Currently favored header
    fig.add_artist(patches.FancyBboxPatch(
        (x_fav, hdr_y), w_col, hdr_h,
        boxstyle=f"round,pad=0.0,rounding_size={round_hdr}",
        transform=fig.transFigure, facecolor=TEAL_TINT, edgecolor=TEAL_BORDER,
        linewidth=lw(1.0), zorder=1,
    ))
    fig.text(
        x_fav + w_col / 2.0, hdr_y + hdr_h / 2.0,
        "Currently favored",
        fontsize=fs(13.8), fontweight="bold", color=TEAL, ha="center", va="center", zorder=3,
    )

    # Still uncertain header
    fig.add_artist(patches.FancyBboxPatch(
        (x_unc, hdr_y), w_col, hdr_h,
        boxstyle=f"round,pad=0.0,rounding_size={round_hdr}",
        transform=fig.transFigure, facecolor=AMBER_TINT, edgecolor=AMBER_BORDER,
        linewidth=lw(1.0), zorder=1,
    ))
    fig.text(
        x_unc + w_col / 2.0, hdr_y + hdr_h / 2.0,
        "Still uncertain",
        fontsize=fs(13.8), fontweight="bold", color=AMBER, ha="center", va="center", zorder=3,
    )

    # 5 data rows
    gap_r = 0.014
    body_top = hdr_y - 0.018
    body_bot = outer_y0 + 0.008
    row_h = (body_top - body_bot - 4 * gap_r) / 5.0

    for i, (prop, fav_txt, unc_txt) in enumerate(ROWS):
        ry = body_top - (i + 1) * row_h - i * gap_r
        cy = ry + row_h / 2.0

        # Property cell
        fig.add_artist(patches.FancyBboxPatch(
            (x_q, ry), w_q, row_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            transform=fig.transFigure, facecolor="#EEF2F6", edgecolor="#DCE4EC",
            linewidth=lw(0.85), zorder=1,
        ))
        fig.text(
            x_q + w_q / 2.0, cy, prop,
            fontsize=fs(13.0), fontweight="bold", color=NAVY,
            ha="center", va="center", linespacing=1.18, zorder=3,
        )

        # Favored cell (white with crisp left accent bar)
        fig.add_artist(patches.FancyBboxPatch(
            (x_fav, ry), w_col, row_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            transform=fig.transFigure, facecolor="#FFFFFF", edgecolor="#D8E5E3",
            linewidth=lw(0.85), zorder=1,
        ))
        fig.add_artist(patches.FancyBboxPatch(
            (x_fav + 0.004, ry + 0.010), 0.0055, row_h - 0.020,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            transform=fig.transFigure, facecolor=TEAL, edgecolor="none", zorder=2,
        ))
        fig.text(
            x_fav + 0.016, cy, fav_txt,
            fontsize=fs(13.0), color=NAVY,
            ha="left", va="center", linespacing=1.18, zorder=3,
        )

        # Uncertain cell (white with crisp left accent bar)
        fig.add_artist(patches.FancyBboxPatch(
            (x_unc, ry), w_col, row_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            transform=fig.transFigure, facecolor="#FFFFFF", edgecolor="#EDE0C9",
            linewidth=lw(0.85), zorder=1,
        ))
        fig.add_artist(patches.FancyBboxPatch(
            (x_unc + 0.004, ry + 0.010), 0.0055, row_h - 0.020,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            transform=fig.transFigure, facecolor=AMBER, edgecolor="none", zorder=2,
        ))
        fig.text(
            x_unc + 0.016, cy, unc_txt,
            fontsize=fs(13.0), color=SLATE,
            ha="left", va="center", linespacing=1.18, zorder=3,
        )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG} ({int(round(FIG_W * DPI))} x {int(round(FIG_H * DPI))} px @ {DPI} dpi)")


if __name__ == "__main__":
    main()
