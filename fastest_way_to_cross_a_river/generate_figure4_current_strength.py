#!/usr/bin/env python3
"""Generate Figure 4: Influence of Current Strength on River Crossing.

Produces both the master vector SVG and PNG (2400 x 1584 px, 300 dpi)
using the same rounded panel-card language, tinted header strips, circular badges,
typography hierarchy, and color palette as Figure 3 and the Moon article plots:
  A — Uniform velocity profiles w(Y) = beta for beta = 0.4, 0.8, 1.2 and critical line w = 1.
  B — Normalized minimum crossing time T_uniform / T_0 = 1 / sqrt(1 - beta^2), with
      reference markers at beta = 0.4 (1.09), 2/3 (Fig. 3, 1.34), and 0.8 (1.67),
      still-water reference at T / T_0 = 1, and reachability limit at beta = 1.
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

# Paths
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_current_strength.png"
OUTPUT_SVG = IMAGES_DIR / "river_crossing_current_strength.svg"

# Canvas and Figure 3 scaling parity (8.0 x 5.28 in vs Figure 3's 10.0 in width -> FS = 0.80)
FIG_W, FIG_H = 8.0, 5.28
LOG_W, LOG_H = 10.0, 6.60
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figure 3 font size (pt) to Figure 4 physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figure 3 linewidth to Figure 4 physical canvas."""
    return width * FS


# Unified Figure 3 + Moon card palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"

COLOR_BETA_04 = "#438DCB"   # Subcritical (beta = 0.4)
COLOR_BETA_08 = "#D78B37"   # Stronger subcritical (beta = 0.8)
COLOR_BETA_12 = "#C93B2B"   # Supercritical (beta = 1.2) & unreachable limit (matches Fig. 3 red)
COLOR_CURVE = "#22978B"     # Analytical minimum crossing time curve (matches Fig. 3 teal)
COLOR_REF = "#888888"       # w = 1 and T/T0 = 1 reference dashed lines
COLOR_FIG3 = "#343A40"      # Reference marker beta = 2/3 (Figure 3)

CARD_HALO = [pe.withStroke(linewidth=lw(3.2), foreground=CARD_BG)]


def style_scientific_axes(ax: plt.Axes) -> None:
    """Apply clean scientific plot styling seamlessly integrated into the panel card."""
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.25))
    ax.spines["bottom"].set_linewidth(lw(1.25))
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fs(13.0),
        colors=SLATE,
        width=lw(1.1),
        length=4.2 * FS,
        pad=4.2 * FS,
    )
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.9), linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def create_figure(
    png_path: Path = OUTPUT_PNG,
    svg_path: Path = OUTPUT_SVG,
    dpi: int = 300,
) -> None:
    """Compose and render unified Figure 4 to SVG and PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)

    # Full-figure background axes in logical Figure-3 units (10.0 x 6.60)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    # 1. Global Header (exact Figure 3 title & subtitle hierarchy)
    t_main = ax_bg.text(
        5.0,
        6.35,
        "Influence of Current Strength on River Crossing",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_glob_sub = ax_bg.text(
        5.0,
        6.02,
        "Dimensionless velocity profiles and minimum crossing time in a uniform longitudinal current",
        fontsize=fs(15.1),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )

    # 2. Two Equal Side-by-Side Panel Cards (exact Figure 3 card style)
    margin_x = 0.14
    gap_x = 0.16
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.78
    card_y = 0.12
    card_h = 5.64  # top = 5.76
    hbar_h = 0.78
    badge_r = 0.140

    panels_spec = [
        {
            "letter": "A",
            "title": "Uniform velocity profiles",
            "subtitle": "Dimensionless current w(Y) = β",
            "accent": COLOR_BETA_04,
            "tint": "#EDF5FC",
            "border": "#A8CEEE",
        },
        {
            "letter": "B",
            "title": "Minimum crossing time",
            "subtitle": "Normalized time and reachability limit",
            "accent": COLOR_CURVE,
            "tint": "#EDF7F6",
            "border": "#A3D9D3",
        },
    ]

    checked_texts: list[tuple[str, plt.Text, float, float]] = [
        ("Main title", t_main, 0.0, LOG_W),
        ("Main sub", t_glob_sub, 0.0, LOG_W),
    ]
    plot_axes: list[plt.Axes] = []

    ax_y = card_y + 1.14  # 1.26 (room for larger ticks + Departure/Destination + larger bold x-label)
    ax_h = 3.46           # top = 4.72 (0.26 gap below header bottom 4.98)
    ax_w = 3.46
    ax_x_off = 1.14       # generous room inside card for enlarged 2-line bold y-labels + ticks

    card_bounds: list[tuple[float, float]] = []

    for idx, spec in enumerate(panels_spec):
        px = margin_x + idx * (card_w + gap_x)
        card_bounds.append((px, px + card_w))

        # Card body
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, card_y),
                card_w,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=lw(1.15),
                zorder=1,
            )
        )
        # Tinted header strip
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, card_y + card_h - hbar_h),
                card_w,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=spec["tint"],
                edgecolor=spec["border"],
                linewidth=lw(1.05),
                zorder=2,
            )
        )

        # Circular uppercase badge + bold title + italic subtitle
        y_top = card_y + card_h
        badge_cx = px + 0.23
        title_y = y_top - 0.230
        sub_y = y_top - 0.550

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
            fontsize=fs(12.8),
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
            fontsize=fs(14.2),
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
            fontsize=fs(14.8),
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"{spec['letter']} title", t_title, px, px + card_w))
        checked_texts.append((f"{spec['letter']} subtitle", t_sub, px, px + card_w))

        ax = fig.add_axes(
            [(px + ax_x_off) / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H],
            zorder=3,
        )
        style_scientific_axes(ax)
        plot_axes.append(ax)

    # =========================================================================
    # Panel A — Uniform velocity profiles w(Y) = beta
    # =========================================================================
    ax_a = plot_axes[0]
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.4)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])

    xl_a = ax_a.set_xlabel(
        r"Transverse coordinate, $\mathbfit{Y} = \mathbfit{y}/\mathbfit{L}$",
        fontsize=fs(13.4),
        fontweight="bold",
        color=NAVY,
        labelpad=26.5 * FS,
        x=0.45,
    )
    yl_a = ax_a.set_ylabel(
        "Dimensionless longitudinal current,\n" + r"$\mathbfit{w}(\mathbfit{Y}) = \mathbfit{u}_{\mathbfit{x}}/\mathbfit{V}$",
        fontsize=fs(13.8),
        fontweight="bold",
        color=NAVY,
        labelpad=5.5 * FS,
        linespacing=1.18,
    )
    checked_texts.append(("A xlabel", xl_a, *card_bounds[0]))
    checked_texts.append(("A ylabel", yl_a, *card_bounds[0]))

    # Enlarged bank indicators beneath Y = 0 and Y = 1 ticks
    t_dep = ax_a.text(
        0.04,
        -0.115,
        "Departure bank",
        transform=ax_a.transAxes,
        fontsize=fs(12.0),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="top",
    )
    t_dest = ax_a.text(
        1.032,
        -0.115,
        "Destination bank",
        transform=ax_a.transAxes,
        fontsize=fs(12.0),
        style="italic",
        color=MUTED_SLATE,
        ha="right",
        va="top",
    )
    checked_texts.append(("A dep", t_dep, *card_bounds[0]))
    checked_texts.append(("A dest", t_dest, *card_bounds[0]))

    # Critical horizontal reference line w(Y) = 1 (no shading above!)
    ax_a.axhline(1.0, color=COLOR_REF, linewidth=lw(1.45), linestyle="--", zorder=3)
    ax_a.text(
        0.025,
        1.032,
        r"$w = 1$ (boat speed)",
        fontsize=fs(13.2),
        color="#555555",
        ha="left",
        va="bottom",
        path_effects=CARD_HALO,
        zorder=5,
    )

    # Three uniform velocity profiles
    for beta_val, col in [
        (0.4, COLOR_BETA_04),
        (0.8, COLOR_BETA_08),
        (1.2, COLOR_BETA_12),
    ]:
        ax_a.plot([0.0, 1.0], [beta_val, beta_val], color=col, linewidth=lw(2.7), solid_capstyle="butt", zorder=4)

    ax_a.text(0.97, 0.435, "β = 0.4", fontsize=fs(13.8), fontweight="bold", color=COLOR_BETA_04, ha="right", va="bottom", path_effects=CARD_HALO, zorder=6)
    ax_a.text(0.97, 0.835, "β = 0.8", fontsize=fs(13.8), fontweight="bold", color=COLOR_BETA_08, ha="right", va="bottom", path_effects=CARD_HALO, zorder=6)
    ax_a.text(0.97, 1.235, "β = 1.2", fontsize=fs(13.8), fontweight="bold", color=COLOR_BETA_12, ha="right", va="bottom", path_effects=CARD_HALO, zorder=6)

    # =========================================================================
    # Panel B — Normalized minimum crossing time T_uniform / T_0
    # =========================================================================
    ax_b = plot_axes[1]
    ax_b.set_xlim(0.0, 1.3)
    ax_b.set_ylim(0.0, 5.0)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax_b.set_yticks([0, 1, 2, 3, 4, 5])

    xl_b = ax_b.set_xlabel(
        r"Dimensionless current strength, $\mathbf{\beta} = \mathbfit{U}/\mathbfit{V}$",
        fontsize=fs(13.2),
        fontweight="bold",
        color=NAVY,
        labelpad=26.5 * FS,
        x=0.39,
    )
    yl_b = ax_b.set_ylabel(
        "Normalized crossing time,\n" + r"$\mathbfit{T}_{\mathbf{uniform}}/\mathbfit{T}_{\mathbf{0}}$",
        fontsize=fs(13.8),
        fontweight="bold",
        color=NAVY,
        labelpad=5.5 * FS,
        linespacing=1.18,
    )
    checked_texts.append(("B xlabel", xl_b, *card_bounds[1]))
    checked_texts.append(("B ylabel", yl_b, *card_bounds[1]))

    # Unreachable shaded region (beta >= 1) and vertical asymptote
    ax_b.axvspan(1.0, 1.3, facecolor=COLOR_BETA_12, alpha=0.09, edgecolor="none", zorder=1)
    ax_b.axvline(1.0, color=COLOR_BETA_12, linewidth=lw(1.5), linestyle="--", zorder=3)

    # Still-water reference line T / T_0 = 1
    ax_b.axhline(1.0, color=COLOR_REF, linewidth=lw(1.25), linestyle="--", zorder=2.5)
    ax_b.text(
        0.03,
        0.88,
        "Still-water\nreference",
        fontsize=fs(12.6),
        style="italic",
        color=MUTED_SLATE,
        ha="left",
        va="top",
        linespacing=1.12,
        path_effects=CARD_HALO,
        zorder=5,
    )

    # Analytical curve clipped cleanly at y = 5 (reaches y = 5 at beta = sqrt(24/25) ~ 0.9798)
    betas = np.concatenate([
        np.linspace(0.0, 0.90, 300),
        np.linspace(0.90, 0.992, 400),
    ])
    tau = 1.0 / np.sqrt(1.0 - betas**2)
    ax_b.plot(betas, tau, color=COLOR_CURVE, linewidth=lw(2.7), clip_on=True, zorder=4)

    # Three reference points: beta = 0.4 (blue), 2/3 (dark gray, Fig. 3), 0.8 (orange)
    b04, y04 = 0.4, 1.0 / math.sqrt(1.0 - 0.4**2)
    b23, y23 = 2.0 / 3.0, 1.0 / math.sqrt(1.0 - (2.0 / 3.0) ** 2)
    b08, y08 = 0.8, 1.0 / math.sqrt(1.0 - 0.8**2)

    marker_size = 56.0 * (FS**1.4)
    for bx, by, col in [(b04, y04, COLOR_BETA_04), (b23, y23, COLOR_FIG3), (b08, y08, COLOR_BETA_08)]:
        ax_b.scatter(
            [bx],
            [by],
            s=marker_size,
            facecolor=col,
            edgecolor="#FFFFFF",
            linewidth=lw(1.15),
            zorder=6,
        )

    ax_b.annotate(
        "β = 0.4\n" + r"$T/T_0$ = 1.09",
        xy=(b04, y04),
        xytext=(0.24, 1.76),
        fontsize=fs(12.2),
        fontweight="bold",
        color=COLOR_BETA_04,
        ha="center",
        va="bottom",
        linespacing=1.15,
        path_effects=CARD_HALO,
        arrowprops=dict(arrowstyle="-", color=COLOR_BETA_04, lw=lw(1.15), shrinkA=2, shrinkB=5),
        zorder=7,
    )
    ax_b.annotate(
        "β = 2/3 (Fig. 4)\n" + r"$T/T_0$ = 1.34",
        xy=(b23, y23),
        xytext=(0.68, 0.37),
        fontsize=fs(12.2),
        fontweight="bold",
        color=COLOR_FIG3,
        ha="center",
        va="center",
        linespacing=1.15,
        path_effects=CARD_HALO,
        arrowprops=dict(arrowstyle="-", color=COLOR_FIG3, lw=lw(1.15), shrinkA=2, shrinkB=5),
        zorder=7,
    )
    ax_b.annotate(
        "β = 0.8\n" + r"$T/T_0$ = 1.67",
        xy=(b08, y08),
        xytext=(0.48, 2.78),
        fontsize=fs(12.2),
        fontweight="bold",
        color=COLOR_BETA_08,
        ha="center",
        va="bottom",
        linespacing=1.15,
        path_effects=CARD_HALO,
        arrowprops=dict(arrowstyle="-", color=COLOR_BETA_08, lw=lw(1.15), shrinkA=2, shrinkB=5),
        zorder=7,
    )

    # Reachability regime & asymptote annotations
    ax_b.text(
        0.03,
        4.74,
        "Destination reachable",
        fontsize=fs(13.4),
        fontweight="bold",
        color=COLOR_CURVE,
        ha="left",
        va="top",
        path_effects=CARD_HALO,
        zorder=6,
    )
    ax_b.text(
        0.92,
        3.78,
        r"$T/T_0 \to \infty$" + "\n" + r"as $\beta \to 1^-$",
        fontsize=fs(12.8),
        color=COLOR_BETA_12,
        ha="right",
        va="center",
        linespacing=1.22,
        path_effects=CARD_HALO,
        zorder=6,
    )
    ax_b.text(
        1.15,
        3.02,
        "Destination unreachable",
        fontsize=fs(13.2),
        fontweight="bold",
        color=COLOR_BETA_12,
        ha="center",
        va="center",
        rotation=90,
        zorder=6,
    )

    # Programmatic horizontal fit verification in logical units
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_bg = ax_bg.transData.inverted()
    for name, txt, box_left, box_right in checked_texts:
        bb = txt.get_window_extent(renderer=renderer)
        (x0, _), (x1, _) = inv_bg.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        pad_l = x0 - box_left
        pad_r = box_right - x1
        print(f"  [FIT] {name:12s}: left_pad={pad_l:.3f}, right_pad={pad_r:.3f}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
