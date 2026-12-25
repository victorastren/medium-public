#!/usr/bin/env python3
"""Generate Figure 2: Two Complementary Methods for Determining Stellar Distances.

Strictly follows the font-size hierarchy and scaling parity of
fastest_way_to_cross_a_river (Figures 8-10: FIG_W = 8.0, LOG_W = 10.0, FS = 0.80,
all key text fs(12.2)-fs(18.6)) with the 15-Minute Universe color palette
(time_to_reach_the_sun_center & mystery_of_two_sides_of_the_moon):
  A — Geometry of annual stellar parallax (Earth's orbit, 1 AU baseline,
      parallax angle p, apparent shift 2p against distant background stars).
  B — Exact published near-infrared (K_s-band) period-luminosity relations for
      fundamental-mode classical Cepheids (Breuval et al., 2022, Table 4) and
      fundamental-mode RR Lyrae stars (Bhardwaj et al., 2023, Table 3, [Fe/H] = -1.5).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PNG = BASE_DIR / "images" / "fig02_stellar_distance_methods.png"

# Exact fastest_way_to_cross_a_river scaling parity (LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 5.60
LOG_W = 10.0
FS = FIG_W / LOG_W  # 0.80

def fs(pt: float) -> float:
    return pt * FS

def lw(w: float) -> float:
    return w * FS

# 15-Minute Universe palette (time_to_reach_the_sun_center & mystery_of_two_sides_of_the_moon)
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
HEADER_A_BG = "#FEF3C7"     # Warm solar-amber tint (Sun Fig. 1A / Moon Fig. 3A)
HEADER_A_EDGE = "#F5D08A"
HEADER_B_BG = "#E6F6F4"     # Deep slate-teal tint (Sun Fig. 1B)
HEADER_B_EDGE = "#7FD8CF"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_CARD = "#E2E8F0"
SPINE_COLOR = "#343A40"

AMBER = "#D97706"           # Solar amber-gold
GOLD = "#F5B700"
TEAL = "#0F766E"            # Deep slate-teal
BLUE = "#0369A1"            # Cool slate-blue
PLUM = "#AE5279"            # KREEP plum-rose

WHITE_HALO = [pe.withStroke(linewidth=lw(3.4), foreground="#FFFFFF")]
DARK_HALO = [pe.withStroke(linewidth=lw(3.0), foreground="#0F172A")]


def draw_panel_card(fig, x0, y0, w, h, badge, title, subtitle, header_bg, header_edge, badge_color):
    """Draw rounded panel card + snug tinted header strip (matching River Fig. 8-9)."""
    hbar_h = 0.109
    card = patches.FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.15), zorder=0,
    )
    fig.add_artist(card)
    header = patches.FancyBboxPatch(
        (x0, y0 + h - hbar_h), w, hbar_h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=header_bg, edgecolor=header_edge, linewidth=lw(1.05), zorder=1,
    )
    fig.add_artist(header)

    fig_w, fig_h = fig.get_size_inches()
    r_x = 0.0155
    r_y = r_x * (fig_w / fig_h)
    cx = x0 + 0.028
    title_y = y0 + h - 0.035
    sub_y = y0 + h - 0.080

    badge_el = patches.Ellipse((cx, title_y), 2 * r_x, 2 * r_y, transform=fig.transFigure, facecolor=badge_color, edgecolor="none", zorder=3)
    fig.add_artist(badge_el)
    fig.text(cx, title_y - 0.001, badge, color="white", fontsize=fs(12.8), fontweight="bold", ha="center", va="center", zorder=4)

    tx = cx + r_x + 0.010
    fig.text(tx, title_y, title, color=NAVY, fontsize=fs(15.0), fontweight="bold", ha="left", va="center", zorder=4)
    fig.text(x0 + 0.013, sub_y, subtitle, color=SLATE, fontsize=fs(14.4), style="italic", ha="left", va="center", zorder=4)
    return hbar_h


def draw_panel_a_parallax(ax: plt.Axes) -> None:
    """Fill full card width/height with crisp, large parallax geometry (not to scale)."""
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-3.25, 3.25)
    ax.set_ylim(-1.60, 5.20)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(lw(0.95))

    # Distant background stars strip (top edge-to-edge)
    bg_band = patches.Rectangle((-3.25, 3.72), 6.50, 1.48, facecolor="#0F172A", edgecolor="none", zorder=1)
    ax.add_patch(bg_band)
    rng = np.random.default_rng(12)
    bx = rng.uniform(-3.10, 3.10, 58)
    by = rng.uniform(3.84, 5.08, 58)
    ax.scatter(bx, by, s=rng.uniform(2, 10, 58), color="#E2E8F0", alpha=0.72, edgecolors="none", zorder=2)
    ax.text(0.0, 4.92, "Distant background stars", fontsize=fs(13.0), fontweight="bold", color="#F8FAFC", ha="center", va="center", path_effects=DARK_HALO, zorder=4)

    # Geometry coordinates (maximizing vertical span & side margins inside card)
    sun = (0.0, -0.35)
    earth_jan = (-1.54, -0.35)
    earth_jul = (1.54, -0.35)
    star = (0.0, 1.75)

    y_bg = 4.24
    def extend_to_y(p0, p1, y_target):
        t = (y_target - p0[1]) / (p1[1] - p0[1])
        return p0[0] + t * (p1[0] - p0[0]), y_target

    app_jan = extend_to_y(earth_jan, star, y_bg)
    app_jul = extend_to_y(earth_jul, star, y_bg)

    # Earth's orbit
    orbit = patches.Ellipse(sun, width=3.08, height=0.84, fill=False, edgecolor=BLUE, linewidth=lw(2.2), alpha=0.90, zorder=3)
    ax.add_patch(orbit)

    # Shaded right triangle illustrating parallax angle p
    ax.add_patch(patches.Polygon(np.array([sun, earth_jul, star]), closed=True, facecolor="#FEF3C7", alpha=0.60, edgecolor="none", zorder=2))

    # Central Sun-star reference line (distance d)
    ax.plot([sun[0], star[0]], [sun[1], star[1]], color=SLATE, lw=lw(1.5), ls=":", zorder=4)

    # Sightlines from Earth (Jan & Jul) through nearby star to distant strip
    ax.plot([earth_jan[0], star[0]], [earth_jan[1], star[1]], color=PLUM, lw=lw(2.2), zorder=5)
    ax.plot([star[0], app_jan[0]], [star[1], app_jan[1]], color=PLUM, lw=lw(1.7), ls="--", zorder=5)
    ax.plot([earth_jul[0], star[0]], [earth_jul[1], star[1]], color=TEAL, lw=lw(2.2), zorder=5)
    ax.plot([star[0], app_jul[0]], [star[1], app_jul[1]], color=TEAL, lw=lw(1.7), ls="--", zorder=5)

    # Apparent positions on distant strip
    ax.scatter([app_jan[0]], [app_jan[1]], s=110, marker="*", color="#E5A9C3", edgecolor="white", linewidth=0.6, zorder=8)
    ax.scatter([app_jul[0]], [app_jul[1]], s=110, marker="*", color="#5EEAD4", edgecolor="white", linewidth=0.6, zorder=8)
    ax.annotate("", xy=(app_jan[0] + 0.14, app_jan[1]), xytext=(app_jul[0] - 0.14, app_jul[1]),
                arrowprops=dict(arrowstyle="<->", color="#FDE68A", lw=lw(1.8)), zorder=7)
    ax.text(0.0, 3.92, "Apparent shift (2p)", fontsize=fs(11.6), fontweight="bold", color="#FDE68A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#0F172A", ec="none", alpha=0.88),
            zorder=8)
    ax.text(app_jan[0], 4.54, "Jan", fontsize=fs(12.2), fontweight="bold", color="#E5A9C3", ha="center", va="center", path_effects=DARK_HALO, zorder=8)
    ax.text(app_jul[0], 4.54, "Jul", fontsize=fs(12.2), fontweight="bold", color="#5EEAD4", ha="center", va="center", path_effects=DARK_HALO, zorder=8)

    # Parallax angle p arc at the star
    ang_earth_jul = np.degrees(np.arctan2(earth_jul[1] - star[1], earth_jul[0] - star[0]))
    arc_p = patches.Arc(star, width=1.18, height=1.12, angle=0, theta1=270.0, theta2=360.0 + ang_earth_jul,
                        color=AMBER, linewidth=lw(2.3), zorder=7)
    ax.add_patch(arc_p)
    ax.text(0.36, 0.96, "p", fontsize=fs(15.2), fontweight="bold", style="italic", color=AMBER, ha="center", va="center", zorder=8)

    # Baseline 1 AU arrow (well below orbit)
    ax.annotate("", xy=(sun[0], -1.04), xytext=(earth_jul[0], -1.04), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=lw(1.9)))
    ax.text(earth_jul[0] / 2.0, -1.16, "1 AU", fontsize=fs(12.6), fontweight="bold", color=BLUE, ha="center", va="top")

    # Distance d label
    ax.text(-0.20, 0.62, "d", fontsize=fs(14.8), fontweight="bold", style="italic", color=SLATE, ha="right", va="center", path_effects=WHITE_HALO, zorder=8)

    # Sun, Earth (Jan / Jul), Nearby Star
    ax.scatter([sun[0]], [sun[1]], s=290, facecolor=GOLD, edgecolor=NAVY, lw=lw(1.3), zorder=9)
    ax.text(sun[0], sun[1] - 0.34, "Sun", fontsize=fs(12.6), fontweight="bold", color=NAVY, ha="center", va="top", path_effects=WHITE_HALO)

    ax.scatter([earth_jan[0]], [earth_jan[1]], s=115, facecolor=PLUM, edgecolor="white", lw=lw(1.1), zorder=9)
    ax.text(earth_jan[0] - 0.22, earth_jan[1] - 0.02, "Earth\n(Jan)", fontsize=fs(12.0), fontweight="bold", color=PLUM, ha="right", va="center")

    ax.scatter([earth_jul[0]], [earth_jul[1]], s=115, facecolor=TEAL, edgecolor="white", lw=lw(1.1), zorder=9)
    ax.text(earth_jul[0] + 0.22, earth_jul[1] - 0.02, "Earth\n(Jul)", fontsize=fs(12.0), fontweight="bold", color=TEAL, ha="left", va="center")

    ax.scatter([star[0]], [star[1]], s=250, marker="*", facecolor=GOLD, edgecolor=NAVY, lw=lw(1.0), zorder=10)
    ax.text(star[0] - 0.34, star[1] + 0.06, "Nearby\nstar", fontsize=fs(12.4), fontweight="bold", color=NAVY, ha="right", va="center", path_effects=WHITE_HALO, zorder=10)

    # Large, crisp formula card in clear right-hand white space (clear of sightline and card edge)
    ax.text(
        3.04, 2.08,
        "d (pc) = 1 / p (″)\nNot to scale",
        fontsize=fs(12.8), fontweight="bold", color=NAVY,
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=lw(1.15)),
        zorder=9,
    )


def draw_panel_b_pl_relations(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, which="major", color=GRID_CARD, linestyle="--", linewidth=lw(0.9), zorder=0)
    ax.grid(True, which="minor", color="#EEF2F6", linestyle=":", linewidth=lw(0.6), zorder=0)

    # Exact published K_s-band fundamental-mode calibrations (no illustrative bands):
    # RR Lyrae (RRab, [Fe/H] = -1.5): Bhardwaj et al. (2023), Table 3
    #   M_Ks = -0.81 - 2.39 * log10(P) + 0.18 * [Fe/H] = -1.08 - 2.39 * log10(P)
    p_rr = np.geomspace(0.38, 0.85, 80)
    m_rr = -1.08 - 2.39 * np.log10(p_rr)
    ax.plot(p_rr, m_rr, color=BLUE, lw=lw(3.4), zorder=4)

    # Classical Cepheids (Milky Way, fundamental mode): Breuval et al. (2022), Table 4
    #   M_Ks = -4.929 - 3.235 * (log10(P) - 0.7)
    p_cep = np.geomspace(1.5, 55.0, 120)
    m_cep = -4.929 - 3.235 * (np.log10(p_cep) - 0.7)
    ax.plot(p_cep, m_cep, color=TEAL, lw=lw(3.4), zorder=4)

    # Direct, large Medium-readable labels
    ax.text(
        0.30, -2.18,
        "RR Lyrae\n(Old stellar populations,\nGalactic halo)",
        fontsize=fs(11.6), fontweight="bold", color=BLUE, ha="left", va="center",
        path_effects=WHITE_HALO, zorder=6,
    )
    ax.annotate(
        "",
        xy=(0.59, -1.08 - 2.39 * np.log10(0.59)),
        xytext=(0.45, -1.52),
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=lw(1.6), shrinkA=2, shrinkB=5),
        zorder=6,
    )
    ax.text(
        0.90, -7.42,
        "Classical Cepheids\n(Young Galactic disk\nand spiral arms)",
        fontsize=fs(11.6), fontweight="bold", color=TEAL, ha="left", va="center",
        path_effects=WHITE_HALO, zorder=6,
    )
    ax.annotate(
        "",
        xy=(4.2, -4.929 - 3.235 * (np.log10(4.2) - 0.7)),
        xytext=(3.2, -6.55),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=lw(1.6), shrinkA=2, shrinkB=5),
        zorder=6,
    )

    m_cep_10 = -4.929 - 3.235 * (1.0 - 0.7)  # -5.8995 mag
    ax.scatter([10.0], [m_cep_10], s=18, facecolor=TEAL, edgecolor=TEAL, lw=lw(0.8), zorder=7)
    ax.annotate(
        "P = 10 d\nM ≈ −5.9",
        xy=(10.0, m_cep_10),
        xytext=(15.5, -4.65),
        fontsize=fs(11.8), fontweight="bold", color=NAVY,
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=lw(1.05)),
        arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=lw(1.25), shrinkA=2, shrinkB=5),
        zorder=8,
    )

    # Brighter arrow in clear upper-left corner
    ax.annotate("", xy=(0.39, -8.25), xytext=(0.39, -5.55), arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=lw(2.1)))
    ax.text(0.49, -6.90, "Brighter", fontsize=fs(12.2), fontweight="bold", color=AMBER, ha="left", va="center", rotation=90)

    ax.set_xscale("log")
    ax.set_xlim(0.28, 75.0)
    ax.set_ylim(0.75, -8.85)  # Inverted magnitude axis
    ticks = [0.3, 1, 3, 10, 30]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=fs(12.6), color=NAVY)
    ax.set_yticks([0, -2, -4, -6, -8])
    ax.set_yticklabels(["0", "−2", "−4", "−6", "−8"], fontsize=fs(12.6), color=NAVY)
    ax.set_xlabel("Pulsation period, P (days)", fontsize=fs(13.8), fontweight="bold", color=SLATE, labelpad=6)
    ax.set_ylabel(r"Absolute magnitude, $M_{K_s}$ (mag)", fontsize=fs(13.8), fontweight="bold", color=SLATE, labelpad=5)

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_edgecolor(SPINE_COLOR)
        ax.spines[sp].set_linewidth(lw(1.15))


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)

    fig.text(0.5, 0.935, "Two Complementary Methods for Stellar Distances", fontsize=fs(18.6), fontweight="bold", color=NAVY, ha="center", va="center")

    margin_x = 0.020
    gap_x = 0.020
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.032
    card_h = 0.848

    hbar_a = draw_panel_card(
        fig, margin_x, card_y, card_w, card_h,
        "A", "Annual parallax", "Apparent stellar shift over six months",
        HEADER_A_BG, HEADER_A_EDGE, AMBER,
    )
    ax_a = fig.add_axes([margin_x + 0.014, card_y + 0.020, card_w - 0.028, card_h - hbar_a - 0.038])
    draw_panel_a_parallax(ax_a)

    x0_b = margin_x + card_w + gap_x
    hbar_b = draw_panel_card(
        fig, x0_b, card_y, card_w, card_h,
        "B", "Period–luminosity relations", r"Near-infrared $K_s$-band calibrations",
        HEADER_B_BG, HEADER_B_EDGE, TEAL,
    )
    ax_b = fig.add_axes([x0_b + 0.095, card_y + 0.106, card_w - 0.115, card_h - hbar_b - 0.132])
    draw_panel_b_pl_relations(ax_b)

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
