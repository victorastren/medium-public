#!/usr/bin/env python3
"""Generate Figure 1: Schematic Edge-On Structure of the Milky Way.

Uses the 15-Minute Universe palette and large Medium-readable typography
(3000 x 1755 px, 300 dpi, LOG_W = 10.0, all key labels 12.2-22.5 pt).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PNG = BASE_DIR / "images" / "fig01_milky_way_structure.png"

FIG_W, FIG_H = 10.0, 5.05
FS = 1.0  # LOG_W = 10.0

def fs(pt: float) -> float:
    return pt * FS

def lw(w: float) -> float:
    return w * FS

BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
MUTED_SLATE = "#475569"
GOLD = "#F5B700"

DARK_HALO = [pe.withStroke(linewidth=lw(3.4), foreground="#0C1526")]


def build_edge_on_field(nx: int = 900, nz: int = 390):
    """Synthesize smooth RGBA schematic layers for an edge-on barred spiral galaxy."""
    x = np.linspace(-20.0, 20.0, nx)
    z = np.linspace(-8.6, 8.6, nz)
    X, Z = np.meshgrid(x, z)

    halo = np.exp(-0.5 * ((X / 17.5) ** 2 + (Z / 6.8) ** 2)) ** 1.15
    # Distinct, visibly thicker blue-slate disk envelope vs brighter denser thin disk
    thick_r = np.exp(-0.5 * (X / 11.8) ** 2) * np.exp(-0.5 * (X / 16.0) ** 4)
    thick_r = np.maximum(thick_r, 0.76 * np.exp(-np.abs(X) / 11.8) * np.exp(-0.5 * (X / 16.0) ** 4))
    thick = thick_r * np.exp(-0.5 * (np.abs(Z) / 1.55) ** 2.6)
    thin = np.exp(-np.abs(X) / 6.6) * np.exp(-np.abs(Z) / 0.24) * np.exp(-0.5 * (X / 15.8) ** 4)

    bulge_box = np.exp(-0.5 * ((X / 3.2) ** 2 + (Z / 1.45) ** 2))
    bulge_core = np.exp(-0.5 * ((X / 1.65) ** 2 + (Z / 0.85) ** 2))
    peanut = 0.22 * np.exp(-0.5 * (((np.abs(X) - 1.7) / 1.25) ** 2 + ((np.abs(Z) - 0.55) / 0.65) ** 2))
    bulge = np.clip(bulge_box + 0.9 * bulge_core + peanut, 0.0, 1.8)

    rng = np.random.default_rng(7)
    noise_1d = np.convolve(rng.normal(0.0, 1.0, nx), np.hanning(31) / np.hanning(31).sum(), mode="same")
    noise_1d = (noise_1d - noise_1d.min()) / (noise_1d.max() - noise_1d.min())
    dust_profile = (0.45 + 0.55 * noise_1d)[None, :]
    z_wobble = 0.06 * np.sin(0.55 * X) + 0.04 * np.cos(1.1 * X)
    dust = np.clip(
        dust_profile * np.exp(-0.5 * ((Z - z_wobble) / 0.145) ** 2) * np.exp(-0.5 * (X / 13.8) ** 2),
        0.0,
        0.92,
    )

    rgb = np.zeros((nz, nx, 3), dtype=float)
    rgb[..., 0] = 0.036
    rgb[..., 1] = 0.062
    rgb[..., 2] = 0.120

    rgb[..., 0] += 0.12 * halo + 0.20 * thick + 0.98 * thin + 0.92 * bulge
    rgb[..., 1] += 0.18 * halo + 0.44 * thick + 1.00 * thin + 0.72 * bulge
    rgb[..., 2] += 0.32 * halo + 0.78 * thick + 1.06 * thin + 0.36 * bulge

    att = 1.0 - 0.80 * dust
    rgb[..., 0] = rgb[..., 0] * att + 0.10 * dust
    rgb[..., 1] = rgb[..., 1] * att + 0.055 * dust
    rgb[..., 2] = rgb[..., 2] * att + 0.035 * dust

    rgb = np.clip(rgb / (1.0 + 0.25 * rgb), 0.0, 1.0)
    return x, z, rgb


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)

    # Large, crisp Medium-readable title (no subtitle)
    fig.text(0.5, 0.930, "Structure of the Milky Way", fontsize=fs(23.0), fontweight="bold", color=NAVY, ha="center", va="center")

    # Outer rounded card (minimal wasted padding)
    card = patches.FancyBboxPatch(
        (0.018, 0.028), 0.964, 0.838,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        transform=fig.transFigure,
        facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=lw(1.3), zorder=0,
    )
    fig.add_artist(card)

    ax = fig.add_axes([0.030, 0.048, 0.940, 0.798])
    x, z, rgb = build_edge_on_field()
    ax.imshow(rgb, extent=[x[0], x[-1], z[0], z[-1]], origin="lower", aspect="auto", zorder=1)

    # Halo stars distributed smoothly across the field, fading gently toward the edges
    rng = np.random.default_rng(42)
    hx = rng.normal(0.0, 10.5, 290)
    hz = rng.normal(0.0, 3.8, 290)
    mask_h = (np.abs(hx) < 19.6) & (np.abs(hz) < 8.3)
    ax.scatter(hx[mask_h], hz[mask_h], s=rng.uniform(1.0, 3.6, mask_h.sum()), color="#E2E8F0", alpha=0.58, edgecolors="none", zorder=2)

    gc_pts = [(-9.5, 4.1), (4.6, 4.9), (-4.2, -4.6), (11.2, -3.5), (1.8, -5.2), (-12.8, 2.3)]
    for gx, gz in gc_pts:
        ax.scatter([gx], [gz], s=32, color="#FDE68A", alpha=0.30, edgecolors="none", zorder=3)
        ax.scatter([gx], [gz], s=8, color="#FEF3C7", alpha=0.95, edgecolors="none", zorder=4)

    # Galactic center marker
    ax.scatter([0.0], [0.0], marker="+", s=115, linewidths=2.2, color="#7C2D12", zorder=8)

    # Sun at R = 8.2 kpc
    sun_x, sun_z = 8.2, 0.06
    ax.scatter([sun_x], [sun_z], s=195, facecolor=GOLD, edgecolor=NAVY, linewidth=lw(1.4), zorder=10)
    ax.scatter([sun_x], [sun_z], s=360, facecolor=GOLD, alpha=0.24, edgecolors="none", zorder=9)

    # R_sun distance bar
    ax.annotate("", xy=(0.0, -2.65), xytext=(sun_x, -2.65), arrowprops=dict(arrowstyle="<->", color="#FDE68A", lw=lw(2.0)))
    ax.plot([0.0, 0.0], [-0.35, -3.00], color="#FDE68A", lw=lw(1.0), ls=":", alpha=0.85)
    ax.plot([sun_x, sun_x], [-0.35, -3.00], color="#FDE68A", lw=lw(1.0), ls=":", alpha=0.85)
    ax.text(sun_x / 2.0, -3.28, "≈ 8.2 kpc (26,700 ly)", fontsize=fs(13.8), fontweight="bold", color="#FEF3C7", ha="center", va="top", path_effects=DARK_HALO, zorder=11)

    # Component labels (large & unmistakable on Medium mobile & desktop)
    callouts = [
        ("Stellar halo", (-11.6, 5.5), (-7.8, 4.75), "#F1F5F9", "right", 14.6),
        ("Galactic bulge", (0.0, 5.8), (0.0, 1.55), "#FCD34D", "center", 15.0),
        ("Thick disk", (12.4, 3.6), (9.8, 0.98), "#7DD3FC", "left", 14.6),
        ("Thin disk", (-12.5, 2.2), (-9.9, 0.24), "#FFFFFF", "right", 14.6),
        ("Interstellar\ndust lane", (-13.6, -3.2), (-9.2, -0.05), "#F59E0B", "center", 14.2),
        ("Sun", (11.5, -2.0), (sun_x + 0.45, sun_z - 0.14), "#F59E0B", "left", 15.8),
    ]
    for label, (tx, tz), (px, pz), col, ha, fpt in callouts:
        ax.annotate(
            label,
            xy=(px, pz),
            xytext=(tx, tz),
            fontsize=fs(fpt),
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
            path_effects=DARK_HALO,
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw(1.6), shrinkA=2, shrinkB=5, alpha=0.95),
            zorder=11,
        )

    ax.text(-0.55, -0.82, "Galactic\ncenter", fontsize=fs(12.2), fontweight="bold", color="#FFF7ED", ha="right", va="top", path_effects=DARK_HALO, zorder=11)

    # Horizontal 10 kpc scale bar
    sb_x0, sb_x1, sb_z = -18.2, -8.2, -7.05
    ax.plot([sb_x0, sb_x1], [sb_z, sb_z], color="#F1F5F9", lw=lw(2.6), solid_capstyle="butt", zorder=11)
    ax.plot([sb_x0, sb_x0], [sb_z - 0.32, sb_z + 0.32], color="#F1F5F9", lw=lw(2.0), zorder=11)
    ax.plot([sb_x1, sb_x1], [sb_z - 0.32, sb_z + 0.32], color="#F1F5F9", lw=lw(2.0), zorder=11)
    ax.text((sb_x0 + sb_x1) / 2.0, sb_z + 0.56, "10 kpc (≈ 32,600 ly)", fontsize=fs(13.2), fontweight="bold", color="#F1F5F9", ha="center", va="bottom", path_effects=DARK_HALO, zorder=11)

    # Globular cluster label
    ax.annotate("Globular cluster\n(in halo)", xy=(11.2, -3.5), xytext=(14.3, -6.0), fontsize=fs(12.2), fontweight="bold", color="#FEF3C7", ha="center", va="center",
                path_effects=DARK_HALO, arrowprops=dict(arrowstyle="-", color="#FEF3C7", lw=lw(1.1), alpha=0.80), zorder=11)

    ax.set_xlim(-20.0, 20.0)
    ax.set_ylim(-8.6, 8.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(lw(1.1))

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
