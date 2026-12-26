#!/usr/bin/env python3
"""Generate 2x2 article-styled PNG showing refined cruising-start minima (N = 280 & N = 360).

Reads:
  - outputs/phase3/dynamic_mass_sensitivity/mass_minima_refinement.csv      (N = 280)
  - outputs/phase3/dynamic_mass_sensitivity/mass_minima_refinement_n360.csv (N = 360)

Saves:
  - images/rhone_pyrimont_mass_minima_refinement.png (2400 px wide @ 300 dpi, PNG only)
"""

from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np
import pandas as pd

from generate_figure_p4_predicted_travel_times import (
    BG_WHITE,
    CARD_BORDER,
    CARD_HALO,
    GRID_COLOR,
    LOG_W,
    MUTED_SLATE,
    NAVY,
    SLATE,
    audit_texts,
    draw_panel_card,
    fs,
    lw,
    style_axes,
)

DATA_DIR = BASE_DIR / "outputs" / "phase3" / "dynamic_mass_sensitivity"
CSV_280 = DATA_DIR / "mass_minima_refinement.csv"
CSV_360 = DATA_DIR / "mass_minima_refinement_n360.csv"
OUT_PNG = BASE_DIR / "images" / "rhone_pyrimont_mass_minima_refinement.png"

FIG_W = 8.0
FS = FIG_W / LOG_W  # 0.80 -> 2400 px wide @ 300 dpi
LOG_H = 8.75
FIG_H = LOG_H * FS  # 7.00 in -> 2400 x 2100 px @ 300 dpi

PANELS = [
    {"d": 0.0, "letter": "A", "title": "d = 0 m", "color": "#9060B4", "tint": "#F5F0FA", "border": "#D2BBE6", "xticks": [80, 90, 100, 110, 120, 140]},
    {"d": 2.0, "letter": "B", "title": "d = 2 m", "color": "#EA580C", "tint": "#FFF7ED", "border": "#F5C6A5", "xticks": [200, 300, 400, 500, 650, 800]},
    {"d": 4.0, "letter": "C", "title": "d = 4 m", "color": "#0D9488", "tint": "#EDF7F6", "border": "#A3D9D3", "xticks": [200, 350, 500, 650, 800]},
    {"d": 8.0, "letter": "D", "title": "d = 8 m", "color": "#475569", "tint": "#F1F5F9", "border": "#CBD5E1", "xticks": [400, 800, 1200, 1600]},
]


def main() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    df_280 = pd.read_csv(CSV_280)
    df_360 = pd.read_csv(CSV_360)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")
    checked = []

    t_main = ax_bg.text(
        5.0, 8.42, "Refined Cruising-Start Optimal Masses",
        fontsize=fs(18.0), fontweight="bold", color=NAVY, ha="center", va="center",
    )
    t_sub = ax_bg.text(
        5.0, 8.07,
        r"PY13, Q = 432.8 m³/s, V = 1.5 m/s, $k_d$ = 10 kg/m — common N = 280 mesh with N = 360 check",
        fontsize=fs(11.8), style="italic", color=MUTED_SLATE, ha="center", va="center",
    )
    checked.extend([("Main_title", t_main, 0.1, 9.9, 8.15, 8.70), ("Main_sub", t_sub, 0.1, 9.9, 7.82, 8.32)])

    mx, gx, gy = 0.16, 0.18, 0.18
    cw = (LOG_W - 2 * mx - gx) / 2.0
    leg_y, leg_h = 0.16, 0.50
    grid_y0 = leg_y + leg_h + 0.16  # 0.82
    ch = (7.80 - grid_y0 - gy) / 2.0  # 3.40
    hbar_h, badge_r = 0.64, 0.128

    positions = [
        (mx, grid_y0 + ch + gy),
        (mx + cw + gx, grid_y0 + ch + gy),
        (mx, grid_y0),
        (mx + cw + gx, grid_y0),
    ]

    for spec, (cx, cy) in zip(PANELS, positions):
        d = spec["d"]
        s2 = df_280[np.isclose(df_280["clearance_m"], d)].sort_values("effective_mass_kg").reset_index(drop=True)
        s3 = df_360[np.isclose(df_360["clearance_m"], d)].sort_values("effective_mass_kg").reset_index(drop=True)
        idx_min = int(s2["dynamic_time_s"].idxmin())
        m_min = float(s2.loc[idx_min, "effective_mass_kg"])
        t_min = float(s2.loc[idx_min, "dynamic_time_s"])
        rel_min = float(s2.loc[idx_min, "relative_delta_pct"])

        sub_txt = f"Min: {m_min:.0f} kg ({t_min:.3f} s, {rel_min:+.2f}%)".replace("-", "−")
        tt, ts = draw_panel_card(
            ax_bg, cx, cy, cw, ch, hbar_h, badge_r,
            spec["letter"], spec["title"], sub_txt,
            spec["color"], spec["tint"], spec["border"],
        )
        tt.set_fontsize(fs(13.2))
        ts.set_fontsize(fs(10.8))
        checked.append((f"{spec['letter']}_sub", ts, cx, cx + cw, cy + ch - hbar_h, cy + ch))

        ax_x = cx + 0.94
        ax_y = cy + 0.56
        ax_w = cw - 1.12
        ax_h = ch - hbar_h - 0.78
        ax = fig.add_axes([ax_x / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
        style_axes(ax)
        ax.grid(True, linestyle=":", color=GRID_COLOR, linewidth=lw(0.95), zorder=0)

        m2 = s2["effective_mass_kg"].to_numpy(dtype=float)
        t2 = s2["dynamic_time_s"].to_numpy(dtype=float)
        ax.plot(
            m2, t2, color=spec["color"], linewidth=lw(2.2),
            marker="o", markersize=5.0 * FS, markerfacecolor=spec["color"],
            markeredgecolor=BG_WHITE, markeredgewidth=lw(0.75), zorder=3.5,
        )
        if not s3.empty:
            ax.scatter(
                s3["effective_mass_kg"], s3["dynamic_time_s"],
                s=88.0 * (FS ** 1.4), facecolor="none", edgecolor=NAVY,
                linewidth=lw(1.3), zorder=4.5,
            )

        # Highlight minimum point
        ax.scatter([m_min], [t_min], s=66.0 * (FS ** 1.4), facecolor="#DC2626", edgecolor=BG_WHITE, linewidth=lw(1.0), zorder=5.0)
        span_y = max(float(t2.max() - t2.min()), 1e-4)
        span_x = float(m2.max() - m2.min())
        ax.set_xlim(m2.min() - 0.06 * span_x, m2.max() + 0.06 * span_x)
        ax.set_ylim(t2.min() - 0.16 * span_y, t2.max() + 0.18 * span_y)
        ax.axvline(m_min, color="#DC2626", linestyle=":", linewidth=lw(1.05), alpha=0.65, zorder=1.8)

        ax.text(
            m_min, t_min + 0.17 * span_y,
            f"{m_min:.0f} kg",
            fontsize=fs(10.0), fontweight="bold", color="#B91C1C",
            ha="center", va="bottom", path_effects=CARD_HALO, zorder=5.5,
        )

        ax.set_xticks(spec["xticks"])
        ax.set_xticklabels([f"{x:,}" if x >= 1000 else str(x) for x in spec["xticks"]])
        ax.tick_params(axis="both", labelsize=fs(10.4), colors=SLATE, pad=3.2 * FS)
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f" if d == 0.0 else "%.1f"))

        xl = ax.set_xlabel(r"Effective boat mass $m_{\mathrm{eff}}$ (kg)", fontsize=fs(10.8), fontweight="bold", color=NAVY, labelpad=3.2 * FS)
        yl = ax.set_ylabel("Travel time (s)", fontsize=fs(10.8), fontweight="bold", color=NAVY, labelpad=3.5 * FS)
        checked.extend([
            (f"{spec['letter']}_xl", xl, cx, cx + cw, cy, ax_y),
            (f"{spec['letter']}_yl", yl, cx, ax_x, cy, ax_y + ax_h + 0.1),
        ])

    # Shared bottom legend card
    ax_bg.add_patch(patches.FancyBboxPatch(
        (mx, leg_y), LOG_W - 2 * mx, leg_h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(1.05), zorder=2,
    ))
    row_y = leg_y + 0.5 * leg_h
    ax_bg.plot([1.20, 1.66], [row_y, row_y], color=SLATE, lw=lw(2.2), zorder=4)
    ax_bg.scatter([1.43], [row_y], s=32.0 * (FS ** 1.4), color=SLATE, edgecolor=BG_WHITE, lw=lw(0.75), zorder=4.5)
    ax_bg.text(1.78, row_y, "N = 280 bracket sweep", fontsize=fs(11.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4.5)

    ax_bg.scatter([4.50], [row_y], s=76.0 * (FS ** 1.4), facecolor="none", edgecolor=NAVY, lw=lw(1.3), zorder=4.5)
    ax_bg.text(4.70, row_y, "N = 360 check", fontsize=fs(11.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4.5)

    ax_bg.scatter([6.72], [row_y], s=58.0 * (FS ** 1.4), color="#DC2626", edgecolor=BG_WHITE, lw=lw(0.95), zorder=4.5)
    ax_bg.text(6.92, row_y, "Confirmed minimum", fontsize=fs(11.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4.5)

    audit_texts(fig, ax_bg, checked, "MASS_MINIMA_REF")
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG} ({round(FIG_W * 300)}x{round(FIG_H * 300)} px @ 300 dpi)")


if __name__ == "__main__":
    main()

