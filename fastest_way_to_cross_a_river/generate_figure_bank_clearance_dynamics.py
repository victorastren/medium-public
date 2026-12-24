#!/usr/bin/env python3
"""Generate Figure & Table: Combined Influence of Bank Clearance and Boat Inertia (PY13, S2Bis).

Produces two PNGs styled strictly to match the article's palette, typography, rounded
cards, and table design (2400 px wide @ 300 dpi):
  1. images/rhone_pyrimont_bank_clearance_dynamics.png
     - Panel A (purple accent): Minimum travel times T(d) for kinematic, dynamic
       cold start, and dynamic cruising start across d in [0, 8] m.
     - Panel B (teal accent): Relative travel-time differences (%) from the
       kinematic model for cold start and cruising start.
     - Shared bottom legend card matching Figure P4 / bank-clearance routes.
  2. images/rhone_pyrimont_bank_clearance_dynamics_table.png
     - Article-styled comparison table reproducing all nine bank clearances,
       navigable width, kinematic time, dynamic cold-start time (% delta), and
       dynamic cruising-start time (% delta), highlighting the d = 4 m reference row.

Reads directly from:
  - outputs/phase3/dynamic_bank_clearance/bank_clearance_dynamic_comparison.csv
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

COMP_CSV = BASE_DIR / "outputs" / "phase3" / "dynamic_bank_clearance" / "bank_clearance_dynamic_comparison.csv"
IMAGES_DIR = BASE_DIR / "images"
OUTPUT_FIG_PNG = IMAGES_DIR / "rhone_pyrimont_bank_clearance_dynamics.png"
OUTPUT_TABLE_PNG = IMAGES_DIR / "rhone_pyrimont_bank_clearance_dynamics_table.png"

# Exact article canvas parity (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80 -> 2400 px @ 300 dpi)
FIG_W = 8.0
FS = FIG_W / LOG_W  # 0.80
LOG_H = 6.90
FIG_H = LOG_H * FS  # 5.52 in -> 2400 x 1656 px @ 300 dpi

# Panel accents matching Figures P4.2 / P4.3 & bank_clearance_routes
ACCENT_PURPLE = "#9060B4"
TINT_PURPLE = "#F5F0FA"
BORDER_PURPLE = "#D2BBE6"

ACCENT_TEAL = "#22978B"
TINT_TEAL = "#EDF7F6"
BORDER_TEAL = "#A3D9D3"

# Consistent model palette & marker styles across Panel A, Panel B, and shared legend
MODEL_STYLES = {
    "cold_start": {
        "label": "Dynamic: cold start",
        "color": "#2563EB",
        "ls": "-",
        "lw": 2.35,
        "marker": "o",
        "ms": 5.6,
    },
    "kinematic": {
        "label": "Kinematic",
        "color": "#22978B",
        "ls": (0, (5.5, 2.8)),
        "lw": 2.25,
        "marker": "s",
        "ms": 5.2,
    },
    "cruising_start": {
        "label": "Dynamic: cruising start",
        "color": "#EA580C",
        "ls": (0, (6.0, 2.0, 1.4, 2.0)),
        "lw": 2.35,
        "marker": "^",
        "ms": 6.0,
    },
}


def load_comparison_data() -> pd.DataFrame:
    if not COMP_CSV.is_file():
        raise FileNotFoundError(
            f"Missing {COMP_CSV}. Run experiments/phase3_dynamic_bank_clearance.py first."
        )
    df = pd.read_csv(COMP_CSV)
    assert len(df) == 18, f"Expected 18 rows in comparison CSV, got {len(df)}"
    assert bool(df["optimizer_success"].all()), "All 18 dynamic runs must converge"
    assert bool(df["continuous_trajectory_feasible"].all()), "All 18 dynamic runs must pass ODE validation"
    return df


def _series_by_clearance(df: pd.DataFrame) -> dict[str, np.ndarray]:
    cold = df[df["start_condition"] == "cold_start"].sort_values("clearance_m").reset_index(drop=True)
    cruise = df[df["start_condition"] == "cruising_start"].sort_values("clearance_m").reset_index(drop=True)
    assert np.allclose(cold["clearance_m"], cruise["clearance_m"])
    assert np.allclose(cold["kinematic_time_s"], cruise["kinematic_time_s"])
    return {
        "d": cold["clearance_m"].to_numpy(dtype=float),
        "L_d": cold["navigable_width_m"].to_numpy(dtype=float),
        "t_kin": cold["kinematic_time_s"].to_numpy(dtype=float),
        "t_cold": cold["dynamic_time_s"].to_numpy(dtype=float),
        "t_cruise": cruise["dynamic_time_s"].to_numpy(dtype=float),
        "pct_cold": cold["relative_delta_pct"].to_numpy(dtype=float),
        "pct_cruise": cruise["relative_delta_pct"].to_numpy(dtype=float),
    }


def create_figure(df: pd.DataFrame, png_path: Path = OUTPUT_FIG_PNG, dpi: int = 300) -> None:
    """Render the two-panel bank-clearance & boat-inertia comparison figure."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    s = _series_by_clearance(df)
    d = s["d"]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # Global figure title & reference-condition subtitle
    t_main = ax_bg.text(
        5.0,
        6.56,
        "Bank Clearance and Boat Inertia",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    t_sub = ax_bg.text(
        5.0,
        6.20,
        r"PY13, Q = 432.8 m³/s, $m_{\mathrm{eff}}$ = 100 kg, V = 1.5 m/s",
        fontsize=fs(13.2),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    checked_texts.append(("Main_title", t_main, 0.1, LOG_W - 0.1, 6.28, 6.86))
    checked_texts.append(("Main_sub", t_sub, 0.1, LOG_W - 0.1, 5.95, 6.45))

    margin_x = 0.16
    gap_x = 0.18
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.75
    cx_l = margin_x
    cx_r = margin_x + card_w + gap_x

    hbar_h = 0.78
    badge_r = 0.138

    leg_y, leg_h = 0.22, 0.56
    card_y, card_h = 0.94, 4.96  # 0.94 .. 5.90

    ta_t, ta_s = draw_panel_card(
        ax_bg, cx_l, card_y, card_w, card_h, hbar_h, badge_r,
        "A", "Minimum travel times", "Comparison of kinematic and dynamic models",
        ACCENT_PURPLE, TINT_PURPLE, BORDER_PURPLE,
    )
    tb_t, tb_s = draw_panel_card(
        ax_bg, cx_r, card_y, card_w, card_h, hbar_h, badge_r,
        "B", "Influence of boat inertia", "Relative differences from kinematic travel times",
        ACCENT_TEAL, TINT_TEAL, BORDER_TEAL,
    )
    # Uniformly fit both exact requested panel subtitles inside their header cards
    ta_s.set_fontsize(fs(11.8))
    tb_s.set_fontsize(fs(11.8))
    checked_texts.append(("A_title", ta_t, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("A_sub", ta_s, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B_title", tb_t, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B_sub", tb_s, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))

    ax_h = 3.30
    ax_y = card_y + 0.64
    ax_w = 3.68
    ax_xa = cx_l + 0.86
    ax_xb = cx_r + 0.86

    # --- Panel A: Minimum travel times ---
    ax_a = fig.add_axes([ax_xa / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
    style_axes(ax_a)
    ax_a.set_xlim(-0.35, 8.35)
    ax_a.set_ylim(75.0, 305.0)
    ax_a.set_xticks([0, 1, 2, 3, 4, 6, 8])
    ax_a.set_yticks([80, 120, 160, 200, 240, 280])
    ax_a.tick_params(axis="both", labelsize=fs(12.2), colors=SLATE, pad=4.0 * FS)
    ax_a.grid(True, linestyle=":", color=GRID_COLOR, linewidth=lw(1.0), zorder=0)

    for key, y_vals, z in [
        ("kinematic", s["t_kin"], 3.5),
        ("cruising_start", s["t_cruise"], 4.0),
        ("cold_start", s["t_cold"], 4.5),
    ]:
        st = MODEL_STYLES[key]
        ax_a.plot(
            d, y_vals,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=lw(st["lw"]),
            marker=st["marker"],
            markersize=st["ms"] * FS,
            markerfacecolor=st["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=lw(0.85),
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=z,
        )

    xl_a = ax_a.set_xlabel("Minimum bank clearance d (m)", fontsize=fs(12.6), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    yl_a = ax_a.set_ylabel("Minimum travel time (s)", fontsize=fs(12.6), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    checked_texts.append(("A_xlabel", xl_a, cx_l, cx_l + card_w, card_y + 0.02, ax_y))
    checked_texts.append(("A_ylabel", yl_a, cx_l, ax_xa, card_y, ax_y + ax_h + 0.1))

    # --- Panel B: Relative travel-time differences (%) ---
    ax_b = fig.add_axes([ax_xb / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
    style_axes(ax_b)
    ax_b.set_xlim(-0.35, 8.35)
    ax_b.set_ylim(-5.2, 11.0)
    ax_b.set_xticks([0, 1, 2, 3, 4, 6, 8])
    ax_b.set_yticks([-4, -2, 0, 2, 4, 6, 8, 10])
    ax_b.set_yticklabels(["−4", "−2", "0", "+2", "+4", "+6", "+8", "+10"])
    ax_b.tick_params(axis="both", labelsize=fs(12.2), colors=SLATE, pad=4.0 * FS)
    ax_b.grid(True, linestyle=":", color=GRID_COLOR, linewidth=lw(1.0), zorder=0)

    # Zero reference line (kinematic baseline)
    ax_b.axhline(0.0, color=MODEL_STYLES["kinematic"]["color"], linestyle=(0, (5.5, 2.8)), linewidth=lw(1.75), alpha=0.92, zorder=2.5)
    t_zero = ax_b.text(
        7.95, 0.38,
        "Kinematic (0%)",
        fontsize=fs(10.6),
        style="italic",
        color=MODEL_STYLES["kinematic"]["color"],
        ha="right",
        va="bottom",
        zorder=3.0,
    )
    checked_texts.append(("B_zero_lbl", t_zero, ax_xb, ax_xb + ax_w, ax_y, ax_y + ax_h))

    for key, y_vals, z in [
        ("cruising_start", s["pct_cruise"], 4.0),
        ("cold_start", s["pct_cold"], 4.5),
    ]:
        st = MODEL_STYLES[key]
        ax_b.plot(
            d, y_vals,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=lw(st["lw"]),
            marker=st["marker"],
            markersize=st["ms"] * FS,
            markerfacecolor=st["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=lw(0.85),
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=z,
        )

    # Concise endpoint tags at d = 8 m (well clear of lines)
    t_end_cold = ax_b.text(
        7.85, float(s["pct_cold"][-1]) + 0.50,
        f"{s['pct_cold'][-1]:+.1f}%",
        fontsize=fs(11.4),
        fontweight="bold",
        color=MODEL_STYLES["cold_start"]["color"],
        ha="right",
        va="bottom",
        zorder=5.5,
    )
    t_end_cruise = ax_b.text(
        7.85, float(s["pct_cruise"][-1]) - 0.48,
        f"{s['pct_cruise'][-1]:+.1f}%".replace("-", "−"),
        fontsize=fs(11.4),
        fontweight="bold",
        color=MODEL_STYLES["cruising_start"]["color"],
        ha="right",
        va="top",
        zorder=5.5,
    )
    checked_texts.append(("B_end_cold", t_end_cold, ax_xb, ax_xb + ax_w, ax_y, ax_y + ax_h))
    checked_texts.append(("B_end_cruise", t_end_cruise, ax_xb, ax_xb + ax_w, ax_y, ax_y + ax_h))

    xl_b = ax_b.set_xlabel("Minimum bank clearance d (m)", fontsize=fs(12.6), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    yl_b = ax_b.set_ylabel("Relative difference (%)", fontsize=fs(12.6), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    checked_texts.append(("B_xlabel", xl_b, cx_r, cx_r + card_w, card_y + 0.02, ax_y))
    checked_texts.append(("B_ylabel", yl_b, cx_r, ax_xb, card_y, ax_y + ax_h + 0.1))

    # --- Shared bottom legend card ---
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, leg_y),
            LOG_W - 2.0 * margin_x,
            leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=2,
        )
    )

    legend_order = ["cold_start", "kinematic", "cruising_start"]
    col_xs = [margin_x + 0.44, margin_x + 3.82, margin_x + 6.26]
    row_y = leg_y + 0.5 * leg_h
    seg_w = 0.56
    for x0, key in zip(col_xs, legend_order):
        st = MODEL_STYLES[key]
        ax_bg.plot(
            [x0, x0 + seg_w],
            [row_y, row_y],
            color=st["color"],
            linestyle=st["ls"],
            linewidth=lw(st["lw"]),
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=4.0,
        )
        ax_bg.plot(
            [x0 + 0.5 * seg_w],
            [row_y],
            marker=st["marker"],
            markersize=st["ms"] * FS * 1.05,
            markerfacecolor=st["color"],
            markeredgecolor=BG_WHITE,
            markeredgewidth=lw(0.85),
            linestyle="none",
            zorder=4.5,
        )
        t_leg = ax_bg.text(
            x0 + seg_w + 0.12,
            row_y,
            st["label"],
            fontsize=fs(12.2),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4.5,
        )
        checked_texts.append((f"Leg_{key}", t_leg, margin_x, LOG_W - margin_x, leg_y, leg_y + leg_h))

    audit_texts(fig, ax_bg, checked_texts, "BANK_CLEARANCE_DYNAMICS")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H * dpi)} px @ {dpi} dpi)")


def create_table_png(df: pd.DataFrame, png_path: Path = OUTPUT_TABLE_PNG, dpi: int = 300) -> None:
    """Render the article-styled comparison table PNG matching table_1.png typography & palette."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    s = _series_by_clearance(df)
    n_rows = len(s["d"])

    tbl_w = 8.0
    tbl_h = 4.06
    fig = plt.figure(figsize=(tbl_w, tbl_h), dpi=dpi, facecolor=BG_WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0 * tbl_h / tbl_w)
    ax.axis("off")

    top_y = 10.0 * tbl_h / tbl_w
    left_x, right_x = 0.22, 9.78
    tw = right_x - left_x

    # Header title + concise explanatory subtitle
    ax.text(left_x, top_y - 0.34, "Combined Influence of Bank Clearance and Boat Inertia",
            fontsize=12.0, fontweight="bold", color=NAVY, ha="left", va="center")
    ax.text(left_x, top_y - 0.68, r"Percentages in parentheses indicate relative differences from the kinematic model (PY13, Q = 432.8 m³/s, $m_{\mathrm{eff}}$ = 100 kg, V = 1.5 m/s).",
            fontsize=8.2, style="italic", color=MUTED_SLATE, ha="left", va="center")

    # Table grid geometry
    y_hdr_top = top_y - 0.94
    hdr_h = 0.56
    row_h = 0.345
    y_hdr_bot = y_hdr_top - hdr_h

    # Column edges (relative fractions summing to 1.0)
    col_fracs = [0.0, 0.145, 0.310, 0.485, 0.742, 1.0]
    col_xs = [left_x + f * tw for f in col_fracs]
    headers = [
        ("Bank\nclearance", "right", NAVY),
        ("Navigable\nwidth", "right", NAVY),
        ("Kinematic\ntime", "right", MODEL_STYLES["kinematic"]["color"]),
        ("Dynamic:\ncold start", "right", MODEL_STYLES["cold_start"]["color"]),
        ("Dynamic:\ncruising start", "right", MODEL_STYLES["cruising_start"]["color"]),
    ]

    # Header fill matching article table style
    ax.add_patch(
        patches.Rectangle(
            (left_x, y_hdr_bot), tw, hdr_h,
            facecolor="#F1F5F9", edgecolor="none", zorder=1,
        )
    )
    ax.plot([left_x, right_x], [y_hdr_top, y_hdr_top], color=NAVY, lw=1.1, zorder=3)
    ax.plot([left_x, right_x], [y_hdr_bot, y_hdr_bot], color=CARD_BORDER, lw=1.0, zorder=3)

    pad_r = 0.16
    for i, (lbl, align, hcol) in enumerate(headers):
        hx = col_xs[i + 1] - pad_r if align == "right" else col_xs[i] + pad_r
        ax.text(
            hx, y_hdr_bot + 0.5 * hdr_h, lbl,
            fontsize=8.6, fontweight="bold", color=hcol,
            ha=align, va="center", linespacing=1.14, zorder=4,
        )

    def _fmt_d(val: float) -> str:
        if abs(val - round(val)) < 1e-9:
            return f"{int(round(val))} m"
        if abs(val * 2 - round(val * 2)) < 1e-9:
            return f"{val:.1f} m"
        return f"{val:.2f} m"

    def _fmt_pct(val: float) -> str:
        return f"{val:+.1f}%".replace("-", "−")

    for r in range(n_rows):
        d_val = float(s["d"][r])
        is_hl = abs(d_val - 4.0) < 1e-9
        y_top = y_hdr_bot - r * row_h
        y_bot = y_top - row_h
        y_mid = 0.5 * (y_top + y_bot)

        if is_hl:
            ax.add_patch(
                patches.Rectangle(
                    (left_x, y_bot), tw, row_h,
                    facecolor="#EDF7F6", edgecolor="none", zorder=1,
                )
            )
        elif r % 2 == 1:
            ax.add_patch(
                patches.Rectangle(
                    (left_x, y_bot), tw, row_h,
                    facecolor="#FAFBFD", edgecolor="none", zorder=1,
                )
            )

        ax.plot(
            [left_x, right_x], [y_bot, y_bot],
            color=NAVY if r == n_rows - 1 else GRID_COLOR,
            lw=1.0 if r == n_rows - 1 else 0.70,
            zorder=3,
        )

        cells = [
            _fmt_d(d_val),
            f"{s['L_d'][r]:.2f} m",
            f"{s['t_kin'][r]:.1f} s",
            f"{s['t_cold'][r]:.1f} s ({_fmt_pct(s['pct_cold'][r])})",
            f"{s['t_cruise'][r]:.1f} s ({_fmt_pct(s['pct_cruise'][r])})",
        ]
        wt = "bold" if is_hl else "normal"
        for i, txt in enumerate(cells):
            col = NAVY if (is_hl or i == 0) else SLATE
            ax.text(
                col_xs[i + 1] - pad_r, y_mid, txt,
                fontsize=8.6, fontweight=wt, color=col,
                ha="right", va="center", zorder=4,
            )

    # Light vertical separators for column clarity matching table_1.png
    y_tab_bot = y_hdr_bot - n_rows * row_h
    for cx in col_xs[1:-1]:
        ax.plot([cx, cx], [y_tab_bot, y_hdr_top], color="#E5E9F0", lw=0.6, zorder=2)

    ax.text(
        left_x, y_tab_bot - 0.24,
        "Increasing bank clearance from 0 to 4 m increases the kinematic travel time by 76.3 s, of which 90.8% is attributable to upstream compensation.",
        fontsize=7.6, style="italic", color=MUTED_SLATE, ha="left", va="center",
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(tbl_w * dpi)}x{round(tbl_h * dpi)} px @ {dpi} dpi)")


def main() -> None:
    df = load_comparison_data()
    create_figure(df)
    create_table_png(df)


if __name__ == "__main__":
    main()

