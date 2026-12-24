#!/usr/bin/env python3
"""Generate article-styled PNG table: Kinematic Upstream-Compensation Decomposition (d = 0 vs 4 m).

Reads directly from outputs/phase3/dynamic_bank_clearance/kinematic_travel_time_decomposition.csv
(cross-checked against outputs/phase3/accessibility/bank_clearance_sweep.csv) and renders:
  - images/rhone_pyrimont_upstream_compensation_table.png (2400 px wide @ 300 dpi)

Matches the exact visual style, palette, and typography of table_1.png and
rhone_pyrimont_bank_clearance_dynamics_table.png.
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
    MUTED_SLATE,
    NAVY,
    SLATE,
)

DECOMP_CSV = BASE_DIR / "outputs" / "phase3" / "dynamic_bank_clearance" / "kinematic_travel_time_decomposition.csv"
SWEEP_CSV = BASE_DIR / "outputs" / "phase3" / "accessibility" / "bank_clearance_sweep.csv"
OUTPUT_PNG = BASE_DIR / "images" / "rhone_pyrimont_upstream_compensation_table.png"

ACCENT_PURPLE = "#9060B4"
ACCENT_TEAL = "#22978B"
ACCENT_AMBER = "#B45309"


def load_and_verify() -> tuple[pd.Series, pd.Series]:
    if not DECOMP_CSV.is_file():
        raise FileNotFoundError(f"Missing {DECOMP_CSV}")
    df = pd.read_csv(DECOMP_CSV)
    r0 = df.loc[np.isclose(df["clearance_m"], 0.0)].iloc[0]
    r4 = df.loc[np.isclose(df["clearance_m"], 4.0)].iloc[0]

    # Cross-check against archived Phase 3 accessibility sweep CSV
    if SWEEP_CSV.is_file():
        sw = pd.read_csv(SWEEP_CSV)
        sw = sw[(sw["section_id"] == "PY13") & (sw["hydraulic_stage"] == "S2Bis")]
        for d_val, row in [(0.0, r0), (4.0, r4)]:
            srow = sw.loc[np.isclose(sw["clearance_m"], d_val)].iloc[0]
            assert abs(float(srow["optimal_time_s"]) - float(row["total_travel_time_s"])) < 1e-6
            assert abs(float(srow["upstream_compensation_time_s"]) - float(row["upstream_travel_time_s"])) < 1e-6
            assert abs(float(srow["upstream_compensation_distance_m"]) - float(row["upstream_distance_m"])) < 1e-6
    return r0, r4


def _fmt_signed(val: float, decimals: int, unit: str) -> str:
    txt = f"{val:+.{decimals}f} {unit}".replace("-", "−")
    return txt


def create_table_png(r0: pd.Series, r4: pd.Series, png_path: Path = OUTPUT_PNG, dpi: int = 300) -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    dt_up = float(r4["upstream_travel_time_s"] - r0["upstream_travel_time_s"])
    dt_cross = float(r4["curved_crossing_time_s"] - r0["curved_crossing_time_s"])
    dt_tot = float(r4["total_travel_time_s"] - r0["total_travel_time_s"])
    pct_up = 100.0 * dt_up / dt_tot
    pct_cross = 100.0 * dt_cross / dt_tot

    rows = [
        (
            "Navigable width",
            f"{r0['navigable_width_m']:.2f} m",
            f"{r4['navigable_width_m']:.2f} m",
            _fmt_signed(float(r4["navigable_width_m"] - r0["navigable_width_m"]), 2, "m"),
            None,
        ),
        (
            "Current speed along bank (y = d)",
            f"{r0['local_current_speed_m_s']:.3f} m/s",
            f"{r4['local_current_speed_m_s']:.3f} m/s",
            _fmt_signed(float(r4["local_current_speed_m_s"] - r0["local_current_speed_m_s"]), 3, "m/s"),
            None,
        ),
        (
            "Upstream speed relative to bank",
            f"{r0['upstream_ground_speed_m_s']:.3f} m/s",
            f"{r4['upstream_ground_speed_m_s']:.3f} m/s",
            _fmt_signed(float(r4["upstream_ground_speed_m_s"] - r0["upstream_ground_speed_m_s"]), 3, "m/s"),
            None,
        ),
        (
            "Upstream compensation distance",
            f"{r0['upstream_distance_m']:.1f} m",
            f"{r4['upstream_distance_m']:.1f} m",
            _fmt_signed(float(r4["upstream_distance_m"] - r0["upstream_distance_m"]), 1, "m"),
            None,
        ),
        (
            "Upstream compensation time",
            f"{r0['upstream_travel_time_s']:.1f} s",
            f"{r4['upstream_travel_time_s']:.1f} s",
            f"{_fmt_signed(dt_up, 1, 's')} ({pct_up:.1f}%)",
            "amber",
        ),
        (
            "Curved crossing time",
            f"{r0['curved_crossing_time_s']:.1f} s",
            f"{r4['curved_crossing_time_s']:.1f} s",
            f"{_fmt_signed(dt_cross, 1, 's')} ({pct_cross:.1f}%)",
            None,
        ),
        (
            "Total travel time",
            f"{r0['total_travel_time_s']:.1f} s",
            f"{r4['total_travel_time_s']:.1f} s",
            _fmt_signed(dt_tot, 1, "s"),
            "total",
        ),
    ]

    tbl_w = 8.0
    tbl_h = 3.55
    fig = plt.figure(figsize=(tbl_w, tbl_h), dpi=dpi, facecolor=BG_WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    top_y = 10.0 * tbl_h / tbl_w
    ax.set_ylim(0.0, top_y)
    ax.axis("off")

    left_x, right_x = 0.22, 9.78
    tw = right_x - left_x

    ax.text(
        left_x, top_y - 0.34,
        "Kinematic Travel-Time Decomposition: Effect of 4 m Bank Clearance",
        fontsize=11.4, fontweight="bold", color=NAVY, ha="left", va="center",
    )
    ax.text(
        left_x, top_y - 0.68,
        "PY13, S2Bis (Q = 432.8 m³/s, E3_smooth_hermite), V = 1.5 m/s. Percentages show share of the +76.3 s increase.",
        fontsize=8.2, style="italic", color=MUTED_SLATE, ha="left", va="center",
    )

    y_hdr_top = top_y - 0.94
    hdr_h = 0.48
    row_h = 0.365
    y_hdr_bot = y_hdr_top - hdr_h

    col_fracs = [0.0, 0.415, 0.585, 0.755, 1.0]
    col_xs = [left_x + f * tw for f in col_fracs]
    headers = [
        ("Quantity", "left", NAVY),
        ("d = 0 m", "right", ACCENT_PURPLE),
        ("d = 4 m", "right", ACCENT_TEAL),
        ("Change (0 → 4 m)", "right", NAVY),
    ]

    ax.add_patch(
        patches.Rectangle((left_x, y_hdr_bot), tw, hdr_h, facecolor="#F1F5F9", edgecolor="none", zorder=1)
    )
    ax.plot([left_x, right_x], [y_hdr_top, y_hdr_top], color=NAVY, lw=1.1, zorder=3)
    ax.plot([left_x, right_x], [y_hdr_bot, y_hdr_bot], color=CARD_BORDER, lw=1.0, zorder=3)

    pad = 0.16
    for i, (lbl, align, hcol) in enumerate(headers):
        hx = col_xs[i] + pad if align == "left" else col_xs[i + 1] - pad
        ax.text(hx, y_hdr_bot + 0.5 * hdr_h, lbl, fontsize=8.8, fontweight="bold", color=hcol, ha=align, va="center", zorder=4)

    for r, (q_lbl, v0, v4, dv, tag) in enumerate(rows):
        y_top = y_hdr_bot - r * row_h
        y_bot = y_top - row_h
        y_mid = 0.5 * (y_top + y_bot)

        if tag == "amber":
            ax.add_patch(patches.Rectangle((left_x, y_bot), tw, row_h, facecolor="#FFF7ED", edgecolor="none", zorder=1))
        elif tag == "total":
            ax.add_patch(patches.Rectangle((left_x, y_bot), tw, row_h, facecolor="#EDF7F6", edgecolor="none", zorder=1))
        elif r % 2 == 1:
            ax.add_patch(patches.Rectangle((left_x, y_bot), tw, row_h, facecolor="#FAFBFD", edgecolor="none", zorder=1))

        ax.plot(
            [left_x, right_x], [y_bot, y_bot],
            color=NAVY if r == len(rows) - 1 else (CARD_BORDER if tag == "amber" else GRID_COLOR),
            lw=1.0 if r == len(rows) - 1 else (0.9 if r == len(rows) - 2 else 0.7),
            zorder=3,
        )

        wt = "bold" if tag in ("amber", "total") else "normal"
        ax.text(col_xs[0] + pad, y_mid, q_lbl, fontsize=8.8, fontweight=wt, color=NAVY, ha="left", va="center", zorder=4)
        ax.text(col_xs[1 + 1] - pad, y_mid, v0, fontsize=8.8, fontweight=wt, color=NAVY if wt == "bold" else SLATE, ha="right", va="center", zorder=4)
        ax.text(col_xs[2 + 1] - pad, y_mid, v4, fontsize=8.8, fontweight=wt, color=NAVY if wt == "bold" else SLATE, ha="right", va="center", zorder=4)
        dv_col = ACCENT_AMBER if tag == "amber" else (NAVY if tag == "total" else SLATE)
        ax.text(col_xs[3 + 1] - pad, y_mid, dv, fontsize=8.8, fontweight=wt, color=dv_col, ha="right", va="center", zorder=4)

    y_tab_bot = y_hdr_bot - len(rows) * row_h
    for cx in col_xs[1:-1]:
        ax.plot([cx, cx], [y_tab_bot, y_hdr_top], color="#E5E9F0", lw=0.6, zorder=2)

    ax.text(
        left_x, y_tab_bot - 0.25,
        f"Despite a 10.4 m shorter upstream segment, the stronger near-bank current drives {pct_up:.1f}% of the +76.3 s increase.",
        fontsize=7.8, style="italic", color=MUTED_SLATE, ha="left", va="center",
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(tbl_w * dpi)}x{round(tbl_h * dpi)} px @ {dpi} dpi)")


def main() -> None:
    r0, r4 = load_and_verify()
    create_table_png(r0, r4)


if __name__ == "__main__":
    main()
