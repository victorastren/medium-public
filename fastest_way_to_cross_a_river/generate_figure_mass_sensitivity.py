#!/usr/bin/env python3
"""Generate three two-panel PNG figures for the effective boat-mass sensitivity experiment (PY13, S2Bis).

Produces PNG images (2400 px wide @ 300 dpi) styled strictly to match the article's
palette, rounded card layout, header badges, and typography:

  1. images/rhone_pyrimont_mass_sensitivity_times.png
     - Panel A: Cold start — minimum travel time vs. effective mass (log axis)
     - Panel B: Cruising start — minimum travel time vs. effective mass (log axis)
  2. images/rhone_pyrimont_mass_sensitivity_relative.png
     - Panel A: Cold start — relative difference vs. kinematic model (%)
     - Panel B: Cruising start — relative difference vs. kinematic model (%)
  3. images/rhone_pyrimont_mass_sensitivity_trajectories.png
     - Reference clearance d = 4 m; optimal trajectories for 50, 100, 200, 400 kg
       plus thin dashed kinematic reference trajectory
     - Panel A: Cold start
     - Panel B: Cruising start

Reads directly from outputs/phase3/dynamic_mass_sensitivity/.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
from matplotlib.ticker import NullFormatter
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
from river_crossing.phase3.config import Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository

DATA_DIR = BASE_DIR / "outputs" / "phase3" / "dynamic_mass_sensitivity"
RESULTS_CSV = DATA_DIR / "mass_sensitivity_results.csv"
TRAJ_PARQUET = DATA_DIR / "mass_sensitivity_trajectories.parquet"
SUMMARY_JSON = DATA_DIR / "mass_sensitivity_summary.json"
IMAGES_DIR = BASE_DIR / "images"

OUT_TIMES = IMAGES_DIR / "rhone_pyrimont_mass_sensitivity_times.png"
OUT_REL = IMAGES_DIR / "rhone_pyrimont_mass_sensitivity_relative.png"
OUT_TRAJ = IMAGES_DIR / "rhone_pyrimont_mass_sensitivity_trajectories.png"

FIG_W = 8.0
FS = FIG_W / LOG_W  # 0.80 -> 2400 px wide @ 300 dpi

ACCENT_PURPLE = "#9060B4"
TINT_PURPLE = "#F5F0FA"
BORDER_PURPLE = "#D2BBE6"

ACCENT_TEAL = "#22978B"
TINT_TEAL = "#EDF7F6"
BORDER_TEAL = "#A3D9D3"

# Exact requested clearance palette
CLEARANCE_SPECS = [
    {"d": 0.0, "label": "d = 0 m", "color": "#9060B4", "ls": "-", "marker": "o", "ms": 5.3},
    {"d": 2.0, "label": "d = 2 m", "color": "#EA580C", "ls": (0, (5.5, 2.5)), "marker": "s", "ms": 4.9},
    {"d": 4.0, "label": "d = 4 m", "color": "#0D9488", "ls": (0, (6.0, 2.0, 1.4, 2.0)), "marker": "^", "ms": 5.6},
    {"d": 8.0, "label": "d = 8 m", "color": "#475569", "ls": (0, (2.0, 2.0)), "marker": "D", "ms": 4.6},
]

# Trajectory mass palette at d = 4 m
MASS_SPECS = [
    {"m": 50.0, "label": "50 kg", "color": "#9060B4", "ls": (0, (2.0, 2.0)), "lw": 2.05},
    {"m": 100.0, "label": "100 kg (ref.)", "color": "#0D9488", "ls": "-", "lw": 2.45},
    {"m": 200.0, "label": "200 kg", "color": "#2563EB", "ls": (0, (6.0, 2.5)), "lw": 2.15},
    {"m": 400.0, "label": "400 kg", "color": "#EA580C", "ls": (0, (6.0, 2.0, 1.4, 2.0)), "lw": 2.25},
]

LAND_COLOR = "#EAE7DC"
INACCESSIBLE_COLOR = "#D8D3C4"
WATER_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "rhone_light_med_blue",
    ["#F2F8FD", "#D8EBF9", "#AED4EF", "#7AB4DF", "#4A90C7"],
)

MASS_TICKS = [25, 50, 100, 200, 400, 800]


def _save_png(fig: plt.Figure, png_path: Path, dpi: int = 300) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    w_px = round(fig.get_figwidth() * dpi)
    h_px = round(fig.get_figheight() * dpi)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({w_px}x{h_px} px @ {dpi} dpi)")


def _setup_rc() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )


def _format_mass_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xlim(21.5, 930.0)
    ax.set_xticks(MASS_TICKS)
    ax.set_xticklabels([str(t) for t in MASS_TICKS])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.tick_params(axis="both", which="major", labelsize=fs(11.8), colors=SLATE, pad=3.8 * FS)


def build_times_figure(df: pd.DataFrame) -> None:
    """Figure 1: Absolute minimum travel times vs. effective boat mass."""
    _setup_rc()
    log_h = 7.06
    fig_h = log_h * FS
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=300, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, log_h)
    ax_bg.axis("off")
    checked = []

    t_main = ax_bg.text(5.0, 6.72, "Influence of Effective Boat Mass", fontsize=fs(18.0), fontweight="bold", color=NAVY, ha="center", va="center")
    t_sub = ax_bg.text(5.0, 6.36, r"PY13, Q = 432.8 m³/s, $k_d$ = 10 kg/m, V = 1.5 m/s ($F_p$ = 22.5 N)", fontsize=fs(12.6), style="italic", color=MUTED_SLATE, ha="center", va="center")
    checked.extend([("Main_title", t_main, 0.1, 9.9, 6.45, 7.02), ("Main_sub", t_sub, 0.1, 9.9, 6.10, 6.60)])

    mx, gx = 0.16, 0.18
    cw = (LOG_W - 2 * mx - gx) / 2.0
    cx_l, cx_r = mx, mx + cw + gx
    hbar_h, badge_r = 0.78, 0.138
    leg_y, leg_h = 0.36, 0.54
    card_y, card_h = 1.06, 5.02

    ta_t, ta_s = draw_panel_card(ax_bg, cx_l, card_y, cw, card_h, hbar_h, badge_r, "A", "Cold start", "Initial water-relative speed = 0", ACCENT_PURPLE, TINT_PURPLE, BORDER_PURPLE)
    tb_t, tb_s = draw_panel_card(ax_bg, cx_r, card_y, cw, card_h, hbar_h, badge_r, "B", "Cruising start", "Initial water-relative speed = 1.5 m/s", ACCENT_TEAL, TINT_TEAL, BORDER_TEAL)
    ta_s.set_fontsize(fs(11.8))
    tb_s.set_fontsize(fs(11.8))
    checked.extend([
        ("A_t", ta_t, cx_l, cx_l + cw, card_y + card_h - hbar_h, card_y + card_h),
        ("A_s", ta_s, cx_l, cx_l + cw, card_y + card_h - hbar_h, card_y + card_h),
        ("B_t", tb_t, cx_r, cx_r + cw, card_y + card_h - hbar_h, card_y + card_h),
        ("B_s", tb_s, cx_r, cx_r + cw, card_y + card_h - hbar_h, card_y + card_h),
    ])

    y_min = max(70.0, float(np.floor(df["dynamic_time_s"].min() / 20.0) * 20.0 - 15.0))
    y_max = float(np.ceil(df["dynamic_time_s"].max() / 25.0) * 25.0 + 25.0)

    ax_h, ax_w, ax_y = 3.36, 3.68, card_y + 0.64
    for ax_x, cx, sc, tag in [(cx_l + 0.86, cx_l, "cold_start", "A"), (cx_r + 0.86, cx_r, "cruising_start", "B")]:
        ax = fig.add_axes([ax_x / LOG_W, ax_y / log_h, ax_w / LOG_W, ax_h / log_h], zorder=3)
        style_axes(ax)
        _format_mass_axis(ax)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, linestyle=":", color=GRID_COLOR, linewidth=lw(1.0), zorder=0)

        ax.axvline(100.0, color="#64748B", linestyle="--", linewidth=lw(1.2), alpha=0.85, zorder=2.0)
        t_ref = ax.text(106.0, y_max - 0.04 * (y_max - y_min), "100 kg", fontsize=fs(10.0), fontweight="bold", color="#475569", ha="left", va="top", path_effects=CARD_HALO, zorder=5.0)
        checked.append((f"{tag}_ref", t_ref, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))

        for spec in CLEARANCE_SPECS:
            sub = df[(df["clearance_m"] == spec["d"]) & (df["start_condition"] == sc)].sort_values("effective_mass_kg")
            ax.plot(
                sub["effective_mass_kg"], sub["dynamic_time_s"],
                color=spec["color"], linestyle=spec["ls"], linewidth=lw(2.25),
                marker=spec["marker"], markersize=spec["ms"] * FS,
                markerfacecolor=spec["color"], markeredgecolor=BG_WHITE, markeredgewidth=lw(0.75),
                solid_capstyle="round", dash_capstyle="round", zorder=4.0,
            )

        xl = ax.set_xlabel(r"Effective boat mass $m_{\mathrm{eff}}$ (kg)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
        yl = ax.set_ylabel("Minimum travel time (s)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
        checked.extend([(f"{tag}_xl", xl, cx, cx + cw, card_y + 0.02, ax_y), (f"{tag}_yl", yl, cx, ax_x, card_y, ax_y + ax_h + 0.1)])

    # Shared bottom legend card
    ax_bg.add_patch(patches.FancyBboxPatch((mx, leg_y), LOG_W - 2 * mx, leg_h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(1.1), zorder=2))
    col_xs = [mx + 0.85 + i * 2.15 for i in range(4)]
    row_y = leg_y + 0.5 * leg_h
    for x0, spec in zip(col_xs, CLEARANCE_SPECS):
        ax_bg.plot([x0, x0 + 0.50], [row_y, row_y], color=spec["color"], linestyle=spec["ls"], linewidth=lw(2.25), zorder=4.0)
        ax_bg.plot([x0 + 0.25], [row_y], marker=spec["marker"], markersize=spec["ms"] * FS * 1.05, markerfacecolor=spec["color"], markeredgecolor=BG_WHITE, markeredgewidth=lw(0.75), linestyle="none", zorder=4.5)
        tl = ax_bg.text(x0 + 0.62, row_y, spec["label"], fontsize=fs(12.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4.5)
        checked.append((f"Leg_{spec['d']:g}", tl, mx, LOG_W - mx, leg_y, leg_y + leg_h))

    t_note = ax_bg.text(5.0, 0.16, "Note: Higher masses isolate translational inertia as mathematical sensitivity tests (fixed drag and draft).", fontsize=fs(9.8), style="italic", color=MUTED_SLATE, ha="center", va="center")
    checked.append(("Note", t_note, 0.1, 9.9, 0.0, leg_y))

    audit_texts(fig, ax_bg, checked, "MASS_TIMES")
    _save_png(fig, OUT_TIMES)


def build_relative_figure(df: pd.DataFrame, summary: dict) -> None:
    """Figure 2: Relative travel-time differences (%) vs. the kinematic model."""
    _setup_rc()
    log_h = 7.06
    fig_h = log_h * FS
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=300, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, log_h)
    ax_bg.axis("off")
    checked = []

    t_main = ax_bg.text(5.0, 6.72, "Effect of Inertia Relative to Kinematic Model", fontsize=fs(17.8), fontweight="bold", color=NAVY, ha="center", va="center")
    t_sub = ax_bg.text(5.0, 6.36, r"PY13, Q = 432.8 m³/s, $k_d$ = 10 kg/m, V = 1.5 m/s ($F_p$ = 22.5 N)", fontsize=fs(12.6), style="italic", color=MUTED_SLATE, ha="center", va="center")
    checked.extend([("Main_title", t_main, 0.1, 9.9, 6.45, 7.02), ("Main_sub", t_sub, 0.1, 9.9, 6.10, 6.60)])

    mx, gx = 0.16, 0.18
    cw = (LOG_W - 2 * mx - gx) / 2.0
    cx_l, cx_r = mx, mx + cw + gx
    hbar_h, badge_r = 0.78, 0.138
    leg_y, leg_h = 0.36, 0.54
    card_y, card_h = 1.06, 5.02

    ta_t, ta_s = draw_panel_card(ax_bg, cx_l, card_y, cw, card_h, hbar_h, badge_r, "A", "Cold start", "Penalty vs. inertia-free prediction", ACCENT_PURPLE, TINT_PURPLE, BORDER_PURPLE)
    tb_t, tb_s = draw_panel_card(ax_bg, cx_r, card_y, cw, card_h, hbar_h, badge_r, "B", "Cruising start", "Difference vs. inertia-free prediction", ACCENT_TEAL, TINT_TEAL, BORDER_TEAL)
    ta_s.set_fontsize(fs(11.8))
    tb_s.set_fontsize(fs(11.8))
    checked.extend([
        ("A_t", ta_t, cx_l, cx_l + cw, card_y + card_h - hbar_h, card_y + card_h),
        ("A_s", ta_s, cx_l, cx_l + cw, card_y + card_h - hbar_h, card_y + card_h),
        ("B_t", tb_t, cx_r, cx_r + cw, card_y + card_h - hbar_h, card_y + card_h),
        ("B_s", tb_s, cx_r, cx_r + cw, card_y + card_h - hbar_h, card_y + card_h),
    ])

    ax_h, ax_w, ax_y = 3.36, 3.68, card_y + 0.64
    for ax_x, cx, sc, tag in [(cx_l + 0.86, cx_l, "cold_start", "A"), (cx_r + 0.86, cx_r, "cruising_start", "B")]:
        sub_all = df[df["start_condition"] == sc]
        lo = float(sub_all["relative_delta_pct"].min())
        hi = float(sub_all["relative_delta_pct"].max())
        pad_y = max(1.2, 0.14 * (hi - lo))
        y_lo = min(-0.8, lo - pad_y) if sc == "cold_start" else lo - pad_y
        y_hi = hi + pad_y if sc == "cold_start" else max(0.8, hi + 0.10 * (hi - lo))

        ax = fig.add_axes([ax_x / LOG_W, ax_y / log_h, ax_w / LOG_W, ax_h / log_h], zorder=3)
        style_axes(ax)
        _format_mass_axis(ax)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(True, linestyle=":", color=GRID_COLOR, linewidth=lw(1.0), zorder=0)

        ax.axhline(0.0, color=NAVY, linestyle="--", linewidth=lw(1.25), alpha=0.85, zorder=2.2)
        ax.axvline(100.0, color="#64748B", linestyle="--", linewidth=lw(1.15), alpha=0.80, zorder=2.0)

        ref_va = "top" if sc == "cold_start" else "bottom"
        ref_y = y_hi - 0.03 * (y_hi - y_lo) if sc == "cold_start" else y_lo + 0.04 * (y_hi - y_lo)
        t_ref = ax.text(106.0, ref_y, "100 kg", fontsize=fs(9.8), fontweight="bold", color="#475569", ha="left", va=ref_va, path_effects=CARD_HALO, zorder=5.0)
        checked.append((f"{tag}_ref", t_ref, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))

        for spec in CLEARANCE_SPECS:
            sub = df[(df["clearance_m"] == spec["d"]) & (df["start_condition"] == sc)].sort_values("effective_mass_kg")
            ax.plot(
                sub["effective_mass_kg"], sub["relative_delta_pct"],
                color=spec["color"], linestyle=spec["ls"], linewidth=lw(2.25),
                marker=spec["marker"], markersize=spec["ms"] * FS,
                markerfacecolor=spec["color"], markeredgecolor=BG_WHITE, markeredgewidth=lw(0.75),
                solid_capstyle="round", dash_capstyle="round", zorder=4.0,
            )
            # Highlight any detected interior local minimum
            sinfo = summary.get("series_summary", {}).get(f"d={spec['d']:g}m_{sc}", {})
            for rev in sinfo.get("reversals", []):
                if rev.get("kind") == "local_minimum":
                    row_m = sub[np.isclose(sub["effective_mass_kg"], rev["mass_kg"])]
                    if not row_m.empty:
                        ax.scatter(
                            [float(row_m["effective_mass_kg"].iloc[0])],
                            [float(row_m["relative_delta_pct"].iloc[0])],
                            s=115.0 * (FS ** 1.4), facecolor="none", edgecolor="#DC2626", linewidth=lw(1.8), zorder=5.5,
                        )

        yticks = [t for t in ax.get_yticks() if y_lo - 1e-9 <= t <= y_hi + 1e-9]
        ax.set_yticks(yticks)
        def _fmt_yt(val: float) -> str:
            if abs(val) < 1e-9:
                return "0"
            return (f"{val:+.0f}" if abs(val - round(val)) < 1e-9 else f"{val:+.1f}").replace("-", "−")
        ax.set_yticklabels([_fmt_yt(t) for t in yticks])

        xl = ax.set_xlabel(r"Effective boat mass $m_{\mathrm{eff}}$ (kg)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
        yl = ax.set_ylabel("Relative difference (%)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
        checked.extend([(f"{tag}_xl", xl, cx, cx + cw, card_y + 0.02, ax_y), (f"{tag}_yl", yl, cx, ax_x, card_y, ax_y + ax_h + 0.1)])

    ax_bg.add_patch(patches.FancyBboxPatch((mx, leg_y), LOG_W - 2 * mx, leg_h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(1.1), zorder=2))
    col_xs = [mx + 0.85 + i * 2.15 for i in range(4)]
    row_y = leg_y + 0.5 * leg_h
    for x0, spec in zip(col_xs, CLEARANCE_SPECS):
        ax_bg.plot([x0, x0 + 0.50], [row_y, row_y], color=spec["color"], linestyle=spec["ls"], linewidth=lw(2.25), zorder=4.0)
        ax_bg.plot([x0 + 0.25], [row_y], marker=spec["marker"], markersize=spec["ms"] * FS * 1.05, markerfacecolor=spec["color"], markeredgecolor=BG_WHITE, markeredgewidth=lw(0.75), linestyle="none", zorder=4.5)
        tl = ax_bg.text(x0 + 0.62, row_y, spec["label"], fontsize=fs(12.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4.5)
        checked.append((f"Leg_{spec['d']:g}", tl, mx, LOG_W - mx, leg_y, leg_y + leg_h))

    t_note = ax_bg.text(5.0, 0.16, "Negative values outperform the kinematic model. Red circles mark interior minima on the tested mass grid.", fontsize=fs(9.6), style="italic", color=MUTED_SLATE, ha="center", va="center")
    checked.append(("Note", t_note, 0.1, 9.9, 0.0, leg_y))

    audit_texts(fig, ax_bg, checked, "MASS_RELATIVE")
    _save_png(fig, OUT_REL)


def build_trajectories_figure(df_traj: pd.DataFrame) -> None:
    """Figure 3: Optimal trajectories at d = 4 m for m_eff in {50, 100, 200, 400} kg."""
    _setup_rc()
    cfg = Phase3Config.from_toml(None, mode="standard")
    repo = Phase2BRepository(cfg)
    scen = repo.get_scenario("PY13", "S2Bis", "E3_smooth_hermite")
    L = float(scen.wetted_width_m)
    d_ref = 4.0

    y_grid = np.linspace(0.0, L, 401, dtype=float)
    u_grid = np.asarray(scen.flow.velocity(y_grid), dtype=float)
    u_2d = np.repeat(u_grid[:, None], 2, axis=1)

    sub_t = df_traj[np.isclose(df_traj["clearance_m"], d_ref)].copy()
    kin_t = sub_t[sub_t["model_variant"] == "kinematic"].sort_values("sample_id")
    assert not kin_t.empty

    # Dynamic x range accommodating 50-400 kg trajectories cleanly
    sel_dyn = sub_t[sub_t["effective_mass_kg"].isin([s["m"] for s in MASS_SPECS])]
    x_min_data = float(sel_dyn["x_m"].min())
    x_max_data = float(sel_dyn["x_m"].max())
    x_min = min(-54.0, np.floor((x_min_data - 5.0) / 5.0) * 5.0)
    x_max = max(8.0, np.ceil((x_max_data + 5.0) / 5.0) * 5.0)
    y_min, y_max = -3.5, L + 3.5

    log_h = 7.06
    fig_h = log_h * FS
    fig = plt.figure(figsize=(FIG_W, fig_h), dpi=300, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, log_h)
    ax_bg.axis("off")
    checked = []

    t_main = ax_bg.text(5.0, 6.72, "Optimal Trajectories at 4 m Bank Clearance", fontsize=fs(18.0), fontweight="bold", color=NAVY, ha="center", va="center")
    t_sub = ax_bg.text(5.0, 6.36, r"PY13, Q = 432.8 m³/s, d = 4 m ($L_d$ = 64.37 m), V = 1.5 m/s", fontsize=fs(12.6), style="italic", color=MUTED_SLATE, ha="center", va="center")
    checked.extend([("Main_title", t_main, 0.1, 9.9, 6.45, 7.02), ("Main_sub", t_sub, 0.1, 9.9, 6.10, 6.60)])

    mx, gx = 0.16, 0.18
    cw = (LOG_W - 2 * mx - gx) / 2.0
    cx_l, cx_r = mx, mx + cw + gx
    hbar_h, badge_r = 0.78, 0.138
    leg_y, leg_h = 0.22, 0.56
    card_y, card_h = 0.94, 5.14

    ta_t, ta_s = draw_panel_card(ax_bg, cx_l, card_y, cw, card_h, hbar_h, badge_r, "A", "Cold start", "Departure at rest relative to water", ACCENT_PURPLE, TINT_PURPLE, BORDER_PURPLE)
    tb_t, tb_s = draw_panel_card(ax_bg, cx_r, card_y, cw, card_h, hbar_h, badge_r, "B", "Cruising start", "Departure at equilibrium speed (1.5 m/s)", ACCENT_TEAL, TINT_TEAL, BORDER_TEAL)
    ta_s.set_fontsize(fs(11.6))
    tb_s.set_fontsize(fs(11.6))

    aspect = (y_max - y_min) / (x_max - x_min)
    max_w = 3.22
    max_h = 3.60
    if max_w * aspect <= max_h:
        ax_w, ax_h = max_w, max_w * aspect
    else:
        ax_h, ax_w = max_h, max_h / aspect
    ax_y = card_y + 0.62

    im_ref = None
    ax_xb = cx_r + 0.50
    for ax_x, cx, sc, tag in [(cx_l + 0.80, cx_l, "cold_start", "A"), (ax_xb, cx_r, "cruising_start", "B")]:
        ax = fig.add_axes([ax_x / LOG_W, ax_y / log_h, ax_w / LOG_W, ax_h / log_h], zorder=3)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal", adjustable="box")
        ax.set_facecolor(LAND_COLOR)
        for sname in ("top", "right"):
            ax.spines[sname].set_color("#94A3B8")
        for sname in ("left", "bottom"):
            ax.spines[sname].set_color(NAVY)
        for sp in ax.spines.values():
            sp.set_linewidth(lw(1.05))

        im_ref = ax.imshow(
            u_2d, origin="lower", extent=(x_min, x_max, 0.0, L),
            aspect="equal", cmap=WATER_CMAP, vmin=0.0, vmax=2.2, interpolation="bilinear", zorder=1.0,
        )
        # Inaccessible near-bank strips [0, d] and [L-d, L]
        for y0, h in [(0.0, d_ref), (L - d_ref, d_ref)]:
            ax.add_patch(patches.Rectangle((x_min, y0), x_max - x_min, h, facecolor=INACCESSIBLE_COLOR, alpha=0.68, hatch="///", edgecolor="#64748B", linewidth=lw(0.4), zorder=1.8))
        ax.axhline(0.0, color=NAVY, lw=lw(1.2), zorder=2.2)
        ax.axhline(L, color=NAVY, lw=lw(1.2), zorder=2.2)
        ax.axhline(d_ref, color="#334155", lw=lw(0.8), ls=":", zorder=2.3)
        ax.axhline(L - d_ref, color="#334155", lw=lw(0.8), ls=":", zorder=2.3)
        ax.axvline(0.0, color="#475569", lw=lw(0.85), ls="--", alpha=0.75, zorder=2.1)

        # Downstream arrow
        ax.text(x_min + 0.06 * (x_max - x_min), 60.5, "Downstream", fontsize=fs(9.8), fontweight="bold", style="italic", color=NAVY, ha="left", va="bottom", path_effects=CARD_HALO, zorder=5.0)
        ax.annotate("", xy=(x_min + 0.34 * (x_max - x_min), 55.8), xytext=(x_min + 0.07 * (x_max - x_min), 55.8), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=NAVY, lw=lw(1.3)), zorder=5.0)

        # Kinematic reference (thin dashed dark line)
        ax.plot(kin_t["x_m"], kin_t["y_m"], color=NAVY, linestyle=(0, (3.2, 2.2)), linewidth=lw(1.15), alpha=0.82, zorder=3.5)

        # Four dynamic mass trajectories
        for mspec in MASS_SPECS:
            g = sub_t[(sub_t["model_variant"] == sc) & np.isclose(sub_t["effective_mass_kg"], mspec["m"])].sort_values("sample_id")
            if g.empty:
                continue
            ax.plot(g["x_m"], g["y_m"], color=mspec["color"], linestyle=mspec["ls"], linewidth=lw(mspec["lw"]), solid_capstyle="round", dash_capstyle="round", zorder=4.2)

        # Shifted endpoints A_d and B_d
        ax.scatter([0.0, 0.0], [d_ref, L - d_ref], s=42.0 * (FS ** 1.4), facecolor=BG_WHITE, edgecolor=NAVY, linewidth=lw(1.35), zorder=6.0)
        ax.text(1.6, d_ref + 0.6, "A", fontsize=fs(10.5), fontweight="bold", color=NAVY, ha="left", va="center", path_effects=CARD_HALO, zorder=6.5)
        ax.text(1.6, L - d_ref - 0.6, "B", fontsize=fs(10.5), fontweight="bold", color=NAVY, ha="left", va="center", path_effects=CARD_HALO, zorder=6.5)

        ax.set_yticks([0, 15, 30, 45, 60, L])
        ax.set_yticklabels(["0", "15", "30", "45", "60", "L"])
        ax.tick_params(axis="both", labelsize=fs(10.8), colors=SLATE, pad=3.2 * FS)
        xl = ax.set_xlabel("Longitudinal coordinate x (m)", fontsize=fs(11.6), fontweight="bold", color=NAVY, labelpad=4.0 * FS)
        checked.append((f"{tag}_xl", xl, cx, cx + cw, card_y + 0.02, ax_y))
        if tag == "A":
            yl = ax.set_ylabel("Transverse coordinate y (m)", fontsize=fs(11.6), fontweight="bold", color=NAVY, labelpad=3.2 * FS)
            checked.append(("A_yl", yl, cx, ax_x, card_y, ax_y + ax_h + 0.1))

    # Shared colorbar on the right edge of Card B
    cax_x = ax_xb + ax_w + 0.11
    cax_w, cax_h = 0.13, ax_h * 0.80
    cax_y = ax_y + 0.5 * (ax_h - cax_h)
    cax = fig.add_axes([cax_x / LOG_W, cax_y / log_h, cax_w / LOG_W, cax_h / log_h], zorder=3)
    cb = fig.colorbar(im_ref, cax=cax)
    cb.outline.set_linewidth(lw(0.8))
    cb.outline.set_edgecolor(NAVY)
    cb.ax.tick_params(labelsize=fs(9.6), colors=SLATE, length=2.8 * FS)
    cb.set_label("Current speed (m/s)", fontsize=fs(10.4), fontweight="bold", color=NAVY, labelpad=4.0 * FS)

    # Shared bottom legend card (4 masses + kinematic ref)
    ax_bg.add_patch(patches.FancyBboxPatch((mx, leg_y), LOG_W - 2 * mx, leg_h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(1.1), zorder=2))
    leg_items = [(ms["label"], ms["color"], ms["ls"], ms["lw"]) for ms in MASS_SPECS] + [("Kinematic", NAVY, (0, (3.2, 2.2)), 1.3)]
    xs = [mx + 0.42, mx + 2.02, mx + 4.10, mx + 5.82, mx + 7.56]
    row_y = leg_y + 0.5 * leg_h
    for x0, (lbl, col, ls, lwid) in zip(xs, leg_items):
        ax_bg.plot([x0, x0 + 0.46], [row_y, row_y], color=col, linestyle=ls, linewidth=lw(lwid), zorder=4.0)
        tl = ax_bg.text(x0 + 0.56, row_y, lbl, fontsize=fs(11.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4.5)
        checked.append((f"Leg_{lbl}", tl, mx, LOG_W - mx, leg_y, leg_y + leg_h))

    audit_texts(fig, ax_bg, checked, "MASS_TRAJ")
    _save_png(fig, OUT_TRAJ)


def main() -> None:
    if not RESULTS_CSV.is_file() or not TRAJ_PARQUET.is_file():
        raise FileNotFoundError(
            f"Missing outputs under {DATA_DIR}. Run experiments/phase3_dynamic_mass_sensitivity.py first."
        )
    df_res = pd.read_csv(RESULTS_CSV)
    df_traj = pd.read_parquet(TRAJ_PARQUET)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8")) if SUMMARY_JSON.is_file() else {}

    build_times_figure(df_res)
    build_relative_figure(df_res, summary)
    build_trajectories_figure(df_traj)


if __name__ == "__main__":
    main()

