#!/usr/bin/env python3
"""Generate Figure: Influence of Minimum Bank Clearance on Time-Optimal Navigation (PY13, S2Bis).

Produces the two-panel PNG (2400 x 1498 px, 300 dpi) reusing the existing Phase 3
bank-clearance calculations in:
  - outputs/phase3/accessibility/bank_clearance_sweep.csv
  - outputs/phase3/accessibility/accessibility_trajectories.parquet
and the E3_smooth_hermite longitudinal velocity profile from Phase2BRepository:
  A — Plan view of PY13 (L = 72.3726 m, Q = 432.8 m^3/s, V = 1.5 m/s) showing the
      reconstructed longitudinal current U(y) and four time-optimal trajectories for
      minimum bank clearances d in {0, 1, 2, 4} m in equal spatial proportions.
  B — Complete bank-clearance sweep (d in [0, 8] m) of minimum travel time T*(d),
      highlighting d in {0, 1, 2, 4} m and the +19.2 s increase from d = 0 to 1 m.
"""

from __future__ import annotations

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
import numpy as np
import pandas as pd

from generate_figure_p4_predicted_travel_times import (
    BG_WHITE,
    CARD_BG,
    CARD_BORDER,
    CARD_HALO,
    FS,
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
from river_crossing.flows.empirical import RestrictedLongitudinalFlow
from river_crossing.phase3.config import Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal

ACCESSIBILITY_DIR = BASE_DIR / "outputs" / "phase3" / "accessibility"
SWEEP_CSV = ACCESSIBILITY_DIR / "bank_clearance_sweep.csv"
TRAJ_PARQUET = ACCESSIBILITY_DIR / "accessibility_trajectories.parquet"

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "rhone_pyrimont_bank_clearance_routes.png"

SECTION_ID = "PY13"
STAGE_ID = "S2Bis"
RECON_ID = "E3_smooth_hermite"
DISCHARGE_M3_S = 432.8
BOAT_SPEED_M_S = 1.5

# Canvas & Figures P3/P4 exact scaling parity (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80)
FIG_W = 8.0
LOG_H = 6.24
FIG_H = LOG_H * FS  # 4.992 in -> 2400 x 1498 px @ 300 dpi

# Panel accents matching Figures P4.2 / P4.3
ACCENT_PURPLE = "#9060B4"
TINT_PURPLE = "#F5F0FA"
BORDER_PURPLE = "#D2BBE6"

ACCENT_TEAL = "#22978B"
TINT_TEAL = "#EDF7F6"
BORDER_TEAL = "#A3D9D3"

# Four highlighted bank clearances (consistent across Panel A, Panel B, and legend)
HIGHLIGHT_SPECS = [
    {"d": 0.0, "label": "d = 0 m (92.7 s)", "color": "#9060B4", "ls": "-", "lw": 2.45},
    {"d": 1.0, "label": "d = 1 m (111.9 s)", "color": "#2563EB", "ls": (0, (5.5, 2.8)), "lw": 2.35},
    {"d": 2.0, "label": "d = 2 m (133.6 s)", "color": "#EA580C", "ls": (0, (6.0, 2.0, 1.4, 2.0)), "lw": 2.35},
    {"d": 4.0, "label": "d = 4 m (168.9 s)", "color": "#0D9488", "ls": (0, (1.5, 2.0)), "lw": 2.55},
]
SPEC_BY_D = {s["d"]: s for s in HIGHLIGHT_SPECS}

LAND_COLOR = "#EAE7DC"
WATER_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "rhone_light_med_blue",
    ["#F2F8FD", "#D8EBF9", "#AED4EF", "#7AB4DF", "#4A90C7"],
)


def load_and_validate_data() -> dict:
    """Load existing accessibility sweep + trajectories and verify exact solver & domain consistency."""
    if not SWEEP_CSV.is_file():
        raise FileNotFoundError(f"Missing bank clearance sweep CSV: {SWEEP_CSV}")
    if not TRAJ_PARQUET.is_file():
        raise FileNotFoundError(f"Missing accessibility trajectories Parquet: {TRAJ_PARQUET}")

    df_sweep = pd.read_csv(SWEEP_CSV)
    sub_sweep = (
        df_sweep[
            (df_sweep["section_id"] == SECTION_ID)
            & (df_sweep["hydraulic_stage"] == STAGE_ID)
        ]
        .sort_values("clearance_m")
        .reset_index(drop=True)
    )
    assert len(sub_sweep) == 9, f"Expected 9 clearance rows, got {len(sub_sweep)}"
    assert bool(sub_sweep["optimal_reachable"].all()), "All 9 PY13 S2Bis clearance cases must be reachable"

    L_wet = float(sub_sweep["wetted_width_m"].iloc[0])
    assert abs(L_wet - 72.3726425) < 1e-4, f"Unexpected wetted width L = {L_wet}"

    expected_times = {
        0.00: 92.66,
        0.25: 96.95,
        0.50: 101.57,
        1.00: 111.89,
        2.00: 133.57,
        3.00: 147.95,
        4.00: 168.95,
        6.00: 210.91,
        8.00: 260.60,
    }
    for _, row in sub_sweep.iterrows():
        d_val = round(float(row["clearance_m"]), 2)
        t_val = float(row["optimal_time_s"])
        assert d_val in expected_times, f"Unexpected clearance {d_val}"
        assert abs(t_val - expected_times[d_val]) < 0.01, f"Time mismatch at d={d_val}: {t_val}"

    cfg = Phase3Config.from_toml(None, mode="standard")
    repo = Phase2BRepository(cfg)
    scen = repo.get_scenario(SECTION_ID, STAGE_ID, RECON_ID)
    assert abs(scen.wetted_width_m - L_wet) < 1e-9

    df_traj = pd.read_parquet(TRAJ_PARQUET)
    trajectories: dict[float, pd.DataFrame] = {}
    for spec in HIGHLIGHT_SPECS:
        d_val = float(spec["d"])
        sid = f"accessibility_{SECTION_ID}_{STAGE_ID}_clearance_{d_val:.2f}m"
        g = df_traj[df_traj["scenario_id"] == sid].sort_values("sample_id").reset_index(drop=True)
        assert not g.empty, f"Missing trajectory {sid}"

        # Verify physical coordinates A = (0, d), B = (0, L - d), and domain bounds [d, L - d]
        y_vals = g["y_m"].to_numpy(dtype=float)
        x_vals = g["x_m"].to_numpy(dtype=float)
        t_end = float(g["time_s"].iloc[-1])
        assert abs(x_vals[0]) < 1e-9 and abs(x_vals[-1]) < 1e-9, f"Endpoints x mismatch for d={d_val}"
        assert abs(y_vals[0] - d_val) < 1e-9, f"Departure y != d for d={d_val}: {y_vals[0]}"
        assert abs(y_vals[-1] - (L_wet - d_val)) < 1e-9, f"Arrival y != L-d for d={d_val}: {y_vals[-1]}"
        assert np.all(y_vals >= d_val - 1e-9) and np.all(y_vals <= L_wet - d_val + 1e-9)

        sweep_t = float(sub_sweep.loc[np.isclose(sub_sweep["clearance_m"], d_val), "optimal_time_s"].iloc[0])
        assert abs(t_end - sweep_t) < 1e-6, f"Trajectory time mismatch for d={d_val}"

        # Cross-verify local navigable-domain solver + d shift matches stored physical trajectory
        fl_d = scen.flow if d_val == 0.0 else RestrictedLongitudinalFlow(scen.flow, y_min=d_val, y_max=L_wet - d_val)
        L_d = L_wet - 2.0 * d_val
        r_opt = solve_optimal_longitudinal(fl_d, L_d, BOAT_SPEED_M_S, n_samples=501, include_junction_samples=True)
        assert np.max(np.abs((r_opt.y + d_val) - y_vals)) < 1e-8
        assert np.max(np.abs(r_opt.x - x_vals)) < 1e-8
        assert abs(r_opt.crossing_time - t_end) < 1e-8

        trajectories[d_val] = g

    y_grid = np.linspace(0.0, L_wet, 401, dtype=float)
    u_grid = np.asarray(scen.flow.velocity(y_grid), dtype=float)

    print(
        f"[VALIDATED] PY13 S2Bis (E3_smooth_hermite): L={L_wet:.4f} m, "
        f"U in [{u_grid.min():.3f}, {u_grid.max():.3f}] m/s, "
        f"all 9 clearance rows & 4 trajectories verified against solver."
    )
    return {
        "L": L_wet,
        "sweep": sub_sweep,
        "trajectories": trajectories,
        "y_grid": y_grid,
        "u_grid": u_grid,
    }


def plot_panel_a(
    ax: plt.Axes,
    cax: plt.Axes,
    data: dict,
    ax_x: float,
    ax_y: float,
    ax_w: float,
    ax_h: float,
    card_x: float,
    card_w: float,
    card_y: float,
    checked_texts: list[tuple[str, plt.Text, float, float, float, float]],
) -> None:
    """Render Panel A: equal-aspect river plan view with U(y) shading and 4 optimal trajectories."""
    L = float(data["L"])
    x_min, x_max = -66.0, 9.0
    y_min, y_max = -4.0, L + 4.0

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(LAND_COLOR)
    ax.spines["top"].set_color("#94A3B8")
    ax.spines["right"].set_color("#94A3B8")
    ax.spines["left"].set_color(NAVY)
    ax.spines["bottom"].set_color(NAVY)
    for sp in ax.spines.values():
        sp.set_linewidth(lw(1.1))

    ax.tick_params(
        axis="both",
        colors=SLATE,
        labelsize=fs(11.6),
        length=3.6 * FS,
        width=lw(1.0),
        pad=3.5 * FS,
    )
    ax.set_xticks([-60, -45, -30, -15, 0])
    ax.set_yticks([0, 15, 30, 45, 60, 72.4])
    ax.set_yticklabels(["0", "15", "30", "45", "60", "L"])

    # Subtle gridlines behind velocity field? Keep gridlines very faint over river
    ax.grid(False)

    # River background colored by reconstructed longitudinal velocity U(y)
    u_col = data["u_grid"][:, None]
    u_2d = np.repeat(u_col, 2, axis=1)
    im = ax.imshow(
        u_2d,
        origin="lower",
        extent=(x_min, x_max, 0.0, L),
        aspect="equal",
        cmap=WATER_CMAP,
        vmin=0.0,
        vmax=2.2,
        interpolation="bilinear",
        zorder=1.0,
    )

    # Compact colorbar for U(y)
    cb = plt.colorbar(im, cax=cax, orientation="vertical")
    cb.outline.set_edgecolor("#94A3B8")
    cb.outline.set_linewidth(lw(0.9))
    cb.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0])
    cb.ax.tick_params(labelsize=fs(10.6), colors=SLATE, length=3.0 * FS, width=lw(0.9), pad=2.5 * FS)
    cb.set_label("Current speed (m/s)", fontsize=fs(11.4), fontweight="bold", color=NAVY, labelpad=4.0 * FS)
    checked_texts.append(("A_cb_label", cb.ax.yaxis.label, card_x, card_x + card_w, card_y, ax_y + ax_h + 0.1))

    # Straight parallel riverbanks at y = 0 (right bank, bottom) and y = L (left bank, top)
    ax.axhline(0.0, color=NAVY, linewidth=lw(1.85), zorder=2.5)
    ax.axhline(L, color=NAVY, linewidth=lw(1.85), zorder=2.5)

    # Thin dashed vertical reference crossing section at x = 0
    ax.axvline(0.0, color=SLATE, linestyle=(0, (4.0, 3.0)), linewidth=lw(1.15), alpha=0.80, zorder=2.6)

    # Downstream arrow pointing right in open upper-left river space
    ax.annotate(
        "",
        xy=(-42.0, 56.0),
        xytext=(-59.5, 56.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.50,head_width=0.30", color="#1E4B6E", lw=lw(2.0)),
        zorder=3.2,
    )
    ax.text(
        -50.75,
        59.4,
        "Downstream",
        fontsize=fs(11.2),
        fontweight="bold",
        color="#1E4B6E",
        ha="center",
        va="bottom",
        path_effects=[pe.withStroke(linewidth=lw(2.8), foreground="#A9D0EC")],
        zorder=3.5,
    )

    # Plot trajectories in reverse order so d=0m solid purple sits cleanly on top
    for spec in reversed(HIGHLIGHT_SPECS):
        d_val = float(spec["d"])
        g = data["trajectories"][d_val]
        xv = g["x_m"].to_numpy(dtype=float)
        yv = g["y_m"].to_numpy(dtype=float)

        ax.plot(
            xv,
            yv,
            color=spec["color"],
            linestyle=spec["ls"],
            linewidth=lw(spec["lw"]),
            solid_capstyle="round",
            dash_capstyle="round",
            path_effects=[pe.withStroke(linewidth=lw(spec["lw"] + 1.55), foreground=BG_WHITE)],
            zorder=4.5 + (0.4 if d_val == 0.0 else 0.0),
        )

    # Hollow circular markers at departure A = (0, d) and arrival B = (0, L - d)
    for spec in HIGHLIGHT_SPECS:
        d_val = float(spec["d"])
        g = data["trajectories"][d_val]
        ax.scatter(
            [float(g["x_m"].iloc[0]), float(g["x_m"].iloc[-1])],
            [float(g["y_m"].iloc[0]), float(g["y_m"].iloc[-1])],
            s=34.0 * (FS**1.4),
            facecolor=BG_WHITE,
            edgecolor=spec["color"],
            linewidth=lw(1.55),
            zorder=6.0,
        )

    # Region labels A (departure) and B (arrival)
    ax.text(
        3.4,
        2.0,
        "A",
        fontsize=fs(13.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        path_effects=[pe.withStroke(linewidth=lw(3.0), foreground="#EBF4FB")],
        zorder=6.5,
    )
    ax.text(
        3.4,
        L - 2.0,
        "B",
        fontsize=fs(13.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        path_effects=[pe.withStroke(linewidth=lw(3.0), foreground="#EBF4FB")],
        zorder=6.5,
    )

    # Subtle upstream compensation label in open lower-right area
    ax.annotate(
        "Upstream compensation\nalong y = d",
        xy=(-26.0, 4.6),
        xytext=(-15.5, 14.5),
        fontsize=fs(10.0),
        fontweight="bold",
        style="italic",
        color=SLATE,
        ha="center",
        va="bottom",
        linespacing=1.12,
        path_effects=[pe.withStroke(linewidth=lw(2.8), foreground="#CCE4F5")],
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=SLATE, lw=lw(1.1)),
        zorder=5.8,
    )

    xl = ax.set_xlabel("Longitudinal coordinate x (m)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
    yl = ax.set_ylabel("Transverse coordinate y (m)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
    checked_texts.append(("A_xlabel", xl, card_x, card_x + card_w, card_y + 0.02, ax_y))
    checked_texts.append(("A_ylabel", yl, card_x, ax_x, card_y, ax_y + ax_h + 0.1))


def plot_panel_b(
    ax: plt.Axes,
    data: dict,
    ax_x: float,
    ax_y: float,
    ax_w: float,
    ax_h: float,
    card_x: float,
    card_w: float,
    card_y: float,
    checked_texts: list[tuple[str, plt.Text, float, float, float, float]],
) -> None:
    """Render Panel B: complete clearance sweep T*(d) with highlighted clearances and +19.2 s callout."""
    style_axes(ax, grid_axis="y")
    ax.grid(True, axis="x", which="major", color=GRID_COLOR, linewidth=lw(0.85), zorder=0)

    df_sw = data["sweep"]
    d_all = df_sw["clearance_m"].to_numpy(dtype=float)
    t_all = df_sw["optimal_time_s"].to_numpy(dtype=float)

    ax.set_xlim(-0.45, 8.45)
    ax.set_ylim(66.0, 276.0)
    ax.set_xticks([0, 1, 2, 3, 4, 6, 8])
    ax.set_yticks([80, 120, 160, 200, 240])
    ax.tick_params(labelsize=fs(11.6))

    # Connect complete sweep with thin slate-gray line + small neutral markers
    ax.plot(d_all, t_all, color="#64748B", linewidth=lw(1.65), zorder=3.0)
    ax.scatter(
        d_all,
        t_all,
        s=24.0 * (FS**1.4),
        color="#64748B",
        edgecolor=BG_WHITE,
        linewidth=lw(0.75),
        zorder=3.8,
    )

    # Highlight the 4 configurations shown in Panel A
    label_offsets = {
        0.0: (0.05, -10.5, "left", "top"),
        1.0: (-0.12, 12.5, "right", "bottom"),
        2.0: (-0.18, 12.5, "right", "bottom"),
        4.0: (-0.20, 12.5, "right", "bottom"),
    }
    t_map = dict(zip(d_all, t_all))
    for spec in HIGHLIGHT_SPECS:
        d_val = float(spec["d"])
        t_val = float(t_map[d_val])
        ax.scatter(
            [d_val],
            [t_val],
            s=72.0 * (FS**1.4),
            color=spec["color"],
            edgecolor=BG_WHITE,
            linewidth=lw(1.25),
            zorder=5.2,
        )
        dx, dy, ha, va = label_offsets[d_val]
        lbl = ax.text(
            d_val + dx,
            t_val + dy,
            f"{t_val:.1f} s",
            fontsize=fs(11.4),
            fontweight="bold",
            color=spec["color"],
            ha=ha,
            va=va,
            path_effects=CARD_HALO,
            zorder=6.0,
        )
        checked_texts.append((f"B_t_{d_val:.0f}", lbl, ax_x - 0.1, ax_x + ax_w + 0.1, ax_y - 0.1, ax_y + ax_h + 0.1))

    # Concise callout emphasizing the increase from d = 0 to d = 1 m: +19.2 s
    t0 = float(t_map[0.0])
    t1 = float(t_map[1.0])
    dt_01 = t1 - t0
    assert abs(round(dt_01, 1) - 19.2) < 1e-9

    # Step guides from (0, t0) -> (1, t0) -> (1, t1)
    ax.plot([0.0, 1.0], [t0, t0], color=NAVY, linestyle=":", linewidth=lw(1.15), alpha=0.75, zorder=2.8)
    ax.annotate(
        "",
        xy=(1.0, t1 - 2.0),
        xytext=(1.0, t0 + 1.5),
        arrowprops=dict(arrowstyle="<->", color=NAVY, lw=lw(1.15)),
        zorder=4.2,
    )
    t_inc = ax.annotate(
        f"+{dt_01:.1f} s",
        xy=(1.04, 0.5 * (t0 + t1)),
        xytext=(1.95, 96.5),
        fontsize=fs(11.8),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(0.95)),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=NAVY, lw=lw(1.1)),
        zorder=6.2,
    )
    checked_texts.append(("B_inc_01", t_inc, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))

    xl = ax.set_xlabel("Minimum bank clearance d (m)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
    yl = ax.set_ylabel("Minimum travel time (s)", fontsize=fs(12.2), fontweight="bold", color=NAVY, labelpad=4.2 * FS)
    checked_texts.append(("B_xlabel", xl, card_x, card_x + card_w, card_y + 0.02, ax_y))
    checked_texts.append(("B_ylabel", yl, card_x, ax_x, card_y, ax_y + ax_h + 0.1))


def create_figure(png_path: Path = OUTPUT_PNG, dpi: int = 300) -> None:
    """Compose and render the two-panel bank-clearance sensitivity PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    data = load_and_validate_data()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    margin_x = 0.14
    gap_x = 0.14
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.79
    cx_l = margin_x                      # 0.14
    cx_r = margin_x + card_w + gap_x     # 5.07

    hbar_h = 0.74
    badge_r = 0.132

    note_y = 0.23
    leg_y, leg_h = 0.48, 0.56    # 0.48 .. 1.04
    card_y, card_h = 1.16, 4.96  # 1.16 .. 6.12

    ta_t, ta_s = draw_panel_card(
        ax_bg, cx_l, card_y, card_w, card_h, hbar_h, badge_r,
        "A", "Optimal trajectories", "PY13, Q = 432.8 m³/s, V = 1.5 m/s",
        ACCENT_PURPLE, TINT_PURPLE, BORDER_PURPLE,
    )
    tb_t, tb_s = draw_panel_card(
        ax_bg, cx_r, card_y, card_w, card_h, hbar_h, badge_r,
        "B", "Influence of bank clearance", "Minimum travel time as a function of d",
        ACCENT_TEAL, TINT_TEAL, BORDER_TEAL,
    )
    checked_texts.append(("A_title", ta_t, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("A_sub", ta_s, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B_title", tb_t, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B_sub", tb_s, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))

    # Equal-aspect Panel A axes & matched-height Panel B axes
    L_wet = float(data["L"])
    ax_w_a = 3.16
    ax_h = ax_w_a * ((L_wet + 8.0) / 75.0)  # ~3.386
    ax_y = card_y + 0.62

    ax_xa = cx_l + 0.76
    ax_a = fig.add_axes([ax_xa / LOG_W, ax_y / LOG_H, ax_w_a / LOG_W, ax_h / LOG_H], zorder=3)

    cax_x = ax_xa + ax_w_a + 0.10
    cax_w = 0.12
    cax_h = 2.74
    cax_y = ax_y + 0.5 * (ax_h - cax_h)
    cax = fig.add_axes([cax_x / LOG_W, cax_y / LOG_H, cax_w / LOG_W, cax_h / LOG_H], zorder=3)

    plot_panel_a(ax_a, cax, data, ax_xa, ax_y, ax_w_a, ax_h, cx_l, card_w, card_y, checked_texts)

    ax_xb = cx_r + 0.86
    ax_wb = 3.74
    ax_b = fig.add_axes([ax_xb / LOG_W, ax_y / LOG_H, ax_wb / LOG_W, ax_h / LOG_H], zorder=3)
    plot_panel_b(ax_b, data, ax_xb, ax_y, ax_wb, ax_h, cx_r, card_w, card_y, checked_texts)

    # Shared rounded legend card beneath the two panels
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

    col_xs = [margin_x + 0.32 + i * 2.38 for i in range(4)]
    row_y = leg_y + 0.5 * leg_h
    line_w = 0.44
    for idx, spec in enumerate(HIGHLIGHT_SPECS):
        x0 = col_xs[idx]
        ax_bg.plot(
            [x0, x0 + line_w],
            [row_y, row_y],
            color=spec["color"],
            linestyle=spec["ls"],
            linewidth=lw(spec["lw"]),
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=4.0,
        )
        ax_bg.scatter(
            [x0 + 0.5 * line_w],
            [row_y],
            s=32.0 * (FS**1.4),
            facecolor=BG_WHITE,
            edgecolor=spec["color"],
            linewidth=lw(1.4),
            zorder=4.5,
        )
        t_leg = ax_bg.text(
            x0 + line_w + 0.10,
            row_y,
            spec["label"],
            fontsize=fs(11.6),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4.5,
        )
        checked_texts.append((f"Leg_{idx}", t_leg, margin_x, LOG_W - margin_x, leg_y, leg_y + leg_h))

    # Scientific qualification note beneath the figure
    t_note = ax_bg.text(
        5.0,
        note_y,
        "Note: Departure and arrival points shift inward with increasing bank clearance.\n"
        "Clearance represents a horizontal distance, not the boat's draft.",
        fontsize=fs(10.8),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        linespacing=1.22,
        zorder=4.5,
    )
    checked_texts.append(("Bottom_note", t_note, 0.05, LOG_W - 0.05, 0.02, leg_y))

    audit_texts(fig, ax_bg, checked_texts, "BANK_CLEARANCE")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()

