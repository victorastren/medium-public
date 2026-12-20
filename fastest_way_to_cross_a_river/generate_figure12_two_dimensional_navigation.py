#!/usr/bin/env python3
"""Generate Figure 12 (two landscape PNGs): Navigation in Two-Dimensional Currents.

Splits the 2 x 2 layout into two consecutive landscape-oriented PNGs of identical
width (2400 px @ 300 dpi), panel geometry, and typography for optimal Medium display:

  1. river_crossing_two_dimensional_navigation_fields.png (2400 x 1666 px):
     - Main title & subtitle
     - Panel A: Transverse current (Eq. 29, gamma = 0.2), analytical trajectory X = 0 (48.7 s)
     - Panel B: Localized vortex (Eq. 32, beta = 2/3, A_v = 0.30, sigma = 0.15),
       fastest computed extremal (52.4 s, 92.3 m, theta_0 = 124.1 deg) and true heading arrows
     - Shared horizontal diverging colorbar for signed transverse velocity u_y in [-2.0, +2.0] m/s

  2. river_crossing_two_dimensional_navigation_analysis.png (2400 x 1075 px):
     - No overarching title/subtitle (follows directly under image 1)
     - Panel C: Evolution of the boat's heading theta(t) from Eq. (33) at beta = 2/3
       for A_v = 0, 0.15, and 0.30
     - Panel D: Influence of circulation amplitude A_v in [0, 0.30] on travel time T (s)
       for both beta = 0.4 and beta = 2/3, compared with T_0 = 53.3 s

Reuses the exact typography, font-size hierarchy (18.2 / 15.6 / 14.8 / 14.5 / 13.2 /
13.0), rounded card language, circular badges, and color palette of Figures 6-11
(FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# Paths & project flow models
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.flows.streamfunctions import SingleVortexFlow

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_FIELDS_PNG = IMAGES_DIR / "river_crossing_two_dimensional_navigation_fields.png"
OUTPUT_ANALYSIS_PNG = IMAGES_DIR / "river_crossing_two_dimensional_navigation_analysis.png"
SWEEP_CSV = BASE_DIR / "outputs" / "phase3" / "vortical" / "vortex_amplitude_sweep_beta04_beta23.csv"

# Physical reference configuration (Sections 2-5)
RIVER_WIDTH = 80.0   # m
BOAT_SPEED = 1.5     # m/s
T_STILL = RIVER_WIDTH / BOAT_SPEED  # 53.333333333333336 s
GAMMA_TRANS = 0.20
BETA_REF = 2.0 / 3.0
BETA_WEAK = 0.40
SIGMA_VORTEX = 0.15

# Shared horizontal canvas parity with Figures 6-11 (FIG_W = 8.0 in, LOG_W = 10.0 -> FS = 0.80)
FIG_W = 8.0
LOG_W = 10.0
FS = FIG_W / LOG_W  # 0.80

LOG_H_FIELDS = 6.94
FIG_H_FIELDS = LOG_H_FIELDS * FS  # 5.552 in -> 1666 px @ 300 dpi

LOG_H_ANALYSIS = 4.48
FIG_H_ANALYSIS = LOG_H_ANALYSIS * FS  # 3.584 in -> 1075 px @ 300 dpi


def fs(pt: float) -> float:
    """Scale Figures 6-11 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 6-11 linewidth to physical canvas."""
    return width * FS


# Unified Figures 6-11 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"

COLOR_UNIFORM = "#64748B"     # Slate gray (A_v = 0 & Panel D badge)
COLOR_PARABOLIC = "#438DCB"   # Blue (Panel A badge & beta = 0.4 curve)
COLOR_TEAL = "#0F766E"        # Deep teal trajectory (high contrast over pale blue u_y)
COLOR_GEN_SYM = "#22978B"     # Article teal (A_v = 0.30 & Panel B badge)
COLOR_ASYMMETRIC = "#9060B4"  # Purple (A_v = 0.15 & Panel C badge)
COLOR_HEADING = "#C93B2B"     # Crimson red heading arrows (Figures 3-10)
COLOR_STREAM = "#475569"      # Muted slate streamlines

# Soft diverging colormap for signed transverse velocity u_y in [-2.0, +2.0] m/s
UY_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "uy_diverging",
    [
        (0.00, "#D96B43"),
        (0.25, "#F2B69C"),
        (0.50, "#F8FAFC"),
        (0.75, "#A6CBEB"),
        (1.00, "#3B82C4"),
    ],
)
UY_NORM = mcolors.Normalize(vmin=-2.0, vmax=2.0)

WHITE_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=BG_WHITE)]
CARD_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=CARD_BG)]


def load_and_validate_data() -> dict:
    """Load validated beta = 0.4 & beta = 2/3 sweeps and integrate Eqs. (33) for beta = 2/3."""
    t_trans_s = T_STILL / math.sqrt(1.0 + GAMMA_TRANS)
    assert abs(t_trans_s - 48.68644956) < 1e-6

    df_all = pd.read_csv(SWEEP_CSV)
    df_weak = df_all[df_all["beta_label"] == "0.4"].sort_values("amplitude").reset_index(drop=True)
    df_ref = df_all[df_all["beta_label"] == "2/3"].sort_values("amplitude").reset_index(drop=True)
    assert len(df_weak) == 7 and len(df_ref) == 7

    # Reintegrate Eqs. (33) at beta = 2/3 for A_v = 0.00, 0.15, 0.30
    trajectories: dict[float, dict] = {}
    for av in (0.00, 0.15, 0.30):
        row = df_ref[np.isclose(df_ref["amplitude"], av)].iloc[0]
        flow = SingleVortexFlow(
            beta=BETA_REF,
            amplitude=av,
            x_center=0.0,
            y_center=0.5,
            length_scale=SIGMA_VORTEX,
            background="parabolic",
        )
        th0 = math.radians(float(row["initial_heading_deg"]))
        tau_end = float(row["fastest_tau"])

        def rhs(_tau: float, state: list[float]) -> list[float]:
            X, Y, th = state
            px, py, pxx, pxy, pyy = flow.streamfunction_derivatives(X, Y)
            ct, st = math.cos(th), math.sin(th)
            dth = -pyy * ct * ct + 2.0 * pxy * st * ct - pxx * st * st
            return [py + ct, -px + st, dth]

        tau_eval = np.linspace(0.0, tau_end, 1001)
        sol = solve_ivp(rhs, (0.0, tau_end), [0.0, 0.0, th0], t_eval=tau_eval, rtol=1e-12, atol=1e-14)
        assert sol.success

        time_s = tau_eval * T_STILL
        x_m = sol.y[0] * RIVER_WIDTH
        y_m = sol.y[1] * RIVER_WIDTH
        th_rad = sol.y[2]
        th_deg = np.degrees(th_rad)
        end_err = math.hypot(float(x_m[-1]), float(y_m[-1] - RIVER_WIDTH))
        path_len = float(np.sum(np.hypot(np.diff(x_m), np.diff(y_m))))
        assert end_err < 1e-6, f"Endpoint error too large for Av={av}: {end_err:.2e} m"

        trajectories[av] = {
            "flow": flow,
            "time_s": time_s,
            "x_m": x_m,
            "y_m": y_m,
            "th_rad": th_rad,
            "th_deg": th_deg,
            "T_s": float(time_s[-1]),
            "path_len_m": path_len,
            "end_err_m": end_err,
        }
        print(
            f"[VALIDATED] beta=2/3 Av={av:.2f} | T={time_s[-1]:.2f} s | L={path_len:.2f} m | "
            f"theta=[{np.min(th_deg):.2f}, {np.max(th_deg):.2f}] deg | err={end_err:.2e} m"
        )

    assert abs(round(trajectories[0.00]["T_s"], 1) - 69.6) < 1e-9
    assert abs(round(trajectories[0.30]["T_s"], 1) - 52.4) < 1e-9
    assert abs(round(trajectories[0.30]["path_len_m"], 1) - 92.3) < 1e-9
    print(f"[VALIDATED] Panel A T = {t_trans_s:.4f} s; beta=0.4 & beta=2/3 sweeps verified.")

    return {
        "t_trans_s": t_trans_s,
        "df_weak": df_weak,
        "df_ref": df_ref,
        "trajectories": trajectories,
    }


def draw_panel_card(
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    badge_r: float,
    letter: str,
    title: str,
    subtitle: str,
    accent: str,
    tint: str,
    border: str,
) -> tuple[plt.Text, plt.Text]:
    """Draw rounded panel card + tinted header strip + circular letter badge."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.15),
            zorder=1,
        )
    )
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py + ph - hbar_h),
            pw,
            hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=tint,
            edgecolor=border,
            linewidth=lw(1.05),
            zorder=2,
        )
    )

    title_y = py + ph - 0.245
    sub_y = py + ph - 0.545
    badge_cx = px + 0.205
    ax_bg.add_patch(
        patches.Circle((badge_cx, title_y), badge_r, facecolor=accent, edgecolor="none", zorder=3)
    )
    ax_bg.text(
        badge_cx,
        title_y - 0.005,
        letter,
        fontsize=fs(12.8),
        fontweight="bold",
        color=BG_WHITE,
        ha="center",
        va="center",
        zorder=4,
    )
    t_title = ax_bg.text(
        badge_cx + badge_r + 0.075,
        title_y,
        title,
        fontsize=fs(14.8),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    t_sub = ax_bg.text(
        px + 0.11,
        sub_y,
        subtitle,
        fontsize=fs(14.5),
        style="italic",
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )
    return t_title, t_sub


def style_river_axes(ax: plt.Axes) -> None:
    """Apply clean 1:1 physical-river frame for Panels A and B."""
    ax.set_xlim(-40.0, 40.0)
    ax.set_ylim(0.0, 80.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_yticks([0, 20, 40, 60, 80])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_color(SPINE_COLOR)
        ax.spines[sp].set_linewidth(lw(1.1))
    ax.tick_params(
        axis="both",
        colors=SLATE,
        labelsize=fs(13.0),
        length=4.0 * FS,
        width=lw(1.05),
        pad=3.8 * FS,
    )
    ax.axhline(0.0, color=NAVY, linewidth=lw(2.4), zorder=6)
    ax.axhline(80.0, color=NAVY, linewidth=lw(2.4), zorder=6)


def style_plot_axes(ax: plt.Axes) -> None:
    """Apply clean Figures 6-11 scientific frame for Panels C and D."""
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.15))
    ax.spines["bottom"].set_linewidth(lw(1.15))
    ax.tick_params(
        axis="both",
        colors=SLATE,
        labelsize=fs(13.0),
        length=4.0 * FS,
        width=lw(1.05),
        pad=4.0 * FS,
    )
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.95), zorder=0)
    ax.set_axisbelow(True)


def draw_heading_arrow(ax: plt.Axes, x: float, y: float, theta_rad: float, length_m: float = 9.5) -> None:
    """Draw a crisp crimson boat-heading indicator arrow along theta(t) from (x, y)."""
    dx = length_m * math.cos(theta_rad)
    dy = length_m * math.sin(theta_rad)
    ax.scatter([x], [y], s=26.0 * (FS**1.4), color=COLOR_HEADING, edgecolor=BG_WHITE, linewidth=lw(0.9), zorder=7.5)
    ax.annotate(
        "",
        xy=(x + dx, y + dy),
        xytext=(x, y),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.28",
            color=COLOR_HEADING,
            lw=lw(2.0),
            shrinkA=0.0,
            shrinkB=0.0,
        ),
        zorder=7.6,
    )


def audit_texts(
    fig: plt.Figure,
    ax_bg: plt.Axes,
    checked_texts: list[tuple[str, plt.Text, float, float, float, float]],
    label: str,
) -> None:
    """Run automated bounding-box and overlap audit on layout text elements."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax_bg.transData.inverted()

    overlaps = 0
    out_of_bounds = 0
    boxes: list[tuple[str, float, float, float, float]] = []
    for name, txt_obj, xmin, xmax, ymin, ymax in checked_texts:
        bb = txt_obj.get_window_extent(renderer=renderer)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        boxes.append((name, x0, y0, x1, y1))
        if x0 < xmin - 0.02 or x1 > xmax + 0.02 or y0 < ymin - 0.02 or y1 > ymax + 0.02:
            print(f"[BOUNDS WARN {label}] {name}: ({x0:.2f},{y0:.2f})-({x1:.2f},{y1:.2f}) vs [{xmin:.2f},{xmax:.2f}]x[{ymin:.2f},{ymax:.2f}]")
            out_of_bounds += 1

    for i in range(len(boxes)):
        n1, a0, b0, a1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, c0, d0, c1, d1 = boxes[j]
            if a0 < c1 - 0.01 and a1 > c0 + 0.01 and b0 < d1 - 0.01 and b1 > d0 + 0.01:
                print(f"[OVERLAP WARN {label}] {n1} overlaps {n2}")
                overlaps += 1

    print(f"[AUDIT {label}] Checked {len(boxes)} layout text elements: {overlaps} overlaps, {out_of_bounds} out-of-bounds.")


def create_fields_figure(data: dict, png_path: Path = OUTPUT_FIELDS_PNG, dpi: int = 300) -> None:
    """Render Image 1 (Panels A & B + shared u_y colorbar, landscape)."""
    t_trans_s = data["t_trans_s"]
    tr30 = data["trajectories"][0.30]

    fig = plt.figure(figsize=(FIG_W, FIG_H_FIELDS), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H_FIELDS)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (exact Figures 6-11 hierarchy)
    t_main = ax_bg.text(
        5.0,
        6.70,
        "Navigation in Two-Dimensional Currents",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub = ax_bg.text(
        5.0,
        6.36,
        "Analytical and numerical applications of Zermelo's navigation equation",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 6.12, LOG_H_FIELDS))
    checked_texts.append(("Main subtitle", t_sub, 0.05, LOG_W - 0.05, 6.12, LOG_H_FIELDS))

    # 2. Panels A & B Cards
    margin_x = 0.14
    gap_x = 0.14
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.79
    cx_l = margin_x                      # 0.14
    cx_r = margin_x + card_w + gap_x     # 5.07

    hbar_h = 0.74
    badge_r = 0.132
    top_y, top_h = 0.90, 5.20  # 0.90 .. 6.10

    ta_t, ta_s = draw_panel_card(
        ax_bg, cx_l, top_y, card_w, top_h, hbar_h, badge_r,
        "A", "Transverse current", "Analytical trajectory and flow field (γ = 0.2)",
        COLOR_PARABOLIC, "#EDF5FC", "#A8CEEE",
    )
    tb_t, tb_s = draw_panel_card(
        ax_bg, cx_r, top_y, card_w, top_h, hbar_h, badge_r,
        "B", "Localized vortex", r"Computed trajectory ($\beta$ = 2/3, $A_v$ = 0.30)",
        COLOR_GEN_SYM, "#EDF7F6", "#A3D9D3",
    )
    checked_texts.append(("A title", ta_t, cx_l, cx_l + card_w, top_y + top_h - hbar_h, top_y + top_h))
    checked_texts.append(("A sub", ta_s, cx_l, cx_l + card_w, top_y + top_h - hbar_h, top_y + top_h))
    checked_texts.append(("B title", tb_t, cx_r, cx_r + card_w, top_y + top_h - hbar_h, top_y + top_h))
    checked_texts.append(("B sub", tb_s, cx_r, cx_r + card_w, top_y + top_h - hbar_h, top_y + top_h))

    # Panel A
    ax_s = 3.64
    ax_ya = top_y + 0.64  # 1.54 .. 5.18
    ax_xa = cx_l + 0.96
    ax_a = fig.add_axes([ax_xa / LOG_W, ax_ya / LOG_H_FIELDS, ax_s / LOG_W, ax_s / LOG_H_FIELDS], zorder=3)
    style_river_axes(ax_a)

    x_1d = np.linspace(-40.0, 40.0, 161)
    y_1d = np.linspace(0.0, 80.0, 161)
    xg, yg = np.meshgrid(x_1d, y_1d)
    Xg = xg / RIVER_WIDTH
    Yg = yg / RIVER_WIDTH

    ux_a = BOAT_SPEED * (-math.pi * GAMMA_TRANS * Xg * np.sin(2.0 * math.pi * Yg))
    uy_a = BOAT_SPEED * (GAMMA_TRANS * np.sin(math.pi * Yg) ** 2)

    mappable = ax_a.pcolormesh(xg, yg, uy_a, cmap=UY_CMAP, norm=UY_NORM, shading="auto", zorder=1)
    ax_a.streamplot(
        x_1d, y_1d, ux_a, uy_a,
        color=COLOR_STREAM,
        linewidth=lw(0.95),
        density=0.92,
        arrowsize=0.95 * FS,
        arrowstyle="->",
        zorder=2.5,
    )
    ax_a.plot([0.0, 0.0], [0.0, 80.0], color=COLOR_TEAL, linewidth=lw(3.2), zorder=5.5)
    for y_pos in (16.0, 40.0, 64.0):
        draw_heading_arrow(ax_a, 0.0, y_pos, 0.5 * math.pi, length_m=9.5)

    ax_a.scatter([0.0, 0.0], [0.0, 80.0], s=42.0 * (FS**1.4), color=NAVY, edgecolor=BG_WHITE, linewidth=lw(1.1), zorder=8, clip_on=False)
    ax_a.text(-2.6, 1.6, "A", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="right", va="bottom", path_effects=WHITE_HALO, zorder=8.2)
    ax_a.text(-2.6, 78.4, "B", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="right", va="top", path_effects=WHITE_HALO, zorder=8.2)

    ax_a.text(
        20.5,
        40.0,
        f"Crossing time:\n{t_trans_s:.1f} s\n(4.6 s faster\nthan still water)",
        fontsize=fs(11.4),
        fontweight="bold",
        color=COLOR_TEAL,
        ha="center",
        va="center",
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_WHITE, edgecolor="#99D5CF", linewidth=lw(1.1), alpha=0.95),
        zorder=8.5,
    )
    ax_a.set_xlabel("Longitudinal coordinate x (m)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    ax_a.set_ylabel("Transverse coordinate y (m)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)

    # Panel B (beta = 2/3, A_v = 0.30)
    ax_xb = cx_r + 0.96
    ax_b = fig.add_axes([ax_xb / LOG_W, ax_ya / LOG_H_FIELDS, ax_s / LOG_W, ax_s / LOG_H_FIELDS], zorder=3)
    style_river_axes(ax_b)

    wx_b, wy_b = tr30["flow"].velocity_grid(Xg, Yg)
    ux_b = BOAT_SPEED * wx_b
    uy_b = BOAT_SPEED * wy_b

    ax_b.pcolormesh(xg, yg, uy_b, cmap=UY_CMAP, norm=UY_NORM, shading="auto", zorder=1)
    ax_b.streamplot(
        x_1d, y_1d, ux_b, uy_b,
        color=COLOR_STREAM,
        linewidth=lw(0.95),
        density=1.05,
        arrowsize=0.95 * FS,
        arrowstyle="->",
        zorder=2.5,
    )
    ax_b.plot([0.0, 0.0], [0.0, 80.0], color=COLOR_UNIFORM, linewidth=lw(1.1), linestyle="--", alpha=0.65, zorder=3.5)
    ax_b.scatter([0.0], [40.0], s=32.0 * (FS**1.4), marker="+", color=NAVY, linewidths=lw(1.5), zorder=4.5)

    ax_b.plot(tr30["x_m"], tr30["y_m"], color=COLOR_TEAL, linewidth=lw(3.2), zorder=5.5)
    for frac in (0.10, 0.30, 0.50, 0.72, 0.90):
        idx = int(round(frac * (len(tr30["x_m"]) - 1)))
        draw_heading_arrow(ax_b, float(tr30["x_m"][idx]), float(tr30["y_m"][idx]), float(tr30["th_rad"][idx]), length_m=9.5)

    ax_b.scatter([0.0, 0.0], [0.0, 80.0], s=42.0 * (FS**1.4), color=NAVY, edgecolor=BG_WHITE, linewidth=lw(1.1), zorder=8, clip_on=False)
    ax_b.text(2.6, 1.6, "A", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="left", va="bottom", path_effects=WHITE_HALO, zorder=8.2)
    ax_b.text(3.2, 78.4, "B", fontsize=fs(13.2), fontweight="bold", color=NAVY, ha="left", va="top", path_effects=WHITE_HALO, zorder=8.2)

    ax_b.text(
        -38.0,
        76.0,
        f"Time: {tr30['T_s']:.1f} s\nLength: {tr30['path_len_m']:.1f} m\nInitial θ: {tr30['th_deg'][0]:.1f}°",
        fontsize=fs(10.8),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="top",
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(1.0), alpha=0.95),
        zorder=8.5,
    )
    ax_b.set_xlabel("Longitudinal coordinate x (m)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    ax_b.set_ylabel("Transverse coordinate y (m)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)

    # 3. Shared Horizontal Colorbar Band ([-2.0, +2.0] m/s)
    cb_x, cb_w = 2.65, 4.70
    cb_y, cb_h = 0.56, 0.16
    cax = fig.add_axes([cb_x / LOG_W, cb_y / LOG_H_FIELDS, cb_w / LOG_W, cb_h / LOG_H_FIELDS], zorder=4)
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_ticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    cb.ax.tick_params(labelsize=fs(12.6), colors=SLATE, length=3.4 * FS, width=lw(0.95), pad=2.5 * FS)
    cb.outline.set_edgecolor(SPINE_COLOR)
    cb.outline.set_linewidth(lw(0.95))
    t_cbl = ax_bg.text(
        5.0,
        0.17,
        r"Transverse current velocity $u_y$ (m/s)   [orange: opposing  |  blue: assisting]",
        fontsize=fs(13.8),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Colorbar label", t_cbl, 0.14, 9.86, 0.02, 0.54))

    audit_texts(fig, ax_bg, checked_texts, "FIELDS")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H_FIELDS * dpi)} px @ {dpi} dpi)")


def create_analysis_figure(data: dict, png_path: Path = OUTPUT_ANALYSIS_PNG, dpi: int = 300) -> None:
    """Render Image 2 (Panels C & D, no overarching title/subtitle, landscape)."""
    df_weak = data["df_weak"]
    df_ref = data["df_ref"]
    trajs = data["trajectories"]

    fig = plt.figure(figsize=(FIG_W, FIG_H_ANALYSIS), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H_ANALYSIS)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    margin_x = 0.14
    gap_x = 0.14
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.79
    cx_l = margin_x                      # 0.14
    cx_r = margin_x + card_w + gap_x     # 5.07

    hbar_h = 0.74
    badge_r = 0.132
    bot_y, bot_h = 0.12, 4.24  # 0.12 .. 4.36

    tc_t, tc_s = draw_panel_card(
        ax_bg, cx_l, bot_y, card_w, bot_h, hbar_h, badge_r,
        "C", "Evolution of the boat's heading", "Heading trajectories from Eq. (33) (β = 2/3)",
        COLOR_ASYMMETRIC, "#F5F0FA", "#D2BBE6",
    )
    td_t, td_s = draw_panel_card(
        ax_bg, cx_r, bot_y, card_w, bot_h, hbar_h, badge_r,
        "D", "Influence of circulation amplitude", "Amplitude sweeps (β = 0.4 and β = 2/3)",
        COLOR_UNIFORM, "#F1F5F9", "#CBD5E1",
    )
    checked_texts.append(("C title", tc_t, cx_l, cx_l + card_w, bot_y + bot_h - hbar_h, bot_y + bot_h))
    checked_texts.append(("C sub", tc_s, cx_l, cx_l + card_w, bot_y + bot_h - hbar_h, bot_y + bot_h))
    checked_texts.append(("D title", td_t, cx_r, cx_r + card_w, bot_y + bot_h - hbar_h, bot_y + bot_h))
    checked_texts.append(("D sub", td_s, cx_r, cx_r + card_w, bot_y + bot_h - hbar_h, bot_y + bot_h))

    # Panel C (beta = 2/3; A_v = 0, 0.15, 0.30)
    ax_xc = cx_l + 0.90  # 1.04
    ax_yc = bot_y + 0.62  # 0.74
    ax_wc = 3.68
    ax_hc = 2.66
    ax_c = fig.add_axes([ax_xc / LOG_W, ax_yc / LOG_H_ANALYSIS, ax_wc / LOG_W, ax_hc / LOG_H_ANALYSIS], zorder=3)
    style_plot_axes(ax_c)

    ax_c.set_xlim(0.0, 74.0)
    ax_c.set_ylim(88.0, 173.0)
    ax_c.set_xticks([0, 15, 30, 45, 60, 75])
    ax_c.set_yticks([90, 110, 130, 150, 170])
    ax_c.set_yticklabels(["90°", "110°", "130°", "150°", "170°"])
    ax_c.axhline(90.0, color=COLOR_UNIFORM, linewidth=lw(1.15), linestyle=":", alpha=0.80, zorder=1.5)

    curve_specs = [
        (0.00, r"$A_v = 0$ (no vortex)", COLOR_UNIFORM, "--", 2.1),
        (0.15, r"$A_v = 0.15$", COLOR_ASYMMETRIC, "-", 2.3),
        (0.30, r"$A_v = 0.30$", COLOR_GEN_SYM, "-", 2.6),
    ]
    for av, lbl, col, ls, lwidth in curve_specs:
        tr = trajs[av]
        ax_c.plot(tr["time_s"], tr["th_deg"], color=col, linestyle=ls, linewidth=lw(lwidth), label=lbl, zorder=4.0)
        ax_c.scatter([tr["time_s"][-1]], [tr["th_deg"][-1]], s=28.0 * (FS**1.4), color=col, edgecolor=BG_WHITE, linewidth=lw(0.8), zorder=4.5)

    leg_c = ax_c.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.05),
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=CARD_BORDER,
        framealpha=0.96,
        fontsize=fs(12.6),
        handlelength=1.75,
        borderpad=0.36,
        labelspacing=0.26,
    )
    leg_c.get_frame().set_linewidth(lw(0.9))

    ax_c.set_xlabel("Time t (s)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    ax_c.set_ylabel("Boat heading θ (°)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)

    # Panel D (beta = 0.4 and beta = 2/3 across A_v in [0, 0.30])
    ax_xd = cx_r + 0.90  # 5.97
    ax_d = fig.add_axes([ax_xd / LOG_W, ax_yc / LOG_H_ANALYSIS, ax_wc / LOG_W, ax_hc / LOG_H_ANALYSIS], zorder=3)
    style_plot_axes(ax_d)

    ax_d.set_xlim(-0.018, 0.328)
    ax_d.set_ylim(40.5, 74.5)
    ax_d.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax_d.set_yticks([45, 50, 55, 60, 65, 70])

    ax_d.axhspan(40.5, T_STILL, facecolor=COLOR_GEN_SYM, alpha=0.09, zorder=1.0)
    ax_d.axhline(T_STILL, color="#D97706", linewidth=lw(1.5), linestyle="--", alpha=0.90, zorder=2.2)
    ax_d.text(
        -0.006,
        T_STILL - 1.3,
        "Still water\n(53.3 s)",
        fontsize=fs(11.4),
        fontweight="bold",
        color="#B45309",
        ha="left",
        va="top",
        linespacing=1.12,
        zorder=4.5,
    )

    # Lower curve: beta = 0.4 (blue)
    avs_w = df_weak["amplitude"].to_numpy(dtype=float)
    ts_w = df_weak["fastest_time_s"].to_numpy(dtype=float)
    ax_d.plot(avs_w, ts_w, color=COLOR_PARABOLIC, linewidth=lw(2.0), linestyle="-", zorder=3.4)
    ax_d.scatter(avs_w, ts_w, s=26.0 * (FS**1.4), color=BG_WHITE, edgecolor=COLOR_PARABOLIC, linewidth=lw(1.5), zorder=3.9)
    # Endpoints highlighted for beta = 0.4
    ax_d.scatter([avs_w[0], avs_w[-1]], [ts_w[0], ts_w[-1]], s=46.0 * (FS**1.4), color=COLOR_PARABOLIC, edgecolor=BG_WHITE, linewidth=lw(1.0), zorder=4.4)
    ax_d.text(0.010, ts_w[0] + 1.8, f"{ts_w[0]:.1f} s", fontsize=fs(11.4), fontweight="bold", color=COLOR_PARABOLIC, ha="left", va="bottom", path_effects=CARD_HALO, zorder=5.2)
    ax_d.text(0.302, ts_w[-1] - 2.0, f"{ts_w[-1]:.1f} s", fontsize=fs(11.4), fontweight="bold", color=COLOR_PARABOLIC, ha="right", va="top", path_effects=CARD_HALO, zorder=5.2)
    ax_d.text(0.185, 45.2, "β = 0.4", fontsize=fs(11.8), fontweight="bold", color=COLOR_PARABOLIC, ha="center", va="center", path_effects=CARD_HALO, zorder=5.2)

    # Upper curve: beta = 2/3 (dark slate line + Panel C highlight colors)
    avs_r = df_ref["amplitude"].to_numpy(dtype=float)
    ts_r = df_ref["fastest_time_s"].to_numpy(dtype=float)
    ax_d.plot(avs_r, ts_r, color=SLATE, linewidth=lw(2.0), zorder=3.6)
    ax_d.scatter(avs_r, ts_r, s=26.0 * (FS**1.4), color=BG_WHITE, edgecolor=SLATE, linewidth=lw(1.5), zorder=4.0)
    ax_d.text(0.250, 60.4, "β = 2/3", fontsize=fs(11.8), fontweight="bold", color=NAVY, ha="center", va="center", path_effects=CARD_HALO, zorder=5.2)

    highlights_ref = [
        (0.00, COLOR_UNIFORM, (0.012, 2.0), "left"),
        (0.15, COLOR_ASYMMETRIC, (0.008, 2.5), "left"),
        (0.30, COLOR_GEN_SYM, (0.004, 2.8), "right"),
    ]
    for av_h, col_h, (dx_l, dy_l), ha_l in highlights_ref:
        t_h = float(df_ref[np.isclose(df_ref["amplitude"], av_h)]["fastest_time_s"].iloc[0])
        ax_d.scatter([av_h], [t_h], s=62.0 * (FS**1.4), color=col_h, edgecolor=BG_WHITE, linewidth=lw(1.2), zorder=5.0)
        ax_d.text(
            av_h + dx_l,
            t_h + dy_l,
            f"{t_h:.1f} s",
            fontsize=fs(11.8),
            fontweight="bold",
            color=NAVY if av_h == 0.0 else col_h,
            ha=ha_l,
            va="center",
            path_effects=CARD_HALO,
            zorder=5.5,
        )

    ax_d.set_xlabel(r"Circulation amplitude $A_v$", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    ax_d.set_ylabel("Travel time T (s)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)

    audit_texts(fig, ax_bg, checked_texts, "ANALYSIS")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H_ANALYSIS * dpi)} px @ {dpi} dpi)")


def main() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )
    data = load_and_validate_data()
    create_fields_figure(data)
    create_analysis_figure(data)


if __name__ == "__main__":
    main()
