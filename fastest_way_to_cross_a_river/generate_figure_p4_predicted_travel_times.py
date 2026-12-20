#!/usr/bin/env python3
"""Generate Figure P4 (three landscape PNGs): Predicted Travel Times at Pyrimont.

Produces three consecutive landscape-oriented PNGs of identical width (2400 px @ 300 dpi),
panel style, and typography for optimal display on Medium:

  1. rhone_pyrimont_predicted_travel_times_overview.png (2400 x 1380 px):
     - Main title & subtitle
     - Panel A: Measurement sections (PY13 & PY17, ~172 m apart, schematic matching
       Pobanz et al. 2011) and table of all six experimental flow conditions (S3, S1,
       S4, S2, S4Bis, S2Bis) with colorblind-safe session colors.

  2. rhone_pyrimont_predicted_travel_times_strategies.png (2400 x 1637 px):
     - No overarching title/subtitle (follows directly under image 1)
     - Panel B: Section PY13 — Normalized travel times T/T_0 across Low, Intermediate,
       and High discharge conditions with actual travel times in seconds
     - Panel C: Section PY17 — Same layout and vertical scale (0-2.25)
     - Shared bottom legend + prominent bar-label note

  3. rhone_pyrimont_predicted_travel_times_accuracy.png (2400 x 1332 px):
     - No overarching title/subtitle (follows directly under image 2)
     - Panel D: Horizontal log-scale dot plot of absolute minimum travel time errors
       |Delta T| (s) across all 12 configurations, with markers colored by the 6 flow
       conditions (matching Panel A), circles = PY13, diamonds = PY17, established model
       colors on row names, max finite errors labeled, and explicit red callout for the
       Uniform model's 2 false unreachable predictions at S2Bis (432.8 m^3/s).

Reuses the exact typography, font-size hierarchy (18.2 / 15.6 / 14.8 / 14.5 / 13.2 /
13.0), rounded card language, circular badges, and color palette of Figures 6-12 & P3
(FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd

# Paths & Phase 3 empirical datasets
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
OUTPUT_OVERVIEW_PNG = IMAGES_DIR / "rhone_pyrimont_predicted_travel_times_overview.png"
OUTPUT_STRATEGIES_PNG = IMAGES_DIR / "rhone_pyrimont_predicted_travel_times_strategies.png"
OUTPUT_ACCURACY_PNG = IMAGES_DIR / "rhone_pyrimont_predicted_travel_times_accuracy.png"

REGIMES_CSV = BASE_DIR / "outputs" / "phase3" / "empirical" / "empirical_navigation_regimes.csv"
COMPARISON_CSV = BASE_DIR / "outputs" / "phase3" / "empirical" / "matched_mean_model_comparison.csv"

RECON_ID = "E1_linear_bank_zero"
BOAT_SPEED = 1.5  # m/s

# Canvas & Figures 6-12 exact scaling parity (FIG_W = 8.0 in, LOG_W = 10.0 -> FS = 0.80)
FIG_W = 8.0
LOG_W = 10.0
FS = FIG_W / LOG_W  # 0.80

LOG_H_A = 5.05
FIG_H_A = LOG_H_A * FS    # 4.04 in -> 1212 px @ 300 dpi

LOG_H_BC = 7.16
FIG_H_BC = LOG_H_BC * FS  # 5.728 in -> 1718 px @ 300 dpi

LOG_H_D = 5.55
FIG_H_D = LOG_H_D * FS    # 4.44 in -> 1332 px @ 300 dpi


def fs(pt: float) -> float:
    """Scale Figures 6-12 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 6-12 linewidth to physical canvas."""
    return width * FS


def tint_color(hex_color: str, weight: float = 0.24) -> tuple[float, float, float]:
    """Blend hex_color with white (weight in [0, 1] of original color)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return (1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b)


# Unified Figures 6-12 & P3 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"

COLOR_UNIFORM = "#64748B"     # Slate gray (Constant heading & Uniform model)
COLOR_PARABOLIC = "#438DCB"   # Blue (PY13, Straight hatched & Parabolic model)
COLOR_GEN_SYM = "#22978B"     # Teal (PY17, Optimized crossing & Gen. symmetric model)
COLOR_ASYMMETRIC = "#9060B4"  # Purple (Asymmetric model & Panel D badge)
COLOR_BANK = "#E5A342"        # Warm amber contrasting bank-travel segment
COLOR_BANK_EDGE = "#B45309"   # Deep amber border for bank-travel segment
COLOR_IMPOSSIBLE = "#C93B2B"  # Crimson red impossible / false unreachable

CARD_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=CARD_BG)]

# Six experimental sessions (colorblind-safe Okabe-Ito palette shared across Panel A & Panel D)
SESSIONS = [
    {"id": "S3", "discharge": 117.9, "color": "#0072B2", "selected": True},
    {"id": "S1", "discharge": 220.7, "color": "#E69F00", "selected": True},
    {"id": "S4", "discharge": 227.8, "color": "#CC79A7", "selected": False},
    {"id": "S2", "discharge": 331.7, "color": "#009E73", "selected": False},
    {"id": "S4Bis", "discharge": 332.3, "color": "#D55E00", "selected": False},
    {"id": "S2Bis", "discharge": 432.8, "color": "#334155", "selected": True},
]
SESSION_COLOR = {s["id"]: s["color"] for s in SESSIONS}

STAGES = [
    {"stage": "S3", "label": "Low\ndischarge", "q_label": "(118 m³/s)"},
    {"stage": "S1", "label": "Intermediate\ndischarge", "q_label": "(221 m³/s)"},
    {"stage": "S2Bis", "label": "High\ndischarge", "q_label": "(433 m³/s)"},
]

MODELS_D = [
    {"id": "M1_uniform", "label": "Uniform", "color": "#475569", "exp_max": 95.46, "exp_finite": 10},
    {"id": "M2_parabolic", "label": "Parabolic", "color": COLOR_PARABOLIC, "exp_max": 1.37, "exp_finite": 12},
    {"id": "M3_generalized", "label": "Generalized\nsymmetric", "color": COLOR_GEN_SYM, "exp_max": 0.73, "exp_finite": 12},
    {"id": "M3b_stage_beta", "label": "Asymmetric", "color": COLOR_ASYMMETRIC, "exp_max": 0.33, "exp_finite": 12},
]


def load_and_validate_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate all 6 empirical regimes (Panels B & C) and 48 model comparisons (Panel D)."""
    df_r = pd.read_csv(REGIMES_CSV)
    sub_r = df_r[
        (df_r["reconstruction_id"] == RECON_ID)
        & np.isclose(df_r["boat_speed_m_s"], BOAT_SPEED)
        & (df_r["hydraulic_stage"].isin(["S3", "S1", "S2Bis"]))
        & (df_r["section_id"].isin(["PY13", "PY17"]))
    ].copy()
    assert len(sub_r) == 6, f"Expected 6 regime rows, got {len(sub_r)}"

    expected_opt = {
        ("PY13", "S3"): (53.1, 0.0),
        ("PY13", "S1"): (70.4, 3.3),
        ("PY13", "S2Bis"): (92.4, 36.2),
        ("PY17", "S3"): (60.1, 0.0),
        ("PY17", "S1"): (75.4, 2.9),
        ("PY17", "S2Bis"): (100.3, 37.0),
    }
    for (sec, stg), (exp_t, exp_b) in expected_opt.items():
        row = sub_r[(sub_r["section_id"] == sec) & (sub_r["hydraulic_stage"] == stg)].iloc[0]
        t_opt = float(row["optimal_time_s"])
        t_bank = float(row["boundary_arc_time_s"])
        L = float(row["navigable_width_m"])
        t0 = L / BOAT_SPEED
        assert abs(round(t_opt, 1) - exp_t) < 1e-9
        assert abs(round(t_bank, 1) - exp_b) < 1e-9
        assert abs(t_opt / t0 - float(row["optimal_normalized_time"])) < 1e-6
        if stg == "S2Bis":
            assert not bool(row["straight_feasible"]) and not bool(row["constant_heading_feasible"])

    print("[VALIDATED] All 6 PY13/PY17 navigation regimes match empirical_navigation_regimes.csv exactly.")

    df_m = pd.read_csv(COMPARISON_CSV)
    model_ids = [m["id"] for m in MODELS_D]
    sub_m = df_m[
        (df_m["reconstruction_id"] == RECON_ID)
        & np.isclose(df_m["boat_speed_m_s"], BOAT_SPEED)
        & (df_m["model_id"].isin(model_ids))
    ].copy()
    assert len(sub_m) == 48, f"Expected 48 model comparison rows, got {len(sub_m)}"

    for spec in MODELS_D:
        s = sub_m[sub_m["model_id"] == spec["id"]]
        fin = s[np.isfinite(s["delta_optimal_time_s"])]
        assert len(fin) == spec["exp_finite"]
        max_err = float(np.max(np.abs(fin["delta_optimal_time_s"].to_numpy(dtype=float))))
        assert abs(round(max_err, 2) - spec["exp_max"]) < 1e-9
        if spec["id"] == "M2_parabolic":
            assert max_err < 1.4
        if spec["id"] == "M1_uniform":
            unreach = s[s["model_optimal_status"] == "unreachable"]
            assert len(unreach) == 2 and set(unreach["hydraulic_stage"]) == {"S2Bis"}

    for (sec, stg), grp in sub_m.groupby(["section_id", "hydraulic_stage"]):
        errs = {
            r["model_id"]: abs(float(r["delta_optimal_time_s"])) if np.isfinite(r["delta_optimal_time_s"]) else math.inf
            for _, r in grp.iterrows()
        }
        assert errs["M3b_stage_beta"] == min(errs.values())

    print("[VALIDATED] All 48 analytical model predictions & S2Bis reachability flags verified.")
    return sub_r, sub_m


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
        badge_cx + badge_r + 0.08,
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


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply clean Figures 6-12 scientific axes frame and grid."""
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
    ax.grid(True, axis=grid_axis, which="major", color=GRID_COLOR, linewidth=lw(0.95), zorder=0)
    other = "x" if grid_axis == "y" else "y"
    ax.grid(False, axis=other)
    ax.set_axisbelow(True)


def audit_texts(
    fig: plt.Figure,
    ax_bg: plt.Axes,
    checked_texts: list[tuple[str, plt.Text, float, float, float, float]],
    label: str,
) -> None:
    """Run automated bounding-box and overlap audit on text elements."""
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

    print(f"[AUDIT {label}] Checked {len(boxes)} text elements: {overlaps} overlaps, {out_of_bounds} out-of-bounds.")


def create_overview_figure(png_path: Path = OUTPUT_OVERVIEW_PNG, dpi: int = 300) -> None:
    """Render Image 1: Main title + subtitle + Panel A (survey geometry & 6 flow conditions)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_A), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H_A)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (single main header, matching standalone figure)
    t_main = ax_bg.text(
        5.0,
        4.78,
        "Experimental Configurations at Pyrimont",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub = ax_bg.text(
        5.0,
        4.44,
        "Measurement sections and reference river discharges across six sessions",
        fontsize=fs(15.2),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 4.20, LOG_H_A))
    checked_texts.append(("Main subtitle", t_sub, 0.05, LOG_W - 0.05, 4.20, LOG_H_A))

    # 2. Content Card (no panel badge or redundant panel header bar)
    margin_x = 0.14
    card_w = LOG_W - 2.0 * margin_x  # 9.72
    card_y, card_h = 0.12, 4.08      # 0.12 .. 4.20
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.15),
            zorder=1,
        )
    )

    # 3. Left Half: Survey Geometry Schematic (faithful to Pobanz et al. 2011 aerial photo)
    t_lh = ax_bg.text(0.36, 3.96, "Survey geometry", fontsize=fs(13.6), fontweight="bold", color=NAVY, ha="left", va="center", zorder=5)
    checked_texts.append(("Left hdr", t_lh, margin_x, 4.90, 3.70, 4.18))

    map_x, map_y, map_w, map_h = 0.36, 0.28, 4.44, 3.48
    ax_m = fig.add_axes([map_x / LOG_W, map_y / LOG_H_A, map_w / LOG_W, map_h / LOG_H_A], zorder=3)
    ax_m.set_xlim(0.0, 10.0)
    ax_m.set_ylim(0.0, 7.8)
    ax_m.axis("off")

    # Soft sage land backdrop inside rounded frame
    ax_m.add_patch(
        patches.FancyBboxPatch(
            (0.05, 0.05),
            9.90,
            7.70,
            boxstyle="round,pad=0.0,rounding_size=0.35",
            facecolor="#EBF2E8",
            edgecolor=CARD_BORDER,
            linewidth=lw(1.1),
            zorder=1,
        )
    )

    # Gently curving/tilted Rhône channel matching the aerial photo (flowing NNE -> SSW)
    ys_ch = np.linspace(0.05, 7.75, 80)
    # Centerline shifts smoothly from x = 4.6 at top to x = 2.6 at bottom
    xc_ch = 2.45 + 0.26 * ys_ch + 0.18 * np.sin(0.45 * ys_ch)
    half_w = 1.48 - 0.015 * ys_ch
    xl_ch = xc_ch - half_w
    xr_ch = xc_ch + half_w

    poly_x = np.concatenate([xl_ch, xr_ch[::-1]])
    poly_y = np.concatenate([ys_ch, ys_ch[::-1]])
    ax_m.fill(poly_x, poly_y, facecolor="#B9D7EC", edgecolor="none", zorder=2)
    ax_m.plot(xl_ch, ys_ch, color="#5582A3", linewidth=lw(1.4), zorder=2.5)
    ax_m.plot(xr_ch, ys_ch, color="#5582A3", linewidth=lw(1.4), zorder=2.5)

    def bank_endpoints(y_mid: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return (right_bank_pt, left_bank_pt) perpendicular to the tilted channel at y_mid."""
        idx = int(np.argmin(np.abs(ys_ch - y_mid)))
        xc = float(xc_ch[idx])
        hw = float(half_w[idx])
        # Channel tilts ~16 deg clockwise from vertical -> transverse line tilts ~16 deg down-right
        dx_t = hw * math.cos(math.radians(16.0))
        dy_t = -hw * math.sin(math.radians(16.0))
        return (xc - dx_t, y_mid - dy_t), (xc + dx_t, y_mid + dy_t)

    # Other 5 surveyed cross-sections (PY10, PY12, PY14, PY15, PY16) in subtle gray
    for sec_name, y_pos in [("PY10", 6.45), ("PY12", 5.55), ("PY14", 4.18), ("PY15", 3.48), ("PY16", 2.78)]:
        p0, p1 = bank_endpoints(y_pos)
        ax_m.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#94A3B8", linewidth=lw(1.15), linestyle="--", alpha=0.80, zorder=3.0)

    # PY13 (bold blue) & PY17 (bold teal)
    p13_0, p13_1 = bank_endpoints(4.88)
    ax_m.plot([p13_0[0], p13_1[0]], [p13_0[1], p13_1[1]], color=BG_WHITE, linewidth=lw(4.6), solid_capstyle="round", zorder=3.8)
    ax_m.plot([p13_0[0], p13_1[0]], [p13_0[1], p13_1[1]], color=COLOR_PARABOLIC, linewidth=lw(2.8), solid_capstyle="round", zorder=4.0)
    ax_m.scatter([p13_0[0], p13_1[0]], [p13_0[1], p13_1[1]], s=28.0 * (FS**1.4), color=COLOR_PARABOLIC, edgecolor=BG_WHITE, linewidth=lw(0.8), zorder=4.5)
    ax_m.text(p13_1[0] + 0.35, p13_1[1] + 0.05, "PY13", fontsize=fs(13.2), fontweight="bold", color=COLOR_PARABOLIC, ha="left", va="center", zorder=5)

    p17_0, p17_1 = bank_endpoints(2.08)
    ax_m.plot([p17_0[0], p17_1[0]], [p17_0[1], p17_1[1]], color=BG_WHITE, linewidth=lw(4.6), solid_capstyle="round", zorder=3.8)
    ax_m.plot([p17_0[0], p17_1[0]], [p17_0[1], p17_1[1]], color=COLOR_GEN_SYM, linewidth=lw(2.8), solid_capstyle="round", zorder=4.0)
    ax_m.scatter([p17_0[0], p17_1[0]], [p17_0[1], p17_1[1]], s=28.0 * (FS**1.4), color=COLOR_GEN_SYM, edgecolor=BG_WHITE, linewidth=lw(0.8), zorder=4.5)
    ax_m.text(p17_1[0] + 0.35, p17_1[1] + 0.05, "PY17", fontsize=fs(13.2), fontweight="bold", color=COLOR_GEN_SYM, ha="left", va="center", zorder=5)

    # Separation arrow & ≈ 172 m pill between PY13 and PY17
    sep_x = 7.45
    ax_m.annotate(
        "",
        xy=(sep_x, p13_1[1] - 0.15),
        xytext=(sep_x, p17_1[1] + 0.25),
        arrowprops=dict(arrowstyle="<->", color=MUTED_SLATE, lw=lw(1.3), linestyle="--"),
        zorder=4.2,
    )
    ax_m.text(
        sep_x,
        0.5 * (p13_1[1] + p17_1[1]) + 0.05,
        "≈ 172 m",
        fontsize=fs(11.8),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=lw(1.0)),
        zorder=5.0,
    )

    # Downstream arrow & label near top of channel
    ax_m.annotate(
        "",
        xy=(4.15, 6.25),
        xytext=(4.42, 7.35),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color="#2B5B7E", lw=lw(2.1)),
        zorder=4.5,
    )
    ax_m.text(6.05, 7.05, "Downstream", fontsize=fs(12.2), fontweight="bold", color="#2B5B7E", ha="left", va="center", zorder=5)
    ax_m.plot([6.05, 6.75], [6.22, 6.22], color="#94A3B8", linewidth=lw(1.4), linestyle="--", zorder=4.5)
    ax_m.text(6.90, 6.22, "Other sections", fontsize=fs(11.6), style="italic", color=MUTED_SLATE, ha="left", va="center", zorder=5)

    # Pyrimont bridge immediately downstream of PY17
    pb0, pb1 = bank_endpoints(1.08)
    ax_m.plot([pb0[0] - 0.45, pb1[0] + 0.55], [pb0[1] + 0.12, pb1[1] - 0.16], color="#6B5E4E", linewidth=lw(5.2), solid_capstyle="butt", zorder=4.2)
    ax_m.plot([pb0[0] - 0.45, pb1[0] + 0.55], [pb0[1] + 0.12, pb1[1] - 0.16], color="#E5DCCB", linewidth=lw(3.0), solid_capstyle="butt", zorder=4.4)
    ax_m.text(pb1[0] + 0.80, pb1[1] - 0.08, "Pyrimont\nbridge", fontsize=fs(11.8), fontweight="bold", color=SLATE, ha="left", va="center", linespacing=1.08, zorder=5)

    # Scale note in bottom-left
    ax_m.text(
        0.28,
        0.18,
        "Not to scale",
        fontsize=fs(13.0),
        style="italic",
        color=SLATE,
        ha="left",
        va="bottom",
        zorder=5,
    )

    # 4. Right Half: Experimental Flow Conditions Table
    rx0, rx1 = 5.10, 9.62
    t_rh = ax_bg.text(rx0, 3.96, "Experimental flow conditions", fontsize=fs(13.6), fontweight="bold", color=NAVY, ha="left", va="center", zorder=5)
    checked_texts.append(("Right hdr", t_rh, 4.95, 9.80, 3.70, 4.18))

    # White table container
    tbl_y, tbl_h = 1.18, 2.58
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (rx0, tbl_y),
            rx1 - rx0,
            tbl_h,
            boxstyle="round,pad=0.0,rounding_size=0.07",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.05),
            zorder=2.5,
        )
    )

    hdr_ty = tbl_y + tbl_h - 0.24
    ax_bg.text(rx0 + 0.20, hdr_ty, "Session", fontsize=fs(12.2), fontweight="bold", color=MUTED_SLATE, ha="left", va="center", zorder=4)
    ax_bg.text(rx1 - 0.20, hdr_ty, "Reference discharge (m³/s)", fontsize=fs(12.2), fontweight="bold", color=MUTED_SLATE, ha="right", va="center", zorder=4)
    ax_bg.plot([rx0 + 0.14, rx1 - 0.14], [hdr_ty - 0.18, hdr_ty - 0.18], color=CARD_BORDER, linewidth=lw(1.0), zorder=3.5)

    row_top = hdr_ty - 0.38
    row_step = 0.345
    for idx, sess in enumerate(SESSIONS):
        ry = row_top - idx * row_step
        if idx > 0:
            ax_bg.plot([rx0 + 0.14, rx1 - 0.14], [ry + 0.17, ry + 0.17], color=GRID_COLOR, linewidth=lw(0.75), zorder=3.2)
        ax_bg.scatter([rx0 + 0.28], [ry], s=58.0 * (FS**1.4), color=sess["color"], edgecolor=BG_WHITE, linewidth=lw(0.8), zorder=4.5)
        wt = "bold" if sess["selected"] else "normal"
        col_txt = NAVY if sess["selected"] else SLATE
        t_sn = ax_bg.text(rx0 + 0.50, ry, sess["id"], fontsize=fs(12.6), fontweight=wt, color=col_txt, ha="left", va="center", zorder=4.5)
        t_sq = ax_bg.text(rx1 - 0.20, ry, f"{sess['discharge']:.1f}", fontsize=fs(12.6), fontweight=wt, color=col_txt, ha="right", va="center", zorder=4.5)
        checked_texts.append((f"S_n_{sess['id']}", t_sn, rx0, rx1, tbl_y, tbl_y + tbl_h))
        checked_texts.append((f"S_q_{sess['id']}", t_sq, rx0, rx1, tbl_y, tbl_y + tbl_h))

    # Explanatory note + 2 x 6 = 12 summary pill below table
    t_expl = ax_bg.text(
        0.5 * (rx0 + rx1),
        0.92,
        "Bold: three conditions selected for Figure P4.2",
        fontsize=fs(13.4),
        style="italic",
        color=SLATE,
        ha="center",
        va="center",
        zorder=4.5,
    )
    checked_texts.append(("Tbl expl", t_expl, rx0 - 0.08, rx1 + 0.08, 0.16, 1.16))

    pill_y, pill_h = 0.26, 0.46
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (rx0, pill_y),
            rx1 - rx0,
            pill_h,
            boxstyle="round,pad=0.0,rounding_size=0.07",
            facecolor="#EAF1F8",
            edgecolor="#B6CCE2",
            linewidth=lw(1.0),
            zorder=3.0,
        )
    )
    t_pill = ax_bg.text(
        0.5 * (rx0 + rx1),
        pill_y + 0.5 * pill_h,
        "2 sections × 6 sessions = 12 configurations",
        fontsize=fs(13.0),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=4.5,
    )
    checked_texts.append(("Summary pill", t_pill, rx0, rx1, pill_y, pill_y + pill_h))

    audit_texts(fig, ax_bg, checked_texts, "OVERVIEW")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H_A * dpi)} px @ {dpi} dpi)")


def plot_strategy_panel(
    ax: plt.Axes,
    ax_bg: plt.Axes,
    df_sec: pd.DataFrame,
    ax_x: float,
    ax_y: float,
    ax_w: float,
    ax_h: float,
    card_y: float,
    sec_tag: str,
    checked_texts: list[tuple[str, plt.Text, float, float, float, float]],
) -> None:
    """Render grouped & stacked normalized travel-time bars for one measurement section."""
    style_axes(ax, grid_axis="y")
    ax.set_xlim(0.0, ax_w)
    ax.set_ylim(0.0, 2.25)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])

    ax.axhline(1.0, color=COLOR_UNIFORM, linewidth=lw(1.45), linestyle=(0, (5.5, 3.2)), alpha=0.85, zorder=2.2)

    bar_w = 0.32
    bar_gap = 0.055
    group_w = 3.0 * bar_w + 2.0 * bar_gap  # 1.07
    group_gap = 0.24
    total_w = 3.0 * group_w + 2.0 * group_gap  # 3.69
    start_x = 0.5 * (ax_w - total_w)  # 0.065

    group_centers: list[float] = []
    for g_idx, stg_info in enumerate(STAGES):
        gx0 = start_x + g_idx * (group_w + group_gap)
        g_center = gx0 + 0.5 * group_w
        group_centers.append(g_center)

        if g_idx > 0:
            sep_x = gx0 - 0.5 * group_gap
            ax.axvline(sep_x, color=CARD_BORDER, linewidth=lw(1.0), linestyle="-", alpha=0.75, zorder=1.2)

        row = df_sec[df_sec["hydraulic_stage"] == stg_info["stage"]].iloc[0]
        L = float(row["navigable_width_m"])
        beta_v = float(row["beta"])
        t0 = L / BOAT_SPEED

        t_str = float(row["straight_time_s"]) if bool(row["straight_feasible"]) else math.inf
        t_con = float(row["constant_heading_time_s"]) if bool(row["constant_heading_feasible"]) else math.inf
        t_opt = float(row["optimal_time_s"])
        t_bank = float(row["boundary_arc_time_s"])
        t_cross = t_opt - t_bank

        bx_str = gx0
        bx_con = gx0 + (bar_w + bar_gap)
        bx_opt = gx0 + 2.0 * (bar_w + bar_gap)

        if math.isfinite(t_str):
            h_str = t_str / t0
            ax.add_patch(
                patches.Rectangle(
                    (bx_str, 0.0), bar_w, h_str,
                    facecolor=tint_color(COLOR_PARABOLIC, 0.22),
                    edgecolor=COLOR_PARABOLIC, linewidth=lw(1.15), hatch="///", zorder=3.5,
                )
            )
            t_s_lbl = ax.text(
                bx_str + 0.5 * bar_w, h_str + 0.045, f"{t_str:.1f}",
                fontsize=fs(10.0), fontweight="normal", color=COLOR_PARABOLIC,
                ha="center", va="bottom", path_effects=CARD_HALO, zorder=5.0,
            )
            checked_texts.append((f"{sec_tag}_{stg_info['stage']}_str", t_s_lbl, ax_x + gx0 - 0.12, ax_x + gx0 + group_w + 0.12, ax_y, ax_y + ax_h))
        else:
            cx = bx_str + 0.5 * bar_w
            ax.scatter([cx], [0.14], marker="x", s=46.0 * (FS**1.4), color=COLOR_IMPOSSIBLE, linewidths=lw(2.1), zorder=5.2)
            ax.text(cx, 0.27, "∞", fontsize=fs(14.0), fontweight="bold", color=COLOR_IMPOSSIBLE, ha="center", va="bottom", path_effects=CARD_HALO, zorder=5.3)

        if math.isfinite(t_con):
            h_con = t_con / t0
            ax.add_patch(
                patches.Rectangle(
                    (bx_con, 0.0), bar_w, h_con,
                    facecolor=COLOR_UNIFORM, edgecolor=COLOR_UNIFORM, linewidth=lw(1.05), zorder=3.5,
                )
            )
            t_c_lbl = ax.text(
                bx_con + 0.5 * bar_w, h_con + 0.045, f"{t_con:.1f}",
                fontsize=fs(10.0), fontweight="normal", color=SLATE,
                ha="center", va="bottom", path_effects=CARD_HALO, zorder=5.0,
            )
            checked_texts.append((f"{sec_tag}_{stg_info['stage']}_con", t_c_lbl, ax_x + gx0 - 0.12, ax_x + gx0 + group_w + 0.12, ax_y, ax_y + ax_h))
        else:
            cx = bx_con + 0.5 * bar_w
            ax.scatter([cx], [0.14], marker="x", s=46.0 * (FS**1.4), color=COLOR_IMPOSSIBLE, linewidths=lw(2.1), zorder=5.2)
            ax.text(cx, 0.27, "∞", fontsize=fs(14.0), fontweight="bold", color=COLOR_IMPOSSIBLE, ha="center", va="bottom", path_effects=CARD_HALO, zorder=5.3)

        h_cross = t_cross / t0
        h_bank = t_bank / t0
        h_opt = t_opt / t0
        ax.add_patch(
            patches.Rectangle(
                (bx_opt, 0.0), bar_w, h_cross,
                facecolor=COLOR_GEN_SYM, edgecolor=COLOR_GEN_SYM, linewidth=lw(1.05), zorder=3.5,
            )
        )
        if t_bank > 1e-6:
            ax.add_patch(
                patches.Rectangle(
                    (bx_opt, h_cross), bar_w, h_bank,
                    facecolor=COLOR_BANK, edgecolor=COLOR_BANK_EDGE, linewidth=lw(1.0), zorder=3.6,
                )
            )
            ax.plot([bx_opt + 0.01, bx_opt + bar_w - 0.01], [h_cross, h_cross], color=BG_WHITE, linewidth=lw(1.15), zorder=3.8)

        t_o_lbl = ax.text(
            bx_opt + 0.5 * bar_w, h_opt + 0.045, f"{t_opt:.1f}",
            fontsize=fs(10.6), fontweight="bold", color="#0F766E",
            ha="center", va="bottom", path_effects=CARD_HALO, zorder=5.2,
        )
        checked_texts.append((f"{sec_tag}_{stg_info['stage']}_opt", t_o_lbl, ax_x + gx0 - 0.12, ax_x + gx0 + group_w + 0.14, ax_y, ax_y + ax_h))

        if stg_info["stage"] == "S2Bis":
            ax.text(
                bx_opt + 0.5 * bar_w, h_cross + 0.5 * h_bank, f"{t_bank:.1f}",
                fontsize=fs(9.6), fontweight="bold", color=NAVY, ha="center", va="center", zorder=5.2,
            )

        grp_cx = ax_x + g_center
        g_xmin = ax_x + gx0 - 0.14
        g_xmax = ax_x + gx0 + group_w + 0.14
        t_g1a = ax_bg.text(
            grp_cx, ax_y - 0.30, stg_info["label"],
            fontsize=fs(12.6), fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.06, zorder=5,
        )
        t_g1b = ax_bg.text(
            grp_cx, ax_y - 0.72, stg_info["q_label"],
            fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="center", va="center", zorder=5,
        )
        t_g2 = ax_bg.text(
            grp_cx, ax_y - 1.12, f"β = {beta_v:.3f}",
            fontsize=fs(12.4), fontweight="bold", color=SLATE, ha="center", va="center", zorder=5,
        )
        t_g3 = ax_bg.text(
            grp_cx, ax_y - 1.54, f"L = {L:.1f} m\nT₀ = {t0:.1f} s",
            fontsize=fs(12.0), fontweight="normal", color=SLATE, ha="center", va="center", linespacing=1.16, zorder=5,
        )
        checked_texts.append((f"{sec_tag}_g1a_{stg_info['stage']}", t_g1a, g_xmin, g_xmax, card_y + 0.03, ax_y))
        checked_texts.append((f"{sec_tag}_g1b_{stg_info['stage']}", t_g1b, g_xmin, g_xmax, card_y + 0.03, ax_y))
        checked_texts.append((f"{sec_tag}_g2_{stg_info['stage']}", t_g2, g_xmin, g_xmax, card_y + 0.03, ax_y))
        checked_texts.append((f"{sec_tag}_g3_{stg_info['stage']}", t_g3, g_xmin, g_xmax, card_y + 0.03, ax_y))

    gx0_high = start_x + 2.0 * (group_w + group_gap)
    still_cx = gx0_high + bar_w + 0.5 * bar_gap - 0.05
    ax.text(
        still_cx, 1.06, "Still water",
        fontsize=fs(9.4), fontweight="bold", style="italic", color=MUTED_SLATE,
        ha="center", va="bottom", path_effects=CARD_HALO, zorder=4.5,
    )

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["", "", ""])
    yl = ax.set_ylabel("Normalized travel time T/T₀", fontsize=fs(13.0), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    checked_texts.append((f"{sec_tag}_ylabel", yl, ax_x - 0.90, ax_x, card_y + 0.05, ax_y + ax_h + 0.15))


def create_strategies_figure(df_r: pd.DataFrame, png_path: Path = OUTPUT_STRATEGIES_PNG, dpi: int = 300) -> None:
    """Render Image 2: Panels B & C + shared bottom legend (no overarching title/subtitle)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_BC), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H_BC)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    margin_x = 0.14
    gap_x = 0.14
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.79
    cx_l = margin_x                      # 0.14
    cx_r = margin_x + card_w + gap_x     # 5.07

    hbar_h = 0.74
    badge_r = 0.132

    leg_y, leg_h = 0.10, 1.24    # 0.10 .. 1.34
    card_y, card_h = 1.46, 5.60  # 1.46 .. 7.06

    tb_t, tb_s = draw_panel_card(
        ax_bg, cx_l, card_y, card_w, card_h, hbar_h, badge_r,
        "A", "Section PY13", "Navigation strategies (V = 1.5 m/s)",
        COLOR_PARABOLIC, "#EDF5FC", "#A8CEEE",
    )
    tc_t, tc_s = draw_panel_card(
        ax_bg, cx_r, card_y, card_w, card_h, hbar_h, badge_r,
        "B", "Section PY17", "Navigation strategies (V = 1.5 m/s)",
        COLOR_GEN_SYM, "#EDF7F6", "#A3D9D3",
    )
    checked_texts.append(("B title", tb_t, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B sub", tb_s, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("C title", tc_t, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("C sub", tc_s, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))

    ax_w = 3.82
    ax_h = 2.78
    ax_y = card_y + 1.90  # 3.36 .. 6.14 (0.18 below header strip at 6.32)

    ax_xb = cx_l + 0.85
    ax_b = fig.add_axes([ax_xb / LOG_W, ax_y / LOG_H_BC, ax_w / LOG_W, ax_h / LOG_H_BC], zorder=3)
    plot_strategy_panel(ax_b, ax_bg, df_r[df_r["section_id"] == "PY13"], ax_xb, ax_y, ax_w, ax_h, card_y, "B", checked_texts)

    ax_xc = cx_r + 0.85
    ax_c = fig.add_axes([ax_xc / LOG_W, ax_y / LOG_H_BC, ax_w / LOG_W, ax_h / LOG_H_BC], zorder=3)
    plot_strategy_panel(ax_c, ax_bg, df_r[df_r["section_id"] == "PY17"], ax_xc, ax_y, ax_w, ax_h, card_y, "C", checked_texts)

    # Shared Bottom Legend Card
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

    col_xs = [margin_x + 0.24, margin_x + 3.55, margin_x + 6.72]
    row_ys = [leg_y + 0.96, leg_y + 0.59]
    sw_w, sw_h = 0.28, 0.17

    x0, y0 = col_xs[0], row_ys[0]
    ax_bg.add_patch(patches.Rectangle((x0, y0 - 0.5 * sw_h), sw_w, sw_h, facecolor=tint_color(COLOR_PARABOLIC, 0.22), edgecolor=COLOR_PARABOLIC, linewidth=lw(1.1), hatch="///", zorder=4))
    t_l1 = ax_bg.text(x0 + sw_w + 0.11, y0, "Straight trajectory", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x0, y0 = col_xs[1], row_ys[0]
    ax_bg.add_patch(patches.Rectangle((x0, y0 - 0.5 * sw_h), sw_w, sw_h, facecolor=COLOR_UNIFORM, edgecolor=COLOR_UNIFORM, linewidth=lw(1.0), zorder=4))
    t_l2 = ax_bg.text(x0 + sw_w + 0.11, y0, "Constant heading", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x0, y0 = col_xs[2], row_ys[0]
    ax_bg.add_patch(patches.Rectangle((x0, y0 - 0.5 * sw_h), sw_w, sw_h, facecolor=COLOR_GEN_SYM, edgecolor=COLOR_GEN_SYM, linewidth=lw(1.0), zorder=4))
    t_l3 = ax_bg.text(x0 + sw_w + 0.11, y0, "Optimized heading", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x0, y0 = col_xs[0], row_ys[1]
    ax_bg.add_patch(patches.Rectangle((x0, y0 - 0.5 * sw_h), sw_w, sw_h, facecolor=COLOR_BANK, edgecolor=COLOR_BANK_EDGE, linewidth=lw(1.0), zorder=4))
    t_l4 = ax_bg.text(x0 + sw_w + 0.11, y0, "Upstream bank travel", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x0, y0 = col_xs[1], row_ys[1]
    ax_bg.plot([x0, x0 + sw_w], [y0, y0], color=COLOR_UNIFORM, linestyle=(0, (5.5, 3.2)), linewidth=lw(1.8), zorder=4)
    t_l5 = ax_bg.text(x0 + sw_w + 0.11, y0, "Still water (T/T₀ = 1)", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    x0, y0 = col_xs[2], row_ys[1]
    ax_bg.scatter([x0 + 0.05], [y0], marker="x", s=36.0 * (FS**1.4), color=COLOR_IMPOSSIBLE, linewidths=lw(1.9), zorder=4.5)
    ax_bg.text(x0 + 0.21, y0 - 0.005, "∞", fontsize=fs(13.8), fontweight="bold", color=COLOR_IMPOSSIBLE, ha="center", va="center", zorder=4.5)
    t_l6 = ax_bg.text(x0 + sw_w + 0.11, y0, "Impossible crossing", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    t_note = ax_bg.text(
        5.0, leg_y + 0.21, "Bar labels: travel times in seconds",
        fontsize=fs(13.2), fontweight="bold", color="#1E3A5F", ha="center", va="center", zorder=4,
    )
    for nm, tobj in [("L1", t_l1), ("L2", t_l2), ("L3", t_l3), ("L4", t_l4), ("L5", t_l5), ("L6", t_l6), ("L_note", t_note)]:
        checked_texts.append((nm, tobj, margin_x, LOG_W - margin_x, leg_y, leg_y + leg_h))

    audit_texts(fig, ax_bg, checked_texts, "STRATEGIES")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H_BC * dpi)} px @ {dpi} dpi)")


def create_accuracy_figure(df_m: pd.DataFrame, png_path: Path = OUTPUT_ACCURACY_PNG, dpi: int = 300) -> None:
    """Render Image 3: Panel D (log-scale dot plot colored by the 6 experimental sessions)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H_D), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H_D)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    margin_x = 0.14
    card_w = LOG_W - 2.0 * margin_x  # 9.72
    card_y, card_h = 0.12, 5.31      # 0.12 .. 5.43
    hbar_h = 0.74
    badge_r = 0.132

    tc_t, tc_s = draw_panel_card(
        ax_bg, margin_x, card_y, card_w, card_h, hbar_h, badge_r,
        "C", "Agreement with reconstructed travel time estimates",
        "Comparison with reconstructed empirical velocity profiles across twelve configurations",
        COLOR_ASYMMETRIC, "#F5F0FA", "#D2BBE6",
    )
    checked_texts.append(("C title", tc_t, margin_x, margin_x + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("C sub", tc_s, margin_x, margin_x + card_w, card_y + card_h - hbar_h, card_y + card_h))

    ax_x, ax_w = 1.76, 7.92  # ends at 9.68
    ax_y, ax_h = 0.80, 3.71  # ends at 4.51
    ax = fig.add_axes([ax_x / LOG_W, ax_y / LOG_H_D, ax_w / LOG_W, ax_h / LOG_H_D], zorder=3)
    style_axes(ax, grid_axis="x")

    ax.set_xscale("log")
    ax.set_xlim(0.003, 210.0)
    ax.set_ylim(-0.55, 3.92)
    ax.set_xticks([0.01, 0.1, 1.0, 10.0, 100.0])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    row_ys = [3.0, 2.0, 1.0, 0.0]
    ax.set_yticks(row_ys)
    ax.set_yticklabels([m["label"] for m in MODELS_D], fontsize=fs(13.2), fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=6.5 * FS)
    # Apply established persistent model colors to row labels
    for tick_lbl, spec in zip(ax.get_yticklabels(), MODELS_D):
        tick_lbl.set_color(spec["color"])

    for ry in row_ys:
        ax.axhline(ry, color=GRID_COLOR, linewidth=lw(1.0), zorder=0.8)

    # Plot markers colored by the 6 experimental sessions (circles = PY13, diamonds = PY17)
    for row_idx, spec in enumerate(MODELS_D):
        ry = row_ys[row_idx]
        model_col = spec["color"]
        sub = df_m[df_m["model_id"] == spec["id"]].copy()
        fin = sub[np.isfinite(sub["delta_optimal_time_s"])].copy()
        fin["abs_err"] = np.abs(fin["delta_optimal_time_s"].to_numpy(dtype=float))

        max_idx = fin["abs_err"].idxmax()

        for sec_id, base_dy, marker in [("PY13", 0.14, "o"), ("PY17", -0.14, "D")]:
            sec_pts = fin[fin["section_id"] == sec_id].sort_values("abs_err")
            last_logx = -99.0
            toggle = 0
            for idx_row, r in sec_pts.iterrows():
                val = float(r["abs_err"])
                sess_id = str(r["hydraulic_stage"])
                pt_col = SESSION_COLOR[sess_id]
                lx = math.log10(val)
                if lx - last_logx < 0.11:
                    toggle = 1 - toggle
                    dy = base_dy + (0.095 if toggle == 1 else -0.075) * (1.0 if base_dy > 0 else -1.0)
                else:
                    toggle = 0
                    dy = base_dy
                last_logx = lx

                is_max = idx_row == max_idx
                ax.scatter(
                    [val],
                    [ry + dy],
                    marker=marker,
                    s=(96.0 if is_max else 62.0) * (FS**1.4),
                    color=pt_col,
                    edgecolor=NAVY if is_max else BG_WHITE,
                    linewidth=lw(1.5 if is_max else 0.9),
                    zorder=5.2 if is_max else 4.2,
                )

                if is_max:
                    t_max = ax.text(
                        val * 1.26 if val < 50.0 else val * 0.80,
                        ry + (0.0 if val < 50.0 else -0.44),
                        f"max {val:.2f} s",
                        fontsize=fs(13.2),
                        fontweight="bold",
                        color=NAVY if spec["id"] == "M1_uniform" else model_col,
                        ha="left" if val < 50.0 else "center",
                        va="center",
                        path_effects=CARD_HALO,
                        zorder=5.8,
                    )
                    checked_texts.append((f"Max_{spec['id']}", t_max, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))

    # Restrained callout naming S2Bis (432.8 m^3/s) cleanly above Uniform row
    t_unr = ax.text(
        0.0040,
        3.58,
        "× 2 false predictions of unreachable destination (S2Bis, 432.8 m³/s)",
        fontsize=fs(11.4),
        fontweight="normal",
        color="#9B3D35",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FDF8F8", edgecolor="#E2C8C6", linewidth=lw(0.85)),
        zorder=6.0,
    )
    checked_texts.append(("Unreach_note", t_unr, ax_x, ax_x + ax_w, ax_y, ax_y + ax_h))

    # Compact self-contained legend box in open lower-right corner on top overlay axes
    ax_top = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none", zorder=8)
    ax_top.set_xlim(0.0, LOG_W)
    ax_top.set_ylim(0.0, LOG_H_D)
    ax_top.axis("off")

    lx0, ly0, lw_b, lh_b = 7.04, 0.90, 2.54, 1.72
    ax_top.add_patch(
        patches.FancyBboxPatch(
            (lx0, ly0),
            lw_b,
            lh_b,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.05),
            alpha=0.97,
            zorder=8.0,
        )
    )
    # Top row inside box: Sections (hollow circle = PY13, hollow diamond = PY17 to avoid collision with S2Bis)
    sec_y = ly0 + lh_b - 0.24
    ax_top.scatter([lx0 + 0.24], [sec_y], marker="o", s=58.0 * (FS**1.4), facecolor="none", edgecolor=SLATE, linewidth=lw(1.4), zorder=8.5)
    ax_top.text(lx0 + 0.42, sec_y, "PY13", fontsize=fs(12.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=8.5)
    ax_top.scatter([lx0 + 1.44], [sec_y], marker="D", s=50.0 * (FS**1.4), facecolor="none", edgecolor=SLATE, linewidth=lw(1.4), zorder=8.5)
    ax_top.text(lx0 + 1.62, sec_y, "PY17", fontsize=fs(12.0), fontweight="bold", color=NAVY, ha="left", va="center", zorder=8.5)

    ax_top.plot([lx0 + 0.14, lx0 + lw_b - 0.14], [sec_y - 0.20, sec_y - 0.20], color=GRID_COLOR, linewidth=lw(0.95), zorder=8.3)

    # Bottom 3 rows inside box: 6 sessions (2 cols x 3 rows)
    sess_cols = [lx0 + 0.24, lx0 + 1.44]
    sess_rows = [ly0 + 1.04, ly0 + 0.64, ly0 + 0.24]
    for idx, sess in enumerate(SESSIONS):
        c_i = idx // 3
        r_i = idx % 3
        sx = sess_cols[c_i]
        sy = sess_rows[r_i]
        ax_top.scatter([sx], [sy], marker="o", s=54.0 * (FS**1.4), color=sess["color"], edgecolor=BG_WHITE, linewidth=lw(0.75), zorder=8.5)
        ax_top.text(
            sx + 0.18,
            sy,
            sess["id"],
            fontsize=fs(11.8),
            fontweight="bold" if sess["selected"] else "normal",
            color=NAVY if sess["selected"] else SLATE,
            ha="left",
            va="center",
            zorder=8.5,
        )

    xl = ax.set_xlabel("Absolute travel time error |ΔT| (s)", fontsize=fs(13.2), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    checked_texts.append(("D_xlabel", xl, ax_x, ax_x + ax_w, card_y + 0.02, ax_y))

    audit_texts(fig, ax_bg, checked_texts, "ACCURACY")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H_D * dpi)} px @ {dpi} dpi)")


def main() -> None:
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "hatch.linewidth": lw(1.05),
        }
    )
    df_r, df_m = load_and_validate_data()
    create_overview_figure()
    create_strategies_figure(df_r)
    create_accuracy_figure(df_m)


if __name__ == "__main__":
    main()
