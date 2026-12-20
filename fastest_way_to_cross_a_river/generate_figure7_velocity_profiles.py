#!/usr/bin/env python3
"""Generate Figure 7: Mean Near-Surface Velocity Profiles at Pyrimont.

Produces both the master vector SVG and PNG (3000 x 2460 px, 300 dpi)
from the Phase 2 aggregated upper-layer (0.25–0.75 m) ADCP velocity profiles
(outputs/phase2/profiles/mean_velocity_profiles.csv):
  A — PY13: Longitudinal velocity u_x(y)
  B — PY17: Longitudinal velocity u_x(y)
  C — PY13: Transverse velocity u_y(y)
  D — PY17: Transverse velocity u_y(y)

Compares three discharge groups (low S3, intermediate S1, high S2Bis) across both
measurement sections using identical horizontal limits (0–84 m), row-shared vertical
scales, and the exact card chrome, color palette, and font-size hierarchy of Figures 3–6
(10.0 x 8.2 in canvas, LOG_W = 10.0, FS = 1.00).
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
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent
PROFILES_PATH = BASE_DIR / "outputs/phase2/profiles/mean_velocity_profiles.csv"
INV_PATH = BASE_DIR / "outputs/phase2/inventory/transect_inventory.csv"
QC_PATH = BASE_DIR / "outputs/phase2/qc/transect_qc_summary.csv"

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "rhone_pyrimont_mean_velocity_profiles.png"
OUTPUT_SVG = IMAGES_DIR / "rhone_pyrimont_mean_velocity_profiles.svg"

# Canvas & Figures 3–6 exact 1:1 scaling parity (10.0 x 8.75 in @ 300 dpi = 3000 x 2625 px)
FIG_W, FIG_H = 10.0, 8.75
LOG_W, LOG_H = 10.0, 8.75
FS = FIG_W / LOG_W  # 1.00


def fs(pt: float) -> float:
    """Scale Figures 3–6 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 3–6 linewidth to physical canvas."""
    return width * FS


# Exact Figures 3–6 color palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"
ZERO_LINE_COLOR = "#888888"

COLOR_LOW = "#438DCB"   # Low discharge (S3) — matches Fig. 5–6 blue
COLOR_MID = "#D78B37"   # Intermediate discharge (S1) — matches Fig. 5–6 amber/orange
COLOR_HIGH = "#C93B2B"  # High discharge (S2Bis) — matches Fig. 3–6 high-contrast red
COLOR_TEAL = "#22978B"  # Transverse-row header accent — matches Fig. 3–6 teal

CARD_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=CARD_BG)]

# Common physical plotting limits
X_MIN, X_MAX = 0.0, 84.0
UX_MIN, UX_MAX = 0.0, 2.35
UY_MIN, UY_MAX = -0.30, 0.30

DISCHARGE_SPECS = [
    ("S3", "Low discharge (118 m³/s)", COLOR_LOW),
    ("S1", "Intermediate discharge (221 m³/s)", COLOR_MID),
    ("S2Bis", "High discharge (433 m³/s)", COLOR_HIGH),
]


def load_profiles_and_metadata() -> tuple[dict, dict, dict]:
    """Load well-supported 1-m near-surface (0.25–0.75 m) mean profiles and discharge stats."""
    mvp = pd.read_csv(PROFILES_PATH)
    sub = mvp[
        (mvp["representation"] == "upper_025_075")
        & (mvp["bin_width_m"] == 1.0)
        & (mvp["well_supported"] == True)  # noqa: E712
        & (mvp["session_id"].isin(["S3", "S1", "S2Bis"]))
    ].copy()

    inv = pd.read_csv(INV_PATH)
    qc = pd.read_csv(QC_PATH)
    merged = inv.merge(qc[["transect_id", "accepted"]], on="transect_id")
    merged = merged[
        (merged["accepted"] == True)  # noqa: E712
        & (merged["session_id"].isin(["S3", "S1", "S2Bis"]))
        & (merged["section_id"].isin(["PY13", "PY17"]))
    ]

    profiles: dict[tuple[str, str], pd.DataFrame] = {}
    q_ranges: dict[str, tuple[float, float]] = {}
    sec_transects: dict[str, int] = {}

    for sec in ("PY13", "PY17"):
        sec_sub = merged[merged["section_id"] == sec]
        sec_transects[sec] = int(len(sec_sub))
        for sess, _, _ in DISCHARGE_SPECS:
            df_g = sub[(sub["section_id"] == sec) & (sub["session_id"] == sess)].sort_values("y_center_m")
            profiles[(sec, sess)] = df_g

    for sess, _, _ in DISCHARGE_SPECS:
        q_py13 = float(merged[(merged["section_id"] == "PY13") & (merged["session_id"] == sess)]["reported_discharge_m3_s"].mean())
        q_py17 = float(merged[(merged["section_id"] == "PY17") & (merged["session_id"] == sess)]["reported_discharge_m3_s"].mean())
        q_ranges[sess] = (min(q_py13, q_py17), max(q_py13, q_py17))

    return profiles, q_ranges, sec_transects


def style_scientific_axes(ax: plt.Axes) -> None:
    """Apply clean scientific plot styling seamlessly integrated into the panel card (matches Fig. 5)."""
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.22))
    ax.spines["bottom"].set_linewidth(lw(1.22))
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fs(12.6),
        colors=SLATE,
        width=lw(1.08),
        length=4.0 * FS,
        pad=4.0 * FS,
    )
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.9), linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def draw_panel_card(
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    spec: dict,
    checked_texts: list,
) -> None:
    """Draw Figures 3–6 rounded #F8FAFC card with tinted header strip, colored badge, and 14.8 pt subtitle."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.09",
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
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor=spec["tint"],
            edgecolor=spec["border"],
            linewidth=lw(1.05),
            zorder=2,
        )
    )

    y_top = py + ph
    badge_r = 0.140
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
        fontsize=fs(14.6),
        style="italic",
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )
    checked_texts.append((f"{spec['letter']} title", t_title, px, px + pw, py + ph - hbar_h, py + ph))
    checked_texts.append((f"{spec['letter']} subtitle", t_sub, px, px + pw, py + ph - hbar_h, py + ph))


def create_figure(
    png_path: Path = OUTPUT_PNG,
    svg_path: Path = OUTPUT_SVG,
    dpi: int = 300,
) -> None:
    """Compose and render 2x2 Figure 7 to SVG and PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    profiles, q_ranges, sec_transects = load_profiles_and_metadata()
    for sec in ("PY13", "PY17"):
        for sess, label, _ in DISCHARGE_SPECS:
            df_g = profiles[(sec, sess)]
            print(
                f"{sec} {sess:5s} ({label:22s}): bins={len(df_g):2d}, "
                f"y=[{df_g['y_center_m'].min():4.1f}..{df_g['y_center_m'].max():4.1f}], "
                f"ux_max={df_g['u_x_mean_m_s'].max():.3f}, "
                f"uy=[{df_g['u_y_mean_m_s'].min():+.3f}..{df_g['u_y_mean_m_s'].max():+.3f}]"
            )

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list = []

    # 1. Global Header (exact Figures 3–6 hierarchy)
    t_main = ax_bg.text(
        5.0,
        8.50,
        "Mean Near-Surface Velocity Profiles at Pyrimont",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub_glob = ax_bg.text(
        5.0,
        8.18,
        "Sections PY13 and PY17 under low, intermediate, and high discharge conditions",
        fontsize=fs(14.4),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 7.95, LOG_H))
    checked_texts.append(("Main subtitle", t_sub_glob, 0.05, LOG_W - 0.05, 7.95, LOG_H))

    # 2. 2 x 2 Card Grid
    margin_x = 0.14
    gap_x = 0.16
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.78
    hbar_h = 0.78

    bar_y = 0.08
    bar_h = 0.88  # top = 0.96

    card_h = 3.35
    gap_y = 0.14
    row2_y = 1.10                     # C, D: 1.10..4.45
    row1_y = row2_y + card_h + gap_y  # A, B: 4.59..7.94

    ax_x_off = 1.08
    ax_w = 3.44
    ax_y_off = 0.54
    ax_h = 1.75

    panel_specs = [
        {
            "letter": "A",
            "title": "PY13: Longitudinal velocity",
            "subtitle": f"Downstream component  ·  {sec_transects['PY13']} transects",
            "section": "PY13",
            "component": "ux",
            "accent": COLOR_LOW,
            "tint": "#EDF5FC",
            "border": "#A8CEEE",
            "px": margin_x,
            "py": row1_y,
        },
        {
            "letter": "B",
            "title": "PY17: Longitudinal velocity",
            "subtitle": f"Downstream component  ·  {sec_transects['PY17']} transects",
            "section": "PY17",
            "component": "ux",
            "accent": COLOR_LOW,
            "tint": "#EDF5FC",
            "border": "#A8CEEE",
            "px": margin_x + card_w + gap_x,
            "py": row1_y,
        },
        {
            "letter": "C",
            "title": "PY13: Transverse velocity",
            "subtitle": f"Cross-stream component  ·  {sec_transects['PY13']} transects",
            "section": "PY13",
            "component": "uy",
            "accent": COLOR_TEAL,
            "tint": "#EDF7F6",
            "border": "#A3D9D3",
            "px": margin_x,
            "py": row2_y,
        },
        {
            "letter": "D",
            "title": "PY17: Transverse velocity",
            "subtitle": f"Cross-stream component  ·  {sec_transects['PY17']} transects",
            "section": "PY17",
            "component": "uy",
            "accent": COLOR_TEAL,
            "tint": "#EDF7F6",
            "border": "#A3D9D3",
            "px": margin_x + card_w + gap_x,
            "py": row2_y,
        },
    ]

    for spec in panel_specs:
        px, py = spec["px"], spec["py"]
        sec = spec["section"]
        comp = spec["component"]

        draw_panel_card(
            ax_bg,
            px,
            py,
            card_w,
            card_h,
            hbar_h,
            spec,
            checked_texts,
        )

        ax = fig.add_axes(
            [(px + ax_x_off) / LOG_W, (py + ax_y_off) / LOG_H, ax_w / LOG_W, ax_h / LOG_H],
            zorder=3,
        )
        style_scientific_axes(ax)
        ax.set_xlim(X_MIN, X_MAX)
        ax.set_xticks([0, 20, 40, 60, 80])

        if comp == "ux":
            ax.set_ylim(UX_MIN, UX_MAX)
            ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
            ax.set_yticklabels(["0.0", "0.5", "1.0", "1.5", "2.0"])
            ylab = ax.set_ylabel(
                "Longitudinal velocity,\n" + r"$\mathbfit{u}_{\mathbfit{x}}$ (m/s)",
                fontsize=fs(12.6),
                fontweight="bold",
                color=NAVY,
                labelpad=6.0 * FS,
                linespacing=1.14,
            )
            # Discreet bank orientation labels in top-row panels
            ax.text(
                1.6,
                0.045,
                "Right bank",
                fontsize=fs(11.8),
                style="italic",
                color=SLATE,
                ha="left",
                va="bottom",
                path_effects=CARD_HALO,
                zorder=5,
            )
            ax.text(
                X_MAX - 1.6,
                0.045,
                "Left bank",
                fontsize=fs(11.8),
                style="italic",
                color=SLATE,
                ha="right",
                va="bottom",
                path_effects=CARD_HALO,
                zorder=5,
            )
        else:
            ax.set_ylim(UY_MIN, UY_MAX)
            ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
            ax.set_yticklabels(["−0.3", "−0.2", "−0.1", "0.0", "0.1", "0.2", "0.3"])
            ylab = ax.set_ylabel(
                "Transverse velocity,\n" + r"$\mathbfit{u}_{\mathbfit{y}}$ (m/s)",
                fontsize=fs(12.6),
                fontweight="bold",
                color=NAVY,
                labelpad=6.0 * FS,
                linespacing=1.14,
            )
            # Horizontal zero-velocity reference line
            ax.axhline(
                0.0,
                color=ZERO_LINE_COLOR,
                linewidth=lw(1.35),
                linestyle="--",
                zorder=2,
            )

        checked_texts.append((f"{spec['letter']} ylabel", ylab, px, px + ax_x_off, py + 0.05, py + card_h - hbar_h - 0.04))

        ax.set_xlabel(
            r"Transverse position, $\mathbfit{y}$ (m)",
            fontsize=fs(12.8),
            fontweight="bold",
            color=NAVY,
            labelpad=4.8 * FS,
        )

        # Plot the three solid mean velocity profiles
        col_name = "u_x_mean_m_s" if comp == "ux" else "u_y_mean_m_s"
        for idx_s, (sess, _, color) in enumerate(DISCHARGE_SPECS):
            df_g = profiles[(sec, sess)]
            y_vals = df_g["y_center_m"].to_numpy(dtype=float)
            u_vals = df_g[col_name].to_numpy(dtype=float)
            ax.plot(
                y_vals,
                u_vals,
                color=color,
                linewidth=lw(2.55),
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=4 + idx_s * 0.2,
            )

    # 3. Shared Bottom Legend & Provenance Note Card
    full_w = LOG_W - 2.0 * margin_x  # 9.72
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, bar_y),
            full_w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=1,
        )
    )

    # Row 1: Three discharge legend entries dynamically centered across the bottom bar
    legend_entries = [(color, label) for _, label, color in DISCHARGE_SPECS]
    y_leg = bar_y + 0.59

    # Measure text widths first to center the entire 3-item legend row symmetrically
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()

    swatch_w = 0.36
    swatch_pad = 0.10
    item_gap = 0.28
    tmp_widths = []
    for _, text in legend_entries:
        tmp = ax_bg.text(0, 0, text, fontsize=fs(11.0), fontweight="bold")
        fig.canvas.draw()
        bb_tmp = tmp.get_window_extent(renderer=renderer).transformed(inv_t)
        tmp_widths.append(bb_tmp.width)
        tmp.remove()

    total_leg_w = sum(swatch_w + swatch_pad + w for w in tmp_widths) + item_gap * (len(legend_entries) - 1)
    cur_x = 5.0 - 0.5 * total_leg_w
    x_starts = []
    for (color, text), tw in zip(legend_entries, tmp_widths):
        x_starts.append(cur_x)
        ax_bg.add_line(
            Line2D(
                [cur_x, cur_x + swatch_w],
                [y_leg, y_leg],
                color=color,
                lw=lw(3.1),
                solid_capstyle="round",
                zorder=4,
            )
        )
        t_leg = ax_bg.text(
            cur_x + swatch_w + swatch_pad,
            y_leg - 0.005,
            text,
            fontsize=fs(11.0),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"Legend '{text}'", t_leg, margin_x, margin_x + full_w, bar_y, bar_y + bar_h))
        cur_x += swatch_w + swatch_pad + tw + item_gap

    # Row 2: Concise near-surface layer provenance note
    t_note = ax_bg.text(
        5.0,
        bar_y + 0.23,
        "Profiles derived from ADCP measurements 0.25–0.75 m below the water surface.",
        fontsize=fs(12.4),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=4,
    )
    checked_texts.append(("Bottom note", t_note, margin_x, margin_x + full_w, bar_y, bar_y + bar_h))

    # Programmatic horizontal AND vertical bounding-box verification
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()
    leg_bboxes = []
    for name, txt, xmin, xmax, ymin, ymax in checked_texts:
        bb = txt.get_window_extent(renderer=renderer).transformed(inv_t)
        pad_l = bb.x0 - xmin
        pad_r = xmax - bb.x1
        pad_b = bb.y0 - ymin
        pad_t = ymax - bb.y1
        if min(pad_l, pad_r, pad_b, pad_t) < 0.03:
            print(
                f"  [WARN] Tight fit for {name}: pad_l={pad_l:.3f}, pad_r={pad_r:.3f}, "
                f"pad_b={pad_b:.3f}, pad_t={pad_t:.3f}"
            )
        else:
            print(
                f"  [FIT] {name:34s}: L={pad_l:.3f}, R={pad_r:.3f}, B={pad_b:.3f}, T={pad_t:.3f}"
            )
        if name.startswith("Legend "):
            leg_bboxes.append((name, bb))

    for i in range(len(leg_bboxes) - 1):
        gap = (x_starts[i + 1]) - leg_bboxes[i][1].x1
        print(f"  [GAP] {leg_bboxes[i][0]} -> next swatch: {gap:.3f}")
        if gap < 0.12:
            print(f"  [WARN] Tight legend gap: {gap:.3f}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
