#!/usr/bin/env python3
"""Generate Figure 8: The Milky Way: An Interpretation of Current Observations.

Overlays validated numerical spiral-arm reconstructions onto the 180-deg-rotated
ESA/Gaia/DPAC face-on visualization (oriented identically to Figures 3–6: GC at
(0, 0), Sun at (0, +8.122 kpc), Q1–Q4 matching Figures 3–6):

  - Solid colored curves:     Reid et al. (2019) primary published maser fits
                              (strictly within observationally constrained intervals,
                              including Norma, Scutum–Centaurus, Sagittarius–Carina,
                              Local / Orion, Perseus, and Outer).
  - Dash-dot colored curves:  Xu et al. (2023) primary maser fits near the proposed
                              Perseus–Sagittarius junction (Y <= 1 kpc, matching Fig. 6).
  - Dashed colored curves:    Xu et al. (2023) proposed extensions / connections and
                              the exact Sagittarius extrapolation to the nominal
                              Perseus–Sagittarius junction from Experiment B5 / Fig. 6.
  - Dotted colored curves:    Drimmel et al. (2025) published Cepheid fitted segments,
                              preserving their real gaps and more open Q3 geometry.
  - Shaded far-side sector:   Schematic indicator of sparse tracer coverage beyond
                              the Galactic Center (not an exact coverage boundary).

Because the ESA background is an artistic reconstruction, its alignment with the
validated model coordinates is approximate (half-width = 20 kpc centered on the
bright core). Axis labels report exact model coordinates in kpc.

Mobile-first typography sized generously for readability (FIG_W = 8.0 in,
LOG_W = 10.0, FS = 0.80, 300 dpi -> 2400 px wide).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.geometry import sample_segment_curve
from milky_way_spiral_structure.models import CANONICAL_ARM_COLORS, load_all_models

ESA_JPG = BASE_DIR / "images" / "esa_gaia_dr4_milky_way_face_on.jpg"
XU_GLOBAL_CSV = BASE_DIR / "data" / "global_networks" / "xu_2023_global.csv"
XU_MODELS_CSV = BASE_DIR / "data" / "models" / "xu_2023_maser.csv"
B5_PROVENANCE_JSON = BASE_DIR / "outputs" / "experiment_b5" / "provenance.json"
OUTPUT_PNG = BASE_DIR / "images" / "fig08_annotated_milky_way.png"

# Landscape 10:7 canvas (3000 x 2100 px @ 300 dpi, true 1:1 point scaling)
FIG_W = 10.0
FIG_H = 7.0
LOG_W = 10.0
FS = 0.88           # Scaled cleanly so map curves/callouts match Figures 4–7 weight
DPI = 300

QUAD_PT = 12.4
LEG_HDR_PT = 14.0
LEG_ARM_PT = 15.0       # Arm-color labels (right vertical legend)
LEG_STYLE_PT = 13.6     # Line-style labels (right vertical legend)
LEG_MARK_PT = 13.6      # Sun / GC / Junction markers
TICK_PT = 12.0
AXIS_LABEL_PT = 13.4

# Unified Figures 4–7 neutral chrome palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GOLD = "#F5B700"

# ESA image alignment (approximate artistic reconstruction, rotated 180 deg
# so Sun sits at TOP (0, +8.122 kpc) matching Figures 3–6)
HALF_KPC = 20.0
GC_PX = (1917, 1073)
CROP_HALF_PX = 1080


def fs(pt: float) -> float:
    return pt * FS


def lw(w: float) -> float:
    return w * FS


def halo(width: float = 2.6, alpha: float = 0.82) -> list:
    return [pe.withStroke(linewidth=lw(width), foreground="#05070B", alpha=alpha)]


def plot_with_halo(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    linestyle: str | tuple = "-",
    width: float = 2.4,
    alpha: float = 0.96,
    zorder: float = 6,
    capstyle: str = "butt",
) -> None:
    """Draw a curve with a dark contrast outline strictly synced to every dash/dot.

    Using patheffects.Stroke on a single Line2D guarantees zero dash-phase drift
    between the outline and the colored curve, keeping all gaps fully transparent.
    """
    is_solid = linestyle == "-"
    sc = "round" if is_solid else capstyle
    # For non-solid curves, keep stroke thickness moderate so gaps stay completely open.
    pad = 1.6 if is_solid else (1.2 if capstyle == "round" else 1.1)
    halo_alpha = (0.55 if is_solid else 0.72) * alpha
    ax.plot(
        x, y, color=color, linewidth=lw(width),
        linestyle=linestyle, alpha=alpha,
        solid_capstyle=sc, dash_capstyle=sc,
        path_effects=[
            pe.Stroke(linewidth=lw(width + pad), foreground="#05070B", alpha=halo_alpha),
            pe.Normal(),
        ],
        zorder=zorder,
    )


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    # Load validated numerical models & Experiment B5 junction metadata
    models = load_all_models()
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC

    with B5_PROVENANCE_JSON.open("r", encoding="utf-8") as fh:
        prov = json.load(fh)
    jinfo = prov["xu2023_nominal_junction"]
    xj = float(jinfo["x_harmonized_kpc"])
    yj = float(jinfo["y_harmonized_kpc"])
    beta_j = float(jinfo["beta_deg"])

    # Exact Xu (2023) Sagittarius extrapolation from published limit (150°) to junction
    df_x23_models = pd.read_csv(XU_MODELS_CSV).set_index("segment_id")
    sag = df_x23_models.loc["X23_maser_Sagittarius"]
    betas_ext = np.linspace(float(sag["azimuth_max_deg"]), beta_j, 80)
    r_ext = float(sag["reference_radius_kpc"]) * np.exp(
        -np.deg2rad(betas_ext - float(sag["reference_azimuth_deg"]))
        * np.tan(np.deg2rad(float(sag["pitch_low_deg"])))
    )
    x_ext = r_ext * np.sin(np.deg2rad(betas_ext))
    y_ext = r_ext * np.cos(np.deg2rad(betas_ext)) + (solar_r - float(sag["native_solar_radius_kpc"]))

    # Load Xu (2023) global branch/extension curves
    df_x23_global = pd.read_csv(XU_GLOBAL_CSV)

    # Load, crop around GC, rotate 180 deg (Sun at TOP), and gently dim so curves pop
    im = np.array(Image.open(ESA_JPG).convert("RGB"), dtype=float)
    cx, cy = GC_PX
    crop = im[0:2160, cx - CROP_HALF_PX:cx + CROP_HALF_PX]
    crop_rot = np.rot90(crop, 2)
    crop_dim = np.clip(crop_rot * 0.86, 0, 255).astype(np.uint8)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_WHITE)

    # Title + single-line readable subtitle (tight top padding)
    fig.text(
        0.5, 0.952,
        "The Milky Way: An Interpretation of Current Observations",
        fontsize=20.6, fontweight="bold", color=NAVY, ha="center", va="center",
    )
    fig.text(
        0.5, 0.903,
        "Reconstructed spiral-arm models overlaid on the Gaia DR4 visualization (approx. alignment)",
        fontsize=14.4, color=MUTED_SLATE, style="italic",
        ha="center", va="center",
    )

    # Exact square map on the left (~62% width including axes/ticks), vertical legend on right (~33%)
    map_in = 5.56
    ax_w = map_in / FIG_W           # 0.556
    ax_h = map_in / FIG_H           # 0.794
    ax_x = 0.074
    ax_y = 0.080
    ax = fig.add_axes([ax_x, ax_y, ax_w, ax_h])

    ax.imshow(
        crop_dim,
        extent=[-HALF_KPC, HALF_KPC, -HALF_KPC, HALF_KPC],
        interpolation="lanczos",
        zorder=0,
    )

    lim = 17.5
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ticks = [-15, -10, -5, 0, 5, 10, 15]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=fs(TICK_PT), colors=SLATE, length=3.5, width=lw(0.8))
    ax.set_xlabel("X (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=4)
    ax.set_ylabel("Y (kpc)", fontsize=fs(AXIS_LABEL_PT), fontweight="bold", color=SLATE, labelpad=4)
    for spine in ax.spines.values():
        spine.set_edgecolor("#343A40")
        spine.set_linewidth(lw(1.0))

    # --- Subtle schematic far-side sparse-coverage region (bottom half, Y < -2) ---
    far_wedge = patches.Wedge(
        center=(0.0, 0.0), r=16.2, theta1=210, theta2=330, width=11.0,
        facecolor="#94A3B8", edgecolor="#E2E8F0",
        linewidth=lw(1.0), linestyle=(0, (4, 3)), alpha=0.14, zorder=2,
    )
    ax.add_patch(far_wedge)
    ax.text(
        0.0, -13.0,
        "Far side of the Galaxy\n(sparse coverage, schematic)",
        fontsize=fs(11.4), color="#F1F5F9", fontweight="bold",
        ha="center", va="center", linespacing=1.18,
        path_effects=halo(3.0, 0.90), zorder=9,
    )

    # --- Faint reference crosshair at Sun Y-level (matches Figs. 3–6) ---
    ax.axhline(solar_r, color="#FFFFFF", ls="--", lw=lw(0.75), alpha=0.22, zorder=2)
    ax.axvline(0.0, color="#FFFFFF", ls="--", lw=lw(0.75), alpha=0.22, zorder=2)

    # Quadrant labels (exact Figs. 3–6 orientation: Sun at (0, +8.122))
    q_kw = dict(fontsize=fs(QUAD_PT), color="#E2E8F0", fontweight="bold", alpha=0.88,
                path_effects=halo(2.4, 0.85), zorder=8)
    ax.text(16.2, 10.2, "Q2", ha="right", va="bottom", **q_kw)
    ax.text(-16.2, 10.2, "Q3", ha="left", va="bottom", **q_kw)
    ax.text(16.2, 6.2, "Q1", ha="right", va="top", **q_kw)
    ax.text(-16.2, 6.2, "Q4", ha="left", va="top", **q_kw)

    # --- 1. Solid curves: Reid et al. (2019) primary published maser fits ---
    r19_outer_target = None
    for seg in models["R19_fitted"]:
        res = sample_segment_curve(seg, frame_mode="harmonized", target_solar_radius_kpc=solar_r)
        if seg.canonical_arm == "3-kpc":
            continue
        if seg.canonical_arm == "Outer":
            i_o = int(np.argmin(np.abs(res["x_kpc"] - 5.5)))
            r19_outer_target = (float(res["x_kpc"][i_o]), float(res["y_kpc"][i_o]))
        c = CANONICAL_ARM_COLORS.get(seg.canonical_arm, "#FFFFFF")
        plot_with_halo(ax, res["x_kpc"], res["y_kpc"], color=c, linestyle="-", width=2.5, zorder=6)

    # --- 2. Dotted curves: Drimmel et al. (2025) published Cepheid fits ---
    d25_perseus_target = None
    for seg in models["D25_fitted"]:
        res = sample_segment_curve(seg, frame_mode="harmonized", target_solar_radius_kpc=solar_r)
        if seg.canonical_arm == "Perseus":
            i_p = int(np.argmin(np.abs(res["x_kpc"] - (-8.0))))
            d25_perseus_target = (float(res["x_kpc"][i_p]), float(res["y_kpc"][i_p]))
        c = CANONICAL_ARM_COLORS.get(seg.canonical_arm, "#FFFFFF")
        plot_with_halo(
            ax, res["x_kpc"], res["y_kpc"],
            color=c, linestyle=(0, (0.6, 3.2)), width=2.9, alpha=0.98, zorder=6.8,
            capstyle="round",
        )

    # --- 3. Dash-dot curves: Xu (2023) primary maser fits near the junction (Y <= 1 kpc) ---
    dashdot_style = (0, (5.5, 2.2, 1.2, 2.2))
    for seg in models["X23_maser"]:
        if seg.segment_id not in ("X23_maser_Perseus", "X23_maser_Sagittarius"):
            continue
        res = sample_segment_curve(seg, frame_mode="harmonized", target_solar_radius_kpc=solar_r)
        mask = res["y_kpc"] <= 1.0
        c = CANONICAL_ARM_COLORS[seg.canonical_arm]
        plot_with_halo(
            ax, res["x_kpc"][mask], res["y_kpc"][mask],
            color=c, linestyle=dashdot_style, width=2.3, alpha=0.96, zorder=6.4,
            capstyle="butt",
        )

    # --- 4. Dashed curves: Xu (2023) proposed extensions / far-side branches ---
    x23_arm_map = {
        "X23_ext_Carina_Q4": "Sagittarius-Carina",
        "X23_ext_Centaurus_branch": "Scutum-Centaurus",
        "X23_ext_Norma_Q4": "Norma",
        "X23_ext_Perseus_inner": "Perseus",
    }
    for seg_id, grp in df_x23_global.groupby("segment_id", sort=False):
        if seg_id not in x23_arm_map:
            continue
        gx = grp["x_harmonized_kpc"].to_numpy()
        gy = grp["y_harmonized_kpc"].to_numpy()
        c = CANONICAL_ARM_COLORS[x23_arm_map[seg_id]]
        plot_with_halo(
            ax, gx, gy, color=c, linestyle=(0, (5.2, 3.4)),
            width=2.0, alpha=0.90, zorder=5.2,
            capstyle="butt",
        )

    # Exact Xu (2023) Sagittarius extrapolation to the nominal Perseus–Sagittarius junction
    plot_with_halo(
        ax, x_ext, y_ext,
        color=CANONICAL_ARM_COLORS["Sagittarius-Carina"],
        linestyle=(0, (5.2, 3.4)), width=2.4, alpha=0.98, zorder=6.6,
        capstyle="butt",
    )

    # Exact nominal Perseus–Sagittarius junction marker (~6 kpc from GC, matches Fig. 6!)
    ax.add_patch(patches.Circle(
        (xj, yj), 3.0, facecolor="none", edgecolor="#FDE047",
        linewidth=lw(1.3), linestyle=(0, (3, 2.5)), alpha=0.88, zorder=7,
    ))
    ax.scatter(
        [xj], [yj], marker="*", s=185, facecolor="#FDE047", edgecolor="#0F172A",
        linewidths=lw(1.0), zorder=11,
    )

    # --- Sun & Galactic Center markers ---
    ax.scatter([0.0], [0.0], marker="+", s=105, color="#1E293B", linewidths=lw(2.2), zorder=10)
    ax.scatter(
        [0.0], [solar_r], s=92, facecolor=GOLD, edgecolor="#0F172A",
        linewidths=lw(1.2), zorder=11,
    )

    # --- Clean, exact feature callouts ---
    def callout(x: float, y: float, text: str, color: str, xy_arrow: tuple[float, float],
                ha: str = "center", va: str = "center", size: float = 10.6,
                shrink_b: float = 1.5) -> None:
        ax.annotate(
            text, xy=xy_arrow, xytext=(x, y),
            fontsize=fs(size), color=color, fontweight="bold",
            ha=ha, va=va, linespacing=1.14,
            path_effects=halo(2.8, 0.90),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=lw(1.25),
                shrinkA=2, shrinkB=shrink_b, mutation_scale=8.5,
            ),
            zorder=12,
        )

    assert d25_perseus_target is not None and r19_outer_target is not None
    callout(
        -9.8, 14.1,
        "Perseus\n(more open in Q3,\nDrimmel et al., 2025)", "#93C5FD",
        xy_arrow=d25_perseus_target, ha="center", va="bottom", size=9.8, shrink_b=1.5,
    )
    callout(
        11.2, 13.9,
        "Outer arm\n(Reid et al., 2019)", "#F9A8D4",
        xy_arrow=r19_outer_target, ha="center", va="bottom", size=10.0, shrink_b=1.0,
    )
    callout(-12.2, 3.6, "Norma", "#FCA5A5", xy_arrow=(1.5, 3.9), ha="right", va="center", size=10.5)
    callout(-11.4, -1.5, "Scutum–\nCentaurus", "#86EFAC", xy_arrow=(2.9, 3.8), ha="right", va="center", size=10.4)
    callout(
        10.5, -8.2,
        "Proposed\njunction (Fig. 6)", "#FDE047",
        xy_arrow=(xj, yj), ha="center", va="top", size=10.5, shrink_b=4.5,
    )

    # --- Right-hand vertical legend card (exact map height, 33% canvas width) ---
    leg_x0 = 0.652
    leg_w = 0.328
    leg_y0 = ax_y
    leg_h = ax_h
    fig.add_artist(patches.FancyBboxPatch(
        (leg_x0, leg_y0), leg_w, leg_h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_BORDER,
        linewidth=lw(1.1), zorder=0,
    ))

    lx_line0 = leg_x0 + 0.022
    lx_line1 = lx_line0 + 0.056
    lx_text = lx_line1 + 0.015
    div_x0, div_x1 = leg_x0 + 0.022, leg_x0 + leg_w - 0.022

    # Group 1: Spiral-arm colors (6 vertical rows)
    arm_items = [
        ("Norma", CANONICAL_ARM_COLORS["Norma"]),
        ("Scutum–Centaurus", CANONICAL_ARM_COLORS["Scutum-Centaurus"]),
        ("Sagittarius–Carina", CANONICAL_ARM_COLORS["Sagittarius-Carina"]),
        ("Local / Orion", CANONICAL_ARM_COLORS["Local"]),
        ("Perseus", CANONICAL_ARM_COLORS["Perseus"]),
        ("Outer", CANONICAL_ARM_COLORS["Outer"]),
    ]
    y_arm_top = leg_y0 + leg_h - 0.042
    dy_arm = 0.040
    for i, (lbl, col) in enumerate(arm_items):
        yy = y_arm_top - i * dy_arm
        fig.add_artist(Line2D(
            [lx_line0, lx_line1], [yy, yy],
            transform=fig.transFigure, color=col, lw=3.6, solid_capstyle="butt",
        ))
        fig.text(
            lx_text, yy, lbl,
            fontsize=13.6, fontweight="bold", color=NAVY,
            ha="left", va="center",
        )

    # Divider 1
    y_div1 = y_arm_top - 5 * dy_arm - 0.032
    fig.add_artist(Line2D(
        [div_x0, div_x1], [y_div1, y_div1],
        transform=fig.transFigure, color=CARD_BORDER, lw=1.0,
    ))

    # Group 2: Four line styles with explicit author references
    style_items = [
        ("Maser fits\n(Reid et al., 2019)", "-", 2.8, "butt"),
        ("Maser fits near junction\n(Xu et al., 2023)", dashdot_style, 2.5, "butt"),
        ("Proposed extensions\n(Xu et al., 2023)", (0, (5.2, 3.4)), 2.3, "butt"),
        ("Cepheid fits\n(Drimmel et al., 2025)", (0, (0.6, 3.0)), 3.2, "round"),
    ]
    y_st_top = y_div1 - 0.044
    dy_st = 0.065
    for i, (lbl, ls_val, lwid, cap) in enumerate(style_items):
        yy = y_st_top - i * dy_st
        fig.add_artist(Line2D(
            [lx_line0, lx_line1], [yy, yy],
            transform=fig.transFigure, color=NAVY, lw=lwid, ls=ls_val,
            dash_capstyle=cap, solid_capstyle=cap,
        ))
        fig.text(
            lx_text, yy, lbl,
            fontsize=12.4, color=NAVY, ha="left", va="center", linespacing=1.16,
        )

    # Divider 2
    y_div2 = y_st_top - 3 * dy_st - 0.044
    fig.add_artist(Line2D(
        [div_x0, div_x1], [y_div2, y_div2],
        transform=fig.transFigure, color=CARD_BORDER, lw=1.0,
    ))

    # Group 3: Reference markers (generous spacing & bottom padding)
    mx_pt = 0.5 * (lx_line0 + lx_line1)
    y_mk_top = y_div2 - 0.042
    dy_mk = 0.056

    fig.add_artist(Line2D(
        [mx_pt], [y_mk_top], transform=fig.transFigure,
        marker="o", color="none", markerfacecolor=GOLD,
        markeredgecolor=NAVY, markeredgewidth=1.1, markersize=9.5,
    ))
    fig.text(lx_text, y_mk_top, "Sun", fontsize=12.8, color=SLATE, ha="left", va="center")

    fig.add_artist(Line2D(
        [mx_pt], [y_mk_top - dy_mk], transform=fig.transFigure,
        marker="+", color="none", markeredgecolor=NAVY,
        markeredgewidth=2.1, markersize=10.5,
    ))
    fig.text(lx_text, y_mk_top - dy_mk, "Galactic center", fontsize=12.8, color=SLATE, ha="left", va="center")

    y_junc = y_mk_top - 2 * dy_mk - 0.022
    fig.add_artist(Line2D(
        [mx_pt], [y_junc], transform=fig.transFigure,
        marker="*", color="none", markerfacecolor="#FDE047",
        markeredgecolor=NAVY, markeredgewidth=0.95, markersize=13.0,
    ))
    fig.text(
        lx_text, y_junc,
        "Perseus–Sagittarius\njunction (proposed;\n3 kpc search radius)",
        fontsize=12.0, color=SLATE, ha="left", va="center", linespacing=1.18,
    )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=DPI, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"Saved {OUTPUT_PNG} ({int(round(FIG_W * DPI))} x {int(round(FIG_H * DPI))} px @ {DPI} dpi)")
    print(f"D25 Perseus arrow -> {d25_perseus_target}")
    print(f"R19 Outer arrow   -> {r19_outer_target}")
    print(f"Junction star     -> ({xj:.3f}, {yj:.3f}) kpc (r={np.hypot(xj, yj):.3f} kpc)")


if __name__ == "__main__":
    main()
