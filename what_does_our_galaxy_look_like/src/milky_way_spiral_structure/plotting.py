"""Publication-quality Experiment A figures following workspace typography standards."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_polar_to_cartesian,
)
from .geometry import find_log_spiral_intersection, find_tangencies, sample_segment_curve
from .models import CANONICAL_ARM_COLORS, MODEL_COLORS, SpiralSegment
from .uncertainties import first_order_radius_sigma, monte_carlo_radius_envelope

# Palette & Typography (anchored on .agents/rules/figure_typography.md)
NAVY = "#14263b"
SLATE = "#3b4c5e"
MUTED_SLATE = "#5c6d7e"
DARK_SLATE = "#243447"
CARD_BG = "#f8fafc"
CARD_BORDER = "#cbd5e1"
HEADER_BG = "#eef2f6"
GRID_COLOR = "#d9e1e8"


def _apply_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 1.1,
            "xtick.color": DARK_SLATE,
            "ytick.color": DARK_SLATE,
        }
    )


def _draw_card_header(
    fig: plt.Figure,
    x0: float,
    y0: float,
    w: float,
    h: float,
    badge: str,
    title: str,
    subtitle: str,
    badge_color: str = NAVY,
    title_pt: float = 22.0,
    subtitle_pt: float = 21.2,
) -> float:
    """Draw a rounded panel card with circular badge and exact r_x + 0.0123 gap."""
    fig_w, fig_h = fig.get_size_inches()
    hbar_h = 0.118 if "\n" not in title else 0.145
    card = patches.FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        linewidth=1.3,
        zorder=0,
    )
    fig.add_artist(card)
    header = patches.FancyBboxPatch(
        (x0, y0 + h - hbar_h),
        w,
        hbar_h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor=HEADER_BG,
        edgecolor=CARD_BORDER,
        linewidth=1.0,
        zorder=1,
    )
    fig.add_artist(header)

    # Circular badge in figure coords (compensate aspect ratio so it stays circular)
    r_x = 0.0135
    r_y = r_x * (fig_w / fig_h)
    badge_cx = x0 + 0.025
    badge_cy = y0 + h - hbar_h * 0.50
    circle = patches.Ellipse(
        (badge_cx, badge_cy),
        width=2 * r_x,
        height=2 * r_y,
        transform=fig.transFigure,
        facecolor=badge_color,
        edgecolor="none",
        zorder=3,
    )
    fig.add_artist(circle)
    fig.text(
        badge_cx,
        badge_cy,
        badge,
        color="white",
        fontsize=19.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )

    title_x = badge_cx + r_x + 0.0123  # Exact workspace invariant
    fig.text(
        title_x,
        y0 + h - hbar_h * 0.34,
        title,
        color=NAVY,
        fontsize=title_pt,
        fontweight="bold",
        ha="left",
        va="center",
        zorder=4,
    )
    fig.text(
        title_x,
        y0 + h - hbar_h * 0.72,
        subtitle,
        color=SLATE,
        fontsize=subtitle_pt,
        style="italic",
        ha="left",
        va="center",
        zorder=4,
    )
    return hbar_h


def _draw_galactic_frame(ax: plt.Axes, lim: float, solar_r: float) -> None:
    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    step_r = 5 if lim >= 18 else 3
    for rad in range(step_r, int(lim) + step_r, step_r):
        circ = patches.Circle((0, 0), rad, fill=False, edgecolor=GRID_COLOR, linewidth=0.9, linestyle=":", zorder=1)
        ax.add_patch(circ)
    ax.axhline(solar_r, color="#94a3b8", linewidth=0.8, linestyle="--", alpha=0.65, zorder=1)
    ax.axvline(0, color="#94a3b8", linewidth=0.8, linestyle="--", alpha=0.65, zorder=1)
    ax.scatter([0], [0], marker="+", s=110, linewidths=2.2, color=NAVY, zorder=10)
    ax.scatter([0], [solar_r], marker="o", s=85, facecolor="#f5b700", edgecolor=NAVY, linewidth=1.2, zorder=11)
    if lim >= 18:
        ax.text(1.0, -1.7, "GC", fontsize=13.5, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80), zorder=12)
        ax.text(1.0, solar_r + 1.0, "Sun", fontsize=13.5, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80), zorder=12)
        ax.text(lim - 3.6, solar_r + 1.1, "Q2", fontsize=13, color=MUTED_SLATE, fontweight="bold")
        ax.text(lim - 3.6, solar_r - 2.4, "Q1", fontsize=13, color=MUTED_SLATE, fontweight="bold")
        ax.text(-lim + 1.2, solar_r + 1.1, "Q3", fontsize=13, color=MUTED_SLATE, fontweight="bold")
        ax.text(-lim + 1.2, solar_r - 2.4, "Q4", fontsize=13, color=MUTED_SLATE, fontweight="bold")
    else:
        ax.text(0.6, -1.05, "GC", fontsize=14, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=12)
        ax.text(0.6, solar_r + 0.6, "Sun", fontsize=14, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=12)
    ax.tick_params(axis="both", labelsize=17.0)
    ax.set_xticks(np.arange(-int(lim // 5) * 5, int(lim // 5) * 5 + 1, 10 if lim >= 18 else 5))
    ax.set_yticks(np.arange(-int(lim // 5) * 5, int(lim // 5) * 5 + 1, 10 if lim >= 18 else 5))
    ax.grid(False)


def _plot_segment_with_extrapolation(
    ax: plt.Axes,
    seg: SpiralSegment,
    color: str,
    lw_fit: float = 2.8,
    lw_ext: float = 1.6,
    extrap_pad_deg: float = 35.0,
    extrap_range_deg: tuple[float, float] | None = None,
    alpha_fit: float = 0.96,
    alpha_ext: float = 0.55,
    fit_ls: str = "-",
    frame_mode: str = "harmonized",
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Plot fitted interval (solid/dashed) and illustrative extrapolation (dotted)."""
    if extrap_range_deg is not None:
        e_min, e_max = extrap_range_deg
    else:
        e_min = seg.azimuth_min_deg - extrap_pad_deg
        e_max = seg.azimuth_max_deg + extrap_pad_deg

    if e_min < seg.azimuth_min_deg:
        c_lo = sample_segment_curve(
            seg,
            beta_min_deg=e_min,
            beta_max_deg=seg.azimuth_min_deg,
            step_deg=0.25,
            frame_mode=frame_mode,
            target_solar_radius_kpc=target_solar_radius_kpc,
        )
        ax.plot(c_lo["x_kpc"], c_lo["y_kpc"], color=color, linewidth=lw_ext, linestyle=":", alpha=alpha_ext, zorder=4)
    if e_max > seg.azimuth_max_deg:
        c_hi = sample_segment_curve(
            seg,
            beta_min_deg=seg.azimuth_max_deg,
            beta_max_deg=e_max,
            step_deg=0.25,
            frame_mode=frame_mode,
            target_solar_radius_kpc=target_solar_radius_kpc,
        )
        ax.plot(c_hi["x_kpc"], c_hi["y_kpc"], color=color, linewidth=lw_ext, linestyle=":", alpha=alpha_ext, zorder=4)

    c_fit = sample_segment_curve(
        seg,
        step_deg=0.1,
        max_spacing_kpc=0.05,
        frame_mode=frame_mode,
        target_solar_radius_kpc=target_solar_radius_kpc,
    )
    ax.plot(c_fit["x_kpc"], c_fit["y_kpc"], color=color, linewidth=lw_fit, linestyle=fit_ls, alpha=alpha_fit, zorder=6)


def generate_fig_a1_independent_models(
    models: dict[str, list[SpiralSegment]],
    out_path: Path,
    frame_mode: str = "harmonized",
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Figure A1: Side-by-side independent reconstructions of R19, X23, and D25."""
    if frame_mode not in {"native", "harmonized"}:
        raise ValueError(f"Unsupported frame_mode: {frame_mode!r}")
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Three Published Milky Way Spiral-Arm Models", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    mode_desc = (
        f"Harmonized frame (R☉ = {solar_r:.3f} kpc): fitted segments and ±35° illustrative continuations"
        if frame_mode == "harmonized"
        else "Native published frames (GC coincident): fitted segments and ±35° illustrative continuations"
    )
    fig.text(0.5, 0.892, mode_desc, fontsize=22.5, style="italic", color=MUTED_SLATE, ha="center", va="center")

    panels = [
        ("A", "Reid et al. (2019)", "R19 maser fits", "R19_fitted", MODEL_COLORS["R19"], None),
        ("B", "Xu et al. (2023)", "X23 masers + OB2", "X23_maser", MODEL_COLORS["X23"], "X23_ob2"),
        ("C", "Drimmel et al. (2025)", "D25 Cepheid ridges", "D25_fitted", MODEL_COLORS["D25"], None),
    ]
    margin_x = 0.025
    gap_x = 0.022
    card_w = (1.0 - 2 * margin_x - 2 * gap_x) / 3.0
    card_y = 0.145
    card_h = 0.695

    for idx, (badge, title, subtitle, key, badge_col, extra_key) in enumerate(panels):
        x0 = margin_x + idx * (card_w + gap_x)
        panel_solar_r = solar_r if frame_mode == "harmonized" else models[key][0].native_solar_radius_kpc
        panel_sub = subtitle if frame_mode == "harmonized" else f"{subtitle} (R☉={panel_solar_r:.3f})"
        hbar_h = _draw_card_header(fig, x0, card_y, card_w, card_h, badge, title, panel_sub, badge_color=badge_col, title_pt=22.0, subtitle_pt=20.0 if frame_mode == "native" else 21.2)
        ax = fig.add_axes([x0 + 0.042, card_y + 0.078, card_w - 0.056, card_h - hbar_h - 0.105])
        _draw_galactic_frame(ax, lim=22.0, solar_r=panel_solar_r)
        if extra_key:
            for seg in models[extra_key]:
                c = sample_segment_curve(
                    seg,
                    step_deg=0.15,
                    max_spacing_kpc=0.05,
                    frame_mode=frame_mode,
                    target_solar_radius_kpc=solar_r,
                )
                arm_col = CANONICAL_ARM_COLORS.get(seg.canonical_arm, "#555555")
                ax.plot(c["x_kpc"], c["y_kpc"], color=arm_col, linewidth=1.6, linestyle="--", alpha=0.75, zorder=5)
        for seg in models[key]:
            arm_col = CANONICAL_ARM_COLORS.get(seg.canonical_arm, "#444444")
            _plot_segment_with_extrapolation(
                ax,
                seg,
                color=arm_col,
                lw_fit=2.8,
                lw_ext=1.5,
                extrap_pad_deg=35.0,
                frame_mode=frame_mode,
                target_solar_radius_kpc=solar_r,
            )
        ax.set_xlabel("X (kpc)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
        if idx == 0:
            ax.set_ylabel("Y (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=4)
        else:
            ax.set_yticklabels([])

    handles = [
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Norma"], lw=3.0, label="Norma"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Scutum-Centaurus"], lw=3.0, label="Scutum-Centaurus"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Sagittarius-Carina"], lw=3.0, label="Sagittarius-Carina"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Local"], lw=3.0, label="Local / Orion"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Perseus"], lw=3.0, label="Perseus"),
        Line2D([0], [0], color=CANONICAL_ARM_COLORS["Outer"], lw=3.0, label="Outer"),
        Line2D([0], [0], color=NAVY, lw=2.8, ls="-", label="Fitted interval"),
        Line2D([0], [0], color=NAVY, lw=1.8, ls="--", label="OB2 constraint"),
        Line2D([0], [0], color=NAVY, lw=1.8, ls=":", label="±35° illustrative continuation"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=5,
        frameon=False,
        prop={"size": 15.0, "weight": "bold"},
        labelcolor=NAVY,
        columnspacing=1.2,
        handlelength=2.1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_a2_overlaid_models(
    models: dict[str, list[SpiralSegment]],
    out_path: Path,
    frame_mode: str = "harmonized",
    solar_r: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> None:
    """Figure A2: Overlaid R19, X23 masers, and D25 in full and zoomed views."""
    if frame_mode not in {"native", "harmonized"}:
        raise ValueError(f"Unsupported frame_mode: {frame_mode!r}")
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Direct Overlay of Spiral-Arm Model Geometries", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    sub = (
        f"Harmonized frame (R☉ = {solar_r:.3f} kpc): fitted (solid) and ±35° illustrative continuations (dotted)"
        if frame_mode == "harmonized"
        else "Native frames (GC coincident): fitted (solid) and ±35° illustrative continuations (dotted)"
    )
    fig.text(0.5, 0.892, sub, fontsize=21.2, style="italic", color=MUTED_SLATE, ha="center", va="center")

    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    inter = find_log_spiral_intersection(x23_map["X23_maser_Perseus"], x23_map["X23_maser_Sagittarius"])
    if inter is not None and frame_mode == "harmonized":
        dy_x23 = solar_r - x23_map["X23_maser_Perseus"].native_solar_radius_kpc
        inter_x = inter["x_kpc"]
        inter_y = inter["y_kpc"] + dy_x23
    elif inter is not None:
        inter_x = inter["x_kpc"]
        inter_y = inter["y_kpc"]

    configs = [
        ("A", "Full Galactic View", "−22 to +22 kpc overview", 22.0),
        ("B", "Inner & Solar Neighborhood", "−12 to +12 kpc zoom", 12.0),
    ]
    margin_x = 0.035
    gap_x = 0.032
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.155
    card_h = 0.685

    for idx, (badge, title, subtitle, lim) in enumerate(configs):
        x0 = margin_x + idx * (card_w + gap_x)
        hbar_h = _draw_card_header(fig, x0, card_y, card_w, card_h, badge, title, subtitle, badge_color=NAVY, title_pt=22.5, subtitle_pt=21.2)
        ax = fig.add_axes([x0 + 0.068, card_y + 0.082, card_w - 0.105, card_h - hbar_h - 0.105])
        frame_sun = solar_r if frame_mode == "harmonized" else x23_map["X23_maser_Perseus"].native_solar_radius_kpc
        _draw_galactic_frame(ax, lim=lim, solar_r=frame_sun)
        for key, color in (("R19_fitted", MODEL_COLORS["R19"]), ("X23_maser", MODEL_COLORS["X23"]), ("D25_fitted", MODEL_COLORS["D25"])):
            for seg in models[key]:
                _plot_segment_with_extrapolation(
                    ax,
                    seg,
                    color=color,
                    lw_fit=2.7,
                    lw_ext=1.3,
                    extrap_pad_deg=35.0,
                    alpha_fit=0.90,
                    alpha_ext=0.45,
                    frame_mode=frame_mode,
                    target_solar_radius_kpc=solar_r,
                )
        if inter is not None:
            ax.scatter([inter_x], [inter_y], marker="D", s=85, facecolor="white", edgecolor=MODEL_COLORS["X23"], linewidth=2.2, zorder=12)
            if lim <= 14.0:
                ax.annotate(
                    "X23 P-S\nintersection\n(d = 13.8 kpc)",
                    xy=(inter_x, inter_y),
                    xytext=(inter_x + 1.8, inter_y - 2.6),
                    fontsize=12.8,
                    fontweight="bold",
                    color=MODEL_COLORS["X23"],
                    arrowprops=dict(arrowstyle="->", color=MODEL_COLORS["X23"], lw=1.4),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MODEL_COLORS["X23"], alpha=0.92),
                    zorder=13,
                )
        ax.set_xlabel("X (kpc)", fontsize=20.0, fontweight="bold", color=SLATE, labelpad=6)
        ax.set_ylabel("Y (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)

    handles = [
        Line2D([0], [0], color=MODEL_COLORS["R19"], lw=3.4, label="Reid et al. (2019) — R19"),
        Line2D([0], [0], color=MODEL_COLORS["X23"], lw=3.4, label="Xu et al. (2023) — X23 masers"),
        Line2D([0], [0], color=MODEL_COLORS["D25"], lw=3.4, label="Drimmel et al. (2025) — D25"),
        Line2D([0], [0], color=NAVY, lw=2.8, ls="-", label="Fitted interval"),
        Line2D([0], [0], color=NAVY, lw=1.8, ls=":", label="±35° illustrative continuation"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        prop={"size": 16.0, "weight": "bold"},
        labelcolor=NAVY,
        columnspacing=1.8,
        handlelength=2.3,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_a3_ln_radius_vs_azimuth(
    models: dict[str, list[SpiralSegment]],
    out_path: Path,
) -> None:
    """Figure A3: Arm tracks in (beta, ln R) space exposing slopes, kinks, and overlap."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Logarithmic-Polar Diagnostic: ln R versus Azimuth β", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Constant-pitch spirals form straight lines; slope equals −tan(ψ)", fontsize=24.0, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.155
    card_h = 0.685

    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", "R19 vs. X23 Tracks", "Maser fits and kinks", badge_color=MODEL_COLORS["R19"])
    ax_a = fig.add_axes([x0_a + 0.068, card_y + 0.088, card_w - 0.095, card_h - hbar_a - 0.115])
    ax_a.set_facecolor("white")
    ax_a.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.85)
    for seg in models["R19_fitted"]:
        b = np.linspace(seg.azimuth_min_deg, seg.azimuth_max_deg, 300)
        ax_a.plot(b, np.log(seg.radius(b)), color=MODEL_COLORS["R19"], lw=2.8, ls="-", zorder=5)
        if not seg.has_single_pitch:
            ax_a.scatter([seg.reference_azimuth_deg], [np.log(seg.reference_radius_kpc)], color=MODEL_COLORS["R19"], s=50, zorder=6)
    for seg in models["X23_maser"]:
        b = np.linspace(seg.azimuth_min_deg, seg.azimuth_max_deg, 300)
        ax_a.plot(b, np.log(seg.radius(b)), color=MODEL_COLORS["X23"], lw=2.8, ls="--", zorder=5)
    # Mark X23 Perseus-Sagittarius extrapolated intersection
    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    inter = find_log_spiral_intersection(x23_map["X23_maser_Perseus"], x23_map["X23_maser_Sagittarius"])
    if inter is not None:
        b_ext = np.linspace(150.0, inter["beta_deg"], 60)
        ax_a.plot(b_ext, np.log(x23_map["X23_maser_Sagittarius"].radius(b_ext)), color=MODEL_COLORS["X23"], lw=1.8, ls=":")
        ax_a.scatter([inter["beta_deg"]], [np.log(inter["radius_kpc"])], marker="D", s=85, facecolor="white", edgecolor=MODEL_COLORS["X23"], lw=2.2, zorder=8)
        ax_a.annotate("P-S\n157.8°", xy=(inter["beta_deg"], np.log(inter["radius_kpc"])), xytext=(132, 1.46), fontsize=13.5, fontweight="bold", color=MODEL_COLORS["X23"], arrowprops=dict(arrowstyle="->", color=MODEL_COLORS["X23"], lw=1.4))
    ax_a.axvline(0.0, color="#64748b", lw=1.0, ls=":", alpha=0.8)
    ax_a.set_xlim(-35, 170)
    ax_a.set_ylim(1.0, 2.75)
    ax_a.set_xlabel("Galactocentric azimuth β (deg)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("ln(R / kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.tick_params(labelsize=17.0)

    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "D25 vs. Maser Models", "Limited overlap near β = 0°", badge_color=MODEL_COLORS["D25"])
    ax_b = fig.add_axes([x0_b + 0.068, card_y + 0.088, card_w - 0.095, card_h - hbar_b - 0.115])
    ax_b.set_facecolor("white")
    ax_b.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.85)
    ax_b.axvspan(-90, 0, color="#fef3c7", alpha=0.45, zorder=0, label="D25 fit interval")
    for seg in models["R19_fitted"]:
        b = np.linspace(seg.azimuth_min_deg, seg.azimuth_max_deg, 250)
        ax_b.plot(b, np.log(seg.radius(b)), color=MODEL_COLORS["R19"], lw=2.3, alpha=0.85, zorder=4)
    for seg in models["X23_maser"]:
        b = np.linspace(seg.azimuth_min_deg, seg.azimuth_max_deg, 250)
        ax_b.plot(b, np.log(seg.radius(b)), color=MODEL_COLORS["X23"], lw=2.3, ls="--", alpha=0.85, zorder=4)
    for seg in models["D25_fitted"]:
        b = np.linspace(seg.azimuth_min_deg, seg.azimuth_max_deg, 250)
        ax_b.plot(b, np.log(seg.radius(b)), color=MODEL_COLORS["D25"], lw=3.0, zorder=6)
        ax_b.text(-88, np.log(seg.radius(-88)) + 0.045, seg.arm_name.split(" ")[0], fontsize=12.4, fontweight="bold", color="#b45309",
                  bbox=dict(boxstyle="round,pad=0.10", fc="#fef9ec", ec="none", alpha=0.85), zorder=7)
    ax_b.axvline(0.0, color="#64748b", lw=1.0, ls=":", alpha=0.8)
    ax_b.set_xlim(-98, 165)
    ax_b.set_ylim(1.0, 3.25)
    ax_b.set_xlabel("Galactocentric azimuth β (deg)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.set_ylabel("ln(R / kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.tick_params(labelsize=17.0)

    handles = [
        Line2D([0], [0], color=MODEL_COLORS["R19"], lw=3.0, ls="-", label="R19 (Reid et al. 2019)"),
        Line2D([0], [0], color=MODEL_COLORS["X23"], lw=3.0, ls="--", label="X23 masers (Xu et al. 2023)"),
        Line2D([0], [0], color=MODEL_COLORS["D25"], lw=3.2, ls="-", label="D25 (Drimmel et al. 2025)"),
        patches.Patch(facecolor="#fef3c7", edgecolor="#d97706", alpha=0.65, label="D25 fit interval (−90° to 0°)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=2, frameon=False, prop={"size": 16.5, "weight": "bold"}, labelcolor=NAVY, columnspacing=2.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_a4_quantitative_differences(
    radial_profiles: dict[str, dict[str, np.ndarray]],
    nearest_df: pd.DataFrame,
    radial_summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure A4: Radial separation profiles and overlapping-pair RMS comparison (R19 vs. X23)."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Quantitative Comparison of Maser Models (R19 vs. X23)", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Comparing overlapping fitted segments only (native R☉ = 8.15 kpc for both models)", fontsize=23.2, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.140
    card_h = 0.700

    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", "Radial Difference ΔR(β)", "R19 minus X23 masers", badge_color=MODEL_COLORS["R19"])
    ax_a = fig.add_axes([x0_a + 0.072, card_y + 0.088, card_w - 0.098, card_h - hbar_a - 0.115])
    ax_a.set_facecolor("white")
    ax_a.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.85)
    ax_a.axhline(0.0, color=NAVY, lw=1.3, alpha=0.8)

    label_map = [
        ("R19_Local__vs__X23_maser_Local", "Local", CANONICAL_ARM_COLORS["Local"], "-"),
        ("R19_Perseus__vs__X23_maser_Perseus", "Perseus", CANONICAL_ARM_COLORS["Perseus"], "-"),
        ("R19_Sagittarius_Carina__vs__X23_maser_Sagittarius", "Sgr-Car / Sgr", CANONICAL_ARM_COLORS["Sagittarius-Carina"], "-"),
        ("R19_Scutum_Centaurus__vs__X23_maser_Norma", "Sct-Cen / X23 Norma", CANONICAL_ARM_COLORS["Scutum-Centaurus"], "--"),
        ("R19_Norma__vs__X23_maser_Norma", "Norma / Norma", CANONICAL_ARM_COLORS["Norma"], "-"),
        ("R19_Outer__vs__X23_maser_Outer", "Outer", CANONICAL_ARM_COLORS["Outer"], "-"),
    ]
    for key, lbl, col, ls in label_map:
        if key in radial_profiles:
            prof = radial_profiles[key]
            ax_a.plot(prof["beta_deg"], prof["delta_r_kpc"], color=col, lw=2.8, ls=ls, label=lbl)
    ax_a.set_xlabel("Galactocentric azimuth β (deg)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("ΔR = R(R19) − R(X23) (kpc)", fontsize=19.0, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.tick_params(labelsize=17.0)
    ax_a.legend(loc="lower left", fontsize=12.4, frameon=True, facecolor="white", edgecolor=CARD_BORDER, ncol=2, columnspacing=0.9)

    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "RMS Separation Summary", "Overlapping radial RMS (pc)", badge_color=MODEL_COLORS["X23"])
    ax_b = fig.add_axes([x0_b + 0.165, card_y + 0.088, card_w - 0.195, card_h - hbar_b - 0.115])
    ax_b.set_facecolor("white")
    ax_b.grid(True, axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.85)

    rx_rad = radial_summary_df[radial_summary_df["pair_group"] == "R19_vs_X23_maser"].copy()
    short_labels = {
        "Local": "Local (42°)",
        "Sagittarius-Carina vs Sagittarius": "Sgr-Car / Sgr (71°)",
        "Sagittarius-Carina vs Carina": "Sgr-Car / Car (18°)",
        "Perseus": "Perseus (125°)",
        "Scutum-Centaurus vs Norma": "Sct-Cen / Norma (104°)",
        "Outer": "Outer (86°)",
        "Norma": "Norma / Norma (49°)",
    }
    rx_rad["short"] = rx_rad["comparison"].map(lambda c: short_labels.get(c, c))
    rx_rad = rx_rad.sort_values("rms_dr_kpc", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(rx_rad))
    colors_b = [
        CANONICAL_ARM_COLORS["Scutum-Centaurus"] if "Sct-Cen" in s else MODEL_COLORS["R19"]
        for s in rx_rad["short"]
    ]
    ax_b.barh(y_pos, 1000.0 * rx_rad["rms_dr_kpc"], height=0.60, color=colors_b, alpha=0.90, edgecolor=NAVY, linewidth=0.6)
    for i, row in rx_rad.iterrows():
        val_pc = 1000.0 * row["rms_dr_kpc"]
        ax_b.text(val_pc + 10.0, i, f"{val_pc:.0f} pc", va="center", ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(rx_rad["short"].tolist(), fontsize=12.6, fontweight="bold", color=DARK_SLATE)
    ax_b.set_xlim(0, 620)
    ax_b.set_xlabel("Radial RMS difference (pc)", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.tick_params(axis="x", labelsize=17.0)

    g_rx = nearest_df[(nearest_df["mode"] == "geometry_only") & (nearest_df["direction"] == "R19->X23")]
    g_xr = nearest_df[(nearest_df["mode"] == "geometry_only") & (nearest_df["direction"] == "X23->R19")]
    med_rx = float(g_rx["median_dist_kpc"].iloc[0]) * 1000.0 if len(g_rx) else float("nan")
    med_xr = float(g_xr["median_dist_kpc"].iloc[0]) * 1000.0 if len(g_xr) else float("nan")
    fig.text(
        0.5,
        0.042,
        f"Geometry-only nearest-curve medians: R19→X23 = {med_rx:.0f} pc, X23→R19 = {med_xr:.0f} pc. "
        "Note: 199 of 204 X23 masers overlap R19 (not independent).\n"
        "D25 is omitted from whole-curve distances here because its −90° to 0° fitting domain barely overlaps the maser models.",
        fontsize=13.5,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_a5_constrained_vs_unconstrained(
    models: dict[str, list[SpiralSegment]],
    out_path: Path,
    q4_tangency_priors: list[dict] | None = None,
) -> None:
    """Figure A5: Full-circle (-180 to +180 deg) azimuthal coverage plus R19 Q4 tangency priors."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Azimuthal Coverage Across the Full Galactic Circle", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Direct fitting intervals and complementary fourth-quadrant gas-emission tangency priors", fontsize=22.4, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    card_w = 1.0 - 2 * margin_x
    card_y = 0.125
    card_h = 0.715
    hbar_h = _draw_card_header(fig, margin_x, card_y, card_w, card_h, "A", "Full-Circle Observational Constraints (−180° to +180°)", "Far side remains largely outside direct parallax and Cepheid fitting intervals", badge_color=NAVY, title_pt=22.0, subtitle_pt=20.2)
    ax = fig.add_axes([margin_x + 0.185, card_y + 0.095, card_w - 0.215, card_h - hbar_h - 0.125])
    ax.set_facecolor("white")
    ax.grid(True, axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.8)

    rows = []
    for key, col in (("D25_fitted", MODEL_COLORS["D25"]), ("X23_maser", MODEL_COLORS["X23"]), ("R19_fitted", MODEL_COLORS["R19"])):
        for seg in models[key]:
            rows.append((f"{seg.model_id}: {seg.arm_name}", seg.segment_id, seg.azimuth_min_deg, seg.azimuth_max_deg, col))

    y_pos = np.arange(len(rows))
    ax.axvspan(-180, -90, color="#f1f5f9", alpha=0.80, zorder=0)
    ax.axvspan(-90, 0, color="#fef3c7", alpha=0.45, zorder=0)
    ax.axvspan(0, 160, color="#e0f2fe", alpha=0.32, zorder=0)
    ax.axvspan(160, 180, color="#f1f5f9", alpha=0.80, zorder=0)
    ax.axvline(0, color=NAVY, lw=1.3, ls="--", zorder=2)

    prior_map = {p["segment_id"]: p for p in (q4_tangency_priors or [])}
    seg_by_id = {s.segment_id: s for segs in models.values() for s in segs}
    for i, (label, seg_id, b0, b1, col) in enumerate(rows):
        ax.barh(i, b1 - b0, left=b0, height=0.62, color=col, alpha=0.90, edgecolor=NAVY, linewidth=0.5, zorder=3)
        if seg_id in prior_map and seg_id in seg_by_id:
            seg = seg_by_id[seg_id]
            tans_q4 = find_tangencies(
                seg,
                solar_radius_kpc=seg.native_solar_radius_kpc,
                beta_min_deg=-120.0,
                beta_max_deg=0.0,
            )
            l_target = float(prior_map[seg_id]["fitted_longitude_deg"])
            if tans_q4:
                best = min(tans_q4, key=lambda t: abs(t["galactic_longitude_deg"] - l_target))
                beta_tan = float(best["beta_deg"])
                ax.scatter([beta_tan], [i], marker="D", s=95, facecolor="#f5b700", edgecolor=NAVY, linewidth=1.3, zorder=6)

    ax.axvline(157.76, color=MODEL_COLORS["X23"], lw=1.8, ls=":", zorder=4)
    ax.text(154.0, 0.35, "X23 P-S\nintersection\n(157.8°)", color=MODEL_COLORS["X23"], fontsize=12.0, fontweight="bold", ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=MODEL_COLORS["X23"], alpha=0.92))
    ax.text(-135, len(rows) - 0.8, "No direct Table 2\nfit coverage", color=MUTED_SLATE, fontsize=12.2, fontweight="bold", style="italic", ha="center", va="top")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13.0, fontweight="bold", color=DARK_SLATE)
    ax.set_xlim(-180, 180)
    ax.set_xticks(np.arange(-180, 181, 45))
    ax.set_xlabel("Galactocentric azimuth β (deg)   [β < 0°: Q3/Q4 side | β > 0°: Q1/Q2 side]", fontsize=19.6, fontweight="bold", color=SLATE, labelpad=8)
    ax.tick_params(axis="x", labelsize=17.0)

    handles = [
        patches.Patch(facecolor=MODEL_COLORS["R19"], edgecolor=NAVY, label="R19 parallax fit"),
        patches.Patch(facecolor=MODEL_COLORS["X23"], edgecolor=NAVY, label="X23 maser fit"),
        patches.Patch(facecolor=MODEL_COLORS["D25"], edgecolor=NAVY, label="D25 Cepheid ridge"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#f5b700", markeredgecolor=NAVY, markersize=9, label="Model-inferred Q4 tangency (±2° prior)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=False, prop={"size": 14.4, "weight": "bold"}, labelcolor=NAVY, columnspacing=1.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_fig_a6_parameter_sensitivity(
    models: dict[str, list[SpiralSegment]],
    out_path: Path,
) -> None:
    """Figure A6: Parameter-uncertainty growth distinguishing fitted and extrapolated intervals."""
    _apply_rcparams()
    fig = plt.figure(figsize=(15.6, 8.775), dpi=300, facecolor="white")
    fig.text(0.5, 0.945, "Parameter Sensitivity Under Extrapolation", fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.892, "Marginal ±1σ propagation (first-order & 5,000 Monte Carlo draws)", fontsize=24.0, style="italic", color=MUTED_SLATE, ha="center", va="center")

    margin_x = 0.035
    gap_x = 0.030
    card_w = (1.0 - 2 * margin_x - gap_x) / 2.0
    card_y = 0.140
    card_h = 0.700

    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    r19_map = {s.segment_id: s for s in models["R19_fitted"]}
    d25_map = {s.segment_id: s for s in models["D25_fitted"]}

    x0_a = margin_x
    hbar_a = _draw_card_header(fig, x0_a, card_y, card_w, card_h, "A", "X23 Sagittarius vs. Perseus", "Solid: fitted · Dotted: extrapolated", badge_color=MODEL_COLORS["X23"], subtitle_pt=20.4)
    ax_a = fig.add_axes([x0_a + 0.068, card_y + 0.088, card_w - 0.095, card_h - hbar_a - 0.115])
    ax_a.set_facecolor("white")
    ax_a.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8)

    b_grid = np.linspace(-10, 175, 220)
    for seg, col, lbl in (
        (x23_map["X23_maser_Perseus"], CANONICAL_ARM_COLORS["Perseus"], "X23 Perseus (11.0° ± 1.1°)"),
        (x23_map["X23_maser_Sagittarius"], CANONICAL_ARM_COLORS["Sagittarius-Carina"], "X23 Sagittarius (1.3° ± 5.1°)"),
    ):
        env = monte_carlo_radius_envelope(b_grid, seg, n_samples=5000, seed=42)
        in_fit = (b_grid >= seg.azimuth_min_deg) & (b_grid <= seg.azimuth_max_deg)
        ax_a.fill_between(b_grid, env["p16_kpc"], env["p84_kpc"], where=in_fit, color=col, alpha=0.28, zorder=2)
        ax_a.fill_between(b_grid, env["p16_kpc"], env["p84_kpc"], where=~in_fit, color=col, alpha=0.11, hatch="//", edgecolor=col, linewidth=0.0, zorder=1)
        r_nom = seg.radius(b_grid)
        ax_a.plot(b_grid[in_fit], r_nom[in_fit], color=col, lw=3.0, ls="-", label=lbl, zorder=5)
        lo_mask = b_grid <= seg.azimuth_min_deg
        hi_mask = b_grid >= seg.azimuth_max_deg
        if np.any(lo_mask):
            ax_a.plot(b_grid[lo_mask], r_nom[lo_mask], color=col, lw=2.2, ls=":", zorder=4)
        if np.any(hi_mask):
            ax_a.plot(b_grid[hi_mask], r_nom[hi_mask], color=col, lw=2.2, ls=":", zorder=4)
    ax_a.axvline(150.0, color=CANONICAL_ARM_COLORS["Sagittarius-Carina"], lw=1.3, ls=":", alpha=0.9)
    ax_a.axvline(157.76, color=NAVY, lw=1.4, ls="--", alpha=0.8)
    ax_a.text(148.5, 11.1, "Sgr fit\nend 150°", fontsize=12.5, ha="right", color=CANONICAL_ARM_COLORS["Sagittarius-Carina"], fontweight="bold")
    ax_a.set_xlim(-10, 175)
    ax_a.set_ylim(3.0, 12.6)
    ax_a.set_xlabel("Galactocentric azimuth β (deg)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.set_ylabel("Galactocentric radius R (kpc)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    ax_a.tick_params(labelsize=17.0)
    ax_a.legend(loc="lower left", fontsize=13.5, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    x0_b = margin_x + card_w + gap_x
    hbar_b = _draw_card_header(fig, x0_b, card_y, card_w, card_h, "B", "Relative Radius Uncertainty", r"$\sigma_R / R$ vs. $|\beta - \beta_{\mathrm{ref}}|$", badge_color=MODEL_COLORS["D25"])
    ax_b = fig.add_axes([x0_b + 0.068, card_y + 0.088, card_w - 0.095, card_h - hbar_b - 0.115])
    ax_b.set_facecolor("white")
    ax_b.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.8)

    d_beta = np.linspace(0, 100, 200)
    for seg, col, ls, lbl in (
        (x23_map["X23_maser_Sagittarius"], CANONICAL_ARM_COLORS["Sagittarius-Carina"], "-", "X23 Sagittarius (1.3° ± 5.1°)"),
        (d25_map["D25_Perseus"], MODEL_COLORS["D25"], "-", "D25 Perseus (21.5° ± 3.1°)"),
        (r19_map["R19_Perseus"], MODEL_COLORS["R19"], "--", "R19 Perseus (β > 40°, 8.7° ± 2.7°)"),
        (x23_map["X23_maser_Perseus"], MODEL_COLORS["X23"], "-", "X23 Perseus (11.0° ± 1.1°)"),
    ):
        b_eval = seg.reference_azimuth_deg + d_beta
        _, _, sig_lnr = first_order_radius_sigma(b_eval, seg)
        ax_b.plot(d_beta, 100.0 * sig_lnr, color=col, lw=2.8, ls=ls, label=lbl)
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 22)
    ax_b.set_xlabel(r"$|\beta - \beta_{\mathrm{ref}}|$ (deg)", fontsize=19.8, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.set_ylabel(r"First-order $\sigma_R / R$ (%)", fontsize=19.4, fontweight="bold", color=SLATE, labelpad=6)
    ax_b.tick_params(labelsize=17.0)
    ax_b.legend(loc="upper left", fontsize=13.5, frameon=True, facecolor="white", edgecolor=CARD_BORDER)

    fig.text(
        0.5,
        0.042,
        "Independent marginal uncertainties only (parameter covariances are not published); shaded bands show individual-curve sensitivity,\nnot the uncertainty of the Perseus–Sagittarius intersection position itself.",
        fontsize=13.8,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
