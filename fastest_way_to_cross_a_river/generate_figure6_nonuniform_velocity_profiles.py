#!/usr/bin/env python3
"""Generate Figure 6: Influence of Current Strength and Velocity Profile Shape.

Produces both the master vector SVG and PNG (2400 x 1872 px, 300 dpi)
extending Figure 5A from uniform to spatially varying longitudinal currents w(Y) = beta * f(Y)
defined by the normalized Beta-family profile Eq. (13):
  A — Weak current         (beta = 0.4, blue header)
  B — Intermediate current (beta = 0.8, orange header)
  C — Strong current       (beta = 1.2, red header)

Compares four representative profile shapes (Uniform a=b=0, Parabolic a=b=1,
Generalized symmetric a=b=0.4, Asymmetric a=0.5, b=0.2) at identical spatial and
velocity scales, using the exact typography, card chrome, and font-size hierarchy of
Figures 3–5 (8.0 x 6.24 in canvas, LOG_W = 10.0, FS = 0.80).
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
from scipy.special import beta as beta_fn

# Paths
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "river_crossing_nonuniform_velocity_profiles.png"
OUTPUT_SVG = IMAGES_DIR / "river_crossing_nonuniform_velocity_profiles.svg"

# Canvas & Figure 5 exact scaling parity (8.0 x 6.24 in @ 300 dpi = 2400 x 1872 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W, FIG_H = 8.0, 6.24
LOG_W, LOG_H = 10.0, 7.80
FS = FIG_W / LOG_W  # 0.80


def fs(pt: float) -> float:
    """Scale Figures 3–5 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 3–5 linewidth to physical canvas."""
    return width * FS


# Unified Figures 3–5 card & text palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"

# Panel header mean-current-strength accents (exact match to Figure 5A)
COLOR_BETA_04 = "#438DCB"  # Weak current (beta = 0.4) — Blue
COLOR_BETA_08 = "#D78B37"  # Intermediate current (beta = 0.8) — Orange
COLOR_BETA_12 = "#C93B2B"  # Strong current (beta = 1.2) — Red

# Persistent model-family curve colors (reusable across subsequent theoretical & empirical figures)
COLOR_UNIFORM = "#64748B"      # Uniform (a = b = 0) — Slate dashed
COLOR_PARABOLIC = "#438DCB"    # Parabolic (a = b = 1) — Blue solid
COLOR_GEN_SYM = "#22978B"      # Generalized symmetric (a = b = 0.4) — Teal solid
COLOR_ASYMMETRIC = "#9060B4"   # Asymmetric (a = 0.5, b = 0.2) — Purple solid
COLOR_REF = "#888888"          # Critical reference w = 1 — Medium gray fine-dashed

DASH_UNIFORM = (0, (5.4, 2.6))
DASH_REF = (0, (2.2, 2.0))

CARD_HALO = [pe.withStroke(linewidth=lw(3.2), foreground=CARD_BG)]

PROFILE_MODELS = [
    {
        "name": "Uniform",
        "params_label": "a = b = 0",
        "a": 0.0,
        "b": 0.0,
        "color": COLOR_UNIFORM,
        "linestyle": DASH_UNIFORM,
        "lw": 2.65,
    },
    {
        "name": "Parabolic",
        "params_label": "a = b = 1",
        "a": 1.0,
        "b": 1.0,
        "color": COLOR_PARABOLIC,
        "linestyle": "-",
        "lw": 2.80,
    },
    {
        "name": "Generalized symmetric",
        "params_label": "a = b = 0.4",
        "a": 0.4,
        "b": 0.4,
        "color": COLOR_GEN_SYM,
        "linestyle": "-",
        "lw": 2.80,
    },
    {
        "name": "Asymmetric",
        "params_label": "a = 0.5, b = 0.2",
        "a": 0.5,
        "b": 0.2,
        "color": COLOR_ASYMMETRIC,
        "linestyle": "-",
        "lw": 2.80,
    },
]


def evaluate_shape_function(y_norm: np.ndarray, a: float, b: float) -> np.ndarray:
    """Evaluate exact normalized shape function f(Y) = Y^a (1 - Y)^b / B(a + 1, b + 1)."""
    if a == 0.0 and b == 0.0:
        return np.ones_like(y_norm, dtype=float)
    norm_const = float(beta_fn(a + 1.0, b + 1.0))
    # Evaluate cleanly at endpoints Y = 0 and Y = 1 without 0**0 ambiguity
    term_left = np.ones_like(y_norm) if a == 0.0 else np.power(y_norm, a)
    term_right = np.ones_like(y_norm) if b == 0.0 else np.power(1.0 - y_norm, b)
    return (term_left * term_right) / norm_const


def style_scientific_axes(ax: plt.Axes) -> None:
    """Apply clean scientific plot styling seamlessly integrated into the panel card (matches Fig. 5)."""
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.25))
    ax.spines["bottom"].set_linewidth(lw(1.25))
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fs(12.2),
        colors=SLATE,
        width=lw(1.1),
        length=4.0 * FS,
        pad=4.0 * FS,
    )
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.9), linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def create_figure(
    png_path: Path = OUTPUT_PNG,
    svg_path: Path = OUTPUT_SVG,
    dpi: int = 300,
) -> None:
    """Compose and render 1x3 Figure 6 to SVG and PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    # Analytical coordinate grid (>= 1,001 points per specification)
    y_grid = np.linspace(0.0, 1.0, 2001)
    f_shapes: dict[str, np.ndarray] = {}
    for model in PROFILE_MODELS:
        f_vals = evaluate_shape_function(y_grid, model["a"], model["b"])
        integral = float(np.trapezoid(f_vals, y_grid))
        if abs(integral - 1.0) > 2e-4:
            raise ValueError(f"Normalization check failed for {model['name']}: integral={integral:.6f}")
        f_shapes[model["name"]] = f_vals
        if model["a"] == 0.0 and model["b"] == 0.0:
            max_loc_str = "all Y in [0, 1]"
        else:
            imax = int(np.argmax(f_vals))
            max_loc_str = f"Y = {y_grid[imax]:.3f}"
        print(
            f"Model '{model['name']:21s}' ({model['params_label']:16s}): "
            f"int f(Y) dY = {integral:.6f}, f_max = {f_vals.max():.4f} at {max_loc_str}"
        )

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list = []

    # 1. Global Header (exact Figure 5 title & enlarged subtitle)
    t_main = ax_bg.text(
        5.0,
        7.55,
        "Influence of Current Strength and Velocity Profile Shape",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_glob_sub = ax_bg.text(
        5.0,
        7.21,
        "Dimensionless longitudinal velocity profiles for three mean current strengths",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 6.98, LOG_H))
    checked_texts.append(("Main subtitle", t_glob_sub, 0.05, LOG_W - 0.05, 6.98, LOG_H))

    # 2. Three Side-by-Side Panel Cards
    # Panel A card is slightly wider purely to house the shared 2-line vertical axis title,
    # while ALL THREE plot axes share the exact same physical width (ax_w) and height (ax_h)!
    margin_x = 0.14
    gap_x = 0.14
    card_w_a = 3.52
    card_w_bc = (LOG_W - 2.0 * margin_x - 2.0 * gap_x - card_w_a) / 2.0  # 2.96

    bar_y = 0.08
    bar_h = 1.84  # top = 1.92

    card_y = 2.06
    card_h = 4.90  # top = 6.96
    hbar_h = 0.76
    badge_r = 0.138

    ax_w = 2.22
    ax_h = 2.90
    ax_y = card_y + 1.02  # leaves generous room below for ticks, enlarged 2-line bank labels, and x-label

    panels_spec = [
        {
            "letter": "A",
            "title": "Weak current",
            "subtitle": "β = 0.4",
            "beta": 0.4,
            "accent": COLOR_BETA_04,
            "tint": "#EDF5FC",
            "border": "#A8CEEE",
            "px": margin_x,
            "pw": card_w_a,
            "ax_x_off": 1.08,
            "show_ylabel": True,
        },
        {
            "letter": "B",
            "title": "Intermediate current",
            "subtitle": "β = 0.8",
            "beta": 0.8,
            "accent": COLOR_BETA_08,
            "tint": "#FDF6ED",
            "border": "#EAC090",
            "px": margin_x + card_w_a + gap_x,
            "pw": card_w_bc,
            "ax_x_off": 0.52,
            "show_ylabel": False,
        },
        {
            "letter": "C",
            "title": "Strong current",
            "subtitle": "β = 1.2",
            "beta": 1.2,
            "accent": COLOR_BETA_12,
            "tint": "#FDF3F2",
            "border": "#F0B9B3",
            "px": margin_x + card_w_a + gap_x + card_w_bc + gap_x,
            "pw": card_w_bc,
            "ax_x_off": 0.52,
            "show_ylabel": False,
        },
    ]

    for spec in panels_spec:
        px, pw = spec["px"], spec["pw"]
        beta_val = spec["beta"]

        # Card body
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, card_y),
                pw,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=lw(1.15),
                zorder=1,
            )
        )
        # Tinted header strip
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, card_y + card_h - hbar_h),
                pw,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=spec["tint"],
                edgecolor=spec["border"],
                linewidth=lw(1.05),
                zorder=2,
            )
        )

        y_top = card_y + card_h
        badge_cx = px + 0.22
        title_y = y_top - 0.225
        sub_y = y_top - 0.540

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
            badge_cx + badge_r + 0.08,
            title_y,
            spec["title"],
            fontsize=fs(14.0),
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
        checked_texts.append((f"{spec['letter']} title", t_title, px, px + pw, y_top - hbar_h, y_top))
        checked_texts.append((f"{spec['letter']} subtitle", t_sub, px, px + pw, y_top - hbar_h, y_top))

        # Plot axes (identical ax_w and ax_h across A, B, and C)
        ax = fig.add_axes(
            [(px + spec["ax_x_off"]) / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H],
            zorder=3,
        )
        style_scientific_axes(ax)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 2.0)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_yticklabels(["0.0", "0.5", "1.0", "1.5", "2.0"])

        if spec["show_ylabel"]:
            yl = ax.set_ylabel(
                "Dimensionless longitudinal current,\n"
                + r"$\mathbfit{w}(\mathbfit{Y}) = \mathbfit{u}_{\mathbfit{x}}/\mathbfit{V}$",
                fontsize=fs(12.8),
                fontweight="bold",
                color=NAVY,
                labelpad=5.5 * FS,
                linespacing=1.15,
                y=0.415,
            )
            checked_texts.append(("A ylabel", yl, px, px + spec["ax_x_off"], card_y + 0.05, y_top - hbar_h - 0.02))

        # Two-line bank annotations beneath Y = 0 and Y = 1 (wide central gap, consistent with Figure 5A)
        t_dep = ax.text(
            -0.03,
            -0.115,
            "Departure\nbank",
            transform=ax.transAxes,
            fontsize=fs(12.4),
            style="italic",
            color=MUTED_SLATE,
            ha="left",
            va="top",
            linespacing=1.08,
        )
        t_dest = ax.text(
            1.03,
            -0.115,
            "Destination\nbank",
            transform=ax.transAxes,
            fontsize=fs(12.4),
            style="italic",
            color=MUTED_SLATE,
            ha="right",
            va="top",
            linespacing=1.08,
        )
        checked_texts.append((f"{spec['letter']} dep", t_dep, px, px + pw, card_y, ax_y))
        checked_texts.append((f"{spec['letter']} dest", t_dest, px, px + pw, card_y, ax_y))

        # Horizontal axis title centered on the card midpoint
        xlabel_axes_x = (0.5 * pw - spec["ax_x_off"]) / ax_w if spec["letter"] != "A" else 0.44
        xl = ax.set_xlabel(
            r"Transverse coordinate, $\mathbfit{Y} = \mathbfit{y}/\mathbfit{L}$",
            fontsize=fs(11.8),
            fontweight="bold",
            color=NAVY,
            labelpad=33.5 * FS,
            x=xlabel_axes_x,
        )
        checked_texts.append((f"{spec['letter']} xlabel", xl, px, px + pw, card_y, ax_y))

        # Critical reference line w = 1 (visually distinct short dash, no shaded region)
        ax.axhline(1.0, color=COLOR_REF, linewidth=lw(1.55), linestyle=DASH_REF, zorder=3)
        if spec["letter"] == "A":
            ax.text(
                0.03,
                1.055,
                r"$w = 1$ (boat speed)",
                fontsize=fs(13.8),
                color="#555555",
                ha="left",
                va="bottom",
                path_effects=CARD_HALO,
                zorder=5,
            )

        # Plot all four analytical velocity profiles w(Y) = beta * f(Y)
        for idx_m, model in enumerate(PROFILE_MODELS):
            w_vals = beta_val * f_shapes[model["name"]]
            ax.plot(
                y_grid,
                w_vals,
                color=model["color"],
                linewidth=lw(model["lw"]),
                linestyle=model["linestyle"],
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=4 + idx_m * 0.2,
            )

    # 3. Shared Bottom Rounded Legend Container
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

    # Top band of legend: 4 profile models with centered vertical stacks (name above, line middle, params below)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()

    swatch_w = 0.89
    col_gap = 0.72
    col_widths = []
    for model in PROFILE_MODELS:
        t1 = ax_bg.text(0, 0, model["name"], fontsize=fs(14.2), fontweight="bold")
        t2 = ax_bg.text(0, 0, model["params_label"], fontsize=fs(14.0), style="italic")
        fig.canvas.draw()
        w1 = t1.get_window_extent(renderer=renderer).transformed(inv_t).width
        w2 = t2.get_window_extent(renderer=renderer).transformed(inv_t).width
        col_widths.append(max(w1, w2, swatch_w))
        t1.remove()
        t2.remove()

    total_row1_w = sum(col_widths) + col_gap * (len(PROFILE_MODELS) - 1)
    cur_x = 5.0 - 0.5 * total_row1_w
    y_name = bar_y + 1.56
    y_swatch = bar_y + 1.30
    y_param = bar_y + 1.02

    for model, cw in zip(PROFILE_MODELS, col_widths):
        cx = cur_x + 0.5 * cw
        ax_bg.add_line(
            Line2D(
                [cx - 0.5 * swatch_w, cx + 0.5 * swatch_w],
                [y_swatch, y_swatch],
                color=model["color"],
                lw=lw(3.0),
                linestyle=model["linestyle"],
                dash_capstyle="butt",
                solid_capstyle="round",
                zorder=4,
            )
        )
        tn = ax_bg.text(
            cx,
            y_name,
            model["name"],
            fontsize=fs(14.2),
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            zorder=4,
        )
        tp = ax_bg.text(
            cx,
            y_param,
            model["params_label"],
            fontsize=fs(14.0),
            style="italic",
            color=SLATE,
            ha="center",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"Leg '{model['name']}'", tn, margin_x, margin_x + full_w, bar_y, bar_y + bar_h))
        checked_texts.append((f"Param '{model['params_label']}'", tp, margin_x, margin_x + full_w, bar_y, bar_y + bar_h))
        cur_x += cw + col_gap

    # Subtle horizontal divider inside legend container
    ax_bg.plot(
        [margin_x + 0.35, margin_x + full_w - 0.35],
        [bar_y + 0.78, bar_y + 0.78],
        color="#E2E8F0",
        lw=lw(0.95),
        zorder=2,
    )

    # Bottom band of legend: Line 1 = reference line key, Line 2 = equal-mean-strength scientific note
    ref_label = "Local current speed equals boat speed (w = 1)"
    note_label = "All profiles within each panel have the same mean current strength β."
    t_ref_tmp = ax_bg.text(0, 0, ref_label, fontsize=fs(14.6), fontweight="bold")
    fig.canvas.draw()
    w_ref = t_ref_tmp.get_window_extent(renderer=renderer).transformed(inv_t).width
    t_ref_tmp.remove()

    ref_swatch_w = 0.44
    total_ref_w = ref_swatch_w + 0.12 + w_ref
    rx = 5.0 - 0.5 * total_ref_w
    ry_ref = bar_y + 0.54
    ry_note = bar_y + 0.21

    ax_bg.add_line(
        Line2D(
            [rx, rx + ref_swatch_w],
            [ry_ref, ry_ref],
            color=COLOR_REF,
            lw=lw(2.1),
            linestyle=DASH_REF,
            zorder=4,
        )
    )
    t_ref = ax_bg.text(
        rx + ref_swatch_w + 0.12,
        ry_ref - 0.004,
        ref_label,
        fontsize=fs(14.6),
        fontweight="bold",
        color="#475569",
        ha="left",
        va="center",
        zorder=4,
    )
    t_note = ax_bg.text(
        5.0,
        ry_note,
        note_label,
        fontsize=fs(14.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=4,
    )
    checked_texts.append(("Ref line key", t_ref, margin_x, margin_x + full_w, bar_y, bar_y + bar_h))
    checked_texts.append(("Mean beta note", t_note, margin_x, margin_x + full_w, bar_y, bar_y + bar_h))

    # Programmatic 2D bounding-box verification
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()
    for name, txt, xmin, xmax, ymin, ymax in checked_texts:
        bb = txt.get_window_extent(renderer=renderer).transformed(inv_t)
        pad_l = bb.x0 - xmin
        pad_r = xmax - bb.x1
        pad_b = bb.y0 - ymin
        pad_t = ymax - bb.y1
        if min(pad_l, pad_r, pad_b, pad_t) < 0.03:
            print(
                f"  [WARN] Tight fit for {name}: L={pad_l:.3f}, R={pad_r:.3f}, B={pad_b:.3f}, T={pad_t:.3f}"
            )
        else:
            print(
                f"  [FIT] {name:28s}: L={pad_l:.3f}, R={pad_r:.3f}, B={pad_b:.3f}, T={pad_t:.3f}"
            )

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
