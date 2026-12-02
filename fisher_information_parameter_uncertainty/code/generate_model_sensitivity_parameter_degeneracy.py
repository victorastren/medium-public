#!/usr/bin/env python3
"""
generate_model_sensitivity_parameter_degeneracy.py

Generates Figure 5 ("Model Sensitivity and Parameter Degeneracy") for Section 2
("Fisher information and parameter identifiability", subsection
"Parameter identifiability and model sensitivity") of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Two-panel geometric schematic illustrating vector addition in a 2D prediction
space, delta N ~= delta theta_1 * j_1 + delta theta_2 * j_2, for the same
parameter perturbation delta theta = (1, -1)^T:
  - Panel A: Linearly independent sensitivity vectors (J_A, angle 67.4 deg,
    ||delta N_A||_2 ~= 1.031)
  - Panel B: Nearly linearly dependent sensitivity vectors (J_B, angle 2.5 deg,
    ||delta N_B||_2 ~= 0.071, factor ~14.6 smaller)

Output:
  images/model_sensitivity_parameter_degeneracy.png (16:9, 300 dpi)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import ConnectionPatch, FancyArrowPatch
from matplotlib.legend_handler import HandlerPatch
from matplotlib.ticker import FixedLocator, FixedFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "model_sensitivity_parameter_degeneracy.png"


class ArrowLegendHandler(HandlerPatch):
    """Draws a crisp horizontal colored arrow in the shared bottom legend."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        p = FancyArrowPatch(
            (xdescent, ydescent + 0.5 * height),
            (xdescent + width, ydescent + 0.5 * height),
            arrowstyle="-|>,head_length=8.5,head_width=5.2",
            color=orig_handle.get_edgecolor(),
            linewidth=3.4,
            mutation_scale=1.0,
        )
        p.set_transform(trans)
        return [p]


def verify_geometry():
    """Compute and verify exact illustrative Jacobians, angles, and norms."""
    J_A = np.array([[1.0, 0.20], [0.15, 0.80]], dtype=float)
    J_B = np.array([[1.0, 0.95], [0.15, 0.10]], dtype=float)
    dtheta = np.array([1.0, -1.0], dtype=float)

    def analyze(J):
        j1, j2 = J[:, 0], J[:, 1]
        c1 = dtheta[0] * j1
        c2 = dtheta[1] * j2
        dN = c1 + c2
        cos_ang = np.dot(j1, j2) / (np.linalg.norm(j1) * np.linalg.norm(j2))
        angle_deg = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
        norm_dN = float(np.linalg.norm(dN))
        return c1, c2, dN, angle_deg, norm_dN

    c1_A, c2_A, dN_A, ang_A, norm_A = analyze(J_A)
    c1_B, c2_B, dN_B, ang_B, norm_B = analyze(J_B)

    assert np.isclose(ang_A, 67.4, atol=0.1), f"Unexpected angle A: {ang_A}"
    assert np.isclose(ang_B, 2.5, atol=0.1), f"Unexpected angle B: {ang_B}"
    assert np.isclose(norm_A, 1.031, atol=1e-3), f"Unexpected norm A: {norm_A}"
    assert np.isclose(norm_B, 0.071, atol=1e-3), f"Unexpected norm B: {norm_B}"

    print(
        f"[Verified Geometry] Panel A: angle={ang_A:.2f} deg, ||dN_A||={norm_A:.4f} | "
        f"Panel B: angle={ang_B:.2f} deg, ||dN_B||={norm_B:.4f} | ratio={norm_A / norm_B:.2f}x"
    )
    return (c1_A, c2_A, dN_A), (c1_B, c2_B, dN_B)


def draw_vector(ax, start, end, color, lw=3.4, mutation_scale=22, zorder=4):
    """Draw a crisp vector arrow from start to end with zero shrink at both ends."""
    arrow = FancyArrowPatch(
        posA=tuple(start),
        posB=tuple(end),
        arrowstyle="-|>,head_length=0.62,head_width=0.36",
        color=color,
        linewidth=lw,
        mutation_scale=mutation_scale,
        shrinkA=0.0,
        shrinkB=0.0,
        joinstyle="miter",
        capstyle="round",
        zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    (c1_A, c2_A, dN_A), (c1_B, c2_B, dN_B) = verify_geometry()

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.25,
    })

    # Palette consistent with Figures 1-4
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"
    AXIS_ZERO = "#94a3b8"

    BLUE_MAIN = "#2563eb"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    GREEN_MAIN = "#059669"

    # 15.6 x 9.75 in canvas (matching Figure 4's 1.6:1 aspect ratio, 4680 x 2925 px at 300 dpi)
    # Identical 15.6 in width to Figures 2, 3 & 4 so every pt size matches identically at 680px Medium width,
    # while providing generous plot height so equal-aspect plots fill both cards cleanly with a larger inset.
    fig_w, fig_h = 15.6, 9.75
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # Global Title & Subtitle with Eq. (8) vector-addition formula
    fig.text(
        0.50, 0.960,
        "Model Sensitivity and Parameter Degeneracy",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig.text(
        0.50, 0.905,
        r"Vector addition of parameter contributions in prediction space:  $\delta\mathbf{N} \simeq \delta\theta_1\,\mathbf{j}_1 + \delta\theta_2\,\mathbf{j}_2$",
        fontsize=24.0, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    # Full-canvas background axes for rounded panel cards and headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    y_card = 0.098
    h_card = 0.764
    x1, w1 = 0.008, 0.486
    x2, w2 = 0.506, 0.486
    hbar_h = 0.160
    top_card = y_card + h_card

    panels_spec = [
        (
            x1, w1, "A", "Linearly Independent\nSensitivity Vectors",
            "Distinct directions in prediction space",
            BLUE_MAIN, BLUE_BG, BLUE_BORDER,
        ),
        (
            x2, w2, "B", "Nearly Linearly Dependent\nSensitivity Vectors",
            "Nearly collinear directions in prediction space",
            ORANGE_MAIN, ORANGE_BG, ORANGE_BORDER,
        ),
    ]

    for px, pw, letter, title, subtitle, acc_col, bg_tint, bdr_col in panels_spec:
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card), pw, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, top_card - hbar_h), pw, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))

        badge_x = px + 0.023
        title_y = top_card - 0.054
        r_x = 0.0142
        r_y = r_x * (fig_w / fig_h)
        ax_bg.add_patch(patches.Ellipse(
            (badge_x, title_y), width=2.0 * r_x, height=2.0 * r_y,
            facecolor=acc_col, edgecolor="none", zorder=3,
        ))
        ax_bg.text(
            badge_x, title_y - 0.001, letter,
            fontsize=19.8, fontweight="bold", color=BG_WHITE,
            ha="center", va="center", zorder=4,
        )

        ax_bg.text(
            badge_x + 0.0265, title_y, title,
            fontsize=22.0, fontweight="bold", color=NAVY,
            ha="left", va="center", linespacing=1.10, zorder=4,
        )
        ax_bg.text(
            px + 0.012, top_card - 0.132, subtitle,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )

    # Identical plot geometry filling both cards tightly with equal geometric aspect ratio
    plot_y = y_card + 0.102
    plot_h = h_card - hbar_h - 0.128
    plot_left_pad = 0.088
    plot_right_pad = 0.018
    plot_w = w1 - plot_left_pad - plot_right_pad

    # Shared axis limits whose aspect ratio (1.88 / 1.60 = 1.175) matches the plot box cleanly
    # so equal-aspect plots fill the entire card width with zero wasted margins
    XLIM = (-0.46, 1.42)
    YLIM = (-0.98, 0.62)
    X_TICKS = [-0.5, 0.0, 0.5, 1.0]
    Y_TICKS = [-1.0, -0.5, 0.0, 0.5]
    X_LABELS = ["−0.5", "0", "0.5", "1.0"]
    Y_LABELS = ["−1.0", "−0.5", "0", "0.5"]

    def style_vector_axes(ax):
        ax.set_facecolor(BG_WHITE)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
        ax.xaxis.set_major_formatter(FixedFormatter(X_LABELS))
        ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
        ax.yaxis.set_major_formatter(FixedFormatter(Y_LABELS))
        ax.grid(True, linestyle="--", linewidth=0.9, color=GRID_COLOR, zorder=1)
        ax.set_axisbelow(True)
        # Subtle Cartesian origin axes
        ax.axhline(0.0, color=AXIS_ZERO, linewidth=1.2, zorder=2)
        ax.axvline(0.0, color=AXIS_ZERO, linewidth=1.2, zorder=2)
        ax.scatter([0.0], [0.0], s=32, facecolor=DARK_SLATE, edgecolor=BG_WHITE, linewidth=0.9, zorder=6)
        ax.tick_params(axis="both", which="major", labelsize=18.8, labelcolor=DARK_SLATE, length=5.5, width=1.2, color="#94a3b8", pad=6)
        ax.set_xlabel(r"$\delta N_1$", fontsize=23.2, color=SLATE, labelpad=7)
        ax.set_ylabel(r"$\delta N_2$", fontsize=23.2, color=SLATE, labelpad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")

    # =========================================================================
    # PANEL A: Linearly independent sensitivity vectors (parallelogram addition)
    # =========================================================================
    ax1 = fig.add_axes([x1 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    style_vector_axes(ax1)

    # Dashed parallelogram completion lines
    ax1.plot(
        [c1_A[0], dN_A[0]], [c1_A[1], dN_A[1]],
        color=GUIDE_GREY, linestyle="--", linewidth=1.65, alpha=0.80, zorder=3,
    )
    ax1.plot(
        [c2_A[0], dN_A[0]], [c2_A[1], dN_A[1]],
        color=GUIDE_GREY, linestyle="--", linewidth=1.65, alpha=0.80, zorder=3,
    )

    # Blue (first parameter), Orange (second parameter), Green (resulting variation)
    draw_vector(ax1, (0.0, 0.0), c1_A, BLUE_MAIN, lw=3.6, mutation_scale=22, zorder=4)
    draw_vector(ax1, (0.0, 0.0), c2_A, ORANGE_MAIN, lw=3.6, mutation_scale=22, zorder=4)
    draw_vector(ax1, (0.0, 0.0), dN_A, GREEN_MAIN, lw=3.8, mutation_scale=23, zorder=5)

    # Clean vector math labels
    ax1.text(
        1.03, 0.16, r"$\delta\theta_1\,\mathbf{j}_1$",
        fontsize=21.2, color=BLUE_MAIN, ha="left", va="center", zorder=6,
    )
    ax1.text(
        -0.15, -0.52, r"$\delta\theta_2\,\mathbf{j}_2$",
        fontsize=21.2, color=ORANGE_MAIN, ha="right", va="center", zorder=6,
    )
    ax1.text(
        0.86, -0.68, r"$\delta\mathbf{N}$",
        fontsize=22.0, color=GREEN_MAIN, ha="left", va="center", zorder=6,
    )

    # Top light-blue callout box centered cleanly inside plot bounds
    ax1.text(
        0.50, 0.945,
        "Distinct parameter effects",
        transform=ax1.transAxes,
        fontsize=19.6, fontweight="bold", color=NAVY,
        ha="center", va="top",
        bbox=dict(
            boxstyle="round,pad=0.34,rounding_size=0.18",
            facecolor=BLUE_BG, edgecolor=BLUE_BORDER, linewidth=1.3, alpha=0.97,
        ),
        zorder=7,
    )

    # =========================================================================
    # PANEL B: Nearly linearly dependent sensitivity vectors (head-to-tail)
    # =========================================================================
    ax2 = fig.add_axes([x2 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    style_vector_axes(ax2)

    # Blue vector from origin to c1_B = (1.0, 0.15)
    draw_vector(ax2, (0.0, 0.0), c1_B, BLUE_MAIN, lw=3.4, mutation_scale=21, zorder=4)
    # Orange vector head-to-tail from c1_B = (1.0, 0.15) back to dN_B = (0.05, 0.05)
    draw_vector(ax2, c1_B, dN_B, ORANGE_MAIN, lw=3.4, mutation_scale=21, zorder=5)
    # Resulting green vector at actual scale from (0, 0) to (0.05, 0.05)
    small_green = FancyArrowPatch(
        posA=(0.0, 0.0),
        posB=tuple(dN_B),
        arrowstyle="-|>,head_length=0.45,head_width=0.25",
        color=GREEN_MAIN,
        linewidth=2.2,
        mutation_scale=7.5,
        shrinkA=0.0,
        shrinkB=0.0,
        joinstyle="miter",
        capstyle="round",
        zorder=7,
    )
    ax2.add_patch(small_green)

    # Thin light-gray dashed rectangle marking the magnified zoom region [-0.02, 0.10]^2
    zoom_min, zoom_max = -0.02, 0.10
    zoom_span = zoom_max - zoom_min
    zoom_rect = patches.Rectangle(
        (zoom_min, zoom_min), zoom_span, zoom_span,
        fill=False, edgecolor="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.80, zorder=8,
    )
    ax2.add_patch(zoom_rect)

    # Clean vector math labels positioned directly beside their corresponding arrows
    ax2.text(
        1.03, 0.15, r"$\delta\theta_1\,\mathbf{j}_1$",
        fontsize=21.2, color=BLUE_MAIN, ha="left", va="center", zorder=6,
    )
    ax2.text(
        0.48, 0.21, r"$\delta\theta_2\,\mathbf{j}_2$",
        fontsize=21.2, color=ORANGE_MAIN, ha="center", va="bottom", zorder=6,
    )

    # Generously sized magnified inset in the open lower-right corner of Panel B
    # (retaining identical main axis scales across both panels)
    ax_in = ax2.inset_axes([0.415, 0.080, 0.545, 0.505], zorder=9)
    ax_in.set_facecolor(BG_WHITE)
    ax_in.set_aspect("equal", adjustable="box")
    ax_in.set_xlim(zoom_min, zoom_max)
    ax_in.set_ylim(zoom_min, zoom_max)

    in_ticks = [0.0, 0.05, 0.10]
    in_labels = ["0", "0.05", "0.10"]
    ax_in.xaxis.set_major_locator(FixedLocator(in_ticks))
    ax_in.xaxis.set_major_formatter(FixedFormatter(in_labels))
    ax_in.yaxis.set_major_locator(FixedLocator(in_ticks))
    ax_in.yaxis.set_major_formatter(FixedFormatter(in_labels))
    ax_in.grid(True, linestyle="--", linewidth=0.80, color=GRID_COLOR, zorder=1)
    ax_in.set_axisbelow(True)
    ax_in.axhline(0.0, color=AXIS_ZERO, linewidth=1.1, zorder=2)
    ax_in.axvline(0.0, color=AXIS_ZERO, linewidth=1.1, zorder=2)

    # Plot the exact same vectors clipped to the zoom window so the cancellation & green resultant are crystal clear
    # Blue vector leaving origin: (0, 0) -> (1.0, 0.15) clipped by inset axes
    ax_in.plot(
        [0.0, c1_B[0]], [0.0, c1_B[1]],
        color=BLUE_MAIN, linewidth=2.9, solid_capstyle="round", alpha=0.85, zorder=3,
    )
    # Orange head-to-tail vector arriving at (0.05, 0.05) from (1.0, 0.15)
    orange_in = FancyArrowPatch(
        posA=tuple(c1_B),
        posB=tuple(dN_B),
        arrowstyle="-|>,head_length=0.60,head_width=0.35",
        color=ORANGE_MAIN,
        linewidth=3.1,
        mutation_scale=19,
        shrinkA=0.0,
        shrinkB=0.0,
        joinstyle="miter",
        capstyle="round",
        clip_on=True,
        zorder=4,
    )
    ax_in.add_patch(orange_in)
    # Green resulting variation vector clearly visible from (0, 0) to (0.05, 0.05)
    green_in = FancyArrowPatch(
        posA=(0.0, 0.0),
        posB=tuple(dN_B),
        arrowstyle="-|>,head_length=0.62,head_width=0.37",
        color=GREEN_MAIN,
        linewidth=3.8,
        mutation_scale=21,
        shrinkA=0.0,
        shrinkB=0.0,
        joinstyle="miter",
        capstyle="round",
        zorder=5,
    )
    ax_in.add_patch(green_in)
    ax_in.scatter([0.0], [0.0], s=48, facecolor=DARK_SLATE, edgecolor=BG_WHITE, linewidth=1.1, zorder=6)

    # Bold green vector label inside inset
    ax_in.text(
        0.015, 0.044, r"$\delta\mathbf{N}$",
        fontsize=21.2, color=GREEN_MAIN, ha="center", va="bottom", zorder=7,
    )
    # Clean inset title placed inside the open upper region of the inset (never touching main axes)
    ax_in.text(
        0.50, 0.945, "Magnified view",
        transform=ax_in.transAxes,
        fontsize=17.8, fontweight="bold", color=NAVY,
        ha="center", va="top", zorder=8,
    )
    ax_in.tick_params(axis="both", which="major", labelsize=16.2, labelcolor=DARK_SLATE, length=4.5, width=1.1, color="#94a3b8", pad=4)
    for sp in ax_in.spines.values():
        sp.set_edgecolor(GUIDE_GREY)
        sp.set_linewidth(1.3)

    # Subtle light-gray connecting lines from dashed zoom box corners to inset corners
    for (zx, zy), (ix, iy) in [
        ((zoom_min, zoom_min), (0.0, 0.0)),
        ((zoom_max, zoom_max), (1.0, 1.0)),
    ]:
        conn = ConnectionPatch(
            xyA=(zx, zy), coordsA=ax2.transData,
            xyB=(ix, iy), coordsB=ax_in.transAxes,
            color="#94a3b8", linewidth=1.0, linestyle="-", alpha=0.52,
            zorder=8,
        )
        fig.add_artist(conn)

    # Top light-orange callout box centered cleanly inside plot bounds
    ax2.text(
        0.50, 0.945,
        "Compensating parameter effects",
        transform=ax2.transAxes,
        fontsize=19.6, fontweight="bold", color=NAVY,
        ha="center", va="top",
        bbox=dict(
            boxstyle="round,pad=0.34,rounding_size=0.18",
            facecolor=ORANGE_BG, edgecolor=ORANGE_BORDER, linewidth=1.3, alpha=0.97,
        ),
        zorder=7,
    )

    # Shared horizontal legend centered below both panels (cleanly inside outer card margins)
    h_blue = patches.Patch(edgecolor=BLUE_MAIN, facecolor=BLUE_MAIN, label="First parameter contribution")
    h_orange = patches.Patch(edgecolor=ORANGE_MAIN, facecolor=ORANGE_MAIN, label="Second parameter contribution")
    h_green = patches.Patch(edgecolor=GREEN_MAIN, facecolor=GREEN_MAIN, label="Resulting variation")

    leg = fig.legend(
        handles=[h_blue, h_orange, h_green],
        handler_map={patches.Patch: ArrowLegendHandler()},
        loc="lower center",
        bbox_to_anchor=(0.50, 0.016),
        ncol=3,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=18.4,
        columnspacing=1.25,
        handlelength=1.85,
        handletextpad=0.45,
        borderpad=0.46,
    )
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    fig.savefig(output_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()
