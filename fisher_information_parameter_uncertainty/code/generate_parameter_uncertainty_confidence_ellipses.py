#!/usr/bin/env python3
"""
generate_parameter_uncertainty_confidence_ellipses.py

Generates Figure 6 ("Geometry of Parameter Uncertainty") for Section 2
("Fisher information and parameter identifiability", subsection
"Parameter uncertainty and correlations") of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Three-panel geometric schematic showing exact 68% and 95% joint confidence
ellipses (using chi-squared quantiles with 2 degrees of freedom,
a_j = sqrt(chi2_{2, 1-alpha} * lambda_j(C))) for two normalized unit-variance
parameters with correlations rho in {0, +0.9, -0.9}:
  - Panel A: Uncorrelated parameters (C_A, rho = 0)
  - Panel B: Strong positive correlation (C_B, rho = +0.9)
  - Panel C: Strong negative correlation (C_C, rho = -0.9)

Output:
  images/parameter_uncertainty_confidence_ellipses.png (16:9, 300 dpi)
"""

from pathlib import Path
import numpy as np
import scipy
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Ellipse, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "parameter_uncertainty_confidence_ellipses.png"


def compute_ellipse_geometry(C, alpha_levels=(0.32, 0.05)):
    """Compute exact eigenvalues, eigenvectors, and joint chi2(df=2) semiaxes."""
    eigvals, eigvecs = np.linalg.eigh(C)
    # Sort descending so index 0 is major axis, index 1 is minor axis
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    # Canonicalize major eigenvector sign so angle is in (-90, +90] degrees
    if eigvecs[0, 0] < 0 or (np.isclose(eigvecs[0, 0], 0.0) and eigvecs[1, 0] < 0):
        eigvecs[:, 0] *= -1.0
    angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))

    ellipses = {}
    for alpha in alpha_levels:
        q = float(chi2.ppf(1.0 - alpha, df=2))
        semiaxes = np.sqrt(q * eigvals)
        ellipses[round(1.0 - alpha, 2)] = (float(semiaxes[0]), float(semiaxes[1]), q)
    return eigvals, eigvecs, angle_deg, ellipses


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Exact illustrative covariance matrices (equal unit marginal variances)
    C_A = np.array([[1.0,  0.0], [ 0.0, 1.0]], dtype=float)
    C_B = np.array([[1.0,  0.9], [ 0.9, 1.0]], dtype=float)
    C_C = np.array([[1.0, -0.9], [-0.9, 1.0]], dtype=float)

    geoms = [
        ("A", "Uncorrelated\nParameters",  "Correlation ρ = 0",          C_A),
        ("B", "Positive\nCorrelation",     "Strong positive (ρ = +0.9)", C_B),
        ("C", "Negative\nCorrelation",     "Strong negative (ρ = −0.9)", C_C),
    ]

    print(f"[Verified SciPy {scipy.__version__}] Exact chi2(df=2) joint confidence ellipses:")
    for letter, title, _, C in geoms:
        eigvals, _, ang, ells = compute_ellipse_geometry(C)
        a68, b68, q68 = ells[0.68]
        a95, b95, q95 = ells[0.95]
        title_flat = title.replace("\n", " ")
        print(
            f"  Panel {letter} ({title_flat:23s}): eig=({eigvals[0]:.2f}, {eigvals[1]:.2f}), "
            f"angle={ang:+6.1f} deg | 68% semiaxes=({a68:.3f}, {b68:.3f}) [q={q68:.4f}] | "
            f"95% semiaxes=({a95:.3f}, {b95:.3f}) [q={q95:.4f}]"
        )

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.25,
    })

    # Palette consistent with Figures 1-5
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    AXIS_ZERO = "#94a3b8"
    GRID_COLOR = "#e2e8f0"

    BLUE_MAIN = "#2563eb"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    GREEN_MAIN = "#059669"
    GREEN_BG = "#ecfdf5"
    GREEN_BORDER = "#6ee7b7"

    # Nested ellipse styling (consistent across all three panels)
    ELL95_FILL = "#dbeafe"
    ELL95_EDGE = "#3b82f6"
    ELL68_FILL = "#93c5fd"
    ELL68_EDGE = "#1d4ed8"
    AXIS_PRIN = "#334155"

    # 15.6 x 8.775 in canvas -> exact 16:9 aspect ratio (4680 x 2633 px at 300 dpi)
    # Identical 15.6 in width to Figures 2-5 so every pt size matches identically at 680px Medium width.
    fig_w, fig_h = 15.6, 8.775
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # Global Title & Subtitle (matching Figures 2, 3 & 5 hierarchy)
    fig.text(
        0.50, 0.954,
        "Geometry of Parameter Uncertainty",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig.text(
        0.50, 0.892,
        "Effect of parameter correlations on joint confidence regions",
        fontsize=24.0, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    # Full-canvas background axes for rounded panel cards and headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    y_card = 0.114
    h_card = 0.732
    w_card = 0.314
    x_cards = [0.014, 0.343, 0.672]
    hbar_h = 0.166
    top_card = y_card + h_card

    header_colors = [
        (BLUE_MAIN,   BLUE_BG,   BLUE_BORDER),
        (ORANGE_MAIN, ORANGE_BG, ORANGE_BORDER),
        (GREEN_MAIN,  GREEN_BG,  GREEN_BORDER),
    ]

    # Square plot box inside each card (identical scale and equal aspect ratio)
    plot_left_pad = 0.068
    plot_right_pad = 0.014
    plot_w = w_card - plot_left_pad - plot_right_pad
    plot_h = plot_w * (fig_w / fig_h)  # exact square in physical inches
    plot_y = y_card + 0.114

    LIM = 3.05
    TICKS = [-2.0, -1.0, 0.0, 1.0, 2.0]
    TICK_LABELS = ["−2", "−1", "0", "1", "2"]

    for idx, ((letter, title, subtitle, C), px, (acc_col, bg_tint, bdr_col)) in enumerate(
        zip(geoms, x_cards, header_colors)
    ):
        # Panel outer rounded card & colored header bar
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card), w_card, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card + h_card - hbar_h), w_card, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))

        badge_x = px + 0.022
        title_y = top_card - 0.056
        r_x = 0.0135
        r_y = r_x * (fig_w / fig_h)
        ax_bg.add_patch(patches.Ellipse(
            (badge_x, title_y), width=2.0 * r_x, height=2.0 * r_y,
            facecolor=acc_col, edgecolor="none", zorder=3,
        ))
        ax_bg.text(
            badge_x, title_y - 0.001, letter,
            fontsize=19.2, fontweight="bold", color=BG_WHITE,
            ha="center", va="center", zorder=4,
        )
        ax_bg.text(
            badge_x + 0.0258, title_y, title,
            fontsize=22.0, fontweight="bold", color=NAVY,
            ha="left", va="center", linespacing=1.10, zorder=4,
        )
        ax_bg.text(
            px + 0.013, top_card - 0.137, subtitle,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )

        # Panel axes
        ax = fig.add_axes([px + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
        ax.set_facecolor(BG_WHITE)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.xaxis.set_major_locator(FixedLocator(TICKS))
        ax.xaxis.set_major_formatter(FixedFormatter(TICK_LABELS))
        ax.yaxis.set_major_locator(FixedLocator(TICKS))
        ax.yaxis.set_major_formatter(FixedFormatter(TICK_LABELS))
        ax.grid(True, linestyle="--", linewidth=0.85, color=GRID_COLOR, zorder=1)
        ax.set_axisbelow(True)

        # Subtle zero reference axes
        ax.axhline(0.0, color=AXIS_ZERO, linewidth=1.0, alpha=0.75, zorder=2)
        ax.axvline(0.0, color=AXIS_ZERO, linewidth=1.0, alpha=0.75, zorder=2)

        eigvals, eigvecs, angle_deg, ells = compute_ellipse_geometry(C)
        a68, b68, _ = ells[0.68]
        a95, b95, _ = ells[0.95]

        # 95% confidence ellipse (outer)
        e95 = Ellipse(
            xy=(0.0, 0.0), width=2.0 * a95, height=2.0 * b95, angle=angle_deg,
            facecolor=ELL95_FILL, edgecolor=ELL95_EDGE,
            linewidth=2.3, linestyle="--", alpha=0.78, zorder=3,
        )
        ax.add_patch(e95)
        # Re-stroke outer boundary at full opacity for razor sharpness
        e95_edge = Ellipse(
            xy=(0.0, 0.0), width=2.0 * a95, height=2.0 * b95, angle=angle_deg,
            facecolor="none", edgecolor=ELL95_EDGE,
            linewidth=2.3, linestyle="--", zorder=4,
        )
        ax.add_patch(e95_edge)

        # 68% confidence ellipse (inner)
        e68 = Ellipse(
            xy=(0.0, 0.0), width=2.0 * a68, height=2.0 * b68, angle=angle_deg,
            facecolor=ELL68_FILL, edgecolor=ELL68_EDGE,
            linewidth=2.7, linestyle="-", alpha=0.58, zorder=5,
        )
        ax.add_patch(e68)
        e68_edge = Ellipse(
            xy=(0.0, 0.0), width=2.0 * a68, height=2.0 * b68, angle=angle_deg,
            facecolor="none", edgecolor=ELL68_EDGE,
            linewidth=2.7, linestyle="-", zorder=6,
        )
        ax.add_patch(e68_edge)

        # Principal axes (eigenvectors scaled to the 95% confidence ellipse boundary)
        v1, v2 = eigvecs[:, 0], eigvecs[:, 1]
        ax.plot(
            [-a95 * v1[0], a95 * v1[0]], [-a95 * v1[1], a95 * v1[1]],
            color=AXIS_PRIN, linestyle=":", linewidth=2.0, alpha=0.90, zorder=7,
        )
        ax.plot(
            [-b95 * v2[0], b95 * v2[0]], [-b95 * v2[1], b95 * v2[1]],
            color=AXIS_PRIN, linestyle=":", linewidth=2.0, alpha=0.90, zorder=7,
        )

        # Parameter estimate marker at center (0, 0)
        ax.scatter(
            [0.0], [0.0],
            s=130, facecolor=ORANGE_MAIN, edgecolor=BG_WHITE, linewidth=2.2, zorder=8,
        )

        ax.tick_params(axis="both", which="major", labelsize=17.4, labelcolor=DARK_SLATE, length=5.0, width=1.15, color="#94a3b8", pad=5)
        ax.set_xlabel(r"$\phi_1 - \hat{\phi}_1$", fontsize=21.2, color=SLATE, labelpad=6)
        ax.set_ylabel(r"$\phi_2 - \hat{\phi}_2$", fontsize=21.2, color=SLATE, labelpad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")

    # Shared horizontal legend centered below all three panels
    legend_handles = [
        Patch(facecolor=ELL95_FILL, edgecolor=ELL95_EDGE, linewidth=2.2, linestyle="--", label="95% confidence region"),
        Patch(facecolor=ELL68_FILL, edgecolor=ELL68_EDGE, linewidth=2.5, linestyle="-",  label="68% confidence region"),
        Line2D([0], [0], color=AXIS_PRIN, linewidth=2.4, linestyle=":", label="Principal axes"),
        Line2D(
            [0], [0], color="none", marker="o", markersize=11.0,
            markerfacecolor=ORANGE_MAIN, markeredgecolor=BG_WHITE, markeredgewidth=1.8,
            label="Parameter estimate",
        ),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.016),
        ncol=4,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=18.2,
        columnspacing=1.35,
        handlelength=2.1,
        handletextpad=0.50,
        borderpad=0.48,
    )
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    fig.savefig(output_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()

