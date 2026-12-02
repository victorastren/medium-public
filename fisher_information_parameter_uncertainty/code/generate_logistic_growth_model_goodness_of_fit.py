#!/usr/bin/env python3
"""
generate_logistic_growth_model_goodness_of_fit.py

Generates Figure 3 ("Goodness of Fit of the Logistic Growth Model")
for subsection "Fitting the model to the observations" of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Fits the three-parameter logistic growth model
    N(t; K, r, t0) = K / (1 + exp(-r * (t - t0)))
directly in the original observation space via nonlinear least squares
(SciPy trust-region reflective algorithm with default tolerances, starting from
K_init = 4.0, r_init = 0.15, t0_init chosen so the initial curve passes through
the first observation y(0) = 1.1), and generates a two-panel figure:
  - Panel A: Observations and fitted logistic growth curve (over [0, 7] only)
  - Panel B: Discrete stem plot of logistic fit residuals e_i = y_i - N(t_i; theta_hat)

Output:
  images/logistic_growth_model_goodness_of_fit.png
"""

from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "logistic_growth_model_goodness_of_fit.png"

QUARTERS_SHORT = ["Q1", "Q2", "Q3", "Q4", "Q1", "Q2", "Q3", "Q4"]
T_OBS = np.arange(8, dtype=float)
Y_OBS = np.array([1.1, 1.3, 1.5, 1.6, 1.8, 1.9, 2.2, 2.5], dtype=float)


def logistic_model(t, K, r, t0):
    return K * expit(r * (t - t0))


def fit_logistic_direct():
    """Fit N(t; K, r, t0) via direct nonlinear least squares from the Fit 1 initialisation."""
    K_init = 4.0
    r_init = 0.15
    t0_init = float(np.log(K_init / Y_OBS[0] - 1.0) / r_init)

    def residuals(params):
        K, r, t0 = params
        return Y_OBS - logistic_model(T_OBS, K, r, t0)

    res = least_squares(
        residuals,
        x0=np.array([K_init, r_init, t0_init], dtype=float),
        bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]),
        method="trf",
        jac="2-point",
        loss="linear",
        x_scale=1.0,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=10000,
    )
    assert res.success, f"Nonlinear least-squares fit failed: {res.message}"

    K_hat, r_hat, t0_hat = float(res.x[0]), float(res.x[1]), float(res.x[2])
    y_hat = logistic_model(T_OBS, K_hat, r_hat, t0_hat)
    e_obs = Y_OBS - y_hat
    ssr = float(np.sum(e_obs ** 2))
    rmse = float(np.sqrt(ssr / len(Y_OBS)))
    sst = float(np.sum((Y_OBS - np.mean(Y_OBS)) ** 2))
    r2 = float(1.0 - ssr / sst)

    # Verify goodness-of-fit consistency at displayed precision
    assert np.isclose(rmse, 0.0453, atol=1e-4), f"Unexpected RMSE={rmse}"
    assert np.isclose(r2, 0.9891, atol=1e-4), f"Unexpected R2={r2}"

    print(
        f"[Verified SciPy {scipy.__version__}] "
        f"init=({K_init}, {r_init}, {t0_init:.5f}) -> "
        f"K_hat={K_hat:.2f}, r_hat={r_hat:.8f}, t0_hat={t0_hat:.5f}, "
        f"SSR={ssr:.8f}, RMSE={rmse:.8f}, R2={r2:.9f}, nfev={res.nfev}, status={res.status}"
    )
    return K_hat, r_hat, t0_hat, y_hat, e_obs, ssr, rmse, r2


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    K_hat, r_hat, t0_hat, y_hat, e_obs, ssr, rmse, r2 = fit_logistic_direct()

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.25,
    })

    # Color palette matching Figures 1 and 2
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"

    BLUE_MAIN = "#2563eb"
    BLUE_DARK = "#1d4ed8"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    # Identical canvas dimensions and typography hierarchy to Figure 2 (2496 x 1344 px at 160 dpi)
    fig_w, fig_h = 15.6, 8.4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=160, facecolor=BG_WHITE)

    # Global Title & Subtitle (exact Figure 2 sizes)
    fig.text(
        0.50, 0.952,
        "Goodness of Fit of the Logistic Growth Model",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig.text(
        0.50, 0.886,
        "Simultaneous estimation of the three model parameters",
        fontsize=24.0, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    # Full-canvas background axes for rounded panel cards and headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    y_card = 0.028
    h_card = 0.808
    x1, w1 = 0.014, 0.478
    x2, w2 = 0.508, 0.478
    hbar_h = 0.140
    badge_y = y_card + h_card - hbar_h / 2.0

    panels_spec = [
        (
            x1, w1, "A", "Observations and fitted growth curve",
            "Nonlinear least-squares fit to eight observations",
            BLUE_MAIN, BLUE_BG, BLUE_BORDER,
        ),
        (
            x2, w2, "B", "Residual analysis",
            "Differences between observed and fitted counts",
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
            (px, y_card + h_card - hbar_h), pw, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))

        badge_x = px + 0.023
        title_y = badge_y + 0.028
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
            ha="left", va="center", zorder=4,
        )
        ax_bg.text(
            px + 0.014, badge_y - 0.030, subtitle,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )

    # Identical horizontal plot geometry in both panels so quarters align vertically
    plot_y = y_card + 0.125
    plot_h = h_card - hbar_h - 0.180
    plot_left_pad = 0.128
    plot_right_pad = 0.018
    plot_w = w1 - plot_left_pad - plot_right_pad

    # =========================================================================
    # PANEL A: Observations and fitted growth curve (over [0, 7] only)
    # =========================================================================
    ax1 = fig.add_axes([x1 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax1.set_facecolor(BG_WHITE)

    ax1.yaxis.grid(True, linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax1.set_axisbelow(True)

    # Year divider & labels consistent with Figure 1
    ax1.axvline(3.5, color="#cbd5e1", linestyle=":", linewidth=1.35, zorder=1)
    ax1.text(
        1.5, 2.86, "2020",
        fontsize=20.0, fontweight="bold", color=GUIDE_GREY,
        ha="center", va="center", zorder=2,
    )
    ax1.text(
        5.5, 2.86, "2021",
        fontsize=20.0, fontweight="bold", color=GUIDE_GREY,
        ha="center", va="center", zorder=2,
    )

    # Smooth fitted logistic growth curve over the observed period [0, 7]
    t_dense = np.linspace(0.0, 7.0, 600)
    y_dense = logistic_model(t_dense, K_hat, r_hat, t0_hat)
    ax1.plot(
        t_dense, y_dense,
        color=ORANGE_MAIN, linewidth=3.4, solid_capstyle="round",
        zorder=3, label="Fitted logistic curve",
    )

    # Observed counts (blue circular markers with white border, no vertical stems)
    ax1.scatter(
        T_OBS, Y_OBS,
        s=165, facecolor=BLUE_MAIN, edgecolor=BG_WHITE, linewidth=2.2,
        zorder=5, label="Observed counts",
    )
    ax1.scatter(
        T_OBS, Y_OBS,
        s=182, facecolor="none", edgecolor=BLUE_DARK, linewidth=0.9, alpha=0.45,
        zorder=4,
    )

    # Goodness-of-fit summary box in spacious upper-left region (matching Figure 2's 19.5 pt annotations)
    gof_text = (
        f"$R^2 = {r2:.4f}$\n"
        f"$\\mathrm{{RMSE}} = {rmse:.4f}$ million"
    )
    ax1.text(
        0.040, 0.835,
        gof_text,
        transform=ax1.transAxes,
        fontsize=19.5,
        color=NAVY,
        ha="left",
        va="top",
        linespacing=1.32,
        bbox=dict(
            boxstyle="round,pad=0.38,rounding_size=0.18",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
            alpha=0.96,
        ),
        zorder=6,
    )

    # Legend in wide-open lower-right region (matching Figure 2's 19.5 pt callout size)
    handles, labels = ax1.get_legend_handles_labels()
    leg = ax1.legend(
        [handles[1], handles[0]],
        [labels[1], labels[0]],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.025),
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.96,
        fontsize=19.5,
        borderpad=0.40,
        handlelength=1.45,
        handletextpad=0.42,
        labelspacing=0.35,
    )
    for text in leg.get_texts():
        text.set_color(DARK_SLATE)

    ax1.set_xlim(-0.55, 7.55)
    ax1.set_ylim(0.0, 3.05)
    ax1.set_xticks(T_OBS)
    ax1.set_xticklabels(QUARTERS_SHORT, fontsize=19.5, color=DARK_SLATE)
    y_ticks_a = np.arange(0.0, 3.01, 0.5)
    ax1.set_yticks(y_ticks_a)
    ax1.set_yticklabels([f"{val:.1f}" for val in y_ticks_a], fontsize=20.2, color=DARK_SLATE)
    ax1.set_xlabel("Quarter", fontsize=22.4, fontweight="bold", color=SLATE, labelpad=10)
    ax1.set_ylabel("Paid subscribers (millions)", fontsize=22.4, fontweight="bold", color=SLATE, labelpad=10)

    # =========================================================================
    # PANEL B: Residuals of the fitted model (stem plot)
    # =========================================================================
    ax2 = fig.add_axes([x2 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax2.set_facecolor(BG_WHITE)

    ax2.yaxis.grid(True, linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax2.set_axisbelow(True)

    # Identical year separator & year labels
    ax2.axvline(3.5, color="#cbd5e1", linestyle=":", linewidth=1.35, zorder=1)
    ax2.text(
        1.5, 0.094, "2020",
        fontsize=20.0, fontweight="bold", color=GUIDE_GREY,
        ha="center", va="center", zorder=2,
    )
    ax2.text(
        5.5, 0.094, "2021",
        fontsize=20.0, fontweight="bold", color=GUIDE_GREY,
        ha="center", va="center", zorder=2,
    )

    # Zero reference line
    ax2.axhline(0.0, color=GUIDE_GREY, linestyle="--", linewidth=1.6, zorder=2)

    # Vertical stems from zero to each residual
    ax2.vlines(T_OBS, 0.0, e_obs, colors=BLUE_MAIN, linewidth=2.5, alpha=0.80, zorder=3)

    # Residual markers
    ax2.scatter(
        T_OBS, e_obs,
        s=165, facecolor=BLUE_MAIN, edgecolor=BG_WHITE, linewidth=2.2,
        zorder=5,
    )
    ax2.scatter(
        T_OBS, e_obs,
        s=182, facecolor="none", edgecolor=BLUE_DARK, linewidth=0.9, alpha=0.45,
        zorder=4,
    )

    # Directional annotations in open quadrants (exact Figure 2 callout typography: 19.5 pt, upright DARK_SLATE)
    ax2.text(
        5.55, 0.062, "Model\nunderestimates",
        fontsize=19.5, color=DARK_SLATE,
        ha="center", va="center", linespacing=1.18, zorder=5,
    )
    ax2.text(
        1.78, -0.070, "Model\noverestimates",
        fontsize=19.5, color=DARK_SLATE,
        ha="center", va="center", linespacing=1.18, zorder=5,
    )

    ax2.set_xlim(-0.55, 7.55)
    ax2.set_ylim(-0.108, 0.108)
    ax2.set_xticks(T_OBS)
    ax2.set_xticklabels(QUARTERS_SHORT, fontsize=19.5, color=DARK_SLATE)
    y_ticks_b = np.array([-0.10, -0.05, 0.00, 0.05, 0.10])
    y_labels_b = ["−0.10", "−0.05", "0.00", "+0.05", "+0.10"]
    ax2.set_yticks(y_ticks_b)
    ax2.set_yticklabels(y_labels_b, fontsize=20.2, color=DARK_SLATE)
    ax2.set_xlabel("Quarter", fontsize=22.4, fontweight="bold", color=SLATE, labelpad=10)
    ax2.set_ylabel("Residuals (millions)", fontsize=22.4, fontweight="bold", color=SLATE, labelpad=8)

    # Shared clean spine & tick styling
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", length=6, width=1.25, color="#94a3b8", pad=7)

    fig.savefig(output_path, dpi=160, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()
