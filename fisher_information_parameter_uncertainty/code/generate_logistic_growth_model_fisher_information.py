#!/usr/bin/env python3
"""
generate_logistic_growth_model_fisher_information.py

Generates Figure 7 ("Fisher Information and Parameter Sensitivity") and exports
comprehensive numerical verification & sensitivity results for Section 2
("Application to the logistic growth model") of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Performs:
  1. Preliminary numerical verification:
     - Unconstrained 3-parameter nonlinear least-squares fit
     - Independent 2-parameter exponential growth fit
     - Profiled 2-parameter fits across fixed K values confirming monotonic
       approach of SSR toward the exponential-growth infimum (no finite MLE).
  2. Analytical Jacobian verification against central finite differences.
  3. Dimensionless parameter scaling delta theta = D delta eta with
     D = diag(K_*, r_*, T_obs), T_obs = 7 quarters, and SVD-based spectral
     analysis of the scaled Fisher information matrix I_tilde = (1/sigma_hat^2) J_tilde^T J_tilde
     across K in {4, 10, 50} million (plus the unconstrained stopping point).
  4. Three-panel publication figure evaluated at the central reference fit K_* = 10 M:
     - Panel A: Scaled Jacobian columns vs observation time (quarters)
     - Panel B: Normalized eigenvalues lambda_j / lambda_1 (log scale) & condition number
     - Panel C: Eigenvector v_3 of the smallest eigenvalue (weakest parameter direction)

Outputs:
  - images/logistic_growth_model_fisher_information.png (16:9, 300 dpi)
  - data/logistic_growth_model_fisher_information.json
  - data/logistic_growth_model_fisher_information_summary.csv
"""

import csv
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, LogLocator, NullFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "logistic_growth_model_fisher_information.png"
OUTPUT_JSON = PROJECT_DIR / "data" / "logistic_growth_model_fisher_information.json"
OUTPUT_CSV = PROJECT_DIR / "data" / "logistic_growth_model_fisher_information_summary.csv"

T_OBS = np.arange(8, dtype=float)
Y_OBS = np.array([1.1, 1.3, 1.5, 1.6, 1.8, 1.9, 2.2, 2.5], dtype=float)
N_OBS = len(T_OBS)
N_PARAMS = 3
T_SPAN = float(T_OBS[-1] - T_OBS[0])  # 7.0 quarters
SST = float(np.sum((Y_OBS - np.mean(Y_OBS)) ** 2))

REFERENCE_K = 10.0  # Central reference saturation level (million subscribers)


def logistic_model(t, K, r, t0):
    return K * expit(r * (t - t0))


def analytical_jacobian(t, K, r, t0):
    """Exact 8x3 analytical Jacobian J_ij = dN(t_i; theta) / d theta_j."""
    z = r * (t - t0)
    s = expit(z)
    one_minus_s = expit(-z)
    N = K * s
    dN_dK = s
    dN_dr = (t - t0) * N * one_minus_s
    dN_dt0 = -r * N * one_minus_s
    return np.column_stack([dN_dK, dN_dr, dN_dt0])


def finite_difference_jacobian(t, K, r, t0, eps=1e-7):
    """Central finite-difference check for the analytical Jacobian."""
    params = np.array([K, r, t0], dtype=float)
    J_fd = np.zeros((len(t), 3), dtype=float)
    for j in range(3):
        h = eps * max(1.0, abs(params[j]))
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[j] += h
        p_minus[j] -= h
        J_fd[:, j] = (logistic_model(t, *p_plus) - logistic_model(t, *p_minus)) / (2.0 * h)
    return J_fd


def evaluate_fisher_diagnostics(label, K, r, t0):
    """Compute all Section 6 quantities at parameter vector theta = (K, r, t0)."""
    y_pred = logistic_model(T_OBS, K, r, t0)
    residuals = Y_OBS - y_pred
    ssr = float(np.sum(residuals ** 2))
    rmse = float(np.sqrt(ssr / N_OBS))
    r2 = float(1.0 - ssr / SST)
    sigma2_hat = float(ssr / (N_OBS - N_PARAMS))
    sigma_hat = float(np.sqrt(sigma2_hat))

    J = analytical_jacobian(T_OBS, K, r, t0)
    J_fd = finite_difference_jacobian(T_OBS, K, r, t0)
    fd_rel_err = float(np.max(np.abs(J - J_fd)) / np.max(np.abs(J)))
    assert fd_rel_err < 1e-8, f"Analytical vs FD Jacobian mismatch ({fd_rel_err}) for {label}"

    D = np.diag([K, r, T_SPAN])
    J_tilde = J @ D

    I_orig = (J.T @ J) / sigma2_hat
    I_tilde = (J_tilde.T @ J_tilde) / sigma2_hat

    # Numerically stable spectral decomposition via SVD of scaled Jacobian
    U, sing_vals, Vt = np.linalg.svd(J_tilde, full_matrices=False)
    eigvals = (sing_vals ** 2) / sigma2_hat
    eigvals_norm = eigvals / eigvals[0]
    eigvecs = Vt.T.copy()  # columns v_1, v_2, v_3

    # Enforce canonical sign convention: v_{j, K} >= 0 (especially v_{3, K} >= 0)
    for j in range(3):
        if eigvecs[0, j] < 0.0:
            eigvecs[:, j] *= -1.0

    cond_num = float(eigvals[0] / eigvals[2]) if eigvals[2] > 0.0 else float("inf")

    # Cosine similarity between K and t0 sensitivity columns
    jK, jt0 = J[:, 0], J[:, 2]
    cos_K_t0 = float(np.dot(jK, jt0) / (np.linalg.norm(jK) * np.linalg.norm(jt0)))

    return {
        "label": label,
        "theta_ref": [float(K), float(r), float(t0)],
        "predicted_counts": y_pred.tolist(),
        "residuals": residuals.tolist(),
        "ssr": ssr,
        "rmse": rmse,
        "r2": r2,
        "sigma2_hat": sigma2_hat,
        "sigma_hat": sigma_hat,
        "jacobian_fd_rel_error": fd_rel_err,
        "cos_similarity_K_t0": cos_K_t0,
        "analytical_jacobian": J.tolist(),
        "scaling_matrix_D": D.tolist(),
        "scaled_jacobian": J_tilde.tolist(),
        "fisher_information_matrix": I_orig.tolist(),
        "scaled_fisher_information_matrix": I_tilde.tolist(),
        "singular_values": sing_vals.tolist(),
        "eigenvalues": eigvals.tolist(),
        "normalized_eigenvalues": eigvals_norm.tolist(),
        "eigenvectors_columns": eigvecs.tolist(),
        "v3_weakest_direction": eigvecs[:, 2].tolist(),
        "condition_number": cond_num,
    }


def run_all_calculations():
    """Run preliminary checks + Fisher diagnostics across reference models and save outputs."""
    # 1. Unconstrained 3-parameter fit (stopping iterate)
    K_init, r_init = 4.0, 0.15
    t0_init = float(np.log(K_init / Y_OBS[0] - 1.0) / r_init)
    res_unc = least_squares(
        lambda p: Y_OBS - logistic_model(T_OBS, p[0], p[1], p[2]),
        x0=np.array([K_init, r_init, t0_init], dtype=float),
        bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]),
        method="trf", jac="2-point", loss="linear", x_scale=1.0,
        ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=10000,
    )
    assert res_unc.success

    # 2. Exponential growth limit N_exp(t) = A * exp(r * t)
    res_exp = least_squares(
        lambda p: Y_OBS - p[0] * np.exp(p[1] * T_OBS),
        x0=np.array([1.1, 0.12], dtype=float),
        ftol=1e-13, xtol=1e-13, gtol=1e-13,
    )
    assert res_exp.success
    ssr_exp = float(np.sum(res_exp.fun ** 2))

    # 3. Fixed-K reference parameter vectors (K = 4, 10, 50 M) + monotonicity check
    fixed_k_list = [4.0, 10.0, 50.0, 100.0, 1000.0, 10000.0]
    profile_check = []
    diagnostics_by_k = {}

    for K_val in fixed_k_list:
        t0_0 = float(np.log(K_val / Y_OBS[0] - 1.0) / 0.15)
        res_k = least_squares(
            lambda p: Y_OBS - logistic_model(T_OBS, K_val, p[0], p[1]),
            x0=np.array([0.15, t0_0], dtype=float),
            bounds=([0.0, -np.inf], [np.inf, np.inf]),
            method="trf", jac="2-point",
            ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=10000,
        )
        assert res_k.success
        r_hat, t0_hat = float(res_k.x[0]), float(res_k.x[1])
        ssr_k = float(np.sum(res_k.fun ** 2))
        profile_check.append({"K": K_val, "r_hat": r_hat, "t0_hat": t0_hat, "ssr": ssr_k})
        if K_val in (4.0, 10.0, 50.0):
            diagnostics_by_k[K_val] = evaluate_fisher_diagnostics(
                f"fixed_K_{int(K_val)}M", K_val, r_hat, t0_hat
            )

    # Verify SSR decreases strictly toward ssr_exp (no interior minimum)
    ssrs = [row["ssr"] for row in profile_check]
    assert all(ssrs[i] > ssrs[i + 1] > ssr_exp for i in range(len(ssrs) - 1)), "Expected monotonic SSR decrease"

    unc_diag = evaluate_fisher_diagnostics(
        "unconstrained_stopping_point", float(res_unc.x[0]), float(res_unc.x[1]), float(res_unc.x[2])
    )

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scipy_version": scipy.__version__,
        "reference_k_for_figure_7": REFERENCE_K,
        "exponential_limit": {
            "A_hat": float(res_exp.x[0]),
            "r_hat": float(res_exp.x[1]),
            "ssr_infimum": ssr_exp,
            "r2": float(1.0 - ssr_exp / SST),
        },
        "profile_ssr_monotonicity_check": profile_check,
        "models": {
            "K_4M": diagnostics_by_k[4.0],
            "K_10M": diagnostics_by_k[10.0],
            "K_50M": diagnostics_by_k[50.0],
            "unconstrained_stopping_point": unc_diag,
        },
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Compact summary CSV across K = 4, 10, 50 M and unconstrained stopping point
    summary_rows = [diagnostics_by_k[4.0], diagnostics_by_k[10.0], diagnostics_by_k[50.0], unc_diag]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "K_star", "r_star", "t0_star", "ssr", "sigma_hat",
            "s1", "s2", "s3",
            "lambda1_norm", "lambda2_norm", "lambda3_norm",
            "condition_number", "v3_K", "v3_r", "v3_t0", "cos_K_t0",
        ])
        for d in summary_rows:
            K_s, r_s, t0_s = d["theta_ref"]
            s1, s2, s3 = d["singular_values"]
            l1, l2, l3 = d["normalized_eigenvalues"]
            vK, vr, vt0 = d["v3_weakest_direction"]
            writer.writerow([
                d["label"], f"{K_s:.6f}", f"{r_s:.8f}", f"{t0_s:.6f}",
                f"{d['ssr']:.9f}", f"{d['sigma_hat']:.8f}",
                f"{s1:.8f}", f"{s2:.8f}", f"{s3:.8e}",
                f"{l1:.8e}", f"{l2:.8e}", f"{l3:.8e}",
                f"{d['condition_number']:.6e}",
                f"{vK:.8f}", f"{vr:.8f}", f"{vt0:.8f}",
                f"{d['cos_similarity_K_t0']:.8f}",
            ])

    print(f"[Verified SciPy {scipy.__version__}] Exponential limit SSR infimum = {ssr_exp:.9f}")
    for d in summary_rows:
        K_s, r_s, t0_s = d["theta_ref"]
        l1, l2, l3 = d["normalized_eigenvalues"]
        vK, vr, vt0 = d["v3_weakest_direction"]
        print(
            f"  {d['label']:28s} | K={K_s:9.2f}, r={r_s:.5f}, t0={t0_s:6.2f} "
            f"| lam_norm=(1, {l2:.2e}, {l3:.2e}) | kappa={d['condition_number']:.2e} "
            f"| v3=({vK:+.3f}, {vr:+.3f}, {vt0:+.3f}) | cos(jK,jt0)={d['cos_similarity_K_t0']:.4f}"
        )
    print(f"[OK] Saved {OUTPUT_JSON}")
    print(f"[OK] Saved {OUTPUT_CSV}")
    return diagnostics_by_k[REFERENCE_K]


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ref = run_all_calculations()
    J_tilde = np.array(ref["scaled_jacobian"], dtype=float)
    lam_norm = np.array(ref["normalized_eigenvalues"], dtype=float)
    v3 = np.array(ref["v3_weakest_direction"], dtype=float)
    cond_num = ref["condition_number"]

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.25,
    })

    # Palette consistent with Figures 2-6
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"

    # Consistent parameter colors across Panels A and C
    COL_K = "#2563eb"    # Blue: Saturation level K
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    COL_R = "#ea580c"    # Orange: Growth rate r
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    COL_T0 = "#059669"   # Green: Inflection time t0
    GREEN_BG = "#ecfdf5"
    GREEN_BORDER = "#6ee7b7"

    # 15.6 x 8.775 in canvas -> exact 16:9 aspect ratio (4680 x 2633 px at 300 dpi)
    # Identical dimensions and typography hierarchy to Figure 6.
    fig_w, fig_h = 15.6, 8.775
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # Global Title & Subtitle (matching Figures 2-6)
    fig.text(
        0.50, 0.954,
        "Fisher Information and Parameter Sensitivity",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig.text(
        0.50, 0.892,
        "Parameter identifiability in the logistic growth model at K = 10 million",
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
    w_cards = [0.304, 0.316, 0.344]
    x_cards = [0.008, 0.323, 0.650]
    hbar_h = 0.166
    top_card = y_card + h_card

    panels_spec = [
        ("A", "Model\nSensitivity",           "Scaled Jacobian columns",                   COL_K,  BLUE_BG,   BLUE_BORDER),
        ("B", "Information\nEigenvalues",     "Relative information content",              COL_R,  ORANGE_BG, ORANGE_BORDER),
        ("C", "Least-Constrained\nDirection", r"Eigenvector associated with $\lambda_3$",  COL_T0, GREEN_BG,  GREEN_BORDER),
    ]

    for (letter, title, subtitle, acc_col, bg_tint, bdr_col), px, w_card in zip(panels_spec, x_cards, w_cards):
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card), w_card, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, top_card - hbar_h), w_card, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))

        badge_x = px + 0.0185
        title_y = top_card - 0.056
        r_x = 0.0126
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
            badge_x + 0.0249, title_y, title,
            fontsize=22.0, fontweight="bold", color=NAVY,
            ha="left", va="center", linespacing=1.10, zorder=4,
        )
        ax_bg.text(
            px + 0.013, top_card - 0.137, subtitle,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )

    plot_y = y_card + 0.116
    plot_h = h_card - hbar_h - 0.150

    # =========================================================================
    # PANEL A: Scaled Jacobian columns vs Time (quarters)
    # =========================================================================
    ax1 = fig.add_axes([x_cards[0] + 0.076, plot_y, w_cards[0] - 0.090, plot_h], zorder=2)
    ax1.set_facecolor(BG_WHITE)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.85, color=GRID_COLOR, zorder=1)
    ax1.set_axisbelow(True)
    ax1.axhline(0.0, color=GUIDE_GREY, linestyle="--", linewidth=1.45, zorder=2)

    sens_specs = [
        (0, COL_K,  r"$K$"),
        (1, COL_R,  r"$r$"),
        (2, COL_T0, r"$t_0$"),
    ]
    for col_idx, col_hex, _ in sens_specs:
        ax1.plot(
            T_OBS, J_tilde[:, col_idx],
            color=col_hex, linewidth=3.0, solid_capstyle="round", zorder=3,
        )
        ax1.scatter(
            T_OBS, J_tilde[:, col_idx],
            s=85, facecolor=col_hex, edgecolor=BG_WHITE, linewidth=1.6, zorder=4,
        )

    # Direct parameter curve tags in open space
    ax1.text(5.2,  2.26, r"$\widetilde{\mathbf{j}}_K$",    fontsize=23.4, fontweight="bold", color=COL_K,  ha="center", va="bottom", zorder=5)
    ax1.text(5.4, -1.20, r"$\widetilde{\mathbf{j}}_{t_0}$", fontsize=23.4, fontweight="bold", color=COL_T0, ha="center", va="bottom", zorder=5)
    ax1.text(2.2, -1.96, r"$\widetilde{\mathbf{j}}_r$",    fontsize=23.4, fontweight="bold", color=COL_R,  ha="center", va="bottom", zorder=5)

    ax1.set_xlim(-0.45, 7.45)
    ax1.set_ylim(-2.75, 3.18)
    ax1.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax1.set_xticklabels([str(i) for i in range(8)], fontsize=17.4, color=DARK_SLATE)
    ax1.yaxis.set_major_locator(FixedLocator([-2, -1, 0, 1, 2]))
    ax1.yaxis.set_major_formatter(FixedFormatter(["−2", "−1", "0", "1", "2"]))
    ax1.tick_params(axis="y", which="major", labelsize=17.6, labelcolor=DARK_SLATE)
    ax1.set_xlabel("Time (quarters)", fontsize=20.4, fontweight="bold", color=SLATE, labelpad=8)
    ax1.set_ylabel("Scaled sensitivity (millions)", fontsize=19.2, fontweight="bold", color=SLATE, labelpad=6)

    # =========================================================================
    # PANEL B: Normalized Fisher Information Eigenvalues (log vertical scale)
    # =========================================================================
    ax2 = fig.add_axes([x_cards[1] + 0.076, plot_y, w_cards[1] - 0.088, plot_h], zorder=2)
    ax2.set_facecolor(BG_WHITE)
    ax2.set_yscale("log")
    ax2.yaxis.grid(True, which="major", linestyle="--", linewidth=0.85, color=GRID_COLOR, zorder=1)
    ax2.set_axisbelow(True)

    x_idx = np.array([0.84, 1.96, 3.08])
    bar_fills = ["#cbd5e1", "#cbd5e1", "#fed7aa"]
    bar_edges = ["#475569", "#475569", COL_R]
    bar_lws = [1.8, 1.8, 2.4]

    # Use a clean floor solely for the bar base on log axes while plotting true heights
    log_base = 4e-7
    for xi, val, fc, ec, lw in zip(x_idx, lam_norm, bar_fills, bar_edges, bar_lws):
        ax2.bar(
            xi, val - log_base, bottom=log_base, width=0.46,
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )

    # Numerical annotations above each bar
    val_labels = [
        "1",
        r"$1.3 \times 10^{-2}$",
        r"$3.8 \times 10^{-6}$",
    ]
    val_colors = [DARK_SLATE, DARK_SLATE, COL_R]
    for xi, val, lbl, tc in zip(x_idx, lam_norm, val_labels, val_colors):
        ax2.text(
            xi, val * 1.65, lbl,
            fontsize=16.8, fontweight="bold", color=tc,
            ha="center", va="bottom", zorder=5,
        )

    # Highlight label on smallest eigenvalue
    ax2.text(
        x_idx[2], lam_norm[2] * 7.8, "Least\nconstrained",
        fontsize=15.6, style="italic", fontweight="bold", color=COL_R,
        ha="center", va="bottom", linespacing=1.14, zorder=5,
    )

    # Condition number callout box in open upper-right space
    exp_cond = int(np.floor(np.log10(cond_num)))
    mant_cond = cond_num / (10.0 ** exp_cond)
    ax2.text(
        0.98, 0.955,
        "Condition number\n" + rf"$\mathbf{{\kappa \approx {mant_cond:.1f} \times 10^{{{exp_cond}}}}}$",
        transform=ax2.transAxes,
        fontsize=19.0, color=NAVY,
        ha="right", va="top", multialignment="left", linespacing=1.30,
        bbox=dict(
            boxstyle="round,pad=0.35,rounding_size=0.18",
            facecolor=ORANGE_BG, edgecolor=ORANGE_BORDER, linewidth=1.25, alpha=0.97,
        ),
        zorder=6,
    )

    ax2.set_xlim(0.30, 3.84)
    ax2.set_ylim(log_base, 9.0)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(["1", "2", "3"], fontsize=18.0, color=DARK_SLATE)
    y_ticks_b = [1e-6, 1e-4, 1e-2, 1.0]
    ax2.yaxis.set_major_locator(FixedLocator(y_ticks_b))
    ax2.yaxis.set_major_formatter(FixedFormatter([r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", r"$1$"]))
    ax2.yaxis.set_minor_locator(LogLocator(base=10.0, subs=[1.0]))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.tick_params(axis="y", which="major", labelsize=16.8, labelcolor=DARK_SLATE)
    ax2.tick_params(axis="y", which="minor", length=0)
    ax2.set_xlabel("Eigenvalue index", fontsize=20.4, fontweight="bold", color=SLATE, labelpad=8)
    ax2.set_ylabel(r"Normalized eigenvalue $\lambda_j / \lambda_1$", fontsize=18.6, fontweight="bold", color=SLATE, labelpad=4)

    # =========================================================================
    # PANEL C: Least-Constrained Direction (Horizontal diverging bar chart of v_3)
    # =========================================================================
    ax3 = fig.add_axes([x_cards[2] + 0.054, plot_y, w_cards[2] - 0.074, plot_h], zorder=2)
    ax3.set_facecolor(BG_WHITE)
    ax3.xaxis.grid(True, linestyle="--", linewidth=0.85, color=GRID_COLOR, zorder=1)
    ax3.set_axisbelow(True)
    ax3.axvline(0.0, color=GUIDE_GREY, linestyle="--", linewidth=1.5, zorder=2)

    y_pos = np.array([2.0, 1.0, 0.0])  # Top to bottom: K, r, t0
    comp_colors = [COL_K, COL_R, COL_T0]
    bar_fills_c = ["#93c5fd", "#fdba74", "#6ee7b7"]

    for yp, comp, fc, ec in zip(y_pos, v3, bar_fills_c, comp_colors):
        ax3.barh(
            yp, comp, height=0.50,
            facecolor=fc, edgecolor=ec, linewidth=2.3, zorder=3,
        )
        # Numerical component annotation just beyond bar tip
        if comp >= 0:
            ax3.text(
                comp + 0.045, yp, f"+{comp:.2f}",
                fontsize=17.8, fontweight="bold", color=ec,
                ha="left", va="center", zorder=5,
            )
        else:
            ax3.text(
                comp - 0.045, yp, f"−{abs(comp):.2f}",
                fontsize=17.8, fontweight="bold", color=ec,
                ha="right", va="center", zorder=5,
            )

    ax3.set_xlim(-1.08, 1.38)
    ax3.set_ylim(-0.62, 2.62)
    ax3.xaxis.set_major_locator(FixedLocator([-1.0, -0.5, 0.0, 0.5, 1.0]))
    ax3.xaxis.set_major_formatter(FixedFormatter(["−1.0", "−0.5", "0", "0.5", "1.0"]))
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([r"$K$", r"$r$", r"$t_0$"], fontsize=20.8, color=NAVY)
    ax3.tick_params(axis="x", which="major", labelsize=17.0, labelcolor=DARK_SLATE)
    ax3.set_xlabel("Scaled eigenvector component", x=0.437, fontsize=20.4, fontweight="bold", color=SLATE, labelpad=8)

    # Shared spine styling across all three panels
    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", length=5.0, width=1.15, color="#94a3b8", pad=5)

    # Shared horizontal legend centered below all three panels
    legend_handles = [
        Line2D([0], [0], color=COL_K,  lw=3.4, marker="o", markersize=9.8, markerfacecolor=COL_K,  markeredgecolor=BG_WHITE, markeredgewidth=1.6, label=r"Saturation level $\boldsymbol{K}$"),
        Line2D([0], [0], color=COL_R,  lw=3.4, marker="o", markersize=9.8, markerfacecolor=COL_R,  markeredgecolor=BG_WHITE, markeredgewidth=1.6, label=r"Growth rate $\boldsymbol{r}$"),
        Line2D([0], [0], color=COL_T0, lw=3.4, marker="o", markersize=9.8, markerfacecolor=COL_T0, markeredgecolor=BG_WHITE, markeredgewidth=1.6, label=r"Inflection time $\boldsymbol{t}_{\mathbf{0}}$"),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.016),
        ncol=3,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=19.2,
        columnspacing=2.2,
        handlelength=2.3,
        handletextpad=0.55,
        borderpad=0.50,
    )
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    fig.savefig(output_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()
