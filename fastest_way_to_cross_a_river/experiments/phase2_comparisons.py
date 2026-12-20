#!/usr/bin/env python3
"""Phase 2 Task 2.10: Analytical fits, discharge validation, PY13 vs PY17 comparison, and Figure P2-6."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import betaln

EXP_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP_DIR.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(SRC_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments._phase2_plot_style import (  # noqa: E402
    BLUE_MAIN,
    MUTED_SLATE,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    PanelSpec,
    TEAL_MAIN,
    add_shared_bottom_legend,
    create_two_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    ReconstructedScenario,
    StageAPreparedDataset,
    prepare_stage_a_dataset,
    quantify_axis_rotation_sensitivity,
    quantify_profile_uncertainty,
    reconstruct_bathymetry_and_navigable_domains,
    reconstruct_near_bank_scenarios,
    reconstruct_transverse_profiles,
    run_comparisons_and_validation,
    run_section_8_4_validation,
)


def _eval_m3(Y: np.ndarray, U: float, p: float) -> np.ndarray:
    Yc = np.clip(Y, 1e-12, 1.0 - 1e-12)
    log_c = -(p * math.log(4.0) + float(betaln(p + 1.0, p + 1.0)))
    return U * np.exp(log_c) * np.power(4.0 * Yc * (1.0 - Yc), p)


def _eval_m3b(Y: np.ndarray, U: float, a: float, b: float) -> np.ndarray:
    Yc = np.clip(Y, 1e-12, 1.0 - 1e-12)
    log_c = -float(betaln(a + 1.0, b + 1.0))
    return U * np.exp(log_c + a * np.log(Yc) + b * np.log(1.0 - Yc))


def generate_analytical_vs_empirical_figure(
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]],
    mean_profiles_df: pd.DataFrame,
    fits_df: pd.DataFrame,
    out_png: Path,
) -> Path:
    """Render Figure P2-6: Uniform, parabolic, generalized, and asymmetric fits at matched mean U."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_two_panel_card_figure(
        "Analytical Flow Models vs Empirical Rhone Profiles",
        "Uniform, parabolic, generalized, and asymmetric fits at matched mean U",
        (
            PanelSpec("A", "Moderate discharge: PY13 S1", "Empirical profile vs matched models", "blue"),
            PanelSpec("B", "High discharge: PY13 S2Bis", "Empirical profile vs matched models", "orange"),
        ),
        has_bottom_legend=True,
    )

    mp = mean_profiles_df[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], 1.0))
    ].copy()
    Y_fine = np.linspace(0.0, 1.0, 501)

    for ax, sess_id in zip(axes, ("S1", "S2Bis")):
        sc_e1 = all_scenarios[("PY13", sess_id)]["E1_linear_bank_zero"]
        U_emp = sc_e1.flow.mean_velocity()
        L_riv = sc_e1.wetted_width_m

        grp = mp.loc[(mp["section_id"] == "PY13") & (mp["session_id"] == sess_id)].sort_values(by="y_center_m")
        supp = grp.loc[grp["well_supported"]]

        f_sub = fits_df.loc[
            (fits_df["section_id"] == "PY13")
            & (fits_df["session_id"] == sess_id)
            & (fits_df["comparison_mode"] == "shape_only_matched_U")
            & (fits_df["weighting"] == "equal_bin_weights")
        ].set_index("model_id")

        p_star = float(f_sub.loc["M3_generalized", "exponent_p"])
        a_star = float(f_sub.loc["M3b_asymmetric_beta", "exponent_a"])
        b_star = float(f_sub.loc["M3b_asymmetric_beta", "exponent_b"])
        rmse_p = float(f_sub.loc["M2_parabolic", "rmse_m_s"])
        rmse_g = float(f_sub.loc["M3_generalized", "rmse_m_s"])
        rmse_ab = float(f_sub.loc["M3b_asymmetric_beta", "rmse_m_s"])

        # Analytical models at matched mean velocity U_emp
        ax.axhline(U_emp, color=MUTED_SLATE, linestyle=":", linewidth=2.1, zorder=2)
        ax.plot(Y_fine, 6.0 * U_emp * Y_fine * (1.0 - Y_fine), color=BLUE_MAIN, linestyle="--", linewidth=2.3, zorder=3)
        ax.plot(Y_fine, _eval_m3(Y_fine, U_emp, p_star), color=TEAL_MAIN, linestyle="-.", linewidth=2.5, zorder=4)
        ax.plot(Y_fine, _eval_m3b(Y_fine, U_emp, a_star, b_star), color=PURPLE_MAIN, linestyle="-", linewidth=2.5, zorder=5)

        # Empirical profile (extrapolated bank segments dashed, observed core solid + data markers)
        u_emp_fine = sc_e1.flow.velocity(Y_fine * L_riv)
        ax.plot(Y_fine, u_emp_fine, color=ORANGE_MAIN, linestyle="--", linewidth=1.8, alpha=0.75, zorder=5)
        ax.scatter(supp["Y_normalized"], supp["u_x_mean_m_s"], color=NAVY, s=26, zorder=7)
        ax.plot(supp["Y_normalized"], supp["u_x_mean_m_s"], color=NAVY, linewidth=2.7, zorder=6)

        callout = (
            f"$p^* = {p_star:.2f}$ (RMSE {rmse_g:.2f} m/s)\n"
            f"Parabolic RMSE: {rmse_p:.2f} m/s\n"
            f"Asymmetric RMSE: {rmse_ab:.2f} m/s"
        )
        ax.text(
            0.04,
            0.95,
            callout,
            transform=ax.transAxes,
            fontsize=15.6,
            color=NAVY,
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.93},
            zorder=8,
        )

        style_data_axes(ax, "Normalized transverse coordinate Y = y / L", r"Velocity $u_x$ (m/s)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 3.48)

    handles = [
        Line2D([0], [0], color=NAVY, lw=2.7, marker="o", markersize=5),
        Line2D([0], [0], color=MUTED_SLATE, lw=2.1, ls=":"),
        Line2D([0], [0], color=BLUE_MAIN, lw=2.3, ls="--"),
        Line2D([0], [0], color=TEAL_MAIN, lw=2.5, ls="-."),
        Line2D([0], [0], color=PURPLE_MAIN, lw=2.5, ls="-"),
    ]
    labels = [
        "Empirical ADCP mean",
        "M1 Uniform (matched U)",
        "M2 Parabolic (p = 1)",
        "M3 Generalized (p*)",
        "Asymmetric Beta (a*, b*)",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=3, bbox_y=0.005, fontsize=18.0)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_comparisons(
    stage_a: StageAPreparedDataset | None = None,
    bathy_df: pd.DataFrame | None = None,
    geom_df: pd.DataFrame | None = None,
    nav_df: pd.DataFrame | None = None,
    tb_df: pd.DataFrame | None = None,
    mp_df: pd.DataFrame | None = None,
    diag_df: pd.DataFrame | None = None,
    boot_sum_df: pd.DataFrame | None = None,
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute Task 2.10 comparisons, discharge validation, and Figure P2-6."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    if bathy_df is None or geom_df is None or nav_df is None:
        bathy_df, geom_df, nav_df = reconstruct_bathymetry_and_navigable_domains(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )
    if tb_df is None or mp_df is None or diag_df is None:
        tb_df, mp_df, _, diag_df, _ = reconstruct_transverse_profiles(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )
    if boot_sum_df is None:
        _, boot_sum_df = quantify_profile_uncertainty(tb_df, mp_df, sa.bank_geometries, sa.config)
    if all_scenarios is None:
        all_scenarios, _, _, _ = reconstruct_near_bank_scenarios(mp_df, nav_df, sa.bank_geometries, sa.config)

    out_dir = ROOT_DIR / "outputs" / "phase2" / "comparisons"
    sess_sum_df, fits_df, disch_df, cross_df, nav_val_df = run_comparisons_and_validation(
        sa.registered_transects,
        sa.accepted_map,
        sa.section_geometries,
        sa.bank_geometries,
        bathy_df,
        geom_df,
        mp_df,
        diag_df,
        boot_sum_df,
        all_scenarios,
        sa.config,
        out_dir=out_dir,
    )
    cv_df, unc_df, shared_df = run_section_8_4_validation(
        tb_df,
        mp_df,
        sa.bank_geometries,
        sa.config,
        out_dir=out_dir,
    )
    rot_df = quantify_axis_rotation_sensitivity(mp_df, sa.config, out_dir=out_dir)
    print(
        f"[OK] Saved Section 8.4 blocked CV ({len(cv_df)} rows), (a,b) uncertainty ({len(unc_df)} rows), "
        f"shared-shape comparison ({len(shared_df)} rows), and axis-rotation sensitivity ({len(rot_df)} rows)"
    )
    f6 = generate_analytical_vs_empirical_figure(
        all_scenarios,
        mp_df,
        fits_df,
        ROOT_DIR / "outputs" / "figures" / "fig_phase2_p6_analytical_vs_empirical.png",
    )
    print(f"[OK] Saved comparisons & session summary deliverables -> {out_dir}")
    print(f"[OK] Rendered Figure P2-6 -> {f6}")
    print(
        sess_sum_df[
            [
                "section_id",
                "session_id",
                "reported_discharge_m3_s",
                "reconstructed_discharge_m3_s",
                "upper_mean_velocity_m_s",
                "upper_max_velocity_m_s",
                "velocity_shape_factor",
                "asymmetry_index",
                "fitted_exponent_p",
            ]
        ].to_string(index=False)
    )
    return sess_sum_df, fits_df, disch_df, cross_df, nav_val_df


if __name__ == "__main__":
    run_phase2_comparisons()

