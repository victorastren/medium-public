#!/usr/bin/env python3
"""Main execution pipeline for free fall to the center of the Sun.

Loads the complete 1,268-zone BS2005-OP standard solar model, solves the radial
equation of motion with DOP853, cross-checks independently via mechanical energy
conservation, executes all validation/convergence/sensitivity suites, compares
the four physical models, and exports all CSV and JSON datasets to `outputs/`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import scipy

from src.comparison import (
    build_model_comparison_table,
    build_radial_crossings_table,
    build_radial_profiles_table,
    build_solar_model_export_table,
    build_trajectories_table,
    verify_physical_inequalities,
)
from src.constants import (
    BS05_L_SUN_ERG_S,
    BS05_M_SUN_KG,
    BS05_R_SUN_M,
    GM_SUN,
    G_NEWTON,
    G_SURFACE,
    M_SUN_IAU,
    RHO_MEAN_SUN_BS05,
    RHO_MEAN_SUN_IAU,
    R_SUN,
    TAU_SUN,
    TAU_SUN_MIN,
    V_SUN,
    V_SUN_KM_S,
)
from src.energy_solver import solve_radial_fall_energy
from src.numerical_solver import OdeSolverConfig, solve_radial_fall_ode
from src.solar_model import (
    build_solar_gravity_profile,
    compute_solar_structure_diagnostics,
    load_bs2005_op,
)
from src.validation import run_all_validations

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
DATA_PATH = BASE_DIR / "data" / "bs05op.dat"
OUTPUTS_DIR = BASE_DIR / "outputs"


def _sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def run_pipeline(
    data_path: Path = DATA_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, object]:
    """Run the full solar free-fall numerical analysis and export all artifacts."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Loading BS2005-OP standard solar model from {data_path}")
    dataset = load_bs2005_op(data_path)
    logging.info(
        f"Imported {dataset.n_rows} solar zones: x in [{dataset.x[0]:.5f}, {dataset.x[-1]:.5f}], "
        f"m in [{dataset.m[0]:.7f}, {dataset.m[-1]:.7f}]"
    )

    # Reference gravity profile (PCHIP on gamma_i with gamma(0)=0, gamma(1)=1)
    ref_profile = build_solar_gravity_profile(dataset, method="pchip")
    ref_cfg = OdeSolverConfig(
        name="C_reference",
        method="DOP853",
        u_max=2.0,
        rtol=1.0e-10,
        atol=1.0e-12,
        max_step=0.005,
    )

    logging.info("Integrating dimensionless radial equation of motion with DOP853")
    ref_ode = solve_radial_fall_ode(
        signed_accel_fn=ref_profile.signed_acceleration,
        gamma_fn=ref_profile,
        model_key="solar_bs2005",
        config=ref_cfg,
    )

    logging.info("Computing independent solution via mechanical energy conservation")
    ref_energy = solve_radial_fall_energy(ref_profile)

    logging.info(
        f"BS2005-OP Fall Time (ODE):    u0 = {ref_ode.u0:.10f}, "
        f"t = {ref_ode.t_fall_s:.4f} s ({ref_ode.t_fall_min:.6f} min), "
        f"v_center = {ref_ode.v_terminal_km_s:.4f} km/s"
    )
    logging.info(
        f"BS2005-OP Fall Time (Energy): u0 = {ref_energy.u0:.10f}, "
        f"t = {ref_energy.t_fall_s:.4f} s ({ref_energy.t_fall_min:.6f} min), "
        f"v_center = {ref_energy.v_center_km_s:.4f} km/s"
    )

    logging.info("Computing internal solar structure and maximum-gravity diagnostics")
    structure_diag = compute_solar_structure_diagnostics(dataset, ref_profile)
    inequality_checks = verify_physical_inequalities(dataset, ref_profile, ref_ode)

    logging.info("Running validation, convergence, and interpolation sensitivity suites")
    validation_report, convergence_df, interp_df = run_all_validations(
        dataset, ref_profile, ref_ode
    )
    validation_report["dataset_integrity"] = {
        "n_rows": dataset.n_rows,
        "sha256": dataset.sha256,
        "footer_rsun_cm": dataset.footer_rsun_cm,
        "footer_lsun_erg_s": dataset.footer_lsun_erg_s,
    }
    validation_report["solar_structure_diagnostics"] = structure_diag
    validation_report["physical_inequalities"] = inequality_checks

    logging.info("Building comparison, radial crossings, profiles, and trajectory tables")
    solar_export_df = build_solar_model_export_table(dataset)
    comparison_df = build_model_comparison_table(ref_profile, ref_ode)
    crossings_df = build_radial_crossings_table(ref_ode)
    profiles_df = build_radial_profiles_table(dataset, ref_profile)
    trajectories_df = build_trajectories_table(ref_profile, ref_ode)

    # Export CSV datasets
    solar_export_df.to_csv(outputs_dir / "solar_model.csv", index=False)
    profiles_df.to_csv(outputs_dir / "radial_profiles.csv", index=False)
    trajectories_df.to_csv(outputs_dir / "trajectories.csv", index=False)
    comparison_df.to_csv(outputs_dir / "model_comparison.csv", index=False)
    crossings_df.to_csv(outputs_dir / "radial_crossings.csv", index=False)
    convergence_df.to_csv(outputs_dir / "solver_convergence.csv", index=False)
    interp_df.to_csv(outputs_dir / "interpolation_sensitivity.csv", index=False)

    # Export JSON reports
    (outputs_dir / "validation_results.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )

    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": {
            "model_name": "BS2005-OP Standard Solar Model",
            "reference": "Bahcall, J. N., Serenelli, A. M., & Basu, S. (2005), ApJ, 621, L85-L88",
            "doi": "https://doi.org/10.1086/428929",
            "url": "https://www.sns.ias.edu/~jnb/SNdata/Export/BS2005/bs05op.dat",
            "local_file": str(data_path.relative_to(BASE_DIR)),
            "sha256": _sha256_of_file(data_path),
            "n_zones": dataset.n_rows,
            "x_min_tabulated": float(dataset.x[0]),
            "x_max_tabulated": float(dataset.x[-1]),
            "m_min_tabulated": float(dataset.m[0]),
            "m_max_tabulated": float(dataset.m[-1]),
            "footer_rsun_cm": dataset.footer_rsun_cm,
            "footer_lsun_erg_s": dataset.footer_lsun_erg_s,
        },
        "physical_constants_iau_2015": {
            "reference": "Prsa, A., et al. (2016), AJ, 152, 41 (IAU 2015 Resolution B3)",
            "R_sun_m": R_SUN,
            "GM_sun_m3_s2": GM_SUN,
            "g_surface_m_s2": G_SURFACE,
            "tau_sun_s": TAU_SUN,
            "tau_sun_min": TAU_SUN_MIN,
            "v_sun_m_s": V_SUN,
            "v_sun_km_s": V_SUN_KM_S,
            "G_codata_m3_kg_s2": G_NEWTON,
            "M_sun_iau_kg": M_SUN_IAU,
            "rho_mean_sun_iau_kg_m3": RHO_MEAN_SUN_IAU,
        },
        "native_bs2005_constants": {
            "R_sun_bs05_m": BS05_R_SUN_M,
            "L_sun_bs05_erg_s": BS05_L_SUN_ERG_S,
            "M_sun_bs05_kg": BS05_M_SUN_KG,
            "rho_mean_sun_bs05_kg_m3": RHO_MEAN_SUN_BS05,
            "normalization_note": (
                "Dimensionless profiles x = r/R_sun and m(x) = M(r)/M_sun from BS2005-OP "
                "are retained directly and rescaled to physical units using IAU 2015 nominal "
                "R_sun and GM_sun."
            ),
        },
        "numerical_methodology": {
            "principal_interpolation": "SciPy PchipInterpolator on gamma_i = m_i / x_i^2",
            "center_boundary_condition": "gamma(0) = 0 (exact zero at solar center)",
            "surface_boundary_condition": (
                "Mass-preserving PCHIP m(x)/x^2 across untabulated outer 1.662% radius "
                "[0.98338, 1.0] to gamma(1) = 1, strictly preserving M(r) <= M_sun"
            ),
            "ode_solver": {
                "method": ref_cfg.method,
                "rtol": ref_cfg.rtol,
                "atol": ref_cfg.atol,
                "max_step": ref_cfg.max_step,
                "terminal_event": "x(u) = 0 (direction = -1)",
                "odd_extension": "a(x) = -sgn(x) * gamma(|x|)",
            },
            "energy_solver": (
                "SciPy quad on regularized integral x = 1 - z^2 using exact PPoly "
                "antiderivatives and cancellation-free surface Taylor expansion"
            ),
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (outputs_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (outputs_dir / "numerical_summary.md").write_text(
        _format_markdown_summary(
            dataset=dataset,
            comparison_df=comparison_df,
            crossings_df=crossings_df,
            convergence_df=convergence_df,
            interp_df=interp_df,
            validation_report=validation_report,
        ),
        encoding="utf-8",
    )

    logging.info(f"Exported all 10 CSV/JSON/Markdown artifacts to {outputs_dir}")
    return {
        "comparison_df": comparison_df,
        "crossings_df": crossings_df,
        "convergence_df": convergence_df,
        "interp_df": interp_df,
        "validation_report": validation_report,
    }


def _format_markdown_summary(
    dataset: object,
    comparison_df: pd.DataFrame,
    crossings_df: pd.DataFrame,
    convergence_df: pd.DataFrame,
    interp_df: pd.DataFrame,
    validation_report: dict[str, object],
) -> str:
    """Programmatically render outputs/numerical_summary.md from computed results."""
    diag: dict[str, float] = validation_report["solar_structure_diagnostics"]  # type: ignore[assignment]
    ineq: dict[str, float | bool] = validation_report["physical_inequalities"]  # type: ignore[assignment]
    ode_en: dict[str, float] = validation_report["ode_vs_energy_conservation"]  # type: ignore[assignment]
    en_traj: dict[str, float] = validation_report["energy_conservation_along_trajectory"]  # type: ignore[assignment]
    conv_sum: dict[str, float | bool] = validation_report["solver_convergence_summary"]  # type: ignore[assignment]
    dens_chk: dict[str, float] = validation_report["density_mass_consistency"]  # type: ignore[assignment]

    solar_row = comparison_df.loc[comparison_df["model_key"] == "solar_bs2005"].iloc[0]
    t_at_gmax_min = float(solar_row["t_at_max_accel_min"])
    u_at_gmax = float(solar_row["u_at_max_accel"])
    t_rem_gmax_s = (float(solar_row["fall_time_min"]) - t_at_gmax_min) * 60.0

    comp_lines = []
    for _, row in comparison_df.iterrows():
        v_str = (
            "Divergent (inf)"
            if not np.isfinite(row["speed_center_km_s"])
            else f"{row['speed_center_km_s']:.2f}"
        )
        gmax_str = (
            "Divergent (inf)"
            if not np.isfinite(row["max_accel_m_s2"])
            else f"{row['max_accel_m_s2']:.2f}"
        )
        gc_str = (
            "Divergent (inf)"
            if not np.isfinite(row["accel_center_gamma"])
            else f"{row['accel_center_m_s2']:.2f}"
        )
        comp_lines.append(
            f"| {row['model_label']} | {row['alpha']:.6f} | {row['fall_time_s']:.2f} | "
            f"{row['fall_time_min']:.4f} | {row['relative_error_pct']:+.2f}% | "
            f"{v_str} | {gmax_str} | {gc_str} |"
        )

    cross_lines = []
    for xc in (1.0, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0):
        sub = crossings_df.loc[crossings_df["x_radius"] == xc]
        sol_c = sub.loc[sub["model_key"] == "solar_bs2005"].iloc[0]
        pm_c = sub.loc[sub["model_key"] == "point_mass"].iloc[0]
        pm_v = "inf" if not np.isfinite(pm_c["speed_km_s"]) else f"{pm_c['speed_km_s']:.1f}"
        cross_lines.append(
            f"| {xc:.2f} | {sol_c['t_elapsed_min']:.2f} | {pm_c['t_elapsed_min']:.2f} | "
            f"{sol_c['t_remaining_s']:.2f} | {sol_c['pct_fall_time_remaining']:.2f}% | "
            f"{sol_c['speed_km_s']:.1f} | {pm_v} | {sol_c['g_m_s2']:.1f} |"
        )

    interp_lines = []
    for _, row in interp_df.iterrows():
        interp_lines.append(
            f"| `{row['test_id']}` | {row['u0_ode']:.10f} | {row['t_fall_s']:.4f} | "
            f"{row['t_fall_min']:.6f} | {row['signed_diff_t_fall_s_vs_ref']:+.4f} | "
            f"{row['v_center_km_s']:.4f} | {row['g_max_m_s2']:.2f} |"
        )

    conv_lines = []
    for _, row in conv_df_iter(convergence_df):
        conv_lines.append(
            f"| `{row['config']}` | `{row['rtol']:.0e}` / `{row['atol']:.0e}` | "
            f"{row['max_step']} | {int(row['nfev'])} | {row['u0_ode']:.10f} | "
            f"{row['v_center_km_s']:.6f} | {row['rel_diff_vs_energy_u0']:.2e} | "
            f"{row['max_abs_energy_residual']:.2e} |"
        )

    sha_str = getattr(dataset, "sha256", "")
    return "\n".join(
        [
            "# Numerical Results Summary — Free Fall Inside the Sun",
            "",
            f"Programmatically generated by `main.py` from `data/bs05op.dat` "
            f"(1,268 zones; SHA-256 `{sha_str[:16]}...`).",
            "",
            "## 1. Nominal IAU 2015 Solar Scales",
            "",
            f"- $R_\\odot = {R_SUN:.3e}\\;\\mathrm{{m}}$",
            f"- $GM_\\odot = {GM_SUN:.7e}\\;\\mathrm{{m^3\\,s^{{-2}}}}$",
            f"- $g_\\odot = {G_SURFACE:.8f}\\;\\mathrm{{m\\,s^{{-2}}}}$",
            f"- $\\tau_\\odot = {TAU_SUN:.8f}\\;\\mathrm{{s}} = {TAU_SUN_MIN:.8f}\\;\\mathrm{{min}}$",
            f"- $v_\\odot = {V_SUN_KM_S:.8f}\\;\\mathrm{{km\\,s^{{-1}}}}$",
            "",
            "## 2. Four-Model Comparison (`outputs/model_comparison.csv`)",
            "",
            "| Model | $\\alpha$ | Fall time (s) | Fall time (min) | Rel. error (%) | Center speed (km/s) | Peak $g$ ($\\mathrm{m\\,s^{-2}}$) | Center $g$ ($\\mathrm{m\\,s^{-2}}$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *comp_lines,
            "",
            "## 3. Solar Interior Structure & Peak Gravity (`outputs/validation_results.json`)",
            "",
            f"- Central density (zone 1, $x = 0.00160$): ${diag['rho_c_first_tabulated_cgs']:.1f}\\;\\mathrm{{g\\,cm^{{-3}}}} = {diag['rho_c_first_tabulated_kg_m3']:.1f}\\;\\mathrm{{kg\\,m^{{-3}}}}$",
            f"- Central-to-mean density ratio: ${diag['rho_c_over_rho_mean_iau']:.2f}$ (IAU) / ${diag['rho_c_over_rho_mean_bs05']:.2f}$ (BS2005 native)",
            f"- Enclosed mass fractions: $m(0.1) = {diag['m_at_0p1']:.4f}$, $m(0.2) = {diag['m_at_0p2']:.4f}$, $m(0.5) = {diag['m_at_0p5']:.4f}$",
            f"- Mass containment radii: $x_{{50}} = {diag['x_50_mass']:.4f}$ (volume ${100.0 * diag['volume_fraction_at_x_50']:.2f}\\%$), $x_{{90}} = {diag['x_90_mass']:.4f}$, $x_{{99}} = {diag['x_99_mass']:.4f}$",
            f"- Maximum gravity: $\\gamma_{{\\max}} = {diag['gamma_max']:.6f}$, $g_{{\\max}} = {diag['g_max_m_s2']:.2f}\\;\\mathrm{{m\\,s^{{-2}}}}$ at $x_{{\\max}} = {diag['x_max_accel']:.5f}$ ($r = {diag['r_max_accel_km']:.0f}\\;\\mathrm{{km}}$, $m = {100.0 * diag['m_at_x_max']:.2f}\\%$, volume ${100.0 * diag['volume_fraction_at_x_max']:.3f}\\%$)",
            f"- Arrival time at $x_{{\\max}}$: $u = {u_at_gmax:.6f}$, $t(g_{{\\max}}) = {t_at_gmax_min:.4f}\\;\\mathrm{{min}}$ (remaining time to center: ${t_rem_gmax_s:.2f}\\;\\mathrm{{s}}$)",
            f"- Extremum density check $[\\rho(r_{{\\max}}) - \\frac{{2}}{{3}}\\bar{{\\rho}}(r_{{\\max}})] / (\\frac{{2}}{{3}}\\bar{{\\rho}})$: ${100.0 * diag['extremum_density_condition_rel_diff']:+.2f}\\%$",
            f"- Inner crossing where $g(r) = g_\\odot$: $x = {diag['x_inner_where_g_equals_g_surface']:.5f}$ ($g > g_\\odot$ across ${100.0 * (1.0 - diag['x_inner_where_g_equals_g_surface']):.2f}\\%$ of $R_\\odot$)",
            f"- Origin of BS2005-OP vs. Point-Mass difference (${ineq['delta_t_solar_minus_point_total_s']:.2f}\\;\\mathrm{{s}}$ total): ${ineq['delta_t_outer_75pct_radius_s']:.2f}\\;\\mathrm{{s}}$ in outer $75\\%$ of $R_\\odot$, ${ineq['delta_t_inner_25pct_radius_s']:.2f}\\;\\mathrm{{s}}$ (${ineq['pct_of_point_mass_diff_from_inner_quarter']:.1f}\\%$) inside $r \\le 0.25 R_\\odot$",
            "",
            "## 4. Radial Landmark Crossings (`outputs/radial_crossings.csv`)",
            "",
            "| $x = r/R_\\odot$ | BS2005-OP $t$ (min) | Point Mass $t$ (min) | BS2005-OP $t_{\\mathrm{rem}}$ (s) | BS2005-OP % time rem. | BS2005-OP $v$ (km/s) | Point Mass $v$ (km/s) | BS2005-OP $g$ ($\\mathrm{m\\,s^{-2}}$) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *cross_lines,
            "",
            "## 5. Solver Convergence (`outputs/solver_convergence.csv`)",
            "",
            "| Config | `rtol` / `atol` | `max_step` | `nfev` | $u_0^{\\mathrm{ODE}}$ | $v_{\\mathrm{center}}$ (km/s) | Rel. diff vs. energy $u_0$ | Max $|\\mathcal{E}(u)|$ |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *conv_lines,
            "",
            f"- ODE vs. Energy Conservation: $u_0^{{\\mathrm{{ODE}}}} = {ode_en['u0_ode']:.10f}$, $u_0^{{\\mathrm{{energy}}}} = {ode_en['u0_energy']:.10f}$ (rel. diff ${ode_en['u0_rel_diff']:.2e}$); max $|\\mathcal{{E}}(u)| = {en_traj['max_abs_energy_residual']:.2e}$",
            f"- Config C vs. Config D relative difference: ${conv_sum['rel_diff_CD_u0']:.2e}$ in $u_0$, ${conv_sum['rel_diff_CD_v']:.2e}$ in $v_{{\\mathrm{{center}}}}$",
            "",
            "## 6. Interpolation & Boundary Sensitivity (`outputs/interpolation_sensitivity.csv`)",
            "",
            "| Test ID | $u_0^{\\mathrm{ODE}}$ | $t_{\\mathrm{fall}}$ (s) | $t_{\\mathrm{fall}}$ (min) | $\\Delta t$ vs. ref (s) | $v_{\\mathrm{center}}$ (km/s) | $g_{\\max}$ ($\\mathrm{m\\,s^{-2}}$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            *interp_lines,
            "",
            "## 7. Physical Inequalities & Density-Mass Consistency",
            "",
            f"- $m_{{\\mathrm{{solar}}}}(x) \\le 1$ and $x^2 \\gamma_{{\\mathrm{{solar}}}}(x) \\le 1$: `{ineq['m_solar_le_1']}` (max implied mass fraction $= {ineq['max_implied_mass_fraction']:.10f}$)",
            f"- $\\gamma_{{\\mathrm{{hom}}}}(x) \\le \\gamma_{{\\mathrm{{solar}}}}(x) \\le \\gamma_{{\\mathrm{{point}}}}(x)$ on $(0, 1]$: `{ineq['gamma_solar_ge_gamma_hom'] and ineq['gamma_solar_le_gamma_point']}`",
            f"- $t_{{\\mathrm{{point}}}} \\le t_{{\\mathrm{{solar}}}} \\le t_{{\\mathrm{{hom}}}}$: `{ineq['fall_time_ordering_t_point_le_t_solar_le_t_hom']}`",
            f"- Reconstructed mass from density $\\max |m_\\rho - m|$: ${dens_chk['max_abs_diff_bs05_norm']:.2e}$ (${100.0 * dens_chk['max_rel_diff_m_ge_1e4_bs05_norm']:.2f}\\%$ max rel. for $m \\ge 10^{{-4}}$)",
            "",
        ]
    )


def conv_df_iter(df: pd.DataFrame):
    return df.iterrows()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    results = run_pipeline()
    comp_df: pd.DataFrame = results["comparison_df"]  # type: ignore[assignment]
    val: dict[str, object] = results["validation_report"]  # type: ignore[assignment]
    diag: dict[str, float] = val["solar_structure_diagnostics"]  # type: ignore[assignment]

    print("\n=== FOUR-MODEL SUMMARY COMPARISON ===")
    display_cols = [
        "model_label",
        "alpha",
        "fall_time_s",
        "fall_time_min",
        "relative_error_pct",
        "speed_center_km_s",
        "max_accel_m_s2",
    ]
    print(comp_df[display_cols].to_string(index=False))

    print("\n=== KEY SOLAR INTERIOR & PEAK GRAVITY DIAGNOSTICS ===")
    print(
        f"  Peak gravity: gamma_max = {diag['gamma_max']:.6f}, "
        f"g_max = {diag['g_max_m_s2']:.2f} m/s^2 at x_max = {diag['x_max_accel']:.5f} "
        f"(r = {diag['r_max_accel_km']:.0f} km, m(x_max) = {diag['m_at_x_max']:.4f})"
    )
    print(
        f"  Inner radius where g(r) = g_sun: x = {diag['x_inner_where_g_equals_g_surface']:.5f}"
    )
    print(
        f"  Enclosed mass fractions: m(0.1) = {diag['m_at_0p1']:.4f}, "
        f"m(0.2) = {diag['m_at_0p2']:.4f}, m(0.5) = {diag['m_at_0p5']:.4f}"
    )
    print(
        f"  Mass containment radii: x_50 = {diag['x_50_mass']:.4f}, "
        f"x_90 = {diag['x_90_mass']:.4f}, x_99 = {diag['x_99_mass']:.4f}"
    )


if __name__ == "__main__":
    main()

