"""Numerical validation, convergence, interpolation sensitivity, and energy checks.

Validation suite components:
- Validation of the ODE solver against the three exact analytical models
- Solver convergence across tolerance/step configurations A, B, C, D
- Interpolation and boundary-continuation sensitivity across Tests 1-5
- Conservation of mechanical energy residual along the ODE trajectory
- Internal consistency between BS2005-OP density and enclosed mass
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from src.analytical_models import (
    ConstantGravityModel,
    HomogeneousSphereModel,
    PointMassModel,
)
from src.energy_solver import PotentialEvaluator, solve_radial_fall_energy
from src.numerical_solver import OdeFallResult, OdeSolverConfig, solve_radial_fall_ode
from src.solar_model import (
    SolarGravityProfile,
    SolarModelDataset,
    build_solar_gravity_profile,
    verify_density_mass_consistency,
)

CONVERGENCE_CONFIGS: tuple[OdeSolverConfig, ...] = (
    OdeSolverConfig(name="A", method="DOP853", rtol=1.0e-6, atol=1.0e-8, max_step=0.02),
    OdeSolverConfig(name="B", method="DOP853", rtol=1.0e-8, atol=1.0e-10, max_step=0.01),
    OdeSolverConfig(name="C", method="DOP853", rtol=1.0e-10, atol=1.0e-12, max_step=0.005),
    OdeSolverConfig(name="D", method="DOP853", rtol=1.0e-12, atol=1.0e-14, max_step=0.001),
)

INTERPOLATION_TESTS: tuple[tuple[str, str, str], ...] = (
    ("1_reference_pchip", "Gravitational acceleration", "pchip"),
    ("2_linear", "Gravitational acceleration", "linear"),
    ("3_cubic_spline", "Gravitational acceleration", "cubic_spline"),
    ("4_mass_pchip", "Enclosed mass fraction", "mass_pchip"),
    ("5_pchip_alt_boundary", "Gravitational acceleration (alt boundaries)", "pchip_alt_boundary"),
)


def validate_against_analytical_models(
    config: OdeSolverConfig | None = None,
    point_mass_epsilons: tuple[float, ...] = (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5),
) -> dict[str, Any]:
    """Verify the ODE solver on constant-gravity, homogeneous-sphere, and point-mass models."""
    cfg = config if config is not None else CONVERGENCE_CONFIGS[2]

    # 1. Constant gravity
    ode_const = solve_radial_fall_ode(
        signed_accel_fn=ConstantGravityModel.signed_acceleration,
        gamma_fn=ConstantGravityModel.gamma,
        model_key="constant",
        config=cfg,
        x_terminal=0.0,
    )
    u_const = np.linspace(0.0, ode_const.u0, 500)
    state_const = ode_const.sol(u_const)
    const_x_err = float(np.max(np.abs(state_const[0] - ConstantGravityModel.x_of_u(u_const))))
    const_w_err = float(np.max(np.abs(state_const[1] - ConstantGravityModel.w_of_u(u_const))))

    # 2. Homogeneous sphere
    ode_hom = solve_radial_fall_ode(
        signed_accel_fn=HomogeneousSphereModel.signed_acceleration,
        gamma_fn=HomogeneousSphereModel.gamma,
        model_key="homogeneous",
        config=cfg,
        x_terminal=0.0,
    )
    u_hom = np.linspace(0.0, ode_hom.u0, 500)
    state_hom = ode_hom.sol(u_hom)
    hom_x_err = float(np.max(np.abs(state_hom[0] - HomogeneousSphereModel.x_of_u(u_hom))))
    hom_w_err = float(np.max(np.abs(state_hom[1] - HomogeneousSphereModel.w_of_u(u_hom))))

    # 3. Point mass truncated at x = eps > 0
    point_mass_checks: list[dict[str, float]] = []
    for eps in point_mass_epsilons:
        # Use tighter max_step near small eps? Actually adaptive DOP853 reduces step size
        # automatically near x = eps to satisfy rtol=1e-10, atol=1e-12!
        ode_pm = solve_radial_fall_ode(
            signed_accel_fn=PointMassModel.signed_acceleration,
            gamma_fn=PointMassModel.gamma,
            model_key=f"point_mass_eps_{eps:.0e}",
            config=cfg,
            x_terminal=eps,
            crossing_radii=(),
        )
        u_exact = float(PointMassModel.u_of_x(eps))
        w_exact = float(PointMassModel.w_of_x(eps))
        u_rem = PointMassModel.remaining_time_from_eps(eps)
        point_mass_checks.append(
            {
                "epsilon": eps,
                "u_ode": ode_pm.u0,
                "u_exact": u_exact,
                "u_abs_error": abs(ode_pm.u0 - u_exact),
                "u_rel_error": abs(ode_pm.u0 - u_exact) / u_exact,
                "speed_w_ode": abs(ode_pm.w_terminal),
                "speed_w_exact": abs(w_exact),
                "speed_w_rel_error": abs(abs(ode_pm.w_terminal) - abs(w_exact)) / abs(w_exact),
                "exact_remaining_u_to_center": u_rem,
                "u_ode_plus_exact_tail": ode_pm.u0 + u_rem,
                "total_u0_rel_error": abs((ode_pm.u0 + u_rem) - PointMassModel.u0)
                / PointMassModel.u0,
            }
        )

    return {
        "constant_gravity": {
            "u0_ode": ode_const.u0,
            "u0_exact": ConstantGravityModel.u0,
            "u0_abs_error": abs(ode_const.u0 - ConstantGravityModel.u0),
            "u0_rel_error": abs(ode_const.u0 - ConstantGravityModel.u0)
            / ConstantGravityModel.u0,
            "speed_w_ode": abs(ode_const.w_terminal),
            "speed_w_exact": ConstantGravityModel.w_center,
            "speed_w_rel_error": abs(
                abs(ode_const.w_terminal) - ConstantGravityModel.w_center
            )
            / ConstantGravityModel.w_center,
            "max_trajectory_x_abs_error": const_x_err,
            "max_velocity_w_abs_error": const_w_err,
        },
        "homogeneous_sphere": {
            "u0_ode": ode_hom.u0,
            "u0_exact": HomogeneousSphereModel.u0,
            "u0_abs_error": abs(ode_hom.u0 - HomogeneousSphereModel.u0),
            "u0_rel_error": abs(ode_hom.u0 - HomogeneousSphereModel.u0)
            / HomogeneousSphereModel.u0,
            "speed_w_ode": abs(ode_hom.w_terminal),
            "speed_w_exact": HomogeneousSphereModel.w_center,
            "speed_w_rel_error": abs(
                abs(ode_hom.w_terminal) - HomogeneousSphereModel.w_center
            )
            / HomogeneousSphereModel.w_center,
            "max_trajectory_x_abs_error": hom_x_err,
            "max_velocity_w_abs_error": hom_w_err,
        },
        "point_mass_truncated": point_mass_checks,
    }


def run_solver_convergence_study(
    profile: SolarGravityProfile,
) -> tuple[pd.DataFrame, dict[str, float | bool]]:
    """Run ODE configurations A, B, C, D and compare against energy quadrature (Sec. 8.2)."""
    energy_res = solve_radial_fall_energy(profile)
    rows: list[dict[str, float | int | str]] = []

    for cfg in CONVERGENCE_CONFIGS:
        ode_res = solve_radial_fall_ode(
            signed_accel_fn=profile.signed_acceleration,
            gamma_fn=profile,
            model_key=f"solar_{cfg.name}",
            config=cfg,
        )
        energy_residual = compute_energy_conservation_residual(ode_res, profile)
        rows.append(
            {
                "config": cfg.name,
                "method": cfg.method,
                "rtol": cfg.rtol,
                "atol": cfg.atol,
                "max_step": cfg.max_step,
                "nfev": ode_res.nfev,
                "u0_ode": ode_res.u0,
                "t_fall_s": ode_res.t_fall_s,
                "t_fall_min": ode_res.t_fall_min,
                "w_center_ode": abs(ode_res.w_terminal),
                "v_center_km_s": ode_res.v_terminal_km_s,
                "rel_diff_vs_energy_u0": abs(ode_res.u0 - energy_res.u0) / energy_res.u0,
                "rel_diff_vs_energy_v": abs(
                     abs(ode_res.w_terminal) - energy_res.w_center
                )
                / energy_res.w_center,
                "max_abs_energy_residual": energy_residual["max_abs_energy_residual"],
            }
        )

    df = pd.DataFrame(rows)
    u_c = float(df.loc[df["config"] == "C", "u0_ode"].iloc[0])
    u_d = float(df.loc[df["config"] == "D", "u0_ode"].iloc[0])
    v_c = float(df.loc[df["config"] == "C", "v_center_km_s"].iloc[0])
    v_d = float(df.loc[df["config"] == "D", "v_center_km_s"].iloc[0])

    rel_cd_u0 = abs(u_c - u_d) / u_d
    rel_cd_v = abs(v_c - v_d) / v_d
    rel_ode_energy_u0 = abs(u_c - energy_res.u0) / energy_res.u0
    rel_ode_energy_v = abs(
        float(df.loc[df["config"] == "C", "w_center_ode"].iloc[0]) - energy_res.w_center
    ) / energy_res.w_center

    summary: dict[str, float | bool] = {
        "u0_config_C": u_c,
        "u0_config_D": u_d,
        "u0_energy": energy_res.u0,
        "rel_diff_CD_u0": rel_cd_u0,
        "rel_diff_CD_v": rel_cd_v,
        "rel_diff_C_vs_energy_u0": rel_ode_energy_u0,
        "rel_diff_C_vs_energy_v": rel_ode_energy_v,
        "criterion_CD_below_1e6": rel_cd_u0 < 1.0e-6 and rel_cd_v < 1.0e-6,
        "criterion_ODE_vs_energy_below_1e6": (
            rel_ode_energy_u0 < 1.0e-6 and rel_ode_energy_v < 1.0e-6
        ),
    }
    return df, summary


def run_interpolation_sensitivity_study(
    dataset: SolarModelDataset,
    config: OdeSolverConfig | None = None,
) -> pd.DataFrame:
    """Evaluate fall time, terminal speed, and peak gravity across Tests 1-5 (Sec. 8.3)."""
    cfg = config if config is not None else CONVERGENCE_CONFIGS[2]
    rows: list[dict[str, float | str]] = []

    ref_u0: float | None = None
    ref_v: float | None = None

    for test_id, interp_qty, method_key in INTERPOLATION_TESTS:
        prof = build_solar_gravity_profile(dataset, method=method_key)
        ode_res = solve_radial_fall_ode(
            signed_accel_fn=prof.signed_acceleration,
            gamma_fn=prof,
            model_key=f"solar_{method_key}",
            config=cfg,
        )
        en_res = solve_radial_fall_energy(prof)
        max_acc = prof.find_maximum_acceleration()

        if ref_u0 is None:
            ref_u0 = ode_res.u0
            ref_v = ode_res.v_terminal_km_s

        dt_s = (ode_res.u0 - ref_u0) * (ode_res.t_fall_s / ode_res.u0)
        rows.append(
            {
                "test_id": test_id,
                "interpolated_quantity": interp_qty,
                "method": method_key,
                "u0_ode": ode_res.u0,
                "u0_energy": en_res.u0,
                "t_fall_s": ode_res.t_fall_s,
                "t_fall_min": ode_res.t_fall_min,
                "v_center_km_s": ode_res.v_terminal_km_s,
                "x_max_accel": max_acc["x_max"],
                "gamma_max": max_acc["gamma_max"],
                "g_max_m_s2": max_acc["g_max_m_s2"],
                "signed_rel_diff_u0_vs_ref": (ode_res.u0 - ref_u0) / ref_u0,
                "abs_rel_diff_u0_vs_ref": abs(ode_res.u0 - ref_u0) / ref_u0,
                "signed_diff_t_fall_s_vs_ref": dt_s,
                "abs_diff_t_fall_s_vs_ref": abs(dt_s),
                "signed_rel_diff_v_center_vs_ref": (
                    ode_res.v_terminal_km_s - (ref_v or 1.0)
                )
                / (ref_v or 1.0),
            }
        )

    return pd.DataFrame(rows)


def compute_energy_conservation_residual(
    ode_res: OdeFallResult,
    profile: SolarGravityProfile,
    n_samples: int = 2_000,
) -> dict[str, float]:
    """Evaluate E(u) = (1/2) w^2(u) - int_{x(u)}^1 gamma(s) ds along [0, u0] (Sec. 8.4)."""
    evaluator = PotentialEvaluator(profile)
    u_grid = np.linspace(0.0, ode_res.u0, n_samples)
    state = ode_res.sol(u_grid)
    x_grid = np.clip(state[0], 0.0, 1.0)
    x_grid[0] = 1.0
    x_grid[-1] = 0.0
    w_grid = state[1]
    w_grid[0] = 0.0
    w_grid[-1] = ode_res.w_terminal

    kinetic = 0.5 * (w_grid ** 2)
    potential_drop = np.asarray(evaluator.potential_drop(x_grid), dtype=float)
    residual = kinetic - potential_drop

    return {
        "max_abs_energy_residual": float(np.max(np.abs(residual))),
        "rms_energy_residual": float(np.sqrt(np.mean(residual ** 2))),
        "terminal_energy_residual": float(abs(residual[-1])),
    }


def run_all_validations(
    dataset: SolarModelDataset,
    reference_profile: SolarGravityProfile,
    reference_ode: OdeFallResult,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Execute the complete numerical validation suite and bundle JSON + table outputs."""
    profile_checks = reference_profile.verify_physical_conditions()
    analytical_checks = validate_against_analytical_models()
    convergence_df, convergence_summary = run_solver_convergence_study(reference_profile)
    interp_df = run_interpolation_sensitivity_study(dataset)
    energy_res = solve_radial_fall_energy(reference_profile)
    energy_traj_check = compute_energy_conservation_residual(
        reference_ode, reference_profile
    )
    density_check = verify_density_mass_consistency(dataset)

    report: dict[str, Any] = {
        "interpolated_profile_conditions": profile_checks,
        "ode_vs_energy_conservation": {
            "u0_ode": reference_ode.u0,
            "u0_energy": energy_res.u0,
            "u0_abs_diff": abs(reference_ode.u0 - energy_res.u0),
            "u0_rel_diff": abs(reference_ode.u0 - energy_res.u0) / energy_res.u0,
            "t_fall_ode_s": reference_ode.t_fall_s,
            "t_fall_energy_s": energy_res.t_fall_s,
            "t_fall_ode_min": reference_ode.t_fall_min,
            "t_fall_energy_min": energy_res.t_fall_min,
            "v_center_ode_km_s": reference_ode.v_terminal_km_s,
            "v_center_energy_km_s": energy_res.v_center_km_s,
            "v_center_rel_diff": abs(
                reference_ode.v_terminal_km_s - energy_res.v_center_km_s
            )
            / energy_res.v_center_km_s,
            "energy_quad_abs_error_estimate": energy_res.quad_abs_error_est,
        },
        "energy_conservation_along_trajectory": energy_traj_check,
        "analytical_model_validation": analytical_checks,
        "solver_convergence_summary": convergence_summary,
        "density_mass_consistency": density_check,
    }
    return report, convergence_df, interp_df

