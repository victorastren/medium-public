"""Four-model physical comparison, inequality verification, and dataset builders.

Provides:
- Summary comparison table with signed relative fall-time errors
- Theoretical ordering and monotonicity inequality checks
- Radial profiles (0 <= x <= 1) and time trajectories (0 <= u <= u_0)
- Arrival times, remaining-time fractions, and speeds at prescribed radii
"""

from __future__ import annotations

from typing import Any
import math
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from src.analytical_models import (
    ConstantGravityModel,
    HomogeneousSphereModel,
    PointMassModel,
    convert_dimensionless_trajectory_to_si,
)
from src.constants import (
    G_SURFACE,
    METERS_PER_KILOMETER,
    R_SUN,
    SECONDS_PER_MINUTE,
    TAU_SUN,
    V_SUN,
)
from src.energy_solver import PotentialEvaluator
from src.numerical_solver import OdeFallResult, sample_ode_trajectory
from src.solar_model import SolarGravityProfile, SolarModelDataset

PRESCRIBED_CROSSING_RADII: tuple[tuple[float, str], ...] = (
    (1.0, "Solar surface (release from rest)"),
    (0.9, "First 10% of radial journey completed"),
    (0.75, "First quarter completed"),
    (0.5, "Halfway to the solar center"),
    (0.25, "Three quarters completed"),
    (0.1, "Innermost 10% of solar radius reached"),
    (0.0, "Solar center reached"),
)


def verify_physical_inequalities(
    dataset: SolarModelDataset,
    solar_profile: SolarGravityProfile,
    solar_ode: OdeFallResult,
) -> dict[str, bool | float]:
    """Verify theoretical enclosed-mass, acceleration, and fall-time bounds across (0, 1]."""
    x_ext = np.concatenate(([0.0], dataset.x, [1.0]))
    m_ext = np.concatenate(([0.0], dataset.m, [1.0]))
    m_interp = PchipInterpolator(x_ext, m_ext, extrapolate=False)

    # Dense check across the full interior and outer gap (0, 1]
    x_grid = np.unique(
        np.concatenate(
            (
                np.linspace(1.0e-5, 1.0, 20_000),
                np.linspace(float(dataset.x[-1]), 1.0, 5_000),
            )
        )
    )
    m_vals = np.asarray(m_interp(x_grid), dtype=float)
    g_solar = np.asarray(solar_profile(x_grid), dtype=float)
    g_hom = np.asarray(HomogeneousSphereModel.gamma(x_grid), dtype=float)
    g_point = np.asarray(PointMassModel.gamma(x_grid), dtype=float)
    m_implied = (x_grid ** 2) * g_solar

    tol = 1.0e-14
    m_le_1 = bool(np.all(m_vals <= 1.0 + tol) and np.all(m_implied <= 1.0 + tol))
    m_ge_x3 = bool(np.all(m_vals >= (x_grid ** 3) - tol))
    g_ge_hom = bool(np.all(g_solar >= g_hom - tol))
    g_le_point = bool(np.all(g_solar <= g_point + tol))

    t_point = PointMassModel.u0 * TAU_SUN
    t_solar = solar_ode.t_fall_s
    t_hom = HomogeneousSphereModel.u0 * TAU_SUN
    fall_time_ordering_ok = bool(t_point <= t_solar <= t_hom)

    # Quantify origin of fall-time difference between BS2005-OP and Point Mass (Sec. 6)
    t_pm_025 = float(PointMassModel.u_of_x(0.25)) * TAU_SUN
    t_sol_025 = solar_ode.crossings[0.25].t_s
    dt_outer_75 = t_sol_025 - t_pm_025
    dt_total = t_solar - t_point
    dt_inner_25 = dt_total - dt_outer_75

    return {
        "m_solar_le_1": m_le_1,
        "m_solar_ge_x3": m_ge_x3,
        "gamma_solar_ge_gamma_hom": g_ge_hom,
        "gamma_solar_le_gamma_point": g_le_point,
        "max_implied_mass_fraction": float(np.max(m_implied)),
        "min_margin_gamma_minus_hom": float(np.min(g_solar - g_hom)),
        "min_margin_point_minus_gamma": float(np.min(g_point - g_solar)),
        "fall_time_ordering_t_point_le_t_solar_le_t_hom": fall_time_ordering_ok,
        "t_point_s": t_point,
        "t_solar_s": t_solar,
        "t_hom_s": t_hom,
        "delta_t_solar_minus_point_total_s": dt_total,
        "delta_t_outer_75pct_radius_s": dt_outer_75,
        "delta_t_inner_25pct_radius_s": dt_inner_25,
        "pct_of_point_mass_diff_from_inner_quarter": 100.0 * (dt_inner_25 / dt_total),
    }


def build_model_comparison_table(
    solar_profile: SolarGravityProfile,
    solar_ode: OdeFallResult,
) -> pd.DataFrame:
    """Build the four-model summary table including signed relative fall-time errors."""
    t_ref_s = solar_ode.t_fall_s
    max_solar = solar_profile.find_maximum_acceleration()
    x_max = max_solar["x_max"]

    # Locate time u_at_max when probe crosses x = x_max along dense output
    from scipy.optimize import brentq

    u_at_max = float(
        brentq(
            lambda uv: float(solar_ode.sol(uv)[0]) - x_max,
            0.0,
            solar_ode.u0,
            xtol=1.0e-14,
        )
    )

    const_sum = ConstantGravityModel.summary()
    point_sum = PointMassModel.summary()
    hom_sum = HomogeneousSphereModel.summary()

    def rel_err_pct(t_s: float) -> float:
        return 100.0 * (t_s - t_ref_s) / t_ref_s

    rows: list[dict[str, Any]] = [
        {
            "model_key": const_sum.key,
            "model_label": const_sum.label,
            "alpha": const_sum.alpha,
            "fall_time_s": const_sum.fall_time_s,
            "fall_time_min": const_sum.fall_time_min,
            "relative_error_pct": rel_err_pct(const_sum.fall_time_s),
            "speed_center_w": const_sum.speed_center_w,
            "speed_center_m_s": const_sum.speed_center_m_s,
            "speed_center_km_s": const_sum.speed_center_km_s,
            "accel_center_gamma": const_sum.accel_center_gamma,
            "accel_center_m_s2": const_sum.accel_center_m_s2,
            "max_accel_gamma": 1.0,
            "max_accel_m_s2": G_SURFACE,
            "x_at_max_accel": math.nan,
            "u_at_max_accel": math.nan,
            "t_at_max_accel_min": math.nan,
            "max_accel_location_note": "attained_at_every_radius_x_in_[0,1]",
        },
        {
            "model_key": point_sum.key,
            "model_label": point_sum.label,
            "alpha": point_sum.alpha,
            "fall_time_s": point_sum.fall_time_s,
            "fall_time_min": point_sum.fall_time_min,
            "relative_error_pct": rel_err_pct(point_sum.fall_time_s),
            "speed_center_w": math.inf,
            "speed_center_m_s": math.inf,
            "speed_center_km_s": math.inf,
            "accel_center_gamma": math.inf,
            "accel_center_m_s2": math.inf,
            "max_accel_gamma": math.inf,
            "max_accel_m_s2": math.inf,
            "x_at_max_accel": 0.0,
            "u_at_max_accel": point_sum.alpha,
            "t_at_max_accel_min": point_sum.fall_time_min,
            "max_accel_location_note": "divergent_limit_as_x_to_0",
        },
        {
            "model_key": hom_sum.key,
            "model_label": hom_sum.label,
            "alpha": hom_sum.alpha,
            "fall_time_s": hom_sum.fall_time_s,
            "fall_time_min": hom_sum.fall_time_min,
            "relative_error_pct": rel_err_pct(hom_sum.fall_time_s),
            "speed_center_w": hom_sum.speed_center_w,
            "speed_center_m_s": hom_sum.speed_center_m_s,
            "speed_center_km_s": hom_sum.speed_center_km_s,
            "accel_center_gamma": hom_sum.accel_center_gamma,
            "accel_center_m_s2": hom_sum.accel_center_m_s2,
            "max_accel_gamma": 1.0,
            "max_accel_m_s2": G_SURFACE,
            "x_at_max_accel": 1.0,
            "u_at_max_accel": 0.0,
            "t_at_max_accel_min": 0.0,
            "max_accel_location_note": "solar_surface_x=1",
        },
        {
            "model_key": "solar_bs2005",
            "model_label": "BS2005-OP",
            "alpha": solar_ode.u0,
            "fall_time_s": solar_ode.t_fall_s,
            "fall_time_min": solar_ode.t_fall_min,
            "relative_error_pct": 0.0,
            "speed_center_w": abs(solar_ode.w_terminal),
            "speed_center_m_s": solar_ode.v_terminal_m_s,
            "speed_center_km_s": solar_ode.v_terminal_km_s,
            "accel_center_gamma": solar_ode.gamma_terminal,
            "accel_center_m_s2": solar_ode.g_terminal_m_s2,
            "max_accel_gamma": max_solar["gamma_max"],
            "max_accel_m_s2": max_solar["g_max_m_s2"],
            "x_at_max_accel": x_max,
            "u_at_max_accel": u_at_max,
            "t_at_max_accel_min": (u_at_max * TAU_SUN) / SECONDS_PER_MINUTE,
            "max_accel_location_note": "interior_maximum",
        },
    ]
    return pd.DataFrame(rows)


def build_radial_crossings_table(solar_ode: OdeFallResult) -> pd.DataFrame:
    """Build arrival times, remaining-time fractions, and speeds at prescribed radii."""
    rows: list[dict[str, Any]] = []

    for x_c, desc in PRESCRIBED_CROSSING_RADII:
        # 1. Constant gravity
        u_c = float(ConstantGravityModel.u_of_x(x_c))
        w_c = float(ConstantGravityModel.speed_w_of_x(x_c))
        g_c = float(ConstantGravityModel.gamma(x_c))
        rows.append(
            _format_crossing_row(
                "constant", "Constant gravity", x_c, desc, u_c, ConstantGravityModel.u0, w_c, g_c
            )
        )

        # 2. Point mass (exact divergences at x_c = 0)
        u_p = float(PointMassModel.u_of_x(x_c))
        w_p = float(PointMassModel.speed_w_of_x(x_c))
        g_p = float(PointMassModel.gamma(x_c))
        rows.append(
            _format_crossing_row(
                "point_mass", "Point mass", x_c, desc, u_p, PointMassModel.u0, w_p, g_p
            )
        )

        # 3. Homogeneous sphere
        u_h = float(HomogeneousSphereModel.u_of_x(x_c))
        w_h = float(HomogeneousSphereModel.speed_w_of_x(x_c))
        g_h = float(HomogeneousSphereModel.gamma(x_c))
        rows.append(
            _format_crossing_row(
                "homogeneous",
                "Homogeneous sphere",
                x_c,
                desc,
                u_h,
                HomogeneousSphereModel.u0,
                w_h,
                g_h,
            )
        )

        # 4. Realistic solar model (BS2005-OP)
        rec = solar_ode.crossings[x_c]
        rows.append(
            _format_crossing_row(
                "solar_bs2005",
                "BS2005-OP",
                x_c,
                desc,
                rec.u,
                solar_ode.u0,
                abs(rec.w),
                rec.gamma,
            )
        )

    return pd.DataFrame(rows)


def _format_crossing_row(
    model_key: str,
    model_label: str,
    x_c: float,
    interpretation: str,
    u_val: float,
    u0_total: float,
    speed_w: float,
    gamma_val: float,
) -> dict[str, Any]:
    u_rem = max(0.0, u0_total - u_val)
    return {
        "model_key": model_key,
        "model_label": model_label,
        "x_radius": x_c,
        "r_km": (x_c * R_SUN) / METERS_PER_KILOMETER,
        "interpretation": interpretation,
        "u_elapsed": u_val,
        "t_elapsed_s": u_val * TAU_SUN,
        "t_elapsed_min": (u_val * TAU_SUN) / SECONDS_PER_MINUTE,
        "fraction_of_fall_time_elapsed": u_val / u0_total,
        "t_remaining_s": u_rem * TAU_SUN,
        "t_remaining_min": (u_rem * TAU_SUN) / SECONDS_PER_MINUTE,
        "pct_fall_time_remaining": 100.0 * (u_rem / u0_total),
        "speed_w": speed_w,
        "speed_km_s": (speed_w * V_SUN) / METERS_PER_KILOMETER
        if math.isfinite(speed_w)
        else math.inf,
        "gamma": gamma_val,
        "g_m_s2": gamma_val * G_SURFACE if math.isfinite(gamma_val) else math.inf,
    }


def build_solar_model_export_table(dataset: SolarModelDataset) -> pd.DataFrame:
    """Export the full 1,268-zone BS2005-OP dataset enriched with SI units and gravity."""
    df = dataset.table.copy()
    out = pd.DataFrame(
        {
            "zone_index": np.arange(1, len(df) + 1, dtype=int),
            "x_radius": df["x_radius"],
            "r_m_iau": df["x_radius"] * R_SUN,
            "r_km_iau": (df["x_radius"] * R_SUN) / METERS_PER_KILOMETER,
            "m_fraction": df["m_fraction"],
            "density_g_cm3": df["density_cgs"],
            "density_kg_m3": df["density_si"],
            "gamma": df["gamma"],
            "g_m_s2_iau": df["gamma"] * G_SURFACE,
            "temperature_k": df["temperature_k"],
            "pressure_dyn_cm2": df["pressure_cgs"],
            "luminosity_fraction": df["luminosity_fraction"],
        }
    )
    return out


def build_radial_profiles_table(
    dataset: SolarModelDataset,
    solar_profile: SolarGravityProfile,
    n_grid: int = 1_001,
) -> pd.DataFrame:
    """Build acceleration, speed, and enclosed mass vs radial coordinate x in [0, 1]."""
    # Combine uniform grid with solar maximum-acceleration radius and near-origin log points
    x_log = np.geomspace(1.0e-4, 0.05, 80)
    x_lin = np.linspace(0.0, 1.0, n_grid)
    x_max = solar_profile.find_maximum_acceleration()["x_max"]
    x_grid = np.unique(np.concatenate(([0.0], x_log, x_lin, [x_max, 1.0])))

    x_ext = np.concatenate(([0.0], dataset.x, [1.0]))
    m_ext = np.concatenate(([0.0], dataset.m, [1.0]))
    m_solar_interp = PchipInterpolator(x_ext, m_ext, extrapolate=False)
    pot_eval = PotentialEvaluator(solar_profile)

    g_const = np.asarray(ConstantGravityModel.gamma(x_grid), dtype=float)
    w_const = np.asarray(ConstantGravityModel.speed_w_of_x(x_grid), dtype=float)

    g_point = np.asarray(PointMassModel.gamma(x_grid), dtype=float)
    w_point = np.asarray(PointMassModel.speed_w_of_x(x_grid), dtype=float)

    g_hom = np.asarray(HomogeneousSphereModel.gamma(x_grid), dtype=float)
    w_hom = np.asarray(HomogeneousSphereModel.speed_w_of_x(x_grid), dtype=float)
    m_hom = np.asarray(HomogeneousSphereModel.enclosed_mass(x_grid), dtype=float)

    g_solar = np.asarray(solar_profile(x_grid), dtype=float)
    w_solar = np.asarray(pot_eval.speed_w_of_x(x_grid), dtype=float)
    m_solar = np.asarray(m_solar_interp(x_grid), dtype=float)

    frames = []
    for key, label, m_arr, g_arr, w_arr in (
        ("constant", "Constant gravity", np.full_like(x_grid, np.nan), g_const, w_const),
        ("point_mass", "Point mass", np.ones_like(x_grid), g_point, w_point),
        ("homogeneous", "Homogeneous sphere", m_hom, g_hom, w_hom),
        ("solar_bs2005", "BS2005-OP", m_solar, g_solar, w_solar),
    ):
        frames.append(
            pd.DataFrame(
                {
                    "model_key": key,
                    "model_label": label,
                    "x_radius": x_grid,
                    "r_m": x_grid * R_SUN,
                    "r_km": (x_grid * R_SUN) / METERS_PER_KILOMETER,
                    "m_enclosed_fraction": m_arr,
                    "gamma": g_arr,
                    "g_m_s2": g_arr * G_SURFACE,
                    "speed_w": w_arr,
                    "speed_m_s": w_arr * V_SUN,
                    "speed_km_s": (w_arr * V_SUN) / METERS_PER_KILOMETER,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def build_trajectories_table(
    solar_profile: SolarGravityProfile,
    solar_ode: OdeFallResult,
    n_samples_per_model: int = 1_000,
) -> pd.DataFrame:
    """Build time-domain trajectories for all four models strictly up to each model's u_0."""
    frames: list[pd.DataFrame] = []

    # 1. Constant gravity on [0, sqrt(2)]
    u_const = np.linspace(0.0, ConstantGravityModel.u0, n_samples_per_model)
    x_const = np.asarray(ConstantGravityModel.x_of_u(u_const), dtype=float)
    x_const[-1] = 0.0
    w_const = np.asarray(ConstantGravityModel.w_of_u(u_const), dtype=float)
    g_const = np.asarray(ConstantGravityModel.gamma(x_const), dtype=float)
    frames.append(
        _trajectory_dict_to_df(
            "constant",
            "Constant gravity",
            convert_dimensionless_trajectory_to_si(u_const, x_const, w_const, g_const),
        )
    )

    # 2. Point mass via exact cycloidal parameter theta in [0, pi/2]
    theta_grid = np.linspace(0.0, 0.5 * math.pi, n_samples_per_model)
    u_pm, x_pm, w_pm, g_pm = PointMassModel.parametric_trajectory(theta_grid)
    frames.append(
        _trajectory_dict_to_df(
            "point_mass",
            "Point mass",
            convert_dimensionless_trajectory_to_si(u_pm, x_pm, w_pm, g_pm),
        )
    )

    # 3. Homogeneous sphere on [0, pi/2]
    u_hom = np.linspace(0.0, HomogeneousSphereModel.u0, n_samples_per_model)
    x_hom = np.asarray(HomogeneousSphereModel.x_of_u(u_hom), dtype=float)
    x_hom[-1] = 0.0
    w_hom = np.asarray(HomogeneousSphereModel.w_of_u(u_hom), dtype=float)
    g_hom = np.asarray(HomogeneousSphereModel.gamma(x_hom), dtype=float)
    frames.append(
        _trajectory_dict_to_df(
            "homogeneous",
            "Homogeneous sphere",
            convert_dimensionless_trajectory_to_si(u_hom, x_hom, w_hom, g_hom),
        )
    )

    # 4. Realistic solar model (BS2005-OP) on [0, u0]
    solar_sampled = sample_ode_trajectory(
        solar_ode, solar_profile, n_points=n_samples_per_model
    )
    frames.append(
        _trajectory_dict_to_df("solar_bs2005", "BS2005-OP", solar_sampled)
    )

    return pd.concat(frames, ignore_index=True)


def _trajectory_dict_to_df(
    model_key: str,
    model_label: str,
    traj: dict[str, np.ndarray],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_key": model_key,
            "model_label": model_label,
            "u": traj["u"],
            "t_s": traj["t_s"],
            "t_min": traj["t_min"],
            "x": traj["x"],
            "r_m": traj["r_m"],
            "r_km": traj["r_m"] / METERS_PER_KILOMETER,
            "w": traj["w"],
            "vr_m_s": traj["vr_m_s"],
            "speed_m_s": traj["speed_m_s"],
            "speed_km_s": traj["speed_km_s"],
            "gamma": traj["gamma"],
            "g_m_s2": traj["g_m_s2"],
        }
    )
