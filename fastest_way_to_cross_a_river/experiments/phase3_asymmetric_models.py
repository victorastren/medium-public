"""Task P3-1: Asymmetric Beta analytical profile verification, regularization, and sample trajectories."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.integrate import quad

from river_crossing.adcp.data_models import save_parquet
from river_crossing.diagnostics.kinematics import evaluate_trajectory_kinematics
from river_crossing.flows.asymmetric import AsymmetricBetaLongitudinalFlow
from river_crossing.flows.longitudinal import (
    GeneralizedLongitudinalFlow,
    ParabolicLongitudinalFlow,
    UniformLongitudinalFlow,
)
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.critical_thresholds import get_representative_beta_profiles
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.phase3.schemas import build_trajectory_dataframe
from river_crossing.solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)


def run_p3_1(config: Phase3Config, repo: Phase2BRepository | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate `asymmetric_profile_properties.csv` and `asymmetric_sample_trajectories.parquet`."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "analytical"
    out_dir.mkdir(parents=True, exist_ok=True)

    L = float(config.reference["synthetic_river_width_m"])
    V = float(config.reference["boat_speed_m_s"])
    U_ref = 1.0
    reg_list = [float(e) for e in config.analytical["regularization_eps"]]

    rep_profiles = [
        {"profile_id": "uniform_m1", "label": "Uniform (a=0, b=0)", "a": 0.0, "b": 0.0},
        *get_representative_beta_profiles(repo),
    ]

    prop_rows: list[dict[str, object]] = []
    for pinfo in rep_profiles:
        pid = str(pinfo["profile_id"])
        a_val = float(pinfo["a"])
        b_val = float(pinfo["b"])

        for eps in reg_list:
            if a_val == 0.0 and b_val == 0.0 and eps > 0.0:
                continue
            prof = AsymmetricBetaLongitudinalFlow(L, U_ref, a_val, b_val, reg_eps=eps)
            prof_refl = AsymmetricBetaLongitudinalFlow(L, U_ref, b_val, a_val, reg_eps=eps)

            # Numerical verification of mean, centroid, reflection, and equivalence
            def _num_u(alpha: float) -> float:
                sh = math.sin(0.5 * alpha)
                ch = math.cos(0.5 * alpha)
                return float(prof.velocity_barycentric(L * sh * sh, L * ch * ch)) * L * sh * ch

            int_u, _ = quad(_num_u, 0.0, math.pi, epsabs=1e-13, epsrel=1e-13, limit=250)
            num_mean = float(int_u / L)
            norm_rel_err = abs(num_mean - U_ref) / U_ref

            y_test = np.linspace(0.0, L, 201, dtype=np.float64)
            u_ab = np.asarray(prof.velocity(y_test), dtype=np.float64)
            u_ba_flip = np.asarray(prof_refl.velocity(L - y_test), dtype=np.float64)
            refl_err = float(np.max(np.abs(u_ab - u_ba_flip)))

            equiv_err = math.nan
            if eps == 0.0 and a_val == 0.0 and b_val == 0.0:
                u_m1 = np.asarray(UniformLongitudinalFlow(L, U_ref).velocity(y_test), dtype=np.float64)
                equiv_err = float(np.max(np.abs(u_ab - u_m1)))
            elif eps == 0.0 and abs(a_val - 1.0) <= 1e-15 and abs(b_val - 1.0) <= 1e-15:
                u_m2 = np.asarray(ParabolicLongitudinalFlow(L, U_ref).velocity(y_test), dtype=np.float64)
                equiv_err = float(np.max(np.abs(u_ab - u_m2)))
            elif eps == 0.0 and abs(a_val - b_val) <= 1e-15 and a_val > 0.0:
                u_m3 = np.asarray(
                    GeneralizedLongitudinalFlow(L, U_ref, exponent=a_val, reg_eps=0.0).velocity(y_test),
                    dtype=np.float64,
                )
                equiv_err = float(np.max(np.abs(u_ab - u_m3)))

            du_0 = float(prof.derivative(0.0))
            du_L = float(prof.derivative(L))

            prop_rows.append(
                {
                    "profile_id": pid,
                    "profile_label": str(pinfo["label"]),
                    "river_width_m": L,
                    "mean_speed_m_s": U_ref,
                    "exponent_a": a_val,
                    "exponent_b": b_val,
                    "reg_eps": eps,
                    "shape_scale_s": prof.shape_scale_s,
                    "asymmetry_eta": prof.asymmetry_eta,
                    "normalization_constant_m_s": prof.normalization_constant,
                    "peak_location_Y_max": prof.peak_location,
                    "velocity_centroid_Y_c": prof.velocity_centroid,
                    "peak_to_mean_Ku": prof.peak_to_mean_ratio,
                    "max_velocity_m_s": prof.max_velocity(),
                    "min_velocity_m_s": prof.min_velocity(),
                    "coefficient_of_variation_CVu": prof.coefficient_of_variation,
                    "right_bank_velocity_m_s": float(prof.velocity(0.0)),
                    "left_bank_velocity_m_s": float(prof.velocity(L)),
                    "right_bank_derivative_s_inv": du_0,
                    "left_bank_derivative_s_inv": du_L,
                    "bank_derivatives_finite": bool(math.isfinite(du_0) and math.isfinite(du_L)),
                    "numerical_mean_rel_error": norm_rel_err,
                    "reflection_symmetry_max_err_m_s": refl_err,
                    "nested_model_equivalence_max_err_m_s": equiv_err,
                    "critical_peak_classification": prof.critical_peak_classification().value,
                }
            )

    props_df = pd.DataFrame(prop_rows)
    props_df.to_csv(out_dir / "asymmetric_profile_properties.csv", index=False)

    # Sample trajectories for representative profiles across regular and boundary-assisted regimes
    py13_a, py13_b = repo.get_shared_shape_parameters("PY13")
    sample_cases = [
        ("parabolic", 1.0, 1.0, 0.50),
        ("parabolic", 1.0, 1.0, 0.72),
        ("parabolic", 1.0, 1.0, 0.95),
        ("symmetric_p04", 0.4, 0.4, 0.50),
        ("symmetric_p04", 0.4, 0.4, 0.72),
        ("symmetric_p04", 0.4, 0.4, 0.95),
        ("py13_common", py13_a, py13_b, 0.50),
        ("py13_common", py13_a, py13_b, 0.72),
        ("py13_common", py13_a, py13_b, 0.95),
        ("py13_common", py13_a, py13_b, 1.15),
        ("py13_reflected", py13_b, py13_a, 0.95),
    ]

    traj_frames: list[pd.DataFrame] = []
    for pid, a_v, b_v, beta_v in sample_cases:
        prof = AsymmetricBetaLongitudinalFlow(L, beta_v * V, a_v, b_v, reg_eps=0.0)
        for strat_name, res in (
            ("N2_straight", solve_straight_trajectory(prof, L, V, n_samples=501)),
            ("N3_constant_heading", solve_constant_heading_longitudinal(prof, L, V, n_samples=501)),
            (
                "N4_optimal",
                solve_optimal_longitudinal(prof, L, V, n_samples=501, include_junction_samples=True),
            ),
        ):
            if not res.success:
                continue
            krep = evaluate_trajectory_kinematics(res, prof, boat_speed=V, river_width=L)
            scen_id = f"analytical_{pid}_beta{beta_v:.2f}_{strat_name}"
            traj_frames.append(
                build_trajectory_dataframe(
                    scen_id,
                    res,
                    navigable_width_m=L,
                    boat_speed_m_s=V,
                    physical_width_m=L,
                    steering_rate_rad_s=krep.steering_rate_rad_s,
                    relative_turning_radius_m=krep.relative_turning_radius_m,
                    ground_acceleration_m_s2=krep.ground_acceleration_m_s2,
                    ground_curvature_m_inv=krep.ground_curvature_m_inv,
                    segment_types=krep.segment_types,
                )
            )

    traj_df = pd.concat(traj_frames, ignore_index=True)
    save_parquet(traj_df, out_dir / "asymmetric_sample_trajectories.parquet")

    write_phase3_execution_metadata(config, executed_tasks=["P3-1_asymmetric_models"])
    return props_df, traj_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-1 asymmetric Beta model verification.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    props_df, traj_df = run_p3_1(cfg)
    print(f"[P3-1] Wrote {len(props_df)} profile property rows and {len(traj_df)} trajectory samples.")


if __name__ == "__main__":
    main()

