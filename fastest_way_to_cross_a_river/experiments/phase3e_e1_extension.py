"""Targeted Phase 3E extension: Dynamic boat model on PY13 with E1_linear_bank_zero (PCHIP).

Recomputes the six dynamic trajectory optimizations (cruising_start, cold_start)
and six open-loop simulations for PY13 (S3, S1, S2Bis) using the exact same
E1_linear_bank_zero empirical velocity profiles as Figures P3 and P4, plus
multi-mesh convergence checks (60, 100, 140, 180 collocation intervals) and
independent continuous ODE reintegration validation.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.spatial.distance import directed_hausdorff

from river_crossing.adcp.data_models import save_parquet
from river_crossing.phase3.config import Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.solvers.dynamic_boat import (
    DynamicBoatParameters,
    StartCondition,
    simulate_open_loop_dynamic_execution,
    solve_dynamic_minimum_time,
)
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal


OUT_DIR = ROOT / "outputs" / "phase3" / "dynamics_e1"
RECON_ID = "E1_linear_bank_zero"
SECTION_ID = "PY13"
STAGES = ["S3", "S1", "S2Bis"]
MESH_LADDER = [60, 100, 140, 180]


def _build_traj_df(
    scenario_id: str,
    model_variant: str,
    L_ref: float,
    V_ref: float,
    t_s: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    th_rad: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
) -> pd.DataFrame:
    n = int(t_s.size)
    t0 = L_ref / V_ref
    vr_spd = np.hypot(vx - ux, vy - uy)
    return pd.DataFrame(
        {
            "scenario_id": [scenario_id] * n,
            "model_variant": [model_variant] * n,
            "sample_id": np.arange(n, dtype=np.int64),
            "time_s": t_s,
            "tau": t_s / t0,
            "x_m": x_m,
            "y_m": y_m,
            "X": x_m / L_ref,
            "Y": y_m / L_ref,
            "heading_rad": th_rad,
            "heading_deg": np.degrees(th_rad),
            "current_x_m_s": ux,
            "current_y_m_s": uy,
            "ground_velocity_x_m_s": vx,
            "ground_velocity_y_m_s": vy,
            "ground_speed_m_s": np.hypot(vx, vy),
            "water_relative_speed_m_s": vr_spd,
        }
    )


def main() -> None:
    config = Phase3Config.from_toml(ROOT / "config" / "phase3.toml", mode="standard")
    repo = Phase2BRepository(config)

    dcfg = config.dynamics
    V_ref = float(dcfg["terminal_speed_m_s"])
    m_ref = float(dcfg["effective_mass_kg"])
    kd_ref = float(dcfg["drag_coeff_kg_m"])
    boat = DynamicBoatParameters(m_ref, kd_ref, V_ref)

    assert math.isclose(m_ref, 100.0), f"Unexpected m_eff={m_ref}"
    assert math.isclose(kd_ref, 10.0), f"Unexpected k_d={kd_ref}"
    assert math.isclose(V_ref, 1.5), f"Unexpected V={V_ref}"
    assert math.isclose(boat.propulsion_force_n, 22.5), f"Unexpected F_p={boat.propulsion_force_n}"
    assert math.isclose(boat.response_time_s, 20.0 / 3.0), f"Unexpected t_c={boat.response_time_s}"

    print(
        f"[CONFIG] m_eff={m_ref} kg, k_d={kd_ref} kg/m, F_p={boat.propulsion_force_n} N, "
        f"V={V_ref} m/s, t_c={boat.response_time_s:.4f} s, recon={RECON_ID}"
    )

    # Expected Figure P4.2 kinematic reference benchmarks for PY13 E1
    expected_kin = {
        "S3": (70.3703, 0.706155, 53.1049, 0.0),
        "S1": (75.1717, 1.107041, 70.3529, 3.3006),
        "S2Bis": (72.3726, 1.752816, 92.4081, 36.1848),
    }

    open_rows: list[dict[str, Any]] = []
    reopt_rows: list[dict[str, Any]] = []
    mesh_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    for stg in STAGES:
        sc = repo.get_scenario(SECTION_ID, stg, RECON_ID)
        L = float(sc.wetted_width_m)
        y_grid = np.linspace(0.0, L, 4001)
        U = float(np.trapezoid(sc.flow.velocity(y_grid), y_grid) / L)
        beta = U / V_ref
        t0 = L / V_ref
        scen_id = f"{SECTION_ID}_{stg}_E1"

        kin = solve_optimal_longitudinal(sc.flow, L, V_ref, n_samples=601, include_junction_samples=True)
        t_kin = float(kin.crossing_time)
        t_bank = float(kin.metadata.get("upstream_bank_tau", 0.0)) * t0

        exp_L, exp_U, exp_tkin, exp_tbank = expected_kin[stg]
        assert abs(L - exp_L) < 1e-3, f"{stg}: L={L} vs {exp_L}"
        assert abs(U - exp_U) < 1e-5, f"{stg}: U={U} vs {exp_U}"
        assert abs(t_kin - exp_tkin) < 1e-3, f"{stg}: T_kin={t_kin} vs {exp_tkin}"
        assert abs(t_bank - exp_tbank) < 1e-3, f"{stg}: T_bank={t_bank} vs {exp_tbank}"

        print(
            f"\n=== {scen_id} === L={L:.4f} m, U={U:.6f} m/s, beta={beta:.6f}, "
            f"T0={t0:.4f} s, T_kin={t_kin:.4f} s, T_bank={t_bank:.4f} s"
        )

        traj_frames.append(
            _build_traj_df(
                scen_id,
                "kinematic_optimal",
                L,
                V_ref,
                kin.time,
                kin.x,
                kin.y,
                kin.ground_velocity[:, 0],
                kin.ground_velocity[:, 1],
                kin.heading,
                kin.current_velocity[:, 0],
                kin.current_velocity[:, 1],
            )
        )

        # Open-loop simulations (cruising_start & cold_start)
        for sc_mode in ("cruising_start", "cold_start"):
            sm: StartCondition = sc_mode  # type: ignore[assignment]
            ol = simulate_open_loop_dynamic_execution(
                kin, sc.flow, boat, river_width_m=L, start_condition=sm, n_samples=501
            )
            vr_ol = np.hypot(
                ol["vx_m_s"] - ol["current_x_m_s"],
                ol["vy_m_s"] - ol["current_y_m_s"],
            )
            max_vr_ol = float(np.max(vr_ol)) if ol.get("success", False) else math.nan

            open_rows.append(
                {
                    "scenario_id": scen_id,
                    "stage_label": stg,
                    "reconstruction_id": RECON_ID,
                    "start_condition": sc_mode,
                    "river_width_m": L,
                    "mean_current_m_s": U,
                    "beta": beta,
                    "stokes_number": boat.stokes_number(L),
                    "planned_kinematic_time_s": t_kin,
                    "navigation_outcome": str(ol.get("navigation_outcome", "failed")),
                    "reached_opposite_bank": bool(ol.get("reached_opposite_bank", False)),
                    "bank_contact_detected": bool(ol.get("bank_contact_detected", False)),
                    "domain_exit_detected": bool(ol.get("domain_exit_detected", False)),
                    "first_domain_exit_time_s": float(ol.get("first_domain_exit_time_s", math.nan)),
                    "raw_min_y_m": float(ol.get("raw_min_y_m", math.nan)),
                    "raw_max_y_m": float(ol.get("raw_max_y_m", math.nan)),
                    "domain_violation_m": float(ol.get("domain_violation_m", math.nan)),
                    "bank_arrival_time_s": float(ol.get("bank_arrival_time_s", math.nan)),
                    "pos_error_at_T_kin_m": float(ol.get("pos_error_at_T_kin_m", math.nan)),
                    "dx_at_T_kin_m": float(ol.get("dx_at_T_kin_m", math.nan)),
                    "dy_at_T_kin_m": float(ol.get("dy_at_T_kin_m", math.nan)),
                    "longitudinal_bank_miss_m": float(ol.get("longitudinal_bank_miss_m", math.nan)),
                    "max_relative_speed_m_s": max_vr_ol,
                    "max_relative_speed_dev_m_s": float(ol.get("max_relative_speed_dev_m_s", math.nan)),
                }
            )
            print(
                f"  [OPEN-LOOP {sc_mode:14s}] outcome={ol.get('navigation_outcome')}, "
                f"d_B={ol.get('pos_error_at_T_kin_m', math.nan):.3f} m "
                f"(dx={ol.get('dx_at_T_kin_m', math.nan):+.3f}, dy={ol.get('dy_at_T_kin_m', math.nan):+.3f}), "
                f"bank_t={ol.get('bank_arrival_time_s', math.nan):.3f} s, "
                f"bank_miss={ol.get('longitudinal_bank_miss_m', math.nan):+.3f} m, "
                f"max_vr={max_vr_ol:.4f} m/s, dom_viol={ol.get('domain_violation_m', math.nan):.4f} m"
            )
            if ol.get("success", False):
                traj_frames.append(
                    _build_traj_df(
                        scen_id,
                        f"open_loop_{sc_mode}",
                        L,
                        V_ref,
                        ol["time_s"],
                        ol["x_m"],
                        ol["y_m"],
                        ol["vx_m_s"],
                        ol["vy_m_s"],
                        ol["heading_rad"],
                        ol["current_x_m_s"],
                        ol["current_y_m_s"],
                    )
                )

        # Dynamic minimum-time optimizations + multi-mesh convergence
        for sc_mode in ("cruising_start", "cold_start"):
            sm = sc_mode  # type: ignore[assignment]
            prev_t = math.nan
            best_dyn: dict[str, Any] | None = None

            for nm in MESH_LADDER:
                dyn = solve_dynamic_minimum_time(
                    sc.flow,
                    L,
                    boat,
                    start_condition=sm,
                    kinematic_seed=kin,
                    n_intervals=nm,
                    n_samples=501,
                )
                t_d = float(dyn["crossing_time_s"]) if dyn.get("success", False) else math.nan
                chg_pct = (
                    100.0 * abs(t_d - prev_t) / prev_t
                    if (math.isfinite(t_d) and math.isfinite(prev_t) and prev_t > 0.0)
                    else math.nan
                )
                if math.isfinite(t_d):
                    prev_t = t_d

                mesh_rows.append(
                    {
                        "scenario_id": scen_id,
                        "stage_label": stg,
                        "reconstruction_id": RECON_ID,
                        "start_condition": sc_mode,
                        "n_intervals": nm,
                        "optimizer_success": bool(dyn.get("optimizer_success", False)),
                        "continuous_trajectory_feasible": bool(dyn.get("continuous_trajectory_feasible", False)),
                        "solution_classification": str(dyn.get("solution_classification", "")),
                        "dynamic_time_s": t_d,
                        "mesh_change_pct": chg_pct,
                        "continuous_ode_endpoint_error_m": float(dyn.get("continuous_ode_endpoint_error_m", math.nan)),
                        "continuous_domain_violation_m": float(dyn.get("continuous_domain_violation_m", math.nan)),
                        "max_relative_speed_m_s": float(dyn.get("max_relative_speed_m_s", math.nan)),
                        "max_collocation_defect_dimless": float(dyn.get("max_collocation_defect_dimless", math.nan)),
                    }
                )
                print(
                    f"  [MESH {sc_mode:14s} N={nm:3d}] T_dyn={t_d:.4f} s (dT={t_d - t_kin:+.4f} s, "
                    f"eps={100.0*(t_d-t_kin)/t_kin:+.3f}%), chg={chg_pct:.4f}%, "
                    f"ode_err={dyn.get('continuous_ode_endpoint_error_m', math.nan):.4e} m, "
                    f"dom_viol={dyn.get('continuous_domain_violation_m', math.nan):.4e} m, "
                    f"opt_ok={dyn.get('optimizer_success')}, cls={dyn.get('solution_classification')}"
                )
                if nm == MESH_LADDER[-1] and dyn.get("success", False):
                    best_dyn = dyn

            assert best_dyn is not None, f"Optimization failed for {scen_id} {sc_mode}"
            t_dyn = float(best_dyn["crossing_time_s"])
            dt_s = t_dyn - t_kin
            eps_T = 100.0 * dt_s / t_kin
            kin_up = max(0.0, -float(np.min(kin.x - kin.x[0])))
            dyn_up = float(best_dyn["max_upstream_excursion_m"])
            pts_d = np.column_stack([best_dyn["x_m"], best_dyn["y_m"]])
            pts_k = np.column_stack([kin.x, kin.y])
            haus = max(float(directed_hausdorff(pts_d, pts_k)[0]), float(directed_hausdorff(pts_k, pts_d)[0]))

            reopt_rows.append(
                {
                    "scenario_id": scen_id,
                    "stage_label": stg,
                    "reconstruction_id": RECON_ID,
                    "start_condition": sc_mode,
                    "river_width_m": L,
                    "mean_current_m_s": U,
                    "beta": beta,
                    "stokes_number": boat.stokes_number(L),
                    "n_collocation_intervals": int(best_dyn["n_collocation_intervals"]),
                    "selected_seed": str(best_dyn.get("selected_seed", "")),
                    "num_distinct_feasible_branches": int(best_dyn.get("num_distinct_feasible_branches", 1)),
                    "kinematic_time_s": t_kin,
                    "upstream_bank_time_s": t_bank,
                    "dynamic_time_s": t_dyn,
                    "delta_time_s": dt_s,
                    "rel_crossing_time_diff_eps_T_pct": eps_T,
                    "optimizer_success": bool(best_dyn.get("optimizer_success", False)),
                    "continuous_trajectory_feasible": bool(best_dyn.get("continuous_trajectory_feasible", False)),
                    "solution_classification": str(best_dyn.get("solution_classification", "")),
                    "continuous_ode_endpoint_error_m": float(best_dyn.get("continuous_ode_endpoint_error_m", math.nan)),
                    "continuous_min_y_m": float(best_dyn.get("continuous_min_y_m", math.nan)),
                    "continuous_max_y_m": float(best_dyn.get("continuous_max_y_m", math.nan)),
                    "continuous_domain_violation_m": float(best_dyn.get("continuous_domain_violation_m", math.nan)),
                    "hausdorff_trajectory_sep_m": haus,
                    "kinematic_upstream_excursion_m": kin_up,
                    "dynamic_upstream_excursion_m": dyn_up,
                    "delta_upstream_excursion_m": dyn_up - kin_up,
                    "max_relative_speed_m_s": float(best_dyn["max_relative_speed_m_s"]),
                    "max_relative_speed_dev_m_s": float(best_dyn["max_relative_speed_dev_m_s"]),
                    "max_collocation_defect_dimless": float(best_dyn["max_collocation_defect_dimless"]),
                }
            )
            traj_frames.append(
                _build_traj_df(
                    scen_id,
                    f"reoptimized_{sc_mode}",
                    L,
                    V_ref,
                    best_dyn["time_s"],
                    best_dyn["x_m"],
                    best_dyn["y_m"],
                    best_dyn["vx_m_s"],
                    best_dyn["vy_m_s"],
                    best_dyn["heading_rad"],
                    best_dyn["current_x_m_s"],
                    best_dyn["current_y_m_s"],
                )
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(open_rows).to_csv(OUT_DIR / "e1_open_loop_dynamic_execution.csv", index=False)
    pd.DataFrame(reopt_rows).to_csv(OUT_DIR / "e1_dynamic_reoptimized_comparison.csv", index=False)
    pd.DataFrame(mesh_rows).to_csv(OUT_DIR / "e1_dynamic_mesh_convergence.csv", index=False)
    pd.concat(traj_frames, ignore_index=True).to_csv(OUT_DIR / "e1_dynamic_trajectories.csv", index=False)

    print(f"\n[DONE] Saved all validated E1 Phase 3E outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
