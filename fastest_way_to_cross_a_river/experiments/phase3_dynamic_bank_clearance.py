#!/usr/bin/env python3
"""Standalone Phase 3E/3F extension: combined influence of bank clearance and boat inertia.

Reproduces the bank-clearance sweep (d in [0, 8] m) at Rhône at Pyrimont
(PY13, S2Bis, Q = 432.8 m^3/s, E3_smooth_hermite) for:
  1. Kinematic minimum-time model (solve_optimal_longitudinal)
  2. Dynamic point-mass model, cold start (solve_dynamic_minimum_time)
  3. Dynamic point-mass model, cruising start (solve_dynamic_minimum_time)

Also saves the exact kinematic travel-time decomposition (upstream compensation
vs. curved crossing) for all nine bank clearances using solver metadata.

Outputs under outputs/phase3/dynamic_bank_clearance/:
  - bank_clearance_dynamic_comparison.csv
  - bank_clearance_dynamic_trajectories.parquet
  - kinematic_travel_time_decomposition.csv
  - validation_summary.json
"""

from __future__ import annotations

import json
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

from river_crossing.adcp.data_models import save_parquet
from river_crossing.flows.empirical import RestrictedLongitudinalFlow
from river_crossing.phase3.config import Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.solvers.dynamic_boat import (
    DynamicBoatParameters,
    StartCondition,
    solve_dynamic_minimum_time,
)
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal

SECTION_ID = "PY13"
STAGE_ID = "S2Bis"
RECON_ID = "E3_smooth_hermite"
EXPECTED_WIDTH_M = 72.37264250230656

BANK_CLEARANCES_M = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
START_CONDITIONS: tuple[StartCondition, ...] = ("cold_start", "cruising_start")

OUT_DIR = ROOT / "outputs" / "phase3" / "dynamic_bank_clearance"
COMPARISON_CSV = OUT_DIR / "bank_clearance_dynamic_comparison.csv"
TRAJ_PARQUET = OUT_DIR / "bank_clearance_dynamic_trajectories.parquet"
DECOMP_CSV = OUT_DIR / "kinematic_travel_time_decomposition.csv"
SUMMARY_JSON = OUT_DIR / "validation_summary.json"

# Reference regression benchmarks from the validated specification (tolerances generous for SciPy versions)
EXPECTED_TIMES_S: dict[float, tuple[float, float, float]] = {
    0.00: (92.661, 96.655, 92.027),
    0.25: (96.953, 101.147, 95.960),
    0.50: (101.573, 106.095, 100.296),
    1.00: (111.886, 117.245, 110.012),
    2.00: (133.573, 140.867, 130.433),
    3.00: (147.945, 156.719, 143.871),
    4.00: (168.948, 180.141, 163.724),
    6.00: (210.907, 227.341, 203.065),
    8.00: (260.604, 285.004, 250.553),
}


def run_experiment() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    config = Phase3Config.from_toml(None, mode="standard")
    repo = Phase2BRepository(config)
    scenario = repo.get_scenario(SECTION_ID, STAGE_ID, RECON_ID)

    L = float(scenario.wetted_width_m)
    flow = scenario.flow
    boat = DynamicBoatParameters(
        effective_mass_kg=100.0,
        drag_coeff_kg_m=10.0,
        terminal_speed_m_s=1.5,
    )
    assert abs(L - EXPECTED_WIDTH_M) < 1e-6, f"Unexpected wetted width L={L}"

    V = boat.terminal_speed_m_s
    comp_rows: list[dict[str, Any]] = []
    decomp_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    for d in BANK_CLEARANCES_M:
        restricted_flow = (
            flow
            if d == 0.0
            else RestrictedLongitudinalFlow(flow, y_min=d, y_max=L - d)
        )
        L_d = L - 2.0 * d

        y_probe = np.linspace(0.0, L_d, 401, dtype=np.float64)
        u_probe = np.asarray(restricted_flow.velocity(y_probe), dtype=np.float64)
        min_u = float(np.min(u_probe))
        mean_u = float(np.trapezoid(u_probe, y_probe) / L_d)

        # Kinematic reference solution
        kinematic = solve_optimal_longitudinal(
            restricted_flow,
            L_d,
            V,
            n_samples=601,
            include_junction_samples=True,
        )
        assert kinematic.success, f"Kinematic solver failed at d={d}"
        assert kinematic.status.value == "optimal_boundary_assisted", (
            f"Unexpected status at d={d}: {kinematic.status.value}"
        )
        assert kinematic.metadata["junction_bank"] == "start_bank_y0", (
            f"Unexpected junction bank at d={d}: {kinematic.metadata['junction_bank']}"
        )

        T_kin = float(kinematic.crossing_time)
        u_bank = float(restricted_flow.velocity(0.0))
        V_up = V - u_bank
        D_up = float(kinematic.metadata["upstream_bank_distance_m"])
        T_up = float(kinematic.metadata["upstream_bank_time_s"])
        T_cross = T_kin - T_up

        decomp_rows.append(
            {
                "clearance_m": d,
                "navigable_width_m": L_d,
                "local_current_speed_m_s": u_bank,
                "upstream_ground_speed_m_s": V_up,
                "upstream_distance_m": D_up,
                "upstream_travel_time_s": T_up,
                "curved_crossing_time_s": T_cross,
                "total_travel_time_s": T_kin,
                "upstream_time_fraction_pct": 100.0 * T_up / T_kin,
            }
        )

        # Store kinematic trajectory in original physical coordinates
        n_k = int(kinematic.time.size)
        yk_phys = np.asarray(kinematic.y, dtype=np.float64) + d
        xk_phys = np.asarray(kinematic.x, dtype=np.float64)
        th_k = np.asarray(kinematic.heading, dtype=np.float64)
        ux_k = np.asarray(flow.velocity(yk_phys), dtype=np.float64)
        uy_k = np.zeros(n_k, dtype=np.float64)
        vx_k = ux_k + V * np.cos(th_k)
        vy_k = V * np.sin(th_k)
        traj_frames.append(
            pd.DataFrame(
                {
                    "clearance_m": np.full(n_k, d, dtype=np.float64),
                    "model_variant": ["kinematic"] * n_k,
                    "sample_id": np.arange(n_k, dtype=np.int64),
                    "time_s": np.asarray(kinematic.time, dtype=np.float64),
                    "x_m": xk_phys,
                    "y_m": yk_phys,
                    "vx_m_s": vx_k,
                    "vy_m_s": vy_k,
                    "heading_rad": th_k,
                    "current_x_m_s": ux_k,
                    "current_y_m_s": uy_k,
                    "relative_speed_m_s": np.hypot(vx_k - ux_k, vy_k - uy_k),
                }
            )
        )

        print(f"[d={d:4.2f} m] L_d={L_d:.2f} m | kinematic={T_kin:.3f} s (T_up={T_up:.3f} s)", flush=True)

        # Reoptimize both dynamic initial conditions independently
        for sc in START_CONDITIONS:
            dynamic = solve_dynamic_minimum_time(
                restricted_flow,
                L_d,
                boat,
                start_condition=sc,
                kinematic_seed=kinematic,
                n_intervals=140,
                maxiter=500,
                ftol=1e-9,
                n_samples=501,
            )
            assert dynamic["success"], f"Dynamic solver failed for d={d}, {sc}"
            assert dynamic["optimizer_success"], f"Optimizer did not flag success for d={d}, {sc}"
            assert dynamic["continuous_trajectory_feasible"], (
                f"Continuous ODE check failed for d={d}, {sc}: "
                f"end_err={dynamic['continuous_ode_endpoint_error_m']:.4f}, "
                f"dom_viol={dynamic['continuous_domain_violation_m']:.4f}"
            )

            T_dyn = float(dynamic["crossing_time_s"])
            dT = T_dyn - T_kin
            dT_pct = 100.0 * dT / T_kin

            comp_rows.append(
                {
                    "clearance_m": d,
                    "navigable_width_m": L_d,
                    "min_accessible_current_m_s": min_u,
                    "mean_current_m_s": mean_u,
                    "start_condition": sc,
                    "kinematic_time_s": T_kin,
                    "dynamic_time_s": T_dyn,
                    "delta_time_s": dT,
                    "relative_delta_pct": dT_pct,
                    "n_intervals": int(dynamic["n_collocation_intervals"]),
                    "optimizer_success": bool(dynamic["optimizer_success"]),
                    "continuous_trajectory_feasible": bool(dynamic["continuous_trajectory_feasible"]),
                    "mesh_change_pct": float(dynamic["mesh_crossing_time_change_pct"]),
                    "continuous_ode_endpoint_error_m": float(dynamic["continuous_ode_endpoint_error_m"]),
                    "continuous_domain_violation_m": float(dynamic["continuous_domain_violation_m"]),
                    "max_collocation_defect_dimless": float(dynamic["max_collocation_defect_dimless"]),
                    "max_relative_speed_m_s": float(dynamic["max_relative_speed_m_s"]),
                    "max_upstream_excursion_m": float(dynamic["max_upstream_excursion_m"]),
                    "classification": str(dynamic["solution_classification"]),
                    "selected_seed": str(dynamic["selected_seed"]),
                    "num_distinct_feasible_branches": int(dynamic["num_distinct_feasible_branches"]),
                }
            )

            n_d = int(dynamic["time_s"].size)
            yd_phys = np.asarray(dynamic["y_m"], dtype=np.float64) + d
            traj_frames.append(
                pd.DataFrame(
                    {
                        "clearance_m": np.full(n_d, d, dtype=np.float64),
                        "model_variant": [sc] * n_d,
                        "sample_id": np.arange(n_d, dtype=np.int64),
                        "time_s": np.asarray(dynamic["time_s"], dtype=np.float64),
                        "x_m": np.asarray(dynamic["x_m"], dtype=np.float64),
                        "y_m": yd_phys,
                        "vx_m_s": np.asarray(dynamic["vx_m_s"], dtype=np.float64),
                        "vy_m_s": np.asarray(dynamic["vy_m_s"], dtype=np.float64),
                        "heading_rad": np.asarray(dynamic["heading_rad"], dtype=np.float64),
                        "current_x_m_s": np.asarray(dynamic["current_x_m_s"], dtype=np.float64),
                        "current_y_m_s": np.asarray(dynamic["current_y_m_s"], dtype=np.float64),
                        "relative_speed_m_s": np.asarray(dynamic["relative_speed_m_s"], dtype=np.float64),
                    }
                )
            )
            print(
                f"           {sc:14s}: {T_dyn:.3f} s ({dT_pct:+.2f}%) | "
                f"end_err={dynamic['continuous_ode_endpoint_error_m']:.4f} m | "
                f"dom_viol={dynamic['continuous_domain_violation_m']:.4f} m | "
                f"defect={dynamic['max_collocation_defect_dimless']:.2e}",
                flush=True,
            )

    df_comp = pd.DataFrame(comp_rows)
    df_decomp = pd.DataFrame(decomp_rows)
    df_traj = pd.concat(traj_frames, ignore_index=True)

    # Check against specification reference benchmarks
    max_bench_diff = 0.0
    for d, (exp_k, exp_c, exp_r) in EXPECTED_TIMES_S.items():
        tk = float(df_comp.loc[(df_comp["clearance_m"] == d) & (df_comp["start_condition"] == "cold_start"), "kinematic_time_s"].iloc[0])
        tc = float(df_comp.loc[(df_comp["clearance_m"] == d) & (df_comp["start_condition"] == "cold_start"), "dynamic_time_s"].iloc[0])
        tr = float(df_comp.loc[(df_comp["clearance_m"] == d) & (df_comp["start_condition"] == "cruising_start"), "dynamic_time_s"].iloc[0])
        max_bench_diff = max(max_bench_diff, abs(tk - exp_k), abs(tc - exp_c), abs(tr - exp_r))

    # Decomposition contribution from d = 0 m to d = 4 m
    d0 = df_decomp.loc[df_decomp["clearance_m"] == 0.0].iloc[0]
    d4 = df_decomp.loc[df_decomp["clearance_m"] == 4.0].iloc[0]
    dt_up_04 = float(d4["upstream_travel_time_s"] - d0["upstream_travel_time_s"])
    dt_tot_04 = float(d4["total_travel_time_s"] - d0["total_travel_time_s"])
    dt_cross_04 = float(d4["curved_crossing_time_s"] - d0["curved_crossing_time_s"])

    summary = {
        "section_id": SECTION_ID,
        "hydraulic_stage": STAGE_ID,
        "reconstruction_id": RECON_ID,
        "wetted_width_m": L,
        "boat_parameters": {
            "effective_mass_kg": boat.effective_mass_kg,
            "drag_coeff_kg_m": boat.drag_coeff_kg_m,
            "terminal_speed_m_s": boat.terminal_speed_m_s,
            "propulsion_force_n": boat.propulsion_force_n,
            "response_time_s": boat.response_time_s,
        },
        "n_dynamic_total": int(len(df_comp)),
        "n_optimizer_converged": int(df_comp["optimizer_success"].sum()),
        "n_continuously_feasible": int(df_comp["continuous_trajectory_feasible"].sum()),
        "max_endpoint_error_m": float(df_comp["continuous_ode_endpoint_error_m"].max()),
        "max_domain_violation_m": float(df_comp["continuous_domain_violation_m"].max()),
        "max_collocation_defect_dimless": float(df_comp["max_collocation_defect_dimless"].max()),
        "max_mesh_change_pct": float(df_comp["mesh_change_pct"].max()),
        "max_benchmark_abs_diff_s": float(max_bench_diff),
        "decomposition_0_to_4m": {
            "delta_total_s": dt_tot_04,
            "delta_upstream_s": dt_up_04,
            "delta_crossing_s": dt_cross_04,
            "upstream_contribution_pct": 100.0 * dt_up_04 / dt_tot_04,
            "crossing_contribution_pct": 100.0 * dt_cross_04 / dt_tot_04,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_comp.to_csv(COMPARISON_CSV, index=False)
    df_decomp.to_csv(DECOMP_CSV, index=False)
    save_parquet(df_traj, TRAJ_PARQUET)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n[SAVED] {COMPARISON_CSV} ({len(df_comp)} rows)")
    print(f"[SAVED] {DECOMP_CSV} ({len(df_decomp)} rows)")
    print(f"[SAVED] {TRAJ_PARQUET} ({len(df_traj)} rows)")
    print(f"[SAVED] {SUMMARY_JSON}")
    print(
        f"[CHECK] converged={summary['n_optimizer_converged']}/{summary['n_dynamic_total']}, "
        f"feasible={summary['n_continuously_feasible']}/{summary['n_dynamic_total']}, "
        f"max_bench_diff={max_bench_diff:.4f} s, "
        f"upstream_0_to_4m={summary['decomposition_0_to_4m']['upstream_contribution_pct']:.2f}%"
    )
    return df_comp, df_decomp, df_traj, summary


if __name__ == "__main__":
    run_experiment()

