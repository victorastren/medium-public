"""Subphase 3E: Validity of the kinematic point-particle approximation vs Newtonian boat dynamics."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import directed_hausdorff

from experiments._phase2_plot_style import (
    BLUE_MAIN,
    GREEN_ACCENT,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    RED_ACCENT,
    SLATE,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp.data_models import save_parquet
from river_crossing.flows.empirical import RestrictedLongitudinalFlow
from river_crossing.flows.longitudinal import (
    ParabolicLongitudinalFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
)
from river_crossing.flows.streamfunctions import SingleVortexFlow
from river_crossing.models import FlowField, LongitudinalFlow
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.results import NavigationResult
from river_crossing.solvers.analytical import solve_still_water, solve_uniform_current
from river_crossing.solvers.dynamic_boat import (
    DynamicBoatParameters,
    StartCondition,
    evaluate_kinematic_force_requirements,
    simulate_open_loop_dynamic_execution,
    solve_dynamic_minimum_time,
    solve_dynamic_uniform_analytical,
)
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal
from river_crossing.solvers.zermelo import solve_zermelo_cross_river


def _build_dynamic_traj_rows(
    scenario_id: str,
    model_tag: str,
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
    T0 = L_ref / V_ref
    vr_spd = np.hypot(vx - ux, vy - uy)
    return pd.DataFrame(
        {
            "scenario_id": [scenario_id] * n,
            "model_variant": [model_tag] * n,
            "sample_id": np.arange(n, dtype=np.int64),
            "time_s": t_s,
            "tau": t_s / T0,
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


def run_phase3e_experiments(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> dict[str, pd.DataFrame]:
    """Execute Tasks P3E-1 through P3E-5 comparing kinematic and dynamic point-mass boat models."""
    dcfg = config.dynamics
    V_ref = float(dcfg["terminal_speed_m_s"])
    m_ref = float(dcfg["effective_mass_kg"])
    kd_ref = float(dcfg["drag_coeff_kg_m"])
    ref_boat = DynamicBoatParameters(m_ref, kd_ref, V_ref)

    n_mesh = 64 if config.mode == "quick" else 140
    sec_id = str(config.reference["section"])
    L_syn = float(config.reference["synthetic_river_width_m"])

    bench_rows: list[dict[str, Any]] = []
    force_rows: list[dict[str, Any]] = []
    open_rows: list[dict[str, Any]] = []
    reopt_rows: list[dict[str, Any]] = []
    mesh_conv_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []
    zero_st_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    # 1. Task P3E-1: Analytical still-water and uniform-current benchmarks (L = 75 m and L = 80 m) + collocation cross-check
    for L_b in (75.0, L_syn):
        for beta_v in (0.0, 0.25, 0.50, 0.75, 0.85, 0.95):
            U_v = beta_v * V_ref
            for sc_mode in ("cold_start", "cruising_start"):
                sm: StartCondition = sc_mode  # type: ignore[assignment]
                an = solve_dynamic_uniform_analytical(L_b, U_v, ref_boat, start_condition=sm)
                colloc_t = math.nan
                colloc_rel_err = math.nan
                if abs(L_b - 75.0) <= 1e-9 and beta_v in (0.0, 0.50, 0.75):
                    fl_u: LongitudinalFlow = StillWaterFlow(L_b) if beta_v == 0.0 else UniformLongitudinalFlow(L_b, U_v)
                    kin_u = solve_still_water(L_b, V_ref) if beta_v == 0.0 else solve_uniform_current(L_b, V_ref, U_v)
                    dc_u = solve_dynamic_minimum_time(
                        fl_u, L_b, ref_boat, start_condition=sm, kinematic_seed=kin_u, n_intervals=80
                    )
                    if dc_u.get("success", False):
                        colloc_t = float(dc_u["crossing_time_s"])
                        colloc_rel_err = abs(colloc_t - float(an["dynamic_time_s"])) / float(an["dynamic_time_s"])

                bench_rows.append(
                    {
                        "river_width_m": L_b,
                        "beta": beta_v,
                        "current_speed_m_s": U_v,
                        "start_condition": sc_mode,
                        "effective_mass_kg": m_ref,
                        "drag_coeff_kg_m": kd_ref,
                        "response_time_tc_s": ref_boat.response_time_s,
                        **an,
                        "collocation_time_s": colloc_t,
                        "collocation_vs_exact_rel_error": colloc_rel_err,
                    }
                )

    # Principal empirical + synthetic vortical scenarios for P3E-2, P3E-3, P3E-4
    scenarios_3e: list[tuple[str, str, LongitudinalFlow | FlowField, float, NavigationResult]] = []
    for stg in ("S3", "S1", "S2", "S2Bis"):
        sc_e3 = repo.get_scenario(sec_id, stg, "E3_smooth_hermite")
        L_e = sc_e3.wetted_width_m
        kin_e = solve_optimal_longitudinal(sc_e3.flow, L_e, V_ref, n_samples=601, include_junction_samples=True)
        scenarios_3e.append((f"PY13_{stg}_E3", stg, sc_e3.flow, L_e, kin_e))

    # Add PY13 S2Bis with 2 m bank clearance and synthetic 2D circulation Av = +0.10
    sc_s2b = repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite")
    fl_s2b_d2 = RestrictedLongitudinalFlow(sc_s2b.flow, y_min=2.0, y_max=sc_s2b.wetted_width_m - 2.0)
    kin_s2b_d2 = solve_optimal_longitudinal(fl_s2b_d2, fl_s2b_d2.river_width, V_ref, n_samples=601, include_junction_samples=True)
    scenarios_3e.append(("PY13_S2Bis_E3_clearance_2m", "S2Bis_d2m", fl_s2b_d2, fl_s2b_d2.river_width, kin_s2b_d2))

    fl_vort = SingleVortexFlow(0.50, 0.10, 0.0, 0.50, 0.15)
    kin_vort = solve_zermelo_cross_river(fl_vort, L_syn, V_ref, n_scan=361, n_samples=501)
    scenarios_3e.append(("Synthetic_Vortex_Av010", "Vortex_Av010", fl_vort, L_syn, kin_vort))

    for scen_id, stg_label, fl_s, L_s, kin_res in scenarios_3e:
        # 2. Task P3E-2: Force requirements along kinematic optimal route
        freq = evaluate_kinematic_force_requirements(kin_res, fl_s, ref_boat, river_width_m=L_s)
        freq_clean = {k: v for k, v in freq.items() if k != "gamma_series"}
        force_rows.append(
            {
                "scenario_id": scen_id,
                "stage_label": stg_label,
                "river_width_m": L_s,
                "kinematic_time_s": kin_res.crossing_time,
                "effective_mass_kg": m_ref,
                "drag_coeff_kg_m": kd_ref,
                **freq_clean,
            }
        )

        # Save kinematic reference trajectory
        traj_frames.append(
            _build_dynamic_traj_rows(
                scen_id,
                "kinematic_optimal",
                L_s,
                V_ref,
                kin_res.time,
                kin_res.x,
                kin_res.y,
                kin_res.ground_velocity[:, 0],
                kin_res.ground_velocity[:, 1],
                kin_res.heading,
                kin_res.current_velocity[:, 0],
                kin_res.current_velocity[:, 1],
            )
        )

        for sc_mode in ("cold_start", "cruising_start"):
            sm = sc_mode  # type: ignore[assignment]

            # 3. Task P3E-3 & P3F-2: Unclipped open-loop execution with bank-contact / domain-exit detection
            ol = simulate_open_loop_dynamic_execution(
                kin_res, fl_s, ref_boat, river_width_m=L_s, start_condition=sm, n_samples=501
            )
            open_rows.append(
                {
                    "scenario_id": scen_id,
                    "stage_label": stg_label,
                    "start_condition": sc_mode,
                    "river_width_m": L_s,
                    "stokes_number": ref_boat.stokes_number(L_s),
                    "planned_kinematic_time_s": kin_res.crossing_time,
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
                    "max_relative_speed_dev_m_s": float(ol.get("max_relative_speed_dev_m_s", math.nan)),
                }
            )
            if ol.get("success", False):
                traj_frames.append(
                    _build_dynamic_traj_rows(
                        scen_id,
                        f"open_loop_{sc_mode}",
                        L_s,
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

            # 4. Task P3E-4: Dynamic minimum-time reoptimization
            dyn = solve_dynamic_minimum_time(
                fl_s,
                L_s,
                ref_boat,
                start_condition=sm,
                kinematic_seed=kin_res,
                n_intervals=n_mesh,
                n_samples=501,
            )
            if dyn.get("success", False):
                t_dyn = float(dyn["crossing_time_s"])
                t_kin = kin_res.crossing_time
                eps_T = 100.0 * (t_dyn - t_kin) / t_kin
                kin_up = max(0.0, -float(np.min(kin_res.x - kin_res.x[0])))
                dyn_up = float(dyn["max_upstream_excursion_m"])

                pts_d = np.column_stack([dyn["x_m"], dyn["y_m"]])
                pts_k = np.column_stack([kin_res.x, kin_res.y])
                haus = max(float(directed_hausdorff(pts_d, pts_k)[0]), float(directed_hausdorff(pts_k, pts_d)[0]))

                reopt_rows.append(
                    {
                        "scenario_id": scen_id,
                        "stage_label": stg_label,
                        "start_condition": sc_mode,
                        "river_width_m": L_s,
                        "stokes_number": ref_boat.stokes_number(L_s),
                        "n_collocation_intervals": int(dyn["n_collocation_intervals"]),
                        "selected_seed": str(dyn.get("selected_seed", "")),
                        "num_distinct_feasible_branches": int(dyn.get("num_distinct_feasible_branches", 1)),
                        "kinematic_time_s": t_kin,
                        "discrete_collocation_feasible": bool(dyn.get("discrete_collocation_feasible", True)),
                        "optimizer_success": bool(dyn.get("optimizer_success", False)),
                        "optimizer_termination_message": str(dyn.get("optimizer_termination_message", "")),
                        "continuous_trajectory_feasible": bool(dyn.get("continuous_trajectory_feasible", False)),
                        "solution_classification": str(dyn.get("solution_classification", "")),
                        "optimality_evidence": str(dyn.get("optimality_evidence", "")),
                        "dynamic_converged": bool(dyn.get("optimizer_success", False)),
                        "dynamic_time_s": t_dyn,
                        "delta_time_s": t_dyn - t_kin,
                        "rel_crossing_time_diff_eps_T_pct": eps_T,
                        "mesh_crossing_time_change_pct": float(dyn.get("mesh_crossing_time_change_pct", math.nan)),
                        "continuous_ode_endpoint_error_m": float(dyn.get("continuous_ode_endpoint_error_m", math.nan)),
                        "continuous_min_y_m": float(dyn.get("continuous_min_y_m", math.nan)),
                        "continuous_max_y_m": float(dyn.get("continuous_max_y_m", math.nan)),
                        "continuous_domain_violation_m": float(dyn.get("continuous_domain_violation_m", math.nan)),
                        "hausdorff_trajectory_sep_m": haus,
                        "kinematic_upstream_excursion_m": kin_up,
                        "dynamic_upstream_excursion_m": dyn_up,
                        "delta_upstream_excursion_m": dyn_up - kin_up,
                        "max_relative_speed_m_s": float(dyn["max_relative_speed_m_s"]),
                        "max_relative_speed_dev_m_s": float(dyn["max_relative_speed_dev_m_s"]),
                        "max_collocation_defect_dimless": float(dyn["max_collocation_defect_dimless"]),
                    }
                )
                traj_frames.append(
                    _build_dynamic_traj_rows(
                        scen_id,
                        f"reoptimized_{sc_mode}",
                        L_s,
                        V_ref,
                        dyn["time_s"],
                        dyn["x_m"],
                        dyn["y_m"],
                        dyn["vx_m_s"],
                        dyn["vy_m_s"],
                        dyn["heading_rad"],
                        dyn["current_x_m_s"],
                        dyn["current_y_m_s"],
                    )
                )
            else:
                reopt_rows.append(
                    {
                        "scenario_id": scen_id,
                        "stage_label": stg_label,
                        "start_condition": sc_mode,
                        "river_width_m": L_s,
                        "stokes_number": ref_boat.stokes_number(L_s),
                        "kinematic_time_s": kin_res.crossing_time,
                        "dynamic_converged": False,
                        "dynamic_time_s": math.nan,
                        "delta_time_s": math.nan,
                        "rel_crossing_time_diff_eps_T_pct": math.nan,
                        "hausdorff_trajectory_sep_m": math.nan,
                        "kinematic_upstream_excursion_m": math.nan,
                        "dynamic_upstream_excursion_m": math.nan,
                        "delta_upstream_excursion_m": math.nan,
                        "max_relative_speed_m_s": math.nan,
                        "max_relative_speed_dev_m_s": math.nan,
                        "max_collocation_defect_dimless": math.nan,
                    }
                )

    # 5. Task P3E-5: Inertial parameter sensitivity across (m_eff, k_d) -> St_b
    masses = [float(m) for m in dcfg["mass_range_kg"]]
    drags = [float(k) for k in dcfg["drag_range_kg_m"]]
    if config.mode == "quick":
        masses = [80.0, 100.0, 200.0]
        drags = [3.0, 10.0, 20.0]

    # Evaluate selected distinct (m_eff, k_d) combinations covering the full St_b spectrum on PY13 S1 & S2Bis
    param_pairs: list[tuple[float, float]] = [(m_ref, kd) for kd in drags] + [
        (mv, kd_ref) for mv in masses if abs(mv - m_ref) > 1e-9
    ] + [(80.0, 20.0), (200.0, 3.0)]

    sc_s1 = repo.get_scenario(sec_id, "S1", "E3_smooth_hermite")
    kin_s1 = solve_optimal_longitudinal(sc_s1.flow, sc_s1.wetted_width_m, V_ref, n_samples=401, include_junction_samples=True)
    kin_s2b = solve_optimal_longitudinal(sc_s2b.flow, sc_s2b.wetted_width_m, V_ref, n_samples=401, include_junction_samples=True)

    for stg_s, fl_sens, L_sens, kin_sens in [
        ("S1", sc_s1.flow, sc_s1.wetted_width_m, kin_s1),
        ("S2Bis", sc_s2b.flow, sc_s2b.wetted_width_m, kin_s2b),
    ]:
        for mv, kdv in param_pairs:
            bt = DynamicBoatParameters(mv, kdv, V_ref)
            for sc_mode in ("cold_start", "cruising_start"):
                sm = sc_mode  # type: ignore[assignment]
                dyn_s = solve_dynamic_minimum_time(
                    fl_sens,
                    L_sens,
                    bt,
                    start_condition=sm,
                    kinematic_seed=kin_sens,
                    n_intervals=max(60, n_mesh - 20),
                    n_samples=201,
                )
                t_d = float(dyn_s["crossing_time_s"]) if dyn_s.get("success", False) else math.nan
                eps_t = 100.0 * (t_d - kin_sens.crossing_time) / kin_sens.crossing_time if math.isfinite(t_d) else math.nan
                sens_rows.append(
                    {
                        "hydraulic_stage": stg_s,
                        "river_width_m": L_sens,
                        "start_condition": sc_mode,
                        "effective_mass_kg": mv,
                        "drag_coeff_kg_m": kdv,
                        "propulsion_force_n": bt.propulsion_force_n,
                        "response_time_tc_s": bt.response_time_s,
                        "stokes_number": bt.stokes_number(L_sens),
                        "kinematic_time_s": kin_sens.crossing_time,
                        "dynamic_time_s": t_d,
                        "rel_crossing_time_diff_eps_T_pct": eps_t,
                        "optimizer_success": bool(dyn_s.get("optimizer_success", False)),
                        "continuous_ode_endpoint_error_m": float(dyn_s.get("continuous_ode_endpoint_error_m", math.nan)),
                        "continuous_domain_violation_m": float(dyn_s.get("continuous_domain_violation_m", math.nan)),
                        "max_relative_speed_dev_m_s": float(dyn_s.get("max_relative_speed_dev_m_s", math.nan)),
                    }
                )

    # 6. Task P3F-1 & P3F-3: Multi-mesh convergence & continuous ODE validation on selected scenarios
    mesh_ladder_3f = [32, 64] if config.mode == "quick" else [32, 60, 120, 180]
    for scen_id, stg_label, fl_m, L_m, kin_m in scenarios_3e:
        if scen_id not in ("PY13_S1_E3", "PY13_S2Bis_E3", "PY13_S2Bis_E3_clearance_2m", "Synthetic_Vortex_Av010"):
            continue
        for sc_mode in ("cruising_start", "cold_start"):
            sm = sc_mode  # type: ignore[assignment]
            prev_tm = math.nan
            for nm_val in mesh_ladder_3f:
                dm = solve_dynamic_minimum_time(
                    fl_m, L_m, ref_boat, start_condition=sm, kinematic_seed=kin_m, n_intervals=nm_val, n_samples=301
                )
                tm_v = float(dm["crossing_time_s"]) if dm.get("success", False) else math.nan
                chg_pct = (
                    100.0 * abs(tm_v - prev_tm) / prev_tm
                    if (math.isfinite(tm_v) and math.isfinite(prev_tm) and prev_tm > 0.0)
                    else math.nan
                )
                if math.isfinite(tm_v):
                    prev_tm = tm_v
                mesh_conv_rows.append(
                    {
                        "scenario_id": scen_id,
                        "start_condition": sc_mode,
                        "n_collocation_intervals": nm_val,
                        "kinematic_time_s": kin_m.crossing_time,
                        "dynamic_time_s": tm_v,
                        "mesh_crossing_time_change_pct": chg_pct,
                        "optimizer_success": bool(dm.get("optimizer_success", False)),
                        "optimizer_termination_message": str(dm.get("optimizer_termination_message", "")),
                        "continuous_ode_endpoint_error_m": float(dm.get("continuous_ode_endpoint_error_m", math.nan)),
                        "continuous_min_y_m": float(dm.get("continuous_min_y_m", math.nan)),
                        "continuous_max_y_m": float(dm.get("continuous_max_y_m", math.nan)),
                        "continuous_domain_violation_m": float(dm.get("continuous_domain_violation_m", math.nan)),
                        "continuous_trajectory_feasible": bool(dm.get("continuous_trajectory_feasible", False)),
                        "max_collocation_defect_dimless": float(dm.get("max_collocation_defect_dimless", math.nan)),
                    }
                )

    # 7. Task P3F-7: Controlled asymptotic zero-inertia convergence St_b in {0.10, 0.05, 0.02, 0.01, 0.005}
    st_grid = [0.10, 0.02, 0.005] if config.mode == "quick" else [0.10, 0.05, 0.02, 0.01, 0.005]
    fl_u05 = UniformLongitudinalFlow(L_syn, 0.50 * V_ref)
    kin_u05 = solve_uniform_current(L_syn, V_ref, 0.50 * V_ref)
    fl_p05 = ParabolicLongitudinalFlow(L_syn, 0.50 * V_ref)
    kin_p05 = solve_optimal_longitudinal(fl_p05, L_syn, V_ref, n_samples=401)
    sc_s3 = repo.get_scenario(sec_id, "S3", "E3_smooth_hermite")
    kin_s3 = solve_optimal_longitudinal(sc_s3.flow, sc_s3.wetted_width_m, V_ref, n_samples=401)

    asymp_cases: list[tuple[str, LongitudinalFlow | FlowField, float, NavigationResult, tuple[StartCondition, ...]]] = [
        ("Uniform_beta050", fl_u05, L_syn, kin_u05, ("cruising_start", "cold_start")),
        ("Parabolic_beta050_regular", fl_p05, L_syn, kin_p05, ("cruising_start", "cold_start")),
        ("PY13_S3_E3", sc_s3.flow, sc_s3.wetted_width_m, kin_s3, ("cruising_start",)),
        ("PY13_S1_E3", sc_s1.flow, sc_s1.wetted_width_m, kin_s1, ("cruising_start",)),
        ("Synthetic_Vortex_Av010", fl_vort, L_syn, kin_vort, ("cruising_start",)),
    ]
    n_asymp_mesh = 64 if config.mode == "quick" else 130
    for c_name, fl_a, L_a, kin_a, sc_modes in asymp_cases:
        for st_val in st_grid:
            m_st = st_val * kd_ref * L_a
            bt_st = DynamicBoatParameters(m_st, kd_ref, V_ref)
            for sc_m in sc_modes:
                da = solve_dynamic_minimum_time(
                    fl_a,
                    L_a,
                    bt_st,
                    start_condition=sc_m,
                    kinematic_seed=kin_a,
                    n_intervals=n_asymp_mesh,
                    n_samples=301,
                )
                if da.get("success", False):
                    td_a = float(da["crossing_time_s"])
                    tk_a = kin_a.crossing_time
                    pts_da = np.column_stack([da["x_m"], da["y_m"]])
                    pts_ka = np.column_stack([kin_a.x, kin_a.y])
                    haus_a = max(float(directed_hausdorff(pts_da, pts_ka)[0]), float(directed_hausdorff(pts_ka, pts_da)[0]))
                    zero_st_rows.append(
                        {
                            "case_id": c_name,
                            "start_condition": sc_m,
                            "river_width_m": L_a,
                            "stokes_number": st_val,
                            "effective_mass_kg": m_st,
                            "drag_coeff_kg_m": kd_ref,
                            "response_time_tc_s": bt_st.response_time_s,
                            "kinematic_time_s": tk_a,
                            "dynamic_time_s": td_a,
                            "abs_time_diff_s": abs(td_a - tk_a),
                            "delta_time_s": td_a - tk_a,
                            "rel_crossing_time_diff_eps_T_pct": 100.0 * (td_a - tk_a) / tk_a,
                            "hausdorff_trajectory_sep_m": haus_a,
                            "optimizer_success": bool(da.get("optimizer_success", False)),
                            "ode_integrator": str(da.get("ode_integrator", "")),
                            "continuous_ode_endpoint_error_m": float(da.get("continuous_ode_endpoint_error_m", math.nan)),
                            "continuous_domain_violation_m": float(da.get("continuous_domain_violation_m", math.nan)),
                            "continuous_trajectory_feasible": bool(da.get("continuous_trajectory_feasible", False)),
                        }
                    )

    return {
        "analytical_inertial_benchmarks": pd.DataFrame(bench_rows),
        "kinematic_force_requirements": pd.DataFrame(force_rows),
        "open_loop_dynamic_execution": pd.DataFrame(open_rows),
        "dynamic_reoptimized_comparison": pd.DataFrame(reopt_rows),
        "dynamic_mesh_convergence": pd.DataFrame(mesh_conv_rows),
        "inertial_parameter_sensitivity": pd.DataFrame(sens_rows),
        "zero_inertia_limit_convergence": pd.DataFrame(zero_st_rows),
        "dynamic_trajectories": pd.concat(traj_frames, ignore_index=True) if traj_frames else pd.DataFrame(),
    }


def render_figure_p3_9(
    config: Phase3Config,
    tables: dict[str, pd.DataFrame],
) -> Path:
    """Render Figure P3-9: How Accurate Is the Point-Particle Kinematic Approximation? (Phase 3E Section 10)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p9_kinematic_vs_dynamic.png"

    dcfg = config.dynamics
    V_ref = float(dcfg["terminal_speed_m_s"])
    m_ref = float(dcfg["effective_mass_kg"])
    kd_ref = float(dcfg["drag_coeff_kg_m"])
    tc = m_ref / (kd_ref * V_ref)

    fig, axes = create_four_panel_card_figure(
        "Kinematic vs Newtonian Dynamic Boat Models (Phase 3E)",
        "Illustrative quadratic-drag boat (m_eff = 100 kg, k_d = 10 kg/m, V = 1.50 m/s)",
        (
            PanelSpec("A", "Acceleration Curve From Rest", "v(t) = V tanh(t / t_c) with t_c = 6.67 s", "blue"),
            PanelSpec("B", "Crossing Times at PY13 Stages", "Kinematic, cruising, and cold-start dynamic", "teal"),
            PanelSpec("C", "Open-Loop vs Reoptimized (S2Bis)", "Unclipped open-loop vs dynamic optimal", "purple"),
            PanelSpec("D", "Time Error vs Boat Stokes St_b", "Asymptotic St_b -> 0 limit and finite inertia", "orange"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    # Panel A: Acceleration curve v(t) = V tanh(t / tc) vs constant kinematic V = 1.5 m/s
    t_acc = np.linspace(0.0, 32.0, 321, dtype=np.float64)
    v_dyn = V_ref * np.tanh(t_acc / tc)
    ax_a.axhline(V_ref, color=PURPLE_MAIN, linestyle="--", linewidth=2.6, label="Kinematic model: v_r = 1.50 m/s", zorder=4)
    ax_a.plot(t_acc, v_dyn, color=BLUE_MAIN, linewidth=3.2, label="Dynamic model: V tanh(t / t_c)", zorder=5)
    ax_a.axvline(tc, color=ORANGE_MAIN, linestyle=":", linewidth=2.0, zorder=3)
    ax_a.scatter([tc], [V_ref * math.tanh(1.0)], color=ORANGE_MAIN, s=85, zorder=6)
    ax_a.annotate(
        f"t_c = {tc:.2f} s (76.2% V)\nStill-water lag = +4.62 s (+9.2% at 75 m)",
        xy=(tc, V_ref * math.tanh(1.0)),
        xytext=(14, -36),
        textcoords="offset points",
        fontsize=12.8,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": ORANGE_MAIN, "alpha": 0.94},
        zorder=7,
    )
    style_data_axes(ax_a, "Elapsed time from rest t [s]", "Relative speed [m/s]")
    ax_a.set_xlim(0.0, 32.0)
    ax_a.set_ylim(0.0, 1.68)
    ax_a.legend(loc="lower right", fontsize=13.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Crossing times across PY13 S3, S1, S2, S2Bis (Kinematic vs Cruising Dynamic vs Cold-Start Dynamic)
    re_df = tables["dynamic_reoptimized_comparison"]
    stages = ["S3", "S1", "S2", "S2Bis"]
    x_pos = np.arange(len(stages), dtype=np.float64)
    t_kin_l: list[float] = []
    t_crs_l: list[float] = []
    t_cld_l: list[float] = []
    for stg in stages:
        sid = f"PY13_{stg}_E3"
        rc = re_df[(re_df["scenario_id"] == sid) & (re_df["start_condition"] == "cruising_start")]
        rl = re_df[(re_df["scenario_id"] == sid) & (re_df["start_condition"] == "cold_start")]
        t_kin_l.append(float(rc["kinematic_time_s"].iloc[0]) if not rc.empty else math.nan)
        t_crs_l.append(float(rc["dynamic_time_s"].iloc[0]) if not rc.empty else math.nan)
        t_cld_l.append(float(rl["dynamic_time_s"].iloc[0]) if not rl.empty else math.nan)

    w_bar = 0.25
    ax_b.bar(x_pos - w_bar, t_kin_l, width=w_bar * 0.92, color=PURPLE_MAIN, alpha=0.90, zorder=4)
    ax_b.bar(x_pos, t_crs_l, width=w_bar * 0.92, color=TEAL_MAIN, alpha=0.90, zorder=4)
    ax_b.bar(x_pos + w_bar, t_cld_l, width=w_bar * 0.92, color=ORANGE_MAIN, alpha=0.90, zorder=4)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(stages)
    style_data_axes(ax_b, "Hydraulic stage at PY13 (E3)", "Crossing time T* [s]")

    # Panel C: Trajectory comparison on PY13 S2Bis (Unclipped open-loop cruising & cold start vs Reoptimized)
    tr_df = tables["dynamic_trajectories"]
    sid_c = "PY13_S2Bis_E3"
    t_kin_s2b = math.nan
    gk_s2b = tr_df[(tr_df["scenario_id"] == sid_c) & (tr_df["model_variant"] == "kinematic_optimal")]
    if not gk_s2b.empty:
        t_kin_s2b = float(gk_s2b["time_s"].iloc[-1])

    for variant, col, ls, lw, lbl in [
        ("kinematic_optimal", PURPLE_MAIN, "-", 3.3, "Kinematic optimal"),
        ("reoptimized_cruising_start", TEAL_MAIN, "--", 2.9, "Reopt. dynamic (cruising)"),
        ("reoptimized_cold_start", ORANGE_MAIN, "-", 2.9, "Reopt. dynamic (cold start)"),
        ("open_loop_cruising_start", RED_ACCENT, "-.", 2.8, "Open-loop cruising (25.5 m miss)"),
        ("open_loop_cold_start", SLATE, ":", 2.6, "Open-loop cold start"),
    ]:
        gt = tr_df[(tr_df["scenario_id"] == sid_c) & (tr_df["model_variant"] == variant)]
        if not gt.empty:
            # Show open-loop route up to T_kin so position error at planned arrival time is visually direct
            if variant.startswith("open_loop_") and math.isfinite(t_kin_s2b):
                gt_sub = gt[gt["time_s"] <= t_kin_s2b + 1e-6]
                if gt_sub.empty:
                    gt_sub = gt
            else:
                gt_sub = gt
            ax_c.plot(gt_sub["x_m"], gt_sub["y_m"], color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=5)
            ax_c.scatter(
                [float(gt_sub["x_m"].iloc[-1])],
                [float(gt_sub["y_m"].iloc[-1])],
                color=col,
                edgecolor="#ffffff",
                s=75,
                zorder=6,
            )

    ax_c.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.5, zorder=2)
    style_data_axes(ax_c, "Longitudinal coordinate x [m]", "Transverse y [m]")
    ax_c.legend(loc="lower right", fontsize=11.4, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Relative crossing-time error eps_T [%] vs dimensionless boat Stokes number St_b = m_eff / (k_d * L)
    sens_df = tables["inertial_parameter_sensitivity"]
    zero_df = tables.get("zero_inertia_limit_convergence", pd.DataFrame())
    ax_d.axhline(0.0, color=NAVY, linestyle=":", linewidth=1.5, zorder=2)
    for stg_s, sc_mode, col, mk, ls, lbl in [
        ("S2Bis", "cold_start", ORANGE_MAIN, "o", "-", "S2Bis cold start"),
        ("S1", "cold_start", BLUE_MAIN, "s", "-", "S1 cold start"),
        ("S2Bis", "cruising_start", TEAL_MAIN, "^", "--", "S2Bis cruising start"),
        ("S1", "cruising_start", GREEN_ACCENT, "D", "--", "S1 cruising start"),
    ]:
        gs = sens_df[
            (sens_df["hydraulic_stage"] == stg_s) & (sens_df["start_condition"] == sc_mode)
        ][["stokes_number", "rel_crossing_time_diff_eps_T_pct"]].copy()
        if not zero_df.empty and stg_s == "S1" and sc_mode == "cruising_start":
            gz = zero_df[
                (zero_df["case_id"] == "PY13_S1_E3") & (zero_df["start_condition"] == "cruising_start")
            ][["stokes_number", "rel_crossing_time_diff_eps_T_pct"]]
            gs = pd.concat([gs, gz], ignore_index=True)
        gs = gs.sort_values("stokes_number")
        if not gs.empty:
            gs_u = gs.groupby("stokes_number", as_index=False)["rel_crossing_time_diff_eps_T_pct"].mean()
            ax_d.plot(
                gs_u["stokes_number"],
                gs_u["rel_crossing_time_diff_eps_T_pct"],
                color=col,
                marker=mk,
                linestyle=ls,
                markersize=6.8,
                linewidth=2.7,
                label=lbl,
                zorder=5,
            )

    style_data_axes(ax_d, "Boat Stokes number St_b = m_eff / (k_d L)", "Time difference eps_T [%]")
    ax_d.legend(loc="upper left", fontsize=12.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    handles = [
        mlines.Line2D([], [], color=PURPLE_MAIN, linewidth=3.3, label="Kinematic particle"),
        mlines.Line2D([], [], color=TEAL_MAIN, linewidth=2.9, linestyle="--", label="Dynamic cruising start"),
        mlines.Line2D([], [], color=ORANGE_MAIN, linewidth=2.9, label="Dynamic cold start"),
        mlines.Line2D([], [], color=RED_ACCENT, linewidth=2.8, linestyle=":", label="Open-loop dynamic run"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=4, fontsize=14.2)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3e(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute Subphase 3E kinematic-vs-dynamic boat investigation and render Figure P3-9."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "dynamics"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = run_phase3e_experiments(config, repo)
    for name, df in tables.items():
        if name == "dynamic_trajectories":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    render_figure_p3_9(config, tables)
    write_phase3_execution_metadata(config, executed_tasks=["P3E_kinematic_vs_dynamic_approximation"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3E kinematic vs dynamic boat approximation.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3e(cfg)
    print(
        f"[P3E] Wrote {len(tables['dynamic_reoptimized_comparison'])} reoptimized rows, "
        f"{len(tables['inertial_parameter_sensitivity'])} sensitivity rows, and Figure P3-9."
    )


if __name__ == "__main__":
    main()

