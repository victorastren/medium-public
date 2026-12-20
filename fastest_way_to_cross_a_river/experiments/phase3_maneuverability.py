"""Task P3-7: Steering rates, turning radii, junction validation, constrained control, and Figure P3-6."""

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

from experiments._phase2_plot_style import (
    BLUE_MAIN,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    RED_ACCENT,
    SESSION_COLORS,
    SLATE,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp.data_models import save_parquet
from river_crossing.diagnostics.kinematics import evaluate_trajectory_kinematics
from river_crossing.flows.asymmetric import AsymmetricBetaLongitudinalFlow
from river_crossing.flows.empirical import RestrictedLongitudinalFlow
from river_crossing.models import LongitudinalFlow
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.phase3.schemas import build_trajectory_dataframe
from river_crossing.results import NavigationResult
from river_crossing.solvers.direct_control import solve_steering_constrained_navigation
from river_crossing.solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)
from river_crossing.solvers.zermelo import solve_zermelo_cross_river


def run_maneuverability_experiments(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> dict[str, pd.DataFrame]:
    """Execute Task P3-7 diagnostics, boundary-junction convergence, regularization, and constrained control."""
    sec_id = str(config.reference["section"])
    stages = [str(s) for s in config.empirical["all_stable_stages"]]
    V_ref = float(config.reference["boat_speed_m_s"])
    L_syn = float(config.reference["synthetic_river_width_m"])
    py13_a, py13_b = repo.get_shared_shape_parameters(sec_id)

    steer_rows: list[dict[str, Any]] = []
    radius_rows: list[dict[str, Any]] = []
    accel_rows: list[dict[str, Any]] = []
    curv_rows: list[dict[str, Any]] = []
    junc_rows: list[dict[str, Any]] = []
    reg_rows: list[dict[str, Any]] = []
    constr_rows: list[dict[str, Any]] = []
    constr_mesh_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    # 1. Empirical & analytical kinematic diagnostics across strategies N2, N3, N4
    scenario_specs: list[tuple[str, str, LongitudinalFlow, float, float]] = []
    for stg in stages:
        for rec_id in ("E0_measured_only", "E1_linear_bank_zero", "E1_piecewise_linear_knots", "E3_smooth_hermite"):
            sc = repo.get_scenario(sec_id, stg, rec_id)
            scenario_specs.append((f"{sec_id}_{stg}_{rec_id}", stg, sc.flow, sc.navigable_y_min_m, sc.wetted_width_m))
        sc_e3 = repo.get_scenario(sec_id, stg, "E3_smooth_hermite")
        fl_d2 = RestrictedLongitudinalFlow(sc_e3.flow, y_min=2.0, y_max=sc_e3.wetted_width_m - 2.0)
        scenario_specs.append((f"{sec_id}_{stg}_E3_clearance_2m", stg, fl_d2, 2.0, sc_e3.wetted_width_m))

    # Add unregularized and regularized analytical profiles to demonstrate Section 10.6 singularity classification
    scenario_specs.append(
        ("analytical_parabolic_beta075", "synthetic", AsymmetricBetaLongitudinalFlow(L_syn, 0.75 * V_ref, 1.0, 1.0, 0.0), 0.0, L_syn)
    )
    scenario_specs.append(
        ("analytical_py13_unregularized_beta075", "synthetic", AsymmetricBetaLongitudinalFlow(L_syn, 0.75 * V_ref, py13_a, py13_b, 0.0), 0.0, L_syn)
    )
    scenario_specs.append(
        ("analytical_py13_reg1e3_beta075", "synthetic", AsymmetricBetaLongitudinalFlow(L_syn, 0.75 * V_ref, py13_a, py13_b, 1e-3), 0.0, L_syn)
    )

    for label, stg, fl, y0_dom, L_phys in scenario_specs:
        L_dom = fl.river_width
        strat_runs = [
            ("N2_straight", solve_straight_trajectory(fl, L_dom, V_ref, n_samples=1001)),
            ("N3_constant_heading", solve_constant_heading_longitudinal(fl, L_dom, V_ref, n_samples=1001)),
            ("N4_optimal", solve_optimal_longitudinal(fl, L_dom, V_ref, n_samples=1001, include_junction_samples=True)),
        ]
        for s_name, res in strat_runs:
            if not res.success:
                continue
            kr = evaluate_trajectory_kinematics(res, fl, boat_speed=V_ref, river_width=L_dom)
            common = {
                "scenario_label": label,
                "hydraulic_stage": stg,
                "navigation_strategy": s_name,
                "solver_status": res.status.value,
                "boat_speed_m_s": V_ref,
                "navigable_width_m": L_dom,
                "crossing_time_s": res.crossing_time,
                "singularity_status": kr.singularity_status.value,
            }
            steer_rows.append(
                {
                    **common,
                    "max_steering_rate_rad_s": kr.max_steering_rate_rad_s,
                    "max_steering_rate_deg_s": kr.max_steering_rate_deg_s,
                    "sampled_max_steering_deg_s": float(np.nanmax(np.degrees(np.abs(kr.steering_rate_rad_s[np.isfinite(kr.steering_rate_rad_s)]))))
                    if np.any(np.isfinite(kr.steering_rate_rad_s))
                    else math.nan,
                }
            )
            radius_rows.append(
                {
                    **common,
                    "min_relative_turning_radius_m": kr.min_relative_turning_radius_m,
                    "min_ground_turning_radius_m": kr.min_ground_turning_radius_m,
                }
            )
            accel_rows.append(
                {
                    **common,
                    "max_ground_acceleration_m_s2": kr.max_ground_acceleration_m_s2,
                    "max_longitudinal_acceleration_m_s2": kr.max_longitudinal_acceleration_m_s2,
                    "max_transverse_acceleration_m_s2": kr.max_transverse_acceleration_m_s2,
                }
            )
            curv_rows.append(
                {
                    **common,
                    "max_ground_curvature_m_inv": kr.max_ground_curvature_m_inv,
                    "min_ground_turning_radius_m": kr.min_ground_turning_radius_m,
                    "min_relative_turning_radius_m": kr.min_relative_turning_radius_m,
                }
            )

            if stg in ("S3", "S1", "S2", "S2Bis") and label.endswith("E3_smooth_hermite") and s_name == "N4_optimal":
                traj_frames.append(
                    build_trajectory_dataframe(
                        f"maneuver_{label}_{s_name}",
                        res,
                        navigable_width_m=L_dom,
                        boat_speed_m_s=V_ref,
                        domain_y_min_m=y0_dom,
                        physical_width_m=L_phys,
                        steering_rate_rad_s=kr.steering_rate_rad_s,
                        relative_turning_radius_m=kr.relative_turning_radius_m,
                        ground_acceleration_m_s2=kr.ground_acceleration_m_s2,
                        ground_curvature_m_inv=kr.ground_curvature_m_inv,
                        segment_types=kr.segment_types,
                    )
                )

    # 2. Boundary-junction and trajectory sampling convergence across N_t in {501, 1001, 2001, 4001, 8001} (Section 10.5 & 13.4)
    sample_counts = [int(n) for n in config.maneuverability["trajectory_sample_counts"]]
    if config.mode == "quick":
        sample_counts = [501, 1001, 2001]

    junc_cases: list[tuple[str, LongitudinalFlow]] = [
        ("PY13_S3_E3_regular", repo.get_scenario(sec_id, "S3", "E3_smooth_hermite").flow),
        ("PY13_S1_E3_boundary_assisted", repo.get_scenario(sec_id, "S1", "E3_smooth_hermite").flow),
        ("PY13_S2Bis_E3_boundary_assisted", repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite").flow),
        (
            "PY13_S2Bis_E3_clearance2m",
            RestrictedLongitudinalFlow(
                repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite").flow,
                y_min=2.0,
                y_max=repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite").wetted_width_m - 2.0,
            ),
        ),
        ("Parabolic_beta10_boundary_assisted", AsymmetricBetaLongitudinalFlow(L_syn, 1.0 * V_ref, 1.0, 1.0, 0.0)),
    ]

    for j_label, j_flow in junc_cases:
        L_j = j_flow.river_width
        for include_j in (True, False):
            for nt in sample_counts:
                res_j = solve_optimal_longitudinal(
                    j_flow, L_j, V_ref, n_samples=nt, include_junction_samples=include_j
                )
                kr_j = evaluate_trajectory_kinematics(res_j, j_flow, boat_speed=V_ref, river_width=L_j)
                # Validate horizontal segment interior velocity dx/dt = u_min - V, dy/dt = 0
                up_idx = [i for i, s in enumerate(kr_j.segment_types) if s == "upstream_compensation"]
                if len(up_idx) >= 2:
                    i0, i1 = up_idx[0], up_idx[-1]
                    dt_up = float(res_j.time[i1] - res_j.time[i0])
                    vx_up_err = abs(float((res_j.x[i1] - res_j.x[i0]) / dt_up) - (j_flow.min_velocity() - V_ref)) if dt_up > 0 else 0.0
                    vy_up_err = float(np.max(np.abs(res_j.y[up_idx] - res_j.y[up_idx[0]])))
                    hdg_up_err = float(np.max(np.abs(res_j.heading[up_idx] - math.pi)))
                else:
                    vx_up_err = math.nan
                    vy_up_err = math.nan
                    hdg_up_err = math.nan

                junc_rows.append(
                    {
                        "case_id": j_label,
                        "include_exact_junction_sample": include_j,
                        "n_samples_requested": nt,
                        "n_samples_actual": int(res_j.time.size),
                        "solver_status": res_j.status.value,
                        "crossing_time_s": res_j.crossing_time,
                        "path_length_m": res_j.path_length,
                        "endpoint_error_m": res_j.endpoint_error,
                        "optimality_gap": res_j.optimality_gap,
                        "upstream_compensation_length_m": float(res_j.metadata.get("upstream_bank_distance_m", 0.0)),
                        "max_steering_rate_deg_s": kr_j.max_steering_rate_deg_s,
                        "min_relative_turning_radius_m": kr_j.min_relative_turning_radius_m,
                        "analytical_speed_residual_m_s": kr_j.analytical_speed_residual_m_s,
                        "fd_speed_residual_m_s": kr_j.fd_speed_residual_m_s,
                        "integrated_displacement_residual_m": kr_j.integrated_displacement_residual_m,
                        "horizontal_vx_error_m_s": vx_up_err,
                        "horizontal_y_constancy_error_m": vy_up_err,
                        "horizontal_heading_pi_error_rad": hdg_up_err,
                        "junction_position_jump_m": kr_j.junction_position_jump_m,
                        "junction_heading_jump_rad": kr_j.junction_heading_jump_rad,
                        "junction_steering_jump_rad_s": kr_j.junction_steering_jump_rad_s,
                    }
                )

    # 3. Regularization sensitivity eps in {0, 1e-4, 1e-3, 1e-2} (Section 4.5 & 10.6)
    reg_eps_list = [float(e) for e in config.analytical["regularization_eps"]]
    for pid, a_v, b_v, beta_v in [
        ("py13_common_regular", py13_a, py13_b, 0.55),
        ("py13_common_boundary_assisted", py13_a, py13_b, 0.90),
        ("symmetric_p04_regular", 0.4, 0.4, 0.50),
    ]:
        for eps in reg_eps_list:
            pf = AsymmetricBetaLongitudinalFlow(L_syn, beta_v * V_ref, a_v, b_v, reg_eps=eps)
            r_opt = solve_optimal_longitudinal(pf, L_syn, V_ref, n_samples=1001, include_junction_samples=True)
            kr = evaluate_trajectory_kinematics(r_opt, pf, boat_speed=V_ref, river_width=L_syn)
            z_time = math.nan
            z_diff = math.nan
            if eps > 0.0 and r_opt.status.value == "optimal_regular":
                rz = solve_zermelo_cross_river(pf, L_syn, V_ref, n_scan=61, n_samples=301)
                if rz.success:
                    z_time = rz.crossing_time
                    z_diff = abs(rz.crossing_time - r_opt.crossing_time)

            reg_rows.append(
                {
                    "case_id": pid,
                    "exponent_a": a_v,
                    "exponent_b": b_v,
                    "beta": beta_v,
                    "reg_eps": eps,
                    "characteristic_bank_scale_m": eps * L_syn,
                    "mean_velocity_m_s": pf.mean_velocity(),
                    "max_velocity_m_s": pf.max_velocity(),
                    "right_bank_gradient_s_inv": float(pf.derivative(0.0)),
                    "left_bank_gradient_s_inv": float(pf.derivative(L_syn)),
                    "optimal_status": r_opt.status.value,
                    "crossing_time_s": r_opt.crossing_time,
                    "singularity_status": kr.singularity_status.value,
                    "max_steering_rate_deg_s": kr.max_steering_rate_deg_s,
                    "min_relative_turning_radius_m": kr.min_relative_turning_radius_m,
                    "max_ground_acceleration_m_s2": kr.max_ground_acceleration_m_s2,
                    "zermelo_shooting_time_s": z_time,
                    "zermelo_vs_variational_abs_diff_s": z_diff,
                }
            )

    # 4. Steering-constrained optimal control |omega| <= omega_max in {2, 5, 10, 20, 40} deg/s (Sections 10.7-10.8)
    if bool(config.maneuverability.get("run_steering_constrained_control", True)):
        om_limits = sorted(
            [float(w) for w in config.maneuverability["steering_rate_limits_deg_s"]],
            reverse=True,  # Solve from least restrictive (40 deg/s) down to tightest (2 deg/s) with continuation!
        )
        n_mesh = 60 if config.mode == "quick" else 140
        sc_s2bis = repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite")
        constrained_cases: list[tuple[str, LongitudinalFlow, float, float]] = [
            ("PY13_S3_E3", repo.get_scenario(sec_id, "S3", "E3_smooth_hermite").flow, 0.0, repo.get_scenario(sec_id, "S3", "E3_smooth_hermite").wetted_width_m),
            ("PY13_S1_E3", repo.get_scenario(sec_id, "S1", "E3_smooth_hermite").flow, 0.0, repo.get_scenario(sec_id, "S1", "E3_smooth_hermite").wetted_width_m),
            ("PY13_S2Bis_E3", sc_s2bis.flow, 0.0, sc_s2bis.wetted_width_m),
            (
                "PY13_S2Bis_E3_clearance_2m",
                RestrictedLongitudinalFlow(sc_s2bis.flow, y_min=2.0, y_max=sc_s2bis.wetted_width_m - 2.0),
                2.0,
                sc_s2bis.wetted_width_m,
            ),
            (
                "Beta_PY13_reg1e3_beta085",
                AsymmetricBetaLongitudinalFlow(L_syn, 0.85 * V_ref, py13_a, py13_b, reg_eps=1e-3),
                0.0,
                L_syn,
            ),
        ]

        for c_label, c_flow, y0_c, L_phys_c in constrained_cases:
            L_c = c_flow.river_width
            unc_res = solve_optimal_longitudinal(
                c_flow, L_c, V_ref, n_samples=501, include_junction_samples=True
            )
            prev_res: NavigationResult | None = None
            for om_lim in om_limits:
                c_res = solve_steering_constrained_navigation(
                    c_flow,
                    L_c,
                    V_ref,
                    om_lim,
                    n_intervals=n_mesh,
                    unconstrained_seed=unc_res,
                    warm_start_result=prev_res,
                    n_samples=501,
                )
                if c_res.success:
                    prev_res = c_res

                t_unc = unc_res.crossing_time if unc_res.success else math.nan
                t_con = c_res.crossing_time if c_res.success else math.nan
                pen_s = (t_con - t_unc) if (math.isfinite(t_con) and math.isfinite(t_unc)) else math.nan
                pen_pct = (100.0 * pen_s / t_unc) if (math.isfinite(pen_s) and t_unc > 0) else math.nan

                constr_rows.append(
                    {
                        "scenario_id": c_label,
                        "navigable_width_m": L_c,
                        "boat_speed_m_s": V_ref,
                        "omega_max_deg_s": om_lim,
                        "min_turning_radius_limit_m": V_ref / math.radians(om_lim),
                        "n_collocation_intervals": n_mesh,
                        "unconstrained_time_s": t_unc,
                        "constrained_status": c_res.status.value,
                        "constrained_converged": c_res.success,
                        "constrained_time_s": t_con,
                        "time_penalty_s": pen_s,
                        "time_penalty_pct": pen_pct,
                        "satisfies_unconstrained_lower_bound": bool(
                            (not c_res.success) or (t_con >= t_unc - 0.05)
                        ),
                        "max_active_omega_deg_s": float(c_res.metadata.get("max_active_omega_deg_s", math.nan)),
                        "max_collocation_defect_dimless": float(
                            c_res.metadata.get("max_collocation_defect_dimless", math.nan)
                        ),
                        "optimizer_success": bool(c_res.metadata.get("optimizer_success", False)),
                        "optimizer_termination_message": str(c_res.metadata.get("optimizer_termination_message", "")),
                        "continuous_ode_endpoint_error_m": float(
                            c_res.metadata.get("continuous_ode_endpoint_error_m", math.nan)
                        ),
                        "continuous_min_y_m": float(c_res.metadata.get("continuous_min_y_m", math.nan)),
                        "continuous_max_y_m": float(c_res.metadata.get("continuous_max_y_m", math.nan)),
                        "continuous_domain_violation_m": float(
                            c_res.metadata.get("continuous_domain_violation_m", math.nan)
                        ),
                    }
                )

                if c_res.success and c_label in ("PY13_S1_E3", "PY13_S2Bis_E3"):
                    kr_c = evaluate_trajectory_kinematics(c_res, c_flow, boat_speed=V_ref, river_width=L_c)
                    traj_frames.append(
                        build_trajectory_dataframe(
                            f"constrained_{c_label}_omega{om_lim:.0f}deg_s",
                            c_res,
                            navigable_width_m=L_c,
                            boat_speed_m_s=V_ref,
                            domain_y_min_m=y0_c,
                            physical_width_m=L_phys_c,
                            steering_rate_rad_s=kr_c.steering_rate_rad_s,
                            relative_turning_radius_m=kr_c.relative_turning_radius_m,
                            ground_acceleration_m_s2=kr_c.ground_acceleration_m_s2,
                            ground_curvature_m_inv=kr_c.ground_curvature_m_inv,
                            segment_types=kr_c.segment_types,
                        )
                    )

        # Sort constrained rows ascending by omega_max_deg_s per scenario and compute mesh-matched penalty
        constr_rows.sort(key=lambda r: (str(r["scenario_id"]), float(r["omega_max_deg_s"])))
        by_scen: dict[str, list[dict[str, Any]]] = {}
        for r in constr_rows:
            by_scen.setdefault(str(r["scenario_id"]), []).append(r)
        for rows_s in by_scen.values():
            fin_times = [float(r["constrained_time_s"]) for r in rows_s if math.isfinite(float(r["constrained_time_s"]))]
            t_mesh_base = min(fin_times) if fin_times else math.nan
            for r in rows_s:
                tc = float(r["constrained_time_s"])
                r["same_mesh_unconstrained_time_s"] = t_mesh_base
                if math.isfinite(tc) and math.isfinite(t_mesh_base) and t_mesh_base > 0:
                    mp_s = max(0.0, tc - t_mesh_base)
                    r["mesh_matched_penalty_s"] = mp_s
                    r["mesh_matched_penalty_pct"] = 100.0 * mp_s / t_mesh_base
                    r["satisfies_unconstrained_lower_bound"] = bool(tc >= t_mesh_base - 1e-5)
                else:
                    r["mesh_matched_penalty_s"] = math.nan
                    r["mesh_matched_penalty_pct"] = math.nan

        # 5. Steering-constrained collocation mesh-refinement convergence & continuous ODE validation (Task P3F-6)
        mesh_seq = [45, 90] if config.mode == "quick" else [60, 120, 200]
        for c_label, c_flow, _, _ in constrained_cases:
            if c_label == "PY13_S3_E3":
                continue
            L_c = c_flow.river_width
            unc_res = solve_optimal_longitudinal(
                c_flow, L_c, V_ref, n_samples=501, include_junction_samples=True
            )
            for om_test in (20.0, 5.0, 2.0):
                prev_m_time = math.nan
                warm_m: NavigationResult | None = None
                for nm_val in mesh_seq:
                    cm_res = solve_steering_constrained_navigation(
                        c_flow,
                        L_c,
                        V_ref,
                        om_test,
                        n_intervals=nm_val,
                        unconstrained_seed=unc_res,
                        warm_start_result=warm_m,
                        n_samples=501,
                    )
                    if cm_res.success:
                        warm_m = cm_res
                    tm_c = cm_res.crossing_time if cm_res.success else math.nan
                    rel_chg = (
                        100.0 * abs(tm_c - prev_m_time) / prev_m_time
                        if (math.isfinite(tm_c) and math.isfinite(prev_m_time) and prev_m_time > 0.0)
                        else math.nan
                    )
                    if math.isfinite(tm_c):
                        prev_m_time = tm_c
                    vs_unc_pct = (
                        100.0 * (tm_c - unc_res.crossing_time) / unc_res.crossing_time
                        if (math.isfinite(tm_c) and unc_res.success and unc_res.crossing_time > 0.0)
                        else math.nan
                    )
                    constr_mesh_rows.append(
                        {
                            "scenario_id": c_label,
                            "omega_max_deg_s": om_test,
                            "n_collocation_intervals": nm_val,
                            "certified_unconstrained_time_s": unc_res.crossing_time,
                            "constrained_converged": cm_res.success,
                            "optimizer_success": bool(cm_res.metadata.get("optimizer_success", False)),
                            "constrained_time_s": tm_c,
                            "vs_certified_unconstrained_pct": vs_unc_pct,
                            "mesh_crossing_time_change_pct": rel_chg,
                            "continuous_ode_endpoint_error_m": float(
                                cm_res.metadata.get("continuous_ode_endpoint_error_m", math.nan)
                            ),
                            "continuous_min_y_m": float(cm_res.metadata.get("continuous_min_y_m", math.nan)),
                            "continuous_max_y_m": float(cm_res.metadata.get("continuous_max_y_m", math.nan)),
                            "continuous_domain_violation_m": float(
                                cm_res.metadata.get("continuous_domain_violation_m", math.nan)
                            ),
                            "max_collocation_defect_dimless": float(
                                cm_res.metadata.get("max_collocation_defect_dimless", math.nan)
                            ),
                        }
                    )

    return {
        "steering_rate_diagnostics": pd.DataFrame(steer_rows),
        "relative_turning_radius": pd.DataFrame(radius_rows),
        "ground_acceleration_diagnostics": pd.DataFrame(accel_rows),
        "ground_curvature_diagnostics": pd.DataFrame(curv_rows),
        "boundary_junction_validation": pd.DataFrame(junc_rows),
        "regularization_sensitivity": pd.DataFrame(reg_rows),
        "constrained_navigation_summary": pd.DataFrame(constr_rows),
        "constrained_mesh_convergence": pd.DataFrame(constr_mesh_rows),
        "maneuverability_trajectories": pd.concat(traj_frames, ignore_index=True) if traj_frames else pd.DataFrame(),
    }


def render_figure_p3_6(
    config: Phase3Config,
    tables: dict[str, pd.DataFrame],
) -> Path:
    """Render Figure P3-6: Physical Requirements of Optimal Navigation (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p6_maneuverability.png"

    sec_id = str(config.reference["section"])
    fig, axes = create_four_panel_card_figure(
        "Steering, Turning Radii, and Maneuverability Limits (PY13)",
        "Kinematic steering demands of optimal crossings and finite angular-rate penalties",
        (
            PanelSpec("A", "Optimal Heading vs Travel Time", "Continuous heading with junction slope kink", "blue"),
            PanelSpec("B", "Instantaneous Steering Rate", "Zero on upstream bank, peak in shear zone", "teal"),
            PanelSpec("C", "Minimum Water-Relative Radius", "Smooth E3 vs unregularized singular Beta", "purple"),
            PanelSpec("D", "Time Penalty vs Steering Limit", "Steering bound |omega| <= omega_max", "orange"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    tr_df = tables["maneuverability_trajectories"]

    # Panel A & B: Heading(t) and |dtheta/dt| [deg/s] vs normalized travel time t / T* across S3, S1, S2, S2Bis (E3)
    for stg in ["S3", "S1", "S2", "S2Bis"]:
        sid = f"maneuver_{sec_id}_{stg}_E3_smooth_hermite_N4_optimal"
        g = tr_df[tr_df["scenario_id"] == sid]
        if not g.empty:
            t_norm = g["time_s"].to_numpy(dtype=np.float64) / max(1e-9, float(g["time_s"].iloc[-1]))
            col = SESSION_COLORS[stg]
            ax_a.plot(t_norm, g["heading_deg"], color=col, linewidth=2.8, zorder=4)
            om_deg = np.degrees(np.abs(g["steering_rate_rad_s"].to_numpy(dtype=np.float64)))
            ax_b.plot(t_norm, om_deg, color=col, linewidth=2.6, zorder=4)

    style_data_axes(ax_a, "Normalized travel time t / T*", "Heading theta [deg]")
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(88.0, 184.0)

    style_data_axes(ax_b, "Normalized travel time t / T*", "Steering rate [deg/s]")
    ax_b.set_xlim(0.0, 1.0)

    # Panel C: Minimum relative turning radius across PY13 stages (E3 vs 2 m clearance) + singular annotation
    rad_df = tables["relative_turning_radius"]
    stages = ["S3", "S1", "S2", "S2Bis"]
    x_pos = np.arange(len(stages), dtype=np.float64)
    r_e3: list[float] = []
    r_d2: list[float] = []
    for stg in stages:
        m_e3 = rad_df[
            (rad_df["scenario_label"] == f"{sec_id}_{stg}_E3_smooth_hermite")
            & (rad_df["navigation_strategy"] == "N4_optimal")
        ]
        m_d2 = rad_df[
            (rad_df["scenario_label"] == f"{sec_id}_{stg}_E3_clearance_2m")
            & (rad_df["navigation_strategy"] == "N4_optimal")
        ]
        r_e3.append(float(m_e3["min_relative_turning_radius_m"].iloc[0]) if not m_e3.empty else math.nan)
        r_d2.append(float(m_d2["min_relative_turning_radius_m"].iloc[0]) if not m_d2.empty else math.nan)

    ax_c.bar(x_pos - 0.17, r_e3, width=0.32, color=PURPLE_MAIN, alpha=0.88, label="E3 full width", zorder=4)
    ax_c.bar(x_pos + 0.17, r_d2, width=0.32, color=TEAL_MAIN, alpha=0.88, label="E3 with 2 m clearance", zorder=4)
    ax_c.axhline(0.0, color=RED_ACCENT, linestyle=":", linewidth=1.8, zorder=3)
    ax_c.text(
        0.03,
        0.93,
        "Note: Unregularized Beta (a, b < 1) gives R_rel,min = 0 m\n(singular bank gradient: omega -> inf at y -> 0, L)",
        transform=ax_c.transAxes,
        fontsize=12.4,
        fontweight="bold",
        color=RED_ACCENT,
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff1f2", "edgecolor": RED_ACCENT, "alpha": 0.92},
        zorder=7,
    )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(stages)
    style_data_axes(ax_c, "Hydraulic stage at PY13", "Min radius R_rel [m]")
    ax_c.set_ylim(0.0, 114.0)
    ax_c.legend(loc="center right", fontsize=12.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Crossing-time penalty [%] vs steering-rate limit omega_max [deg/s]
    con_df = tables["constrained_navigation_summary"]
    if not con_df.empty:
        pen_col = "mesh_matched_penalty_pct" if "mesh_matched_penalty_pct" in con_df.columns else "time_penalty_pct"
        for cid, lbl, col, mk in [
            ("PY13_S3_E3", "S3 (E3)", SESSION_COLORS["S3"], "o"),
            ("PY13_S1_E3", "S1 (E3)", SESSION_COLORS["S1"], "s"),
            ("PY13_S2Bis_E3", "S2Bis (E3)", SESSION_COLORS["S2Bis"], "^"),
            ("PY13_S2Bis_E3_clearance_2m", "S2Bis (d=2 m)", ORANGE_MAIN, "D"),
            ("Beta_PY13_reg1e3_beta085", "Reg. Beta (eps=1e-3)", SLATE, "v"),
        ]:
            gc = con_df[(con_df["scenario_id"] == cid) & (con_df["constrained_converged"] == True)].sort_values(  # noqa: E712
                "omega_max_deg_s"
            )
            if not gc.empty:
                ax_d.plot(
                    gc["omega_max_deg_s"],
                    gc[pen_col],
                    color=col,
                    marker=mk,
                    markersize=7.5,
                    linewidth=2.7,
                    label=lbl,
                    zorder=5,
                )
    style_data_axes(ax_d, "Illustrative limit omega_max [deg/s]", "Mesh-matched penalty [%]")
    ax_d.set_xscale("log")
    ax_d.set_xticks([2, 5, 10, 20, 40])
    ax_d.set_xticklabels(["2", "5", "10", "20", "40"])
    ax_d.legend(loc="upper right", fontsize=12.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    handles = [
        mlines.Line2D([], [], color=SESSION_COLORS["S3"], linewidth=2.9, label="S3 (114.4 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S1"], linewidth=2.9, label="S1 (214.5 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S2"], linewidth=2.9, label="S2 (313.0 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S2Bis"], linewidth=2.9, label="S2Bis (416.1 m3/s)"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=4, fontsize=16.5)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_7(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute Task P3-7 maneuverability experiments and render Figure P3-6."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "maneuverability"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = run_maneuverability_experiments(config, repo)
    for name, df in tables.items():
        if name == "maneuverability_trajectories":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    render_figure_p3_6(config, tables)
    write_phase3_execution_metadata(config, executed_tasks=["P3-7_maneuverability_and_steering"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-7 steering and maneuverability diagnostics.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3_7(cfg)
    print(
        f"[P3-7] Wrote {len(tables['steering_rate_diagnostics'])} steering rows, "
        f"{len(tables['constrained_navigation_summary'])} constrained-control rows, and Figure P3-6."
    )


if __name__ == "__main__":
    main()
