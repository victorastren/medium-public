"""Near-bank accessibility, clearance sweeps, depth barriers, and fixed-endpoint domain expansion (Task P3-5)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..adcp.reconstruction import compute_max_abs_shear_generic
from ..diagnostics.kinematics import evaluate_trajectory_kinematics
from ..flows.empirical import RestrictedLongitudinalFlow
from ..flows.longitudinal import LongitudinalAs2DFlow
from ..results import NavigationStatus
from ..solvers.direct_control import (
    integrate_continuous_control_feasibility,
    solve_direct_control_2d,
)
from ..solvers.longitudinal import (
    endpoint_residual,
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository
from .schemas import build_trajectory_dataframe


def _find_empirical_boundary_onset_boat_speed(flow: Any) -> float:
    """Find critical boat speed V_ba above which optimal crossing is regular rather than boundary-assisted."""
    u_min = float(flow.min_velocity())
    u_mean = float(flow.mean_velocity())
    if u_mean <= 1e-9:
        return 0.0

    def _lim_drift(V_val: float) -> float:
        dimless = flow.dimensionless(V_val)
        w_min = dimless.min_velocity()
        if w_min >= 1.0 - 1e-11:
            return 1.0
        q_max = 1.0 / (1.0 - w_min)
        return endpoint_residual(dimless, q=q_max, q_max_pos=q_max, w_min=w_min)

    v_lo = max(u_min + 1e-3, 0.25 * u_mean)
    v_hi = max(3.5 * u_mean, u_min + 2.0)
    try:
        f_lo = _lim_drift(v_lo)
        f_hi = _lim_drift(v_hi)
        if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo > 0.0 > f_hi:
            return float(brentq(_lim_drift, v_lo, v_hi, xtol=1e-8, rtol=1e-8))
    except Exception:
        pass
    return math.nan


def run_accessibility_experiments(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> dict[str, pd.DataFrame]:
    """Execute Task P3-5: near-bank continuations, clearance sweep, minimum-depth sweep, and fixed-endpoint expansion."""
    sections = [str(config.reference["section"]), str(config.reference["secondary_section"])]
    stages = [str(s) for s in config.empirical["all_stable_stages"]]
    V_ref = float(config.reference["boat_speed_m_s"])
    clearances = [float(d) for d in config.accessibility["bank_clearances_m"]]
    min_depths = [float(h) for h in config.accessibility["minimum_depths_m"]]
    p_exps = [float(p) for p in config.accessibility["bank_continuation_exponents"]]

    cont_rows: list[dict[str, Any]] = []
    clear_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    reach_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    fixed_ep_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    cont_ids = (
        ["E1_linear_bank_zero"]
        + [f"E2_power_p{p:.2f}" for p in p_exps]
        + ["E3_smooth_hermite"]
    )

    # 8.1 Alternative full-width velocity continuations (identical endpoints A=(0,0), B=(0,L_wet))
    for sec_id in sections:
        for stg_id in stages:
            for cid in cont_ids:
                scen = repo.get_scenario(sec_id, stg_id, cid)
                fl = scen.flow
                L = scen.wetted_width_m
                r_str = solve_straight_trajectory(fl, L, V_ref, n_samples=501)
                r_cst = solve_constant_heading_longitudinal(fl, L, V_ref, n_samples=501)
                r_opt = solve_optimal_longitudinal(
                    fl, L, V_ref, n_samples=501, include_junction_samples=True
                )
                v_ba = _find_empirical_boundary_onset_boat_speed(fl)
                up_dist = (
                    float(r_opt.metadata.get("upstream_bank_distance_m", 0.0))
                    if r_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                    else (0.0 if r_opt.success else math.nan)
                )
                up_time = (
                    float(r_opt.metadata.get("upstream_bank_time_s", 0.0))
                    if r_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                    else (0.0 if r_opt.success else math.nan)
                )

                cont_rows.append(
                    {
                        "section_id": sec_id,
                        "hydraulic_stage": stg_id,
                        "continuation_id": cid,
                        "family": scen.family,
                        "wetted_width_m": L,
                        "boat_speed_m_s": V_ref,
                        "mean_current_m_s": fl.mean_velocity(),
                        "max_current_m_s": fl.max_velocity(),
                        "min_current_m_s": fl.min_velocity(),
                        "max_near_bank_gradient_s_inv": compute_max_abs_shear_generic(fl),
                        "right_bank_gradient_s_inv": abs(float(fl.derivative(0.0))),
                        "left_bank_gradient_s_inv": abs(float(fl.derivative(L))),
                        "boundary_onset_boat_speed_m_s": v_ba,
                        "straight_time_s": r_str.crossing_time if r_str.success else math.nan,
                        "constant_heading_time_s": r_cst.crossing_time if r_cst.success else math.nan,
                        "optimal_status": r_opt.status.value,
                        "optimal_time_s": r_opt.crossing_time if r_opt.success else math.nan,
                        "normalized_time": r_opt.normalized_time if r_opt.success else math.nan,
                        "upstream_compensation_distance_m": up_dist,
                        "upstream_compensation_time_s": up_time,
                        "max_longitudinal_excursion_m": float(np.max(np.abs(r_opt.x))) if (r_opt.success and r_opt.x.size > 0) else math.nan,
                        "theta_start_deg": math.degrees(float(r_opt.heading[0])) if (r_opt.success and r_opt.heading.size > 0) else math.nan,
                        "theta_end_deg": math.degrees(float(r_opt.heading[-1])) if (r_opt.success and r_opt.heading.size > 0) else math.nan,
                    }
                )

    # 8.2 Minimum bank clearance sweep d in {0, 0.25, 0.5, 1, 2, 3, 4, 6, 8} m on E3
    for sec_id in sections:
        for stg_id in stages:
            e3_scen = repo.get_scenario(sec_id, stg_id, "E3_smooth_hermite")
            L_wet = e3_scen.wetted_width_m
            for d_val in clearances:
                if d_val == 0.0:
                    fl_d = e3_scen.flow
                    y0, y1 = 0.0, L_wet
                else:
                    if 2.0 * d_val >= L_wet - 5.0:
                        continue
                    y0 = float(d_val)
                    y1 = L_wet - float(d_val)
                    fl_d = RestrictedLongitudinalFlow(e3_scen.flow, y_min=y0, y_max=y1)

                L_d = y1 - y0
                u_min_d = fl_d.min_velocity()
                u_mean_d = fl_d.mean_velocity()
                u_max_d = fl_d.max_velocity()
                exact_reachable = bool(u_min_d < V_ref - 1e-14)

                r_str = solve_straight_trajectory(fl_d, L_d, V_ref, n_samples=501)
                r_cst = solve_constant_heading_longitudinal(fl_d, L_d, V_ref, n_samples=501)
                r_opt = solve_optimal_longitudinal(
                    fl_d, L_d, V_ref, n_samples=501, include_junction_samples=True
                )

                up_dist = (
                    float(r_opt.metadata.get("upstream_bank_distance_m", 0.0))
                    if r_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                    else (0.0 if r_opt.success else math.nan)
                )
                up_time = (
                    float(r_opt.metadata.get("upstream_bank_time_s", 0.0))
                    if r_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                    else (0.0 if r_opt.success else math.nan)
                )

                rec_clear = {
                    "section_id": sec_id,
                    "hydraulic_stage": stg_id,
                    "clearance_m": d_val,
                    "wetted_width_m": L_wet,
                    "domain_y_min_m": y0,
                    "domain_y_max_m": y1,
                    "navigable_width_m": L_d,
                    "boat_speed_m_s": V_ref,
                    "mean_current_m_s": u_mean_d,
                    "min_accessible_current_m_s": u_min_d,
                    "max_accessible_current_m_s": u_max_d,
                    "theoretical_positive_current_reachable": exact_reachable,
                    "straight_feasible": r_str.success,
                    "straight_time_s": r_str.crossing_time if r_str.success else math.nan,
                    "constant_heading_feasible": r_cst.success,
                    "constant_heading_time_s": r_cst.crossing_time if r_cst.success else math.nan,
                    "optimal_status": r_opt.status.value,
                    "optimal_reachable": r_opt.success,
                    "optimal_time_s": r_opt.crossing_time if r_opt.success else math.nan,
                    "domain_normalized_time_tau_d": r_opt.normalized_time if r_opt.success else math.nan,
                    "upstream_compensation_distance_m": up_dist,
                    "upstream_compensation_time_s": up_time,
                    "optimality_gap": r_opt.optimality_gap if r_opt.optimality_gap is not None else math.nan,
                }
                clear_rows.append(rec_clear)
                reach_rows.append(
                    {
                        "constraint_type": "bank_clearance",
                        "constraint_value": d_val,
                        "constraint_unit": "m",
                        **rec_clear,
                    }
                )

                # Save PY13 S2Bis and S2 trajectories across representative clearances for Figure P3-4 & A3
                if (
                    sec_id == config.reference["section"]
                    and stg_id in ("S2Bis", "S2", "S1")
                    and d_val in (0.0, 0.5, 1.0, 2.0, 4.0, 6.0)
                    and r_opt.success
                ):
                    krep = evaluate_trajectory_kinematics(r_opt, fl_d, boat_speed=V_ref, river_width=L_d)
                    traj_frames.append(
                        build_trajectory_dataframe(
                            f"accessibility_{sec_id}_{stg_id}_clearance_{d_val:.2f}m",
                            r_opt,
                            navigable_width_m=L_d,
                            boat_speed_m_s=V_ref,
                            domain_y_min_m=y0,
                            physical_width_m=L_wet,
                            steering_rate_rad_s=krep.steering_rate_rad_s,
                            relative_turning_radius_m=krep.relative_turning_radius_m,
                            ground_acceleration_m_s2=krep.ground_acceleration_m_s2,
                            ground_curvature_m_inv=krep.ground_curvature_m_inv,
                            segment_types=krep.segment_types,
                        )
                    )

    # 8.3 Minimum water-depth constraints h_min in {0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5} m
    for sec_id in sections:
        for stg_id in stages:
            e3_scen = repo.get_scenario(sec_id, stg_id, "E3_smooth_hermite")
            L_wet = e3_scen.wetted_width_m
            for h_min in min_depths:
                comps = repo.compute_depth_components(sec_id, stg_id, h_min)
                n_comps = len(comps)
                for c in comps:
                    comp_rows.append(
                        {
                            "section_id": sec_id,
                            "hydraulic_stage": stg_id,
                            "h_min_m": h_min,
                            "n_total_components": n_comps,
                            "component_index": c.component_index,
                            "y_min_m": c.y_min_m,
                            "y_max_m": c.y_max_m,
                            "width_m": c.width_m,
                            "width_fraction_of_wetted": c.width_m / L_wet,
                            "is_selected_primary": c.is_selected_primary,
                        }
                    )

                primary = next((c for c in comps if c.is_selected_primary), None)
                if primary is None or primary.width_m <= 5.0:
                    depth_rows.append(
                        {
                            "section_id": sec_id,
                            "hydraulic_stage": stg_id,
                            "h_min_m": h_min,
                            "n_connected_components": n_comps,
                            "is_single_connected_interval": False,
                            "wetted_width_m": L_wet,
                            "domain_y_min_m": math.nan,
                            "domain_y_max_m": math.nan,
                            "navigable_width_m": 0.0 if primary is None else primary.width_m,
                            "boat_speed_m_s": V_ref,
                            "mean_current_m_s": math.nan,
                            "min_accessible_current_m_s": math.nan,
                            "max_accessible_current_m_s": math.nan,
                            "optimal_status": "inaccessible_shallow_barrier",
                            "optimal_reachable": False,
                            "optimal_time_s": math.nan,
                            "domain_normalized_time_tau_d": math.nan,
                            "upstream_compensation_distance_m": math.nan,
                        }
                    )
                    continue

                fl_h = RestrictedLongitudinalFlow(
                    e3_scen.flow, y_min=primary.y_min_m, y_max=primary.y_max_m
                )
                L_h = primary.width_m
                r_opt = solve_optimal_longitudinal(
                    fl_h, L_h, V_ref, n_samples=501, include_junction_samples=True
                )
                r_str = solve_straight_trajectory(fl_h, L_h, V_ref, n_samples=201)
                r_cst = solve_constant_heading_longitudinal(fl_h, L_h, V_ref, n_samples=201)
                up_dist = (
                    float(r_opt.metadata.get("upstream_bank_distance_m", 0.0))
                    if r_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                    else (0.0 if r_opt.success else math.nan)
                )

                rec_depth = {
                    "section_id": sec_id,
                    "hydraulic_stage": stg_id,
                    "h_min_m": h_min,
                    "n_connected_components": n_comps,
                    "is_single_connected_interval": (n_comps == 1),
                    "wetted_width_m": L_wet,
                    "domain_y_min_m": primary.y_min_m,
                    "domain_y_max_m": primary.y_max_m,
                    "navigable_width_m": L_h,
                    "effective_right_clearance_m": primary.y_min_m,
                    "effective_left_clearance_m": L_wet - primary.y_max_m,
                    "boat_speed_m_s": V_ref,
                    "mean_current_m_s": fl_h.mean_velocity(),
                    "min_accessible_current_m_s": fl_h.min_velocity(),
                    "max_accessible_current_m_s": fl_h.max_velocity(),
                    "straight_feasible": r_str.success,
                    "constant_heading_feasible": r_cst.success,
                    "optimal_status": r_opt.status.value,
                    "optimal_reachable": r_opt.success,
                    "optimal_time_s": r_opt.crossing_time if r_opt.success else math.nan,
                    "domain_normalized_time_tau_d": r_opt.normalized_time if r_opt.success else math.nan,
                    "upstream_compensation_distance_m": up_dist,
                }
                depth_rows.append(rec_depth)
                reach_rows.append(
                    {
                        "constraint_type": "minimum_depth",
                        "constraint_value": h_min,
                        "constraint_unit": "m",
                        "section_id": sec_id,
                        "hydraulic_stage": stg_id,
                        "clearance_m": math.nan,
                        "wetted_width_m": L_wet,
                        "domain_y_min_m": primary.y_min_m,
                        "domain_y_max_m": primary.y_max_m,
                        "navigable_width_m": L_h,
                        "boat_speed_m_s": V_ref,
                        "mean_current_m_s": fl_h.mean_velocity(),
                        "min_accessible_current_m_s": fl_h.min_velocity(),
                        "max_accessible_current_m_s": fl_h.max_velocity(),
                        "theoretical_positive_current_reachable": bool(fl_h.min_velocity() < V_ref - 1e-14),
                        "straight_feasible": r_str.success,
                        "straight_time_s": r_str.crossing_time if r_str.success else math.nan,
                        "constant_heading_feasible": r_cst.success,
                        "constant_heading_time_s": r_cst.crossing_time if r_cst.success else math.nan,
                        "optimal_status": r_opt.status.value,
                        "optimal_reachable": r_opt.success,
                        "optimal_time_s": r_opt.crossing_time if r_opt.success else math.nan,
                        "domain_normalized_time_tau_d": r_opt.normalized_time if r_opt.success else math.nan,
                        "upstream_compensation_distance_m": up_dist,
                        "upstream_compensation_time_s": float(r_opt.metadata.get("upstream_bank_time_s", 0.0))
                        if r_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                        else (0.0 if r_opt.success else math.nan),
                        "optimality_gap": r_opt.optimality_gap if r_opt.optimality_gap is not None else math.nan,
                    }
                )

    # 8.5 Optional high-value fixed-endpoint accessibility experiment:
    # Endpoints fixed at A = (0, 0.1 L), B = (0, 0.9 L); compare restricted [0.1 L, 0.9 L] vs full [0, L]
    if bool(config.accessibility.get("run_fixed_endpoint_accessibility", False)):
        n_mesh = 80 if config.mode == "quick" else 140
        for stg_id in ["S3", "S1", "S2", "S2Bis"]:
            e3_scen = repo.get_scenario(str(config.reference["section"]), stg_id, "E3_smooth_hermite")
            L_wet = e3_scen.wetted_width_m
            y_a_fix = 0.10 * L_wet
            y_b_fix = 0.90 * L_wet
            dimless_fl = LongitudinalAs2DFlow(e3_scen.flow).as_dimensionless(L_wet, V_ref)

            # Restricted domain [0.1 L, 0.9 L]: certified longitudinal solver + direct collocation check
            fl_sub = RestrictedLongitudinalFlow(e3_scen.flow, y_min=y_a_fix, y_max=y_b_fix)
            res_restr_1d = solve_optimal_longitudinal(fl_sub, fl_sub.river_width, V_ref)

            res_restr_dc = solve_direct_control_2d(
                e3_scen.flow,
                L_wet,
                V_ref,
                start=(0.0, y_a_fix),
                destination=(0.0, y_b_fix),
                y_bounds_m=(y_a_fix, y_b_fix),
                n_intervals=n_mesh,
            )
            restr_ode_err_m = math.nan
            restr_ode_viol_m = math.nan
            if res_restr_dc.success and res_restr_dc.time.size >= 2:
                tr_u, ur_idx = np.unique(res_restr_dc.time, return_index=True)
                sr_sched = (tr_u / max(float(tr_u[-1]), 1e-12)) if tr_u[-1] > 0 else np.linspace(0.0, 1.0, tr_u.size)
                chk_r = integrate_continuous_control_feasibility(
                    dimless_fl,
                    0.0,
                    y_a_fix / L_wet,
                    0.0,
                    y_b_fix / L_wet,
                    res_restr_dc.normalized_time,
                    sr_sched,
                    res_restr_dc.heading[ur_idx],
                )
                restr_ode_err_m = float(chk_r["ode_endpoint_error_dimless"]) * L_wet
                min_yr = float(chk_r["ode_min_Y"]) * L_wet
                max_yr = float(chk_r["ode_max_Y"]) * L_wet
                restr_ode_viol_m = max(0.0, y_a_fix - min_yr, max_yr - y_b_fix)

            # Extended domain [0, L]: boat may dip outside [0.1 L, 0.9 L] into near-bank weak current!
            # Seed with a bank-excursion initial guess so nonmonotonic detour to y -> 0 is explored
            s_seed = np.linspace(0.0, 1.0, n_mesh + 1, dtype=np.float64)
            # Build custom excursion seed dipping to y = 0.01 L, traveling upstream, then crossing to 0.9 L
            y_dip = np.where(
                s_seed < 0.15,
                y_a_fix * (1.0 - s_seed / 0.15) + 0.005 * L_wet,
                np.where(
                    s_seed < 0.45,
                    0.005 * L_wet,
                    0.005 * L_wet + (y_b_fix - 0.005 * L_wet) * ((s_seed - 0.45) / 0.55),
                ),
            )
            x_dip = np.where(
                s_seed < 0.45,
                -0.45 * L_wet * (s_seed / 0.45),
                -0.45 * L_wet * (1.0 - (s_seed - 0.45) / 0.55),
            )
            t_dip = s_seed * (2.2 * L_wet / V_ref)
            dip_seed = solve_optimal_longitudinal(e3_scen.flow, L_wet, V_ref)
            dip_seed_custom = dip_seed.resample(n_mesh + 1)
            dip_seed_custom.x[:] = x_dip
            dip_seed_custom.y[:] = y_dip
            dip_seed_custom.time[:] = t_dip

            seeds_ext = [s for s in (res_restr_dc, dip_seed_custom) if s.success]
            res_ext_dc = solve_direct_control_2d(
                e3_scen.flow,
                L_wet,
                V_ref,
                start=(0.0, y_a_fix),
                destination=(0.0, y_b_fix),
                y_bounds_m=(0.0, L_wet),
                n_intervals=n_mesh,
                seed_results=seeds_ext,
            )
            ext_ode_err_m = math.nan
            ext_ode_min_y_m = math.nan
            ext_ode_max_y_m = math.nan
            ext_ode_viol_m = math.nan
            if res_ext_dc.success and res_ext_dc.time.size >= 2:
                te_u, ue_idx = np.unique(res_ext_dc.time, return_index=True)
                se_sched = (te_u / max(float(te_u[-1]), 1e-12)) if te_u[-1] > 0 else np.linspace(0.0, 1.0, te_u.size)
                chk_e = integrate_continuous_control_feasibility(
                    dimless_fl,
                    0.0,
                    y_a_fix / L_wet,
                    0.0,
                    y_b_fix / L_wet,
                    res_ext_dc.normalized_time,
                    se_sched,
                    res_ext_dc.heading[ue_idx],
                )
                ext_ode_err_m = float(chk_e["ode_endpoint_error_dimless"]) * L_wet
                ext_ode_min_y_m = float(chk_e["ode_min_Y"]) * L_wet
                ext_ode_max_y_m = float(chk_e["ode_max_Y"]) * L_wet
                ext_ode_viol_m = max(0.0, -ext_ode_min_y_m, ext_ode_max_y_m - L_wet)

            t_r1d = res_restr_1d.crossing_time if res_restr_1d.success else math.inf
            t_rdc = res_restr_dc.crossing_time if res_restr_dc.success else math.inf
            t_edc = res_ext_dc.crossing_time if res_ext_dc.success else math.inf

            fixed_ep_rows.append(
                {
                    "section_id": str(config.reference["section"]),
                    "hydraulic_stage": stg_id,
                    "boat_speed_m_s": V_ref,
                    "wetted_width_m": L_wet,
                    "fixed_y_start_m": y_a_fix,
                    "fixed_y_dest_m": y_b_fix,
                    "n_collocation_intervals": n_mesh,
                    "restricted_1d_status": res_restr_1d.status.value,
                    "restricted_1d_time_s": res_restr_1d.crossing_time if res_restr_1d.success else math.nan,
                    "restricted_dc_reachable": res_restr_dc.success,
                    "restricted_dc_time_s": res_restr_dc.crossing_time if res_restr_dc.success else math.nan,
                    "restricted_dc_ode_endpoint_error_m": restr_ode_err_m,
                    "restricted_dc_domain_violation_m": restr_ode_viol_m,
                    "extended_dc_reachable": res_ext_dc.success,
                    "extended_dc_time_s": res_ext_dc.crossing_time if res_ext_dc.success else math.nan,
                    "extended_min_y_visited_m": float(np.min(res_ext_dc.y)) if res_ext_dc.success else math.nan,
                    "extended_max_y_visited_m": float(np.max(res_ext_dc.y)) if res_ext_dc.success else math.nan,
                    "extended_dc_ode_endpoint_error_m": ext_ode_err_m,
                    "extended_dc_ode_min_y_m": ext_ode_min_y_m,
                    "extended_dc_ode_max_y_m": ext_ode_max_y_m,
                    "extended_dc_domain_violation_m": ext_ode_viol_m,
                    "extended_dc_continuous_feasible": bool(
                        math.isfinite(ext_ode_err_m) and ext_ode_err_m <= 0.15 and ext_ode_viol_m <= 0.05
                    ),
                    "uses_nonmonotonic_bank_excursion": bool(
                        res_ext_dc.success and (float(np.min(res_ext_dc.y)) < y_a_fix - 0.5)
                    ),
                    "domain_monotonicity_verified": bool(t_edc <= min(t_r1d, t_rdc) + 0.15),
                }
            )

    out_dict: dict[str, pd.DataFrame] = {
        "near_bank_continuation_sensitivity": pd.DataFrame(cont_rows),
        "bank_clearance_sweep": pd.DataFrame(clear_rows),
        "minimum_depth_sweep": pd.DataFrame(depth_rows),
        "navigable_domain_reachability": pd.DataFrame(reach_rows),
        "accessible_domain_components": pd.DataFrame(comp_rows),
        "accessibility_trajectories": pd.concat(traj_frames, ignore_index=True) if traj_frames else pd.DataFrame(),
    }
    if fixed_ep_rows:
        out_dict["fixed_endpoint_accessibility"] = pd.DataFrame(fixed_ep_rows)
    return out_dict

