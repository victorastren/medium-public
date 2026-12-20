"""Empirical velocity-profile uncertainty propagation via chronological block bootstrap (Task P3-6)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.special import roots_legendre

from ..adcp.data_models import save_parquet
from ..adcp.reconstruction import build_full_width_knots
from ..diagnostics.trajectory_comparison import _extract_single_valued_curved_xy
from ..diagnostics.uncertainty import summarize_conditional_crossing_times
from ..flows.empirical import EmpiricalLongitudinalFlow
from ..models import CriticalPeakClassification
from ..results import NavigationStatus
from ..solvers.longitudinal import (
    _extract_profile_alpha_knots,
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
)
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository

_GL16_X, _GL16_W = roots_legendre(16)


def fast_straight_crossing_time_empirical(
    flow: EmpiricalLongitudinalFlow,
    boat_speed: float,
) -> tuple[bool, str, float]:
    """Fast knot-subdivided 16-pt Gauss-Legendre straight-crossing time for empirical PCHIP profiles."""
    u_max_abs = max(abs(flow.max_velocity()), abs(flow.min_velocity()))
    w_max = u_max_abs / boat_speed
    if w_max > 1.0 + 1e-14:
        return (False, NavigationStatus.UNREACHABLE.value, math.nan)
    if abs(w_max - 1.0) <= 1e-13:
        pcls = flow.critical_peak_classification()
        if pcls in (
            CriticalPeakClassification.CONSTANT_PLATEAU,
            CriticalPeakClassification.SMOOTH_EXPONENT_GE_2,
        ):
            return (False, NavigationStatus.UNREACHABLE.value, math.nan)

    L = flow.river_width
    dimless = flow.dimensionless(boat_speed)
    parts: list[NDArray[np.float64]] = [
        np.linspace(0.0, math.pi, 161, dtype=np.float64),
        _extract_profile_alpha_knots(flow),
    ]
    # Add geometric refinement near peak if w_max > 0.90
    if w_max > 0.90:
        yk = flow.knots_y
        uk = np.abs(flow.knots_velocity)
        y_pk = float(yk[int(np.argmax(uk))]) / L
        alpha_pk = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, y_pk))))
        sig = max(1e-6, math.sqrt(max(1e-15, 1.0 - w_max)))
        offs = np.geomspace(max(1e-7, 0.05 * sig), 0.25, 24)
        loc = np.concatenate([alpha_pk - offs[::-1], [alpha_pk], alpha_pk + offs])
        parts.append(loc[(loc >= 0.0) & (loc <= math.pi)])

    alpha_grid = np.unique(np.concatenate(parts))
    half_h = 0.5 * np.diff(alpha_grid)[:, None]
    mid = 0.5 * (alpha_grid[:-1] + alpha_grid[1:])[:, None]
    alpha_pts = mid + half_h * _GL16_X[None, :]
    sh = np.sin(0.5 * alpha_pts)
    ch = np.cos(0.5 * alpha_pts)
    w_pts = np.asarray(dimless.velocity_barycentric(sh * sh, ch * ch), dtype=np.float64)
    one_minus_w2 = (1.0 - w_pts) * (1.0 + w_pts)
    if np.any(one_minus_w2 <= 0.0):
        return (False, NavigationStatus.UNREACHABLE.value, math.nan)
    integrand = (sh * ch) / np.sqrt(one_minus_w2)
    tau_str = float(np.dot(half_h[:, 0], integrand @ _GL16_W))
    return (True, NavigationStatus.FEASIBLE_STRAIGHT.value, tau_str * (L / boat_speed))


def prepare_bootstrap_empirical_profile(
    y_supp_ref: NDArray[np.float64],
    u_supp_rep: NDArray[np.float64],
    *,
    reconstruction_id: str,
    wetted_width_m: float,
    max_missing_bins: int = 2,
    max_interior_gap_m: float = 2.5,
) -> tuple[EmpiricalLongitudinalFlow | None, str, int]:
    """Validate coverage on fixed reference domain and construct E0 or E3 empirical interpolant (Section 9.2).

    Flags replicates lacking boundary support at `y_a` or `y_b` or exceeding missing-bin thresholds,
    never replacing missing velocities with zeros or extrapolating across wide interior gaps.
    """
    finite_mask = np.isfinite(u_supp_rep)
    n_missing = int(np.sum(~finite_mask))
    if not finite_mask[0] or not finite_mask[-1]:
        return (None, "missing_reference_domain_endpoint", n_missing)
    if n_missing > max_missing_bins:
        return (None, f"too_many_missing_supported_bins_{n_missing}", n_missing)

    y_valid = y_supp_ref[finite_mask]
    u_valid = u_supp_rep[finite_mask]
    if y_valid.size < 4:
        return (None, "insufficient_valid_knots", n_missing)
    if float(np.max(np.diff(y_valid))) > max_interior_gap_m:
        return (None, "excessive_interior_observation_gap", n_missing)

    if reconstruction_id == "E0_measured_only":
        y_a = float(y_supp_ref[0])
        return (
            EmpiricalLongitudinalFlow(y_valid - y_a, u_valid, interpolation="pchip"),
            "valid",
            n_missing,
        )
    if reconstruction_id == "E3_smooth_hermite":
        yk, uk, _ = build_full_width_knots(y_valid, u_valid, wetted_width_m, mode="hermite")
        return (
            EmpiricalLongitudinalFlow(yk, uk, interpolation="pchip"),
            "valid",
            n_missing,
        )
    raise ValueError(f"Unsupported bootstrap reconstruction_id '{reconstruction_id}'.")


def run_uncertainty_propagation_experiments(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Execute Task P3-6 bootstrap uncertainty propagation, fixed-policy arrival errors, and geometry sensitivity."""
    sec_id = str(config.reference["section"])
    stages = [str(s) for s in config.empirical["principal_stages"]]
    recons = ["E0_measured_only", "E3_smooth_hermite"]
    V_ref = float(config.reference["boat_speed_m_s"])
    sens_speeds = [float(v) for v in config.uncertainty["sensitivity_boat_speeds_m_s"]]
    block_sizes = [int(b) for b in config.uncertainty["bootstrap_block_sizes"]]
    primary_block = int(config.uncertainty["primary_block_size"])
    n_rep = config.effective_bootstrap_replicates()
    n_traj_rep = config.effective_trajectory_replicates()
    tols_m = [float(t) for t in config.uncertainty["arrival_tolerances_m"]]

    if config.mode == "quick":
        block_sizes = [primary_block]
        sens_speeds = [1.4, 1.6]

    replicate_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    time_stat_rows: list[dict[str, Any]] = []
    reach_stat_rows: list[dict[str, Any]] = []
    ba_stat_rows: list[dict[str, Any]] = []
    traj_quant_rows: list[dict[str, Any]] = []
    fixed_policy_rows: list[dict[str, Any]] = []
    pilot_quad_max_diff_s = 0.0

    source_provenance: dict[str, str] = {}

    for blk in block_sizes:
        for stg_id in stages:
            y_centers, well_mask, boot_ux, src_tag = repo.load_bootstrap_replicates(
                sec_id, stg_id, block_size=blk, n_replicates=n_rep
            )
            source_provenance[f"{sec_id}_{stg_id}_block{blk}"] = src_tag
            y_supp_ref = y_centers[well_mask]
            bgeom = repo.bank_geometries[(sec_id, stg_id)]
            L_wet = bgeom.wetted_width_m

            # Speeds to evaluate for this (block_size, stage)
            speeds_for_group = [V_ref]
            if blk == primary_block and stg_id in ("S1", "S2"):
                speeds_for_group.extend(sens_speeds)

            for rec_id in recons:
                ref_scen = repo.get_scenario(sec_id, stg_id, rec_id)
                L_dom = ref_scen.navigable_width_m

                # Build all N_boot EmpiricalLongitudinalFlow objects once across speeds!
                flows_k: list[EmpiricalLongitudinalFlow | None] = []
                for k in range(n_rep):
                    u_supp_k = boot_ux[k, well_mask]
                    fl_k, reason_k, n_miss_k = prepare_bootstrap_empirical_profile(
                        y_supp_ref,
                        u_supp_k,
                        reconstruction_id=rec_id,
                        wetted_width_m=L_wet,
                    )
                    flows_k.append(fl_k)
                    if fl_k is None:
                        invalid_rows.append(
                            {
                                "section_id": sec_id,
                                "hydraulic_stage": stg_id,
                                "reconstruction_id": rec_id,
                                "block_size": blk,
                                "replicate_id": k,
                                "invalid_reason": reason_k,
                                "n_missing_supported_bins": n_miss_k,
                            }
                        )

                # Pilot verification (10 replicates) comparing fast_panel_quad against adaptive scipy.integrate.quad
                if blk == primary_block and stg_id == "S1" and rec_id == "E3_smooth_hermite":
                    checked = 0
                    for fl_chk in flows_k:
                        if fl_chk is not None and checked < 10:
                            r_fast = solve_optimal_longitudinal(
                                fl_chk, L_dom, V_ref, scalar_only=True, fast_panel_quad=True
                            )
                            r_quad = solve_optimal_longitudinal(
                                fl_chk, L_dom, V_ref, scalar_only=True, fast_panel_quad=False
                            )
                            if r_fast.success and r_quad.success:
                                pilot_quad_max_diff_s = max(
                                    pilot_quad_max_diff_s,
                                    abs(r_fast.crossing_time - r_quad.crossing_time),
                                )
                            checked += 1

                for V in speeds_for_group:
                    is_principal_case = (blk == primary_block) and (abs(V - V_ref) <= 1e-9)

                    # Reference planned trajectory for Experiment B (fixed navigation policy, Section 9.8)
                    ref_opt = solve_optimal_longitudinal(
                        ref_scen.flow,
                        L_dom,
                        V,
                        n_samples=601,
                        include_junction_samples=True,
                    )
                    ref_t_u: NDArray[np.float64] = np.empty(0, dtype=np.float64)
                    ref_y_u: NDArray[np.float64] = np.empty(0, dtype=np.float64)
                    ref_ubar_u: NDArray[np.float64] = np.empty(0, dtype=np.float64)
                    ref_dt_u: NDArray[np.float64] = np.empty(0, dtype=np.float64)
                    if ref_opt.success:
                        ref_t_u, u_idx = np.unique(ref_opt.time, return_index=True)
                        ref_y_u = ref_opt.y[u_idx]
                        ref_ubar_u = np.asarray(ref_scen.flow.velocity(ref_y_u), dtype=np.float64)
                        ref_dt_u = np.diff(ref_t_u)

                    str_times = np.full(n_rep, math.nan, dtype=np.float64)
                    str_statuses: list[str] = []
                    cst_times = np.full(n_rep, math.nan, dtype=np.float64)
                    cst_statuses: list[str] = []
                    opt_times = np.full(n_rep, math.nan, dtype=np.float64)
                    opt_statuses: list[str] = []
                    ba_times_list: list[float] = []
                    ba_dists_list: list[float] = []
                    fixed_arr_errs: list[float] = []

                    # Common transverse grid for trajectory quantile reconstruction (Section 9.7)
                    y_q_grid = np.linspace(0.0, L_dom, 201, dtype=np.float64)
                    x_curves_all: list[NDArray[np.float64]] = []
                    x_curves_reg: list[NDArray[np.float64]] = []
                    x_curves_ba: list[NDArray[np.float64]] = []
                    n_traj_done = 0

                    for k, fl_k in enumerate(flows_k):
                        if fl_k is None:
                            str_statuses.append("invalid_replicate")
                            cst_statuses.append("invalid_replicate")
                            opt_statuses.append("invalid_replicate")
                            continue

                        u_mean_k = fl_k.mean_velocity()
                        u_max_k = fl_k.max_velocity()
                        u_min_k = fl_k.min_velocity()

                        # Strategy N2: Straight
                        s_ok, s_stat, s_t = fast_straight_crossing_time_empirical(fl_k, V)
                        str_times[k] = s_t
                        str_statuses.append(s_stat)

                        # Strategy N3: Constant heading
                        if abs(u_mean_k) < V - 1e-15:
                            c_t = L_dom / math.sqrt(V * V - u_mean_k * u_mean_k)
                            c_stat = NavigationStatus.FEASIBLE_CONSTANT_HEADING.value
                            cst_times[k] = c_t
                        else:
                            c_t = math.nan
                            c_stat = NavigationStatus.UNREACHABLE.value
                        cst_statuses.append(c_stat)

                        # Strategy N4: Optimal longitudinal (reconstruct full trajectory for first n_traj_rep in principal case)
                        want_traj = is_principal_case and (n_traj_done < n_traj_rep)
                        res_opt_k = solve_optimal_longitudinal(
                            fl_k,
                            L_dom,
                            V,
                            n_samples=401,
                            scalar_only=(not want_traj),
                            include_junction_samples=want_traj,
                            fast_panel_quad=True,
                        )
                        o_stat = res_opt_k.status.value
                        o_t = res_opt_k.crossing_time if res_opt_k.success else math.nan
                        opt_times[k] = o_t
                        opt_statuses.append(o_stat)

                        b_time_k = 0.0
                        b_dist_k = 0.0
                        if res_opt_k.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
                            b_time_k = float(res_opt_k.metadata.get("upstream_bank_time_s", 0.0))
                            b_dist_k = float(res_opt_k.metadata.get("upstream_bank_distance_m", 0.0))
                            ba_times_list.append(b_time_k)
                            ba_dists_list.append(b_dist_k)
                        elif res_opt_k.success:
                            ba_times_list.append(0.0)
                            ba_dists_list.append(0.0)

                        if want_traj and res_opt_k.success:
                            yc_k, xc_k = _extract_single_valued_curved_xy(res_opt_k)
                            if yc_k.size >= 2:
                                x_interp = np.interp(y_q_grid, yc_k, xc_k)
                                x_curves_all.append(x_interp)
                                if res_opt_k.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
                                    x_curves_ba.append(x_interp)
                                else:
                                    x_curves_reg.append(x_interp)
                                n_traj_done += 1

                        # Experiment B: Fixed reference heading policy arrival error (Section 9.8)
                        arr_err_k = math.nan
                        if ref_opt.success and ref_t_u.size >= 2:
                            uk_on_ref = np.asarray(fl_k.velocity(ref_y_u), dtype=np.float64)
                            du_k = uk_on_ref - ref_ubar_u
                            arr_err_k = float(np.sum(0.5 * (du_k[:-1] + du_k[1:]) * ref_dt_u))
                            fixed_arr_errs.append(arr_err_k)

                        replicate_rows.append(
                            {
                                "section_id": sec_id,
                                "hydraulic_stage": stg_id,
                                "reconstruction_id": rec_id,
                                "block_size": blk,
                                "boat_speed_m_s": V,
                                "replicate_id": k,
                                "mean_current_m_s": u_mean_k,
                                "min_current_m_s": u_min_k,
                                "max_current_m_s": u_max_k,
                                "straight_status": s_stat,
                                "straight_time_s": s_t,
                                "constant_heading_status": c_stat,
                                "constant_heading_time_s": c_t,
                                "optimal_status": o_stat,
                                "optimal_time_s": o_t,
                                "boundary_segment_time_s": b_time_k if res_opt_k.success else math.nan,
                                "boundary_segment_length_m": b_dist_k if res_opt_k.success else math.nan,
                                "multiplier_q": res_opt_k.multiplier if res_opt_k.multiplier is not None else math.nan,
                                "optimality_gap": res_opt_k.optimality_gap if res_opt_k.optimality_gap is not None else math.nan,
                                "fixed_policy_arrival_error_m": arr_err_k,
                            }
                        )

                    # Summarize crossing times per strategy (explicitly conditional on reachability!)
                    for strat_name, t_arr_s, st_list in (
                        ("N2_straight", str_times, str_statuses),
                        ("N3_constant_heading", cst_times, cst_statuses),
                        ("N4_optimal", opt_times, opt_statuses),
                    ):
                        t_sum = summarize_conditional_crossing_times(t_arr_s, st_list)
                        time_stat_rows.append(
                            {
                                "section_id": sec_id,
                                "hydraulic_stage": stg_id,
                                "reconstruction_id": rec_id,
                                "block_size": blk,
                                "boat_speed_m_s": V,
                                "navigation_strategy": strat_name,
                                "navigable_width_m": L_dom,
                                **t_sum,
                            }
                        )

                    # Reachability & boundary-assisted fractions (Section 9.4)
                    n_valid_rep = sum(1 for fl_k in flows_k if fl_k is not None)
                    n_invalid_rep = n_rep - n_valid_rep
                    n_str_ok = sum(1 for s in str_statuses if s == NavigationStatus.FEASIBLE_STRAIGHT.value)
                    n_cst_ok = sum(1 for s in cst_statuses if s == NavigationStatus.FEASIBLE_CONSTANT_HEADING.value)
                    n_opt_reg = sum(1 for s in opt_statuses if s == NavigationStatus.OPTIMAL_REGULAR.value)
                    n_opt_ba = sum(1 for s in opt_statuses if s == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED.value)
                    n_opt_ok = n_opt_reg + n_opt_ba
                    n_opt_unr = sum(1 for s in opt_statuses if s == NavigationStatus.UNREACHABLE.value)
                    n_opt_uns = sum(1 for s in opt_statuses if s == NavigationStatus.UNSUPPORTED.value)
                    n_opt_fail = sum(1 for s in opt_statuses if s == NavigationStatus.NUMERICAL_FAILURE.value)

                    reach_stat_rows.append(
                        {
                            "section_id": sec_id,
                            "hydraulic_stage": stg_id,
                            "reconstruction_id": rec_id,
                            "block_size": blk,
                            "boat_speed_m_s": V,
                            "n_total_replicates": n_rep,
                            "n_valid_replicates": n_valid_rep,
                            "n_invalid_replicates": n_invalid_rep,
                            "n_straight_feasible": n_str_ok,
                            "P_hat_straight": (n_str_ok / n_valid_rep) if n_valid_rep > 0 else math.nan,
                            "n_constant_heading_feasible": n_cst_ok,
                            "P_hat_constant_heading": (n_cst_ok / n_valid_rep) if n_valid_rep > 0 else math.nan,
                            "n_optimal_feasible": n_opt_ok,
                            "n_optimal_regular": n_opt_reg,
                            "n_optimal_boundary_assisted": n_opt_ba,
                            "n_optimal_unreachable": n_opt_unr,
                            "n_optimal_unsupported": n_opt_uns,
                            "n_optimal_numerical_failure": n_opt_fail,
                            "P_hat_optimal": (n_opt_ok / n_valid_rep) if n_valid_rep > 0 else math.nan,
                            "P_hat_boundary_given_feasible": (n_opt_ba / n_opt_ok) if n_opt_ok > 0 else math.nan,
                        }
                    )

                    # Boundary-assisted segment duration & distance quantiles
                    if ba_dists_list:
                        bd_arr = np.asarray(ba_dists_list, dtype=np.float64)
                        bt_arr = np.asarray(ba_times_list, dtype=np.float64)
                        pos_mask = bd_arr > 0.0
                        qd_all = np.percentile(bd_arr, [2.5, 50.0, 97.5])
                        qt_all = np.percentile(bt_arr, [2.5, 50.0, 97.5])
                        if np.any(pos_mask):
                            qd_pos = np.percentile(bd_arr[pos_mask], [2.5, 50.0, 97.5])
                            qt_pos = np.percentile(bt_arr[pos_mask], [2.5, 50.0, 97.5])
                        else:
                            qd_pos = np.array([0.0, 0.0, 0.0])
                            qt_pos = np.array([0.0, 0.0, 0.0])
                        ba_stat_rows.append(
                            {
                                "section_id": sec_id,
                                "hydraulic_stage": stg_id,
                                "reconstruction_id": rec_id,
                                "block_size": blk,
                                "boat_speed_m_s": V,
                                "n_feasible_optimal": int(bd_arr.size),
                                "n_boundary_assisted": int(np.sum(pos_mask)),
                                "boundary_fraction": float(np.mean(pos_mask)),
                                "all_feasible_dist_q025_m": float(qd_all[0]),
                                "all_feasible_dist_median_m": float(qd_all[1]),
                                "all_feasible_dist_q975_m": float(qd_all[2]),
                                "conditional_ba_dist_q025_m": float(qd_pos[0]),
                                "conditional_ba_dist_median_m": float(qd_pos[1]),
                                "conditional_ba_dist_q975_m": float(qd_pos[2]),
                                "conditional_ba_time_q025_s": float(qt_pos[0]),
                                "conditional_ba_time_median_s": float(qt_pos[1]),
                                "conditional_ba_time_q975_s": float(qt_pos[2]),
                            }
                        )

                    # Fixed-policy arrival error distribution (Section 9.8)
                    if fixed_arr_errs:
                        fe_arr = np.asarray(fixed_arr_errs, dtype=np.float64)
                        abs_fe = np.abs(fe_arr)
                        q_fe = np.percentile(fe_arr, [2.5, 25.0, 50.0, 75.0, 97.5])
                        q_abs = np.percentile(abs_fe, [50.0, 95.0, 99.0])
                        tol_fracs = {
                            f"fraction_within_{t_m:.1f}m": float(np.mean(abs_fe <= t_m))
                            for t_m in tols_m
                        }
                        fixed_policy_rows.append(
                            {
                                "section_id": sec_id,
                                "hydraulic_stage": stg_id,
                                "reconstruction_id": rec_id,
                                "block_size": blk,
                                "boat_speed_m_s": V,
                                "planned_reference_time_s": ref_opt.crossing_time,
                                "n_evaluated_replicates": int(fe_arr.size),
                                "arrival_error_mean_m": float(np.mean(fe_arr)),
                                "arrival_error_std_m": float(np.std(fe_arr, ddof=1)) if fe_arr.size >= 2 else 0.0,
                                "arrival_error_q025_m": float(q_fe[0]),
                                "arrival_error_q25_m": float(q_fe[1]),
                                "arrival_error_median_m": float(q_fe[2]),
                                "arrival_error_q75_m": float(q_fe[3]),
                                "arrival_error_q975_m": float(q_fe[4]),
                                "abs_arrival_error_median_m": float(q_abs[0]),
                                "abs_arrival_error_q95_m": float(q_abs[1]),
                                "abs_arrival_error_q99_m": float(q_abs[2]),
                                **tol_fracs,
                            }
                        )

                    # Pointwise curved-segment trajectory quantiles (Section 9.7)
                    if is_principal_case and x_curves_all:
                        is_mixed = (len(x_curves_reg) > 0) and (len(x_curves_ba) > 0)
                        subsets_to_write: list[tuple[str, list[NDArray[np.float64]]]] = [
                            ("all_reconstructed", x_curves_all)
                        ]
                        if x_curves_reg:
                            subsets_to_write.append(("regular_only", x_curves_reg))
                        if x_curves_ba:
                            subsets_to_write.append(("boundary_assisted_only", x_curves_ba))

                        for sub_tag, mat_list in subsets_to_write:
                            if len(mat_list) < 3:
                                continue
                            x_mat = np.vstack(mat_list)
                            qx = np.percentile(x_mat, [2.5, 25.0, 50.0, 75.0, 97.5], axis=0)
                            for idx_y, y_loc in enumerate(y_q_grid):
                                traj_quant_rows.append(
                                    {
                                        "section_id": sec_id,
                                        "hydraulic_stage": stg_id,
                                        "reconstruction_id": rec_id,
                                        "block_size": blk,
                                        "boat_speed_m_s": V,
                                        "regime_subset": sub_tag,
                                        "is_regime_mixture": bool(is_mixed and sub_tag == "all_reconstructed"),
                                        "n_trajectories": len(mat_list),
                                        "y_domain_m": float(y_loc),
                                        "y_river_m": float(ref_scen.navigable_y_min_m + y_loc),
                                        "x_q025_m": float(qx[0, idx_y]),
                                        "x_q25_m": float(qx[1, idx_y]),
                                        "x_q50_m": float(qx[2, idx_y]),
                                        "x_q75_m": float(qx[3, idx_y]),
                                        "x_q975_m": float(qx[4, idx_y]),
                                    }
                                )

    # Secondary bank-geometry sensitivity experiment (Section 9.9)
    # Evaluates crossing-time sensitivity across empirical bank-width percentiles (25th, 50th, 75th, 10th, 90th)
    # from Phase 2B `bank_position_estimates.csv`, clearly separated from the velocity bootstrap.
    geom_rows: list[dict[str, Any]] = []
    bpe = repo.bank_position_estimates_df
    for stg_id in stages:
        sub_bpe = bpe[
            (bpe["section_id"] == sec_id)
            & (bpe["session_id"] == stg_id)
            & (bpe["accepted"] == True)  # noqa: E712
        ]
        widths = sub_bpe["individual_wetted_width_est_m"].dropna().to_numpy(dtype=np.float64)
        if widths.size < 3:
            continue
        y_obs, u_obs = repo.get_observed_knots(sec_id, stg_id)
        L_med = repo.bank_geometries[(sec_id, stg_id)].wetted_width_m
        obs_span = float(y_obs[-1] - y_obs[0])

        q_levels = [
            ("p10", float(np.percentile(widths, 10))),
            ("p25", float(np.percentile(widths, 25))),
            ("p50_reference", L_med),
            ("p75", float(np.percentile(widths, 75))),
            ("p90", float(np.percentile(widths, 90))),
        ]
        ref_t_opt = solve_optimal_longitudinal(
            repo.get_scenario(sec_id, stg_id, "E3_smooth_hermite").flow, L_med, V_ref, scalar_only=True
        ).crossing_time

        for q_tag, L_cand in q_levels:
            # Ensure physical banks remain outside the observed span by at least 0.5 m on each side
            L_eff = max(L_cand, obs_span + 1.0)
            delta_half = 0.5 * (L_eff - L_med)
            y_shifted = y_obs + delta_half
            if float(y_shifted[0]) < 0.25:
                y_shifted = y_shifted + (0.25 - float(y_shifted[0]))
                L_eff = max(L_eff, float(y_shifted[-1]) + 0.25)

            yk, uk, _ = build_full_width_knots(y_shifted, u_obs, L_eff, mode="hermite")
            fl_g = EmpiricalLongitudinalFlow(yk, uk, interpolation="pchip")
            r_g = solve_optimal_longitudinal(fl_g, L_eff, V_ref, scalar_only=True)
            geom_rows.append(
                {
                    "section_id": sec_id,
                    "hydraulic_stage": stg_id,
                    "width_quantile_label": q_tag,
                    "raw_width_quantile_m": L_cand,
                    "effective_wetted_width_m": L_eff,
                    "boat_speed_m_s": V_ref,
                    "mean_current_m_s": fl_g.mean_velocity(),
                    "optimal_status": r_g.status.value,
                    "optimal_time_s": r_g.crossing_time if r_g.success else math.nan,
                    "normalized_time": r_g.normalized_time if r_g.success else math.nan,
                    "delta_time_vs_reference_s": (r_g.crossing_time - ref_t_opt) if r_g.success else math.nan,
                    "rel_delta_time_vs_reference_pct": 100.0 * (r_g.crossing_time - ref_t_opt) / ref_t_opt
                    if (r_g.success and ref_t_opt > 0)
                    else math.nan,
                }
            )

    unc_meta: dict[str, Any] = {
        "section_id": sec_id,
        "principal_stages": stages,
        "reconstructions": recons,
        "bootstrap_replicates_per_config": n_rep,
        "trajectory_replicates_per_principal_case": n_traj_rep,
        "block_sizes_evaluated": block_sizes,
        "primary_block_size": primary_block,
        "random_seed": int(config.uncertainty["random_seed"]),
        "resampling_method": "chronological_whole_transect_and_block_resampling",
        "source_datasets": source_provenance,
        "invalid_replicate_handling": (
            "Explicitly flagged and excluded if reference domain endpoints lack valid velocity "
            "or >2 supported bins are missing or interior gap >2.5 m; zero-filling strictly prohibited."
        ),
        "n_invalid_replicates_total": len(invalid_rows),
        "fast_panel_vs_adaptive_quad_pilot_max_diff_s": pilot_quad_max_diff_s,
        "statistical_interpretation_note": (
            "Quantiles and reachability fractions represent epistemic uncertainty in the stationary "
            "stage-mean current model (not physical crossing success in turbulent water); finite-time "
            "statistics are explicitly conditional on reachability, with near-critical straight crossings "
            "exhibiting an asymmetric extended upper tail and discrete unreachable mass."
        ),
    }

    tables = {
        "bootstrap_navigation_replicates": pd.DataFrame(replicate_rows),
        "bootstrap_crossing_time_statistics": pd.DataFrame(time_stat_rows),
        "bootstrap_reachability_statistics": pd.DataFrame(reach_stat_rows),
        "bootstrap_boundary_assisted_statistics": pd.DataFrame(ba_stat_rows),
        "bootstrap_trajectory_quantiles": pd.DataFrame(traj_quant_rows),
        "bootstrap_fixed_policy_arrival_errors": pd.DataFrame(fixed_policy_rows),
        "bootstrap_invalid_replicates": pd.DataFrame(
            invalid_rows,
            columns=[
                "section_id",
                "hydraulic_stage",
                "reconstruction_id",
                "block_size",
                "replicate_id",
                "invalid_reason",
                "n_missing_supported_bins",
            ],
        ),
        "geometry_sensitivity": pd.DataFrame(geom_rows),
    }
    return tables, unc_meta


def save_uncertainty_outputs(
    out_dir: Path,
    tables: dict[str, pd.DataFrame],
    unc_meta: dict[str, Any],
) -> None:
    """Persist all 9 Task P3-6 deliverables to `outputs/phase3/uncertainty/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        if name == "bootstrap_navigation_replicates":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)
    with open(out_dir / "uncertainty_metadata.json", "w", encoding="utf-8") as f_js:
        json.dump(unc_meta, f_js, indent=2)

