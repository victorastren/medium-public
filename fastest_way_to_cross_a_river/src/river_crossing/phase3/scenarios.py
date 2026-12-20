"""Empirical navigation regime sweeps, strategy comparisons, and Phase 2B regression checks (Task P3-3)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from ..adcp.reconstruction import ReconstructedScenario
from ..diagnostics.kinematics import evaluate_trajectory_kinematics
from ..diagnostics.reachability import classify_empirical_navigation_regime
from ..flows.empirical import EmpiricalLongitudinalFlow
from ..results import NavigationResult, NavigationStatus
from ..solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_perpendicular_drift,
    solve_straight_trajectory,
)
from ..solvers.zermelo import solve_zermelo_cross_river
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository
from .schemas import build_trajectory_dataframe, make_summary_record


def _gain_pct(t_base: float, t_comp: float) -> float:
    """Compute percentage crossing-time gain 100 * (1 - T_comp / T_base), returning NaN if unreachable."""
    if not (math.isfinite(t_base) and math.isfinite(t_comp) and t_base > 0.0):
        return math.nan
    return 100.0 * (1.0 - t_comp / t_base)


def evaluate_four_strategies_on_scenario(
    scen: ReconstructedScenario,
    boat_speed: float,
    *,
    n_samples: int = 501,
    include_junction_samples: bool = True,
) -> dict[str, NavigationResult]:
    """Run N1 (perpendicular), N2 (straight), N3 (constant heading), and N4 (optimal) on `scen`."""
    fl = scen.flow
    L = scen.navigable_width_m
    res_n1 = solve_perpendicular_drift(fl, L, boat_speed, n_samples=n_samples)
    res_n2 = solve_straight_trajectory(fl, L, boat_speed, n_samples=n_samples)
    res_n3 = solve_constant_heading_longitudinal(fl, L, boat_speed, n_samples=n_samples)
    res_n4 = solve_optimal_longitudinal(
        fl,
        L,
        boat_speed,
        n_samples=n_samples,
        include_junction_samples=include_junction_samples,
    )
    return {
        "N1_perpendicular": res_n1,
        "N2_straight": res_n2,
        "N3_constant_heading": res_n3,
        "N4_optimal": res_n4,
    }


def run_empirical_navigation_experiments(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> dict[str, pd.DataFrame]:
    """Execute the complete Task P3-3 empirical navigation matrix and regression benchmarks."""
    sections = [str(config.reference["section"]), str(config.reference["secondary_section"])]
    stages = [str(s) for s in config.empirical["all_stable_stages"]]
    recons = [config.resolve_reconstruction_id(str(r)) for r in config.empirical["primary_reconstructions"]]
    base_speeds = [float(v) for v in config.empirical["boat_speeds_m_s"]]
    V_ref = float(config.reference["boat_speed_m_s"])
    char_offsets = [float(d) for d in config.empirical.get("characteristic_speed_offsets", [-0.02, 0.02])]
    if config.mode == "quick":
        char_offsets = [-0.02, 0.02]

    summary_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    speed_sweep_rows: list[dict[str, Any]] = []
    strategy_comp_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    for sec_id in sections:
        for stg_id in stages:
            q_rep = repo.get_reported_discharge(sec_id, stg_id)
            for rec_id in recons:
                scen = repo.get_scenario(sec_id, stg_id, rec_id)
                fl = scen.flow
                L_nav = scen.navigable_width_m
                L_phys = scen.wetted_width_m
                U_mean = fl.mean_velocity()
                u_min = fl.min_velocity()
                u_max = fl.max_velocity()

                # Principal 11 speeds + characteristic probes around u_min, U, u_max (Section 6.3)
                speed_entries: list[tuple[float, str]] = [(v, "principal_grid") for v in base_speeds]
                for char_v, char_tag in ((u_min, "u_min"), (U_mean, "U_mean"), (u_max, "u_max")):
                    if char_v > 0.05:
                        for off in char_offsets:
                            vp = round(char_v + off, 6)
                            if 0.15 <= vp <= 4.0 and not any(abs(vp - ve) <= 1e-5 for ve, _ in speed_entries):
                                speed_entries.append((vp, f"probe_{char_tag}_{off:+.3f}"))

                speed_entries.sort(key=lambda pair: pair[0])

                for V, speed_source in speed_entries:
                    is_principal_speed = speed_source == "principal_grid"
                    is_ref_speed = abs(V - V_ref) <= 1e-9
                    results = evaluate_four_strategies_on_scenario(
                        scen,
                        V,
                        n_samples=501,
                        include_junction_samples=True,
                    )

                    kin_reports = {
                        strat: evaluate_trajectory_kinematics(res, fl, boat_speed=V, river_width=L_nav)
                        for strat, res in results.items()
                    }

                    if is_principal_speed:
                        for strat, res in results.items():
                            krep = kin_reports[strat]
                            scen_uid = f"{sec_id}_{stg_id}_{rec_id}_V{V:.2f}_{strat}"
                            summary_rows.append(
                                make_summary_record(
                                    scenario_id=scen_uid,
                                    section_id=sec_id,
                                    hydraulic_stage=stg_id,
                                    flow_model="M6_empirical",
                                    reconstruction_id=rec_id,
                                    navigation_strategy=strat,
                                    boat_speed_m_s=V,
                                    physical_width_m=L_phys,
                                    navigable_width_m=L_nav,
                                    domain_y_min_m=scen.navigable_y_min_m,
                                    domain_y_max_m=scen.navigable_y_max_m,
                                    mean_current_m_s=U_mean,
                                    min_current_m_s=u_min,
                                    max_current_m_s=u_max,
                                    result=res,
                                    kinematic_residual_m_s=krep.fd_speed_residual_m_s,
                                    max_steering_rate_deg_s=krep.max_steering_rate_deg_s,
                                    min_relative_turning_radius_m=krep.min_relative_turning_radius_m,
                                    max_ground_acceleration_m_s2=krep.max_ground_acceleration_m_s2,
                                )
                            )

                            # Export reference trajectories at V = 1.5 m/s for all stages/reconstructions
                            if is_ref_speed and res.success:
                                traj_frames.append(
                                    build_trajectory_dataframe(
                                        scen_uid,
                                        res,
                                        navigable_width_m=L_nav,
                                        boat_speed_m_s=V,
                                        domain_y_min_m=scen.navigable_y_min_m,
                                        physical_width_m=L_phys,
                                        steering_rate_rad_s=krep.steering_rate_rad_s,
                                        relative_turning_radius_m=krep.relative_turning_radius_m,
                                        ground_acceleration_m_s2=krep.ground_acceleration_m_s2,
                                        ground_curvature_m_inv=krep.ground_curvature_m_inv,
                                        segment_types=krep.segment_types,
                                    )
                                )

                    r1 = results["N1_perpendicular"]
                    r2 = results["N2_straight"]
                    r3 = results["N3_constant_heading"]
                    r4 = results["N4_optimal"]

                    t1 = r1.crossing_time if r1.success else math.nan
                    t2 = r2.crossing_time if r2.success else math.nan
                    t3 = r3.crossing_time if r3.success else math.nan
                    t4 = r4.crossing_time if r4.success else math.nan

                    regime_label = classify_empirical_navigation_regime(r2, r3, r4)
                    b_time = (
                        float(r4.metadata.get("upstream_bank_time_s", 0.0))
                        if r4.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                        else (0.0 if r4.success else math.nan)
                    )
                    b_dist = (
                        float(r4.metadata.get("upstream_bank_distance_m", 0.0))
                        if r4.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                        else (0.0 if r4.success else math.nan)
                    )

                    ordering_ok = True
                    if r2.success and r3.success and t3 > t2 + 1e-9:
                        ordering_ok = False
                    if r3.success and r4.success and t4 > t3 + 1e-7:
                        ordering_ok = False
                    if r2.success and r4.success and t4 > t2 + 1e-7:
                        ordering_ok = False

                    sweep_rec = {
                        "section_id": sec_id,
                        "hydraulic_stage": stg_id,
                        "reported_discharge_m3_s": q_rep,
                        "reconstruction_id": rec_id,
                        "speed_sample_type": speed_source,
                        "boat_speed_m_s": V,
                        "physical_width_m": L_phys,
                        "navigable_width_m": L_nav,
                        "mean_current_m_s": U_mean,
                        "min_current_m_s": u_min,
                        "max_current_m_s": u_max,
                        "beta": U_mean / V,
                        "u_max_over_V": u_max / V,
                        "u_min_over_V": u_min / V,
                        "regime": regime_label,
                        "perpendicular_time_s": t1,
                        "perpendicular_drift_m": float(r1.metadata.get("downstream_drift_m", math.nan)),
                        "straight_feasible": r2.success,
                        "straight_time_s": t2,
                        "constant_heading_feasible": r3.success,
                        "constant_heading_deg": float(r3.metadata.get("theta_constant_deg", math.nan)),
                        "constant_heading_time_s": t3,
                        "optimal_feasible": r4.success,
                        "optimal_status": r4.status.value,
                        "optimal_time_s": t4,
                        "optimal_normalized_time": r4.normalized_time if r4.success else math.nan,
                        "optimal_path_length_m": r4.path_length if r4.success else math.nan,
                        "optimal_max_abs_x_m": float(np.max(np.abs(r4.x))) if (r4.success and r4.x.size > 0) else math.nan,
                        "optimal_theta_start_deg": math.degrees(float(r4.heading[0])) if (r4.success and r4.heading.size > 0) else math.nan,
                        "optimal_theta_end_deg": math.degrees(float(r4.heading[-1])) if (r4.success and r4.heading.size > 0) else math.nan,
                        "boundary_arc_time_s": b_time,
                        "boundary_arc_length_m": b_dist,
                        "boundary_arc_time_fraction": (b_time / t4) if (math.isfinite(b_time) and math.isfinite(t4) and t4 > 0) else math.nan,
                        "multiplier_q": r4.multiplier if r4.multiplier is not None else math.nan,
                        "optimality_gap": r4.optimality_gap if r4.optimality_gap is not None else math.nan,
                        "gain_straight_to_optimal_pct": _gain_pct(t2, t4),
                        "gain_straight_to_constant_pct": _gain_pct(t2, t3),
                        "gain_constant_to_optimal_pct": _gain_pct(t3, t4),
                        "jensen_variational_ordering_satisfied": ordering_ok,
                    }
                    speed_sweep_rows.append(sweep_rec)

                    if is_principal_speed:
                        strategy_comp_rows.append(sweep_rec)
                    if is_ref_speed:
                        regime_rows.append(sweep_rec)

    # Hydraulic stage reproducibility pairs: (S1 vs S4) and (S2 vs S4Bis) at V_ref (Section 6.7)
    reg_df = pd.DataFrame(regime_rows)
    repro_rows: list[dict[str, Any]] = []
    for sec_id in sections:
        for rec_id in recons:
            for stg_a, stg_b, label in (
                ("S1", "S4", "moderate_discharge_day1_vs_day2"),
                ("S2", "S4Bis", "strong_discharge_day1_vs_day2"),
            ):
                ra = reg_df[
                    (reg_df["section_id"] == sec_id)
                    & (reg_df["reconstruction_id"] == rec_id)
                    & (reg_df["hydraulic_stage"] == stg_a)
                ]
                rb = reg_df[
                    (reg_df["section_id"] == sec_id)
                    & (reg_df["reconstruction_id"] == rec_id)
                    & (reg_df["hydraulic_stage"] == stg_b)
                ]
                if ra.empty or rb.empty:
                    continue
                sa = ra.iloc[0]
                sb = rb.iloc[0]
                ta = float(sa["optimal_time_s"])
                tb = float(sb["optimal_time_s"])
                tau_a = float(sa["optimal_normalized_time"])
                tau_b = float(sb["optimal_normalized_time"])
                repro_rows.append(
                    {
                        "section_id": sec_id,
                        "reconstruction_id": rec_id,
                        "pair_label": label,
                        "stage_day1": stg_a,
                        "stage_day2": stg_b,
                        "boat_speed_m_s": V_ref,
                        "discharge_day1_m3_s": float(sa["reported_discharge_m3_s"]),
                        "discharge_day2_m3_s": float(sb["reported_discharge_m3_s"]),
                        "width_day1_m": float(sa["navigable_width_m"]),
                        "width_day2_m": float(sb["navigable_width_m"]),
                        "mean_current_day1_m_s": float(sa["mean_current_m_s"]),
                        "mean_current_day2_m_s": float(sb["mean_current_m_s"]),
                        "regime_day1": str(sa["regime"]),
                        "regime_day2": str(sb["regime"]),
                        "same_navigation_regime": str(sa["regime"]) == str(sb["regime"]),
                        "optimal_time_day1_s": ta,
                        "optimal_time_day2_s": tb,
                        "optimal_time_diff_s": tb - ta,
                        "optimal_time_rel_diff_pct": 100.0 * (tb - ta) / ta if (math.isfinite(ta) and ta > 0) else math.nan,
                        "normalized_time_day1": tau_a,
                        "normalized_time_day2": tau_b,
                        "normalized_time_rel_diff_pct": 100.0 * (tau_b - tau_a) / tau_a if (math.isfinite(tau_a) and tau_a > 0) else math.nan,
                    }
                )

    # Regression benchmark validation against Phase 2B + N5 Zermelo check on regular E3 profiles (Section 6.6 & 6.2)
    val_rows: list[dict[str, Any]] = []
    p2_reg = repo.navigation_regression_df[
        repo.navigation_regression_df["scenario_id"].isin(recons)
    ]
    for row in p2_reg.to_dict("records"):
        sec_id = str(row["section_id"])
        stg_id = str(row["session_id"])
        rec_id = str(row["scenario_id"])
        V = float(row["boat_speed_m_s"])
        scen = repo.get_scenario(sec_id, stg_id, rec_id)
        L_nav = scen.navigable_width_m

        res_opt = solve_optimal_longitudinal(scen.flow, L_nav, V, n_samples=501)
        res_str = solve_straight_trajectory(scen.flow, L_nav, V, n_samples=501)

        p2_t_opt = float(row["optimal_crossing_time_s"])
        p3_t_opt = res_opt.crossing_time if res_opt.success else math.nan
        rel_err_opt = (
            abs(p3_t_opt - p2_t_opt) / p2_t_opt
            if (math.isfinite(p2_t_opt) and math.isfinite(p3_t_opt) and p2_t_opt > 0.0)
            else (0.0 if (not math.isfinite(p2_t_opt) and not res_opt.success) else math.nan)
        )

        # Independent Strategy N5 Zermelo check on regular interior E3 extremals via C^2 cubic spline
        zermelo_t = math.nan
        zermelo_rel_diff = math.nan
        if (
            rec_id == "E3_smooth_hermite"
            and res_opt.status == NavigationStatus.OPTIMAL_REGULAR
            and abs(V - V_ref) <= 1e-9
        ):
            y_c2 = np.linspace(0.0, L_nav, 101, dtype=np.float64)
            u_c2 = np.asarray(scen.flow.velocity(y_c2), dtype=np.float64)
            c2_flow = EmpiricalLongitudinalFlow(y_c2, u_c2, interpolation="cubic")
            opt_c2 = solve_optimal_longitudinal(c2_flow, L_nav, V, scalar_only=True)
            z_res = solve_zermelo_cross_river(c2_flow, L_nav, V, n_scan=61, n_samples=201)
            if z_res.success and opt_c2.success:
                zermelo_t = z_res.crossing_time
                zermelo_rel_diff = abs(z_res.crossing_time - opt_c2.crossing_time) / opt_c2.crossing_time

        val_rows.append(
            {
                "section_id": sec_id,
                "hydraulic_stage": stg_id,
                "reconstruction_id": rec_id,
                "boat_speed_m_s": V,
                "phase2b_optimal_status": str(row["optimal_status"]),
                "phase3_optimal_status": res_opt.status.value,
                "status_matches_phase2b": str(row["optimal_status"]) == res_opt.status.value,
                "phase2b_optimal_time_s": p2_t_opt,
                "phase3_optimal_time_s": p3_t_opt,
                "optimal_time_abs_diff_s": abs(p3_t_opt - p2_t_opt) if (math.isfinite(p2_t_opt) and math.isfinite(p3_t_opt)) else 0.0,
                "optimal_time_rel_error": rel_err_opt,
                "passes_1e5_regression_target": bool(math.isfinite(rel_err_opt) and rel_err_opt <= 1e-5),
                "phase2b_straight_time_s": float(row["straight_crossing_time_s"]),
                "phase3_straight_time_s": res_str.crossing_time if res_str.success else math.nan,
                "n5_zermelo_c2_time_s": zermelo_t,
                "n5_zermelo_vs_variational_rel_error": zermelo_rel_diff,
            }
        )

    traj_df = (
        pd.concat(traj_frames, ignore_index=True)
        if traj_frames
        else pd.DataFrame()
    )

    return {
        "empirical_navigation_summary": pd.DataFrame(summary_rows),
        "empirical_navigation_regimes": reg_df,
        "empirical_boat_speed_sweep": pd.DataFrame(speed_sweep_rows),
        "empirical_strategy_comparison": pd.DataFrame(strategy_comp_rows),
        "hydraulic_stage_reproducibility": pd.DataFrame(repro_rows),
        "empirical_reference_trajectories": traj_df,
        "empirical_navigation_validation": pd.DataFrame(val_rows),
    }

