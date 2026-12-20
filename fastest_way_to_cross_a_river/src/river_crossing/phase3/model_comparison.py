"""Analytical versus empirical navigation comparisons and open-loop mismatch arrival errors (Task P3-4)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd

from ..adcp.reconstruction import ReconstructedScenario
from ..diagnostics.kinematics import evaluate_trajectory_kinematics
from ..diagnostics.reachability import classify_model_vs_reference_reachability
from ..diagnostics.trajectory_comparison import (
    compare_trajectories,
    execute_heading_schedule_in_longitudinal_flow,
)
from ..flows.asymmetric import AsymmetricBetaLongitudinalFlow
from ..flows.empirical import RestrictedLongitudinalFlow
from ..flows.longitudinal import (
    GeneralizedLongitudinalFlow,
    ParabolicLongitudinalFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
)
from ..models import ArrayOrFloat, CriticalPeakClassification, LongitudinalFlow
from ..results import NavigationStatus
from ..solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository, StageAnalyticalFitSet
from .schemas import build_trajectory_dataframe


class ScaledLongitudinalFlow(LongitudinalFlow):
    """Amplitude-rescaled wrapper `scale * u_base(y)` preserving exact domain, derivatives, and extrema."""

    def __init__(self, base: LongitudinalFlow, scale: float) -> None:
        if scale < 0.0 or not math.isfinite(scale):
            raise ValueError(f"scale must be nonnegative and finite, got {scale}.")
        self.base = base
        self.scale = float(scale)

    @property
    def river_width(self) -> float:
        return self.base.river_width

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        val = self.base.velocity(y)
        if np.ndim(y) == 0:
            return float(val) * self.scale
        return np.asarray(val, dtype=np.float64) * self.scale

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        val = self.base.velocity_barycentric(y_from_0, y_from_L)
        if np.ndim(y_from_0) == 0 and np.ndim(y_from_L) == 0:
            return float(val) * self.scale
        return np.asarray(val, dtype=np.float64) * self.scale

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        val = self.base.derivative(y)
        if np.ndim(y) == 0:
            return float(val) * self.scale if self.scale != 0.0 else 0.0
        if self.scale == 0.0:
            return np.zeros_like(np.asarray(y, dtype=np.float64))
        return np.asarray(val, dtype=np.float64) * self.scale

    def mean_velocity(self) -> float:
        return self.scale * self.base.mean_velocity()

    def max_velocity(self) -> float:
        return self.scale * self.base.max_velocity()

    def min_velocity(self) -> float:
        return self.scale * self.base.min_velocity()

    def critical_peak_classification(self) -> CriticalPeakClassification:
        if self.scale == 0.0:
            return CriticalPeakClassification.CONSTANT_PLATEAU
        return self.base.critical_peak_classification()


def build_domain_consistent_analytical_models(
    scen: ReconstructedScenario,
    fits: StageAnalyticalFitSet,
    comparison_mode: str,
) -> list[tuple[str, LongitudinalFlow, float, float]]:
    """Construct M0, M1, M2, M3, M3b, M3c consistent with `scen`'s physical domain (Section 7.2).

    On restricted domains such as E0 (`[y_a, y_b]` inside `[0, L_wet]`), analytical profiles are
    first built with zero-velocity boundary conditions at the physical banks `0` and `L_wet`,
    restricted to `[y_a, y_b]`, and (for `matched_mean`) renormalized so their transverse mean
    over `[y_a, y_b]` equals `scen.flow.mean_velocity()`.
    """
    L_wet = scen.wetted_width_m
    y0 = scen.navigable_y_min_m
    y1 = scen.navigable_y_max_m
    is_sub = (y0 > 1e-9) or (L_wet - y1 > 1e-9)
    target_mean = scen.flow.mean_velocity()

    def _adapt(full_flow: LongitudinalFlow, match_mean: bool) -> LongitudinalFlow:
        dom_flow: LongitudinalFlow = (
            RestrictedLongitudinalFlow(full_flow, y_min=y0, y_max=y1)
            if is_sub
            else full_flow
        )
        if match_mean:
            m_cur = dom_flow.mean_velocity()
            if m_cur > 1e-14:
                return ScaledLongitudinalFlow(dom_flow, target_mean / m_cur)
        return dom_flow

    if comparison_mode == "matched_mean":
        U0 = max(target_mean, 1e-6)
        raw_specs: list[tuple[str, LongitudinalFlow, float, float, bool]] = [
            ("M0_still_water", StillWaterFlow(L_wet), math.nan, math.nan, False),
            ("M1_uniform", UniformLongitudinalFlow(L_wet, target_mean), 0.0, 0.0, True),
            ("M2_parabolic", ParabolicLongitudinalFlow(L_wet, U0), 1.0, 1.0, True),
            (
                "M3_generalized",
                GeneralizedLongitudinalFlow(L_wet, U0, exponent=fits.m3_matched_p),
                fits.m3_matched_p,
                fits.m3_matched_p,
                True,
            ),
            (
                "M3b_stage_beta",
                AsymmetricBetaLongitudinalFlow(L_wet, U0, fits.m3b_matched_a, fits.m3b_matched_b),
                fits.m3b_matched_a,
                fits.m3b_matched_b,
                True,
            ),
            (
                "M3c_shared_beta",
                AsymmetricBetaLongitudinalFlow(L_wet, U0, fits.m3c_matched_a, fits.m3c_matched_b),
                fits.m3c_matched_a,
                fits.m3c_matched_b,
                True,
            ),
        ]
    elif comparison_mode == "best_fit":
        raw_specs = [
            ("M0_still_water", StillWaterFlow(L_wet), math.nan, math.nan, False),
            ("M1_uniform", UniformLongitudinalFlow(L_wet, fits.m1_best_U_m_s), 0.0, 0.0, False),
            ("M2_parabolic", ParabolicLongitudinalFlow(L_wet, fits.m2_best_U_m_s), 1.0, 1.0, False),
            (
                "M3_generalized",
                GeneralizedLongitudinalFlow(L_wet, fits.m3_best_U_m_s, exponent=fits.m3_best_p),
                fits.m3_best_p,
                fits.m3_best_p,
                False,
            ),
            (
                "M3b_stage_beta",
                AsymmetricBetaLongitudinalFlow(
                    L_wet, fits.m3b_best_U_m_s, fits.m3b_best_a, fits.m3b_best_b
                ),
                fits.m3b_best_a,
                fits.m3b_best_b,
                False,
            ),
            (
                "M3c_shared_beta",
                AsymmetricBetaLongitudinalFlow(
                    L_wet, fits.m3c_best_U_m_s, fits.m3c_best_a, fits.m3c_best_b
                ),
                fits.m3c_best_a,
                fits.m3c_best_b,
                False,
            ),
        ]
    else:
        raise ValueError(f"Unknown comparison_mode '{comparison_mode}'.")

    out: list[tuple[str, LongitudinalFlow, float, float]] = []
    for mid, fl_full, ea, eb, do_match in raw_specs:
        out.append((mid, _adapt(fl_full, do_match), ea, eb))
    return out


def run_analytical_vs_empirical_comparisons(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> dict[str, pd.DataFrame]:
    """Execute Task P3-4 comparisons (Matched-Mean A & Best-Fit B) and open-loop arrival errors."""
    sections = [str(config.reference["section"]), str(config.reference["secondary_section"])]
    stages = [str(s) for s in config.empirical["all_stable_stages"]]
    recons = [config.resolve_reconstruction_id(str(r)) for r in config.empirical["primary_reconstructions"]]
    V_ref = float(config.reference["boat_speed_m_s"])

    time_rows: list[dict[str, Any]] = []
    traj_comp_rows: list[dict[str, Any]] = []
    reach_rows: list[dict[str, Any]] = []
    mismatch_rows: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []
    bestfit_rows: list[dict[str, Any]] = []
    traj_frames: list[pd.DataFrame] = []

    for sec_id in sections:
        for stg_id in stages:
            fits = repo.get_stage_analytical_fits(sec_id, stg_id)
            for rec_id in recons:
                scen = repo.get_scenario(sec_id, stg_id, rec_id)
                emp_flow = scen.flow
                L_nav = scen.navigable_width_m
                L_phys = scen.wetted_width_m

                emp_str = solve_straight_trajectory(emp_flow, L_nav, V_ref, n_samples=1001)
                emp_cst = solve_constant_heading_longitudinal(emp_flow, L_nav, V_ref, n_samples=1001)
                emp_opt = solve_optimal_longitudinal(
                    emp_flow, L_nav, V_ref, n_samples=1001, include_junction_samples=True
                )
                emp_ba = emp_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED

                # Save M6 reference trajectory for PY13 principal stages on E3 & E0
                if sec_id == config.reference["section"] and rec_id in ("E3_smooth_hermite", "E0_measured_only") and emp_opt.success:
                    k_emp = evaluate_trajectory_kinematics(emp_opt, emp_flow, boat_speed=V_ref, river_width=L_nav)
                    traj_frames.append(
                        build_trajectory_dataframe(
                            f"P3_4_{sec_id}_{stg_id}_{rec_id}_M6_empirical",
                            emp_opt,
                            navigable_width_m=L_nav,
                            boat_speed_m_s=V_ref,
                            domain_y_min_m=scen.navigable_y_min_m,
                            physical_width_m=L_phys,
                            steering_rate_rad_s=k_emp.steering_rate_rad_s,
                            relative_turning_radius_m=k_emp.relative_turning_radius_m,
                            ground_acceleration_m_s2=k_emp.ground_acceleration_m_s2,
                            ground_curvature_m_inv=k_emp.ground_curvature_m_inv,
                            segment_types=k_emp.segment_types,
                        )
                    )

                for comp_mode in ("matched_mean", "best_fit"):
                    models = build_domain_consistent_analytical_models(scen, fits, comp_mode)
                    for model_id, m_flow, exp_a, exp_b in models:
                        m_str = solve_straight_trajectory(m_flow, L_nav, V_ref, n_samples=1001)
                        m_cst = solve_constant_heading_longitudinal(m_flow, L_nav, V_ref, n_samples=1001)
                        m_opt = solve_optimal_longitudinal(
                            m_flow, L_nav, V_ref, n_samples=1001, include_junction_samples=True
                        )

                        # Profile RMSE on computational domain
                        y_eval = np.linspace(0.0, L_nav, 401, dtype=np.float64)
                        u_diff = np.asarray(m_flow.velocity(y_eval), dtype=np.float64) - np.asarray(
                            emp_flow.velocity(y_eval), dtype=np.float64
                        )
                        prof_rmse = math.sqrt(float(np.trapezoid(u_diff * u_diff, y_eval)) / L_nav)

                        tc = compare_trajectories(m_opt, emp_opt, domain_width_m=L_nav)

                        # Open-loop execution of model-planned optimal heading schedule in empirical current (Section 7.5)
                        do_ode = bool(sec_id == config.reference["section"] and comp_mode == "matched_mean")
                        exec_opt = execute_heading_schedule_in_longitudinal_flow(
                            m_opt,
                            m_flow,
                            emp_flow,
                            boat_speed=V_ref,
                            verify_with_ode=do_ode,
                        )

                        cls_str = classify_model_vs_reference_reachability(m_str, emp_str)
                        cls_cst = classify_model_vs_reference_reachability(m_cst, emp_cst)
                        cls_opt = classify_model_vs_reference_reachability(m_opt, emp_opt)
                        m_ba = m_opt.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
                        ba_agree = (m_ba == emp_ba) if (m_opt.success and emp_opt.success) else False

                        base_info: dict[str, Any] = {
                            "comparison_mode": comp_mode,
                            "section_id": sec_id,
                            "hydraulic_stage": stg_id,
                            "reconstruction_id": rec_id,
                            "boat_speed_m_s": V_ref,
                            "physical_width_m": L_phys,
                            "navigable_width_m": L_nav,
                            "model_id": model_id,
                            "exponent_a": exp_a,
                            "exponent_b": exp_b,
                            "empirical_mean_U_m_s": emp_flow.mean_velocity(),
                            "model_mean_U_m_s": m_flow.mean_velocity(),
                            "empirical_max_u_m_s": emp_flow.max_velocity(),
                            "model_max_u_m_s": m_flow.max_velocity(),
                            "domain_profile_rmse_m_s": prof_rmse,
                        }

                        t_row = {
                            **base_info,
                            "empirical_optimal_status": emp_opt.status.value,
                            "model_optimal_status": m_opt.status.value,
                            "empirical_optimal_time_s": emp_opt.crossing_time if emp_opt.success else math.nan,
                            "model_optimal_time_s": m_opt.crossing_time if m_opt.success else math.nan,
                            "delta_optimal_time_s": tc.delta_time_s,
                            "rel_delta_optimal_time_pct": tc.rel_delta_time_pct,
                            "empirical_straight_time_s": emp_str.crossing_time if emp_str.success else math.nan,
                            "model_straight_time_s": m_str.crossing_time if m_str.success else math.nan,
                            "empirical_constant_time_s": emp_cst.crossing_time if emp_cst.success else math.nan,
                            "model_constant_time_s": m_cst.crossing_time if m_cst.success else math.nan,
                        }
                        time_rows.append(t_row)

                        tr_row = {
                            **base_info,
                            "curved_segment_l2_ex_m": tc.curved_segment_l2_ex_m,
                            "curved_segment_max_abs_dx_m": tc.curved_segment_max_abs_dx_m,
                            "hausdorff_distance_m": tc.hausdorff_distance_m,
                            "model_boundary_time_s": tc.model_boundary_time_s,
                            "empirical_boundary_time_s": tc.reference_boundary_time_s,
                            "delta_boundary_time_s": tc.delta_boundary_time_s,
                            "model_boundary_length_m": tc.model_boundary_length_m,
                            "empirical_boundary_length_m": tc.reference_boundary_length_m,
                            "delta_boundary_length_m": tc.delta_boundary_length_m,
                        }
                        traj_comp_rows.append(tr_row)

                        rc_row = {
                            **base_info,
                            "straight_reachability_class": cls_str,
                            "constant_heading_reachability_class": cls_cst,
                            "optimal_reachability_class": cls_opt,
                            "empirical_requires_boundary_arc": emp_ba,
                            "model_requires_boundary_arc": m_ba,
                            "boundary_arc_presence_agrees": ba_agree,
                        }
                        reach_rows.append(rc_row)

                        mm_row = {
                            **base_info,
                            "model_plan_feasible": m_opt.success,
                            "planned_duration_s": exec_opt.planned_duration_s,
                            "longitudinal_arrival_error_m": exec_opt.arrival_error_quadrature_m,
                            "abs_longitudinal_arrival_error_m": abs(exec_opt.arrival_error_quadrature_m)
                            if math.isfinite(exec_opt.arrival_error_quadrature_m)
                            else math.nan,
                            "arrival_error_pct_of_width": (
                                100.0 * exec_opt.arrival_error_quadrature_m / L_nav
                            )
                            if math.isfinite(exec_opt.arrival_error_quadrature_m)
                            else math.nan,
                            "ode_verified_arrival_error_m": exec_opt.arrival_error_ode_m,
                            "ode_vs_quadrature_discrepancy_m": exec_opt.ode_quadrature_discrepancy_m,
                        }
                        mismatch_rows.append(mm_row)

                        combined = {
                            **t_row,
                            "curved_segment_l2_ex_m": tc.curved_segment_l2_ex_m,
                            "hausdorff_distance_m": tc.hausdorff_distance_m,
                            "delta_boundary_length_m": tc.delta_boundary_length_m,
                            "straight_reachability_class": cls_str,
                            "optimal_reachability_class": cls_opt,
                            "boundary_arc_presence_agrees": ba_agree,
                            "open_loop_arrival_error_m": exec_opt.arrival_error_quadrature_m,
                        }
                        if comp_mode == "matched_mean":
                            matched_rows.append(combined)
                        else:
                            bestfit_rows.append(combined)

                        # Store planned and executed trajectories for PY13 matched-mean E3 & E0
                        if (
                            sec_id == config.reference["section"]
                            and comp_mode == "matched_mean"
                            and rec_id in ("E3_smooth_hermite", "E0_measured_only")
                            and stg_id in config.empirical["principal_stages"]
                            and m_opt.success
                        ):
                            traj_frames.append(
                                build_trajectory_dataframe(
                                    f"P3_4_{sec_id}_{stg_id}_{rec_id}_{model_id}_planned",
                                    m_opt,
                                    navigable_width_m=L_nav,
                                    boat_speed_m_s=V_ref,
                                    domain_y_min_m=scen.navigable_y_min_m,
                                    physical_width_m=L_phys,
                                )
                            )
                            # Also store executed ground trajectory in empirical current
                            exec_df = build_trajectory_dataframe(
                                f"P3_4_{sec_id}_{stg_id}_{rec_id}_{model_id}_executed_in_empirical",
                                m_opt,
                                navigable_width_m=L_nav,
                                boat_speed_m_s=V_ref,
                                domain_y_min_m=scen.navigable_y_min_m,
                                physical_width_m=L_phys,
                            )
                            if len(exec_df) == exec_opt.executed_x_m.size:
                                exec_df["x_m"] = exec_opt.executed_x_m
                                exec_df["X"] = exec_opt.executed_x_m / L_phys
                                u_emp_vals = np.asarray(emp_flow.velocity(m_opt.y), dtype=np.float64)
                                exec_df["current_x_m_s"] = u_emp_vals
                                exec_df["ground_velocity_x_m_s"] = u_emp_vals + V_ref * np.cos(m_opt.heading)
                                exec_df["ground_speed_m_s"] = np.hypot(
                                    exec_df["ground_velocity_x_m_s"].to_numpy(dtype=np.float64),
                                    exec_df["ground_velocity_y_m_s"].to_numpy(dtype=np.float64),
                                )
                                traj_frames.append(exec_df)

    traj_all = pd.concat(traj_frames, ignore_index=True) if traj_frames else pd.DataFrame()
    return {
        "analytical_empirical_time_comparison": pd.DataFrame(time_rows),
        "analytical_empirical_trajectory_comparison": pd.DataFrame(traj_comp_rows),
        "model_reachability_classification": pd.DataFrame(reach_rows),
        "model_mismatch_arrival_errors": pd.DataFrame(mismatch_rows),
        "matched_mean_model_comparison": pd.DataFrame(matched_rows),
        "best_fit_model_comparison": pd.DataFrame(bestfit_rows),
        "analytical_empirical_trajectories": traj_all,
    }

