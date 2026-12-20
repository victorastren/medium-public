"""Independent validation of 1D and 2D optimal navigation across Benchmarks B1..B13 (Tasks P3-9, P3-10)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
import pandas as pd

from ..diagnostics.kinematics import evaluate_trajectory_kinematics
from ..flows.asymmetric import AsymmetricBetaLongitudinalFlow
from ..flows.longitudinal import (
    LongitudinalAs2DFlow,
    ParabolicLongitudinalFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
)
from ..flows.streamfunctions import MultiVortexFlow, SingleVortexFlow, VortexSpec
from ..models import FlowField, LongitudinalFlow
from ..results import NavigationResult
from ..solvers.analytical import solve_still_water, solve_uniform_current
from ..solvers.direct_control import (
    integrate_continuous_control_feasibility,
    solve_direct_control_2d,
)
from ..solvers.hjb import (
    HJBSolution,
    compute_longitudinal_domain_bound_details,
    solve_hjb_minimum_time,
)
from ..solvers.longitudinal import solve_optimal_longitudinal
from ..solvers.zermelo import solve_zermelo_cross_river
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository


@dataclass(frozen=True)
class ValidationBenchmarkSpec:
    """Definition of one benchmark B1..B13 from Section 12.9."""

    benchmark_id: str
    description: str
    flow: FlowField | LongitudinalFlow
    river_width_m: float
    boat_speed_m_s: float
    is_longitudinal_1d: bool
    has_exact_closed_form: bool
    use_finest_hjb: bool = False


def build_validation_benchmarks(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> list[ValidationBenchmarkSpec]:
    """Construct all 13 representative validation benchmarks B1..B13 (Section 12.9)."""
    L = float(config.reference["synthetic_river_width_m"])
    V = float(config.reference["boat_speed_m_s"])
    sec_id = str(config.reference["section"])
    py13_a, py13_b = repo.get_shared_shape_parameters(sec_id)
    sc_s1_e3 = repo.get_scenario(sec_id, "S1", "E3_smooth_hermite")

    return [
        ValidationBenchmarkSpec("B1", "Still water", StillWaterFlow(L), L, V, True, True),
        ValidationBenchmarkSpec("B2", "Uniform subcritical (beta=0.5)", UniformLongitudinalFlow(L, 0.5 * V), L, V, True, True),
        ValidationBenchmarkSpec("B3", "Uniform supercritical (beta=1.1)", UniformLongitudinalFlow(L, 1.1 * V), L, V, True, True),
        ValidationBenchmarkSpec("B4", "Parabolic regular (beta=0.5)", ParabolicLongitudinalFlow(L, 0.5 * V), L, V, True, False),
        ValidationBenchmarkSpec("B5", "Parabolic boundary-assisted (beta=1.0)", ParabolicLongitudinalFlow(L, 1.0 * V), L, V, True, False, True),
        ValidationBenchmarkSpec(
            "B6",
            "Asymmetric Beta PY13 moderate (beta=0.55, eps=1e-3)",
            AsymmetricBetaLongitudinalFlow(L, 0.55 * V, py13_a, py13_b, reg_eps=1e-3),
            L,
            V,
            True,
            False,
        ),
        ValidationBenchmarkSpec(
            "B7",
            "Asymmetric Beta PY13 strong (beta=1.05, eps=1e-3)",
            AsymmetricBetaLongitudinalFlow(L, 1.05 * V, py13_a, py13_b, reg_eps=1e-3),
            L,
            V,
            True,
            False,
        ),
        ValidationBenchmarkSpec(
            "B8",
            "Smooth empirical PY13 S1 E3",
            sc_s1_e3.flow,
            sc_s1_e3.wetted_width_m,
            V,
            True,
            False,
        ),
        ValidationBenchmarkSpec(
            "B9",
            "Single circulation (Av=+0.10, beta=0.5)",
            SingleVortexFlow(0.50, 0.10, 0.0, 0.50, 0.15),
            L,
            V,
            False,
            False,
            True,
        ),
        ValidationBenchmarkSpec(
            "B10",
            "Reflected circulation (Av=-0.10, beta=0.5)",
            SingleVortexFlow(0.50, -0.10, 0.0, 0.50, 0.15),
            L,
            V,
            False,
            False,
        ),
        ValidationBenchmarkSpec(
            "B11",
            "Strong circulation (Av=+0.20, beta=0.5)",
            SingleVortexFlow(0.50, 0.20, 0.0, 0.50, 0.15),
            L,
            V,
            False,
            False,
            True,
        ),
        ValidationBenchmarkSpec(
            "B12",
            "Two opposite-sign circulations (+0.08, -0.08)",
            MultiVortexFlow(
                beta=0.50,
                vortices=(
                    VortexSpec(0.08, -0.25, 0.35, 0.15),
                    VortexSpec(-0.08, 0.25, 0.65, 0.15),
                ),
            ),
            L,
            V,
            False,
            False,
        ),
        ValidationBenchmarkSpec(
            "B13",
            "Faster-than-still-water offset transverse current (Xc=-0.15, Av=+0.15)",
            SingleVortexFlow(0.50, 0.15, -0.15, 0.50, 0.15),
            L,
            V,
            False,
            False,
            True,
        ),
    ]


def run_global_validation_benchmarks(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> tuple[dict[str, pd.DataFrame], dict[str, HJBSolution], dict[str, Any]]:
    """Run shooting resolution, direct-control mesh, and HJB grid/domain convergence across B1..B13."""
    benchmarks = build_validation_benchmarks(config, repo)
    scan_sizes = [int(s) for s in config.shooting["heading_scan_sizes"]]
    dc_meshes = [int(m) for m in config.maneuverability["direct_control_mesh_sizes"]]
    hjb_levels = config.effective_hjb_levels()
    finest_pair = config.effective_hjb_finest_for_selected()

    if config.mode == "quick":
        scan_sizes = [181, 361]
        dc_meshes = [60, 100]

    shoot_conv_rows: list[dict[str, Any]] = []
    shoot_branch_rows: list[dict[str, Any]] = []
    dc_conv_rows: list[dict[str, Any]] = []
    hjb_conv_rows: list[dict[str, Any]] = []
    hjb_dom_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    feas_rows: list[dict[str, Any]] = []
    evid_rows: list[dict[str, Any]] = []

    saved_hjb_solutions: dict[str, HJBSolution] = {}
    scan_profile_b11: dict[str, Any] = {}

    x_init_lo = float(config.hjb["initial_x_min"])
    x_init_hi = float(config.hjb["initial_x_max"])
    r_units = float(config.hjb["target_radius_grid_units"])

    for bspec in benchmarks:
        bid = bspec.benchmark_id
        L = bspec.river_width_m
        V = bspec.boat_speed_m_s
        fl = bspec.flow

        # 1. Exact or certified 1D reference (where applicable)
        cert_tau = math.nan
        cert_time = math.nan
        cert_status = "not_applicable_2d"
        cert_gap = math.nan
        cert_res: NavigationResult | None = None
        if bspec.is_longitudinal_1d and isinstance(fl, LongitudinalFlow):
            if isinstance(fl, StillWaterFlow):
                cert_res = solve_still_water(L, V)
            elif isinstance(fl, UniformLongitudinalFlow):
                cert_res = solve_uniform_current(L, V, fl.current_speed)
            else:
                cert_res = solve_optimal_longitudinal(fl, L, V, n_samples=501, include_junction_samples=True)
            cert_status = cert_res.status.value
            if cert_res.success:
                cert_tau = cert_res.normalized_time
                cert_time = cert_res.crossing_time
                cert_gap = 0.0 if cert_res.optimality_gap is None else float(cert_res.optimality_gap)

        # 2. Zermelo shooting convergence across scan resolutions (181, 721, 1441)
        best_shoot: NavigationResult | None = None
        for n_sc in scan_sizes:
            want_scan_diag = (bid == "B11" and n_sc == scan_sizes[-1])
            rz = solve_zermelo_cross_river(
                fl, L, V, n_scan=n_sc, n_samples=501, record_scan=want_scan_diag
            )
            if want_scan_diag and "scan_diagnostics" in rz.metadata:
                scan_profile_b11 = dict(rz.metadata["scan_diagnostics"])
                scan_profile_b11["candidates"] = rz.metadata.get("candidates", [])
            best_shoot = rz
            cands_z: list[NavigationResult] = list(rz.metadata.get("candidates", [rz] if rz.success else []))
            shoot_conv_rows.append(
                {
                    "benchmark_id": bid,
                    "description": bspec.description,
                    "n_heading_scan": n_sc,
                    "converged": rz.success,
                    "solver_status": rz.status.value,
                    "num_distinct_candidates": len(cands_z),
                    "fastest_tau": rz.normalized_time if rz.success else math.nan,
                    "fastest_time_s": rz.crossing_time if rz.success else math.nan,
                    "endpoint_error_dimless": (rz.endpoint_error / L) if rz.success else math.nan,
                }
            )
            if n_sc == scan_sizes[-1]:
                for rank_i, cr in enumerate(cands_z):
                    shoot_branch_rows.append(
                        {
                            "benchmark_id": bid,
                            "branch_rank": rank_i + 1,
                            "initial_heading_rad": float(cr.heading[0]),
                            "initial_heading_deg": math.degrees(float(cr.heading[0])),
                            "tau_f": cr.normalized_time,
                            "crossing_time_s": cr.crossing_time,
                            "endpoint_error_dimless": cr.endpoint_error / L,
                            "min_X": float(np.min(cr.x)) / L,
                            "max_X": float(np.max(cr.x)) / L,
                            "min_Y": float(np.min(cr.y)) / L,
                            "max_Y": float(np.max(cr.y)) / L,
                            "solver_tag": str(cr.metadata.get("solver", "zermelo_cross_river_1d")),
                        }
                    )

        # 3. Independent direct optimal-control collocation mesh convergence
        best_dc: NavigationResult | None = None
        # Focus full 3-mesh sweep on key 2D + boundary-assisted benchmarks; use first 2 meshes on simple 1D benchmarks
        meshes_for_case = dc_meshes if (not bspec.has_exact_closed_form) else dc_meshes[:2]
        if bid == "B3":
            meshes_for_case = [dc_meshes[0]]

        prev_dc_tau = math.nan
        for nm in meshes_for_case:
            seeds_dc: list[NavigationResult] = []
            if best_dc is not None and best_dc.success:
                seeds_dc.append(best_dc)
            elif best_shoot is not None and best_shoot.success:
                seeds_dc.extend(list(best_shoot.metadata.get("candidates", [best_shoot])))
            elif cert_res is not None and cert_res.success:
                seeds_dc.append(cert_res)

            rdc = solve_direct_control_2d(
                fl, L, V, n_intervals=nm, seed_results=seeds_dc if seeds_dc else None, n_samples=501
            )
            best_dc = rdc
            rel_mesh_chg = (
                100.0 * abs(rdc.normalized_time - prev_dc_tau) / prev_dc_tau
                if (rdc.success and math.isfinite(prev_dc_tau) and prev_dc_tau > 0)
                else math.nan
            )
            if rdc.success:
                prev_dc_tau = rdc.normalized_time

            dc_conv_rows.append(
                {
                    "benchmark_id": bid,
                    "description": bspec.description,
                    "n_intervals": nm,
                    "converged": rdc.success,
                    "tau_direct_control": rdc.normalized_time if rdc.success else math.nan,
                    "time_direct_control_s": rdc.crossing_time if rdc.success else math.nan,
                    "mesh_rel_change_pct": rel_mesh_chg,
                    "max_collocation_defect_dimless": float(
                        rdc.metadata.get("max_collocation_defect_dimless", math.nan)
                    ),
                    "ode_endpoint_error_dimless": float(
                        rdc.metadata.get("ode_endpoint_error_dimless", math.nan)
                    ),
                }
            )

        # 4. Principled HJB longitudinal domain bound & grid convergence (Sections 12.4-12.5)
        tau_ref_for_bound = (
            cert_tau
            if math.isfinite(cert_tau)
            else (
                best_shoot.normalized_time
                if (best_shoot is not None and best_shoot.success)
                else (best_dc.normalized_time if (best_dc is not None and best_dc.success) else 2.5)
            )
        )
        bound_det = compute_longitudinal_domain_bound_details(fl, L, V, tau_ref_for_bound)
        m_x_bound = float(bound_det["m_x_bound"])
        r_sufficient = float(bound_det["r_bound"])
        bound_type = str(bound_det["bound_type"])
        is_rigorous_bound = bool(bound_det["is_rigorous_upper_bound"])
        sampled_r_est = float(bound_det["sampled_r_estimate"])
        r_dom = min(3.0, max(abs(x_init_lo), abs(x_init_hi), min(2.6, r_sufficient + 0.1)))

        levels_case = list(hjb_levels)
        if bspec.use_finest_hjb and finest_pair not in levels_case:
            levels_case.append(finest_pair)

        coarse_sol: HJBSolution | None = None
        for h_sp, m_hdg in levels_case:
            h_sol = solve_hjb_minimum_time(
                fl,
                L,
                V,
                grid_spacing_h=h_sp,
                n_headings=m_hdg,
                x_domain=(-r_dom, r_dom),
                target_radius_grid_units=r_units,
                coarse_init=coarse_sol,
                n_samples=501,
            )
            coarse_sol = h_sol
            hjb_conv_rows.append(
                {
                    "benchmark_id": bid,
                    "description": bspec.description,
                    "grid_spacing_h": h_sol.grid_spacing_h,
                    "n_headings": h_sol.n_headings,
                    "dtau": h_sol.dtau,
                    "x_min": h_sol.x_domain[0],
                    "x_max": h_sol.x_domain[1],
                    "domain_bound_type": bound_type,
                    "analytical_or_exact_R_bound": r_sufficient if is_rigorous_bound else math.nan,
                    "sampled_grid_R_estimate": sampled_r_est,
                    "domain_covers_rigorous_upper_bound": bool(is_rigorous_bound and (r_dom >= r_sufficient - 1e-9)),
                    "reachable": h_sol.reachable,
                    "hjb_value_tau": h_sol.value_at_start_tau if h_sol.reachable else math.nan,
                    "hjb_value_time_s": h_sol.value_at_start_time_s if h_sol.reachable else math.nan,
                    "extracted_route_tau": h_sol.extracted_result.normalized_time
                    if h_sol.extracted_result.success
                    else math.nan,
                    "extracted_route_ode_endpoint_err_m": float(
                        h_sol.extracted_result.metadata.get("independent_ode_endpoint_error_m", math.nan)
                    )
                    if h_sol.extracted_result.success
                    else math.nan,
                    "n_iterations": h_sol.n_iterations,
                    "final_bellman_residual": h_sol.final_bellman_residual,
                }
            )

        assert coarse_sol is not None
        if bid in ("B5", "B9", "B11", "B12", "B13"):
            saved_hjb_solutions[bid] = coarse_sol

        # Domain-expansion convergence check on selected cases B5, B9, B11 (Section 12.5 & P3F-5)
        if bid in ("B5", "B9", "B11"):
            for r_test in (1.0, 1.5, 2.0, round(max(2.4, min(3.2, r_sufficient)), 2)):
                hs_d = solve_hjb_minimum_time(
                    fl,
                    L,
                    V,
                    grid_spacing_h=0.02,
                    n_headings=64,
                    x_domain=(-r_test, r_test),
                    target_radius_grid_units=r_units,
                )
                hjb_dom_rows.append(
                    {
                        "benchmark_id": bid,
                        "half_domain_R": r_test,
                        "domain_bound_type": bound_type,
                        "M_x_bound": m_x_bound,
                        "analytical_or_exact_R_bound": r_sufficient if is_rigorous_bound else math.nan,
                        "sampled_grid_R_estimate": sampled_r_est,
                        "domain_covers_rigorous_upper_bound": bool(
                            is_rigorous_bound and (r_test >= r_sufficient - 1e-9)
                        ),
                        "domain_covers_sampled_estimate": bool(r_test >= sampled_r_est - 1e-9),
                        "grid_spacing_h": hs_d.grid_spacing_h,
                        "hjb_value_tau": hs_d.value_at_start_tau if hs_d.reachable else math.nan,
                    }
                )

        # Independent continuous trajectory feasibility verification (Section 12.10 & Task P3F-4)
        dimless_fl = (
            LongitudinalAs2DFlow(fl).as_dimensionless(L, V)
            if isinstance(fl, LongitudinalFlow)
            else fl.as_dimensionless(L, V)
        )
        for m_name, cand_r in (
            ("certified_1d", cert_res),
            ("zermelo_shooting", best_shoot),
            ("direct_control", best_dc),
            ("hjb_extracted", coarse_sol.extracted_result),
        ):
            if cand_r is None or not cand_r.success or cand_r.time.size < 2:
                continue
            kr_c = evaluate_trajectory_kinematics(cand_r, fl, boat_speed=V, river_width=L)
            t_u, u_idx = np.unique(cand_r.time, return_index=True)
            tau_cand_f = cand_r.normalized_time
            s_sched = (t_u / max(float(t_u[-1]), 1e-12)) if t_u[-1] > 0 else np.linspace(0.0, 1.0, t_u.size)
            ode_chk = integrate_continuous_control_feasibility(
                dimless_fl,
                0.0,
                0.0,
                0.0,
                1.0,
                tau_cand_f,
                s_sched,
                cand_r.heading[u_idx],
            )
            ode_err_dim = float(ode_chk["ode_endpoint_error_dimless"])
            ode_min_y = float(ode_chk["ode_min_Y"])
            ode_max_y = float(ode_chk["ode_max_Y"])
            ode_dom_viol = float(ode_chk.get("ode_domain_violation_dimless", max(0.0, -ode_min_y, ode_max_y - 1.0)))
            y_min_v = float(np.min(cand_r.y)) / L
            y_max_v = float(np.max(cand_r.y)) / L
            in_dom_ode = bool(math.isfinite(ode_dom_viol) and ode_dom_viol <= 5e-4)
            feas_rows.append(
                {
                    "benchmark_id": bid,
                    "method": m_name,
                    "tau": tau_cand_f,
                    "crossing_time_s": cand_r.crossing_time,
                    "reported_endpoint_error_dimless": cand_r.endpoint_error / L,
                    "independent_ode_endpoint_error_dimless": ode_err_dim,
                    "independent_ode_endpoint_error_m": ode_err_dim * L,
                    "independent_ode_min_Y": ode_min_y,
                    "independent_ode_max_Y": ode_max_y,
                    "independent_ode_domain_violation_dimless": ode_dom_viol,
                    "fd_kinematic_ode_residual_m_s": kr_c.fd_speed_residual_m_s,
                    "integrated_displacement_residual_m": kr_c.integrated_displacement_residual_m,
                    "sampled_min_Y": y_min_v,
                    "sampled_max_Y": y_max_v,
                    "continuous_in_domain_feasible": in_dom_ode,
                }
            )

        # Consolidated independent solver comparison & Section 12.8 optimality evidence level
        sh_tau = best_shoot.normalized_time if (best_shoot is not None and best_shoot.success) else math.nan
        dc_tau = best_dc.normalized_time if (best_dc is not None and best_dc.success) else math.nan
        hj_tau = coarse_sol.value_at_start_tau if coarse_sol.reachable else math.nan
        hj_ext_tau = (
            coarse_sol.extracted_result.normalized_time
            if coarse_sol.extracted_result.success
            else math.nan
        )

        dc_vs_sh_pct = (
            100.0 * (dc_tau - sh_tau) / sh_tau
            if (math.isfinite(dc_tau) and math.isfinite(sh_tau) and sh_tau > 0)
            else math.nan
        )
        ref_tau_cmp = cert_tau if math.isfinite(cert_tau) else (sh_tau if math.isfinite(sh_tau) else dc_tau)
        hj_vs_ref_pct = (
            100.0 * (hj_tau - ref_tau_cmp) / ref_tau_cmp
            if (math.isfinite(hj_tau) and math.isfinite(ref_tau_cmp) and ref_tau_cmp > 0)
            else math.nan
        )

        # Assign Section 12.8 evidence level strictly without overclaiming formal proof on 2D fields!
        if bid == "B3" and (not coarse_sol.reachable) and (not math.isfinite(cert_tau)):
            ev_level = 5
            ev_term = "globally_certified_unreachable"
        elif bspec.has_exact_closed_form and math.isfinite(cert_tau):
            ev_level = 5
            ev_term = "globally_certified_minimum_closed_form"
        elif bspec.is_longitudinal_1d and math.isfinite(cert_gap) and abs(cert_gap) <= 1e-7:
            ev_level = 5
            ev_term = "globally_certified_minimum_duality_bound"
        elif (
            math.isfinite(sh_tau)
            and math.isfinite(dc_tau)
            and math.isfinite(hj_tau)
            and abs(dc_vs_sh_pct) <= 0.25
            and abs(hj_vs_ref_pct) <= 1.25
        ):
            ev_level = 4
            ev_term = "numerically_corroborated_minimum"
        elif math.isfinite(sh_tau):
            ev_level = 3
            ev_term = "fastest_computed_extremal"
        elif math.isfinite(dc_tau) or math.isfinite(hj_ext_tau):
            ev_level = 1
            ev_term = "feasible_solution"
        else:
            ev_level = 0
            ev_term = "unresolved"

        comp_rec = {
            "benchmark_id": bid,
            "description": bspec.description,
            "is_longitudinal_1d": bspec.is_longitudinal_1d,
            "certified_1d_status": cert_status,
            "certified_1d_tau": cert_tau,
            "certified_1d_optimality_gap": cert_gap,
            "shooting_tau": sh_tau,
            "shooting_num_branches": int(best_shoot.metadata.get("num_candidates", 0))
            if (best_shoot and best_shoot.success)
            else 0,
            "direct_control_tau": dc_tau,
            "hjb_finest_h": coarse_sol.grid_spacing_h,
            "hjb_value_tau": hj_tau,
            "hjb_extracted_route_tau": hj_ext_tau,
            "direct_vs_shooting_rel_diff_pct": dc_vs_sh_pct,
            "hjb_vs_reference_rel_diff_pct": hj_vs_ref_pct,
            "evidence_level": ev_level,
            "appropriate_terminology": ev_term,
        }
        comp_rows.append(comp_rec)
        evid_rows.append(
            {
                "benchmark_id": bid,
                "description": bspec.description,
                "evidence_level": ev_level,
                "appropriate_terminology": ev_term,
                "has_explicit_continuous_lower_bound": bool(ev_level == 5),
                "shooting_corroborated_by_direct_control": bool(
                    math.isfinite(dc_vs_sh_pct) and abs(dc_vs_sh_pct) <= 0.25
                ),
                "corroborated_by_global_hjb": bool(
                    (bid == "B3" and not coarse_sol.reachable)
                    or (math.isfinite(hj_vs_ref_pct) and abs(hj_vs_ref_pct) <= 1.25)
                ),
                "best_known_tau": ref_tau_cmp,
            }
        )

    tables = {
        "shooting_resolution_convergence": pd.DataFrame(shoot_conv_rows),
        "shooting_candidate_branches": pd.DataFrame(shoot_branch_rows),
        "direct_control_mesh_convergence": pd.DataFrame(dc_conv_rows),
        "hjb_grid_convergence": pd.DataFrame(hjb_conv_rows),
        "hjb_domain_convergence": pd.DataFrame(hjb_dom_rows),
        "independent_solver_comparison": pd.DataFrame(comp_rows),
        "continuous_trajectory_feasibility": pd.DataFrame(feas_rows),
        "optimality_evidence_summary": pd.DataFrame(evid_rows),
    }
    return tables, saved_hjb_solutions, {"b11_scan": scan_profile_b11}

