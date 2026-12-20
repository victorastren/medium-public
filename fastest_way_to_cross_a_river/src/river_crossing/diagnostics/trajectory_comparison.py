"""Trajectory comparison metrics (E_x, Hausdorff) and open-loop arrival-error execution (Section 7.3, 7.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.spatial.distance import directed_hausdorff

from ..models import LongitudinalFlow
from ..results import NavigationResult, NavigationStatus


@dataclass(frozen=True)
class TrajectoryComparisonMetrics:
    """Spatial and temporal discrepancy between an approximate model trajectory and an empirical reference."""

    delta_time_s: float
    rel_delta_time_pct: float
    curved_segment_l2_ex_m: float
    curved_segment_max_abs_dx_m: float
    hausdorff_distance_m: float
    model_boundary_time_s: float
    reference_boundary_time_s: float
    delta_boundary_time_s: float
    model_boundary_length_m: float
    reference_boundary_length_m: float
    delta_boundary_length_m: float


@dataclass(frozen=True)
class OpenLoopExecutionResult:
    """Result of executing a model-planned heading schedule theta_m(t) in a true/empirical current (Section 7.5)."""

    planned_duration_s: float
    arrival_error_quadrature_m: float
    arrival_error_ode_m: float
    ode_quadrature_discrepancy_m: float
    executed_time_s: NDArray[np.float64]
    executed_x_m: NDArray[np.float64]
    executed_y_m: NDArray[np.float64]
    destination_transverse_error_m: float


def _extract_single_valued_curved_xy(
    res: NavigationResult,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract monotonic `(y_curved, x_curved)` along the crossing arc, excluding horizontal bank segments."""
    if not res.success or res.y.size < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    segs = res.metadata.get("segment_types")
    if isinstance(segs, list) and len(segs) == res.y.size:
        mask = np.array(
            [s in ("regular_crossing", "boundary_junction") for s in segs],
            dtype=bool,
        )
        y_c = np.asarray(res.y[mask], dtype=np.float64)
        x_c = np.asarray(res.x[mask], dtype=np.float64)
    elif res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
        t_up = float(res.metadata.get("upstream_bank_time_s", 0.0))
        j_bank = str(res.metadata.get("junction_bank", "start_bank_y0"))
        if j_bank == "start_bank_y0":
            mask = res.time >= t_up - 1e-12
        else:
            mask = res.time <= (res.crossing_time - t_up) + 1e-12
        y_c = np.asarray(res.y[mask], dtype=np.float64)
        x_c = np.asarray(res.x[mask], dtype=np.float64)
    else:
        y_c = np.asarray(res.y, dtype=np.float64)
        x_c = np.asarray(res.x, dtype=np.float64)

    if y_c.size < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # Deduplicate strictly increasing y coordinates
    order = np.argsort(y_c)
    y_s = y_c[order]
    x_s = x_c[order]
    keep = np.concatenate([[True], np.diff(y_s) > 1e-11])
    return y_s[keep], x_s[keep]


def compare_trajectories(
    model_res: NavigationResult,
    ref_res: NavigationResult,
    *,
    domain_width_m: float,
    n_y_grid: int = 1001,
) -> TrajectoryComparisonMetrics:
    """Compute crossing-time errors, curved-segment L2 error E_x, and whole-curve Hausdorff distance."""
    if not (
        model_res.success
        and ref_res.success
        and math.isfinite(model_res.crossing_time)
        and math.isfinite(ref_res.crossing_time)
    ):
        return TrajectoryComparisonMetrics(
            delta_time_s=math.nan,
            rel_delta_time_pct=math.nan,
            curved_segment_l2_ex_m=math.nan,
            curved_segment_max_abs_dx_m=math.nan,
            hausdorff_distance_m=math.nan,
            model_boundary_time_s=math.nan,
            reference_boundary_time_s=math.nan,
            delta_boundary_time_s=math.nan,
            model_boundary_length_m=math.nan,
            reference_boundary_length_m=math.nan,
            delta_boundary_length_m=math.nan,
        )

    dt = float(model_res.crossing_time - ref_res.crossing_time)
    rel_dt = 100.0 * dt / float(ref_res.crossing_time)

    ym, xm = _extract_single_valued_curved_xy(model_res)
    yr, xr = _extract_single_valued_curved_xy(ref_res)
    if ym.size >= 2 and yr.size >= 2:
        y_lo = max(float(ym[0]), float(yr[0]))
        y_hi = min(float(ym[-1]), float(yr[-1]))
        if y_hi > y_lo + 1e-9:
            y_grid = np.linspace(y_lo, y_hi, n_y_grid, dtype=np.float64)
            xm_g = np.interp(y_grid, ym, xm)
            xr_g = np.interp(y_grid, yr, xr)
            diff_x = xm_g - xr_g
            ex = math.sqrt(float(np.trapezoid(diff_x * diff_x, y_grid)) / float(domain_width_m))
            max_dx = float(np.max(np.abs(diff_x)))
        else:
            ex = math.nan
            max_dx = math.nan
    else:
        ex = math.nan
        max_dx = math.nan

    # Whole-trajectory symmetric Hausdorff distance on densely resampled polylines
    m_dense = model_res.resample(1001)
    r_dense = ref_res.resample(1001)
    pts_m = np.column_stack([m_dense.x, m_dense.y])
    pts_r = np.column_stack([r_dense.x, r_dense.y])
    d_mr = float(directed_hausdorff(pts_m, pts_r)[0])
    d_rm = float(directed_hausdorff(pts_r, pts_m)[0])
    haus = max(d_mr, d_rm)

    mb_t = (
        float(model_res.metadata.get("upstream_bank_time_s", 0.0))
        if model_res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
        else 0.0
    )
    rb_t = (
        float(ref_res.metadata.get("upstream_bank_time_s", 0.0))
        if ref_res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
        else 0.0
    )
    mb_l = (
        float(model_res.metadata.get("upstream_bank_distance_m", 0.0))
        if model_res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
        else 0.0
    )
    rb_l = (
        float(ref_res.metadata.get("upstream_bank_distance_m", 0.0))
        if ref_res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
        else 0.0
    )

    return TrajectoryComparisonMetrics(
        delta_time_s=dt,
        rel_delta_time_pct=rel_dt,
        curved_segment_l2_ex_m=ex,
        curved_segment_max_abs_dx_m=max_dx,
        hausdorff_distance_m=haus,
        model_boundary_time_s=mb_t,
        reference_boundary_time_s=rb_t,
        delta_boundary_time_s=mb_t - rb_t,
        model_boundary_length_m=mb_l,
        reference_boundary_length_m=rb_l,
        delta_boundary_length_m=mb_l - rb_l,
    )


def execute_heading_schedule_in_longitudinal_flow(
    planned_result: NavigationResult,
    planned_flow: LongitudinalFlow,
    actual_flow: LongitudinalFlow,
    *,
    boat_speed: float,
    verify_with_ode: bool = True,
) -> OpenLoopExecutionResult:
    """Execute model-m's planned heading schedule theta_m(t) in `actual_flow` (Section 7.5 & 9.8).

    Evaluates:
      1. Exact longitudinal integral formula:
         Delta x_arrival = int_0^{T_m} [u_actual(y_m(t)) - u_planned(y_m(t))] dt,
         including any planned horizontal bank compensation segments.
      2. Optional independent RK45 ODE integration of dr/dt = u_actual(y) e_x + V e_{theta_m(t)}.
    """
    if not planned_result.success or planned_result.time.size < 2 or not math.isfinite(planned_result.crossing_time):
        empty = np.empty(0, dtype=np.float64)
        return OpenLoopExecutionResult(
            planned_duration_s=math.nan,
            arrival_error_quadrature_m=math.nan,
            arrival_error_ode_m=math.nan,
            ode_quadrature_discrepancy_m=math.nan,
            executed_time_s=empty,
            executed_x_m=empty,
            executed_y_m=empty,
            destination_transverse_error_m=math.nan,
        )

    t_arr, uniq_idx = np.unique(planned_result.time, return_index=True)
    x_plan = planned_result.x[uniq_idx]
    y_plan = planned_result.y[uniq_idx]
    th_plan = np.unwrap(planned_result.heading[uniq_idx])

    u_act = np.asarray(actual_flow.velocity(y_plan), dtype=np.float64)
    u_pln = np.asarray(planned_flow.velocity(y_plan), dtype=np.float64)
    du = u_act - u_pln

    # Cumulative trapezoidal integral along planned dense time samples (exact at junctions when included)
    dt = np.diff(t_arr)
    cum_dx = np.concatenate([[0.0], np.cumsum(0.5 * (du[:-1] + du[1:]) * dt)])
    x_exec = x_plan + cum_dx

    dest = planned_result.metadata.get("destination", (0.0, actual_flow.river_width))
    dest_x = float(dest[0]) if isinstance(dest, (tuple, list)) else 0.0
    dest_y = float(dest[1]) if isinstance(dest, (tuple, list)) else float(actual_flow.river_width)

    arr_quad = float(x_exec[-1] - dest_x)
    y_err = float(y_plan[-1] - dest_y)

    if verify_with_ode:
        th_interp = interp1d(
            t_arr,
            th_plan,
            kind="linear",
            bounds_error=False,
            fill_value=(float(th_plan[0]), float(th_plan[-1])),
        )
        L_act = actual_flow.river_width

        def _rhs(t_val: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
            yv = float(np.clip(state[1], 0.0, L_act))
            th_v = float(th_interp(t_val))
            ux_v = float(actual_flow.velocity(yv))
            return np.array(
                [ux_v + boat_speed * math.cos(th_v), boat_speed * math.sin(th_v)],
                dtype=np.float64,
            )

        # Break ODE integration at any junction timestamp so piecewise heading kinks are exact
        t_junc = planned_result.metadata.get("junction_time_s")
        if (
            t_junc is not None
            and math.isfinite(float(t_junc))
            and float(t_arr[0]) < float(t_junc) < float(t_arr[-1])
        ):
            tj = float(t_junc)
            sol1 = solve_ivp(
                _rhs,
                (float(t_arr[0]), tj),
                np.array([float(x_plan[0]), float(y_plan[0])], dtype=np.float64),
                method="RK45",
                rtol=1e-9,
                atol=1e-11,
            )
            sol2 = solve_ivp(
                _rhs,
                (tj, float(t_arr[-1])),
                sol1.y[:, -1],
                method="RK45",
                rtol=1e-9,
                atol=1e-11,
            )
            x_ode_end = float(sol2.y[0, -1])
            y_ode_end = float(sol2.y[1, -1])
        else:
            sol = solve_ivp(
                _rhs,
                (float(t_arr[0]), float(t_arr[-1])),
                np.array([float(x_plan[0]), float(y_plan[0])], dtype=np.float64),
                method="RK45",
                rtol=1e-9,
                atol=1e-11,
            )
            x_ode_end = float(sol.y[0, -1])
            y_ode_end = float(sol.y[1, -1])

        arr_ode = x_ode_end - dest_x
        ode_diff = abs(arr_ode - arr_quad)
        y_err = y_ode_end - dest_y
    else:
        arr_ode = math.nan
        ode_diff = math.nan

    return OpenLoopExecutionResult(
        planned_duration_s=float(planned_result.crossing_time),
        arrival_error_quadrature_m=arr_quad,
        arrival_error_ode_m=arr_ode,
        ode_quadrature_discrepancy_m=ode_diff,
        executed_time_s=t_arr,
        executed_x_m=x_exec,
        executed_y_m=y_plan,
        destination_transverse_error_m=y_err,
    )

