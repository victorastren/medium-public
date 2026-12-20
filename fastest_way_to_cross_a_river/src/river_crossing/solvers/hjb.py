"""Monotone state-constrained semi-Lagrangian Hamilton-Jacobi-Bellman solver (Task P3-9, Sections 12.3-12.7)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from ..flows.empirical import EmpiricalLongitudinalFlow, RestrictedLongitudinalFlow
from ..flows.longitudinal import LongitudinalAs2DFlow
from ..flows.streamfunctions import MultiVortexFlow
from ..geometry import DEFAULT_TRAJECTORY_SAMPLES, Nondimensionalizer, validate_river_endpoints
from ..models import FlowField, LongitudinalFlow, validate_profile_width
from ..results import (
    NavigationResult,
    NavigationStatus,
    compute_arc_length,
    make_failed_result,
)
from .direct_control import integrate_continuous_control_feasibility

_WEIGHT_TOL = 1e-14


@dataclass
class HJBSolution:
    """Grid value function T(X, Y), convergence diagnostics, and extracted optimal route."""

    X_grid: NDArray[np.float64]          # (nx,)
    Y_grid: NDArray[np.float64]          # (ny,)
    value_function: NDArray[np.float64]  # (ny, nx), NaN where unreachable
    value_at_start_tau: float
    value_at_start_time_s: float
    reachable: bool
    grid_spacing_h: float
    n_headings: int
    dtau: float
    target_radius_dimless: float
    x_domain: tuple[float, float]
    n_iterations: int
    final_bellman_residual: float
    extracted_result: NavigationResult


def compute_longitudinal_domain_bound_details(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    tau_candidate: float,
    *,
    x_probe_range: tuple[float, float] = (-4.0, 4.0),
) -> dict[str, Any]:
    """Compute analytical upper bound (when available) and sampled grid estimate for `R <= M_x * tau / 2` (Task P3F-5).

    Never labels a finite-grid sampled maximum as a certified analytical bound.
    """
    if isinstance(flow, LongitudinalFlow):
        dimless = LongitudinalAs2DFlow(flow).as_dimensionless(river_width, boat_speed)
    else:
        dimless = flow.as_dimensionless(river_width, boat_speed)

    xp = np.linspace(x_probe_range[0], x_probe_range[1], 161, dtype=np.float64)
    yp = np.linspace(0.0, 1.0, 81, dtype=np.float64)
    XX, YY = np.meshgrid(xp, yp, indexing="xy")
    wx, _ = dimless.velocity_grid(XX, YY)
    sampled_m_x = float(np.max(np.abs(wx)) + 1.0)
    tau_c = float(tau_candidate)
    sampled_r = 0.5 * sampled_m_x * tau_c

    analytical_m_x = math.nan
    bound_type = "sampled_grid_estimate"
    is_rigorous = False

    if isinstance(flow, LongitudinalFlow):
        u_sup = max(abs(float(flow.max_velocity())), abs(float(flow.min_velocity()))) / float(boat_speed)
        analytical_m_x = 1.0 + u_sup
        is_emp = isinstance(flow, EmpiricalLongitudinalFlow) or (
            isinstance(flow, RestrictedLongitudinalFlow) and isinstance(flow.base_profile, EmpiricalLongitudinalFlow)
        )
        bound_type = "exact_spline_supremum" if is_emp else "analytical_upper_bound"
        is_rigorous = True
    elif isinstance(flow, MultiVortexFlow):
        bg_sup = abs(flow.beta) if flow.background == "uniform" else 1.5 * abs(flow.beta)
        vort_sup = sum(
            abs(v.amplitude) * (math.pi + 1.0 / (v.length_scale * math.sqrt(math.e)))
            for v in flow.vortices
        )
        analytical_m_x = 1.0 + bg_sup + vort_sup
        bound_type = "analytical_upper_bound"
        is_rigorous = True

    eff_m_x = analytical_m_x if is_rigorous else sampled_m_x
    eff_r = 0.5 * eff_m_x * tau_c
    return {
        "m_x_bound": eff_m_x,
        "r_bound": eff_r,
        "analytical_m_x_upper_bound": analytical_m_x,
        "analytical_r_upper_bound": (0.5 * analytical_m_x * tau_c) if is_rigorous else math.nan,
        "sampled_m_x_estimate": sampled_m_x,
        "sampled_r_estimate": sampled_r,
        "bound_type": bound_type,
        "is_rigorous_upper_bound": is_rigorous,
    }


def compute_sufficient_longitudinal_bound(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    tau_candidate: float,
    *,
    x_probe_range: tuple[float, float] = (-4.0, 4.0),
) -> tuple[float, float]:
    """Return `(M_x, R_bound)` using an analytical upper bound when available or a sampled estimate otherwise."""
    det = compute_longitudinal_domain_bound_details(
        flow, river_width, boat_speed, tau_candidate, x_probe_range=x_probe_range
    )
    return float(det["m_x_bound"]), float(det["r_bound"])


def _exact_local_constant_wind_time(
    dX: NDArray[np.float64],
    dY: NDArray[np.float64],
    wx: NDArray[np.float64],
    wy: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve `||d - tau * w||^2 == tau^2` for minimum positive travel time `tau` (`np.inf` if unreachable)."""
    dist2 = dX * dX + dY * dY
    w2 = wx * wx + wy * wy
    a_coef = 1.0 - w2
    b_coef = 2.0 * (dX * wx + dY * wy)
    c_coef = -dist2

    out = np.full_like(dist2, np.inf, dtype=np.float64)
    zero_mask = dist2 <= 1e-28
    out[zero_mask] = 0.0

    rem = ~zero_mask
    if not np.any(rem):
        return out

    ar = a_coef[rem]
    br = b_coef[rem]
    cr = c_coef[rem]
    disc = br * br - 4.0 * ar * cr
    tau_rem = np.full_like(ar, np.inf)

    # Case 1: |a| > 1e-12 and disc >= 0
    quad_ok = (np.abs(ar) > 1e-12) & (disc >= 0.0)
    if np.any(quad_ok):
        sq = np.sqrt(np.maximum(0.0, disc[quad_ok]))
        aq = ar[quad_ok]
        bq = br[quad_ok]
        r1 = (-bq - sq) / (2.0 * aq)
        r2 = (-bq + sq) / (2.0 * aq)
        best_r = np.full_like(r1, np.inf)
        best_r = np.where((r1 > 1e-14) & (r1 < best_r), r1, best_r)
        best_r = np.where((r2 > 1e-14) & (r2 < best_r), r2, best_r)
        tau_rem[quad_ok] = best_r

    # Case 2: |a| <= 1e-12 (sonic current ||w|| == 1): b * tau + c = 0 => tau = -c / b if b > 0
    lin_ok = (np.abs(ar) <= 1e-12) & (br > 1e-12)
    if np.any(lin_ok):
        r_lin = -cr[lin_ok] / br[lin_ok]
        tau_rem[lin_ok] = np.where(r_lin > 1e-14, r_lin, np.inf)

    out[rem] = tau_rem
    return out


def _safe_bilinear_eval_2d(
    X_grid: NDArray[np.float64],
    Y_grid: NDArray[np.float64],
    T_inf: NDArray[np.float64],
    X_q: NDArray[np.float64],
    Y_q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate bilinear interpolant of `T_inf` (with `np.inf` for unreachable nodes) without boundary leakage."""
    ny, nx = T_inf.shape
    hx = float(X_grid[-1] - X_grid[0]) / max(1, nx - 1)
    hy = float(Y_grid[-1] - Y_grid[0]) / max(1, ny - 1)
    dummy = ny * nx

    T_pad = np.empty(dummy + 1, dtype=np.float64)
    T_pad[:dummy] = T_inf.ravel()
    T_pad[dummy] = 0.0

    in_b = (
        (X_q >= float(X_grid[0]) - 1e-12)
        & (X_q <= float(X_grid[-1]) + 1e-12)
        & (Y_q >= float(Y_grid[0]) - 1e-12)
        & (Y_q <= float(Y_grid[-1]) + 1e-12)
    )
    fx = np.clip((X_q - float(X_grid[0])) / hx, 0.0, float(nx - 1))
    fy = np.clip((Y_q - float(Y_grid[0])) / hy, 0.0, float(ny - 1))
    i0 = np.minimum(np.floor(fx).astype(np.int32), nx - 2)
    j0 = np.minimum(np.floor(fy).astype(np.int32), ny - 2)
    ax = np.clip(fx - i0, 0.0, 1.0)
    ay = np.clip(fy - j0, 0.0, 1.0)

    w00 = (1.0 - ay) * (1.0 - ax)
    w10 = (1.0 - ay) * ax
    w01 = ay * (1.0 - ax)
    w11 = ay * ax

    base = j0 * nx + i0
    idx00 = np.where(in_b & (w00 > _WEIGHT_TOL), base, dummy)
    idx10 = np.where(in_b & (w10 > _WEIGHT_TOL), base + 1, dummy)
    idx01 = np.where(in_b & (w01 > _WEIGHT_TOL), base + nx, dummy)
    idx11 = np.where(in_b & (w11 > _WEIGHT_TOL), base + nx + 1, dummy)

    w00 = np.where(w00 > _WEIGHT_TOL, w00, 0.0)
    w10 = np.where(w10 > _WEIGHT_TOL, w10, 0.0)
    w01 = np.where(w01 > _WEIGHT_TOL, w01, 0.0)
    w11 = np.where(w11 > _WEIGHT_TOL, w11, 0.0)

    pen = np.where(in_b, 0.0, np.inf)
    return pen + w00 * T_pad[idx00] + w10 * T_pad[idx10] + w01 * T_pad[idx01] + w11 * T_pad[idx11]


def solve_hjb_minimum_time(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    grid_spacing_h: float = 0.02,
    n_headings: int = 64,
    x_domain: tuple[float, float] = (-2.0, 2.0),
    dtau_cfl: float = 0.65,
    target_radius_grid_units: float = 1.25,
    coarse_init: HJBSolution | None = None,
    max_iters: int = 1200,
    tol: float = 1e-8,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> HJBSolution:
    """Solve `1 + w . grad(T) - ||grad(T)|| = 0` via monotone state-constrained Gauss-Seidel semi-Lagrangian sweeps."""
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    if isinstance(flow, LongitudinalFlow):
        validate_profile_width(flow, river_width)
        dimless_flow = LongitudinalAs2DFlow(flow).as_dimensionless(river_width, boat_speed)
    else:
        dimless_flow = flow.as_dimensionless(river_width, boat_speed)

    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)

    h = float(grid_spacing_h)
    ny = max(5, int(round(1.0 / h)) + 1)
    hy = 1.0 / (ny - 1)

    x_lo = min(float(x_domain[0]), X_A - 2.0 * hy, X_B - 2.0 * hy)
    x_hi = max(float(x_domain[1]), X_A + 2.0 * hy, X_B + 2.0 * hy)
    i_lo = int(math.floor(x_lo / hy))
    i_hi = int(math.ceil(x_hi / hy))
    nx = i_hi - i_lo + 1
    X_grid = np.linspace(i_lo * hy, i_hi * hy, nx, dtype=np.float64)
    Y_grid = np.linspace(0.0, 1.0, ny, dtype=np.float64)
    hx = float(X_grid[1] - X_grid[0])

    XX, YY = np.meshgrid(X_grid, Y_grid, indexing="xy")  # shape (ny, nx)
    wx_0, wy_0 = dimless_flow.velocity_grid(XX, YY)
    max_vg = float(np.max(np.hypot(wx_0, wy_0)) + 1.0)
    dtau = float(dtau_cfl) * hy / max(1.0, max_vg)

    r_target = max(float(target_radius_grid_units) * hy, 1.6 * hy)

    # Exact constant-wind travel-time pinning inside target neighborhood ||r - r_B|| <= r_target
    dX_B = X_B - XX
    dY_B = Y_B - YY
    dist_B = np.hypot(dX_B, dY_B)
    w_B = dimless_flow.velocity(X_B, Y_B)
    wx_avg = 0.5 * (wx_0 + float(w_B[0]))
    wy_avg = 0.5 * (wy_0 + float(w_B[1]))

    in_target_ball = dist_B <= r_target
    local_tau = _exact_local_constant_wind_time(
        dX_B[in_target_ball],
        dY_B[in_target_ball],
        wx_avg[in_target_ball],
        wy_avg[in_target_ball],
    )
    pinned_mask = np.zeros((ny, nx), dtype=bool)
    pinned_vals = np.full((ny, nx), np.inf, dtype=np.float64)
    pinned_sub_ok = np.isfinite(local_tau)
    ball_indices = np.where(in_target_ball)
    pinned_mask[ball_indices[0][pinned_sub_ok], ball_indices[1][pinned_sub_ok]] = True
    pinned_vals[ball_indices[0][pinned_sub_ok], ball_indices[1][pinned_sub_ok]] = local_tau[pinned_sub_ok]

    j_B_near = int(np.argmin(np.abs(Y_grid - Y_B)))
    i_B_near = int(np.argmin(np.abs(X_grid - X_B)))
    if math.hypot(float(X_grid[i_B_near] - X_B), float(Y_grid[j_B_near] - Y_B)) <= 1e-12:
        pinned_mask[j_B_near, i_B_near] = True
        pinned_vals[j_B_near, i_B_near] = 0.0

    # Discrete heading angles including exact bank-tangent angles 0 and pi
    M = max(8, int(n_headings))
    if M % 2 == 1:
        M += 1
    thetas = np.linspace(0.0, 2.0 * math.pi, M, endpoint=False, dtype=np.float64)
    cos_all = np.cos(thetas)[:, None]  # (M, 1)
    sin_all = np.sin(thetas)[:, None]  # (M, 1)

    n_nodes = ny * nx
    dummy = n_nodes
    y_tol = 1e-13

    # Precompute row-wise zero-leakage bilinear stencils (cache-friendly (M, nx) slices)
    row_stencils: list[
        tuple[
            NDArray[np.bool_],     # upd_row (nx,)
            NDArray[np.float64],   # pen (M, n_upd)
            NDArray[np.int32],     # idx00 (M, n_upd)
            NDArray[np.int32],     # idx10 (M, n_upd)
            NDArray[np.int32],     # idx01 (M, n_upd)
            NDArray[np.int32],     # idx11 (M, n_upd)
            NDArray[np.float64],   # w00 (M, n_upd)
            NDArray[np.float64],   # w10 (M, n_upd)
            NDArray[np.float64],   # w01 (M, n_upd)
            NDArray[np.float64],   # w11 (M, n_upd)
        ]
    ] = []

    for j in range(ny):
        upd_row = ~pinned_mask[j]
        if not np.any(upd_row):
            empty_i = np.empty((M, 0), dtype=np.int32)
            empty_f = np.empty((M, 0), dtype=np.float64)
            row_stencils.append((upd_row, empty_f, empty_i, empty_i, empty_i, empty_i, empty_f, empty_f, empty_f, empty_f))
            continue

        x_r = X_grid[upd_row][None, :]           # (1, n_upd)
        y_r = float(Y_grid[j])
        wx_r = wx_0[j, upd_row][None, :]         # (1, n_upd)
        wy_r = wy_0[j, upd_row][None, :]         # (1, n_upd)

        vx_0 = wx_r + cos_all
        vy_0 = wy_r + sin_all
        spd_0 = np.hypot(vx_0, vy_0)
        dt_target = np.where(
            np.abs(vy_0) > 1e-6,
            1.05 * hy / np.maximum(np.abs(vy_0), 1e-6),
            1.05 * hx / np.maximum(np.abs(vx_0), 1e-6),
        )
        dt_step = np.where(spd_0 > 1e-7, np.minimum(dt_target, 3.0 * hy / np.maximum(spd_0, 1e-7)), 0.0)

        # State-constrained bank admissibility and exact bank-arrival time clipping
        adm_bank = np.ones_like(dt_step, dtype=bool)
        if j == 0:
            adm_bank &= vy_0 >= -y_tol
        elif j == ny - 1:
            adm_bank &= vy_0 <= y_tol

        dt_step = np.where(vy_0 > 1e-12, np.minimum(dt_step, (1.0 - y_r) / np.maximum(vy_0, 1e-12)), dt_step)
        dt_step = np.where(vy_0 < -1e-12, np.minimum(dt_step, y_r / np.maximum(-vy_0, 1e-12)), dt_step)

        X_mid = x_r + 0.5 * dt_step * vx_0
        Y_mid = np.clip(y_r + 0.5 * dt_step * vy_0, 0.0, 1.0)
        wx_m, wy_m = dimless_flow.velocity_grid(X_mid, Y_mid)
        vx_m = wx_m + cos_all
        vy_m = wy_m + sin_all

        if j == 0:
            adm_bank &= vy_m >= -y_tol
        elif j == ny - 1:
            adm_bank &= vy_m <= y_tol

        dt_step = np.where(vy_m > 1e-12, np.minimum(dt_step, (1.0 - y_r) / np.maximum(vy_m, 1e-12)), dt_step)
        dt_step = np.where(vy_m < -1e-12, np.minimum(dt_step, y_r / np.maximum(-vy_m, 1e-12)), dt_step)

        X_nxt = x_r + dt_step * vx_m
        Y_nxt = np.clip(y_r + dt_step * vy_m, 0.0, 1.0)
        adm = (
            adm_bank
            & (spd_0 > 1e-7)
            & (dt_step > 1e-12)
            & (X_nxt >= float(X_grid[0]) - 1e-12)
            & (X_nxt <= float(X_grid[-1]) + 1e-12)
        )

        fx = np.clip((X_nxt - float(X_grid[0])) / hx, 0.0, float(nx - 1))
        fy = np.clip(Y_nxt / hy, 0.0, float(ny - 1))
        i0 = np.minimum(np.floor(fx).astype(np.int32), nx - 2)
        j0 = np.minimum(np.floor(fy).astype(np.int32), ny - 2)
        ax = np.clip(fx - i0, 0.0, 1.0)
        ay = np.clip(fy - j0, 0.0, 1.0)

        w00 = (1.0 - ay) * (1.0 - ax)
        w10 = (1.0 - ay) * ax
        w01 = ay * (1.0 - ax)
        w11 = ay * ax

        i_upd = np.where(upd_row)[0]
        self_flat = (j * nx + i_upd)[None, :]
        base = j0 * nx + i0
        c00 = base
        c10 = base + 1
        c01 = base + nx
        c11 = base + nx + 1

        s00 = adm & (c00 == self_flat)
        s10 = adm & (c10 == self_flat)
        s01 = adm & (c01 == self_flat)
        s11 = adm & (c11 == self_flat)
        w_self = (
            np.where(s00, w00, 0.0)
            + np.where(s10, w10, 0.0)
            + np.where(s01, w01, 0.0)
            + np.where(s11, w11, 0.0)
        )
        adm_move = adm & (w_self < 1.0 - 1e-11)
        inv_denom = np.where(adm_move, 1.0 / np.maximum(1e-12, 1.0 - w_self), 0.0)

        use00 = adm_move & (~s00) & (w00 > _WEIGHT_TOL)
        use10 = adm_move & (~s10) & (w10 > _WEIGHT_TOL)
        use01 = adm_move & (~s01) & (w01 > _WEIGHT_TOL)
        use11 = adm_move & (~s11) & (w11 > _WEIGHT_TOL)

        idx00 = np.where(use00, c00, dummy).astype(np.int32)
        idx10 = np.where(use10, c10, dummy).astype(np.int32)
        idx01 = np.where(use01, c01, dummy).astype(np.int32)
        idx11 = np.where(use11, c11, dummy).astype(np.int32)

        w00 = np.where(use00, w00 * inv_denom, 0.0)
        w10 = np.where(use10, w10 * inv_denom, 0.0)
        w01 = np.where(use01, w01 * inv_denom, 0.0)
        w11 = np.where(use11, w11 * inv_denom, 0.0)
        pen = np.where(adm_move, dt_step * inv_denom, np.inf)

        row_stencils.append((upd_row, pen, idx00, idx10, idx01, idx11, w00, w10, w01, w11))

    # Initialize padded 1D value array T_pad (length ny * nx + 1, with T_pad[dummy] == 0.0)
    T_init = np.full((ny, nx), np.inf, dtype=np.float64)
    if coarse_init is not None and coarse_init.reachable:
        c_inf = np.where(np.isfinite(coarse_init.value_function), coarse_init.value_function, np.inf)
        T_init = _safe_bilinear_eval_2d(coarse_init.X_grid, coarse_init.Y_grid, c_inf, XX, YY)

    T_init[pinned_mask] = pinned_vals[pinned_mask]

    T_pad = np.empty(dummy + 1, dtype=np.float64)
    T_pad[:dummy] = T_init.ravel()
    T_pad[dummy] = 0.0

    final_res = math.inf
    it_used = 0
    row_down = list(range(ny - 1, -1, -1))
    row_up = list(range(ny))

    for it in range(1, max_iters + 1):
        it_used = it
        T_prev = T_pad[:dummy].copy()
        row_order = row_down if (it % 2 == 1) else row_up

        for j in row_order:
            upd_row, pen, idx00, idx10, idx01, idx11, w00, w10, w01, w11 = row_stencils[j]
            if pen.shape[1] == 0:
                continue
            cand = (
                pen
                + w00 * T_pad[idx00]
                + w10 * T_pad[idx10]
                + w01 * T_pad[idx01]
                + w11 * T_pad[idx11]
            )
            row_slice = T_pad[j * nx : (j + 1) * nx]
            row_slice[upd_row] = np.min(cand, axis=0)

        T_curr = T_pad[:dummy]
        fin_curr = np.isfinite(T_curr)
        fin_prev = np.isfinite(T_prev)

        # If reachability mask changed on this sweep, continue iterating
        if not np.array_equal(fin_curr, fin_prev):
            final_res = math.inf
            continue

        if not np.any(fin_curr & (~pinned_mask.ravel())):
            final_res = 0.0
            break

        final_res = float(np.max(np.abs(T_curr[fin_curr] - T_prev[fin_curr])))
        if final_res <= tol:
            break

    T_mat = T_pad[:dummy].reshape((ny, nx)).copy()
    tau_start = float(
        _safe_bilinear_eval_2d(
            X_grid,
            Y_grid,
            T_mat,
            np.array([X_A], dtype=np.float64),
            np.array([Y_A], dtype=np.float64),
        )[0]
    )
    reachable = bool(math.isfinite(tau_start))
    T_clean = np.where(np.isfinite(T_mat), T_mat, math.nan)

    if not reachable:
        failed_nav = make_failed_result(
            status=NavigationStatus.UNREACHABLE,
            crossing_time=math.inf,
            normalized_time=math.inf,
            metadata={
                "solver": "hjb_semi_lagrangian",
                "grid_spacing_h": hy,
                "n_headings": M,
                "n_iterations": it_used,
                "reason": "Start state lies outside reachable basin of HJB value function.",
            },
        )
        return HJBSolution(
            X_grid=X_grid,
            Y_grid=Y_grid,
            value_function=T_clean,
            value_at_start_tau=math.inf,
            value_at_start_time_s=math.inf,
            reachable=False,
            grid_spacing_h=hy,
            n_headings=M,
            dtau=dtau,
            target_radius_dimless=r_target,
            x_domain=(float(X_grid[0]), float(X_grid[-1])),
            n_iterations=it_used,
            final_bellman_residual=final_res,
            extracted_result=failed_nav,
        )

    extracted = _extract_hjb_optimal_trajectory(
        dimless_flow=dimless_flow,
        X_grid=X_grid,
        Y_grid=Y_grid,
        T_mat=T_mat,
        scaler=scaler,
        pt_a=pt_a,
        pt_b=pt_b,
        tau_hjb=tau_start,
        hy=hy,
        thetas_discrete=thetas,
        x_bounds=(float(X_grid[0]), float(X_grid[-1])),
        r_target=r_target,
        n_samples=n_samples,
    )

    return HJBSolution(
        X_grid=X_grid,
        Y_grid=Y_grid,
        value_function=T_clean,
        value_at_start_tau=tau_start,
        value_at_start_time_s=float(scaler.to_physical_time(tau_start)),
        reachable=True,
        grid_spacing_h=hy,
        n_headings=M,
        dtau=dtau,
        target_radius_dimless=r_target,
        x_domain=(float(X_grid[0]), float(X_grid[-1])),
        n_iterations=it_used,
        final_bellman_residual=final_res,
        extracted_result=extracted,
    )


def _extract_hjb_optimal_trajectory(
    dimless_flow: FlowField,
    X_grid: NDArray[np.float64],
    Y_grid: NDArray[np.float64],
    T_mat: NDArray[np.float64],
    scaler: Nondimensionalizer,
    pt_a: tuple[float, float],
    pt_b: tuple[float, float],
    tau_hjb: float,
    hy: float,
    thetas_discrete: NDArray[np.float64],
    x_bounds: tuple[float, float],
    r_target: float,
    n_samples: int,
) -> NavigationResult:
    """Trace greedy feedback trajectory `e_theta = argmin [dt + T(r_RK2(theta))]` from A to B."""
    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)

    step_dt = 0.45 * hy
    max_steps = max(500, int(math.ceil(3.5 * tau_hjb / max(step_dt, 1e-5))))

    tau_hist: list[float] = [0.0]
    X_hist: list[float] = [X_A]
    Y_hist: list[float] = [Y_A]
    th_hist: list[float] = []

    X_cur, Y_cur = X_A, Y_A
    tau_cur = 0.0
    reached_ball = False

    cos_d = np.cos(thetas_discrete)
    sin_d = np.sin(thetas_discrete)

    for _ in range(max_steps):
        if math.hypot(X_B - X_cur, Y_B - Y_cur) <= max(r_target, 1.1 * hy):
            reached_ball = True
            break

        w0 = dimless_flow.velocity(X_cur, Y_cur)
        Xm = X_cur + 0.5 * step_dt * (float(w0[0]) + cos_d)
        Ym = Y_cur + 0.5 * step_dt * (float(w0[1]) + sin_d)
        adm_m = (Ym >= -1e-12) & (Ym <= 1.0 + 1e-12)
        wx_m, wy_m = dimless_flow.velocity_grid(Xm, np.clip(Ym, 0.0, 1.0))
        Xn = X_cur + step_dt * (wx_m + cos_d)
        Yn = Y_cur + step_dt * (wy_m + sin_d)
        adm = (
            adm_m
            & (Yn >= -1e-12)
            & (Yn <= 1.0 + 1e-12)
            & (Xn >= x_bounds[0] - 1e-12)
            & (Xn <= x_bounds[1] + 1e-12)
        )
        if not np.any(adm):
            break

        vals = _safe_bilinear_eval_2d(
            X_grid,
            Y_grid,
            T_mat,
            Xn[adm],
            np.clip(Yn[adm], 0.0, 1.0),
        )
        if not np.any(np.isfinite(vals)):
            break
        adm_indices = np.where(adm)[0]
        best_local = int(np.argmin(vals))
        best_idx = int(adm_indices[best_local])
        th_best = float(thetas_discrete[best_idx])

        # Continuous local polish around th_best when strictly inside interior domain
        dth_win = 2.0 * math.pi / thetas_discrete.size
        if 2.0 * step_dt < Y_cur < 1.0 - 2.0 * step_dt:
            def _bellman_local(th_v: float) -> float:
                c = math.cos(th_v)
                s = math.sin(th_v)
                xm = X_cur + 0.5 * step_dt * (float(w0[0]) + c)
                ym = Y_cur + 0.5 * step_dt * (float(w0[1]) + s)
                if ym < 0.0 or ym > 1.0:
                    return 1e12
                wm = dimless_flow.velocity(xm, ym)
                xn = X_cur + step_dt * (float(wm[0]) + c)
                yn = Y_cur + step_dt * (float(wm[1]) + s)
                if yn < 0.0 or yn > 1.0 or xn < x_bounds[0] or xn > x_bounds[1]:
                    return 1e12
                v = float(
                    _safe_bilinear_eval_2d(
                        X_grid,
                        Y_grid,
                        T_mat,
                        np.array([xn], dtype=np.float64),
                        np.array([yn], dtype=np.float64),
                    )[0]
                )
                return v if math.isfinite(v) else 1e12

            opt_th = minimize_scalar(
                _bellman_local,
                bounds=(th_best - dth_win, th_best + dth_win),
                method="bounded",
                options={"xatol": 1e-6},
            )
            if float(opt_th.fun) < float(vals[best_local]):
                th_best = float(opt_th.x)

        c_b = math.cos(th_best)
        s_b = math.sin(th_best)
        xm_b = X_cur + 0.5 * step_dt * (float(w0[0]) + c_b)
        ym_b = min(1.0, max(0.0, Y_cur + 0.5 * step_dt * (float(w0[1]) + s_b)))
        wm_b = dimless_flow.velocity(xm_b, ym_b)
        X_cur = X_cur + step_dt * (float(wm_b[0]) + c_b)
        Y_cur = min(1.0, max(0.0, Y_cur + step_dt * (float(wm_b[1]) + s_b)))
        tau_cur += step_dt

        th_hist.append(th_best)
        tau_hist.append(tau_cur)
        X_hist.append(X_cur)
        Y_hist.append(Y_cur)

    # Close final short step inside target ball using exact local constant-wind heading
    if reached_ball and math.hypot(X_B - X_cur, Y_B - Y_cur) > 1e-12:
        w_cur = dimless_flow.velocity(X_cur, Y_cur)
        w_end = dimless_flow.velocity(X_B, Y_B)
        wx_a = 0.5 * (float(w_cur[0]) + float(w_end[0]))
        wy_a = 0.5 * (float(w_cur[1]) + float(w_end[1]))
        dt_rem = float(
            _exact_local_constant_wind_time(
                np.array([X_B - X_cur]),
                np.array([Y_B - Y_cur]),
                np.array([wx_a]),
                np.array([wy_a]),
            )[0]
        )
        if math.isfinite(dt_rem) and dt_rem > 1e-12:
            th_end = math.atan2((Y_B - Y_cur) / dt_rem - wy_a, (X_B - X_cur) / dt_rem - wx_a)
            th_hist.append(th_end)
            tau_cur += dt_rem
            tau_hist.append(tau_cur)
            X_hist.append(X_B)
            Y_hist.append(Y_B)

    if not th_hist:
        th_hist = [0.5 * math.pi]
    th_hist.append(th_hist[-1])

    tau_arr = np.asarray(tau_hist, dtype=np.float64)
    X_arr = np.asarray(X_hist, dtype=np.float64)
    Y_arr = np.asarray(Y_hist, dtype=np.float64)
    th_arr = np.asarray(th_hist, dtype=np.float64)

    wx_tr, wy_tr = dimless_flow.velocity_grid(X_arr, Y_arr)
    cur_vel = scaler.boat_speed * np.column_stack([wx_tr, wy_tr])
    gnd_vel = cur_vel + scaler.boat_speed * np.column_stack([np.cos(th_arr), np.sin(th_arr)])

    x_phys = np.asarray(scaler.to_physical_length(X_arr), dtype=np.float64)
    y_phys = np.asarray(scaler.to_physical_length(Y_arr), dtype=np.float64)
    t_phys = np.asarray(scaler.to_physical_time(tau_arr), dtype=np.float64)
    discrete_end_err_m = math.hypot(float(x_phys[-1] - pt_b[0]), float(y_phys[-1] - pt_b[1]))

    # Independently reintegrate the extracted heading schedule through the continuous spatially varying ODE (Task P3F-4)
    tau_tot = float(tau_arr[-1])
    if reached_ball and tau_tot > 1e-12 and tau_arr.size >= 2:
        tau_u, u_idx = np.unique(tau_arr, return_index=True)
        s_sched = tau_u / tau_tot
        ode_check = integrate_continuous_control_feasibility(
            dimless_flow, X_A, Y_A, X_B, Y_B, tau_tot, s_sched, th_arr[u_idx]
        )
    else:
        ode_check = {
            "ode_endpoint_error_dimless": math.nan,
            "ode_min_Y": math.nan,
            "ode_max_Y": math.nan,
            "ode_domain_violation_dimless": math.nan,
        }

    ode_end_err_dim = float(ode_check["ode_endpoint_error_dimless"])
    ode_end_err_m = ode_end_err_dim * scaler.river_width if math.isfinite(ode_end_err_dim) else discrete_end_err_m

    raw_res = NavigationResult(
        success=reached_ball,
        status=NavigationStatus.CANDIDATE_EXTREMAL if reached_ball else NavigationStatus.NUMERICAL_FAILURE,
        crossing_time=float(t_phys[-1]),
        normalized_time=tau_tot,
        time=t_phys,
        x=x_phys,
        y=y_phys,
        heading=th_arr,
        current_velocity=cur_vel,
        ground_velocity=gnd_vel,
        path_length=compute_arc_length(x_phys, y_phys),
        endpoint_error=ode_end_err_m,
        metadata={
            "solver": "hjb_extracted_feedback_route",
            "hjb_value_tau": tau_hjb,
            "hjb_value_time_s": float(scaler.to_physical_time(tau_hjb)),
            "extracted_vs_value_rel_diff": abs(tau_tot - tau_hjb) / max(tau_hjb, 1e-12),
            "discrete_extraction_endpoint_error_m": discrete_end_err_m,
            "independent_ode_endpoint_error_dimless": ode_end_err_dim,
            "independent_ode_endpoint_error_m": ode_end_err_m,
            "independent_ode_min_Y": float(ode_check["ode_min_Y"]),
            "independent_ode_max_Y": float(ode_check["ode_max_Y"]),
            "independent_ode_domain_violation_dimless": float(ode_check.get("ode_domain_violation_dimless", math.nan)),
            "start": pt_a,
            "destination": pt_b,
        },
    )
    return raw_res.resample(n_samples) if raw_res.success else raw_res
