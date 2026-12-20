"""Direct optimal-control collocation solvers for 2D minimum-time and steering-constrained navigation."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import minimize

from ..flows.longitudinal import LongitudinalAs2DFlow
from ..geometry import DEFAULT_TRAJECTORY_SAMPLES, Nondimensionalizer, validate_river_endpoints
from ..models import FlowField, LongitudinalFlow, validate_profile_width
from ..results import (
    NavigationResult,
    NavigationStatus,
    compute_arc_length,
    make_failed_result,
)


def _as_dimless_2d_flow(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
) -> FlowField:
    if isinstance(flow, LongitudinalFlow):
        validate_profile_width(flow, river_width)
        return LongitudinalAs2DFlow(flow).as_dimensionless(river_width, boat_speed)
    return flow.as_dimensionless(river_width, boat_speed)


def _eval_flow_and_jac_nodes(
    dimless_flow: FlowField,
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate `(wx, wy, dwx_dX, dwx_dY, dwy_dX, dwy_dY)` at N+1 collocation nodes."""
    return dimless_flow.velocity_and_jacobian_grid(X, Y)


def integrate_continuous_control_feasibility(
    dimless_flow: FlowField,
    X_A: float,
    Y_A: float,
    X_B: float,
    Y_B: float,
    tau_f: float,
    s_nodes: NDArray[np.float64],
    theta_nodes: NDArray[np.float64],
) -> dict[str, float]:
    """Independently integrate continuous ODE under piecewise-linear heading schedule theta(s)."""
    if tau_f <= 0.0 or not math.isfinite(tau_f):
        return {
            "ode_endpoint_error_dimless": math.nan,
            "ode_min_Y": math.nan,
            "ode_max_Y": math.nan,
        }
    th_unw = np.unwrap(theta_nodes)
    th_fn = interp1d(
        s_nodes * tau_f,
        th_unw,
        kind="linear",
        bounds_error=False,
        fill_value=(float(th_unw[0]), float(th_unw[-1])),
    )

    def _rhs(tau_v: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # Evaluate flow safely at boundary if z[1] drifts by floating-point epsilon, without altering z[1]
        yc_eval = min(1.0, max(0.0, float(z[1])))
        w = dimless_flow.velocity(float(z[0]), yc_eval)
        th_v = float(th_fn(tau_v))
        return np.array([float(w[0]) + math.cos(th_v), float(w[1]) + math.sin(th_v)], dtype=np.float64)

    sol = solve_ivp(
        _rhs,
        (0.0, tau_f),
        np.array([X_A, Y_A], dtype=np.float64),
        method="RK45",
        rtol=1e-9,
        atol=1e-11,
        dense_output=True,
    )
    if not sol.success or sol.sol is None:
        return {
            "ode_endpoint_error_dimless": math.nan,
            "ode_min_Y": math.nan,
            "ode_max_Y": math.nan,
        }
    tau_chk = np.linspace(0.0, tau_f, 801, dtype=np.float64)
    z_chk = sol.sol(tau_chk)
    err = math.hypot(float(z_chk[0, -1]) - X_B, float(z_chk[1, -1]) - Y_B)
    min_y = float(np.min(z_chk[1]))
    max_y = float(np.max(z_chk[1]))
    dom_viol = max(0.0, -min_y, max_y - 1.0)
    return {
        "ode_endpoint_error_dimless": err,
        "ode_min_Y": min_y,
        "ode_max_Y": max_y,
        "ode_domain_violation_dimless": dom_viol,
    }


def _run_dc2d_mesh_stage(
    dimless_flow: FlowField,
    X_A: float,
    Y_A: float,
    X_B: float,
    Y_B: float,
    Y_lo: float,
    Y_hi: float,
    N: int,
    trajectories_in: list[tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]],
    max_tau: float,
    maxiter: int,
    ftol: float,
) -> tuple[
    list[tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, float]],
    list[dict[str, Any]],
]:
    """Run trapezoidal collocation at mesh size `N` from supplied trajectory seeds and return distinct feasible branches."""
    h = 1.0 / N
    s_nodes = np.linspace(0.0, 1.0, N + 1, dtype=np.float64)
    n_int = N - 1
    idx_X = slice(0, n_int)
    idx_Y = slice(n_int, 2 * n_int)
    idx_th = slice(2 * n_int, 2 * n_int + (N + 1))
    idx_tau = 3 * N - 1
    n_vars = 3 * N

    def _unpack(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
        X_full = np.empty(N + 1, dtype=np.float64)
        Y_full = np.empty(N + 1, dtype=np.float64)
        X_full[0], X_full[-1] = X_A, X_B
        Y_full[0], Y_full[-1] = Y_A, Y_B
        X_full[1:-1] = z[idx_X]
        Y_full[1:-1] = z[idx_Y]
        th_full = z[idx_th]
        return X_full, Y_full, th_full, float(z[idx_tau])

    grad_obj = np.zeros(n_vars, dtype=np.float64)
    grad_obj[idx_tau] = 1.0

    def _obj(z: NDArray[np.float64]) -> float:
        return float(z[idx_tau])

    def _obj_jac(_z: NDArray[np.float64]) -> NDArray[np.float64]:
        return grad_obj

    def _eq_fun(z: NDArray[np.float64]) -> NDArray[np.float64]:
        Xf, Yf, thf, tau_v = _unpack(z)
        wx, wy = dimless_flow.velocity_grid(Xf, Yf)
        fx = wx + np.cos(thf)
        fy = wy + np.sin(thf)
        c_x = (Xf[1:] - Xf[:-1]) - 0.5 * h * tau_v * (fx[:-1] + fx[1:])
        c_y = (Yf[1:] - Yf[:-1]) - 0.5 * h * tau_v * (fy[:-1] + fy[1:])
        return np.concatenate([c_x, c_y])

    def _eq_jac(z: NDArray[np.float64]) -> NDArray[np.float64]:
        Xf, Yf, thf, tau_v = _unpack(z)
        wx, wy, j00, j01, j10, j11 = _eval_flow_and_jac_nodes(dimless_flow, Xf, Yf)
        c_th = np.cos(thf)
        s_th = np.sin(thf)
        fx = wx + c_th
        fy = wy + s_th
        alpha = 0.5 * h * tau_v

        J_mat = np.zeros((2 * N, n_vars), dtype=np.float64)
        ks = np.arange(N)

        k_left = ks[1:]
        col_left = k_left - 1
        J_mat[k_left, col_left] += -1.0 - alpha * j00[k_left]
        J_mat[k_left, n_int + col_left] += -alpha * j01[k_left]
        J_mat[N + k_left, col_left] += -alpha * j10[k_left]
        J_mat[N + k_left, n_int + col_left] += -1.0 - alpha * j11[k_left]

        k_right = ks[:-1]
        col_right = k_right
        J_mat[k_right, col_right] += 1.0 - alpha * j00[k_right + 1]
        J_mat[k_right, n_int + col_right] += -alpha * j01[k_right + 1]
        J_mat[N + k_right, col_right] += -alpha * j10[k_right + 1]
        J_mat[N + k_right, n_int + col_right] += 1.0 - alpha * j11[k_right + 1]

        th_offset = 2 * n_int
        J_mat[ks, th_offset + ks] += alpha * s_th[ks]
        J_mat[ks, th_offset + ks + 1] += alpha * s_th[ks + 1]
        J_mat[N + ks, th_offset + ks] += -alpha * c_th[ks]
        J_mat[N + ks, th_offset + ks + 1] += -alpha * c_th[ks + 1]

        J_mat[ks, idx_tau] = -0.5 * h * (fx[:-1] + fx[1:])
        J_mat[N + ks, idx_tau] = -0.5 * h * (fy[:-1] + fy[1:])
        return J_mat

    bounds: list[tuple[float | None, float | None]] = (
        [(-8.0, 8.0)] * n_int
        + [(Y_lo, Y_hi)] * n_int
        + [(-2.5 * math.pi, 3.5 * math.pi)] * (N + 1)
        + [(1e-3, max_tau)]
    )

    distinct_branches: list[tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, float]] = []
    branch_records: list[dict[str, Any]] = []

    for init_label, s_in, X_in, Y_in, th_in, tau_in in trajectories_in:
        z0 = np.empty(n_vars, dtype=np.float64)
        z0[idx_X] = np.interp(s_nodes, s_in, X_in)[1:-1]
        z0[idx_Y] = np.clip(np.interp(s_nodes, s_in, Y_in)[1:-1], Y_lo, Y_hi)
        z0[idx_th] = np.interp(s_nodes, s_in, np.unwrap(th_in))
        z0[idx_tau] = min(max_tau - 1e-3, max(1e-2, tau_in))

        res_opt = minimize(
            _obj,
            z0,
            jac=_obj_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "eq", "fun": _eq_fun, "jac": _eq_jac}],
            options={"maxiter": maxiter, "ftol": ftol, "disp": False},
        )
        eq_err = float(np.max(np.abs(_eq_fun(res_opt.x))))
        tau_cand = float(res_opt.x[idx_tau])
        feasible = bool(eq_err <= 5e-6 and 1e-3 < tau_cand < max_tau - 1e-3)
        branch_records.append(
            {
                "init_label": init_label,
                "n_intervals": N,
                "converged": bool(res_opt.success or feasible),
                "feasible": feasible,
                "tau_f": tau_cand,
                "max_collocation_defect": eq_err,
                "nit": int(res_opt.nit),
            }
        )
        if feasible:
            Xo, Yo, tho, _ = _unpack(res_opt.x)
            mean_x = float(np.mean(Xo))
            is_dup = False
            for idx_b, br in enumerate(distinct_branches):
                if abs(tau_cand - br[5]) <= 2e-3 and abs(mean_x - float(np.mean(br[2]))) <= 1.5e-2:
                    is_dup = True
                    if tau_cand < br[5]:
                        distinct_branches[idx_b] = (init_label, s_nodes, Xo, Yo, tho, tau_cand, eq_err)
                    break
            if not is_dup:
                distinct_branches.append((init_label, s_nodes, Xo, Yo, tho, tau_cand, eq_err))

    distinct_branches.sort(key=lambda b: b[5])
    return distinct_branches, branch_records


def solve_direct_control_2d(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    y_bounds_m: tuple[float, float] | None = None,
    n_intervals: int = 120,
    seed_results: list[NavigationResult] | None = None,
    max_tau: float = 40.0,
    maxiter: int = 450,
    ftol: float = 1e-10,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Solve 2D minimum-time problem directly via coarse-to-fine trapezoidal collocation (Section 12.2)."""
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    dimless_flow = _as_dimless_2d_flow(flow, river_width, boat_speed)

    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)
    if y_bounds_m is None:
        Y_lo, Y_hi = 0.0, 1.0
    else:
        Y_lo = float(y_bounds_m[0]) / river_width
        Y_hi = float(y_bounds_m[1]) / river_width

    N = int(n_intervals)
    if N < 10:
        raise ValueError(f"n_intervals must be >= 10, got {N}.")

    # Build multi-start initializations (Section 12.2): straight, upstream/downstream detours, supplied & perturbed seeds
    s_base = np.linspace(0.0, 1.0, 61, dtype=np.float64)
    Y_lin = np.clip(Y_A + (Y_B - Y_A) * s_base, Y_lo + 1e-4, Y_hi - 1e-4)
    X_lin = X_A + (X_B - X_A) * s_base
    init_trajs: list[tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]] = []

    if seed_results:
        for s_idx, sr in enumerate(seed_results):
            if sr.success and sr.time.size >= 2 and math.isfinite(sr.normalized_time):
                s_sr = np.linspace(0.0, 1.0, int(sr.x.size), dtype=np.float64)
                Xs = sr.x / river_width
                Ys = np.clip(sr.y / river_width, Y_lo, Y_hi)
                ths = np.unwrap(sr.heading)
                tau_s = min(max_tau - 1e-3, max(1e-2, sr.normalized_time))
                init_trajs.append((f"seed_candidate_{s_idx}", s_sr, Xs, Ys, ths, tau_s))
                # Perturbed version of fastest seed (Section 12.2)
                if s_idx == 0:
                    init_trajs.append(
                        (
                            "perturbed_seed_0",
                            s_sr,
                            Xs - 0.08 * np.sin(math.pi * s_sr),
                            Ys,
                            ths + 0.08 * np.cos(math.pi * s_sr),
                            tau_s * 1.05,
                        )
                    )

    for label, bow_x, th_seed, tau_seed in [
        ("straight_chord", 0.0, 0.65 * math.pi, 1.35),
        ("upstream_detour", -0.30, 0.78 * math.pi, 1.75),
        ("downstream_detour", 0.25, 0.55 * math.pi, 1.55),
        ("strong_upstream_arc", -0.65, 0.88 * math.pi, 2.40),
    ]:
        init_trajs.append(
            (
                label,
                s_base,
                X_lin + bow_x * np.sin(math.pi * s_base),
                Y_lin,
                np.full_like(s_base, th_seed),
                tau_seed,
            )
        )

    all_records: list[dict[str, Any]] = []
    if N <= 50:
        branches, recs = _run_dc2d_mesh_stage(
            dimless_flow, X_A, Y_A, X_B, Y_B, Y_lo, Y_hi, N, init_trajs, max_tau, maxiter, ftol
        )
        all_records.extend(recs)
    else:
        # Global multi-start basin discovery on fast coarse mesh N_explore = 36
        n_explore = 36
        branches, recs_c = _run_dc2d_mesh_stage(
            dimless_flow, X_A, Y_A, X_B, Y_B, Y_lo, Y_hi, n_explore, init_trajs, max_tau, min(maxiter, 250), max(ftol, 1e-8)
        )
        all_records.extend(recs_c)
        if not branches:
            return make_failed_result(
                status=NavigationStatus.NUMERICAL_FAILURE,
                metadata={
                    "solver": "direct_control_collocation_2d",
                    "n_intervals": N,
                    "branches": all_records,
                    "reason": "No multi-start direct-control collocation run satisfied defect tolerance.",
                },
            )

        # Progressive dyadic mesh refinement of all distinct competing branches up to target N
        mesh_ladder: list[int] = []
        m_cur = n_explore * 2
        while m_cur < N:
            mesh_ladder.append(m_cur)
            m_cur *= 2
        mesh_ladder.append(N)

        # Keep up to 3 fastest distinct competing branches for fine mesh continuation
        active_seeds = [(b[0], b[1], b[2], b[3], b[4], b[5]) for b in branches[:3]]
        # Also include high-resolution external seed directly on the final stage if provided
        if seed_results:
            for s_idx, sr in enumerate(seed_results[:1]):
                if sr.success and sr.x.size >= 80 and math.isfinite(sr.normalized_time):
                    s_sr = np.linspace(0.0, 1.0, int(sr.x.size), dtype=np.float64)
                    dup_hi = any(
                        abs(sr.normalized_time - b[5]) <= 2e-3 for b in active_seeds
                    )
                    if not dup_hi:
                        active_seeds.insert(
                            0,
                            (
                                f"fine_seed_{s_idx}",
                                s_sr,
                                sr.x / river_width,
                                np.clip(sr.y / river_width, Y_lo, Y_hi),
                                np.unwrap(sr.heading),
                                sr.normalized_time,
                            ),
                        )

        for m_stage in mesh_ladder:
            stage_it = min(maxiter, 90 if m_stage >= 180 else 160)
            stage_ftol = ftol if m_stage == N else max(ftol, 1e-9)
            branches, recs_s = _run_dc2d_mesh_stage(
                dimless_flow,
                X_A,
                Y_A,
                X_B,
                Y_B,
                Y_lo,
                Y_hi,
                m_stage,
                active_seeds,
                max_tau,
                stage_it,
                stage_ftol,
            )
            all_records.extend(recs_s)
            if not branches:
                break
            active_seeds = [(b[0], b[1], b[2], b[3], b[4], b[5]) for b in branches[:2]]

    if not branches:
        return make_failed_result(
            status=NavigationStatus.NUMERICAL_FAILURE,
            metadata={
                "solver": "direct_control_collocation_2d",
                "n_intervals": N,
                "branches": all_records,
                "reason": "No multi-start direct-control collocation run satisfied defect tolerance.",
            },
        )

    best_label, s_nodes, Xf, Yf, thf, tau_best, max_defect = branches[0]
    ode_check = integrate_continuous_control_feasibility(
        dimless_flow, X_A, Y_A, X_B, Y_B, tau_best, s_nodes, thf
    )

    s_out = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    X_out = np.interp(s_out, s_nodes, Xf)
    Y_out = np.clip(np.interp(s_out, s_nodes, Yf), Y_lo, Y_hi)
    th_out = np.interp(s_out, s_nodes, np.unwrap(thf))

    tau_out = s_out * tau_best
    time = np.asarray(scaler.to_physical_time(tau_out), dtype=np.float64)
    x = np.asarray(scaler.to_physical_length(X_out), dtype=np.float64)
    y = np.asarray(scaler.to_physical_length(Y_out), dtype=np.float64)
    crossing_time = float(scaler.to_physical_time(tau_best))

    wx_o, wy_o = dimless_flow.velocity_grid(X_out, Y_out)
    cur_vel = boat_speed * np.column_stack([wx_o, wy_o])
    gnd_vel = cur_vel + boat_speed * np.column_stack([np.cos(th_out), np.sin(th_out)])
    path_len = compute_arc_length(x, y)
    end_err_phys = float(ode_check["ode_endpoint_error_dimless"]) * river_width

    return NavigationResult(
        success=True,
        status=NavigationStatus.CANDIDATE_EXTREMAL,
        crossing_time=crossing_time,
        normalized_time=tau_best,
        time=time,
        x=x,
        y=y,
        heading=th_out,
        current_velocity=cur_vel,
        ground_velocity=gnd_vel,
        path_length=path_len,
        endpoint_error=end_err_phys if math.isfinite(end_err_phys) else max_defect * river_width,
        metadata={
            "solver": "direct_control_collocation_2d",
            "n_intervals": N,
            "selected_init": best_label,
            "max_collocation_defect_dimless": max_defect,
            "ode_endpoint_error_dimless": ode_check["ode_endpoint_error_dimless"],
            "ode_min_Y": ode_check["ode_min_Y"],
            "ode_max_Y": ode_check["ode_max_Y"],
            "branches": all_records,
            "start": pt_a,
            "destination": pt_b,
        },
    )


def _solve_steering_stage(
    dimless_flow: FlowField,
    X_A: float,
    Y_A: float,
    X_B: float,
    Y_B: float,
    om_max_dimless: float,
    N: int,
    seed_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]],
    max_tau: float,
    maxiter: int,
    ftol: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, bool, str] | None:
    """Solve steering-constrained trapezoidal collocation on `N` intervals with eliminated `omega` variables."""
    h = 1.0 / N
    s_nodes = np.linspace(0.0, 1.0, N + 1, dtype=np.float64)
    n_int = N - 1
    off_X = 0
    off_Y = n_int
    off_th = 2 * n_int
    idx_tau = 3 * N - 1
    n_vars = 3 * N

    def _unpack(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
        Xf = np.empty(N + 1, dtype=np.float64)
        Yf = np.empty(N + 1, dtype=np.float64)
        Xf[0], Xf[-1] = X_A, X_B
        Yf[0], Yf[-1] = Y_A, Y_B
        Xf[1:-1] = z[off_X : off_X + n_int]
        Yf[1:-1] = z[off_Y : off_Y + n_int]
        thf = z[off_th : off_th + N + 1]
        return Xf, Yf, thf, float(z[idx_tau])

    grad_obj = np.zeros(n_vars, dtype=np.float64)
    grad_obj[idx_tau] = 1.0

    def _obj(z: NDArray[np.float64]) -> float:
        return float(z[idx_tau])

    def _obj_jac(_z: NDArray[np.float64]) -> NDArray[np.float64]:
        return grad_obj

    def _eq_fun(z: NDArray[np.float64]) -> NDArray[np.float64]:
        Xf, Yf, thf, tau_v = _unpack(z)
        wx, wy = dimless_flow.velocity_grid(Xf, Yf)
        fx = wx + np.cos(thf)
        fy = wy + np.sin(thf)
        alpha = 0.5 * h * tau_v
        c_x = (Xf[1:] - Xf[:-1]) - alpha * (fx[:-1] + fx[1:])
        c_y = (Yf[1:] - Yf[:-1]) - alpha * (fy[:-1] + fy[1:])
        return np.concatenate([c_x, c_y])

    def _eq_jac(z: NDArray[np.float64]) -> NDArray[np.float64]:
        Xf, Yf, thf, tau_v = _unpack(z)
        wx, wy, j00, j01, j10, j11 = _eval_flow_and_jac_nodes(dimless_flow, Xf, Yf)
        c_th = np.cos(thf)
        s_th = np.sin(thf)
        fx = wx + c_th
        fy = wy + s_th
        alpha = 0.5 * h * tau_v

        J_mat = np.zeros((2 * N, n_vars), dtype=np.float64)
        ks = np.arange(N)

        k_left = ks[1:]
        col_left = k_left - 1
        J_mat[k_left, off_X + col_left] += -1.0 - alpha * j00[k_left]
        J_mat[k_left, off_Y + col_left] += -alpha * j01[k_left]
        J_mat[N + k_left, off_X + col_left] += -alpha * j10[k_left]
        J_mat[N + k_left, off_Y + col_left] += -1.0 - alpha * j11[k_left]

        k_right = ks[:-1]
        col_right = k_right
        J_mat[k_right, off_X + col_right] += 1.0 - alpha * j00[k_right + 1]
        J_mat[k_right, off_Y + col_right] += -alpha * j01[k_right + 1]
        J_mat[N + k_right, off_X + col_right] += -alpha * j10[k_right + 1]
        J_mat[N + k_right, off_Y + col_right] += 1.0 - alpha * j11[k_right + 1]

        J_mat[ks, off_th + ks] += alpha * s_th[ks]
        J_mat[ks, off_th + ks + 1] += alpha * s_th[ks + 1]
        J_mat[N + ks, off_th + ks] += -alpha * c_th[ks]
        J_mat[N + ks, off_th + ks + 1] += -alpha * c_th[ks + 1]

        J_mat[ks, idx_tau] = -0.5 * h * (fx[:-1] + fx[1:])
        J_mat[N + ks, idx_tau] = -0.5 * h * (fy[:-1] + fy[1:])
        return J_mat

    # Exact constant angular-rate inequality Jacobian: |theta_{k+1} - theta_k| <= om_max_dimless * h * tau_f
    J_ineq_const = np.zeros((2 * N, n_vars), dtype=np.float64)
    ks_all = np.arange(N)
    # Rows 0..N-1: om_max * h * tau_f - theta_{k+1} + theta_k >= 0
    J_ineq_const[ks_all, off_th + ks_all] = 1.0
    J_ineq_const[ks_all, off_th + ks_all + 1] = -1.0
    J_ineq_const[ks_all, idx_tau] = om_max_dimless * h
    # Rows N..2N-1: om_max * h * tau_f + theta_{k+1} - theta_k >= 0
    J_ineq_const[N + ks_all, off_th + ks_all] = -1.0
    J_ineq_const[N + ks_all, off_th + ks_all + 1] = 1.0
    J_ineq_const[N + ks_all, idx_tau] = om_max_dimless * h

    def _ineq_fun(z: NDArray[np.float64]) -> NDArray[np.float64]:
        thf = z[off_th : off_th + N + 1]
        tau_v = float(z[idx_tau])
        dth = thf[1:] - thf[:-1]
        cap = om_max_dimless * h * tau_v
        return np.concatenate([cap - dth, cap + dth])

    def _ineq_jac(_z: NDArray[np.float64]) -> NDArray[np.float64]:
        return J_ineq_const

    bounds: list[tuple[float | None, float | None]] = (
        [(-12.0, 12.0)] * n_int
        + [(0.0, 1.0)] * n_int
        + [(-2.5 * math.pi, 3.5 * math.pi)] * (N + 1)
        + [(1e-3, max_tau)]
    )

    best: tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, bool, str] | None = None
    for s_in, X_in, Y_in, th_in, tau_in in seed_trajs:
        z0 = np.zeros(n_vars, dtype=np.float64)
        z0[off_X : off_X + n_int] = np.interp(s_nodes, s_in, X_in)[1:-1]
        z0[off_Y : off_Y + n_int] = np.clip(np.interp(s_nodes, s_in, Y_in)[1:-1], 1e-4, 1.0 - 1e-4)
        th_interp = np.interp(s_nodes, s_in, np.unwrap(th_in))
        tau0 = max(1e-2, min(max_tau - 1e-2, tau_in))

        # Rate-limit th_interp so initial guess strictly satisfies steering inequality constraint
        cap0 = 0.96 * om_max_dimless * h * tau0
        th_lim = th_interp.copy()
        for k in range(N):
            diff_k = th_lim[k + 1] - th_lim[k]
            if abs(diff_k) > cap0:
                th_lim[k + 1] = th_lim[k] + math.copysign(cap0, diff_k)
        z0[off_th : off_th + N + 1] = th_lim
        z0[idx_tau] = tau0

        res_opt = minimize(
            _obj,
            z0,
            jac=_obj_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=[
                {"type": "eq", "fun": _eq_fun, "jac": _eq_jac},
                {"type": "ineq", "fun": _ineq_fun, "jac": _ineq_jac},
            ],
            options={"maxiter": maxiter, "ftol": ftol, "disp": False},
        )
        eq_err = float(np.max(np.abs(_eq_fun(res_opt.x))))
        ineq_min = float(np.min(_ineq_fun(res_opt.x)))
        tau_c = float(res_opt.x[idx_tau])
        opt_ok = bool(res_opt.success)
        opt_msg = str(res_opt.message)
        if eq_err <= 1e-5 and ineq_min >= -1e-5 and 1e-3 < tau_c < max_tau - 1e-3:
            Xo, Yo, tho, _ = _unpack(res_opt.x)
            if best is None or (opt_ok and not best[5]) or ((opt_ok == best[5]) and tau_c < best[0]):
                best = (tau_c, Xo, Yo, tho, eq_err, opt_ok, opt_msg)
            if opt_ok:
                break

    return best


def solve_steering_constrained_navigation(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    omega_max_deg_s: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    n_intervals: int = 80,
    unconstrained_seed: NavigationResult | None = None,
    warm_start_result: NavigationResult | None = None,
    max_tau: float = 40.0,
    maxiter: int = 350,
    ftol: float = 1e-10,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Solve steering-rate-constrained minimum-time navigation |dtheta/dt| <= omega_max (Sections 10.7-10.8)."""
    if omega_max_deg_s <= 0.0 or not math.isfinite(omega_max_deg_s):
        raise ValueError(f"omega_max_deg_s must be positive and finite, got {omega_max_deg_s}.")

    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    dimless_flow = _as_dimless_2d_flow(flow, river_width, boat_speed)

    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)
    T0 = river_width / boat_speed
    omega_max_rad_s = math.radians(omega_max_deg_s)
    om_max_dimless = omega_max_rad_s * T0

    N = int(n_intervals)
    seed_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]] = []
    for src in (warm_start_result, unconstrained_seed):
        if src is not None and src.success and src.time.size >= 2 and math.isfinite(src.normalized_time):
            s_src = np.linspace(0.0, 1.0, int(src.x.size), dtype=np.float64)
            seed_trajs.append(
                (
                    s_src,
                    src.x / river_width,
                    np.clip(src.y / river_width, 0.0, 1.0),
                    np.unwrap(src.heading),
                    src.normalized_time,
                )
            )

    s_fb = np.linspace(0.0, 1.0, 41, dtype=np.float64)
    seed_trajs.append(
        (
            s_fb,
            X_A + (X_B - X_A) * s_fb - 0.15 * np.sin(math.pi * s_fb),
            np.clip(Y_A + (Y_B - Y_A) * s_fb, 1e-3, 1.0 - 1e-3),
            np.full_like(s_fb, 0.72 * math.pi),
            1.85,
        )
    )

    if N <= 45:
        sol = _solve_steering_stage(
            dimless_flow, X_A, Y_A, X_B, Y_B, om_max_dimless, N, seed_trajs, max_tau, maxiter, ftol
        )
    else:
        n_coarse = 35
        sol_c = _solve_steering_stage(
            dimless_flow,
            X_A,
            Y_A,
            X_B,
            Y_B,
            om_max_dimless,
            n_coarse,
            seed_trajs,
            max_tau,
            min(maxiter, 240),
            max(ftol, 1e-8),
        )
        if sol_c is None:
            sol = None
        else:
            s_c = np.linspace(0.0, 1.0, n_coarse + 1, dtype=np.float64)
            fine_seeds = [(s_c, sol_c[1], sol_c[2], sol_c[3], sol_c[0])]
            if N > 95:
                n_mid = 70
                sol_m = _solve_steering_stage(
                    dimless_flow,
                    X_A,
                    Y_A,
                    X_B,
                    Y_B,
                    om_max_dimless,
                    n_mid,
                    fine_seeds,
                    max_tau,
                    120,
                    max(ftol, 1e-9),
                )
                if sol_m is not None:
                    s_m = np.linspace(0.0, 1.0, n_mid + 1, dtype=np.float64)
                    fine_seeds = [(s_m, sol_m[1], sol_m[2], sol_m[3], sol_m[0])]
            sol = _solve_steering_stage(
                dimless_flow,
                X_A,
                Y_A,
                X_B,
                Y_B,
                om_max_dimless,
                N,
                fine_seeds,
                max_tau,
                min(maxiter, 140),
                ftol,
            )

    if sol is None:
        return make_failed_result(
            status=NavigationStatus.NUMERICAL_FAILURE,
            metadata={
                "solver": "steering_constrained_collocation",
                "omega_max_deg_s": omega_max_deg_s,
                "n_intervals": N,
                "reason": "Steering-constrained solver did not converge to a feasible trajectory (unresolved feasibility).",
            },
        )

    tau_best, Xf, Yf, thf, max_def, opt_ok, opt_msg = sol
    h = 1.0 / N
    s_nodes = np.linspace(0.0, 1.0, N + 1, dtype=np.float64)
    ode_check = integrate_continuous_control_feasibility(
        dimless_flow, X_A, Y_A, X_B, Y_B, tau_best, s_nodes, thf
    )
    om_intervals = np.diff(thf) / (h * tau_best)
    om_nodes = np.empty(N + 1, dtype=np.float64)
    om_nodes[0] = om_intervals[0]
    om_nodes[-1] = om_intervals[-1]
    om_nodes[1:-1] = 0.5 * (om_intervals[:-1] + om_intervals[1:])

    s_out = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    X_out = np.interp(s_out, s_nodes, Xf)
    Y_out = np.clip(np.interp(s_out, s_nodes, Yf), 0.0, 1.0)
    th_out = np.interp(s_out, s_nodes, thf)
    om_dimless_out = np.interp(s_out, s_nodes, om_nodes)
    om_phys_rad_s = om_dimless_out / T0
    max_active_om_deg_s = float(np.max(np.abs(np.degrees(om_intervals / T0))))

    tau_out = s_out * tau_best
    time = np.asarray(scaler.to_physical_time(tau_out), dtype=np.float64)
    x = np.asarray(scaler.to_physical_length(X_out), dtype=np.float64)
    y = np.asarray(scaler.to_physical_length(Y_out), dtype=np.float64)
    crossing_time = float(scaler.to_physical_time(tau_best))

    wx_o, wy_o = dimless_flow.velocity_grid(X_out, Y_out)
    cur_vel = boat_speed * np.column_stack([wx_o, wy_o])
    gnd_vel = cur_vel + boat_speed * np.column_stack([np.cos(th_out), np.sin(th_out)])
    path_len = compute_arc_length(x, y)

    end_err_ode = float(ode_check["ode_endpoint_error_dimless"]) * river_width
    dom_viol_ode = float(ode_check.get("ode_domain_violation_dimless", 0.0)) * river_width

    return NavigationResult(
        success=True,
        status=NavigationStatus.CANDIDATE_EXTREMAL,
        crossing_time=crossing_time,
        normalized_time=tau_best,
        time=time,
        x=x,
        y=y,
        heading=th_out,
        current_velocity=cur_vel,
        ground_velocity=gnd_vel,
        path_length=path_len,
        endpoint_error=end_err_ode if math.isfinite(end_err_ode) else max_def * river_width,
        metadata={
            "solver": "steering_constrained_collocation",
            "strategy": "steering_constrained",
            "omega_max_deg_s": omega_max_deg_s,
            "omega_max_rad_s": omega_max_rad_s,
            "min_relative_turning_radius_limit_m": boat_speed / omega_max_rad_s,
            "n_intervals": N,
            "optimizer_success": opt_ok,
            "optimizer_termination_message": opt_msg,
            "max_collocation_defect_dimless": max_def,
            "ode_endpoint_error_dimless": ode_check["ode_endpoint_error_dimless"],
            "continuous_ode_endpoint_error_m": end_err_ode,
            "continuous_min_y_m": float(ode_check["ode_min_Y"]) * river_width,
            "continuous_max_y_m": float(ode_check["ode_max_Y"]) * river_width,
            "continuous_domain_violation_m": dom_viol_ode,
            "omega_control_rad_s": om_phys_rad_s,
            "max_active_omega_deg_s": max_active_om_deg_s,
            "start": pt_a,
            "destination": pt_b,
        },
    )
