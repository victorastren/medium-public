"""General 2D Zermelo navigation ODE and shooting solvers (Pontryagin's Maximum Principle)."""

from __future__ import annotations

import math
from typing import Any, Literal
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, minimize_scalar, root

from ..flows.longitudinal import LongitudinalAs2DFlow
from ..geometry import (
    DEFAULT_TRAJECTORY_SAMPLES,
    ENDPOINT_TOL_DIMLESS,
    Nondimensionalizer,
    ODE_ATOL,
    ODE_RTOL,
    validate_river_endpoints,
)
from ..models import FlowField, LongitudinalFlow, validate_profile_width
from ..results import (
    NavigationResult,
    NavigationStatus,
    compute_arc_length,
    make_failed_result,
)


def _coerce_dimensionless_flow(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
) -> FlowField:
    """Convert any LongitudinalFlow or physical/dimensionless FlowField to dimensionless w(X, Y)."""
    if isinstance(flow, LongitudinalFlow):
        validate_profile_width(flow, river_width)
        return LongitudinalAs2DFlow(flow).as_dimensionless(
            river_width=river_width, boat_speed=boat_speed
        )
    if isinstance(flow, FlowField):
        return flow.as_dimensionless(river_width=river_width, boat_speed=boat_speed)
    raise TypeError(f"Expected FlowField or LongitudinalFlow, got {type(flow).__name__}.")


def _has_singular_endpoint_jacobian(
    dimless_flow: FlowField, X_A: float, Y_A: float, X_B: float, Y_B: float
) -> bool:
    """Detect non-finite velocity gradients at start/destination (e.g. unregularized p < 1 bank)."""
    return (not np.all(np.isfinite(dimless_flow.jacobian(X_A, Y_A)))) or (
        not np.all(np.isfinite(dimless_flow.jacobian(X_B, Y_B)))
    )


def zermelo_rhs(
    time: float,
    state: NDArray[np.float64],
    flow: FlowField,
) -> NDArray[np.float64]:
    """Dimensionless Zermelo navigation ODE system (Section 1.5.4).

    Parameters
    ----------
    time:
        Dimensionless time tau = V t / L (unused explicitly for stationary flows).
    state:
        State vector [X, Y, theta].
    flow:
        Dimensionless velocity field w(X, Y) with Jacobian J_w(X, Y).
    """
    del time
    X = float(state[0])
    Y = float(state[1])
    theta = float(state[2])

    w = flow.velocity(X, Y)
    J = flow.jacobian(X, Y)

    c = math.cos(theta)
    s = math.sin(theta)

    dX = float(w[0]) + c
    dY = float(w[1]) + s
    dtheta = (
        -float(J[0, 1]) * c * c
        + (float(J[0, 0]) - float(J[1, 1])) * s * c
        + float(J[1, 0]) * s * s
    )
    return np.array([dX, dY, dtheta], dtype=np.float64)


def _build_zermelo_result(
    dimless_flow: FlowField,
    scaler: Nondimensionalizer,
    pt_a: tuple[float, float],
    pt_b: tuple[float, float],
    theta0: float,
    tau_f: float,
    n_samples: int,
    rtol: float,
    atol: float,
    solver_name: str,
    domain_tol: float = 1e-6,
) -> NavigationResult | None:
    """Integrate optimal candidate (theta0, tau_f) with dense output and validate constraints."""
    if tau_f <= 0.0 or not math.isfinite(tau_f) or not math.isfinite(theta0):
        return None

    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)

    sol = solve_ivp(
        zermelo_rhs,
        (0.0, tau_f),
        np.array([X_A, Y_A, theta0], dtype=np.float64),
        args=(dimless_flow,),
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    if not sol.success or sol.sol is None:
        return None

    tau_samples = np.linspace(0.0, tau_f, n_samples, dtype=np.float64)
    states = sol.sol(tau_samples)
    X_arr = states[0]
    Y_arr = states[1]
    theta_arr = states[2]

    # Enforce river domain constraint 0 <= Y(tau) <= 1 within numerical tolerance
    if float(np.min(Y_arr)) < -domain_tol or float(np.max(Y_arr)) > 1.0 + domain_tol:
        return None

    err_dimless = math.hypot(float(X_arr[-1]) - X_B, float(Y_arr[-1]) - Y_B)
    if err_dimless > ENDPOINT_TOL_DIMLESS:
        return None

    time = np.asarray(scaler.to_physical_time(tau_samples), dtype=np.float64)
    x = np.asarray(scaler.to_physical_length(X_arr), dtype=np.float64)
    y = np.asarray(scaler.to_physical_length(np.clip(Y_arr, 0.0, 1.0)), dtype=np.float64)
    crossing_time = float(scaler.to_physical_time(tau_f))

    w_x, w_y = dimless_flow.velocity_grid(X_arr, Y_arr)
    current_vel = scaler.boat_speed * np.column_stack([w_x, w_y])
    ground_vel = current_vel + scaler.boat_speed * np.column_stack(
        [np.cos(theta_arr), np.sin(theta_arr)]
    )

    endpoint_err_phys = err_dimless * scaler.river_width
    path_len = compute_arc_length(x, y)

    return NavigationResult(
        success=True,
        status=NavigationStatus.CANDIDATE_EXTREMAL,
        crossing_time=crossing_time,
        normalized_time=tau_f,
        time=time,
        x=x,
        y=y,
        heading=np.asarray(theta_arr, dtype=np.float64),
        current_velocity=np.asarray(current_vel, dtype=np.float64),
        ground_velocity=np.asarray(ground_vel, dtype=np.float64),
        path_length=path_len,
        endpoint_error=endpoint_err_phys,
        multiplier=None,
        optimality_gap=None,
        metadata={
            "solver": solver_name,
            "theta0_rad": theta0,
            "theta0_deg": math.degrees(theta0),
            "tau_f": tau_f,
            "endpoint_error_dimless": err_dimless,
            "start": pt_a,
            "destination": pt_b,
        },
    )


def _deduplicate_and_rank(
    candidates: list[NavigationResult],
    angle_tol: float = 1e-4,
    time_tol: float = 1e-4,
) -> list[NavigationResult]:
    """Deduplicate equivalent extremals and sort ascending by crossing_time."""
    ranked = sorted(candidates, key=lambda r: r.crossing_time)
    unique: list[NavigationResult] = []
    for cand in ranked:
        th_c = float(cand.heading[0])
        tau_c = cand.normalized_time
        is_dup = False
        for existing in unique:
            th_e = float(existing.heading[0])
            dth = abs(math.atan2(math.sin(th_c - th_e), math.cos(th_c - th_e)))
            dtau = abs(tau_c - existing.normalized_time)
            if dth < angle_tol and dtau < time_tol:
                is_dup = True
                break
        if not is_dup:
            unique.append(cand)
    return unique


def _batch_zermelo_rhs(
    dimless_flow: FlowField,
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    th: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized dimensionless Zermelo state + heading ODE right-hand side across active rays."""
    wx, wy, j00, j01, j10, j11 = dimless_flow.velocity_and_jacobian_grid(X, Y)
    c = np.cos(th)
    s = np.sin(th)
    dX = wx + c
    dY = wy + s
    dth = -j01 * (c * c) + (j00 - j11) * (s * c) + j10 * (s * s)
    return dX, dY, dth


def _batch_scan_cross_river_rk4(
    dimless_flow: FlowField,
    X_A: float,
    X_B: float,
    theta_grid: NDArray[np.float64],
    max_tau: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized RK4 batch scan from `(X_A, 0)` to `Y = 1` with cubic Hermite crossing interpolation."""
    n_scan = int(theta_grid.size)
    valid_flags = np.zeros(n_scan, dtype=bool)
    residuals = np.full(n_scan, math.nan, dtype=np.float64)
    tau_hits = np.full(n_scan, math.nan, dtype=np.float64)

    w0 = dimless_flow.velocity(X_A, 0.0)
    up_ok = (float(w0[1]) + np.sin(theta_grid)) > 1e-10
    act = np.where(up_ok)[0]
    if act.size == 0:
        return valid_flags, residuals, tau_hits

    X = np.full(act.size, float(X_A), dtype=np.float64)
    Y = np.zeros(act.size, dtype=np.float64)
    th = theta_grid[act].astype(np.float64, copy=True)
    tau = 0.0

    # Fine step near Y=0 boundary layer, medium step in interior, adaptive near Y->1
    while act.size > 0 and tau < max_tau - 1e-12:
        h = 4e-4 if tau < 0.02 else 6e-3
        if tau + h > max_tau:
            h = max_tau - tau

        k1x, k1y, k1t = _batch_zermelo_rhs(dimless_flow, X, Y, th)
        k2x, k2y, k2t = _batch_zermelo_rhs(dimless_flow, X + 0.5 * h * k1x, Y + 0.5 * h * k1y, th + 0.5 * h * k1t)
        k3x, k3y, k3t = _batch_zermelo_rhs(dimless_flow, X + 0.5 * h * k2x, Y + 0.5 * h * k2y, th + 0.5 * h * k2t)
        k4x, k4y, k4t = _batch_zermelo_rhs(dimless_flow, X + h * k3x, Y + h * k3y, th + h * k3t)

        X_nxt = X + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        Y_nxt = Y + (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        th_nxt = th + (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)

        fin = np.isfinite(X_nxt) & np.isfinite(Y_nxt) & np.isfinite(th_nxt)
        hit = fin & (Y < 1.0) & (Y_nxt >= 1.0)
        if np.any(hit):
            Xh0 = X[hit]
            Yh0 = Y[hit]
            Xh1 = X_nxt[hit]
            Yh1 = Y_nxt[hit]
            th1 = th_nxt[hit]
            dX0 = k1x[hit]
            dY0 = k1y[hit]
            dX1, dY1, _ = _batch_zermelo_rhs(dimless_flow, Xh1, np.minimum(1.0, Yh1), th1)

            # Cubic Hermite root s in [0, 1] for Y(s) == 1.0
            s = np.clip((1.0 - Yh0) / np.maximum(1e-14, Yh1 - Yh0), 0.0, 1.0)
            m0y = h * dY0
            m1y = h * dY1
            for _ in range(5):
                s2 = s * s
                s3 = s2 * s
                ys = (2.0 * s3 - 3.0 * s2 + 1.0) * Yh0 + (s3 - 2.0 * s2 + s) * m0y + (-2.0 * s3 + 3.0 * s2) * Yh1 + (s3 - s2) * m1y
                dys = (6.0 * s2 - 6.0 * s) * Yh0 + (3.0 * s2 - 4.0 * s + 1.0) * m0y + (-6.0 * s2 + 6.0 * s) * Yh1 + (3.0 * s2 - 2.0 * s) * m1y
                s = np.clip(s - (ys - 1.0) / np.where(np.abs(dys) > 1e-14, dys, 1.0), 0.0, 1.0)

            s2 = s * s
            s3 = s2 * s
            X_hit = (
                (2.0 * s3 - 3.0 * s2 + 1.0) * Xh0
                + (s3 - 2.0 * s2 + s) * (h * dX0)
                + (-2.0 * s3 + 3.0 * s2) * Xh1
                + (s3 - s2) * (h * dX1)
            )
            idx_orig = act[hit]
            valid_flags[idx_orig] = True
            residuals[idx_orig] = X_hit - X_B
            tau_hits[idx_orig] = tau + s * h

        keep = fin & (Y_nxt < 1.0) & (Y_nxt >= -1e-6) & (np.abs(X_nxt) <= 30.0)
        act = act[keep]
        X = X_nxt[keep]
        Y = Y_nxt[keep]
        th = th_nxt[keep]
        tau += h

    return valid_flags, residuals, tau_hits


def solve_zermelo_cross_river(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    n_scan: int = 181,
    max_tau: float = 40.0,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
    record_scan: bool = False,
) -> NavigationResult:
    """1D event-based cross-river Zermelo shooting solver from Y=0 to Y=1 (Section 1.5.6)."""
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    dimless_flow = _coerce_dimensionless_flow(flow, river_width=river_width, boat_speed=boat_speed)

    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)
    if abs(Y_A) > 1e-12 or abs(Y_B - 1.0) > 1e-12:
        return make_failed_result(
            status=NavigationStatus.UNSUPPORTED,
            metadata={
                "reason": "solve_zermelo_cross_river requires Y_A=0 and Y_B=1; use solve_zermelo_shooting.",
                "start": pt_a,
                "destination": pt_b,
            },
        )
    if _has_singular_endpoint_jacobian(dimless_flow, X_A, Y_A, X_B, Y_B):
        return make_failed_result(
            status=NavigationStatus.UNSUPPORTED,
            metadata={
                "reason": (
                    "Velocity Jacobian is singular at the river bank (e.g. GeneralizedLongitudinalFlow "
                    "with p < 1 and reg_eps=0). Set reg_eps > 0 or use solve_optimal_longitudinal."
                ),
                "start": pt_a,
                "destination": pt_b,
            },
        )

    def event_reach_top(tau: float, z: NDArray[np.float64], _flow: FlowField) -> float:
        del tau, _flow
        return float(z[1] - 1.0)

    event_reach_top.terminal = True  # type: ignore[attr-defined]
    event_reach_top.direction = 1.0  # type: ignore[attr-defined]

    def event_exit_bottom(tau: float, z: NDArray[np.float64], _flow: FlowField) -> float:
        del tau, _flow
        return float(z[1] + 1e-7)

    event_exit_bottom.terminal = True  # type: ignore[attr-defined]
    event_exit_bottom.direction = -1.0  # type: ignore[attr-defined]

    def shoot_cross_river(theta0: float) -> tuple[bool, float, float]:
        """Integrate from (X_A, 0) until Y=1; return (reached_top, X_hit - X_B, tau_hit)."""
        w0 = dimless_flow.velocity(X_A, 0.0)
        if float(w0[1]) + math.sin(theta0) <= 1e-10:
            return (False, math.nan, math.nan)

        sol = solve_ivp(
            zermelo_rhs,
            (0.0, max_tau),
            np.array([X_A, 0.0, theta0], dtype=np.float64),
            args=(dimless_flow,),
            method="DOP853",
            rtol=rtol,
            atol=atol,
            events=[event_reach_top, event_exit_bottom],
        )
        if not sol.success or len(sol.t_events[0]) == 0:
            return (False, math.nan, math.nan)
        tau_hit = float(sol.t_events[0][0])
        X_hit = float(sol.y_events[0][0][0])
        return (True, X_hit - X_B, tau_hit)

    # Cosine-clustered heading grid gives uniform resolution in cos(theta_0) up to pi
    cos_grid = np.linspace(1.0 - 1e-5, -1.0 + 1e-5, n_scan, dtype=np.float64)
    theta_grid = np.arccos(cos_grid)

    valid_flags, residuals, tau_hits = _batch_scan_cross_river_rk4(
        dimless_flow, X_A=X_A, X_B=X_B, theta_grid=theta_grid, max_tau=max_tau
    )

    raw_candidates: list[NavigationResult] = []

    # Refine sign changes across continuous valid scan intervals
    for idx in range(n_scan - 1):
        if not (valid_flags[idx] and valid_flags[idx + 1]):
            continue
        r0 = float(residuals[idx])
        r1 = float(residuals[idx + 1])
        # Reject large jump discontinuities across vortical trapping separatrices
        if abs(r1 - r0) > 5.0 and abs(tau_hits[idx + 1] - tau_hits[idx]) > 5.0:
            continue

        th_star: float | None = None
        if r0 * r1 <= 0.0 or min(abs(r0), abs(r1)) <= 1e-5:
            th_a = float(theta_grid[idx])
            th_b = float(theta_grid[idx + 1])
            ok_a, ra, _ = shoot_cross_river(th_a)
            ok_b, rb, _ = shoot_cross_river(th_b)
            if ok_a and abs(ra) <= 1e-11:
                th_star = th_a
            elif ok_b and abs(rb) <= 1e-11:
                th_star = th_b
            elif ok_a and ok_b and ra * rb < 0.0:
                def scalar_res(th_val: float) -> float:
                    ok_v, res_v, _ = shoot_cross_river(th_val)
                    if not ok_v:
                        raise RuntimeError("Trajectory left valid cross-river branch during brentq.")
                    return res_v

                try:
                    th_star = float(
                        brentq(
                            scalar_res,
                            th_a,
                            th_b,
                            xtol=1e-11,
                            rtol=1e-11,
                        )
                    )
                except Exception:
                    th_star = None

        if th_star is not None:
            ok_s, _, tau_s = shoot_cross_river(th_star)
            if ok_s:
                cand = _build_zermelo_result(
                    dimless_flow=dimless_flow,
                    scaler=scaler,
                    pt_a=pt_a,
                    pt_b=pt_b,
                    theta0=th_star,
                    tau_f=tau_s,
                    n_samples=n_samples,
                    rtol=rtol,
                    atol=atol,
                    solver_name="zermelo_cross_river_1d",
                )
                if cand is not None:
                    raw_candidates.append(cand)

    # Check exact hit at last scan point
    if valid_flags[-1] and abs(float(residuals[-1])) <= 1e-11:
        cand = _build_zermelo_result(
            dimless_flow=dimless_flow,
            scaler=scaler,
            pt_a=pt_a,
            pt_b=pt_b,
            theta0=float(theta_grid[-1]),
            tau_f=float(tau_hits[-1]),
            n_samples=n_samples,
            rtol=rtol,
            atol=atol,
            solver_name="zermelo_cross_river_1d",
        )
        if cand is not None:
            raw_candidates.append(cand)

    # Local minimization of |residual(theta_0)| around interior local minima to capture tangential roots (Section 12.1)
    abs_res = np.abs(residuals)
    for idx in range(1, n_scan - 1):
        if not (valid_flags[idx - 1] and valid_flags[idx] and valid_flags[idx + 1]):
            continue
        # Only inspect same-sign local minima of |residual| that are reasonably close to zero
        if residuals[idx - 1] * residuals[idx] <= 0.0 or residuals[idx] * residuals[idx + 1] <= 0.0:
            continue
        if abs_res[idx] <= 0.35 and abs_res[idx] <= abs_res[idx - 1] and abs_res[idx] <= abs_res[idx + 1]:
            th_lo = float(theta_grid[idx - 1])
            th_hi = float(theta_grid[idx + 1])

            def _abs_obj(th_v: float) -> float:
                ok_m, res_m, _ = shoot_cross_river(th_v)
                return abs(res_m) if ok_m and math.isfinite(res_m) else 1e3

            opt_m = minimize_scalar(_abs_obj, bounds=(th_lo, th_hi), method="bounded", options={"xatol": 1e-11})
            if float(opt_m.fun) <= ENDPOINT_TOL_DIMLESS:
                th_m = float(opt_m.x)
                ok_m, _, tau_m = shoot_cross_river(th_m)
                if ok_m:
                    cand = _build_zermelo_result(
                        dimless_flow=dimless_flow,
                        scaler=scaler,
                        pt_a=pt_a,
                        pt_b=pt_b,
                        theta0=th_m,
                        tau_f=tau_m,
                        n_samples=n_samples,
                        rtol=rtol,
                        atol=atol,
                        solver_name="zermelo_cross_river_1d_tangential",
                    )
                    if cand is not None:
                        raw_candidates.append(cand)

    scan_diag: dict[str, Any] | None = None
    if record_scan:
        scan_diag = {
            "theta0_rad": theta_grid.copy(),
            "valid": valid_flags.copy(),
            "residual_X": residuals.copy(),
            "tau_hit": tau_hits.copy(),
        }

    ranked = _deduplicate_and_rank(raw_candidates)
    if ranked:
        best = ranked[0]
        best.metadata["num_candidates"] = len(ranked)
        best.metadata["candidates"] = ranked
        best.metadata["n_scan"] = n_scan
        if scan_diag is not None:
            best.metadata["scan_diagnostics"] = scan_diag
        return best

    # Diagnostics when no interior regular extremal reaches X_B
    meta: dict[str, object] = {
        "solver": "zermelo_cross_river_1d",
        "start": pt_a,
        "destination": pt_b,
        "num_valid_scan_rays": int(np.sum(valid_flags)),
    }
    if np.any(valid_flags):
        valid_res = residuals[valid_flags]
        meta["min_residual_X"] = float(np.min(valid_res))
        meta["max_residual_X"] = float(np.max(valid_res))
        meta["reason"] = (
            "No interior regular Zermelo extremal reached destination (a boundary arc may be required, "
            "or the destination is unreachable)."
        )
    else:
        meta["reason"] = "No trajectory reached the opposite bank within max_tau."

    if scan_diag is not None:
        meta["scan_diagnostics"] = scan_diag
    return make_failed_result(status=NavigationStatus.NUMERICAL_FAILURE, metadata=meta)


def solve_zermelo_shooting(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    initial_guesses: list[tuple[float, float]] | None = None,
    n_restarts: int = 11,
    max_tau: float = 40.0,
    rtol: float = ODE_RTOL,
    atol: float = ODE_ATOL,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """General 2D endpoint shooting solver in (theta_0, log(tau_f)) for arbitrary endpoints (Section 1.5.5)."""
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    dimless_flow = _coerce_dimensionless_flow(flow, river_width=river_width, boat_speed=boat_speed)

    X_A, Y_A = scaler.to_dimless_point(pt_a)
    X_B, Y_B = scaler.to_dimless_point(pt_b)
    dX = X_B - X_A
    dY = Y_B - Y_A
    if _has_singular_endpoint_jacobian(dimless_flow, X_A, Y_A, X_B, Y_B):
        return make_failed_result(
            status=NavigationStatus.UNSUPPORTED,
            metadata={
                "reason": (
                    "Velocity Jacobian is singular at an endpoint (e.g. GeneralizedLongitudinalFlow "
                    "with p < 1 and reg_eps=0). Set reg_eps > 0 or use solve_optimal_longitudinal."
                ),
                "start": pt_a,
                "destination": pt_b,
            },
        )
    dist = math.hypot(dX, dY)

    if dist == 0.0:
        time = np.zeros(n_samples, dtype=np.float64)
        x = np.full(n_samples, pt_a[0], dtype=np.float64)
        y = np.full(n_samples, pt_a[1], dtype=np.float64)
        heading = np.full(n_samples, 0.5 * math.pi, dtype=np.float64)
        w0 = dimless_flow.velocity(X_A, Y_A)
        cur = scaler.boat_speed * np.tile(w0, (n_samples, 1))
        gnd = cur + scaler.boat_speed * np.column_stack([np.cos(heading), np.sin(heading)])
        return NavigationResult(
            success=True,
            status=NavigationStatus.CANDIDATE_EXTREMAL,
            crossing_time=0.0,
            normalized_time=0.0,
            time=time,
            x=x,
            y=y,
            heading=heading,
            current_velocity=cur,
            ground_velocity=gnd,
            path_length=0.0,
            endpoint_error=0.0,
            metadata={"solver": "zermelo_shooting_2d", "num_candidates": 1},
        )

    def residual_2d(params: NDArray[np.float64]) -> NDArray[np.float64]:
        theta0 = float(params[0])
        s_log_tau = float(params[1])
        if s_log_tau > math.log(max_tau) + 1.0 or s_log_tau < -12.0:
            return np.array([1e3, 1e3], dtype=np.float64)
        tau_f = math.exp(s_log_tau)
        sol = solve_ivp(
            zermelo_rhs,
            (0.0, tau_f),
            np.array([X_A, Y_A, theta0], dtype=np.float64),
            args=(dimless_flow,),
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            return np.array([1e3, 1e3], dtype=np.float64)
        return np.array([float(sol.y[0, -1]) - X_B, float(sol.y[1, -1]) - Y_B], dtype=np.float64)

    # Build multi-start initial guesses (theta_0, tau_0)
    guesses: list[tuple[float, float]] = []
    if initial_guesses is not None:
        guesses.extend(initial_guesses)
    else:
        theta_los = math.atan2(dY, dX)
        w_mid = dimless_flow.velocity(0.5 * (X_A + X_B), 0.5 * (Y_A + Y_B))
        # Estimate drift-compensated heading using midpoint velocity
        ux_m, uy_m = float(w_mid[0]), float(w_mid[1])
        tau_est = max(dist / max(0.2, 1.0 - min(0.8, math.hypot(ux_m, uy_m))), 1e-2)
        th_comp = math.atan2(dY / tau_est - uy_m, dX / tau_est - ux_m)
        guesses.append((th_comp, tau_est))
        guesses.append((theta_los, max(dist, 1e-2)))

        offsets = np.linspace(-0.75 * math.pi, 0.75 * math.pi, max(3, n_restarts))
        for off in offsets:
            th_g = th_comp + float(off)
            if Y_A <= 1e-9 and math.sin(th_g) <= 0.02:
                continue
            if Y_A >= 1.0 - 1e-9 and math.sin(th_g) >= -0.02:
                continue
            guesses.append((th_g, tau_est))

    raw_candidates: list[NavigationResult] = []
    log_tau_max = math.log(max_tau)

    for th_init, tau_init in guesses:
        s_init = math.log(max(tau_init, 1e-4))
        x0 = np.array([th_init, s_init], dtype=np.float64)

        sol_root = root(residual_2d, x0, method="hybr", tol=1e-11)
        params_opt: NDArray[np.float64] | None = None
        if sol_root.success and float(np.hypot(sol_root.fun[0], sol_root.fun[1])) < ENDPOINT_TOL_DIMLESS:
            params_opt = sol_root.x
        else:
            # Bounded trust-region reflective fallback
            lb = np.array([th_init - math.pi, -10.0], dtype=np.float64)
            ub = np.array([th_init + math.pi, log_tau_max], dtype=np.float64)
            x0_clip = np.clip(x0, lb + 1e-6, ub - 1e-6)
            try:
                lsq = least_squares(
                    residual_2d,
                    x0_clip,
                    bounds=(lb, ub),
                    xtol=1e-11,
                    ftol=1e-11,
                    gtol=1e-11,
                    max_nfev=80,
                )
                if float(np.hypot(lsq.fun[0], lsq.fun[1])) < ENDPOINT_TOL_DIMLESS:
                    params_opt = lsq.x
            except Exception:
                params_opt = None

        if params_opt is not None:
            th_opt = float(params_opt[0])
            tau_opt = math.exp(float(params_opt[1]))
            if tau_opt <= max_tau:
                cand = _build_zermelo_result(
                    dimless_flow=dimless_flow,
                    scaler=scaler,
                    pt_a=pt_a,
                    pt_b=pt_b,
                    theta0=th_opt,
                    tau_f=tau_opt,
                    n_samples=n_samples,
                    rtol=rtol,
                    atol=atol,
                    solver_name="zermelo_shooting_2d",
                )
                if cand is not None:
                    raw_candidates.append(cand)

    ranked = _deduplicate_and_rank(raw_candidates)
    if ranked:
        best = ranked[0]
        best.metadata["num_candidates"] = len(ranked)
        best.metadata["candidates"] = ranked
        return best

    return make_failed_result(
        status=NavigationStatus.NUMERICAL_FAILURE,
        metadata={
            "solver": "zermelo_shooting_2d",
            "start": pt_a,
            "destination": pt_b,
            "reason": "2D shooting did not converge to a valid in-domain extremal.",
        },
    )


def solve_zermelo(
    flow: FlowField | LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    method: Literal["auto", "cross_river", "shooting_2d"] = "auto",
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Unified interface for the general 2D Zermelo navigation problem."""
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    is_bank_to_bank = abs(pt_a[1]) <= 1e-12 and abs(pt_b[1] - river_width) <= 1e-12

    if method == "cross_river":
        return solve_zermelo_cross_river(
            flow,
            river_width=river_width,
            boat_speed=boat_speed,
            start=pt_a,
            destination=pt_b,
            n_samples=n_samples,
        )
    if method == "shooting_2d":
        return solve_zermelo_shooting(
            flow,
            river_width=river_width,
            boat_speed=boat_speed,
            start=pt_a,
            destination=pt_b,
            n_samples=n_samples,
        )

    if is_bank_to_bank:
        res_1d = solve_zermelo_cross_river(
            flow,
            river_width=river_width,
            boat_speed=boat_speed,
            start=pt_a,
            destination=pt_b,
            n_samples=n_samples,
        )
        if res_1d.success:
            return res_1d
        # Fallback to 2D multi-start in case a tangential root was missed by sign-change scan
        res_2d = solve_zermelo_shooting(
            flow,
            river_width=river_width,
            boat_speed=boat_speed,
            start=pt_a,
            destination=pt_b,
            n_samples=n_samples,
        )
        return res_2d if res_2d.success else res_1d

    return solve_zermelo_shooting(
        flow,
        river_width=river_width,
        boat_speed=boat_speed,
        start=pt_a,
        destination=pt_b,
        n_samples=n_samples,
    )

