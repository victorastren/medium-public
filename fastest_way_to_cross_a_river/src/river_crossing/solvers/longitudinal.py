"""Quadrature and constrained-optimization solvers for 1D nonuniform longitudinal flows."""

from __future__ import annotations

import math
from typing import Callable
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import roots_legendre

from ..flows.empirical import EmpiricalLongitudinalFlow, RestrictedLongitudinalFlow
from ..flows.longitudinal import ParabolicLongitudinalFlow
from ..geometry import (
    DEFAULT_TRAJECTORY_SAMPLES,
    Nondimensionalizer,
    QUAD_ATOL,
    QUAD_RTOL,
    ROOT_TOL,
    validate_river_endpoints,
)
from ..models import (
    CriticalPeakClassification,
    DimensionlessLongitudinalFlow,
    LongitudinalFlow,
    validate_profile_width,
)
from ..results import (
    NavigationResult,
    NavigationStatus,
    compute_arc_length,
    make_failed_result,
)


_GL16_NODES, _GL16_WEIGHTS = roots_legendre(16)


def _extract_profile_alpha_knots(profile: LongitudinalFlow) -> NDArray[np.float64]:
    """Return interior interpolation knot locations mapped to alpha = 2 asin(sqrt(y/L)) in (0, pi)."""
    L = profile.river_width
    y_knots: NDArray[np.float64] | None = None
    if isinstance(profile, EmpiricalLongitudinalFlow):
        y_knots = profile.knots_y
    elif isinstance(profile, RestrictedLongitudinalFlow) and isinstance(
        profile.base_profile, EmpiricalLongitudinalFlow
    ):
        yk = profile.base_profile.knots_y
        inside = yk[(yk > profile.y_min + 1e-12) & (yk < profile.y_max - 1e-12)]
        y_knots = inside - profile.y_min

    if y_knots is None or y_knots.size == 0:
        return np.empty(0, dtype=np.float64)

    Y = np.clip(y_knots / L, 0.0, 1.0)
    interior = Y[(Y > 1e-12) & (Y < 1.0 - 1e-12)]
    if interior.size == 0:
        return np.empty(0, dtype=np.float64)
    return 2.0 * np.arcsin(np.sqrt(interior))


def _integrate_profile_cumulative(
    profile: LongitudinalFlow,
    y_query: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate exact or high-order cumulative current integral int_0^{y} u(s) ds for y in [0, L]."""
    yq = np.clip(np.asarray(y_query, dtype=np.float64), 0.0, profile.river_width)
    if isinstance(profile, EmpiricalLongitudinalFlow) and profile.ppoly is not None:
        anti = profile.ppoly.antiderivative(1)
        return np.asarray(anti(yq) - float(anti(0.0)), dtype=np.float64)
    if isinstance(profile, RestrictedLongitudinalFlow) and isinstance(
        profile.base_profile, EmpiricalLongitudinalFlow
    ):
        base_pp = profile.base_profile.ppoly
        if base_pp is not None:
            anti = base_pp.antiderivative(1)
            y0 = profile.y_min
            return np.asarray(anti(y0 + yq) - float(anti(y0)), dtype=np.float64)

    # High-order Gauss-Legendre integration in alpha = 2 asin(sqrt(y / L)) resolving endpoint powers
    L = profile.river_width
    alpha_knots = _extract_profile_alpha_knots(profile)
    alpha_base = np.linspace(0.0, math.pi, 401, dtype=np.float64)
    alpha_grid = np.unique(np.concatenate([alpha_base, alpha_knots]))
    half_h = 0.5 * np.diff(alpha_grid)[:, None]
    mid = 0.5 * (alpha_grid[:-1] + alpha_grid[1:])[:, None]
    alpha_pts = mid + half_h * _GL16_NODES[None, :]
    sh = np.sin(0.5 * alpha_pts)
    ch = np.cos(0.5 * alpha_pts)
    u_pts = np.asarray(
        profile.velocity_barycentric(L * sh * sh, L * ch * ch),
        dtype=np.float64,
    )
    d_y_da = L * sh * ch
    seg_int = (half_h[:, 0]) * ((u_pts * d_y_da) @ _GL16_WEIGHTS)
    cum_grid = np.concatenate([[0.0], np.cumsum(seg_int)])
    alpha_q = 2.0 * np.arcsin(np.sqrt(np.clip(yq / L, 0.0, 1.0)))
    return np.asarray(CubicSpline(alpha_grid, cum_grid)(alpha_q), dtype=np.float64)


def solve_perpendicular_drift(
    profile: LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start_x: float = 0.0,
    destination_x: float | None = None,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Strategy N1: Constant perpendicular heading theta = pi/2 (Section 6.2).

    Reaches opposite bank y = L in T = L / V with downstream drift Delta x = U L / V.
    Does not generally reach a prescribed opposite destination (destination_x == start_x)
    unless the transverse mean current U vanishes.
    """
    validate_profile_width(profile, river_width)
    if boat_speed <= 0.0 or not math.isfinite(boat_speed):
        raise ValueError(f"boat_speed must be positive and finite, got {boat_speed}.")
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

    dest_x = float(start_x) if destination_x is None else float(destination_x)
    T = float(river_width / boat_speed)
    time = np.linspace(0.0, T, n_samples, dtype=np.float64)
    y = boat_speed * time
    y[0] = 0.0
    y[-1] = float(river_width)

    cum_u = _integrate_profile_cumulative(profile, y)
    x = float(start_x) + cum_u / boat_speed
    u_x = np.asarray(profile.velocity(y), dtype=np.float64)
    heading = np.full(n_samples, 0.5 * math.pi, dtype=np.float64)
    current_vel = np.column_stack([u_x, np.zeros(n_samples, dtype=np.float64)])
    ground_vel = np.column_stack([u_x, np.full(n_samples, float(boat_speed), dtype=np.float64)])

    arrival_err_x = float(x[-1] - dest_x)
    reaches_dest = abs(arrival_err_x) <= 1e-9 * max(1.0, river_width)
    path_len = compute_arc_length(x, y)

    return NavigationResult(
        success=True,
        status=NavigationStatus.KINEMATIC_BENCHMARK,
        crossing_time=T,
        normalized_time=1.0,
        time=time,
        x=x,
        y=y,
        heading=heading,
        current_velocity=current_vel,
        ground_velocity=ground_vel,
        path_length=path_len,
        endpoint_error=abs(arrival_err_x),
        multiplier=None,
        optimality_gap=None,
        metadata={
            "strategy": "perpendicular_drift",
            "profile_type": type(profile).__name__,
            "river_width": river_width,
            "boat_speed": boat_speed,
            "beta": profile.mean_velocity() / boat_speed,
            "start": (float(start_x), 0.0),
            "destination": (dest_x, float(river_width)),
            "reaches_prescribed_destination": reaches_dest,
            "downstream_drift_m": float(x[-1] - start_x),
            "longitudinal_arrival_error_m": arrival_err_x,
        },
    )


def solve_constant_heading_longitudinal(
    profile: LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Strategy N3: Constant heading with integrated drift compensation (Section 6.2).

    For directly opposite endpoints (Delta X = 0):
        cos(theta_const) = -U / V,
        T_const = L / sqrt(V^2 - U^2)   (feasible whenever |U| < V, even if u_max >= V!),
        x(y) = x_A + (int_0^y u(s) ds - U y) / sqrt(V^2 - U^2).
    """
    validate_profile_width(profile, river_width)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

    if abs(pt_a[1]) > 1e-12 or abs(pt_b[1] - river_width) > 1e-12:
        return make_failed_result(
            status=NavigationStatus.UNSUPPORTED,
            metadata={
                "reason": "solve_constant_heading_longitudinal requires bank-to-bank endpoints y_A=0, y_B=L.",
                "start": pt_a,
                "destination": pt_b,
            },
        )

    U = float(profile.mean_velocity())
    beta = U / boat_speed
    delta_X = (pt_b[0] - pt_a[0]) / river_width

    meta: dict[str, object] = {
        "strategy": "constant_heading",
        "profile_type": type(profile).__name__,
        "river_width": river_width,
        "boat_speed": boat_speed,
        "mean_current": U,
        "beta": beta,
        "start": pt_a,
        "destination": pt_b,
    }

    # General constant-heading equation: (U + V cos theta) / (V sin theta) = delta_X, sin theta > 0
    # => cos(theta) + delta_X * sin(theta) = -beta.
    R = math.hypot(1.0, delta_X)
    phi = math.atan2(delta_X, 1.0)
    ratio = -beta / R
    if abs(ratio) >= 1.0 - 1e-15:
        meta["reason"] = "Mean current exceeds constant-heading reachability cone (|U| >= V sqrt(1 + delta_X^2))."
        return make_failed_result(
            status=NavigationStatus.UNREACHABLE,
            crossing_time=math.inf,
            normalized_time=math.inf,
            metadata=meta,
        )

    # Two roots of cos(theta - phi) = ratio are phi +/- acos(ratio); pick valid theta in (0, pi) with largest sin(theta)
    acos_val = math.acos(max(-1.0, min(1.0, ratio)))
    cand_thetas: list[float] = []
    for sgn in (-1.0, 1.0):
        th_c = phi + sgn * acos_val
        # Normalize into (-pi, pi]
        th_c = math.atan2(math.sin(th_c), math.cos(th_c))
        if 1e-14 < th_c < math.pi - 1e-14 and math.sin(th_c) > 1e-14:
            cand_thetas.append(th_c)

    if not cand_thetas:
        meta["reason"] = "No constant heading with positive cross-river velocity reaches destination."
        return make_failed_result(
            status=NavigationStatus.UNREACHABLE,
            crossing_time=math.inf,
            normalized_time=math.inf,
            metadata=meta,
        )

    theta_const = max(cand_thetas, key=math.sin)
    sin_th = math.sin(theta_const)
    cos_th = math.cos(theta_const)

    vy_const = boat_speed * sin_th
    tau_total = 1.0 / sin_th
    crossing_time = river_width / vy_const

    time = np.linspace(0.0, crossing_time, n_samples, dtype=np.float64)
    y = vy_const * time
    y[0] = 0.0
    y[-1] = float(river_width)

    cum_u = _integrate_profile_cumulative(profile, y)
    # Use exact drift-cancellation difference (cum_u - U * y) when delta_X == 0 to eliminate endpoint roundoff
    if abs(delta_X) <= 1e-15:
        # Correct linear drift of numerical antiderivative so cum_u[-1] == U * L identically
        drift_corr = (cum_u[-1] - U * river_width) * (y / river_width)
        x = pt_a[0] + ((cum_u - drift_corr) - U * y) / vy_const
    else:
        drift_corr = (cum_u[-1] - U * river_width) * (y / river_width)
        x = pt_a[0] + ((cum_u - drift_corr) + boat_speed * cos_th * y) / vy_const

    u_x = np.asarray(profile.velocity(y), dtype=np.float64)
    heading = np.full(n_samples, theta_const, dtype=np.float64)
    current_vel = np.column_stack([u_x, np.zeros(n_samples, dtype=np.float64)])
    ground_vel = np.column_stack([u_x + boat_speed * cos_th, np.full(n_samples, vy_const, dtype=np.float64)])

    endpoint_err = math.hypot(float(x[-1]) - pt_b[0], float(y[-1]) - pt_b[1])
    path_len = compute_arc_length(x, y)
    meta["theta_constant_rad"] = theta_const
    meta["theta_constant_deg"] = math.degrees(theta_const)

    return NavigationResult(
        success=True,
        status=NavigationStatus.FEASIBLE_CONSTANT_HEADING,
        crossing_time=crossing_time,
        normalized_time=tau_total,
        time=time,
        x=x,
        y=y,
        heading=heading,
        current_velocity=current_vel,
        ground_velocity=ground_vel,
        path_length=path_len,
        endpoint_error=endpoint_err,
        multiplier=None,
        optimality_gap=None,
        metadata=meta,
    )


def _panel_alpha_grid_for_flow(
    dimless: DimensionlessLongitudinalFlow,
    q: float,
    q_max_pos: float | None,
    n_base: int = 240,
) -> NDArray[np.float64]:
    """Construct knot-subdivided and boundary-layer-refined alpha grid in [0, pi]."""
    parts: list[NDArray[np.float64]] = [
        np.linspace(0.0, math.pi, n_base + 1, dtype=np.float64),
        _extract_profile_alpha_knots(dimless.profile),
    ]
    pts = _boundary_layer_points(q, q_max_pos)
    if pts is not None:
        bl = pts[0]
        lo_bl = max(1e-6, min(1e-4, 0.1 * bl))
        hi_bl = max(lo_bl * 10.0, min(0.4, 5.0 * bl))
        left_dense = np.geomspace(lo_bl, hi_bl, 28)
        right_dense = math.pi - left_dense[::-1]
        parts.extend([left_dense, right_dense])
    elif q_max_pos is not None and abs(q - q_max_pos) <= 1e-12 * max(1.0, q_max_pos):
        left_dense = np.geomspace(1e-6, 0.25, 28)
        right_dense = math.pi - left_dense[::-1]
        parts.extend([left_dense, right_dense])
    return np.unique(np.concatenate(parts))


def _fast_panel_drift_and_bound(
    dimless: DimensionlessLongitudinalFlow,
    q: float,
    q_max_pos: float | None,
    w_min: float,
    n_base: int = 200,
) -> tuple[float, float, float]:
    """Vectorized 16-pt Gauss-Legendre evaluation of (F(q), tau_curved(q), int d(Y;q) dY)."""
    alpha_grid = _panel_alpha_grid_for_flow(dimless, q, q_max_pos, n_base=n_base)
    half_h = 0.5 * np.diff(alpha_grid)[:, None]
    mid = 0.5 * (alpha_grid[:-1] + alpha_grid[1:])[:, None]
    alpha_pts = mid + half_h * _GL16_NODES[None, :]

    s_h = np.sin(0.5 * alpha_pts)
    c_h = np.cos(0.5 * alpha_pts)
    dY_da = s_h * c_h
    w_pts = np.asarray(dimless.velocity_barycentric(s_h * s_h, c_h * c_h), dtype=np.float64)
    a_pts = 1.0 + q * w_pts

    if q_max_pos is not None and abs(q - q_max_pos) <= 1e-15 * max(1.0, q_max_pos):
        a_minus_q = q_max_pos * np.maximum(0.0, w_pts - w_min)
        a_plus_q = a_pts + q
    elif q >= 0.0:
        a_minus_q = (1.0 - q) + q * w_pts
        a_plus_q = a_pts + q
    else:
        a_minus_q = a_pts - q
        a_plus_q = (1.0 + q) + q * w_pts

    prod = a_minus_q * a_plus_q
    if np.any(prod < -1e-13):
        return (math.nan, math.nan, math.nan)
    pos_mask = prod > 1e-28
    safe_d = np.where(pos_mask, np.sqrt(np.maximum(prod, 1e-28)), 1.0)
    x_int = np.where(pos_mask, ((w_pts * a_pts - q) / safe_d) * dY_da, 0.0)
    tau_int = np.where(pos_mask, (a_pts / safe_d) * dY_da, 0.0)
    lb_int = np.where(pos_mask, safe_d * dY_da, 0.0)

    weights = half_h[:, 0]
    f_val = float(np.dot(weights, x_int @ _GL16_WEIGHTS))
    tau_val = float(np.dot(weights, tau_int @ _GL16_WEIGHTS))
    lb_val = float(np.dot(weights, lb_int @ _GL16_WEIGHTS))
    return f_val, tau_val, lb_val


def _invert_tau_to_alpha(
    alpha_grid: NDArray[np.float64],
    tau_grid: NDArray[np.float64],
    tau_query: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Invert strictly increasing tau(alpha) to high precision via PCHIP seed + Newton polish."""
    keep = np.concatenate([[True], np.diff(tau_grid) > 0.0])
    alpha_est = np.clip(
        PchipInterpolator(tau_grid[keep], alpha_grid[keep])(tau_query), 0.0, math.pi
    )
    tau_spline = CubicSpline(alpha_grid, tau_grid)
    dtau_spline = tau_spline.derivative(1)
    for _ in range(3):
        f_val = tau_spline(alpha_est) - tau_query
        df_val = dtau_spline(alpha_est)
        safe = np.abs(df_val) > 1e-12
        step = np.zeros_like(alpha_est)
        step[safe] = f_val[safe] / df_val[safe]
        alpha_est = np.clip(alpha_est - step, 0.0, math.pi)
    return alpha_est


def _eval_w_alpha(
    dimless_flow: DimensionlessLongitudinalFlow, alpha: float
) -> tuple[float, float]:
    """Return (w(Y(alpha)), dY/dalpha) using Y = sin^2(alpha/2), 1 - Y = cos^2(alpha/2)."""
    s_half = math.sin(0.5 * alpha)
    c_half = math.cos(0.5 * alpha)
    Y0 = s_half * s_half
    Y1 = c_half * c_half
    dY_dalpha = s_half * c_half
    w_val = float(dimless_flow.velocity_barycentric(Y0, Y1))
    return w_val, dY_dalpha


def _denom_d(w: float, q: float, q_max_pos: float | None = None, w_min: float = 0.0) -> float:
    """Numerically stable evaluation of d(Y; q) = sqrt((a - q) * (a + q)), a = 1 + q * w."""
    a = 1.0 + q * w
    if q_max_pos is not None and abs(q - q_max_pos) <= 1e-15 * max(1.0, q_max_pos):
        a_minus_q = q_max_pos * max(0.0, w - w_min)
        a_plus_q = a + q
    elif q >= 0.0:
        a_minus_q = (1.0 - q) + q * w
        a_plus_q = a + q
    else:
        # For q < 0, |q| = -q, so a - |q| = a + q = (1 + q) + q * w
        a_minus_q = a - q
        a_plus_q = (1.0 + q) + q * w
    prod = a_minus_q * a_plus_q
    if prod <= 0.0:
        return 0.0
    return math.sqrt(prod)


def _boundary_layer_points(q: float, q_max_pos: float | None) -> list[float] | None:
    """Return interior quadrature break points resolving sqrt(q_max - q) bank boundary layers."""
    if q_max_pos is None or q <= 0.0:
        return None
    gap = max(0.0, 1.0 - q / q_max_pos)
    if 0.0 < gap < 1e-2:
        bl = max(1e-7, min(0.25, math.sqrt(gap)))
        return [bl, min(0.4, 5.0 * bl), max(math.pi - 0.4, math.pi - 5.0 * bl), math.pi - bl]
    return None


def compute_longitudinal_lower_bound(
    dimless_flow: DimensionlessLongitudinalFlow,
    q: float,
    delta_X: float = 0.0,
    q_max_pos: float | None = None,
    w_min: float = 0.0,
) -> float:
    """Evaluate global dimensionless lower bound int_0^1 d(Y; q) dY - q * delta_X."""
    if _extract_profile_alpha_knots(dimless_flow.profile).size > 0:
        _, _, lb_val = _fast_panel_drift_and_bound(
            dimless_flow, q, q_max_pos=q_max_pos, w_min=w_min, n_base=300
        )
        return float(lb_val - q * delta_X)

    def integrand(alpha: float) -> float:
        w, dY_da = _eval_w_alpha(dimless_flow, alpha)
        d = _denom_d(w, q, q_max_pos=q_max_pos, w_min=w_min)
        return d * dY_da

    pts = _boundary_layer_points(q, q_max_pos)
    val, _ = quad(
        integrand,
        0.0,
        math.pi,
        points=pts,
        epsabs=QUAD_ATOL,
        epsrel=QUAD_RTOL,
        limit=250,
    )
    return float(val - q * delta_X)


def endpoint_residual(
    dimless_flow: DimensionlessLongitudinalFlow,
    q: float,
    q_max_pos: float | None = None,
    w_min: float = 0.0,
) -> float:
    """Evaluate dimensionless longitudinal drift F(q) = int_0^1 [w(1 + q w) - q] / d(Y; q) dY."""
    if _extract_profile_alpha_knots(dimless_flow.profile).size > 0:
        f_val, _, _ = _fast_panel_drift_and_bound(
            dimless_flow, q, q_max_pos=q_max_pos, w_min=w_min, n_base=300
        )
        return float(f_val)

    def integrand(alpha: float) -> float:
        w, dY_da = _eval_w_alpha(dimless_flow, alpha)
        if dY_da == 0.0:
            return 0.0
        a = 1.0 + q * w
        d = _denom_d(w, q, q_max_pos=q_max_pos, w_min=w_min)
        if d == 0.0:
            return math.copysign(math.inf, w * a - q)
        return ((w * a - q) / d) * dY_da

    pts = _boundary_layer_points(q, q_max_pos)
    val, _ = quad(
        integrand,
        0.0,
        math.pi,
        points=pts,
        epsabs=QUAD_ATOL,
        epsrel=QUAD_RTOL,
        limit=250,
    )
    return float(val)


def _locate_high_current_peaks(
    dimless: DimensionlessLongitudinalFlow,
    w_probe: NDArray[np.float64],
    threshold: float = 0.85,
) -> list[tuple[float, float]]:
    """Return refined (Y_peak, abs_w_peak) pairs for isolated local maxima with |w| > threshold."""
    abs_w = np.abs(w_probe)
    n_pts = abs_w.size - 1
    if float(np.max(abs_w) - np.min(abs_w)) <= 1e-14:
        return []

    cand_indices: list[int] = []
    if abs_w[0] > threshold and abs_w[0] > abs_w[1]:
        cand_indices.append(0)
    for k in range(1, n_pts):
        if abs_w[k] > threshold and (
            (abs_w[k] > abs_w[k - 1] and abs_w[k] >= abs_w[k + 1])
            or (abs_w[k] >= abs_w[k - 1] and abs_w[k] > abs_w[k + 1])
        ):
            cand_indices.append(k)
    if abs_w[n_pts] > threshold and abs_w[n_pts] > abs_w[n_pts - 1]:
        cand_indices.append(n_pts)

    peaks: list[tuple[float, float]] = []
    h = 1.0 / n_pts
    for idx in cand_indices:
        y_lo = max(0.0, idx * h - 2.0 * h)
        y_hi = min(1.0, idx * h + 2.0 * h)
        res = minimize_scalar(
            lambda Y: -abs(float(dimless.velocity(Y))),
            bounds=(y_lo, y_hi),
            method="bounded",
            options={"xatol": 1e-14},
        )
        y_opt = float(np.clip(res.x, 0.0, 1.0))
        w_opt = abs(float(dimless.velocity(y_opt)))
        if abs(float(dimless.velocity(idx * h))) > w_opt:
            y_opt = idx * h
            w_opt = abs(float(dimless.velocity(y_opt)))

        if not any(abs(y_opt - yp) < 1e-5 for yp, _ in peaks):
            peaks.append((y_opt, w_opt))

    peaks.sort(key=lambda pair: pair[0])
    return peaks


def _assess_empirical_critical_convergence(
    dimless: DimensionlessLongitudinalFlow,
    w_probe: NDArray[np.float64],
    peaks: list[tuple[float, float]],
) -> tuple[bool, str, float | None]:
    """Assess whether int_0^1 dY / sqrt(1 - w(Y)^2) converges when max |w(Y)| == 1 (Section 4.2).

    Returns (is_convergent, classification_tag, estimated_exponent).
    """
    abs_w = np.abs(w_probe)
    # Check for a constant critical plateau |w(Y)| == 1 over an interval
    if int(np.sum(abs_w >= 1.0 - 1e-12)) >= 3:
        return (False, "empirical_constant_plateau", None)

    crit_peaks = [yp for yp, wp in peaks if 1.0 - wp <= 1e-11]
    if not crit_peaks:
        crit_peaks = [float(np.argmax(abs_w)) / (abs_w.size - 1)]

    deltas = np.array([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4], dtype=np.float64)
    max_exponent = 0.0

    for yc in crit_peaks:
        for sign in (-1.0, 1.0):
            if yc + sign * deltas[-1] < 0.0 or yc + sign * deltas[-1] > 1.0:
                continue
            y_eval = yc + sign * deltas
            w_eval = np.abs(np.asarray(dimless.velocity(y_eval), dtype=np.float64))
            gaps = 1.0 - w_eval
            if np.any(gaps <= 1e-13):
                # Flat critical plateau or high-order tangency
                return (False, "empirical_plateau_or_high_order", None)
            slope = float(np.polyfit(np.log(deltas), np.log(gaps), 1)[0])
            max_exponent = max(max_exponent, slope)

    if max_exponent == 0.0:
        return (False, "empirical_unresolved_critical_point", None)
    if max_exponent >= 1.95:
        return (False, "empirical_divergent_exponent_ge_2", max_exponent)
    return (True, "empirical_convergent_exponent_lt_2", max_exponent)


def solve_straight_trajectory(
    profile: LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start_x: float = 0.0,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Local drift-cancellation strategy u(y) + V cos(theta(y)) = 0 (Sections 1.4.1, 4.1, 4.2, 4.5)."""
    validate_profile_width(profile, river_width)
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

    dimless = profile.dimensionless(boat_speed=boat_speed)
    y_probe = np.linspace(0.0, profile.river_width, 2001, dtype=np.float64)
    w_probe = np.asarray(profile.velocity(y_probe), dtype=np.float64) / boat_speed
    peaks = _locate_high_current_peaks(dimless, w_probe, threshold=0.85)
    peak_max = max((wp for _, wp in peaks), default=0.0)

    w_max_abs = max(
        abs(dimless.max_velocity()),
        abs(dimless.min_velocity()),
        float(np.max(np.abs(w_probe))),
        peak_max,
    )

    peak_class = profile.critical_peak_classification()
    meta: dict[str, object] = {
        "strategy": "straight_trajectory",
        "profile_type": type(profile).__name__,
        "river_width": river_width,
        "boat_speed": boat_speed,
        "beta": dimless.mean_velocity(),
        "w_max_abs": w_max_abs,
        "critical_peak_classification": peak_class.value,
    }

    if w_max_abs > 1.0 + 1e-14:
        meta["reason"] = "Maximum current exceeds boat speed (U_max > V); straight crossing is impossible."
        return make_failed_result(
            status=NavigationStatus.UNREACHABLE,
            crossing_time=math.inf,
            normalized_time=math.inf,
            metadata=meta,
        )

    if abs(w_max_abs - 1.0) <= 1e-13:
        if peak_class in (
            CriticalPeakClassification.CONSTANT_PLATEAU,
            CriticalPeakClassification.SMOOTH_EXPONENT_GE_2,
        ):
            meta["reason"] = (
                f"Straight-trajectory crossing-time integral diverges at U_max = V ({peak_class.value})."
            )
            return make_failed_result(
                status=NavigationStatus.UNREACHABLE,
                crossing_time=math.inf,
                normalized_time=math.inf,
                metadata=meta,
            )
        if peak_class == CriticalPeakClassification.UNKNOWN:
            converges, class_tag, alpha_est = _assess_empirical_critical_convergence(
                dimless, w_probe, peaks
            )
            meta["empirical_critical_assessment"] = class_tag
            if alpha_est is not None:
                meta["estimated_critical_exponent"] = alpha_est
            if not converges:
                meta["reason"] = (
                    f"Straight-trajectory crossing-time integral diverges at U_max = V ({class_tag})."
                )
                return make_failed_result(
                    status=NavigationStatus.UNREACHABLE,
                    crossing_time=math.inf,
                    normalized_time=math.inf,
                    metadata=meta,
                )

    # Build adaptive quadrature break points and refined panel grid around current maxima (Section 4.1 & 13.2)
    quad_break_points: list[float] = []
    emp_alpha_knots = _extract_profile_alpha_knots(profile)
    refined_alpha_nodes: list[NDArray[np.float64]] = [
        np.linspace(0.0, math.pi, 401, dtype=np.float64),
        emp_alpha_knots,
    ]

    for y_pk, w_pk in peaks:
        alpha_pk = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, y_pk))))
        gap_pk = max(0.0, 1.0 - w_pk)
        sigma_pk = max(1e-7, math.sqrt(max(gap_pk, 1e-15)))

        if gap_pk <= 1e-13:
            if 1e-10 < alpha_pk < math.pi - 1e-10:
                quad_break_points.append(alpha_pk)
        else:
            for mult in (0.0, 2.0, 20.0):
                for sgn in (-1.0, 1.0):
                    pt = alpha_pk + sgn * mult * sigma_pk
                    if 1e-10 < pt < math.pi - 1e-10:
                        quad_break_points.append(pt)

        if gap_pk < 0.08:
            lo_off = min(1e-6, 0.05 * sigma_pk)
            offsets = np.geomspace(max(1e-8, lo_off), 0.25, 36)
            local_pts = np.concatenate(
                [alpha_pk - offsets[::-1], [alpha_pk], alpha_pk + offsets]
            )
            local_pts = local_pts[(local_pts >= 0.0) & (local_pts <= math.pi)]
            refined_alpha_nodes.append(local_pts)

    # Deduplicate quad break points to maintain well-separated subintervals
    quad_pts_sorted: list[float] = []
    for pt in sorted(quad_break_points):
        if not quad_pts_sorted or (pt - quad_pts_sorted[-1]) > 1e-9:
            quad_pts_sorted.append(pt)

    def _straight_integrand(alpha: float) -> float:
        w_val, dY_da = _eval_w_alpha(dimless, alpha)
        if dY_da == 0.0:
            return 0.0
        one_minus_w2 = (1.0 - w_val) * (1.0 + w_val)
        if one_minus_w2 <= 0.0:
            return math.inf
        return dY_da / math.sqrt(one_minus_w2)

    # Vectorized 16-point Gauss-Legendre cumulative quadrature on knot-subdivided + peak-refined alpha grid
    alpha_grid = np.unique(np.concatenate(refined_alpha_nodes))
    half_h = 0.5 * np.diff(alpha_grid)[:, None]
    mid = 0.5 * (alpha_grid[:-1] + alpha_grid[1:])[:, None]
    alpha_pts = mid + half_h * _GL16_NODES[None, :]

    s_h = np.sin(0.5 * alpha_pts)
    c_h = np.cos(0.5 * alpha_pts)
    w_pts = np.asarray(dimless.velocity_barycentric(s_h * s_h, c_h * c_h), dtype=np.float64)
    denom_pts = np.sqrt(np.maximum(1e-300, (1.0 - w_pts) * (1.0 + w_pts)))
    integrand_pts = (s_h * c_h) / denom_pts

    seg_taus = (half_h[:, 0]) * (integrand_pts @ _GL16_WEIGHTS)
    tau_grid = np.concatenate([[0.0], np.cumsum(seg_taus)])

    if emp_alpha_knots.size > 0 and w_max_abs < 1.0 - 1e-5:
        # Exact knot-subdivided 16-point Gauss-Legendre integration on piecewise polynomials
        tau_total = float(tau_grid[-1])
    else:
        tau_total_quad, _ = quad(
            _straight_integrand,
            0.0,
            math.pi,
            points=quad_pts_sorted if quad_pts_sorted else None,
            epsabs=QUAD_ATOL,
            epsrel=QUAD_RTOL,
            limit=max(250, len(quad_pts_sorted) * 20 + 100),
        )
        tau_total = float(tau_total_quad)
        if tau_grid[-1] > 0.0:
            tau_grid = tau_grid * (tau_total / float(tau_grid[-1]))

    crossing_time = float(scaler.to_physical_time(tau_total))

    # Uniform time resampling via monotonic PCHIP seed + cubic spline Newton inversion
    tau_samples = np.linspace(0.0, tau_total, n_samples, dtype=np.float64)
    alpha_samples = _invert_tau_to_alpha(alpha_grid, tau_grid, tau_samples)
    alpha_samples[0] = 0.0
    alpha_samples[-1] = math.pi

    s_half = np.sin(0.5 * alpha_samples)
    c_half = np.cos(0.5 * alpha_samples)
    Y_samples = s_half * s_half
    Y1_samples = c_half * c_half

    w_samples = np.clip(
        np.asarray(dimless.velocity_barycentric(Y_samples, Y1_samples), dtype=np.float64),
        -1.0,
        1.0,
    )
    heading = np.arccos(-w_samples)

    time = np.asarray(scaler.to_physical_time(tau_samples), dtype=np.float64)
    x = np.full(n_samples, float(start_x), dtype=np.float64)
    y = np.asarray(scaler.to_physical_length(Y_samples), dtype=np.float64)
    y[0] = 0.0
    y[-1] = river_width

    u_x = boat_speed * w_samples
    current_vel = np.column_stack([u_x, np.zeros(n_samples, dtype=np.float64)])
    ground_vel = current_vel + boat_speed * np.column_stack([np.cos(heading), np.sin(heading)])

    return NavigationResult(
        success=True,
        status=NavigationStatus.FEASIBLE_STRAIGHT,
        crossing_time=crossing_time,
        normalized_time=tau_total,
        time=time,
        x=x,
        y=y,
        heading=heading,
        current_velocity=current_vel,
        ground_velocity=ground_vel,
        path_length=float(river_width),
        endpoint_error=0.0,
        multiplier=None,
        optimality_gap=None,
        metadata=meta,
    )


def _reconstruct_curved_crossing(
    dimless: DimensionlessLongitudinalFlow,
    q_star: float,
    q_max_pos: float | None,
    w_min: float,
    n_grid: int = 500,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Integrate X(alpha) and tau(alpha) across alpha in [0, pi] via vectorized Gauss-Legendre panels."""
    alpha_grid = _panel_alpha_grid_for_flow(dimless, q_star, q_max_pos, n_base=n_grid)

    half_h = 0.5 * np.diff(alpha_grid)[:, None]
    mid = 0.5 * (alpha_grid[:-1] + alpha_grid[1:])[:, None]
    alpha_pts = mid + half_h * _GL16_NODES[None, :]

    s_h = np.sin(0.5 * alpha_pts)
    c_h = np.cos(0.5 * alpha_pts)
    dY_da = s_h * c_h
    w_pts = np.asarray(dimless.velocity_barycentric(s_h * s_h, c_h * c_h), dtype=np.float64)
    a_pts = 1.0 + q_star * w_pts

    if q_max_pos is not None and abs(q_star - q_max_pos) <= 1e-15 * max(1.0, q_max_pos):
        a_minus_q = q_max_pos * np.maximum(0.0, w_pts - w_min)
        a_plus_q = a_pts + q_star
    elif q_star >= 0.0:
        a_minus_q = (1.0 - q_star) + q_star * w_pts
        a_plus_q = a_pts + q_star
    else:
        a_minus_q = a_pts - q_star
        a_plus_q = (1.0 + q_star) + q_star * w_pts

    prod_rec = a_minus_q * a_plus_q
    pos_rec = prod_rec > 1e-28
    d_pts = np.where(pos_rec, np.sqrt(np.maximum(prod_rec, 1e-28)), 1.0)
    x_int = np.where(pos_rec, ((w_pts * a_pts - q_star) / d_pts) * dY_da, 0.0)
    tau_int = np.where(pos_rec, (a_pts / d_pts) * dY_da, 0.0)

    dx_segs = (half_h[:, 0]) * (x_int @ _GL16_WEIGHTS)
    dt_segs = (half_h[:, 0]) * (tau_int @ _GL16_WEIGHTS)

    X_grid = np.concatenate([[0.0], np.cumsum(dx_segs)])
    tau_grid = np.concatenate([[0.0], np.cumsum(dt_segs)])
    return alpha_grid, X_grid, tau_grid


def solve_optimal_longitudinal(
    profile: LongitudinalFlow,
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    allow_bank_navigation: bool = True,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
    scalar_only: bool = False,
    include_junction_samples: bool = False,
    fast_panel_quad: bool = False,
) -> NavigationResult:
    """Global minimum-time trajectory in a nonuniform longitudinal current u(y) e_x (Section 1.4.2-1.4.4)."""
    validate_profile_width(profile, river_width)
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

    if abs(pt_a[1]) > 1e-12 or abs(pt_b[1] - river_width) > 1e-12:
        return make_failed_result(
            status=NavigationStatus.UNSUPPORTED,
            metadata={
                "reason": "solve_optimal_longitudinal requires bank-to-bank endpoints y_A=0, y_B=L; use solve_zermelo for interior endpoints.",
                "start": pt_a,
                "destination": pt_b,
            },
        )

    delta_X = (pt_b[0] - pt_a[0]) / river_width
    dimless = profile.dimensionless(boat_speed=boat_speed)

    y_probe = np.linspace(0.0, profile.river_width, 2001, dtype=np.float64)
    w_probe = np.asarray(profile.velocity(y_probe), dtype=np.float64) / boat_speed
    w_min = min(dimless.min_velocity(), float(np.min(w_probe)))
    w_max = max(dimless.max_velocity(), float(np.max(w_probe)))
    beta = dimless.mean_velocity()

    meta: dict[str, object] = {
        "strategy": "optimal_longitudinal",
        "profile_type": type(profile).__name__,
        "river_width": river_width,
        "boat_speed": boat_speed,
        "beta": beta,
        "w_min": w_min,
        "w_max": w_max,
        "start": pt_a,
        "destination": pt_b,
        "allow_bank_navigation": allow_bank_navigation,
    }

    # Physical unreachability checks
    if w_min >= 1.0 - 1e-15 and delta_X <= 0.0:
        meta["reason"] = "w(Y) >= 1 everywhere across the river; cannot achieve delta_X <= 0."
        return make_failed_result(
            status=NavigationStatus.UNREACHABLE,
            crossing_time=math.inf,
            normalized_time=math.inf,
            metadata=meta,
        )
    if w_max <= -1.0 + 1e-15 and delta_X >= 0.0:
        meta["reason"] = "w(Y) <= -1 everywhere across the river; cannot achieve delta_X >= 0."
        return make_failed_result(
            status=NavigationStatus.UNREACHABLE,
            crossing_time=math.inf,
            normalized_time=math.inf,
            metadata=meta,
        )

    # Evaluate residual G(q) = F(q) - delta_X at q = 0
    g0 = beta - delta_X
    q_max_pos = (1.0 / (1.0 - w_min)) if w_min < 1.0 else None
    q_min_neg = (-1.0 / (1.0 + w_max)) if w_max > -1.0 else None

    boundary_mode = False
    upstream_tau = 0.0
    upstream_drift_comp = 0.0
    q_star = 0.0

    if abs(g0) <= 1e-14:
        q_star = 0.0
    elif g0 > 0.0:
        # Need q > 0 to reduce downstream drift F(q) toward delta_X
        def g_fn(q_val: float) -> float:
            if fast_panel_quad:
                fv, _, _ = _fast_panel_drift_and_bound(
                    dimless, q_val, q_max_pos=q_max_pos, w_min=w_min
                )
                return fv - delta_X
            return endpoint_residual(dimless, q_val, q_max_pos=q_max_pos, w_min=w_min) - delta_X

        if q_max_pos is None:
            # w_min >= 1 with delta_X > 0: search q in [0, +inf)
            q_hi = 1.0
            g_hi = g_fn(q_hi)
            while g_hi > 0.0 and q_hi < 1e8:
                q_hi *= 2.0
                g_hi = g_fn(q_hi)
            if g_hi > 0.0:
                meta["reason"] = "Destination lies outside downstream reachability cone."
                return make_failed_result(
                    status=NavigationStatus.UNREACHABLE,
                    crossing_time=math.inf,
                    normalized_time=math.inf,
                    metadata=meta,
                )
            q_star = float(brentq(g_fn, 0.0, q_hi, xtol=ROOT_TOL, rtol=ROOT_TOL))
        else:
            # Test limiting residual at q = q_max_pos (or approaching q_max_pos from below)
            w_0 = float(dimless.velocity(0.0))
            w_1 = float(dimless.velocity(1.0))
            bank_has_min = (abs(w_0 - w_min) <= 1e-12) or (abs(w_1 - w_min) <= 1e-12)

            # Probe progressively closer to q_max_pos first
            eps = 1e-3 * q_max_pos
            bracket_hi: float | None = None
            while eps >= 1e-13 * q_max_pos:
                q_try = q_max_pos - eps
                try:
                    g_try = g_fn(q_try)
                except Exception:
                    g_try = math.nan
                if math.isfinite(g_try) and g_try <= 0.0:
                    bracket_hi = q_try
                    break
                eps *= 0.1

            if bracket_hi is not None:
                q_star = float(brentq(g_fn, 0.0, bracket_hi, xtol=ROOT_TOL, rtol=ROOT_TOL))
            else:
                # Limiting integral at q_max_pos is finite and > 0: strong-current boundary regime!
                try:
                    if fast_panel_quad:
                        f_lim_val, _, _ = _fast_panel_drift_and_bound(
                            dimless, q_max_pos, q_max_pos=q_max_pos, w_min=w_min
                        )
                        g_lim = f_lim_val - delta_X
                    else:
                        g_lim = endpoint_residual(
                            dimless, q_max_pos, q_max_pos=q_max_pos, w_min=w_min
                        ) - delta_X
                except Exception as exc:
                    meta["reason"] = f"Failed to evaluate limiting residual at q_max: {exc}"
                    return make_failed_result(
                        status=NavigationStatus.NUMERICAL_FAILURE,
                        metadata=meta,
                    )

                if not math.isfinite(g_lim):
                    meta["reason"] = "Limiting residual did not converge cleanly near q_max."
                    return make_failed_result(
                        status=NavigationStatus.NUMERICAL_FAILURE,
                        metadata=meta,
                    )
                if abs(g_lim) <= 1e-12:
                    q_star = q_max_pos
                elif g_lim > 0.0:
                    if not bank_has_min:
                        meta["reason"] = "Interior minimum-current holding arc not yet supported."
                        return make_failed_result(
                            status=NavigationStatus.UNSUPPORTED,
                            metadata=meta,
                        )
                    if not allow_bank_navigation:
                        meta["reason"] = (
                            "Optimal crossing requires an upstream bank segment, "
                            "which was disabled via allow_bank_navigation=False."
                        )
                        meta["limiting_infimum_drift"] = g_lim
                        return make_failed_result(
                            status=NavigationStatus.UNSUPPORTED,
                            metadata=meta,
                        )
                    boundary_mode = True
                    q_star = q_max_pos
                    upstream_drift_comp = g_lim
                    upstream_tau = q_max_pos * g_lim  # g_lim / (1 - w_min)
                else:
                    q_star = float(brentq(g_fn, 0.0, q_max_pos, xtol=ROOT_TOL, rtol=ROOT_TOL))
    else:
        # g0 < 0: need q < 0
        def g_fn_neg(q_val: float) -> float:
            return endpoint_residual(dimless, q_val) - delta_X

        if q_min_neg is None:
            q_lo = -1.0
            g_lo = g_fn_neg(q_lo)
            while g_lo < 0.0 and q_lo > -1e8:
                q_lo *= 2.0
                g_lo = g_fn_neg(q_lo)
            if g_lo < 0.0:
                return make_failed_result(
                    status=NavigationStatus.UNREACHABLE,
                    crossing_time=math.inf,
                    normalized_time=math.inf,
                    metadata=meta,
                )
            q_star = float(brentq(g_fn_neg, q_lo, 0.0, xtol=ROOT_TOL, rtol=ROOT_TOL))
        else:
            eps = 1e-3 * abs(q_min_neg)
            bracket_lo: float | None = None
            while eps >= 1e-13 * abs(q_min_neg):
                q_try = q_min_neg + eps
                g_try = g_fn_neg(q_try)
                if math.isfinite(g_try) and g_try >= 0.0:
                    bracket_lo = q_try
                    break
                eps *= 0.1
            if bracket_lo is None:
                meta["reason"] = "Negative-current boundary regime not supported."
                return make_failed_result(status=NavigationStatus.UNSUPPORTED, metadata=meta)
            q_star = float(brentq(g_fn_neg, bracket_lo, 0.0, xtol=ROOT_TOL, rtol=ROOT_TOL))

    # Fast scalar-only exit for large bootstrap ensembles (Section 9.3)
    if scalar_only:
        _, tau_curved_fast, lb_int_fast = _fast_panel_drift_and_bound(
            dimless, q_star, q_max_pos=q_max_pos, w_min=w_min
        )
        tau_total = tau_curved_fast + upstream_tau
        tau_lb = lb_int_fast - q_star * delta_X
        optimality_gap = float(tau_total - tau_lb)
        status = (
            NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
            if boundary_mode
            else NavigationStatus.OPTIMAL_REGULAR
        )
        if boundary_mode:
            meta["upstream_bank_tau"] = upstream_tau
            meta["upstream_bank_time_s"] = float(scaler.to_physical_time(upstream_tau))
            meta["upstream_bank_distance_m"] = float(
                scaler.to_physical_length(upstream_drift_comp)
            )
        meta["tau_lower_bound"] = tau_lb
        meta["tau_curved"] = tau_curved_fast
        meta["scalar_only"] = True
        empty_1d = np.empty(0, dtype=np.float64)
        empty_2d = np.empty((0, 2), dtype=np.float64)
        return NavigationResult(
            success=True,
            status=status,
            crossing_time=float(scaler.to_physical_time(tau_total)),
            normalized_time=float(tau_total),
            time=empty_1d,
            x=empty_1d,
            y=empty_1d,
            heading=empty_1d,
            current_velocity=empty_2d,
            ground_velocity=empty_2d,
            path_length=math.nan,
            endpoint_error=0.0,
            multiplier=q_star,
            optimality_gap=optimality_gap,
            metadata=meta,
        )

    # Reconstruct curved crossing segment on alpha in [0, pi]
    alpha_grid, X_curved_grid, tau_curved_grid = _reconstruct_curved_crossing(
        dimless,
        q_star=q_star,
        q_max_pos=q_max_pos,
        w_min=w_min,
        n_grid=500,
    )
    tau_curved = float(tau_curved_grid[-1])
    tau_total = tau_curved + upstream_tau

    # Global optimality lower bound certificate
    if fast_panel_quad:
        _, _, lb_int = _fast_panel_drift_and_bound(
            dimless, q_star, q_max_pos=q_max_pos, w_min=w_min, n_base=500
        )
        tau_lb = lb_int - q_star * delta_X
    else:
        tau_lb = compute_longitudinal_lower_bound(
            dimless,
            q=q_star,
            delta_X=delta_X,
            q_max_pos=q_max_pos,
            w_min=w_min,
        )
    optimality_gap = float(tau_total - tau_lb)

    # Resample trajectory uniformly in dimensionless time tau in [0, tau_total]
    tau_samples = np.linspace(0.0, tau_total, n_samples, dtype=np.float64)
    if boundary_mode and include_junction_samples:
        w_0_chk = float(dimless.velocity(0.0))
        tau_junc = upstream_tau if (abs(w_0_chk - w_min) <= 1e-12) else tau_curved
        if np.min(np.abs(tau_samples - tau_junc)) > 1e-13 * max(1.0, tau_total):
            tau_samples = np.sort(np.append(tau_samples, tau_junc))

    n_eff = int(tau_samples.size)
    X_of_alpha = CubicSpline(alpha_grid, X_curved_grid)

    if not boundary_mode:
        alpha_samples = _invert_tau_to_alpha(alpha_grid, tau_curved_grid, tau_samples)
        alpha_samples[0] = 0.0
        alpha_samples[-1] = math.pi
        s_half = np.sin(0.5 * alpha_samples)
        c_half = np.cos(0.5 * alpha_samples)
        Y_samples = s_half * s_half
        Y1_samples = c_half * c_half
        X_samples = (pt_a[0] / river_width) + X_of_alpha(alpha_samples)
        w_samples = np.asarray(
            dimless.velocity_barycentric(Y_samples, Y1_samples), dtype=np.float64
        )
        cos_th = np.clip(-q_star / (1.0 + q_star * w_samples), -1.0, 1.0)
        heading = np.arccos(cos_th)
        status = NavigationStatus.OPTIMAL_REGULAR
        meta["segment_types"] = ["regular_crossing"] * n_eff
    else:
        w_0 = float(dimless.velocity(0.0))
        use_start_bank = abs(w_0 - w_min) <= 1e-12
        X_samples = np.empty(n_eff, dtype=np.float64)
        Y_samples = np.empty(n_eff, dtype=np.float64)
        w_samples = np.empty(n_eff, dtype=np.float64)
        heading = np.empty(n_eff, dtype=np.float64)

        X0 = pt_a[0] / river_width
        v_up_dimless = 1.0 - w_min  # upstream ground speed along minimum-current bank
        seg_types = ["regular_crossing"] * n_eff
        junc_tol = 1e-13 * max(1.0, tau_total)

        if use_start_bank:
            # Segment 1: upstream along Y = 0 from X0 to X0 - upstream_drift_comp
            mask_up = tau_samples <= upstream_tau
            X_samples[mask_up] = X0 - v_up_dimless * tau_samples[mask_up]
            Y_samples[mask_up] = 0.0
            w_samples[mask_up] = w_min
            heading[mask_up] = math.pi
            for idx_s in range(n_eff):
                if abs(float(tau_samples[idx_s]) - upstream_tau) <= junc_tol:
                    seg_types[idx_s] = "boundary_junction"
                elif mask_up[idx_s]:
                    seg_types[idx_s] = "upstream_compensation"

            # Segment 2: limiting curved crossing from (X0 - upstream_drift_comp, 0) to (X_B, 1)
            mask_c = ~mask_up
            tau_c = np.clip(tau_samples[mask_c] - upstream_tau, 0.0, tau_curved)
            alpha_c = _invert_tau_to_alpha(alpha_grid, tau_curved_grid, tau_c)
            if mask_c.any():
                alpha_c[-1] = math.pi
            s_half = np.sin(0.5 * alpha_c)
            c_half = np.cos(0.5 * alpha_c)
            Y_c = s_half * s_half
            Y1_c = c_half * c_half
            w_c = np.asarray(dimless.velocity_barycentric(Y_c, Y1_c), dtype=np.float64)
            X_samples[mask_c] = (X0 - upstream_drift_comp) + X_of_alpha(alpha_c)
            Y_samples[mask_c] = Y_c
            w_samples[mask_c] = w_c
            cos_th_c = np.clip(-q_star / (1.0 + q_star * w_c), -1.0, 1.0)
            heading[mask_c] = np.arccos(cos_th_c)
            meta["junction_bank"] = "start_bank_y0"
            meta["junction_tau"] = upstream_tau
            meta["junction_time_s"] = float(scaler.to_physical_time(upstream_tau))
            meta["junction_x_m"] = float(scaler.to_physical_length(X0 - upstream_drift_comp))
            meta["junction_y_m"] = pt_a[1]
        else:
            # Minimum current at Y = 1: curved crossing first, then upstream along Y = 1
            mask_c = tau_samples <= tau_curved
            tau_c = np.clip(tau_samples[mask_c], 0.0, tau_curved)
            alpha_c = _invert_tau_to_alpha(alpha_grid, tau_curved_grid, tau_c)
            if mask_c.any():
                alpha_c[0] = 0.0
            s_half = np.sin(0.5 * alpha_c)
            c_half = np.cos(0.5 * alpha_c)
            Y_c = s_half * s_half
            Y1_c = c_half * c_half
            w_c = np.asarray(dimless.velocity_barycentric(Y_c, Y1_c), dtype=np.float64)
            X_samples[mask_c] = X0 + X_of_alpha(alpha_c)
            Y_samples[mask_c] = Y_c
            w_samples[mask_c] = w_c
            cos_th_c = np.clip(-q_star / (1.0 + q_star * w_c), -1.0, 1.0)
            heading[mask_c] = np.arccos(cos_th_c)

            mask_up = ~mask_c
            X_end_curve = X0 + float(X_curved_grid[-1])
            X_samples[mask_up] = X_end_curve - v_up_dimless * (tau_samples[mask_up] - tau_curved)
            Y_samples[mask_up] = 1.0
            w_samples[mask_up] = w_min
            heading[mask_up] = math.pi
            for idx_s in range(n_eff):
                if abs(float(tau_samples[idx_s]) - tau_curved) <= junc_tol:
                    seg_types[idx_s] = "boundary_junction"
                elif mask_up[idx_s]:
                    seg_types[idx_s] = "upstream_compensation"
            meta["junction_bank"] = "destination_bank_yL"
            meta["junction_tau"] = tau_curved
            meta["junction_time_s"] = float(scaler.to_physical_time(tau_curved))
            meta["junction_x_m"] = float(scaler.to_physical_length(X_end_curve))
            meta["junction_y_m"] = pt_b[1]

        meta["segment_types"] = seg_types

        status = NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
        meta["upstream_bank_tau"] = upstream_tau
        meta["upstream_bank_time_s"] = float(scaler.to_physical_time(upstream_tau))
        meta["upstream_bank_distance_m"] = float(
            scaler.to_physical_length(upstream_drift_comp)
        )

    crossing_time = float(scaler.to_physical_time(tau_total))
    time = np.asarray(scaler.to_physical_time(tau_samples), dtype=np.float64)
    x = np.asarray(scaler.to_physical_length(X_samples), dtype=np.float64)
    y = np.asarray(scaler.to_physical_length(Y_samples), dtype=np.float64)
    y[0] = pt_a[1]
    y[-1] = pt_b[1]

    u_x = boat_speed * w_samples
    current_vel = np.column_stack([u_x, np.zeros(n_eff, dtype=np.float64)])
    ground_vel = current_vel + boat_speed * np.column_stack([np.cos(heading), np.sin(heading)])

    endpoint_err = math.hypot(float(x[-1]) - pt_b[0], float(y[-1]) - pt_b[1])
    path_len = compute_arc_length(x, y)

    meta["tau_lower_bound"] = tau_lb
    meta["tau_curved"] = tau_curved

    return NavigationResult(
        success=True,
        status=status,
        crossing_time=crossing_time,
        normalized_time=tau_total,
        time=time,
        x=x,
        y=y,
        heading=heading,
        current_velocity=current_vel,
        ground_velocity=ground_vel,
        path_length=path_len,
        endpoint_error=endpoint_err,
        multiplier=q_star,
        optimality_gap=optimality_gap,
        metadata=meta,
    )


def find_parabolic_critical_beta2() -> float:
    """Compute critical beta_2 where F(1; beta_2) = 0 for a parabolic longitudinal current.

    Above beta_2 (~0.765727), optimal crossing requires an upstream bank segment.
    """

    def f_at_q1(beta_val: float) -> float:
        prof = ParabolicLongitudinalFlow(river_width=1.0, mean_speed=beta_val)
        dimless = prof.dimensionless(boat_speed=1.0)
        return endpoint_residual(dimless, q=1.0, q_max_pos=1.0, w_min=0.0)

    return float(brentq(f_at_q1, 0.5, 1.2, xtol=1e-12, rtol=1e-12))


def find_profile_critical_betas(
    profile_factory: Callable[[float], LongitudinalFlow],
) -> dict[str, float]:
    """Return critical beta thresholds (beta_1_straight_limit, beta_2_bank_onset) for a unit-V family."""
    prof_unit = profile_factory(1.0)
    beta_1 = 1.0 / prof_unit.max_velocity()

    def f_lim(beta_val: float) -> float:
        prof = profile_factory(beta_val)
        dimless = prof.dimensionless(boat_speed=1.0)
        w_min = dimless.min_velocity()
        q_max = 1.0 / (1.0 - w_min)
        return endpoint_residual(dimless, q=q_max, q_max_pos=q_max, w_min=w_min)

    beta_2 = float(brentq(f_lim, 0.2 * beta_1, 3.0 * beta_1, xtol=1e-11, rtol=1e-11))
    return {
        "beta_1_straight_limit": float(beta_1),
        "beta_2_bank_onset": beta_2,
        "beta_3_uniform_limit": 1.0,
    }
