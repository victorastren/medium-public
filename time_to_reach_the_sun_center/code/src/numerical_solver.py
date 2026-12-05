"""High-accuracy DOP853 ODE solver for dimensionless radial free fall.

Integrates the first-order system
    dx/du = w
    dw/du = a_signed(x)
from initial state (x(0), w(0)) = (1, 0) up to a prescribed terminal radius
x_target >= 0 (x_target = 0 for regular models; x_target = eps > 0 for the
singular point-mass validation test).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.integrate import OdeSolution, solve_ivp

from src.constants import (
    G_SURFACE,
    METERS_PER_KILOMETER,
    R_SUN,
    SECONDS_PER_MINUTE,
    TAU_SUN,
    V_SUN,
)


@dataclass(frozen=True)
class OdeSolverConfig:
    """Numerical configuration for scipy.integrate.solve_ivp."""

    name: str = "C_reference"
    method: str = "DOP853"
    u_max: float = 2.0
    rtol: float = 1.0e-10
    atol: float = 1.0e-12
    max_step: float = 0.005


@dataclass(frozen=True)
class CrossingRecord:
    """State recorded when the probe crosses a prescribed normalized radius x_c."""

    x_target: float
    u: float
    t_s: float
    t_min: float
    w: float
    speed_m_s: float
    speed_km_s: float
    gamma: float
    g_m_s2: float


@dataclass(frozen=True)
class OdeFallResult:
    """Complete result of a numerical free-fall integration."""

    model_key: str
    config: OdeSolverConfig
    x_terminal: float
    u0: float
    w_terminal: float
    gamma_terminal: float
    t_fall_s: float
    t_fall_min: float
    v_terminal_m_s: float
    v_terminal_km_s: float
    g_terminal_m_s2: float
    u_steps: np.ndarray
    x_steps: np.ndarray
    w_steps: np.ndarray
    gamma_steps: np.ndarray
    sol: OdeSolution
    crossings: dict[float, CrossingRecord]
    nfev: int


def solve_radial_fall_ode(
    signed_accel_fn: Callable[[float], float],
    gamma_fn: Callable[[np.ndarray | float], np.ndarray | float],
    model_key: str = "solar_bs2005",
    config: OdeSolverConfig | None = None,
    x_terminal: float = 0.0,
    crossing_radii: tuple[float, ...] = (0.9, 0.75, 0.5, 0.25, 0.1),
) -> OdeFallResult:
    """Integrate the dimensionless radial equation of motion to x = x_terminal."""
    cfg = config if config is not None else OdeSolverConfig()

    def rhs(_u: float, state: np.ndarray) -> list[float]:
        x_val = float(state[0])
        w_val = float(state[1])
        return [w_val, float(signed_accel_fn(x_val))]

    def terminal_event(_u: float, state: np.ndarray) -> float:
        return float(state[0]) - x_terminal

    terminal_event.terminal = True  # type: ignore[attr-defined]
    terminal_event.direction = -1.0  # type: ignore[attr-defined]

    # Non-terminal events for exact intermediate radial crossings
    valid_crossings = [xc for xc in crossing_radii if x_terminal < xc < 1.0]
    events: list[Callable[[float, np.ndarray], float]] = [terminal_event]
    for xc in valid_crossings:

        def make_crossing_event(target_x: float) -> Callable[[float, np.ndarray], float]:
            def ev(_u: float, state: np.ndarray) -> float:
                return float(state[0]) - target_x

            ev.terminal = False  # type: ignore[attr-defined]
            ev.direction = -1.0  # type: ignore[attr-defined]
            return ev

        events.append(make_crossing_event(xc))

    ivp = solve_ivp(
        fun=rhs,
        t_span=(0.0, cfg.u_max),
        y0=[1.0, 0.0],
        method=cfg.method,
        rtol=cfg.rtol,
        atol=cfg.atol,
        max_step=cfg.max_step,
        dense_output=True,
        events=events,
    )

    if not ivp.success or ivp.t_events is None or len(ivp.t_events[0]) == 0:
        raise RuntimeError(
            f"ODE integration failed to reach terminal x={x_terminal} for {model_key}: "
            f"{ivp.message}"
        )

    u0 = float(ivp.t_events[0][0])
    y_term = ivp.y_events[0][0]
    w_term = float(y_term[1])
    gamma_term = float(gamma_fn(x_terminal))

    # Retain solver steps strictly within [0, u0] ending cleanly at (u0, x_terminal, w_term)
    mask = ivp.t < u0
    u_steps = np.concatenate((ivp.t[mask], [u0]))
    x_steps = np.concatenate((np.maximum(x_terminal, ivp.y[0, mask]), [x_terminal]))
    w_steps = np.concatenate((ivp.y[1, mask], [w_term]))
    gamma_steps = np.asarray(gamma_fn(x_steps), dtype=float)

    # Assemble crossing records (including surface x=1 and terminal x=x_terminal)
    crossings: dict[float, CrossingRecord] = {
        1.0: CrossingRecord(
            x_target=1.0,
            u=0.0,
            t_s=0.0,
            t_min=0.0,
            w=0.0,
            speed_m_s=0.0,
            speed_km_s=0.0,
            gamma=float(gamma_fn(1.0)),
            g_m_s2=float(gamma_fn(1.0)) * G_SURFACE,
        )
    }

    for idx, xc in enumerate(valid_crossings, start=1):
        if len(ivp.t_events[idx]) > 0:
            uc = float(ivp.t_events[idx][0])
            wc = float(ivp.y_events[idx][0][1])
            gc = float(gamma_fn(xc))
            crossings[xc] = CrossingRecord(
                x_target=xc,
                u=uc,
                t_s=uc * TAU_SUN,
                t_min=(uc * TAU_SUN) / SECONDS_PER_MINUTE,
                w=wc,
                speed_m_s=abs(wc) * V_SUN,
                speed_km_s=(abs(wc) * V_SUN) / METERS_PER_KILOMETER,
                gamma=gc,
                g_m_s2=gc * G_SURFACE,
            )

    crossings[x_terminal] = CrossingRecord(
        x_target=x_terminal,
        u=u0,
        t_s=u0 * TAU_SUN,
        t_min=(u0 * TAU_SUN) / SECONDS_PER_MINUTE,
        w=w_term,
        speed_m_s=abs(w_term) * V_SUN,
        speed_km_s=(abs(w_term) * V_SUN) / METERS_PER_KILOMETER,
        gamma=gamma_term,
        g_m_s2=gamma_term * G_SURFACE,
    )

    return OdeFallResult(
        model_key=model_key,
        config=cfg,
        x_terminal=x_terminal,
        u0=u0,
        w_terminal=w_term,
        gamma_terminal=gamma_term,
        t_fall_s=u0 * TAU_SUN,
        t_fall_min=(u0 * TAU_SUN) / SECONDS_PER_MINUTE,
        v_terminal_m_s=abs(w_term) * V_SUN,
        v_terminal_km_s=(abs(w_term) * V_SUN) / METERS_PER_KILOMETER,
        g_terminal_m_s2=gamma_term * G_SURFACE,
        u_steps=u_steps,
        x_steps=x_steps,
        w_steps=w_steps,
        gamma_steps=gamma_steps,
        sol=ivp.sol,
        crossings=crossings,
        nfev=int(ivp.nfev),
    )


def sample_ode_trajectory(
    ode_res: OdeFallResult,
    gamma_fn: Callable[[np.ndarray | float], np.ndarray | float],
    n_points: int = 1_000,
) -> dict[str, np.ndarray]:
    """Sample a dense output trajectory uniformly on u in [0, u0]."""
    u_grid = np.linspace(0.0, ode_res.u0, n_points)
    state = ode_res.sol(u_grid)
    x_grid = np.clip(state[0], ode_res.x_terminal, 1.0)
    x_grid[0] = 1.0
    x_grid[-1] = ode_res.x_terminal
    w_grid = state[1]
    w_grid[0] = 0.0
    w_grid[-1] = ode_res.w_terminal
    gamma_grid = np.asarray(gamma_fn(x_grid), dtype=float)

    return {
        "u": u_grid,
        "x": x_grid,
        "w": w_grid,
        "gamma": gamma_grid,
        "t_s": u_grid * TAU_SUN,
        "t_min": (u_grid * TAU_SUN) / SECONDS_PER_MINUTE,
        "r_m": x_grid * R_SUN,
        "vr_m_s": w_grid * V_SUN,
        "speed_m_s": np.abs(w_grid) * V_SUN,
        "speed_km_s": (np.abs(w_grid) * V_SUN) / METERS_PER_KILOMETER,
        "g_m_s2": gamma_grid * G_SURFACE,
    }

