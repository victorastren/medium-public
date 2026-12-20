"""Analytical, longitudinal variational, and general Zermelo navigation solvers."""

from .analytical import solve_still_water, solve_uniform_current
from .direct_control import (
    integrate_continuous_control_feasibility,
    solve_direct_control_2d,
    solve_steering_constrained_navigation,
)
from .dynamic_boat import (
    DynamicBoatParameters,
    evaluate_kinematic_force_requirements,
    integrate_dynamic_control_feasibility,
    simulate_open_loop_dynamic_execution,
    solve_dynamic_minimum_time,
    solve_dynamic_uniform_analytical,
)
from .hjb import (
    HJBSolution,
    compute_longitudinal_domain_bound_details,
    compute_sufficient_longitudinal_bound,
    solve_hjb_minimum_time,
)
from .longitudinal import (
    compute_longitudinal_lower_bound,
    endpoint_residual,
    find_parabolic_critical_beta2,
    find_profile_critical_betas,
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_perpendicular_drift,
    solve_straight_trajectory,
)
from .zermelo import (
    solve_zermelo,
    solve_zermelo_cross_river,
    solve_zermelo_shooting,
    zermelo_rhs,
)

__all__ = [
    "solve_still_water",
    "solve_uniform_current",
    "solve_perpendicular_drift",
    "solve_straight_trajectory",
    "solve_constant_heading_longitudinal",
    "solve_optimal_longitudinal",
    "compute_longitudinal_lower_bound",
    "endpoint_residual",
    "find_parabolic_critical_beta2",
    "find_profile_critical_betas",
    "zermelo_rhs",
    "solve_zermelo",
    "solve_zermelo_cross_river",
    "solve_zermelo_shooting",
    "integrate_continuous_control_feasibility",
    "solve_direct_control_2d",
    "solve_steering_constrained_navigation",
    "HJBSolution",
    "compute_longitudinal_domain_bound_details",
    "compute_sufficient_longitudinal_bound",
    "solve_hjb_minimum_time",
    "DynamicBoatParameters",
    "solve_dynamic_uniform_analytical",
    "evaluate_kinematic_force_requirements",
    "integrate_dynamic_control_feasibility",
    "simulate_open_loop_dynamic_execution",
    "solve_dynamic_minimum_time",
]

