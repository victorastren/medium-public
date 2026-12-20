"""Reachability confusion classification and longitudinal regime categorization (Sections 6.3, 7.4, 8.2)."""

from __future__ import annotations

from ..results import NavigationResult, NavigationStatus


def classify_model_vs_reference_reachability(
    model_result: NavigationResult,
    reference_result: NavigationResult,
) -> str:
    """Classify analytical-model reachability agreement against the empirical reference (Section 7.4).

    Distinguishes `unsupported` and `numerical_failure` explicitly rather than conflating them
    with mathematical unreachability.
    """
    non_math_statuses = (NavigationStatus.UNSUPPORTED, NavigationStatus.NUMERICAL_FAILURE)
    if model_result.status in non_math_statuses:
        return f"model_{model_result.status.value}"
    if reference_result.status in non_math_statuses:
        return f"reference_{reference_result.status.value}"

    m_ok = bool(model_result.success)
    r_ok = bool(reference_result.success)
    if m_ok and r_ok:
        return "correctly_feasible"
    if (not m_ok) and (not r_ok):
        return "correctly_unreachable"
    if m_ok and (not r_ok):
        return "false_feasible"
    return "false_unreachable"


def classify_empirical_navigation_regime(
    straight_res: NavigationResult,
    const_res: NavigationResult,
    opt_res: NavigationResult,
) -> str:
    """Assign an interpretable mathematical regime label from (N2, N3, N4) outcomes."""
    if not opt_res.success:
        if opt_res.status == NavigationStatus.UNREACHABLE:
            return "unreachable_opposite_destination"
        return f"unresolved_{opt_res.status.value}"

    is_ba = opt_res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
    s_ok = straight_res.success
    c_ok = const_res.success

    if s_ok and c_ok and (not is_ba):
        return "regime_I_subcritical_regular_optimal"
    if s_ok and c_ok and is_ba:
        return "regime_IIa_straight_feasible_boundary_assisted_optimal"
    if (not s_ok) and c_ok and (not is_ba):
        return "regime_IIb_straight_impossible_regular_optimal"
    if (not s_ok) and c_ok and is_ba:
        return "regime_III_constant_heading_feasible_boundary_assisted_optimal"
    if (not s_ok) and (not c_ok) and is_ba:
        return "regime_IV_supercritical_mean_boundary_assisted_only"
    return "regime_other_feasible"

