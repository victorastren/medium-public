"""Critical navigation thresholds beta_1(a,b), beta_2(a,b), and regime diagrams (Task P3-2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import brentq
from scipy.special import betaln, roots_legendre

from ..flows.asymmetric import AsymmetricBetaLongitudinalFlow
from ..solvers.longitudinal import (
    endpoint_residual,
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository

_GL48_X, _GL48_W = roots_legendre(48)
_GL48_S = 0.5 * (_GL48_X + 1.0)
_GL48_SW = 0.5 * _GL48_W


@dataclass(frozen=True)
class CriticalThresholdsResult:
    """Critical dimensionless current ratios and shape diagnostics for a Beta(a, b) profile."""

    exponent_a: float
    exponent_b: float
    reg_eps: float
    shape_scale_s: float
    asymmetry_eta: float
    beta_1: float
    beta_2: float
    beta_2_status: str
    delta_beta: float
    regime_ordering: str
    Ku: float
    Y_max: float
    Y_centroid: float
    CV_u: float


def _limiting_drift_unregularized_beta(
    beta: float,
    a: float,
    b: float,
    log_beta_ab: float,
) -> float:
    """Evaluate F(1; beta, a, b) for 0 < a, b < 2 via exact singularity-canceling power maps.

    Splits [0, 1] into [0, 1/2] with Y = (1/2) s^{2 / (2 - a)} and [1/2, 1] with
    1 - Y = (1/2) s^{2 / (2 - b)}. Under these maps, Y^{-a/2} dY and (1 - Y)^{-b/2} dY
    become bounded smooth functions of s in [0, 1] with nonzero finite limits at s = 0
    even as a or b approaches 2.
    """
    if beta <= 0.0:
        return -math.inf

    c_pref = beta * math.exp(-log_beta_ab)
    s = _GL48_S
    sw = _GL48_SW

    # Left half Y in [0, 1/2]: Y = 0.5 * s^{gamma_a}, gamma_a = 2 / (2 - a)
    gamma_a = 2.0 / (2.0 - a)
    Y_left = 0.5 * np.power(s, gamma_a)
    one_minus_Y_left = 1.0 - Y_left
    # Note: w(Y)^{1/2} * (dY / ds) = sqrt(c_pref) * 0.5^{a/2} * (1 - Y)^{b/2} * 0.5 * gamma_a * s^0!
    # Cancel s^{a * gamma_a / 2} analytically against s^{gamma_a - 1} = s^{a * gamma_a / 2} to avoid 0 / 0:
    w_left = c_pref * np.power(Y_left, a) * np.power(one_minus_Y_left, b)
    # dY / sqrt(w) = [0.5 * gamma_a / (sqrt(c_pref) * 0.5^{a/2} * (1 - Y)^{b/2})] ds
    dy_over_sqrt_w_left = (0.5 * gamma_a) / (
        math.sqrt(c_pref) * (0.5 ** (0.5 * a)) * np.power(one_minus_Y_left, 0.5 * b)
    )
    int_left = ((w_left * (1.0 + w_left) - 1.0) / np.sqrt(w_left + 2.0)) * dy_over_sqrt_w_left

    # Right half Y in [1/2, 1]: Z = 1 - Y = 0.5 * s^{gamma_b}, gamma_b = 2 / (2 - b)
    gamma_b = 2.0 / (2.0 - b)
    Z_right = 0.5 * np.power(s, gamma_b)
    Y_right = 1.0 - Z_right
    w_right = c_pref * np.power(Y_right, a) * np.power(Z_right, b)
    dy_over_sqrt_w_right = (0.5 * gamma_b) / (
        math.sqrt(c_pref) * (0.5 ** (0.5 * b)) * np.power(Y_right, 0.5 * a)
    )
    int_right = ((w_right * (1.0 + w_right) - 1.0) / np.sqrt(w_right + 2.0)) * dy_over_sqrt_w_right

    return float(np.dot(sw, int_left + int_right))


def compute_beta_critical_thresholds(
    exponent_a: float,
    exponent_b: float,
    *,
    reg_eps: float = 0.0,
    root_tol: float = 1e-12,
) -> CriticalThresholdsResult:
    """Compute closed-form beta_1(a,b) and numerical boundary-onset beta_2(a,b) (Sections 5.1-5.4)."""
    prof_unit = AsymmetricBetaLongitudinalFlow(
        river_width=1.0,
        mean_speed=1.0,
        exponent_a=exponent_a,
        exponent_b=exponent_b,
        reg_eps=reg_eps,
    )
    ku = prof_unit.peak_to_mean_ratio
    beta_1 = 1.0 / ku

    a = float(exponent_a)
    b = float(exponent_b)
    eps = float(reg_eps)

    if a == 0.0 and b == 0.0:
        beta_2 = math.nan
        b2_status = "uniform_no_boundary_assist"
    elif eps == 0.0 and (a == 0.0 or b == 0.0):
        # One bank has nonzero current while opposite bank has u=0; limiting q_max = 1 still holds at zero-velocity bank
        other_p = b if a == 0.0 else a
        if other_p >= 2.0:
            beta_2 = math.nan
            b2_status = "divergent_endpoint_exponent_ge_2"
        else:
            def _f_one_zero(bv: float) -> float:
                p = AsymmetricBetaLongitudinalFlow(1.0, bv, a, b, reg_eps=0.0)
                return endpoint_residual(p.dimensionless(1.0), q=1.0, q_max_pos=1.0, w_min=0.0)

            beta_2 = float(brentq(_f_one_zero, 0.05, 5.0, xtol=root_tol, rtol=root_tol))
            b2_status = "finite"
    elif eps == 0.0 and (a >= 2.0 or b >= 2.0):
        # Section 5.3 theoretical result: limiting drift integral diverges when a >= 2 or b >= 2
        beta_2 = math.nan
        b2_status = "divergent_endpoint_exponent_ge_2"
    elif eps == 0.0:
        log_b = float(betaln(a + 1.0, b + 1.0))

        def _f_lim(bv: float) -> float:
            return _limiting_drift_unregularized_beta(bv, a, b, log_b)

        lo = 0.05
        hi = 2.0
        while _f_lim(hi) < 0.0 and hi < 64.0:
            hi *= 2.0
        beta_2 = float(brentq(_f_lim, lo, hi, xtol=root_tol, rtol=root_tol))
        b2_status = "finite"
    else:
        # Regularized profile (eps > 0): linear near banks for all a, b > 0 -> always integrable!
        def _f_reg_lim(bv: float) -> float:
            p = AsymmetricBetaLongitudinalFlow(1.0, bv, a, b, reg_eps=eps)
            dimless = p.dimensionless(1.0)
            w_min = dimless.min_velocity()
            q_max = 1.0 / (1.0 - w_min)
            return endpoint_residual(dimless, q=q_max, q_max_pos=q_max, w_min=w_min)

        lo = 0.05
        hi = 2.5
        while _f_reg_lim(hi) < 0.0 and hi < 64.0:
            hi *= 2.0
        beta_2 = float(brentq(_f_reg_lim, lo, hi, xtol=1e-11, rtol=1e-11))
        b2_status = "finite_regularized"

    if math.isfinite(beta_2):
        delta = beta_2 - beta_1
        if abs(delta) <= 1e-9:
            ordering = "simultaneous_transition"
        elif delta > 0.0:
            ordering = "straight_fails_before_boundary_assist"
        else:
            ordering = "boundary_assist_before_straight_fails"
    else:
        delta = math.nan
        ordering = "no_finite_boundary_assist_onset"

    return CriticalThresholdsResult(
        exponent_a=a,
        exponent_b=b,
        reg_eps=eps,
        shape_scale_s=prof_unit.shape_scale_s,
        asymmetry_eta=prof_unit.asymmetry_eta,
        beta_1=beta_1,
        beta_2=beta_2,
        beta_2_status=b2_status,
        delta_beta=delta,
        regime_ordering=ordering,
        Ku=ku,
        Y_max=prof_unit.peak_location,
        Y_centroid=prof_unit.velocity_centroid,
        CV_u=prof_unit.coefficient_of_variation,
    )


def get_representative_beta_profiles(repo: Phase2BRepository) -> list[dict[str, Any]]:
    """Return the 8 required synthetic & empirical-inspired Beta profiles (Section 5.6)."""
    py13_a, py13_b = repo.get_shared_shape_parameters("PY13", comparison_mode="shape_only_matched_U")
    py17_a, py17_b = repo.get_shared_shape_parameters("PY17", comparison_mode="shape_only_matched_U")
    return [
        {"profile_id": "parabolic", "label": "Parabolic (a=1, b=1)", "a": 1.0, "b": 1.0},
        {"profile_id": "symmetric_p04", "label": "Symmetric generalized (p=0.4)", "a": 0.4, "b": 0.4},
        {"profile_id": "flattened_p02", "label": "Strongly flattened (p=0.2)", "a": 0.2, "b": 0.2},
        {"profile_id": "py13_common", "label": "PY13 common shape", "a": py13_a, "b": py13_b},
        {"profile_id": "py17_common", "label": "PY17 common shape", "a": py17_a, "b": py17_b},
        {"profile_id": "py13_reflected", "label": "Reflected PY13 shape", "a": py13_b, "b": py13_a},
        {"profile_id": "strong_asymmetric", "label": "Strongly asymmetric (a=1.0, b=0.2)", "a": 1.0, "b": 0.2},
        {"profile_id": "quadratic_endpoint", "label": "Quadratic endpoint (a=2.0, b=0.4)", "a": 2.0, "b": 0.4},
    ]


def sweep_ab_parameter_space(config: Phase3Config) -> pd.DataFrame:
    """Run (a, b) grid sweep exploiting reflection symmetry plus explicit verification and >=2 checks (Section 5.5)."""
    a_min = float(config.analytical["exponent_min"])
    a_max = float(config.analytical["exponent_max"])
    step = config.effective_exponent_step()
    n_pts = int(round((a_max - a_min) / step)) + 1
    grid_vals = np.round(np.linspace(a_min, a_max, n_pts), 6)

    cache: dict[tuple[float, float], CriticalThresholdsResult] = {}
    rows: list[dict[str, Any]] = []

    # Select 12 off-diagonal pairs for independent reflected-solve verification
    verify_pairs: set[tuple[int, int]] = {
        (0, n_pts - 1),
        (1, max(0, n_pts - 3)),
        (2, min(n_pts - 1, 5)),
        (min(n_pts - 1, 4), min(n_pts - 1, 9)),
    }

    for i, a_val in enumerate(grid_vals):
        for j, b_val in enumerate(grid_vals):
            af = float(a_val)
            bf = float(b_val)
            if i <= j:
                res = compute_beta_critical_thresholds(af, bf)
                cache[(af, bf)] = res
                rows.append(
                    {
                        **res.__dict__,
                        "grid_category": "interior_grid",
                        "computed_via_reflection": False,
                        "reflection_check_abs_diff": 0.0 if i == j else math.nan,
                    }
                )
            else:
                sym = cache[(bf, af)]
                indep_diff = math.nan
                used_refl = True
                if (j, i) in verify_pairs:
                    direct = compute_beta_critical_thresholds(af, bf)
                    indep_diff = max(
                        abs(direct.beta_1 - sym.beta_1),
                        abs(direct.beta_2 - sym.beta_2) if math.isfinite(sym.beta_2) else 0.0,
                    )
                    used_refl = False
                rows.append(
                    {
                        "exponent_a": af,
                        "exponent_b": bf,
                        "reg_eps": 0.0,
                        "shape_scale_s": sym.shape_scale_s,
                        "asymmetry_eta": -sym.asymmetry_eta,
                        "beta_1": sym.beta_1,
                        "beta_2": sym.beta_2,
                        "beta_2_status": sym.beta_2_status,
                        "delta_beta": sym.delta_beta,
                        "regime_ordering": sym.regime_ordering,
                        "Ku": sym.Ku,
                        "Y_max": 1.0 - sym.Y_max,
                        "Y_centroid": 1.0 - sym.Y_centroid,
                        "CV_u": sym.CV_u,
                        "grid_category": "interior_grid",
                        "computed_via_reflection": used_refl,
                        "reflection_check_abs_diff": indep_diff,
                    }
                )

    # Append endpoint-integrability boundary cases with a >= 2 or b >= 2 (Section 5.3 & 5.5)
    boundary_cases = [
        (2.0, 0.4, 0.0),
        (0.4, 2.0, 0.0),
        (2.0, 1.0, 0.0),
        (2.0, 2.0, 0.0),
        (2.5, 0.5, 0.0),
        (2.5, 2.5, 0.0),
        (2.0, 0.4, 1e-3),  # Regularized comparison showing restored finite threshold
    ]
    for af, bf, eps in boundary_cases:
        res = compute_beta_critical_thresholds(af, bf, reg_eps=eps)
        rows.append(
            {
                **res.__dict__,
                "grid_category": "endpoint_exponent_ge_2_check",
                "computed_via_reflection": False,
                "reflection_check_abs_diff": math.nan,
            }
        )

    return pd.DataFrame(rows)


def sweep_shape_and_asymmetry(config: Phase3Config) -> pd.DataFrame:
    """Evaluate critical thresholds in (s, eta) coordinates where a = s(1 + eta), b = s(1 - eta) (Section 5.5)."""
    s_vals = [float(s) for s in config.analytical.get("shape_scales_s", [0.2, 0.35, 0.5, 0.75, 1.0, 1.4])]
    eta_vals = np.round(np.linspace(-0.85, 0.85, 35 if config.mode != "quick" else 17), 6)

    rows: list[dict[str, Any]] = []
    for s_val in s_vals:
        for eta in eta_vals:
            a_val = s_val * (1.0 + float(eta))
            b_val = s_val * (1.0 - float(eta))
            if a_val <= 0.0 or b_val <= 0.0:
                continue
            res = compute_beta_critical_thresholds(a_val, b_val)
            rows.append(res.__dict__)
    return pd.DataFrame(rows)


def trace_critical_regime_boundary(n_eta: int = 81) -> pd.DataFrame:
    """Trace the exact locus in (a, b) and (s, eta) space where beta_1(a, b) == beta_2(a, b) (Section 5.7)."""
    etas = np.linspace(-0.90, 0.90, n_eta, dtype=np.float64)
    rows: list[dict[str, Any]] = []

    for eta in etas:
        eta_f = float(eta)
        # Require 0 < a, b < 2 => s * (1 + |eta|) < 2 => s_max = 1.995 / (1 + |eta|)
        s_hi = min(1.8, 1.98 / (1.0 + abs(eta_f)))
        s_lo = 0.05
        if s_hi <= s_lo + 0.02:
            continue

        def _delta_of_s(s_val: float) -> float:
            r = compute_beta_critical_thresholds(
                s_val * (1.0 + eta_f),
                s_val * (1.0 - eta_f),
            )
            return r.delta_beta

        f_lo = _delta_of_s(s_lo)
        f_hi = _delta_of_s(s_hi)
        if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo * f_hi > 0.0:
            continue

        s_star = float(brentq(_delta_of_s, s_lo, s_hi, xtol=1e-10, rtol=1e-10))
        a_star = s_star * (1.0 + eta_f)
        b_star = s_star * (1.0 - eta_f)
        res_star = compute_beta_critical_thresholds(a_star, b_star)
        rows.append(
            {
                "asymmetry_eta": eta_f,
                "critical_scale_s": s_star,
                "exponent_a": a_star,
                "exponent_b": b_star,
                "beta_equal": 0.5 * (res_star.beta_1 + res_star.beta_2),
                "beta_1": res_star.beta_1,
                "beta_2": res_star.beta_2,
                "residual_delta_beta": res_star.delta_beta,
                "Y_max": res_star.Y_max,
                "Ku": res_star.Ku,
            }
        )
    return pd.DataFrame(rows)


def evaluate_empirical_fitted_thresholds(repo: Phase2BRepository) -> pd.DataFrame:
    """Evaluate critical thresholds for all Phase 2B fitted stage-specific and shared-shape Beta models."""
    V_ref = float(repo.config.reference["boat_speed_m_s"])
    rows: list[dict[str, Any]] = []

    for (sec_id, stg_id) in sorted(repo.bank_geometries.keys()):
        fits = repo.get_stage_analytical_fits(sec_id, stg_id)
        for model_tag, comp_mode, U_val, a_val, b_val in [
            ("M3b_stage_specific", "shape_only_matched_U", fits.empirical_e1_mean_U_m_s, fits.m3b_matched_a, fits.m3b_matched_b),
            ("M3b_stage_specific", "best_fit_scale_and_shape", fits.m3b_best_U_m_s, fits.m3b_best_a, fits.m3b_best_b),
            ("M3c_shared_shape", "shape_only_matched_U", fits.empirical_e1_mean_U_m_s, fits.m3c_matched_a, fits.m3c_matched_b),
            ("M3c_shared_shape", "best_fit_scale_and_shape", fits.m3c_best_U_m_s, fits.m3c_best_a, fits.m3c_best_b),
        ]:
            crit = compute_beta_critical_thresholds(a_val, b_val)
            beta_actual = U_val / V_ref
            rows.append(
                {
                    "section_id": sec_id,
                    "hydraulic_stage": stg_id,
                    "model_variant": model_tag,
                    "comparison_mode": comp_mode,
                    "mean_current_U_m_s": U_val,
                    "reference_boat_speed_m_s": V_ref,
                    "beta_at_V_ref": beta_actual,
                    **crit.__dict__,
                    "V_crit_straight_m_s": U_val / crit.beta_1,
                    "V_crit_boundary_onset_m_s": (U_val / crit.beta_2) if math.isfinite(crit.beta_2) else math.nan,
                }
            )
    return pd.DataFrame(rows)


def sweep_current_strength_for_representative_profiles(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> pd.DataFrame:
    """Sweep beta in [0, 2] plus near-critical offsets for the 8 representative profiles (Section 5.6)."""
    L = float(config.reference["synthetic_river_width_m"])
    V = float(config.reference["boat_speed_m_s"])
    T0 = L / V

    b_min = float(config.analytical["beta_min"])
    b_max = float(config.analytical["beta_max"])
    b_step = config.effective_beta_step()
    n_base = int(round((b_max - b_min) / b_step)) + 1
    base_betas = np.round(np.linspace(b_min, b_max, n_base), 8)
    rel_offsets = [float(x) for x in config.analytical["critical_relative_offsets"]]
    if config.mode == "quick":
        rel_offsets = rel_offsets[:2]

    profiles = get_representative_beta_profiles(repo)
    rows: list[dict[str, Any]] = []

    for pinfo in profiles:
        pid = str(pinfo["profile_id"])
        a_val = float(pinfo["a"])
        b_val = float(pinfo["b"])
        crit = compute_beta_critical_thresholds(a_val, b_val)

        probe_list: list[tuple[float, str]] = [(float(bv), "uniform_grid") for bv in base_betas]
        for off in rel_offsets:
            for sgn, tag in ((-1.0, "below"), (1.0, "above")):
                b1_p = crit.beta_1 * (1.0 + sgn * off)
                if b_min <= b1_p <= b_max:
                    probe_list.append((b1_p, f"near_beta1_{tag}_{off:.0e}"))
                if math.isfinite(crit.beta_2):
                    b2_p = crit.beta_2 * (1.0 + sgn * off)
                    if b_min <= b2_p <= b_max:
                        probe_list.append((b2_p, f"near_beta2_{tag}_{off:.0e}"))

        # Sort by beta while preserving probe provenance
        probe_list.sort(key=lambda pair: pair[0])
        deduped: list[tuple[float, str]] = []
        for bv, tag in probe_list:
            if deduped and abs(bv - deduped[-1][0]) <= 1e-12:
                if deduped[-1][1] == "uniform_grid" and tag != "uniform_grid":
                    deduped[-1] = (bv, tag)
                continue
            deduped.append((bv, tag))

        for beta_val, sample_tag in deduped:
            U = beta_val * V
            prof = AsymmetricBetaLongitudinalFlow(L, U, a_val, b_val, reg_eps=0.0)
            res_str = solve_straight_trajectory(prof, L, V, n_samples=101)
            res_cst = solve_constant_heading_longitudinal(prof, L, V, n_samples=101)
            res_opt = solve_optimal_longitudinal(prof, L, V, scalar_only=True, fast_panel_quad=False)

            gap_b1 = abs(beta_val - crit.beta_1) / max(crit.beta_1, 1e-12)
            precision_flag = (
                "near_singular_logarithmic_peak"
                if (res_str.success and gap_b1 < 2e-5)
                else "reliable_finite"
            )

            rows.append(
                {
                    "profile_id": pid,
                    "profile_label": str(pinfo["label"]),
                    "exponent_a": a_val,
                    "exponent_b": b_val,
                    "beta_1": crit.beta_1,
                    "beta_2": crit.beta_2,
                    "beta_2_status": crit.beta_2_status,
                    "beta": beta_val,
                    "sample_type": sample_tag,
                    "numerical_reliability": precision_flag,
                    "straight_status": res_str.status.value,
                    "tau_straight": res_str.normalized_time if res_str.success else math.nan,
                    "T_straight_s": res_str.crossing_time if res_str.success else math.nan,
                    "constant_status": res_cst.status.value,
                    "tau_constant": res_cst.normalized_time if res_cst.success else math.nan,
                    "T_constant_s": res_cst.crossing_time if res_cst.success else math.nan,
                    "optimal_status": res_opt.status.value,
                    "tau_optimal": res_opt.normalized_time if res_opt.success else math.nan,
                    "T_optimal_s": res_opt.crossing_time if res_opt.success else math.nan,
                    "T0_s": T0,
                    "multiplier_q": res_opt.multiplier if res_opt.multiplier is not None else math.nan,
                    "optimality_gap": res_opt.optimality_gap if res_opt.optimality_gap is not None else math.nan,
                    "boundary_tau": float(res_opt.metadata.get("upstream_bank_tau", 0.0))
                    if res_opt.status.value == "optimal_boundary_assisted"
                    else (0.0 if res_opt.success else math.nan),
                }
            )

    return pd.DataFrame(rows)

