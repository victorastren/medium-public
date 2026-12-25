"""First-order analytical sensitivities and seeded Monte Carlo perturbations."""

from __future__ import annotations

import numpy as np

from .geometry import evaluate_kinked_log_spiral
from .models import SpiralSegment


def log_radius_sensitivities(
    beta_deg: np.ndarray | float,
    segment: SpiralSegment,
) -> dict[str, np.ndarray]:
    """Return partial derivatives of ln(R) with respect to R_ref, beta_ref (rad), and psi (rad)."""
    beta = np.asarray(beta_deg, dtype=float)
    pitch_deg = (
        np.where(beta <= segment.reference_azimuth_deg, segment.pitch_low_deg, segment.pitch_high_deg)
        if segment.geometry_type == "kinked_log_spiral"
        else np.full_like(beta, segment.pitch_low_deg, dtype=float)
    )
    psi_rad = np.deg2rad(pitch_deg)
    d_beta_rad = np.deg2rad(beta - segment.reference_azimuth_deg)
    sec2 = 1.0 / (np.cos(psi_rad) ** 2)
    return {
        "dlnR_dRref": np.full_like(beta, 1.0 / segment.reference_radius_kpc, dtype=float),
        "dlnR_dbetaref_rad": np.tan(psi_rad),
        "dlnR_dpsi_rad": -d_beta_rad * sec2,
    }


def first_order_radius_sigma(
    beta_deg: np.ndarray | float,
    segment: SpiralSegment,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate marginal parameter uncertainties (independent first-order sensitivity).

    Returns (nominal_R_kpc, sigma_R_kpc, sigma_lnR).
    Note: These marginal propagations are sensitivity estimates, not full
    posterior credible intervals (parameter covariances are not published).
    """
    beta = np.asarray(beta_deg, dtype=float)
    r_nom = segment.radius(beta)
    sens = log_radius_sensitivities(beta, segment)
    sig_r = segment.sigma_ref_radius_kpc
    sig_b_rad = 0.0 if segment.ref_azimuth_fixed else np.deg2rad(segment.sigma_ref_azimuth_deg)
    if segment.geometry_type == "kinked_log_spiral":
        sig_psi_deg = np.where(
            beta <= segment.reference_azimuth_deg,
            segment.sigma_pitch_low_deg,
            segment.sigma_pitch_high_deg,
        )
    else:
        sig_psi_deg = np.full_like(beta, segment.sigma_pitch_low_deg, dtype=float)
    sig_psi_rad = np.deg2rad(sig_psi_deg)

    var_ln_r = (
        (sens["dlnR_dRref"] * sig_r) ** 2
        + (sens["dlnR_dbetaref_rad"] * sig_b_rad) ** 2
        + (sens["dlnR_dpsi_rad"] * sig_psi_rad) ** 2
    )
    sigma_ln_r = np.sqrt(var_ln_r)
    sigma_r = r_nom * sigma_ln_r
    return r_nom, sigma_r, sigma_ln_r


def monte_carlo_radius_envelope(
    beta_deg: np.ndarray,
    segment: SpiralSegment,
    n_samples: int = 5000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate seeded Monte Carlo sensitivity envelopes (marginal perturbations).

    Respects fixed reference azimuths and shared pitch angles.
    """
    rng = np.random.default_rng(seed)
    beta = np.asarray(beta_deg, dtype=float)

    if segment.ln_r0 is not None and segment.sigma_ln_r0 is not None:
        r_ref_draw = np.exp(rng.normal(segment.ln_r0, segment.sigma_ln_r0, size=n_samples))
    else:
        r_ref_draw = rng.normal(segment.reference_radius_kpc, segment.sigma_ref_radius_kpc, size=n_samples)
        r_ref_draw = np.clip(r_ref_draw, 0.1, None)

    if segment.ref_azimuth_fixed or segment.sigma_ref_azimuth_deg == 0.0:
        b_ref_draw = np.full(n_samples, segment.reference_azimuth_deg, dtype=float)
    else:
        b_ref_draw = rng.normal(segment.reference_azimuth_deg, segment.sigma_ref_azimuth_deg, size=n_samples)

    psi_low_draw = rng.normal(segment.pitch_low_deg, segment.sigma_pitch_low_deg, size=n_samples)
    if segment.shared_pitch:
        psi_high_draw = psi_low_draw.copy()
    else:
        psi_high_draw = rng.normal(segment.pitch_high_deg, segment.sigma_pitch_high_deg, size=n_samples)

    r_draws = np.empty((n_samples, beta.size), dtype=float)
    for i in range(n_samples):
        if segment.geometry_type == "kinked_log_spiral":
            r_draws[i] = evaluate_kinked_log_spiral(
                beta, r_ref_draw[i], b_ref_draw[i], psi_low_draw[i], psi_high_draw[i]
            )
        else:
            r_draws[i] = r_ref_draw[i] * np.exp(
                -np.deg2rad(beta - b_ref_draw[i]) * np.tan(np.deg2rad(psi_low_draw[i]))
            )

    return {
        "beta_deg": beta,
        "median_kpc": np.median(r_draws, axis=0),
        "p16_kpc": np.percentile(r_draws, 16, axis=0),
        "p84_kpc": np.percentile(r_draws, 84, axis=0),
        "p05_kpc": np.percentile(r_draws, 5, axis=0),
        "p95_kpc": np.percentile(r_draws, 95, axis=0),
    }

