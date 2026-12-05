"""Ingestion, validation, boundary continuation, and interpolation of BS2005-OP.

Loads the complete 1,268-zone Bahcall, Serenelli, & Basu (2005) Standard Solar
Model dataset (`bs05op.dat`), validates structural invariants, constructs
piecewise-polynomial / mass-based gravity profiles on [0, 1], and extracts
internal solar structure diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Callable
import math
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, quad
from scipy.interpolate import CubicSpline, PPoly, PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

from src.constants import (
    BS05_M_SUN_KG,
    BS05_R_SUN_M,
    CGS_TO_SI_DENSITY,
    G_SURFACE,
    RHO_MEAN_SUN_BS05,
    RHO_MEAN_SUN_IAU,
    R_SUN,
)

BS05_COLUMNS: tuple[str, ...] = (
    "m_fraction",
    "x_radius",
    "temperature_k",
    "density_cgs",
    "pressure_cgs",
    "luminosity_fraction",
    "x_h1",
    "y_he4",
    "x_he3",
    "x_c12",
    "x_n14",
    "x_o16",
)


@dataclass(frozen=True)
class SolarModelDataset:
    """Validated BS2005-OP dataset and header/footer metadata."""

    source_path: Path
    sha256: str
    table: pd.DataFrame
    n_rows: int
    footer_rsun_cm: float
    footer_lsun_erg_s: float

    @property
    def x(self) -> np.ndarray:
        return self.table["x_radius"].to_numpy(dtype=float)

    @property
    def m(self) -> np.ndarray:
        return self.table["m_fraction"].to_numpy(dtype=float)

    @property
    def rho_cgs(self) -> np.ndarray:
        return self.table["density_cgs"].to_numpy(dtype=float)

    @property
    def rho_si(self) -> np.ndarray:
        return self.table["density_si"].to_numpy(dtype=float)

    @property
    def gamma_tabulated(self) -> np.ndarray:
        return self.table["gamma"].to_numpy(dtype=float)


@dataclass(frozen=True)
class SolarGravityProfile:
    """Continuous dimensionless gravitational acceleration profile gamma(x) on [0, 1]."""

    name: str
    description: str
    gamma_fn: Callable[[np.ndarray | float], np.ndarray | float]
    ppoly: PPoly | None  # Exact PPoly on [0, 1] when purely polynomial; None for hybrid/mass
    x_knots: np.ndarray
    inner_ppoly: PPoly | None = None  # Optional exact PPoly on [0, x_N]
    outer_mass_ppoly: PPoly | None = None  # Optional exact mass PPoly on [x_N, 1]

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        """Evaluate dimensionless acceleration magnitude gamma(x) for x in [0, 1]."""
        res = self.gamma_fn(x)
        return float(res) if np.ndim(x) == 0 else np.asarray(res, dtype=float)

    def signed_acceleration(self, x: float) -> float:
        """Odd regular continuation a(x) = -sgn(x) * gamma(|x|) for ODE integration."""
        if x == 0.0:
            return 0.0
        ax = abs(float(x))
        if ax > 1.0:
            # Exterior Newtonian point-mass continuation if solver ever probes x > 1
            return -math.copysign(1.0 / (ax * ax), x)
        return -math.copysign(float(self.gamma_fn(ax)), x)

    def verify_physical_conditions(self, n_check: int = 10_000) -> dict[str, bool | float]:
        """Verify gamma(0) = 0, gamma(1) = 1, and gamma(x) > 0 on (0, 1]."""
        g0 = float(self(0.0))
        g1 = float(self(1.0))
        grid = np.linspace(1.0e-6, 1.0, n_check)
        vals = np.asarray(self(grid), dtype=float)
        min_pos = float(np.min(vals))
        return {
            "gamma_at_0": g0,
            "gamma_at_1": g1,
            "min_gamma_interior": min_pos,
            "boundary_zero_ok": abs(g0) <= 1.0e-14,
            "boundary_one_ok": abs(g1 - 1.0) <= 1.0e-12,
            "strictly_positive_ok": bool(np.all(vals > 0.0)),
        }

    def find_maximum_acceleration(self) -> dict[str, float]:
        """Locate the global maximum of the interpolated gamma(x) on [0, 1]."""
        best_x = 0.0
        best_gamma = 0.0

        poly_for_max = self.ppoly if self.ppoly is not None else self.inner_ppoly
        if poly_for_max is not None:
            # Exact search across all polynomial subintervals using derivative roots
            deriv = poly_for_max.derivative(1)
            roots = deriv.roots(discontinuity=False, extrapolate=False)
            x_hi = float(poly_for_max.x[-1])
            candidates = np.concatenate(([0.0, x_hi], poly_for_max.x, roots))
            candidates = candidates[(candidates >= 0.0) & (candidates <= x_hi)]
            vals = np.asarray(poly_for_max(candidates), dtype=float)
            idx = int(np.argmax(vals))
            best_x = float(candidates[idx])
            best_gamma = float(vals[idx])
            if x_hi < 1.0:
                g_surf = float(self(1.0))
                if g_surf > best_gamma:
                    best_x = 1.0
                    best_gamma = g_surf
        else:
            # Coarse bracket followed by high-precision Brent minimization
            coarse_x = np.linspace(0.01, 0.99, 2_000)
            coarse_g = np.asarray(self(coarse_x), dtype=float)
            idx = int(np.argmax(coarse_g))
            left = float(coarse_x[max(0, idx - 2)])
            right = float(coarse_x[min(len(coarse_x) - 1, idx + 2)])
            opt = minimize_scalar(
                lambda xv: -float(self(float(xv))),
                bounds=(left, right),
                method="bounded",
                options={"xatol": 1.0e-13},
            )
            best_x = float(opt.x)
            best_gamma = float(self(best_x))

        return {
            "x_max": best_x,
            "r_max_m": best_x * R_SUN,
            "r_max_km": (best_x * R_SUN) / 1.0e3,
            "gamma_max": best_gamma,
            "g_max_m_s2": best_gamma * G_SURFACE,
        }

    def find_surface_gravity_crossings(self) -> list[float]:
        """Find all radial coordinates x in [0, 1] where gamma(x) = 1 (g(r) = g_sun)."""
        max_info = self.find_maximum_acceleration()
        x_max = max_info["x_max"]
        crossings: list[float] = []
        if max_info["gamma_max"] > 1.0:
            x_inner = brentq(
                lambda xv: float(self(xv)) - 1.0,
                0.0,
                x_max,
                xtol=1.0e-14,
                rtol=1.0e-14,
            )
            crossings.append(float(x_inner))
        crossings.append(1.0)
        return crossings


def load_bs2005_op(file_path: str | Path) -> SolarModelDataset:
    """Read and validate the complete BS2005-OP solar model table."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"BS2005-OP data file not found: {path}")

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    numeric_rows: list[list[float]] = []
    footer_rsun_cm = math.nan
    footer_lsun_erg_s = math.nan
    in_table = False

    for line_no, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("The Table begins here"):
            in_table = True
            continue
        if stripped.startswith("Lsun="):
            footer_lsun_erg_s = float(stripped.split("=", 1)[1].strip())
            continue
        if stripped.startswith("Rsun="):
            footer_rsun_cm = float(stripped.split("=", 1)[1].strip())
            continue
        if not in_table or stripped.startswith("M/Msun"):
            continue

        parts = stripped.split()
        if len(parts) != len(BS05_COLUMNS):
            raise ValueError(
                f"Unexpected column count ({len(parts)}) on line {line_no} of {path}"
            )
        vals = [float(tok) for tok in parts]
        numeric_rows.append(vals)

    if not numeric_rows:
        raise ValueError(f"No numerical rows parsed from {path}")

    df = pd.DataFrame(numeric_rows, columns=BS05_COLUMNS)
    df["density_si"] = df["density_cgs"] * CGS_TO_SI_DENSITY
    df["gamma"] = df["m_fraction"] / (df["x_radius"] ** 2)

    validate_solar_table(df, expected_exact_rows=1268)

    file_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    return SolarModelDataset(
        source_path=path,
        sha256=file_sha256,
        table=df,
        n_rows=len(df),
        footer_rsun_cm=footer_rsun_cm,
        footer_lsun_erg_s=footer_lsun_erg_s,
    )


def validate_solar_table(
    df: pd.DataFrame,
    expected_exact_rows: int | None = 1268,
) -> None:
    """Validate physical and numerical invariants of the tabulated solar model."""
    required = ("m_fraction", "x_radius", "density_cgs", "density_si", "gamma")
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    arr = df[list(required)].to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Solar model table contains missing or nonfinite values.")

    if expected_exact_rows is not None and len(df) != expected_exact_rows:
        raise ValueError(
            f"Expected exactly {expected_exact_rows} data rows, got {len(df)}."
        )

    x = df["x_radius"].to_numpy(dtype=float)
    m = df["m_fraction"].to_numpy(dtype=float)
    rho = df["density_cgs"].to_numpy(dtype=float)

    if len(np.unique(x)) != len(x):
        raise ValueError("Radial coordinates contain duplicate values.")
    if not np.all(np.diff(x) > 0.0):
        raise ValueError("Radial coordinates are not strictly increasing.")
    if not np.all(np.diff(m) >= 0.0):
        raise ValueError("Enclosed mass fractions are not nondecreasing.")
    if not (np.all(x > 0.0) and np.all(x < 1.0)):
        raise ValueError("Tabulated radial coordinates must lie strictly in (0, 1).")
    if not (np.all(m > 0.0) and np.all(m < 1.0)):
        raise ValueError("Tabulated mass fractions must lie strictly in (0, 1).")
    if not np.all(rho > 0.0):
        raise ValueError("Density values must be strictly positive.")


def _build_linear_ppoly(x: np.ndarray, y: np.ndarray) -> PPoly:
    """Construct an exact degree-1 piecewise polynomial PPoly for linear interpolation."""
    slopes = np.diff(y) / np.diff(x)
    coeffs = np.vstack((slopes, y[:-1]))
    return PPoly(coeffs, x)


def build_solar_gravity_profile(
    dataset: SolarModelDataset,
    method: str = "pchip",
) -> SolarGravityProfile:
    """Build an interpolated dimensionless solar gravity profile gamma(x) on [0, 1].

    Supported interpolation and boundary-completion methods (preserving m(x) <= 1):
        - "pchip" (Test 1, Reference): PCHIP on gamma_i = m_i / x_i^2 across the
          tabulated interior [0, x_N] with gamma(0) = 0, paired with monotone mass
          PCHIP gamma(x) = m_pchip(x) / x^2 across the untabulated outer envelope
          [x_N, 1] so M(r) <= M_sun and gamma(x) <= 1/x^2 hold strictly everywhere.
        - "linear" (Test 2): Piecewise linear on [0, x_N] + mass-based outer gap [x_N, 1].
        - "cubic_spline" (Test 3): Not-a-knot cubic spline on [0, x_N] + mass-based outer gap.
        - "mass_pchip" (Test 4): PCHIP on enclosed mass m(x) everywhere on [0, 1] with
          regular linear core continuation on [0, x_1].
        - "pchip_alt_boundary" (Test 5): Central-density asymptotic core continuation
          for x < 0.005 plus direct PCHIP on gamma_i to gamma(1) = 1 across [x_N, 1].
    """
    x_tab = dataset.x
    m_tab = dataset.m
    g_tab = dataset.gamma_tabulated

    x_ext = np.concatenate(([0.0], x_tab, [1.0]))
    g_ext = np.concatenate(([0.0], g_tab, [1.0]))
    m_ext = np.concatenate(([0.0], m_tab, [1.0]))
    m_pchip_full = PchipInterpolator(x_ext, m_ext, extrapolate=False)
    x_n = float(x_tab[-1])

    # Extract single-piece cubic PPoly for m(x) on the outer gap [x_N, 1.0]
    outer_mass_ppoly = PPoly(
        m_pchip_full.c[:, -1:],
        np.array([x_n, 1.0], dtype=float),
    )

    def _make_hybrid_profile(
        name: str,
        desc: str,
        inner_ppoly: PPoly,
    ) -> SolarGravityProfile:
        def hybrid_gamma(xq: np.ndarray | float) -> np.ndarray | float:
            scalar = np.ndim(xq) == 0
            xa = np.clip(np.atleast_1d(np.asarray(xq, dtype=float)), 0.0, 1.0)
            out = np.empty_like(xa)
            in_mask = xa <= x_n
            if np.any(in_mask):
                out[in_mask] = np.asarray(inner_ppoly(xa[in_mask]), dtype=float)
            if np.any(~in_mask):
                xo = xa[~in_mask]
                out[~in_mask] = np.asarray(outer_mass_ppoly(xo), dtype=float) / (xo ** 2)
            return float(out[0]) if scalar else out

        return SolarGravityProfile(
            name=name,
            description=desc,
            gamma_fn=hybrid_gamma,
            ppoly=None,
            x_knots=x_ext,
            inner_ppoly=inner_ppoly,
            outer_mass_ppoly=outer_mass_ppoly,
        )

    x_inner = np.concatenate(([0.0], x_tab))
    g_inner = np.concatenate(([0.0], g_tab))

    if method == "pchip":
        inner_ppoly = PchipInterpolator(x_inner, g_inner, extrapolate=False)
        return _make_hybrid_profile(
            name="pchip",
            desc=(
                "Reference PCHIP interpolation of gamma(x) on [0, x_N] with gamma(0)=0 "
                "and mass-preserving PCHIP m(x)/x^2 on [x_N, 1]"
            ),
            inner_ppoly=inner_ppoly,
        )

    if method == "linear":
        inner_ppoly = _build_linear_ppoly(x_inner, g_inner)
        return _make_hybrid_profile(
            name="linear",
            desc="Piecewise linear gamma(x) on [0, x_N] with mass-preserving outer gap [x_N, 1]",
            inner_ppoly=inner_ppoly,
        )

    if method == "cubic_spline":
        inner_ppoly = CubicSpline(x_inner, g_inner, bc_type="not-a-knot", extrapolate=False)
        return _make_hybrid_profile(
            name="cubic_spline",
            desc="Cubic spline gamma(x) on [0, x_N] with mass-preserving outer gap [x_N, 1]",
            inner_ppoly=inner_ppoly,
        )

    if method == "mass_pchip":
        x1 = float(x_tab[0])
        g1 = float(g_tab[0])

        def gamma_from_mass(xq: np.ndarray | float) -> np.ndarray | float:
            scalar = np.ndim(xq) == 0
            xa = np.clip(np.atleast_1d(np.asarray(xq, dtype=float)), 0.0, 1.0)
            out = np.empty_like(xa)
            core_mask = xa <= x1
            out[core_mask] = (g1 / x1) * xa[core_mask]
            outer = xa[~core_mask]
            out[~core_mask] = np.asarray(m_pchip_full(outer), dtype=float) / (outer ** 2)
            return float(out[0]) if scalar else out

        return SolarGravityProfile(
            name="mass_pchip",
            description="PCHIP interpolation of enclosed mass m(x) with regular linear core continuation",
            gamma_fn=gamma_from_mass,
            ppoly=None,
            x_knots=x_ext,
            inner_ppoly=None,
            outer_mass_ppoly=outer_mass_ppoly,
        )

    if method == "pchip_alt_boundary":
        # Central-density asymptotic core (x < 0.005) + direct PCHIP on gamma to gamma(1)=1
        rho_c_si = float(dataset.rho_si[0])
        core_slope = rho_c_si / RHO_MEAN_SUN_BS05
        core_cutoff = 0.005
        keep_mask = x_tab >= core_cutoff
        core_x = np.array([0.0, 0.0025])
        core_g = core_slope * core_x

        x_alt = np.concatenate((core_x, x_tab[keep_mask], [1.0]))
        g_alt = np.concatenate((core_g, g_tab[keep_mask], [1.0]))
        ppoly = PchipInterpolator(x_alt, g_alt, extrapolate=False)
        return SolarGravityProfile(
            name="pchip_alt_boundary",
            description=(
                "Central-density asymptotic core (x < 0.005) and direct PCHIP on gamma(x) "
                "across outer boundary to gamma(1) = 1"
            ),
            gamma_fn=ppoly,
            ppoly=ppoly,
            x_knots=x_alt,
        )

    raise ValueError(f"Unknown solar gravity interpolation method: {method!r}")


def compute_solar_structure_diagnostics(
    dataset: SolarModelDataset,
    profile: SolarGravityProfile,
) -> dict[str, float]:
    """Calculate internal solar structure and maximum-acceleration diagnostics (Sec. 9.1-9.3)."""
    x_tab = dataset.x
    m_tab = dataset.m
    rho_cgs = dataset.rho_cgs
    rho_si = dataset.rho_si

    # Central density estimate: quadratic fit rho(x) = rho_c + a2 * x^2 in innermost core (x <= 0.03)
    core_mask = x_tab <= 0.03
    design = np.column_stack((np.ones(np.sum(core_mask)), x_tab[core_mask] ** 2))
    coeffs_si, *_ = np.linalg.lstsq(design, rho_si[core_mask], rcond=None)
    rho_c_extrap_si = float(coeffs_si[0])
    rho_c_first_si = float(rho_si[0])

    # Interpolators for mass and density
    x_ext = np.concatenate(([0.0], x_tab, [1.0]))
    m_ext = np.concatenate(([0.0], m_tab, [1.0]))
    rho_ext_si = np.concatenate(([rho_c_extrap_si], rho_si, [0.0]))

    m_interp = PchipInterpolator(x_ext, m_ext, extrapolate=False)
    rho_interp_si = PchipInterpolator(x_ext, rho_ext_si, extrapolate=False)

    m_01 = float(m_interp(0.1))
    m_02 = float(m_interp(0.2))
    m_05 = float(m_interp(0.5))

    x_50 = float(brentq(lambda xv: float(m_interp(xv)) - 0.50, 0.0, 1.0, xtol=1e-14))
    x_90 = float(brentq(lambda xv: float(m_interp(xv)) - 0.90, 0.0, 1.0, xtol=1e-14))
    x_99 = float(brentq(lambda xv: float(m_interp(xv)) - 0.99, 0.0, 1.0, xtol=1e-14))

    # Maximum acceleration and extremum density condition: rho(r_max) = (2/3) * bar_rho(r_max)
    max_acc = profile.find_maximum_acceleration()
    x_max = max_acc["x_max"]
    m_at_xmax = float(m_interp(x_max))
    rho_at_xmax_si = float(rho_interp_si(x_max))
    # Mean density inside x_max in BS2005-OP native density scale: bar_rho(x) = bar_rho_sun * m(x) / x^3
    bar_rho_at_xmax_bs05 = RHO_MEAN_SUN_BS05 * m_at_xmax / (x_max ** 3)
    two_thirds_bar_rho_bs05 = (2.0 / 3.0) * bar_rho_at_xmax_bs05
    extremum_rel_diff = (
        rho_at_xmax_si - two_thirds_bar_rho_bs05
    ) / two_thirds_bar_rho_bs05

    # Exact root x_opt where rho(x) = (2/3) * bar_rho(x) directly from mass/density interpolants
    x_opt_density = float(
        brentq(
            lambda xv: float(rho_interp_si(xv))
            - (2.0 / 3.0) * RHO_MEAN_SUN_BS05 * float(m_interp(xv)) / (xv ** 3),
            0.05,
            0.50,
            xtol=1e-14,
        )
    )

    crossings_g_sun = profile.find_surface_gravity_crossings()
    x_inner_g_sun = crossings_g_sun[0] if len(crossings_g_sun) > 1 else 1.0

    return {
        "rho_c_first_tabulated_cgs": float(rho_cgs[0]),
        "rho_c_first_tabulated_kg_m3": rho_c_first_si,
        "rho_c_quadratic_extrap_kg_m3": rho_c_extrap_si,
        "rho_mean_sun_iau_kg_m3": RHO_MEAN_SUN_IAU,
        "rho_mean_sun_bs05_kg_m3": RHO_MEAN_SUN_BS05,
        "rho_c_over_rho_mean_iau": rho_c_extrap_si / RHO_MEAN_SUN_IAU,
        "rho_c_over_rho_mean_bs05": rho_c_extrap_si / RHO_MEAN_SUN_BS05,
        "m_at_0p1": m_01,
        "m_at_0p2": m_02,
        "m_at_0p5": m_05,
        "x_50_mass": x_50,
        "volume_fraction_at_x_50": x_50 ** 3,
        "x_90_mass": x_90,
        "x_99_mass": x_99,
        "x_max_accel": x_max,
        "r_max_accel_m": max_acc["r_max_m"],
        "r_max_accel_km": max_acc["r_max_km"],
        "gamma_max": max_acc["gamma_max"],
        "g_max_m_s2": max_acc["g_max_m_s2"],
        "m_at_x_max": m_at_xmax,
        "volume_fraction_at_x_max": x_max ** 3,
        "rho_at_x_max_kg_m3": rho_at_xmax_si,
        "two_thirds_mean_rho_at_x_max_kg_m3": two_thirds_bar_rho_bs05,
        "extremum_density_condition_rel_diff": extremum_rel_diff,
        "x_max_from_density_condition": x_opt_density,
        "x_inner_where_g_equals_g_surface": x_inner_g_sun,
    }


def verify_density_mass_consistency(dataset: SolarModelDataset) -> dict[str, float]:
    """Reconstruct enclosed mass fraction by integrating the tabulated density profile."""
    x_tab = dataset.x
    m_tab = dataset.m
    rho_si = dataset.rho_si

    # Core sphere contribution inside x_1 assuming uniform density rho_1
    vol_prefactor_bs05 = 4.0 * math.pi * (BS05_R_SUN_M ** 3) / BS05_M_SUN_KG
    m_core = (vol_prefactor_bs05 / 3.0) * rho_si[0] * (x_tab[0] ** 3)

    # High-order PCHIP integration of 4*pi*R^3/M * rho(x) * x^2 dx across tabulated range
    integrand_ppoly = PchipInterpolator(x_tab, vol_prefactor_bs05 * rho_si * (x_tab ** 2))
    anti = integrand_ppoly.antiderivative()
    m_reconstructed_bs05 = m_core + (np.asarray(anti(x_tab), dtype=float) - float(anti(x_tab[0])))

    # Also compute trapezoidal reconstruction and self-normalized total mass
    m_trap = m_core + cumulative_trapezoid(
        vol_prefactor_bs05 * rho_si * (x_tab ** 2), x_tab, initial=0.0
    )
    implied_msun_kg = BS05_M_SUN_KG * float(m_reconstructed_bs05[-1] / m_tab[-1])
    m_reconstructed_self_norm = m_reconstructed_bs05 * (BS05_M_SUN_KG / implied_msun_kg)

    abs_diff_bs05 = np.abs(m_reconstructed_bs05 - m_tab)
    abs_diff_self = np.abs(m_reconstructed_self_norm - m_tab)
    # Relative error outside quantized innermost zones (m >= 1e-4)
    mask = m_tab >= 1.0e-4
    rel_diff_bs05 = abs_diff_bs05[mask] / m_tab[mask]
    rel_diff_self = abs_diff_self[mask] / m_tab[mask]

    return {
        "bs05_nominal_msun_kg": BS05_M_SUN_KG,
        "bs05_implied_msun_kg": implied_msun_kg,
        "reconstructed_m_at_last_zone_bs05": float(m_reconstructed_bs05[-1]),
        "tabulated_m_at_last_zone": float(m_tab[-1]),
        "trapezoid_m_at_last_zone_bs05": float(m_trap[-1]),
        "max_abs_diff_bs05_norm": float(np.max(abs_diff_bs05)),
        "max_rel_diff_m_ge_1e4_bs05_norm": float(np.max(rel_diff_bs05)),
        "max_abs_diff_self_norm": float(np.max(abs_diff_self)),
        "max_rel_diff_m_ge_1e4_self_norm": float(np.max(rel_diff_self)),
    }

