"""Coordinate transformations in the common Galactocentric frame.

Convention (viewed from the north Galactic pole):
- Galactic center at (0, 0).
- Sun at (0, R_sun).
- +X toward Galactic longitude l = 90 deg.
- +Y from the Galactic center toward the Sun.
- Galactocentric azimuth beta = 0 deg toward the Sun, increasing clockwise
  (in the direction of Galactic rotation).
"""

from __future__ import annotations

import numpy as np

DEFAULT_COMPARISON_SOLAR_RADIUS_KPC = 8.122


def galactocentric_polar_to_cartesian(
    radius_kpc: np.ndarray | float,
    azimuth_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Galactocentric (R, beta) to Cartesian (X, Y) in kpc."""
    r = np.asarray(radius_kpc, dtype=float)
    beta_rad = np.deg2rad(np.asarray(azimuth_deg, dtype=float))
    x = r * np.sin(beta_rad)
    y = r * np.cos(beta_rad)
    return x, y


def galactocentric_cartesian_to_polar(
    x_kpc: np.ndarray | float,
    y_kpc: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Galactocentric Cartesian (X, Y) to (R, beta_deg) in [-180, 180]."""
    x = np.asarray(x_kpc, dtype=float)
    y = np.asarray(y_kpc, dtype=float)
    r = np.hypot(x, y)
    beta_deg = np.rad2deg(np.arctan2(x, y))
    return r, beta_deg


def heliocentric_to_galactocentric(
    distance_kpc: np.ndarray | float,
    l_deg: np.ndarray | float,
    b_deg: np.ndarray | float = 0.0,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[np.ndarray, np.ndarray]:
    """Project heliocentric (d, l, b) onto the common Galactocentric (X, Y) plane."""
    d = np.asarray(distance_kpc, dtype=float)
    l_rad = np.deg2rad(np.asarray(l_deg, dtype=float))
    b_rad = np.deg2rad(np.asarray(b_deg, dtype=float))
    d_proj = d * np.cos(b_rad)
    x = d_proj * np.sin(l_rad)
    y = solar_radius_kpc - d_proj * np.cos(l_rad)
    return x, y


def galactocentric_to_heliocentric_plane(
    x_kpc: np.ndarray | float,
    y_kpc: np.ndarray | float,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert in-plane Galactocentric (X, Y) to heliocentric (d_kpc, l_deg in [0, 360))."""
    x = np.asarray(x_kpc, dtype=float)
    y = np.asarray(y_kpc, dtype=float)
    dx = x
    dy = solar_radius_kpc - y
    d = np.hypot(dx, dy)
    l_deg = np.rad2deg(np.arctan2(dx, dy)) % 360.0
    return d, l_deg


def drimmel_to_common(
    x_d_kpc: np.ndarray | float,
    y_d_kpc: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform Drimmel et al. (2025) native (X_D, Y_D) to common (X, Y).

    In D25, the Sun lies at (-R_sun, 0):
        X_D = d cos l cos b - R_sun
        Y_D = d sin l cos b
    Mapping X = Y_D, Y = -X_D places the Sun at (0, +R_sun) and aligns
    phi' with beta.
    """
    x_d = np.asarray(x_d_kpc, dtype=float)
    y_d = np.asarray(y_d_kpc, dtype=float)
    return y_d, -x_d


def harmonize_galactocentric_cartesian(
    x_kpc: np.ndarray | float,
    y_kpc: np.ndarray | float,
    native_solar_radius_kpc: float,
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Translate Cartesian coordinates to preserve heliocentric (l, b, d).

    Given a point computed in a model frame with solar radius R_{sun,m},
    the rigid translation along the Galactic center-Sun axis onto a common
    frame with solar radius R_{sun,c} is:
        X_c = X_m
        Y_c = Y_m + (R_{sun,c} - R_{sun,m})
    Returns (x_c, y_c, delta_y_kpc).
    """
    x = np.asarray(x_kpc, dtype=float)
    y = np.asarray(y_kpc, dtype=float)
    delta_y = float(target_solar_radius_kpc - native_solar_radius_kpc)
    return x.copy(), y + delta_y, delta_y


def galactic_quadrant(l_deg: np.ndarray | float) -> np.ndarray:
    """Return Galactic quadrant (1-4) for longitude(s) l in degrees."""
    l_mod = np.asarray(l_deg, dtype=float) % 360.0
    return (np.floor(l_mod / 90.0).astype(int) % 4) + 1

