"""Analytical logarithmic-spiral geometry, sampling, arc length, tangencies, and distances."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
    galactocentric_polar_to_cartesian,
    galactocentric_to_heliocentric_plane,
    harmonize_galactocentric_cartesian,
)


def evaluate_log_spiral(
    beta_deg: np.ndarray | float,
    ref_radius_kpc: float,
    ref_azimuth_deg: float,
    pitch_deg: float,
) -> np.ndarray:
    """Evaluate R(beta) = R_ref * exp[-(beta - beta_ref) * tan(psi)]."""
    beta_rad = np.deg2rad(np.asarray(beta_deg, dtype=float))
    beta_ref_rad = np.deg2rad(ref_azimuth_deg)
    psi_rad = np.deg2rad(pitch_deg)
    return ref_radius_kpc * np.exp(-(beta_rad - beta_ref_rad) * np.tan(psi_rad))


def evaluate_kinked_log_spiral(
    beta_deg: np.ndarray | float,
    kink_radius_kpc: float,
    kink_azimuth_deg: float,
    pitch_low_deg: float,
    pitch_high_deg: float,
) -> np.ndarray:
    """Evaluate a continuous kinked logarithmic spiral (Reid et al. 2019 form)."""
    beta = np.asarray(beta_deg, dtype=float)
    pitch = np.where(beta <= kink_azimuth_deg, pitch_low_deg, pitch_high_deg)
    beta_rad = np.deg2rad(beta)
    kink_rad = np.deg2rad(kink_azimuth_deg)
    psi_rad = np.deg2rad(pitch)
    return kink_radius_kpc * np.exp(-(beta_rad - kink_rad) * np.tan(psi_rad))


def _build_azimuth_grid(
    beta_min_deg: float,
    beta_max_deg: float,
    step_deg: float,
    must_include_deg: tuple[float, ...] = (),
) -> np.ndarray:
    if beta_max_deg < beta_min_deg:
        raise ValueError(f"beta_max_deg ({beta_max_deg}) < beta_min_deg ({beta_min_deg})")
    if beta_max_deg == beta_min_deg:
        return np.array([beta_min_deg], dtype=float)
    n_steps = max(1, int(np.ceil((beta_max_deg - beta_min_deg) / step_deg)))
    grid = np.linspace(beta_min_deg, beta_max_deg, n_steps + 1)
    extras = [b for b in must_include_deg if beta_min_deg <= b <= beta_max_deg]
    if extras:
        grid = np.unique(np.concatenate([grid, np.asarray(extras, dtype=float)]))
    return grid


def harmonize_curve(
    curve: dict[str, np.ndarray],
    native_solar_radius_kpc: float,
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> dict[str, np.ndarray]:
    """Apply heliocentric-preserving rigid translation to a sampled spiral curve.

    Never modifies or refits the native logarithmic-spiral parameters; translates
    the sampled Cartesian points by Delta Y = R_{sun,c} - R_{sun,m} and
    recomputes displaced Galactocentric polar coordinates (R_c, beta_c).
    """
    x_c, y_c, delta_y = harmonize_galactocentric_cartesian(
        curve["x_kpc"],
        curve["y_kpc"],
        native_solar_radius_kpc=native_solar_radius_kpc,
        target_solar_radius_kpc=target_solar_radius_kpc,
    )
    r_c, beta_c = galactocentric_cartesian_to_polar(x_c, y_c)
    return {
        "beta_deg": beta_c,
        "radius_kpc": r_c,
        "x_kpc": x_c,
        "y_kpc": y_c,
        "arc_length_kpc": curve["arc_length_kpc"].copy(),
        "delta_y_kpc": np.full_like(x_c, delta_y, dtype=float),
    }


def sample_segment_curve(
    segment,
    beta_min_deg: float | None = None,
    beta_max_deg: float | None = None,
    step_deg: float = 0.1,
    max_spacing_kpc: float = 0.025,
    frame_mode: str = "native",
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> dict[str, np.ndarray]:
    """Sample a SpiralSegment adaptively so consecutive points are <= max_spacing_kpc apart.

    frame_mode:
        - "native": exact published Galactocentric curve (GC at (0, 0)).
        - "harmonized": native curve rigidly translated in Y to preserve
          heliocentric (l, b, d) at target_solar_radius_kpc.
    """
    if frame_mode not in {"native", "harmonized"}:
        raise ValueError(f"Unsupported frame_mode: {frame_mode!r}")
    b0 = segment.azimuth_min_deg if beta_min_deg is None else float(beta_min_deg)
    b1 = segment.azimuth_max_deg if beta_max_deg is None else float(beta_max_deg)
    kink_list = (
        (segment.reference_azimuth_deg,)
        if segment.geometry_type == "kinked_log_spiral"
        else ()
    )
    beta = _build_azimuth_grid(b0, b1, step_deg=step_deg, must_include_deg=kink_list)

    for _ in range(8):
        r = segment.radius(beta)
        x, y = galactocentric_polar_to_cartesian(r, beta)
        seg_lens = np.hypot(np.diff(x), np.diff(y))
        too_wide = np.where(seg_lens > max_spacing_kpc)[0]
        if too_wide.size == 0:
            break
        mids = []
        for idx in too_wide:
            n_sub = int(np.ceil(seg_lens[idx] / max_spacing_kpc))
            sub = np.linspace(beta[idx], beta[idx + 1], n_sub + 1)[1:-1]
            mids.append(sub)
        if not mids:
            break
        beta = np.unique(np.concatenate([beta, *mids]))

    r = segment.radius(beta)
    x, y = galactocentric_polar_to_cartesian(r, beta)
    ds = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    curve = {"beta_deg": beta, "radius_kpc": r, "x_kpc": x, "y_kpc": y, "arc_length_kpc": s}
    if frame_mode == "harmonized":
        return harmonize_curve(
            curve,
            native_solar_radius_kpc=segment.native_solar_radius_kpc,
            target_solar_radius_kpc=target_solar_radius_kpc,
        )
    return curve


def _single_pitch_arc_length(
    beta1_deg: float,
    beta2_deg: float,
    ref_radius_kpc: float,
    ref_azimuth_deg: float,
    pitch_deg: float,
) -> float:
    if beta2_deg <= beta1_deg:
        return 0.0
    if abs(pitch_deg) < 1e-12:
        return float(ref_radius_kpc * np.deg2rad(beta2_deg - beta1_deg))
    r1 = float(evaluate_log_spiral(beta1_deg, ref_radius_kpc, ref_azimuth_deg, pitch_deg))
    r2 = float(evaluate_log_spiral(beta2_deg, ref_radius_kpc, ref_azimuth_deg, pitch_deg))
    return float(abs(r2 - r1) / abs(np.sin(np.deg2rad(pitch_deg))))


def analytical_arc_length(
    segment,
    beta_min_deg: float | None = None,
    beta_max_deg: float | None = None,
) -> float:
    """Compute exact analytical arc length of a logarithmic or kinked spiral segment."""
    b0 = segment.azimuth_min_deg if beta_min_deg is None else float(beta_min_deg)
    b1 = segment.azimuth_max_deg if beta_max_deg is None else float(beta_max_deg)
    if segment.geometry_type != "kinked_log_spiral" or segment.has_single_pitch:
        return _single_pitch_arc_length(
            b0, b1, segment.reference_radius_kpc, segment.reference_azimuth_deg, segment.pitch_low_deg
        )
    bk = segment.reference_azimuth_deg
    length_low = _single_pitch_arc_length(
        b0, min(b1, bk), segment.reference_radius_kpc, bk, segment.pitch_low_deg
    )
    length_high = _single_pitch_arc_length(
        max(b0, bk), b1, segment.reference_radius_kpc, bk, segment.pitch_high_deg
    )
    return length_low + length_high


def polyline_arc_length(x_kpc: np.ndarray, y_kpc: np.ndarray) -> float:
    """Return total Euclidean length of a sampled polyline."""
    if x_kpc.size < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(x_kpc), np.diff(y_kpc))))


def resample_polyline_by_arclength(
    x_kpc: np.ndarray,
    y_kpc: np.ndarray,
    spacing_kpc: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a polyline at approximately uniform arc-length spacing."""
    ds = np.hypot(np.diff(x_kpc), np.diff(y_kpc))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    total = float(s[-1])
    if total == 0.0:
        return np.array([x_kpc[0]]), np.array([y_kpc[0]]), np.array([0.0])
    n_pts = max(2, int(np.ceil(total / spacing_kpc)) + 1)
    s_new = np.linspace(0.0, total, n_pts)
    x_new = np.interp(s_new, s, x_kpc)
    y_new = np.interp(s_new, s, y_kpc)
    return x_new, y_new, s_new


def find_log_spiral_intersection(seg_a, seg_b) -> dict[str, float] | None:
    """Find analytical intersection of two constant-pitch logarithmic spirals.

    Writes ln R_i = a_i + b_i * beta_rad with b_i = -tan(psi_i).
    Returns intersection parameters in the native frame of seg_a.
    """
    if (seg_a.geometry_type == "kinked_log_spiral" and not seg_a.has_single_pitch) or (
        seg_b.geometry_type == "kinked_log_spiral" and not seg_b.has_single_pitch
    ):
        raise ValueError("Analytical single-intersection requires constant-pitch logarithmic spirals.")
    b_a = -np.tan(np.deg2rad(seg_a.pitch_low_deg))
    b_b = -np.tan(np.deg2rad(seg_b.pitch_low_deg))
    if abs(b_a - b_b) < 1e-12:
        return None
    a_a = np.log(seg_a.reference_radius_kpc) - b_a * np.deg2rad(seg_a.reference_azimuth_deg)
    a_b = np.log(seg_b.reference_radius_kpc) - b_b * np.deg2rad(seg_b.reference_azimuth_deg)
    beta_rad = (a_b - a_a) / (b_a - b_b)
    r_kpc = float(np.exp(a_a + b_a * beta_rad))
    beta_deg = float(np.rad2deg(beta_rad))
    x_kpc, y_kpc = galactocentric_polar_to_cartesian(r_kpc, beta_deg)
    d_kpc, l_deg = galactocentric_to_heliocentric_plane(
        x_kpc, y_kpc, solar_radius_kpc=seg_a.native_solar_radius_kpc
    )
    return {
        "beta_deg": beta_deg,
        "radius_kpc": r_kpc,
        "x_kpc": float(x_kpc),
        "y_kpc": float(y_kpc),
        "heliocentric_distance_kpc": float(d_kpc),
        "galactic_longitude_deg": float(l_deg),
        "in_seg_a_fit": bool(seg_a.azimuth_min_deg <= beta_deg <= seg_a.azimuth_max_deg),
        "in_seg_b_fit": bool(seg_b.azimuth_min_deg <= beta_deg <= seg_b.azimuth_max_deg),
    }


def find_tangencies(
    segment,
    solar_radius_kpc: float | None = None,
    beta_min_deg: float | None = None,
    beta_max_deg: float | None = None,
    scan_step_deg: float = 0.25,
) -> list[dict[str, float]]:
    """Locate spiral-arm tangencies solving R(beta) = R_sun * (cos beta - tan psi * sin beta)."""
    r_sun = segment.native_solar_radius_kpc if solar_radius_kpc is None else float(solar_radius_kpc)
    b0 = segment.azimuth_min_deg if beta_min_deg is None else float(beta_min_deg)
    b1 = segment.azimuth_max_deg if beta_max_deg is None else float(beta_max_deg)

    branches: list[tuple[float, float, float]] = []
    if segment.geometry_type == "kinked_log_spiral" and not segment.has_single_pitch:
        bk = segment.reference_azimuth_deg
        if b0 < bk:
            branches.append((b0, min(b1, bk), segment.pitch_low_deg))
        if b1 > bk:
            branches.append((max(b0, bk), b1, segment.pitch_high_deg))
    else:
        branches.append((b0, b1, segment.pitch_low_deg))

    solutions: list[dict[str, float]] = []
    for lo, hi, pitch_deg in branches:
        tan_psi = np.tan(np.deg2rad(pitch_deg))

        def f(beta_d: float) -> float:
            b_rad = np.deg2rad(beta_d)
            r_val = float(
                evaluate_log_spiral(
                    beta_d, segment.reference_radius_kpc, segment.reference_azimuth_deg, pitch_deg
                )
            )
            return r_val - r_sun * (np.cos(b_rad) - tan_psi * np.sin(b_rad))

        grid = _build_azimuth_grid(lo, hi, step_deg=scan_step_deg)
        vals = np.array([f(float(b)) for b in grid], dtype=float)
        for i in range(len(grid) - 1):
            v0, v1 = vals[i], vals[i + 1]
            root = None
            if v0 == 0.0:
                root = float(grid[i])
            elif v0 * v1 < 0.0:
                root = float(brentq(f, float(grid[i]), float(grid[i + 1]), xtol=1e-10))
            if root is not None:
                if solutions and abs(root - solutions[-1]["beta_deg"]) < 1e-6:
                    continue
                r_tan = float(segment.radius(root))
                x_t, y_t = galactocentric_polar_to_cartesian(r_tan, root)
                d_t, l_t = galactocentric_to_heliocentric_plane(x_t, y_t, solar_radius_kpc=r_sun)
                solutions.append(
                    {
                        "segment_id": segment.segment_id,
                        "arm_name": segment.arm_name,
                        "beta_deg": root,
                        "radius_kpc": r_tan,
                        "x_kpc": float(x_t),
                        "y_kpc": float(y_t),
                        "heliocentric_distance_kpc": float(d_t),
                        "galactic_longitude_deg": float(l_t),
                    }
                )
    return solutions


def distance_points_to_polylines(
    px: np.ndarray,
    py: np.ndarray,
    polylines: list[tuple[np.ndarray, np.ndarray]],
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each point (px, py) to a collection of polylines."""
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    if not polylines:
        return np.full(px.shape, np.inf, dtype=float)

    ax_list, ay_list, bx_list, by_list = [], [], [], []
    for x_arr, y_arr in polylines:
        if x_arr.size < 2:
            continue
        ax_list.append(x_arr[:-1])
        ay_list.append(y_arr[:-1])
        bx_list.append(x_arr[1:])
        by_list.append(y_arr[1:])

    if not ax_list:
        return np.full(px.shape, np.inf, dtype=float)

    ax = np.concatenate(ax_list)
    ay = np.concatenate(ay_list)
    bx = np.concatenate(bx_list)
    by = np.concatenate(by_list)
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    ab2_safe = np.where(ab2 > 0.0, ab2, 1.0)

    min_d2 = np.full(px.size, np.inf, dtype=float)
    flat_x = px.ravel()
    flat_y = py.ravel()
    for start in range(0, flat_x.size, chunk_size):
        end = min(start + chunk_size, flat_x.size)
        qx = flat_x[start:end, None]
        qy = flat_y[start:end, None]
        t = ((qx - ax[None, :]) * abx[None, :] + (qy - ay[None, :]) * aby[None, :]) / ab2_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        cx = ax[None, :] + t * abx[None, :]
        cy = ay[None, :] + t * aby[None, :]
        d2 = (qx - cx) ** 2 + (qy - cy) ** 2
        min_d2[start:end] = np.min(d2, axis=1)

    return np.sqrt(min_d2).reshape(px.shape)

